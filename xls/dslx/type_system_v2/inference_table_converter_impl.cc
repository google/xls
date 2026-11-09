// Copyright 2024 The XLS Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xls/dslx/type_system_v2/inference_table_converter_impl.h"

#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <stack>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/substitute.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/constexpr_evaluator.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/aggregate_construction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/semantics_analysis.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/status_payload_utils.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/constant_collector.h"
#include "xls/dslx/type_system_v2/evaluator.h"
#include "xls/dslx/type_system_v2/fast_concretizer.h"
#include "xls/dslx/type_system_v2/flatten_in_type_order.h"
#include "xls/dslx/type_system_v2/function_resolver.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/inference_table_converter.h"
#include "xls/dslx/type_system_v2/inference_table_utils.h"
#include "xls/dslx/type_system_v2/module_trait_manager.h"
#include "xls/dslx/type_system_v2/parametric_clone_utils.h"
#include "xls/dslx/type_system_v2/parametric_struct_instantiator.h"
#include "xls/dslx/type_system_v2/parametric_type_annotation_utils.h"
#include "xls/dslx/type_system_v2/populate_table_visitor.h"
#include "xls/dslx/type_system_v2/simplified_type_annotation_cache.h"
#include "xls/dslx/type_system_v2/solve_for_parametrics.h"
#include "xls/dslx/type_system_v2/trait_deriver.h"
#include "xls/dslx/type_system_v2/type_annotation_filter.h"
#include "xls/dslx/type_system_v2/type_annotation_resolver.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"
#include "xls/dslx/type_system_v2/type_inference_error_handler.h"
#include "xls/dslx/type_system_v2/type_system_tracer.h"
#include "xls/dslx/type_system_v2/unify_type_annotations.h"
#include "xls/dslx/type_system_v2/validate_concrete_type.h"
#include "xls/dslx/warning_collector.h"

namespace xls::dslx {
namespace {

// Returns whether the type for the given node should be a `MetaType`, i.e. the
// node represents a type itself rather than an object of the type.
bool NeedsMetaType(const InferenceTable& table, const AstNode* node) {
  static const absl::NoDestructor<absl::flat_hash_set<AstNodeKind>>
      kMetaTypeKinds({AstNodeKind::kTypeAnnotation, AstNodeKind::kTypeAlias,
                      AstNodeKind::kEnumDef, AstNodeKind::kSumDef,
                      AstNodeKind::kStructDef, AstNodeKind::kProcDef});
  return kMetaTypeKinds->contains(node->kind()) ||
         (node->kind() == AstNodeKind::kColonRef &&
          IsColonRefWithTypeTarget(table,
                                   absl::down_cast<const ColonRef*>(node))) ||
         (node->kind() == AstNodeKind::kNameDef && node->parent() &&
          node->parent()->kind() == AstNodeKind::kTypeAlias);
}

// Returns true for `==` or `!=` if the recorded left operand type is a semantic
// sum or contains one. The caller then requests an implicit token for the
// enclosing function, if any. For example, `a == b` qualifies if `a` has type
// `(u8, E)` and `E` is a sum.
bool IsComparisonRequiringImplicitToken(const AstNode* node,
                                        const TypeInfo& type_info) {
  if (node->kind() == AstNodeKind::kBinop) {
    const auto* binop = absl::down_cast<const Binop*>(node);
    if (binop->binop_kind() == BinopKind::kEq ||
        binop->binop_kind() == BinopKind::kNe) {
      std::optional<Type*> lhs_type = type_info.GetItem(binop->lhs());
      return lhs_type.has_value() && TypeContainsSemanticSum(**lhs_type);
    }
  }
  return false;
}

// RAII guard for a frame on the proc type info stack.
class ProcTypeInfoFrame {
 public:
  // Pushes `this` onto `stack` and returns a guard that pops it when destroyed.
  static std::unique_ptr<ProcTypeInfoFrame> Push(
      std::stack<const ProcTypeInfoFrame*>* stack, const Proc* proc,
      TypeInfo* ti) {
    return absl::WrapUnique(new ProcTypeInfoFrame(stack, proc, ti));
  }

  ProcTypeInfoFrame(const ProcTypeInfoFrame&) = delete;
  ProcTypeInfoFrame(ProcTypeInfoFrame&& frame) = default;

  ProcTypeInfoFrame& operator=(const ProcTypeInfoFrame&) = delete;
  ProcTypeInfoFrame& operator=(ProcTypeInfoFrame&&) = default;

  TypeInfo* type_info() const { return ti_; }
  const Proc* proc() const { return proc_; }

  ~ProcTypeInfoFrame() {
    CHECK(!stack_->empty() && stack_->top() == this);
    stack_->pop();
  }

 private:
  ProcTypeInfoFrame(std::stack<const ProcTypeInfoFrame*>* stack,
                    const Proc* proc, TypeInfo* ti)
      : stack_(stack), proc_(proc), ti_(ti) {
    stack_->push(this);
  }

  std::stack<const ProcTypeInfoFrame*>* stack_;
  const Proc* proc_;
  TypeInfo* ti_;
};

class InferenceTableConverterImpl : public InferenceTableConverter,
                                    public UnificationErrorGenerator,
                                    public ParametricStructInstantiator {
 public:
  InferenceTableConverterImpl(
      InferenceTable& table, Module& module, ImportData& import_data,
      WarningCollector& warning_collector, TypeInfo* base_type_info,
      const FileTable& file_table, std::unique_ptr<TypeSystemTracer> tracer,
      std::unique_ptr<SemanticsAnalysis> semantics_analysis,
      TypeInferenceErrorHandler error_handler,
      absl::optional_ref<TraitDeriver> trait_deriver)
      : table_(table),
        module_(module),
        import_data_(import_data),
        warning_collector_(warning_collector),
        base_type_info_(base_type_info),
        file_table_(file_table),
        tracer_(std::move(tracer)),
        semantics_analysis_(std::move(semantics_analysis)),
        error_handler_(error_handler),
        evaluator_(CreateEvaluator(table_, module_, import_data_,
                                   warning_collector_, *this, *tracer_)),
        resolver_(TypeAnnotationResolver::Create(
            module, table, file_table,
            /*error_generator=*/*this, *evaluator_,
            /*parametric_struct_instantiator=*/*this, *tracer_,
            warning_collector_, import_data_, simplified_type_annotation_cache_,
            MakeResolverErrorHandler(error_handler),
            [&](std::optional<const ParametricContext*> parametric_context,
                const Invocation* invocation) {
              return TryConvertInvocationForUnification(parametric_context,
                                                        invocation);
            })),
        function_resolver_(
            CreateFunctionResolver(module, import_data, table,
                                   /*converter=*/*this, *resolver_,
                                   /*parametric_struct_instantiator=*/*this)),
        module_trait_manager_(CreateModuleTraitManager(
            module, import_data, table, trait_deriver, *tracer_)),
        constant_collector_(CreateConstantCollector(
            table_, module_, import_data_, warning_collector_, file_table_,
            /*converter=*/*this, *evaluator_,
            /*parametric_struct_instantiator=*/*this, *tracer_)),
        fast_concretizer_(FastConcretizer::Create(file_table)) {}

  absl::Status ConvertSubtree(
      const AstNode* node, std::optional<const Function*> function,
      std::optional<const ParametricContext*> parametric_context,
      bool filter_param_type_annotations = false) override {
    // Avoid converting a subtree multiple times, as a performance optimization.
    // Evaluation functions convert the `Expr` they are being asked to evaluate
    // in case it is fabricated. For an `Expr` that is actually present in the
    // original AST, this should be a no-op.
    if (!filter_param_type_annotations &&
        !converted_subtrees_[parametric_context].insert(node).second) {
      return absl::OkStatus();
    }

    VLOG(5) << "ConvertSubtree: " << node->ToString()
            << " of module: " << module_.name()
            << " in context: " << ToString(parametric_context);
    if (function.has_value() && IsBuiltin(*function)) {
      // "Converting" a built-in function is unnecessary and fraught, so
      // we skip it.
      return absl::OkStatus();
    }
    if ((!parametric_context.has_value() ||
         (*parametric_context)->is_invocation()) &&
        node->owner() != &module_) {
      VLOG(5) << "Wrong module in ConvertSubtree; delegating to converter for  "
              << node->owner()->name();
      XLS_ASSIGN_OR_RETURN(
          InferenceTableConverter * converter,
          import_data_.GetInferenceTableConverter(node->owner()));
      return converter->ConvertSubtree(node, function, parametric_context,
                                       filter_param_type_annotations);
    }

    // Push the appropriate proc type info onto the stack, if any. If we do
    // this, then this `proc_type_info_frame` variable becomes the owner of the
    // stack frame.
    std::unique_ptr<ProcTypeInfoFrame> proc_type_info_frame;
    if (node->kind() == AstNodeKind::kProc ||
        (node->kind() == AstNodeKind::kFunction &&
         absl::down_cast<const Function*>(node)->IsInProc())) {
      const Proc* proc = node->kind() == AstNodeKind::kProc
                             ? absl::down_cast<const Proc*>(node)
                             : *absl::down_cast<const Function*>(node)->proc();
      if (!proc->IsParametric() && !converted_procs_.insert(proc).second) {
        return absl::OkStatus();
      }
      if (!IsProcAtTopOfTypeInfoStack(proc)) {
        XLS_ASSIGN_OR_RETURN(proc_type_info_frame, PushProcTypeInfo(proc));
      }
    }

    XLS_ASSIGN_OR_RETURN(
        std::vector<const AstNode*> nodes,
        FlattenInTypeOrder(
            import_data_, table_, node,
            /*include_parametric_entities=*/parametric_context.has_value() &&
                (node == function ||
                 (node->parent() != nullptr &&
                  node->parent()->kind() == AstNodeKind::kImpl))));
    for (const AstNode* node : nodes) {
      VLOG(5) << "Next node: " << node->ToString();
      const Invocation* invocation =
          node->kind() == AstNodeKind::kInvocation
              ? absl::down_cast<const Invocation*>(node)
              : nullptr;
      if (invocation != nullptr &&
          !HasSumConstructionBinding(invocation, parametric_context)) {
        XLS_RETURN_IF_ERROR(ConvertInvocation(
            invocation, parametric_context,
            /*short_circuit_if_duplicate=*/!filter_param_type_annotations));
      } else if (node->kind() == AstNodeKind::kProc &&
                 !IsProcAtTopOfTypeInfoStack(
                     absl::down_cast<const Proc*>(node))) {
        // When we encounter a proc root, do a dedicated `ConvertSubtree` call
        // for the proc, targeted to the converter for its owning module. This
        // gets the proc's type info onto the appropriate stack. Note that
        // `ConversionOrderVisitor` treats proc roots as a "break point" and
        // only descends into a proc if it is the root of the subtree.
        InferenceTableConverter* converter = this;
        if (node->owner() != &module_) {
          XLS_ASSIGN_OR_RETURN(
              converter,
              import_data_.GetInferenceTableConverter(node->owner()));
        }
        XLS_RETURN_IF_ERROR(
            converter->ConvertSubtree(node, std::nullopt, parametric_context));
      } else {
        if (node->kind() == AstNodeKind::kConditional &&
            absl::down_cast<const Conditional*>(node)->IsConst()) {
          const auto* conditional = absl::down_cast<const Conditional*>(node);
          absl::StatusOr<bool> evaluated_value = evaluator_->EvaluateBoolOrExpr(
              parametric_context, conditional->test());
          if (!evaluated_value.ok()) {
            return TypeInferenceErrorStatus(
                conditional->span(), /*type=*/nullptr,
                "Unable to evaluate const conditional", file_table_);
          }
          XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(parametric_context));
          ti->NoteConstExpr(conditional->test(),
                            InterpValue::MakeBool(*evaluated_value));
          const AstNode* selected_branch =
              *evaluated_value ? conditional->consequent()
                               : ToExprNode(conditional->alternate());
          XLS_RETURN_IF_ERROR(ConvertSubtree(selected_branch, function,
                                             parametric_context,
                                             filter_param_type_annotations));
        } else if (node->kind() == AstNodeKind::kMatch &&
                   absl::down_cast<const Match*>(node)->IsConst()) {
          const auto* match = absl::down_cast<const Match*>(node);
          XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(parametric_context));
          XLS_ASSIGN_OR_RETURN(uint32_t arm_id,
                               ti->GetArmSelectionResult(match));
          const Expr* selected_arm_expr = match->arms()[arm_id]->expr();
          XLS_RETURN_IF_ERROR(ConvertSubtree(selected_arm_expr, function,
                                             parametric_context,
                                             filter_param_type_annotations));
        }
        XLS_RETURN_IF_ERROR(
            GenerateTypeInfo(parametric_context, node,
                             /*pre_unified_type=*/
                             std::nullopt,
                             filter_param_type_annotations
                                 ? TypeAnnotationFilter::FilterParamTypes()
                                 : TypeAnnotationFilter::None()));
      }
    }
    return absl::OkStatus();
  }

  // Adds the invocation type info for the given parametric invocation to the
  // output type info.
  absl::Status AddInvocationTypeInfo(
      const Invocation* invocation,
      const ParametricContext* parametric_context) {
    VLOG(5) << "Adding invocation type info for "
            << parametric_context->ToString();
    ParametricEnv parent_env;
    const auto& data =
        std::get<ParametricInvocationDetails>(parametric_context->details());

    if (parametric_context->parent_context().has_value()) {
      // Note that if a parametric function `g` is invoked by a default
      // parametric expr for a function `f`, there is a chicken-and-egg problem
      // where we cannot have produced the `ParametricEnv` for `f` at the time
      // we deal with the `g` invocation. However, because such invocations boil
      // down to constants without being converted to IR, we don't care if we
      // properly key the `TypeInfo` for that `g` invocation for access by IR
      // conversion (and v1 does not achieve that either).

      parent_env =
          table_.GetParametricEnv(*parametric_context->parent_context());
    }
    ParametricEnv callee_env = table_.GetParametricEnv(parametric_context);
    VLOG(5) << "Parent env: " << parent_env.ToString();
    VLOG(5) << "Callee env: " << callee_env.ToString();
    CHECK_NE(invocation, nullptr);

    XLS_ASSIGN_OR_RETURN(TypeInfo * parent_ti,
                         GetTypeInfo(parametric_context->parent_context()));
    XLS_RETURN_IF_ERROR(parent_ti->AddInvocationTypeInfo(
        *invocation, data.callee,
        data.caller.has_value() ? *data.caller : nullptr, parent_env,
        callee_env,
        IsBuiltin(data.callee) ? nullptr : parametric_context->type_info()));
    return absl::OkStatus();
  }

  // Make sure binding and parametric match - both values or both types
  absl::Status ValidateParametricsAgainstBindings(
      const std::vector<ParametricBinding*>& formal_bindings,
      const std::vector<ExprOrType>& explicit_parametrics) {
    int i = 0;
    for (ExprOrType parametric : explicit_parametrics) {
      if (i >= formal_bindings.size()) {
        break;
      }
      XLS_RETURN_IF_ERROR(ResolveParametricArgument(*formal_bindings.at(i),
                                                    parametric, table_,
                                                    file_table_)
                              .status());
      i++;
    }
    return absl::OkStatus();
  }

  // Checks whether the callee is either a builtin requiring implicit token or
  // has been noted in type info that it requires implicit token. Notes whether
  // implicit token is required in the caller's root type info.
  absl::Status NoteIfRequiresImplicitToken(
      std::optional<const Function*> caller, const Function* callee_fn,
      Expr* callee) {
    if (!caller.has_value()) {
      return absl::OkStatus();
    }

    // ImplicitToken notation always happens at the `root` level, so the context
    // is not relevant when retrieving type info.
    XLS_ASSIGN_OR_RETURN(TypeInfo * callee_ti, GetTypeInfo(std::nullopt));
    std::optional<bool> callee_noted_requires_token =
        callee_ti->GetRequiresImplicitToken(*callee_fn);
    bool callee_requires_implicit_token =
        (IsBuiltin(callee_fn) && !callee_fn->IsMethod() &&
         !callee_fn->impl().has_value() &&
         GetBuiltinFnRequiresImplicitToken(callee)) ||
        (callee_noted_requires_token.has_value() &&
         *callee_noted_requires_token);
    if (callee_requires_implicit_token) {
      XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(std::nullopt));
      std::optional<bool> already_required =
          ti->GetRequiresImplicitToken(**caller);
      if (!already_required.has_value() || !*already_required) {
        ti->NoteRequiresImplicitToken(**caller, callee_requires_implicit_token);
      }
    }
    return absl::OkStatus();
  }

  // This is invoked when the `TypeAnnotationResolver` is asked to resolve and
  // unify a type variable that has an invocation feeding it. The need for this
  // is due to the fact that `ConvertInvocation` actually adds type annotations
  // to the table after function resolution. If a variable is unified before the
  // invocations feeding it have been converted, the table will not yet contain
  // the type annotations provided by those invocations, so the unification will
  // consider partial information that may not be enough.
  absl::Status TryConvertInvocationForUnification(
      std::optional<const ParametricContext*> caller_context,
      const Invocation* invocation) {
    if (converted_invocations_[caller_context].contains(invocation)) {
      return absl::OkStatus();
    }

    // If the resolver tries to pre-emptively convert an invocation in a struct
    // context, that actually can't be done and should not be necessary. Any
    // invocation, even of an impl member, must have an invocation context or
    // nullopt as the caller.
    // TODO: https://github.com/google/xls/issues/2379 - See if we can prevent
    // these calls further upstream, e.g. via tweaks to populate-table logic.
    if (caller_context.has_value() && !(*caller_context)->is_invocation()) {
      return absl::OkStatus();
    }

    TypeSystemTrace trace = tracer_->TraceConvertInvocation(
        invocation, caller_context,
        /*convert_for_type_variable_unification=*/true);
    XLS_RETURN_IF_ERROR(
        ConvertConstantsReferencedUnder(invocation, caller_context));
    return ConvertInvocation(invocation, caller_context);
  }

  // Returns true if `decl` is a descendant of `root` and is enclosed in a loop
  // (`for`/`const for`) or compile-time branch (`const if`/`const match`) that
  // is itself a descendant of `root`.
  bool IsInDescendantLoopOrConstControlFlow(const AstNode* root,
                                            const AstNode* decl) {
    bool found_loop_or_const_cf = false;
    const AstNode* current = decl->parent();
    while (current != nullptr) {
      if (current == root) {
        return found_loop_or_const_cf;
      }
      if (current->kind() == AstNodeKind::kConstFor ||
          current->kind() == AstNodeKind::kFor ||
          (current->kind() == AstNodeKind::kConditional &&
           absl::down_cast<const Conditional*>(current)->IsConst()) ||
          (current->kind() == AstNodeKind::kMatch &&
           absl::down_cast<const Match*>(current)->IsConst())) {
        found_loop_or_const_cf = true;
      }
      current = current->parent();
    }
    return false;
  }

  // Converts the constants that are referenced under `node`. This is done only
  // as part of `TryConvertInvocationForUnification`.
  //
  // Certain expression types, that may be function arguments, require constexpr
  // values noted ahead of time. In this example:
  //   const bar = u32:5;
  //   foo(baz[bar:])
  //
  // the constexpr value for `bar` must be noted by the time we convert the
  // slice expression, and therefore if we are converting the whole `foo(...)`
  // subtree out of AST order to unify a type variable, we will have a problem.
  // Note that the problem would not arise with simply `foo(bar)`, because the
  // constexpr value of `bar` would then be irrelevant to deciding any
  // expression type involved.
  //
  // To handle such cases, the logic here pre-converts constant definitions that
  // an invocation depends on, which do not already have constexpr values noted.
  absl::Status ConvertConstantsReferencedUnder(
      const AstNode* node,
      std::optional<const ParametricContext*> parametric_context) {
    if (!converted_constants_referenced_under_[parametric_context]
             .insert(node)
             .second) {
      return absl::OkStatus();
    }
    std::vector<std::pair<const NameRef*, const NameDef*>> references;
    XLS_ASSIGN_OR_RETURN(references,
                         CollectReferencedUnder(node, /*want_types=*/true));
    XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(parametric_context));
    for (const auto& [name_ref, name_def] : references) {
      // Avoid the callee node, because its conversion is done explicitly upon
      // function resolution during the conversion of the invocation, and we
      // cannot correctly do it separately. We also leave the name ref alone,
      // and only convert the definer of the referenced name. As in general with
      // function arguments, the name ref may depend on parametric inference for
      // the invocation, and therefore its conversion can't be done up front
      // (nor does it need to be).
      if (node->kind() == AstNodeKind::kInvocation &&
          absl::down_cast<const Invocation*>(node)->callee() == name_ref) {
        continue;
      }

      // If the name already has a constexpr value, it will not pose a problem.
      if (ti->GetConstExprOption(name_def).has_value()) {
        continue;
      }

      // Dig up the actual declaration, e.g. the `let x = ...;` node for a node
      // like the `x` under that.
      const AstNode* decl = name_def->parent();
      while (decl != nullptr && decl->kind() == AstNodeKind::kTuplePattern &&
             decl->parent() != nullptr) {
        decl = decl->parent();
      }

      // Recursively convert that declaration's deps and itself, but exclude it
      // if it is inside a `const for`, `const if`, or `const match` that is a
      // descendant of `node`. Converting such declarations is unnecessary, and
      // cannot be done before loop unrolling or compile-time branch selection.
      if (decl != nullptr && (decl->kind() == AstNodeKind::kConstantDef ||
                              decl->kind() == AstNodeKind::kLet)) {
        // If `decl` already has a converted `Type` in `ti`, any constexpr value
        // it can produce has already been evaluated and noted (for
        // non-constexpr `let` bindings, `GetConstExprOption` remains `nullopt`
        // even after conversion). Note that `converted_subtrees_` only records
        // root nodes passed directly to `ConvertSubtree`, not individual
        // `let`/`const` declarations flattened during conversion of an
        // enclosing function or module; `ti->GetItem(decl)` covers both cases.
        if (ti->GetItem(decl).has_value()) {
          continue;
        }
        if (!IsInDescendantLoopOrConstControlFlow(node, decl)) {
          XLS_RETURN_IF_ERROR(
              ConvertConstantsReferencedUnder(decl, parametric_context));
          XLS_RETURN_IF_ERROR(
              ConvertSubtree(decl, std::nullopt, parametric_context));
        }
      }
    }

    return absl::OkStatus();
  }

  // Converts the type info for the given invocation node and its argument
  // nodes. This involves resolving the callee function and applying the formal
  // types of the arguments to the actual arguments in the inference table.
  absl::Status ConvertInvocation(
      const Invocation* invocation,
      std::optional<const ParametricContext*> caller_context,
      bool short_circuit_if_duplicate = true, bool convert_callee = true) {
    // Short-circuit re-processing the same invocation, except for map()
    // invocations, whose unusual parametric resolution makes this problematic.
    if (short_circuit_if_duplicate &&
        !converted_invocations_[caller_context].insert(invocation).second &&
        !IsMapInvocation(invocation)) {
      return absl::OkStatus();
    }

    TypeSystemTrace trace = tracer_->TraceConvertInvocation(
        invocation, caller_context,
        /*convert_for_type_variable_unification=*/std::nullopt);

    std::optional<const Function*> caller = GetContainingFunction(invocation);
    VLOG(5) << "Converting invocation: " << invocation->callee()->ToString()
            << " with module: " << invocation->callee()->owner()->name()
            << " in module: " << module_.name()
            << " in context: " << ToString(caller_context);
    XLS_ASSIGN_OR_RETURN(
        const FunctionAndTargetObject function_and_target_object,
        function_resolver_->ResolveFunction(invocation->callee(), caller,
                                            caller_context));
    table_.SetCalleeInCallerContext(invocation, caller_context,
                                    function_and_target_object.function);

    const Function* function = function_and_target_object.function;
    if (function->IsMethod() &&
        !function_and_target_object.target_object.has_value()) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute(
              "Instance method `$0` must be called on a target object.",
              function->identifier()),
          file_table_);
    }
    if (caller.has_value() && function == *caller) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute("Recursion of function `$0` detected -- recursion "
                           "is currently unsupported.",
                           function->identifier()),
          file_table_);
    }

    XLS_RETURN_IF_ERROR(ValidateSpawnContext(invocation, function, caller));

    // Come up with the actual args by merging the possible target object
    // (`some_struct` in the case of `some_struct.foo(args)`), with the vector
    // of explicit actual args.
    std::vector<const Expr*> actual_args;
    if (function_and_target_object.target_object.has_value()) {
      actual_args.push_back(*function_and_target_object.target_object);
    }
    absl::c_copy(invocation->args(), std::back_inserter(actual_args));

    // Colon refs to types can be masquerading as value `Expr`s in the
    // arguments. We need to error if there are any of these.
    for (const Expr* arg : actual_args) {
      if (arg->kind() == AstNodeKind::kColonRef &&
          IsColonRefWithTypeTarget(table_, arg)) {
        return TypeInferenceErrorStatus(
            arg->span(), nullptr, "Cannot pass a type as a function argument.",
            file_table_);
      }
    }

    for (const Param* param : function->params()) {
      if (param->type_annotation()->IsAnnotation<FunctionTypeAnnotation>()) {
        table_.MarkHasFunctionalArgs(invocation);
        break;
      }
    }

    // Note that functions in procs are treated as if they are parametric (as in
    // v1), because there needs to be a `TypeInfo` with separate const-exprs per
    // instantiation of a proc. The same holds for trait-derived impl functions,
    // which may be specialized to a particular concrete type of the struct.
    if (!function->IsParametric() && !function->IsInProc() &&
        !(function->IsCompilerDerived() && function->impl().has_value()) &&
        !function->IsFunctionOnParametricStruct()) {
      return ConvertNonParametricInvocation(invocation, caller_context,
                                            function_and_target_object, caller,
                                            actual_args);
    }

    return ConvertParametricInvocation(invocation, caller_context,
                                       function_and_target_object, caller,
                                       actual_args, convert_callee);
  }

  absl::Status ConvertNonParametricInvocation(
      const Invocation* invocation,
      std::optional<const ParametricContext*> caller_context,
      const FunctionAndTargetObject function_and_target_object,
      std::optional<const Function*> caller,
      std::vector<const Expr*> actual_args) {
    std::optional<std::string_view> builtin =
        GetBuiltinFnName(invocation->callee());
    const Function* function = function_and_target_object.function;
    if (builtin.has_value() || function->owner() != &module_) {
      const FunctionTypeAnnotation* ft_annotation =
          CreateFunctionTypeAnnotation(module_, *function);
      if (builtin.has_value() && builtin == "join") {
        ft_annotation =
            ExpandVarargs(module_, ft_annotation, actual_args.size());
      }
      table_.SetAnnotationFlag(ft_annotation,
                               TypeInferenceFlag::kFormalFunctionType);
      std::optional<const NameRef*> callee_var =
          table_.GetTypeVariable(invocation->callee());
      XLS_RET_CHECK(callee_var.has_value());
      XLS_RETURN_IF_ERROR(
          table_.AddTypeAnnotationToVariableForParametricContext(
              caller_context, *callee_var, ft_annotation));
    }

    XLS_RETURN_IF_ERROR(GenerateTypeInfo(caller_context, invocation->callee()));
    // For non-parametric functions, the formal argument types can be taken at
    // face value. Apply them to the actual arguments, convert them, and
    // convert the invocation itself. We use the unified signature rather than
    // the `Function` object for this, because the `Function` may have struct
    // parametrics in it which are outside their domain here, and the unified
    // signature will not.
    XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> signature,
                         resolver_->ResolveAndUnifyTypeAnnotationsForNode(
                             caller_context, invocation->callee()));
    XLS_RET_CHECK(signature.has_value());
    const auto* function_type =
        (*signature)->AsAnnotation<FunctionTypeAnnotation>();
    XLS_RETURN_IF_ERROR(table_.AddTypeAnnotationToVariableForParametricContext(
        caller_context, *table_.GetTypeVariable(invocation),
        function_type->return_type()));
    XLS_RETURN_IF_ERROR(AddAnnotationsAndConvertParameters(
        function_type, actual_args, caller_context, caller));
    XLS_RETURN_IF_ERROR(
        AddFunctionalArgumentTypes(invocation, function_type->param_types(),
                                   actual_args, caller, caller_context));

    // All invocations need to be recorded in `TypeInfo`. For most
    // non-parametric callees, this is simple; the identity of the callee
    // `Function` object cannot even depend on generics in the caller. The
    // exception is impl functions; a caller with a generic parametric can use
    // that to dispatch the same invocation to different possible impls.
    XLS_ASSIGN_OR_RETURN(TypeInfo * caller_ti, GetTypeInfo(caller_context));
    if (caller_context.has_value() && (*caller_context)->is_invocation() &&
        function_and_target_object.target_object.has_value()) {
      auto& caller_details =
          std::get<ParametricInvocationDetails>((*caller_context)->details());
      XLS_RETURN_IF_ERROR(caller_ti->AddInvocationTypeInfo(
          *invocation, function, caller_details.callee,
          table_.GetParametricEnv(caller_context), ParametricEnv{}, caller_ti));
    } else {
      XLS_RETURN_IF_ERROR(caller_ti->AddInvocation(
          *invocation, function, caller.has_value() ? *caller : nullptr,
          caller_ti));
    }

    if (invocation->originating_invocation().has_value()) {
      XLS_RETURN_IF_ERROR(caller_ti->AddInvocation(
          **invocation->originating_invocation(), function,
          caller.has_value() ? *caller : nullptr, caller_ti));
    }
    XLS_RETURN_IF_ERROR(NoteIfRequiresImplicitToken(
        caller, function_and_target_object.function, invocation->callee()));
    return GenerateTypeInfo(caller_context, invocation,
                            function_type->return_type());
  }

  struct ParametricFunctionSignature {
    bool canonicalized;
    const FunctionTypeAnnotation* parametric_free_function_type;
  };

  // Canonicalizes `invocation_context` with `env`, populates any enclosing
  // parametric impl generic/alias bindings, and resolves the
  // `parametric_free_function_type` for `function_and_target_object`.
  absl::StatusOr<ParametricFunctionSignature>
  ResolveParametricFunctionSignature(
      const FunctionAndTargetObject& function_and_target_object,
      ParametricContext* invocation_context, ParametricEnv env,
      std::optional<const Function*> caller,
      std::optional<const ParametricContext*> caller_context,
      std::optional<const AstNode*> context_node) {
    const Function* function = function_and_target_object.function;
    const bool canonicalized = table_.MapToCanonicalInvocationTypeInfo(
        invocation_context, std::move(env));

    // Set a parametric-free RHS for each struct/proc generic type parameter
    // and impl type alias in the invocation context.
    if (function->impl().has_value() && (*function->impl())->IsParametric()) {
      XLS_ASSIGN_OR_RETURN(
          std::optional<StructOrProcRef> struct_or_proc_ref,
          GetStructOrProcRef((*function->impl())->struct_ref(), import_data_));
      XLS_RET_CHECK(struct_or_proc_ref.has_value());
      for (const ParametricBinding* binding :
           struct_or_proc_ref->def->parametric_bindings()) {
        if (binding->type_annotation()->IsAnnotation<GenericTypeAnnotation>()) {
          XLS_ASSIGN_OR_RETURN(
              const TypeAnnotation* generic_type,
              table_.GetGenericType(
                  function_and_target_object.target_struct_context,
                  binding->name_def()));
          XLS_RETURN_IF_ERROR(
              table_.AddTypeAnnotationToVariableForParametricContext(
                  invocation_context, binding, generic_type));
        }
      }
      for (const TypeAlias* alias : (*function->impl())->GetTypeAliases()) {
        const NameRef* variable = *table_.GetTypeVariable(alias);
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* actual_alias_type,
            GetParametricFreeStructMemberType(
                function_and_target_object.target_struct_context,
                *struct_or_proc_ref, &alias->type_annotation()));
        VLOG(5) << "Alias `" << alias->ToString()
                << "` has parametric-free type `"
                << actual_alias_type->ToString()
                << "` for context: " << ToString(invocation_context);
        XLS_RETURN_IF_ERROR(
            table_.AddTypeAnnotationToVariableForParametricContext(
                invocation_context, variable, actual_alias_type));
      }
    }

    const FunctionTypeAnnotation* parametric_free_function_type = nullptr;
    if (canonicalized) {
      parametric_free_function_type =
          std::get<ParametricInvocationDetails>(invocation_context->details())
              .parametric_free_function_type;
    } else {
      // Apply the parametric-free formal types to the arguments and convert
      // them.
      absl::flat_hash_map<const NameDef*, ExprOrType> value_exprs;
      XLS_ASSIGN_OR_RETURN(value_exprs,
                           table_.GetParametricValueExprs(invocation_context));
      if (function_and_target_object.target_struct_context.has_value()) {
        absl::flat_hash_map<const NameDef*, ExprOrType>
            parametrics_and_constants;
        XLS_ASSIGN_OR_RETURN(
            parametrics_and_constants,
            GetStructParametricAndConstantMap(
                *function_and_target_object.target_struct_context));
        value_exprs.merge(parametrics_and_constants);
      }
      parametric_free_function_type =
          CreateFunctionTypeAnnotation(module_, *function);
      const FunctionTypeAnnotation* original_function_type =
          parametric_free_function_type;
      XLS_ASSIGN_OR_RETURN(
          const TypeAnnotation* parametric_free_type,
          GetParametricFreeType(parametric_free_function_type, value_exprs,
                                invocation_context->self_type(),
                                /*clone_if_no_parametrics=*/true));
      table_.SetAnnotationFlag(parametric_free_type,
                               TypeInferenceFlag::kFormalFunctionType);
      XLS_RETURN_IF_ERROR(
          ConvertSubtree(parametric_free_type, caller, caller_context));

      XLS_ASSIGN_OR_RETURN(
          parametric_free_type,
          resolver_->ResolveIndirectTypeAnnotations(
              invocation_context, context_node, parametric_free_type,
              TypeAnnotationFilter::None()));

      // In the case of a lambda function with an implicit return, we need to
      // resolve the return type from the function body before proceeding.
      if (function->tag() == FunctionTag::kGeneratedFromLambda) {
        XLS_ASSIGN_OR_RETURN(
            parametric_free_type,
            ResolveImplicitReturnFromBody(
                original_function_type, parametric_free_type,
                function_and_target_object.target_struct_context, function,
                invocation_context));
      }

      // In a context such as a parametric proc, where parametric-dependent type
      // aliases may be used in a function signature, the resolution of indirect
      // annotations in the signature may introduce parametrics, which we also
      // want to get rid of. For example, `(value_t) -> value_t` is overtly
      // parametric-free but could resolve to `(uN[N]) -> uN[N]` if `value_t` is
      // a parametric proc-level alias. We then need to replace the resulting
      // `N`s.
      XLS_ASSIGN_OR_RETURN(
          parametric_free_type,
          GetParametricFreeType(parametric_free_type, value_exprs,
                                invocation_context->self_type(),
                                /*clone_if_no_parametrics=*/false));

      parametric_free_function_type =
          absl::down_cast<const FunctionTypeAnnotation*>(parametric_free_type);
      table_.SetAnnotationFlag(parametric_free_function_type,
                               TypeInferenceFlag::kFormalFunctionType);
      invocation_context->SetParametricFreeFunctionType(
          parametric_free_function_type);
    }

    return ParametricFunctionSignature{
        .canonicalized = canonicalized,
        .parametric_free_function_type = parametric_free_function_type};
  }

  // Converts the body of `function` in `invocation_context` and populates its
  // enclosing struct/member types when not already canonicalized.
  absl::Status ConvertParametricFunctionBody(
      const Function* function, ParametricContext* invocation_context,
      bool canonicalized) {
    if (canonicalized) {
      return absl::OkStatus();
    }
    XLS_RETURN_IF_ERROR(ConvertSubtree(function, function, invocation_context));

    // The type of the enclosing struct, if any, must also be reachable from the
    // TI of the function.
    XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> struct_def,
                         GetStructOrProcDef(function, import_data_));
    if (struct_def.has_value()) {
      XLS_RETURN_IF_ERROR(GenerateStructAndMemberTypes(
          *struct_def, invocation_context, invocation_context->type_info()));
    }
    return absl::OkStatus();
  }

  absl::Status ConvertParametricInvocation(
      const Invocation* invocation,
      std::optional<const ParametricContext*> caller_context,
      const FunctionAndTargetObject function_and_target_object,
      std::optional<const Function*> caller,
      std::vector<const Expr*> actual_args, bool convert_callee) {
    const Function* function = function_and_target_object.function;
    XLS_RETURN_IF_ERROR(ValidateParametricsAgainstBindings(
        function->parametric_bindings(), invocation->explicit_parametrics()));

    // If we get here, we are dealing with a parametric function. First let's
    // make sure a valid number of parametrics and regular arguments are being
    // passed in.
    if (invocation->explicit_parametrics().size() >
        function->parametric_bindings().size()) {
      return ArgCountMismatchErrorStatus(
          invocation->span(),
          absl::Substitute(
              "Too many parametric values supplied; limit: $0 given: $1",
              function->parametric_bindings().size(),
              invocation->explicit_parametrics().size()),
          file_table_);
    }
    const int formal_param_count_without_self =
        (function->params().size() - (function->IsMethod() ? 1 : 0));
    if (invocation->args().size() != formal_param_count_without_self) {
      // Note that the eventual unification of the signature would also catch
      // this, but this redundant check ensures that an arg count mismatch error
      // takes precedence over "could not infer parametric: N" errors that are
      // caused by too few regular args.
      return ArgCountMismatchErrorStatus(
          invocation->span(),
          absl::Substitute("Expected $0 argument(s) but got $1.",
                           formal_param_count_without_self,
                           invocation->args().size()),
          file_table_);
    }
    std::optional<const ParametricContext*> nearest_parent_context =
        function_and_target_object.target_struct_context.has_value()
            ? function_and_target_object.target_struct_context
            : caller_context;

    // The parametric invocation now gets its own data structure set up in both
    // the `InferenceTable` and the `TypeInfo` hierarchy.
    XLS_ASSIGN_OR_RETURN(TypeInfo * base_type_info,
                         GetTypeInfo(nearest_parent_context));
    XLS_ASSIGN_OR_RETURN(
        TypeInfo * invocation_type_info,
        import_data_.type_info_owner().New(
            file_table_,
            CreateInvocationTypeInfoName(function, nearest_parent_context),
            base_type_info));

    std::optional<const StructDefBase*> target_struct = std::nullopt;
    if (function_and_target_object.target_struct_context.has_value()) {
      target_struct =
          (*function_and_target_object.target_struct_context)->target_struct();
    }
    XLS_ASSIGN_OR_RETURN(ParametricContext * invocation_context,
                         table_.AddParametricInvocation(
                             *invocation, *function, caller, caller_context,
                             function_and_target_object.target_object_type,
                             invocation_type_info, target_struct));
    VLOG(5) << "ConvertInvocation for: " << invocation->ToString()
            << " for module: " << module_.name()
            << " with invocation_type_info of module "
            << function->owner()->name()
            << " in invocation (parametric) context: "
            << ToString(invocation_context);

    // Assign the formal parametric types to the actual explicit parametric
    // arguments, now that we know the formal types.
    const std::vector<ParametricBinding*>& bindings =
        function->parametric_bindings();
    const std::vector<ExprOrType>& explicit_parametrics =
        invocation->explicit_parametrics();
    for (int i = 0; i < explicit_parametrics.size(); i++) {
      ExprOrType explicit_parametric = explicit_parametrics[i];
      const ParametricBinding* formal_parametric = bindings[i];
      if (std::holds_alternative<Expr*>(explicit_parametric) &&
          !IsColonRefWithTypeTarget(table_,
                                    std::get<Expr*>(explicit_parametric))) {
        const Expr* parametric_value_expr =
            std::get<Expr*>(explicit_parametric);
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            parametric_value_expr, formal_parametric->type_annotation()));
      }
    }

    // Convert the explicit parametrics that are being passed.
    for (ExprOrType explicit_parametric : invocation->explicit_parametrics()) {
      XLS_RETURN_IF_ERROR(ConvertSubtree(ToAstNode(explicit_parametric), caller,
                                         caller_context));
    }

    // Figure out any implicit parametrics and generate the `ParametricEnv`.
    XLS_ASSIGN_OR_RETURN(ParametricEnv env,
                         GenerateParametricFunctionEnv(
                             function_and_target_object.target_struct_context,
                             invocation_context, invocation));

    // For an instance method call like `some_object.parametric_fn(args)`, type
    // checking will annotate the callee node, `some_object.parametric_fn` as
    // `MemberType(TVTA(some_object_var), "parametric_fn")`. This means the
    // expansion of the `MemberTypeAnnotation` may have function parametrics in
    // it, e.g.`(uN[N]) -> uN[N]`. Such an annotation is disruptive to
    // unification. An annotation like this will not be present for free
    // functions. It is extra work done by type checking because it can't tell
    // it's dealing with a parametric instance method. So we scrub these from
    // the table here, and the next step is to replace them with usable,
    // parametric-free types.
    const NameRef* callee_variable = nullptr;
    if (convert_callee) {
      callee_variable = *table_.GetTypeVariable(invocation->callee());
      if (function->IsParametric()) {
        XLS_RETURN_IF_ERROR(table_.RemoveTypeAnnotationsFromTypeVariable(
            callee_variable, [](const TypeAnnotation* annotation) {
              return annotation->IsAnnotation<MemberTypeAnnotation>();
            }));
      }
    }

    XLS_ASSIGN_OR_RETURN(
        ParametricFunctionSignature signature,
        ResolveParametricFunctionSignature(function_and_target_object,
                                           invocation_context, std::move(env),
                                           caller, caller_context, invocation));
    const FunctionTypeAnnotation* parametric_free_function_type =
        signature.parametric_free_function_type;

    // Skip adding type info for `map` invocations because the invocation type
    // info expected by IR conversion is that for the passed in mapper function,
    // which is generated by `CreateMapperFunctionType`.
    if (!IsMapInvocation(invocation)) {
      XLS_RETURN_IF_ERROR(
          AddInvocationTypeInfo(invocation, invocation_context));
      if (invocation->originating_invocation().has_value()) {
        XLS_RETURN_IF_ERROR(AddInvocationTypeInfo(
            *invocation->originating_invocation(), invocation_context));
      }
    }

    if (convert_callee) {
      XLS_RET_CHECK(callee_variable != nullptr);
      XLS_RETURN_IF_ERROR(
          table_.AddTypeAnnotationToVariableForParametricContext(
              caller_context, callee_variable, parametric_free_function_type));
    }

    XLS_RETURN_IF_ERROR(table_.AddTypeAnnotationToVariableForParametricContext(
        caller_context, *table_.GetTypeVariable(invocation),
        parametric_free_function_type->return_type()));

    // Note that the callee node does not need type info if it is a non-impl
    // proc function, and generating it would be complicated due to the possible
    // use of proc-level parametrics. Unlike with impl-style member functions,
    // we don't have a target struct context for the proc.
    if (convert_callee && !function->IsInProc()) {
      XLS_RETURN_IF_ERROR(
          GenerateTypeInfo(caller_context, invocation->callee()));
    }

    XLS_RETURN_IF_ERROR(AddAnnotationsAndConvertParameters(
        parametric_free_function_type, actual_args, caller_context, caller));

    XLS_RETURN_IF_ERROR(ConvertParametricFunctionBody(
        function, invocation_context, signature.canonicalized));
    XLS_RETURN_IF_ERROR(AddFunctionalArgumentTypes(
        invocation, parametric_free_function_type->param_types(), actual_args,
        caller, caller_context));

    if (convert_callee) {
      XLS_RETURN_IF_ERROR(NoteIfRequiresImplicitToken(
          caller, function_and_target_object.function, invocation->callee()));
    }

    XLS_RETURN_IF_ERROR(GenerateTypeInfo(caller_context, invocation));

    if (function->tag() == FunctionTag::kProcNext) {
      // Part of the `TypeInfo` contract is that we need to populate `SpawnData`
      // for any proc next invocation in a spawn.
      XLS_ASSIGN_OR_RETURN(TypeInfo * callee_root_type_info,
                           import_data_.GetRootTypeInfo());
      XLS_RET_CHECK(invocation->parent() != nullptr);
      XLS_RET_CHECK_EQ(invocation->parent()->kind(), AstNodeKind::kSpawn);
      // The parser should rig the init() result up as an argument passed in the
      // next() invocation.
      XLS_RET_CHECK_GE(invocation->args().size(), 1);
      Invocation* config_invocation =
          absl::down_cast<Spawn*>(invocation->parent())->config();
      ParametricEnv caller_env = table_.GetParametricEnv(caller_context);
      ParametricEnv callee_env = table_.GetParametricEnv(invocation_context);
      std::optional<TypeInfo*> config_ti =
          base_type_info_->GetInvocationTypeInfo(config_invocation, caller_env);
      XLS_RET_CHECK(config_ti.has_value());
      XLS_ASSIGN_OR_RETURN(TypeInfo * actual_arg_ti,
                           GetTypeInfo(caller_context));
      XLS_ASSIGN_OR_RETURN(InterpValue init_value,
                           actual_arg_ti->GetConstExpr(invocation->args()[0]));
      XLS_RETURN_IF_ERROR(callee_root_type_info->AddSpawn(
          *function->proc(), std::move(callee_env), IsTestFn(*caller),
          config_invocation, invocation, *config_ti, invocation_type_info,
          init_value));
    }

    XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> struct_def,
                         GetStructOrProcDef(function, import_data_));
    // If we have just converted the constructor of some parametric ProcDef, we
    // should also convert next(), because it will not be automatically
    // traversed. To do this, we create a synthetic invocation of next(). The
    // next() invocation AST is the same for any parametrics of the proc, so we
    // only create that AST once, but we convert it for every parametric use of
    // the proc.
    if (struct_def.has_value() &&
        (*struct_def)->kind() == AstNodeKind::kProcDef &&
        (*struct_def)->IsParametric()) {
      XLS_ASSIGN_OR_RETURN(
          std::unique_ptr<Type> function_type,
          Concretize(parametric_free_function_type,
                     function_and_target_object.target_struct_context));
      if (IsProcConstructor(function,
                            absl::down_cast<const ProcDef*>(*struct_def),
                            function_type->AsFunction())) {
        ParametricEnv env;
        XLS_RET_CHECK(
            function_and_target_object.target_struct_context.has_value() &&
            (*function_and_target_object.target_struct_context)->is_struct());
        env = table_.GetParametricEnv(
            function_and_target_object.target_struct_context);

        const std::optional<ImplMember> next_member =
            (*(*struct_def)->impl())->GetMember("next");
        XLS_RET_CHECK(next_member.has_value());
        XLS_RET_CHECK(std::holds_alternative<Function*>(*next_member));
        XLS_ASSIGN_OR_RETURN(const Invocation* next_invocation,
                             GetOrCreateProcDefNextInvocation(
                                 absl::down_cast<const ProcDef*>(*struct_def),
                                 env, const_cast<Invocation*>(invocation),
                                 parametric_free_function_type->return_type()));

        // Note: the callee of the synthetic next invocation is a throw-away
        // clone of the constructor invocation, so we just ignore that when
        // converting next().
        XLS_RETURN_IF_ERROR(ConvertInvocation(
            next_invocation, caller_context,
            /*short_circuit_if_duplicate=*/true, /*convert_callee=*/false));
      }
    }

    return absl::OkStatus();
  }

  absl::Status GenerateStructAndMemberTypes(
      const StructDefBase* struct_def, const ParametricContext* dest_context,
      TypeInfo* dest_type_info) {
    XLS_RET_CHECK(dest_context->self_type().has_value());
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> concrete_self_type,
                         Concretize(*dest_context->self_type(), dest_context));
    VLOG(6) << "Concrete self type: " << concrete_self_type->ToString();
    auto meta_self_type =
        std::make_unique<MetaType>(std::move(concrete_self_type));
    dest_type_info->SetItem(struct_def, *meta_self_type);

    XLS_ASSIGN_OR_RETURN(
        (absl::flat_hash_map<const NameDef*, ExprOrType> value_exprs),
        table_.GetParametricValueExprs(dest_context));

    for (const StructMemberNode* member : struct_def->members()) {
      XLS_ASSIGN_OR_RETURN(const TypeAnnotation* member_type,
                           GetParametricFreeType(member->type(), value_exprs,
                                                 *dest_context->self_type()));
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> concrete_member_type,
                           Concretize(member_type, dest_context));
      VLOG(6) << "Concrete member type for `" << member->ToString()
              << "` is: " << concrete_member_type->ToString();
      dest_type_info->SetItem(member, *concrete_member_type);
      dest_type_info->SetItem(
          member->type(),
          std::make_unique<MetaType>(std::move(concrete_member_type)));
      if (IsIoObjectAnnotation(member->type())) {
        const TypeAnnotation* orig_payload = std::get<TypeAnnotation*>(
            GetInnermostElementType(member->type())
                ->AsAnnotation<TypeRefTypeAnnotation>()
                ->parametrics()[0]);
        XLS_ASSIGN_OR_RETURN(const TypeAnnotation* resolved_payload,
                             GetParametricFreeType(orig_payload, value_exprs,
                                                   *dest_context->self_type()));
        XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> concrete_payload_type,
                             Concretize(resolved_payload, dest_context));
        dest_type_info->SetItem(
            orig_payload,
            std::make_unique<MetaType>(std::move(concrete_payload_type)));
      }
    }

    return absl::OkStatus();
  }

  absl::Status AddAnnotationsAndConvertParameters(
      const FunctionTypeAnnotation* function_type,
      const std::vector<const Expr*>& actual_args,
      std::optional<const ParametricContext*> caller_context,
      std::optional<const Function*> caller) {
    for (int i = 0; i < function_type->param_types().size(); i++) {
      const TypeAnnotation* formal_type = function_type->param_types()[i];
      if (formal_type->IsAnnotation<FunctionTypeAnnotation>()) {
        continue;
      }
      const Expr* actual_param = actual_args[i];
      XLS_RETURN_IF_ERROR(
          table_.AddTypeAnnotationToVariableForParametricContext(
              caller_context, *table_.GetTypeVariable(actual_param),
              formal_type));
      TypeSystemTrace arg_trace =
          tracer_->TraceConvertActualArgument(actual_param);
      XLS_RETURN_IF_ERROR(ConvertSubtree(actual_param, caller, caller_context));
    }
    return absl::OkStatus();
  }

  // For an invocation of a user-defined function with function-typed params
  // (e.g. `apply(f: fn(u32) -> u32, x: u32)`), constrains the type variable of
  // each function-typed actual arg in `actual_args` to the corresponding formal
  // `FunctionTypeAnnotation` in `param_types`, so that a passed-in function
  // whose signature does not match the param type is flagged.  Non-functional
  // args are handled separately by `AddAnnotationsAndConvertParameters`.
  absl::Status AddFunctionalArgumentTypes(
      const Invocation* outer_invocation,
      const std::vector<const TypeAnnotation*>& param_types,
      const std::vector<const Expr*>& actual_args,
      std::optional<const Function*> caller,
      std::optional<const ParametricContext*> caller_context) {
    if (IsMapInvocation(outer_invocation) ||
        !table_.HasFunctionalArgs(outer_invocation)) {
      return absl::OkStatus();
    }
    for (int i = 0; i < actual_args.size(); ++i) {
      if (!param_types[i]->IsAnnotation<FunctionTypeAnnotation>()) {
        continue;
      }
      const auto* formal_fta =
          param_types[i]->AsAnnotation<FunctionTypeAnnotation>();
      XLS_RETURN_IF_ERROR(
          table_.AddTypeAnnotationToVariableForParametricContext(
              caller_context, *table_.GetTypeVariable(actual_args[i]),
              formal_fta));
      XLS_ASSIGN_OR_RETURN(const FunctionAndTargetObject arg_fn_and_target,
                           function_resolver_->ResolveFunction(
                               actual_args[i], caller, caller_context));

      // For lambdas, there may be an implicit return type, so mark the return
      // type from the function in the table for the lambda return.
      if (arg_fn_and_target.function->tag() ==
          FunctionTag::kGeneratedFromLambda) {
        const Function* lambda_fn = arg_fn_and_target.function;
        std::optional<const ParametricContext*> lambda_context =
            arg_fn_and_target.target_struct_context.has_value()
                ? arg_fn_and_target.target_struct_context
                : caller_context;
        if (lambda_fn->return_type() != nullptr &&
            lambda_fn->return_type()
                ->IsAnnotation<TypeVariableTypeAnnotation>()) {
          const auto* ret_tvta =
              lambda_fn->return_type()
                  ->AsAnnotation<TypeVariableTypeAnnotation>();
          XLS_RETURN_IF_ERROR(
              table_.AddTypeAnnotationToVariableForParametricContext(
                  lambda_context, ret_tvta->type_variable(),
                  GetReturnType(module_, *formal_fta)));
        }
      }
      XLS_RETURN_IF_ERROR(
          ConvertSubtree(actual_args[i], caller, caller_context));
    }

    return absl::OkStatus();
  }

  // Generates a name for a `TypeInfo` object to be used for an invocation of
  // `f`.
  std::string CreateInvocationTypeInfoName(
      const Function* f,
      std::optional<const ParametricContext*> nearest_parent_context) {
    if (f->impl().has_value()) {
      // Name struct TI's more verbosely if VLOG is on at least level 3. In
      // optimized use, it's not worth spending time on this.
      if (VLOG_IS_ON(3) && nearest_parent_context.has_value() &&
          (*nearest_parent_context)->is_struct()) {
        return absl::Substitute(
            "invocation_of_$0<$1>::$2", (*f->impl())->struct_ref()->ToString(),
            table_.GetParametricEnv(nearest_parent_context).ToString(),
            f->identifier());
      }
      return absl::Substitute("invocation_of_$0::$1",
                              (*f->impl())->struct_ref()->ToString(),
                              f->identifier());
    }
    return absl::StrCat("invocation_of_", f->identifier());
  }

  // Gets the output `TypeInfo` corresponding to the given
  // `parametric_context`, which may be `nullopt`, in which case it returns
  // the base type info. If the proposed type info doesn't belong to the
  // provided module, its root type info is returned.
  absl::StatusOr<TypeInfo*> GetTypeInfo(
      std::optional<const ParametricContext*> parametric_context) override {
    if (parametric_context.has_value()) {
      return (*parametric_context)->type_info();
    }
    if (!proc_type_info_stack_.empty()) {
      return proc_type_info_stack_.top()->type_info();
    }
    return import_data_.GetRootTypeInfo();
  }

  bool IsProcAtTopOfTypeInfoStack(const Proc* proc) {
    return !proc_type_info_stack_.empty() &&
           proc_type_info_stack_.top()->proc() == proc;
  }

  absl::StatusOr<std::unique_ptr<ProcTypeInfoFrame>> PushProcTypeInfo(
      const Proc* proc) {
    XLS_ASSIGN_OR_RETURN(TypeInfo * base_type_info_for_proc_module,
                         import_data_.GetRootTypeInfo());
    absl::StatusOr<TypeInfo*> ti =
        base_type_info_for_proc_module->GetTopLevelProcTypeInfo(proc);
    if (!ti.ok()) {
      XLS_ASSIGN_OR_RETURN(
          ti, import_data_.type_info_owner().New(
                  file_table_, absl::StrCat("proc_", proc->identifier()),
                  base_type_info_for_proc_module));
      XLS_RETURN_IF_ERROR(
          base_type_info_for_proc_module->SetTopLevelProcTypeInfo(proc, *ti));
    }
    return ProcTypeInfoFrame::Push(&proc_type_info_stack_, proc, *ti);
  }

  // Generates type info for one node.
  absl::Status GenerateTypeInfo(
      std::optional<const ParametricContext*> parametric_context,
      const AstNode* node,
      std::optional<const TypeAnnotation*> pre_unified_type = std::nullopt,
      TypeAnnotationFilter type_annotation_filter =
          TypeAnnotationFilter::None()) {
    if (node->kind() == AstNodeKind::kModule ||
        node->kind() == AstNodeKind::kTypeRef) {
      return absl::OkStatus();
    }

    // We don't need to concretize a type reference that is "abstract" in the
    // sense of leaving some parametric bindings of the underlying type
    // unspecified. There is also no way to do so with v2's avoidance of
    // `TypeDim`. Only uses of the alias, which provide the parametrics, can be
    // concretized.
    XLS_ASSIGN_OR_RETURN(const bool is_abstract_ref,
                         IsReferenceToAbstractType(node, import_data_, table_));
    if (is_abstract_ref) {
      return absl::OkStatus();
    }

    TypeSystemTrace trace = tracer_->TraceConvertNode(node);
    VLOG(5) << "GenerateTypeInfo for node: " << node->ToString()
            << " of kind: `" << AstNodeKindToString(node->kind()) << "`"
            << " with owner: " << node->owner()->name()
            << " for module: " << module_.name()
            << " in parametric context: " << ToString(parametric_context);

    if (pre_unified_type.has_value()) {
      VLOG(5) << "Using pre-unified type: " << (*pre_unified_type)->ToString();
    }

    if (node->kind() == AstNodeKind::kImport) {
      const Import* import = absl::down_cast<const Import*>(node);
      XLS_ASSIGN_OR_RETURN(ModuleInfo * imported_module_info,
                           import_data_.Get(ImportTokens(import->subject())));
      base_type_info_->AddImport(const_cast<Import*>(import),
                                 &imported_module_info->module(),
                                 imported_module_info->type_info());
      return absl::OkStatus();
    }

    if (node->kind() == AstNodeKind::kUseTreeEntry) {
      const auto* use_tree_entry = absl::down_cast<const UseTreeEntry*>(node);
      std::optional<UseImportResult> use_import_result =
          import_data_.GetUseImportResult(use_tree_entry);
      if (use_import_result.has_value()) {
        base_type_info_->AddImport(
            const_cast<UseTreeEntry*>(use_tree_entry),
            &use_import_result->imported_module->module(),
            use_import_result->imported_module->type_info());
        // Like a `ColonRef` to a type, a `use` of a type is a `TypeDefinition`
        // that tools like `dslx_to_verilog` want a type for.
        if (use_import_result->imported_member != nullptr) {
          AstNode* member = ToAstNode(*use_import_result->imported_member);
          if (ToTypeDefinition(member).ok()) {
            XLS_ASSIGN_OR_RETURN(TypeInfo * member_ti,
                                 import_data_.GetRootTypeInfoForNode(member));
            if (std::optional<Type*> type = member_ti->GetItem(member)) {
              base_type_info_->SetItem(use_tree_entry, **type);
            }
          }
        }
      }
      return absl::OkStatus();
    }

    XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(parametric_context));

    if (node->kind() == AstNodeKind::kProcAlias) {
      const auto* alias = absl::down_cast<const ProcAlias*>(node);
      XLS_ASSIGN_OR_RETURN(ResolvedProcAlias resolved,
                           ResolveProcAlias(ti, alias));
      ti->SetResolvedProcAlias(alias, resolved);
      return absl::OkStatus();
    }

    std::optional<const TypeAnnotation*> annotation = pre_unified_type;

    // Resolve and unify the type information for the node, if it was not
    // pre-unified.
    bool node_is_annotation = false;
    std::unique_ptr<TypeAnnotationResolver> foreign_resolver;
    TypeAnnotationResolver* resolver = resolver_.get();
    if (parametric_context.has_value() &&
        (*parametric_context)->is_invocation()) {
      auto details = std::get<ParametricInvocationDetails>(
          (*parametric_context)->details());
      if (details.callee->owner() != &module_) {
        foreign_resolver = TypeAnnotationResolver::Create(
            *details.callee->owner(), table_, file_table_,
            /*error_generator=*/*this, /*evaluator=*/*evaluator_,
            /*parametric_struct_instantiator=*/*this, *tracer_,
            warning_collector_, import_data_, simplified_type_annotation_cache_,
            MakeResolverErrorHandler(error_handler_),
            [&](std::optional<const ParametricContext*> parametric_context,
                const Invocation* invocation) {
              return TryConvertInvocationForUnification(parametric_context,
                                                        invocation);
            });
        resolver = foreign_resolver.get();
      }
    }
    if (!annotation.has_value()) {
      if (node->kind() == AstNodeKind::kTypeAnnotation) {
        // If the node itself is a `TypeAnnotation`, we can usually use it as
        // is.
        node_is_annotation = true;
        annotation = absl::down_cast<const TypeAnnotation*>(node);

        // An annotation that is a generic argument, e.g.
        // `element_count<annotation>()`, may be an internally-fabricated
        // indirect one that needs resolution. These cannot be written in DSLX
        // code.
        if (node->parent() != nullptr &&
            node->parent()->kind() == AstNodeKind::kInvocation) {
          XLS_ASSIGN_OR_RETURN(
              annotation, resolver->ResolveAndUnifyTypeAnnotations(
                              parametric_context, node, {*annotation},
                              (*annotation)->span(), type_annotation_filter,
                              table_.GetAnnotationFlag(*annotation)
                                  .HasFlag(TypeInferenceFlag::kBitsLikeType),
                              /*used_error_handler=*/nullptr));
        }

        // Builtin fragments of bits-like types, like `uN` and `xN[true]` have
        // no `Type` conversion. We only convert the complete thing.
        if (IsBitsLikeFragment(*annotation)) {
          return absl::OkStatus();
        }
      } else {
        // In most cases, come up with a unified type annotation using the
        // table (or the table of the owning module).
        XLS_ASSIGN_OR_RETURN(
            annotation, resolver->ResolveAndUnifyTypeAnnotationsForNode(
                            parametric_context, node, type_annotation_filter));
      }
    }

    if (node->kind() == AstNodeKind::kFunction) {
      // Don't require an implicit token by default. `ConvertInvocation` will
      // set this to true, for the caller of an invocation, in the narrow cases
      // where we want it.
      const Function& function = *absl::down_cast<const Function*>(node);
      if (!ti->GetRequiresImplicitToken(function).has_value()) {
        ti->NoteRequiresImplicitToken(function, false);
      }
      if (!annotation.has_value() && parametric_context.has_value() &&
          (*parametric_context)->is_invocation()) {
        const auto& details = std::get<ParametricInvocationDetails>(
            (*parametric_context)->details());
        if (details.callee == &function &&
            details.parametric_free_function_type != nullptr) {
          annotation = details.parametric_free_function_type;
        }
      }
    }
    if (node->kind() == AstNodeKind::kFormatMacro) {
      const auto* fmt = absl::down_cast<const FormatMacro*>(node);
      if (fmt->macro() == "assert_fmt!") {
        for (int i = 0; i < fmt->args().size(); ++i) {
          if (!ConstexprEvaluator::EvaluateToValue(
                   &import_data_, ti, &warning_collector_,
                   table_.GetParametricEnv(parametric_context), fmt->args()[i])
                   .ok()) {
            return NotConstantErrorStatus(fmt->args()[i]->span(),
                                          fmt->args()[i], file_table_);
          }
        }
      }
      // `FormatMacro` is essentially an invocation of a "parametric builtin"
      // represented with a custom node, so it meets the condition in
      // `ConvertInvocation` for the caller to require an implicit token
      // (except for `emit_fmt!` / `emit_cells!`, which are only used during
      // bytecode interpretation and cannot be lowered to IR).
      if (!IsEmitMacro(*fmt)) {
        std::optional<const Function*> caller = GetContainingFunction(node);
        if (caller.has_value()) {
          ti->NoteRequiresImplicitToken(**caller, true);
        }
      }
    }

    if (!annotation.has_value()) {
      // The caller may have passed a node that is in the AST but not in the
      // table, and it may not be needed in the table.
      VLOG(5) << "No type information for: " << node->ToString();
      return absl::OkStatus();
    }
    absl::StatusOr<std::unique_ptr<Type>> type =
        Concretize(*annotation, parametric_context,
                   /*needs_conversion_before_eval=*/node->kind() !=
                       AstNodeKind::kTypeAnnotation,
                   node);

    if (!type.ok()) {
      // When the node itself is an annotation, and we decide to concretize
      // the node itself, we can't succeed in all contexts. For example, a
      // parametric-dependent field type declaration inside a parametric struct
      // declaration can't just be concretized like that. Rather than trying to
      // identify such cases, we just consider such nodes best-effort.
      if (node_is_annotation) {
        return absl::OkStatus();
      }
      return type.status();
    }

    // A generic `T { ... }` has no declaration to bind during population.
    // Keep its correspondence in the caller context that resolved T.
    if (const StructInstanceBase* instance = CastToStructInstanceBase(node);
        instance != nullptr &&
        !table_.GetBoundConstruction(instance, parametric_context)
             .has_value()) {
      struct StructTypeVisitor : public TypeVisitorWithDefault {
        absl::Status HandleStruct(const StructType& type) override {
          struct_type = &type;
          return absl::OkStatus();
        }
        absl::Status HandleProc(const ProcType& type) override {
          struct_type = &type;
          return absl::OkStatus();
        }
        const StructTypeBase* struct_type = nullptr;
      };
      StructTypeVisitor visitor;
      XLS_RETURN_IF_ERROR((*type)->Accept(visitor));
      const StructTypeBase* struct_type = visitor.struct_type;
      if (struct_type == nullptr) {
        return TypeInferenceErrorStatus(
            instance->span(), type->get(),
            absl::Substitute(
                "Attempted to instantiate non-struct type `$0` as a struct.",
                (*type)->ToString()),
            file_table_);
      }
      XLS_RETURN_IF_ERROR(
          GetOrCreateStructConstruction(
              instance, struct_type->struct_def_base(), parametric_context)
              .status());
    }

    if (node->kind() == AstNodeKind::kXlsTuple ||
        node->kind() == AstNodeKind::kArray) {
      XLS_ASSIGN_OR_RETURN(const TypeAnnotation* resolved_annotation,
                           resolver_->ResolveIndirectTypeAnnotations(
                               parametric_context, node, *annotation,
                               TypeAnnotationFilter::None()));

      if (node->kind() == AstNodeKind::kXlsTuple) {
        XLS_RETURN_IF_ERROR(ApplyContainerAnnotationToMembers(
            parametric_context, absl::down_cast<const XlsTuple*>(node),
            resolved_annotation));
      } else {
        XLS_RETURN_IF_ERROR(ApplyContainerAnnotationToMembers(
            parametric_context, absl::down_cast<const Array*>(node),
            resolved_annotation));
      }
    }

    // Mark NameDef's concretized type to tell if it is actually unused.
    if (semantics_analysis_) {
      if (node->kind() == AstNodeKind::kNameDef) {
        semantics_analysis_->SetNameDefType(
            absl::down_cast<const NameDef*>(node), type->get());
      }
    }

    if (node->kind() == AstNodeKind::kMatch) {
      const auto* match = absl::down_cast<const Match*>(node);
      std::optional<Type*> matched_type = ti->GetItem(match->matched());
      if (matched_type.has_value() && TypeContainsSemanticSum(**matched_type)) {
        // TODO(dank-openai): Support match expressions over semantic sums.
        return TypeInferenceErrorStatus(
            match->span(), nullptr,
            ": Match expressions over semantic sums are not supported yet.",
            file_table_);
      }
    }

    XLS_RETURN_IF_ERROR(
        ValidateConcreteType(table_, parametric_context, node, type->get(), *ti,
                             warning_collector_, import_data_, file_table_));

    if (NeedsMetaType(table_, node)) {
      MetaType meta_type((*type)->CloneToUnique());
      ti->SetItem(node, meta_type);
    } else {
      ti->SetItem(node, **type);
    }

    if (InferenceTable::CanHaveConstructionBinding(node->kind())) {
      const auto* expression = absl::down_cast<const Expr*>(node);
      const std::optional<const BoundConstruction*> construction =
          table_.GetBoundConstruction(expression, parametric_context);
      if (construction.has_value()) {
        ti->SetBoundConstruction(expression, *construction);
        if (std::holds_alternative<const SumVariant*>(
                (*construction)->declaration())) {
          struct SumDefVisitor : public TypeVisitorWithDefault {
            absl::Status HandleSum(const SumType& type) override {
              sum_def = &type.nominal_type();
              return absl::OkStatus();
            }
            const SumDef* sum_def = nullptr;
          };
          SumDefVisitor visitor;
          XLS_RETURN_IF_ERROR((*type)->Accept(visitor));
          XLS_RET_CHECK(visitor.sum_def != nullptr);

          // Flattening skips the original callee reference. Publish its
          // selected target here before constant collection uses that metadata.
          ti->SetResolvedColonRefSubject(
              SumConstructorView(expression).constructor_ref(),
              const_cast<SumDef*>(visitor.sum_def));
        }
      }
    }

    if (IsComparisonRequiringImplicitToken(node, *ti)) {
      if (std::optional<const Function*> caller = GetContainingFunction(node);
          caller.has_value()) {
        ti->NoteRequiresImplicitToken(**caller, true);
      }
    }

    trace.SetResult(**type);
    XLS_RETURN_IF_ERROR(constant_collector_->CollectConstants(
        parametric_context, node, **type, ti));
    VLOG(5) << "Generated type: " << (*ti->GetItem(node))->ToString()
            << " for node: " << node->ToString() << " in TI module "
            << module_.name() << " with TI name " << ti->name();
    return absl::OkStatus();
  }

  // Helper that is used once the type of an array or tuple construction
  // expression is fully known, and we want to make the member exprs within it
  // be forced to unify with the element type of the overall array or tuple
  // type. For example, we might infer based on the surrounding context that the
  // type of `(1, 2)` is `(u16, u32)`. However, unless there is an explicit
  // declaration type for the tuple, we need to then add the u16 annotation to
  // the `1` in the table and the `u32` annotation to the `2`, before those
  // literals are converted, in order to guarantee that the inference results
  // for the literal nodes will agree with the inferred container node type, as
  // opposed to being shrunk to fit the literals.
  template <typename ContainerNodeType>
  absl::Status ApplyContainerAnnotationToMembers(
      std::optional<const ParametricContext*> parametric_context,
      const ContainerNodeType* container,
      const TypeAnnotation* container_annotation) {
    auto get_element_annotation = [&](int i) {
      if (container_annotation->IsAnnotation<TupleTypeAnnotation>()) {
        return container_annotation->AsAnnotation<TupleTypeAnnotation>()
            ->members()[i];
      }
      return container_annotation->AsAnnotation<ArrayTypeAnnotation>()
          ->element_type();
    };

    for (int i = 0; i < container->members().size(); i++) {
      const AstNode* member = container->members()[i];

      // TODO: https://github.com/google/xls/issues/4260 - Applying this
      // propagation to range exprs inside array or tuple exprs might be the
      // right thing, but would currently trigger a false-alarm high bit
      // dimension warning for fuzz tests that request the whole u32 domain.
      // These false alarms (if we really consider them false) would be hard to
      // get rid of.
      if (member->kind() == AstNodeKind::kRange) {
        continue;
      }

      std::optional<const NameRef*> member_variable =
          table_.GetTypeVariable(member);
      if (member_variable.has_value()) {
        const TypeAnnotation* member_annotation = get_element_annotation(i);
        XLS_RETURN_IF_ERROR(
            table_.AddTypeAnnotationToVariableForParametricContext(
                parametric_context, *member_variable, member_annotation));
      }
    }

    return absl::OkStatus();
  }

  // Creates a synthetic invocation of the next() function of a parametric
  // ProcDef, and caches it by ProcDef pointer, in case this is later called for
  // the same proc. Because the logic we need for converting the next() function
  // of a parametric proc is in ConvertInvocation, we need a synthetic
  // Invocation node in order to use it. For legacy procs, we had a similar
  // thing in the parser.
  absl::StatusOr<const Invocation*> GetOrCreateProcDefNextInvocation(
      const ProcDef* proc_def, ParametricEnv env, Expr* constructor_invocation,
      const TypeAnnotation* target_object_type) {
    auto key = std::make_pair(proc_def, std::move(env));
    auto it = proc_def_next_invocations_.find(key);
    if (it != proc_def_next_invocations_.end()) {
      return it->second;
    }
    XLS_ASSIGN_OR_RETURN(
        AstNode * cloned_constructor_invocation,
        table_.Clone(constructor_invocation, &NoopCloneReplacer));
    Attr* callee = constructor_invocation->owner()->Make<Attr>(
        Span::None(), absl::down_cast<Expr*>(cloned_constructor_invocation),
        "next");
    Invocation* invocation = constructor_invocation->owner()->Make<Invocation>(
        constructor_invocation->span(), callee, std::vector<Expr*>{});
    invocation->SetParentNonLexical(constructor_invocation->parent());
    proc_def_next_invocations_.emplace_hint(it, key, invocation);
    std::unique_ptr<PopulateTableVisitor> visitor =
        CreatePopulateTableVisitor(&module_, &table_, &import_data_,
                                   /*typecheck_imported_module=*/nullptr);
    std::optional<const NameRef*> constructor_invocation_var =
        table_.GetTypeVariable(constructor_invocation);
    XLS_ASSIGN_OR_RETURN(
        const NameRef* invocation_var,
        table_.DefineInternalVariable(
            InferenceVariableKind::kType, invocation,
            absl::StrCat("_synthetic_next_",
                         (*constructor_invocation_var)->identifier())));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(invocation, invocation_var));
    XLS_RETURN_IF_ERROR(visitor->PopulateFromInvocation(invocation));
    return invocation;
  }

  // Gets or creates the `ParametricContext` for a parameterization of a struct.
  // This boils down the `actual_parametrics` to `InterpValue`s and only deals
  // out one instance per set of equivalent `InterpValue`s for a struct. It
  // should be done upon encountering a `ColonRef` or similar node that calls
  // for a use of a struct type with some given parametrics.
  absl::StatusOr<const ParametricContext*> GetOrCreateParametricStructContext(
      std::optional<const ParametricContext*> parent_context,
      const StructOrProcRef& ref, const AstNode* node) final {
    VLOG(6) << "Get or create parametric struct context for: "
            << ref.def->identifier() << " and " << ref.parametrics.size()
            << " explicit parametrics.";
    XLS_ASSIGN_OR_RETURN(
        ParametricEnv parametric_env,
        GenerateParametricStructEnv(node->owner(), parent_context, *ref.def,
                                    ref.parametrics, *node->GetSpan()));
    VLOG(6) << "Struct env: " << parametric_env.ToString();
    XLS_ASSIGN_OR_RETURN(TypeInfo * struct_base_ti,
                         GetTypeInfo(parent_context));
    auto type_info_factory = [&] {
      return import_data_.type_info_owner().New(
          file_table_, absl::StrCat("struct_", ref.def->identifier()),
          struct_base_ti);
    };
    XLS_ASSIGN_OR_RETURN(InferenceTable::StructContextResult lookup_result,
                         table_.GetOrCreateParametricStructContext(
                             ref.def, node, parametric_env,
                             CreateStructOrProcAnnotation(module_, ref),
                             parent_context, type_info_factory));
    const ParametricContext* struct_context = lookup_result.context;
    if (!lookup_result.created_new) {
      return struct_context;
    }
    TypeInfo* ti = struct_context->type_info();
    absl::flat_hash_map<std::string, InterpValue> env_values =
        parametric_env.ToMap();
    absl::flat_hash_map<const NameDef*, ExprOrType> value_exprs;
    std::vector<ExprOrType> canonical_parametrics;
    canonical_parametrics.resize(ref.def->parametric_bindings().size());
    for (int i : GetBindingIndicesWithGenericTvtasLast(
             ref.def->parametric_bindings())) {
      ParametricBinding* binding = ref.def->parametric_bindings()[i];
      if (binding->type_annotation()->IsAnnotation<GenericTypeAnnotation>()) {
        const TypeAnnotation* cleansed_type = nullptr;
        if (auto it = env_values.find(binding->identifier());
            it != env_values.end()) {
          XLS_ASSIGN_OR_RETURN(cleansed_type, it->second.GetTypeReference());
          XLS_RETURN_IF_ERROR(
              table_.AddTypeAnnotationToVariableForParametricContext(
                  struct_context, binding, cleansed_type));
          ti->NoteConstExpr(binding->name_def(), it->second);
        } else if (binding->default_expr_or_type().has_value() &&
                   std::holds_alternative<TypeAnnotation*>(
                       *binding->default_expr_or_type())) {
          const TypeAnnotation* default_type =
              std::get<TypeAnnotation*>(*binding->default_expr_or_type());
          XLS_ASSIGN_OR_RETURN(
              cleansed_type,
              CleanseGenericTypeArgument(parent_context, *ti, default_type));
          XLS_RETURN_IF_ERROR(
              table_.AddTypeAnnotationToVariableForParametricContext(
                  struct_context, binding, cleansed_type));
          ti->NoteConstExpr(binding->name_def(),
                            InterpValue::MakeTypeReference(cleansed_type));
        }
        if (cleansed_type != nullptr) {
          canonical_parametrics[i] = const_cast<TypeAnnotation*>(cleansed_type);
          value_exprs.emplace(binding->name_def(),
                              const_cast<TypeAnnotation*>(cleansed_type));
        }
        continue;
      }
      std::optional<InterpValue> value;
      const auto it = env_values.find(binding->identifier());
      if (it != env_values.end()) {
        value = it->second;
        value_exprs.emplace(binding->name_def(), ref.parametrics[i]);
      } else {
        // Defaulted values are not placed in the env due to a chicken-and-egg
        // problem (plus the fact that they would be superfluous as key data).
        // However, `GenerateParametricStructEnv` does ensure that any such
        // bindings do have a default expr.
        value_exprs.emplace(binding->name_def(),
                            *binding->default_expr_or_type());
        XLS_ASSIGN_OR_RETURN(
            value, evaluator_->Evaluate(ParametricContextScopedExpr(
                       struct_context, binding->type_annotation(),
                       std::get<Expr*>(*binding->default_expr_or_type()))));
      }
      XLS_RETURN_IF_ERROR(PropagateGenericTypeToParametric(
          binding, value_exprs.at(binding->name_def()), parent_context,
          struct_context));
      VLOG(6) << "Setting binding: " << binding->identifier()
              << " in context: " << ToString(struct_context)
              << " to value: " << value->ToString();
      ti->NoteConstExpr(binding->name_def(), *value);
      XLS_ASSIGN_OR_RETURN(
          std::unique_ptr<Type> binding_type,
          Concretize(binding->type_annotation(), struct_context));
      ti->SetItem(binding->name_def(), *binding_type);

      const Span& span =
          binding->owner() == &module_ ? binding->span() : module_.span();
      const TypeAnnotation* value_type_annotation = binding->type_annotation();
      if (IsTvtaToGeneric(binding->type_annotation())) {
        ExprOrType resolved_type = value_exprs.at(std::get<const NameDef*>(
            binding->type_annotation()
                ->AsAnnotation<TypeVariableTypeAnnotation>()
                ->type_variable()
                ->name_def()));
        XLS_RET_CHECK(std::holds_alternative<TypeAnnotation*>(resolved_type));
        value_type_annotation = const_cast<const TypeAnnotation*>(
            std::get<TypeAnnotation*>(resolved_type));
      }
      XLS_ASSIGN_OR_RETURN(Expr * value_expr,
                           MakeTypeCheckedNumberOrEnumValue(
                               module_, table_, span, *value,
                               value_type_annotation, *binding_type));
      canonical_parametrics[i] = value_expr;
      value_exprs[binding->name_def()] = value_expr;
    }
    const_cast<ParametricContext*>(struct_context)
        ->SetSelfType(CreateStructOrProcAnnotation(
            module_, const_cast<StructDefBase*>(ref.def),
            std::move(canonical_parametrics), std::nullopt));
    table_.SetParametricValueExprs(struct_context, std::move(value_exprs));
    if (ref.def->impl().has_value()) {
      const Impl* impl = *ref.def->impl();
      for (ImplMember member : impl->members()) {
        if (std::holds_alternative<ConstantDef*>(member)) {
          const auto* constant = std::get<ConstantDef*>(member);
          VLOG(6) << "Generate parametric impl constant: "
                  << constant->ToString()
                  << " in context: " << ToString(struct_context);
          XLS_RETURN_IF_ERROR(
              ConvertSubtree(constant, std::nullopt, struct_context));
        } else if (std::holds_alternative<TypeAlias*>(member)) {
          const auto* alias = std::get<TypeAlias*>(member);
          const NameRef* variable = *table_.GetTypeVariable(alias);
          XLS_ASSIGN_OR_RETURN(
              const TypeAnnotation* parametric_free_type,
              GetParametricFreeStructMemberType(struct_context, ref,
                                                &alias->type_annotation()));
          VLOG(6) << "Impl type alias `" << alias->ToString() << " with var "
                  << variable->ToString() << "` has parametric free type `"
                  << parametric_free_type->ToString()
                  << " in context: " << ToString(struct_context);
          XLS_RETURN_IF_ERROR(
              table_.AddTypeAnnotationToVariableForParametricContext(
                  struct_context, variable, parametric_free_type));
        }
      }
    }
    return struct_context;
  }

  // Generates an env for a parametric struct using the given parametric value
  // expressions. If there are fewer actual parametrics than bindings, then the
  // remainder of the bindings must all have default exprs. None of the
  // parametrics will be inferred by this function; if any inference is needed,
  // it must be done before producing the `actual_parametrics` vector passed
  // into this function.
  absl::StatusOr<ParametricEnv> GenerateParametricStructEnv(
      Module* module, std::optional<const ParametricContext*> parent_context,
      const StructDefBase& struct_def,
      const std::vector<ExprOrType>& actual_parametrics,
      const Span& error_span) {
    absl::flat_hash_map<std::string, InterpValue> values;
    absl::flat_hash_map<const NameDef*, ExprOrType> prior_arguments;
    CHECK_GE(struct_def.parametric_bindings().size(),
             actual_parametrics.size());
    std::vector<std::string> missing_parametric_names;
    for (int i = 0; i < struct_def.parametric_bindings().size(); i++) {
      const ParametricBinding* binding = struct_def.parametric_bindings()[i];
      // We may have already added the binding if we resolved it from an earlier
      // binding that is related.
      if (values.contains(binding->identifier())) {
        continue;
      }
      if (i >= actual_parametrics.size()) {
        // The default must exist but is not computed yet or put in the env.
        if (!binding->default_expr_or_type().has_value()) {
          missing_parametric_names.push_back(binding->identifier());
        }
        continue;
      }
      XLS_ASSIGN_OR_RETURN(
          ExprOrType parametric,
          ResolveParametricArgument(*binding, actual_parametrics[i], table_,
                                    file_table_));
      if (std::holds_alternative<Expr*>(parametric)) {
        VLOG(6) << "Actual parametric: " << binding->identifier()
                << " expr: " << std::get<Expr*>(parametric)->ToString();
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* binding_annotation,
            GetParametricFreeType(binding->type_annotation(), prior_arguments,
                                  /*real_self_type=*/std::nullopt,
                                  /*clone_if_no_parametrics=*/false));
        XLS_ASSIGN_OR_RETURN(InterpValue value,
                             evaluator_->Evaluate(ParametricContextScopedExpr(
                                 parent_context, binding_annotation,
                                 std::get<Expr*>(parametric))));
        XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> binding_type,
                             Concretize(binding_annotation, parent_context));
        XLS_RETURN_IF_ERROR(ValidateAggregateParametricValue(
            value, *binding_type, std::get<Expr*>(parametric)->span()));
        VLOG(6) << "Actual parametric: " << binding->identifier()
                << " value: " << value.ToString();
        if (IsTvtaToGeneric(binding->type_annotation())) {
          XLS_ASSIGN_OR_RETURN(
              std::optional<const TypeAnnotation*> type_annotation,
              resolver_->ResolveAndUnifyTypeAnnotationsForNode(
                  parent_context, std::get<Expr*>(parametric)));
          values.emplace(binding->type_annotation()
                             ->AsAnnotation<TypeVariableTypeAnnotation>()
                             ->type_variable()
                             ->identifier(),
                         InterpValue::MakeTypeReference(*type_annotation));
        }
        values.emplace(binding->identifier(), value);
      } else {
        XLS_ASSIGN_OR_RETURN(TypeInfo * actual_arg_ti,
                             GetTypeInfo(parent_context));
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* type,
            CleanseGenericTypeArgument(parent_context, *actual_arg_ti,
                                       std::get<TypeAnnotation*>(parametric)));
        values.emplace(binding->identifier(),
                       InterpValue::MakeTypeReference(type));
        parametric = const_cast<TypeAnnotation*>(type);
      }
      prior_arguments.emplace(binding->name_def(), parametric);
    }
    if (!missing_parametric_names.empty()) {
      return TypeInferenceErrorStatus(
          error_span, /*type=*/nullptr,
          absl::Substitute(
              "Could not infer parametric(s) for instance of struct $0: $1",
              struct_def.identifier(),
              absl::StrJoin(missing_parametric_names, ", ")),
          file_table_);
    }
    return ParametricEnv(values);
  }

  // Returns the resulting base type info for the entire conversion.
  TypeInfo* GetBaseTypeInfo() override { return base_type_info_; }

  absl::StatusOr<std::unique_ptr<Type>> Concretize(
      const TypeAnnotation* annotation,
      std::optional<const ParametricContext*> parametric_context,
      bool needs_conversion_before_eval,
      std::optional<const AstNode*> node) override {
    TypeSystemTrace trace = tracer_->TraceConcretize(annotation);
    VLOG(5) << "Concretize: " << annotation->ToString()
            << " in context invocation: " << ToString(parametric_context);

    if (annotation->IsAnnotation<GenericTypeAnnotation>()) {
      XLS_RET_CHECK(parametric_context.has_value());
      XLS_RET_CHECK(annotation->parent() != nullptr);
      XLS_RET_CHECK(annotation->parent()->kind() ==
                    AstNodeKind::kParametricBinding);
      const auto* binding =
          absl::down_cast<ParametricBinding*>(annotation->parent());
      XLS_ASSIGN_OR_RETURN(
          annotation,
          table_.GetGenericType(parametric_context, binding->name_def()));
    }

    absl::StatusOr<std::unique_ptr<Type>> type =
        fast_concretizer_->Concretize(annotation);
    if (type.ok()) {
      // If resulting type is bits-like, we fabricate a simplified type
      // annotation for the node.
      if (node) {
        if (BitsType* bits_type = dynamic_cast<BitsType*>(&**type)) {
          simplified_type_annotation_cache_.MaybeAddBitsLikeTypeAnnotation(
              module_, parametric_context, *node, bits_type->is_signed(),
              *(bits_type->size().GetAsInt64()));
        }
      }
      return std::move(*type);
    }

    // Any annotation which actually gets used as the type of a node should be
    // converted itself, in order to generate type info for expressions that
    // are embedded in it, so those do not disrupt evaluations that occur in
    // concretization. These annotations may not be scheduled for conversion
    // otherwise, because they may be fabricated.
    if (needs_conversion_before_eval) {
      XLS_RETURN_IF_ERROR(ConvertSubtree(annotation, /*function=*/std::nullopt,
                                         parametric_context));
    }

    XLS_ASSIGN_OR_RETURN(annotation, resolver_->ResolveIndirectTypeAnnotations(
                                         parametric_context, node, annotation,
                                         TypeAnnotationFilter::None()));
    if (annotation->IsAnnotation<AnyTypeAnnotation>()) {
      return TypeInferenceErrorStatusForAnnotation(
          annotation->span(), annotation,
          absl::Substitute(
              "Attempting to concretize `Any` type in module $0, which means "
              "there was insufficient type info.",
              annotation->owner()->name()),
          file_table_);
    }
    if (IsToken(annotation)) {
      return std::make_unique<TokenType>();
    }
    if (annotation->IsAnnotation<TupleTypeAnnotation>()) {
      const auto* tuple = annotation->AsAnnotation<TupleTypeAnnotation>();
      std::vector<std::unique_ptr<Type>> member_types;
      member_types.reserve(tuple->members().size());
      for (const TypeAnnotation* member : tuple->members()) {
        XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> concrete_member_type,
                             Concretize(member, parametric_context));
        member_types.push_back(std::move(concrete_member_type));
      }
      return std::make_unique<TupleType>(std::move(member_types));
    }
    if (const auto* array = CastToNonBitsArrayTypeAnnotation(annotation)) {
      XLS_ASSIGN_OR_RETURN(int64_t size, evaluator_->EvaluateU32OrExpr(
                                             parametric_context, array->dim()));
      if (size < 0) {
        return TypeInferenceErrorStatusForAnnotation(
            annotation->span(), annotation,
            absl::Substitute("Array dimension $0 cannot be negative.", size),
            file_table_);
      }
      XLS_ASSIGN_OR_RETURN(
          std::unique_ptr<Type> element_type,
          Concretize(array->element_type(), parametric_context));
      return std::make_unique<ArrayType>(std::move(element_type),
                                         TypeDim(InterpValue::MakeU32(size)));
    }
    if (annotation->IsAnnotation<FunctionTypeAnnotation>()) {
      const auto* function = annotation->AsAnnotation<FunctionTypeAnnotation>();
      XLS_ASSIGN_OR_RETURN(
          std::unique_ptr<Type> return_type,
          Concretize(function->return_type(), parametric_context));
      std::vector<std::unique_ptr<Type>> param_types;
      param_types.reserve(function->param_types().size());
      for (const TypeAnnotation* argument : function->param_types()) {
        XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> param_type,
                             Concretize(argument, parametric_context));
        param_types.push_back(std::move(param_type));
      }
      return std::make_unique<FunctionType>(std::move(param_types),
                                            std::move(return_type));
    }
    if (annotation->IsAnnotation<ChannelTypeAnnotation>()) {
      const auto* channel = annotation->AsAnnotation<ChannelTypeAnnotation>();
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> payload_type,
                           Concretize(channel->payload(), parametric_context));
      std::unique_ptr<Type> type = std::make_unique<ChannelType>(
          std::move(payload_type), channel->direction());
      if (channel->dims().has_value()) {
        for (Expr* dim : *channel->dims()) {
          XLS_ASSIGN_OR_RETURN(int64_t size, evaluator_->EvaluateU32OrExpr(
                                                 parametric_context, dim));
          if (size < 0) {
            return TypeInferenceErrorStatusForAnnotation(
                annotation->span(), annotation,
                absl::Substitute("Channel dimension $0 cannot be negative.",
                                 size),
                file_table_);
          }
          type = std::make_unique<ArrayType>(
              std::move(type), TypeDim(InterpValue::MakeU32(size)));
        }
      }
      return type;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<const EnumDef*> enum_def,
                         GetEnumDef(annotation, import_data_));
    if (enum_def.has_value()) {
      std::unique_ptr<Type> cached_type =
          GetCachedType(*enum_def, std::nullopt);
      if (cached_type) {
        return cached_type;
      }
      XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(parametric_context));
      std::vector<InterpValue> members;
      BitsType* underlying_type = nullptr;

      // Handle special case: if the enum has no values, its explicitly
      // annotated type should be used.
      if ((*enum_def)->values().empty()) {
        XLS_RET_CHECK((*enum_def)->type_annotation());
        XLS_ASSIGN_OR_RETURN(
            std::unique_ptr<Type> type,
            Concretize((*enum_def)->type_annotation(), parametric_context));
        ti->SetItem((*enum_def)->type_annotation(), std::move(type));
        XLS_ASSIGN_OR_RETURN(
            underlying_type,
            ti->GetItemAs<BitsType>((*enum_def)->type_annotation()));
      } else {
        XLS_ASSIGN_OR_RETURN(
            underlying_type,
            ti->GetItemAs<BitsType>((*enum_def)->values()[0].value));

        for (const EnumMember& value : (*enum_def)->values()) {
          absl::StatusOr<InterpValue> evaluated_value =
              ti->GetConstExpr(value.value);
          // Evaluate any enum value that has not been evaluated, such as const
          // expressions.
          if (!evaluated_value.ok()) {
            evaluated_value = ConstexprEvaluator::EvaluateToValue(
                &import_data_, ti, &warning_collector_,
                table_.GetParametricEnv(parametric_context), value.value);
            if (!evaluated_value.ok()) {
              return NotConstantErrorStatus(value.value->span(), value.value,
                                            file_table_);
            }
            ti->NoteConstExpr(value.value, *evaluated_value);
            ti->NoteConstExpr(value.name_def, *evaluated_value);
          }
          // Evaluated enum value has numeric type, which needs to be converted
          // to enum type.
          XLS_ASSIGN_OR_RETURN(auto bits, evaluated_value->GetBits());
          InterpValue enum_value = InterpValue::MakeEnum(
              bits, evaluated_value->IsSigned(), *enum_def);
          ti->NoteConstExpr(value.value, enum_value);
          ti->NoteConstExpr(value.name_def, enum_value);
          members.push_back(enum_value);
        }
      }
      std::unique_ptr<Type> type =
          std::make_unique<EnumType>(**enum_def, underlying_type->size(),
                                     underlying_type->is_signed(), members);
      XLS_RETURN_IF_ERROR(AddCachedType(*enum_def, std::nullopt, *type));
      return type;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<SumRef> sum_ref,
                         GetSumRef(annotation, import_data_));
    if (sum_ref.has_value()) {
      const SumDef* sum_def = sum_ref->def;
      if (sum_def->IsParametric() &&
          sum_ref->parametrics.size() !=
              sum_def->parametric_bindings().size()) {
        XLS_ASSIGN_OR_RETURN(
            annotation,
            resolver_->ResolveAndUnifyTypeAnnotations(
                parametric_context, node, {annotation}, annotation->span(),
                TypeAnnotationFilter::None(), /*require_bits_like=*/false,
                /*used_error_handler=*/nullptr));
        XLS_ASSIGN_OR_RETURN(sum_ref, GetSumRef(annotation, import_data_));
        XLS_RET_CHECK(sum_ref.has_value());
      }
      absl::flat_hash_map<const NameDef*, ExprOrType> resolved_parametrics;
      for (int i = 0; i < sum_ref->parametrics.size(); ++i) {
        resolved_parametrics.emplace(
            sum_def->parametric_bindings()[i]->name_def(),
            sum_ref->parametrics[i]);
      }
      XLS_ASSIGN_OR_RETURN(
          SumType::ZeroSelection zero_selection,
          ValidateSemanticSumDiscriminants(*sum_def, parametric_context,
                                           resolved_parametrics));
      if (!sum_def->IsParametric()) {
        std::unique_ptr<Type> cached_type =
            GetCachedType(sum_def, std::nullopt);
        if (cached_type) {
          return cached_type;
        }
      }

      std::vector<SumTypeVariant> variants;
      variants.reserve(sum_def->variants().size());
      for (const SumVariant* variant : sum_def->variants()) {
        std::vector<std::unique_ptr<Type>> payload_members;
        payload_members.reserve(variant->payload_member_count());
        auto concretize_member =
            [&](const TypeAnnotation* member_type) -> absl::Status {
          if (sum_def->IsParametric()) {
            XLS_ASSIGN_OR_RETURN(
                member_type,
                GetParametricFreeType(member_type, resolved_parametrics,
                                      /*real_self_type=*/std::nullopt,
                                      /*clone_if_no_parametrics=*/false));
          }
          XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> concrete_member_type,
                               Concretize(member_type, parametric_context));
          XLS_RETURN_IF_ERROR(ValidatePhase1SumPayloadMemberType(
              *sum_def, *variant, member_type, *concrete_member_type,
              file_table_));
          payload_members.push_back(std::move(concrete_member_type));
          return absl::OkStatus();
        };
        if (variant->is_tuple()) {
          for (const TypeAnnotation* member : variant->tuple_members()) {
            XLS_RETURN_IF_ERROR(concretize_member(member));
          }
        } else if (variant->is_struct()) {
          for (const StructMemberNode* member : variant->struct_members()) {
            XLS_RETURN_IF_ERROR(concretize_member(member->type()));
          }
        }
        if (variant->is_unit()) {
          variants.push_back(SumTypeVariant::MakeUnit(*variant));
        } else if (variant->is_tuple()) {
          variants.push_back(
              SumTypeVariant::MakeTuple(*variant, std::move(payload_members)));
        } else {
          variants.push_back(
              SumTypeVariant::MakeStruct(*variant, std::move(payload_members)));
        }
      }
      // Preserve `sum_def->variants()` declaration order: `SumType` derives
      // tag numbering and payload-slot layout from this vector order.
      std::unique_ptr<Type> type = std::make_unique<SumType>(
          *sum_def, std::move(variants), zero_selection);
      if (!sum_def->IsParametric()) {
        XLS_RETURN_IF_ERROR(AddCachedType(sum_def, std::nullopt, *type));
      }
      return type;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<StructOrProcRef> struct_or_proc,
                         GetStructOrProcRef(annotation, import_data_));
    if (struct_or_proc.has_value()) {
      const StructDefBase* struct_def_base = struct_or_proc->def;
      XLS_RET_CHECK(struct_def_base != nullptr);
      std::vector<std::unique_ptr<Type>> member_types;
      member_types.reserve(struct_def_base->members().size());
      std::optional<const ParametricContext*> struct_context;
      if (struct_def_base->IsParametric()) {
        XLS_ASSIGN_OR_RETURN(struct_context, GetOrCreateParametricStructContext(
                                                 parametric_context,
                                                 *struct_or_proc, annotation));
      }
      std::unique_ptr<Type> cached_type =
          GetCachedType(struct_def_base, struct_context);
      if (cached_type) {
        return cached_type;
      }
      for (const StructMemberNode* member : struct_def_base->members()) {
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* parametric_free_member_type,
            GetParametricFreeStructMemberType(struct_context, *struct_or_proc,
                                              member->type()));
        XLS_ASSIGN_OR_RETURN(
            std::unique_ptr<Type> concrete_member_type,
            Concretize(parametric_free_member_type, parametric_context));
        member_types.push_back(std::move(concrete_member_type));
      }
      absl::flat_hash_map<std::string, TypeDim> dims;
      const ParametricEnv env = table_.GetParametricEnv(struct_context);
      for (const ParametricEnvItem& item : env.bindings()) {
        dims.emplace(item.identifier, TypeDim(item.value));
      }
      if (struct_def_base->kind() == AstNodeKind::kStructDef) {
        std::unique_ptr<Type> type = std::make_unique<StructType>(
            std::move(member_types),
            *absl::down_cast<const StructDef*>(struct_def_base),
            std::move(dims));
        XLS_RETURN_IF_ERROR(
            AddCachedType(struct_def_base, struct_context, *type));
        return type;
      }
      std::unique_ptr<Type> type = std::make_unique<ProcType>(
          std::move(member_types),
          *absl::down_cast<const ProcDef*>(struct_def_base), std::move(dims));
      XLS_RETURN_IF_ERROR(
          AddCachedType(struct_def_base, struct_context, *type));
      return type;
    }
    XLS_ASSIGN_OR_RETURN(SignednessAndBitCountResult signedness_and_bit_count,
                         GetSignednessAndBitCountWithUserFacingError(
                             annotation, file_table_, [&] {
                               return absl::UnimplementedError(absl::Substitute(
                                   "Type inference version 2 is a work in "
                                   "progress and cannot yet handle "
                                   "non-bits-like type annotation `$0`.",
                                   annotation->ToString()));
                             }));
    XLS_ASSIGN_OR_RETURN(
        bool signedness,
        evaluator_->EvaluateBoolOrExpr(parametric_context,
                                       signedness_and_bit_count.signedness));
    XLS_ASSIGN_OR_RETURN(
        int64_t bit_count,
        evaluator_->EvaluateU32OrExpr(parametric_context,
                                      signedness_and_bit_count.bit_count));
    if (bit_count < 0) {
      return TypeInferenceErrorStatusForAnnotation(
          annotation->span(), annotation,
          absl::Substitute("Bit count $0 cannot be negative.", bit_count),
          file_table_);
    }
    if (bit_count > kMaxBitCount) {
      uint32_t u_bit_count = static_cast<uint32_t>(bit_count);
      return TypeInferenceErrorStatusForAnnotation(
          annotation->span(), annotation,
          absl::Substitute("Bit count $0 exceeds maximum limit of $1.",
                           u_bit_count, kMaxBitCount),
          file_table_);
    }
    if (node) {
      // If resulting type is bits-like, we fabricate a simplified type
      // annotation for the node.
      simplified_type_annotation_cache_.MaybeAddBitsLikeTypeAnnotation(
          module_, parametric_context, *node, signedness, bit_count);
    }
    VLOG(5) << "Concretized: " << annotation->ToString()
            << " to signed: " << signedness << ", bit count: " << bit_count;
    return std::make_unique<BitsType>(signedness, bit_count);
  }

 private:
  // If the invocation is a spawn of an impl-based proc, makes sure it's valid:
  // can only be within a proc, or from within a test function.
  absl::Status ValidateSpawnContext(
      const Invocation* invocation, const Function* function,
      std::optional<const Function*> caller) const {
    XLS_ASSIGN_OR_RETURN(bool is_proc_def_spawn,
                         IsProcDefSpawnFunction(function));
    if (!is_proc_def_spawn) {
      return absl::OkStatus();
    }

    if (caller.has_value()) {
      // Legacy procs can call new-style spawn.
      if ((*caller)->IsInProc()) {
        return absl::OkStatus();
      }

      XLS_ASSIGN_OR_RETURN(
          std::optional<const StructDefBase*> containing_struct_or_proc,
          GetContainingStructOrProcDef(invocation, import_data_));
      if (containing_struct_or_proc.has_value() &&
          (*containing_struct_or_proc)->kind() == AstNodeKind::kProcDef) {
        // impl-based procs can call spawn
        return absl::OkStatus();
      } else if (GetAttribute(*caller, AttributeKind::kTest).has_value()) {
        // Test functions can (now) call spawn
        return absl::OkStatus();
      }
    }
    return TypeInferenceErrorStatus(invocation->span(), nullptr,
                                    "Cannot spawn outside a proc or test.",
                                    file_table_);
  }

  // Wraps the given external error handler in the narrower error handler
  // interface used by `TypeAnnotationResolver`. This allows the resolver to
  // raise an error using the limited information it has, and the returned
  // wrapper decorates it with the concretized types of the candidate
  // annotations.
  ResolverErrorHandler MakeResolverErrorHandler(
      TypeInferenceErrorHandler handler) {
    if (!handler) {
      return nullptr;
    }
    return [this, handler = std::move(handler)](
               std::optional<const ParametricContext*> parametric_context,
               const absl::Status& error, const AstNode* node,
               absl::Span<const TypeAnnotation*> annotations)
               -> absl::StatusOr<const TypeAnnotation*> {
      std::vector<std::unique_ptr<Type>> types;
      std::vector<CandidateType> candidates;
      types.reserve(annotations.size());
      candidates.reserve(annotations.size());
      for (const TypeAnnotation* annotation : annotations) {
        absl::StatusOr<std::unique_ptr<Type>> type =
            Concretize(annotation, parametric_context, false, std::nullopt);
        candidates.emplace_back(annotation, type.ok() ? type->get() : nullptr,
                                table_.GetAnnotationFlag(annotation));
        if (type.ok()) {
          types.push_back(std::move(*type));
        }
      }
      return handler(error, node, absl::MakeSpan(candidates));
    };
  }

  bool IsMapInvocation(const Invocation* node) {
    return IsBuiltinFn(node->callee()) && node->callee()->ToString() == "map";
  }

  // Convenience function that assumes the passed in annotation does not need
  // subtree conversion.
  absl::StatusOr<std::unique_ptr<Type>> Concretize(
      const TypeAnnotation* annotation,
      std::optional<const ParametricContext*> parametric_context) {
    return Concretize(annotation, parametric_context,
                      /*needs_conversion_before_eval=*/false, std::nullopt);
  }

  bool HasSumConstructionBinding(
      const Expr* expression,
      std::optional<const ParametricContext*> parametric_context) const {
    const std::optional<const BoundConstruction*> construction =
        table_.GetBoundConstruction(expression, parametric_context);
    return construction.has_value() &&
           std::holds_alternative<const SumVariant*>(
               (*construction)->declaration());
  }

  // Returns whether `CloneParametricExprOrType` would substitute any of
  // `resolved_parametrics` in `root`. Checks type variables and tuple indices
  // omitted by `GetChildren()`, as well as aliases used in member references
  // such as `T::member`. Like the cloner, does not follow type references to
  // their declarations.
  absl::StatusOr<bool> NeedsParametricSubstitution(
      const AstNode* root,
      const absl::flat_hash_map<const NameDef*, ExprOrType>&
          resolved_parametrics) {
    std::vector<const AstNode*> pending;
    if (!resolved_parametrics.empty()) {
      pending.push_back(root);
    }
    bool needs_substitution = false;
    while (!pending.empty() && !needs_substitution) {
      const AstNode* node = pending.back();
      pending.pop_back();
      const NameRef* name_ref = nullptr;
      const NameDef* name_def = nullptr;
      if (node->kind() == AstNodeKind::kNameRef) {
        name_ref = absl::down_cast<const NameRef*>(node);
      } else if (node->kind() == AstNodeKind::kTypeAnnotation) {
        const auto* annotation = absl::down_cast<const TypeAnnotation*>(node);
        if (annotation->IsAnnotation<TypeVariableTypeAnnotation>()) {
          name_ref = annotation->AsAnnotation<TypeVariableTypeAnnotation>()
                         ->type_variable();
        } else if (annotation->IsAnnotation<TypeRefTypeAnnotation>()) {
          const TypeDefinition& definition =
              annotation->AsAnnotation<TypeRefTypeAnnotation>()
                  ->type_ref()
                  ->type_definition();
          if (std::holds_alternative<TypeAlias*>(definition)) {
            name_def = &std::get<TypeAlias*>(definition)->name_def();
          }
        } else if (annotation->IsAnnotation<ElementTypeAnnotation>()) {
          const auto* element =
              annotation->AsAnnotation<ElementTypeAnnotation>();
          if (element->tuple_index().has_value()) {
            pending.push_back(*element->tuple_index());
          }
        }
      } else if (node->kind() == AstNodeKind::kColonRef) {
        XLS_ASSIGN_OR_RETURN(
            std::optional<const TypeVariableTypeAnnotation*> subject,
            GetTypeVariableTypeAnnotationForSubject(
                absl::down_cast<const ColonRef*>(node), import_data_));
        if (subject.has_value()) {
          name_ref = (*subject)->type_variable();
        }
      } else if (node->kind() == AstNodeKind::kNameDef) {
        const auto* definition = absl::down_cast<const NameDef*>(node);
        if (definition->definer() != nullptr &&
            definition->definer()->kind() == AstNodeKind::kTypeAnnotation) {
          pending.push_back(definition->definer());
        }
      }
      if (name_ref != nullptr &&
          std::holds_alternative<const NameDef*>(name_ref->name_def())) {
        name_def = std::get<const NameDef*>(name_ref->name_def());
      }
      needs_substitution =
          name_def != nullptr && resolved_parametrics.contains(name_def);
      if (!needs_substitution) {
        for (const AstNode* child : node->GetChildren(/*want_types=*/true)) {
          pending.push_back(child);
        }
      }
    }
    return needs_substitution;
  }

  absl::StatusOr<SumType::ZeroSelection> ValidateSemanticSumDiscriminants(
      const SumDef& sum_def,
      std::optional<const ParametricContext*> parametric_context,
      const absl::flat_hash_map<const NameDef*, ExprOrType>&
          resolved_parametrics) {
    std::vector<Expr*> discriminants;
    for (const SumVariant* variant : sum_def.variants()) {
      if (variant->discriminant().has_value()) {
        discriminants.push_back(*variant->discriminant());
      }
    }
    if (discriminants.empty() && sum_def.tag_type_annotation() != nullptr &&
        !sum_def.variants().empty()) {
      return TypeInferenceErrorStatusForAnnotation(
          sum_def.tag_type_annotation()->span(), sum_def.tag_type_annotation(),
          absl::Substitute(
              "Semantic sum `$0` may specify a tag type only when every "
              "variant has an explicit discriminant.",
              sum_def.identifier()),
          file_table_);
    }
    if (sum_def.variants().empty()) {
      return SumType::NoZeroVariant{};
    }
    if (discriminants.empty()) {
      return SumType::SelectedZeroVariant{
          std::cref(*sum_def.variants().front())};
    }
    XLS_RET_CHECK_EQ(discriminants.size(), sum_def.variants().size());
    if (sum_def.IsParametric()) {
      XLS_ASSIGN_OR_RETURN(
          discriminants,
          CloneAndPopulateParametricSumDiscriminants(
              sum_def, parametric_context, resolved_parametrics, module_,
              table_, import_data_, file_table_, *evaluator_));
      for (Expr* discriminant : discriminants) {
        XLS_RETURN_IF_ERROR(ConvertSubtree(
            discriminant, /*function=*/std::nullopt, parametric_context));
      }
    }

    XLS_ASSIGN_OR_RETURN(TypeInfo * type_info, GetTypeInfo(parametric_context));
    absl::flat_hash_set<std::string> seen_values;
    SumType::ZeroSelection zero_selection = SumType::NoZeroVariant{};
    for (int i = 0; i < discriminants.size(); ++i) {
      Expr* discriminant = discriminants[i];
      absl::StatusOr<InterpValue> evaluated_value =
          type_info->GetConstExpr(discriminant);
      if (!evaluated_value.ok()) {
        evaluated_value = ConstexprEvaluator::EvaluateToValue(
            &import_data_, type_info, &warning_collector_,
            table_.GetParametricEnv(parametric_context), discriminant);
        if (!evaluated_value.ok()) {
          return NotConstantErrorStatus(discriminant->span(), discriminant,
                                        file_table_);
        }
        type_info->NoteConstExpr(discriminant, *evaluated_value);
        if (!sum_def.IsParametric()) {
          type_info->NoteConstExpr(sum_def.variants()[i]->name_def(),
                                   *evaluated_value);
        }
      }
      XLS_ASSIGN_OR_RETURN(Bits bits, evaluated_value->GetBits());
      if (!seen_values.insert(bits.ToDebugString()).second) {
        return TypeInferenceErrorStatus(
            discriminant->span(), nullptr,
            absl::Substitute(
                "Semantic sum `$0` has duplicate discriminant `$1`.",
                sum_def.identifier(), discriminant->ToString()),
            file_table_);
      }
      if (bits.IsZero()) {
        zero_selection =
            SumType::SelectedZeroVariant{std::cref(*sum_def.variants()[i])};
      }
    }
    return zero_selection;
  }

  // Given an invocation of the `map` builtin, creates a FunctionTypeAnnotation
  // for the `mapper` argument
  absl::StatusOr<const FunctionTypeAnnotation*> CreateMapperFunctionType(
      const std::optional<const Function*> caller, Invocation* invocation,
      const ParametricContext* invocation_context) {
    table_.MarkHasFunctionalArgs(invocation);
    std::vector<ExprOrType> explicit_parametrics =
        invocation->explicit_parametrics();
    if (!explicit_parametrics.empty()) {
      return ArgCountMismatchErrorStatus(
          invocation->span(),
          absl::Substitute(
              "Expected 0 parametric arguments to `map` but got $0.",
              explicit_parametrics.size()),
          file_table_);
    }

    Expr* array_arg = invocation->args()[0];
    std::optional<const ParametricContext*> caller_context =
        invocation_context->parent_context();
    XLS_RETURN_IF_ERROR(ConvertSubtree(array_arg, caller, caller_context));
    XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> array_type,
                         resolver_->ResolveAndUnifyTypeAnnotationsForNode(
                             caller_context, array_arg));
    XLS_RET_CHECK(array_type.has_value());

    XLS_ASSIGN_OR_RETURN(
        Number * index,
        MakeTypeCheckedNumber(module_, table_, array_arg->span(), 0,
                              CreateU32Annotation(module_, array_arg->span())));
    Expr* array_of_0 = module_.Make<Index>(array_arg->span(), array_arg, index);
    Expr* mapper = invocation->args()[1];
    std::vector<Expr*> mapper_args{array_of_0};
    FunctionRef* function_ref = nullptr;
    if (mapper->kind() == AstNodeKind::kColonRef) {
      // This may be the `map(arr, ArrElementType::instance_method)` scenario
      // (see the additional check below). If that's the case, the mapper
      // invocation is `arr[0].instance_method()` and we wrap the ColonRef as a
      // FunctionRef in the actual map invocation.
      const auto* colon_ref = absl::down_cast<const ColonRef*>(mapper);
      XLS_ASSIGN_OR_RETURN(std::optional<const AstNode*> target,
                           ResolveColonRefTarget(colon_ref, caller_context));
      bool is_instance_method =
          target.has_value() && (*target)->kind() == AstNodeKind::kFunction &&
          absl::down_cast<const Function*>(*target)->IsMethod();
      function_ref = module_.Make<FunctionRef>(mapper->span(), mapper,
                                               std::vector<ExprOrType>{});
      function_ref->SetParentNonLexical(invocation);
      invocation->set_arg(1, function_ref);

      // Don't change the format of the fake invocation for `map(arr,
      // ArrElementType::static_method)`. In that case, the mapper invocation
      // should just be `ArrElementType::static_method(arr[0])` which is similar
      // to using a free function.
      if (is_instance_method) {
        VLOG(6) << "Replacing ColonRef mapper `" << colon_ref->ToString()
                << "` with attr in " << invocation->ToString();
        mapper =
            module_.Make<Attr>(mapper->span(), array_of_0, colon_ref->attr());
        mapper_args.clear();
        const auto* fn = absl::down_cast<const Function*>(*target);
        table_.AddFunctionalArgWithoutCurriedSelf(invocation, fn);
        // The member type of a derived method is resolved from its impl stub.
        if (fn->IsCompilerDerived() && fn->impl().has_value()) {
          std::optional<Function*> stub =
              (*fn->impl())->GetFunction(fn->identifier());
          if (stub.has_value()) {
            table_.AddFunctionalArgWithoutCurriedSelf(invocation, *stub);
          }
        }
      }
    } else if (mapper->kind() == AstNodeKind::kAttr) {
      // This is the `map(arr, obj_not_in_arr.instance_method)` case, which is
      // used by lambdas due to internal rewriting. Users may also directly
      // write things matching this pattern. For this, the mapper invocation
      // looks like `obj_not_in_arr.instance_method(arr[0])`, and we wrap the
      // Attr as a FunctionRef in the actual map invocation.
      mapper = module_.Make<FunctionRef>(mapper->span(), mapper,
                                         std::vector<ExprOrType>{});
      invocation->set_arg(1, mapper);
    }
    FunctionRef* mapper_fn = dynamic_cast<FunctionRef*>(mapper);
    std::vector<ExprOrType> mapper_explicit_parametrics;
    if (mapper_fn != nullptr && !mapper_fn->explicit_parametrics().empty()) {
      mapper_explicit_parametrics = mapper_fn->explicit_parametrics();
    }

    // Above, we have determined the appropriate pieces to put in a "fake"
    // mapper invocation for arr[0], which we use to infer the type of what it
    // yields. We put the pieces together and do that inference now.
    Invocation* mapper_invocation =
        module_.Make<Invocation>(mapper->span(), mapper, mapper_args,
                                 std::move(mapper_explicit_parametrics),
                                 /*in_parens=*/false, invocation);
    if (caller.has_value()) {
      // ConvertInvocation figures out the caller by querying the AST. We need
      // it to believe the fake invocation is in the caller of `map()`, in order
      // for it to correctly set up the implicit token requirements.
      mapper_invocation->SetParentNonLexical(const_cast<Function*>(*caller));
    }
    XLS_ASSIGN_OR_RETURN(
        const NameRef* mapper_invocation_var,
        table_.DefineInternalVariable(
            InferenceVariableKind::kType, const_cast<Invocation*>(invocation),
            absl::Substitute("internal_mapper_invocation_at_$0_in_$1",
                             invocation->span().ToString(file_table_),
                             invocation->owner()->name())));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(mapper_invocation, mapper_invocation_var));

    std::unique_ptr<PopulateTableVisitor> visitor =
        CreatePopulateTableVisitor(&module_, &table_, &import_data_,
                                   /*typecheck_imported_module=*/nullptr);
    XLS_RETURN_IF_ERROR(visitor->PopulateFromInvocation(mapper_invocation));

    XLS_RETURN_IF_ERROR(
        ConvertSubtree(mapper_invocation, caller, caller_context));
    XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> mapper_type,
                         resolver_->ResolveAndUnifyTypeAnnotationsForNode(
                             caller_context, mapper_invocation->callee()));
    XLS_RET_CHECK(mapper_type.has_value());

    // Now that we have run type inference on the fake invocation of the mapper
    // with arr[0], the relevant TypeInfo can answer `GetCallee(invocation)` for
    // that fake invocation. But that fake invocation is a hidden artifact in
    // here that we are now going to basically discard. Downstream things like
    // IR conversion will not have it at hand to ask what map arg 1 is invoking.
    // So we now expose the fake invocation callee in TypeInfo as the callee for
    // the node that stays in the "real" AST.
    if (invocation->args()[1]->kind() == AstNodeKind::kFunctionRef) {
      std::optional<const Function*> callee =
          table_.GetCalleeInCallerContext(mapper_invocation, caller_context);
      XLS_RET_CHECK(callee.has_value());
      XLS_ASSIGN_OR_RETURN(TypeInfo * ti, GetTypeInfo(caller_context));
      ti->SetCallee(absl::down_cast<const FunctionRef*>(invocation->args()[1]),
                    *callee);
    }
    return (*mapper_type)->AsAnnotation<FunctionTypeAnnotation>();
  }

  // Determines any implicit parametric values in the given `invocation`, and
  // generates its `ParametricEnv` in `converted_parametric_envs_`. Also
  // populates `parametric_value_exprs_` for the invocation.
  absl::StatusOr<ParametricEnv> GenerateParametricFunctionEnv(
      std::optional<const ParametricContext*> callee_struct_context,
      const ParametricContext* invocation_context,
      const Invocation* invocation) {
    absl::flat_hash_map<std::string, InterpValue> values;
    absl::flat_hash_set<const ParametricBinding*> implicit_parametrics;
    ParametricBindings bindings(invocation_context->parametric_bindings());
    const Function& callee =
        *std::get<ParametricInvocationDetails>(invocation_context->details())
             .callee;
    auto infer_pending_implicit_parametrics = [&]() -> absl::Status {
      if (implicit_parametrics.empty()) {
        return absl::OkStatus();
      }
      absl::flat_hash_map<std::string, InterpValue> new_values;
      XLS_ASSIGN_OR_RETURN(
          new_values, InferImplicitFunctionParametrics(
                          invocation_context, invocation,
                          callee.parametric_bindings(), implicit_parametrics));
      implicit_parametrics.clear();
      values.merge(std::move(new_values));
      return absl::OkStatus();
    };

    std::vector<ExprOrType> explicit_parametrics =
        invocation->explicit_parametrics();
    if (IsMapInvocation(invocation)) {
      XLS_ASSIGN_OR_RETURN(
          const FunctionTypeAnnotation* mapper_fn_type,
          CreateMapperFunctionType(std::get<ParametricInvocationDetails>(
                                       invocation_context->details())
                                       .caller,
                                   const_cast<Invocation*>(invocation),
                                   invocation_context));

      explicit_parametrics.push_back(
          const_cast<TypeAnnotation*>(mapper_fn_type->return_type()));
    }

    for (int i = 0; i < invocation_context->parametric_bindings().size(); i++) {
      const ParametricBinding* binding =
          invocation_context->parametric_bindings()[i];

      if (i < explicit_parametrics.size() &&
          binding->type_annotation()->IsAnnotation<GenericTypeAnnotation>()) {
        // This is a <T: type> reference
        ExprOrType actual_parametric_type = explicit_parametrics[i];
        const TypeAnnotation* type;
        if (std::holds_alternative<TypeAnnotation*>(actual_parametric_type)) {
          type = std::get<TypeAnnotation*>(actual_parametric_type);
        } else {
          Expr* expr = std::get<Expr*>(actual_parametric_type);
          XLS_RET_CHECK(expr->kind() == AstNodeKind::kColonRef);
          std::optional<const TypeAnnotation*> colon_ref_annotation =
              table_.GetTypeAnnotation(expr);
          XLS_RET_CHECK(colon_ref_annotation.has_value());
          type = *colon_ref_annotation;
        }

        XLS_ASSIGN_OR_RETURN(TypeInfo * actual_arg_ti,
                             GetTypeInfo(invocation_context->parent_context()));

        XLS_ASSIGN_OR_RETURN(type, CleanseGenericTypeArgument(
                                       invocation_context->parent_context(),
                                       *actual_arg_ti, type));
        XLS_RETURN_IF_ERROR(
            table_.AddTypeAnnotationToVariableForParametricContext(
                invocation_context, binding, type));
        values.emplace(binding->name_def()->identifier(),
                       InterpValue::MakeTypeReference(type));
        continue;
      }

      if (binding->type_annotation()->IsAnnotation<GenericTypeAnnotation>() &&
          i >= explicit_parametrics.size() &&
          binding->default_expr_or_type().has_value()) {
        XLS_RET_CHECK(std::holds_alternative<TypeAnnotation*>(
            *binding->default_expr_or_type()));
        const TypeAnnotation* default_type =
            std::get<TypeAnnotation*>(*binding->default_expr_or_type());
        XLS_RETURN_IF_ERROR(infer_pending_implicit_parametrics());
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* cleansed_type,
            CleanseGenericTypeArgument(invocation_context,
                                       *invocation_context->type_info(),
                                       default_type));
        XLS_RETURN_IF_ERROR(
            table_.AddTypeAnnotationToVariableForParametricContext(
                invocation_context, binding, cleansed_type));
        values.emplace(binding->name_def()->identifier(),
                       InterpValue::MakeTypeReference(cleansed_type));
        continue;
      }

      std::optional<ParametricContextScopedExpr> expr =
          table_.GetParametricValue(*binding->name_def(), *invocation_context);
      if (expr.has_value()) {
        // The expr may be a default expr which may use the inferred values of
        // any parametrics preceding it, so let's resolve any pending implicit
        // ones now.
        XLS_RETURN_IF_ERROR(infer_pending_implicit_parametrics());
        // Now evaluate the expr.
        if (binding->default_expr_or_type().has_value()) {
          // Convert the default expr even when unused, or we will not notice if
          // it has type errors. While we don't fundamentally need to care if
          // that happens, v1 does check.
          XLS_RETURN_IF_ERROR(
              ConvertSubtree(ToAstNode(*binding->default_expr_or_type()),
                             std::nullopt, invocation_context));
        }
        XLS_ASSIGN_OR_RETURN(InterpValue value, evaluator_->Evaluate(*expr));
        invocation_context->type_info()->NoteConstExpr(binding->name_def(),
                                                       value);
        values.emplace(binding->name_def()->identifier(), value);
        XLS_RETURN_IF_ERROR(PropagateGenericTypeToParametric(
            binding, const_cast<Expr*>(expr->expr()), expr->context(),
            invocation_context));
      } else {
        implicit_parametrics.insert(binding);
      }
    }

    // Resolve any implicit ones that are at the end of the list.
    XLS_RETURN_IF_ERROR(infer_pending_implicit_parametrics());

    // Set concrete types for the parametric bindings in `TypeInfo` (downstream
    // code uses these for proc parametrics), and create the value exprs. This
    // is basically an alternate format for the `ParametricEnv` that is more
    // readily useful for scrubbing the parametrics from type annotations.
    absl::flat_hash_map<const NameDef*, ExprOrType> actual_parametrics;
    for (const auto& [name, value] : values) {
      const ParametricBinding* binding = bindings.at(name);
      if (value.IsTypeReference()) {
        XLS_ASSIGN_OR_RETURN(const TypeAnnotation* type,
                             value.GetTypeReference());
        actual_parametrics.emplace(binding->name_def(),
                                   const_cast<TypeAnnotation*>(type));
      } else {
        XLS_ASSIGN_OR_RETURN(
            std::unique_ptr<Type> binding_type,
            Concretize(binding->type_annotation(), invocation_context));
        invocation_context->type_info()->SetItem(binding->name_def(),
                                                 *binding_type);
        auto local_span = [&]() {
          if (invocation->owner() == &module_ &&
              ValidateSpanModule(invocation->span(), module_)) {
            return invocation->span();
          }
          if (binding->owner() == &module_ &&
              ValidateSpanModule(invocation->span(), module_)) {
            return binding->span();
          }
          return module_.span();
        };
        XLS_ASSIGN_OR_RETURN(Expr * value_expr,
                             MakeTypeCheckedNumberOrEnumValue(
                                 module_, table_, local_span(), value,
                                 binding->type_annotation(), *binding_type));
        actual_parametrics.emplace(binding->name_def(), value_expr);
      }
    }

    if (callee_struct_context.has_value()) {
      absl::flat_hash_map<const NameDef*, ExprOrType> callee_struct_value_exprs;
      XLS_ASSIGN_OR_RETURN(
          callee_struct_value_exprs,
          table_.GetParametricValueExprs(*callee_struct_context));
      for (const auto& [name_def, expr] : callee_struct_value_exprs) {
        actual_parametrics.emplace(name_def, expr);
      }
      // If the callee is a method, any parametrics on the self parameter are
      // effectively part of the parametric environment for the invocation.
      if (callee.IsMethod() || callee.IsFunctionOnParametricStruct()) {
        ParametricEnv parent_env =
            table_.GetParametricEnv(*callee_struct_context);
        values.merge(parent_env.ToMap());
      }
      ParametricStructDetails details = std::get<ParametricStructDetails>(
          (*callee_struct_context)->details());
      XLS_RETURN_IF_ERROR(table_.AddStructBindingAnnotationsForContext(
          details.struct_or_proc_def, ParametricEnv(std::move(values)),
          invocation_context));
    }

    if (callee.IsInProc()) {
      for (const AstNode* child : (*callee.proc())->GetChildren(false)) {
        if (child->kind() == AstNodeKind::kConstAssert) {
          XLS_RETURN_IF_ERROR(
              ConvertSubtree(child, std::nullopt, invocation_context));
        }
      }
      for (const ProcMember* member : (*callee.proc())->members()) {
        XLS_RETURN_IF_ERROR(
            ConvertSubtree(member, std::nullopt, invocation_context));
      }
    }
    ParametricEnv env(std::move(values));
    table_.SetParametricEnv(invocation_context, env);
    table_.SetParametricValueExprs(invocation_context,
                                   std::move(actual_parametrics));
    return env;
  }

  // Attempts to infer the values of the specified implicit parametrics in an
  // invocation, using the types of the regular arguments being passed. If not
  // all of `implicit_parametrics` can be determined, this function returns an
  // error.
  absl::StatusOr<absl::flat_hash_map<std::string, InterpValue>>
  InferImplicitFunctionParametrics(
      const ParametricContext* invocation_context, const Invocation* invocation,
      const std::vector<ParametricBinding*>& all_parametrics,
      absl::flat_hash_set<const ParametricBinding*> implicit_parametrics) {
    VLOG(5) << "Inferring " << implicit_parametrics.size()
            << " implicit parametrics for invocation: "
            << ToString(invocation_context);
    const auto& context_data =
        std::get<ParametricInvocationDetails>(invocation_context->details());
    CHECK_NE(invocation, nullptr);
    const absl::Span<Param* const> formal_args = context_data.callee->params();
    const absl::Span<Expr* const> actual_args = invocation->args();
    TypeInfo* ti = invocation_context->type_info();
    std::vector<const TypeAnnotation*> formal_types;
    formal_types.reserve(formal_args.size());
    for (int i = 0; i < formal_args.size(); i++) {
      const Param* param = formal_args[i];

      // The implicit `self` argument of an instance method has no corresponding
      // actual arg, so we must leave it out in order for the formal args to
      // line up. It's also not part of the task here to try to infer the
      // parametrics of the struct referred to by `Self`; only the parametric
      // bindings belonging to the function.
      if (i == 0 &&
          param->type_annotation()->IsAnnotation<SelfTypeAnnotation>()) {
        continue;
      }
      formal_types.push_back(param->type_annotation());
    }

    XLS_ASSIGN_OR_RETURN(TypeInfo * actual_arg_ti,
                         GetTypeInfo(invocation_context->parent_context()));
    return InferImplicitParametrics(
        invocation->span(), invocation_context->parent_context(),
        invocation_context, all_parametrics, implicit_parametrics, formal_types,
        actual_args, ti, actual_arg_ti,
        /*pre_use_actual_arg=*/
        [&](const Expr* actual_arg) {
          // If an argument is essentially being used to figure out its own
          // formal type (due to the formal type depending on an implicit
          // parametric), then we need to convert the actual argument here,
          // before it is used to figure out the type. If it's having a known
          // formal type imposed on it, then `ConvertInvocation` will convert it
          // after deciding the formal type.
          TypeSystemTrace arg_trace =
              tracer_->TraceConvertActualArgument(actual_arg);
          return ConvertSubtree(actual_arg, context_data.caller,
                                invocation_context->parent_context(),
                                /*filter_param_type_annotations=*/true);
        },
        /*ignorable_parametrics=*/
        context_data.callee->LambdaReturnTypeParametrics());
  }

  // Attempts to infer the values of the specified implicit parametrics in an
  // invocation or struct instance, using the types of the regular arguments or
  // members being passed. If not all of `implicit_parametrics` can be
  // determined, this function returns an error. The
  // `caller_type_annotation_filter` allows the caller to filter some type
  // annotations of the actual arguments from consideration. The
  // `pre_use_actual_arg` callback allows the caller to be notified and do any
  // desired prework before some actual argument gets used to infer parametrics.
  // `ignorable_parametrics` will be resolved if possible, but if they cannot
  // be, no error will be produced.
  absl::StatusOr<absl::flat_hash_map<std::string, InterpValue>>
  InferImplicitParametrics(
      const Span& span,
      std::optional<const ParametricContext*> actual_arg_context,
      std::optional<const ParametricContext*> target_context,
      const std::vector<ParametricBinding*>& all_parametrics,
      absl::flat_hash_set<const ParametricBinding*> implicit_parametrics,
      absl::Span<const TypeAnnotation* const> formal_types,
      absl::Span<Expr* const> actual_args, TypeInfo* output_ti,
      TypeInfo* actual_arg_ti,
      absl::FunctionRef<absl::Status(const Expr*)> pre_use_actual_arg =
          [](const Expr*) { return absl::OkStatus(); },
      absl::flat_hash_set<const ParametricBinding*> ignorable_parametrics =
          {}) {
    TypeSystemTrace trace =
        tracer_->TraceInferImplicitParametrics(implicit_parametrics);
    absl::flat_hash_map<std::string, InterpValue> values;
    ParametricBindings bindings(implicit_parametrics);
    for (int i = 0; i < formal_types.size() && !implicit_parametrics.empty();
         i++) {
      std::optional<const NameRef*> actual_arg_type_var =
          table_.GetTypeVariable(actual_args[i]);
      if (!actual_arg_type_var.has_value()) {
        VLOG(6) << "The actual argument: `" << actual_args[i]->ToString()
                << "` has no type variable.";
        continue;
      }

      VLOG(6) << "Using type variable: " << (*actual_arg_type_var)->ToString();
      XLS_RETURN_IF_ERROR(pre_use_actual_arg(actual_args[i]));

      // In an example like `foo(3, other_stuff)`, we want to solve for
      // parametrics using `other_stuff` and not `3`; the reason being that
      // `other_stuff`, having a name, must have a type from some explicit
      // source. If we were to solve using the `3`, the solution would just be
      // one default assumption built on top of another (that u2 is a plausible
      // type because it fits that literal). Even in `foo(3)`, we opt to just
      // fail rather than trying to use the `3`.
      if (!VariableHasAnyExplicitTypeAnnotations(table_, actual_arg_context,
                                                 *actual_arg_type_var)) {
        VLOG(6) << "The actual argument: `" << actual_args[i]->ToString()
                << "` has no explicit type annotations.";
        continue;
      }

      XLS_ASSIGN_OR_RETURN(
          std::vector<const TypeAnnotation*> actual_arg_annotations,
          table_.GetTypeAnnotationsForTypeVariable(actual_arg_context,
                                                   *actual_arg_type_var));

      // The type variable for the actual argument should have at least one
      // annotation associated with it that came from the formal argument and is
      // therefore dependent on the parametric we are solving for. Let's unify
      // just the independent annotations(s) for the purposes of solving for the
      // variable.
      TypeAnnotationFilter filter =
          TypeAnnotationFilter::FilterParamTypes().Chain(
              TypeAnnotationFilter::FilterRefsToUnknownParametrics(
                  actual_arg_ti)
                  .Chain(
                      TypeAnnotationFilter::FilterFormalMemberTypes(&table_)));
      for (const TypeAnnotation* annotation : actual_arg_annotations) {
        VLOG(6) << "Pre-filtered actual arg annotation: "
                << annotation->ToString();
      }
      XLS_RETURN_IF_ERROR(resolver_->ResolveIndirectTypeAnnotations(
          actual_arg_context, actual_args[i], actual_arg_annotations, filter));
      if (actual_arg_annotations.empty()) {
        VLOG(6) << "The actual argument type variable: "
                << (*actual_arg_type_var)->ToString()
                << " has no independent type annotations.";
        continue;
      }

      XLS_ASSIGN_OR_RETURN(
          const TypeAnnotation* formal_type,
          resolver_->ResolveTypeRefs(target_context, actual_args[i],
                                     formal_types[i]));

      XLS_ASSIGN_OR_RETURN(
          const TypeAnnotation* actual_arg_type,
          resolver_->ResolveAndUnifyTypeAnnotations(
              actual_arg_context, actual_args[i], actual_arg_annotations,
              actual_args[i]->span(), TypeAnnotationFilter::None(),
              /*require_bits_like=*/false,
              /*used_error_handler=*/nullptr));
      XLS_RETURN_IF_ERROR(
          ConvertSubtree(actual_arg_type, std::nullopt, actual_arg_context));
      VLOG(5) << "Infer using actual type: " << actual_arg_type->ToString()
              << " and formal type: " << formal_type->ToString()
              << " with effective context: " << ToString(actual_arg_context);

      absl::StatusOr<absl::flat_hash_map<const ParametricBinding*,
                                         InterpValueOrTypeAnnotation>>
          resolved = SolveForParametrics(
              import_data_, actual_arg_type, formal_type, implicit_parametrics,
              [&](const TypeAnnotation* expected_type, const Expr* expr) {
                return evaluator_->Evaluate(ParametricContextScopedExpr(
                    actual_arg_context, expected_type, expr));
              });
      if (!resolved.ok()) {
        VLOG(3) << "Solution failed with " << resolved.status();

        // `SolveForParametrics` does not yield user-presentable errors. When it
        // errors, it means the formal and actual argument types are not
        // reconcilable.
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* direct_actual_arg_type,
            resolver_->ResolveIndirectTypeAnnotations(
                actual_arg_context, actual_args[i], actual_arg_type,
                TypeAnnotationFilter::None()));
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* direct_formal_arg_type,
            resolver_->ResolveIndirectTypeAnnotations(
                target_context, actual_args[i], formal_types[i],
                TypeAnnotationFilter::None()));

        XLS_RETURN_IF_ERROR(CheckFormalParametricConsistency(
            import_data_, direct_actual_arg_type));
        XLS_RETURN_IF_ERROR(CheckFormalParametricConsistency(
            import_data_, direct_formal_arg_type));

        absl::Status error = TypeMismatchError(
            actual_arg_context, direct_actual_arg_type, direct_formal_arg_type);
        AddSpanToStatusPayload(error, actual_args[i]->span(),
                               const_cast<FileTable&>(file_table_));

        if (error_handler_) {
          // Allow the error handler to produce a more descriptive error.
          ResolverErrorHandler resolver_error_handler(
              MakeResolverErrorHandler(error_handler_));
          std::vector<const TypeAnnotation*> annotations{actual_arg_type,
                                                         formal_types[i]};
          absl::StatusOr<const TypeAnnotation*> handler_result =
              resolver_error_handler(actual_arg_context, error, actual_args[i],
                                     absl::MakeSpan(annotations));

          // We don't currently support the handler fixing the problem here. It
          // would complicate the logic, and we don't know of a use case that
          // would want this. Note that the normal configuration has a handler
          // that never fixes errors.
          XLS_RET_CHECK(!handler_result.ok());

          // Yield the better error if the handler produced one; otherwise the
          // one from before we considered the error handler.
          return absl::IsUnimplemented(handler_result.status())
                     ? error
                     : handler_result.status();
        }

        return error;
      }
      for (auto& [binding, value_or_type] : *resolved) {
        VLOG(5) << "Inferred implicit parametric value: "
                << ToString(value_or_type)
                << " for binding: " << binding->identifier()
                << " using function argument: `" << actual_args[i]->ToString()
                << "` of actual type: " << actual_arg_type->ToString();
        implicit_parametrics.erase(binding);
        if (std::holds_alternative<InterpValue>(value_or_type)) {
          InterpValue& value = std::get<InterpValue>(value_or_type);
          output_ti->NoteConstExpr(binding->name_def(), value);
          values.emplace(binding->identifier(), std::move(value));
        } else {
          XLS_ASSIGN_OR_RETURN(
              const TypeAnnotation* type,
              CleanseGenericTypeArgument(
                  actual_arg_context, *actual_arg_ti,
                  std::get<const TypeAnnotation*>(value_or_type)));
          InterpValue type_ref = InterpValue::MakeTypeReference(type);
          values.emplace(binding->identifier(), type_ref);
          output_ti->NoteConstExpr(binding->name_def(), type_ref);
          if (target_context.has_value()) {
            XLS_RETURN_IF_ERROR(
                table_.AddTypeAnnotationToVariableForParametricContext(
                    target_context, binding, type));
          }
        }
      }
    }
    for (const ParametricBinding* binding : ignorable_parametrics) {
      implicit_parametrics.erase(binding);
    }
    if (!implicit_parametrics.empty()) {
      // Output unresolved parametrics in the order they appear in source code.
      std::vector<std::string> binding_names;
      for (const ParametricBinding* parametric : all_parametrics) {
        if (implicit_parametrics.contains(parametric)) {
          binding_names.push_back(parametric->identifier());
        }
      }
      CHECK(binding_names.size() == implicit_parametrics.size());
      return TypeInferenceErrorStatus(
          span, /*type=*/nullptr,
          absl::Substitute("Could not infer parametric(s): $0 of $1; target "
                           "context: $2; module: $3",
                           absl::StrJoin(binding_names, ", "),
                           GetParametricBindingOwnerDescription(
                               *implicit_parametrics.begin()),
                           ToString(target_context), module_.name()),
          file_table_);
    }
    return values;
  }

  //  In the case of a generically-typed parametric, e.g.
  //   struct<T: type, C: T> ...
  //  propagate the type of C to T.
  absl::Status PropagateGenericTypeToParametric(
      const ParametricBinding* binding, ExprOrType value_expr,
      std::optional<const ParametricContext*> expr_context,
      std::optional<const ParametricContext*> parametric_context) {
    if (!binding->type_annotation()
             ->IsAnnotation<TypeVariableTypeAnnotation>()) {
      return absl::OkStatus();
    }
    if (!binding->type_annotation()
             ->AsAnnotation<TypeVariableTypeAnnotation>()
             ->IsGeneric()) {
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> ta,
                         resolver_->ResolveAndUnifyTypeAnnotationsForNode(
                             expr_context, ToAstNode(value_expr)));
    if (ta.has_value()) {
      VLOG(6) << "Propagating type " << (*ta)->ToString()
              << " to type variable: " << binding->type_annotation()->ToString()
              << " in context " << ToString(parametric_context);
      return table_.AddTypeAnnotationToVariableForParametricContext(
          parametric_context,
          binding->type_annotation()
              ->AsAnnotation<TypeVariableTypeAnnotation>()
              ->type_variable(),
          *ta);
    }
    return absl::OkStatus();
  }

  // Replaces parametrics and constants in a `type` which is being passed
  // (explicitly or implicitly) as a type parametric. This is necessary because
  // it amounts to passing the type over a parametric context boundary. For
  // example,
  //
  // fn g<T: type>(value: T) { ... }
  // fn f<A: u32>(value: uN[A]) { g<uN[A]>(value); }
  // fn main() { f(u5:1); }
  //
  // Here there is an invocation context for `f` in which `A=5`, and there is an
  // invocation context for `g` in which `A` does not exist. If we just add the
  // type annotation `uN[A]` to the type variable `T` for the `g` invocation
  // context (which is how types are passed as parametrics), then when `T` is
  // unified in the `g` context, `A` will fail to evaluate. So, using this
  // helper, we instead turn `uN[A]` into `uN[5]` before adding it to `T` in
  // this scenario.
  absl::StatusOr<const TypeAnnotation*> CleanseGenericTypeArgument(
      std::optional<const ParametricContext*> parametric_context,
      const TypeInfo& ti, const TypeAnnotation* type) {
    XLS_ASSIGN_OR_RETURN(
        type, resolver_->ResolveIndirectTypeAnnotations(
                  parametric_context, /*context_node=*/std::nullopt, type,
                  TypeAnnotationFilter::None()));

    std::vector<std::pair<const NameRef*, const NameDef*>> refs;
    XLS_ASSIGN_OR_RETURN(refs, CollectReferencedUnder(type));
    absl::flat_hash_map<const NameDef*, ExprOrType> values;
    for (const auto& [ref, def] : refs) {
      if (ref->parent() && ref->parent()->kind() == AstNodeKind::kColonRef) {
        continue;
      }
      std::optional<InterpValue> value = ti.GetConstExprOption(def);
      if (value.has_value()) {
        std::optional<Number*> literal =
            ConvertToNumberIfBitsLike(*ref->owner(), ref->span(), *value);
        if (literal.has_value()) {
          XLS_ASSIGN_OR_RETURN(
              (std::optional<const TypeAnnotation*> explicit_annotation),
              GetExplicitTypeAnnotation(table_, parametric_context, def));
          if (explicit_annotation.has_value()) {
            XLS_ASSIGN_OR_RETURN(
                AstNode * cloned_type,
                table_.Clone(*explicit_annotation,
                             &PreserveTypeDefinitionsReplacer, ref->owner()));
            (*literal)->SetTypeAnnotation(
                absl::down_cast<TypeAnnotation*>(cloned_type),
                /*update_span=*/false);
          }
          values.emplace(def, *literal);
        }
      }
    }

    return GetParametricFreeType(type, std::move(values),
                                 parametric_context.has_value()
                                     ? (*parametric_context)->self_type()
                                     : std::nullopt);
  }

  // Validates the evaluated `value` of a struct or sum type parametric against
  // its concrete declared type, `binding_type`. Returns OK on a match or a
  // type error at `span` on a mismatch. Numeric fit alone is insufficient:
  // bit widths and signedness must match, as must enum identity and
  // representation for enum values.
  absl::Status ValidateAggregateParametricValue(const InterpValue& value,
                                                const Type& binding_type,
                                                const Span& span) {
    struct EnumTypeVisitor : public TypeVisitorWithDefault {
      absl::Status HandleEnum(const EnumType& type) override {
        enum_type = &type;
        return absl::OkStatus();
      }
      const EnumType* enum_type = nullptr;
    };
    EnumTypeVisitor visitor;
    XLS_RETURN_IF_ERROR(binding_type.Accept(visitor));
    const EnumType* enum_type = visitor.enum_type;
    if (enum_type != nullptr || value.IsEnum() || value.IsTypeReference()) {
      std::optional<InterpValue::EnumData> enum_data = value.GetEnumData();
      bool matches = false;
      if (enum_type != nullptr && enum_data.has_value() &&
          enum_data->def == &enum_type->nominal_type()) {
        XLS_ASSIGN_OR_RETURN(int64_t expected_width,
                             enum_type->size().GetAsInt64());
        matches = enum_data->value.bit_count() == expected_width &&
                  enum_data->is_signed == enum_type->is_signed();
      }
      if (!matches) {
        return TypeInferenceErrorStatus(
            span, &binding_type,
            absl::Substitute("Parametric value `$0` does not match type `$1`.",
                             value.ToString(), binding_type.ToString()),
            file_table_);
      }
    } else {
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> actual_type,
                           Type::FromInterpValue(value));
      std::optional<BitsLikeProperties> actual_bits = GetBitsLike(*actual_type);
      std::optional<BitsLikeProperties> expected_bits =
          GetBitsLike(binding_type);
      if (actual_bits.has_value() && expected_bits.has_value()) {
        if (actual_bits->size != expected_bits->size) {
          return BitCountMismatchErrorStatus(*actual_type, binding_type, span,
                                             span, file_table_);
        }
        if (actual_bits->is_signed != expected_bits->is_signed) {
          return SignednessMismatchErrorStatus(*actual_type, binding_type, span,
                                               span, file_table_);
        }
      } else if (*actual_type != binding_type) {
        return TypeMismatchErrorStatus(*actual_type, binding_type, span, span,
                                       file_table_);
      }
    }
    return absl::OkStatus();
  }

  // Returns a struct's or sum's parametric arguments in declaration order and
  // records their values in `instance_type_info`. Uses explicit arguments and
  // defaults, inferring the rest from member types or the types of explicit
  // value arguments.
  //
  // Processes a binding like `V: T` last if `T` is a type parameter. Before
  // applying a default, infers pending arguments the default can refer to. Uses
  // `parent_context` for defaults and member expressions and
  // `concretize_context` to determine the types of value parameters.
  absl::StatusOr<std::vector<ExprOrType>> ResolveAggregateParametrics(
      Module& module, const Span& span,
      std::optional<const ParametricContext*> parent_context,
      std::optional<const ParametricContext*> concretize_context,
      const std::vector<ParametricBinding*>& formal_bindings,
      const std::vector<InterpValue>& explicit_parametrics,
      absl::Span<const TypeAnnotation* const> formal_member_types,
      absl::Span<Expr* const> actual_member_exprs, TypeInfo* instance_type_info,
      TypeInfo* actual_arg_ti,
      absl::FunctionRef<absl::Status()> check_inference_evidence) {
    absl::flat_hash_map<const NameDef*, ExprOrType> resolved_parametrics;
    auto set_value = [&](const ParametricBinding* binding,
                         const InterpValue& value) -> absl::Status {
      if (binding->type_annotation()->IsAnnotation<GenericTypeAnnotation>()) {
        XLS_ASSIGN_OR_RETURN(const TypeAnnotation* type,
                             value.GetTypeReference());
        resolved_parametrics.emplace(binding->name_def(),
                                     const_cast<TypeAnnotation*>(type));
      } else {
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* binding_annotation,
            GetParametricFreeType(binding->type_annotation(),
                                  resolved_parametrics,
                                  /*real_self_type=*/std::nullopt,
                                  /*clone_if_no_parametrics=*/false));
        if (IsTvtaToGeneric(binding->type_annotation())) {
          XLS_RETURN_IF_ERROR(
              table_.AddTypeAnnotationToVariableForParametricContext(
                  concretize_context,
                  binding->type_annotation()
                      ->AsAnnotation<TypeVariableTypeAnnotation>()
                      ->type_variable(),
                  binding_annotation));
        }
        XLS_ASSIGN_OR_RETURN(
            std::unique_ptr<Type> binding_type,
            Concretize(binding_annotation, concretize_context));
        XLS_RETURN_IF_ERROR(
            ValidateAggregateParametricValue(value, *binding_type, span));
        instance_type_info->SetItem(binding->name_def(), *binding_type);
        // An annotation being unified may come from another module. New
        // literals need a span in the module that owns those literals.
        const Span& local_span =
            binding->owner() == &module ? binding->span() : module.span();
        XLS_ASSIGN_OR_RETURN(Expr * value_expr,
                             MakeTypeCheckedNumberOrEnumValue(
                                 module, table_, local_span, value,
                                 binding_annotation, *binding_type));
        resolved_parametrics.emplace(binding->name_def(), value_expr);
      }
      instance_type_info->NoteConstExpr(binding->name_def(), value);
      return absl::OkStatus();
    };

    absl::flat_hash_set<const ParametricBinding*> implicit_parametrics;
    auto infer_pending_implicit_parametrics = [&]() -> absl::Status {
      if (implicit_parametrics.empty()) {
        return absl::OkStatus();
      }
      XLS_RETURN_IF_ERROR(check_inference_evidence());
      XLS_ASSIGN_OR_RETURN(
          (absl::flat_hash_map<std::string, InterpValue> new_values),
          InferImplicitParametrics(
              span, parent_context, /*target_context=*/std::nullopt,
              formal_bindings, implicit_parametrics, formal_member_types,
              actual_member_exprs, instance_type_info, actual_arg_ti,
              [&](const Expr* actual_arg) {
                if (actual_arg != nullptr &&
                    actual_arg->kind() == AstNodeKind::kInvocation &&
                    !HasSumConstructionBinding(actual_arg, parent_context)) {
                  return ConvertSubtree(actual_arg, std::nullopt,
                                        parent_context);
                }
                return absl::OkStatus();
              }));
      for (int i : GetBindingIndicesWithGenericTvtasLast(formal_bindings)) {
        const ParametricBinding* binding = formal_bindings[i];
        if (implicit_parametrics.contains(binding)) {
          XLS_RETURN_IF_ERROR(
              set_value(binding, new_values.at(binding->identifier())));
        }
      }
      implicit_parametrics.clear();
      return absl::OkStatus();
    };

    for (int i : GetBindingIndicesWithGenericTvtasLast(formal_bindings)) {
      const ParametricBinding* binding = formal_bindings[i];
      if (i < explicit_parametrics.size()) {
        if (IsTvtaToGeneric(binding->type_annotation())) {
          XLS_RETURN_IF_ERROR(infer_pending_implicit_parametrics());
        }
        XLS_RETURN_IF_ERROR(set_value(binding, explicit_parametrics[i]));
      } else if (binding->default_expr_or_type().has_value()) {
        XLS_RETURN_IF_ERROR(infer_pending_implicit_parametrics());
        const ExprOrType default_value = *binding->default_expr_or_type();
        if (std::holds_alternative<Expr*>(default_value)) {
          Expr* default_expr = std::get<Expr*>(default_value);
          const TypeAnnotation* binding_annotation = binding->type_annotation();
          XLS_ASSIGN_OR_RETURN(
              bool substitute_default,
              NeedsParametricSubstitution(default_expr, resolved_parametrics));
          XLS_ASSIGN_OR_RETURN(bool substitute_annotation,
                               NeedsParametricSubstitution(
                                   binding_annotation, resolved_parametrics));
          if (substitute_default || substitute_annotation) {
            XLS_ASSIGN_OR_RETURN(ExprOrType cloned_annotation,
                                 CloneParametricExprOrType(
                                     binding->type_annotation(), parent_context,
                                     resolved_parametrics, module_, table_,
                                     import_data_, file_table_, *evaluator_));
            binding_annotation = std::get<TypeAnnotation*>(cloned_annotation);
            XLS_ASSIGN_OR_RETURN(
                ExprOrType cloned_default,
                CloneParametricExprOrType(
                    default_value, parent_context, resolved_parametrics,
                    module_, table_, import_data_, file_table_, *evaluator_));
            default_expr = std::get<Expr*>(cloned_default);
            // A raw clone has no declaration constraints. Restore the binding's
            // expected type before population adds the expression's own types,
            // so an untyped default retains the binding's width.
            XLS_ASSIGN_OR_RETURN(const NameRef* default_type_variable,
                                 table_.DefineInternalVariable(
                                     InferenceVariableKind::kType, default_expr,
                                     "instantiated_parametric_default"));
            XLS_RETURN_IF_ERROR(
                table_.SetTypeVariable(default_expr, default_type_variable));
            XLS_RETURN_IF_ERROR(
                table_.SetTypeAnnotation(default_expr, binding_annotation));
            std::unique_ptr<PopulateTableVisitor> visitor =
                CreatePopulateTableVisitor(
                    &module_, &table_, &import_data_,
                    /*typecheck_imported_module=*/nullptr);
            XLS_RETURN_IF_ERROR(
                visitor->PopulateFromTypeAnnotation(binding_annotation));
            XLS_RETURN_IF_ERROR(visitor->PopulateFromExpr(default_expr));
          }
          // Reusing the original default preserves its declaration constraints
          // and cached constexpr value. Evaluate it in the caller's context
          // even if the instance's `TypeInfo` has a different parent.
          XLS_ASSIGN_OR_RETURN(
              InterpValue value,
              evaluator_->Evaluate(ParametricContextScopedExpr(
                  parent_context, binding_annotation, default_expr)));
          XLS_RETURN_IF_ERROR(set_value(binding, value));
        } else {
          XLS_ASSIGN_OR_RETURN(
              const TypeAnnotation* default_type,
              GetParametricFreeType(std::get<TypeAnnotation*>(default_value),
                                    resolved_parametrics,
                                    /*real_self_type=*/std::nullopt,
                                    /*clone_if_no_parametrics=*/false));
          XLS_ASSIGN_OR_RETURN(
              const TypeAnnotation* cleansed_type,
              CleanseGenericTypeArgument(parent_context, *instance_type_info,
                                         default_type));
          XLS_RETURN_IF_ERROR(set_value(
              binding, InterpValue::MakeTypeReference(cleansed_type)));
        }
      } else {
        implicit_parametrics.insert(binding);
      }
    }
    XLS_RETURN_IF_ERROR(infer_pending_implicit_parametrics());

    std::vector<ExprOrType> result;
    result.reserve(formal_bindings.size());
    for (const ParametricBinding* binding : formal_bindings) {
      result.push_back(resolved_parametrics.at(binding->name_def()));
    }
    return result;
  }

  absl::StatusOr<const BoundConstruction*> GetOrCreateStructConstruction(
      const StructInstanceBase* instance, const StructDefBase& def,
      std::optional<const ParametricContext*> parent_context) {
    const std::optional<const BoundConstruction*> existing =
        table_.GetBoundConstruction(instance, parent_context);
    if (existing.has_value()) {
      XLS_RET_CHECK((*existing)->declaration() == AggregateDeclaration(&def));
      return *existing;
    }
    const bool allows_missing_members =
        def.kind() == AstNodeKind::kStructDef &&
        absl::down_cast<const StructDef*>(&def)->is_domain_struct();
    XLS_ASSIGN_OR_RETURN(
        NamedFieldCorrespondence correspondence,
        ValidateAndBindNamedMembers(
            instance->span(), instance->members(), def.named_fields(),
            def.identifier(), /*is_struct=*/true,
            instance->requires_all_members() && !allows_missing_members,
            file_table_,
            /*allow_default_io_members=*/def.kind() == AstNodeKind::kProcDef));
    return table_.RegisterBoundConstruction(
        BoundConstruction(instance, &def, std::move(correspondence)),
        parent_context);
  }

  absl::StatusOr<const TypeAnnotation*> InstantiateParametricStruct(
      Module& module, const Span& span,
      std::optional<const ParametricContext*> parent_context,
      const StructDefBase& def,
      const std::vector<InterpValue>& explicit_parametrics,
      std::optional<const StructInstanceBase*> instantiator_node) override {
    VLOG(6) << "Instantiate parametric struct `" << def.identifier()
            << "` with parent context: " << ToString(parent_context) << " and "
            << explicit_parametrics.size()
            << " explicit parametrics from module: " << module.name();

    XLS_ASSIGN_OR_RETURN(TypeInfo * instance_parent_ti,
                         GetTypeInfo(parent_context));
    XLS_ASSIGN_OR_RETURN(TypeInfo * actual_arg_ti, GetTypeInfo(parent_context));
    absl::flat_hash_map<std::string, InterpValue> parametrics_map;
    for (int i = 0; i < explicit_parametrics.size(); i++) {
      parametrics_map.emplace(def.parametric_bindings()[i]->identifier(),
                              explicit_parametrics[i]);
    }
    ParametricEnv env(parametrics_map);
    std::optional<InferenceTable::StructContextResult> context_result =
        table_.GetCachedParametricStructContext(&def, env);

    TypeInfo* instance_type_info;
    std::optional<const ParametricContext*> concretize_context = parent_context;
    if (context_result.has_value()) {
      instance_type_info = context_result->context->type_info();
      concretize_context = context_result->context;
    } else {
      // If the context is not yet cached, create a temporary TypeInfo to
      // instantiate the struct for now. At this stage, we may not have full
      // information to create the parametric context and add all relevant
      // information for the table.
      XLS_ASSIGN_OR_RETURN(
          instance_type_info,
          import_data_.type_info_owner().New(
              file_table_, absl::StrCat("struct_", def.identifier()),
              instance_parent_ti));
    }
    std::vector<const TypeAnnotation*> formal_member_types;
    std::vector<Expr*> actual_member_exprs;
    if (instantiator_node.has_value()) {
      XLS_ASSIGN_OR_RETURN(const BoundConstruction* construction,
                           GetOrCreateStructConstruction(*instantiator_node,
                                                         def, parent_context));
      for (int64_t i = 0; i < construction->member_count(); ++i) {
        const StructMemberNode* member = def.members()[i];
        const std::optional<const Expr*> actual = construction->GetMember(i);
        if (actual.has_value()) {
          formal_member_types.push_back(member->type());
          actual_member_exprs.push_back(const_cast<Expr*>(*actual));
        } else if ((*instantiator_node)->kind() ==
                   AstNodeKind::kSplatStructInstance) {
          const auto* splat =
              absl::down_cast<const SplatStructInstance*>(*instantiator_node);
          // Keep the field marked as omitted in the binding. The synthetic
          // initializer from the splatted struct is only needed to infer
          // parametrics.
          XLS_ASSIGN_OR_RETURN(
              Expr * initializer,
              CreateInitializerForSplattedStructMember(*splat, *member));
          formal_member_types.push_back(member->type());
          actual_member_exprs.push_back(initializer);
        }
      }
      // The type of an explicit value argument can help infer a type parameter
      // used in its formal parameter's annotation.
      XLS_ASSIGN_OR_RETURN(
          std::optional<StructOrProcRef> struct_or_proc_ref,
          GetStructOrProcRef((*instantiator_node)->struct_ref(), import_data_));
      XLS_RET_CHECK(struct_or_proc_ref.has_value());
      for (int i = 0; i < struct_or_proc_ref->parametrics.size(); ++i) {
        ExprOrType parametric = struct_or_proc_ref->parametrics[i];
        if (std::holds_alternative<Expr*>(parametric)) {
          formal_member_types.push_back(
              struct_or_proc_ref->def->parametric_bindings()[i]
                  ->type_annotation());
          actual_member_exprs.push_back(std::get<Expr*>(parametric));
        }
      }
    }

    auto check_inference_evidence = [&]() -> absl::Status {
      if (!instantiator_node.has_value()) {
        return TypeInferenceErrorStatus(
            span, /*type=*/nullptr,
            absl::Substitute(
                "Reference to parametric struct type `$0` must have all "
                "parametrics specified in this context. Implicit struct "
                "parametrics are only allowed in struct instance expressions.",
                def.identifier()),
            file_table_);
      } else {
        return absl::OkStatus();
      }
    };
    XLS_ASSIGN_OR_RETURN(
        std::vector<ExprOrType> resolved_parametrics,
        ResolveAggregateParametrics(
            module, span, parent_context, concretize_context,
            def.parametric_bindings(), explicit_parametrics,
            formal_member_types, actual_member_exprs, instance_type_info,
            actual_arg_ti, check_inference_evidence));
    return CreateStructOrProcAnnotation(
        module_, const_cast<StructDefBase*>(&def), resolved_parametrics,
        instantiator_node);
  }

  absl::StatusOr<const TypeAnnotation*> InstantiateParametricSum(
      Module& module, const Span& span,
      std::optional<const ParametricContext*> parent_context,
      const SumDef& sum_def,
      const std::vector<InterpValue>& explicit_parametrics,
      absl::Span<const SumConstructorExpr> instantiator_nodes) override {
    VLOG(6) << "Instantiate parametric sum `" << sum_def.identifier()
            << "` with parent context: " << ToString(parent_context) << " and "
            << explicit_parametrics.size()
            << " explicit parametrics from module: " << module.name();

    XLS_ASSIGN_OR_RETURN(TypeInfo * instance_parent_ti,
                         GetTypeInfo(parent_context));
    XLS_ASSIGN_OR_RETURN(TypeInfo * actual_arg_ti, GetTypeInfo(parent_context));
    XLS_ASSIGN_OR_RETURN(
        TypeInfo * instance_type_info,
        import_data_.type_info_owner().New(
            file_table_, absl::StrCat("sum_", sum_def.identifier()),
            instance_parent_ti));

    std::vector<const TypeAnnotation*> formal_member_types;
    std::vector<Expr*> actual_member_exprs;
    for (SumConstructorExpr expression : instantiator_nodes) {
      const std::optional<const BoundConstruction*> construction =
          table_.GetBoundConstruction(expression, parent_context);
      XLS_RET_CHECK(construction.has_value());
      XLS_RET_CHECK(std::holds_alternative<const SumVariant*>(
          (*construction)->declaration()));
      const SumVariant* variant =
          std::get<const SumVariant*>((*construction)->declaration());
      XLS_RET_CHECK_EQ(variant->parent(), &sum_def);
      for (int64_t i = 0; i < (*construction)->member_count(); ++i) {
        const std::optional<const Expr*> actual = (*construction)->GetMember(i);
        XLS_RET_CHECK(actual.has_value());
        formal_member_types.push_back(
            variant->is_tuple() ? variant->tuple_members()[i]
                                : variant->struct_members()[i]->type());
        actual_member_exprs.push_back(const_cast<Expr*>(*actual));
      }
    }

    auto check_inference_evidence = [&]() -> absl::Status {
      if (formal_member_types.empty()) {
        return TypeInferenceErrorStatus(
            span, /*type=*/nullptr,
            absl::Substitute(
                "Reference to parametric sum type `$0` must have all "
                "parametrics specified when its constructor supplies no "
                "payload evidence.",
                sum_def.identifier()),
            file_table_);
      } else {
        return absl::OkStatus();
      }
    };
    XLS_ASSIGN_OR_RETURN(
        std::vector<ExprOrType> resolved_parametrics,
        ResolveAggregateParametrics(
            module, span, parent_context, /*concretize_context=*/parent_context,
            sum_def.parametric_bindings(), explicit_parametrics,
            formal_member_types, actual_member_exprs, instance_type_info,
            actual_arg_ti, check_inference_evidence));
    // All parametrics are now resolved, so retaining any one constructor as the
    // origin is sufficient.
    const std::optional<SumConstructorExpr> instantiator_node =
        instantiator_nodes.empty()
            ? std::nullopt
            : std::make_optional(instantiator_nodes.back());
    return CreateSumAnnotation(module_, const_cast<SumDef*>(&sum_def),
                               resolved_parametrics, instantiator_node);
  }

  // Creates a member initializer `Expr` for a splatted member of a struct
  // instance.
  //
  // For example, given a struct like:
  //   `Foo { a: u32, b: u8, c: u16 }`
  // and an instance expression like:
  //   `Foo { a: 5, ..x }`
  // the intent is `Foo { a: 5, b: x.b, c: x.c }`.
  //
  // It may be useful, e.g. for parametric inference, to actually have the `x.b`
  // and `x.c` expressions internally, so that the splatted struct instance can
  // be treated the same as a longhand one. This function creates that `Expr`
  // for the given `member`, populating the inference table as if it had been in
  // the source code.
  absl::StatusOr<Expr*> CreateInitializerForSplattedStructMember(
      const SplatStructInstance& instance, const StructMemberNode& member) {
    Expr* splatted = instance.splatted();
    if (splatted->kind() == AstNodeKind::kInvocation) {
      // If the splatted node is an invocation, clone it to preserve the
      // parentage of the original invocation node.
      XLS_ASSIGN_OR_RETURN(AstNode * clone, table_.Clone(instance.splatted(),
                                                         &NoopCloneReplacer));
      splatted = absl::down_cast<Expr*>(clone);
    }
    Expr* expr = module_.Make<Attr>(instance.span(), splatted, member.name());
    XLS_ASSIGN_OR_RETURN(
        const NameRef* type_variable,
        table_.DefineInternalVariable(
            InferenceVariableKind::kType, expr,
            absl::Substitute("internal_type_splatted_member_$0_at_$1_in_$2",
                             member.name(),
                             instance.span().ToString(file_table_),
                             instance.owner()->name()),
            member.type()));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(expr, type_variable));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(expr, member.type()));
    return expr;
  }

  absl::StatusOr<absl::flat_hash_map<const NameDef*, ExprOrType>>
  GetStructParametricAndConstantMap(
      std::optional<const ParametricContext*> struct_context) {
    XLS_RET_CHECK(struct_context.has_value());
    const StructDefBase* struct_or_proc_def =
        std::get<ParametricStructDetails>((*struct_context)->details())
            .struct_or_proc_def;
    absl::flat_hash_map<const NameDef*, ExprOrType> parametrics_and_constants;
    std::vector<ParametricBinding*> bindings =
        struct_or_proc_def->parametric_bindings();
    for (int i = 0; i < bindings.size(); i++) {
      const ParametricBinding* binding = bindings[i];
      if (binding->type_annotation()->IsAnnotation<GenericTypeAnnotation>()) {
        XLS_ASSIGN_OR_RETURN(
            TypeAnnotation * type,
            table_.GetGenericType(struct_context, binding->name_def()));
        parametrics_and_constants.emplace(binding->name_def(), type);
      } else {
        XLS_ASSIGN_OR_RETURN(
            InterpValue value,
            (*struct_context)->type_info()->GetConstExpr(binding->name_def()));
        std::optional<Number*> literal =
            ConvertToNumberIfBitsLike(module_, binding->span(), value);
        XLS_RET_CHECK(literal.has_value());
        parametrics_and_constants.emplace(binding->name_def(), *literal);
      }
    }

    // If there is an impl, load the impl constants into the map as
    // well.
    if (struct_or_proc_def->impl().has_value()) {
      for (const ConstantDef* constant :
           (*struct_or_proc_def->impl())->GetConstants()) {
        std::optional<InterpValue> value =
            (*struct_context)
                ->type_info()
                ->GetConstExprOption(constant->name_def());
        // Note: there is a value in all cases except potentially if we are
        // doing this part way through the creation of the parametric struct
        // context. In that case the logic creating the context would be earlier
        // in the member list than this constant, and not need its value yet.
        if (value.has_value()) {
          std::optional<Number*> literal =
              ConvertToNumberIfBitsLike(module_, constant->span(), *value);
          if (literal.has_value()) {
            parametrics_and_constants.emplace(constant->name_def(), *literal);
          }
        }
      }

      for (const TypeAlias* alias :
           (*struct_or_proc_def->impl())->GetTypeAliases()) {
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* parametric_free_type,
            GetParametricFreeType(
                &alias->type_annotation(), parametrics_and_constants,
                struct_context.has_value() ? (*struct_context)->self_type()
                                           : std::nullopt));
        parametrics_and_constants.emplace(
            &alias->name_def(),
            const_cast<TypeAnnotation*>(parametric_free_type));
      }
    }

    return parametrics_and_constants;
  }

  // Converts the type of the given struct `member` into one that has any
  // `NameRef`s to struct parametrics or parametric impl constants replaced with
  // their values, derived from `struct_or_proc_ref.parametrics`. For example,
  // if the member type is `uN[N][C]`, where `N` is a parametric with the value
  // 32, and `C` is a constant that is not a struct or impl member, this would
  // return `uN[32][C]`.
  absl::StatusOr<const TypeAnnotation*> GetParametricFreeStructMemberType(
      std::optional<const ParametricContext*> struct_context,
      const StructOrProcRef& struct_or_proc_ref,
      const TypeAnnotation* member_type) final {
    if (!struct_or_proc_ref.def->IsParametric()) {
      return member_type;
    }
    CHECK_GE(struct_or_proc_ref.def->parametric_bindings().size(),
             struct_or_proc_ref.parametrics.size());
    absl::flat_hash_map<const NameDef*, ExprOrType> parametrics_and_constants;

    XLS_ASSIGN_OR_RETURN(parametrics_and_constants,
                         GetStructParametricAndConstantMap(struct_context));

    return GetParametricFreeType(member_type, parametrics_and_constants,
                                 struct_context.has_value()
                                     ? (*struct_context)->self_type()
                                     : std::nullopt);
  }

  // Returns `type` with parametrics and parametric constants replaced with
  // `actual_values`. If `real_self_type` is specified, then any references to
  // `Self` in `type` are replaced with `real_self_type` in the returned type.
  absl::StatusOr<const TypeAnnotation*> GetParametricFreeType(
      const TypeAnnotation* type,
      const absl::flat_hash_map<const NameDef*, ExprOrType> actual_values,
      std::optional<const TypeAnnotation*> real_self_type = std::nullopt,
      bool clone_if_no_parametrics = true) {
    return ::xls::dslx::GetParametricFreeType(type, actual_values, table_,
                                              import_data_, real_self_type,
                                              clone_if_no_parametrics);
  }

  // Cache a concretized type for a (node, parametric_context) pair to be
  // reused, if the same type is expected to be concretized many times.
  absl::Status AddCachedType(
      const AstNode* node,
      std::optional<const ParametricContext*> parametric_context,
      const Type& type) {
    auto result = type_cache_.try_emplace(
        std::make_pair(node, parametric_context), type.CloneToUnique());
    if (!result.second) {
      return absl::InternalError(absl::StrCat(
          "Failed to add type ", type.ToString(), " to type cache, Type ",
          result.first->second->ToString(), " already exists for key (",
          node->ToInlineString(),
          parametric_context ? ", " + parametric_context.value()->ToString()
                             : "",
          ")"));
    }
    return absl::OkStatus();
  }

  absl::StatusOr<ResolvedProcAlias> ResolveProcAlias(TypeInfo* alias_ti,
                                                     const ProcAlias* alias) {
    // Determine the target proc.
    AstNode* target_node = nullptr;
    if (std::holds_alternative<NameRef*>(alias->target())) {
      const NameRef* name_ref = std::get<NameRef*>(alias->target());
      if (std::holds_alternative<const NameDef*>(name_ref->name_def())) {
        const NameDef* def = std::get<const NameDef*>(name_ref->name_def());
        target_node = def->definer();
      } else if (std::holds_alternative<BuiltinNameDef*>(
                     name_ref->name_def())) {
        target_node = const_cast<BuiltinNameDef*>(
            std::get<BuiltinNameDef*>(name_ref->name_def()));
      }
    } else {
      std::optional<const AstNode*> target =
          table_.GetColonRefTarget(std::get<ColonRef*>(alias->target()));
      if (target.has_value()) {
        target_node = const_cast<AstNode*>(*target);
      }
    }

    if (target_node == nullptr || target_node->kind() != AstNodeKind::kProc) {
      return TypeInferenceErrorStatus(
          alias->span(), nullptr, "Proc alias must have a proc as a target.",
          file_table_);
    }

    Proc* proc = absl::down_cast<Proc*>(target_node);

    // For now, require all parametrics to be specified.
    // TODO: Support default exprs here.
    if (alias->parametrics().size() != proc->parametric_bindings().size()) {
      return ArgCountMismatchErrorStatus(
          alias->span(),
          absl::Substitute("Expected $0 parametrics to be specified by alias "
                           "for proc $1; got $2.",
                           proc->parametric_bindings().size(),
                           proc->identifier(), alias->parametrics().size()),
          file_table_);
    }

    // Establish the proc base type info.
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<ProcTypeInfoFrame> frame,
                         PushProcTypeInfo(proc));
    TypeInfo* ti = frame->type_info();

    // For a non-parametric proc, that's it.
    if (alias->parametrics().empty()) {
      return ResolvedProcAlias{.name = alias->identifier(),
                               .proc = proc,
                               .env = ParametricEnv{},
                               .config_type_info = ti,
                               .next_type_info = ti};
    }

    // For a parametric proc, we need to create a `ParametricContext` and
    // `ParametricEnv` and then actually convert the proc functions and members
    // in that context.
    XLS_ASSIGN_OR_RETURN(
        TypeInfo * config_ti,
        import_data_.type_info_owner().New(
            file_table_,
            absl::StrCat("proc_alias_config_", alias->identifier()), ti));
    XLS_ASSIGN_OR_RETURN(
        TypeInfo * next_ti,
        import_data_.type_info_owner().New(
            file_table_, absl::StrCat("proc_alias_next_", alias->identifier()),
            ti));
    absl::flat_hash_map<std::string, InterpValue> parametrics;
    std::vector<Expr*> parametric_exprs;
    parametric_exprs.reserve(alias->parametrics().size());
    for (int i = 0; i < alias->parametrics().size(); i++) {
      const ParametricBinding* binding = proc->parametric_bindings()[i];
      ExprOrType value_node = alias->parametrics()[i];
      if (!std::holds_alternative<Expr*>(value_node)) {
        return TypeInferenceErrorStatus(
            *ToAstNode(value_node)->GetSpan(), nullptr,
            "Expected expression but got type for proc alias parametric.",
            file_table_);
      }
      Expr* value_expr = std::get<Expr*>(value_node);
      parametric_exprs.push_back(value_expr);
      XLS_ASSIGN_OR_RETURN(
          InterpValue value,
          evaluator_->Evaluate(std::nullopt, alias_ti,
                               binding->type_annotation(), value_expr));
      XLS_ASSIGN_OR_RETURN(
          std::unique_ptr<Type> binding_type,
          Concretize(binding->type_annotation(), std::nullopt));

      config_ti->SetItem(binding->name_def(), *binding_type);
      next_ti->SetItem(binding->name_def(), *binding_type);
      config_ti->NoteConstExpr(binding->name_def(), value);
      next_ti->NoteConstExpr(binding->name_def(), value);
      parametrics.emplace(binding->identifier(), std::move(value));
    }

    ParametricEnv env(parametrics);
    XLS_ASSIGN_OR_RETURN(
        ParametricContext * config_context,
        table_.AddProcAliasParametricContext(*alias, env, parametric_exprs,
                                             proc->config(), config_ti));
    XLS_ASSIGN_OR_RETURN(
        ParametricContext * next_context,
        table_.AddProcAliasParametricContext(*alias, env, parametric_exprs,
                                             proc->next(), next_ti));

    XLS_RETURN_IF_ERROR(
        ConvertSubtree(&proc->config(), &proc->config(), config_context));
    XLS_RETURN_IF_ERROR(
        ConvertSubtree(&proc->init(), &proc->init(), next_context));
    XLS_RETURN_IF_ERROR(
        ConvertSubtree(&proc->next(), &proc->next(), next_context));
    for (const ProcMember* member : proc->members()) {
      XLS_RETURN_IF_ERROR(ConvertSubtree(member, std::nullopt, config_context));
      XLS_RETURN_IF_ERROR(ConvertSubtree(member, std::nullopt, next_context));
    }

    return ResolvedProcAlias{.name = alias->identifier(),
                             .proc = proc,
                             .env = env,
                             .config_type_info = config_ti,
                             .next_type_info = next_ti};
  }

  // Get the cached concretized type for a (node, parametric_context) pair.
  std::unique_ptr<Type> GetCachedType(
      const AstNode* node,
      std::optional<const ParametricContext*> parametric_context) {
    auto cached = type_cache_.find(std::make_pair(node, parametric_context));
    if (cached != type_cache_.end()) {
      return cached->second->CloneToUnique();
    }
    return nullptr;
  }

  // Wraps `BitCountMismatchErrorStatus` with resolution of parametrics, so that
  // a nominal type like `uN[N]` will not appear with the variable in the error
  // message.
  absl::Status BitCountMismatchError(
      std::optional<const ParametricContext*> parametric_context,
      const TypeAnnotation* annotation1,
      const TypeAnnotation* annotation2) override {
    if (!parametric_context.has_value()) {
      return BitCountMismatchErrorStatus(annotation1, annotation2, file_table_);
    }
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type1,
                         Concretize(annotation1, parametric_context));
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type2,
                         Concretize(annotation2, parametric_context));
    return BitCountMismatchErrorStatus(*type1, *type2, annotation1->span(),
                                       annotation2->span(), file_table_);
  }

  // Wraps `SignednessMismatchErrorStatus` with resolution of parametrics, so
  // that a nominal type like `uN[N]` will not appear with the variable in the
  // error message.
  absl::Status SignednessMismatchError(
      std::optional<const ParametricContext*> parametric_context,
      const TypeAnnotation* annotation1,
      const TypeAnnotation* annotation2) override {
    if (!parametric_context.has_value()) {
      return SignednessMismatchErrorStatus(annotation1, annotation2,
                                           file_table_);
    }
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type1,
                         Concretize(annotation1, parametric_context));
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type2,
                         Concretize(annotation2, parametric_context));
    return SignednessMismatchErrorStatus(*type1, *type2, annotation1->span(),
                                         annotation2->span(), file_table_);
  }

  // Wraps `TypeMismatchErrorStatus` with resolution of parametrics, so that a
  // nominal type like `uN[N]` will not appear with the variable in the error
  // message.
  absl::Status TypeMismatchError(
      std::optional<const ParametricContext*> parametric_context,
      const TypeAnnotation* annotation1,
      const TypeAnnotation* annotation2) override {
    if (!parametric_context.has_value()) {
      return TypeMismatchErrorStatus(annotation1, annotation2, file_table_);
    }

    // Prefer yielding an error with concretized types. In a case like failed
    // implicit parametric solution, one of the types will have an unknown
    // parametric in it, which will fail to concretize, and using the
    // annotations will then yield a sensible error.
    absl::StatusOr<std::unique_ptr<Type>> type1 =
        Concretize(annotation1, parametric_context);
    absl::StatusOr<std::unique_ptr<Type>> type2 =
        Concretize(annotation2, parametric_context);
    if (type1.ok() && type2.ok()) {
      return TypeMismatchErrorStatus(**type1, **type2, annotation1->span(),
                                     annotation2->span(), file_table_);
    }
    return TypeMismatchErrorStatus(annotation1, annotation2, file_table_);
  }

  SemanticsAnalysis* GetSemanticsAnalysis() override {
    return semantics_analysis_.get();
  }

  absl::StatusOr<std::optional<Function*>> GetTraitFunction(
      StructDefBase& struct_or_proc_def,
      const StructTypeBase& concrete_struct_type,
      std::optional<const ParametricContext*> parametric_struct_context,
      std::string_view function_name) override {
    return module_trait_manager_->GetTraitFunction(
        struct_or_proc_def, concrete_struct_type, parametric_struct_context,
        function_name);
  }

  absl::StatusOr<std::optional<const AstNode*>> ResolveColonRefTarget(
      const ColonRef* colon_ref,
      std::optional<const ParametricContext*> parametric_context) override {
    if (std::optional<const AstNode*> existing =
            table_.GetColonRefTarget(colon_ref);
        existing.has_value()) {
      return existing;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<StructOrProcRef> struct_ref,
                         GetStructOrProcRefForSubject(colon_ref, import_data_));
    if (!struct_ref.has_value()) {
      return std::nullopt;
    }
    if (struct_ref->def->IsParametric()) {
      XLS_RETURN_IF_ERROR(VerifyAllParametricsSatisfied(
          struct_ref->def->parametric_bindings(), struct_ref->parametrics,
          struct_ref->def->identifier(), colon_ref->span(), file_table_));
    }
    std::optional<const ParametricContext*> target_struct_context;
    if (struct_ref->def->IsParametric()) {
      XLS_ASSIGN_OR_RETURN(target_struct_context,
                           GetOrCreateParametricStructContext(
                               parametric_context, *struct_ref, colon_ref));
      if (std::optional<const AstNode*> existing =
              table_.GetContextualColonRefTarget(colon_ref,
                                                 *target_struct_context);
          existing.has_value()) {
        return existing;
      }
    }
    std::optional<ImplMember> impl_member;
    if (struct_ref->def->impl().has_value()) {
      impl_member = (*struct_ref->def->impl())->GetMember(colon_ref->attr());
    }
    std::optional<const AstNode*> resolved;
    // Derive first to detect conflicts with explicit functions.
    if ((!impl_member.has_value() ||
         std::holds_alternative<Function*>(*impl_member)) &&
        GetAttribute(struct_ref->def, AttributeKind::kDerive).has_value()) {
      XLS_ASSIGN_OR_RETURN(
          resolved,
          GetDerivedTraitFunction(colon_ref, *struct_ref, parametric_context,
                                  target_struct_context));
    }
    if (!resolved.has_value() && impl_member.has_value()) {
      resolved = ToAstNode(*impl_member);
    }
    if (!resolved.has_value()) {
      if (!struct_ref->def->impl().has_value()) {
        return TypeInferenceErrorStatus(
            colon_ref->span(), nullptr,
            absl::Substitute("Struct '$0' has no impl defining '$1'",
                             struct_ref->def->identifier(), colon_ref->attr()),
            file_table_);
      }
      return TypeInferenceErrorStatus(
          colon_ref->span(), nullptr,
          absl::Substitute(
              "Name '$0' is not defined by the impl for struct '$1'.",
              colon_ref->attr(), struct_ref->def->identifier()),
          file_table_);
    }
    if (struct_ref->def->IsParametric() &&
        (*resolved)->kind() == AstNodeKind::kFunction &&
        absl::down_cast<const Function*>(*resolved)->IsCompilerDerived()) {
      table_.SetContextualColonRefTarget(colon_ref, *target_struct_context,
                                         *resolved);
    } else {
      table_.SetColonRefTarget(colon_ref, *resolved);
    }
    return resolved;
  }

  // Concretize because `S::default()` may be the first reference to `S`.
  absl::StatusOr<std::optional<Function*>> GetDerivedTraitFunction(
      const ColonRef* colon_ref, const StructOrProcRef& struct_ref,
      std::optional<const ParametricContext*> parametric_context,
      std::optional<const ParametricContext*> target_struct_context) {
    XLS_ASSIGN_OR_RETURN(
        std::unique_ptr<Type> struct_type,
        target_struct_context.has_value()
            ? Concretize(*(*target_struct_context)->self_type(),
                         target_struct_context)
            : Concretize(CreateStructOrProcAnnotation(module_, struct_ref),
                         parametric_context));
    StructDefBase* def = const_cast<StructDefBase*>(struct_ref.def);
    XLS_ASSIGN_OR_RETURN(InferenceTableConverter * owner_converter,
                         import_data_.GetInferenceTableConverter(def->owner()));
    return owner_converter->GetTraitFunction(
        *def, *absl::down_cast<StructTypeBase*>(struct_type.get()),
        target_struct_context, colon_ref->attr());
  }

  // Resolves the implicit return type of `function` from the body and adds it
  // to the inference table.
  absl::StatusOr<const FunctionTypeAnnotation*> ResolveImplicitReturnFromBody(
      const FunctionTypeAnnotation* original_function_type,
      const TypeAnnotation* parametric_free_type,
      std::optional<const ParametricContext*> target_struct_context,
      const Function* function, ParametricContext* invocation_context) {
    const FunctionTypeAnnotation* parametric_free_function_type =
        absl::down_cast<const FunctionTypeAnnotation*>(parametric_free_type);
    if (!parametric_free_function_type->return_type()
             ->IsAnnotation<AnyTypeAnnotation>()) {
      return parametric_free_function_type;
    }
    for (int i = 0; i < parametric_free_function_type->param_types().size();
         i++) {
      const TypeAnnotation* original_param_type =
          original_function_type->param_types()[i];
      if (original_param_type->IsAnnotation<TypeVariableTypeAnnotation>() &&
          !parametric_free_function_type->param_types()[i]
               ->IsAnnotation<TypeVariableTypeAnnotation>()) {
        const auto* tvta =
            original_param_type->AsAnnotation<TypeVariableTypeAnnotation>();
        XLS_RETURN_IF_ERROR(
            table_.AddTypeAnnotationToVariableForParametricContext(
                target_struct_context, tvta->type_variable(),
                parametric_free_function_type->param_types()[i]));
      }
    }
    XLS_RETURN_IF_ERROR(
        ConvertSubtree(function->body(), std::nullopt, target_struct_context));
    XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> return_ta,
                         resolver_->ResolveAndUnifyTypeAnnotationsForNode(
                             target_struct_context, function->body()));
    XLS_RET_CHECK(return_ta.has_value() &&
                  !(*return_ta)->IsAnnotation<AnyTypeAnnotation>());
    absl::flat_hash_set<const ParametricBinding*> return_parametrics =
        function->LambdaReturnTypeParametrics();
    XLS_RET_CHECK(return_parametrics.size() == 1);
    absl::flat_hash_map<std::string, InterpValue> env_values =
        table_.GetParametricEnv(invocation_context).ToMap();
    env_values.emplace((*return_parametrics.begin())->identifier(),
                       InterpValue::MakeTypeReference(*return_ta));
    table_.SetParametricEnv(invocation_context, ParametricEnv(env_values));

    return function->owner()->Make<FunctionTypeAnnotation>(
        (*return_ta)->span(), parametric_free_function_type->param_types(),
        const_cast<TypeAnnotation*>(*return_ta));
  }

  InferenceTable& table_;
  Module& module_;
  ImportData& import_data_;
  WarningCollector& warning_collector_;
  TypeInfo* const base_type_info_;
  const FileTable& file_table_;
  std::unique_ptr<TypeSystemTracer> tracer_;
  std::unique_ptr<SemanticsAnalysis> semantics_analysis_;
  TypeInferenceErrorHandler error_handler_;
  std::unique_ptr<Evaluator> evaluator_;
  std::unique_ptr<TypeAnnotationResolver> resolver_;
  std::unique_ptr<FunctionResolver> function_resolver_;
  std::unique_ptr<ModuleTraitManager> module_trait_manager_;
  std::unique_ptr<ConstantCollector> constant_collector_;
  std::unique_ptr<FastConcretizer> fast_concretizer_;
  // Root AST nodes already passed to `ConvertSubtree` (without parameter type
  // annotation filtering) in a given parametric context (`std::nullopt` for
  // module/non-parametric scope), used to avoid redundant subtree conversions.
  absl::flat_hash_map<std::optional<const ParametricContext*>,
                      absl::flat_hash_set<const AstNode*>>
      converted_subtrees_;
  // AST nodes for which `ConvertConstantsReferencedUnder` has already
  // pre-converted referenced enclosing `const`/`let` declarations in a given
  // parametric context, preventing repeated reference scans and recursive DAG
  // walks during type variable unification.
  absl::flat_hash_map<std::optional<const ParametricContext*>,
                      absl::flat_hash_set<const AstNode*>>
      converted_constants_referenced_under_;
  absl::flat_hash_map<std::optional<const ParametricContext*>,
                      absl::flat_hash_set<const Invocation*>>
      converted_invocations_;
  absl::flat_hash_set<const Proc*> converted_procs_;

  // Fabricated invocations for the next() functions of ProcDefs.
  absl::flat_hash_map<std::pair<const ProcDef*, ParametricEnv>,
                      const Invocation*>
      proc_def_next_invocations_;

  SimplifiedTypeAnnotationCache simplified_type_annotation_cache_;
  absl::flat_hash_map<
      std::pair<const AstNode*, std::optional<const ParametricContext*>>,
      std::unique_ptr<Type>>
      type_cache_;

  // The top element in this stack is the proc-level type info for the proc (or
  // child of a proc) currently being converted, if any. There are only multiple
  // elements when dealing with a chain of spawns involving parametric procs,
  // since that leads us to analyze one proc while working on another.
  // When analyzing a function in a parametric proc, there will be a
  // `ParametricContext` for the invocation of the function, which contains its
  // own `TypeInfo` like any parametric invocation, and there will also be a
  // proc-level `TypeInfo` in this stack.
  std::stack<const ProcTypeInfoFrame*> proc_type_info_stack_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<InferenceTableConverter>>
CreateInferenceTableConverter(
    InferenceTable& table, Module& module, ImportData& import_data,
    WarningCollector& warning_collector, const FileTable& file_table,
    std::unique_ptr<TypeSystemTracer> tracer,
    std::unique_ptr<SemanticsAnalysis> semantics_analysis,
    TypeInferenceErrorHandler error_handler,
    absl::optional_ref<TraitDeriver> trait_deriver) {
  VLOG(1) << "CreateInferenceTableConverter: module " << module.name();

  XLS_ASSIGN_OR_RETURN(TypeInfo * type_info,
                       import_data.type_info_owner().New(
                           import_data.file_table(), TypeInfo::kRootName));
  return std::make_unique<InferenceTableConverterImpl>(
      table, module, import_data, warning_collector, type_info, file_table,
      std::move(tracer), std::move(semantics_analysis), error_handler,
      trait_deriver);
}

}  // namespace xls::dslx
