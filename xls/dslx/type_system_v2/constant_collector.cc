// Copyright 2025 The XLS Authors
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

#include "xls/dslx/type_system_v2/constant_collector.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/substitute.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/constexpr_evaluator.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/ast_node_visitor_with_default.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/interp_value_utils.h"
#include "xls/dslx/type_system/channel_manager.h"
#include "xls/dslx/type_system/deduce_utils.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system/type_zero_value.h"
#include "xls/dslx/type_system_v2/evaluator.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/inference_table_converter.h"
#include "xls/dslx/type_system_v2/inference_table_utils.h"
#include "xls/dslx/type_system_v2/parametric_struct_instantiator.h"
#include "xls/dslx/type_system_v2/populate_table_visitor.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"
#include "xls/dslx/type_system_v2/type_system_tracer.h"
#include "xls/dslx/warning_collector.h"
#include "xls/ir/name_uniquer.h"

namespace xls::dslx {
namespace {

// A non-recursive visitor that structures the `ConstantCollector` logic by node
// type.
class Visitor : public AstNodeVisitorWithDefault {
 public:
  Visitor(InferenceTable& table, Module& module, ImportData& import_data,
          WarningCollector& warning_collector, const FileTable& file_table,
          InferenceTableConverter& converter, Evaluator& evaluator,
          ParametricStructInstantiator& parametric_struct_instantiator,
          TypeSystemTracer& tracer,
          std::optional<const ParametricContext*> parametric_context,
          const Type& type, TypeInfo* ti, TypeSystemTrace trace,
          int64_t* next_channel_id)
      : table_(table),
        module_(module),
        import_data_(import_data),
        warning_collector_(warning_collector),
        file_table_(file_table),
        converter_(converter),
        evaluator_(evaluator),
        parametric_struct_instantiator_(parametric_struct_instantiator),
        tracer_(tracer),
        parametric_context_(parametric_context),
        type_(type),
        ti_(ti),
        trace_(std::move(trace)),
        next_channel_id_(next_channel_id) {}

  absl::Status HandleConstantDef(const ConstantDef* constant_def) override {
    VLOG(6) << "Checking constant def value: " << constant_def->ToString()
            << " with type: " << type_.ToString();
    absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
        &import_data_, ti_, &warning_collector_,
        table_.GetParametricEnv(parametric_context_), constant_def->value());
    if (value.ok()) {
      VLOG(6) << "Constant def: " << constant_def->ToString()
              << " has value: " << value->ToString();
      trace_.SetResult(*value);
      ti_->NoteConstExpr(constant_def, *value);
      ti_->NoteConstExpr(constant_def->value(), *value);
      ti_->NoteConstExpr(constant_def->name_def(), *value);
    } else {
      VLOG(6) << "Constant def: " << constant_def->ToString()
              << " failed constexpr eval: " << value.status();
    }
    return absl::OkStatus();
  }

  absl::Status HandleZeroMacro(const ZeroMacro* zero_macro) override {
    VLOG(6) << "Checking zero_macro value: " << zero_macro->ToString()
            << " with type: " << type_.ToString();

    XLS_ASSIGN_OR_RETURN(InterpValue value, MakeZeroValue(type_, import_data_,
                                                          zero_macro->span()));
    trace_.SetResult(value);
    ti_->NoteConstExpr(zero_macro, value);
    return absl::OkStatus();
  }

  absl::Status HandleAllOnesMacro(const AllOnesMacro* all_ones_macro) override {
    VLOG(6) << "Checking all_ones_macro value: " << all_ones_macro->ToString()
            << " with type: " << type_.ToString();

    XLS_ASSIGN_OR_RETURN(
        InterpValue value,
        MakeAllOnesValue(type_, import_data_, all_ones_macro->span()));
    trace_.SetResult(value);
    ti_->NoteConstExpr(all_ones_macro, value);
    return absl::OkStatus();
  }

  absl::Status HandleNameRef(const NameRef* name_ref) override {
    if (!std::holds_alternative<const NameDef*>(name_ref->name_def())) {
      return absl::OkStatus();
    }
    const NameDef* name_def = std::get<const NameDef*>(name_ref->name_def());
    if (ti_->IsKnownConstExpr(name_def)) {
      InterpValue value = *ti_->GetConstExprOption(name_def);
      trace_.SetResult(value);
      ti_->NoteConstExpr(name_ref, value);
      return absl::OkStatus();
    }

    if (std::optional<const AstNode*> resolved =
            import_data_.ResolveUseImportedTarget(name_def->definer())) {
      if ((*resolved)->kind() == AstNodeKind::kConstantDef) {
        const auto* constant_def =
            absl::down_cast<const ConstantDef*>(*resolved);
        XLS_ASSIGN_OR_RETURN(TypeInfo * evaluation_ti,
                             import_data_.GetRootTypeInfoForNode(constant_def));
        absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
            &import_data_, evaluation_ti, &warning_collector_,
            table_.GetParametricEnv(parametric_context_),
            constant_def->value());
        if (value.ok()) {
          trace_.SetResult(*value);
          ti_->NoteConstExpr(name_ref, *value);
          ti_->NoteConstExpr(name_def, *value);
        }
      }
    }
    return absl::OkStatus();
  }

  absl::Status HandleColonRef(const ColonRef* colon_ref) override {
    const ColonRef* direct_colon_ref = colon_ref;
    std::optional<const AstNode*> target = table_.GetColonRefTarget(colon_ref);

    // Pre-process ColonRefs to generic-type subjects, like `T::SOME_CONSTANT`,
    // so that further down it is as if we were dealing with
    // `<what T stands for>::SOME_CONSTANT`. After this, `direct_colon_ref`
    // represents the latter, and we keep `colon_ref` as it was, for use in
    // logging and some error messages.
    XLS_ASSIGN_OR_RETURN(
        std::optional<ColonRef*> maybe_direct,
        ConvertGenericColonRefToDirect(table_, import_data_,
                                       parametric_context_, colon_ref));
    if (maybe_direct.has_value()) {
      direct_colon_ref = *maybe_direct;
      auto populate_visitor = CreatePopulateTableVisitor(
          colon_ref->owner(), &table_, &import_data_,
          [](std::unique_ptr<Module>, std::filesystem::path path)
              -> absl::StatusOr<std::unique_ptr<ModuleInfo>> {
            XLS_RET_CHECK_FAIL()
                << "Typecheck for an import should not be triggered while "
                   "populating a replaced ColonRef.";
          });

      if (target.has_value() && *target == colon_ref && !type_.IsEnum()) {
        XLS_RETURN_IF_ERROR(
            populate_visitor->PopulateFromColonRef(direct_colon_ref));
        target = table_.GetColonRefTarget(direct_colon_ref);
      }
    }
    if (!target.has_value() && !type_.IsEnum()) {
      XLS_ASSIGN_OR_RETURN(target, converter_.ResolveColonRefTarget(
                                       direct_colon_ref, parametric_context_));
    }

    const bool target_is_constant_def =
        target.has_value() && (*target)->kind() == AstNodeKind::kConstantDef;

    // We can distinguish a ColonRef to an imported enum type itself, from an
    // imported enum member, by the subject type (the subject type of a member
    // if a ColonRef). An imported enum type itself is problematic, if we try to
    // use enum member logic for it below, so short-circuit that.
    //
    // The subject is a module if it's `import`-bound, or `use`-bound
    // to a whole module rather than a specific member.
    std::optional<ImportSubject> import_subject =
        direct_colon_ref->ResolveImportSubject();
    bool subject_is_module_import =
        import_subject.has_value() &&
        (std::holds_alternative<Import*>(*import_subject) ||
         import_data_
             .GetUseImportedModuleInfo(std::get<UseTreeEntry*>(*import_subject))
             .has_value());
    if (subject_is_module_import && type_.IsEnum() &&
        std::holds_alternative<NameRef*>(direct_colon_ref->subject()) &&
        !target_is_constant_def) {
      const NameDef* name_def = std::get<const NameDef*>(
          std::get<NameRef*>(direct_colon_ref->subject())->name_def());
      if (name_def->definer()->kind() == AstNodeKind::kModule) {
        ti_->SetResolvedColonRefSubject(
            colon_ref, absl::down_cast<Module*>(name_def->definer()));
      }
      return absl::OkStatus();
    }

    // Direct enum reference like MyEnum::FOO or imported_mod::MyEnum::FOO. When
    // handling the enum declaration itself, we should have noted a constexpr
    // for each name in it. Just get that value and propagate it. This logic
    // doesn't apply to a const declaration whose value happens to be some enum
    // value; that is dealt with like any other const declaration below.
    if (type_.IsEnum() && !target_is_constant_def) {
      const auto& enum_type = type_.AsEnum();
      const EnumDef& enum_def = enum_type.nominal_type();
      absl::StatusOr<Expr*> enum_value =
          enum_def.GetValue(direct_colon_ref->attr());
      if (!enum_value.ok()) {
        return UndefinedNameErrorStatus(colon_ref->span(), direct_colon_ref,
                                        direct_colon_ref->attr(), file_table_);
      }
      XLS_ASSIGN_OR_RETURN(TypeInfo * eval_ti,
                           converter_.GetTypeInfo(parametric_context_));
      XLS_ASSIGN_OR_RETURN(InterpValue value,
                           eval_ti->GetConstExpr(*enum_value));
      trace_.SetResult(value);
      ti_->NoteConstExpr(colon_ref, value);
      ti_->SetResolvedColonRefSubject(colon_ref,
                                      const_cast<EnumDef*>(&enum_def));
      return absl::OkStatus();
    }

    if (!target.has_value()) {
      std::optional<BitsLikeProperties> bits_like = GetBitsLike(type_);
      if (bits_like.has_value()) {
        VLOG(6) << "ColonRef is a universal constant referenced with an "
                   "indirect annotation: "
                << colon_ref->ToString();
        XLS_ASSIGN_OR_RETURN(bool is_signed, bits_like->is_signed.GetAsBool());
        XLS_ASSIGN_OR_RETURN(uint32_t bit_count, bits_like->size.GetAsInt64());
        XLS_ASSIGN_OR_RETURN(
            InterpValueWithTypeAnnotation member,
            GetBuiltinMember(module_, is_signed, bit_count,
                             direct_colon_ref->attr(), colon_ref->span(),
                             type_.ToString(), file_table_));
        trace_.SetResult(member.value);
        ti_->NoteConstExpr(colon_ref, std::move(member.value));
      } else {
        VLOG(6) << "ColonRef has no constexpr value: "
                << direct_colon_ref->ToString();
      }
      return absl::OkStatus();
    }

    // In all other cases, the resolved subject is the effective parent of the
    // target. Set that using uniform logic before determining how we will get a
    // value for the ColonRef.
    AstNode* resolved_subject = (*target)->parent();
    if (resolved_subject == nullptr) {
      ti_->SetResolvedColonRefSubject(colon_ref, (*target)->owner());
    } else if (resolved_subject->kind() == AstNodeKind::kModule) {
      ti_->SetResolvedColonRefSubject(
          colon_ref, absl::down_cast<Module*>(resolved_subject));
    } else if (resolved_subject->kind() == AstNodeKind::kImpl) {
      ti_->SetResolvedColonRefSubject(colon_ref,
                                      absl::down_cast<Impl*>(resolved_subject));
    }

    // Function targets like have a value that is similar to a function pointer,
    // mainly for use by the interpreter.
    if ((*target)->kind() == AstNodeKind::kFunction) {
      const Function* f = absl::down_cast<const Function*>(*target);
      ti_->NoteConstExpr(
          colon_ref,
          InterpValue::MakeFunction(InterpValue::UserFnData{f->owner(), f}));
      return absl::OkStatus();
    }

    // In a case like `S<parametrics>::CONSTANT`, what we do here is
    // constexpr-evaluate `CONSTANT` against the parametric context `TypeInfo`
    // for `S<parametrics>`. This will be `evaluation_ti`. Then we map the
    // result of that to the `ColonRef` node, in the `TypeInfo` where the
    // `ColonRef` resides (which is `ti`). In a non-parametric case like
    // `S::CONSTANT`, there is only one `TypeInfo` involved, so this logic
    // that figures out `evaluation_ti` is a no-op.
    XLS_ASSIGN_OR_RETURN(TypeInfo * evaluation_ti,
                         import_data_.GetRootTypeInfoForNode(*target));
    VLOG(6) << "Checking ColonRef constexpr value for: "
            << colon_ref->ToString()
            << " with target: " << (*target)->ToString();
    if (target_is_constant_def) {
      XLS_ASSIGN_OR_RETURN(
          std::optional<StructOrProcRef> struct_or_proc,
          GetStructOrProcRefForSubject(direct_colon_ref, import_data_));
      if (struct_or_proc.has_value() && struct_or_proc->def->IsParametric()) {
        XLS_ASSIGN_OR_RETURN(
            const ParametricContext* struct_context,
            parametric_struct_instantiator_.GetOrCreateParametricStructContext(
                parametric_context_, *struct_or_proc, direct_colon_ref));
        evaluation_ti = struct_context->type_info();
      }

      // Evaluate the value, and note it if successful.
      absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
          &import_data_, evaluation_ti, &warning_collector_,
          table_.GetParametricEnv(parametric_context_),
          absl::down_cast<const ConstantDef*>(*target)->value());
      if (value.ok()) {
        VLOG(6) << "Noting constexpr for ColonRef: " << colon_ref->ToString()
                << ", value: " << value->ToString();
        trace_.SetResult(*value);
        ti_->NoteConstExpr(colon_ref, *value);
      }
    }
    return absl::OkStatus();
  }

  absl::Status HandleNumber(const Number* number) override {
    XLS_ASSIGN_OR_RETURN(InterpValue value, EvaluateNumber(*number, type_));
    trace_.SetResult(value);
    ti_->NoteConstExpr(number, value);
    return absl::OkStatus();
  }

  absl::Status HandleLet(const Let* let) override {
    absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
        &import_data_, ti_, &warning_collector_,
        table_.GetParametricEnv(parametric_context_), let->rhs());
    if (let->is_const()) {
      if (!value.ok()) {
        return value.status();
      }
      // Reminder: we don't allow name destructuring in constant defs, so this
      // is expected to never fail.
      XLS_RET_CHECK_EQ(GetPatternNameDefs(let->pattern()).size(), 1);
    } else if (!value.ok()) {
      return absl::OkStatus();
    }
    trace_.SetResult(*value);
    ti_->NoteConstExpr(let, *value);
    ti_->NoteConstExpr(let->rhs(), *value);
    if (const auto* fields = std::get_if<StructPattern*>(&let->pattern())) {
      XLS_ASSIGN_OR_RETURN(
          std::vector<NameDef*> bindings,
          (*fields)->GetBindingsInOrder(type_.AsStruct().nominal_type()));
      XLS_ASSIGN_OR_RETURN(const std::vector<InterpValue>* members,
                           value->GetValues());
      XLS_RET_CHECK_EQ(bindings.size(), members->size());
      for (int64_t i = 0; i < bindings.size(); ++i) {
        if (bindings[i] != nullptr) {
          ti_->NoteConstExpr(bindings[i], (*members)[i]);
        }
      }
      return absl::OkStatus();
    }
    const auto note_members =
        [&](AstNode* name_def, TypeOrAnnotation _,
            std::optional<InterpValue> const_expr) -> absl::Status {
      if (const_expr.has_value()) {
        ti_->NoteConstExpr(name_def, *const_expr);
      }
      return absl::OkStatus();
    };
    XLS_RETURN_IF_ERROR(MatchPatternToType(note_members, let->pattern(), &type_,
                                           file_table_, *value));
    return absl::OkStatus();
  }

  absl::Status HandleIndex(const Index* index) override {
    // A `Slice` actually has its bounds stored in `TypeInfo` out-of-band from
    // the real type info, mirroring the `StartAndWidthExprs` that we store in
    // the `InferenceTable`.
    if (!std::holds_alternative<Slice*>(index->rhs())) {
      return absl::OkStatus();
    }
    std::optional<StartAndWidthExprs> start_and_width_exprs =
        table_.GetSliceStartAndWidthExprs(ToAstNode(index->rhs()));
    XLS_RET_CHECK(start_and_width_exprs.has_value());
    StartAndWidth start_and_width;
    XLS_ASSIGN_OR_RETURN(
        start_and_width.start,
        evaluator_.EvaluateU32OrExpr(parametric_context_,
                                     start_and_width_exprs->start));
    XLS_ASSIGN_OR_RETURN(
        start_and_width.width,
        evaluator_.EvaluateU32OrExpr(parametric_context_,
                                     start_and_width_exprs->width));
    ti_->AddSliceStartAndWidth(std::get<Slice*>(index->rhs()),
                               table_.GetParametricEnv(parametric_context_),
                               start_and_width);
    return absl::OkStatus();
  }

  absl::Status HandleConstAssert(const ConstAssert* node) override {
    absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
        &import_data_, ti_, &warning_collector_,
        table_.GetParametricEnv(parametric_context_), node->arg());
    if (!value.ok()) {
      VLOG(6) << "Failed to const_assert " << value.status();
      return NotConstantErrorStatus(node->span(), node->arg(), file_table_);
    }
    VLOG(6) << "Evaluated const assert: " << node->arg()->ToString()
            << " to: " << value->ToString();
    if (value->IsFalse()) {
      XLS_ASSIGN_OR_RETURN(
          ConstexprEnvData env,
          MakeConstexprEnv(&import_data_, ti_, &warning_collector_, node->arg(),
                           table_.GetParametricEnv(parametric_context_)));
      return ConstAssertFailureStatus(node->span(), node->arg(),
                                      EnvMapToString(env.env), file_table_);
    }
    return absl::OkStatus();
  }

  // Creates a Let node shadowing an unroll_for! or a const for input (iterator
  // or accumulator), which assigns that to the computed `iteration_value` for
  // one iteration of the loop. Adds pairs in `old_to_new_name_defs` mapping all
  // original name defs in `input` to their shadowing ones in the returned `Let`
  // subtree. In a basic case like `unroll_for!((i, acc)...)`, the `input` here
  // is just `i` or `acc`, but each of those is allowed to be a further
  // destructured tuple.
  absl::StatusOr<Let*> ShadowConstForInput(
      const PatternTree& input, Expr* iteration_value,
      absl::flat_hash_map<const NameDef*, NameDef*>& old_to_new_name_defs) {
    absl::flat_hash_map<const AstNode*, AstNode*> pairs;
    AstNode* input_node = ToAstNode(input);
    XLS_ASSIGN_OR_RETURN(
        pairs, CloneAstAndGetAllPairs(input_node, input_node->owner(),
                                      &PreserveTypeDefinitionsReplacer));
    PatternTree iteration_pattern = std::visit(
        [&](auto* node) -> PatternTree {
          return absl::down_cast<decltype(node)>(pairs.at(node));
        },
        input);
    for (const auto& [old_node, new_node] : pairs) {
      if (old_node->kind() == AstNodeKind::kNameDef) {
        old_to_new_name_defs.emplace(absl::down_cast<const NameDef*>(old_node),
                                     absl::down_cast<NameDef*>(new_node));
      }
    }
    return module_.Make<Let>(GetPatternSpan(input), iteration_pattern,
                             /*type=*/nullptr, iteration_value,
                             /*is_const=*/false);
  }

  absl::Status HandleConstFor(const ConstFor* expr) override {
    // Unroll for is expanded to a sequence of statements as following.
    // ```
    // let X = const for (i, a) in iterable {
    //   body_statements
    //   last_body_expr
    // } (init);
    // ```
    // becomes
    // ```
    // let a = init;
    // let i = iterable[0];
    // body_statements
    // let a = last_body_expr;
    // let i = iterable[1];
    // body_statements
    // let a = last_body_expr;
    // ... // repeat for each element in iterable
    // let i = iterable[iterable.size() - 1];
    // body_statements
    // let X = last_body_expr;
    // ```
    TypeSystemTrace trace = tracer_.TraceUnroll(expr);
    std::vector<Statement*> unrolled_statements;

    CHECK(std::holds_alternative<TuplePattern*>(expr->pattern()));
    const TuplePattern* tuple_pattern =
        std::get<TuplePattern*>(expr->pattern());
    CHECK_EQ(tuple_pattern->members().size(), 2);
    const PatternTree& iterator_pattern = tuple_pattern->members()[0];
    const PatternTree& accumulator_pattern = tuple_pattern->members()[1];
    TypeAnnotation* iterator_type = nullptr;
    TypeAnnotation* accumulator_type = nullptr;
    std::optional<const TypeAnnotation*> pattern_type_annotation =
        table_.GetTypeAnnotation(ToAstNode(expr->pattern()));
    if (pattern_type_annotation.has_value()) {
      // Note that common type checking for ForLoopBase should verify this
      // before it gets here.
      XLS_RET_CHECK(
          (*pattern_type_annotation)->IsAnnotation<TupleTypeAnnotation>());

      const auto* types =
          (*pattern_type_annotation)->AsAnnotation<TupleTypeAnnotation>();
      CHECK_EQ(types->size(), 2);
      iterator_type = types->members()[0];
      accumulator_type = types->members()[1];
    }

    // The only thing that needs to be evaluated to a constant here is the size
    // of the iterable, while the elements need not to be constants. However if
    // the entire iterable is a constant array, we can use their evaluated
    // values directly.
    absl::StatusOr<InterpValue> const_iterable =
        ConstexprEvaluator::EvaluateToValue(
            &import_data_, ti_, &warning_collector_,
            table_.GetParametricEnv(parametric_context_), expr->iterable());
    const std::vector<InterpValue>* iterable_values = nullptr;
    uint64_t size = 0;
    if (const_iterable.ok()) {
      XLS_ASSIGN_OR_RETURN(iterable_values, const_iterable->GetValues());
      size = iterable_values->size();
    } else {
      absl::StatusOr<uint64_t> size_from_type(
          TypeMissingErrorStatus(*expr->iterable(), nullptr, file_table_));
      std::optional<Type*> iterable_type = ti_->GetItem(expr->iterable());
      if (iterable_type.has_value() && (*iterable_type)->IsArray()) {
        InterpValue dim = (*iterable_type)->AsArray().size().value();
        size_from_type = dim.GetBitValueUnsigned();
      }
      XLS_ASSIGN_OR_RETURN(size, size_from_type);
    }

    bool has_result_value =
        !IsWildcardLeaf(accumulator_pattern) && !expr->body()->trailing_semi();
    Expr* accumulator_value = expr->init();
    for (uint64_t i = 0; i < size; i++) {
      absl::flat_hash_map<const NameDef*, NameDef*> iteration_name_def_mapping;
      if (has_result_value) {
        XLS_ASSIGN_OR_RETURN(
            Let * accumulator,
            ShadowConstForInput(accumulator_pattern, accumulator_value,
                                iteration_name_def_mapping));
        XLS_RETURN_IF_ERROR(
            table_.SetTypeAnnotation(accumulator, accumulator_type));
        unrolled_statements.push_back(module_.Make<Statement>(accumulator));
      }
      if (!IsWildcardLeaf(iterator_pattern)) {
        Let* iterator = nullptr;
        if (iterable_values && (*iterable_values)[i].IsBits() &&
            (*iterable_values)[i].FitsInUint64()) {
          Number* value = module_.Make<Number>(
              expr->iterable()->span(), (*iterable_values)[i].ToString(true),
              NumberKind::kOther, nullptr);
          XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(value, iterator_type));

          XLS_RETURN_IF_ERROR(converter_.ConvertSubtree(value, std::nullopt,
                                                        parametric_context_));
          XLS_ASSIGN_OR_RETURN(Type * value_type, ti_->GetItemOrError(value));
          ti_->SetItem(value, MetaType(value_type->CloneToUnique()));

          XLS_ASSIGN_OR_RETURN(iterator,
                               ShadowConstForInput(iterator_pattern, value,
                                                   iteration_name_def_mapping));
        } else {
          Expr* index = module_.Make<Number>(
              expr->iterable()->span(), absl::StrCat(i), NumberKind::kOther,
              CreateU32Annotation(module_, expr->span()), false);
          XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
              index, CreateU32Annotation(module_, expr->span())));
          XLS_RETURN_IF_ERROR(converter_.ConvertSubtree(index, std::nullopt,
                                                        parametric_context_));
          XLS_ASSIGN_OR_RETURN(Type * index_type, ti_->GetItemOrError(index));
          ti_->SetItem(index, MetaType(index_type->CloneToUnique()));
          Expr* element = module_.Make<Index>(expr->iterable()->span(),
                                              expr->iterable(), index, false);
          XLS_ASSIGN_OR_RETURN(iterator,
                               ShadowConstForInput(iterator_pattern, element,
                                                   iteration_name_def_mapping));
        }
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(iterator, iterator_type));
        unrolled_statements.push_back(module_.Make<Statement>(iterator));
      }

      // Clone the body and replace name refs to the iterator/accumulator with
      // refs to the most current shadowing definition. We intentionally do not
      // clone the table data, because it may not be valid for the cloned body.
      // That is because references to the iterator and accumulator within type
      // annotations in the table are not edited with clone replacement.
      // Instead, we will populate the table data for the whole unrolled loop
      // from scratch, further below.
      XLS_ASSIGN_OR_RETURN(
          AstNode * copy_body,
          CloneAst(expr->body(),
                   ChainCloneReplacers(
                       &PreserveTypeDefinitionsReplacer,
                       NameRefReplacer(&iteration_name_def_mapping))));
      StatementBlock* copy_body_statementblock =
          absl::down_cast<StatementBlock*>(copy_body);
      absl::Span<Statement* const> statements =
          copy_body_statementblock->statements();

      if (has_result_value) {
        // If accumulator is not wildcard, we expect the last body statement to
        // be an expr updating the accumulator, which will be handled in the
        // next iteration.
        CHECK_GT(statements.size(), 0);
        unrolled_statements.insert(unrolled_statements.end(),
                                   statements.begin(), statements.end() - 1);
        accumulator_value = std::get<Expr*>(statements.back()->wrapped());
      } else {
        unrolled_statements.insert(unrolled_statements.end(),
                                   statements.begin(), statements.end());
      }
    }
    // Handle the final result of unroll_for! or a const for expr.
    if (has_result_value) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(accumulator_value, accumulator_type));
      Statement* last = module_.Make<Statement>(accumulator_value);
      unrolled_statements.push_back(last);
    }
    StatementBlock* unrolled_statement_block = module_.Make<StatementBlock>(
        expr->span(), unrolled_statements, !has_result_value);

    // This enables us to figure out whether a nested for-loop is in a proc.
    unrolled_statement_block->SetParentNonLexical(expr->parent());

    VLOG(6) << "Unrolled loop: " << unrolled_statement_block->ToString();
    auto populate_visitor = CreatePopulateTableVisitor(
        expr->owner(), &table_, &import_data_,
        [](std::unique_ptr<Module>, std::filesystem::path path)
            -> absl::StatusOr<std::unique_ptr<ModuleInfo>> {
          XLS_RET_CHECK_FAIL()
              << "Typecheck for an import should not be triggered while "
                 "populating an expanded for-loop body.";
        });

    XLS_RETURN_IF_ERROR(populate_visitor->PopulateFromUnrolledLoopBody(
        unrolled_statement_block));
    XLS_RETURN_IF_ERROR(converter_.ConvertSubtree(
        unrolled_statement_block, std::nullopt, parametric_context_));
    if (has_result_value) {
      absl::StatusOr<InterpValue> const_result =
          ConstexprEvaluator::EvaluateToValue(
              &import_data_, ti_, &warning_collector_,
              table_.GetParametricEnv(parametric_context_),
              std::get<Expr*>(unrolled_statements.back()->wrapped()));
      if (const_result.ok()) {
        trace_.SetResult(*const_result);
        ti_->NoteConstExpr(expr, *const_result);
      }
    }

    ti_->NoteUnrolledLoop(expr, table_.GetParametricEnv(parametric_context_),
                          unrolled_statement_block);
    return absl::OkStatus();
  }

  absl::Status HandleFormatMacro(const FormatMacro* node) override {
    if (!node->verbosity().has_value()) {
      return absl::OkStatus();
    }
    absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
        &import_data_, ti_, &warning_collector_, ParametricEnv(),
        *node->verbosity());
    if (!value.ok()) {
      return TypeInferenceErrorStatus(
          (*node->verbosity())->span(), &type_,
          absl::Substitute("$0 verbosity values must be compile-time "
                           "constants; got `$1`.",
                           node->macro(), (*node->verbosity())->ToString()),
          file_table_);
    }
    absl::StatusOr<int64_t> value_as_int64 = value->GetBitValueViaSign();
    if (!value_as_int64.ok() || *value_as_int64 < 0) {
      return TypeInferenceErrorStatus(
          (*node->verbosity())->span(), &type_,
          absl::Substitute(
              "$0 verbosity values must be positive integers; got `$1`.",
              node->macro(), (*node->verbosity())->ToString()),
          file_table_);
    }
    ti_->NoteConstExpr(*node->verbosity(), *value);
    return absl::OkStatus();
  }

  absl::Status HandleFunction(const Function* function) override {
    if (function->tag() == FunctionTag::kProcInit) {
      XLS_RETURN_IF_ERROR(EvaluateAndNoteExpr(function->body()));
    }
    return absl::OkStatus();
  }

  absl::Status HandleInvocation(const Invocation* invocation) override {
    if (!IsBuiltinFn(invocation->callee())) {
      std::optional<const Function*> f =
          table_.GetCalleeInCallerContext(invocation, parametric_context_);
      XLS_RET_CHECK(f.has_value());

      if (IsChannelSetupMethod(*f)) {
        return HandleChannelSetupInvocation(invocation, (*f)->identifier());
      }

      XLS_ASSIGN_OR_RETURN(
          std::optional<const StructDefBase*> struct_or_proc_def,
          GetStructOrProcDef(*f, import_data_));
      if (struct_or_proc_def.has_value() &&
          (*struct_or_proc_def)->kind() == AstNodeKind::kProcDef) {
        XLS_ASSIGN_OR_RETURN(const Type* return_type,
                             ti_->GetItemOrError(invocation));
        if (return_type->IsProc() &&
            &return_type->AsProc().struct_def_base() == *struct_or_proc_def) {
          return HandleProcDefConstructorInvocation(*f, invocation);
        }

        XLS_ASSIGN_OR_RETURN(bool is_proc_def_spawn,
                             IsProcDefSpawnFunction(*f));
        if (is_proc_def_spawn) {
          return HandleProcDefSpawnInvocation(invocation);
        }

        XLS_ASSIGN_OR_RETURN(bool is_proc_def_next,
                             IsProcDefNextFunction(*f, import_data_));
        if (is_proc_def_next) {
          return HandleSyntheticProcDefNextInvocation(invocation);
        }
      }

      // It's basically a performance optimization that we only try this for
      // some functions. A proc `init` ultimately must be constexpr, which is
      // enforced at IR conversion time. A compiler-derived trait function has a
      // good chance of being constexpr, and straightforward testing of
      // derivation requires const asserts on their output.
      if (f.has_value() && ((*f)->tag() == FunctionTag::kProcInit ||
                            (*f)->IsCompilerDerived())) {
        XLS_RETURN_IF_ERROR(EvaluateAndNoteExpr(invocation));
      }
      return absl::OkStatus();
    }

    NameRef* callee_nameref = absl::down_cast<NameRef*>(invocation->callee());
    std::optional<const Type*> callee_type = ti_->GetItem(invocation->callee());
    if (callee_type.has_value()) {
      const auto& function_type = (*callee_type)->AsFunction();
      XLS_RETURN_IF_ERROR(NoteBuiltinInvocationConstExpr(
          callee_nameref->identifier(), invocation, function_type, ti_,
          &import_data_));
      std::optional<InterpValue> value = ti_->GetConstExprOption(invocation);
      if (value.has_value()) {
        trace_.SetResult(*value);
      }
    }
    return absl::OkStatus();
  }

  absl::Status HandleProcDefConstructorInvocation(
      const Function* constructor, const Invocation* invocation) {
    // When we come in here, evaluating the `invocation` yields the canonical
    // `ProcInitializer` (the bytecode interpreter derives that from the logic
    // inside the constructor). We take this canonical initializer and derive
    // the external initializer, which captures which channels the caller is
    // passing in. Then we store the external one as the constexpr for the
    // constructor invocation node.

    XLS_ASSIGN_OR_RETURN(InterpValue internal_initializer_value,
                         Evaluate(invocation));
    const InterpValue::ProcInitializer& internal_initializer =
        internal_initializer_value.GetProcInitializerOrDie();
    absl::flat_hash_map<const Param*, InterpValue> arg_values;
    for (int i = 0; i < constructor->params().size(); i++) {
      Expr* arg = invocation->args()[i];
      const Param* param = constructor->params()[i];
      XLS_ASSIGN_OR_RETURN(InterpValue arg_value, Evaluate(arg));
      arg_values.emplace(param, std::move(arg_value));
    }

    std::vector<InterpValue> external_instance_args;
    external_instance_args.reserve(internal_initializer.members().size());
    for (const InterpValue& internal_arg : internal_initializer.members()) {
      std::optional<InterpValue> external_arg =
          GetProcDefArgReplacement(internal_arg, arg_values);
      if (external_arg.has_value()) {
        external_instance_args.push_back(*external_arg);
      } else {
        external_instance_args.push_back(internal_arg);
      }
    }

    std::vector<std::pair<const Param*, InterpValue>>
        external_instance_forwarded_values;
    for (const auto& [param, internal_arg] :
         internal_initializer.forwarded_values()) {
      std::optional<InterpValue> external_arg =
          GetProcDefArgReplacement(internal_arg, arg_values);
      if (external_arg.has_value()) {
        external_instance_forwarded_values.emplace_back(param, *external_arg);
      } else {
        external_instance_forwarded_values.emplace_back(param, internal_arg);
      }
    }

    std::optional<const Function*> caller = GetContainingFunction(invocation);
    bool from_test_entity_caller =
        caller.has_value() && IsInTestEntity(*caller);
    if (!from_test_entity_caller &&
        IsTestProcDef(internal_initializer.proc_def())) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute(
              "Test proc `$0` can only be instantiated in a test context.",
              internal_initializer.proc_def()->identifier()),
          file_table_);
    }
    XLS_RETURN_IF_ERROR(ti_->NoteProcConstructorInvocation(
        invocation, table_.GetParametricEnv(parametric_context_),
        InterpValue::MakeProcInitializer(
            internal_initializer.proc_def(), internal_initializer.definer(),
            internal_initializer.parametrics(),
            std::move(external_instance_args),
            std::move(external_instance_forwarded_values)),
        from_test_entity_caller));
    return absl::OkStatus();
  }

  absl::Status HandleSyntheticProcDefNextInvocation(
      const Invocation* invocation) {
    XLS_RET_CHECK(invocation->callee()->kind() == AstNodeKind::kAttr);
    Expr* target_object = absl::down_cast<Attr*>(invocation->callee())->lhs();
    XLS_ASSIGN_OR_RETURN(InterpValue external_initializer,
                         Evaluate(target_object));
    XLS_RETURN_IF_ERROR(ti_->NoteProcNextInvocation(
        invocation, table_.GetParametricEnv(parametric_context_),
        external_initializer));
    return absl::OkStatus();
  }

  std::optional<InterpValue> GetProcDefArgReplacement(
      const InterpValue& internal_arg,
      const absl::flat_hash_map<const Param*, InterpValue>& replacements) {
    if (!internal_arg.IsChannelReference() && !internal_arg.IsChannelArray()) {
      return std::nullopt;
    }

    std::optional<const AstNode*> definer =
        GetChannelOrArrayDefiner(internal_arg);
    if (definer.has_value() && (*definer)->kind() == AstNodeKind::kParam) {
      const Param* param = absl::down_cast<const Param*>(*definer);
      const auto it = replacements.find(param);
      if (it != replacements.end()) {
        return it->second;
      }
    } else if (definer.has_value() &&
               (*definer)->kind() == AstNodeKind::kStructMember &&
               internal_arg.IsChannelReference()) {
      // Give each `Child::new()` call its own channel ID for each `Source` or
      // `Sink` member so `bind` can tell different instances apart (e.g.
      // `c1.input` vs. `c2.input`).
      return InterpValue::MakeChannelReference(
          internal_arg.GetChannelReferenceOrDie().GetDirection(),
          ++*next_channel_id_, *definer);
    }

    if (internal_arg.IsChannelArray()) {
      std::vector<InterpValue> new_elements;
      new_elements.reserve(
          internal_arg.GetChannelArrayOrDie().elements().size());
      bool replaced_any = false;
      for (const InterpValue& elem :
           internal_arg.GetChannelArrayOrDie().elements()) {
        std::optional<InterpValue> new_elem =
            GetProcDefArgReplacement(elem, replacements);
        if (new_elem.has_value()) {
          new_elements.push_back(*new_elem);
          replaced_any = true;
        } else {
          new_elements.push_back(elem);
        }
      }
      if (replaced_any) {
        // Assign a fresh caller-scoped array ID for this child instance; each
        // element already received a fresh ID via the recursive call above.
        return InterpValue::MakeChannelArray(
            internal_arg.GetChannelArrayOrDie().direction(),
            ++*next_channel_id_, internal_arg.GetChannelArrayOrDie().definer(),
            new_elements);
      }
    }

    return std::nullopt;
  }

  absl::Status HandleProcDefSpawnInvocation(const Invocation* invocation) {
    XLS_RET_CHECK_EQ(invocation->callee()->kind(), AstNodeKind::kAttr);
    const Expr* object =
        absl::down_cast<const Attr*>(invocation->callee())->lhs();
    XLS_ASSIGN_OR_RETURN(InterpValue external_initializer, Evaluate(object));
    XLS_RET_CHECK(external_initializer.IsProcInitializer())
        << "Expr `" << object->ToString() << "` yielded `"
        << external_initializer.ToString() << "`";
    XLS_ASSIGN_OR_RETURN(
        std::optional<const StructDefBase*> proc_def,
        GetContainingStructOrProcDef(invocation, import_data_));
    if (proc_def.has_value()) {
      const auto* spawner = absl::down_cast<const ProcDef*>(*proc_def);
      ti_->AddProcDefSpawn(spawner, external_initializer);
      if (!IsTestProcDef(spawner)) {
        XLS_RETURN_IF_ERROR(CheckSpawnedProcDoesNotNameOwnPorts(
            spawner, external_initializer, invocation));
      }
    }
    // Proc def spawns should be considered constexprs, but their value is just
    // the empty tuple. Downstream processes (e.g., bytecode interpreter, IR
    // converter) should already take care of spawns, ignoring the const value.
    ti_->NoteConstExpr(invocation, InterpValue::MakeTuple({}));
    return absl::OkStatus();
  }

  // Only the spawning proc can name the channels it connects, so a child that
  // names its own ports can't be spawned by a non-test proc.
  absl::Status CheckSpawnedProcDoesNotNameOwnPorts(
      const ProcDef* spawner, const InterpValue& external_initializer,
      const Invocation* invocation) {
    XLS_ASSIGN_OR_RETURN(
        ProcInitializerWithTypeInfo canonical,
        ti_->GetCanonicalProcInitializer(external_initializer));
    const InterpValue::ProcInitializer& initializer =
        canonical.initializer.GetProcInitializerOrDie();
    const ProcDef* child = initializer.proc_def();
    const ChannelManager& manager =
        canonical.constructor_type_info->channel_manager();
    for (const InterpValue& member : initializer.members()) {
      for (const InterpValue& ref : GetLeafChannelReferences(member)) {
        // `SetName` also records names on endpoints the child binds itself.
        // Those name the child's internal channels, which it may do, not its
        // ports.
        if (manager.GetImplicitChannelDecl(child, ref).has_value()) {
          continue;
        }
        if (absl::optional_ref<const IoObjectName> name =
                manager.GetName(child, ref);
            name.has_value()) {
          return TypeInferenceErrorStatus(
              invocation->span(), nullptr,
              absl::Substitute(
                  "`$0` spawns `$1`, which names its own port with `$2`; only "
                  "the spawning proc can name the channels it connects.",
                  spawner->identifier(), child->identifier(),
                  name->origin->ToString()),
              file_table_);
        }
      }
    }
    return absl::OkStatus();
  }

  // Records a channel setup call (bind, forward, set_name) in `ChannelManager`.
  absl::Status HandleChannelSetupInvocation(const Invocation* invocation,
                                            std::string_view method) {
    XLS_RET_CHECK_EQ(invocation->callee()->kind(), AstNodeKind::kAttr);
    XLS_RET_CHECK_EQ(invocation->args().size(), 1);
    XLS_ASSIGN_OR_RETURN(
        std::optional<const StructDefBase*> caller,
        GetContainingStructOrProcDef(invocation, import_data_));
    if (!caller.has_value() || (*caller)->kind() != AstNodeKind::kProcDef) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute("`$0` can only be called in a proc impl.", method),
          file_table_);
    }

    const Expr* lhs_expr =
        absl::down_cast<const Attr*>(invocation->callee())->lhs();
    const Expr* rhs_expr = invocation->args()[0];
    XLS_ASSIGN_OR_RETURN(InterpValue lhs, Evaluate(lhs_expr));
    XLS_ASSIGN_OR_RETURN(InterpValue rhs, Evaluate(rhs_expr));
    XLS_RET_CHECK(lhs.IsChannelReference());
    const auto* proc_def = absl::down_cast<const ProcDef*>(*caller);
    if (method == "bind") {
      XLS_RET_CHECK(rhs.IsChannelReference());
      XLS_RETURN_IF_ERROR(ti_->channel_manager().Bind(
          proc_def, lhs, rhs, lhs_expr, rhs_expr, invocation, file_table_));
    } else if (method == "forward") {
      XLS_RET_CHECK(rhs.IsChannelReference());
      XLS_RETURN_IF_ERROR(ti_->channel_manager().Forward(
          proc_def, lhs, rhs, lhs_expr, rhs_expr, invocation, file_table_));
    } else {
      XLS_RET_CHECK_EQ(method, "set_name");
      XLS_ASSIGN_OR_RETURN(std::string name, InterpValueAsString(rhs));
      XLS_RETURN_IF_ERROR(ValidateChannelName(name, proc_def, invocation));
      XLS_RETURN_IF_ERROR(ti_->channel_manager().SetName(
          proc_def, lhs, std::move(name), lhs_expr, invocation, file_table_));
    }
    ti_->NoteConstExpr(invocation, InterpValue::MakeTuple({}));
    return absl::OkStatus();
  }

  // Returns a `TypeInferenceErrorStatus` if `name` given by `invocation` in
  // `proc_def` can't be used as a channel name.
  absl::Status ValidateChannelName(std::string_view name,
                                   const ProcDef* proc_def,
                                   const Invocation* invocation) {
    if (!NameUniquer::IsValidIdentifier(name)) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute("Channel name `$0` is not a valid identifier.",
                           name),
          file_table_);
    }
    if (absl::StrContains(name, "__")) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute("Channel name `$0` contains `__`, which is not "
                           "allowed in channel names.",
                           name),
          file_table_);
    }
    // A member of `proc_def` may lower to a channel or port named after the
    // member, which must not be renamed to make room for `name`.
    if (proc_def->GetMemberByName(name).has_value()) {
      return TypeInferenceErrorStatus(
          invocation->span(), nullptr,
          absl::Substitute("`$0` is the name of a member of `$1`; choose a "
                           "different channel name.",
                           name, proc_def->identifier()),
          file_table_);
    }
    // Likewise, a channel parameter of the constructor may lower to a port
    // named after the parameter.
    if (std::optional<const Function*> constructor =
            GetContainingFunction(invocation);
        constructor.has_value()) {
      for (const Param* param : (*constructor)->params()) {
        if (param->identifier() == name) {
          return TypeInferenceErrorStatus(
              invocation->span(), nullptr,
              absl::Substitute("`$0` is the name of a parameter of `$1`; "
                               "choose a different channel name.",
                               name, (*constructor)->identifier()),
              file_table_);
        }
      }
    }
    return absl::OkStatus();
  }

  absl::StatusOr<InterpValue> Evaluate(const Expr* expr) {
    return ConstexprEvaluator::EvaluateToValue(
        &import_data_, ti_, &warning_collector_,
        table_.GetParametricEnv(parametric_context_), expr);
  }

  absl::Status EvaluateAndNoteExpr(const Expr* expr) {
    absl::StatusOr<InterpValue> val = Evaluate(expr);
    if (val.ok()) {
      trace_.SetResult(*val);
      ti_->NoteConstExpr(expr, *val);
    }
    return absl::OkStatus();
  }

  absl::Status HandleAttr(const Attr* node) override {
    XLS_ASSIGN_OR_RETURN(const Type* lhs_type,
                         ti_->GetItemOrError(node->lhs()));
    if (lhs_type->IsProc()) {
      std::optional<StructMemberNode*> member =
          lhs_type->AsProc().struct_def_base().GetMemberByName(node->attr());
      if (member.has_value() && IsProcDefStateType(type_, import_data_)) {
        InterpValue value =
            InterpValue::MakeStateElementReference((*member)->name_def());
        ti_->NoteConstExpr(node, value);
      }
    }
    if (lhs_type->IsStruct()) {
      std::optional<Function*> impl_fn =
          lhs_type->AsStruct().struct_def_base().GetImplFunction(node->attr());
      if (impl_fn.has_value()) {
        if ((*impl_fn)->IsMethod()) {
          absl::StatusOr<InterpValue> curried_val = Evaluate(node->lhs());
          if (curried_val.ok()) {
            InterpValue val =
                InterpValue::MakeFunction(InterpValue::CurriedFnData{
                    InterpValue::UserFnData{(*impl_fn)->owner(), *impl_fn},
                    {*curried_val}});
            ti_->NoteConstExpr(node, val);
          }
        } else {
          ti_->NoteConstExpr(node,
                             InterpValue::MakeFunction(InterpValue::UserFnData{
                                 (*impl_fn)->owner(), *impl_fn}));
        }
      }
    }

    return absl::OkStatus();
  }

  absl::Status HandleParam(const Param* node) override {
    if (IsProcDefStateType(type_, import_data_)) {
      InterpValue value =
          InterpValue::MakeStateElementReference(node->name_def());
      ti_->NoteConstExpr(node, value);
      ti_->NoteConstExpr(node->name_def(), value);
      return absl::OkStatus();
    }

    absl::optional_ref<const ChannelType> channel_type =
        type_.GetDirectOrElementChannelType();
    if (channel_type.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          InterpValue value,
          CreateChannelReferenceOrArray(
              &type_, [this] { return ++*next_channel_id_; }, node));
      ti_->NoteConstExpr(node, value);
      ti_->NoteConstExpr(node->name_def(), value);
    }
    return absl::OkStatus();
  }

  absl::Status HandleChannelDecl(const ChannelDecl* node) override {
    XLS_RET_CHECK(type_.IsTuple());
    XLS_RET_CHECK_EQ(type_.AsTuple().size(), 2);

    // Note that `GetChannelReferencePair` doesn't consider the channel
    // direction of the passed-in type, so we arbitrarily pick the out side of
    // the tuple here.
    XLS_ASSIGN_OR_RETURN((std::pair<InterpValue, InterpValue> pair),
                         CreateChannelReferencePair(
                             &type_.AsTuple().GetMemberType(0),
                             [this] { return ++*next_channel_id_; }, node));

    InterpValue ends = InterpValue::MakeTuple(
        std::vector<InterpValue>{pair.first, pair.second});
    ti_->NoteConstExpr(node, ends);
    return absl::OkStatus();
  }

  absl::Status HandleStructInstance(const StructInstance* node) override {
    if (!type_.IsProc()) {
      return absl::OkStatus();
    }

    // For a `StructInstance` node that is creating an impl-style proc, the
    // constexpr value is a `ProcInitializer`.
    absl::flat_hash_set<const Param*> retained_params;
    const ProcType& type = type_.AsProc();
    std::vector<InterpValue> member_values;
    member_values.reserve(type.struct_def_base().members().size());
    for (const StructMemberNode* member : type.struct_def_base().members()) {
      const std::string& member_name = member->name();
      absl::optional_ref<const Type> maybe_member_type =
          type.GetMemberTypeByName(member_name);
      XLS_RET_CHECK(maybe_member_type.has_value());

      // Default-initialize the potential IoObject member if no initializer is
      // provided.
      absl::StatusOr<Expr*> maybe_initializer = node->GetExpr(member_name);
      if (!maybe_initializer.ok()) {
        XLS_RET_CHECK(absl::IsNotFound(maybe_initializer.status()));
        XLS_ASSIGN_OR_RETURN(InterpValue value,
                             CreateChannelReferenceOrArray(
                                 maybe_member_type.as_pointer(),
                                 [this] { return ++*next_channel_id_; },
                                 /*definer=*/member));
        ti_->NoteConstExpr(member, value);
        ti_->NoteConstExpr(member->name_def(), value);
        member_values.push_back(std::move(value));
        continue;
      }

      Expr* initializer = *maybe_initializer;
      absl::StatusOr<InterpValue> value = ConstexprEvaluator::EvaluateToValue(
          &import_data_, ti_, &warning_collector_,
          table_.GetParametricEnv(parametric_context_), initializer);

      if (!value.ok()) {
        return TypeInferenceErrorStatus(
            initializer->span(), &type_,
            absl::Substitute("Initializer for member `$0` of proc `$1` must be "
                             "possible to evaluate at compile time.",
                             member_name,
                             type.AsProc().struct_def_base().identifier()),
            file_table_);
      }

      // Note that currently we only track proc retention of channel and channel
      // array params, both of which have ChannelReference InterpValues. It may
      // be necessary in the future to track retention of spawned procs.
      if (value->IsChannelReference() || value->IsChannelArray()) {
        std::optional<const AstNode*> definer =
            GetChannelOrArrayDefiner(*value);
        if (definer.has_value() && (*definer)->kind() == AstNodeKind::kParam) {
          retained_params.insert(absl::down_cast<const Param*>(*definer));
        }
      }

      ti_->NoteConstExpr(initializer, *value);
      member_values.push_back(*value);
    }

    std::vector<std::pair<const Param*, InterpValue>> forwarded_values;
    std::optional<const Function*> constructor = GetContainingFunction(node);
    XLS_RET_CHECK(constructor.has_value());
    for (const Param* param : (*constructor)->params()) {
      if (!retained_params.contains(param)) {
        // As above, we only track forwarding of channel and channel array
        // params currently.
        std::optional<InterpValue> param_value = ti_->GetConstExprOption(param);
        if (param_value.has_value() && (param_value->IsChannelReference() ||
                                        param_value->IsChannelArray())) {
          forwarded_values.emplace_back(param, *param_value);
        }
      }
    }

    std::vector<InterpValue> parametrics;
    parametrics.reserve(type.struct_def_base().parametric_bindings().size());
    std::vector<std::pair<std::string, InterpValue>> env_items;
    env_items.reserve(type.struct_def_base().parametric_bindings().size());
    for (const ParametricBinding* binding :
         type.struct_def_base().parametric_bindings()) {
      XLS_ASSIGN_OR_RETURN(InterpValue value,
                           ti_->GetConstExpr(binding->name_def()));
      parametrics.push_back(value);
      env_items.emplace_back(binding->identifier(), value);
    }

    auto inst = InterpValue::MakeProcInitializer(
        &absl::down_cast<const ProcDef&>(type.struct_def_base()), node,
        parametrics, member_values, std::move(forwarded_values));

    // Note: the env that we put in the initializer has values for the defaulted
    // bindings, while in some other situations, a ParametricEnv omits those.
    // `table_.GetParametricEnv()` would also yield an env without the defaulted
    // binding values, which is why we don't use that.
    ti_->NoteCanonicalProcInitializer(node, ParametricEnv(env_items), inst);
    return absl::OkStatus();
  }

 private:
  InferenceTable& table_;
  Module& module_;
  ImportData& import_data_;
  WarningCollector& warning_collector_;
  const FileTable& file_table_;
  InferenceTableConverter& converter_;
  Evaluator& evaluator_;
  ParametricStructInstantiator& parametric_struct_instantiator_;
  TypeSystemTracer& tracer_;
  std::optional<const ParametricContext*> parametric_context_;
  const Type& type_;
  TypeInfo* ti_;
  TypeSystemTrace trace_;
  int64_t* const next_channel_id_;
};

class ConstantCollectorImpl : public ConstantCollector {
 public:
  ConstantCollectorImpl(
      InferenceTable& table, Module& module, ImportData& import_data,
      WarningCollector& warning_collector, const FileTable& file_table,
      InferenceTableConverter& converter, Evaluator& evaluator,
      ParametricStructInstantiator& parametric_struct_instantiator,
      TypeSystemTracer& tracer)
      : table_(table),
        module_(module),
        import_data_(import_data),
        warning_collector_(warning_collector),
        file_table_(file_table),
        converter_(converter),
        evaluator_(evaluator),
        parametric_struct_instantiator_(parametric_struct_instantiator),
        tracer_(tracer) {}

  absl::Status CollectConstants(
      std::optional<const ParametricContext*> parametric_context,
      const AstNode* node, const Type& type, TypeInfo* ti) override {
    TypeSystemTrace trace =
        tracer_.TraceCollectConstants(parametric_context, node);
    Visitor visitor(
        table_, module_, import_data_, warning_collector_, file_table_,
        converter_, evaluator_, parametric_struct_instantiator_, tracer_,
        parametric_context, type, ti, std::move(trace), &next_channel_id_);
    XLS_RETURN_IF_ERROR(node->Accept(&visitor));

    if (const AstNode* parent_node = node->parent();
        parent_node && parent_node->kind() == AstNodeKind::kMatch) {
      const Match* parent_as_match = absl::down_cast<const Match*>(parent_node);
      if (parent_as_match->IsConst() && node == parent_as_match->matched()) {
        return EvaluateAndNoteMatchSelection(
            &import_data_, ti, &warning_collector_,
            table_.GetParametricEnv(parametric_context), parent_as_match);
      }
    }

    return absl::OkStatus();
  }

 private:
  absl::Status EvaluateAndNoteMatchSelection(
      ImportData* import_data, TypeInfo* type_info,
      WarningCollector* warning_collector, const ParametricEnv& bindings,
      const Match* match) {
    Module* module = match->owner();
    std::vector<MatchArm*> construct_match_arms;
    construct_match_arms.reserve(match->arms().size());

    // Construct a new Match object, which has the same `matched` and
    // `patterns` as the original. Create a new expression for each arm
    // so that the whole match can be evaluated to know which arm is selected.
    for (int64_t i = 0; i < match->arms().size(); ++i) {
      MatchArm* arm = match->arms()[i];
      // Create a new expression for this arm - a number
      // with the index of the arm.
      Number* expr = module->Make<Number>(
          Span::Fake(), absl::StrFormat("%d", i), NumberKind::kOther,
          CreateU32Annotation(*module, Span::Fake()));

      type_info->SetItem(expr, BitsType::MakeU32());
      type_info->NoteConstExpr(expr, InterpValue::MakeUBits(32, i));

      construct_match_arms.push_back(
          module->Make<MatchArm>(arm->span(), arm->patterns(), expr));
    }

    XLS_ASSIGN_OR_RETURN(Expr * fake_matched, CloneNode(match->matched()));
    std::optional<Type*> matched_type = type_info->GetItem(match->matched());
    XLS_RET_CHECK(matched_type.has_value());
    type_info->SetItem(fake_matched, **matched_type);
    XLS_RETURN_IF_ERROR(ConstexprEvaluator::Evaluate(
        import_data, type_info, warning_collector, bindings, match->matched(),
        *matched_type));
    XLS_ASSIGN_OR_RETURN(InterpValue matched_val,
                         type_info->GetConstExpr(match->matched()));
    type_info->NoteConstExpr(fake_matched, matched_val);

    Match* fake_match =
        module->Make<Match>(match->span(), fake_matched, construct_match_arms);

    XLS_ASSIGN_OR_RETURN(
        InterpValue interp_match,
        ConstexprEvaluator::EvaluateToValue(
            import_data, type_info, warning_collector, bindings, fake_match));
    XLS_ASSIGN_OR_RETURN(uint32_t arm_id, interp_match.GetBitValueUnsigned());
    type_info->NoteArmSelectionResult(match, arm_id);

    // Note: it's only legal for an arm to have multiple patterns if none of
    // the patterns have a `NameDef`.
    if (match->arms()[arm_id]->patterns().size() == 1) {
      const auto note_members =
          [&](AstNode* pattern_node, TypeOrAnnotation _,
              std::optional<InterpValue> const_expr) -> absl::Status {
        if (const_expr.has_value() &&
            pattern_node->kind() == AstNodeKind::kNameDef) {
          type_info->NoteConstExpr(pattern_node, *const_expr);
        }
        return absl::OkStatus();
      };
      XLS_RETURN_IF_ERROR(
          MatchPatternToType(note_members, match->arms()[arm_id]->patterns()[0],
                             *matched_type, file_table_, matched_val));
    }
    return absl::OkStatus();
  }

  InferenceTable& table_;
  Module& module_;
  ImportData& import_data_;
  WarningCollector& warning_collector_;
  const FileTable& file_table_;
  InferenceTableConverter& converter_;
  Evaluator& evaluator_;
  ParametricStructInstantiator& parametric_struct_instantiator_;
  TypeSystemTracer& tracer_;
  int64_t next_channel_id_ = 0;
};

}  // namespace

std::unique_ptr<ConstantCollector> CreateConstantCollector(
    InferenceTable& table, Module& module, ImportData& import_data,
    WarningCollector& warning_collector, const FileTable& file_table,
    InferenceTableConverter& converter, Evaluator& evaluator,
    ParametricStructInstantiator& parametric_struct_instantiator,
    TypeSystemTracer& tracer) {
  return std::make_unique<ConstantCollectorImpl>(
      table, module, import_data, warning_collector, file_table, converter,
      evaluator, parametric_struct_instantiator, tracer);
}

}  // namespace xls::dslx
