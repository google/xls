// Copyright 2023 The XLS Authors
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

#include "xls/dslx/ir_convert/function_converter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/substitute.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "xls/common/attribute_data.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/constexpr_evaluator.h"
#include "xls/dslx/conversion_record.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/ast_node_visitor_with_default.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/proc_id.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/interp_value_utils.h"
#include "xls/dslx/ir_convert/channel_scope.h"
#include "xls/dslx/ir_convert/convert_format_macro.h"
#include "xls/dslx/ir_convert/convert_options.h"
#include "xls/dslx/ir_convert/fuzz_test_converter.h"
#include "xls/dslx/ir_convert/ir_conversion_utils.h"
#include "xls/dslx/ir_convert/proc_config_ir_converter.h"
#include "xls/dslx/ir_convert/proc_scoped_channel_scope.h"
#include "xls/dslx/mangle.h"
#include "xls/dslx/type_system/channel_manager.h"
#include "xls/dslx/type_system/deduce_utils.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system/unwrap_meta_type.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/warning_collector.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/channel.h"
#include "xls/ir/fileno.h"
#include "xls/ir/foreign_function.h"
#include "xls/ir/format_strings.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/name_uniquer.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/ir/verifier.h"
#include "xls/ir/xls_ir_interface.pb.h"

namespace xls::dslx {
namespace {

constexpr WarningCollector* kNoWarningCollector = nullptr;

// Generates a unique, human-readable label identifying the given conditional
// branch (or match arm) for use as a synthesized coverpoint name. The label
// contains the enclosing function name, the branch kind, and a line/col; it
// deliberately excludes any file path so the label can be used as a Verilog
// cover property name.
std::string CoverpointLabel(const FunctionBase* function,
                            const Conditional* node, bool then_arm) {
  std::string_view function_name = function->name();
  std::string_view branch_kind;
  if (node->IsElseIf()) {
    branch_kind = then_arm ? "else_if" : "else";
  } else {
    branch_kind = then_arm ? "then" : "else";
  }
  std::optional<Span> span = node->GetSpan();
  if (span.has_value()) {
    return absl::StrFormat("%s_%s_line_%d_col_%d", function_name, branch_kind,
                           span->start().GetHumanLineno(),
                           span->start().colno() + 1);
  }
  return absl::StrFormat("%s_%s_line_0_col_0", function_name, branch_kind);
}

std::string MatchArmLabel(const FunctionBase* function, const Match* node,
                          int64_t arm_index) {
  std::string_view function_name = function->name();
  std::optional<Span> span = node->GetSpan();
  if (span.has_value()) {
    return absl::StrFormat("%s_match_arm%d_line_%d_col_%d", function_name,
                           arm_index, span->start().GetHumanLineno(),
                           span->start().colno() + 1);
  }
  return absl::StrFormat("%s_match_arm%d_line_0_col_0", function_name,
                         arm_index);
}

// For values that are generic sizes (e.g. indexing into an array) we prefer to
// use this bitwidth, which should suffice for all programs we can compile in
// effect.
//
// This corresponds to what we think of as our "usize" type, though we don't
// actually have that type yet, tracked in
// https://github.com/google/xls/issues/450
constexpr size_t kUsizeBits = 32;

absl::StatusOr<BValue> ReverseArray(BValue arg,
                                    const SourceInfo& loc = SourceInfo()) {
  XLS_ASSIGN_OR_RETURN(xls::ArrayType * array_type, arg.GetType()->AsArray());
  std::vector<BValue> elements;
  elements.reserve(array_type->size());
  for (int64_t i = array_type->size(); i > 0; --i) {
    BValue index = arg.builder()->Literal(UBits(i - 1, 64));
    elements.push_back(arg.builder()->ArrayIndex(arg, {index}, loc));
  }
  return arg.builder()->Array(elements, array_type->element_type(), loc);
}

// Returns a status that indicates an error in the IR conversion process.
absl::Status IrConversionErrorStatus(const std::optional<Span>& span,
                                     std::string_view message,
                                     const FileTable& file_table) {
  return absl::InternalError(absl::StrFormat(
      "IrConversionError: %s %s",
      span ? span->ToString(file_table) : "<no span>", message));
}

// TODO: https://github.com/google/xls/issues/4125 - This is brittle but
// preserves the pre-existing behavior of explicit state access. We need to
// replace string keys with `StateElement` keys.
std::string GetStateElementName(const Expr* expr) {
  if (expr->kind() == AstNodeKind::kAttr) {
    return std::string(absl::down_cast<const Attr*>(expr)->attr());
  }
  return expr->ToString();
}

BValue ExtendBits(BValue input, int64_t new_bit_count, bool sign_extend,
                  const SourceInfo& loc = SourceInfo()) {
  // A zero-width DSLX value represents zero and has no sign bit to extend.
  if (sign_extend && input.BitCountOrDie() > 0) {
    return input.builder()->SignExtend(input, new_bit_count, loc);
  }
  return input.builder()->ZeroExtend(input, new_bit_count, loc);
}

}  // namespace

absl::StatusOr<xls::Function*> EmitImplicitTokenEntryWrapper(
    xls::Function* implicit_token_f, dslx::Function* dslx_function, bool is_top,
    PackageInterfaceProto* interface_proto,
    const PackageInterfaceProto::Function& implicit_token_proto) {
  XLS_RET_CHECK_GE(implicit_token_f->params().size(), 2);
  XLS_ASSIGN_OR_RETURN(
      std::string mangled_name,
      MangleDslxName(dslx_function->owner()->name(),
                     dslx_function->identifier(), CallingConvention::kTypical,
                     /*free_keys=*/{}, /*parametric_env=*/{}));
  PackageInterfaceProto::Function* wrapper_proto =
      interface_proto->add_functions();
  wrapper_proto->mutable_base()->set_name(mangled_name);
  FunctionBuilder fb(mangled_name, implicit_token_f->package(), true);
  fb.SetForeignFunctionData(dslx_function->extern_verilog_module());
  // Entry is a top entity.
  if (is_top) {
    XLS_RETURN_IF_ERROR(fb.SetAsTop());
  }
  // Clone all the params except for the leading `(token, bool)`.
  std::vector<BValue> params;
  for (const xls::Param* p : implicit_token_f->params().subspan(2)) {
    params.push_back(fb.Param(p->name(), p->GetType(), p->loc()));
    auto* param = wrapper_proto->add_parameters();
    param->set_name(p->name());
    *param->mutable_type() = p->GetType()->ToProto();
  }
  // Copy sv data
  for (int64_t i = 0; i < implicit_token_f->params().size() - 2; ++i) {
    if (implicit_token_proto.parameters(i + 2).has_sv_type()) {
      wrapper_proto->mutable_parameters(i)->set_sv_type(
          implicit_token_proto.parameters(i + 2).sv_type());
    }
  }

  // Invoke the function with the primordial "implicit token" values.
  BValue token = fb.AfterAll({});
  BValue activated = fb.Literal(Value::Bool(true));
  std::vector<BValue> args = {token, activated};
  args.insert(args.end(), params.begin(), params.end());

  // The built wrapper simply "exists" inside of the package as a side effect of
  // IR conversion, no need to return it back out to caller.
  BValue wrapped_result = fb.Invoke(args, implicit_token_f);
  XLS_RET_CHECK(wrapped_result.GetType()->IsTuple());
  BValue result = fb.TupleIndex(wrapped_result, 1);
  XLS_ASSIGN_OR_RETURN(xls::Function * wrapper,
                       fb.BuildWithReturnValue(result));
  // If the wrapped function has a kFuzzTest attribute (containing parameter
  // fuzzing domains), propagate it to the top-level wrapper. Even though the
  // original DSLX function doesn't have token parameters, DSLX functions
  // containing asserts are wrapped in implicit-token versions to handle
  // token-passing IR constraints. Because the generated C++ fuzzer targets the
  // top-level wrapper (which internally feeds dummy tokens to the inner
  // function), the domain boundary information must reside on the top-level
  // wrapper to be seen by the fuzzer generator.
  for (const auto& attr : implicit_token_f->attributes()) {
    if (attr.kind() == xls::AttributeKind::kFuzzTest) {
      wrapper->AddAttribute(attr);
    }
  }
  return wrapper;
}

bool GetRequiresImplicitToken(const dslx::Function& f, ImportData* import_data,
                              const ConvertOptions& options) {
  if (options.force_implicit_token_calling_convention) {
    return true;
  }
  std::optional<bool> requires_opt =
      import_data->GetRootTypeInfo().value()->GetRequiresImplicitToken(f);

  CHECK(requires_opt.has_value());
  bool requires_for_test = options.convert_tests && f.parent() != nullptr &&
                           f.parent()->kind() == AstNodeKind::kTestFunction;
  return requires_opt.value() || requires_for_test;
}

// RAII helper that swaps out the current_type_info_ member on the
// FunctionConverter within a scope -- this is useful for cases where we
// temporarily traverse to emit things in other modules than the module
// containing the function being converted.
struct ScopedTypeInfoSwap {
  ScopedTypeInfoSwap(FunctionConverter* converter, TypeInfo* new_type_info)
      : converter_(converter),
        original_type_info_(converter_->current_type_info_),
        new_type_info_(new_type_info) {
    CHECK(new_type_info != nullptr);
    converter_->current_type_info_ = new_type_info;
  }

  // Move-only type.
  ScopedTypeInfoSwap(ScopedTypeInfoSwap&& other) {
    converter_ = other.converter_;
    original_type_info_ = other.original_type_info_;
    new_type_info_ = other.new_type_info_;
    other.converter_ = nullptr;
    other.original_type_info_ = nullptr;
    other.new_type_info_ = nullptr;
  }
  ScopedTypeInfoSwap& operator=(ScopedTypeInfoSwap&& other) {
    CHECK(other.converter_ != nullptr);
    converter_ = other.converter_;
    original_type_info_ = other.original_type_info_;
    new_type_info_ = other.new_type_info_;
    other.converter_ = nullptr;
    other.original_type_info_ = nullptr;
    other.new_type_info_ = nullptr;
    return *this;
  }
  ScopedTypeInfoSwap(const ScopedTypeInfoSwap&) = delete;
  ScopedTypeInfoSwap& operator=(const ScopedTypeInfoSwap&) = delete;

  ~ScopedTypeInfoSwap() {
    if (converter_ == nullptr) {
      return;
    }
    CHECK_EQ(converter_->current_type_info_, new_type_info_);
    converter_->current_type_info_ = original_type_info_;
  }

  FunctionConverter* converter_;
  TypeInfo* original_type_info_;
  TypeInfo* new_type_info_;
};

// RAII helper that establishes a control predicate for a lexical scope that
// chains onto the original control predicate.
//
// Automatically determines whether this is necessary at all by looking at
// whether the "parent" `FunctionConverter` has an implicit token calling
// convention, becomes a nop otherwise.
class ScopedControlPredicate {
 public:
  using ChainedPredicateFun = std::function<BValue(const PredicateFun&)>;

  ScopedControlPredicate(FunctionConverter* parent,
                         ChainedPredicateFun make_predicate)
      : parent_(parent), active_(parent->implicit_token_data_.has_value()) {
    if (!active_) {
      return;
    }
    orig_control_predicate_ =
        parent_->implicit_token_data_->create_control_predicate;
    // Curry "make_predicate" with the control-predicate-creating function we
    // had before -- this lets us build our "chain" of control predication.
    parent_->implicit_token_data_->create_control_predicate =
        [this, make_predicate = std::move(make_predicate)] {
          return make_predicate(orig_control_predicate_);
        };
  }

  ~ScopedControlPredicate() {
    if (!active_) {
      return;
    }
    parent_->implicit_token_data_->create_control_predicate =
        orig_control_predicate_;
  }

 private:
  FunctionConverter* parent_;

  // Whether implicit token calling convention is active for this conversion.
  const bool active_;

  // The original control predicate before entering this lexical scope, and that
  // is restored afterwards.
  PredicateFun orig_control_predicate_;
};

// Helper that dispatches to the appropriate FunctionConverter handler for the
// AST node being visited.
class FunctionConverterVisitor : public AstNodeVisitor {
 public:
  explicit FunctionConverterVisitor(FunctionConverter* converter)
      : converter_(converter) {}

  // Causes node "n" to accept this visitor (basic double-dispatch).
  absl::Status Visit(const AstNode* n) {
    XLS_RET_CHECK_NE(n, nullptr);
    VLOG(6) << "Visiting: `" << n->ToString() << "` (" << n->GetNodeTypeName()
            << ") @ " << SpanToString(n->GetSpan(), converter_->file_table());
    return n->Accept(this);
  }

  // Causes all children of "node" to accept this visitor.
  absl::Status VisitChildren(const AstNode* node) {
    if (const ConstFor* loop = dynamic_cast<const ConstFor*>(node)) {
      std::optional<const Expr*> unrolled_for =
          converter_->GetUnrolledForLoop(loop);
      if (unrolled_for.has_value()) {
        return (*unrolled_for)->Accept(this);
      } else {
        return absl::FailedPreconditionError(absl::StrCat(
            "unroll_for! or const for should have been unrolled by now at: ",
            loop->span().ToString(converter_->file_table())));
      }
    }
    for (AstNode* child : node->GetChildren(/*want_types=*/false)) {
      XLS_RETURN_IF_ERROR(Visit(child));
    }
    return absl::OkStatus();
  }

  absl::Status HandleConstAssert(const ConstAssert* node) override {
    // No need to IR-convert these, because they're checked by the typechecker.
    return absl::OkStatus();
  }

  // A macro used for AST types where we want to visit all children, then call
  // the FunctionConverter handler (i.e. postorder traversal).
#define TRAVERSE_DISPATCH(__type)                            \
  absl::Status Handle##__type(const __type* node) override { \
    XLS_RETURN_IF_ERROR(VisitChildren(node));                \
    return converter_->Handle##__type(node);                 \
  }

  // keep-sorted start
  TRAVERSE_DISPATCH(AllOnesMacro)
  TRAVERSE_DISPATCH(Binop)
  TRAVERSE_DISPATCH(ConstFor)
  TRAVERSE_DISPATCH(Unop)
  TRAVERSE_DISPATCH(XlsTuple)
  TRAVERSE_DISPATCH(ZeroMacro)
  // keep-sorted end

  // A macro used for AST types where we don't want to visit any children, just
  // call the FunctionConverter handler.
#define NO_TRAVERSE_DISPATCH(__type)                         \
  absl::Status Handle##__type(const __type* node) override { \
    return converter_->Handle##__type(node);                 \
  }

  // keep-sorted start
  NO_TRAVERSE_DISPATCH(Array)
  NO_TRAVERSE_DISPATCH(Attr)
  NO_TRAVERSE_DISPATCH(Cast)
  NO_TRAVERSE_DISPATCH(ChannelDecl)
  NO_TRAVERSE_DISPATCH(ColonRef)
  NO_TRAVERSE_DISPATCH(Conditional)
  NO_TRAVERSE_DISPATCH(ConstantDef)
  NO_TRAVERSE_DISPATCH(For)
  NO_TRAVERSE_DISPATCH(FormatMacro)
  NO_TRAVERSE_DISPATCH(Index)
  NO_TRAVERSE_DISPATCH(Invocation)
  NO_TRAVERSE_DISPATCH(Let)
  NO_TRAVERSE_DISPATCH(Match)
  NO_TRAVERSE_DISPATCH(NameRef)
  NO_TRAVERSE_DISPATCH(Number)
  NO_TRAVERSE_DISPATCH(Param)
  NO_TRAVERSE_DISPATCH(Range)
  NO_TRAVERSE_DISPATCH(Spawn)
  NO_TRAVERSE_DISPATCH(SplatStructInstance)
  NO_TRAVERSE_DISPATCH(Statement)
  NO_TRAVERSE_DISPATCH(StatementBlock)
  NO_TRAVERSE_DISPATCH(String)
  NO_TRAVERSE_DISPATCH(StructInstance)
  NO_TRAVERSE_DISPATCH(TupleIndex)
  // keep-sorted end

  // A macro used for AST types that we never expect to visit (if we do we
  // provide an error message noting it was unexpected).
#define INVALID(__type)                                      \
  absl::Status Handle##__type(const __type* node) override { \
    return Invalid(node);                                    \
  }

  // These are always custom-visited (i.e. traversed to in a specialized way
  // from their parent nodes).
  // keep-sorted start
  INVALID(Attribute)
  INVALID(FunctionRef)
  INVALID(FuzzTestFunction)
  INVALID(MatchArm)
  INVALID(NameDef)
  INVALID(ParametricBinding)
  INVALID(ProcAlias)
  INVALID(RestOfTuple)
  INVALID(Slice)
  INVALID(StructPattern)
  INVALID(SumVariantPayloadPattern)
  INVALID(TestFunction)
  INVALID(TestProc)
  INVALID(TuplePattern)
  INVALID(TypeRef)
  INVALID(VerbatimNode)
  INVALID(WidthSlice)
  INVALID(WildcardPattern)
  // keep-sorted end
  // keep-sorted start
  INVALID(AnyTypeAnnotation)
  INVALID(ArrayTypeAnnotation)
  INVALID(BuiltinTypeAnnotation)
  INVALID(ChannelTypeAnnotation)
  INVALID(ConstConditionalTypeAnnotation)
  INVALID(ConstMatchTypeAnnotation)
  INVALID(ElementTypeAnnotation)
  INVALID(FunctionTypeAnnotation)
  INVALID(GenericTypeAnnotation)
  INVALID(MemberTypeAnnotation)
  INVALID(ParamTypeAnnotation)
  INVALID(ReturnTypeAnnotation)
  INVALID(SelfTypeAnnotation)
  INVALID(SliceTypeAnnotation)
  INVALID(TupleTypeAnnotation)
  INVALID(TypeRefTypeAnnotation)
  INVALID(TypeVariableTypeAnnotation)
  // keep-sorted end

  // The visitor operates within a function, so none of these should be visible.
  // keep-sorted start
  INVALID(BuiltinNameDef)
  INVALID(EnumDef)
  INVALID(Function)
  INVALID(Impl)
  INVALID(Import)
  INVALID(Lambda)
  INVALID(Module)
  INVALID(Proc)
  INVALID(ProcDef)
  INVALID(ProcMember)
  INVALID(QuickCheck)
  INVALID(StructDef)
  INVALID(StructMemberNode)
  INVALID(SumDef)
  INVALID(SumInstance)
  INVALID(SumVariant)
  INVALID(Trait)
  INVALID(TypeAlias)
  INVALID(Use)
  INVALID(UseTreeEntry)
  // keep-sorted end

 private:
  // Called when we visit a node we don't expect to observe in the traversal.
  absl::Status Invalid(const AstNode* node) {
    return absl::UnimplementedError(absl::StrFormat(
        "AST node unsupported for IR conversion: %s @ %s",
        node->GetNodeTypeName(),
        SpanToString(node->GetSpan(), converter_->file_table())));
  }

  // The converter object we call back to for node handling.
  FunctionConverter* converter_;
};

absl::Status FunctionConverter::Visit(const AstNode* node) {
  FunctionConverterVisitor visitor(this);
  return visitor.Visit(node);
}

/* static */ std::string FunctionConverter::IrValueToString(
    const IrValue& value) {
  return absl::visit(
      Visitor{
          [](BValue b) {
            if (b.valid()) {
              return absl::StrFormat("%s (%p)", b.ToString(), b.node());
            } else {
              return absl::StrFormat("%p", b.node());
            }
          },
          [](CValue c) { return absl::StrFormat("%p", c.value.node()); },
          [](Channel* chan) {
            return absl::StrFormat("%s (%p)", chan->name(), chan);
          },
          [](ChannelInterface* ci) {
            return absl::StrFormat("%s %s (%p)", ci->name(),
                                   ChannelDirectionToString(ci->direction()),
                                   ci);
          },
          [](ChannelArray* ca) { return absl::StrFormat("%p", ca); },
          [](ProcDefInstance* instance) {
            return absl::StrCat("instance of ",
                                instance->proc_def->identifier());
          },
          [](xls::StateElement* se) {
            return absl::StrFormat("StateElement %s (%p)", se->name(),
                                   static_cast<const void*>(se));
          },
      },
      value);
}

FunctionConverter::FunctionConverter(PackageData& package_data, Module* module,
                                     ImportData* import_data,
                                     ConvertOptions options,
                                     ProcConversionData* proc_data,
                                     ChannelScope* channel_scope, bool is_top)
    : package_data_(package_data),
      module_(module),
      import_data_(import_data),
      options_(options),
      ir_fileno_(module->fs_path().has_value()
                     ? package_data.conversion_info->package->GetOrCreateFileno(
                           std::string{module->fs_path().value()})
                     : xls::Fileno(0)),
      proc_data_(proc_data),
      channel_scope_(channel_scope),
      is_top_(is_top),
      name_uniquer_("_") {
  VLOG(5) << "Constructed IR converter: " << this;
}

bool FunctionConverter::GetRequiresImplicitToken(
    const dslx::Function* f) const {
  return xls::dslx::GetRequiresImplicitToken(*f, import_data_, options_);
}

void FunctionConverter::SetFunctionBuilder(
    std::unique_ptr<BuilderBase> builder) {
  CHECK_EQ(function_builder_, nullptr);
  function_proto_.reset();
  proc_proto_.reset();
  PackageInterfaceProto::FunctionBase* base;
  if (builder->function()->IsFunction()) {
    function_proto_ = package_data_.conversion_info->interface.add_functions();
    base = function_proto_.value()->mutable_base();
  } else {
    CHECK(builder->function()->IsProc())
        << "Building of block interfaces unsupported.";
    proc_proto_ = package_data_.conversion_info->interface.add_procs();
    base = proc_proto_.value()->mutable_base();
  }
  *base->mutable_name() = builder->function()->name();
  if (is_top_) {
    base->set_top(true);
  }
  function_builder_ = std::move(builder);
}

void FunctionConverter::AddConstantDep(ConstantDef* constant_def) {
  VLOG(2) << "Adding constant dep: " << constant_def->ToString();
  constant_deps_.push_back(constant_def);
}

absl::Status FunctionConverter::DefAlias(const AstNode* from,
                                         const AstNode* to) {
  XLS_RET_CHECK_NE(from, to);
  auto it = node_to_ir_.find(from);
  if (it == node_to_ir_.end()) {
    return absl::InternalError(absl::StrFormat(
        "TypeAliasError: %s internal error during IR conversion: could not "
        "find AST node for aliasing: `%s` (%s) to: `%s` (%s)",
        SpanToString(from->GetSpan(), file_table()), from->ToString(),
        from->GetNodeTypeName(), to->ToString(), to->GetNodeTypeName()));
  }
  IrValue value = it->second;
  VLOG(6) << absl::StreamFormat(
      "Aliased node '%s' (%s) to be same as '%s' (%s): %s", to->ToString(),
      to->GetNodeTypeName(), from->ToString(), from->GetNodeTypeName(),
      IrValueToString(value));
  node_to_ir_[to] = std::move(value);
  if (const auto* name_def = dynamic_cast<const NameDef*>(to)) {
    // Name the aliased node based on the identifier in the NameDef.
    IrValue from_ir_value = node_to_ir_.at(from);
    if (std::holds_alternative<BValue>(from_ir_value)) {
      BValue ir_node = std::get<BValue>(from_ir_value);
      XLS_RET_CHECK(ir_node.valid());
      if (ir_node.node()->op() != Op::kParam) {
        ir_node.SetName(name_def->identifier());
      }
    } else if (std::holds_alternative<CValue>(from_ir_value)) {
      BValue ir_node = std::get<CValue>(from_ir_value).value;
      XLS_RET_CHECK(ir_node.valid());
      if (ir_node.node()->op() != Op::kParam) {
        ir_node.SetName(name_def->identifier());
      }
    }
    // Do nothing for channels; they have no BValue-type representation (they
    // exist as _global_ entities, not nodes in a Proc's IR), so they can't
    // be [re]named.
  }
  return absl::OkStatus();
}

absl::StatusOr<BValue> FunctionConverter::DefWithStatus(
    const AstNode* node,
    const std::function<absl::StatusOr<BValue>(const SourceInfo&)>& ir_func) {
  SourceInfo loc = ToSourceInfo(node->GetSpan());
  XLS_ASSIGN_OR_RETURN(BValue result, ir_func(loc));
  VLOG(6) << absl::StreamFormat("Define node '%s' (%s) to be %s @ %s",
                                node->ToString(), node->GetNodeTypeName(),
                                IrValueToString(result),
                                SpanToString(node->GetSpan(), file_table()));

  // If there was an error in the function builder while defining this node
  // (which is an internal error -- the system-level expectation is that any
  // issues that would occur in IR building would have been caught previously in
  // type inference) then we flag them here to avoid returning husks of BValues
  // that callers can trip over and segfault (e.g. because they have a nullptr
  // type).
  XLS_RETURN_IF_ERROR(function_builder_->GetError());

  SetNodeToIr(node, result);
  return result;
}

BValue FunctionConverter::Def(
    const AstNode* node,
    const std::function<BValue(const SourceInfo&)>& ir_func) {
  return DefWithStatus(
             node, [&ir_func](const SourceInfo& loc) { return ir_func(loc); })
      .value();
}

FunctionConverter::CValue FunctionConverter::DefConst(const AstNode* node,
                                                      xls::Value ir_value) {
  auto ir_func = [&](const SourceInfo& loc) {
    return function_builder_->Literal(ir_value, loc);
  };
  BValue result = Def(node, ir_func);
  CValue c_value{ir_value, result};
  SetNodeToIr(node, c_value);
  return c_value;
}

absl::StatusOr<BValue> FunctionConverter::Use(const AstNode* node) const {
  std::optional<IrValue> value = GetNodeToIr(node);
  if (!value.has_value()) {
    return absl::NotFoundError(
        absl::StrFormat("Could not resolve IR value for %s node: %s",
                        node->GetNodeTypeName(), node->ToString()));
  }
  const IrValue& ir_value = *value;
  VLOG(6) << absl::StreamFormat("Using node '%s' (%p) as IR value %s.",
                                node->ToString(), node,
                                IrValueToString(ir_value));
  if (std::holds_alternative<BValue>(ir_value)) {
    return std::get<BValue>(ir_value);
  }
  XLS_RET_CHECK(std::holds_alternative<CValue>(ir_value))
      << "Expected CValue, got " << ir_value.index() << " for "
      << node->ToString();
  return std::get<CValue>(ir_value).value;
}

absl::Status FunctionConverter::VisitAndPropagateIrValue(const AstNode* source,
                                                         const AstNode* dest) {
  XLS_RETURN_IF_ERROR(Visit(source));

  VLOG(10) << "Propagate IR value for " << AstNodeKindToString(source->kind())
           << " `" << source->ToString() << "` to "
           << AstNodeKindToString(source->kind()) << " `" << dest->ToString()
           << "`";
  std::optional<IrValue> value = GetNodeToIr(source);
  XLS_RET_CHECK(value.has_value());
  VLOG(10) << "Propagated value is: " << IrValueToString(*value);
  if (std::holds_alternative<BValue>(*value) ||
      std::holds_alternative<CValue>(*value)) {
    XLS_RETURN_IF_ERROR(Use(source).status());
  }
  SetNodeToIr(dest, *value);
  return absl::OkStatus();
}

void FunctionConverter::SetNodeToIr(const AstNode* node, IrValue value) {
  VLOG(6) << absl::StreamFormat("Setting node '%s' (%p) to IR value %s.",
                                node->ToString(), node, IrValueToString(value));
  node_to_ir_[node] = std::move(value);
}

void FunctionConverter::SetNodeToChannelOrArray(const AstNode* node,
                                                ChannelOrArray value) {
  return absl::visit(
      Visitor{
          // All possible variants of ChannelOrArray are also IrValue
          // variants.
          [&](auto c) { return SetNodeToIr(node, c); },
      },
      value);
}

std::optional<FunctionConverter::IrValue> FunctionConverter::GetNodeToIr(
    const AstNode* node) const {
  auto it = node_to_ir_.find(node);
  if (it == node_to_ir_.end()) {
    return std::nullopt;
  }
  return it->second;
}

absl::Status FunctionConverter::HandleUnop(const Unop* node) {
  XLS_ASSIGN_OR_RETURN(BValue operand, Use(node->operand()));
  switch (node->unop_kind()) {
    case UnopKind::kInvert: {
      Def(node, [&](const SourceInfo& loc) {
        return function_builder_->AddUnOp(xls::Op::kNot, operand, loc);
      });
      return absl::OkStatus();
    }
    case UnopKind::kNegate: {
      Def(node, [&](const SourceInfo& loc) {
        return function_builder_->AddUnOp(xls::Op::kNeg, operand, loc);
      });
      return absl::OkStatus();
    }
  }
  return absl::InternalError(
      absl::StrCat("Invalid UnopKind: ", static_cast<int64_t>(node->kind())));
}

absl::Status FunctionConverter::HandleConcat(const Binop* node, BValue lhs,
                                             BValue rhs) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> output_type, ResolveType(node));
  std::vector<BValue> pieces = {lhs, rhs};
  if (IsBitsLike(*output_type)) {
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->Concat(pieces, loc);
    });
    return absl::OkStatus();
  }

  // Fallthrough case should be an ArrayType.
  XLS_RET_CHECK_NE(dynamic_cast<ArrayType*>(output_type.get()), nullptr);
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->ArrayConcat(pieces, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleEq(const Binop* node, BValue lhs,
                                         BValue rhs) {
  return DefWithStatus(node,
                       [&](const SourceInfo& loc) {
                         return function_builder_->Eq(lhs, rhs, loc);
                       })
      .status();
}

absl::Status FunctionConverter::HandleNe(const Binop* node, BValue lhs,
                                         BValue rhs) {
  return DefWithStatus(node,
                       [&](const SourceInfo& loc) {
                         return function_builder_->Ne(lhs, rhs, loc);
                       })
      .status();
}

absl::Status FunctionConverter::HandleNumber(const Number* node) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type, ResolveType(node));
  XLS_RET_CHECK(!type->IsMeta());
  XLS_ASSIGN_OR_RETURN(TypeDim dim, type->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t bit_count, dim.value().GetBitValueViaSign());
  XLS_ASSIGN_OR_RETURN(Bits bits, node->GetBits(bit_count, file_table()));
  DefConst(node, Value(bits));
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleString(const String* node) {
  std::vector<Value> elements;
  for (const uint8_t letter : node->text()) {
    elements.push_back(Value(UBits(letter, /*bit_count=*/8)));
  }
  XLS_ASSIGN_OR_RETURN(Value array, Value::Array(elements));
  DefConst(node, array);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleTupleIndex(const TupleIndex* node) {
  XLS_RETURN_IF_ERROR(Visit(ToAstNode(node->lhs())));
  XLS_ASSIGN_OR_RETURN(BValue v, Use(node->lhs()));
  XLS_RET_CHECK(v.GetType()->IsTuple());

  XLS_RETURN_IF_ERROR(Visit(ToAstNode(node->index())));
  XLS_ASSIGN_OR_RETURN(Bits rhs, GetConstBits(ToAstNode(node->index())));
  XLS_ASSIGN_OR_RETURN(uint64_t index, rhs.ToUint64());

  Def(node, [this, v, index](const SourceInfo& loc) {
    return function_builder_->TupleIndex(v, index, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleXlsTuple(const XlsTuple* node) {
  VLOG(5) << "FunctionConverter::HandleXlsTuple: " << node->ToString();
  if (current_fn_tag_ == FunctionTag::kProcConfig) {
    std::vector<IrValue> ir_operands;
    std::vector<BValue> b_operands;
    for (Expr* operand : node->members()) {
      std::optional<IrValue> v = GetNodeToIr(operand);
      XLS_RET_CHECK(v.has_value());
      if (std::holds_alternative<BValue>(*v)) {
        b_operands.push_back(std::get<BValue>(*v));
      }
      ir_operands.push_back(*v);
    }
    last_tuple_ = ir_operands;
    Def(node, [this, &b_operands](const SourceInfo& loc) {
      return function_builder_->Tuple(b_operands, loc);
    });
    return absl::OkStatus();
  }
  std::vector<BValue> operands;
  for (Expr* o : node->members()) {
    XLS_ASSIGN_OR_RETURN(BValue v, Use(o));
    operands.push_back(v);
  }
  Def(node, [this, &operands](const SourceInfo& loc) {
    return function_builder_->Tuple(operands, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleZeroMacro(const ZeroMacro* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue iv, current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value value, iv.ConvertToIr());
  Def(node, [this, &value](const SourceInfo& loc) {
    return function_builder_->Literal(value, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleAllOnesMacro(const AllOnesMacro* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue iv, current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value value, iv.ConvertToIr());
  Def(node, [this, &value](const SourceInfo& loc) {
    return function_builder_->Literal(value, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleParam(const Param* node) {
  VLOG(5) << "FunctionConverter::HandleParam: " << node->ToString();
  XLS_ASSIGN_OR_RETURN(xls::Type * type,
                       ResolveTypeToIr(node->type_annotation()));
  BValue param = Def(node->name_def(), [&](const SourceInfo& loc) {
    return function_builder_->Param(node->identifier(), type, loc);
  });
  if (is_top_ && param.GetName() != node->identifier()) {
    return IrConversionErrorStatus(
        node->span(),
        absl::StrFormat(
            "Top function parameter name `%s` would be changed to `%s` in IR. "
            "Choose a different name.",
            node->identifier(), param.GetName()),
        file_table());
  }
  XLS_RET_CHECK(function_proto_);
  PackageInterfaceProto::NamedValue* param_proto =
      function_proto_.value()->add_parameters();
  param_proto->set_name(node->identifier());
  *param_proto->mutable_type() = type->ToProto();
  XLS_ASSIGN_OR_RETURN(std::optional<std::string> sv_value,
                       current_type_info_->FindSvType(node->type_annotation()));
  if (sv_value) {
    param_proto->set_sv_type(*sv_value);
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleExternNameRef(
    const NameRef* node, const UseTreeEntry* use_tree_entry) {
  XLS_ASSIGN_OR_RETURN(const ImportedInfo* imported_info,
                       current_type_info_->GetImportedOrError(use_tree_entry));
  std::optional<const ModuleMember*> member =
      imported_info->module->FindMemberWithName(node->identifier());
  XLS_RET_CHECK(member.has_value());
  return absl::visit(
      Visitor{[&](Function* f) { return DefAlias(f, /*to=*/node); },
              [&](ConstantDef* c) -> absl::Status {
                XLS_RET_CHECK(node_to_ir_.contains(c->value()))
                    << absl::StreamFormat(
                           "ConstantDef `%s` not found in node_to_ir_ map",
                           c->ToString());
                return DefAlias(c->value(), /*to=*/node);
              },
              [&](auto) {
                return absl::UnimplementedError(absl::StrFormat(
                    "Unsupported module member type %s for external name "
                    "reference: `%s` @ %s",
                    GetModuleMemberTypeName(*member.value()),
                    node->identifier(), node->span().ToString(file_table())));
              }},
      *member.value());
}

absl::Status FunctionConverter::HandleNameRef(const NameRef* node) {
  AstNode* from = ToAstNode(node->name_def());

  if (std::optional<const UseTreeEntry*> tree_entry = IsExternNameRef(*node);
      tree_entry.has_value()) {
    return HandleExternNameRef(node, *tree_entry);
  }

  if (!node_to_ir_.contains(from)) {
    XLS_RET_CHECK(proc_id_.has_value()) << from->ToString();
    XLS_RET_CHECK(proc_data_->id_to_members.contains(proc_id_.value()))
        << proc_id_->ToString();
    const MemberNameToValue& members = proc_data_->id_to_members.at(*proc_id_);
    const std::string_view k = node->identifier();
    const auto it = members.find(k);
    if (it != members.end()) {
      const ProcConfigValue& v = it->second;
      if (std::holds_alternative<Value>(v)) {
        VLOG(4) << "Reference to Proc member: " << k
                << " : Value : " << std::get<Value>(v).ToString();
        CValue cvalue;
        cvalue.ir_value = std::get<Value>(v);
        cvalue.value = function_builder_->Literal(cvalue.ir_value);
        SetNodeToIr(from, cvalue);
      } else if (std::holds_alternative<ChannelArray*>(v)) {
        VLOG(4) << "Reference to Proc member: " << k
                << " : Chan array : " << std::get<ChannelArray*>(v)->ToString();
        SetNodeToIr(from, std::get<ChannelArray*>(v));
      } else if (std::holds_alternative<Channel*>(v)) {
        VLOG(4) << "Reference to Proc member: " << k
                << " : Chan  : " << std::get<Channel*>(v)->ToString();
        SetNodeToIr(from, std::get<Channel*>(v));
      } else {
        // Channel interface
        VLOG(4) << "Reference to Proc member: " << k << " : ChanInterface : "
                << std::get<ChannelInterface*>(v)->ToString();
        SetNodeToIr(from, std::get<ChannelInterface*>(v));
      }
    } else if (std::optional<const ParametricBinding*> binding =
                   GetProcParametricBinding(node);
               binding.has_value()) {
      std::optional<InterpValue> parametric_value =
          GetParametricBinding((*binding)->identifier());
      XLS_RET_CHECK(parametric_value.has_value());
      if (!parametric_value->IsTypeReference()) {
        XLS_ASSIGN_OR_RETURN(Value param_value,
                             parametric_value->ConvertToIr());
        CValue cvalue;
        cvalue.ir_value = param_value;
        cvalue.value = function_builder_->Literal(
            cvalue.ir_value, ToSourceInfo(node->GetSpan()), node->identifier());
        SetNodeToIr(from, cvalue);
      }
    }
  }

  return DefAlias(from, /*to=*/node);
}

absl::Status FunctionConverter::HandleConstantDef(const ConstantDef* node) {
  // We've already evaluated constants to their values; we don't need to dive
  // into them for [useless] IR conversion.
  VLOG(5) << "Visiting ConstantDef expr: " << node->value()->ToString();
  XLS_ASSIGN_OR_RETURN(InterpValue iv,
                       current_type_info_->GetConstExpr(node->value()));
  XLS_ASSIGN_OR_RETURN(Value value, iv.ConvertToIr());
  Def(node->value(), [this, &value](const SourceInfo& loc) {
    return function_builder_->Literal(value, loc);
  });
  VLOG(5) << "Aliasing NameDef for constant: " << node->name_def()->ToString();
  return DefAlias(node->value(), /*to=*/node->name_def());
}

absl::Status FunctionConverter::HandleLetChannelDecl(const Let* node) {
  XLS_RET_CHECK(options_.lower_to_proc_scoped_channels)
      << "Should only call FunctionConverter::HandleLetChannelDecl when "
         "lowering to proc-scoped channels";
  XLS_RETURN_IF_ERROR(ValidateProcState("chan", node));

  XLS_RET_CHECK(std::holds_alternative<TuplePattern*>(node->pattern()))
      << "Must assign a channel declaration to a 2-tuple; was leaf";
  std::vector<PatternLeaf> leaves = FlattenPattern(node->pattern());
  XLS_RET_CHECK_EQ(leaves.size(), 2)
      << "Must assign a channel declaration to a 2-tuple";

  std::optional<IrValue> rhs_value = GetNodeToIr(node->rhs());
  XLS_RET_CHECK(rhs_value.has_value());
  ChannelDecl* decl = dynamic_cast<ChannelDecl*>(node->rhs());
  XLS_RET_CHECK_NE(decl, nullptr) << "RHS must be a channel decl";
  for (int i = 0; i < 2; i++) {
    if (std::holds_alternative<NameDef*>(leaves[i])) {
      NameDef* name_def = std::get<NameDef*>(leaves[i]);
      XLS_ASSIGN_OR_RETURN(ChannelOrArray target,
                           channel_scope_->AssociateWithExistingChannelOrArray(
                               *proc_id_, name_def, decl));
      SetNodeToChannelOrArray(name_def, target);
    }
  }
  // Let statements must have a corresponding BValue (see HandleStatement)
  // even though in the case of channel declarations, the BValue isn't used
  // in favor of looking up the channel in ChannelScope.
  SetNodeToIr(node, BValue());

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleLet(const Let* node) {
  VLOG(5) << "FunctionConverter::HandleLet: `" << node->ToString()
          << "`; rhs: `" << node->rhs()->ToString() << "`";
  XLS_RETURN_IF_ERROR(Visit(node->rhs()));

  // For channel declarations (i.e., `let (x, r) = chan<()>("name");`
  // we defer to HandleLetChannelDecl.
  if (dynamic_cast<ChannelDecl*>(node->rhs()) != nullptr) {
    return HandleLetChannelDecl(node);
  }

  // The let node itself gets a dummy BValue for a channel assignment, which
  // will not be used in practice, but this function always maps a meaningful
  // IrValue to each NameDef on the LHS.
  auto process_channel_rhs = [&](auto) -> absl::Status {
    if (current_fn_tag_ == FunctionTag::kNormal) {
      return IrConversionErrorStatus(
          node->span(), "Can only assign from channels when in a Proc",
          file_table());
    }
    if (std::holds_alternative<TuplePattern*>(node->pattern())) {
      return absl::UnimplementedError(
          "Destructuring let bindings are not yet supported in Proc "
          "config methods.");
    }

    SetNodeToIr(node, BValue());
    return absl::OkStatus();
  };

  // Previously we just would call Use(node->rhs()) but this will fail
  // if the rhs is a channel type. So we call GetNodeToIr and switch
  // as appropriate.
  std::optional<IrValue> rhs_value = GetNodeToIr(node->rhs());
  XLS_RET_CHECK(rhs_value.has_value())
      << "rhs " << node->rhs()->ToString() << " has no IR value";
  IrValue value = rhs_value.value();
  BValue rhs;
  XLS_RETURN_IF_ERROR(absl::visit(
      Visitor{[&](ChannelInterface* ci) { return process_channel_rhs(ci); },
              [&](ChannelArray* ca) { return process_channel_rhs(ca); },
              [&](Channel* c) { return process_channel_rhs(c); },
              [&](ProcDefInstance* i) {
                SetNodeToIr(node, value);
                return absl::OkStatus();
              },
              [&](auto) -> absl::Status {
                // BValue, CValue
                XLS_ASSIGN_OR_RETURN(rhs, Use(node->rhs()));
                XLS_RET_CHECK(rhs.valid());
                XLS_RETURN_IF_ERROR(DefAlias(node->rhs(), /*to=*/node));
                return absl::OkStatus();
              }},
      value));

  if (!std::holds_alternative<TuplePattern*>(node->pattern())) {
    // Alias so that the RHS expression is now known as the name definition it
    // is bound to.
    XLS_RETURN_IF_ERROR(
        DefAlias(node->rhs(), /*to=*/ToAstNode(node->pattern())));
  } else {
    if (current_fn_tag_ == FunctionTag::kProcConfig) {
      return absl::UnimplementedError(
          "Destructuring let bindings are not yet supported in Proc "
          "config methods.");
    }

    XLS_RETURN_IF_ERROR(
        DestructureTuplePattern(std::get<TuplePattern*>(node->pattern()), rhs));
  }

  return absl::OkStatus();
}

class FunctionConverter::TuplePatternDestructurer
    : public AstNodeRecursiveVisitor {
 public:
  TuplePatternDestructurer(FunctionConverter& converter,
                           const TuplePattern* root)
      : converter_(converter), root_(root) {}

  absl::Status HandleRestOfTuple(const RestOfTuple* node) override {
    XLS_RET_CHECK(!index_stack_.empty());
    const auto* parent = absl::down_cast<const TuplePattern*>(node->parent());
    XLS_ASSIGN_OR_RETURN(BValue tuple, converter_.Use(parent));
    xls::TupleType* tuple_type = tuple.GetType()->AsTupleOrDie();
    // Advance past the tuple elements matched by `..` (which may be zero).
    index_stack_.back() += tuple_type->size() -
                           (static_cast<int64_t>(parent->members().size()) - 1);
    return absl::OkStatus();
  }

  absl::Status DefaultHandler(const AstNode* node) override {
    // `root_` itself may have a `TuplePattern` parent (e.g. `(a, b)` in
    // `for ((a, b), acc) in ...`), and is already bound to the RHS tuple.
    if (node != root_ && node->parent() != nullptr &&
        node->parent()->kind() == AstNodeKind::kTuplePattern) {
      XLS_RET_CHECK(!index_stack_.empty());
      int64_t index = index_stack_.back()++;
      XLS_ASSIGN_OR_RETURN(BValue tuple, converter_.Use(node->parent()));
      xls::TupleType* tuple_type = tuple.GetType()->AsTupleOrDie();
      XLS_RET_CHECK_LT(index, tuple_type->size())
          << "index: " << index << " type: " << tuple_type->ToString();
      BValue bound_value =
          converter_.Def(node, [this, index, tuple](const SourceInfo& loc) {
            return converter_.function_builder_->TupleIndex(tuple, index, loc);
          });
      if (node->kind() == AstNodeKind::kNameDef) {
        bound_value.SetName(
            absl::down_cast<const NameDef*>(node)->identifier());
      }
    }
    if (node->kind() == AstNodeKind::kTuplePattern) {
      index_stack_.push_back(0);
      XLS_RETURN_IF_ERROR(AstNodeRecursiveVisitor::DefaultHandler(node));
      index_stack_.pop_back();
      return absl::OkStatus();
    }
    return AstNodeRecursiveVisitor::DefaultHandler(node);
  }

 private:
  FunctionConverter& converter_;
  const TuplePattern* const root_;
  std::vector<int64_t> index_stack_;
};

absl::Status FunctionConverter::DestructureTuplePattern(
    const TuplePattern* pattern, BValue rhs) {
  SetNodeToIr(pattern, rhs);
  TuplePatternDestructurer destructurer(*this, pattern);
  return pattern->Accept(&destructurer);
}

absl::Status FunctionConverter::HandleCast(const Cast* node) {
  XLS_RETURN_IF_ERROR(Visit(node->expr()));
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> output_type, ResolveType(node));
  if (auto* to_array_type = dynamic_cast<ArrayType*>(output_type.get());
      to_array_type != nullptr && !IsArrayOfBitsConstructor(*to_array_type)) {
    return CastToArray(node, *to_array_type);
  }
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> input_type,
                       ResolveType(node->expr()));

  // We break out the case where the input type is an array.
  if (dynamic_cast<ArrayType*>(input_type.get()) != nullptr &&
      !IsArrayOfBitsConstructor(*input_type)) {
    return CastFromArray(node, *output_type);
  }

  XLS_ASSIGN_OR_RETURN(TypeDim new_bit_count_ctd,
                       output_type->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t new_bit_count,
                       new_bit_count_ctd.value().GetBitValueViaSign());

  XLS_ASSIGN_OR_RETURN(TypeDim input_bit_count_ctd,
                       input_type->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t old_bit_count,
                       input_bit_count_ctd.value().GetBitValueViaSign());

  if (new_bit_count < old_bit_count) {
    // Truncating conversion -- since the bit count is going down, we just bit
    // slice.
    auto bvalue_status = DefWithStatus(
        node,
        [this, node,
         new_bit_count](const SourceInfo& loc) -> absl::StatusOr<BValue> {
          XLS_ASSIGN_OR_RETURN(BValue input, Use(node->expr()));
          return function_builder_->BitSlice(input, /*start=*/0,
                                             /*width=*/new_bit_count);
        });
    XLS_RETURN_IF_ERROR(bvalue_status.status());
  } else {
    // Widening conversion -- since the bit count is going up, we need to sign
    // or zero extend -- this is done based on the signedness of the input type.
    XLS_ASSIGN_OR_RETURN(bool signed_input, IsSigned(*input_type));
    auto bvalue_status =
        DefWithStatus(node,
                      [this, node, new_bit_count, signed_input](
                          const SourceInfo& loc) -> absl::StatusOr<BValue> {
                        XLS_ASSIGN_OR_RETURN(BValue input, Use(node->expr()));
                        return ExtendBits(input, new_bit_count, signed_input);
                      });
    XLS_RETURN_IF_ERROR(bvalue_status.status());
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinCheckedCast(
    const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);

  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> output_type, ResolveType(node));
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> input_type,
                       ResolveType(node->args()[0]));

  XLS_ASSIGN_OR_RETURN(bool signed_input, IsSigned(*input_type));

  XLS_ASSIGN_OR_RETURN(TypeDim new_bit_count_ctd,
                       output_type->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t new_bit_count,
                       new_bit_count_ctd.value().GetBitValueViaSign());

  XLS_ASSIGN_OR_RETURN(TypeDim input_bit_count_ctd,
                       input_type->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t old_bit_count,
                       input_bit_count_ctd.value().GetBitValueViaSign());

  std::optional<BitsLikeProperties> output_bits_like =
      GetBitsLike(*output_type);
  std::optional<BitsLikeProperties> input_bits_like = GetBitsLike(*input_type);

  if (!output_bits_like.has_value() || !input_bits_like.has_value()) {
    return IrConversionErrorStatus(
        node->span(),
        absl::StrFormat("CheckedCast is only supported for bits-like types in "
                        "IR conversion; "
                        "attempted checked cast from: %s to: %s",
                        input_type->ToString(), output_type->ToString()),
        file_table());
  }

  // TODO(tedhong): 2023-05-22 Add verilog assertion that cast has not
  // lost any data.
  if (new_bit_count < old_bit_count) {
    Def(node, [this, arg, new_bit_count](const SourceInfo& loc) {
      return function_builder_->BitSlice(arg, /*start=*/0,
                                         /*width=*/new_bit_count);
    });
  } else {
    Def(node, [arg, signed_input, new_bit_count](const SourceInfo& loc) {
      return ExtendBits(arg, new_bit_count, signed_input);
    });
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinBitCount(const Invocation* node) {
  // Like array_size, bit_count is always constexpr.
  XLS_ASSIGN_OR_RETURN(InterpValue iv, current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value v, iv.ConvertToIr());
  DefConst(node, v);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinElementCount(
    const Invocation* node) {
  // Like bit_count, element_count is always constexpr.
  XLS_ASSIGN_OR_RETURN(InterpValue iv, current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value v, iv.ConvertToIr());
  DefConst(node, v);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinConfiguredValueOr(
    const Invocation* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue iv, current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value v, iv.ConvertToIr());
  DefConst(node, v);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinChannelConfigNew(
    const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_RETURN_IF_ERROR(Visit(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue depth, Use(node->args()[0]));
  Def(node, [&](const SourceInfo& loc) {
    // LINT.IfChange(channel_config_fields)
    // Field order must match `struct ChannelConfig` in `builtin_stubs.x`.
    BValue bypass = function_builder_->Literal(UBits(1, 1), loc);
    BValue zero = function_builder_->Literal(UBits(0, 32), loc);
    BValue register_push_outputs = function_builder_->Ne(depth, zero, loc);
    BValue register_pop_outputs = function_builder_->Literal(UBits(0, 1), loc);
    BValue strictness = function_builder_->Literal(
        UBits(static_cast<uint64_t>(kDefaultChannelStrictness), 3), loc);
    BValue flow_control = function_builder_->Literal(
        UBits(static_cast<uint64_t>(kDefaultChannelFlowControl), 2), loc);
    return function_builder_->Tuple(
        {depth, bypass, register_push_outputs, register_pop_outputs, strictness,
         flow_control},
        loc);
    // LINT.ThenChange(
    //   ../frontend/builtin_stubs.x:channel_config_fields,
    //   ../bytecode/bytecode_emitter.cc:channel_config_fields,
    // )
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinWideningCast(
    const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);

  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> output_type, ResolveType(node));
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> input_type,
                       ResolveType(node->args()[0]));

  XLS_RET_CHECK(IsBitsLike(*input_type));
  XLS_RET_CHECK(IsBitsLike(*output_type));

  XLS_ASSIGN_OR_RETURN(bool signed_input, IsSigned(*input_type));

  XLS_ASSIGN_OR_RETURN(TypeDim new_bit_count_ctd,
                       output_type->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t new_bit_count,
                       new_bit_count_ctd.value().GetBitValueViaSign());

  // Perform actual cast. Validity is checked during type_check.
  Def(node, [arg, signed_input, new_bit_count](const SourceInfo& loc) {
    return ExtendBits(arg, new_bit_count, signed_input);
  });

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleConstMatch(const Match* node) {
  XLS_ASSIGN_OR_RETURN(uint32_t arm_id,
                       current_type_info_->GetArmSelectionResult(node));
  const MatchArm* arm = node->arms()[arm_id];
  XLS_RETURN_IF_ERROR(VisitAndPropagateIrValue(arm->expr(), node));
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleMatch(const Match* node) {
  if (node->arms().empty()) {
    return IrConversionErrorStatus(
        node->span(),
        "Only matches with complete patterns (i.e. a trailing `_ => ...`) "
        "are currently supported for IR conversion.",
        file_table());
  }

  if (node->IsConst()) {
    return HandleConstMatch(node);
  }

  XLS_RETURN_IF_ERROR(Visit(node->matched()));
  XLS_ASSIGN_OR_RETURN(BValue matched, Use(node->matched()));
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> matched_type,
                       ResolveType(node->matched()));

  std::vector<BValue> arm_selectors;
  std::vector<BValue> arm_values;
  for (int64_t i = 0; i < node->arms().size() - 1; ++i) {
    MatchArm* arm = node->arms()[i];

    // Visit all the MatchArm's patterns.
    std::vector<BValue> this_arm_selectors;
    for (const PatternTree& pattern : arm->patterns()) {
      XLS_ASSIGN_OR_RETURN(BValue selector,
                           HandleMatcher(pattern, matched, *matched_type));
      XLS_RET_CHECK(selector.valid());
      this_arm_selectors.push_back(selector);
    }

    // "Or" together the patterns in this arm, if necessary, to determine if the
    // arm is selected.
    if (this_arm_selectors.size() > 1) {
      arm_selectors.push_back(function_builder_->AddNaryOp(
          Op::kOr, this_arm_selectors, ToSourceInfo(arm->span())));
    } else {
      arm_selectors.push_back(this_arm_selectors[0]);
    }

    {
      ScopedControlPredicate scp(
          this, [&](const PredicateFun& orig_control_predicate) {
            // This arm is "activated" when:
            // * none of the previous arms have been selected
            // * this arm is selected
            // * the previously-established control predicate is true
            auto prior_selectors = absl::MakeSpan(arm_selectors)
                                       .subspan(0, arm_selectors.size() - 1);
            BValue not_any_prev_selected;
            if (prior_selectors.empty()) {
              not_any_prev_selected = function_builder_->Literal(UBits(1, 1));
            } else if (prior_selectors.size() == 1) {
              not_any_prev_selected =
                  function_builder_->Not(prior_selectors.front());
            } else {
              not_any_prev_selected = function_builder_->Nor(prior_selectors);
            }
            BValue this_arm_selected = arm_selectors.back();
            return function_builder_->And({orig_control_predicate(),
                                           not_any_prev_selected,
                                           this_arm_selected});
          });
      if (options_.ShouldEmitAutoCover(AutoCoverKind::kBranch)) {
        if (implicit_token_data_.has_value()) {
          function_builder_->Cover(
              implicit_token_data_->create_control_predicate(),
              MatchArmLabel(function_builder_->function(), node,
                            /*arm_index=*/i),
              ToSourceInfo(node->GetSpan()));
        } else {
          WarnSkippedAutoCovers(node);
        }
      }
      XLS_RETURN_IF_ERROR(Visit(arm->expr()));
    }

    XLS_ASSIGN_OR_RETURN(BValue arm_rhs_value, Use(arm->expr()));
    arm_values.push_back(arm_rhs_value);
  }

  // For compute of the default (last) arm the control predicate is "none of the
  // other arms matched".
  ScopedControlPredicate scp(
      this, [&](const PredicateFun& orig_control_predicate) {
        // The default arm is "activated" when:
        // * none of the previous arms have been selected
        // * the previously-established control predicate is true
        auto prior_selectors = absl::MakeSpan(arm_selectors);
        BValue not_any_prev_selected;
        if (prior_selectors.empty()) {
          not_any_prev_selected = function_builder_->Literal(UBits(1, 1));
        } else if (prior_selectors.size() == 1) {
          not_any_prev_selected =
              function_builder_->Not(prior_selectors.front());
        } else {
          not_any_prev_selected = function_builder_->Nor(prior_selectors);
        }
        return function_builder_->And(
            {orig_control_predicate(), not_any_prev_selected});
      });

  // We are guaranteed from exhaustiveness checking that the last arm handles
  // all of the rest of the values aside from the ones covered by the earlier
  // match arms, and so can be emitted as the "default" in the selection IR.
  MatchArm* default_arm = node->arms().back();
  XLS_RETURN_IF_ERROR(
      HandleMatcher(default_arm->patterns()[0], matched, *matched_type)
          .status());
  if (options_.ShouldEmitAutoCover(AutoCoverKind::kBranch)) {
    if (implicit_token_data_.has_value()) {
      function_builder_->Cover(
          implicit_token_data_->create_control_predicate(),
          MatchArmLabel(function_builder_->function(), node,
                        /*arm_index=*/node->arms().size() - 1),
          ToSourceInfo(node->GetSpan()));
    } else {
      WarnSkippedAutoCovers(node);
    }
  }
  XLS_RETURN_IF_ERROR(Visit(default_arm->expr()));

  // So now we have the following representation of the match arms:
  //   match x {
  //     42  => a
  //     64  => b
  //     128 => d
  //     _   => d
  //   }
  //
  //   selectors:     [x==42, x==64, x==128]
  //   values:        [a,         b,      c]
  //   default_value: d
  XLS_ASSIGN_OR_RETURN(BValue default_value, Use(default_arm->expr()));

  if (arm_selectors.empty()) {
    // If there are no case arms, there is only a default value, avoid emitting
    // lots of junk operations like zero-bit concatenations via MatchTrue
    // builder by just setting the node value to be the default value.
    XLS_RET_CHECK(arm_values.empty());
    SetNodeToIr(node, default_value);
  } else {
    BValue result =
        function_builder_->MatchTrue(arm_selectors, arm_values, default_value);
    XLS_RETURN_IF_ERROR(function_builder_->GetError());
    SetNodeToIr(node, result);
  }
  return absl::OkStatus();
}

absl::StatusOr<FunctionConverter::RangeData> FunctionConverter::GetRangeData(
    const Expr* iterable) {
  auto error = [&] {
    return IrConversionErrorStatus(
        iterable->span(),
        absl::StrFormat("iterable `%s` "
                        "must be bits-typed, constexpr, and its start must be "
                        "less than or equal to its limit.",
                        iterable->ToString()),
        file_table());
  };

  // Easy case first: using the `..` range operator.
  InterpValue start_value(InterpValue::MakeToken());
  InterpValue limit_value(InterpValue::MakeToken());
  ParametricEnv bindings(parametric_env_map_);

  const auto* range_op = dynamic_cast<const Range*>(iterable);
  bool inclusive_end = false;
  if (range_op != nullptr) {
    XLS_ASSIGN_OR_RETURN(
        start_value, ConstexprEvaluator::EvaluateToValue(
                         import_data_, current_type_info_, kNoWarningCollector,
                         bindings, range_op->start()));
    XLS_ASSIGN_OR_RETURN(
        limit_value, ConstexprEvaluator::EvaluateToValue(
                         import_data_, current_type_info_, kNoWarningCollector,
                         bindings, range_op->end()));
    inclusive_end = range_op->inclusive_end();
  } else {
    const auto* iterable_call = dynamic_cast<const Invocation*>(iterable);
    if (iterable_call == nullptr) {
      return error();
    }
    auto* callee_name_ref = dynamic_cast<NameRef*>(iterable_call->callee());
    if (callee_name_ref == nullptr) {
      return error();
    }
    if (!std::holds_alternative<BuiltinNameDef*>(callee_name_ref->name_def())) {
      return error();
    }
    auto* builtin_name_def =
        std::get<BuiltinNameDef*>(callee_name_ref->name_def());
    if (builtin_name_def->identifier() != "range") {
      return error();
    }

    XLS_RET_CHECK_EQ(iterable_call->args().size(), 2);
    Expr* start = iterable_call->args()[0];
    Expr* limit = iterable_call->args()[1];

    XLS_ASSIGN_OR_RETURN(
        start_value, ConstexprEvaluator::EvaluateToValue(
                         import_data_, current_type_info_, kNoWarningCollector,
                         bindings, start));
    XLS_ASSIGN_OR_RETURN(
        limit_value, ConstexprEvaluator::EvaluateToValue(
                         import_data_, current_type_info_, kNoWarningCollector,
                         bindings, limit));
  }

  if (!start_value.IsBits() || !limit_value.IsBits()) {
    return error();
  }

  XLS_ASSIGN_OR_RETURN(Bits start_bits, start_value.GetBits());
  XLS_ASSIGN_OR_RETURN(InterpValue start_gt_limit, start_value.Gt(limit_value));
  if (start_gt_limit.IsTrue()) {
    return RangeData{std::move(start_bits), 0};
  }

  XLS_ASSIGN_OR_RETURN(InterpValue trip_count, limit_value.Sub(start_value));
  if (inclusive_end) {
    XLS_ASSIGN_OR_RETURN(Bits bits, trip_count.GetBits());
    trip_count = InterpValue::MakeUnsigned(std::move(bits));
    XLS_ASSIGN_OR_RETURN(trip_count,
                         trip_count.IncrementZeroExtendIfOverflow());
  }
  // The distance between ordered endpoints is unsigned, even for a signed
  // range that crosses zero.
  XLS_ASSIGN_OR_RETURN(Bits trip_count_bits, trip_count.GetBits());
  XLS_ASSIGN_OR_RETURN(int64_t trip_count_int,
                       trip_count_bits.UnsignedToInt64());
  return RangeData{std::move(start_bits), trip_count_int};
}

absl::StatusOr<BValue> FunctionConverter::HandleRangedForInductionVariable(
    bool has_offset, FunctionConverter& body_converter,
    const PatternTree& ivar_node) {
  return absl::visit(
      Visitor{
          [&](NameDef* name_def) -> absl::StatusOr<BValue> {
            XLS_RET_CHECK_NE(name_def, nullptr);
            XLS_ASSIGN_OR_RETURN(xls::Type * ivar_type,
                                 ResolveTypeToIr(name_def));
            // For a nonzero start the DSLX name belongs to the adjusted index.
            // Name the raw counter once all source names are known.
            return body_converter.AddParam(
                has_offset ? "" : name_def->identifier(), ivar_type);
          },
          [&](WildcardPattern* ivar) -> absl::StatusOr<BValue> {
            XLS_ASSIGN_OR_RETURN(xls::Type * ivar_type, ResolveTypeToIr(ivar));
            return body_converter.AddParam("__", ivar_type);
          },
          [&](Range*) -> absl::StatusOr<BValue> {
            return absl::InternalError("Induction variable cannot be a range");
          },
          [&](Number*) -> absl::StatusOr<BValue> {
            return absl::InternalError("Induction variable cannot be a number");
          },
          [&](ColonRef*) -> absl::StatusOr<BValue> {
            return absl::InternalError(
                "Induction variable cannot be a colon-reference");
          },
          [&](SumVariantPayloadPattern*) -> absl::StatusOr<BValue> {
            return absl::InternalError(
                "Induction variable cannot be a constructor pattern");
          },
          [&](NameRef*) -> absl::StatusOr<BValue> {
            return absl::InternalError(
                "Induction variable cannot be a name-reference");
          },
          [&](RestOfTuple*) -> absl::StatusOr<BValue> {
            return absl::InternalError(
                "Induction variable cannot be a \"rest of tuple\"");
          },
          [&](StructPattern*) -> absl::StatusOr<BValue> {
            return absl::InternalError(
                "Induction variable cannot be a struct pattern");
          },
          [&](TuplePattern*) -> absl::StatusOr<BValue> {
            return absl::InternalError(
                "Induction variable cannot be a tuple pattern");
          },
      },
      ivar_node);
}

absl::Status FunctionConverter::HandleForLoopCarry(
    const For* node, FunctionConverter& body_converter,
    const std::optional<RangeData>& range_data, BValue loop_index,
    const PatternTree& ivar, AstNode* carry_node) {
  // The IR counted_for index starts at zero. Add the DSLX range start at the
  // induction variable's width to get the value used by the loop body.
  if (range_data.has_value()) {
    BValue offset_literal =
        body_converter.function_builder_->Literal(range_data->start_value);
    BValue offset_sum =
        body_converter.function_builder_->Add(loop_index, offset_literal);

    body_converter.SetNodeToIr(ToAstNode(ivar), offset_sum);
  } else {
    body_converter.SetNodeToIr(ToAstNode(ivar), loop_index);
  }

  // Add the loop carry value.
  if (auto* carry_name_def = dynamic_cast<NameDef*>(carry_node)) {
    // When the loop carry value is just a name; e.g. the `x` in `for (i, x)` we
    // can simply bind it.
    XLS_ASSIGN_OR_RETURN(xls::Type * type, ResolveTypeToIr(carry_name_def));
    if (implicit_token_data_.has_value()) {
      // Note: this is somewhat conservative, even if the for-body does not
      // require an implicit token, for bodies are not marked independently from
      // their enclosing functions.
      BValue unwrapped = body_converter.AddTokenWrappedParam(type);
      body_converter.SetNodeToIr(carry_name_def, unwrapped);
    } else {
      BValue param =
          body_converter.AddParam(carry_name_def->identifier(), type);
      body_converter.SetNodeToIr(carry_name_def, param);
    }
  } else {
    // Preserve the full loop-carry pattern on entry. Tuple members may bind
    // names or be non-binding patterns; the latter produce no binding, but the
    // carry keeps the same pattern shape.
    AstNode* accum = carry_node;
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> carry_type, ResolveType(accum));
    XLS_ASSIGN_OR_RETURN(
        xls::Type * carry_ir_type,
        TypeToIr(package(), *carry_type, ParametricEnv(parametric_env_map_)));
    BValue carry;
    if (implicit_token_data_.has_value()) {
      carry = body_converter.AddTokenWrappedParam(carry_ir_type);
    } else {
      carry = body_converter.AddParam("__loop_carry", carry_ir_type);
    }
    body_converter.SetNodeToIr(accum, carry);
    // Destructure the tuple-pattern members in the anonymous function body.
    if (auto* tuple_pattern = dynamic_cast<TuplePattern*>(accum)) {
      PatternTree matcher = tuple_pattern;
      XLS_RETURN_IF_ERROR(body_converter
                              .HandleMatcher(/*matcher=*/matcher,
                                             /*matched_value=*/carry,
                                             /*matched_type=*/*carry_type)
                              .status());
    } else {
      XLS_RET_CHECK_NE(dynamic_cast<WildcardPattern*>(accum), nullptr)
          << "Expect post-typechecking loop binding to be TuplePattern or "
             "WildcardPattern";
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<const NameDef*>>
FunctionConverter::HandleForLexicalScope(const For* node,
                                         FunctionConverter& body_converter) {
  // Get all of the lexical free variables that are not builtin names.
  FreeVariables freevars =
      GetFreeVariablesByPos(node->body(), &node->span().start());
  freevars = freevars.DropBuiltinDefs();

  std::vector<const NameDef*> relevant_name_defs;
  for (const auto& any_name_def : freevars.GetNameDefs()) {
    const auto* freevar_name_def = std::get<const NameDef*>(any_name_def);
    std::optional<const Type*> type =
        current_type_info_->GetItem(freevar_name_def);
    if (!type.has_value()) {
      continue;
    }
    // Functions will be available to call at package scope.
    if (dynamic_cast<const FunctionType*>(type.value()) != nullptr) {
      continue;
    }
    AstNode* definer = freevar_name_def->definer();
    if (dynamic_cast<EnumDef*>(definer) != nullptr ||
        dynamic_cast<TypeAlias*>(definer) != nullptr) {
      continue;
    }
    VLOG(5) << "Converting freevar name: " << freevar_name_def->ToString();

    std::optional<IrValue> ir_value = GetNodeToIr(freevar_name_def);
    if (!ir_value.has_value() &&
        dynamic_cast<const ProcMember*>(freevar_name_def->definer())) {
      return absl::UnimplementedError(absl::StrFormat(
          "Accessing proc member in non-unrolled loop is unsupported: %s `%s`",
          freevar_name_def->GetSpan()->ToString(file_table()),
          freevar_name_def->ToString()));
    }
    XLS_RET_CHECK(ir_value.has_value())
        << "AST node had no associated IR value: " << node->ToString() << " @ "
        << SpanToString(node->GetSpan(), file_table());

    // If free variable is a constant, create constant node inside body.
    // This preserves const-ness of loop body uses (e.g. loop bounds for
    // a nested loop).
    if (std::holds_alternative<CValue>(*ir_value)) {
      Value constant_value = std::get<CValue>(*ir_value).ir_value;
      body_converter.DefConst(freevar_name_def, constant_value);
    } else {
      // Otherwise, pass in the variable to the loop body function as
      // a parameter.
      relevant_name_defs.push_back(freevar_name_def);
      XLS_ASSIGN_OR_RETURN(
          xls::Type * name_def_type,
          TypeToIr(package(), **type, ParametricEnv(parametric_env_map_)));
      body_converter.SetNodeToIr(
          freevar_name_def, body_converter.AddParam(
                                freevar_name_def->identifier(), name_def_type));
    }
  }

  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(body_converter.implicit_token_data_.has_value());
  }
  return relevant_name_defs;
}

absl::StatusOr<BValue> FunctionConverter::HandleForBody(const For* node) {
  XLS_RETURN_IF_ERROR(Visit(node->body()));
  XLS_ASSIGN_OR_RETURN(BValue result, Use(node->body()));
  if (!implicit_token_data_.has_value()) {
    return result;
  }

  // We also need to thread the token out of the body function: convert our
  // signature:
  //
  //   f(ivar: I, accum: T, invariant...) -> T
  //
  // To:
  //   f(ivar: I, (token, activated, accum): (token, bool, T), invariant...)
  //       -> (token, bool, T)
  //
  // Note we could make the "activated" boolean an invariant argument, but this
  // is simpler because it keeps all the params in the same spot regardless of
  // whether it's a function body or any other kind of function.
  BValue implicit_token = implicit_token_data_->entry_token;
  if (!implicit_token_data_->control_tokens.empty()) {
    std::vector<BValue> after_all_tokens = implicit_token_data_->control_tokens;
    after_all_tokens.push_back(implicit_token);
    implicit_token = function_builder_->AfterAll(after_all_tokens);
  }
  return function_builder_->Tuple(
      {implicit_token, implicit_token_data_->activated, result});
}

// Returns whether `node` is a range expression, which is either a `Range` node
// or an `Invocation` node with a callee of the builtin `range`.
static bool IsRangeExpr(AstNode* node) {
  if (dynamic_cast<Range*>(node)) {
    return true;
  }
  if (auto* invocation = dynamic_cast<Invocation*>(node)) {
    // If the callee is builtin name ref to `range` then we also consider it a
    // range expression.
    if (auto* callee_name_ref = dynamic_cast<NameRef*>(invocation->callee())) {
      return std::holds_alternative<BuiltinNameDef*>(
                 callee_name_ref->name_def()) &&
             std::get<BuiltinNameDef*>(callee_name_ref->name_def())
                     ->identifier() == "range";
    }
  }
  return false;
}

absl::Status FunctionConverter::HandleFor(const For* node) {
  XLS_RETURN_IF_ERROR(Visit(node->init()));

  std::optional<BValue> indexable;
  std::optional<RangeData> range_data;
  int64_t trip_count;
  if (IsRangeExpr(node->iterable())) {
    XLS_ASSIGN_OR_RETURN(range_data, GetRangeData(node->iterable()));
    trip_count = range_data->trip_count;
  } else {
    XLS_RETURN_IF_ERROR(Visit(node->iterable()));
    XLS_ASSIGN_OR_RETURN(indexable, Use(node->iterable()));
    int64_t array_size = indexable->GetType()->AsArrayOrDie()->size();
    XLS_RET_CHECK_GE(array_size, 0);
    trip_count = array_size;
  }

  // Grab the two tuple of `(ivar, accum)`.
  std::vector<PatternTree> flat = FlattenPattern1(node->pattern());
  if (flat.size() != 2) {
    return absl::UnimplementedError(
        "Expect for loop to have counter (induction variable) and carry data "
        "for IR conversion.");
  }

  // Add the induction value (the "ranged" counter).
  const PatternTree& ivar_node = flat[0];
  AstNode* carry_node = ToAstNode(flat[1]);

  VLOG(5) << "Converting for-loop @ " << node->span().ToString(file_table());
  FunctionConverter body_converter(package_data_, module_, import_data_,
                                   options_, proc_data_, channel_scope_,
                                   /*is_top=*/false);
  body_converter.set_parametric_env_map(parametric_env_map_);

  // The body conversion uses the same types that we use in the caller.
  body_converter.current_type_info_ = current_type_info_;

  // Note: there should be no name collisions (i.e. this name is unique)
  // because:
  //
  // a) Double underscore symbols are reserved for the compiler.
  //    TODO(leary): document this in the DSL reference.
  // b) The function name being built must be unique in the module.
  // c) The loop number bumps for each loop in that function.
  std::string body_fn_name =
      absl::StrFormat("__%s_counted_for_%d_body", function_builder_->name(),
                      GetAndBumpCountedForCount());
  auto ir_body_builder =
      std::make_unique<FunctionBuilder>(body_fn_name, package());
  auto* ir_body_builder_ptr = ir_body_builder.get();
  body_converter.SetFunctionBuilder(std::move(ir_body_builder));

  std::vector<BValue> invariant_args;

  // Get the induction variable value -- this is handled differently for range
  // expression vs iterating elements of an array because we need to add the
  // iterable as an extra invariant arg in the latter case.
  BValue ivar_value;
  if (range_data.has_value()) {
    XLS_ASSIGN_OR_RETURN(ivar_value, HandleRangedForInductionVariable(
                                         !range_data->start_value.IsZero(),
                                         body_converter, ivar_node));
    XLS_RETURN_IF_ERROR(HandleForLoopCarry(node, body_converter, range_data,
                                           ivar_value, ivar_node, carry_node));
  } else {
    BValue index =
        body_converter.AddParam("__index", package()->GetBitsType(32));
    XLS_RETURN_IF_ERROR(HandleForLoopCarry(node, body_converter, range_data,
                                           ivar_value, ivar_node, carry_node));
    BValue iterable =
        body_converter.AddParam("__indexable", indexable->GetType());
    ivar_value =
        body_converter.function_builder_->ArrayIndex(iterable, {index});
    if (const auto* tuple_pattern = std::get_if<TuplePattern*>(&ivar_node)) {
      XLS_RETURN_IF_ERROR(
          body_converter.DestructureTuplePattern(*tuple_pattern, ivar_value));
    } else {
      body_converter.SetNodeToIr(ToAstNode(ivar_node), ivar_value);
    }
    invariant_args.push_back(indexable.value());
  }

  // Get any arguments we need lexically as invariant arguments -- this also
  // prepares them to be available for discovery when we convert in
  // `HandleForBody`.
  XLS_ASSIGN_OR_RETURN(std::vector<const NameDef*> relevant_name_defs,
                       HandleForLexicalScope(node, body_converter));

  // Convert the for-loop body block into its IR (function) form.
  XLS_ASSIGN_OR_RETURN(BValue body_result, body_converter.HandleForBody(node));

  if (range_data.has_value() && !range_data->start_value.IsZero() &&
      std::holds_alternative<NameDef*>(ivar_node)) {
    NameDef* binder = std::get<NameDef*>(ivar_node);
    XLS_ASSIGN_OR_RETURN(BValue adjusted_index, body_converter.Use(binder));
    adjusted_index.SetName(binder->identifier());
    // SetName uniquifies the synthetic name against the source bindings.
    ivar_value.SetName("xls_iteration");
    body_converter.function_proto_.value()->mutable_parameters(0)->set_name(
        ivar_value.GetName());
  }

  XLS_ASSIGN_OR_RETURN(xls::Function * ir_body_function,
                       ir_body_builder_ptr->BuildWithReturnValue(body_result));

  XLS_ASSIGN_OR_RETURN(BValue init, Use(node->init()));
  if (implicit_token_data_.has_value()) {
    BValue activated = trip_count == 0
                           ? function_builder_->Literal(UBits(0, 1))
                           : implicit_token_data_->create_control_predicate();
    init = function_builder_->Tuple(
        {implicit_token_data_->entry_token, activated, init});
  }

  for (const NameDef* nd : relevant_name_defs) {
    XLS_ASSIGN_OR_RETURN(BValue value, Use(nd));
    invariant_args.push_back(value);
  }

  Def(node, [&](const SourceInfo& loc) {
    BValue result = function_builder_->CountedFor(
        init, trip_count, /*stride=*/1, ir_body_function, invariant_args, loc);
    // If a token was threaded through, we grab it and note it's an assertion
    // token.
    if (implicit_token_data_.has_value()) {
      BValue token = function_builder_->TupleIndex(result, 0);
      implicit_token_data_->control_tokens.push_back(token);
      return function_builder_->TupleIndex(result, 2);
    }
    return result;
  });
  return absl::OkStatus();
}

absl::StatusOr<BValue> FunctionConverter::HandleMatcher(
    const PatternTree& matcher, const BValue& matched_value,
    const Type& matched_type) {
  AstNode* matcher_node = ToAstNode(matcher);
  if (!std::holds_alternative<TuplePattern*>(matcher)) {
    VLOG(5) << absl::StreamFormat("Matcher is leaf: %s (%s)",
                                  matcher_node->ToString(),
                                  matcher_node->GetNodeTypeName());
    auto equality = [&]() -> absl::StatusOr<BValue> {
      XLS_RETURN_IF_ERROR(Visit(matcher_node));
      XLS_ASSIGN_OR_RETURN(BValue to_match, Use(matcher_node));
      return Def(matcher_node, [&](const SourceInfo& loc) {
        return function_builder_->Eq(to_match, matched_value);
      });
    };
    return absl::visit(
        Visitor{
            [&](WildcardPattern*) -> absl::StatusOr<BValue> {
              return Def(matcher_node, [&](const SourceInfo& loc) {
                return function_builder_->Literal(UBits(1, 1), loc);
              });
            },
            [&](SumVariantPayloadPattern*) -> absl::StatusOr<BValue> {
              return absl::UnimplementedError(
                  "Semantic sum patterns are not supported by IR conversion.");
            },
            [&](RestOfTuple* n) -> absl::StatusOr<BValue> {
              return Def(matcher_node, [&](const SourceInfo& loc) {
                return function_builder_->Literal(UBits(1, 1), loc);
              });
            },
            [&](Number* n) -> absl::StatusOr<BValue> { return equality(); },
            [&](ColonRef* n) -> absl::StatusOr<BValue> { return equality(); },
            [&](Range* n) -> absl::StatusOr<BValue> {
              XLS_RETURN_IF_ERROR(Visit(ToAstNode(n->start())));
              XLS_RETURN_IF_ERROR(Visit(ToAstNode(n->end())));

              // Look at the matched-on-value's type to determine if we should
              // use signed or unsigned comparisons.
              std::optional<BitsLikeProperties> bits_like =
                  GetBitsLike(matched_type);
              XLS_RET_CHECK(bits_like.has_value())
                  << "Range type should be bits-like; got: "
                  << matched_type.ToString();
              XLS_ASSIGN_OR_RETURN(bool signed_input,
                                   bits_like->is_signed.GetAsBool());

              XLS_ASSIGN_OR_RETURN(BValue start, Use(n->start()));
              XLS_ASSIGN_OR_RETURN(BValue limit, Use(n->end()));
              SourceInfo loc = ToSourceInfo(n->span());
              auto ge = [&](const BValue& lhs, const BValue& rhs) {
                if (signed_input) {
                  return function_builder_->SGe(lhs, rhs, loc);
                }
                return function_builder_->UGe(lhs, rhs, loc);
              };
              auto lt = [&](const BValue& lhs, const BValue& rhs) {
                if (signed_input) {
                  return function_builder_->SLt(lhs, rhs, loc);
                }
                return function_builder_->ULt(lhs, rhs, loc);
              };
              auto le = [&](const BValue& lhs, const BValue& rhs) {
                if (signed_input) {
                  return function_builder_->SLe(lhs, rhs, loc);
                }
                return function_builder_->ULe(lhs, rhs, loc);
              };
              return function_builder_->And(ge(matched_value, start),
                                            n->inclusive_end()
                                                ? le(matched_value, limit)
                                                : lt(matched_value, limit));
            },
            [&](NameRef* n) -> absl::StatusOr<BValue> {
              // A `use`d name has no IR value of its own; visit it like any
              // other expression.
              if (IsExternNameRef(*n).has_value()) {
                return equality();
              }
              // Comparing for equivalence to a (referenced) name.
              const auto* name_def = std::get<const NameDef*>(n->name_def());
              XLS_ASSIGN_OR_RETURN(BValue to_match, Use(name_def));
              BValue result = Def(matcher_node, [&](const SourceInfo& loc) {
                return function_builder_->Eq(to_match, matched_value);
              });
              XLS_RETURN_IF_ERROR(DefAlias(name_def, n));
              return result;
            },
            [&](NameDef* name_def) -> absl::StatusOr<BValue> {
              BValue ok = Def(name_def, [&](const SourceInfo& loc) {
                return function_builder_->Literal(UBits(1, 1));
              });
              SetNodeToIr(matcher_node, matched_value);
              return ok;
            },
            [&](StructPattern*) -> absl::StatusOr<BValue> {
              return absl::InternalError("Struct pattern reached leaf handler");
            },
            [&](TuplePattern*) -> absl::StatusOr<BValue> {
              return absl::InternalError("Tuple pattern reached leaf handler");
            },
        },
        matcher);
  }

  TuplePattern* tuple_pattern = std::get<TuplePattern*>(matcher);
  auto* matched_tuple_type = dynamic_cast<const TupleType*>(&matched_type);
  XLS_ASSIGN_OR_RETURN(
      (auto [number_of_tuple_elements, non_rest_pattern_member_count]),
      GetTupleSizes(tuple_pattern, matched_tuple_type));

  int64_t tuple_index = 0;
  BValue ok = function_builder_->Literal(UBits(/*value=*/1, /*bit_count=*/1));
  const std::vector<PatternTree>& members = tuple_pattern->members();
  for (int64_t member_index = 0; member_index < members.size();
       ++member_index) {
    const PatternTree& element = members[member_index];
    if (IsRestOfTupleLeaf(element)) {
      // Skip ahead.
      int64_t wildcards_to_insert =
          number_of_tuple_elements - non_rest_pattern_member_count;
      tuple_index += wildcards_to_insert;
      continue;
    }
    const Type& element_type = matched_tuple_type->GetMemberType(tuple_index);
    BValue member = function_builder_->TupleIndex(matched_value, tuple_index);
    XLS_ASSIGN_OR_RETURN(BValue cond,
                         HandleMatcher(element, member, element_type));
    ok = function_builder_->And(ok, cond);
    tuple_index++;
  }
  return ok;
}

absl::StatusOr<BValue> FunctionConverter::DefMapWithBuiltin(
    const Invocation* parent_node, NameRef* node, AstNode* arg,
    const ParametricEnv& parametric_env) {
  // Builtins always use the "typical" calling convention (are never "implicit
  // token").
  XLS_ASSIGN_OR_RETURN(const std::string mangled_name,
                       MangleDslxName(module_->name(), node->identifier(),
                                      CallingConvention::kTypical,
                                      /*free_keys=*/{}, parametric_env));
  XLS_ASSIGN_OR_RETURN(BValue arg_value, Use(arg));
  VLOG(5) << "Mapping with builtin; arg: " << arg_value.GetType()->ToString();
  auto* array_type = arg_value.GetType()->AsArrayOrDie();
  std::optional<xls::Function*> f = package()->TryGetFunction(mangled_name);
  if (!f.has_value()) {
    FunctionBuilder fb(mangled_name, package());

    BValue param = fb.Param("arg", array_type->element_type());
    const std::string& builtin_name = node->identifier();
    BValue result;
    if (builtin_name == "clz") {
      result = fb.Clz(param);
    } else if (builtin_name == "ctz") {
      result = fb.Ctz(param);
    } else if (builtin_name == "and_reduce") {
      result = fb.AndReduce(param);
    } else if (builtin_name == "or_reduce") {
      result = fb.OrReduce(param);
    } else if (builtin_name == "xor_reduce") {
      result = fb.XorReduce(param);
    } else if (builtin_name == "rev") {
      result = fb.Reverse(param);
    } else if (builtin_name == "encode") {
      result = fb.Encode(param);
    } else if (builtin_name == "array_rev") {
      XLS_ASSIGN_OR_RETURN(result, ReverseArray(param));
    } else if (builtin_name == "array_size") {
      XLS_ASSIGN_OR_RETURN(const FunctionType* mapper_type,
                           current_type_info_->GetItemAs<FunctionType>(node));
      const Type* mapper_arg_type = mapper_type->params()[0].get();
      XLS_ASSIGN_OR_RETURN(InterpValue size,
                           GetElementCountAsInterpValue(mapper_arg_type));
      XLS_ASSIGN_OR_RETURN(Value value, size.ConvertToIr());
      result = fb.Literal(value);
    } else {
      return absl::InternalError(
          absl::StrCat("Invalid builtin name for map: ", builtin_name));
    }
    // Add an interface entry.
    PackageInterfaceProto::Function* fp =
        package_data_.conversion_info->interface.add_functions();
    *fp->mutable_base()->mutable_name() = mangled_name;
    auto* param_proto = fp->add_parameters();
    param_proto->set_name("arg");
    *param_proto->mutable_type() = array_type->element_type()->ToProto();
    *fp->mutable_result_type() = result.GetType()->ToProto();
    XLS_ASSIGN_OR_RETURN(f, fb.Build());
  }

  return Def(parent_node, [&](const SourceInfo& loc) {
    return function_builder_->Map(arg_value, *f);
  });
}

void FunctionConverter::BuildMapIterFunction(FunctionBuilder* syn,
                                             const SourceInfo& loc,
                                             xls::Type* output_type,
                                             std::optional<BValue> self_value,
                                             BValue arg, xls::Function* f,
                                             std::string mapped_fn_identifier) {
  BValue loop_idx = syn->Param("idx", package()->GetBitsType(32), loc);
  BValue array = syn->Param("array_val", output_type, loc);
  BValue self_in_syn;
  if (self_value.has_value()) {
    self_in_syn = syn->Param("context_struct", (*self_value).GetType());
  }
  BValue input_array = syn->Param("input_array", arg.GetType());
  BValue arr_idx = syn->ArrayIndex(input_array, {loop_idx});
  std::vector<BValue> args =
      (!self_value.has_value() ? std::vector<BValue>({arr_idx})
                               : std::vector<BValue>({self_in_syn, arr_idx}));
  BValue inv = syn->Invoke(
      args, f, loc, absl::StrFormat("map_%s_call", mapped_fn_identifier));
  syn->ArrayUpdate(array, inv, {loop_idx}, loc, "map_iteration");
}

void FunctionConverter::BuildMapIterFunctionWithToken(
    FunctionBuilder* syn, const SourceInfo& loc, xls::Type* output_type,
    std::optional<BValue> self_value, BValue arg, xls::Function* f,
    std::string mapped_fn_identifier) {
  BValue loop_idx = syn->Param("idx", package()->GetBitsType(32), loc);
  BValue loop_data = syn->Param(
      "token_and_array",
      package()->GetTupleType({package()->GetTokenType(), output_type}), loc);
  BValue activated = syn->Param("activated", package()->GetBitsType(1), loc);
  BValue self_in_syn;
  if (self_value.has_value()) {
    self_in_syn = syn->Param("context_struct", (*self_value).GetType());
  }
  BValue input_array = syn->Param("input_array", arg.GetType());
  BValue array_val = syn->TupleIndex(loop_data, 1, loc, "out_array_value");
  BValue token_idx = syn->TupleIndex(loop_data, 0, loc, "token_value");
  BValue arr_idx = syn->ArrayIndex(input_array, {loop_idx}, loc, "input_value");
  std::vector<BValue> args =
      (!self_value.has_value()
           ? std::vector<BValue>({token_idx, activated, arr_idx})
           : std::vector<BValue>({token_idx, activated, self_in_syn, arr_idx}));
  BValue tok_and_new_val = syn->Invoke(
      args, f, loc, absl::StrFormat("map_%s_call", mapped_fn_identifier));
  syn->Tuple({syn->TupleIndex(tok_and_new_val, 0),
              syn->ArrayUpdate(array_val, syn->TupleIndex(tok_and_new_val, 1),
                               {loop_idx}, loc, "map_iteration")});
}

absl::StatusOr<BValue> FunctionConverter::HandleMap(const Invocation* node) {
  for (Expr* arg : node->args().subspan(0, node->args().size() - 1)) {
    XLS_RETURN_IF_ERROR(Visit(arg));
  }
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Expr* fn_node = node->args()[1];
  VLOG(5) << "Function being mapped AST: " << fn_node->ToString();
  absl::optional_ref<const ParametricEnv> node_parametric_env =
      GetInvocationCalleeBindings(node);

  const Function* mapped_fn;
  Expr* self = nullptr;
  std::string scope = "";
  if (auto* callee_ref = dynamic_cast<FunctionRef*>(fn_node);
      callee_ref != nullptr) {
    XLS_ASSIGN_OR_RETURN(mapped_fn, current_type_info_->GetCallee(callee_ref));
    if (mapped_fn->impl().has_value()) {
      Impl* impl = *mapped_fn->impl();
      scope = impl->struct_ref()->ToString();

      // If the callee is an Attr, then it is a case like
      // `map(arr, obj_not_in_arr.foo)` where `foo` takes `self, ArrElementType`
      // as params. This is how lambdas work internally, and it can also be done
      // by the user. If the callee is not an Attr, then it is a case like
      // `map(arr, ArrElementType::foo)` where `foo` just takes `self` and there
      // is no auxiliary object. We don't need any more special processing for
      // that.
      if (callee_ref->callee()->kind() == AstNodeKind::kAttr) {
        auto* attr = absl::down_cast<Attr*>(callee_ref->callee());
        XLS_RETURN_IF_ERROR(Visit(attr->lhs()));
        self = attr->lhs();
      }
    }
  } else if (auto* name_ref = dynamic_cast<NameRef*>(fn_node)) {
    if (IsBuiltinParametricNameRef(name_ref)) {
      VLOG(5) << "Map of parametric builtin: " << name_ref->identifier();
      return DefMapWithBuiltin(node, name_ref, node->args()[0],
                               node_parametric_env.value());
    }
    Module* fn_module = module_;
    if (std::optional<const UseTreeEntry*> tree_entry =
            IsExternNameRef(*name_ref)) {
      XLS_ASSIGN_OR_RETURN(const ImportedInfo* info,
                           current_type_info_->GetImportedOrError(*tree_entry));
      fn_module = info->module;
    }
    XLS_ASSIGN_OR_RETURN(mapped_fn, fn_module->GetMemberOrError<Function>(
                                        name_ref->identifier()));
  } else if (auto* colon_ref = dynamic_cast<ColonRef*>(fn_node)) {
    std::optional<ImportSubject> import = colon_ref->ResolveImportSubject();
    XLS_RET_CHECK(import.has_value());
    absl::optional_ref<const ImportedInfo> info =
        current_type_info_->GetImported(import.value());
    XLS_ASSIGN_OR_RETURN(
        mapped_fn, info->module->GetMemberOrError<Function>(colon_ref->attr()));
  } else {
    return absl::UnimplementedError(
        absl::StrCat("Unhandled function mapping: ", fn_node->ToString()));
  }

  if (IsChannelConfigNew(mapped_fn)) {
    return absl::UnimplementedError(
        "Passing `ChannelConfig::new` directly as a function value is not "
        "supported; wrap it in a lambda or helper function.");
  }

  std::vector<std::string> free = mapped_fn->GetFreeParametricKeys();
  absl::btree_set<std::string> free_set(free.begin(), free.end());
  CallingConvention convention = GetCallingConvention(mapped_fn);
  bool is_implicit_token = convention == CallingConvention::kImplicitToken;

  XLS_ASSIGN_OR_RETURN(
      std::string mangled_name,
      MangleDslxName(mapped_fn->owner()->name(), mapped_fn->identifier(),
                     convention, free_set,
                     (node_parametric_env.has_value() ? *node_parametric_env
                                                      : ParametricEnv{}),
                     scope));
  VLOG(5) << "Getting function with mangled name: " << mangled_name
          << " from package: " << package()->name();
  XLS_ASSIGN_OR_RETURN(xls::Function * f, package()->GetFunction(mangled_name));
  size_t arg_size = arg.GetType()->AsArrayOrDie()->size();
  xls::Type* output_type = package()->GetArrayType(
      arg_size,
      is_implicit_token
          ? f->return_value()->GetType()->AsTupleOrDie()->element_type(1)
          : f->return_value()->GetType());
  std::string synthetic_function_name = absl::StrFormat(
      "__SYNTHETIC_LOOP_BODY_%s_CALLING_%s__MAP_%d", function_builder_->name(),
      mangled_name, GetAndBumpCountedForCount());

  std::optional<BValue> self_value = std::nullopt;
  std::vector<BValue> args({arg});
  if (self != nullptr) {
    XLS_ASSIGN_OR_RETURN(self_value, Use(self));
    args = {*self_value, arg};
  }
  if (is_implicit_token) {
    // add args for token and activation.
    XLS_RET_CHECK(implicit_token_data_.has_value()) << absl::StreamFormat(
        "If callee (%s @ %s) requires an implicit token, caller must require "
        "a token as well (property is transitive across call graph).",
        mapped_fn->identifier(), node->span().ToString(file_table()));
    // Prepend the token and the control predicate boolean on the args.
    BValue entry_token = implicit_token_data_->entry_token;
    BValue control_pred = implicit_token_data_->create_control_predicate();

    std::vector<BValue> args_with_control({control_pred});
    for (const BValue& arg : args) {
      args_with_control.push_back(arg);
    }
    return DefWithStatus(
        node, [&](const SourceInfo& loc) -> absl::StatusOr<BValue> {
          FunctionBuilder syn(synthetic_function_name, package());
          BuildMapIterFunctionWithToken(&syn, loc, output_type, self_value, arg,
                                        f, mapped_fn->identifier());
          XLS_ASSIGN_OR_RETURN(
              xls::Function * loop_fn, syn.Build(),
              _ << "Unable to build for-loop synthetic method for "
                << node->ToString());
          VLOG(5) << "desugared map into loop over function "
                  << loop_fn->DumpIr();
          BValue arg_and_tok = function_builder_->CountedFor(
              function_builder_->Tuple(
                  {entry_token,
                   function_builder_->Literal(ZeroOfType(output_type))}),
              arg_size, /*stride=*/1, loop_fn, args_with_control, loc,
              absl::StrFormat("map_invocation__%s", mapped_fn->identifier()));
          implicit_token_data_->control_tokens.push_back(
              function_builder_->TupleIndex(arg_and_tok, 0));
          return function_builder_->TupleIndex(arg_and_tok, 1);
        });
  }
  return DefWithStatus(
      node, [&](const SourceInfo& loc) -> absl::StatusOr<BValue> {
        FunctionBuilder syn(synthetic_function_name, package());
        BuildMapIterFunction(&syn, loc, output_type, self_value, arg, f,
                             mapped_fn->identifier());
        XLS_ASSIGN_OR_RETURN(
            xls::Function * loop_fn, syn.Build(),
            _ << "Unable to build for-loop synthetic method for "
              << node->ToString());
        VLOG(5) << "desugared map into loop over function "
                << loop_fn->DumpIr();
        return function_builder_->CountedFor(
            function_builder_->Literal(ZeroOfType(output_type)),
            /*trip_count=*/arg_size, /*stride=*/1, loop_fn, args, loc,
            absl::StrFormat("map_invocation__%s", mapped_fn->identifier()));
      });
}

absl::Status FunctionConverter::HandleIndex(const Index* node) {
  VLOG(5) << "HandleIndex: " << node->ToString();
  if (proc_id_.has_value()) {
    absl::StatusOr<ChannelOrArray> channel_or_array =
        channel_scope_->GetChannelOrArrayForArrayIndex(*proc_id_, node);
    if (channel_or_array.ok()) {
      return absl::visit(
          Visitor{
              [&](ChannelArray* ca) {
                // We don't allow referencing subarrays outside of config(),
                // and the ones that occur in config() are dealt with in
                // `ProcConfigIrConverter` rather than ending up here. The
                // reason for disallowing them in next() is low utility and
                // higher difficulty of implementation against non-lowered
                // arrays, which can't be an `IrValue`, `BValue`, etc.
                // TODO: davidplass - relax this requirement when
                // ChannelArrays are indeed supported when lowering to
                // proc-scoped channels.
                if (current_fn_tag_ != FunctionTag::kProcConfig) {
                  return absl::InvalidArgumentError(absl::StrFormat(
                      "Invalid channel subarray use: `%s` at %s; channel "
                      "subarrays can only be used in proc config functions.",
                      node->ToString(), node->span().ToString(file_table())));
                }
                node_to_ir_[node] = ca;
                return absl::OkStatus();
              },
              [&](Channel* c) {
                node_to_ir_[node] = c;
                return absl::OkStatus();
              },
              [&](ChannelInterface* ci) {
                node_to_ir_[node] = ci;
                return absl::OkStatus();
              }},
          *channel_or_array);
    }
  }
  XLS_RETURN_IF_ERROR(Visit(node->lhs()));
  XLS_ASSIGN_OR_RETURN(BValue lhs, Use(node->lhs()));

  std::optional<const Type*> lhs_type =
      current_type_info_->GetItem(node->lhs());
  XLS_RET_CHECK(lhs_type.has_value());
  if (dynamic_cast<const TupleType*>(lhs_type.value())) {
    // Tuple indexing requires a compile-time-constant RHS.
    XLS_RETURN_IF_ERROR(Visit(ToAstNode(node->rhs())));
    XLS_ASSIGN_OR_RETURN(Bits rhs, GetConstBits(ToAstNode(node->rhs())));
    XLS_ASSIGN_OR_RETURN(uint64_t index, rhs.ToUint64());
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->TupleIndex(lhs, index, loc);
    });
  } else if (IsBitsLike(*lhs_type.value())) {
    IndexRhs rhs = node->rhs();
    if (std::holds_alternative<WidthSlice*>(rhs)) {
      auto* width_slice = std::get<WidthSlice*>(rhs);
      XLS_RETURN_IF_ERROR(Visit(width_slice->start()));
      XLS_ASSIGN_OR_RETURN(BValue start, Use(width_slice->start()));
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> output_type,
                           ResolveType(node));
      XLS_ASSIGN_OR_RETURN(TypeDim output_type_dim,
                           output_type->GetTotalBitCount());
      XLS_ASSIGN_OR_RETURN(int64_t width, output_type_dim.GetAsInt64());
      Def(node, [&](const SourceInfo& loc) {
        return function_builder_->DynamicBitSlice(lhs, start, width, loc);
      });
    } else {
      auto* slice = std::get<Slice*>(rhs);
      std::optional<StartAndWidth> saw =
          current_type_info_->GetSliceStartAndWidth(slice, GetParametricEnv());
      XLS_RET_CHECK(saw.has_value());
      Def(node, [&](const SourceInfo& loc) {
        return function_builder_->BitSlice(lhs, /*start=*/saw->start,
                                           /*width=*/saw->width, loc);
      });
    }
  } else {
    XLS_RETURN_IF_ERROR(Visit(ToAstNode(node->rhs())));
    XLS_ASSIGN_OR_RETURN(BValue index, Use(ToAstNode(node->rhs())));
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->ArrayIndex(lhs, {index}, loc);
    });
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleArray(const Array* node) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type, ResolveType(node));
  const ArrayType* array_type = dynamic_cast<ArrayType*>(type.get());
  XLS_RET_CHECK_NE(array_type, nullptr);
  std::vector<BValue> members;
  for (Expr* member : node->members()) {
    XLS_RETURN_IF_ERROR(Visit(member));
    XLS_ASSIGN_OR_RETURN(BValue member_value, Use(member));
    members.push_back(member_value);
  }

  if (node->has_ellipsis()) {
    TypeDim array_size_ctd = array_type->size();
    XLS_ASSIGN_OR_RETURN(int64_t array_size, array_size_ctd.GetAsInt64());
    while (members.size() < array_size) {
      members.push_back(members.back());
    }
  }
  // TODO(google/xls#917): Remove this check when empty arrays are supported.
  if (members.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Array %s was empty.", node->ToString()));
  }
  Def(node, [&](const SourceInfo& loc) {
    xls::Type* type = members[0].GetType();
    return function_builder_->Array(members, type, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleUdfInvocation(const Invocation* node,
                                                    xls::Function* f,
                                                    std::vector<BValue> args) {
  VLOG(5) << "HandleUdfInvocation: " << f->name() << " via "
          << node->ToString();
  XLS_RET_CHECK(package_data_.ir_to_dslx.contains(f)) << f->name();
  dslx::Function* dslx_callee =
      dynamic_cast<dslx::Function*>(package_data_.ir_to_dslx.at(f));

  const bool callee_requires_implicit_token =
      GetRequiresImplicitToken(dslx_callee);
  VLOG(6) << "HandleUdfInvocation: callee: " << dslx_callee->ToString()
          << " callee_requires_implicit_token: "
          << callee_requires_implicit_token;
  if (callee_requires_implicit_token) {
    XLS_RET_CHECK(implicit_token_data_.has_value()) << absl::StreamFormat(
        "If callee (%s @ %s) requires an implicit token, caller must require "
        "a token as well (property is transitive across call graph).",
        f->name(), node->span().ToString(file_table()));
    // Prepend the token and the control predicate boolean on the args.
    std::vector<BValue> new_args = {implicit_token_data_->entry_token};
    new_args.push_back(implicit_token_data_->create_control_predicate());
    for (const BValue& arg : args) {
      new_args.push_back(arg);
    }
    args = new_args;
  }

  Def(node, [&](const SourceInfo& loc) {
    BValue result = function_builder_->Invoke(args, f, loc);
    if (!callee_requires_implicit_token) {
      return result;
    }
    // If the callee needs an implicit token it will also produce an implicit
    // result token. We have to grab that and make it one of our
    // "control_tokens_". It is guaranteed to be the first member of the
    // tuple result.
    BValue result_token = function_builder_->TupleIndex(result, 0);
    implicit_token_data_->control_tokens.push_back(result_token);
    return function_builder_->TupleIndex(result, 1);
  });
  return absl::OkStatus();
}

absl::StatusOr<FunctionConverter::AssertionLabelData>
FunctionConverter::GetAssertionLabel(std::string_view caller_name,
                                     const Expr* label_expr, const Span& span) {
  ParametricEnv bindings(parametric_env_map_);
  XLS_RETURN_IF_ERROR(
      ConstexprEvaluator::Evaluate(import_data_, current_type_info_,
                                   kNoWarningCollector, bindings, label_expr));

  std::optional<InterpValue> start_value =
      current_type_info_->GetConstExprOption(label_expr);
  XLS_RET_CHECK(start_value.has_value());
  XLS_ASSIGN_OR_RETURN(std::optional<std::string> label,
                       InterpValueAsString(start_value.value()));
  XLS_RET_CHECK(label.has_value());

  // TODO(cdleary): 2024-03-12 We should put the label into the assertion
  // failure error message.
  std::string message =
      absl::StrFormat("Assertion failure via %s @ %s", caller_name,
                      span.ToString(file_table()));
  return AssertionLabelData{.label = label.value(), .message = message};
}

absl::Status FunctionConverter::HandleFailBuiltin(const Invocation* node,
                                                  Expr* label_expr,
                                                  BValue arg) {
  if (options_.emit_assert) {
    // For a fail node we both create a predicate that corresponds to the
    // "control" leading to this DSL program point.
    XLS_RET_CHECK(implicit_token_data_.has_value())
        << "Invoking fail!(), but no implicit token is present for caller @ "
        << node->span().ToString(file_table());
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    BValue control_predicate = implicit_token_data_->create_control_predicate();

    XLS_ASSIGN_OR_RETURN(AssertionLabelData label_data,
                         GetAssertionLabel("fail!", label_expr, node->span()));
    BValue assert_result_token =
        function_builder_->Assert(implicit_token_data_->entry_token,
                                  function_builder_->Not(control_predicate),
                                  label_data.message, label_data.label);
    XLS_RETURN_IF_ERROR(function_builder_->GetError());
    implicit_token_data_->control_tokens.push_back(assert_result_token);
    tokens_.push_back(assert_result_token);
  }
  // The result of the failure call is the argument given; e.g. if we were to
  // remove assertions this is the value that would flow in the case that the
  // assertion was hit.
  Def(node,
      [&](const SourceInfo& loc) { return function_builder_->Identity(arg); });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleAssertEqBuiltin(const Invocation* node,
                                                      BValue lhs, BValue rhs) {
  BValue cmp = function_builder_->Eq(lhs, rhs);
  return HandleAssertBuiltin(
      node, cmp, module_->Make<String>(node->span(), node->ToInlineString()));
}

absl::Status FunctionConverter::HandleAssertNeBuiltin(const Invocation* node,
                                                      BValue lhs, BValue rhs) {
  BValue cmp = function_builder_->Ne(lhs, rhs);
  return HandleAssertBuiltin(
      node, cmp, module_->Make<String>(node->span(), node->ToInlineString()));
}

absl::Status FunctionConverter::HandleRelationalAssertBuiltin(
    const Invocation* node, BValue lhs, BValue rhs, xls::Op signed_op,
    xls::Op unsigned_op) {
  std::optional<Type*> lhs_type = current_type_info_->GetItem(node->args()[0]);
  std::optional<Type*> rhs_type = current_type_info_->GetItem(node->args()[1]);
  XLS_RET_CHECK(lhs_type.has_value());
  XLS_RET_CHECK(rhs_type.has_value());
  std::optional<BitsLikeProperties> lhs_bits_like =
      GetBitsLike(*lhs_type.value());
  std::optional<BitsLikeProperties> rhs_bits_like =
      GetBitsLike(*rhs_type.value());
  XLS_RET_CHECK(lhs_bits_like.has_value());
  XLS_RET_CHECK(rhs_bits_like.has_value());
  XLS_ASSIGN_OR_RETURN(bool is_lhs_signed,
                       lhs_bits_like->is_signed.GetAsBool());
  XLS_ASSIGN_OR_RETURN(bool is_rhs_signed,
                       rhs_bits_like->is_signed.GetAsBool());
  XLS_RET_CHECK_EQ(is_lhs_signed, is_rhs_signed);
  BValue cmp = function_builder_->AddCompareOp(
      is_lhs_signed ? signed_op : unsigned_op, lhs, rhs);
  return HandleAssertBuiltin(
      node, cmp, module_->Make<String>(node->span(), node->ToInlineString()));
}

absl::Status FunctionConverter::HandleAssertLtBuiltin(const Invocation* node,
                                                      BValue lhs, BValue rhs) {
  return HandleRelationalAssertBuiltin(node, lhs, rhs, xls::Op::kSLt,
                                       xls::Op::kULt);
}

absl::Status FunctionConverter::HandleAssertLeBuiltin(const Invocation* node,
                                                      BValue lhs, BValue rhs) {
  return HandleRelationalAssertBuiltin(node, lhs, rhs, xls::Op::kSLe,
                                       xls::Op::kULe);
}

absl::Status FunctionConverter::HandleAssertGtBuiltin(const Invocation* node,
                                                      BValue lhs, BValue rhs) {
  return HandleRelationalAssertBuiltin(node, lhs, rhs, xls::Op::kSGt,
                                       xls::Op::kUGt);
}

absl::Status FunctionConverter::HandleAssertGeBuiltin(const Invocation* node,
                                                      BValue lhs, BValue rhs) {
  return HandleRelationalAssertBuiltin(node, lhs, rhs, xls::Op::kSGe,
                                       xls::Op::kUGe);
}

absl::Status FunctionConverter::HandleAssertBuiltin(const Invocation* node,
                                                    BValue assert_predicate,
                                                    Expr* label_expr) {
  if (options_.emit_assert) {
    // For a fail node we both create a predicate that corresponds to the
    // "control" leading to this DSL program point.
    XLS_RET_CHECK(implicit_token_data_.has_value())
        << "Invoking assert!(), but no implicit token is present for caller @ "
        << node->span().ToString(file_table());
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    BValue control_predicate = implicit_token_data_->create_control_predicate();

    // Variables:
    // * we got to the control point (CP)
    // * the assert predicate (AP)
    //
    // OK = !CP | AP
    BValue ok = function_builder_->Or(function_builder_->Not(control_predicate),
                                      assert_predicate);

    XLS_ASSIGN_OR_RETURN(std::string name, GetCalleeIdentifier(node));
    XLS_ASSIGN_OR_RETURN(AssertionLabelData label_data,
                         GetAssertionLabel(name, label_expr, node->span()));
    BValue assert_result_token =
        function_builder_->Assert(implicit_token_data_->entry_token, ok,
                                  label_data.message, label_data.label);
    implicit_token_data_->control_tokens.push_back(assert_result_token);
    tokens_.push_back(assert_result_token);
  }

  // The result of the assert call is unit, the empty tuple.
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->Tuple(std::vector<BValue>());
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleFormatMacro(const FormatMacro* node) {
  if (IsEmitMacro(*node)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s cannot be converted to IR; it is only supported during bytecode "
        "interpretation @ %s",
        node->macro(), node->span().ToString(file_table())));
  }
  XLS_RET_CHECK(implicit_token_data_.has_value())
      << "Invoking " << node->macro()
      << "(), but no implicit token is present for caller @ "
      << node->span().ToString(file_table());
  if (node->macro() == "assert_fmt!") {
    XLS_RETURN_IF_ERROR(Visit(node->condition().value()));
    XLS_ASSIGN_OR_RETURN(BValue predicate, Use(node->condition().value()));

    XLS_ASSIGN_OR_RETURN(
        std::string label,
        EvaluateFormatString(import_data_, current_type_info_,
                             kNoWarningCollector, GetParametricEnv(),
                             std::vector<FormatStep>(node->format().begin(),
                                                     node->format().end()),
                             node->args()));
    if (!NameUniquer::IsValidIdentifier(label)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "assert_fmt! label must be a valid identifier; got: \"%s\"", label));
    }

    BValue result_token = implicit_token_data_->entry_token;
    if (options_.emit_assert) {
      XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
      BValue control_predicate =
          implicit_token_data_->create_control_predicate();
      BValue ok = function_builder_->Or(
          function_builder_->Not(control_predicate), predicate);
      std::string message =
          absl::StrFormat("Assertion failure via assert_fmt! @ %s: %s",
                          node->span().ToString(file_table()), label);
      result_token = function_builder_->Assert(
          implicit_token_data_->entry_token, ok, message, label);
      implicit_token_data_->control_tokens.push_back(result_token);
    }

    Def(node, [&](const SourceInfo& loc) { return result_token; });
    tokens_.push_back(result_token);

    return absl::OkStatus();
  }

  XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
  BValue control_predicate = implicit_token_data_->create_control_predicate();

  // Don't generate anything if no traces.
  if (!options_.emit_trace) {
    Def(node, [&](const SourceInfo& loc) {
      return implicit_token_data_->entry_token;
    });
    return absl::OkStatus();
  }

  // We have to rewrite the format string if a struct is present.
  //
  // Traverse through the original format steps, and if we encounter a struct,
  // blow it up getting its component elements.
  //
  // Implementation note: in order to do this, we walk through the original
  // format steps and keep track of what corresponding argument number an
  // interpolation would be referencing. When a struct is encountered, we "deep
  // traverse it's elements" and push corresponding string format data for the
  // fields. Ultimately this produces fmt_steps and corresponding ir_args -- we
  // may have done a bunch of additional GetTupleElement() operations to feed
  // ir_args leaf struct fields component-wise.

  std::vector<BValue> args;
  for (const Expr* arg : node->args()) {
    XLS_RETURN_IF_ERROR(Visit(arg));
    XLS_ASSIGN_OR_RETURN(BValue argval, Use(arg));
    args.push_back(argval);
  }

  int64_t verbosity = 0;
  if (node->verbosity().has_value()) {
    absl::StatusOr<InterpValue> verbosity_interp_value =
        ConstexprEvaluator::EvaluateToValue(
            import_data_, current_type_info_, kNoWarningCollector,
            ParametricEnv(parametric_env_map_), *node->verbosity());
    if (!verbosity_interp_value.ok()) {
      return IrConversionErrorStatus(
          (*node->verbosity())->span(),
          absl::Substitute("$0 verbosity values must be compile-time "
                           "constants; got `$1`.",
                           node->macro(), (*node->verbosity())->ToString()),
          file_table());
    }
    absl::StatusOr<int64_t> verbosity_value =
        verbosity_interp_value->GetBitValueSigned();
    if (!verbosity_value.ok()) {
      return IrConversionErrorStatus(
          (*node->verbosity())->span(),
          absl::Substitute("$0 verbosity values must be integers; got `$1`.",
                           node->macro(), (*node->verbosity())->ToString()),
          file_table());
    }
    verbosity = *verbosity_value;
  }
  XLS_ASSIGN_OR_RETURN(
      BValue trace_result_token,
      ConvertFormatMacro(*node, implicit_token_data_->entry_token,
                         control_predicate, args, verbosity,
                         *current_type_info_, *function_builder_));

  implicit_token_data_->control_tokens.push_back(trace_result_token);

  // The result of the trace is the output token, so pass it along.
  Def(node, [&](const SourceInfo& loc) { return trace_result_token; });
  tokens_.push_back(trace_result_token);
  return absl::OkStatus();
}

void FunctionConverter::WarnSkippedAutoCovers(const AstNode* node) {
  if (warned_skipped_auto_covers_) {
    return;
  }
  warned_skipped_auto_covers_ = true;
  LOG(WARNING) << "Auto-coverpoint insertion requested "
                  "(emit_auto_cover) but skipped: function `"
               << function_builder_->function()->name() << "` is converted "
               << "without an implicit token, so per-branch covers cannot be "
               << "emitted. To also instrument such functions, re-run with "
               << "`--force_implicit_token_calling_convention`. Skipped branch "
               << "at " << SpanToString(node->GetSpan(), file_table());
}

absl::Status FunctionConverter::HandleCoverBuiltin(const Invocation* node,
                                                   BValue condition) {
  // TODO(https://github.com/google/xls/issues/232): 2021-05-21: Control cover!
  // emission with the same flag as fail!, since they share a good amount of
  // infra and conceptually are related in how they lower to Verilog.
  if (options_.emit_assert) {
    // For a cover node we both create a predicate that corresponds to the
    // "control" leading to this DSL program point.
    XLS_RET_CHECK(implicit_token_data_.has_value())
        << "Invoking cover!(), but no implicit token is present for caller @ "
        << node->span().ToString(file_table());
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    BValue control_predicate = implicit_token_data_->create_control_predicate();

    // Don't generate anything if no covers.
    if (!options_.emit_cover) {
      Def(node, [&](const SourceInfo& loc) {
        return function_builder_->Tuple(std::vector<BValue>());
      });
      return absl::OkStatus();
    }

    // Variables:
    // * we got to the control point (CP)
    // * the cover condition (CC)
    //
    // COVERED = CP & CC
    BValue covered = function_builder_->And(control_predicate, condition);
    XLS_RET_CHECK_EQ(node->args().size(), 2);
    String* label = dynamic_cast<String*>(node->args()[0]);
    XLS_RET_CHECK_NE(label, nullptr)
        << "cover!() argument 0 must be a literal string "
        << "(should have been typechecked?).";
    function_builder_->Cover(covered, label->text());
  }

  // The result of the cover call is unit, the empty tuple.
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->Tuple(std::vector<BValue>());
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinRead(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("read", node));
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  Expr* source = node->args()[0];

  BValue active = implicit_token_data_->create_control_predicate();
  std::string state_name = GetStateElementName(source);
  BValue state_read_called = state_read_called_by_state_name_[state_name];

  if (options_.emit_assert && state_read_called.node() != nullptr) {
    // Assert multiple reads don't happen in same activation.
    // Only needed if we've already seen a read.
    implicit_token_data_->entry_token = function_builder_->Assert(
        implicit_token_data_->entry_token,
        function_builder_->Or(function_builder_->Not(active),
                              function_builder_->Not(state_read_called)),
        "State element read after read in same activation.");
    implicit_token_data_->control_tokens.push_back(
        implicit_token_data_->entry_token);
  }
  state_read_called_by_state_name_[state_name] =
      state_read_called.node() == nullptr
          ? active
          : function_builder_->Or(state_read_called, active);
  XLS_RETURN_IF_ERROR(Visit(source));
  std::optional<IrValue> ir_val = GetNodeToIr(source);
  XLS_RET_CHECK(ir_val.has_value());
  xls::StateElement* state_element = nullptr;
  BValue state_val;
  xls::StateRead* state_read = nullptr;

  if (std::holds_alternative<xls::StateElement*>(*ir_val)) {
    state_element = std::get<xls::StateElement*>(*ir_val);
  } else {
    XLS_ASSIGN_OR_RETURN(state_val, Use(source));
    Node* state_node = state_val.node();
    XLS_RET_CHECK(state_node->Is<StateRead>());
    state_read = state_node->As<StateRead>();
    state_element = state_read->state_element();
  }

  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());
  XLS_RET_CHECK(builder_ptr != nullptr);

  // Create a new StateRead node.
  BValue new_read =
      builder_ptr->StateRead(BStateElement(state_element, builder_ptr), active,
                             node->label(), ToSourceInfo(node->span()));
  Def(node, [&](const SourceInfo& loc) -> BValue {
    return function_builder_->Identity(new_read, loc);
  });

  // Initialize or accumulate calling condition.
  state_read_called_by_state_name_[source->ToString()] =
      state_read_called.node() == nullptr
          ? active
          : function_builder_->Or(state_read_called, active);

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinWrite(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("write", node));
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_RETURN_IF_ERROR(Visit(node->args()[1]));
  XLS_ASSIGN_OR_RETURN(BValue update_val, Use(node->args()[1]));
  Expr* target = node->args()[0];

  BValue active = implicit_token_data_->create_control_predicate();
  std::string state_name = GetStateElementName(target);
  BValue state_read_called = state_read_called_by_state_name_[state_name];
  BValue state_write_called = state_write_called_by_state_name_[state_name];
  if (options_.emit_assert) {
    // Assert write doesn't happen before a read
    BValue read_condition =
        state_read_called.node() == nullptr
            ? function_builder_->Not(active)
            : function_builder_->Or(function_builder_->Not(active),
                                    state_read_called);

    implicit_token_data_->entry_token = function_builder_->Assert(
        implicit_token_data_->entry_token, read_condition,
        "State element written before read in same activation.");

    // Assert multiple writes don't happen in same activation
    if (state_write_called.node() != nullptr) {
      implicit_token_data_->entry_token = function_builder_->Assert(
          implicit_token_data_->entry_token,
          function_builder_->Or(function_builder_->Not(active),
                                function_builder_->Not(state_write_called)),
          "State element written after write in same activation.");
    }

    implicit_token_data_->control_tokens.push_back(
        implicit_token_data_->entry_token);
  }

  // Initialize or accumulate calling condition.
  state_write_called_by_state_name_[state_name] =
      state_write_called.node() == nullptr
          ? active
          : function_builder_->Or(state_write_called, active);

  XLS_RETURN_IF_ERROR(Visit(target));
  std::optional<IrValue> ir_val = GetNodeToIr(target);
  XLS_RET_CHECK(ir_val.has_value());

  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());
  XLS_RET_CHECK(builder_ptr != nullptr);

  if (std::holds_alternative<xls::StateElement*>(*ir_val)) {
    xls::StateElement* state_element = std::get<xls::StateElement*>(*ir_val);
    builder_ptr->Next(BStateElement(state_element, builder_ptr), update_val,
                      active, node->label());
  } else {
    XLS_ASSIGN_OR_RETURN(BValue state_read, Use(target));
    builder_ptr->Next(state_read, update_val, active, node->label());
  }
  node_to_ir_[node] = function_builder_->Tuple({});
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleInvocation(const Invocation* node) {
  VLOG(5) << "FunctionConverter::HandleInvocation: " << node->ToString();
  if (node->callee()->kind() == AstNodeKind::kColonRef ||
      node->callee()->kind() == AstNodeKind::kFunctionRef) {
    absl::optional_ref<const InvocationData> inv_data =
        current_type_info_->GetInvocationData(node);
    if (inv_data.has_value() && IsChannelConfigNew(inv_data->callee())) {
      return HandleBuiltinChannelConfigNew(node);
    }
  }
  XLS_ASSIGN_OR_RETURN(std::string called_name, GetCalleeIdentifier(node));
  auto accept_args = [&]() -> absl::StatusOr<std::vector<BValue>> {
    std::vector<BValue> values;
    if (auto* attr = dynamic_cast<Attr*>(node->callee())) {
      Expr* param = attr->lhs();
      XLS_RETURN_IF_ERROR(Visit(param));
      XLS_ASSIGN_OR_RETURN(BValue value, Use(param));
      values.push_back(value);
    }
    for (Expr* arg : node->args()) {
      XLS_RETURN_IF_ERROR(Visit(arg));
      XLS_ASSIGN_OR_RETURN(BValue value, Use(arg));
      values.push_back(value);
    }
    return values;
  };
  auto accept_two_args = [&]() -> absl::StatusOr<std::vector<BValue>> {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_args());
    XLS_RET_CHECK_EQ(args.size(), 2)
        << called_name << " builtin requires two arguments";
    return args;
  };

  if (std::optional<xls::Function*> f = package()->TryGetFunction(called_name);
      f.has_value()) {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_args());
    return HandleUdfInvocation(node, *f, std::move(args));
  }

  // A few builtins are handled specially.
  if (called_name == "assert!") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertBuiltin(node, /*predicate=*/args[0],
                               /*label_expr=*/node->args()[1]);
  }
  if (called_name == "assert_eq") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertEqBuiltin(node, /*lhs=*/args[0], /*rhs=*/args[1]);
  }
  if (called_name == "assert_ne") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertNeBuiltin(node, /*lhs=*/args[0], /*rhs=*/args[1]);
  }
  if (called_name == "assert_lt") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertLtBuiltin(node, /*lhs=*/args[0], /*rhs=*/args[1]);
  }
  if (called_name == "assert_le") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertLeBuiltin(node, /*lhs=*/args[0], /*rhs=*/args[1]);
  }
  if (called_name == "assert_gt") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertGtBuiltin(node, /*lhs=*/args[0], /*rhs=*/args[1]);
  }
  if (called_name == "assert_ge") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleAssertGeBuiltin(node, /*lhs=*/args[0], /*rhs=*/args[1]);
  }
  if (called_name == "cover!") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleCoverBuiltin(node, args[1]);
  }
  if (called_name == "fail!") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_two_args());
    return HandleFailBuiltin(node, /*label_expr=*/node->args()[0],
                             /*arg=*/args[1]);
  }
  if (called_name == "join") {
    return HandleBuiltinJoin(node);
  }
  if (called_name == "one_hot_sel") {
    return HandleBuiltinOneHotSel(node);
  }
  if (called_name == "priority_sel") {
    return HandleBuiltinPrioritySel(node);
  }
  if (called_name == "map") {
    return HandleMap(node).status();
  }
  if (called_name == "read") {
    return HandleBuiltinRead(node);
  }
  if (called_name == "recv") {
    return HandleBuiltinRecv(node);
  }
  if (called_name == "recv_if") {
    return HandleBuiltinRecvIf(node);
  }
  if (called_name == "recv_if_non_blocking") {
    return HandleBuiltinRecvIfNonBlocking(node);
  }
  if (called_name == "recv_non_blocking") {
    return HandleBuiltinRecvNonBlocking(node);
  }
  if (called_name == "send") {
    return HandleBuiltinSend(node);
  }
  if (called_name == "send_if") {
    return HandleBuiltinSendIf(node);
  }
  if (called_name == "token") {
    return HandleBuiltinToken(node);
  }
  if (called_name == "trace!") {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> args, accept_args());
    XLS_RET_CHECK_EQ(args.size(), 1)
        << called_name << " builtin only accepts a single argument";
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->Identity(args[0], loc);
    });
    return absl::OkStatus();
  }
  if (called_name == "write") {
    return HandleBuiltinWrite(node);
  }

  // The rest of the builtins have "handle" methods we can resolve.
  absl::flat_hash_map<std::string,
                      decltype(&FunctionConverter::HandleBuiltinClz)>
      map = {
          // keep-sorted start
          {"and_reduce", &FunctionConverter::HandleBuiltinAndReduce},
          {"array_rev", &FunctionConverter::HandleBuiltinArrayRev},
          {"array_size", &FunctionConverter::HandleBuiltinArraySize},
          {"array_slice", &FunctionConverter::HandleBuiltinArraySlice},
          {"bit_count", &FunctionConverter::HandleBuiltinBitCount},
          {"bit_slice_update", &FunctionConverter::HandleBuiltinBitSliceUpdate},
          {"checked_cast", &FunctionConverter::HandleBuiltinCheckedCast},
          {"clz", &FunctionConverter::HandleBuiltinClz},
          {"configured_value_or",
           &FunctionConverter::HandleBuiltinConfiguredValueOr},
          {"ctz", &FunctionConverter::HandleBuiltinCtz},
          {"decode", &FunctionConverter::HandleBuiltinDecode},
          {"element_count", &FunctionConverter::HandleBuiltinElementCount},
          {"encode", &FunctionConverter::HandleBuiltinEncode},
          {"gate!", &FunctionConverter::HandleBuiltinGate},
          {"one_hot", &FunctionConverter::HandleBuiltinOneHot},
          {"or_reduce", &FunctionConverter::HandleBuiltinOrReduce},
          {"rev", &FunctionConverter::HandleBuiltinRev},
          {"signex", &FunctionConverter::HandleBuiltinSignex},
          {"smulp", &FunctionConverter::HandleBuiltinSMulp},
          {"umulp", &FunctionConverter::HandleBuiltinUMulp},
          {"update", &FunctionConverter::HandleBuiltinUpdate},
          {"widening_cast", &FunctionConverter::HandleBuiltinWideningCast},
          {"xor_reduce", &FunctionConverter::HandleBuiltinXorReduce},
          {"zip", &FunctionConverter::HandleBuiltinZip},
          // keep-sorted end
      };
  auto it = map.find(called_name);
  if (it == map.end()) {
    return IrConversionErrorStatus(
        node->span(),
        absl::StrFormat("Could not find name for "
                        "invocation: `%s`; available: [%s]",
                        called_name,
                        absl::StrJoin(module_->GetFunctionNames(), ", ")),
        file_table());
  }
  XLS_RETURN_IF_ERROR(accept_args().status());
  auto f = it->second;
  return (this->*f)(node);
}

/* static */ template <typename NodeT, typename ChanRef, typename ChanInt>
absl::StatusOr<ChanRef> FunctionConverter::IrValueToChannelRef(
    const IrValue& ir_value) {
  return absl::visit(
      Visitor{
          [](BValue b) -> absl::StatusOr<ChanRef> {
            Node* node = b.node();
            if (node->Is<NodeT>()) {
              NodeT* sce = node->As<NodeT>();
              return sce->channel_interface();
            }
            return absl::InternalError(absl::StrFormat(
                "Cannot convert IrValue node of type %s to ChannelRef",
                OpToString(node->op())));
          },
          [](CValue c) -> absl::StatusOr<ChanRef> {
            return absl::InvalidArgumentError("Unexpected CValue in IrValue.");
          },
          [](Channel* chan) -> absl::StatusOr<ChanRef> { return chan; },
          [](ChannelInterface* ci) -> absl::StatusOr<ChanRef> {
            if (ChanInt* sci = dynamic_cast<ChanInt*>(ci)) {
              return sci;
            }
            return absl::InvalidArgumentError(
                absl::Substitute("Unexpected ChannelInterface in IrValue: `$0`",
                                 ci->ToString()));
          },
          [](ChannelArray* chan) -> absl::StatusOr<ChanRef> {
            return absl::InvalidArgumentError(
                "Unexpected ChannelArray in IrValue.");
          },
          [](ProcDefInstance* proc) -> absl::StatusOr<ChanRef> {
            return absl::InvalidArgumentError(
                "Unexpected proc instance in IrValue.");
          },
          [](xls::StateElement* se) -> absl::StatusOr<ChanRef> {
            return absl::InvalidArgumentError(
                "Unexpected StateElement in IrValue.");
          },
      },
      ir_value);
}

absl::StatusOr<SendChannelRef> FunctionConverter::IrValueToSendChannelRef(
    const IrValue& ir_value) {
  XLS_ASSIGN_OR_RETURN(SendChannelRef channel_ref,
                       (IrValueToChannelRef<SendChannelEnd, SendChannelRef,
                                            SendChannelInterface>(ir_value)));
  if (options_.lower_to_proc_scoped_channels &&
      std::holds_alternative<Channel*>(channel_ref)) {
    // Go back from the channel to the channel interface
    XLS_ASSIGN_OR_RETURN(ChannelInterface * ci,
                         ChannelToInterface(std::get<Channel*>(channel_ref),
                                            ChannelDirection::kOut));
    return dynamic_cast<SendChannelInterface*>(ci);
  }
  return channel_ref;
}

absl::StatusOr<ReceiveChannelRef> FunctionConverter::IrValueToReceiveChannelRef(
    const IrValue& ir_value) {
  XLS_ASSIGN_OR_RETURN(
      ReceiveChannelRef channel_ref,
      (IrValueToChannelRef<RecvChannelEnd, ReceiveChannelRef,
                           ReceiveChannelInterface>(ir_value)));
  if (options_.lower_to_proc_scoped_channels &&
      std::holds_alternative<Channel*>(channel_ref)) {
    // Go back from the channel to the channel interface
    XLS_ASSIGN_OR_RETURN(ChannelInterface * ci,
                         ChannelToInterface(std::get<Channel*>(channel_ref),
                                            ChannelDirection::kIn));
    return dynamic_cast<ReceiveChannelInterface*>(ci);
  }
  return channel_ref;
}

absl::StatusOr<ChannelInterface*> FunctionConverter::ChannelToInterface(
    Channel* channel, ChannelDirection direction) {
  XLS_RET_CHECK(options_.lower_to_proc_scoped_channels)
      << "Should not call ChannelToInterface if not lowering to proc-scoped "
         "channels";
  XLS_RET_CHECK_NE(channel, nullptr) << "channel cannot be null";
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());
  XLS_RET_CHECK_NE(builder_ptr, nullptr)
      << "Channel nodes should only be encountered during Proc conversion; "
         "we seem to be in function conversion.";
  if (direction == ChannelDirection::kIn) {
    BReceiveChannel rcv =
        builder_ptr->GetReceiveChannelInterface(channel->name());
    XLS_RETURN_IF_ERROR(builder_ptr->GetError());
    return rcv.channel_interface();
  }
  BSendChannel snd = builder_ptr->GetSendChannelInterface(channel->name());
  XLS_RETURN_IF_ERROR(builder_ptr->GetError());
  return snd.channel_interface();
}

absl::StatusOr<ChannelInterface*> FunctionConverter::IrValueToChannelInterface(
    const IrValue& ir_value, ChannelDirection direction) {
  if (direction == ChannelDirection::kIn) {
    XLS_ASSIGN_OR_RETURN(ReceiveChannelRef ref,
                         IrValueToReceiveChannelRef(ir_value));
    XLS_RET_CHECK(std::holds_alternative<ReceiveChannelInterface*>(ref));
    return std::get<ReceiveChannelInterface*>(ref);
  }
  XLS_ASSIGN_OR_RETURN(SendChannelRef ref, IrValueToSendChannelRef(ir_value));
  XLS_RET_CHECK(std::holds_alternative<SendChannelInterface*>(ref));
  return std::get<SendChannelInterface*>(ref);
}

/* static */ absl::Status FunctionConverter::CheckValueIsChannel(
    const IrValue& ir_value) {
  // Allow a send or receive in the BValue
  if (std::holds_alternative<BValue>(ir_value)) {
    BValue bvalue = std::get<BValue>(ir_value);
    if (!bvalue.node()->OpIn({Op::kSendChannelEnd, Op::kRecvChannelEnd})) {
      return absl::InternalError(absl::StrFormat(
          "Expected BValue with ChannelEnd, got node of type %s",
          OpToString(bvalue.node()->op())));
    }
    return absl::OkStatus();
  }
  if (std::holds_alternative<Channel*>(ir_value) ||
      std::holds_alternative<ChannelInterface*>(ir_value)) {
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError("Expected Channel, got BValue or CValue.");
}

bool InForLoop(const AstNode* node) {
  const AstNode* parent = node->parent();
  while (parent != nullptr) {
    if (parent->kind() == AstNodeKind::kFor) {
      return true;
    }
    parent = parent->parent();
  }

  return false;
}

absl::Status FunctionConverter::ValidateProcState(std::string_view kind,
                                                  const AstNode* node) const {
  if (InForLoop(node)) {
    return absl::UnimplementedError(absl::StrFormat(
        "Accessing proc member in non-unrolled loop is unsupported: %s",
        node->ToString()));
  }
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());
  XLS_RET_CHECK_NE(builder_ptr, nullptr)
      << kind
      << " statements should only be inside procs; we seem to be in a "
         "function.";
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinSend(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("send", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* payload = node->args()[2];

  XLS_RETURN_IF_ERROR(Visit(token));
  XLS_RETURN_IF_ERROR(Visit(channel));
  XLS_RETURN_IF_ERROR(Visit(payload));
  IrValue channel_ir_value = node_to_ir_[channel];
  XLS_RETURN_IF_ERROR(CheckValueIsChannel(channel_ir_value));

  XLS_ASSIGN_OR_RETURN(BValue token_value, Use(token));
  XLS_ASSIGN_OR_RETURN(SendChannelRef channel_ref,
                       IrValueToSendChannelRef(channel_ir_value));
  XLS_ASSIGN_OR_RETURN(BValue payload_value, Use(payload));

  BValue result;
  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    result = builder_ptr->SendIf(
        BSendChannelRef(channel_ref), token_value,
        implicit_token_data_->create_control_predicate(), payload_value);
  } else {
    result = builder_ptr->Send(BSendChannelRef(channel_ref), token_value,
                               payload_value);
  }
  node_to_ir_[node] = result;
  tokens_.push_back(result);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinSendIf(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("send", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* predicate = node->args()[2];
  Expr* payload = node->args()[3];

  XLS_RETURN_IF_ERROR(Visit(token));
  XLS_RETURN_IF_ERROR(Visit(channel));
  IrValue channel_ir_value = node_to_ir_[channel];
  XLS_RETURN_IF_ERROR(CheckValueIsChannel(channel_ir_value));
  XLS_RETURN_IF_ERROR(Visit(predicate));
  XLS_RETURN_IF_ERROR(Visit(payload));

  XLS_ASSIGN_OR_RETURN(BValue token_value, Use(token));
  XLS_ASSIGN_OR_RETURN(SendChannelRef channel_ref,
                       IrValueToSendChannelRef(channel_ir_value));
  XLS_ASSIGN_OR_RETURN(BValue predicate_value, Use(predicate));
  XLS_ASSIGN_OR_RETURN(BValue payload_value, Use(payload));

  BValue result;
  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    result = builder_ptr->SendIf(
        BSendChannelRef(channel_ref), token_value,
        builder_ptr->And({implicit_token_data_->create_control_predicate(),
                          predicate_value}),
        payload_value);
  } else {
    result = builder_ptr->SendIf(BSendChannelRef(channel_ref), token_value,
                                 predicate_value, payload_value);
  }
  node_to_ir_[node] = result;
  tokens_.push_back(result);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleRange(const Range* node) {
  // Range must be constexpr, since it implicitly defines a structural type
  // (array of N elements).
  auto maybe_type = current_type_info_->GetItem(node);
  XLS_RET_CHECK(maybe_type.has_value());
  auto* array_type = dynamic_cast<ArrayType*>(maybe_type.value());
  if (array_type == nullptr || !IsBitsLike(array_type->element_type())) {
    return absl::InvalidArgumentError(
        "Range expressions must resolve to array-of-bits type.");
  }

  XLS_ASSIGN_OR_RETURN(RangeData range_data, GetRangeData(node));
  std::vector<Value> elements;
  Bits value = std::move(range_data.start_value);
  for (int64_t i = 0; i < range_data.trip_count; ++i) {
    elements.emplace_back(value);
    value = bits_ops::Increment(std::move(value));
  }

  XLS_ASSIGN_OR_RETURN(Value array, Value::Array(elements));
  DefConst(node, array);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinRecv(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("recv", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];

  XLS_RETURN_IF_ERROR(Visit(token));
  XLS_RETURN_IF_ERROR(Visit(channel));
  IrValue channel_ir_value = node_to_ir_[channel];
  XLS_RETURN_IF_ERROR(CheckValueIsChannel(channel_ir_value));

  XLS_ASSIGN_OR_RETURN(ReceiveChannelRef channel_ref,
                       IrValueToReceiveChannelRef(channel_ir_value));
  XLS_ASSIGN_OR_RETURN(BValue token_value, Use(token));
  BValue value;
  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    value = builder_ptr->ReceiveIf(
        BReceiveChannelRef(channel_ref), token_value,
        implicit_token_data_->create_control_predicate());
  } else {
    value = builder_ptr->Receive(BReceiveChannelRef(channel_ref), token_value);
  }
  BValue new_token_value = builder_ptr->TupleIndex(value, 0);
  tokens_.push_back(new_token_value);
  node_to_ir_[node] = value;
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinRecvNonBlocking(
    const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("recv_non_blocking", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* default_expr = node->args()[2];

  XLS_RETURN_IF_ERROR(Visit(token));
  XLS_RETURN_IF_ERROR(Visit(channel));
  IrValue channel_ir_value = node_to_ir_[channel];
  XLS_RETURN_IF_ERROR(CheckValueIsChannel(channel_ir_value));
  XLS_RETURN_IF_ERROR(Visit(default_expr));

  XLS_ASSIGN_OR_RETURN(BValue token_value, Use(token));
  XLS_ASSIGN_OR_RETURN(ReceiveChannelRef channel_ref,
                       IrValueToReceiveChannelRef(channel_ir_value));
  XLS_ASSIGN_OR_RETURN(BValue default_value, Use(default_expr));

  BValue recv;
  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    recv = builder_ptr->ReceiveIfNonBlocking(
        BReceiveChannelRef(channel_ref), token_value,
        implicit_token_data_->create_control_predicate());
  } else {
    recv = builder_ptr->ReceiveNonBlocking(BReceiveChannelRef(channel_ref),
                                           token_value);
  }
  BValue new_token_value = builder_ptr->TupleIndex(recv, 0);
  BValue received_value = builder_ptr->TupleIndex(recv, 1);
  BValue receive_activated = builder_ptr->TupleIndex(recv, 2);

  // IR non-blocking receive has a default value of zero. Mux in the
  // default_value specified in DSLX.
  BValue value =
      builder_ptr->Select(receive_activated, {default_value, received_value});
  BValue repackaged_result =
      builder_ptr->Tuple({new_token_value, value, receive_activated});

  tokens_.push_back(new_token_value);
  node_to_ir_[node] = repackaged_result;

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinRecvIf(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("recv_if", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* predicate = node->args()[2];
  Expr* default_expr = node->args()[3];

  XLS_RETURN_IF_ERROR(Visit(token));
  XLS_RETURN_IF_ERROR(Visit(channel));
  IrValue channel_ir_value = node_to_ir_[channel];
  XLS_RETURN_IF_ERROR(CheckValueIsChannel(channel_ir_value));
  XLS_RETURN_IF_ERROR(Visit(predicate));
  XLS_RETURN_IF_ERROR(Visit(default_expr));

  XLS_ASSIGN_OR_RETURN(BValue token_value, Use(token));
  XLS_ASSIGN_OR_RETURN(ReceiveChannelRef channel_ref,
                       IrValueToReceiveChannelRef(channel_ir_value));
  XLS_ASSIGN_OR_RETURN(BValue predicate_value, Use(predicate));
  XLS_ASSIGN_OR_RETURN(BValue default_value, Use(default_expr));

  BValue recv;
  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    recv = builder_ptr->ReceiveIf(
        BReceiveChannelRef(channel_ref), token_value,
        builder_ptr->And({implicit_token_data_->create_control_predicate(),
                          predicate_value}));
  } else {
    recv = builder_ptr->ReceiveIf(BReceiveChannelRef(channel_ref), token_value,
                                  predicate_value);
  }
  BValue new_token_value = builder_ptr->TupleIndex(recv, 0);
  BValue received_value = builder_ptr->TupleIndex(recv, 1);

  // IR receive-if has a default value of zero. Mux in the
  // default_value specified in DSLX.
  BValue value =
      builder_ptr->Select(predicate_value, {default_value, received_value});
  BValue repackaged_result = builder_ptr->Tuple({new_token_value, value});

  tokens_.push_back(new_token_value);
  node_to_ir_[node] = repackaged_result;
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinRecvIfNonBlocking(
    const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("recv_if_non_blocking", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* predicate = node->args()[2];
  Expr* default_expr = node->args()[3];

  XLS_RETURN_IF_ERROR(Visit(token));
  XLS_RETURN_IF_ERROR(Visit(channel));
  IrValue channel_ir_value = node_to_ir_[channel];
  XLS_RETURN_IF_ERROR(CheckValueIsChannel(channel_ir_value));
  XLS_RETURN_IF_ERROR(Visit(predicate));
  XLS_RETURN_IF_ERROR(Visit(default_expr));

  XLS_ASSIGN_OR_RETURN(BValue token_value, Use(token));
  XLS_ASSIGN_OR_RETURN(ReceiveChannelRef channel_ref,
                       IrValueToReceiveChannelRef(channel_ir_value));
  XLS_ASSIGN_OR_RETURN(BValue predicate_value, Use(predicate));
  XLS_ASSIGN_OR_RETURN(BValue default_value, Use(default_expr));

  BValue recv;
  if (implicit_token_data_.has_value()) {
    XLS_RET_CHECK(implicit_token_data_->create_control_predicate != nullptr);
    recv = builder_ptr->ReceiveIfNonBlocking(
        BReceiveChannelRef(channel_ref), token_value,
        builder_ptr->And({implicit_token_data_->create_control_predicate(),
                          predicate_value}));
  } else {
    recv = builder_ptr->ReceiveIfNonBlocking(BReceiveChannelRef(channel_ref),
                                             token_value, predicate_value);
  }
  BValue new_token_value = builder_ptr->TupleIndex(recv, 0);
  BValue received_value = builder_ptr->TupleIndex(recv, 1);
  BValue receive_activated = builder_ptr->TupleIndex(recv, 2);

  // IR non-blocking receive-if has a default value of zero. Mux in the
  // default_value specified in DSLX.
  BValue value =
      builder_ptr->Select(receive_activated, {default_value, received_value});
  BValue repackaged_result =
      builder_ptr->Tuple({new_token_value, value, receive_activated});

  tokens_.push_back(new_token_value);
  node_to_ir_[node] = repackaged_result;
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinJoin(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("Join", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  std::vector<BValue> ir_tokens;
  ir_tokens.reserve(node->args().size());
  for (Expr* token : node->args()) {
    XLS_RETURN_IF_ERROR(Visit(token));
    XLS_ASSIGN_OR_RETURN(BValue ir_token, Use(token));
    ir_tokens.push_back(ir_token);
  }
  BValue value = builder_ptr->AfterAll(ir_tokens);
  node_to_ir_[node] = value;
  tokens_.push_back(value);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinToken(const Invocation* node) {
  XLS_RETURN_IF_ERROR(ValidateProcState("Token", node));
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());

  BValue value = builder_ptr->Literal(Value::Token());
  node_to_ir_[node] = value;
  tokens_.push_back(value);
  return absl::OkStatus();
}

absl::Status FunctionConverter::AddImplicitTokenParams() {
  XLS_RET_CHECK(!implicit_token_data_.has_value());
  implicit_token_data_.emplace();
  implicit_token_data_->entry_token =
      function_builder_->Param("__token", package()->GetTokenType());
  implicit_token_data_->activated =
      function_builder_->Param("__activated", package()->GetBitsType(1));
  implicit_token_data_->create_control_predicate = [&]() -> BValue {
    // At the start we're unconditionally executing, so the control predicate
    // is whether this function has been activated at all.
    return implicit_token_data_->activated;
  };
  XLS_RET_CHECK(function_proto_);

  auto* tok_param = function_proto_.value()->add_parameters();
  tok_param->set_name("__token");
  *tok_param->mutable_type() = package()->GetTokenType()->ToProto();
  auto* act_param = function_proto_.value()->add_parameters();
  act_param->set_name("__activated");
  *act_param->mutable_type() = package()->GetBitsType(1)->ToProto();

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleFunction(
    Function* node, TypeInfo* type_info, const ParametricEnv& parametric_env) {
  XLS_RET_CHECK_NE(type_info, nullptr);
  XLS_RET_CHECK_NE(node, nullptr);
  Function& f = *node;

  VLOG(5) << "HandleFunction: " << f.ToString();

  warned_skipped_auto_covers_ = false;

  SetParametricEnv(parametric_env);

  ScopedTypeInfoSwap stis(this, type_info);

  std::string scope = f.impl().has_value()
                          ? ToAstNode((*f.impl())->struct_ref())->ToString()
                          : "";
  // We use a function builder for the duration of converting this AST Function.
  const bool requires_implicit_token = GetRequiresImplicitToken(node);
  XLS_ASSIGN_OR_RETURN(
      std::string mangled_name,
      MangleDslxName(module_->name(), f.identifier(),
                     requires_implicit_token ? CallingConvention::kImplicitToken
                                             : CallingConvention::kTypical,
                     f.GetFreeParametricKeySet(), parametric_env, scope));
  auto ir_builder =
      std::make_unique<FunctionBuilder>(mangled_name, package(), true);

  auto* ir_builder_ptr = ir_builder.get();
  SetFunctionBuilder(std::move(ir_builder));
  // Function is a top entity.
  if (is_top_ && !requires_implicit_token) {
    XLS_RETURN_IF_ERROR(ir_builder_ptr->SetAsTop());
  }

  VLOG(6) << "Function " << f.identifier() << " requires_implicit_token? "
          << (requires_implicit_token ? "true" : "false");
  if (requires_implicit_token) {
    XLS_RETURN_IF_ERROR(AddImplicitTokenParams());
    XLS_RET_CHECK(implicit_token_data_.has_value());
  }

  for (Param* param : f.params()) {
    XLS_RETURN_IF_ERROR(Visit(param));
  }

  // Replace const values known here with their values in FFI template to
  // pass down templates with less variables.
  FfiPartialValueSubstituteHelper const_prefill(f.extern_verilog_module());

  // Populate IR values for the parametric bindings. If the function is in an
  // impl, this includes both the function's own parametric bindings and those
  // of its struct.
  XLS_ASSIGN_OR_RETURN(
      std::vector<ParametricBinding*> parametric_bindings,
      GetFunctionAndStructParametricBindings(*import_data_, f));
  for (ParametricBinding* parametric_binding : parametric_bindings) {
    VLOG(5) << "Resolving parametric binding: "
            << parametric_binding->ToString();

    if (!parametric_binding->type_annotation()
             ->IsAnnotation<GenericTypeAnnotation>()) {
      std::optional<InterpValue> parametric_value =
          GetParametricBinding(parametric_binding->identifier());
      XLS_RET_CHECK(parametric_value.has_value());
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> parametric_type,
                           ResolveType(parametric_binding->name_def()));
      XLS_RET_CHECK(!parametric_type->IsMeta());
      XLS_ASSIGN_OR_RETURN(TypeDim parametric_width_ctd,
                           parametric_type->GetTotalBitCount());

      XLS_ASSIGN_OR_RETURN(Value param_value, parametric_value->ConvertToIr());
      const CValue evaluated = DefConst(parametric_binding, param_value);
      const_prefill.SetNamedValue(parametric_binding->name_def()->identifier(),
                                  evaluated.ir_value);
      XLS_RETURN_IF_ERROR(
          DefAlias(parametric_binding, /*to=*/parametric_binding->name_def()));
    }
  }

  // If there is foreign function data, all constant values are replaced now.
  ir_builder_ptr->SetForeignFunctionData(const_prefill.GetUpdatedFfiData());

  VLOG(5) << absl::StreamFormat(
      "FunctionBuilder %p function `%s` has %d constant deps", ir_builder_ptr,
      f.identifier(), constant_deps_.size());
  for (ConstantDef* dep : constant_deps_) {
    VLOG(5) << "Visiting constant dep: " << dep->ToString();

    // The constant dep may be from a different module than the module for the
    // function we're currently converting.
    XLS_RETURN_IF_ERROR(Visit(dep));
  }

  VLOG(5) << "body: " << f.body()->ToString();
  XLS_RETURN_IF_ERROR(Visit(f.body()));

  XLS_ASSIGN_OR_RETURN(BValue return_value, Use(f.body()));

  if (requires_implicit_token) {
    // Now join all the assertion tokens together to make the output token.
    // This set may be empty if "emit_assert" is false.
    BValue join_token =
        function_builder_->AfterAll(implicit_token_data_->control_tokens);
    std::vector<BValue> elements = {join_token, return_value};
    return_value = function_builder_->Tuple(elements);
  }

  XLS_ASSIGN_OR_RETURN(xls::Function * ir_fn,
                       ir_builder_ptr->BuildWithReturnValue(return_value));
  XLS_RET_CHECK(function_proto_);
  *function_proto_.value()->mutable_result_type() =
      return_value.GetType()->ToProto();
  XLS_ASSIGN_OR_RETURN(std::optional<std::string> sv_type,
                       current_type_info_->FindSvType(f.return_type()));
  if (sv_type) {
    *function_proto_.value()->mutable_sv_result_type() = *sv_type;
  }
  VLOG(5) << "Built function: " << ir_fn->name();
  XLS_RETURN_IF_ERROR(VerifyFunction(ir_fn));

  XLS_ASSIGN_OR_RETURN(std::optional<AttributeData> fuzz_test_attr,
                       LowerFuzzTestDomains(node));
  if (fuzz_test_attr.has_value()) {
    ir_fn->AddAttribute(std::move(*fuzz_test_attr));
  }

  // If it's a public fallible function, or it's the entry function for the
  // package, we make a wrapper so that the external world (e.g. JIT, verilog
  // module) doesn't need to take implicit token arguments.
  //
  // Implementation note regarding parametric functions: *if* we wrapped those
  // to be exposed, we'd be wrapping up all the (implicitly instantiated based
  // on usage) concrete IR conversions (with the instantiation args mangled into
  // the name). Those don't seem like very public symbols with respect to the
  // outside world, since they're driven and named by DSL instantiation, so we
  // forgo exposing them here.
  if (requires_implicit_token && (node->is_public() || is_top_) &&
      !node->IsParametric() && !node->IsFunctionOnParametricStruct()) {
    XLS_ASSIGN_OR_RETURN(
        xls::Function * wrapper,
        EmitImplicitTokenEntryWrapper(ir_fn, node, is_top_,
                                      &package_data_.conversion_info->interface,
                                      **function_proto_));
    package_data_.wrappers.insert(wrapper);
  }
  function_proto_.reset();

  package_data_.ir_to_dslx[ir_fn] = node;
  return absl::OkStatus();
}

absl::StatusOr<std::optional<AttributeData>>
FunctionConverter::LowerFuzzTestDomains(Function* node) {
  FuzzTestConverter converter(current_type_info_, import_data_);
  return converter.LowerFuzzTestDomains(node);
}

absl::Status FunctionConverter::HandleSpawn(const Spawn* node) {
  VLOG(5) << "HandleSpawn: " << node->ToString();
  if (!options_.lower_to_proc_scoped_channels) {
    return absl::OkStatus();
  }
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());
  if (builder_ptr == nullptr) {
    return absl::UnimplementedError(
        absl::StrFormat("IrConversionError: %s Functions cannot spawn procs.",
                        node->span().ToString(file_table())));
  }
  XLS_RETURN_IF_ERROR(ValidateProcState("spawn", node));
  if (current_fn_tag_ != FunctionTag::kProcConfig) {
    return absl::UnimplementedError(absl::StrFormat(
        "IrConversionError: %s Procs can only be spawned in a proc `config` "
        "method.",
        node->span().ToString(file_table())));
  }

  const Invocation* invocation = node->config();

  std::vector<ChannelInterface*> channel_args;
  channel_args.reserve(invocation->args().size());
  for (Expr* arg : invocation->args()) {
    XLS_RETURN_IF_ERROR(Visit(arg));
    std::optional<IrValue> arg_value_opt = GetNodeToIr(arg);
    XLS_RET_CHECK(arg_value_opt.has_value());
    IrValue arg_value = *arg_value_opt;
    XLS_ASSIGN_OR_RETURN(Type * type, current_type_info_->GetItemOrError(arg));
    if (std::holds_alternative<ChannelArray*>(arg_value)) {
      // Get all the channel interfaces of this array and
      // add them to the channel_args
      ChannelArray* channel_array = std::get<ChannelArray*>(arg_value);
      for (ChannelRef channel_ref : channel_array->channels()) {
        XLS_ASSIGN_OR_RETURN(
            ChannelInterface * channel_interface,
            absl::visit(
                Visitor{
                    [&](Channel* c) -> absl::StatusOr<ChannelInterface*> {
                      const ArrayType& array_type = type->AsArray();
                      const ChannelType& channel_type =
                          dynamic_cast<const ChannelType&>(
                              array_type.GetInnermostElementType()
                                  .element_type);
                      return ChannelToInterface(c, channel_type.direction());
                    },
                    [&](ChannelInterface* ci)
                        -> absl::StatusOr<ChannelInterface*> { return ci; }},
                channel_ref));
        channel_args.push_back(channel_interface);
      }
    } else {
      // Channel or ChannelInterface.
      ChannelType* channel_type = dynamic_cast<ChannelType*>(type);
      XLS_ASSIGN_OR_RETURN(
          ChannelInterface * channel_interface,
          IrValueToChannelInterface(arg_value, channel_type->direction()));
      channel_args.push_back(channel_interface);
    }
  }

  // Figure out the function and callee parametric env from this invocation:
  XLS_ASSIGN_OR_RETURN(const dslx::Function* callee,
                       current_type_info_->GetCallee(invocation));
  absl::optional_ref<const ParametricEnv> stored_callee_bindings =
      current_type_info_->GetInvocationCalleeBindings(invocation,
                                                      GetParametricEnv());
  const ParametricEnv& callee_bindings = stored_callee_bindings.has_value()
                                             ? *stored_callee_bindings
                                             : ParametricEnv{};
  const auto proc_it =
      package_data_.callee_to_ir_proc.find({callee, callee_bindings});
  XLS_RET_CHECK(proc_it != package_data_.callee_to_ir_proc.end())
      << "Expected to have an IR proc for " << invocation->ToString() << " at "
      << invocation->span().start().ToStringNoFile() << " with bindings "
      << callee_bindings.ToString();
  xls::Proc* spawned_proc = proc_it->second;

  xls::Proc* current_proc = builder_ptr->proc();
  // Give each proc_instantiation a unique name. Since this method may be called
  // multiple times per config method with the same uniquifier, this guarantees
  // uniqueness within a proc, but not across procs, which is acceptable.
  XLS_RETURN_IF_ERROR(
      current_proc
          ->AddProcInstantiation(
              name_uniquer_.GetSanitizedUniqueName(
                  absl::StrFormat("%s_inst", spawned_proc->name())),
              absl::MakeSpan(channel_args), spawned_proc)
          .status());
  // Spawn is an Invocation, which is an Instantiation, which is
  // technically an Expr, so it needs to have an Ir value in the map, even
  // though that value is never read.
  SetNodeToIr(node, BValue());

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleChannelDecl(const ChannelDecl* node) {
  VLOG(5) << "HandleChannelDecl: " << node->ToString();
  ProcBuilder* builder_ptr =
      dynamic_cast<ProcBuilder*>(function_builder_.get());
  if (builder_ptr == nullptr) {
    return IrConversionErrorStatus(
        node->span(),
        "Channels can only be declared in a proc `config` method.",
        file_table());
  }
  XLS_RETURN_IF_ERROR(ValidateProcState("chan", node));
  XLS_RET_CHECK(options_.lower_to_proc_scoped_channels)
      << "Should only call FunctionConverter::HandleChannelDecl when lowering "
         "to proc-scoped channels";
  if (current_fn_tag_ != FunctionTag::kProcConfig) {
    // Make sure this is only called from a proc config method.
    return IrConversionErrorStatus(
        node->span(),
        "Channels can only be declared in a proc `config` method.",
        file_table());
  }

  XLS_ASSIGN_OR_RETURN(ChannelOrArray channel_or_array,
                       channel_scope_->DefineChannelOrArray(node));
  std::visit(Visitor{[&](auto* c) { SetNodeToIr(node, c); }}, channel_or_array);
  return absl::OkStatus();
}

absl::Status FunctionConverter::InitProcDefBuilder(const ProcDef* proc_def,
                                                   const ParametricEnv& env) {
  absl::btree_set<std::string> parametric_keys;

  // Include parametric values in the mangled names of non-top procs only.
  if (!is_top_) {
    for (const ParametricBinding* binding : proc_def->parametric_bindings()) {
      parametric_keys.insert(binding->identifier());
    }
  }

  XLS_ASSIGN_OR_RETURN(
      std::string mangled_name,
      MangleDslxName(proc_def->owner()->name(), proc_def->identifier(),
                     CallingConvention::kProcNext, parametric_keys, env));
  auto unique_builder =
      std::make_unique<ProcBuilder>(NewStyleProc{}, mangled_name, package());
  ProcBuilder* builder = unique_builder.get();
  SetFunctionBuilder(std::move(unique_builder));
  if (is_top_) {
    XLS_RETURN_IF_ERROR(builder->SetAsTop());
  }

  // We make an implicit token in case any downstream functions need it; if it's
  // unused, it'll be optimized out later.
  BValue implicit_token =
      builder->Literal(Value::Token(), SourceInfo(), "__token");
  implicit_token_data_ = ImplicitTokenData{
      .entry_token = implicit_token,
      .activated = builder->Literal(Value::Bool(true)),
      .create_control_predicate =
          [this]() { return implicit_token_data_->activated; },
  };
  tokens_.push_back(implicit_token);

  SetParametricEnv(env);

  VLOG(3) << "Proc has " << constant_deps_.size() << " constant deps";
  for (ConstantDef* dep : constant_deps_) {
    VLOG(5) << "Visiting constant dep: " << dep->ToString();

    // The constant dep may be from a different module than the module for the
    // function we're currently converting.
    XLS_RETURN_IF_ERROR(Visit(dep));
  }

  return absl::OkStatus();
}

absl::StatusOr<ChannelArray*> FunctionConverter::GetChannelArrayForAttr(
    const Attr* attr) {
  XLS_RETURN_IF_ERROR(Visit(attr->lhs()));
  std::optional<IrValue> object = GetNodeToIr(attr->lhs());
  if (!object.has_value() ||
      !std::holds_alternative<ProcDefInstance*>(*object)) {
    return absl::InvalidArgumentError(
        absl::Substitute("Reference to channel or array in an object that is "
                         "not a proc instance: `$0`",
                         attr->ToString()));
  }

  XLS_RETURN_IF_ERROR(Visit(attr));
  std::optional<IrValue> attr_value = GetNodeToIr(attr);
  if (attr_value.has_value() &&
      std::holds_alternative<ChannelArray*>(*attr_value)) {
    return std::get<ChannelArray*>(*attr_value);
  }

  return absl::InvalidArgumentError(
      absl::Substitute("Not a channel or array: `$0`", attr->ToString()));
}

absl::Status FunctionConverter::DefineProcDefChannelOrArrayIfLocal(
    const ProcDef* proc_def, const InterpValue& value, const TypeInfo* ti) {
  if (channel_or_array_id_to_object_.contains(GetChannelOrArrayId(value))) {
    return absl::OkStatus();
  }

  const AstNode* definer = GetChannelOrArrayDefiner(value);
  if (definer == nullptr || definer->kind() != AstNodeKind::kChannelDecl) {
    return absl::OkStatus();
  }

  std::optional<const Function*> containing_fn = GetContainingFunction(definer);
  if (!containing_fn.has_value()) {
    return absl::OkStatus();
  }

  XLS_ASSIGN_OR_RETURN(std::optional<const ProcDef*> containing_proc,
                       GetProcConstructedByFunction(*containing_fn, ti));
  if (!containing_proc.has_value() || *containing_proc != proc_def) {
    return absl::OkStatus();
  }

  VLOG(5) << "Defining channel: " << value.ToString()
          << ", which is created locally in " << proc_def->identifier()
          << " and only used to construct sub-procs.";

  XLS_ASSIGN_OR_RETURN(const Type* channel_decl_type,
                       ti->GetItemOrError(definer));
  ChannelDirection direction = GetChannelOrArrayDirection(value);
  XLS_RET_CHECK(channel_decl_type->IsTuple());
  XLS_RET_CHECK_EQ(channel_decl_type->AsTuple().size(), 2);
  const Type& direction_type = channel_decl_type->AsTuple().GetMemberType(
      direction == ChannelDirection::kOut ? 0 : 1);
  absl::flat_hash_map<const ChannelDecl*, ChannelOrArray> channel_decls;
  return DefineProcDefChannelOrArray<ChannelDecl>(
      proc_def, absl::down_cast<const ChannelDecl*>(definer),
      /*name_def=*/std::nullopt, value, &direction_type, channel_decls);
}

namespace {

// Returns all leaf `ChannelReference` values from a `ChannelReference` or
// `ChannelArray` in the same index order produced by
// `ChannelScope::CreateAllArrayElementSuffixes()`.
std::vector<InterpValue> GetChannelArrayLeafReferencesInScopeOrder(
    const InterpValue& channel_or_array) {
  std::vector<InterpValue> current = {channel_or_array};
  while (!current.empty() && current.front().IsChannelArray()) {
    size_t dim_size = current.front().GetChannelArrayOrDie().elements().size();
    std::vector<InterpValue> next;
    next.reserve(dim_size * current.size());
    for (size_t element_index = 0; element_index < dim_size; ++element_index) {
      for (const InterpValue& item : current) {
        const auto& elements = item.GetChannelArrayOrDie().elements();
        CHECK_LT(element_index, elements.size());
        next.push_back(elements[element_index]);
      }
    }
    current = std::move(next);
  }
  return current;
}

// Flattens `channel_or_array` into `(leaf_channel_ref, index_suffix)` pairs
// in `leaves`, appending underscore-separated indices to `suffix` (e.g. `1_0`
// for `x[1][0]`).
void AppendChannelArrayLeavesWithSuffixes(
    const InterpValue& channel_or_array, std::string_view suffix,
    std::vector<std::pair<InterpValue, std::string>>& leaves) {
  if (!channel_or_array.IsChannelArray()) {
    leaves.push_back({channel_or_array, std::string(suffix)});
    return;
  }
  const std::vector<InterpValue>& elements =
      channel_or_array.GetChannelArrayOrDie().elements();
  for (size_t i = 0; i < elements.size(); ++i) {
    AppendChannelArrayLeavesWithSuffixes(
        elements[i],
        suffix.empty() ? absl::StrCat(i)
                       : absl::StrCat(suffix, kBetweenDimsSeparator, i),
        leaves);
  }
}

}  // namespace

void FunctionConverter::PopulateChannelOrArrayIdToObject(
    const InterpValue& value, const ChannelOrArray& channel_or_array) {
  channel_or_array_id_to_object_[GetChannelOrArrayId(value)] = channel_or_array;
  if (!std::holds_alternative<ChannelArray*>(channel_or_array)) {
    return;
  }

  ChannelArray* array = std::get<ChannelArray*>(channel_or_array);
  std::vector<InterpValue> leaves =
      GetChannelArrayLeafReferencesInScopeOrder(value);
  if (leaves.size() == array->channels().size()) {
    for (int i = 0; i < leaves.size(); ++i) {
      channel_or_array_id_to_object_
          [*leaves[i].GetChannelReferenceOrDie().GetChannelId()] =
              absl::ConvertVariantTo<ChannelOrArray>(array->channels()[i]);
    }
  }
}

void FunctionConverter::ComputeElementChannelNames(
    const ProcDef* proc_def,
    const InterpValue::ProcInitializer& canonical_initializer,
    absl::Span<const InterpValue> spawnees) {
  element_channel_names_.clear();
  const ChannelManager& manager = current_type_info_->channel_manager();
  auto add_array = [&](const InterpValue& array,
                       std::optional<std::string_view> own_member) {
    std::vector<std::pair<InterpValue, std::string>> elements;
    AppendChannelArrayLeavesWithSuffixes(array, /*suffix=*/"", elements);
    absl::flat_hash_map<std::string_view, int64_t> name_counts;
    bool any_named_channel = false;
    for (const auto& [element, suffix] : elements) {
      if (absl::optional_ref<const IoObjectName> name =
              manager.GetName(proc_def, element);
          name.has_value()) {
        ++name_counts[name->name];
      }
      std::optional<const ImplicitChannelDecl*> decl =
          manager.GetImplicitChannelDecl(proc_def, element);
      any_named_channel |= decl.has_value() && (*decl)->name.has_value();
    }
    for (const auto& [element, suffix] : elements) {
      const int64_t id = GetChannelOrArrayId(element);
      if (absl::optional_ref<const IoObjectName> name =
              manager.GetName(proc_def, element);
          name.has_value()) {
        if (name_counts[name->name] > 1) {
          // Shared `set_name`: append index suffix (e.g. `feed__0`, `feed__1`).
          element_channel_names_[id] = ElementChannelName{
              .name = absl::StrCat(name->name, kNameAndDimsSeparator, suffix),
              .shared_by_array_id = GetChannelOrArrayId(array)};
        } else {
          // Unique `set_name`: use as-is (e.g. `x`).
          element_channel_names_[id] = ElementChannelName{.name = name->name};
        }
      } else if (own_member.has_value() && any_named_channel) {
        // Unnamed element in a partly-named own array:
        // `<own_member>__<indices>`.
        element_channel_names_[id] = ElementChannelName{
            .name = absl::StrCat(*own_member, kNameAndDimsSeparator, suffix)};
      }
    }
  };
  for (int64_t i = 0; i < canonical_initializer.members().size(); ++i) {
    if (canonical_initializer.members()[i].IsChannelArray()) {
      add_array(canonical_initializer.members()[i],
                proc_def->members()[i]->name());
    }
  }
  for (const InterpValue& spawnee : spawnees) {
    for (const InterpValue& member :
         spawnee.GetProcInitializerOrDie().members()) {
      if (member.IsChannelArray()) {
        add_array(member, std::nullopt);
      }
    }
  }
}

const FunctionConverter::ElementChannelName*
FunctionConverter::FindElementChannelName(
    const ImplicitChannelDecl& decl) const {
  const ChannelManager& manager = current_type_info_->channel_manager();
  const ElementChannelName* result = nullptr;
  for (const InterpValue& end : {decl.out_end, decl.in_end}) {
    if (decl.name.has_value() &&
        !manager.GetName(decl.caller, end).has_value()) {
      continue;
    }
    if (auto it = element_channel_names_.find(GetChannelOrArrayId(end));
        it != element_channel_names_.end()) {
      if (it->second.shared_by_array_id.has_value()) {
        return &it->second;
      }
      if (result == nullptr) {
        result = &it->second;
      }
    }
  }
  return result;
}

absl::StatusOr<Channel*> FunctionConverter::GetOrDefineImplicitChannel(
    const ImplicitChannelDecl& decl, const StructMemberNode* member,
    const TypeInfo* type_info) {
  if (auto it = channel_or_array_id_to_object_.find(
          GetChannelOrArrayId(decl.out_end));
      it != channel_or_array_id_to_object_.end()) {
    XLS_RET_CHECK(std::holds_alternative<Channel*>(it->second));
    return std::get<Channel*>(it->second);
  }
  const ElementChannelName* element_name = FindElementChannelName(decl);
  std::string_view name =
      element_name != nullptr
          ? std::string_view(element_name->name)
          : (decl.name.has_value() ? std::string_view(decl.name->name)
                                   : decl.GetNamedMember()->name());
  XLS_ASSIGN_OR_RETURN(std::string base_channel_name,
                       channel_scope_->CreateUniqueBaseChannelName(
                           name, /*is_reserved_name=*/decl.name.has_value()));
  XLS_ASSIGN_OR_RETURN(Channel * channel,
                       channel_scope_->DefineImplicitChannel(
                           base_channel_name, member, type_info));
  for (const InterpValue& end : {decl.out_end, decl.in_end}) {
    PopulateChannelOrArrayIdToObject(end, channel);
  }
  return channel;
}

template <typename NodeType>
absl::Status FunctionConverter::DefineProcDefChannelOrArray(
    const ProcDef* proc_def, const NodeType* node,
    std::optional<const NameDef*> name_def, const InterpValue& value,
    const Type* type,
    absl::flat_hash_map<const ChannelDecl*, ChannelOrArray>& channel_decls) {
  std::optional<ChannelStrictness> strictness = std::nullopt;
  std::optional<FlowControl> flow_control = std::nullopt;
  if (const auto* struct_member_node =
          dynamic_cast<const StructMemberNode*>(node)) {
    strictness = struct_member_node->GetChannelStrictness();
    flow_control = struct_member_node->GetChannelFlowControl();
  }

  const AstNode* definer = GetChannelOrArrayDefiner(value);
  XLS_RET_CHECK(definer != nullptr);

  if (definer->kind() == AstNodeKind::kChannelDecl) {
    VLOG(5) << "Generating owned channel for: " << definer->ToString();
    const auto* channel_decl = absl::down_cast<const ChannelDecl*>(definer);
    auto it = channel_decls.find(channel_decl);
    if (it == channel_decls.end()) {
      XLS_ASSIGN_OR_RETURN(ChannelOrArray channel_or_array,
                           channel_scope_->DefineChannelOrArray(channel_decl));
      it = channel_decls.emplace(channel_decl, channel_or_array).first;
      IrValue ir_value = absl::ConvertVariantTo<IrValue>(channel_or_array);
      VLOG(10) << "Populating channel for " << value.ToString() << " in conv "
               << std::hex << (uint64_t)this;
      SetNodeToIr(channel_decl, ir_value);

      XLS_ASSIGN_OR_RETURN(InterpValue full_decl_tuple,
                           current_type_info_->GetConstExpr(channel_decl));
      XLS_RET_CHECK(full_decl_tuple.IsTuple());
      const std::vector<InterpValue> ends = full_decl_tuple.GetValuesOrDie();
      for (int i = 0; i < ends.size(); i++) {
        PopulateChannelOrArrayIdToObject(ends[i], channel_or_array);
      }
    }

    SetNodeToChannelOrArray(node, it->second);

    if (name_def.has_value()) {
      SetNodeToChannelOrArray(*name_def, it->second);
    }
    return absl::OkStatus();
  }

  XLS_RET_CHECK(definer->kind() == AstNodeKind::kParam ||
                definer->kind() == AstNodeKind::kStructMember);
  VLOG(5) << "Generating channel interface: " << definer->ToString()
          << " with reference " << value.ToString();

  ChannelOrArray channel_or_array;
  if (!GetChannelLikeDirection(*type).has_value()) {
    return absl::InvalidArgumentError(
        absl::Substitute("Unsupported type for channel or array $0: $1",
                         definer->ToString(), type->ToString()));
  }

  VLOG(10) << "Definer " << definer->ToString() << " has type "
           << type->ToString();
  const NameDef* definer_name_def = nullptr;
  std::variant<const Param*, const StructMemberNode*> param_or_member;
  if (definer->kind() == AstNodeKind::kParam) {
    const auto* param = absl::down_cast<const Param*>(definer);
    param_or_member = param;
    definer_name_def = param->name_def();
  } else {
    const auto* member = absl::down_cast<const StructMemberNode*>(definer);
    param_or_member = member;
    definer_name_def = member->name_def();
  }
  // A Source or Sink member bound by `proc_def` lowers to a channel owned by
  // `proc_def`; any other channel or array is an interface of `proc_def`.
  std::optional<ChannelOrArray> bound_channel_or_array;
  if (definer->kind() == AstNodeKind::kStructMember) {
    XLS_ASSIGN_OR_RETURN(
        bound_channel_or_array,
        DefineBoundProcDefMember(
            proc_def, std::get<const StructMemberNode*>(param_or_member),
            value));
  }
  if (bound_channel_or_array.has_value()) {
    channel_or_array = *bound_channel_or_array;
  } else {
    const bool is_member = definer->kind() == AstNodeKind::kStructMember;
    const ChannelManager& channel_manager =
        current_type_info_->channel_manager();
    // A name given to an element of a member array that `proc_def` doesn't
    // bind names that element's port. The other elements keep their default
    // names.
    absl::flat_hash_map<std::string, std::string> element_port_names;
    if (is_member && value.IsChannelArray()) {
      std::vector<std::pair<InterpValue, std::string>> elements;
      AppendChannelArrayLeavesWithSuffixes(value, /*suffix=*/"", elements);
      for (const auto& [element, suffix] : elements) {
        auto it = element_channel_names_.find(GetChannelOrArrayId(element));
        if (it == element_channel_names_.end()) {
          continue;
        }
        XLS_ASSIGN_OR_RETURN(std::string base_channel_name,
                             channel_scope_->CreateUniqueBaseChannelName(
                                 it->second.name, /*is_reserved_name=*/true));
        element_port_names.emplace(suffix, std::move(base_channel_name));
      }
    }
    // A name given to a member that `proc_def` doesn't bind names its port.
    // Its name was reserved up front in `InitProcDefChannels`.
    const absl::optional_ref<const IoObjectName> port_name =
        is_member && !value.IsChannelArray()
            ? channel_manager.GetName(proc_def, value)
            : std::nullopt;
    XLS_ASSIGN_OR_RETURN(
        channel_or_array,
        channel_scope_->DefineBoundaryChannelOrArray(
            param_or_member, current_type_info_,
            ChannelOptions{.strictness = strictness,
                           .flow_control = flow_control},
            port_name.has_value()
                ? std::optional<std::string_view>(port_name->name)
                : std::nullopt,
            element_port_names));
  }
  SetNodeToChannelOrArray(node, channel_or_array);

  if (name_def.has_value()) {
    SetNodeToChannelOrArray(*name_def, channel_or_array);
  }
  VLOG(10) << "Populating channel for " << value.ToString() << " in conv "
           << std::hex << (uint64_t)this;
  PopulateChannelOrArrayIdToObject(value, channel_or_array);
  XLS_RETURN_IF_ERROR(channel_scope_->AssociateWithExistingChannelOrArray(
      *proc_id_, definer_name_def, channel_or_array));
  return absl::OkStatus();
}

absl::StatusOr<std::optional<ChannelOrArray>>
FunctionConverter::DefineBoundProcDefMember(const ProcDef* proc_def,
                                            const StructMemberNode* member,
                                            const InterpValue& value) {
  std::vector<InterpValue> channel_refs =
      GetChannelArrayLeafReferencesInScopeOrder(value);
  std::vector<const ImplicitChannelDecl*> implicit_decls;
  for (const InterpValue& channel_ref : channel_refs) {
    std::optional<const ImplicitChannelDecl*> implicit_decl =
        current_type_info_->channel_manager().GetImplicitChannelDecl(
            proc_def, channel_ref);
    if (implicit_decl.has_value()) {
      implicit_decls.push_back(*implicit_decl);
    }
  }
  if (implicit_decls.empty()) {
    return std::nullopt;
  }
  if (implicit_decls.size() != channel_refs.size()) {
    // A member array lowers to one channel array, so all of its elements
    // must be the same kind: either ports of `proc_def` (forwarded or left
    // unbound) or channels owned by `proc_def` (bound). A forwarded element is
    // a port supplied from outside `proc_def`, while a bound element is a
    // channel inside it, so an array that mixes the two cannot be lowered.
    const bool any_forwarded =
        absl::c_any_of(channel_refs, [&](const InterpValue& channel_ref) {
          return current_type_info_->channel_manager()
              .GetForwardedChannel(proc_def, channel_ref)
              .has_value();
        });
    if (any_forwarded) {
      return IrConversionErrorStatus(
          member->span(),
          absl::Substitute(
              "Io object `$0` of `$1` mixes bound and forwarded elements. An "
              "array member must be entirely outside ports (forwarded or "
              "unbound) or entirely internal channels (bound).",
              member->name(), proc_def->identifier()),
          file_table());
    }
    return IrConversionErrorStatus(
        member->span(),
        absl::Substitute("Io object `$0` of `$1` is only partially bound.",
                         member->name(), proc_def->identifier()),
        file_table());
  }

  if (!value.IsChannelArray()) {
    XLS_ASSIGN_OR_RETURN(Channel * channel,
                         GetOrDefineImplicitChannel(*implicit_decls[0], member,
                                                    current_type_info_));
    return channel;
  }

  // Normally none of the elements have channels or names yet, so the array is
  // made the same way as for a `chan<T>[N]` declaration.
  const bool any_defined_or_named =
      absl::c_any_of(channel_refs, [&](const InterpValue& channel_ref) {
        const int64_t id = GetChannelOrArrayId(channel_ref);
        return channel_or_array_id_to_object_.contains(id) ||
               element_channel_names_.contains(id);
      });
  if (!any_defined_or_named) {
    XLS_ASSIGN_OR_RETURN(ChannelArray * array,
                         channel_scope_->DefineImplicitChannelArray(member));
    std::vector<ChannelRef> channels = array->channels();
    XLS_RET_CHECK_EQ(channels.size(), implicit_decls.size());
    for (size_t i = 0; i < channels.size(); ++i) {
      for (const InterpValue& end :
           {implicit_decls[i]->out_end, implicit_decls[i]->in_end}) {
        PopulateChannelOrArrayIdToObject(
            end, absl::ConvertVariantTo<ChannelOrArray>(channels[i]));
      }
    }
    return array;
  }

  std::vector<ChannelRef> channels;
  channels.reserve(implicit_decls.size());
  for (const ImplicitChannelDecl* implicit_decl : implicit_decls) {
    XLS_ASSIGN_OR_RETURN(
        Channel * channel,
        GetOrDefineImplicitChannel(*implicit_decl, member, current_type_info_));
    channels.push_back(channel);
  }
  XLS_ASSIGN_OR_RETURN(ChannelArray * array,
                       channel_scope_->DefineChannelArray(member, channels));
  return array;
}

absl::Status FunctionConverter::InitProcDefChannels(
    const ProcDef* proc_def,
    const InterpValue::ProcInitializer& canonical_initializer,
    const TypeInfo* constructor_ti) {
  proc_def_channel_scope_ = std::make_unique<ProcScopedChannelScope>(
      package_data_.conversion_info, import_data_, options_,
      absl::down_cast<ProcBuilder*>(function_builder_.get()),
      [this](const Attr* attr) { return GetChannelArrayForAttr(attr); });
  proc_def_channel_scope_->EnterFunctionContext(current_type_info_,
                                                GetParametricEnv());
  channel_scope_ = proc_def_channel_scope_.get();

  // Reserve all explicit `set_name` names (both bound channels and own ports)
  // before defining any channels so collision checks are independent of member
  // or `spawn()` order and unnamed channels never claim a reserved name.
  absl::flat_hash_set<std::pair<int64_t, std::string_view>>
      reserved_shared_array_names;
  auto reserve_name =
      [&](const IoObjectName& name,
          const ElementChannelName* element_name) -> absl::Status {
    if (element_name != nullptr &&
        element_name->shared_by_array_id.has_value() &&
        reserved_shared_array_names
            .emplace(*element_name->shared_by_array_id, name.name)
            .second) {
      XLS_RETURN_IF_ERROR(
          channel_scope_->ReserveSetName(name.name, name.origin, proc_def));
    }
    std::string_view final_name = element_name != nullptr
                                      ? std::string_view(element_name->name)
                                      : std::string_view(name.name);
    return channel_scope_->ReserveSetName(final_name, name.origin, proc_def);
  };
  const ChannelManager& channel_manager = current_type_info_->channel_manager();
  for (const ImplicitChannelDecl* decl :
       channel_manager.GetNamedImplicitChannelDecls(proc_def)) {
    XLS_RETURN_IF_ERROR(
        reserve_name(*decl->name, FindElementChannelName(*decl)));
  }
  for (const InterpValue& initializer : canonical_initializer.members()) {
    for (const InterpValue& element : GetLeafChannelReferences(initializer)) {
      if (channel_manager.GetImplicitChannelDecl(proc_def, element)
              .has_value()) {
        continue;
      }
      absl::optional_ref<const IoObjectName> port_name =
          channel_manager.GetName(proc_def, element);
      if (!port_name.has_value()) {
        continue;
      }
      auto it = element_channel_names_.find(GetChannelOrArrayId(element));
      XLS_RETURN_IF_ERROR(reserve_name(
          *port_name,
          it != element_channel_names_.end() ? &it->second : nullptr));
    }
  }

  XLS_ASSIGN_OR_RETURN(const Type* type,
                       current_type_info_->GetItemOrError(proc_def));
  XLS_ASSIGN_OR_RETURN(type, UnwrapMetaType(*type));
  XLS_RET_CHECK(type->IsProc());

  absl::flat_hash_map<const ChannelDecl*, ChannelOrArray> channel_decls;
  const ProcType& proc_type = type->AsProc();

  for (int i = 0; i < proc_type.members().size(); i++) {
    const Type* member_type = proc_type.members()[i].get();
    const InterpValue& initializer = canonical_initializer.members()[i];
    StructMemberNode* member = proc_def->members()[i];
    VLOG(10) << "Member `" << member->name() << "` has canonical initializer `"
             << initializer.ToString() << "`";

    if (!GetChannelLikeDirection(*member_type).has_value()) {
      continue;
    }

    XLS_RETURN_IF_ERROR(DefineProcDefChannelOrArray<StructMemberNode>(
        proc_def, member, member->name_def(), initializer, member_type,
        channel_decls));
  }

  for (const auto& [param, initializer] :
       canonical_initializer.forwarded_values()) {
    XLS_ASSIGN_OR_RETURN(const Type* param_type,
                         current_type_info_->GetItemOrError(param));
    VLOG(10) << "Param `" << param->identifier()
             << "` has canonical forwarded initializer `"
             << initializer.ToString() << "`";

    if (!initializer.IsChannelReference() && !initializer.IsChannelArray()) {
      continue;
    }
    XLS_RETURN_IF_ERROR(DefineProcDefChannelOrArray<Param>(
        proc_def, param, param->name_def(), initializer, param_type,
        channel_decls));
  }

  return absl::OkStatus();
}

absl::Status FunctionConverter::InitProcDefStateElements(
    const ProcDef* proc_def,
    const InterpValue::ProcInitializer& canonical_initializer) {
  ProcBuilder* proc_builder =
      absl::down_cast<ProcBuilder*>(function_builder_.get());

  XLS_ASSIGN_OR_RETURN(
      std::vector<StructMemberNode*> state_elements,
      GetProcDefStateMembers(proc_def, *import_data_, *current_type_info_));
  VLOG(5) << "Proc has " << state_elements.size() << " state elements.";

  for (int i = 0; i < state_elements.size(); i++) {
    StructMemberNode* state_member_node = state_elements[i];
    VLOG(5) << "Configuring state element: " << state_member_node->name();

    state_read_called_by_state_name_[state_member_node->name()] =
        function_builder_->Literal(UBits(0, 1));
    state_write_called_by_state_name_[state_member_node->name()] =
        function_builder_->Literal(UBits(0, 1));

    PackageInterfaceProto::Proc::StateValue* state_value_proto =
        proc_proto_.value()->add_state_values();
    PackageInterfaceProto::NamedValue* state_name_proto =
        state_value_proto->mutable_name();

    std::string state_name = absl::StrCat("__", state_member_node->name());
    const InterpValue& member_value =
        canonical_initializer.GetMemberValue(state_member_node);
    VLOG(10) << "Init value for " << state_name << ": `"
             << member_value.ToString() << "`";
    XLS_ASSIGN_OR_RETURN(Value init, member_value.ConvertToIr());
    BStateElement state_element = proc_builder->StateElement(
        state_name, init, /*non_synthesizable=*/false,
        ToSourceInfo(state_member_node->GetSpan()));
    XLS_RETURN_IF_ERROR(proc_builder->GetError());
    state_name_proto->set_name(state_name);
    XLS_ASSIGN_OR_RETURN(auto type, ResolveTypeToIr(state_member_node->type()));
    *state_name_proto->mutable_type() = type->ToProto();
    SetNodeToIr(state_member_node, state_element.state_element());
    SetNodeToIr(state_member_node->name_def(), state_element.state_element());
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<FunctionConverter::ProcDefInstance>>
FunctionConverter::CreateProcDefInstance(const ProcDef* proc_def) {
  absl::flat_hash_map<std::string, IrValue> member_values;
  for (const StructMemberNode* node : proc_def->members()) {
    std::optional<IrValue> value = GetNodeToIr(node);
    XLS_RET_CHECK(value.has_value())
        << "Expected IR value for member `" << node->name() << "`";
    member_values[node->name()] = *value;
  }
  return std::make_unique<ProcDefInstance>(proc_def, std::move(member_values));
}

absl::Status FunctionConverter::ExpandProcDefChannelReference(
    const InterpValue& channel_or_array_value,
    std::vector<ChannelInterface*>& out) {
  if (channel_or_array_value.IsChannelArray()) {
    for (const InterpValue& elem :
         GetChannelArrayLeafReferencesInScopeOrder(channel_or_array_value)) {
      XLS_RETURN_IF_ERROR(ExpandProcDefChannelReference(elem, out));
    }
    return absl::OkStatus();
  }

  const auto channel_or_array_it = channel_or_array_id_to_object_.find(
      GetChannelOrArrayId(channel_or_array_value));
  XLS_RET_CHECK(channel_or_array_it != channel_or_array_id_to_object_.end())
      << "No channel or array object is mapped to: "
      << channel_or_array_value.ToString();

  ChannelOrArray channel_or_array = channel_or_array_it->second;
  ChannelDirection direction =
      GetChannelOrArrayDirection(channel_or_array_value);

  if (std::holds_alternative<ChannelArray*>(channel_or_array)) {
    // Get all the channel interfaces of this array and
    // add them to the channel_args
    ChannelArray* channel_array = std::get<ChannelArray*>(channel_or_array);
    for (ChannelRef channel_ref : channel_array->channels()) {
      XLS_ASSIGN_OR_RETURN(
          ChannelInterface * channel_interface,
          absl::visit(
              Visitor{[&](Channel* c) -> absl::StatusOr<ChannelInterface*> {
                        return ChannelToInterface(c, direction);
                      },
                      [&](ChannelInterface* ci)
                          -> absl::StatusOr<ChannelInterface*> { return ci; }},
              channel_ref));
      out.push_back(channel_interface);
    }
  } else {
    // Channel or ChannelInterface.
    XLS_ASSIGN_OR_RETURN(
        ChannelInterface * channel_interface,
        IrValueToChannelInterface(
            absl::ConvertVariantTo<IrValue>(channel_or_array), direction));
    out.push_back(channel_interface);
  }

  return absl::OkStatus();
}

absl::Status FunctionConverter::AddProcDefIoObjectArgs(
    const ProcDef* proc_def, const ProcDef* callee,
    const StructMemberNode* member, const InterpValue& external_arg,
    const InterpValue& canonical_arg, const TypeInfo* constructor_ti,
    const TypeInfo* callee_constructor_ti,
    std::vector<ChannelInterface*>& channel_args) {
  std::vector<InterpValue> canonical_channel_refs =
      GetChannelArrayLeafReferencesInScopeOrder(canonical_arg);
  std::vector<InterpValue> external_channel_refs =
      GetChannelArrayLeafReferencesInScopeOrder(external_arg);
  XLS_RET_CHECK_EQ(canonical_channel_refs.size(), external_channel_refs.size());
  for (size_t i = 0; i < canonical_channel_refs.size(); ++i) {
    // `callee` binds this element itself, so the channel is internal to it.
    if (callee_constructor_ti->channel_manager()
            .GetImplicitChannelDecl(callee, canonical_channel_refs[i])
            .has_value()) {
      // `proc_def` can't also bind or forward an endpoint that `callee` binds.
      if (std::optional<const ImplicitChannelDecl*> parent_decl =
              constructor_ti->channel_manager().GetImplicitChannelDecl(
                  proc_def, external_channel_refs[i]);
          parent_decl.has_value()) {
        return IrConversionErrorStatus(
            (*parent_decl)->origin->span(),
            absl::Substitute("Io object `$0` of `$1` is already bound inside "
                             "`$1`, so `$2` cannot bind it.",
                             member->name(), callee->identifier(),
                             proc_def->identifier()),
            file_table());
      }
      if (std::optional<const ForwardedChannel*> parent_forward =
              constructor_ti->channel_manager().GetForwardedChannel(
                  proc_def, external_channel_refs[i]);
          parent_forward.has_value()) {
        return IrConversionErrorStatus(
            (*parent_forward)->origin->span(),
            absl::Substitute("Io object `$0` of `$1` is already bound inside "
                             "`$1`, so `$2` cannot forward it.",
                             member->name(), callee->identifier(),
                             proc_def->identifier()),
            file_table());
      }
      // Only the proc that creates a channel can name it.
      if (absl::optional_ref<const IoObjectName> parent_name =
              constructor_ti->channel_manager().GetName(
                  proc_def, external_channel_refs[i]);
          parent_name.has_value()) {
        return IrConversionErrorStatus(
            parent_name->origin->span(),
            absl::Substitute("`$0` binds `$1` itself, so `$2` can't name it.",
                             callee->identifier(), member->name(),
                             proc_def->identifier()),
            file_table());
      }
      continue;
    }
    if (std::optional<const ForwardedChannel*> forwarded =
            constructor_ti->channel_manager().GetForwardedChannel(
                proc_def, external_channel_refs[i]);
        forwarded.has_value()) {
      XLS_RETURN_IF_ERROR(ExpandProcDefChannelReference(
          (*forwarded)->GetCallerEnd(), channel_args));
      continue;
    }
    std::optional<const ImplicitChannelDecl*> implicit_decl =
        constructor_ti->channel_manager().GetImplicitChannelDecl(
            proc_def, external_channel_refs[i]);
    if (!implicit_decl.has_value()) {
      return IrConversionErrorStatus(
          member->span(),
          absl::Substitute("Io object `$0` of `$1` spawned by `$2` is not "
                           "bound or forwarded.",
                           member->name(), callee->identifier(),
                           proc_def->identifier()),
          file_table());
    }
    XLS_RETURN_IF_ERROR(GetOrDefineImplicitChannel(**implicit_decl, member,
                                                   callee_constructor_ti)
                            .status());
    XLS_RETURN_IF_ERROR(
        ExpandProcDefChannelReference(external_channel_refs[i], channel_args));
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::AddProcDefInstantiation(
    const ProcDef* proc_def, const InterpValue& external_initializer,
    const InterpValue& canonical_initializer, const TypeInfo* constructor_ti,
    const TypeInfo* callee_constructor_ti) {
  std::vector<ChannelInterface*> channel_args;

  const ProcDef* callee =
      canonical_initializer.GetProcInitializerOrDie().proc_def();
  const std::vector<InterpValue>& external_members =
      external_initializer.GetProcInitializerOrDie().members();
  const std::vector<InterpValue>& canonical_members =
      canonical_initializer.GetProcInitializerOrDie().members();
  for (int i = 0; i < external_members.size(); i++) {
    const InterpValue& external_arg = external_members[i];
    const InterpValue& canonical_arg = canonical_members[i];

    if (!external_arg.IsChannelReference() && !external_arg.IsChannelArray()) {
      continue;
    }
    // Only pass interface channels (defined as constructor/proc parameters or
    // `Source`/`Sink` members bound by `proc_def`) in `channel_args`. Internal
    // channels declared inside the child proc via `chan(...)` or bound inside
    // `callee`'s constructor are owned by the child proc and should not be
    // passed.
    // Note: We check the canonical definer's kind (and `ChannelManager` binds)
    // rather than comparing values with `external_arg.Eq(canonical_arg)`
    // because channel instance IDs can collide across modules.
    const AstNode* definer = GetChannelOrArrayDefiner(canonical_arg);
    if (definer->kind() == AstNodeKind::kStructMember) {
      XLS_RETURN_IF_ERROR(AddProcDefIoObjectArgs(
          proc_def, callee, callee->members()[i], external_arg, canonical_arg,
          constructor_ti, callee_constructor_ti, channel_args));
      continue;
    }
    if (definer->kind() != AstNodeKind::kParam) {
      continue;
    }

    VLOG(10) << "Passing channel or array `" << external_arg.ToString()
             << "` in proc instantiation `" << canonical_initializer.ToString()
             << "`";
    XLS_RETURN_IF_ERROR(DefineProcDefChannelOrArrayIfLocal(
        proc_def, external_arg, constructor_ti));
    XLS_RETURN_IF_ERROR(
        ExpandProcDefChannelReference(external_arg, channel_args));
  }

  const std::vector<std::pair<const Param*, InterpValue>>&
      external_forwarded_values =
          external_initializer.GetProcInitializerOrDie().forwarded_values();
  const std::vector<std::pair<const Param*, InterpValue>>&
      canonical_forwarded_values =
          canonical_initializer.GetProcInitializerOrDie().forwarded_values();
  for (int i = 0; i < external_forwarded_values.size(); i++) {
    const auto& [external_param, external_value] = external_forwarded_values[i];
    const auto& [canonical_param, canonical_value] =
        canonical_forwarded_values[i];

    if (!external_value.IsChannelReference() &&
        !external_value.IsChannelArray()) {
      continue;
    }
    // As above, only forward interface channels defined as parameters.
    const AstNode* definer = GetChannelOrArrayDefiner(canonical_value);
    if (definer == nullptr || definer->kind() != AstNodeKind::kParam) {
      continue;
    }

    VLOG(10) << "Forwarding channel `" << external_value.ToString()
             << "` in proc instantiation `" << canonical_initializer.ToString()
             << "`";
    XLS_RETURN_IF_ERROR(DefineProcDefChannelOrArrayIfLocal(
        proc_def, external_value, constructor_ti));
    XLS_RETURN_IF_ERROR(
        ExpandProcDefChannelReference(external_value, channel_args));
  }

  const auto proc_it =
      package_data_.canonical_proc_def_initializer_to_ir_proc.find(
          canonical_initializer);
  XLS_RET_CHECK(proc_it !=
                package_data_.canonical_proc_def_initializer_to_ir_proc.end())
      << "Expected to have an IR proc for `" << canonical_initializer.ToString()
      << "` which is spawned from `" << proc_def->identifier()
      << "` in instantiation `" << external_initializer.ToString() << "`";
  xls::Proc* spawned_proc = proc_it->second;

  xls::Proc* current_proc =
      absl::down_cast<ProcBuilder*>(function_builder_.get())->proc();

  // Give each proc_instantiation a unique name. Since this method may be called
  // multiple times per config method with the same uniquifier, this guarantees
  // uniqueness within a proc, but not across procs, which is acceptable.
  XLS_RETURN_IF_ERROR(
      current_proc
          ->AddProcInstantiation(
              name_uniquer_.GetSanitizedUniqueName(
                  absl::StrFormat("%s_inst", spawned_proc->name())),
              absl::MakeSpan(channel_args), spawned_proc)
          .status());

  return absl::OkStatus();
}

absl::Status FunctionConverter::ConvertProcDef(
    const ProcDef* proc_def, const InterpValue& canonical_initializer_value,
    ProcId proc_id, TypeInfo* constructor_ti, TypeInfo* next_ti,
    const ParametricEnv& env) {
  VLOG(5) << "Converting ProcDef: " << proc_def->identifier()
          << " using constructor TI " << constructor_ti->name()
          << " and next TI " << next_ti->name();

  InterpValue::ProcInitializer canonical_initializer =
      canonical_initializer_value.GetProcInitializerOrDie();
  ScopedTypeInfoSwap stis(this, constructor_ti);
  proc_id_ = proc_id;
  proc_data_->id_to_members[proc_id] = {};

  XLS_RETURN_IF_ERROR(InitProcDefBuilder(proc_def, env));
  // Array element names depend on whether sibling elements share the same
  // `set_name`, so precompute them before creating channels.
  XLS_ASSIGN_OR_RETURN(std::vector<InterpValue> spawnees,
                       constructor_ti->GetProcDefSpawnsFrom(proc_def));
  ComputeElementChannelNames(proc_def, canonical_initializer, spawnees);
  XLS_RETURN_IF_ERROR(
      InitProcDefChannels(proc_def, canonical_initializer, constructor_ti));
  XLS_RETURN_IF_ERROR(
      InitProcDefStateElements(proc_def, canonical_initializer));

  for (const InterpValue& spawnee : spawnees) {
    XLS_ASSIGN_OR_RETURN(
        ProcInitializerWithTypeInfo canonical_initializer,
        current_type_info_->GetCanonicalProcInitializer(spawnee));
    XLS_RETURN_IF_ERROR(AddProcDefInstantiation(
        proc_def, spawnee, canonical_initializer.initializer, constructor_ti,
        canonical_initializer.constructor_type_info));
  }

  std::optional<Function*> next_fn = GetProcNextFunction(proc_def);
  XLS_RET_CHECK(next_fn.has_value());

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<ProcDefInstance> instance,
                       CreateProcDefInstance(proc_def));

  SetNodeToIr((*next_fn)->params()[0]->name_def(), instance.get());
  ScopedTypeInfoSwap stis_next(this, next_ti);
  proc_def_channel_scope_->EnterFunctionContext(next_ti, env);
  XLS_RETURN_IF_ERROR(Visit((*next_fn)->body()));

  XLS_ASSIGN_OR_RETURN(
      xls::Proc * p,
      absl::down_cast<ProcBuilder*>(function_builder_.get())->Build());

  // TODO: https://github.com/google/xls/issues/4125 - Augment this data
  // structure to support an InterpValue::ProcInitializer (or its whole
  // contents + env) as a key.
  package_data_.ir_to_dslx[p] = *next_fn;
  package_data_.callee_to_ir_proc[{*next_fn, env}] = p;
  package_data_
      .canonical_proc_def_initializer_to_ir_proc[canonical_initializer_value] =
      p;
  return absl::OkStatus();
}

// TODO: davidplass - break this method up. It's too big.
absl::Status FunctionConverter::HandleProcNextFunction(
    const ConversionRecord& record, ImportData* import_data,
    ProcConversionData* proc_data) {
  TypeInfo* type_info = record.type_info();
  XLS_RET_CHECK_NE(type_info, nullptr);

  Function* f = record.f();
  ProcId proc_id = record.proc_id().value();
  VLOG(5) << "HandleProcNextFunction: " << f->ToString() << " proc id "
          << proc_id.ToString() << "; TI " << std::hex << type_info;

  const ParametricEnv& parametric_env = record.parametric_env();
  SetParametricEnv(parametric_env);

  // Overwrites this.current_type_info_. When this object goes out of scope,
  // restores the previous current_type_info_
  ScopedTypeInfoSwap stis(this, type_info);

  XLS_RET_CHECK(f->proc().has_value());
  Proc* proc = f->proc().value();

  Value initial_element = Value::Tuple({});
  std::optional<InterpValue> const_init_value = record.init_value();
  if (const_init_value.has_value()) {
    // Note that this is the branch we take for any spawned proc.
    XLS_ASSIGN_OR_RETURN(initial_element, const_init_value->ConvertToIr());
    VLOG(5) << "HandleProcNextFunction: initial element now "
            << initial_element.ToString();
  } else if (proc_data_->id_to_initial_value.contains(proc_id)) {
    initial_element = proc_data_->id_to_initial_value.at(proc_id);
    VLOG(5) << "HandleProcNextFunction: previously established initial element "
            << initial_element.ToHumanString();
  }

  std::string mangled_name;
  if (proc_id.alias_name.has_value() &&
      proc_id.proc_instance_stack.size() == 1) {
    // Don't include the parametrics for the target proc in the mangled name of
    // a proc alias.
    XLS_ASSIGN_OR_RETURN(mangled_name,
                         MangleDslxName(module_->name(), proc_id.ToString(),
                                        CallingConvention::kProcNext,
                                        absl::btree_set<std::string>{}));
  } else {
    XLS_ASSIGN_OR_RETURN(
        mangled_name,
        MangleDslxName(module_->name(), proc_id.ToString(),
                       CallingConvention::kProcNext,
                       f->GetFreeParametricKeySet(), parametric_env));
  }

  std::string token_name = "__token";
  std::string state_name = "__state";

  std::unique_ptr<ProcBuilder> builder;
  if (options_.lower_to_proc_scoped_channels) {
    builder =
        std::make_unique<ProcBuilder>(NewStyleProc{}, mangled_name, package());
    // TODO: davidplass - when get_conversion_records properly returns
    // unique proc ids for unique parametric spawns, uncomment this ret check.
    // XLS_RET_CHECK(!proc_data_->id_to_members.contains(proc_id));
    if (!proc_data_->id_to_members.contains(proc_id)) {
      proc_data_->id_to_members[proc_id] = {};
    }
  } else {
    // TODO: https://github.com/google/xls/issues/2078 - Remove this else
    // when all procs are generated as new style/proc scoped channels.
    builder = std::make_unique<ProcBuilder>(mangled_name, package());
  }
  auto implicit_token =
      builder->Literal(Value::Token(), SourceInfo(), token_name);
  const bool explicit_state_access =
      module_->attributes().contains(ModuleAttribute::kExplicitStateAccess);
  tokens_.push_back(implicit_token);
  auto* builder_ptr = builder.get();
  SetFunctionBuilder(std::move(builder));
  // Proc is a top entity.
  if (is_top_) {
    XLS_RETURN_IF_ERROR(builder_ptr->SetAsTop());
  }

  // Set the state element(s).
  XLS_RET_CHECK(proc_proto_);
  BValue state;
  if (explicit_state_access) {
    for (int i = 0; i < f->params().size(); ++i) {
      Param* p = f->params()[i];
      PackageInterfaceProto::Proc::StateValue* state_value_proto =
          proc_proto_.value()->add_state_values();
      PackageInterfaceProto::NamedValue* state_name_proto =
          state_value_proto->mutable_name();
      state_name = absl::StrCat("__", p->identifier());
      Value init = f->params().size() > 1 ? initial_element.elements()[i]
                                          : initial_element;
      xls::BStateElement state_element = builder_ptr->StateElement(
          state_name, init,
          /*non_synthesizable=*/false, ToSourceInfo(p->GetSpan()));
      XLS_RETURN_IF_ERROR(builder_ptr->GetError());
      state_name_proto->set_name(state_name);
      XLS_ASSIGN_OR_RETURN(auto type, ResolveTypeToIr(p->type_annotation()));
      *state_name_proto->mutable_type() = type->ToProto();
      SetNodeToIr(f->params()[i]->name_def(), state_element.state_element());
    }
  } else {
    state = builder_ptr->ReadStateElement(state_name, initial_element,
                                          /*non_synthesizable=*/false,
                                          ToSourceInfo(f->GetSpan()));
    PackageInterfaceProto::NamedValue* state_proto =
        proc_proto_.value()->add_state();
    *state_proto->mutable_name() = state_name;
    *state_proto->mutable_type() = state.GetType()->ToProto();
    // State elements aren't emitted in an observable way so no need to track
    // sv types.
    // Bind the recurrent state element.
    XLS_RET_CHECK_EQ(f->params().size(), 1);
    SetNodeToIr(f->params()[0]->name_def(), state);
  }

  // We make an implicit token in case any downstream functions need it; if it's
  // unused, it'll be optimized out later.
  implicit_token_data_ = ImplicitTokenData{
      .entry_token = implicit_token,
      .activated = builder_ptr->Literal(Value::Bool(true)),
      .create_control_predicate =
          [this]() { return implicit_token_data_->activated; },
  };

  proc_id_ = proc_id;

  for (ParametricBinding* parametric_binding : f->parametric_bindings()) {
    if (parametric_binding->type_annotation()
            ->IsAnnotation<GenericTypeAnnotation>()) {
      continue;
    }

    VLOG(5) << "Resolving parametric binding: "
            << parametric_binding->ToString();

    std::optional<InterpValue> parametric_value =
        GetParametricBinding(parametric_binding->identifier());
    XLS_RET_CHECK(parametric_value.has_value());
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> parametric_type,
                         ResolveType(parametric_binding->name_def()));
    XLS_RET_CHECK(!parametric_type->IsMeta());

    XLS_ASSIGN_OR_RETURN(TypeDim parametric_width_ctd,
                         parametric_type->GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(int64_t bit_count, parametric_width_ctd.GetAsInt64());
    Value param_value;
    if (parametric_value->IsSigned()) {
      XLS_ASSIGN_OR_RETURN(int64_t bit_value,
                           parametric_value->GetBitValueViaSign());
      param_value = Value(SBits(bit_value, bit_count));
    } else {
      XLS_ASSIGN_OR_RETURN(uint64_t bit_value,
                           parametric_value->GetBitValueViaSign());
      param_value = Value(UBits(bit_value, bit_count));
    }
    DefConst(parametric_binding, param_value);
    XLS_RETURN_IF_ERROR(
        DefAlias(parametric_binding, /*to=*/parametric_binding->name_def()));
  }

  VLOG(3) << "Proc has " << constant_deps_.size() << " constant deps";
  for (ConstantDef* dep : constant_deps_) {
    VLOG(5) << "Visiting constant dep: " << dep->ToString();

    // The constant dep may be from a different module than the module for the
    // function we're currently converting.
    XLS_RETURN_IF_ERROR(Visit(dep));
  }

  ParametricEnv bindings(parametric_env_map_);
  std::unique_ptr<ProcScopedChannelScope> proc_scoped_channel_scope;
  if (options_.lower_to_proc_scoped_channels) {
    TypeInfo* config_type_info = record.config_record() != nullptr
                                     ? record.config_record()->type_info()
                                     : type_info;
    VLOG(5) << "Lowering to PSC, config typeinfo: " << std::hex
            << config_type_info;
    ScopedTypeInfoSwap stis(this, config_type_info);

    Function& config_fn = proc->config();
    proc_scoped_channel_scope = std::make_unique<ProcScopedChannelScope>(
        package_data_.conversion_info, import_data, options_, builder_ptr);
    proc_scoped_channel_scope->EnterFunctionContext(current_type_info_,
                                                    bindings);
    // Overwrite channel scope for the remains of this function call with
    // the proc-scoped version. Since function converters are thrown away after
    // each function is processed, this is fine.
    channel_scope_ = proc_scoped_channel_scope.get();

    // Generate channel interfaces.
    for (const Param* param : config_fn.params()) {
      VLOG(5) << "Lowering to PSC, generate channel interface: "
              << param->ToString();
      XLS_ASSIGN_OR_RETURN(Type * type,
                           current_type_info_->GetItemOrError(param));
      ChannelOrArray channel_or_array;

      if (ArrayType* array_type = dynamic_cast<ArrayType*>(type);
          array_type != nullptr) {
        const Type& innermost_type =
            array_type->GetInnermostElementType().element_type;
        VLOG(5) << "Lowering to PSC, innermost type: "
                << innermost_type.ToString();
        const ChannelType* channel_type =
            dynamic_cast<const ChannelType*>(&innermost_type);
        if (channel_type == nullptr) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Cannot have non-channel parameters to a `config` function "
              "with proc-scoped channels. Use a parametric on the proc "
              "instead. Was: ",
              param->ToString()));
        }
      } else {
        ChannelType* channel_type = dynamic_cast<ChannelType*>(type);
        if (channel_type == nullptr) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Cannot have non-channel parameters to a `config` function "
              "with proc-scoped channels. Use a parametric on the proc "
              "instead. Was: ",
              param->ToString()));
        }
      }

      XLS_ASSIGN_OR_RETURN(channel_or_array,
                           channel_scope_->DefineBoundaryChannelOrArray(
                               param, current_type_info_));
      SetNodeToChannelOrArray(param->name_def(), channel_or_array);
      XLS_RETURN_IF_ERROR(channel_scope_->AssociateWithExistingChannelOrArray(
          *proc_id_, param->name_def(), channel_or_array));
    }

    // Process the body of the config function as a function.
    VLOG(5) << "Visiting config " << config_fn.ToString();
    current_fn_tag_ = config_fn.tag();
    last_tuple_.clear();
    XLS_RETURN_IF_ERROR(Visit(config_fn.body()));
    current_fn_tag_ = f->tag();

    // Copy from the return tuple of config to the proc members (the channels).
    XLS_RET_CHECK_EQ(last_tuple_.size(), proc->members().size());
    int i = 0;
    for (const ProcMember* member : proc->members()) {
      VLOG(5) << "Handling proc member " << member->ToString();
      IrValue tuple_entry = last_tuple_[i++];
      SetNodeToIr(member->name_def(), tuple_entry);
      XLS_ASSIGN_OR_RETURN(
          ChannelOrArray channel_or_array,
          absl::visit(
              Visitor{
                  [](Channel* chan) -> absl::StatusOr<ChannelOrArray> {
                    return chan;
                  },
                  [](ChannelArray* ca) -> absl::StatusOr<ChannelOrArray> {
                    return ca;
                  },
                  [](ChannelInterface* ci) -> absl::StatusOr<ChannelOrArray> {
                    return ci;
                  },
                  [](auto v) -> absl::StatusOr<ChannelOrArray> {
                    return absl::InvalidArgumentError(absl::StrCat(
                        "Invalid proc member: ", IrValueToString(v)));
                  },
              },
              tuple_entry));
      proc_data_->id_to_members.at(proc_id)[member->identifier()] =
          ChannelOrArrayToProcConfigValue(channel_or_array);
      XLS_RETURN_IF_ERROR(channel_scope_->AssociateWithExistingChannelOrArray(
          *proc_id_, member->name_def(), channel_or_array));

      if (member->strictness().has_value() ||
          member->flow_control().has_value()) {
        // We'd normally inline the visitor, but done this way, we can call the
        // visitor "recursively" to handle the elements of a channel array.
        struct SetChannelAttributesVisitor {
          std::optional<ChannelStrictness> strictness;
          std::optional<FlowControl> flow_control;

          void operator()(Channel* chan) {
            if (auto* streaming_chan = dynamic_cast<StreamingChannel*>(chan)) {
              if (strictness.has_value()) {
                streaming_chan->SetStrictness(*strictness);
              }
              if (flow_control.has_value()) {
                streaming_chan->SetFlowControl(*flow_control);
              }
            }
          }
          void operator()(ChannelInterface* ci) {
            if (strictness.has_value()) {
              ci->SetStrictness(*strictness);
            }
            if (flow_control.has_value()) {
              ci->SetFlowControl(*flow_control);
            }
          }
          void operator()(ChannelArray* ca) {
            for (ChannelRef ref : ca->channels()) {
              absl::visit(*this, ref);
            }
          }
        };
        absl::visit(SetChannelAttributesVisitor{member->strictness(),
                                                member->flow_control()},
                    channel_or_array);
      }
    }
  }

  VLOG(5) << "Visiting body";
  channel_scope_->EnterFunctionContext(type_info, bindings);
  XLS_RETURN_IF_ERROR(Visit(f->body()));

  if (!explicit_state_access) {
    builder_ptr->Next(state, std::get<BValue>(node_to_ir_[f->body()]));
  }

  XLS_ASSIGN_OR_RETURN(xls::Proc * p, builder_ptr->Build());

  package_data_.ir_to_dslx[p] = f;
  if (record.config_record() != nullptr) {
    package_data_.callee_to_ir_proc[{record.config_record()->f(),
                                     record.parametric_env()}] = p;
  }
  package_data_.callee_to_ir_proc[{record.f(), record.parametric_env()}] = p;
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleColonRef(const ColonRef* node) {
  // Implementation note: ColonRef "invocations" are handled in Invocation (by
  // resolving the mangled callee name, which should have been IR converted in
  // dependency order).
  std::optional<ImportSubject> import = node->ResolveImportSubject();
  // A `use` of a member (e.g. an enum) is not a module subject.
  if (import.has_value() && std::holds_alternative<UseTreeEntry*>(*import) &&
      !import_data_->GetUseImportedModuleInfo(std::get<UseTreeEntry*>(*import))
           .has_value()) {
    import.reset();
  }
  if (import.has_value()) {
    VLOG(6) << "ColonRef @ " << node->span().ToString(file_table())
            << " was import subject; import: "
            << ToAstNode(import.value())->ToString();
    absl::optional_ref<const ImportedInfo> imported =
        current_type_info_->GetImported(import.value());
    XLS_RET_CHECK(imported.has_value());
    Module* imported_mod = imported->module;
    XLS_ASSIGN_OR_RETURN(ConstantDef * constant_def,
                         imported_mod->GetConstantDef(node->attr()));
    // A constant may be defined in terms of other constants
    // (pub const MY_CONST = std::foo(ANOTHER_CONST);), so we need to collect
    // constants transitively so we can visit all dependees.
    XLS_ASSIGN_OR_RETURN(
        std::vector<ConstantDef*> constant_deps,
        GetConstantDepFreevars(constant_def, *imported->type_info,
                               *import_data_));
    for (ConstantDef* dep : constant_deps) {
      XLS_RETURN_IF_ERROR(Visit(dep));
    }
    XLS_RETURN_IF_ERROR(HandleConstantDef(constant_def));
    return DefAlias(constant_def->name_def(), /*to=*/node);
  }

  // In all other cases, we are just lowering the constant that type inference
  // computed.
  XLS_ASSIGN_OR_RETURN(InterpValue interp_value,
                       current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value value, interp_value.ConvertToIr());
  DefConst(node, value);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleSplatStructInstance(
    const SplatStructInstance* node) {
  XLS_RETURN_IF_ERROR(Visit(node->splatted()));
  XLS_ASSIGN_OR_RETURN(BValue original, Use(node->splatted()));

  absl::flat_hash_map<std::string, BValue> updates;
  for (const auto& item : node->members()) {
    XLS_RETURN_IF_ERROR(Visit(item.second));
    XLS_ASSIGN_OR_RETURN(updates[item.first], Use(item.second));
  }

  // Note: we resolve the struct definition via type info rather than by
  // inspecting `node->struct_ref()` directly, since the latter may be a
  // `SelfTypeAnnotation` (e.g. `Self { .. }` inside an `impl`) or a type alias
  // rather than a direct reference to the struct.
  XLS_ASSIGN_OR_RETURN(StructTypeBase * struct_type,
                       current_type_info_->GetItemAs<StructTypeBase>(node));
  const StructDefBase& def = struct_type->struct_def_base();
  std::vector<BValue> members;
  for (int64_t i = 0; i < def.size(); ++i) {
    const std::string& k = def.GetMemberName(i);
    if (auto it = updates.find(k); it != updates.end()) {
      members.push_back(it->second);
    } else {
      members.push_back(function_builder_->TupleIndex(original, i));
    }
  }

  Def(node, [this, &members](const SourceInfo& loc) {
    return function_builder_->Tuple(members, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleStructInstance(
    const StructInstance* node) {
  std::vector<BValue> operands;
  // See note in HandleSplatStructInstance regarding why we go through type info
  // here instead of `node->struct_ref()`.
  XLS_ASSIGN_OR_RETURN(StructTypeBase * struct_type,
                       current_type_info_->GetItemAs<StructTypeBase>(node));
  const StructDefBase& def = struct_type->struct_def_base();
  std::vector<Value> const_operands;
  for (const auto& [_, member_expr] : node->GetOrderedMembers(&def)) {
    VLOG(10) << "Visiting member expr " << member_expr->ToString();
    XLS_RETURN_IF_ERROR(Visit(member_expr));
    XLS_ASSIGN_OR_RETURN(BValue operand, Use(member_expr));
    operands.push_back(operand);
  }

  Def(node, [this, &operands](const SourceInfo& loc) {
    return function_builder_->Tuple(operands, loc);
  });
  return absl::OkStatus();
}

absl::StatusOr<std::string> FunctionConverter::GetCalleeIdentifier(
    const Invocation* node) {
  VLOG(5) << "Getting callee identifier for invocation: " << node->ToString();
  Expr* callee = node->callee();
  if (auto* name_ref = dynamic_cast<NameRef*>(callee)) {
    if (name_ref->IsBuiltin()) {
      return name_ref->identifier();
    }
  }

  absl::optional_ref<const InvocationData> inv_data =
      current_type_info_->GetInvocationData(node);
  XLS_RET_CHECK(inv_data.has_value() && inv_data->callee() != nullptr);

  const Function* f = inv_data->callee();
  std::string scope = "";
  if (f->impl().has_value()) {
    scope = (*f->impl())->struct_ref()->ToString();
  }

  // We have to mangle the parametric bindings into the name to get the fully
  // resolved symbol.
  absl::btree_set<std::string> free_keys = f->GetFreeParametricKeySet();
  const CallingConvention convention = GetCallingConvention(f);
  Module* m = f->owner();
  if (!f->IsParametric() && !f->IsFunctionOnParametricStruct()) {
    return MangleDslxName(m->name(), f->identifier(), convention, free_keys,
                          ParametricEnv{}, scope);
  }

  absl::optional_ref<const ParametricEnv> resolved_parametric_env =
      GetInvocationCalleeBindings(node);
  XLS_RET_CHECK(resolved_parametric_env.has_value());
  VLOG(5) << absl::StreamFormat("Node `%s` (%s) @ %s parametric bindings %s",
                                node->ToString(), node->GetNodeTypeName(),
                                node->span().ToString(file_table()),
                                resolved_parametric_env->ToString());
  XLS_RET_CHECK(!resolved_parametric_env->empty());
  return MangleDslxName(m->name(), f->identifier(), convention, free_keys,
                        *resolved_parametric_env, scope);
}

std::optional<const Expr*> FunctionConverter::GetUnrolledForLoop(
    const ConstFor* loop) {
  return current_type_info_->GetUnrolledLoop(
      loop, ParametricEnv(parametric_env_map_));
}

absl::Status FunctionConverter::HandleConstFor(const ConstFor* node) {
  std::optional<const Expr*> unrolled_expr = GetUnrolledForLoop(node);
  XLS_RET_CHECK(unrolled_expr.has_value());
  SetNodeToIr(node, node_to_ir_.at(*unrolled_expr));
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBinop(const Binop* node) {
  VLOG(5) << "HandleBinop: " << node->ToString();
  std::optional<const Type*> lhs_type =
      current_type_info_->GetItem(node->lhs());
  XLS_RET_CHECK(lhs_type.has_value());

  // Helper lambda that does all the appropriate checking that we're only
  // querying the signedness of our operand types when it's appropriate to do
  // so.
  auto is_signed_bits_like = [&]() -> bool {
    std::optional<BitsLikeProperties> lhs_bits_like_properties =
        GetBitsLike(*lhs_type.value());
    CHECK(lhs_bits_like_properties.has_value());
    const TypeDim& is_signed = lhs_bits_like_properties->is_signed;
    absl::StatusOr<bool> result = is_signed.GetAsBool();
    CHECK_OK(result);
    return *result;
  };

  XLS_ASSIGN_OR_RETURN(BValue lhs, Use(node->lhs()));
  XLS_ASSIGN_OR_RETURN(BValue rhs, Use(node->rhs()));
  std::function<BValue(const SourceInfo&)> ir_func;

  switch (node->binop_kind()) {
    // Eq and Ne are handled out of line so that they can expand array and tuple
    // comparisons.
    case BinopKind::kEq:
      return HandleEq(node, lhs, rhs);
    case BinopKind::kNe:
      return HandleNe(node, lhs, rhs);
    case BinopKind::kConcat:
      // Concat is handled out of line since it makes different IR ops for bits
      // and array kinds.
      return HandleConcat(node, lhs, rhs);
    // Arithmetic.
    case BinopKind::kAdd:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->Add(lhs, rhs, loc);
      };
      break;
    case BinopKind::kSub:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->Subtract(lhs, rhs, loc);
      };
      break;
    case BinopKind::kMul:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SMul(lhs, rhs, loc);
        }
        return function_builder_->UMul(lhs, rhs, loc);
      };
      break;
    case BinopKind::kDiv:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SDiv(lhs, rhs, loc);
        }
        return function_builder_->UDiv(lhs, rhs, loc);
      };
      break;
    case BinopKind::kMod:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SMod(lhs, rhs, loc);
        }
        return function_builder_->UMod(lhs, rhs, loc);
      };
      break;
    // Non-equality comparisons.
    case BinopKind::kGe:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SGe(lhs, rhs, loc);
        }
        return function_builder_->UGe(lhs, rhs, loc);
      };
      break;
    case BinopKind::kGt:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SGt(lhs, rhs, loc);
        }
        return function_builder_->UGt(lhs, rhs, loc);
      };
      break;
    case BinopKind::kLe:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SLe(lhs, rhs, loc);
        }
        return function_builder_->ULe(lhs, rhs, loc);
      };
      break;
    case BinopKind::kLt:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->SLt(lhs, rhs, loc);
        }
        return function_builder_->ULt(lhs, rhs, loc);
      };
      break;
    // Shifts.
    case BinopKind::kShr:
      ir_func = [&](const SourceInfo& loc) {
        if (is_signed_bits_like()) {
          return function_builder_->Shra(lhs, rhs, loc);
        }
        return function_builder_->Shrl(lhs, rhs, loc);
      };
      break;
    case BinopKind::kShl:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->Shll(lhs, rhs, loc);
      };
      break;
    // Bitwise.
    case BinopKind::kXor:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->Xor(lhs, rhs, loc);
      };
      break;
    case BinopKind::kAnd:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->And(lhs, rhs, loc);
      };
      break;
    case BinopKind::kOr:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->Or(lhs, rhs, loc);
      };
      break;
    // Logical.
    case BinopKind::kLogicalAnd:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->And(lhs, rhs, loc);
      };
      break;
    case BinopKind::kLogicalOr:
      ir_func = [&](const SourceInfo& loc) {
        return function_builder_->Or(lhs, rhs, loc);
      };
      break;
  }
  Def(node, ir_func);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleAttr(const Attr* node) {
  VLOG(5) << "FunctionConverter::HandleAttr: " << node->ToString() << " @ "
          << node->span().ToString(file_table());
  XLS_RETURN_IF_ERROR(Visit(node->lhs()));

  std::optional<const Type*> lhs_type =
      current_type_info_->GetItem(node->lhs());
  XLS_RET_CHECK(lhs_type.has_value());

  // If it's a reference to `self.something` where `self` is a proc, we need
  // `IrValue`-based logic, because it may be a channel or other thing that a
  // real IR tuple can't contain.
  std::optional<IrValue> value = GetNodeToIr(node->lhs());
  if (value.has_value() && std::holds_alternative<ProcDefInstance*>(*value)) {
    SetNodeToIr(node, std::get<ProcDefInstance*>(*value)->member_values.at(
                          node->attr()));
    return absl::OkStatus();
  }

  auto* struct_type = dynamic_cast<const StructType*>(lhs_type.value());
  std::string_view identifier = node->attr();
  XLS_ASSIGN_OR_RETURN(int64_t index, struct_type->GetMemberIndex(identifier));
  XLS_ASSIGN_OR_RETURN(BValue lhs, Use(node->lhs()));
  BValue ir = Def(node, [&](const SourceInfo& loc) {
    return function_builder_->TupleIndex(lhs, index, loc);
  });
  // Give the tuple-index instruction a meaningful name based on the identifier.
  if (lhs.HasAssignedName()) {
    ir.SetName(absl::StrCat(lhs.GetName(), "_", identifier));
  } else {
    ir.SetName(identifier);
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleStatementBlock(
    const StatementBlock* node) {
  VLOG(5) << "FunctionConverter::HandleStatementBlock; node: "
          << node->ToString();
  Expr* last_expr = nullptr;

  for (const Statement* s : node->statements()) {
    // We just want to see if it's an expr for "last expr in the block"
    // purposes. Generally we'll do Visit on the statement node to handle its
    // contents.
    if (std::holds_alternative<Expr*>(s->wrapped())) {
      last_expr = std::get<Expr*>(s->wrapped());
    }
    XLS_RETURN_IF_ERROR(Visit(s));
  }

  if (node->trailing_semi() || last_expr == nullptr) {
    // Define the block result as nil.
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->Tuple({}, loc);
    });
  } else {
    XLS_RET_CHECK_NE(last_expr, nullptr);
    std::optional<IrValue> value = GetNodeToIr(last_expr);
    if (value.has_value() && std::holds_alternative<ProcDefInstance*>(*value)) {
      SetNodeToIr(node, *value);
    } else {
      XLS_ASSIGN_OR_RETURN(BValue bvalue, Use(last_expr));
      SetNodeToIr(node, bvalue);
    }
  }
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleStatement(const Statement* node) {
  VLOG(5) << "FunctionConverter::HandleStatement; node: " << node->ToString();
  return absl::visit(
      Visitor{
          [&](Expr* e) -> absl::Status {
            VLOG(5) << "HandleStatement dealing with expr: "
                    << node->ToString();
            XLS_RETURN_IF_ERROR(VisitAndPropagateIrValue(e, node));
            return absl::OkStatus();
          },
          [&](TypeAlias*) {
            // Nothing to do, all was resolved at type inference time.
            return absl::OkStatus();
          },
          [&](ConstAssert*) {
            // Nothing to do, all was resolved at type inference time.
            return absl::OkStatus();
          },
          [&](Let* let) -> absl::Status {
            XLS_RETURN_IF_ERROR(VisitAndPropagateIrValue(let, node));
            return absl::OkStatus();
          },
          [](VerbatimNode*) {
            return absl::UnimplementedError("Should not convert VerbatimNode");
          },
      },
      node->wrapped());
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleConditional(const Conditional* node) {
  // constexpr if select only one branch of the if to handle
  if (node->IsConst()) {
    ParametricEnv bindings(parametric_env_map_);
    XLS_ASSIGN_OR_RETURN(InterpValue test_value,
                         ConstexprEvaluator::EvaluateToValue(
                             import_data_, current_type_info_,
                             kNoWarningCollector, bindings, node->test()));

    XLS_RETURN_IF_ERROR(VisitAndPropagateIrValue(
        test_value.IsTrue() ? ToAstNode(node->consequent())
                            : ToAstNode(node->alternate()),
        node));
    return absl::OkStatus();
  }

  XLS_RETURN_IF_ERROR(Visit(node->test()));
  XLS_ASSIGN_OR_RETURN(BValue arg0, Use(node->test()));

  {
    ScopedControlPredicate scp(
        this, [&](const PredicateFun& orig_control_predicate) {
          BValue activated = orig_control_predicate();
          CHECK_EQ(activated.GetType()->AsBitsOrDie()->bit_count(), 1);
          return function_builder_->And(activated, arg0);
        });
    if (options_.ShouldEmitAutoCover(AutoCoverKind::kBranch)) {
      if (implicit_token_data_.has_value()) {
        function_builder_->Cover(
            implicit_token_data_->create_control_predicate(),
            CoverpointLabel(function_builder_->function(), node,
                            /*then_arm=*/true),
            ToSourceInfo(node->GetSpan()));
      } else {
        WarnSkippedAutoCovers(node);
      }
    }
    XLS_RETURN_IF_ERROR(Visit(node->consequent()));
  }

  XLS_ASSIGN_OR_RETURN(BValue arg1, Use(node->consequent()));

  {
    ScopedControlPredicate scp(
        this, [&](const PredicateFun& orig_control_predicate) {
          BValue activated = orig_control_predicate();
          CHECK_EQ(activated.GetType()->AsBitsOrDie()->bit_count(), 1);
          return function_builder_->And(orig_control_predicate(),
                                        function_builder_->Not(arg0));
        });
    // An `else if` is a `Conditional` nested in this `else` scope, not a single
    // leaf branch; a cover here would double-count, so skip it.
    if (options_.ShouldEmitAutoCover(AutoCoverKind::kBranch) &&
        !node->HasElseIf()) {
      if (implicit_token_data_.has_value()) {
        function_builder_->Cover(
            implicit_token_data_->create_control_predicate(),
            CoverpointLabel(function_builder_->function(), node,
                            /*then_arm=*/false),
            ToSourceInfo(node->GetSpan()));
      } else {
        WarnSkippedAutoCovers(node);
      }
    }
    XLS_RETURN_IF_ERROR(Visit(ToExprNode(node->alternate())));
  }

  XLS_ASSIGN_OR_RETURN(BValue arg2, Use(ToExprNode(node->alternate())));

  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->Select(arg0, arg1, arg2, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinAndReduce(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->AndReduce(arg, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinArraySize(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  // All array sizes are constexpr since they're based on known types.
  XLS_ASSIGN_OR_RETURN(InterpValue iv, current_type_info_->GetConstExpr(node));
  XLS_ASSIGN_OR_RETURN(Value v, iv.ConvertToIr());
  DefConst(node, v);
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinArrayRev(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  return DefWithStatus(
             node,
             [&](const SourceInfo& loc) { return ReverseArray(arg, loc); })
      .status();
}

absl::Status FunctionConverter::HandleBuiltinZip(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_ASSIGN_OR_RETURN(BValue lhs, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue rhs, Use(node->args()[1]));

  XLS_ASSIGN_OR_RETURN(xls::Type * result_type_base, ResolveTypeToIr(node));
  // Should never fail, because type inference should ensure this is a array
  // type.
  xls::ArrayType* result_type =
      absl::down_cast<xls::ArrayType*>(result_type_base);

  Def(node, [&](const SourceInfo& loc) {
    std::vector<BValue> elems;
    int64_t result_size = result_type->size();
    for (int64_t i = 0; i < result_size; ++i) {
      BValue index = function_builder_->Literal(UBits(i, kUsizeBits));

      BValue lhs_element = function_builder_->ArrayIndex(lhs, {index}, loc);
      BValue rhs_element = function_builder_->ArrayIndex(rhs, {index}, loc);
      elems.push_back(
          function_builder_->Tuple({lhs_element, rhs_element}, loc));
    }
    return function_builder_->Array(elems, result_type->element_type(), loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinArraySlice(
    const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 3);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue start, Use(node->args()[1]));

  const Expr* arg2 = node->args()[2];
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> output_type, ResolveType(arg2));
  const auto* array_type = absl::down_cast<const ArrayType*>(output_type.get());
  XLS_ASSIGN_OR_RETURN(int64_t width, array_type->size().GetAsInt64());

  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->ArraySlice(arg, start, width, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinBitSliceUpdate(
    const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 3);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue start, Use(node->args()[1]));
  XLS_ASSIGN_OR_RETURN(BValue update_value, Use(node->args()[2]));
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->BitSliceUpdate(arg, start, update_value, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinClz(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Def(node,
      [&](const SourceInfo& loc) { return function_builder_->Clz(arg, loc); });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinCtz(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Def(node,
      [&](const SourceInfo& loc) { return function_builder_->Ctz(arg, loc); });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinGate(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_ASSIGN_OR_RETURN(BValue predicate, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue value, Use(node->args()[1]));
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->Gate(predicate, value, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinDecode(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_RET_CHECK_EQ(node->explicit_parametrics().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue input, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(
      xls::Type * return_type,
      ResolveTypeToIr(ToAstNode(node->explicit_parametrics()[0])));
  XLS_RET_CHECK(return_type->IsBits());
  const int64_t width = return_type->AsBitsOrDie()->bit_count();

  Def(node, [&](const SourceInfo& loc) {
    // IR decode can only produce bits that the input can select.
    const int64_t max_decode_width =
        SaturatingLeftShift(int64_t{1}, input.BitCountOrDie()).result;
    if (width > max_decode_width) {
      return function_builder_->ZeroExtend(
          function_builder_->Decode(input, max_decode_width, loc), width, loc);
    }
    return function_builder_->Decode(input, width, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinEncode(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue input, Use(node->args()[0]));

  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->Encode(input, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinOneHot(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_ASSIGN_OR_RETURN(BValue input, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(Bits lsb_prio, GetConstBits(node->args()[1]));
  XLS_ASSIGN_OR_RETURN(uint64_t lsb_prio_value, lsb_prio.ToUint64());

  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->OneHot(
        input, lsb_prio_value != 0 ? LsbOrMsb::kLsb : LsbOrMsb::kMsb, loc);
  });
  return absl::OkStatus();
}

absl::StatusOr<std::vector<BValue>>
FunctionConverter::GetSelectCasesForArrayLiteral(const Array* array) {
  std::vector<BValue> cases;
  for (Expr* member : array->members()) {
    XLS_RETURN_IF_ERROR(Visit(member));
    XLS_ASSIGN_OR_RETURN(BValue member_value, Use(member));
    cases.push_back(member_value);
  }

  if (array->has_ellipsis()) {
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type, ResolveType(array));
    const ArrayType* array_type = dynamic_cast<ArrayType*>(type.get());
    XLS_RET_CHECK_NE(array_type, nullptr);
    XLS_ASSIGN_OR_RETURN(int64_t array_size, array_type->size().GetAsInt64());
    while (cases.size() < array_size) {
      cases.push_back(cases.back());
    }
  }

  if (cases.empty()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Array %s was empty.", array->ToString()));
  }
  return cases;
}

absl::Status FunctionConverter::HandleBuiltinOneHotSel(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_RETURN_IF_ERROR(Visit(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue selector, Use(node->args()[0]));

  const Expr* cases_arg = node->args()[1];
  if (const auto* array = dynamic_cast<const Array*>(cases_arg)) {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> cases,
                         GetSelectCasesForArrayLiteral(array));
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->OneHotSelect(selector, cases, loc);
    });
    return absl::OkStatus();
  }

  XLS_RETURN_IF_ERROR(Visit(cases_arg));
  XLS_ASSIGN_OR_RETURN(BValue bvalue_cases_arg, Use(cases_arg));
  XLS_ASSIGN_OR_RETURN(xls::ArrayType * cases_arg_type,
                       bvalue_cases_arg.GetType()->AsArray());
  Def(node, [&](const SourceInfo& loc) {
    std::vector<BValue> cases;
    for (int64_t i = 0; i < cases_arg_type->size(); ++i) {
      BValue index = function_builder_->Literal(UBits(i, kUsizeBits), loc);
      BValue bvalue_case =
          function_builder_->ArrayIndex(bvalue_cases_arg, {index}, loc);
      cases.push_back(bvalue_case);
    }

    return function_builder_->OneHotSelect(selector, cases, loc);
  });

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinPrioritySel(
    const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 3);
  XLS_RETURN_IF_ERROR(Visit(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue selector, Use(node->args()[0]));

  const Expr* cases_arg = node->args()[1];
  if (const auto* array = dynamic_cast<const Array*>(cases_arg)) {
    XLS_ASSIGN_OR_RETURN(std::vector<BValue> cases,
                         GetSelectCasesForArrayLiteral(array));
    XLS_RETURN_IF_ERROR(Visit(node->args()[2]));
    XLS_ASSIGN_OR_RETURN(BValue default_value, Use(node->args()[2]));
    Def(node, [&](const SourceInfo& loc) {
      return function_builder_->PrioritySelect(selector, cases, default_value,
                                               loc);
    });
    return absl::OkStatus();
  }

  XLS_RETURN_IF_ERROR(Visit(cases_arg));
  XLS_ASSIGN_OR_RETURN(BValue bvalue_cases_arg, Use(cases_arg));
  XLS_ASSIGN_OR_RETURN(xls::ArrayType * cases_arg_type,
                       bvalue_cases_arg.GetType()->AsArray());
  XLS_RETURN_IF_ERROR(Visit(node->args()[2]));
  XLS_ASSIGN_OR_RETURN(BValue default_value, Use(node->args()[2]));
  Def(node, [&](const SourceInfo& loc) {
    std::vector<BValue> cases;
    for (int64_t i = 0; i < cases_arg_type->size(); ++i) {
      BValue index = function_builder_->Literal(UBits(i, kUsizeBits), loc);
      BValue bvalue_case =
          function_builder_->ArrayIndex(bvalue_cases_arg, {index}, loc);
      cases.push_back(bvalue_case);
    }

    return function_builder_->PrioritySelect(selector, cases, default_value,
                                             loc);
  });

  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinOrReduce(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->OrReduce(arg, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinRev(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->Reverse(arg, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinSignex(const Invocation* node) {
  VLOG(5) << "FunctionConverter::HandleBuiltinSignex: " << node->ToString();
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));

  std::optional<const Type*> maybe_lhs_type =
      current_type_info_->GetItem(node->args()[0]);
  XLS_RET_CHECK(maybe_lhs_type.has_value());
  XLS_ASSIGN_OR_RETURN(TypeDim lhs_total_bit_count,
                       maybe_lhs_type.value()->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t old_bit_count, lhs_total_bit_count.GetAsInt64());

  std::optional<const Type*> maybe_rhs_type =
      current_type_info_->GetItem(node->args()[1]);
  XLS_RET_CHECK(maybe_rhs_type.has_value());
  XLS_ASSIGN_OR_RETURN(TypeDim rhs_total_bit_count,
                       maybe_rhs_type.value()->GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t new_bit_count, rhs_total_bit_count.GetAsInt64());

  Def(node, [&](const SourceInfo& loc) {
    if (new_bit_count < old_bit_count) {
      return function_builder_->BitSlice(arg, /*start=*/0,
                                         /*width=*/new_bit_count, loc);
    }
    return ExtendBits(arg, new_bit_count, /*sign_extend=*/true, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinSMulp(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_ASSIGN_OR_RETURN(BValue lhs, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue rhs, Use(node->args()[1]));

  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->SMulp(lhs, rhs);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinUpdate(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 3);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue index, Use(node->args()[1]));
  XLS_ASSIGN_OR_RETURN(BValue new_value, Use(node->args()[2]));
  std::vector<BValue> indices;
  if (index.GetType()->IsTuple()) {
    XLS_ASSIGN_OR_RETURN(xls::TupleType * tuple_type,
                         index.GetType()->AsTuple());
    SourceInfo loc = ToSourceInfo(node->args()[1]->span());
    for (int64_t i = 0; i < tuple_type->size(); ++i) {
      indices.push_back(function_builder_->TupleIndex(index, i, loc));
    }
  } else {
    indices.push_back(index);
  }
  return DefWithStatus(node,
                       [&](const SourceInfo& loc) {
                         return function_builder_->ArrayUpdate(arg, new_value,
                                                               indices, loc);
                       })
      .status();
}

absl::Status FunctionConverter::HandleBuiltinUMulp(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 2);
  XLS_ASSIGN_OR_RETURN(BValue lhs, Use(node->args()[0]));
  XLS_ASSIGN_OR_RETURN(BValue rhs, Use(node->args()[1]));

  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->UMulp(lhs, rhs);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::HandleBuiltinXorReduce(const Invocation* node) {
  XLS_RET_CHECK_EQ(node->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(BValue arg, Use(node->args()[0]));
  Def(node, [&](const SourceInfo& loc) {
    return function_builder_->XorReduce(arg, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::CastToArray(const Cast* node,
                                            const ArrayType& output_type) {
  XLS_RET_CHECK(!IsBitsConstructor(output_type.element_type()));

  XLS_ASSIGN_OR_RETURN(BValue bits, Use(node->expr()));

  std::vector<BValue> slices;
  XLS_ASSIGN_OR_RETURN(TypeDim element_bit_count_dim,
                       output_type.element_type().GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t element_bit_count,
                       TypeDim::GetAs64Bits(element_bit_count_dim.value()));

  XLS_ASSIGN_OR_RETURN(int64_t array_size,
                       TypeDim::GetAs64Bits(output_type.size().value()));
  // MSb becomes lowest-indexed array element.
  slices.reserve(array_size);
  for (int64_t i = 0; i < array_size; ++i) {
    slices.push_back(
        function_builder_->BitSlice(bits, /*start=*/i * element_bit_count,
                                    /*width=*/element_bit_count));
  }
  std::reverse(slices.begin(), slices.end());
  xls::Type* element_type = package()->GetBitsType(element_bit_count);
  Def(node, [this, &slices, element_type](const SourceInfo& loc) {
    return function_builder_->Array(slices, element_type, loc);
  });
  return absl::OkStatus();
}

absl::Status FunctionConverter::CastFromArray(const Cast* node,
                                              const Type& output_type) {
  XLS_ASSIGN_OR_RETURN(BValue array, Use(node->expr()));
  XLS_ASSIGN_OR_RETURN(xls::Type * input_type, ResolveTypeToIr(node->expr()));
  xls::ArrayType* array_type = input_type->AsArrayOrDie();
  const int64_t array_size = array_type->size();
  std::vector<BValue> pieces;
  for (int64_t i = 0; i < array_size; ++i) {
    BValue index = function_builder_->Literal(UBits(i, kUsizeBits));
    pieces.push_back(function_builder_->ArrayIndex(array, {index}));
  }
  Def(node, [this, &pieces](const SourceInfo& loc) {
    return function_builder_->Concat(pieces, loc);
  });
  return absl::OkStatus();
}

absl::StatusOr<FunctionConverter::DerefVariant>
FunctionConverter::DerefStructOrEnum(TypeDefinition node) {
  while (std::holds_alternative<TypeAlias*>(node)) {
    auto* type_alias = std::get<TypeAlias*>(node);
    TypeAnnotation& annotation = type_alias->type_annotation();
    if (auto* type_ref_annotation =
            dynamic_cast<TypeRefTypeAnnotation*>(&annotation)) {
      node = type_ref_annotation->type_ref()->type_definition();
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unhandled typedef for resolving to struct-or-enum: ",
                       annotation.ToString()));
    }
  }

  if (std::holds_alternative<StructDef*>(node)) {
    return std::get<StructDef*>(node);
  }
  if (std::holds_alternative<EnumDef*>(node)) {
    return std::get<EnumDef*>(node);
  }

  if (std::holds_alternative<ProcDef*>(node)) {
    return std::get<ProcDef*>(node);
  }

  if (std::holds_alternative<UseTreeEntry*>(node)) {
    auto* use_tree_entry = std::get<UseTreeEntry*>(node);
    std::optional<NameDef*> leaf = use_tree_entry->GetLeafNameDef();
    XLS_RET_CHECK(leaf.has_value());
    XLS_ASSIGN_OR_RETURN(
        const ImportedInfo* info,
        current_type_info_->GetImportedOrError(use_tree_entry));
    ScopedTypeInfoSwap stis(this, info->type_info);
    XLS_ASSIGN_OR_RETURN(TypeDefinition td, info->module->GetTypeDefinition(
                                                (*leaf)->identifier()));
    return DerefStructOrEnum(td);
  }

  XLS_RET_CHECK(std::holds_alternative<ColonRef*>(node));
  auto* colon_ref = std::get<ColonRef*>(node);
  std::optional<ImportSubject> import = colon_ref->ResolveImportSubject();
  XLS_RET_CHECK(import.has_value());
  absl::optional_ref<const ImportedInfo> info =
      current_type_info_->GetImported(import.value());
  Module* imported_mod = info->module;
  ScopedTypeInfoSwap stis(this, info->type_info);
  XLS_ASSIGN_OR_RETURN(TypeDefinition td,
                       imported_mod->GetTypeDefinition(colon_ref->attr()));
  // Recurse to resolve the typedef within the imported module.
  return DerefStructOrEnum(td);
}

absl::StatusOr<EnumDef*> FunctionConverter::DerefEnum(TypeDefinition node) {
  XLS_ASSIGN_OR_RETURN(DerefVariant v, DerefStructOrEnum(node));
  XLS_RET_CHECK(std::holds_alternative<EnumDef*>(v));
  return std::get<EnumDef*>(v);
}

absl::StatusOr<std::unique_ptr<Type>> FunctionConverter::ResolveType(
    const AstNode* node) {
  XLS_RET_CHECK_NE(current_type_info_, nullptr);
  std::optional<const Type*> t = current_type_info_->GetItem(node);
  if (!t.has_value()) {
    return IrConversionErrorStatus(
        node->GetSpan(),
        absl::StrFormat("Failed to convert IR because type was missing for AST "
                        "node: %s (kind: %s)",
                        node->ToString(), AstNodeKindToString(node->kind())),
        file_table());
  }

  return (*t)->CloneToUnique();
}

absl::StatusOr<Value> FunctionConverter::GetConstValue(
    const AstNode* node) const {
  std::optional<IrValue> ir_value = GetNodeToIr(node);
  XLS_RET_CHECK(ir_value.has_value())
      << "AST node had no associated IR value: %s" << node->ToString() << "@"
      << SpanToString(node->GetSpan(), file_table());
  XLS_RET_CHECK(std::holds_alternative<CValue>(*ir_value))
      << "AST node had a non-const IR value: " << node->ToString();
  return std::get<CValue>(*ir_value).ir_value;
}

absl::StatusOr<Bits> FunctionConverter::GetConstBits(
    const AstNode* node) const {
  XLS_ASSIGN_OR_RETURN(Value value, GetConstValue(node));
  return value.GetBitsWithStatus();
}

absl::StatusOr<xls::Type*> FunctionConverter::ResolveTypeToIr(
    const AstNode* node) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type, ResolveType(node));
  return TypeToIr(package_data_.conversion_info->package.get(), *type,
                  ParametricEnv(parametric_env_map_));
}

absl::StatusOr<std::optional<ConstantDef*>> TryResolveConstantDef(
    std::string_view identifier, UseTreeEntry* use_tree_entry,
    TypeInfo& type_info, const ImportData& import_data) {
  // `use foo;` names the whole module, not a constant within it.
  if (import_data.GetUseImportedModuleInfo(use_tree_entry).has_value()) {
    return std::nullopt;
  }
  XLS_ASSIGN_OR_RETURN(ImportedInfo * info,
                       type_info.GetImportedOrError(use_tree_entry));
  std::optional<ModuleMember*> member =
      info->module->FindMemberWithName(identifier);
  XLS_RET_CHECK(member.has_value())
      << "Failed to find constant named: `" << identifier << "` in module: `"
      << info->module->name() << "`";
  if (std::holds_alternative<ConstantDef*>(*member.value())) {
    auto* result = std::get<ConstantDef*>(*member.value());
    return result;
  }
  return std::nullopt;
}

absl::StatusOr<std::vector<ConstantDef*>> GetConstantDepFreevars(
    AstNode* node, TypeInfo& type_info, const ImportData& import_data) {
  Span span = node->GetSpan().value();
  FreeVariables free_variables = GetFreeVariablesByPos(node, &span.start());
  std::vector<std::pair<std::string, AnyNameDef>> freevars =
      free_variables.GetNameDefTuples();
  std::vector<ConstantDef*> constant_deps;
  for (const auto& [identifier, any_name_def] : freevars) {
    if (std::holds_alternative<BuiltinNameDef*>(any_name_def)) {
      continue;
    }
    const auto* name_def = std::get<const NameDef*>(any_name_def);

    // If this is a direct module reference we skip it.
    if (std::optional<Type*> type = type_info.GetItem(name_def);
        type.has_value() && type.value()->IsModule()) {
      continue;
    }

    AstNode* definer = name_def->definer();
    if (auto* use_tree_entry = dynamic_cast<UseTreeEntry*>(definer)) {
      XLS_ASSIGN_OR_RETURN(std::optional<ConstantDef*> constant_def,
                           TryResolveConstantDef(identifier, use_tree_entry,
                                                 type_info, import_data));
      if (constant_def.has_value()) {
        XLS_ASSIGN_OR_RETURN(auto sub_deps,
                             GetConstantDepFreevars(constant_def.value(),
                                                    type_info, import_data));
        constant_deps.insert(constant_deps.end(), sub_deps.begin(),
                             sub_deps.end());
        constant_deps.push_back(constant_def.value());
      }
    } else if (auto* constant_def = dynamic_cast<ConstantDef*>(definer)) {
      XLS_ASSIGN_OR_RETURN(
          auto sub_deps,
          GetConstantDepFreevars(constant_def, type_info, import_data));
      constant_deps.insert(constant_deps.end(), sub_deps.begin(),
                           sub_deps.end());
      constant_deps.push_back(constant_def);
    } else if (auto* enum_def = dynamic_cast<EnumDef*>(definer)) {
      XLS_ASSIGN_OR_RETURN(
          auto sub_deps,
          GetConstantDepFreevars(enum_def, type_info, import_data));
      constant_deps.insert(constant_deps.end(), sub_deps.begin(),
                           sub_deps.end());
    } else {
      // Not something we recognize as needing free variable analysis.
    }
  }
  return constant_deps;
}

}  // namespace xls::dslx
