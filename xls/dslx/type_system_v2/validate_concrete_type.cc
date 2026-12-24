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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/substitute.h"
#include "absl/types/variant.h"
#include "re2/re2.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/constexpr_evaluator.h"
#include "xls/dslx/domain_utils.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/exhaustiveness/match_exhaustiveness_checker.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/ast_node_visitor_with_default.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/type_system/deduce_utils.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system/unwrap_meta_type.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/warning_collector.h"
#include "xls/dslx/warning_kind.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"

namespace xls::dslx {
namespace {

bool ContainsConstructorPattern(const PatternTree& pattern) {
  if (std::holds_alternative<SumVariantPayloadPattern*>(pattern)) {
    return true;
  }
  if (const auto* tuple = std::get_if<TuplePattern*>(&pattern)) {
    for (const PatternTree& member : (*tuple)->members()) {
      if (ContainsConstructorPattern(member)) {
        return true;
      }
    }
  } else if (const auto* fields = std::get_if<StructPattern*>(&pattern)) {
    for (const auto& [name, member] : (*fields)->fields()) {
      if (ContainsConstructorPattern(member)) {
        return true;
      }
    }
  }
  return false;
}

// Returns whether `type` is a `Source`/`Sink` io object, or an array or tuple
// that contains one.
bool ContainsIoObject(const Type& type) {
  if (type.IsStruct()) {
    return IsBuiltinIoObjectDef(&type.AsStruct().nominal_type());
  }
  if (type.IsArray()) {
    return ContainsIoObject(type.AsArray().element_type());
  }
  if (type.IsTuple()) {
    for (const std::unique_ptr<Type>& member : type.AsTuple().members()) {
      if (ContainsIoObject(*member)) {
        return true;
      }
    }
  }
  return false;
}

bool SupportsEquality(const Type& type, const ImportData& import_data) {
  if (IsBitsLike(type) || type.IsEnum()) {
    return true;
  }
  if (type.IsArray()) {
    return SupportsEquality(type.AsArray().element_type(), import_data);
  }
  auto member_supports_equality = [&](const std::unique_ptr<Type>& member) {
    return SupportsEquality(*member, import_data);
  };
  if (type.IsTuple()) {
    return absl::c_all_of(type.AsTuple().members(), member_supports_equality);
  }
  if (type.IsStruct()) {
    const StructType& struct_type = type.AsStruct();
    return !IsBuiltinIoObjectDef(&struct_type.nominal_type()) &&
           !IsProcDefStateType(type, import_data) &&
           absl::c_all_of(struct_type.members(), member_supports_equality);
  }
  return false;
}

absl::StatusOr<BitsLikeProperties> GetBitsLikeOrError(
    const Expr* node, const Type* type, const FileTable& file_table) {
  std::optional<BitsLikeProperties> bits_like = GetBitsLike(*type);
  if (!bits_like.has_value()) {
    return TypeInferenceErrorStatus(
        node->span(), type,
        "Operation can only be applied to bits-typed operands.", file_table);
  }
  return *bits_like;
}

absl::Status ValidateCoverBuiltinInvocation(const FileTable& file_table,
                                            const Invocation* invocation) {
  // Make sure that the coverpoint's identifier is valid in both Verilog
  // and DSLX - notably, we don't support Verilog escaped strings.
  // TODO(rspringer): 2021-05-26: Ensure only one instance of an identifier
  // in a design.
  String* identifier_node = dynamic_cast<String*>(invocation->args()[0]);
  if (identifier_node == nullptr) {
    return TypeInferenceErrorStatus(
        invocation->args()[0]->span(), nullptr,
        absl::StrCat(invocation->args()[0]->ToString(),
                     " is not a string literal"),
        file_table);
  }

  if (identifier_node->text().empty()) {
    return InvalidIdentifierErrorStatus(
        invocation->span(), "An identifier must be specified with a cover! op.",
        file_table);
  }

  std::string identifier = identifier_node->text();
  if (identifier[0] == '\\') {
    return InvalidIdentifierErrorStatus(
        invocation->span(), "Verilog escaped strings are not supported.",
        file_table);
  }

  // We don't support Verilog "escaped strings", so we only have to worry
  // about regular identifier matching.
  if (!RE2::FullMatch(identifier, "[a-zA-Z_][a-zA-Z0-9$_]*")) {
    return InvalidIdentifierErrorStatus(
        invocation->span(),
        "A coverpoint identifier must start with a letter or underscore, "
        "and otherwise consist of letters, digits, underscores, and/or "
        "dollar signs.",
        file_table);
  }

  return absl::OkStatus();
}

// A non-recursive visitor that contains per-node-type handlers for
// `ValidateConcreteType`.
class TypeValidator : public AstNodeVisitorWithDefault {
 public:
  explicit TypeValidator(
      const InferenceTable& table,
      std::optional<const ParametricContext*> parametric_context,
      const Type* type, const TypeInfo& ti, WarningCollector& warning_collector,
      const ImportData& import_data, const FileTable& file_table)
      : table_(table),
        parametric_context_(parametric_context),
        type_(type),
        ti_(ti),
        warning_collector_(warning_collector),
        import_data_(import_data),
        file_table_(file_table) {}

  absl::Status HandleNumber(const Number* literal) override {
    // A literal can have its own explicit type annotation that ultimately
    // doesn't even fit the hard coded value. For example, `u4:0xffff`, or
    // something more subtly wrong, like `uN[N]:0xffff`, where N proves to be
    // too small.
    if (std::optional<BitsLikeProperties> bits_like = GetBitsLike(*type_);
        bits_like.has_value()) {
      XLS_RETURN_IF_ERROR(
          TryEnsureFitsInType(*literal, bits_like.value(), *type_));
      return DefaultHandler(literal);
    }
    return TypeInferenceErrorStatus(
        literal->span(), type_,
        "Non-bits type used to define a numeric literal.", file_table_);
  }

  absl::Status HandleArray(const Array* array) override {
    if (type_->HasToken()) {
      return TypeInferenceErrorStatus(array->span(), type_,
                                      "tokens cannot be placed in arrays.",
                                      file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status HandleNameRef(const NameRef* ref) override {
    if (IsNameRefToParametricFunction(ref) && !type_->IsFunction()) {
      // Bare parametric function references that are not invocations don't get
      // typechecked the normal way, because we only annotate their types when
      // invocations are encountered, hence the need for a check here.
      return TypeInferenceErrorStatus(
          ref->span(), type_,
          absl::Substitute("Expected type `$0` but got `$1`, which is a "
                           "parametric function not being invoked.",
                           type_->ToString(), ref->ToString()),
          file_table_);
    }
    return DefaultHandler(ref);
  }

  absl::Status HandleBinop(const Binop* binop) override {
    const BinopKind kind = binop->binop_kind();
    if (GetBinopComparisonKinds().contains(kind)) {
      // Both operands have the same type, while the result is always bool.
      XLS_ASSIGN_OR_RETURN(const Type* operand_type,
                           ti_.GetItemOrError(binop->lhs()));
      if (kind == BinopKind::kEq || kind == BinopKind::kNe) {
        XLS_RETURN_IF_ERROR(ValidateEqualityOperand(
            binop->op_span(), BinopKindFormat(kind), *operand_type));
      } else if (!IsBitsLike(*operand_type)) {
        return TypeInferenceErrorStatus(
            binop->op_span(), nullptr,
            absl::StrFormat(
                "Operator '%s' requires bits-typed operands, got %s.",
                BinopKindFormat(kind), operand_type->ToString()),
            file_table_);
      }
    }
    if ((GetBinopSameTypeKinds().contains(kind) ||
         GetBinopShifts().contains(kind)) &&
        !IsBitsLike(*type_)) {
      return TypeInferenceErrorStatus(
          binop->span(), type_,
          "Binary operations can only be applied to bits-typed operands.",
          file_table_);
    }
    if (GetBinopLogicalKinds().contains(kind) &&
        !IsBitsLikeWithNBitsAndSignedness(*type_, false, 1)) {
      return TypeInferenceErrorStatus(binop->span(), type_,
                                      "Logical binary operations can only be "
                                      "applied to boolean operands.",
                                      file_table_);
    }
    // Confirm that the shift amount is unsigned and fits in the lhs type.
    if (GetBinopShifts().contains(kind)) {
      XLS_RETURN_IF_ERROR(ValidateBinopShift(*binop));
    }
    if (kind == BinopKind::kConcat) {
      return ValidateConcatOperandTypes(*binop);
    }
    return DefaultHandler(binop);
  }

  absl::Status HandleUnop(const Unop* unop) override {
    if (!IsBitsLike(*type_)) {
      return TypeInferenceErrorStatus(
          unop->span(), type_,
          "Unary operations can only be applied to bits-typed operands.",
          file_table_);
    }
    return DefaultHandler(unop);
  }

  absl::Status HandleIndex(const Index* index) override {
    XLS_RETURN_IF_ERROR(absl::visit(
        Visitor{[&](Slice* slice) { return ValidateSliceLhs(index); },
                [&](WidthSlice* width_slice) -> absl::Status {
                  return ValidateSliceLhs(index);
                },
                [&](Expr* expr) { return ValidateNonSliceIndex(index); }},
        index->rhs()));
    return DefaultHandler(index);
  }

  absl::Status HandleTupleIndex(const TupleIndex* tuple_index) override {
    const Type& lhs_type = **ti_.GetItem(tuple_index->lhs());
    const Type& rhs_type = **ti_.GetItem(tuple_index->index());
    XLS_RETURN_IF_ERROR(
        ValidateTupleTypeForIndex(*tuple_index, lhs_type, file_table_));
    XLS_RETURN_IF_ERROR(
        ValidateTupleIndex(*tuple_index, lhs_type, rhs_type, ti_, file_table_));
    return DefaultHandler(tuple_index);
  }

  absl::Status HandleInvocation(const Invocation* invocation) override {
    using BuiltinValidator =
        absl::Status (TypeValidator::*)(const Invocation&, const FunctionType&);
    static const auto* builtin_validators =
        new absl::flat_hash_map<std::string_view, BuiltinValidator>{
            {"assert_eq", &TypeValidator::ValidateEqualityAssertion},
            {"assert_ne", &TypeValidator::ValidateEqualityAssertion},
            {"cover!", &TypeValidator::ValidateCoverInvocation},
            {"decode", &TypeValidator::ValidateDecodeInvocation},
            {"encode", &TypeValidator::ValidateEncodeOrOneHotInvocation},
            {"one_hot", &TypeValidator::ValidateEncodeOrOneHotInvocation},
            {"update", &TypeValidator::ValidateUpdateInvocation},
            {"widening_cast", &TypeValidator::ValidateWideningCastInvocation}};

    std::optional<std::string_view> builtin =
        GetBuiltinFnName(invocation->callee());
    if (builtin.has_value()) {
      const auto it = builtin_validators->find(*builtin);
      if (it != builtin_validators->end()) {
        const auto& signature =
            (*ti_.GetItem(invocation->callee()))->AsFunction();
        return (this->*it->second)(*invocation, signature);
      }
    }
    return DefaultHandler(invocation);
  }

  absl::Status HandleStructDef(const StructDef* node) override {
    return HandleStructDefBaseInternal(node);
  }

  absl::Status HandleProcDef(const ProcDef* node) override {
    return HandleStructDefBaseInternal(node);
  }

  absl::Status HandleFormatMacro(const FormatMacro* macro) override {
    for (const Expr* arg : macro->args()) {
      const Type& type = **ti_.GetItem(arg);
      XLS_RETURN_IF_ERROR(
          ValidateFormatMacroArgument(type, arg->span(), file_table_));
    }
    return absl::OkStatus();
  }

  absl::Status HandleSplatStructInstance(
      const SplatStructInstance* splat) override {
    XLS_ASSIGN_OR_RETURN(Type * type, ti_.GetItemOrError(splat->splatted()));
    if (splat->members().size() == type->AsStruct().size()) {
      warning_collector_.Add(
          splat->splatted()->span(), WarningKind::kUselessStructSplat,
          absl::StrFormat(
              "'Splatted' struct instance has all members of struct "
              "defined, consider removing the `..%s`",
              splat->splatted()->ToString()));
    }
    return absl::OkStatus();
  }

  absl::Status HandleCast(const Cast* cast) override {
    // For a cast node we have to validate that the types being cast to/from are
    // compatible via the `IsAcceptableCast` predicate.

    // Retrieve the type of the operand from the TypeInfo.
    std::optional<const Type*> from_type = ti_.GetItem(cast->expr());
    XLS_RET_CHECK(from_type.has_value());
    XLS_RET_CHECK(from_type.value() != nullptr);
    XLS_RET_CHECK(type_ != nullptr);

    const Type& to_type = *type_;
    if (!IsAcceptableCast(*from_type.value(), to_type)) {
      return TypeInferenceErrorStatus(
          cast->span(), type_,
          absl::Substitute("Cannot cast from type `$0` to type `$1`",
                           from_type.value()->ToString(), to_type.ToString()),
          file_table_);
    }
    return DefaultHandler(cast);
  }

  // Io object (`Source`/`Sink`) members of a proc are default-initialized, so
  // they cannot be passed in through the proc's constructor.
  absl::Status HandleParam(const Param* node) override {
    XLS_ASSIGN_OR_RETURN(bool is_proc_def_constructor_param,
                         IsProcDefConstructorParam(node));
    if (is_proc_def_constructor_param && ContainsIoObject(*type_)) {
      return TypeInferenceErrorStatus(
          node->span(), type_,
          absl::Substitute(
              "Proc constructor parameter `$0` contains a Source or Sink, "
              "which are default-initialized and cannot be passed to a proc "
              "constructor.",
              node->ToString()),
          file_table_);
    }
    return DefaultHandler(node);
  }

  absl::Status HandleFunction(const Function* node) override {
    XLS_ASSIGN_OR_RETURN(bool is_proc_def_next,
                         IsProcDefNextFunction(node, import_data_));
    if (is_proc_def_next) {
      return ValidateProcDefNextFunction(node);
    }

    XLS_RETURN_IF_ERROR(DefaultHandler(node));

    AstNode* parent = node->parent();
    if (parent != nullptr && parent->kind() == AstNodeKind::kFuzzTestFunction) {
      const auto* ftf = absl::down_cast<const FuzzTestFunction*>(parent);
      if (ftf->domains().has_value()) {
        XLS_RETURN_IF_ERROR(ValidateFunctionDomains(*node, *ftf->domains(), ti_,
                                                    warning_collector_,
                                                    import_data_, file_table_));
      }
    }
    if (node->tabulate_domains().has_value()) {
      XLS_RETURN_IF_ERROR(ValidateFunctionDomains(
          *node, *node->tabulate_domains(), ti_, warning_collector_,
          import_data_, file_table_));
    }

    return absl::OkStatus();
  }

  // TODO: In type_annotation_resolver.cc ResolveElementType, if the container
  // type of ElementTypeNotation is not a subscriptable type, it just returns
  // the container type without reporting an error, so it must be checked here.
  // This check can be removed after figuring out the reasoning behind that.
  absl::Status HandleFor(const For* forexpr) override {
    const Type* type = *ti_.GetItem(forexpr->iterable());
    if (!type->IsArray()) {
      return TypeInferenceErrorStatus(
          forexpr->iterable()->span(), type,
          absl::Substitute("Expect array type annotation on a for loop's "
                           "iterable, got `$0`.",
                           type->ToString()),
          file_table_);
    }
    return DefaultHandler(forexpr);
  }

  absl::Status HandleQuickCheck(const QuickCheck* node) override {
    std::optional<const Type*> fn_return_type = ti_.GetItem(node->fn()->body());
    XLS_RET_CHECK(fn_return_type.has_value());
    std::optional<BitsLikeProperties> fn_return_type_bits_like =
        GetBitsLike(**fn_return_type);
    std::optional<BitsLikeProperties> node_bits_like = GetBitsLike(*type_);
    XLS_RET_CHECK(node_bits_like.has_value());
    if (*node_bits_like != *fn_return_type_bits_like) {
      return TypeMismatchErrorStatus(*type_, **fn_return_type, node->span(),
                                     node->fn()->body()->span(), file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status HandleMatch(const Match* node) override {
    std::optional<const Type*> matched_type = ti_.GetItem(node->matched());
    XLS_RET_CHECK(matched_type.has_value());

    Type* matched = const_cast<Type*>(*matched_type);
    MatchExhaustivenessChecker exhaustiveness_checker(
        node->matched()->span(), import_data_, ti_, *matched);

    // Compare declarations here because a qualifier can depend on a type
    // argument. Spellings alone are checked while populating the table.
    absl::flat_hash_map<const NameDef*, Span> seen_enum_members;
    for (MatchArm* arm : node->arms()) {
      for (const PatternTree& pattern : arm->patterns()) {
        if (const auto* ref = std::get_if<ColonRef*>(&pattern)) {
          XLS_ASSIGN_OR_RETURN(std::optional<const NameDef*> member,
                               ResolveEnumMember(*ref));
          if (member.has_value()) {
            auto [it, inserted] =
                seen_enum_members.try_emplace(*member, (*ref)->span());
            if (!inserted) {
              return DuplicateMatchPatternErrorStatus(
                  it->second, (*ref)->span(), (*ref)->ToString(), file_table_);
            }
          }
        }
        if (node->IsConst()) {
          continue;
        }
        if (ContainsConstructorPattern(pattern)) {
          return TypeInferenceErrorStatus(
              GetPatternSpan(pattern), matched,
              "Constructor patterns are not supported before semantic-sum "
              "pattern typechecking is enabled.",
              file_table_);
        }
        bool exhaustive_before = exhaustiveness_checker.IsExhaustive();
        exhaustiveness_checker.AddPattern(pattern);
        if (exhaustive_before) {
          warning_collector_.Add(
              GetPatternSpan(pattern), WarningKind::kAlreadyExhaustiveMatch,
              "Match is already exhaustive before this pattern");
        }
      }
    }

    if (!node->IsConst() && !exhaustiveness_checker.IsExhaustive()) {
      std::optional<InterpValue> sample =
          exhaustiveness_checker.SampleSimplestUncoveredValue();
      XLS_RET_CHECK(sample.has_value());
      return MatchNotExhaustiveStatus(node->span(), matched, *sample,
                                      file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status HandleRange(const Range* range) override {
    const ParametricEnv env = table_.GetParametricEnv(parametric_context_);
    XLS_ASSIGN_OR_RETURN(
        InterpValue start,
        ConstexprEvaluator::EvaluateToValue(
            const_cast<ImportData*>(&import_data_), const_cast<TypeInfo*>(&ti_),
            &warning_collector_, env, range->start()));
    XLS_ASSIGN_OR_RETURN(
        InterpValue end,
        ConstexprEvaluator::EvaluateToValue(
            const_cast<ImportData*>(&import_data_), const_cast<TypeInfo*>(&ti_),
            &warning_collector_, env, range->end()));

    // Allow empty range
    if (!range->inclusive_end() && start.Eq(end)) {
      return absl::OkStatus();
    }
    // In TIv1 we only warn for ranges in match arm that is empty.
    if (range->has_pattern_semantics()) {
      if (start.Gt(end)->IsTrue()) {
        warning_collector_.Add(
            range->span(), WarningKind::kEmptyRangeLiteral,
            absl::StrFormat("`%s` from `%s` to `%s` is an empty range",
                            range->ToString(), start.ToString(),
                            end.ToString()));
      }
      return absl::OkStatus();
    }

    if (start.Gt(end)->IsTrue()) {
      return RangeStartGreaterThanEndErrorStatus(range->span(), range, start,
                                                 end, file_table_);
    }
    XLS_ASSIGN_OR_RETURN(InterpValue diff, end.Sub(start));
    if (range->inclusive_end()) {
      diff = InterpValue::MakeUnsigned(diff.GetBitsOrDie());
      XLS_ASSIGN_OR_RETURN(diff, diff.IncrementZeroExtendIfOverflow());
    }
    if (!diff.FitsInNBitsUnsigned(32)) {
      return RangeTooLargeErrorStatus(range->span(), range, diff, file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status DefaultHandler(const AstNode* node) override {
    if (node->parent() != nullptr &&
        node->parent()->kind() == AstNodeKind::kBinop) {
      if (const auto* binop = absl::down_cast<Binop*>(node->parent());
          binop->binop_kind() == BinopKind::kConcat &&
          (binop->lhs() == node || binop->rhs() == node)) {
        XLS_RETURN_IF_ERROR(
            PreValidateConcatOperand(absl::down_cast<const Expr*>(node)));
      }
    }
    return absl::OkStatus();
  }

 private:
  // Follow the qualifier, since a struct constant can have enum type without
  // being a member of that enum.
  absl::StatusOr<std::optional<const NameDef*>> ResolveEnumMember(
      const ColonRef* ref) const {
    XLS_ASSIGN_OR_RETURN(std::optional<const EnumDef*> enum_def,
                         GetEnumDefForSubject(ref, import_data_));
    if (!enum_def.has_value() && parametric_context_.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          std::optional<const TypeVariableTypeAnnotation*> type_variable,
          GetTypeVariableTypeAnnotationForSubject(ref, import_data_));
      if (type_variable.has_value()) {
        const auto* name_def = std::get<const NameDef*>(
            (*type_variable)->type_variable()->name_def());
        XLS_ASSIGN_OR_RETURN(
            TypeAnnotation * actual_type,
            table_.GetGenericType(parametric_context_, name_def));
        XLS_ASSIGN_OR_RETURN(enum_def, GetEnumDef(actual_type, import_data_));
      }
    }
    if (enum_def.has_value()) {
      for (const EnumMember& member : (*enum_def)->values()) {
        if (member.name_def->identifier() == ref->attr()) {
          return member.name_def;
        }
      }
    }
    return std::nullopt;
  }

  absl::Status HandleStructDefBaseInternal(const StructDefBase* def) {
    if (type_->IsProc()) {
      return absl::OkStatus();
    }
    for (const StructMemberNode* member : def->members()) {
      XLS_ASSIGN_OR_RETURN(const Type* member_type, ti_.GetItemOrError(member));
      if (member_type->IsProc()) {
        return TypeInferenceErrorStatus(
            member->span(), type_, "Structs cannot contain procs as members.",
            file_table_);
      }
    }
    return absl::OkStatus();
  }

  absl::Status ValidateBinopShift(const Binop& binop) {
    XLS_ASSIGN_OR_RETURN(Type * rhs_type, ti_.GetItemOrError(binop.rhs()));
    XLS_ASSIGN_OR_RETURN(
        BitsLikeProperties rhs_bits_like,
        GetBitsLikeOrError(binop.rhs(), rhs_type, file_table_));
    XLS_ASSIGN_OR_RETURN(bool rhs_is_signed,
                         rhs_bits_like.is_signed.GetAsBool());
    if (rhs_is_signed) {
      return TypeInferenceErrorStatus(binop.rhs()->span(), rhs_type,
                                      "Shift amount must be unsigned.",
                                      file_table_);
    }
    XLS_ASSIGN_OR_RETURN(Type * lhs_type, ti_.GetItemOrError(binop.lhs()));
    XLS_ASSIGN_OR_RETURN(
        BitsLikeProperties lhs_bits_like,
        GetBitsLikeOrError(binop.lhs(), lhs_type, file_table_));

    // Note that a symbolic over-shift was intentionally allowed by v1 on the
    // basis that it is less obviously erroneous. A named constant may be used
    // in multiple contexts.
    if (binop.rhs()->kind() == AstNodeKind::kNumber) {
      XLS_ASSIGN_OR_RETURN(InterpValue rhs_value,
                           ti_.GetConstExpr(binop.rhs()));
      XLS_ASSIGN_OR_RETURN(Bits rhs_bits, rhs_value.GetBits());
      const TypeDim& lhs_size = lhs_bits_like.size;
      XLS_ASSIGN_OR_RETURN(int64_t lhs_bits_count, lhs_size.GetAsInt64());
      if (bits_ops::ULessThan(UBits(lhs_bits_count, 64), rhs_bits)) {
        return TypeInferenceErrorStatus(
            binop.rhs()->span(), rhs_type,
            absl::StrFormat("Shifting a %d-bit value (`%s`) by a constexpr "
                            "shift of %s exceeds its bit width.",
                            lhs_bits_count, lhs_type->ToString(),
                            rhs_value.ToHumanString()),
            file_table_);
      }
    }
    return absl::OkStatus();
  }

  // Checks for pitfalls with a concat operand. This is meant to be used on the
  // operands at the time of their own validation, which is before the concat
  // node itself is concretized. If we were to defer it until the concat node is
  // concretized and validated itself, then in a case like
  //   `let x: s2 = s1:0 ++ s1:1`
  // it would be unification of the s2 and the automatic u2 type of the concat
  // result that would fail, yielding a more puzzling error.
  absl::Status PreValidateConcatOperand(const Expr* expr) {
    std::optional<BitsLikeProperties> bits_like = GetBitsLike(*type_);
    if (bits_like.has_value()) {
      XLS_ASSIGN_OR_RETURN(bool is_signed, bits_like->is_signed.GetAsBool());
      if (is_signed) {
        return TypeInferenceErrorStatus(
            expr->span(), nullptr,
            absl::StrCat("Concatenation requires operand types to both be "
                         "unsigned bits; got: ",
                         type_->ToString()),
            file_table_);
      }
      return absl::OkStatus();
    }
    if (!type_->IsArray()) {
      return TypeInferenceErrorStatus(
          expr->span(), type_,
          absl::StrCat("Concatenation requires operand types to be either "
                       "both-arrays or both-bits; got: ",
                       type_->ToString()),
          file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status ValidateConcatOperandTypes(const Binop& concat) {
    const Type* lhs = *ti_.GetItem(concat.lhs());
    const Type* rhs = *ti_.GetItem(concat.rhs());
    std::optional<BitsLikeProperties> lhs_bits_like = GetBitsLike(*lhs);
    std::optional<BitsLikeProperties> rhs_bits_like = GetBitsLike(*rhs);
    if (lhs_bits_like.has_value() && rhs_bits_like.has_value()) {
      // Bits-like operands would have been validated in detail by
      // `PreValidateConcatOperand` when those operands are concretized and
      // validated, which is before the Binop we are currently processing.
      return absl::OkStatus();
    }
    bool lhs_is_array = lhs->IsArray() && !lhs_bits_like.has_value();
    bool rhs_is_array = rhs->IsArray() && !rhs_bits_like.has_value();

    if (lhs_is_array != rhs_is_array) {
      return TypeInferenceErrorStatus(
          concat.span(), nullptr,
          absl::StrFormat("Attempting to concatenate array/non-array "
                          "values together; got lhs: `%s`; rhs: `%s`.",
                          lhs->ToString(), rhs->ToString()),
          file_table_);
    }

    if (lhs_is_array) {
      const auto* lhs_array = absl::down_cast<const ArrayType*>(lhs);
      const auto* rhs_array = absl::down_cast<const ArrayType*>(rhs);
      if (lhs_array->element_type() != rhs_array->element_type()) {
        return TypeMismatchErrorStatus(
            lhs_array->element_type(), rhs_array->element_type(),
            concat.lhs()->span(), concat.rhs()->span(), file_table_);
      }
      return absl::OkStatus();
    }

    if (lhs->HasEnum() || rhs->HasEnum()) {
      return TypeInferenceErrorStatus(
          concat.span(), nullptr,
          absl::StrFormat("Enum values must be cast to unsigned bits before "
                          "concatenation; got lhs: `%s`; rhs: `%s`",
                          lhs->ToString(), rhs->ToString()),
          file_table_);
    }
    return TypeInferenceErrorStatus(
        concat.span(), nullptr,
        absl::StrFormat(
            "Concatenation requires operand types to be "
            "either both-arrays or both-bits; got lhs: `%s`; rhs: `%s`",
            lhs->ToString(), rhs->ToString()),
        file_table_);
  }

  absl::Status ValidateProcDefNextFunction(const Function* f) {
    XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> proc,
                         GetStructOrProcDef(f, import_data_));
    XLS_RET_CHECK(proc.has_value());

    const FunctionType& type = type_->AsFunction();
    if (!type.return_type().IsUnit()) {
      return TypeInferenceErrorStatus(f->return_type()->span(), nullptr,
                                      "The next() function of a `proc` with an "
                                      "`impl` must not return anything.",
                                      file_table_);
    }

    if (type.params().size() != 1 || !type.params()[0]->IsProc() ||
        &type.params()[0]->AsProc().struct_def_base() != *proc) {
      Span span = type.params().empty()
                      ? f->name_def()->span()
                      : Span(f->params().front()->span().start(),
                             f->params().back()->span().limit());
      return TypeInferenceErrorStatus(
          span, nullptr,
          "The next() function of a `proc` with an `impl` must have a single "
          "parameter, which is the `proc` instance, typically named 'self'.",
          file_table_);
    }

    return absl::OkStatus();
  }

  // Returns whether `param` belongs to a proc constructor, i.e. a function in
  // the proc's impl that returns the proc.
  absl::StatusOr<bool> IsProcDefConstructorParam(const Param* param) {
    const AstNode* parent = param->parent();
    if (parent == nullptr || parent->kind() != AstNodeKind::kFunction) {
      return false;
    }
    const auto* f = absl::down_cast<const Function*>(parent);
    XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> proc_def,
                         GetStructOrProcDef(f, import_data_));
    if (!proc_def.has_value() || (*proc_def)->kind() != AstNodeKind::kProcDef ||
        f->return_type() == nullptr) {
      return false;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> return_def,
                         GetStructOrProcDef(f->return_type(), import_data_));
    return return_def == proc_def;
  }

  absl::Status ValidateSliceLhs(const Index* index) {
    const Type& lhs_type = **ti_.GetItem(index->lhs());
    // Type inference v2 deduces array slices, while in v1 this was a planned
    // task that was never done. For now, we artificially restrict it after the
    // fact, in case there are downstream issues.
    std::optional<BitsLikeProperties> lhs_bits_like = GetBitsLike(lhs_type);
    if (!lhs_bits_like.has_value()) {
      return TypeInferenceErrorStatus(index->span(), &lhs_type,
                                      "Value to slice is not of 'bits' type.",
                                      file_table_);
    }
    XLS_ASSIGN_OR_RETURN(bool lhs_is_signed,
                         lhs_bits_like->is_signed.GetAsBool());
    if (lhs_is_signed) {
      return TypeInferenceErrorStatus(index->span(), &lhs_type,
                                      "Bit slice LHS must be unsigned.",
                                      file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status ValidateNonSliceIndex(const Index* index) {
    const Type& lhs_type = **ti_.GetItem(index->lhs());
    XLS_RETURN_IF_ERROR(
        ValidateArrayTypeForIndex(*index, lhs_type, file_table_));
    if (std::holds_alternative<Expr*>(index->rhs())) {
      const Type& rhs_type = **ti_.GetItem(std::get<Expr*>(index->rhs()));
      return ValidateArrayIndex(*index, lhs_type, rhs_type, ti_, file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status ValidateEqualityOperand(const Span& span,
                                       std::string_view operation,
                                       const Type& operand_type) {
    if (SupportsEquality(operand_type, import_data_)) {
      return absl::OkStatus();
    }
    return TypeInferenceErrorStatus(
        span, nullptr,
        absl::StrFormat("'%s' requires operands that support equality, got %s.",
                        operation, operand_type.ToString()),
        file_table_);
  }

  absl::Status ValidateEqualityAssertion(const Invocation& invocation,
                                         const FunctionType& signature) {
    return ValidateEqualityOperand(invocation.callee()->span(),
                                   invocation.callee()->ToString(),
                                   *signature.params().front());
  }

  absl::Status ValidateCoverInvocation(const Invocation& invocation,
                                       const FunctionType& signature) {
    // TODO(williamjhuang) - After TIv2 is enabled the validation logic should
    // move here.
    return ValidateCoverBuiltinInvocation(file_table_, &invocation);
  }

  absl::Status ValidateDecodeInvocation(const Invocation& invocation,
                                        const FunctionType& signature) {
    const Type& return_type = signature.return_type();
    // First, it must be a bits type!
    if (!IsBitsLike(return_type)) {
      return TypeInferenceErrorStatus(
          invocation.span(), &return_type,
          absl::Substitute("`decode` return type must be a bits type, saw `$0`",
                           return_type.ToString()),
          file_table_);
    }
    // Second, it must be unsigned.
    XLS_ASSIGN_OR_RETURN(bool is_signed, IsSigned(return_type));
    if (is_signed) {
      return TypeInferenceErrorStatus(
          invocation.span(), &return_type,
          absl::Substitute("`decode` return type must be unsigned, saw `$0`",
                           return_type.ToString()),
          file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status ValidateEncodeOrOneHotInvocation(const Invocation& invocation,
                                                const FunctionType& signature) {
    // An explicit M can override the default in the builtin stub, but these
    // operations produce a fixed number of bits for a given input width.
    const std::optional<std::string_view> builtin =
        GetBuiltinFnName(invocation.callee());
    XLS_RET_CHECK(builtin.has_value());
    XLS_ASSIGN_OR_RETURN(TypeDim input_bits,
                         signature.params()[0]->GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(int64_t input_width, input_bits.GetAsInt64());
    XLS_ASSIGN_OR_RETURN(TypeDim result_bits,
                         signature.return_type().GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(int64_t result_width, result_bits.GetAsInt64());
    const int64_t expected_width =
        *builtin == "encode" ? CeilOfLog2(input_width) : input_width + 1;
    if (result_width != expected_width) {
      return TypeInferenceErrorStatus(
          invocation.span(), &signature.return_type(),
          absl::StrFormat(
              "`%s` result width must be %d for input width %d, got %d",
              *builtin, expected_width, input_width, result_width),
          file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status ValidateUpdateIndexUnsigned(const Span& span, const Type& type) {
    if (!IsBitsLike(type)) {
      return TypeInferenceErrorStatus(
          span, &type,
          absl::Substitute("`update` index type must be a bits type; got `$0`",
                           type.ToString()),
          file_table_);
    }
    XLS_ASSIGN_OR_RETURN(bool is_signed, IsSigned(type));
    if (is_signed) {
      return TypeInferenceErrorStatus(
          span, &type,
          absl::Substitute("`update` index type must be unsigned; got `$0`",
                           type.ToString()),
          file_table_);
    }
    return absl::OkStatus();
  }

  absl::Status ValidateUpdateInvocation(const Invocation& invocation,
                                        const FunctionType& signature) {
    const Type& array_type = *signature.params()[0];
    if (!array_type.IsArray() || IsBitsLike(array_type)) {
      return TypeInferenceErrorStatus(
          invocation.args()[0]->span(), &array_type,
          absl::Substitute("`update` requires an array as its first argument; "
                           "got `$0`",
                           array_type.ToString()),
          file_table_);
    }
    const Type& index_type = *signature.params()[1];

    // 1. index must be tuple of uNs or scalar uN
    if (index_type.IsTuple()) {
      const TupleType& index_tuple = index_type.AsTuple();
      for (int i = 0; i < index_tuple.size(); ++i) {
        XLS_RETURN_IF_ERROR(ValidateUpdateIndexUnsigned(
            invocation.span(), index_tuple.GetMemberType(i)));
      }
    } else {
      XLS_RETURN_IF_ERROR(
          ValidateUpdateIndexUnsigned(invocation.span(), index_type));
    }

    // 2. `value` must be an appropriate type for each index
    int index_dimensions =
        index_type.IsTuple() ? index_type.AsTuple().size() : 1;
    const Type* element_type = &array_type;
    for (int64_t i = 0; i < index_dimensions; ++i) {
      if (!element_type->IsArray() || IsBitsLike(*element_type)) {
        return TypeInferenceErrorStatus(
            invocation.span(), &index_type,
            absl::Substitute("Array dimension in `update` expected to be "
                             "at least the number of indices ($0); got $1",
                             index_dimensions, i),
            file_table_);
      }
      element_type = &element_type->AsArray().element_type();
    }

    // 3. Base types must match
    const Type& value_type = *signature.params()[2];
    if (*element_type != value_type) {
      return TypeMismatchErrorStatus(*element_type, value_type,
                                     invocation.span(), invocation.span(),
                                     file_table_);
    }

    return absl::OkStatus();
  }

  absl::Status ValidateWideningCastInvocation(const Invocation& invocation,
                                              const FunctionType& signature) {
    // This logic is based on `TypecheckIsAcceptableWideningCast` in v1, which
    // is forked here due to nonstandard error handling.
    const Type& from = *signature.params()[0];
    const Type& to = signature.return_type();
    std::optional<BitsLikeProperties> from_bits_like = GetBitsLike(from);
    std::optional<BitsLikeProperties> to_bits_like = GetBitsLike(to);

    if (!from_bits_like.has_value() || !to_bits_like.has_value()) {
      return TypeInferenceErrorStatus(
          invocation.span(), &to,
          absl::StrFormat(
              "widening_cast must cast bits to bits, not `%s` to `%s`.",
              from.ToErrorString(), to.ToErrorString()),
          file_table_);
    }

    XLS_ASSIGN_OR_RETURN(bool signed_input,
                         from_bits_like->is_signed.GetAsBool());
    XLS_ASSIGN_OR_RETURN(bool signed_output,
                         to_bits_like->is_signed.GetAsBool());

    XLS_ASSIGN_OR_RETURN(int64_t old_bit_count,
                         from_bits_like->size.GetAsInt64());
    XLS_ASSIGN_OR_RETURN(int64_t new_bit_count,
                         to_bits_like->size.GetAsInt64());

    bool can_cast =
        ((signed_input == signed_output) && (new_bit_count >= old_bit_count)) ||
        (!signed_input && signed_output && (new_bit_count > old_bit_count));

    if (!can_cast) {
      return TypeInferenceErrorStatus(
          invocation.span(), &to,
          absl::StrFormat("Cannot cast from type `%s` (%d bits) to `%s` (%d "
                          "bits) with widening_cast",
                          ToTypeString(from_bits_like.value()), old_bit_count,
                          ToTypeString(to_bits_like.value()), new_bit_count),
          file_table_);
    }

    return absl::OkStatus();
  }

  const InferenceTable& table_;
  std::optional<const ParametricContext*> parametric_context_;
  const Type* type_;
  const TypeInfo& ti_;
  WarningCollector& warning_collector_;
  const ImportData& import_data_;
  const FileTable& file_table_;
};

}  // namespace

absl::Status ValidateConcreteType(
    const InferenceTable& table,
    std::optional<const ParametricContext*> parametric_context,
    const AstNode* node, const Type* type, const TypeInfo& ti,
    WarningCollector& warning_collector, const ImportData& import_data,
    const FileTable& file_table) {
  if (type->IsMeta()) {
    XLS_ASSIGN_OR_RETURN(type, UnwrapMetaType(*type));
  }
  TypeValidator validator(table, parametric_context, type, ti,
                          warning_collector, import_data, file_table);
  return node->Accept(&validator);
}

}  // namespace xls::dslx
