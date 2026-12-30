// Copyright 2021 The XLS Authors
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

#include "xls/dslx/bytecode/bytecode_emitter.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/strip.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/symbolized_stacktrace.h"
#include "xls/common/visitor.h"
#include "xls/dslx/bytecode/bytecode.h"
#include "xls/dslx/dslx_builtins.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/interp_value_utils.h"
#include "xls/dslx/make_value_format_descriptor.h"
#include "xls/dslx/type_system/deduce_utils.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/value_format_descriptor.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/format_preference.h"
#include "xls/ir/format_strings.h"

// TODO(rspringer): 2022-03-01: Verify that, for all valid programs (or at least
// some subset that we test), interpretation terminates with only a single value
// on the stack (I believe that should be the case for any valid program).

namespace xls::dslx {
namespace {

// Find concrete type of channel's payload.
absl::StatusOr<std::unique_ptr<Type>> GetChannelPayloadType(
    const TypeInfo* type_info, const Expr* channel) {
  std::optional<Type*> type = type_info->GetItem(channel);

  if (!type.has_value()) {
    return absl::InternalError(absl::StrFormat(
        "Could not retrieve type of channel %s", channel->ToString()));
  }

  ChannelType* channel_type = dynamic_cast<ChannelType*>(type.value());
  if (channel_type == nullptr) {
    return absl::InternalError(absl::StrFormat(
        "Channel %s type is not of type channel", channel->ToString()));
  }

  XLS_RET_CHECK(!channel_type->payload_type().IsMeta());
  return channel_type->payload_type().CloneToUnique();
}

absl::StatusOr<Bytecode::ChannelData> CreateChannelData(
    const Expr* channel, const TypeInfo* type_info,
    FormatPreference format_preference) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> channel_payload_type,
                       GetChannelPayloadType(type_info, channel));

  XLS_ASSIGN_OR_RETURN(ValueFormatDescriptor struct_fmt_desc,
                       MakeValueFormatDescriptor(*channel_payload_type.get(),
                                                 format_preference));

  return Bytecode::ChannelData(absl::StripPrefix(channel->ToString(), "self."),
                               std::move(channel_payload_type),
                               std::move(struct_fmt_desc));
}

absl::StatusOr<ValueFormatDescriptor> ExprToValueFormatDescriptor(
    const Expr* expr, const TypeInfo* type_info,
    FormatPreference field_preference) {
  std::optional<Type*> maybe_type = type_info->GetItem(expr);
  XLS_RET_CHECK(maybe_type.has_value());
  XLS_RET_CHECK(maybe_type.value() != nullptr);
  return MakeValueFormatDescriptor(*maybe_type.value(), field_preference);
}

void AppendLiteralFormatStep(std::vector<FormatStep>& steps,
                             std::string_view text) {
  if (!steps.empty() && std::holds_alternative<std::string>(steps.back())) {
    absl::StrAppend(&std::get<std::string>(steps.back()), text);
  } else {
    steps.push_back(std::string(text));
  }
}

std::optional<ValueFormatDescriptor> GetFormatDescriptorFromNumber(
    const Number* node) {
  std::string text = node->ToStringNoType();
  if (absl::StartsWith(text, "0x")) {
    return ValueFormatDescriptor::MakeLeafValue(FormatPreference::kHex);
  }
  if (absl::StartsWith(text, "0b")) {
    return ValueFormatDescriptor::MakeLeafValue(FormatPreference::kBinary);
  }
  BuiltinTypeAnnotation* builtin_type =
      dynamic_cast<BuiltinTypeAnnotation*>(node->type_annotation());
  if (builtin_type == nullptr) {
    return std::nullopt;
  }
  return ValueFormatDescriptor::MakeLeafValue(
      builtin_type->GetSignedness().value()
          ? FormatPreference::kSignedDecimal
          : FormatPreference::kUnsignedDecimal);
}

}  // namespace

BytecodeEmitter::BytecodeEmitter(
    ImportData* import_data, const TypeInfo* type_info,
    const std::optional<ParametricEnv>& caller_bindings,
    std::optional<absl::FunctionRef<int64_t()>> channel_instance_allocator,
    const BytecodeEmitterOptions& options)
    : import_data_(import_data),
      type_info_(type_info),
      caller_bindings_(caller_bindings),
      channel_instance_allocator_(channel_instance_allocator),
      options_(options) {}

BytecodeEmitter::~BytecodeEmitter() = default;

absl::Status BytecodeEmitter::Init(const Function& f) {
  for (const auto* param : f.params()) {
    namedef_to_slot_[param->name_def()] = next_slotno_++;
  }

  if (f.impl().has_value()) {
    XLS_ASSIGN_OR_RETURN(
        std::vector<ParametricBinding*> parametric_bindings,
        GetFunctionAndStructParametricBindings(*import_data_, f));
    for (const ParametricBinding* binding : parametric_bindings) {
      std::optional<InterpValue> value =
          type_info_->GetConstExprOption(binding->name_def());
      if (value.has_value()) {
        parametrics_.emplace(binding->name_def(), std::move(*value));
      }
    }
  }

  return absl::OkStatus();
}

/* static */ absl::StatusOr<std::unique_ptr<BytecodeFunction>>
BytecodeEmitter::Emit(ImportData* import_data, const TypeInfo* type_info,
                      const Function& f,
                      const std::optional<ParametricEnv>& caller_bindings,
                      const BytecodeEmitterOptions& options) {
  return EmitInternal(import_data, type_info, f, caller_bindings,
                      /*proc_members=*/{},
                      /*channel_instance_allocator=*/std::nullopt, options);
}

/* static */ absl::StatusOr<std::unique_ptr<BytecodeFunction>>
BytecodeEmitter::EmitProcConfig(
    ImportData* import_data, const TypeInfo* type_info, const Function& f,
    const std::optional<ParametricEnv>& caller_bindings,
    std::optional<absl::FunctionRef<int64_t()>> channel_instance_allocator,
    const BytecodeEmitterOptions& options) {
  return EmitInternal(import_data, type_info, f, caller_bindings,
                      /*proc_members=*/{}, channel_instance_allocator, options);
}

/* static */ absl::StatusOr<std::unique_ptr<BytecodeFunction>>
BytecodeEmitter::EmitProcNext(
    ImportData* import_data, const TypeInfo* type_info, const Function& f,
    const std::optional<ParametricEnv>& caller_bindings,
    const std::vector<NameDef*>& legacy_proc_members,
    const BytecodeEmitterOptions& options) {
  return EmitInternal(import_data, type_info, f, caller_bindings,
                      legacy_proc_members,
                      /*channel_instance_allocator=*/std::nullopt, options);
}

/* static */ absl::StatusOr<std::unique_ptr<BytecodeFunction>>
BytecodeEmitter::EmitInternal(
    ImportData* import_data, const TypeInfo* type_info, const Function& f,
    const std::optional<ParametricEnv>& caller_bindings,
    const std::vector<NameDef*>& legacy_proc_members,
    std::optional<absl::FunctionRef<int64_t()>> channel_instance_allocator,
    const BytecodeEmitterOptions& options) {
  XLS_RET_CHECK(type_info != nullptr);

  BytecodeEmitter emitter(import_data, type_info, caller_bindings,
                          channel_instance_allocator, options);
  for (const NameDef* name_def : legacy_proc_members) {
    emitter.namedef_to_slot_[name_def] = emitter.next_slotno_++;
  }
  XLS_RETURN_IF_ERROR(emitter.Init(f));
  if (IsChannelConfigNew(&f)) {
    return absl::UnimplementedError(
        "Passing `ChannelConfig::new` directly as a function value is not "
        "supported; wrap it in a lambda or helper function.");
  }
  XLS_RETURN_IF_ERROR(f.body()->AcceptExpr(&emitter));

  LogEmittedFunction(f, type_info, emitter.bytecode_);

  return BytecodeFunction::Create(f.owner(), &f, type_info,
                                  std::move(emitter.bytecode_));
}

void BytecodeEmitter::LogEmittedFunction(const Function& f, const TypeInfo* ti,
                                         const std::vector<Bytecode>& content) {
  if (!VLOG_IS_ON(5)) {
    return;
  }

  std::string fn_name = f.identifier();
  if (f.impl().has_value()) {
    fn_name =
        absl::StrCat((*f.impl())->struct_ref()->ToString(), "::", fn_name);
  }

  VLOG(5) << "Emitted " << fn_name << " with TI " << ti->name() << ":";
  for (const Bytecode& bytecode : content) {
    VLOG(5) << "\t" << bytecode.ToString(*f.owner()->file_table());
  }
}

/* static */ absl::StatusOr<std::unique_ptr<BytecodeFunction>>
BytecodeEmitter::EmitExpression(
    ImportData* import_data, const TypeInfo* type_info, const Expr* expr,
    const absl::flat_hash_map<std::string, InterpValue>& env,
    const std::optional<ParametricEnv>& caller_bindings,
    const BytecodeEmitterOptions& options) {
  BytecodeEmitter emitter(import_data, type_info, caller_bindings,
                          /*channel_instance_allocator=*/std::nullopt, options);

  std::vector<std::pair<const NameRef*, const NameDef*>> references;
  XLS_ASSIGN_OR_RETURN(references, CollectReferencedUnder(expr));
  absl::flat_hash_map<std::string, const NameDef*> identifier_to_name_def;
  for (const auto& [_, name_def] : references) {
    identifier_to_name_def[name_def->identifier()] = name_def;
  }

  for (const auto& [identifier, name_def] : identifier_to_name_def) {
    AstNode* definer = name_def->definer();
    if (dynamic_cast<Function*>(definer) != nullptr ||
        dynamic_cast<Import*>(definer) != nullptr) {
      continue;
    }

    if (!env.contains(identifier)) {
      continue;
    }

    int64_t slot_index = emitter.next_slotno_++;
    emitter.namedef_to_slot_[name_def] = slot_index;
    emitter.Add(Bytecode::MakeLiteral(expr->span(), env.at(identifier)));
    emitter.Add(
        Bytecode::MakeStore(expr->span(), Bytecode::SlotIndex(slot_index)));
  }

  XLS_RETURN_IF_ERROR(expr->AcceptExpr(&emitter));

  const Function* source_fn = GetContainingFunction(expr).value_or(nullptr);

  return BytecodeFunction::Create(expr->owner(), source_fn, type_info,
                                  std::move(emitter.bytecode_));
}

absl::Status BytecodeEmitter::HandleArray(const Array* node) {
  if (type_info_->IsKnownConstExpr(node)) {
    absl::StatusOr<InterpValue> const_expr = type_info_->GetConstExpr(node);
    XLS_RET_CHECK_OK(const_expr.status());
    VLOG(5) << absl::StreamFormat(
        "BytecodeEmitter::HandleArray; node %s is known constexpr: %s",
        node->ToString(), const_expr->ToString());
    Add(Bytecode::MakeLiteral(node->span(), *const_expr));
    return absl::OkStatus();
  }

  size_t num_members = node->members().size();
  for (auto* member : node->members()) {
    XLS_RETURN_IF_ERROR(member->AcceptExpr(this));
  }

  // If we've got an ellipsis, then repeat the last element until we reach the
  // full array size.
  if (node->has_ellipsis()) {
    XLS_RET_CHECK(!node->members().empty());
    XLS_ASSIGN_OR_RETURN(ArrayType * array_type,
                         type_info_->GetItemAs<ArrayType>(node));
    VLOG(5) << "Bytecode::HandleArray; emitting ellipsis for array type: "
            << *array_type;
    const TypeDim& dim = array_type->size();
    XLS_ASSIGN_OR_RETURN(num_members, dim.GetAsInt64());
    int64_t remaining_members = num_members - node->members().size();
    for (int i = 0; i < remaining_members; i++) {
      XLS_RETURN_IF_ERROR(node->members().back()->AcceptExpr(this));
    }
  }

  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kCreateArray,
                               Bytecode::NumElements(num_members)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleAttr(const Attr* node) {
  // Use the type inference result for ProcDef state elements.
  std::optional<InterpValue> const_value = type_info_->GetConstExprOption(node);
  if (const_value.has_value() && ((*const_value).IsStateElementReference() ||
                                  (*const_value).IsFunction())) {
    Add(Bytecode::MakeLiteral(node->span(), *const_value));
    return absl::OkStatus();
  }

  // Will place a struct instance on the stack.
  XLS_RETURN_IF_ERROR(node->lhs()->AcceptExpr(this));

  // Now we need the index of the attr NameRef in the struct def.
  XLS_ASSIGN_OR_RETURN(StructTypeBase * struct_type,
                       type_info_->GetItemAs<StructTypeBase>(node->lhs()));
  XLS_ASSIGN_OR_RETURN(int64_t member_index,
                       struct_type->GetMemberIndex(node->attr()));

  VLOG(10) << "BytecodeEmitter::HandleAttr; member_index: " << member_index;

  // This indexing literal needs to be unsigned since InterpValue::Index
  // requires an unsigned value.
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeU64(member_index)));
  Add(Bytecode::MakeTupleIndex(node->span()));
  return absl::OkStatus();
}

absl::StatusOr<bool> BytecodeEmitter::IsBitsTypeNodeSigned(
    const AstNode* node) const {
  XLS_RET_CHECK(type_info_ != nullptr);
  std::optional<const Type*> maybe_type = type_info_->GetItem(node);
  XLS_RET_CHECK(maybe_type.has_value()) << "node: " << node->ToString();
  return IsSigned(*maybe_type.value());
}

absl::Status BytecodeEmitter::HandleBinop(const Binop* node) {
  XLS_RETURN_IF_ERROR(node->lhs()->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(node->rhs()->AcceptExpr(this));
  switch (node->binop_kind()) {
    case BinopKind::kAdd: {
      XLS_ASSIGN_OR_RETURN(bool is_signed, IsBitsTypeNodeSigned(node));
      bytecode_.push_back(Bytecode(
          node->span(), is_signed ? Bytecode::Op::kSAdd : Bytecode::Op::kUAdd));
      break;
    }
    case BinopKind::kAnd:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kAnd));
      break;
    case BinopKind::kConcat:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kConcat));
      break;
    case BinopKind::kDiv:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kDiv));
      break;
    case BinopKind::kMod:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kMod));
      break;
    case BinopKind::kEq:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kEq));
      break;
    case BinopKind::kGe:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kGe));
      break;
    case BinopKind::kGt:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kGt));
      break;
    case BinopKind::kLe:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLe));
      break;
    case BinopKind::kLogicalAnd:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLogicalAnd));
      break;
    case BinopKind::kLogicalOr:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLogicalOr));
      break;
    case BinopKind::kLt:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLt));
      break;
    case BinopKind::kMul: {
      XLS_ASSIGN_OR_RETURN(bool is_signed, IsBitsTypeNodeSigned(node));
      bytecode_.push_back(Bytecode(
          node->span(), is_signed ? Bytecode::Op::kSMul : Bytecode::Op::kUMul));
      break;
    }
    case BinopKind::kNe:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kNe));
      break;
    case BinopKind::kOr:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kOr));
      break;
    case BinopKind::kShl:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kShl));
      break;
    case BinopKind::kShr:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kShr));
      break;
    case BinopKind::kSub: {
      XLS_ASSIGN_OR_RETURN(bool is_signed, IsBitsTypeNodeSigned(node));
      bytecode_.push_back(Bytecode(
          node->span(), is_signed ? Bytecode::Op::kSSub : Bytecode::Op::kUSub));
      break;
    }
    case BinopKind::kXor:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kXor));
      break;
    default:
      return absl::UnimplementedError(
          absl::StrCat("Unimplemented binary operator: ",
                       BinopKindToString(node->binop_kind())));
  }
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleStatementBlock(const StatementBlock* node) {
  VLOG(5) << "BytecodeEmitter::HandleStatementBlock @ "
          << node->span().ToString(file_table()) << " trailing semi? "
          << node->trailing_semi();
  const Expr* last_expression = nullptr;
  for (const Statement* s : node->statements()) {
    // Do not permit expression-statements to have a result on the stack for any
    // subsequent expression-statement.
    if (last_expression != nullptr) {
      Add(Bytecode::MakePop(last_expression->span()));
    }

    VLOG(5) << "BytecodeEmitter::HandleStatement: `" << s->ToString() << "`";
    XLS_RETURN_IF_ERROR(absl::visit(Visitor{
                                        [&](Expr* e) {
                                          last_expression = e;
                                          return e->AcceptExpr(this);
                                        },
                                        [&](Let* let) {
                                          last_expression = nullptr;
                                          return HandleLet(let);
                                        },
                                        [&](ConstAssert*) {
                                          // Nothing to emit, should be
                                          // resolved via type inference.
                                          last_expression = nullptr;
                                          return absl::OkStatus();
                                        },
                                        [&](TypeAlias*) {
                                          // Nothing to emit, should be
                                          // resolved via type inference.
                                          last_expression = nullptr;
                                          return absl::OkStatus();
                                        },
                                        [&](VerbatimNode*) {
                                          return absl::UnimplementedError(
                                              "Should not emit VerbatimNode");
                                        },
                                    },
                                    s->wrapped()));
  }

  if (node->trailing_semi()) {
    if (last_expression == nullptr) {
      Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeUnit()));
    } else {
      Add(Bytecode::MakePop(node->span()));
      Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeUnit()));
    }
  }
  return absl::OkStatus();
}

static absl::StatusOr<Type*> GetTypeOfNode(const AstNode* node,
                                           const TypeInfo* type_info) {
  std::optional<Type*> maybe_type = type_info->GetItem(node);

  if (!maybe_type.has_value()) {
    return absl::InternalError(
        absl::StrCat("Could not find type for node ", node->ToString()));
  }

  return maybe_type.value();
}

static absl::StatusOr<std::unique_ptr<BitsType>> GetTypeOfNodeAsBits(
    const AstNode* node, const TypeInfo* type_info) {
  std::optional<Type*> maybe_type = type_info->GetItem(node);

  if (!maybe_type.has_value()) {
    return absl::InternalError(
        absl::StrCat("Could not find type for node ", node->ToString()));
  }

  std::optional<BitsLikeProperties> bits_like =
      GetBitsLike(*maybe_type.value());
  if (!bits_like.has_value()) {
    return absl::InternalError(
        absl::StrCat("Bytecode emitter only supports widening or checked "
                     "casts from/to bits; got ",
                     node->ToString()));
  }

  XLS_ASSIGN_OR_RETURN(bool is_signed, bits_like->is_signed.GetAsBool());
  return std::make_unique<BitsType>(is_signed, bits_like->size);
}

static absl::Status MaybeCheckEnumToBitsCast(const AstNode* node,
                                             const Type* from, const Type* to) {
  const EnumType* from_enum = dynamic_cast<const EnumType*>(from);
  bool to_is_bits_like = IsBitsLike(*to);

  if (from_enum != nullptr && !to_is_bits_like) {
    return absl::InternalError(absl::StrCat(
        "The only valid enum cast is to bits: ", node->ToString()));
  }

  return absl::OkStatus();
}

static absl::Status MaybeCheckBitsToEnumCast(const AstNode* node,
                                             const Type* from, const Type* to) {
  bool from_is_bits_like = IsBitsLike(*from);
  const EnumType* to_enum = dynamic_cast<const EnumType*>(to);

  if (to_enum != nullptr && !from_is_bits_like) {
    return absl::InternalError(absl::StrCat(
        "The only valid enum cast is from bits: ", node->ToString()));
  }

  return absl::OkStatus();
}

static absl::Status CheckSupportedCastTypes(const AstNode* node,
                                            const Type* type) {
  bool is_bits_like = IsBitsLike(*type);
  const ArrayType* as_array_type = dynamic_cast<const ArrayType*>(type);
  const EnumType* as_enum_type = dynamic_cast<const EnumType*>(type);

  if (!is_bits_like && as_array_type == nullptr && as_enum_type == nullptr) {
    return absl::InternalError(
        absl::StrCat("Bytecode emitter only supports casts from/to "
                     "arrays, enums, or bits; got ",
                     node->ToString()));
  }

  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleCast(const Cast* node) {
  VLOG(5) << "BytecodeEmitter::HandleCast @ "
          << node->span().ToString(file_table());

  const Expr* from_expr = node->expr();
  XLS_RETURN_IF_ERROR(from_expr->AcceptExpr(this));

  XLS_ASSIGN_OR_RETURN(Type * from, GetTypeOfNode(from_expr, type_info_));
  XLS_ASSIGN_OR_RETURN(Type * to, GetTypeOfNode(node, type_info_));

  XLS_RETURN_IF_ERROR(CheckSupportedCastTypes(node, from));
  XLS_RETURN_IF_ERROR(CheckSupportedCastTypes(node, to));
  XLS_RETURN_IF_ERROR(MaybeCheckEnumToBitsCast(node, from, to));
  XLS_RETURN_IF_ERROR(MaybeCheckBitsToEnumCast(node, from, to));

  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kCast, to->CloneToUnique()));

  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinRead(const Invocation* node) {
  Expr* state_element = node->args()[0];
  XLS_RETURN_IF_ERROR(state_element->AcceptExpr(this));
  Add(Bytecode(node->span(), Bytecode::Op::kRead));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinWrite(const Invocation* node) {
  Expr* state_element = node->args()[0];
  Expr* value = node->args()[1];
  XLS_RETURN_IF_ERROR(state_element->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(value->AcceptExpr(this));
  Add(Bytecode(node->span(), Bytecode::Op::kWrite));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinRecv(const Invocation* node) {
  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];

  XLS_RETURN_IF_ERROR(token->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(channel->AcceptExpr(this));
  // All receives need a predicate. Set to true for unconditional receive..
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeUBits(1, 1)));
  XLS_ASSIGN_OR_RETURN(
      Bytecode::ChannelData channel_data,
      CreateChannelData(channel, type_info_, options_.format_preference));
  // Default value which is unused because the predicate is always
  // true. Required because the Recv bytecode has a predicate and default value
  // operand.
  XLS_ASSIGN_OR_RETURN(InterpValue default_value,
                       CreateZeroValueFromType(channel_data.payload_type()));
  Add(Bytecode::MakeLiteral(node->span(), default_value));
  Add(Bytecode::MakeRecv(node->span(), std::move(channel_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinJoin(const Invocation* node) {
  // Since we serially execute top-to-bottom, every node is an implicit join.
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeToken()));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinToken(const Invocation* node) {
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeToken()));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinRecvNonBlocking(
    const Invocation* node) {
  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* default_value = node->args()[2];

  XLS_RETURN_IF_ERROR(token->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(channel->AcceptExpr(this));
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeUBits(1, 1)));
  XLS_RETURN_IF_ERROR(default_value->AcceptExpr(this));
  XLS_ASSIGN_OR_RETURN(
      Bytecode::ChannelData channel_data,
      CreateChannelData(channel, type_info_, options_.format_preference));
  Add(Bytecode::MakeRecvNonBlocking(node->span(), std::move(channel_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinRecvIf(const Invocation* node) {
  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* condition = node->args()[2];
  Expr* default_value = node->args()[3];

  XLS_RETURN_IF_ERROR(token->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(channel->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(condition->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(default_value->AcceptExpr(this));
  XLS_ASSIGN_OR_RETURN(
      Bytecode::ChannelData channel_data,
      CreateChannelData(channel, type_info_, options_.format_preference));
  Add(Bytecode::MakeRecv(node->span(), std::move(channel_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinRecvIfNonBlocking(
    const Invocation* node) {
  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* condition = node->args()[2];
  Expr* default_value = node->args()[3];

  XLS_RETURN_IF_ERROR(token->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(channel->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(condition->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(default_value->AcceptExpr(this));
  XLS_ASSIGN_OR_RETURN(
      Bytecode::ChannelData channel_data,
      CreateChannelData(channel, type_info_, options_.format_preference));
  Add(Bytecode::MakeRecvNonBlocking(node->span(), std::move(channel_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinSend(const Invocation* node) {
  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* payload = node->args()[2];

  XLS_RETURN_IF_ERROR(token->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(channel->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(payload->AcceptExpr(this));
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeUBits(1, 1)));
  XLS_ASSIGN_OR_RETURN(
      Bytecode::ChannelData channel_data,
      CreateChannelData(channel, type_info_, options_.format_preference));
  Add(Bytecode::MakeSend(node->span(), std::move(channel_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinSendIf(const Invocation* node) {
  Expr* token = node->args()[0];
  Expr* channel = node->args()[1];
  Expr* condition = node->args()[2];
  Expr* payload = node->args()[3];

  XLS_RETURN_IF_ERROR(token->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(channel->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(payload->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(condition->AcceptExpr(this));
  XLS_ASSIGN_OR_RETURN(
      Bytecode::ChannelData channel_data,
      CreateChannelData(channel, type_info_, options_.format_preference));
  Add(Bytecode::MakeSend(node->span(), std::move(channel_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinTrace(const Invocation* node) {
  if (node->args().size() != 1) {
    return absl::InternalError("`trace!` takes a single argument.");
  }

  XLS_RETURN_IF_ERROR(node->args().at(0)->AcceptExpr(this));

  std::vector<FormatStep> steps;
  steps.push_back(absl::StrCat("trace of ", node->args()[0]->ToString(), ": "));
  steps.push_back(options_.format_preference);
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kTraceArg,
                               Bytecode::TraceData(std::move(steps), {})));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinDecode(const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - Decode @ "
          << node->span().ToString(file_table());

  const Expr* from_expr = node->args().at(0);
  XLS_RETURN_IF_ERROR(from_expr->AcceptExpr(this));

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<BitsType> to,
                       GetTypeOfNodeAsBits(node, type_info_));

  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kDecode, std::move(to)));

  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinCheckedCast(const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - CheckedCast @ "
          << node->span().ToString(file_table());

  const Expr* from_expr = node->args().at(0);
  XLS_RETURN_IF_ERROR(from_expr->AcceptExpr(this));

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<BitsType> to,
                       GetTypeOfNodeAsBits(node, type_info_));

  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kCheckedCast, std::move(to)));

  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinConfiguredValueOr(
    const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - ConfiguredValueOr @ "
          << node->span().ToString(file_table());
  XLS_ASSIGN_OR_RETURN(InterpValue default_or_override_interp_value,
                       type_info_->GetConstExpr(node));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLiteral,
                               default_or_override_interp_value));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinWideningCast(
    const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - WideningCast @ "
          << node->span().ToString(file_table());

  const Expr* from_expr = node->args().at(0);
  XLS_RETURN_IF_ERROR(from_expr->AcceptExpr(this));

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<BitsType> to,
                       GetTypeOfNodeAsBits(node, type_info_));

  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kCheckedCast, std::move(to)));

  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinBitCount(const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - BitCount @ "
          << node->span().ToString(file_table());

  const auto* arg = ToAstNode(node->explicit_parametrics()[0]);
  XLS_ASSIGN_OR_RETURN(Type * type, GetTypeOfNode(arg, type_info_));
  XLS_ASSIGN_OR_RETURN(InterpValue bit_count, GetBitCountAsInterpValue(type));
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kLiteral, bit_count));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinChannelSetupMethod(
    const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - ChannelSetupMethod @ "
          << node->span().ToString(file_table());
  Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeTuple({})));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinChannelConfigNew(
    const Invocation* node, const Function* callee) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - ChannelConfig::new @ "
          << node->span().ToString(file_table());
  XLS_RET_CHECK_EQ(node->args().size(), 1);

  const Module& builtin_stubs = *callee->owner();
  XLS_ASSIGN_OR_RETURN(
      const EnumDef* strictness_enum,
      builtin_stubs.GetMemberOrError<EnumDef>("ChannelStrictness"));
  XLS_ASSIGN_OR_RETURN(const EnumDef* flow_control_enum,
                       builtin_stubs.GetMemberOrError<EnumDef>("FlowControl"));

  const Span& span = node->span();
  size_t depth_slot = next_slotno_++;
  XLS_RETURN_IF_ERROR(node->args()[0]->AcceptExpr(this));
  Add(Bytecode(span, Bytecode::Op::kStore, Bytecode::SlotIndex(depth_slot)));

  // LINT.IfChange(channel_config_fields)
  // Field order must match `struct ChannelConfig` in `builtin_stubs.x`.
  // 0: fifo_depth = depth
  Add(Bytecode(span, Bytecode::Op::kLoad, Bytecode::SlotIndex(depth_slot)));
  // 1: bypass = true
  Add(Bytecode::MakeLiteral(span, InterpValue::MakeBool(true)));
  // 2: register_push_outputs = (depth != u32:0)
  Add(Bytecode(span, Bytecode::Op::kLoad, Bytecode::SlotIndex(depth_slot)));
  Add(Bytecode::MakeLiteral(span, InterpValue::MakeU32(0)));
  Add(Bytecode(span, Bytecode::Op::kNe));
  // 3: register_pop_outputs = false
  Add(Bytecode::MakeLiteral(span, InterpValue::MakeBool(false)));
  // 4: strictness = ChannelStrictness::PROVEN_MUTUALLY_EXCLUSIVE
  Add(Bytecode::MakeLiteral(
      span, InterpValue::MakeEnum(
                UBits(static_cast<uint64_t>(kDefaultChannelStrictness), 3),
                /*is_signed=*/false, strictness_enum)));
  // 5: flow_control = FlowControl::READY_VALID
  Add(Bytecode::MakeLiteral(
      span, InterpValue::MakeEnum(
                UBits(static_cast<uint64_t>(kDefaultChannelFlowControl), 2),
                /*is_signed=*/false, flow_control_enum)));

  Add(Bytecode(span, Bytecode::Op::kCreateTuple, Bytecode::NumElements(6)));
  // LINT.ThenChange(
  //   ../frontend/builtin_stubs.x:channel_config_fields,
  //   ../ir_convert/function_converter.cc:channel_config_fields,
  // )
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinArraySize(const Invocation* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue default_or_override_interp_value,
                       type_info_->GetConstExpr(node));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLiteral,
                               default_or_override_interp_value));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleBuiltinElementCount(
    const Invocation* node) {
  VLOG(5) << "BytecodeEmitter::HandleInvocation - ElementCount @ "
          << node->span().ToString(file_table());

  const auto* arg = ToAstNode(node->explicit_parametrics()[0]);
  XLS_ASSIGN_OR_RETURN(Type * type, GetTypeOfNode(arg, type_info_));
  XLS_ASSIGN_OR_RETURN(InterpValue element_count,
                       GetElementCountAsInterpValue(type));
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kLiteral, element_count));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleChannelDecl(const ChannelDecl* node) {
  // Channels are created as constexpr values during type deduction/constexpr
  // evaluation, since they're concrete values that need to be shared amongst
  // two actors.
  std::optional<Type*> maybe_decl_type = type_info_->GetItem(node);
  auto* tuple_type = dynamic_cast<TupleType*>(maybe_decl_type.value());
  XLS_RET_CHECK(tuple_type != nullptr);
  XLS_RET_CHECK_EQ(tuple_type->size(), 2);

  XLS_ASSIGN_OR_RETURN(auto in_out_channels,
                       CreateChannelReferencePair(&tuple_type->GetMemberType(0),
                                                  channel_instance_allocator_));

  Add(Bytecode::MakeLiteral(
      node->span(),
      InterpValue::MakeTuple({in_out_channels.first, in_out_channels.second})));
  return absl::OkStatus();
}

absl::StatusOr<InterpValue> BytecodeEmitter::HandleColonRefToEnum(
    const ColonRef* colon_ref, EnumDef* enum_def, const TypeInfo* type_info) {
  // TODO(rspringer): 2022-01-26 We'll need to pull the right type info during
  // ResolveTypeDefToEnum.
  std::string_view attr = colon_ref->attr();
  XLS_ASSIGN_OR_RETURN(Expr * value_expr, enum_def->GetValue(attr));
  XLS_ASSIGN_OR_RETURN(InterpValue result, type_info->GetConstExpr(value_expr));
  XLS_RET_CHECK(result.IsEnum())
      << "expect constexpr for enum value expr `" << value_expr->ToString()
      << "` to evaluate to enum type; got: `" << result.ToString() << "`";
  return result;
}

absl::StatusOr<InterpValue> BytecodeEmitter::HandleColonRefToValue(
    Module* module, const ColonRef* colon_ref) {
  // TODO(rspringer): We'll need subject resolution to return the appropriate
  // TypeInfo for parametrics.
  XLS_ASSIGN_OR_RETURN(TypeInfo * type_info, import_data_->GetRootTypeInfo());

  std::optional<ModuleMember*> member =
      module->FindMemberWithName(colon_ref->attr());
  if (!member.has_value()) {
    return absl::InternalError(
        absl::StrFormat("Could not find member %s of module %s.",
                        colon_ref->attr(), module->name()));
  }

  if (std::holds_alternative<Function*>(*member.value())) {
    Function* f = std::get<Function*>(*member.value());
    return InterpValue::MakeFunction(InterpValue::UserFnData{module, f});
  }

  XLS_RET_CHECK(std::holds_alternative<ConstantDef*>(*member.value()));
  ConstantDef* constant_def = std::get<ConstantDef*>(*member.value());
  return type_info->GetConstExpr(constant_def->value());
}

absl::Status BytecodeEmitter::HandleColonRef(const ColonRef* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue value, HandleColonRefInternal(node));

  Add(Bytecode::MakeLiteral(node->span(), value));
  return absl::OkStatus();
}

absl::StatusOr<InterpValue> BytecodeEmitter::HandleColonRefInternal(
    const ColonRef* node) {
  return type_info_->GetConstExpr(node);
}

absl::Status BytecodeEmitter::HandleFor(const For* node) {
  // Here's how a `for` loop is implemented, in some sort of pseudocode:
  //  - Initialize iterable & index
  //  - Initialize the accumulator
  //  - loop_top:
  //  - if index == iterable_sz: jump to end:
  //  - Create the loop carry: the tuple of (index, accumulator).
  //  - Execute the loop body.
  //  - Jump to loop_top:
  //  - end:

  // First, get the size of the iterable array.
  std::optional<Type*> maybe_iterable_type =
      type_info_->GetItem(node->iterable());
  if (!maybe_iterable_type.has_value()) {
    return absl::InternalError(
        absl::StrCat("Could not find concrete type for loop iterable: ",
                     node->iterable()->ToString()));
  }

  ArrayType* array_type = dynamic_cast<ArrayType*>(maybe_iterable_type.value());
  if (array_type == nullptr) {
    return absl::InternalError(absl::StrCat("Iterable was not of array type: ",
                                            node->iterable()->ToString()));
  }

  TypeDim iterable_size_dim = array_type->size();
  XLS_ASSIGN_OR_RETURN(int64_t iterable_size, iterable_size_dim.GetAsInt64());

  size_t iterable_slot = next_slotno_++;
  XLS_RETURN_IF_ERROR(node->iterable()->AcceptExpr(this));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kStore,
                               Bytecode::SlotIndex(iterable_slot)));

  size_t index_slot = next_slotno_++;
  VLOG(10) << "BytecodeEmitter::HandleFor; index_slot: " << index_slot;
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kLiteral, InterpValue::MakeU32(0)));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kStore,
                               Bytecode::SlotIndex(index_slot)));

  // Evaluate the initial accumulator value & leave it on the stack.
  XLS_RETURN_IF_ERROR(node->init()->AcceptExpr(this));

  // Jump destination for the end-of-loop jump to start.
  size_t top_of_loop = bytecode_.size();
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpDest));

  // Loop header: Are we done iterating?
  // Reload the current index and compare against the iterable size.
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLoad,
                               Bytecode::SlotIndex(index_slot)));
  CHECK_EQ(static_cast<uint32_t>(iterable_size), iterable_size);
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kLiteral,
               InterpValue::MakeU32(static_cast<uint32_t>(iterable_size))));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kEq));

  // Cache the location of the top-of-loop jump so we can patch it up later once
  // we actually know the size of the jump.
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpRelIf,
                               Bytecode::kPlaceholderJumpAmount));
  size_t start_jump_idx = bytecode_.size() - 1;

  // The loop-carry values are a tuple (index, accumulator), but we don't have
  // the index on the stack (so we don't have to drop it once we're out of the
  // loop). We need to plop it on there, then swap the top two values so that
  // the resulting tuple is in the right order.
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLoad,
                               Bytecode::SlotIndex(iterable_slot)));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLoad,
                               Bytecode::SlotIndex(index_slot)));
  Add(Bytecode::MakeIndex(node->span()));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kSwap));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kCreateTuple,
                               Bytecode::NumElements(2)));
  std::optional<Type*> pattern_type =
      type_info_->GetItem(ToAstNode(node->pattern()));
  if (!pattern_type.has_value()) {
    return absl::InternalError(
        absl::StrFormat("@ %s: Could not retrieve type of `for` loop pattern.",
                        node->span().ToString(file_table())));
  }
  XLS_RETURN_IF_ERROR(DestructureLet(node->pattern(), pattern_type.value()));

  // Emit the loop body.
  XLS_RETURN_IF_ERROR(node->body()->AcceptExpr(this));

  // End of loop: increment the loop index and jump back to the beginning.
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kLoad,
                               Bytecode::SlotIndex(index_slot)));
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kLiteral, InterpValue::MakeU32(1)));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kUAdd));
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kStore,
                               Bytecode::SlotIndex(index_slot)));
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kJumpRel,
               Bytecode::JumpTarget(static_cast<int64_t>(top_of_loop) -
                                    static_cast<int64_t>(bytecode_.size()))));

  // Finally, we're done with the loop!
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpDest));

  // Now we can finally know the relative jump amount for the top-of-loop jump.
  bytecode_.at(start_jump_idx)
      .PatchJumpTarget(bytecode_.size() - start_jump_idx - 1);
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleFunctionRef(const FunctionRef* node) {
  if (node->callee()->kind() == AstNodeKind::kAttr) {
    const auto* attr = absl::down_cast<const Attr*>(node->callee());
    // Place the struct instance on the stack as the self argument.
    XLS_RETURN_IF_ERROR(attr->lhs()->AcceptExpr(this));
  }
  XLS_ASSIGN_OR_RETURN(const Function* func, type_info_->GetCallee(node));
  Add(Bytecode::MakeLiteral(
      node->span(),
      InterpValue::MakeFunction(InterpValue::UserFnData{func->owner(), func})));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleZeroMacro(const ZeroMacro* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue value, type_info_->GetConstExpr(node));
  Add(Bytecode::MakeLiteral(node->span(), std::move(value)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleAllOnesMacro(const AllOnesMacro* node) {
  XLS_ASSIGN_OR_RETURN(InterpValue value, type_info_->GetConstExpr(node));
  Add(Bytecode::MakeLiteral(node->span(), std::move(value)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleFormatMacro(const FormatMacro* node) {
  if (node->condition().has_value()) {
    XLS_RETURN_IF_ERROR(node->condition().value()->AcceptExpr(this));

    CHECK_EQ(node->macro(), "assert_fmt!");
    size_t jump_if_true_idx = bytecode_.size();
    bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpRelIf,
                                 Bytecode::kPlaceholderJumpAmount));

    std::string formatted_msg;
    int64_t arg_i = 0;
    for (const FormatStep& step : node->format()) {
      if (std::holds_alternative<std::string>(step)) {
        absl::StrAppend(&formatted_msg, std::get<std::string>(step));
      } else {
        FormatPreference preference = std::get<FormatPreference>(step);
        Expr* arg = node->args()[arg_i++];
        XLS_ASSIGN_OR_RETURN(InterpValue value, type_info_->GetConstExpr(arg));
        XLS_ASSIGN_OR_RETURN(std::string formatted,
                             FormatInterpValue(value, preference));
        absl::StrAppend(&formatted_msg, formatted);
      }
    }

    std::vector<FormatStep> steps;
    steps.push_back(
        absl::StrFormat("Assertion failure via %s @ %s: %s", node->macro(),
                        node->span().ToString(file_table()), formatted_msg));
    Add(Bytecode(node->span(), Bytecode::Op::kFail,
                 Bytecode::TraceData(steps, {})));
    size_t jump_dest_idx = bytecode_.size();
    bytecode_.at(jump_if_true_idx)
        .PatchJumpTarget(jump_dest_idx - jump_if_true_idx);
    Add(Bytecode::MakeJumpDest(node->span()));
    Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeUnit()));
    return absl::OkStatus();
  }

  // For `emit_cells!`, inline literal `String` arguments directly into the
  // format steps as text rather than lowering them to `u8[N]` arrays (which
  // would otherwise format as numeric byte arrays).
  if (node->macro() == "emit_cells!") {
    XLS_RET_CHECK_EQ(OperandsExpectedByFormat(node->format()),
                     node->args().size());
    std::vector<FormatStep> steps;
    std::vector<ValueFormatDescriptor> value_fmt_descs;
    size_t arg_idx = 0;
    for (const FormatStep& step : node->format()) {
      if (std::holds_alternative<std::string>(step)) {
        AppendLiteralFormatStep(steps, std::get<std::string>(step));
        continue;
      }
      const Expr* arg = node->args().at(arg_idx++);
      if (const auto* str = dynamic_cast<const String*>(arg)) {
        AppendLiteralFormatStep(steps, str->text());
        continue;
      }
      XLS_RETURN_IF_ERROR(arg->AcceptExpr(this));
      FormatPreference preference = std::get<FormatPreference>(step);
      if (options_.format_preference != FormatPreference::kDefault &&
          preference == FormatPreference::kDefault) {
        preference = options_.format_preference;
      }
      XLS_ASSIGN_OR_RETURN(
          ValueFormatDescriptor value_fmt_desc,
          ExprToValueFormatDescriptor(arg, type_info_, preference));
      steps.push_back(preference);
      value_fmt_descs.push_back(std::move(value_fmt_desc));
    }
    bytecode_.push_back(Bytecode(
        node->span(), Bytecode::Op::kEmitFmt,
        Bytecode::TraceData(std::move(steps), std::move(value_fmt_descs))));
    return absl::OkStatus();
  }

  for (const Expr* arg : node->args()) {
    XLS_RETURN_IF_ERROR(arg->AcceptExpr(this));
  }

  std::vector<FormatPreference> preferences =
      OperandPreferencesFromFormat(node->format());
  XLS_RET_CHECK_EQ(preferences.size(), node->args().size());
  // Replace kDefault values with the format specified in the options if it is
  // not kDefault. This enables user override of default format preference.
  if (options_.format_preference != FormatPreference::kDefault) {
    for (FormatPreference& preference : preferences) {
      preference = preference == FormatPreference::kDefault
                       ? options_.format_preference
                       : preference;
    }
  }
  std::vector<ValueFormatDescriptor> value_fmt_descs;
  for (size_t i = 0; i < node->args().size(); ++i) {
    XLS_ASSIGN_OR_RETURN(
        ValueFormatDescriptor value_fmt_desc,
        ExprToValueFormatDescriptor(node->args().at(i), type_info_,
                                    preferences.at(i)));
    value_fmt_descs.push_back(std::move(value_fmt_desc));
  }

  Bytecode::TraceData trace_data(
      std::vector<FormatStep>(node->format().begin(), node->format().end()),
      std::move(value_fmt_descs));
  if (IsEmitMacro(*node)) {
    bytecode_.push_back(
        Bytecode(node->span(), Bytecode::Op::kEmitFmt, std::move(trace_data)));
    return absl::OkStatus();
  }
  CHECK(node->macro() == "trace_fmt!" || node->macro() == "vtrace_fmt!")
      << "Expected trace_fmt! or vtrace_fmt! but got: " << node->macro();
  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kTraceFmt, std::move(trace_data)));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleSlice(const Index* node, Slice* slice) {
  std::optional<StartAndWidth> saw = type_info_->GetSliceStartAndWidth(
      slice,
      caller_bindings_.has_value() ? *caller_bindings_ : ParametricEnv());
  if (!saw.has_value()) {
    return absl::InternalError(absl::StrFormat(
        "Expected start-and-width data for slice `%s` @ %s to be populated "
        "from type checking.",
        slice->ToString(), node->span().ToString(file_table())));
  }

  XLS_RET_CHECK_GE(saw->start, 0);
  XLS_RET_CHECK_GE(saw->width, 0);

  // Helper for either getting the span of the given slice index or, if that
  // slice index is nullptr, getting the span from the index operation as a
  // fallback.
  auto span_or_default = [&](Expr* slice_index) -> Span {
    if (slice_index != nullptr) {
      return slice_index->span();
    }
    return node->span();
  };

  bytecode_.push_back(Bytecode(span_or_default(slice->start()),
                               Bytecode::Op::kLiteral,
                               InterpValue::MakeU32(saw->start)));
  bytecode_.push_back(Bytecode(span_or_default(slice->limit()),
                               Bytecode::Op::kLiteral,
                               InterpValue::MakeU32(saw->width)));

  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kSlice));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleWidthSlice(const Index* node,
                                               WidthSlice* width_slice) {
  XLS_RETURN_IF_ERROR(width_slice->start()->AcceptExpr(this));

  std::optional<Type*> maybe_type = type_info_->GetItem(width_slice->width());
  if (!maybe_type.has_value()) {
    return absl::InternalError(absl::StrCat(
        "Could not find concrete type for slice width parameter \"",
        width_slice->width()->ToString(), "\"."));
  }

  MetaType* type = dynamic_cast<MetaType*>(maybe_type.value());
  XLS_RET_CHECK(type != nullptr) << maybe_type.value()->ToString();
  XLS_RET_CHECK(IsBitsLike(*type->wrapped())) << type->ToString();

  bytecode_.push_back(
      Bytecode(node->span(), Bytecode::Op::kWidthSlice, type->CloneToUnique()));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleIndex(const Index* node) {
  XLS_RETURN_IF_ERROR(node->lhs()->AcceptExpr(this));

  if (std::holds_alternative<Slice*>(node->rhs())) {
    Slice* slice = std::get<Slice*>(node->rhs());
    return HandleSlice(node, slice);
  }

  if (std::holds_alternative<WidthSlice*>(node->rhs())) {
    WidthSlice* width_slice = std::get<WidthSlice*>(node->rhs());
    return HandleWidthSlice(node, width_slice);
  }

  // Otherwise, it's a regular [array or tuple] index op.
  Expr* expr = std::get<Expr*>(node->rhs());
  XLS_RETURN_IF_ERROR(expr->AcceptExpr(this));
  Add(Bytecode::MakeIndex(node->span()));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::PushResolvedCallee(const Invocation* invocation) {
  XLS_ASSIGN_OR_RETURN(const Function* func, type_info_->GetCallee(invocation));
  Add(Bytecode::MakeLiteral(
      invocation->span(),
      InterpValue::MakeFunction(InterpValue::UserFnData{func->owner(), func})));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleInvocation(const Invocation* node) {
  if (NameRef* name_ref = dynamic_cast<NameRef*>(node->callee());
      name_ref != nullptr && name_ref->IsBuiltin()) {
    VLOG(10) << "HandleInvocation; builtin name_ref: " << name_ref->ToString();

    if (name_ref->identifier() == "array_size") {
      return HandleBuiltinArraySize(node);
    }
    if (name_ref->identifier() == "bit_count") {
      return HandleBuiltinBitCount(node);
    }
    if (name_ref->identifier() == "checked_cast") {
      return HandleBuiltinCheckedCast(node);
    }
    if (name_ref->identifier() == "configured_value_or") {
      return HandleBuiltinConfiguredValueOr(node);
    }
    if (name_ref->identifier() == "decode") {
      return HandleBuiltinDecode(node);
    }
    if (name_ref->identifier() == "element_count") {
      return HandleBuiltinElementCount(node);
    }
    if (name_ref->identifier() == "join") {
      return HandleBuiltinJoin(node);
    }
    if (name_ref->identifier() == "read") {
      return HandleBuiltinRead(node);
    }
    if (name_ref->identifier() == "recv") {
      return HandleBuiltinRecv(node);
    }
    if (name_ref->identifier() == "recv_if") {
      return HandleBuiltinRecvIf(node);
    }
    if (name_ref->identifier() == "recv_if_non_blocking") {
      return HandleBuiltinRecvIfNonBlocking(node);
    }
    if (name_ref->identifier() == "recv_non_blocking") {
      return HandleBuiltinRecvNonBlocking(node);
    }
    if (name_ref->identifier() == "send") {
      return HandleBuiltinSend(node);
    }
    if (name_ref->identifier() == "send_if") {
      return HandleBuiltinSendIf(node);
    }
    if (name_ref->identifier() == "token") {
      return HandleBuiltinToken(node);
    }
    if (name_ref->identifier() == "trace!") {
      return HandleBuiltinTrace(node);
    }
    if (name_ref->identifier() == "widening_cast") {
      return HandleBuiltinWideningCast(node);
    }
    if (name_ref->identifier() == "write") {
      return HandleBuiltinWrite(node);
    }
  }

  // Methods of the builtin `Source`/`Sink` are called on an `Attr`, so they
  // are resolved by callee rather than by name.
  if (node->callee()->kind() == AstNodeKind::kAttr) {
    XLS_ASSIGN_OR_RETURN(const Function* callee, type_info_->GetCallee(node));
    if (IsChannelSetupMethod(callee)) {
      return HandleBuiltinChannelSetupMethod(node);
    }
  } else if (node->callee()->kind() == AstNodeKind::kColonRef ||
             node->callee()->kind() == AstNodeKind::kFunctionRef) {
    XLS_ASSIGN_OR_RETURN(const Function* callee, type_info_->GetCallee(node));
    if (IsChannelConfigNew(callee)) {
      return HandleBuiltinChannelConfigNew(node, callee);
    }
  }

  for (auto* arg : node->args()) {
    XLS_RETURN_IF_ERROR(arg->AcceptExpr(this));
  }

  if (node->callee()->kind() == AstNodeKind::kAttr) {
    // Place the struct instance on the stack as the self argument.
    XLS_RETURN_IF_ERROR(
        absl::down_cast<const Attr*>(node->callee())->lhs()->AcceptExpr(this));
    XLS_RETURN_IF_ERROR(PushResolvedCallee(node));
  } else if (node->callee()->kind() == AstNodeKind::kColonRef) {
    XLS_RETURN_IF_ERROR(PushResolvedCallee(node));
  } else {
    XLS_RETURN_IF_ERROR(node->callee()->AcceptExpr(this));
  }

  std::optional<ParametricEnv> callee_bindings;
  absl::optional_ref<const ParametricEnv> callee_bindings_from_invocation =
      type_info_->GetInvocationCalleeBindings(
          node, caller_bindings_.value_or(ParametricEnv()));
  if (callee_bindings_from_invocation.has_value()) {
    callee_bindings = *callee_bindings_from_invocation;
  }

  bytecode_.push_back(Bytecode(
      node->span(), Bytecode::Op::kCall,
      Bytecode::InvocationData{node, caller_bindings_, callee_bindings}));
  return absl::OkStatus();
}

absl::StatusOr<Bytecode::MatchArmItem> BytecodeEmitter::HandlePatternExpr(
    const PatternTree& pattern, Type* type) {
  if (!std::holds_alternative<TuplePattern*>(pattern)) {
    return absl::visit(
        Visitor{
            [&](NameRef* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              using ValueT = std::variant<InterpValue, Bytecode::SlotIndex>;
              XLS_ASSIGN_OR_RETURN(ValueT item_value, HandleNameRefInternal(n));
              if (std::holds_alternative<InterpValue>(item_value)) {
                return Bytecode::MatchArmItem::MakeInterpValue(
                    std::get<InterpValue>(item_value));
              }

              return Bytecode::MatchArmItem::MakeLoad(
                  std::get<Bytecode::SlotIndex>(item_value));
            },
            [&](Number* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              XLS_ASSIGN_OR_RETURN(FormattedInterpValue number,
                                   HandleNumberInternal(n));
              return Bytecode::MatchArmItem::MakeInterpValue(number.value);
            },
            [&](Range* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              XLS_ASSIGN_OR_RETURN(
                  FormattedInterpValue start,
                  HandleNumberInternal(absl::down_cast<Number*>(n->start())));
              XLS_ASSIGN_OR_RETURN(
                  FormattedInterpValue end,
                  HandleNumberInternal(absl::down_cast<Number*>(n->end())));
              if (n->inclusive_end()) {
                XLS_ASSIGN_OR_RETURN(end.value,
                                     end.value.IncrementZeroExtendIfOverflow());
              }
              return Bytecode::MatchArmItem::MakeRange(start.value, end.value);
            },
            [&](ColonRef* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              XLS_ASSIGN_OR_RETURN(InterpValue value,
                                   HandleColonRefInternal(n));
              return Bytecode::MatchArmItem::MakeInterpValue(value);
            },
            [&](NameDef* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              int64_t slot_index = next_slotno_++;
              namedef_to_slot_[n] = slot_index;
              return Bytecode::MatchArmItem::MakeStore(
                  Bytecode::SlotIndex(slot_index));
            },
            [&](WildcardPattern* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              return Bytecode::MatchArmItem::MakeWildcard();
            },
            [&](SumVariantPayloadPattern* /*n*/)
                -> absl::StatusOr<Bytecode::MatchArmItem> {
              return absl::UnimplementedError(
                  "Semantic sum patterns are not supported by the bytecode "
                  "runtime.");
            },
            [&](RestOfTuple* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              return Bytecode::MatchArmItem::MakeRestOfTuple();
            },
            [&](StructPattern* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              return absl::InternalError("Struct pattern reached leaf handler");
            },
            [&](TuplePattern* n) -> absl::StatusOr<Bytecode::MatchArmItem> {
              return absl::InternalError("Tuple pattern reached leaf handler");
            },
        },
        pattern);
  }

  TuplePattern* tuple_pattern = std::get<TuplePattern*>(pattern);
  auto* tuple_type = absl::down_cast<TupleType*>(type);
  if (tuple_type == nullptr) {
    return TypeInferenceErrorStatus(
        tuple_pattern->span(), type,
        "Pattern expected matched-on type to be a tuple.", file_table());
  }

  XLS_ASSIGN_OR_RETURN(
      (auto [number_of_tuple_elements, non_rest_pattern_member_count]),
      GetTupleSizes(tuple_pattern, tuple_type));

  // TODO: https://github.com/google/xls/issues/1459 - This is at least the
  // 3rd if not 4th time a loop like this has been written. It should be
  // refactored into a common utility function.
  std::vector<Bytecode::MatchArmItem> elements;
  int64_t tuple_index = 0;
  const std::vector<PatternTree>& members = tuple_pattern->members();
  for (int64_t member_index = 0; member_index < members.size();
       ++member_index) {
    const PatternTree& subpattern = members[member_index];
    if (IsRestOfTupleLeaf(subpattern)) {
      // Skip ahead.
      int64_t wildcards_to_insert =
          number_of_tuple_elements - non_rest_pattern_member_count;
      tuple_index += wildcards_to_insert;

      for (int64_t i = 0; i < wildcards_to_insert; ++i) {
        elements.push_back(Bytecode::MatchArmItem::MakeWildcard());
      }
      continue;
    }

    Type& subtype = tuple_type->GetMemberType(tuple_index);
    XLS_ASSIGN_OR_RETURN(Bytecode::MatchArmItem element,
                         HandlePatternExpr(subpattern, &subtype));
    elements.push_back(element);
    tuple_index++;
  }
  return Bytecode::MatchArmItem::MakeTuple(std::move(elements));
}

absl::Status BytecodeEmitter::DestructureLet(const PatternTree& pattern,
                                             Type* type) {
  if (const auto* fields = std::get_if<StructPattern*>(&pattern)) {
    // Structs are tuples at runtime. Expand the RHS once, then consume fields
    // in declaration order, not pattern order, popping those ignored by `_`
    // or `..` instead of storing them.
    const StructType& struct_type = type->AsStruct();
    XLS_ASSIGN_OR_RETURN(
        std::vector<NameDef*> bindings,
        (*fields)->GetBindingsInOrder(struct_type.nominal_type()));
    Add(Bytecode((*fields)->span(), Bytecode::Op::kExpandTuple));
    for (int64_t i = 0; i < bindings.size(); ++i) {
      if (bindings[i] == nullptr) {
        Add(Bytecode::MakePop((*fields)->span()));
      } else {
        XLS_RETURN_IF_ERROR(
            DestructureLet(bindings[i], struct_type.members()[i].get()));
      }
    }
    return absl::OkStatus();
  }
  if (!std::holds_alternative<TuplePattern*>(pattern)) {
    if (IsWildcardLeaf(pattern) || IsRestOfTupleLeaf(pattern)) {
      // We can just drop this one.
      Add(Bytecode::MakePop(GetPatternSpan(pattern)));
      return absl::OkStatus();
    }

    NameDef* name_def = std::get<NameDef*>(pattern);
    if (!namedef_to_slot_.contains(name_def)) {
      namedef_to_slot_.insert({name_def, next_slotno_++});
    }
    int64_t slot = namedef_to_slot_.at(name_def);
    Add(Bytecode::MakeStore(GetPatternSpan(pattern),
                            Bytecode::SlotIndex(slot)));
  } else {
    TuplePattern* tuple_pattern = std::get<TuplePattern*>(pattern);
    // Pushes each element of the current level of the tuple
    // onto the stack in reverse order, e.g., (a, (b, c)) pushes (b, c) then a
    Add(Bytecode(tuple_pattern->span(), Bytecode::Op::kExpandTuple));

    // Note: we intentionally don't check validity of the tuple here; that's
    // done by typechecking.
    TupleType* tuple_type = dynamic_cast<TupleType*>(type);
    if (tuple_type == nullptr) {
      return absl::InternalError(
          absl::StrFormat("Type %s is not of type TupleType",
                          type == nullptr ? "<null>" : type->ToString()));
    }

    int64_t tuple_index = 0;
    for (int64_t member_index = 0;
         member_index < tuple_pattern->members().size(); ++member_index) {
      const PatternTree& member = tuple_pattern->members()[member_index];
      if (IsRestOfTupleLeaf(member)) {
        int64_t number_of_tuple_elements = tuple_type->members().size();
        // Decrement for the rest-of-tuple
        int64_t non_rest_pattern_member_count =
            tuple_pattern->members().size() - 1;

        // Skip ahead to account for the needed remaining elements.
        int64_t difference =
            number_of_tuple_elements - non_rest_pattern_member_count;
        tuple_index += difference;

        // Pop unused tuple elements
        for (int64_t pop_count = 0; pop_count < difference; ++pop_count) {
          Add(Bytecode::MakePop(GetPatternSpan(member)));
        }
        continue;
      }
      XLS_RETURN_IF_ERROR(
          DestructureLet(member, &tuple_type->GetMemberType(tuple_index)));
      ++tuple_index;
    }
  }
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleLambda(const Lambda* node) {
  return absl::InternalError("Should not encounter Lambda node at this stage.");
}

absl::Status BytecodeEmitter::HandleLet(const Let* node) {
  XLS_RETURN_IF_ERROR(node->rhs()->AcceptExpr(this));
  std::optional<Type*> type = type_info_->GetItem(node->rhs());
  if (type.has_value()) {
    return DestructureLet(node->pattern(), type.value());
  }
  return absl::InternalError(absl::StrFormat(
      "@ %s: Could not retrieve type of right-hand side of `let`.",
      node->span().ToString(file_table())));
}

absl::Status BytecodeEmitter::HandleNameRef(const NameRef* node) {
  XLS_ASSIGN_OR_RETURN(auto result, HandleNameRefInternal(node));
  AddResult(node->span(), result);
  return absl::OkStatus();
}

void BytecodeEmitter::AddResult(
    const Span span, std::variant<InterpValue, Bytecode::SlotIndex> result) {
  if (std::holds_alternative<InterpValue>(result)) {
    Add(Bytecode::MakeLiteral(span, std::get<InterpValue>(result)));
  } else {
    Add(Bytecode::MakeLoad(span, std::get<Bytecode::SlotIndex>(result)));
  }
}

absl::StatusOr<InterpValue> BytecodeEmitter::HandleExternRef(
    const NameRef& name_ref, const NameDef& name_def,
    UseTreeEntry& use_tree_entry) {
  XLS_ASSIGN_OR_RETURN(const ImportedInfo* imported_info,
                       type_info_->GetImportedOrError(&use_tree_entry));
  Module* referenced_module = imported_info->module;
  std::optional<ModuleMember*> member =
      referenced_module->FindMemberWithName(name_def.identifier());
  XLS_RET_CHECK(member.has_value());

  // Note: we currently do not support re-exporting a `use` binding, when we do,
  // this will need to potentially walk transitively to the definition.
  std::optional<InterpValue> value = absl::visit(
      Visitor{[&](Function* f) -> std::optional<InterpValue> {
                // Type checking should have validated we refer to public
                // members.
                CHECK(f->is_public()) << f->ToString();
                return InterpValue::MakeFunction(
                    InterpValue::UserFnData{f->owner(), f});
              },
              [&](ConstantDef* cd) -> std::optional<InterpValue> {
                // Type checking should have validated we refer to public
                // members.
                CHECK(cd->is_public()) << cd->ToString();
                std::optional<InterpValue> value =
                    imported_info->type_info->GetConstExprOption(cd->value());
                // ConstantDef should always have a ConstExpr value associated
                // with it.
                CHECK(value.has_value());
                return value;
              },
              [&](auto) -> std::optional<InterpValue> { return std::nullopt; }},
      *member.value());
  if (value.has_value()) {
    return value.value();
  }
  return absl::InternalError(absl::StrFormat(
      "Unhandled external reference to `%s` kind `%s` via `%s` @ %s",
      name_def.identifier(), GetModuleMemberTypeName(*member.value()),
      use_tree_entry.parent()->ToString(),
      name_def.span().ToString(file_table())));
}

absl::StatusOr<std::variant<InterpValue, Bytecode::SlotIndex>>
BytecodeEmitter::HandleNameRefInternal(const NameRef* node) {
  AnyNameDef any_name_def = node->name_def();

  using ResultT =
      absl::StatusOr<std::variant<InterpValue, Bytecode::SlotIndex>>;
  return absl::visit(
      Visitor{[&](BuiltinNameDef* builtin_def) -> ResultT {
                CHECK(builtin_def != nullptr);
                // Builtins don't have NameDefs, so we can't use slots to store
                // them. It's simpler to just emit a literal InterpValue to
                // represent the built-in function, anyway.
                XLS_ASSIGN_OR_RETURN(
                    Builtin builtin,
                    BuiltinFromString(builtin_def->identifier()));
                return InterpValue::MakeFunction(builtin);
              },
              [&](const NameDef* name_def) -> ResultT {
                CHECK(name_def != nullptr);
                AstNode* definer = name_def->definer();

                if (auto* use_tree_entry = dynamic_cast<UseTreeEntry*>(definer);
                    use_tree_entry != nullptr) {
                  return HandleExternRef(*node, *name_def, *use_tree_entry);
                }
                return HandleNameDefInternal(name_def);
              }},
      any_name_def);
}

absl::StatusOr<std::variant<InterpValue, Bytecode::SlotIndex>>
BytecodeEmitter::HandleNameDefInternal(const NameDef* node) {
  std::optional<InterpValue> const_value = type_info_->GetConstExprOption(node);
  if (const_value.has_value() && const_value->IsStateElementReference()) {
    return *const_value;
  }

  AstNode* definer = node->definer();
  // Emit function and constant refs directly so that they can be
  // stack elements without having to load slots with them.
  if (auto* f = dynamic_cast<Function*>(definer); f != nullptr) {
    return InterpValue::MakeFunction(InterpValue::UserFnData{f->owner(), f});
  }
  if (auto* cd = dynamic_cast<ConstantDef*>(definer); cd != nullptr) {
    return type_info_->GetConstExpr(cd->value());
  }

  // The value is either a local name or a parametric name.
  if (namedef_to_slot_.contains(node)) {
    int64_t slotno = namedef_to_slot_.at(node);
    return Bytecode::SlotIndex(slotno);
  }

  const auto parametric_it = parametrics_.find(node);
  if (parametric_it != parametrics_.end()) {
    return parametric_it->second;
  }

  if (caller_bindings_.has_value()) {
    absl::flat_hash_map<std::string, InterpValue> bindings_map =
        caller_bindings_.value().ToMap();
    if (bindings_map.contains(node->identifier())) {
      return caller_bindings_.value().ToMap().at(node->identifier());
    }
  }

  return absl::InternalError(
      absl::StrCat("BytecodeEmitter could not find slot or binding for name: ",
                   node->ToString(), " @ ", node->span().ToString(file_table()),
                   " stack: ", GetSymbolizedStackTraceAsString()));
}

absl::Status BytecodeEmitter::HandleNumber(const Number* node) {
  XLS_ASSIGN_OR_RETURN(FormattedInterpValue value, HandleNumberInternal(node));
  Add(Bytecode::MakeLiteral(node->span(), value.value,
                            value.format_descriptor));
  return absl::OkStatus();
}

absl::StatusOr<BytecodeEmitter::FormattedInterpValue>
BytecodeEmitter::HandleNumberInternal(const Number* node) {
  std::optional<Type*> type_or = type_info_->GetItem(node);
  if (!type_or.has_value()) {
    return absl::InternalError(
        absl::StrCat("Could not find type for number: ", node->ToString()));
  }

  std::optional<BitsLikeProperties> bits_like = GetBitsLike(*type_or.value());

  XLS_RET_CHECK(bits_like.has_value())
      << "Not bits-like; number:" << node->ToString();

  XLS_ASSIGN_OR_RETURN(int64_t dim_val, bits_like->size.GetAsInt64());
  XLS_ASSIGN_OR_RETURN(bool is_signed, bits_like->is_signed.GetAsBool());

  XLS_ASSIGN_OR_RETURN(Bits bits_value, node->GetBits(dim_val, file_table()));
  return FormattedInterpValue{
      .value = InterpValue::MakeBits(is_signed, bits_value),
      .format_descriptor = GetFormatDescriptorFromNumber(node)};
}

absl::Status BytecodeEmitter::HandleRange(const Range* node) {
  XLS_RETURN_IF_ERROR(node->start()->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(node->end()->AcceptExpr(this));
  Add(Bytecode::MakeRange(node->span()));
  if (node->inclusive_end()) {
    // If the end is inclusive, we evaluate `end` again and concatenate it with
    // the regular range `[start, end)` to make `[start, end]`.
    XLS_RETURN_IF_ERROR(node->end()->AcceptExpr(this));
    Add(Bytecode(node->end()->span(), Bytecode::Op::kCreateArray,
                 Bytecode::NumElements(1)));
    Add(Bytecode(node->span(), Bytecode::Op::kConcat));
  }
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleSpawn(const Spawn* node) {
  XLS_ASSIGN_OR_RETURN(Proc * proc, ResolveProc(node->callee(), type_info_));
  for (const Expr* arg : node->config()->args()) {
    XLS_RETURN_IF_ERROR(arg->AcceptExpr(this));
  }
  XLS_RET_CHECK_EQ(node->next()->args().size(), 1);
  XLS_ASSIGN_OR_RETURN(InterpValue initial_state,
                       type_info_->GetConstExpr(node->next()->args()[0]));

  // The whole Proc is parameterized, not the individual invocations
  // (config/next), so we can use either invocation to get the bindings.
  const ParametricEnv caller_bindings =
      caller_bindings_.has_value() ? caller_bindings_.value() : ParametricEnv();
  absl::optional_ref<const ParametricEnv> maybe_callee_bindings =
      type_info_->GetInvocationCalleeBindings(node->config(), caller_bindings);
  std::optional<ParametricEnv> final_bindings = std::nullopt;
  if (maybe_callee_bindings.has_value()) {
    final_bindings = *maybe_callee_bindings;
  }

  Bytecode::SpawnFunctions spawn_functions = {.config = node->config(),
                                              .next = node->next()};
  Bytecode::SpawnData spawn_data{spawn_functions, proc, initial_state,
                                 caller_bindings, final_bindings};
  Add(Bytecode::MakeSpawn(node->span(), spawn_data));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleString(const String* node) {
  std::vector<InterpValue> u8s;
  for (unsigned char c : node->text()) {
    u8s.push_back(InterpValue::MakeUBits(/*bit_count=*/8, static_cast<int>(c)));
  }

  Add(Bytecode::MakeLiteral(node->span(),
                            InterpValue::MakeArray(std::move(u8s)).value()));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleStructInstance(const StructInstance* node) {
  XLS_ASSIGN_OR_RETURN(StructTypeBase * struct_type,
                       type_info_->GetItemAs<StructTypeBase>(node));

  const StructDefBase& struct_def = struct_type->struct_def_base();
  if (struct_def.kind() == AstNodeKind::kProcDef) {
    // The result of instantiating an impl-style proc is always a constexpr
    // created by type inference.
    XLS_ASSIGN_OR_RETURN(InterpValue proc_inst, type_info_->GetConstExpr(node));
    Add(Bytecode::MakeLiteral(node->span(), proc_inst));
    return absl::OkStatus();
  }

  for (const std::pair<std::string, Expr*>& member :
       node->GetOrderedMembers(&struct_def)) {
    XLS_RETURN_IF_ERROR(member.second->AcceptExpr(this));
  }

  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kCreateTuple,
                               Bytecode::NumElements(struct_def.size())));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleSumInstance(const SumInstance*) {
  return absl::UnimplementedError(
      "Semantic sum execution is not supported by the bytecode runtime.");
}

absl::Status BytecodeEmitter::HandleSplatStructInstance(
    const SplatStructInstance* node) {
  // For each field in the struct:
  //   If it's specified in the SplatStructInstance, then use it,
  //   otherwise extract it from the base struct.
  XLS_ASSIGN_OR_RETURN(StructType * struct_type,
                       type_info_->GetItemAs<StructType>(node));

  XLS_ASSIGN_OR_RETURN(std::vector<std::string> member_names,
                       struct_type->GetMemberNames());

  absl::flat_hash_map<std::string, Expr*> new_members;
  for (const std::pair<std::string, Expr*>& new_member : node->members()) {
    new_members[new_member.first] = new_member.second;
  }

  // To extract values from the base struct, we need to visit it and extract the
  // appropriate attr (i.e., index into the representative tuple).
  // Referencing a base struct doesn't have side effects, so we can just
  // visit it as often as we need.

  // Member names is ordered.
  for (int i = 0; i < member_names.size(); i++) {
    std::string& member_name = member_names.at(i);
    if (new_members.contains(member_name)) {
      XLS_RETURN_IF_ERROR(new_members.at(member_name)->AcceptExpr(this));
    } else {
      XLS_RETURN_IF_ERROR(node->splatted()->AcceptExpr(this));
      Add(Bytecode::MakeLiteral(node->span(), InterpValue::MakeU64(i)));
      Add(Bytecode::MakeIndex(node->span()));
    }
  }

  const StructDef& struct_def = struct_type->nominal_type();
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kCreateTuple,
                               Bytecode::NumElements(struct_def.size())));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleTupleIndex(const TupleIndex* node) {
  XLS_RETURN_IF_ERROR(node->lhs()->AcceptExpr(this));
  XLS_RETURN_IF_ERROR(node->index()->AcceptExpr(this));
  Add(Bytecode::MakeIndex(node->span()));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleUnop(const Unop* node) {
  XLS_RETURN_IF_ERROR(node->operand()->AcceptExpr(this));
  switch (node->unop_kind()) {
    case UnopKind::kInvert:
      Add(Bytecode::MakeInvert(node->span()));
      break;
    case UnopKind::kNegate:
      bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kNegate));
      break;
  }
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleVerbatimNode(const VerbatimNode* node) {
  return absl::UnimplementedError("Should not emit VerbatimNode");
}

absl::Status BytecodeEmitter::HandleXlsTuple(const XlsTuple* node) {
  for (auto* member : node->members()) {
    XLS_RETURN_IF_ERROR(member->AcceptExpr(this));
  }

  // Pop the N elements and push the result as a single value.
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kCreateTuple,
                               Bytecode::NumElements(node->members().size())));
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleConditional(const Conditional* node) {
  // constexpr if selects a branch without producing additional bytecode,
  // by passing the visitor to the chosen branch.
  if (node->IsConst()) {
    XLS_ASSIGN_OR_RETURN(InterpValue test_value,
                         type_info_->GetConstExpr(node->test()));
    if (test_value.IsTrue()) {
      XLS_RETURN_IF_ERROR(node->consequent()->AcceptExpr(this));
    } else {
      XLS_RETURN_IF_ERROR(ToExprNode(node->alternate())->AcceptExpr(this));
    }
    return absl::OkStatus();
  }
  // Structure is:
  //
  //  $test
  //  jump_if =>consequent
  // alternate:
  //  $alternate
  //  jump =>join
  // consequent:
  //  jump_dest
  //  $consequent
  // join:
  //  jump_dest
  XLS_RETURN_IF_ERROR(node->test()->AcceptExpr(this));
  size_t jump_if_index = bytecode_.size();
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpRelIf,
                               Bytecode::kPlaceholderJumpAmount));
  XLS_RETURN_IF_ERROR(ToExprNode(node->alternate())->AcceptExpr(this));
  size_t jump_index = bytecode_.size();
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpRel,
                               Bytecode::kPlaceholderJumpAmount));
  size_t consequent_index = bytecode_.size();
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpDest));
  XLS_RETURN_IF_ERROR(node->consequent()->AcceptExpr(this));
  size_t jumpdest_index = bytecode_.size();

  // Now patch up the jumps since we now know the relative PCs we're jumping to.
  // TODO(leary): 2021-12-10 Keep track of the stack depth so we can validate it
  // at the jump destination.
  bytecode_.push_back(Bytecode(node->span(), Bytecode::Op::kJumpDest));
  bytecode_.at(jump_if_index).PatchJumpTarget(consequent_index - jump_if_index);
  bytecode_.at(jump_index).PatchJumpTarget(jumpdest_index - jump_index);
  return absl::OkStatus();
}

absl::Status BytecodeEmitter::HandleConstFor(const ConstFor* node) {
  std::optional<const Expr*> unrolled = type_info_->GetUnrolledLoop(
      node, caller_bindings_.has_value() ? *caller_bindings_ : ParametricEnv());
  if (unrolled.has_value()) {
    return (*unrolled)->AcceptExpr(this);
  }
  return absl::UnimplementedError(
      "ConstFor nodes aren't interpretable/emittable until after they have "
      "been unrolled.");
}

absl::Status BytecodeEmitter::HandleMatch(const Match* node) {
  // Const match only needs to produce bytecode for selected
  // branch value, which should be already known and stored
  // after the type evaluation stage.
  if (node->IsConst()) {
    XLS_ASSIGN_OR_RETURN(uint32_t arm_id,
                         type_info_->GetArmSelectionResult(node));
    MatchArm* arm = node->arms()[arm_id];
    return arm->expr()->AcceptExpr(this);
  }

  // Structure is: (value-to-match is at TOS0)
  //
  //  <value-to-match present>
  //  dup                       # Duplicate the value to match so the test can
  //                            # consume it and we can go to the next one if it
  //                            # fails.
  //  arm0_matcher_value        # The value to match against.
  //  ne                        # If it's not a match...
  //  jump_rel_if =>arm1_match  # Jump to the next arm!
  //  pop                       # Otherwise, we don't need the matchee any more,
  //                            # we found what arm we want to eval.
  //  $arm0_expr                # Eval the arm RHS.
  //  jump =>done               # Done evaluating the match, goto done.
  // arm1_match:                # Next match arm test...
  //  jump_dest                 # Is something we jump to.
  //  dup                       # It also needs to copy in case its test fails.
  //  arm1_matcher_value        # etc.
  //  ne
  //  jump_rel_if => wild_arm_match
  //  pop
  //  $arm1_expr
  //  jump =>done
  // wild_arm_match:            # Final arm must be wildcard.
  //  pop                       # Where we don't care about the matched value.
  //  $wild_arm_expr            # We just eval the RHS.
  // done:
  //  jump_dest                 # TOS0 holds result, matched value is gone.
  XLS_RETURN_IF_ERROR(node->matched()->AcceptExpr(this));

  const std::vector<MatchArm*>& arms = node->arms();
  if (arms.empty()) {
    return absl::InternalError("At least one match arm is required.");
  }

  std::vector<size_t> arm_offsets;
  std::vector<size_t> jumps_to_next;
  std::vector<size_t> jumps_to_done;

  std::optional<Type*> type = type_info_->GetItem(node->matched());
  if (!type.has_value()) {
    return absl::InternalError(
        absl::StrCat("Could not find type for matched value: ",
                     node->matched()->ToString()));
  }
  for (size_t arm_idx = 0; arm_idx < node->arms().size(); ++arm_idx) {
    auto outer_scope_slots = namedef_to_slot_;
    absl::Cleanup cleanup = [this, &outer_scope_slots]() {
      namedef_to_slot_ = outer_scope_slots;
    };

    MatchArm* arm = node->arms()[arm_idx];
    arm_offsets.push_back(bytecode_.size());
    // We don't jump to the first arm test, but we jump to all the subsequent
    // ones.
    if (arm_offsets.size() > 1) {
      Add(Bytecode::MakeJumpDest(node->span()));
    }

    const std::vector<PatternTree>& patterns = arm->patterns();
    // First, prime the stack with all the copies of the matchee we'll need.
    for (int pattern_idx = 0; pattern_idx < patterns.size(); pattern_idx++) {
      Add(Bytecode::MakeDup(node->matched()->span()));
    }

    for (int pattern_idx = 0; pattern_idx < patterns.size(); pattern_idx++) {
      // Then we match each arm. We OR with the prev. result (if there is one)
      // and swap to the next copy of the matchee, unless this is the last
      // pattern.
      const PatternTree& pattern = arm->patterns()[pattern_idx];
      XLS_ASSIGN_OR_RETURN(Bytecode::MatchArmItem arm_item,
                           HandlePatternExpr(pattern, type.value()));
      Add(Bytecode::MakeMatchArm(GetPatternSpan(pattern), arm_item));

      if (pattern_idx != 0) {
        Add(Bytecode::MakeLogicalOr(GetPatternSpan(pattern)));
      }
      if (pattern_idx != patterns.size() - 1) {
        Add(Bytecode::MakeSwap(GetPatternSpan(pattern)));
      }
    }
    Add(Bytecode::MakeInvert(arm->span()));
    jumps_to_next.push_back(bytecode_.size());
    Add(Bytecode::MakeJumpRelIf(arm->span(), Bytecode::kPlaceholderJumpAmount));
    // Pop the value being matched since now we're going to produce the final
    // result.
    Add(Bytecode::MakePop(arm->span()));

    // The arm matched: calculate the resulting expression and jump
    // unconditionally to "done".
    XLS_RETURN_IF_ERROR(arm->expr()->AcceptExpr(this));
    jumps_to_done.push_back(bytecode_.size());
    Add(Bytecode::MakeJumpRel(arm->span(), Bytecode::kPlaceholderJumpAmount));
  }

  // Finally, handle the case where no arm matched, which is a failure.
  // Theoretically, we could reduce bytecode size by omitting this when the last
  // arm is strictly wildcards, but it doesn't seem worth the effort.
  arm_offsets.push_back(bytecode_.size());
  Add(Bytecode::MakeJumpDest(node->span()));

  std::vector<FormatStep> steps;
  steps.push_back("The value was not matched: value: ");
  steps.push_back(FormatPreference::kDefault);
  Add(Bytecode(node->span(), Bytecode::Op::kFail,
               Bytecode::TraceData(steps, {})));

  size_t done_offset = bytecode_.size();
  Add(Bytecode::MakeJumpDest(node->span()));

  // One extra for the fall-through failure case.
  CHECK_EQ(node->arms().size() + 1, arm_offsets.size());
  CHECK_EQ(node->arms().size(), jumps_to_next.size());
  for (size_t i = 0; i < jumps_to_next.size(); ++i) {
    size_t jump_offset = jumps_to_next[i];
    size_t next_offset = arm_offsets[i + 1];
    VLOG(5) << "Patching jump offset " << jump_offset
            << " to jump to next_offset " << next_offset;
    bytecode_.at(jump_offset).PatchJumpTarget(next_offset - jump_offset);
  }

  for (size_t offset : jumps_to_done) {
    VLOG(5) << "Patching jump-to-done offset " << offset
            << " to jump to done_offset " << done_offset;
    bytecode_.at(offset).PatchJumpTarget(done_offset - offset);
  }

  return absl::OkStatus();
}

}  // namespace xls::dslx
