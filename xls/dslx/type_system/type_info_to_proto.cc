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

#include "xls/dslx/type_system/type_info_to_proto.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system/type_info.pb.h"
#include "xls/ir/bits.h"

namespace xls::dslx {
namespace {

constexpr int kLegacyNameDefTreeAstNodeKindProtoValue = 21;

// Converts the AstNodeKind (C++ enum class) to its protobuf form.
AstNodeKindProto ToProto(AstNodeKind kind) {
  switch (kind) {
    case AstNodeKind::kAttribute:
      return AST_NODE_KIND_ATTRIBUTE;
    case AstNodeKind::kConstAssert:
      return AST_NODE_KIND_CONST_ASSERT;
    case AstNodeKind::kJoin:
      return AST_NODE_KIND_JOIN;
    case AstNodeKind::kTypeAnnotation:
      return AST_NODE_KIND_TYPE_ANNOTATION;
    case AstNodeKind::kModule:
      return AST_NODE_KIND_MODULE;
    case AstNodeKind::kNameDef:
      return AST_NODE_KIND_NAME_DEF;
    case AstNodeKind::kNameRef:
      return AST_NODE_KIND_NAME_REF;
    case AstNodeKind::kBuiltinNameDef:
      return AST_NODE_KIND_BUILTIN_NAME_DEF;
    case AstNodeKind::kConditional:
      return AST_NODE_KIND_CONDITIONAL;
    case AstNodeKind::kTypeAlias:
      return AST_NODE_KIND_TYPE_ALIAS;
    case AstNodeKind::kTypeRef:
      return AST_NODE_KIND_TYPE_REF;
    case AstNodeKind::kNumber:
      return AST_NODE_KIND_NUMBER;
    case AstNodeKind::kImport:
      return AST_NODE_KIND_IMPORT;
    case AstNodeKind::kUnop:
      return AST_NODE_KIND_UNOP;
    case AstNodeKind::kBinop:
      return AST_NODE_KIND_BINOP;
    case AstNodeKind::kColonRef:
      return AST_NODE_KIND_COLON_REF;
    case AstNodeKind::kParam:
      return AST_NODE_KIND_PARAM;
    case AstNodeKind::kFunction:
      return AST_NODE_KIND_FUNCTION;
    case AstNodeKind::kFunctionRef:
      return AST_NODE_KIND_FUNCTION_REF;
    case AstNodeKind::kProc:
      return AST_NODE_KIND_PROC;
    case AstNodeKind::kProcAlias:
      return AST_NODE_KIND_PROC_ALIAS;
    case AstNodeKind::kArray:
      return AST_NODE_KIND_ARRAY;
    case AstNodeKind::kString:
      return AST_NODE_KIND_STRING;
    case AstNodeKind::kStructInstance:
      return AST_NODE_KIND_STRUCT_INSTANCE;
    case AstNodeKind::kStructMember:
      return AST_NODE_KIND_STRUCT_MEMBER;
    case AstNodeKind::kStructPattern:
      return AST_NODE_KIND_STRUCT_PATTERN;
    case AstNodeKind::kTuplePattern:
      return AST_NODE_KIND_TUPLE_PATTERN;
    case AstNodeKind::kSplatStructInstance:
      return AST_NODE_KIND_SPLAT_STRUCT_INSTANCE;
    case AstNodeKind::kIndex:
      return AST_NODE_KIND_INDEX;
    case AstNodeKind::kRange:
      return AST_NODE_KIND_RANGE;
    case AstNodeKind::kRecv:
      return AST_NODE_KIND_RECV;
    case AstNodeKind::kRecvIf:
      return AST_NODE_KIND_RECV_IF;
    case AstNodeKind::kRecvIfNonBlocking:
      return AST_NODE_KIND_RECV_IF_NON_BLOCKING;
    case AstNodeKind::kRecvNonBlocking:
      return AST_NODE_KIND_RECV_NON_BLOCKING;
    case AstNodeKind::kSend:
      return AST_NODE_KIND_SEND;
    case AstNodeKind::kSendIf:
      return AST_NODE_KIND_SEND_IF;
    case AstNodeKind::kTestFunction:
      return AST_NODE_KIND_TEST_FUNCTION;
    case AstNodeKind::kFuzzTestFunction:
      return AST_NODE_KIND_FUZZ_TEST_FUNCTION;
    case AstNodeKind::kTestProc:
      return AST_NODE_KIND_TEST_PROC;
    case AstNodeKind::kWildcardPattern:
      return AST_NODE_KIND_WILDCARD_PATTERN;
    case AstNodeKind::kWidthSlice:
      return AST_NODE_KIND_WIDTH_SLICE;
    case AstNodeKind::kMatchArm:
      return AST_NODE_KIND_MATCH_ARM;
    case AstNodeKind::kMatch:
      return AST_NODE_KIND_MATCH;
    case AstNodeKind::kAttr:
      return AST_NODE_KIND_ATTR;
    case AstNodeKind::kInstantiation:
      return AST_NODE_KIND_INSTANTIATION;
    case AstNodeKind::kInvocation:
      return AST_NODE_KIND_INVOCATION;
    case AstNodeKind::kSpawn:
      return AST_NODE_KIND_SPAWN;
    case AstNodeKind::kFormatMacro:
      return AST_NODE_KIND_FORMAT_MACRO;
    case AstNodeKind::kZeroMacro:
      return AST_NODE_KIND_ZERO_MACRO;
    case AstNodeKind::kAllOnesMacro:
      return AST_NODE_KIND_ALL_ONES_MACRO;
    case AstNodeKind::kSlice:
      return AST_NODE_KIND_SLICE;
    case AstNodeKind::kEnumDef:
      return AST_NODE_KIND_ENUM_DEF;
    case AstNodeKind::kSumDef:
      return AST_NODE_KIND_SUM_DEF;
    case AstNodeKind::kSumVariant:
      return AST_NODE_KIND_SUM_VARIANT;
    case AstNodeKind::kStructDef:
      return AST_NODE_KIND_STRUCT_DEF;
    case AstNodeKind::kProcDef:
      return AST_NODE_KIND_PROC_DEF;
    case AstNodeKind::kQuickCheck:
      return AST_NODE_KIND_QUICK_CHECK;
    case AstNodeKind::kXlsTuple:
      return AST_NODE_KIND_XLS_TUPLE;
    case AstNodeKind::kFor:
      return AST_NODE_KIND_FOR;
    case AstNodeKind::kCast:
      return AST_NODE_KIND_CAST;
    case AstNodeKind::kConstantDef:
      return AST_NODE_KIND_CONSTANT_DEF;
    case AstNodeKind::kLet:
      return AST_NODE_KIND_LET;
    case AstNodeKind::kChannelDecl:
      return AST_NODE_KIND_CHANNEL_DECL;
    case AstNodeKind::kParametricBinding:
      return AST_NODE_KIND_PARAMETRIC_BINDING;
    case AstNodeKind::kTupleIndex:
      return AST_NODE_KIND_TUPLE_INDEX;
    case AstNodeKind::kStatementBlock:
      return AST_NODE_KIND_STATEMENT_BLOCK;
    case AstNodeKind::kTrait:
      return AST_NODE_KIND_TRAIT;
    case AstNodeKind::kStatement:
      return AST_NODE_KIND_STATEMENT;
    case AstNodeKind::kConstFor:
      return AST_NODE_KIND_CONST_FOR;
    case AstNodeKind::kProcMember:
      return AST_NODE_KIND_PROC_MEMBER;
    case AstNodeKind::kRestOfTuple:
      return AST_NODE_KIND_REST_OF_TUPLE;
    case AstNodeKind::kSumVariantPayloadPattern:
      return AST_NODE_KIND_SUM_VARIANT_PAYLOAD_PATTERN;
    case AstNodeKind::kImpl:
      return AST_NODE_KIND_IMPL;
    case AstNodeKind::kVerbatimNode:
      return AST_NODE_KIND_VERBATIM_NODE;
    case AstNodeKind::kUse:
      return AST_NODE_KIND_USE;
    case AstNodeKind::kUseTreeEntry:
      return AST_NODE_KIND_USE_TREE_ENTRY;
    case AstNodeKind::kLambda:
      return AST_NODE_KIND_LAMBDA;
  }
  // Fatal since enum class values should not be out of range.
  LOG(FATAL) << "Out of range AstNodeKind: " << static_cast<int64_t>(kind);
}

// Helper that turns a span of u8s into a std::string so it can be easily
// inserted into protobuf bytes fields.
std::string U8sToString(absl::Span<const uint8_t> bs) {
  return std::string(reinterpret_cast<const char*>(bs.data()), bs.size());
}

absl::StatusOr<InterpValueProto> ToProto(const InterpValue& v) {
  InterpValueProto proto;
  if (v.IsBits()) {
    BitsValueProto* bvp = proto.mutable_bits();
    bvp->set_is_signed(v.IsSBits());
    bvp->set_bit_count(static_cast<int32_t>(v.GetBitCount().value()));
    // Bits::ToBytes is in little-endian format. The proto stores data in
    // big-endian.
    std::vector<uint8_t> bytes = v.GetBitsOrDie().ToBytes();
    std::reverse(bytes.begin(), bytes.end());
    *bvp->mutable_data() = U8sToString(bytes);
  } else {
    return absl::UnimplementedError(
        "TypeInfoProto: convert InterpValue to proto: " + v.ToString());
  }
  return proto;
}

absl::StatusOr<TypeDimProto> ToProto(const TypeDim& ctd,
                                     const FileTable& file_table) {
  TypeDimProto proto;
  XLS_ASSIGN_OR_RETURN(*proto.mutable_interp_value(), ToProto(ctd.value()));
  return proto;
}

absl::StatusOr<BitsTypeProto> ToProto(const BitsType& bits_type,
                                      const FileTable& file_table) {
  BitsTypeProto proto;
  proto.set_is_signed(bits_type.is_signed());
  XLS_ASSIGN_OR_RETURN(*proto.mutable_dim(),
                       ToProto(bits_type.size(), file_table));
  return proto;
}

absl::StatusOr<BitsConstructorTypeProto> ToProto(
    const BitsConstructorType& bits_type, const FileTable& file_table) {
  BitsConstructorTypeProto proto;
  XLS_ASSIGN_OR_RETURN(*proto.mutable_is_signed(),
                       ToProto(bits_type.is_signed(), file_table));
  return proto;
}

// Forward decl since this is co-recursive with the ToProto() for Type
// subtypes.
absl::StatusOr<TypeProto> ToProto(const Type& type,
                                  const FileTable& file_table);

absl::StatusOr<FunctionTypeProto> ToProto(const FunctionType& fn_type,
                                          const FileTable& file_table) {
  FunctionTypeProto proto;
  for (const std::unique_ptr<Type>& param : fn_type.params()) {
    XLS_ASSIGN_OR_RETURN(*proto.add_params(), ToProto(*param, file_table));
  }
  XLS_ASSIGN_OR_RETURN(*proto.mutable_return_type(),
                       ToProto(fn_type.return_type(), file_table));
  return proto;
}

absl::StatusOr<TupleTypeProto> ToProto(const TupleType& tuple_type,
                                       const FileTable& file_table) {
  TupleTypeProto proto;
  for (const std::unique_ptr<Type>& member : tuple_type.members()) {
    XLS_ASSIGN_OR_RETURN(*proto.add_members(), ToProto(*member, file_table));
  }
  return proto;
}

absl::StatusOr<TokenTypeProto> ToProto(const TokenType& token_type,
                                       const FileTable& file_table) {
  return TokenTypeProto();
}

absl::StatusOr<ModuleTypeProto> ToProto(const ModuleType& module_type,
                                        const FileTable& file_table) {
  return ModuleTypeProto();
}

absl::StatusOr<ArrayTypeProto> ToProto(const ArrayType& array_type,
                                       const FileTable& file_table) {
  ArrayTypeProto proto;
  XLS_ASSIGN_OR_RETURN(*proto.mutable_size(),
                       ToProto(array_type.size(), file_table));
  XLS_ASSIGN_OR_RETURN(*proto.mutable_element_type(),
                       ToProto(array_type.element_type(), file_table));
  return proto;
}

template <typename T>
absl::StatusOr<T> ToProto(const StructDefBase& struct_def,
                          const FileTable& file_table) {
  T proto;
  *proto.mutable_span() = ToProto(struct_def.span(), file_table);
  proto.set_identifier(struct_def.identifier());
  proto.set_is_public(struct_def.is_public());
  for (int64_t i = 0; i < struct_def.size(); ++i) {
    proto.add_member_names(struct_def.GetMemberName(i));
  }
  return proto;
}

absl::StatusOr<StructTypeProto> ToProto(const StructType& struct_type,
                                        const FileTable& file_table) {
  StructTypeProto proto;
  for (const std::unique_ptr<Type>& member : struct_type.members()) {
    XLS_ASSIGN_OR_RETURN(*proto.add_members(), ToProto(*member, file_table));
  }
  XLS_ASSIGN_OR_RETURN(
      *proto.mutable_struct_def(),
      ToProto<StructDefProto>(struct_type.nominal_type(), file_table));
  return proto;
}

absl::StatusOr<ProcTypeProto> ToProto(const ProcType& proc_type,
                                      const FileTable& file_table) {
  ProcTypeProto proto;
  for (const std::unique_ptr<Type>& member : proc_type.members()) {
    XLS_ASSIGN_OR_RETURN(*proto.add_members(), ToProto(*member, file_table));
  }
  XLS_ASSIGN_OR_RETURN(
      *proto.mutable_proc_def(),
      ToProto<ProcDefProto>(proc_type.nominal_type(), file_table));
  return proto;
}

absl::StatusOr<EnumDefProto> ToProto(const EnumDef& enum_def,
                                     const FileTable& file_table) {
  EnumDefProto proto;
  *proto.mutable_span() = ToProto(enum_def.span(), file_table);
  proto.set_identifier(enum_def.identifier());
  proto.set_is_public(enum_def.is_public());
  for (int64_t i = 0; i < enum_def.values().size(); ++i) {
    proto.add_member_names(enum_def.GetMemberName(i));
  }
  return proto;
}

absl::StatusOr<EnumTypeProto> ToProto(const EnumType& enum_type,
                                      const FileTable& file_table) {
  VLOG(5) << "Converting EnumType to proto: " << enum_type.ToString();
  EnumTypeProto proto;
  XLS_ASSIGN_OR_RETURN(*proto.mutable_enum_def(),
                       ToProto(enum_type.nominal_type(), file_table));
  XLS_ASSIGN_OR_RETURN(*proto.mutable_size(),
                       ToProto(enum_type.size(), file_table));
  proto.set_is_signed(enum_type.is_signed());
  VLOG(5) << "- proto: " << proto.ShortDebugString();
  return proto;
}

absl::StatusOr<SumTypeVariantProto> ToProto(const SumTypeVariant& variant,
                                            const FileTable& file_table) {
  SumTypeVariantProto proto;
  for (int64_t i = 0; i < variant.size(); ++i) {
    XLS_ASSIGN_OR_RETURN(*proto.add_payload_members(),
                         ToProto(variant.GetMemberType(i), file_table));
  }
  return proto;
}

absl::StatusOr<SumTypeProto> ToProto(const SumType& sum_type,
                                     const FileTable& file_table) {
  VLOG(5) << "Converting SumType to proto: " << sum_type.ToString();
  SumTypeProto proto;
  *proto.mutable_sum_def_span() =
      ToProto(sum_type.nominal_type().span(), file_table);
  for (const SumTypeVariant& variant : sum_type.variants()) {
    XLS_ASSIGN_OR_RETURN(*proto.add_variants(), ToProto(variant, file_table));
  }
  VLOG(5) << "- proto: " << proto.ShortDebugString();
  return proto;
}

absl::StatusOr<MetaTypeProto> ToProto(const MetaType& meta_type,
                                      const FileTable& file_table) {
  VLOG(5) << "Converting MetaType to proto: " << meta_type.ToString();
  MetaTypeProto proto;
  XLS_ASSIGN_OR_RETURN(*proto.mutable_wrapped(),
                       ToProto(*meta_type.wrapped(), file_table));
  VLOG(5) << "- proto: " << proto.ShortDebugString();
  return proto;
}

ChannelDirectionProto extracted() {
  return ChannelDirectionProto::CHANNEL_DIRECTION_OUT;
}
ChannelDirectionProto ToProto(ChannelDirection d) {
  switch (d) {
    case ChannelDirection::kIn:
      return ChannelDirectionProto::CHANNEL_DIRECTION_IN;
    case ChannelDirection::kOut:
      return extracted();
  }
  LOG(FATAL) << "Invalid ChannelDirection: " << static_cast<int64_t>(d);
}

absl::StatusOr<ChannelTypeProto> ToProto(const ChannelType& channel_type,
                                         const FileTable& file_table) {
  VLOG(5) << "Converting ChannelType to proto: " << channel_type.ToString();
  ChannelTypeProto proto;
  XLS_ASSIGN_OR_RETURN(*proto.mutable_payload(),
                       ToProto(channel_type.payload_type(), file_table));
  proto.set_direction(ToProto(channel_type.direction()));
  VLOG(5) << "- proto: " << proto.ShortDebugString();
  return proto;
}

class ToProtoVisitor : public TypeVisitor {
 public:
  explicit ToProtoVisitor(const FileTable& file_table)
      : file_table_(file_table) {}

  absl::Status HandleBits(const BitsType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_bits_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleBitsConstructor(const BitsConstructorType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_bits_constructor_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleFunction(const FunctionType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_fn_type(), ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleTuple(const TupleType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_tuple_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleArray(const ArrayType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_array_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleStruct(const StructType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_struct_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleSum(const SumType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_sum_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleProc(const ProcType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_proc_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleEnum(const EnumType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_enum_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleMeta(const MetaType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_meta_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleToken(const TokenType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_token_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleChannel(const ChannelType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_channel_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }
  absl::Status HandleModule(const ModuleType& type) override {
    XLS_ASSIGN_OR_RETURN(*proto_.mutable_module_type(),
                         ToProto(type, file_table_));
    return absl::OkStatus();
  }

  TypeProto PopResult() { return std::move(proto_); }

 private:
  TypeProto proto_;
  const FileTable& file_table_;
};

absl::StatusOr<TypeProto> ToProto(const Type& type,
                                  const FileTable& file_table) {
  ToProtoVisitor visitor(file_table);
  XLS_RETURN_IF_ERROR(type.Accept(visitor));
  return visitor.PopResult();
}

absl::StatusOr<AstNodeTypeInfoProto> ToProto(const AstNode& node,
                                             const Type& type) {
  const FileTable& file_table = *node.owner()->file_table();
  AstNodeTypeInfoProto proto;
  proto.set_kind(ToProto(node.kind()));
  if (std::optional<Span> maybe_span = node.GetSpan()) {
    *proto.mutable_span() = ToProto(maybe_span.value(), file_table);
  }
  XLS_ASSIGN_OR_RETURN(*proto.mutable_type(), ToProto(type, file_table));
  return proto;
}

std::string ToHumanString(AstNodeKindProto kind) {
  return AstNodeKindProto_Name(kind).substr(
      std::string_view("AST_NODE_KIND_").size());
}

absl::Span<const uint8_t> ToU8Span(const std::string& s) {
  return absl::Span<const uint8_t>(reinterpret_cast<const uint8_t*>(s.data()),
                                   s.size());
}

absl::StatusOr<InterpValue> FromProto(const InterpValueProto& ivp) {
  switch (ivp.value_oneof_case()) {
    case InterpValueProto::ValueOneofCase::kBits: {
      std::vector<uint8_t> bytes;
      for (uint8_t i8 : ToU8Span(ivp.bits().data())) {
        bytes.push_back(i8);
      }
      // Bits::FromBytes expects data in little-endian format.
      std::reverse(bytes.begin(), bytes.end());
      return InterpValue::MakeBits(
          ivp.bits().is_signed(),
          Bits::FromBytes(bytes, ivp.bits().bit_count()));
    }
    default:
      break;
  }

  return absl::UnimplementedError(
      "TypeInfoFromProto: not yet implemented for "
      "InterpValueProto->InterpValue conversion: " +
      ivp.ShortDebugString());
}

absl::StatusOr<TypeDim> FromProto(const TypeDimProto& ctdp,
                                  FileTable& file_table) {
  switch (ctdp.dim_oneof_case()) {
    case TypeDimProto::DimOneofCase::kInterpValue: {
      XLS_ASSIGN_OR_RETURN(InterpValue iv, FromProto(ctdp.interp_value()));
      return TypeDim(std::move(iv));
    }
    case TypeDimProto::DimOneofCase::kParametric: {
      return absl::UnimplementedError(
          "TypeInfoFromProto no longer supports types containing unresolved "
          "parametrics.");
    }
    default:
      return absl::UnimplementedError(
          "TypeInfoFromProto: not yet implemented for "
          "TypeDimProto->TypeDim "
          "conversion: " +
          ctdp.ShortDebugString());
  }
}

absl::Status ValidateSumVariantProto(const SumVariant& variant,
                                     const SumTypeVariantProto& proto) {
  int64_t expected_payload_member_count = variant.payload_member_count();
  if (proto.payload_members_size() != expected_payload_member_count) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Sum variant payload member count mismatch for `%s`; proto count=%d "
        "AST count=%d",
        variant.identifier(), proto.payload_members_size(),
        expected_payload_member_count));
  }
  return absl::OkStatus();
}

absl::StatusOr<ChannelDirection> FromProto(ChannelDirectionProto d) {
  switch (d) {
    case CHANNEL_DIRECTION_IN:
      return ChannelDirection::kIn;
    case CHANNEL_DIRECTION_OUT:
      return ChannelDirection::kOut;
    case CHANNEL_DIRECTION_INVALID:
    case ChannelDirectionProto_INT_MIN_SENTINEL_DO_NOT_USE_:
    case ChannelDirectionProto_INT_MAX_SENTINEL_DO_NOT_USE_:
      break;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown ChannelDirectionProto: ", d));
}

// Decodes a scalar `TypeProto` into a `Type` for formatting and comparison.
// Rejects unsupported encodings. If enum members are supplied, their count and
// bit patterns must match the source, and their width and signedness must match
// the serialized enum. For example, an array of size 8 with an unsigned bits
// constructor as its element type represents a scalar equivalent to `u8`.
absl::StatusOr<std::unique_ptr<Type>> ScalarTypeFromProto(
    const TypeProto& ctp, const ImportData& import_data,
    FileTable& file_table) {
  switch (ctp.type_oneof_case()) {
    case TypeProto::TypeOneofCase::kBitsType: {
      XLS_ASSIGN_OR_RETURN(TypeDim dim,
                           FromProto(ctp.bits_type().dim(), file_table));
      return std::make_unique<BitsType>(ctp.bits_type().is_signed(),
                                        std::move(dim));
    }
    case TypeProto::TypeOneofCase::kArrayType: {
      XLS_RET_CHECK(
          ctp.array_type().element_type().has_bits_constructor_type());
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> element_type,
                           ScalarTypeFromProto(ctp.array_type().element_type(),
                                               import_data, file_table));
      XLS_ASSIGN_OR_RETURN(TypeDim size,
                           FromProto(ctp.array_type().size(), file_table));
      return std::make_unique<ArrayType>(std::move(element_type),
                                         std::move(size));
    }
    case TypeProto::TypeOneofCase::kEnumType: {
      const EnumTypeProto& etp = ctp.enum_type();
      const EnumDefProto& enum_def_proto = etp.enum_def();
      XLS_ASSIGN_OR_RETURN(TypeDim size,
                           FromProto(ctp.enum_type().size(), file_table));
      XLS_ASSIGN_OR_RETURN(const EnumDef* enum_def,
                           import_data.FindEnumDef(
                               FromProto(enum_def_proto.span(), file_table)));
      std::vector<InterpValue> members;
      if (etp.members_size() != 0) {
        if (etp.members_size() != enum_def->values().size()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Enum member count mismatch for `%s`; proto count=%d AST "
              "count=%d",
              enum_def->identifier(), etp.members_size(),
              enum_def->values().size()));
        }
        XLS_ASSIGN_OR_RETURN(int64_t expected_bit_count, size.GetAsInt64());
        XLS_ASSIGN_OR_RETURN(const TypeInfo* enum_type_info,
                             import_data.GetRootTypeInfoForNode(enum_def));
        members.reserve(etp.members_size());
        for (int64_t i = 0; i < etp.members_size(); ++i) {
          XLS_ASSIGN_OR_RETURN(InterpValue member, FromProto(etp.members(i)));
          XLS_ASSIGN_OR_RETURN(int64_t actual_bit_count, member.GetBitCount());
          if (actual_bit_count != expected_bit_count ||
              member.IsSigned() != etp.is_signed()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Enum member type mismatch for `%s` at index %d; expected "
                "%s %d-bit value",
                enum_def->identifier(), i,
                etp.is_signed() ? "signed" : "unsigned", expected_bit_count));
          }
          XLS_ASSIGN_OR_RETURN(
              InterpValue declared_member,
              enum_type_info->GetConstExpr(enum_def->values()[i].value));
          if (member.GetBitsOrDie() != declared_member.GetBitsOrDie()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Enum member value mismatch for `%s` at index %d",
                enum_def->identifier(), i));
          }
          members.push_back(InterpValue::MakeEnum(member.GetBitsOrDie(),
                                                  etp.is_signed(), enum_def));
        }
      }

      return std::make_unique<EnumType>(*enum_def, std::move(size),
                                        /*is_signed=*/etp.is_signed(), members);
    }
    case TypeProto::TypeOneofCase::kBitsConstructorType: {
      XLS_ASSIGN_OR_RETURN(
          TypeDim dim,
          FromProto(ctp.bits_constructor_type().is_signed(), file_table));
      return std::make_unique<BitsConstructorType>(std::move(dim));
    }
    default:
      return absl::InvalidArgumentError("Expected a scalar TypeProto: " +
                                        ctp.ShortDebugString());
  }
}

// Typechecking currently permits only bits-like values, numeric enums, and
// empty semantic sums as sum payload members. Use Type equality for scalar
// members so alternate bits-like representations retain their existing
// equivalence.
absl::StatusOr<bool> SumPayloadTypeMatchesProto(const TypeProto& proto,
                                                const Type& expected_type,
                                                const ImportData& import_data,
                                                FileTable& file_table) {
  if (proto.has_sum_type()) {
    XLS_ASSIGN_OR_RETURN(const SumDef* sum_def,
                         import_data.FindSumDef(FromProto(
                             proto.sum_type().sum_def_span(), file_table)));
    const auto* expected_sum = dynamic_cast<const SumType*>(&expected_type);
    return expected_sum != nullptr &&
           &expected_sum->nominal_type() == sum_def &&
           expected_sum->variants().empty() &&
           proto.sum_type().variants().empty();
  }
  if (proto.has_bits_type() || proto.has_bits_constructor_type() ||
      proto.has_enum_type() ||
      (proto.has_array_type() &&
       proto.array_type().element_type().has_bits_constructor_type())) {
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type,
                         ScalarTypeFromProto(proto, import_data, file_table));
    return *type == expected_type;
  }
  return false;
}

// Formats the dump directly: it does not contain all the facts needed to create
// compiler types (for example, a sum's evaluated zero selection).
absl::StatusOr<std::string> ToHumanString(const TypeProto& ctp,
                                          const ImportData& import_data,
                                          FileTable& file_table) {
  switch (ctp.type_oneof_case()) {
    case TypeProto::TypeOneofCase::kBitsType:
    case TypeProto::TypeOneofCase::kBitsConstructorType:
    case TypeProto::TypeOneofCase::kEnumType: {
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<Type> type,
                           ScalarTypeFromProto(ctp, import_data, file_table));
      return type->ToString();
    }
    case TypeProto::TypeOneofCase::kTupleType: {
      std::vector<std::string> members;
      for (const TypeProto& member : ctp.tuple_type().members()) {
        XLS_ASSIGN_OR_RETURN(std::string text,
                             ToHumanString(member, import_data, file_table));
        members.push_back(std::move(text));
      }
      return absl::StrCat("(", absl::StrJoin(members, ", "), ")");
    }
    case TypeProto::TypeOneofCase::kArrayType: {
      const ArrayTypeProto& array = ctp.array_type();
      if (array.element_type().has_meta_type()) {
        return absl::InvalidArgumentError(
            "Array element cannot be a meta-type.");
      }
      XLS_ASSIGN_OR_RETURN(
          std::string element,
          ToHumanString(array.element_type(), import_data, file_table));
      XLS_ASSIGN_OR_RETURN(TypeDim size, FromProto(array.size(), file_table));
      return absl::StrCat(element, "[", size.ToString(), "]");
    }
    case TypeProto::TypeOneofCase::kSumType: {
      const SumTypeProto& stp = ctp.sum_type();
      if (!stp.has_sum_def_span()) {
        return absl::InvalidArgumentError(
            "Sum type is missing its source definition span.");
      }
      XLS_ASSIGN_OR_RETURN(
          const SumDef* sum_def,
          import_data.FindSumDef(FromProto(stp.sum_def_span(), file_table)));
      XLS_ASSIGN_OR_RETURN(const TypeInfo* root_type_info,
                           import_data.GetRootTypeInfoForNode(sum_def));
      const SumType* expected_sum_type = nullptr;
      if (std::optional<Type*> nominal_type = root_type_info->GetItem(sum_def);
          nominal_type.has_value()) {
        const Type* type = *nominal_type;
        if (type->IsMeta()) {
          type = type->AsMeta().wrapped().get();
        }
        expected_sum_type = dynamic_cast<const SumType*>(type);
      }
      if (stp.variants_size() != sum_def->variants().size()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Sum variant count mismatch for `%s`; proto count=%d AST count=%d",
            sum_def->identifier(), stp.variants_size(),
            sum_def->variants().size()));
      }
      std::vector<std::string> variants;
      variants.reserve(stp.variants_size());
      for (int64_t i = 0; i < sum_def->variants().size(); ++i) {
        const SumVariant* variant = sum_def->variants()[i];
        const SumTypeVariantProto& variant_proto = stp.variants(i);
        XLS_RETURN_IF_ERROR(ValidateSumVariantProto(*variant, variant_proto));
        std::vector<std::string> payload_members;
        payload_members.reserve(variant_proto.payload_members_size());
        int64_t payload_index = 0;
        for (const TypeProto& member_proto : variant_proto.payload_members()) {
          XLS_ASSIGN_OR_RETURN(
              std::string payload_member,
              ToHumanString(member_proto, import_data, file_table));
          if (member_proto.has_meta_type()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Sum variant `%s` has an invalid meta-type payload member.",
                variant->identifier()));
          }
          if (expected_sum_type != nullptr) {
            const Type& expected_member =
                expected_sum_type->variants().at(i).GetMemberType(
                    payload_index);
            XLS_ASSIGN_OR_RETURN(
                bool matches,
                SumPayloadTypeMatchesProto(member_proto, expected_member,
                                           import_data, file_table));
            if (!matches) {
              return absl::InvalidArgumentError(absl::StrFormat(
                  "Sum variant `%s` payload type mismatch at index %d; proto "
                  "type=%s AST type=%s",
                  variant->identifier(), payload_index, payload_member,
                  expected_member.ToString()));
            }
          }
          if (variant->is_struct()) {
            payload_member =
                absl::StrCat(variant->struct_members()[payload_index]->name(),
                             ": ", payload_member);
          }
          payload_members.push_back(std::move(payload_member));
          ++payload_index;
        }
        if (variant->is_unit()) {
          variants.push_back(variant->identifier());
        } else if (variant->is_tuple()) {
          variants.push_back(absl::StrCat(variant->identifier(), "(",
                                          absl::StrJoin(payload_members, ", "),
                                          ")"));
        } else if (payload_members.empty()) {
          variants.push_back(absl::StrCat(variant->identifier(), " {}"));
        } else {
          variants.push_back(absl::StrCat(variant->identifier(), " { ",
                                          absl::StrJoin(payload_members, ", "),
                                          " }"));
        }
      }
      return absl::StrCat(sum_def->identifier(), " { ",
                          absl::StrJoin(variants, " | "), " }");
    }
    case TypeProto::TypeOneofCase::kFnType: {
      const FunctionTypeProto& ftp = ctp.fn_type();
      std::vector<std::string> params;
      for (const TypeProto& param : ftp.params()) {
        XLS_ASSIGN_OR_RETURN(std::string text,
                             ToHumanString(param, import_data, file_table));
        params.push_back(std::move(text));
      }
      XLS_ASSIGN_OR_RETURN(
          std::string return_type,
          ToHumanString(ftp.return_type(), import_data, file_table));
      return absl::StrCat("(", absl::StrJoin(params, ", "), ") -> ",
                          return_type);
    }
    case TypeProto::TypeOneofCase::kTokenType: {
      return "token";
    }
    case TypeProto::TypeOneofCase::kStructType:
    case TypeProto::TypeOneofCase::kProcType: {
      const StructDefBase* definition;
      if (ctp.has_struct_type()) {
        XLS_ASSIGN_OR_RETURN(
            definition,
            import_data.FindStructDef(
                FromProto(ctp.struct_type().struct_def().span(), file_table)));
      } else {
        XLS_ASSIGN_OR_RETURN(
            definition, import_data.FindProcDef(FromProto(
                            ctp.proc_type().proc_def().span(), file_table)));
      }
      const auto& member_protos = ctp.has_struct_type()
                                      ? ctp.struct_type().members()
                                      : ctp.proc_type().members();
      if (member_protos.size() != definition->members().size()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Member count mismatch for `%s`; proto count=%d AST count=%d",
            definition->identifier(), member_protos.size(),
            definition->members().size()));
      }
      std::vector<std::string> members;
      for (int64_t i = 0; i < member_protos.size(); ++i) {
        const TypeProto& member = member_protos[i];
        if (member.has_meta_type()) {
          return absl::InvalidArgumentError(
              absl::StrFormat("Member `%s` cannot be a meta-type.",
                              definition->GetMemberName(i)));
        }
        XLS_ASSIGN_OR_RETURN(std::string text,
                             ToHumanString(member, import_data, file_table));
        members.push_back(
            absl::StrCat(definition->GetMemberName(i), ": ", text));
      }
      return members.empty() ? absl::StrCat(definition->identifier(), " {}")
                             : absl::StrCat(definition->identifier(), " { ",
                                            absl::StrJoin(members, ", "), " }");
    }
    case TypeProto::TypeOneofCase::kMetaType: {
      XLS_ASSIGN_OR_RETURN(
          std::string wrapped,
          ToHumanString(ctp.meta_type().wrapped(), import_data, file_table));
      return absl::StrCat("typeof(", wrapped, ")");
    }
    case TypeProto::TypeOneofCase::kChannelType: {
      const ChannelTypeProto& channel = ctp.channel_type();
      if (channel.payload().has_meta_type()) {
        return absl::InvalidArgumentError(
            "Channel payload cannot be a meta-type.");
      }
      XLS_ASSIGN_OR_RETURN(std::string payload,
                           ToHumanString(channel.payload(), import_data,
                                         file_table));
      XLS_ASSIGN_OR_RETURN(ChannelDirection direction,
                           FromProto(channel.direction()));
      return absl::StrFormat("chan(%s, dir=%s)", payload,
                             direction == ChannelDirection::kIn ? "in" : "out");
    }
    case TypeProto::TypeOneofCase::kModuleType:
      break;
    case TypeProto::TypeOneofCase::TYPE_ONEOF_NOT_SET:
      return absl::InvalidArgumentError("TypeProto has no type set: " +
                                        ctp.ShortDebugString());
  }
  return absl::UnimplementedError(
      "TypeInfoFromProto: not yet implemented for "
      "TypeProto->Type "
      "conversion: " +
      ctp.ShortDebugString());
}

absl::StatusOr<AstNodeKind> FromProto(AstNodeKindProto p) {
  if (static_cast<int>(p) == kLegacyNameDefTreeAstNodeKindProtoValue) {
    return absl::InvalidArgumentError(
        "Legacy NameDefTree type-info entries are unsupported; re-typecheck "
        "the module");
  }

  switch (p) {
    case AST_NODE_KIND_ATTRIBUTE:
      return AstNodeKind::kAttribute;
    case AST_NODE_KIND_JOIN:
      return AstNodeKind::kJoin;
    case AST_NODE_KIND_TYPE_ANNOTATION:
      return AstNodeKind::kTypeAnnotation;
    case AST_NODE_KIND_MODULE:
      return AstNodeKind::kModule;
    case AST_NODE_KIND_NAME_DEF:
      return AstNodeKind::kNameDef;
    case AST_NODE_KIND_NAME_REF:
      return AstNodeKind::kNameRef;
    case AST_NODE_KIND_BUILTIN_NAME_DEF:
      return AstNodeKind::kBuiltinNameDef;
    case AST_NODE_KIND_CONDITIONAL:
      return AstNodeKind::kConditional;
    case AST_NODE_KIND_TYPE_ALIAS:
      return AstNodeKind::kTypeAlias;
    case AST_NODE_KIND_TYPE_REF:
      return AstNodeKind::kTypeRef;
    case AST_NODE_KIND_NUMBER:
      return AstNodeKind::kNumber;
    case AST_NODE_KIND_IMPORT:
      return AstNodeKind::kImport;
    case AST_NODE_KIND_UNOP:
      return AstNodeKind::kUnop;
    case AST_NODE_KIND_BINOP:
      return AstNodeKind::kBinop;
    case AST_NODE_KIND_COLON_REF:
      return AstNodeKind::kColonRef;
    case AST_NODE_KIND_PARAM:
      return AstNodeKind::kParam;
    case AST_NODE_KIND_FUNCTION:
      return AstNodeKind::kFunction;
    case AST_NODE_KIND_FUNCTION_REF:
      return AstNodeKind::kFunctionRef;
    case AST_NODE_KIND_PROC:
      return AstNodeKind::kProc;
    case AST_NODE_KIND_PROC_ALIAS:
      return AstNodeKind::kProcAlias;
    case AST_NODE_KIND_ARRAY:
      return AstNodeKind::kArray;
    case AST_NODE_KIND_STRING:
      return AstNodeKind::kString;
    case AST_NODE_KIND_STRUCT_INSTANCE:
      return AstNodeKind::kStructInstance;
    case AST_NODE_KIND_STRUCT_MEMBER:
      return AstNodeKind::kStructMember;
    case AST_NODE_KIND_STRUCT_PATTERN:
      return AstNodeKind::kStructPattern;
    case AST_NODE_KIND_TUPLE_PATTERN:
      return AstNodeKind::kTuplePattern;
    case AST_NODE_KIND_SPLAT_STRUCT_INSTANCE:
      return AstNodeKind::kSplatStructInstance;
    case AST_NODE_KIND_INDEX:
      return AstNodeKind::kIndex;
    case AST_NODE_KIND_RANGE:
      return AstNodeKind::kRange;
    case AST_NODE_KIND_RECV:
      return AstNodeKind::kRecv;
    case AST_NODE_KIND_RECV_NON_BLOCKING:
      return AstNodeKind::kRecvNonBlocking;
    case AST_NODE_KIND_RECV_IF:
      return AstNodeKind::kRecvIf;
    case AST_NODE_KIND_RECV_IF_NON_BLOCKING:
      return AstNodeKind::kRecvIfNonBlocking;
    case AST_NODE_KIND_SEND:
      return AstNodeKind::kSend;
    case AST_NODE_KIND_SEND_IF:
      return AstNodeKind::kSendIf;
    case AST_NODE_KIND_TEST_FUNCTION:
      return AstNodeKind::kTestFunction;
    case AST_NODE_KIND_FUZZ_TEST_FUNCTION:
      return AstNodeKind::kFuzzTestFunction;
    case AST_NODE_KIND_TEST_PROC:
      return AstNodeKind::kTestProc;
    case AST_NODE_KIND_WILDCARD_PATTERN:
      return AstNodeKind::kWildcardPattern;
    case AST_NODE_KIND_WIDTH_SLICE:
      return AstNodeKind::kWidthSlice;
    case AST_NODE_KIND_MATCH_ARM:
      return AstNodeKind::kMatchArm;
    case AST_NODE_KIND_MATCH:
      return AstNodeKind::kMatch;
    case AST_NODE_KIND_ATTR:
      return AstNodeKind::kAttr;
    case AST_NODE_KIND_INSTANTIATION:
      return AstNodeKind::kInstantiation;
    case AST_NODE_KIND_INVOCATION:
      return AstNodeKind::kInvocation;
    case AST_NODE_KIND_SPAWN:
      return AstNodeKind::kSpawn;
    case AST_NODE_KIND_FORMAT_MACRO:
      return AstNodeKind::kFormatMacro;
    case AST_NODE_KIND_SLICE:
      return AstNodeKind::kSlice;
    case AST_NODE_KIND_ENUM_DEF:
      return AstNodeKind::kEnumDef;
    case AST_NODE_KIND_SUM_DEF:
      return AstNodeKind::kSumDef;
    case AST_NODE_KIND_SUM_VARIANT:
      return AstNodeKind::kSumVariant;
    case AST_NODE_KIND_STRUCT_DEF:
      return AstNodeKind::kStructDef;
    case AST_NODE_KIND_PROC_DEF:
      return AstNodeKind::kProcDef;
    case AST_NODE_KIND_QUICK_CHECK:
      return AstNodeKind::kQuickCheck;
    case AST_NODE_KIND_XLS_TUPLE:
      return AstNodeKind::kXlsTuple;
    case AST_NODE_KIND_FOR:
      return AstNodeKind::kFor;
    case AST_NODE_KIND_CAST:
      return AstNodeKind::kCast;
    case AST_NODE_KIND_CONSTANT_DEF:
      return AstNodeKind::kConstantDef;
    case AST_NODE_KIND_LET:
      return AstNodeKind::kLet;
    case AST_NODE_KIND_CHANNEL_DECL:
      return AstNodeKind::kChannelDecl;
    case AST_NODE_KIND_PARAMETRIC_BINDING:
      return AstNodeKind::kParametricBinding;
    case AST_NODE_KIND_TUPLE_INDEX:
      return AstNodeKind::kTupleIndex;
    case AST_NODE_KIND_STATEMENT_BLOCK:
      return AstNodeKind::kStatementBlock;
    case AST_NODE_KIND_TRAIT:
      return AstNodeKind::kTrait;
    case AST_NODE_KIND_CONST_FOR:
      return AstNodeKind::kConstFor;
    case AST_NODE_KIND_STATEMENT:
      return AstNodeKind::kStatement;
    case AST_NODE_KIND_ZERO_MACRO:
      return AstNodeKind::kZeroMacro;
    case AST_NODE_KIND_ALL_ONES_MACRO:
      return AstNodeKind::kAllOnesMacro;
    case AST_NODE_KIND_CONST_ASSERT:
      return AstNodeKind::kConstAssert;
    case AST_NODE_KIND_PROC_MEMBER:
      return AstNodeKind::kProcMember;
    case AST_NODE_KIND_REST_OF_TUPLE:
      return AstNodeKind::kRestOfTuple;
    case AST_NODE_KIND_SUM_VARIANT_PAYLOAD_PATTERN:
      return AstNodeKind::kSumVariantPayloadPattern;
    case AST_NODE_KIND_IMPL:
      return AstNodeKind::kImpl;
    case AST_NODE_KIND_VERBATIM_NODE:
      return AstNodeKind::kVerbatimNode;
    case AST_NODE_KIND_USE:
      return AstNodeKind::kUse;
    case AST_NODE_KIND_USE_TREE_ENTRY:
      return AstNodeKind::kUseTreeEntry;
    case AST_NODE_KIND_LAMBDA:
      return AstNodeKind::kLambda;
    // Note: since this is a proto enum there are sentinel values defined in
    // addition to the "real" above. Return an invalid argument error.
    case AST_NODE_KIND_INVALID:
    case AST_NODE_KIND_CONST_REF:  // Removed.
    case AST_NODE_KIND_SUM_INSTANCE:  // Handled using the original source
                                      // shape.
    case AstNodeKindProto_INT_MIN_SENTINEL_DO_NOT_USE_:
    case AstNodeKindProto_INT_MAX_SENTINEL_DO_NOT_USE_:
      return absl::InvalidArgumentError(
          absl::StrCat("Unknown AstNodeKindProto: ", p));
  }
  ABSL_UNREACHABLE();
}

}  // namespace

absl::StatusOr<std::string> ToHumanString(const AstNodeTypeInfoProto& antip,
                                          const ImportData& import_data,
                                          FileTable& file_table) {
  XLS_ASSIGN_OR_RETURN(std::string type_str,
                       ToHumanString(antip.type(), import_data, file_table));
  const AstNode* n = nullptr;
  if (antip.kind() == AST_NODE_KIND_SUM_INSTANCE) {
    // Older metadata recorded a normalized constructor kind. The same source
    // span now belongs to the original unit, positional or named expression.
    const Span span = FromProto(antip.span(), file_table);
    for (AstNodeKind kind : {AstNodeKind::kColonRef, AstNodeKind::kInvocation,
                             AstNodeKind::kStructInstance}) {
      absl::StatusOr<const AstNode*> candidate =
          import_data.FindNode(kind, span);
      if (candidate.ok()) {
        n = *candidate;
        break;
      } else if (!absl::IsNotFound(candidate.status())) {
        return candidate.status();
      }
    }
    if (n == nullptr) {
      return absl::NotFoundError(
          absl::StrCat("Could not find the original sum constructor @ ",
                       span.ToString(file_table)));
    }
  } else {
    XLS_ASSIGN_OR_RETURN(AstNodeKind kind, FromProto(antip.kind()));

    // TODO: https://github.com/google/xls/issues/3930 - This use of FindNode is
    // brittle because there can be nodes fabricated in type inference mapped to
    // the same span as the node from which the proto node was generated. We
    // should either do it another way or fix TIv2 to strictly use
    // `Span::None()` to avoid such collisions.
    XLS_ASSIGN_OR_RETURN(
        n, import_data.FindNode(kind, FromProto(antip.span(), file_table)));
  }
  std::string node_str = n == nullptr ? std::string("") : n->ToString();
  return absl::StrFormat("%s: %s :: `%s` :: %s", ToHumanString(antip.span()),
                         ToHumanString(antip.kind()), node_str, type_str);
}

absl::StatusOr<TypeInfoProto> TypeInfoToProto(const TypeInfo& type_info,
                                              const Module* module) {
  XLS_RET_CHECK_NE(module, nullptr);
  TypeInfoProto tip;
  // We have to sort the items in a stable way before adding them to the
  // repeated field in the proto.
  struct Item {
    Span span;
    AstNodeKind kind;
    const AstNode* node;
    const Type* type;
  };
  std::vector<Item> items;
  for (const auto& [node, type] : type_info.dict()) {
    if (node->owner() == module && !module->IsSyntheticNode(node)) {
      items.push_back(
          Item{node->GetSpan().value(), node->kind(), node, type.get()});
    }
  }
  std::sort(items.begin(), items.end(), [](const Item& lhs, const Item& rhs) {
    return std::make_tuple(lhs.span.start(), lhs.span.limit(),
                           static_cast<int>(lhs.kind), lhs.node->ToString()) <
           std::make_tuple(rhs.span.start(), rhs.span.limit(),
                           static_cast<int>(rhs.kind), rhs.node->ToString());
  });

  for (const Item& item : items) {
    XLS_ASSIGN_OR_RETURN(*tip.add_nodes(), ToProto(*item.node, *item.type));
  }
  return tip;
}

absl::StatusOr<std::string> ToHumanString(const TypeInfoProto& tip,
                                          const ImportData& import_data,
                                          FileTable& file_table) {
  std::vector<std::string> lines;
  for (int64_t i = 0; i < tip.nodes_size(); ++i) {
    const AstNodeTypeInfoProto& node = tip.nodes(static_cast<int32_t>(i));
    if (!node.has_span()) {
      continue;
    }
    Span span = FromProto(node.span(), file_table);
    // TIv2 can synthesize internal bookkeeping nodes with a `<no-file>` span.
    // Keep them in the serialized proto, but omit them from the humanized text
    // form because they cannot be resolved back to a source-backed AST node.
    if (span.GetFilename(file_table) == kNoFilePath) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(std::string node_str,
                         ToHumanString(node, import_data, file_table));
    lines.push_back(std::move(node_str));
  }
  return absl::StrJoin(lines, "\n");
}

}  // namespace xls::dslx
