// Copyright 2020 The XLS Authors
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

#include "xls/dslx/type_system/type.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/interp_value.h"
#include "xls/ir/bits_ops.h"

namespace xls::dslx {
namespace {

std::vector<std::unique_ptr<Type>> ClonePayloadMembers(
    absl::Span<const std::unique_ptr<Type>> members) {
  std::vector<std::unique_ptr<Type>> cloned_members;
  cloned_members.reserve(members.size());
  for (const auto& next : members) {
    cloned_members.push_back(next->CloneToUnique());
  }
  return cloned_members;
}

void ValidateSumTypeVariantPayload(
    const SumVariant& variant,
    absl::Span<const std::unique_ptr<Type>> payload_members) {
  CHECK_EQ(payload_members.size(), variant.payload_member_count());
  for (const std::unique_ptr<Type>& member_type : payload_members) {
    CHECK(!member_type->IsMeta()) << *member_type;
  }
}

bool SameDimension(const TypeDim& lhs, const TypeDim& rhs) {
  absl::StatusOr<int64_t> a = lhs.GetAsInt64();
  absl::StatusOr<int64_t> b = rhs.GetAsInt64();
  return a.ok() && b.ok() && *a == *b;
}

std::optional<BitsLikeProperties> SpecializationBitsLike(const Type& type) {
  if (auto properties = GetBitsLike(type); properties.has_value()) {
    return properties;
  }
  if (const auto* constructor =
          dynamic_cast<const BitsConstructorType*>(&type)) {
    return BitsLikeProperties{.is_signed = constructor->is_signed(),
                              .size = TypeDim::CreateU32(0)};
  }
  return std::nullopt;
}

// Escape source identifiers before framing them so every resulting character
// is legal in an IR identifier. Escaping underscores makes the escape itself
// unambiguous.
std::string EscapeIdentifier(std::string_view text) {
  constexpr char kHex[] = "0123456789ABCDEF";
  std::string result;
  for (unsigned char c : text) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9')) {
      result.push_back(c);
    } else {
      result.push_back('_');
      result.push_back(kHex[c >> 4]);
      result.push_back(kHex[c & 0xf]);
    }
  }
  return result;
}

void AppendFrame(std::string* result, std::string_view component) {
  absl::StrAppend(result, component.size(), "_", component);
}

// Type categories, binding categories, and sequence counts determine where a
// recursive component ends. Fixed markers avoid adding a growing decimal
// length at every level of a nested type.
void AppendRecursiveFrame(std::string* result, char marker,
                          std::string_view component) {
  result->push_back(marker);
  absl::StrAppend(result, component, "_");
}

enum class BindingKind { kType, kBits, kTuple, kArray, kUnsupported };

BindingKind GetBindingKind(const InterpValue& value) {
  if (value.IsTypeReference()) {
    return BindingKind::kType;
  } else if (value.IsBits() || value.IsEnum()) {
    return BindingKind::kBits;
  } else if (value.IsTuple()) {
    return BindingKind::kTuple;
  } else if (value.IsArray()) {
    return BindingKind::kArray;
  } else {
    return BindingKind::kUnsupported;
  }
}

bool SameBinding(const InterpValue& lhs, const InterpValue& rhs) {
  BindingKind kind = GetBindingKind(lhs);
  return kind != BindingKind::kUnsupported && kind == GetBindingKind(rhs) &&
         lhs.EqForSpecialization(rhs);
}

absl::StatusOr<std::string> BindingName(const InterpValue& value) {
  switch (GetBindingKind(value)) {
    case BindingKind::kType: {
      XLS_ASSIGN_OR_RETURN(std::string name,
                           value.GetTypeReferenceSpecializationName());
      return absl::StrCat("t", name);
    }
    case BindingKind::kBits: {
      const Bits& bits = value.GetBitsOrDie();
      std::string result = "v";
      AppendFrame(&result, absl::StrCat(bits.bit_count()));
      AppendFrame(&result, EscapeIdentifier(BitsToString(bits)));
      return result;
    }
    case BindingKind::kTuple:
    case BindingKind::kArray: {
      std::string result = value.IsTuple() ? "q" : "a";
      XLS_ASSIGN_OR_RETURN(int64_t length, value.GetLength());
      absl::StrAppend(&result, length, "_");
      for (int64_t i = 0; i < length; ++i) {
        XLS_ASSIGN_OR_RETURN(InterpValue element, value.Index(i));
        XLS_ASSIGN_OR_RETURN(std::string name, BindingName(element));
        AppendRecursiveFrame(&result, 'b', name);
      }
      return result;
    }
    case BindingKind::kUnsupported:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported nominal specialization binding: ",
                       TagToString(value.tag())));
  }
}

// A specialization has one ordered semantic structure. Equality compares the
// actual declarations and checked children, while naming renders those same
// components in deterministic, framed form.
struct LiteralPart {
  std::string text;
};
struct IdentifierPart {
  std::string_view text;
};
struct NominalPart {
  const AstNode* declaration;
  const Module* module;
  std::optional<std::string_view> identifier;
};
struct BindingPart {
  const InterpValue* value;
};
using SpecializationPart =
    std::variant<LiteralPart, IdentifierPart, NominalPart, TypeDim, const Type*,
                 BindingPart>;

struct SpecializationStructure {
  std::string prefix;
  std::vector<SpecializationPart> parts;

  void AddCount(int64_t count) {
    parts.emplace_back(LiteralPart{absl::StrCat(count, "_")});
  }
  void AddTypes(absl::Span<const std::unique_ptr<Type>> types) {
    AddCount(types.size());
    for (const auto& type : types) {
      parts.emplace_back(type.get());
    }
  }
  void AddBindings(
      const absl::flat_hash_map<std::string, InterpValue>& bindings) {
    std::vector<const std::string*> names;
    names.reserve(bindings.size());
    for (const auto& binding : bindings) {
      names.push_back(&binding.first);
    }
    std::sort(names.begin(), names.end(),
              [](const std::string* lhs, const std::string* rhs) {
                return *lhs < *rhs;
              });
    AddCount(names.size());
    for (const std::string* name : names) {
      parts.emplace_back(IdentifierPart{*name});
      parts.emplace_back(BindingPart{&bindings.at(*name)});
    }
  }
  void AddNominal(const AstNode& declaration, std::string_view identifier) {
    parts.emplace_back(
        NominalPart{&declaration, declaration.owner(), identifier});
  }
};

absl::StatusOr<SpecializationStructure> DescribeSpecialization(
    const Type& type) {
  SpecializationStructure result;
  if (auto bits = SpecializationBitsLike(type); bits.has_value()) {
    XLS_ASSIGN_OR_RETURN(bool is_signed, bits->is_signed.GetAsBool());
    result.prefix = is_signed ? "s" : "u";
    result.parts.emplace_back(bits->size);
  } else if (const auto* nominal = dynamic_cast<const EnumType*>(&type)) {
    result.prefix = "e";
    result.AddNominal(nominal->nominal_type(),
                      nominal->nominal_type().identifier());
    result.parts.emplace_back(LiteralPart{nominal->is_signed() ? "s" : "u"});
    result.parts.emplace_back(nominal->size());
  } else if (const auto* nominal = dynamic_cast<const StructTypeBase*>(&type)) {
    result.prefix = type.IsProc() ? "p" : "r";
    result.AddNominal(nominal->struct_def_base(),
                      nominal->struct_def_base().identifier());
    // Concrete members are determined by the declaration and complete checked
    // bindings. Encoding them again doubles work for every Box<T> level.
    result.AddBindings(nominal->nominal_type_bindings());
  } else if (const auto* sum = dynamic_cast<const SumType*>(&type)) {
    result.prefix = "z";
    result.AddNominal(sum->nominal_type(), sum->nominal_type().identifier());
    result.AddCount(sum->variant_count());
    for (const SumTypeVariant& variant : sum->variants()) {
      result.parts.emplace_back(LiteralPart{variant.is_unit()    ? "u"
                                            : variant.is_tuple() ? "t"
                                                                 : "r"});
      result.AddCount(variant.size());
      for (int64_t i = 0; i < variant.size(); ++i) {
        result.parts.emplace_back(&variant.GetMemberType(i));
      }
    }
  } else if (const auto* tuple = dynamic_cast<const TupleType*>(&type)) {
    result.prefix = "q";
    result.AddTypes(tuple->members());
  } else if (const auto* array = dynamic_cast<const ArrayType*>(&type)) {
    result.prefix = "a";
    result.parts.emplace_back(array->size());
    result.parts.emplace_back(&array->element_type());
  } else if (const auto* function = dynamic_cast<const FunctionType*>(&type)) {
    result.prefix = "f";
    result.AddTypes(function->params());
    result.parts.emplace_back(&function->return_type());
  } else if (const auto* channel = dynamic_cast<const ChannelType*>(&type)) {
    result.prefix = channel->direction() == ChannelDirection::kIn ? "ci" : "co";
    result.parts.emplace_back(&channel->payload_type());
  } else if (const auto* meta = dynamic_cast<const MetaType*>(&type)) {
    result.prefix = "m";
    result.parts.emplace_back(meta->wrapped().get());
  } else if (const auto* module = dynamic_cast<const ModuleType*>(&type)) {
    result.prefix = "d";
    result.parts.emplace_back(
        NominalPart{nullptr, &module->module(), std::nullopt});
  } else if (type.IsToken()) {
    result.prefix = "token";
  } else {
    return absl::InvalidArgumentError(absl::StrCat(
        "Unsupported specialization type: ", type.GetDebugTypeName()));
  }
  return result;
}

bool SamePart(const SpecializationPart& lhs, const SpecializationPart& rhs) {
  if (lhs.index() != rhs.index()) {
    return false;
  } else if (const auto* literal = std::get_if<LiteralPart>(&lhs)) {
    return literal->text == std::get<LiteralPart>(rhs).text;
  } else if (const auto* identifier = std::get_if<IdentifierPart>(&lhs)) {
    return identifier->text == std::get<IdentifierPart>(rhs).text;
  } else if (const auto* nominal = std::get_if<NominalPart>(&lhs)) {
    const NominalPart& other = std::get<NominalPart>(rhs);
    return nominal->declaration == other.declaration &&
           nominal->module == other.module;
  } else if (const auto* dim = std::get_if<TypeDim>(&lhs)) {
    return SameDimension(*dim, std::get<TypeDim>(rhs));
  } else if (const auto* child = std::get_if<const Type*>(&lhs)) {
    return (*child)->IsSameSpecialization(*std::get<const Type*>(rhs));
  } else {
    return SameBinding(*std::get<BindingPart>(lhs).value,
                       *std::get<BindingPart>(rhs).value);
  }
}

absl::Status AppendPart(std::string* result, const SpecializationPart& part) {
  if (const auto* literal = std::get_if<LiteralPart>(&part)) {
    absl::StrAppend(result, literal->text);
  } else if (const auto* identifier = std::get_if<IdentifierPart>(&part)) {
    AppendFrame(result, EscapeIdentifier(identifier->text));
  } else if (const auto* nominal = std::get_if<NominalPart>(&part)) {
    AppendFrame(result, EscapeIdentifier(nominal->module->name()));
    if (nominal->identifier.has_value()) {
      AppendFrame(result, EscapeIdentifier(*nominal->identifier));
    }
  } else if (const auto* dim = std::get_if<TypeDim>(&part)) {
    XLS_ASSIGN_OR_RETURN(int64_t value, dim->GetAsInt64());
    if (value < 0) {
      return absl::InvalidArgumentError("Negative specialization dimension");
    }
    AppendFrame(result, absl::StrCat(value));
  } else if (const auto* child = std::get_if<const Type*>(&part)) {
    XLS_ASSIGN_OR_RETURN(std::string name, (*child)->GetSpecializationName());
    AppendRecursiveFrame(result, 'x', name);
  } else {
    XLS_ASSIGN_OR_RETURN(std::string name,
                         BindingName(*std::get<BindingPart>(part).value));
    AppendRecursiveFrame(result, 'b', name);
  }
  return absl::OkStatus();
}

}  // namespace

Type::~Type() = default;

bool Type::IsSameSpecialization(const Type& other) const {
  absl::StatusOr<SpecializationStructure> lhs = DescribeSpecialization(*this);
  absl::StatusOr<SpecializationStructure> rhs = DescribeSpecialization(other);
  if (!lhs.ok() || !rhs.ok() || lhs->prefix != rhs->prefix ||
      lhs->parts.size() != rhs->parts.size()) {
    return false;
  }
  for (int64_t i = 0; i < lhs->parts.size(); ++i) {
    if (!SamePart(lhs->parts[i], rhs->parts[i])) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<std::string> Type::GetSpecializationName() const {
  XLS_ASSIGN_OR_RETURN(SpecializationStructure structure,
                       DescribeSpecialization(*this));
  std::string result = std::move(structure.prefix);
  for (const SpecializationPart& part : structure.parts) {
    XLS_RETURN_IF_ERROR(AppendPart(&result, part));
  }
  return result;
}

/* static */ bool Type::Equal(absl::Span<const std::unique_ptr<Type>> a,
                              absl::Span<const std::unique_ptr<Type>> b) {
  if (a.size() != b.size()) {
    return false;
  }
  for (int64_t i = 0; i < a.size(); ++i) {
    if (*a[i] != *b[i]) {
      return false;
    }
  }
  return true;
}

/* static */ std::vector<std::unique_ptr<Type>> Type::CloneSpan(
    absl::Span<const std::unique_ptr<Type>> ts) {
  std::vector<std::unique_ptr<Type>> result;
  result.reserve(ts.size());
  for (const auto& t : ts) {
    CHECK(t != nullptr);
    VLOG(10) << "CloneSpan; cloning: "
             << t->ToStringInternal(FullyQualify::kNo, nullptr);
    result.push_back(t->CloneToUnique());
  }
  return result;
}

std::unique_ptr<Type> Type::MakeUnit() {
  return std::make_unique<TupleType>(std::vector<std::unique_ptr<Type>>{});
}

absl::StatusOr<std::unique_ptr<Type>> Type::FromInterpValue(
    const InterpValue& value) {
  if (value.tag() == InterpValueTag::kUBits ||
      value.tag() == InterpValueTag::kSBits) {
    XLS_ASSIGN_OR_RETURN(int64_t bit_count, value.GetBitCount());
    return std::make_unique<BitsType>(/*is_signed*/ value.IsSigned(),
                                      /*size=*/bit_count);
  }

  if (value.tag() == InterpValueTag::kArray) {
    XLS_ASSIGN_OR_RETURN(const std::vector<InterpValue>* elements,
                         value.GetValues());
    if (elements->empty()) {
      return absl::InvalidArgumentError(
          "Cannot get the Type of a 0-element array.");
    }
    XLS_ASSIGN_OR_RETURN(auto element_type, FromInterpValue(elements->at(0)));
    XLS_ASSIGN_OR_RETURN(int64_t size, value.GetLength());
    XLS_RET_CHECK_EQ(static_cast<uint32_t>(size), size);
    auto dim = TypeDim::CreateU32(static_cast<uint32_t>(size));
    return std::make_unique<ArrayType>(std::move(element_type), dim);
  }

  if (value.tag() == InterpValueTag::kTuple) {
    XLS_ASSIGN_OR_RETURN(const std::vector<InterpValue>* elements,
                         value.GetValues());
    std::vector<std::unique_ptr<Type>> members;
    members.reserve(elements->size());
    for (const auto& element : *elements) {
      XLS_ASSIGN_OR_RETURN(auto member, FromInterpValue(element));
      members.push_back(std::move(member));
    }

    return std::make_unique<TupleType>(std::move(members));
  }

  return absl::InvalidArgumentError(
      "Only bits, array, and tuple types can be converted into concrete.");
}

// -- class TypeDim

/* static */ absl::StatusOr<int64_t> TypeDim::GetAs64Bits(
    const InterpValue& value) {
  return value.GetBitValueViaSign();
}

TypeDim::TypeDim(const TypeDim& other)
    : value_(std::move(other.Clone().value_)) {}

TypeDim::TypeDim(InterpValue value) : value_(std::move(value)) {}

TypeDim TypeDim::Clone() const { return TypeDim(value_); }

std::string TypeDim::ToString() const {
  // Note: we don't print out the type/width of the InterpValue that serves as
  // the dimension, because printing `uN[u32:42]` would appear odd vs just
  // `uN[42]`.
  //
  // TODO(https://github.com/google/xls/issues/450) the best solution may to be
  // to have a size type that all InterpValues present on real type dimensions
  // must be. Things are trickier nowadays because we want to permit arbitrary
  // InterpValues to be passed as parametrics, not just ones that become (used)
  // dimension data -- we need to allow for e.g. signed types which may not end
  // up in any particular dimension position.
  return BitsToString(value_.GetBitsOrDie());
}

ModuleType::~ModuleType() = default;

absl::Status ModuleType::Accept(TypeVisitor& v) const {
  return v.HandleModule(*this);
}

std::string ModuleType::ToStringInternal(FullyQualify fully_qualify,
                                         const FileTable*) const {
  return absl::StrFormat("typeof(module:%s)", module_.name());
}

std::string TypeDim::ToDebugString() const {
  return absl::StrFormat("InterpValue{%s}", value_.ToString());
}

bool TypeDim::operator==(const InterpValue& other) const {
  VLOG(10) << "TypeDim::operator==; this: " << ToDebugString()
           << " other: " << other.ToString();
  return value_ == other;
}

bool TypeDim::operator==(const TypeDim& other) const {
  return value_ == other.value_;
}

absl::StatusOr<TypeDim> TypeDim::Mul(const TypeDim& rhs) const {
  XLS_ASSIGN_OR_RETURN(InterpValue result, value_.Mul(rhs.value_));
  return TypeDim(std::move(result));
}

absl::StatusOr<TypeDim> TypeDim::Add(const TypeDim& rhs) const {
  XLS_ASSIGN_OR_RETURN(InterpValue result, value_.Add(rhs.value_));
  return TypeDim(std::move(result));
}

absl::StatusOr<TypeDim> TypeDim::CeilOfLog2() const {
  XLS_ASSIGN_OR_RETURN(InterpValue result, value_.CeilOfLog2());
  return TypeDim(std::move(result));
}

absl::StatusOr<int64_t> TypeDim::GetAsInt64() const {
  if (!value_.IsBits()) {
    return absl::InvalidArgumentError(
        "Cannot convert non-bits type to int64_t.");
  }

  if (value_.IsSigned()) {
    return value_.GetBitValueSigned();
  }
  return value_.GetBitValueUnsigned();
}

absl::StatusOr<bool> TypeDim::GetAsBool() const {
  if (!value_.IsBits()) {
    return absl::InvalidArgumentError("Cannot convert non-bits type to bool.");
  }

  XLS_RET_CHECK(!value_.IsSigned());
  return value_.GetBitValueUnsigned();
}

// -- Type

bool Type::CompatibleWith(const Type& other) const {
  if (*this == other) {
    return true;  // Equality implies compatibility.
  }

  // For types that encapsulate other types, they may not be strictly equal, but
  // the contained types may still be compatible.
  if (auto [t, u] = std::make_pair(dynamic_cast<const TupleType*>(this),
                                   dynamic_cast<const TupleType*>(&other));
      t != nullptr && u != nullptr) {
    return t->CompatibleWith(*u);
  }

  if (auto [t, u] = std::make_pair(dynamic_cast<const ArrayType*>(this),
                                   dynamic_cast<const ArrayType*>(&other));
      t != nullptr && u != nullptr) {
    return t->element_type().CompatibleWith(u->element_type()) &&
           t->size() == u->size();
  }

  return false;
}

bool Type::IsChannel() const {
  return dynamic_cast<const ChannelType*>(this) != nullptr;
}

bool Type::IsUnit() const {
  if (auto* t = dynamic_cast<const TupleType*>(this)) {
    return t->empty();
  }
  return false;
}

bool Type::IsStruct() const {
  return dynamic_cast<const StructType*>(this) != nullptr;
}

bool Type::IsSum() const {
  return dynamic_cast<const SumType*>(this) != nullptr;
}

bool Type::IsProc() const {
  return dynamic_cast<const ProcType*>(this) != nullptr;
}

bool Type::IsEnum() const {
  return dynamic_cast<const EnumType*>(this) != nullptr;
}

bool Type::IsArray() const {
  return dynamic_cast<const ArrayType*>(this) != nullptr;
}

bool Type::IsMeta() const {
  return dynamic_cast<const MetaType*>(this) != nullptr;
}

bool Type::IsToken() const {
  return dynamic_cast<const TokenType*>(this) != nullptr;
}

bool Type::IsTuple() const {
  return dynamic_cast<const TupleType*>(this) != nullptr;
}

bool Type::IsFunction() const {
  return dynamic_cast<const FunctionType*>(this) != nullptr;
}

bool Type::IsModule() const {
  return dynamic_cast<const ModuleType*>(this) != nullptr;
}

const ChannelType& Type::AsChannel() const {
  auto* c = dynamic_cast<const ChannelType*>(this);
  CHECK(c != nullptr) << "Type is not a channel: " << *this;
  return *c;
}

const EnumType& Type::AsEnum() const {
  auto* s = dynamic_cast<const EnumType*>(this);
  CHECK(s != nullptr) << "Type is not an enum: " << *this;
  return *s;
}

const StructType& Type::AsStruct() const {
  auto* s = dynamic_cast<const StructType*>(this);
  CHECK(s != nullptr) << "Type is not a struct: " << *this;
  return *s;
}

const SumType& Type::AsSum() const {
  auto* s = dynamic_cast<const SumType*>(this);
  CHECK(s != nullptr) << "Type is not a sum: " << *this;
  return *s;
}

const ProcType& Type::AsProc() const {
  auto* s = dynamic_cast<const ProcType*>(this);
  CHECK(s != nullptr) << "Type is not a proc: " << *this;
  return *s;
}

const MetaType& Type::AsMeta() const {
  auto* s = dynamic_cast<const MetaType*>(this);
  CHECK(s != nullptr) << "Type is not a MetaType: " << *this;
  return *s;
}

const ArrayType& Type::AsArray() const {
  auto* s = dynamic_cast<const ArrayType*>(this);
  CHECK(s != nullptr) << "Type is not an array: " << *this;
  return *s;
}

const FunctionType& Type::AsFunction() const {
  auto* s = dynamic_cast<const FunctionType*>(this);
  CHECK(s != nullptr) << "Type is not a function: " << *this;
  return *s;
}

const TupleType& Type::AsTuple() const {
  auto* s = dynamic_cast<const TupleType*>(this);
  CHECK(s != nullptr) << "Type is not a tuple: " << *this;
  return *s;
}

bool Type::HasStruct() const { return IsStruct(); }

// -- TokenType

TokenType::~TokenType() = default;

// -- MetaType

MetaType::~MetaType() = default;

// -- BitsConstructorType

BitsConstructorType::BitsConstructorType(TypeDim is_signed)
    : is_signed_(std::move(is_signed)) {
  VLOG(10) << "BitsConstructorType constructor; is_signed: "
           << is_signed_.ToDebugString();

  // Check that the InterpValue is a boolean.
  const InterpValue& value = is_signed_.value();
  CHECK(value.IsBool())
      << "BitsConstructorType is_signed must be a boolean; got: "
      << value.ToString();
}

BitsConstructorType::~BitsConstructorType() = default;

absl::Status BitsConstructorType::Accept(TypeVisitor& v) const {
  return v.HandleBitsConstructor(*this);
}

bool BitsConstructorType::operator==(const Type& other) const {
  VLOG(10) << "BitsConstructorType::operator==; this: " << *this
           << " other: " << other;
  if (auto* t = dynamic_cast<const BitsConstructorType*>(&other)) {
    bool result = t->is_signed_ == is_signed_;
    VLOG(10) << "BitsConstructorType::operator==; result: " << result;
    return result;
  }
  if (auto* b = dynamic_cast<const BitsType*>(&other)) {
    return TypeDim::CreateBool(b->is_signed()) == is_signed_ &&
           b->size() == TypeDim::CreateU32(0);
  }
  return false;
}

std::string BitsConstructorType::ToStringInternal(FullyQualify fully_qualify,
                                                  const FileTable*) const {
  return absl::StrFormat("xN[is_signed=%s]", is_signed_.ToString());
}

std::string BitsConstructorType::GetDebugTypeName() const {
  return "bits-constructor";
}

bool BitsConstructorType::HasEnum() const { return false; }
bool BitsConstructorType::HasToken() const { return false; }

std::vector<TypeDim> BitsConstructorType::GetAllDims() const {
  std::vector<TypeDim> result;
  result.push_back(is_signed_.Clone());
  return result;
}

absl::StatusOr<TypeDim> BitsConstructorType::GetTotalBitCount() const {
  return TypeDim::CreateU32(0);
}

std::unique_ptr<Type> BitsConstructorType::CloneToUnique() const {
  return std::make_unique<BitsConstructorType>(is_signed_.Clone());
}

// -- BitsType

BitsType::BitsType(bool is_signed, int64_t size)
    : BitsType(is_signed,
               TypeDim(InterpValue::MakeU32(static_cast<uint32_t>(size)))) {
  CHECK_EQ(size, static_cast<uint32_t>(size));
}

BitsType::BitsType(bool is_signed, TypeDim size)
    : is_signed_(is_signed), size_(std::move(size)) {}

bool BitsType::operator==(const Type& other) const {
  VLOG(10) << "BitsType::operator==; this: " << *this << " other: " << other;
  if (auto* t = dynamic_cast<const BitsType*>(&other)) {
    return t->is_signed_ == is_signed_ && t->size_ == size_;
  }
  if (IsArrayOfBitsConstructor(other)) {
    const auto* a = absl::down_cast<const ArrayType*>(&other);
    const auto* bc =
        absl::down_cast<const BitsConstructorType*>(&a->element_type());
    return a->size() == size_ &&
           bc->is_signed() == TypeDim::CreateBool(is_signed());
  }
  return false;
}

std::string BitsType::ToStringInternal(FullyQualify fully_qualify,
                                       const FileTable*) const {
  return absl::StrFormat("%cN[%s]", is_signed_ ? 's' : 'u', size_.ToString());
}

std::string BitsType::GetDebugTypeName() const {
  return is_signed_ ? "sbits" : "ubits";
}

std::unique_ptr<BitsType> BitsType::ToUBits() const {
  return std::make_unique<BitsType>(false, size_.Clone());
}

// -- StructTypeBase

StructTypeBase::StructTypeBase(
    std::vector<std::unique_ptr<Type>> members, const StructDefBase& struct_def,
    absl::flat_hash_map<std::string, TypeDim> nominal_type_dims_by_identifier)
    : members_(std::move(members)), struct_def_base_(struct_def) {
  for (const auto& [name, dim] : nominal_type_dims_by_identifier) {
    explicit_nominal_type_dim_names_.push_back(name);
    nominal_type_bindings_.emplace(name, dim.value());
  }
  CHECK_EQ(members_.size(), struct_def_base_.members().size());
  for (const std::unique_ptr<Type>& member_type : members_) {
    CHECK(!member_type->IsMeta()) << *member_type;
  }
}

absl::flat_hash_map<std::string, TypeDim>
StructTypeBase::nominal_type_dims_by_identifier() const {
  absl::flat_hash_map<std::string, TypeDim> dims;
  for (const std::string& name : explicit_nominal_type_dim_names_) {
    dims.emplace(name, TypeDim(nominal_type_bindings_.at(name)));
  }
  return dims;
}

bool StructTypeBase::HasEnum() const {
  return absl::c_any_of(members_,
                        [](const auto& type) { return type->HasEnum(); });
}

bool StructTypeBase::HasToken() const {
  return absl::c_any_of(members_,
                        [](const auto& type) { return type->HasToken(); });
}

std::string StructTypeBase::ToErrorString() const {
  return absl::StrFormat("struct '%s' structure: %s",
                         struct_def_base_.identifier(),
                         ToStringInternal(FullyQualify::kNo, nullptr));
}

std::string StructTypeBase::ToStringInternal(
    FullyQualify fully_qualify, const FileTable* file_table) const {
  std::string guts;
  for (int64_t i = 0; i < members().size(); ++i) {
    if (i != 0) {
      absl::StrAppend(&guts, ", ");
    }
    absl::StrAppendFormat(
        &guts, "%s: %s", GetMemberName(i),
        GetMemberType(i).ToStringInternal(fully_qualify, file_table));
  }
  if (!guts.empty()) {
    guts = absl::StrCat(" ", guts, " ");
  }
  std::string struct_name = struct_def_base_.identifier();
  if (fully_qualify == FullyQualify::kYes) {
    CHECK(file_table != nullptr);
    struct_name = absl::StrCat(struct_def_base_.span().GetFilename(*file_table),
                               ":", struct_name);
  }
  return absl::StrCat(struct_name, " {", guts, "}");
}

absl::StatusOr<std::vector<std::string>> StructTypeBase::GetMemberNames()
    const {
  std::vector<std::string> results;
  results.reserve(members().size());
  for (int64_t i = 0; i < members().size(); ++i) {
    results.push_back(std::string(GetMemberName(i)));
  }
  return results;
}

absl::StatusOr<int64_t> StructTypeBase::GetMemberIndex(
    std::string_view name) const {
  XLS_ASSIGN_OR_RETURN(std::vector<std::string> names, GetMemberNames());
  auto it = std::find(names.begin(), names.end(), name);
  if (it == names.end()) {
    return absl::NotFoundError(
        absl::StrFormat("Name not present in tuple type %s: %s",
                        ToStringInternal(FullyQualify::kNo, nullptr), name));
  }
  return std::distance(names.begin(), it);
}

absl::optional_ref<const Type> StructTypeBase::GetMemberTypeByName(
    std::string_view target) const {
  for (int64_t i = 0; i < members().size(); ++i) {
    if (GetMemberName(i) == target) {
      return GetMemberType(i);
    }
  }
  return std::nullopt;
}

std::vector<TypeDim> StructTypeBase::GetAllDims() const {
  std::vector<TypeDim> results;
  for (const std::unique_ptr<Type>& type : members_) {
    std::vector<TypeDim> t_dims = type->GetAllDims();
    for (auto& dim : t_dims) {
      results.push_back(std::move(dim));
    }
  }
  return results;
}

absl::StatusOr<TypeDim> StructTypeBase::GetTotalBitCount() const {
  auto sum = TypeDim::CreateU32(0);
  for (const std::unique_ptr<Type>& t : members_) {
    XLS_ASSIGN_OR_RETURN(TypeDim elem_bit_count, t->GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(sum, sum.Add(elem_bit_count));
  }

  return sum;
}

bool StructTypeBase::HasNamedMember(std::string_view target) const {
  for (int64_t i = 0; i < members().size(); ++i) {
    if (GetMemberName(i) == target) {
      return true;
    }
  }
  return false;
}

bool StructTypeBase::operator==(const Type& other) const {
  if (auto* t = dynamic_cast<const StructType*>(&other)) {
    return Equal(members_, t->members_) &&
           &struct_def_base_ == &t->struct_def_base_;
  }
  return false;
}

// -- SumTypeVariant

/* static */ SumTypeVariant SumTypeVariant::MakeUnit(
    const SumVariant& variant) {
  return SumTypeVariant(variant, std::monostate{});
}

/* static */ SumTypeVariant SumTypeVariant::MakeTuple(
    const SumVariant& variant,
    std::vector<std::unique_ptr<Type>> payload_members) {
  return SumTypeVariant(variant,
                        TuplePayload{.members = std::move(payload_members)});
}

/* static */ SumTypeVariant SumTypeVariant::MakeStruct(
    const SumVariant& variant,
    std::vector<std::unique_ptr<Type>> payload_members) {
  return SumTypeVariant(variant,
                        StructPayload{.members = std::move(payload_members)});
}

SumTypeVariant::SumTypeVariant(const SumVariant& variant, Payload payload)
    : variant_(variant), payload_(std::move(payload)) {
  if (is_unit()) {
    CHECK(variant_.is_unit());
  } else if (is_tuple()) {
    CHECK(variant_.is_tuple());
  } else {
    CHECK(variant_.is_struct());
  }
  ValidateSumTypeVariantPayload(variant_, payload_members());
}

int64_t SumTypeVariant::size() const { return payload_members().size(); }

const Type& SumTypeVariant::GetMemberType(int64_t i) const {
  return *payload_members()[i];
}

absl::Span<const std::unique_ptr<Type>> SumTypeVariant::payload_members()
    const {
  if (const auto* payload = std::get_if<TuplePayload>(&payload_)) {
    return payload->members;
  }
  if (const auto* payload = std::get_if<StructPayload>(&payload_)) {
    return payload->members;
  }
  return {};
}

bool SumTypeVariant::operator==(const SumTypeVariant& other) const {
  absl::Span<const std::unique_ptr<Type>> members = payload_members();
  absl::Span<const std::unique_ptr<Type>> other_members =
      other.payload_members();
  if (&variant_ != &other.variant_ || members.size() != other_members.size()) {
    return false;
  }
  for (int64_t i = 0; i < members.size(); ++i) {
    if (*members[i] != *other_members[i]) {
      return false;
    }
  }
  return true;
}

SumTypeVariant SumTypeVariant::Clone() const {
  if (is_unit()) {
    return MakeUnit(variant_);
  } else if (is_tuple()) {
    return MakeTuple(variant_, ClonePayloadMembers(payload_members()));
  } else {
    return MakeStruct(variant_, ClonePayloadMembers(payload_members()));
  }
}

std::vector<TypeDim> SumTypeVariant::GetAllDims() const {
  std::vector<TypeDim> results;
  for (const auto& member : payload_members()) {
    std::vector<TypeDim> member_dims = member->GetAllDims();
    for (TypeDim& dim : member_dims) {
      results.push_back(std::move(dim));
    }
  }
  return results;
}

absl::StatusOr<TypeDim> SumTypeVariant::GetTotalBitCount() const {
  TypeDim sum = TypeDim::CreateU32(0);
  for (const auto& member : payload_members()) {
    XLS_ASSIGN_OR_RETURN(TypeDim member_bits, member->GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(sum, sum.Add(member_bits));
  }
  return sum;
}

bool SumTypeVariant::HasEnum() const {
  return absl::c_any_of(payload_members(),
                        [](const auto& type) { return type->HasEnum(); });
}

bool SumTypeVariant::HasToken() const {
  return absl::c_any_of(payload_members(),
                        [](const auto& type) { return type->HasToken(); });
}

// -- SumType

bool SumType::operator==(const Type& other) const {
  if (auto* t = dynamic_cast<const SumType*>(&other)) {
    if (&sum_def_ != &t->sum_def_ || variants_.size() != t->variants_.size()) {
      return false;
    }
    for (int64_t i = 0; i < variants_.size(); ++i) {
      if (!(variants_[i] == t->variants_[i])) {
        return false;
      }
    }
    return true;
  }
  return false;
}

std::string SumType::ToStringInternal(FullyQualify fully_qualify,
                                      const FileTable* file_table) const {
  std::string sum_name = sum_def_.identifier();
  if (fully_qualify == FullyQualify::kYes) {
    CHECK(file_table != nullptr);
    sum_name =
        absl::StrCat(sum_def_.span().GetFilename(*file_table), ":", sum_name);
  }

  std::string variants_string;
  for (int64_t i = 0; i < variants_.size(); ++i) {
    if (i != 0) {
      absl::StrAppend(&variants_string, " | ");
    }
    const SumTypeVariant& variant = variants_[i];
    if (variant.is_unit()) {
      absl::StrAppend(&variants_string, variant.variant().identifier());
    } else if (variant.is_tuple()) {
      absl::StrAppend(&variants_string, variant.variant().identifier(), "(");
      for (int64_t member_i = 0; member_i < variant.size(); ++member_i) {
        if (member_i != 0) {
          absl::StrAppend(&variants_string, ", ");
        }
        absl::StrAppend(&variants_string,
                        variant.GetMemberType(member_i).ToStringInternal(
                            fully_qualify, file_table));
      }
      absl::StrAppend(&variants_string, ")");
    } else {
      if (variant.size() == 0) {
        absl::StrAppend(&variants_string, variant.variant().identifier(),
                        " {}");
        continue;
      }
      absl::StrAppend(&variants_string, variant.variant().identifier(), " { ");
      for (int64_t member_i = 0; member_i < variant.size(); ++member_i) {
        if (member_i != 0) {
          absl::StrAppend(&variants_string, ", ");
        }
        absl::StrAppendFormat(&variants_string, "%s: %s",
                              variant.GetMemberName(member_i),
                              variant.GetMemberType(member_i).ToStringInternal(
                                  fully_qualify, file_table));
      }
      absl::StrAppend(&variants_string, " }");
    }
  }
  return absl::StrCat(sum_name, " { ", variants_string, " }");
}

std::string SumType::ToErrorString() const {
  return absl::StrFormat("sum '%s' structure: %s", sum_def_.identifier(),
                         ToStringInternal(FullyQualify::kNo, nullptr));
}

bool SumType::HasEnum() const {
  return absl::c_any_of(variants_, [](const SumTypeVariant& variant) {
    return variant.HasEnum();
  });
}

bool SumType::HasToken() const {
  return absl::c_any_of(variants_, [](const SumTypeVariant& variant) {
    return variant.HasToken();
  });
}

std::vector<TypeDim> SumType::GetAllDims() const {
  std::vector<TypeDim> results = {storage_tag_bit_count()};
  for (const SumTypeVariant& variant : variants_) {
    std::vector<TypeDim> variant_dims = variant.GetAllDims();
    for (TypeDim& dim : variant_dims) {
      results.push_back(std::move(dim));
    }
  }
  return results;
}

absl::StatusOr<TypeDim> SumType::GetTotalBitCount() const {
  TypeDim sum = storage_tag_bit_count();
  for (const SumTypeVariant& variant : variants_) {
    XLS_ASSIGN_OR_RETURN(TypeDim variant_bits, variant.GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(sum, sum.Add(variant_bits));
  }
  return sum;
}

std::unique_ptr<Type> SumType::CloneToUnique() const {
  std::vector<SumTypeVariant> variants;
  variants.reserve(variants_.size());
  for (const SumTypeVariant& variant : variants_) {
    variants.push_back(variant.Clone());
  }
  return std::make_unique<SumType>(sum_def_, std::move(variants));
}

TypeDim SumType::storage_tag_bit_count() const {
  int64_t bit_count =
      variant_count() <= 1 ? 1 : Bits::MinBitCountUnsigned(variant_count() - 1);
  return TypeDim::CreateU32(bit_count);
}

// -- TupleType

TupleType::TupleType(std::vector<std::unique_ptr<Type>> members)
    : members_(std::move(members)) {
#ifndef NDEBUG
  for (const auto& member : members_) {
    DCHECK(member != nullptr);
  }
#endif
}

bool TupleType::operator==(const Type& other) const {
  if (auto* t = dynamic_cast<const TupleType*>(&other)) {
    return Equal(members_, t->members_);
  }
  return false;
}

bool TupleType::HasEnum() const {
  return absl::c_any_of(members_,
                        [](const auto& type) { return type->HasEnum(); });
}

bool TupleType::HasToken() const {
  return absl::c_any_of(members_,
                        [](const auto& type) { return type->HasToken(); });
}

bool TupleType::empty() const { return members_.empty(); }

int64_t TupleType::size() const { return members_.size(); }

bool TupleType::CompatibleWith(const TupleType& other) const {
  if (members_.size() != other.members_.size()) {
    return false;
  }
  for (int64_t i = 0; i < members_.size(); ++i) {
    if (!members_[i]->CompatibleWith(*other.members_[i])) {
      return false;
    }
  }
  // Same member count and all compatible members.
  return true;
}

std::unique_ptr<Type> TupleType::CloneToUnique() const {
  return std::make_unique<TupleType>(CloneSpan(members_));
}

std::string TupleType::ToStringInternal(FullyQualify fully_qualify,
                                        const FileTable* file_table) const {
  std::string guts = absl::StrJoin(
      members_, ", ",
      [file_table](std::string* out, const std::unique_ptr<Type>& m) {
        absl::StrAppend(out,
                        m->ToStringInternal(FullyQualify::kNo, file_table));
      });
  return absl::StrCat("(", guts, ")");
}

std::string TupleType::ToInlayHintString() const {
  std::string guts = absl::StrJoin(
      members_, ", ", [](std::string* out, const std::unique_ptr<Type>& m) {
        absl::StrAppend(out, m->ToInlayHintString());
      });
  return absl::StrCat("(", guts, ")");
}

std::vector<TypeDim> TupleType::GetAllDims() const {
  std::vector<TypeDim> results;
  for (const std::unique_ptr<Type>& t : members_) {
    std::vector<TypeDim> t_dims = t->GetAllDims();
    for (auto& dim : t_dims) {
      results.push_back(std::move(dim));
    }
  }
  return results;
}

absl::StatusOr<TypeDim> TupleType::GetTotalBitCount() const {
  auto sum = TypeDim::CreateU32(0);
  for (const std::unique_ptr<Type>& t : members_) {
    XLS_ASSIGN_OR_RETURN(TypeDim elem_bit_count, t->GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(sum, sum.Add(elem_bit_count));
  }

  return sum;
}

bool TupleType::HasStruct() const {
  return absl::c_any_of(members(),
                        [](const auto& t) { return t->HasStruct(); });
}

// -- ArrayType

ArrayType::ArrayType(std::unique_ptr<Type> element_type, const TypeDim& size)
    : element_type_(std::move(element_type)), size_(size) {
  CHECK(!element_type_->IsMeta())
      << "Array element cannot be a metatype because arrays cannot hold types; "
         "got: "
      << element_type_->ToStringInternal(FullyQualify::kNo, nullptr);
}

std::string ArrayType::ToStringInternal(FullyQualify fully_qualify,
                                        const FileTable* file_table) const {
  return absl::StrFormat(
      "%s[%s]", element_type_->ToStringInternal(fully_qualify, file_table),
      size_.ToString());
}

std::string ArrayType::ToInlayHintString() const {
  return absl::StrFormat("%s[%s]", element_type_->ToInlayHintString(),
                         size_.ToString());
}

bool ArrayType::operator==(const Type& other) const {
  VLOG(10) << "ArrayType::operator==; this: " << *this << " other: " << other;
  if (auto* o = dynamic_cast<const ArrayType*>(&other)) {
    return size_ == o->size_ && *element_type_ == *o->element_type_;
  }
  if (IsBitsConstructor(element_type())) {
    if (auto* b = dynamic_cast<const BitsType*>(&other)) {
      const auto* bc =
          dynamic_cast<const BitsConstructorType*>(&element_type());
      VLOG(10) << "size: " << size() << " b->size: " << b->size()
               << " bc->is_signed(): " << bc->is_signed()
               << " b->is_signed(): " << b->is_signed();
      return size() == b->size() &&
             bc->is_signed() == TypeDim::CreateBool(b->is_signed());
    }
  }
  return false;
}

std::vector<TypeDim> ArrayType::GetAllDims() const {
  std::vector<TypeDim> results;
  results.push_back(size_.Clone());
  std::vector<TypeDim> element_dims = element_type_->GetAllDims();
  for (auto& dim : element_dims) {
    results.push_back(std::move(dim));
  }
  return results;
}

absl::StatusOr<TypeDim> ArrayType::GetTotalBitCount() const {
  // For the bits constructor (xN) although the element type is "sizeless"
  // (i.e. like `bits`, `xN[false]` doesn't have a size on its own, it needs to
  // be placed in an array), when it is instantiated via an array type it has
  // the given size; i.e. the size of `xN[false][N]` is `N`.
  if (IsBitsConstructor(element_type())) {
    return size_;
  }

  XLS_ASSIGN_OR_RETURN(TypeDim elem_bits, element_type_->GetTotalBitCount());
  return elem_bits.Mul(size_);
}

ArrayType::InnerMostElementType ArrayType::GetInnermostElementType() const {
  const ArrayType* array_type = this;
  bool all_dims_known = true;
  while (true) {
    all_dims_known = all_dims_known && array_type->size().GetAsInt64().ok();
    const ArrayType* nested_array_type =
        dynamic_cast<const ArrayType*>(&array_type->element_type());
    if (nested_array_type == nullptr) {
      break;
    }
    array_type = nested_array_type;
  }
  return {std::cref(array_type->element_type()), std::cref(*array_type),
          all_dims_known};
}

int ArrayType::ArrayDimensions() const {
  const Type* element_type = element_type_.get();
  int size = 1;
  while (const ArrayType* child_type =
             dynamic_cast<const ArrayType*>(element_type)) {
    size++;
    element_type = &child_type->element_type();
  }
  return size;
}

bool ArrayType::HasStruct() const { return element_type().HasStruct(); }

// -- EnumType

std::string EnumType::ToStringInternal(FullyQualify fully_qualify,
                                       const FileTable* file_table) const {
  if (fully_qualify == FullyQualify::kYes) {
    return absl::StrCat(enum_def_.span().GetFilename(*file_table), ":",
                        enum_def_.identifier());
  }
  return enum_def_.identifier();
}

std::vector<TypeDim> EnumType::GetAllDims() const {
  std::vector<TypeDim> result;
  result.push_back(size_.Clone());
  return result;
}

// -- FunctionType

bool FunctionType::operator==(const Type& other) const {
  if (auto* o = dynamic_cast<const FunctionType*>(&other)) {
    if (params_.size() != o->params_.size()) {
      return false;
    }
    for (int64_t i = 0; i < params_.size(); ++i) {
      if (*params_[i] != *o->params_[i]) {
        return false;
      }
    }
    return *return_type_ == *o->return_type_;
  }
  return false;
}

std::vector<const Type*> FunctionType::GetParams() const {
  std::vector<const Type*> results;
  results.reserve(params_.size());
  for (const auto& param : params_) {
    results.push_back(param.get());
  }
  return results;
}

std::string FunctionType::ToStringInternal(FullyQualify fully_qualify,
                                           const FileTable* file_table) const {
  std::string params_str = absl::StrJoin(
      params_, ", ",
      [fully_qualify, file_table](std::string* out,
                                  const std::unique_ptr<Type>& t) {
        absl::StrAppend(out, t->ToStringInternal(fully_qualify, file_table));
      });
  return absl::StrFormat(
      "(%s) -> %s", params_str,
      return_type_->ToStringInternal(fully_qualify, file_table));
}

std::vector<TypeDim> FunctionType::GetAllDims() const {
  std::vector<TypeDim> results;
  for (const auto& param : params_) {
    std::vector<TypeDim> param_dims = param->GetAllDims();
    for (auto& dim : param_dims) {
      results.push_back(std::move(dim));
    }
  }
  return results;
}

absl::StatusOr<TypeDim> FunctionType::GetTotalBitCount() const {
  auto sum = TypeDim::CreateU32(0);
  for (const auto& param : params_) {
    XLS_ASSIGN_OR_RETURN(TypeDim param_bits, param->GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(sum, sum.Add(param_bits));
  }
  return sum;
}

ChannelType::ChannelType(std::unique_ptr<Type> payload_type,
                         ChannelDirection direction)
    : payload_type_(std::move(payload_type)), direction_(direction) {
  CHECK(payload_type_ != nullptr);
  CHECK(!payload_type_->IsMeta());
}

std::string ChannelType::ToStringInternal(FullyQualify fully_qualify,
                                          const FileTable* file_table) const {
  return absl::StrFormat(
      "chan(%s, dir=%s)",
      payload_type_->ToStringInternal(fully_qualify, file_table),
      direction_ == ChannelDirection::kIn ? "in" : "out");
}

std::vector<TypeDim> ChannelType::GetAllDims() const {
  return payload_type_->GetAllDims();
}

absl::StatusOr<TypeDim> ChannelType::GetTotalBitCount() const {
  return payload_type_->GetTotalBitCount();
}

bool ChannelType::operator==(const Type& other) const {
  if (auto* o = dynamic_cast<const ChannelType*>(&other)) {
    return *payload_type_ == *o->payload_type_ && direction_ == o->direction_;
  }
  return false;
}

bool ChannelType::HasEnum() const { return payload_type_->HasEnum(); }
bool ChannelType::HasToken() const { return payload_type_->HasToken(); }

std::unique_ptr<Type> ChannelType::CloneToUnique() const {
  return std::make_unique<ChannelType>(payload_type_->CloneToUnique(),
                                       direction_);
}

std::optional<ChannelDirection> GetChannelLikeDirection(const Type& type) {
  if (absl::optional_ref<const ChannelType> channel_type =
          type.GetDirectOrElementChannelType();
      channel_type.has_value()) {
    return channel_type->direction();
  }
  const Type* element = &type;
  if (const auto* array_type = dynamic_cast<const ArrayType*>(&type)) {
    element = &array_type->GetInnermostElementType().element_type;
  }
  const auto* struct_type = dynamic_cast<const StructType*>(element);
  if (struct_type == nullptr) {
    return std::nullopt;
  }
  return GetBuiltinIoObjectDirection(&struct_type->nominal_type());
}

absl::StatusOr<bool> IsSigned(const Type& c) {
  if (auto* bits = dynamic_cast<const BitsType*>(&c)) {
    return bits->is_signed();
  }
  if (auto* enum_type = dynamic_cast<const EnumType*>(&c)) {
    std::optional<bool> signedness = enum_type->is_signed();
    if (!signedness.has_value()) {
      return absl::InvalidArgumentError(
          "Signedness not present for EnumType: " +
          c.ToStringInternal(FullyQualify::kNo, nullptr));
    }
    return signedness.value();
  }
  const BitsConstructorType* bc;
  if (IsArrayOfBitsConstructor(c, &bc)) {
    const TypeDim& is_signed = bc->is_signed();
    XLS_ASSIGN_OR_RETURN(int64_t value, is_signed.GetAsInt64());
    return value != 0;
  }
  return absl::InvalidArgumentError(
      "Cannot determined signedness; type is neither enum nor bits: " +
      c.ToStringInternal(FullyQualify::kNo, nullptr));
}

absl::StatusOr<TypeDim> MetaType::GetTotalBitCount() const {
  return absl::InvalidArgumentError(
      "Cannot get total bit count of a meta-type, as these are not "
      "realizable as values; meta-type: " +
      ToString());
}

bool IsBitsLike(const Type& t) {
  return dynamic_cast<const BitsType*>(&t) != nullptr ||
         IsArrayOfBitsConstructor(t);
}

std::string ToTypeString(const BitsLikeProperties& properties) {
  bool is_signed = properties.is_signed.GetAsBool().value();
  return absl::StrFormat("%sN[%s]", is_signed ? "s" : "u",
                         properties.size.ToString());
}

std::optional<BitsLikeProperties> GetBitsLike(const Type& t) {
  if (auto* bits_type = dynamic_cast<const BitsType*>(&t);
      bits_type != nullptr) {
    return BitsLikeProperties{
        .is_signed = TypeDim::CreateBool(bits_type->is_signed()),
        .size = bits_type->size()};
  }
  const BitsConstructorType* bc;
  if (IsArrayOfBitsConstructor(t, &bc)) {
    auto* array = dynamic_cast<const ArrayType*>(&t);
    return BitsLikeProperties{.is_signed = bc->is_signed(),
                              .size = array->size()};
  }
  return std::nullopt;
}

static std::optional<bool> GetKnownSignedness(
    const BitsLikeProperties& properties) {
  const TypeDim& is_signed = properties.is_signed;
  CHECK(is_signed.value().IsBool());
  return is_signed.GetAsBool().value();
}

static std::optional<int64_t> GetKnownBitCount(
    const BitsLikeProperties& properties) {
  const TypeDim& size = properties.size;
  return size.GetAsInt64().value();
}

bool IsKnownU1(const BitsLikeProperties& properties) {
  std::optional<bool> signedness = GetKnownSignedness(properties);
  std::optional<int64_t> bit_count = GetKnownBitCount(properties);
  return signedness == false && bit_count == 1;
}

bool IsKnownU32(const BitsLikeProperties& properties) {
  std::optional<bool> signedness = GetKnownSignedness(properties);
  std::optional<int64_t> bit_count = GetKnownBitCount(properties);
  return signedness == false && bit_count == 32;
}

bool TypeContainsSemanticSum(const Type& type) {
  if (type.IsSum()) {
    return true;
  } else if (const auto* array_type = dynamic_cast<const ArrayType*>(&type);
             array_type != nullptr) {
    return TypeContainsSemanticSum(array_type->element_type());
  } else if (const auto* tuple_type = dynamic_cast<const TupleType*>(&type);
             tuple_type != nullptr) {
    for (int64_t i = 0; i < tuple_type->size(); ++i) {
      if (TypeContainsSemanticSum(tuple_type->GetMemberType(i))) {
        return true;
      }
    }
    return false;
  } else if (const auto* struct_type =
                 dynamic_cast<const StructTypeBase*>(&type);
             struct_type != nullptr) {
    for (int64_t i = 0; i < struct_type->size(); ++i) {
      if (TypeContainsSemanticSum(struct_type->GetMemberType(i))) {
        return true;
      }
    }
    return false;
  } else if (const auto* function_type =
                 dynamic_cast<const FunctionType*>(&type);
             function_type != nullptr) {
    for (const std::unique_ptr<Type>& param : function_type->params()) {
      if (TypeContainsSemanticSum(*param)) {
        return true;
      }
    }
    return TypeContainsSemanticSum(function_type->return_type());
  } else if (const auto* channel_type = dynamic_cast<const ChannelType*>(&type);
             channel_type != nullptr) {
    return TypeContainsSemanticSum(channel_type->payload_type());
  } else {
    return false;
  }
}

}  // namespace xls::dslx
