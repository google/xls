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

// "Concrete" types are fully instantiated / known types.
//
// Type annotations in the AST are not concrete types -- when those are resolved
// by type inference, they resolve to concrete types.
//
// Concrete types are used in both type inference deduction and interpreter
// evaluation of the DSL.

#ifndef XLS_DSLX_TYPE_SYSTEM_TYPE_H_
#define XLS_DSLX_TYPE_SYSTEM_TYPE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/interp_value.h"

namespace xls::dslx {

class BitsType;
class TupleType;
class StructType;
class SumType;

// Represents a parametric binding in a Type, which is either a) a
// parametric expression or b) evaluated to an InterpValue. When type
// annotations from the AST are evaluated in type inference, some of the
// "concrete types" that result from deduction may still be parametric. When the
// parametric code is instantiated, the concrete types then have concrete
// `InterpValues` as their dimensions.
//
// See comment on `Type` below for more details.
class TypeDim {
 public:
  // Evaluates the given value to a 64-bit quantity.
  static absl::StatusOr<int64_t> GetAs64Bits(const InterpValue& value);

  // Creates a u32 `InterpValue`-based TypeDim with the given "value".
  static TypeDim CreateU32(uint32_t value) {
    return TypeDim(InterpValue::MakeU32(value));
  }

  // Creates a `u1` / `bool` `InterpValue`-based TypeDim with the given "value".
  static TypeDim CreateBool(bool value) {
    return TypeDim(InterpValue::MakeBool(value));
  }

  explicit TypeDim(InterpValue value);

  TypeDim(const TypeDim& other);
  TypeDim(TypeDim&& other) = default;
  TypeDim& operator=(TypeDim&& other) = default;

  TypeDim Clone() const;

  // Arithmetic operators used in e.g. calculating total bit counts.
  absl::StatusOr<TypeDim> Mul(const TypeDim& rhs) const;
  absl::StatusOr<TypeDim> Add(const TypeDim& rhs) const;
  absl::StatusOr<TypeDim> CeilOfLog2() const;

  // Returns a string representation of this dimension, which is either the
  // integral string or the parametric expression string conversion.
  std::string ToString() const;

  // Returns a string representation of this dimension with more internal
  // details, suitable for debugging.
  std::string ToDebugString() const;

  bool operator==(const TypeDim& other) const;
  bool operator==(const InterpValue& other) const;
  bool operator!=(const TypeDim& other) const { return !(*this == other); }

  const InterpValue& value() const { return value_; }

  // Retrieves the bit value of the underlying InterpValue as an int64_t.
  absl::StatusOr<int64_t> GetAsInt64() const;

  // Retrieves the bit value of the underlying InterpValue as a bool.
  absl::StatusOr<bool> GetAsBool() const;

 private:
  InterpValue value_;
};

inline std::ostream& operator<<(std::ostream& os, const TypeDim& ctd) {
  os << ctd.ToString();
  return os;
}

// keep-sorted start
class ArrayType;
class BitsConstructorType;
class BitsType;
class ChannelType;
class EnumType;
class FunctionType;
class MetaType;
class ModuleType;
class ProcType;
class StructType;
class TokenType;
class TupleType;
// keep-sorted end

// Abstract base class for a Type visitor.
class TypeVisitor {
 public:
  virtual ~TypeVisitor() = default;

  // keep-sorted start
  virtual absl::Status HandleArray(const ArrayType&) = 0;
  virtual absl::Status HandleBits(const BitsType&) = 0;
  virtual absl::Status HandleBitsConstructor(const BitsConstructorType&) = 0;
  virtual absl::Status HandleChannel(const ChannelType&) = 0;
  virtual absl::Status HandleEnum(const EnumType&) = 0;
  virtual absl::Status HandleFunction(const FunctionType&) = 0;
  virtual absl::Status HandleMeta(const MetaType&) = 0;
  virtual absl::Status HandleModule(const ModuleType&) = 0;
  virtual absl::Status HandleProc(const ProcType&) = 0;
  virtual absl::Status HandleStruct(const StructType&) = 0;
  virtual absl::Status HandleSum(const SumType&) = 0;
  virtual absl::Status HandleToken(const TokenType&) = 0;
  virtual absl::Status HandleTuple(const TupleType&) = 0;
  // keep-sorted end
};

class TypeVisitorWithDefault : public TypeVisitor {
 public:
  ~TypeVisitorWithDefault() override = default;

  // keep-sorted start block=yes
  absl::Status HandleArray(const ArrayType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleBits(const BitsType&) override { return absl::OkStatus(); }
  absl::Status HandleBitsConstructor(const BitsConstructorType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleChannel(const ChannelType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleEnum(const EnumType&) override { return absl::OkStatus(); }
  absl::Status HandleFunction(const FunctionType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleMeta(const MetaType&) override { return absl::OkStatus(); }
  absl::Status HandleModule(const ModuleType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleProc(const ProcType&) override { return absl::OkStatus(); }
  absl::Status HandleStruct(const StructType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleSum(const SumType&) override { return absl::OkStatus(); }
  absl::Status HandleToken(const TokenType&) override {
    return absl::OkStatus();
  }
  absl::Status HandleTuple(const TupleType&) override {
    return absl::OkStatus();
  }
  // keep-sorted end
};

// Indicates whether we should fully qualify types when converting them to
// string -- this is useful when types are nominally the same but come from
// different modules (e.g. MyStruct defined in both `a.x` and `b.x`).
enum FullyQualify {
  kNo,
  kYes,
};

// Represents a 'concrete' (evaluated) type, as determined by evaluating a
// TypeAnnotation in the AST.
//
// Type constructs in the AST may have abstract expressions, but ultimately they
// resolve into some concrete type when those are evaluated. By IR conversion
// time all the dimensions are fully resolvable to integers. This class
// represents both the parametric forms (before final resolution) and the
// resolved result.
//
// Note: During typechecking the dimension members may be either symbols (like
// the 'N' in `bits[N][3]`) or integers. Once parametric symbols are
// instantiated the symbols (such as 'N') will have resolved into ints, and we
// will only be dealing with TypeDims that hold ints.
class Type {
 public:
  using MapFn = std::function<absl::StatusOr<TypeDim>(TypeDim)>;

  // Creates a "unit" tuple type (a tuple type with no members).
  static std::unique_ptr<Type> MakeUnit();

  // Creates a concrete type matching that of the given InterpValue.
  static absl::StatusOr<std::unique_ptr<Type>> FromInterpValue(
      const InterpValue& value);

  virtual ~Type();

  virtual absl::Status Accept(TypeVisitor& v) const = 0;

  // Note that this is type equivalence; e.g. types are equivalent and
  // substitutable if this equality holds.
  virtual bool operator==(const Type& other) const = 0;
  bool operator!=(const Type& other) const { return !(*this == other); }

  // Compares the complete checked identity used to specialize a generic
  // function. Unlike substitutability, this includes nominal instantiation
  // bindings and is symmetric across equivalent bits representations.
  bool IsSameSpecialization(const Type& other) const;

  // Returns a deterministic, unambiguous IR-identifier component for this
  // concrete specialization. Unresolved or unsupported types return an error.
  absl::StatusOr<std::string> GetSpecializationName() const;

  // Returns a string representation of this type.
  std::string ToString() const {
    return ToStringInternal(FullyQualify::kNo, /*file_table=*/nullptr);
  }

  // Returns a string representation of this type, but for nominal type
  // entities, like structs and enums, prefixes the struct/enum name with the
  // module in which it is defined.
  //
  // This can help disambiguate cases where the same struct name is used in
  // different modules and they are not compatible with each other, we need to
  // report a non-confusing error by qualifying which struct/enum we're
  // referring to more precisely.
  std::string ToStringFullyQualified(const FileTable& file_table) const {
    return ToStringInternal(FullyQualify::kYes, &file_table);
  }

  // Converts the type to a string with given `fully_qualify` mode request.
  //
  // Note: if the FullyQualify request is kNo, we should not need the
  // file_table, and so it can be null in that case.
  virtual std::string ToStringInternal(FullyQualify fully_qualify,
                                       const FileTable* file_table) const = 0;

  // Variation on `ToString()` to be used in user-facing error reporting.
  virtual std::string ToErrorString() const { return ToString(); }

  // Returns an "inlay hint" representation of this type that will be shown
  // e.g. in a code editor when a type is inferred.
  //
  // For example, for structs, this does not show the internal structure, just
  // the nominal part (the struct name).
  //
  // e.g. consider:
  //
  // ```dslx-snippet
  // fn f(s: MyStruct) -> MyStruct {
  //   let s = MyStruct{foo: u32:42, ..s};
  //        ^~~~~ inlay hint goes here as ": MyStruct"
  //   s
  // }
  // ```
  virtual std::string ToInlayHintString() const { return ToString(); }

  // Returns whether this type contains an enum type (transitively).
  virtual bool HasEnum() const = 0;

  // Returns whether this type contains a token type (transitively).
  virtual bool HasToken() const = 0;

  // Returns whether this type is (or contains) an aggregate.
  //
  // Generally any type that contains other types is considered an aggregate.
  //
  // We do notably make an exception for the nil tuple as it's often used as a
  // "void style" type.
  virtual bool IsAggregate() const = 0;

  // Returns a flat sequence of all dimensions contained (transitively) within
  // this type.
  virtual std::vector<TypeDim> GetAllDims() const = 0;

  virtual absl::StatusOr<TypeDim> GetTotalBitCount() const = 0;

  // Returns a "type name" suitable for debugging; e.g. "array", "bits", "enum",
  // etc.
  virtual std::string GetDebugTypeName() const = 0;

  // Creates a new unique clone of this Type.
  //
  // Postcondition: *retval == *this.
  virtual std::unique_ptr<Type> CloneToUnique() const = 0;

  // Type equality, but ignores tuple member naming discrepancies.
  bool CompatibleWith(const Type& other) const;

  // keep-sorted start
  bool IsArray() const;
  bool IsChannel() const;
  bool IsEnum() const;
  bool IsFunction() const;
  bool IsMeta() const;
  bool IsModule() const;
  bool IsProc() const;
  bool IsStruct() const;
  bool IsSum() const;
  bool IsToken() const;
  bool IsTuple() const;
  bool IsUnit() const;
  // keep-sorted end

  // keep-sorted start
  const ArrayType& AsArray() const;
  const ChannelType& AsChannel() const;
  const EnumType& AsEnum() const;
  const FunctionType& AsFunction() const;
  const MetaType& AsMeta() const;
  const ProcType& AsProc() const;
  const StructType& AsStruct() const;
  const SumType& AsSum() const;
  const TupleType& AsTuple() const;
  // keep-sorted end

  virtual absl::optional_ref<const ChannelType> GetDirectOrElementChannelType()
      const {
    return std::nullopt;
  }

  // Returns true if this type is a struct or transitively contains one through
  // tuple members or array elements.
  virtual bool HasStruct() const;

 protected:
  static std::vector<std::unique_ptr<Type>> CloneSpan(
      absl::Span<const std::unique_ptr<Type>> ts);

  static bool Equal(absl::Span<const std::unique_ptr<Type>> a,
                    absl::Span<const std::unique_ptr<Type>> b);
};

inline std::ostream& operator<<(std::ostream& os, const Type& t) {
  os << t.ToString();
  return os;
}

// Indicates that the deduced entity is a type expression -- as opposed to "an
// expression having type T" this indicates "it was type T itself".
//
// For example, if you do `deduce(u32)` where `u32` is the builtin type
// annotation, it will tell you "this thing is a type" and contain "the type is
// u32".
class MetaType : public Type {
 public:
  explicit MetaType(std::unique_ptr<Type> wrapped)
      : wrapped_(std::move(wrapped)) {}

  ~MetaType() override;

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleMeta(*this);
  }
  bool operator==(const Type& other) const override {
    if (const auto* o = dynamic_cast<const MetaType*>(&other)) {
      return *wrapped() == *o->wrapped();
    }
    return false;
  }
  std::string GetDebugTypeName() const override { return "meta-type"; }

  bool HasEnum() const override { return wrapped_->HasEnum(); }
  bool HasToken() const override { return wrapped_->HasToken(); }
  bool IsAggregate() const override { return wrapped_->IsAggregate(); }
  std::vector<TypeDim> GetAllDims() const override {
    return wrapped_->GetAllDims();
  }
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;

  std::unique_ptr<Type> CloneToUnique() const override {
    return std::make_unique<MetaType>(wrapped_->CloneToUnique());
  }

  const std::unique_ptr<Type>& wrapped() const { return wrapped_; }
  std::unique_ptr<Type>& wrapped() { return wrapped_; }

  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override {
    return absl::StrCat(
        "typeof(", wrapped_->ToStringInternal(fully_qualify, file_table), ")");
  }

 private:
  std::unique_ptr<Type> wrapped_;
};

// Represents the type of a token value.
//
// Tokens are *existential values* used for establishing dataflow dependencies
// for sequence-sensitive operations.
//
// Currently the token type is effectively a singleton-behaving value like nil,
// it cannot be distinguished or parameterized in any way from other token type
// instances (unless you compare by pointer, of course, which is an
// implementation detail and not part of the Type API).
class TokenType : public Type {
 public:
  ~TokenType() override;

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleToken(*this);
  }
  bool operator==(const Type& other) const override { return other.IsToken(); }
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable*) const override {
    return "token";
  }
  std::vector<TypeDim> GetAllDims() const override { return {}; }
  absl::StatusOr<TypeDim> GetTotalBitCount() const override {
    return TypeDim(InterpValue::MakeU32(0));
  }
  std::string GetDebugTypeName() const override { return "token"; }

  bool HasEnum() const override { return false; }
  bool HasToken() const override { return true; }
  bool IsAggregate() const override { return false; }

  std::unique_ptr<Type> CloneToUnique() const override {
    return std::make_unique<TokenType>();
  }
};

// Base class for the type of a struct or a new-style proc that is formatted
// like a struct.
class StructTypeBase : public Type {
 public:
  static std::string GetDebugName() { return "StructTypeBase"; }

  // Note: members must correspond to struct_def's members (same length and
  // order).
  StructTypeBase(std::vector<std::unique_ptr<Type>> members,
                 const StructDefBase& struct_def_base,
                 absl::flat_hash_map<std::string, TypeDim>
                     nominal_type_dims_by_identifier);

  bool operator==(const Type& other) const override;
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;
  std::string GetDebugTypeName() const override { return "struct"; }

  bool HasEnum() const override;
  bool HasToken() const override;
  bool IsAggregate() const override { return true; }

  std::optional<int64_t> IndexOf(const Type& e) const {
    for (int64_t i = 0; i < size(); ++i) {
      if (&GetMemberType(i) == &e) {
        return i;
      }
    }
    return std::nullopt;
  }

  // For user-level error reporting, we also note the name of the struct
  // definition if one is available.
  std::string ToErrorString() const override;

  // Returns an InvalidArgument error status if this TupleType does not have
  // named members.
  absl::StatusOr<std::vector<std::string>> GetMemberNames() const;

  std::string_view GetMemberName(int64_t i) const {
    return struct_def_base_.GetMemberName(i);
  }

  const Type& GetMemberType(int64_t i) const { return *members_.at(i); }

  // Returns the index of the member with name "name" -- returns a NotFound
  // error if the member is not found (i.e. it is generally expected that the
  // caller knows the name is present), and an InvalidArgument error status if
  // this TupleType does not have named members.
  absl::StatusOr<int64_t> GetMemberIndex(std::string_view name) const;

  absl::optional_ref<const Type> GetMemberTypeByName(
      std::string_view target) const;

  // The values of any parametrics that were explicitly specified in
  // instantiating this type. For example, on instantiating the type
  // `Foo<M:u32, N:u32 = {M + M}>` with the type argument `5` for `M`, there
  // would be one nominal type dim encapsulating the value `5`. A `StructType`
  // object representing the abstract `Foo`, with nothing bound to `M` or `N`,
  // would have empty nominal type dims. Either of those would have equivalent
  // `nominal_type()` results, because `StructDef` is always the abstract
  // struct.
  absl::flat_hash_map<std::string, TypeDim> nominal_type_dims_by_identifier()
      const;

  // Complete resolved declaration bindings, including bindings which do not
  // occur in any member type.
  const absl::flat_hash_map<std::string, InterpValue>& nominal_type_bindings()
      const {
    return nominal_type_bindings_;
  }
  // Installs all resolved formal bindings before caching a concrete nominal
  // type.
  void SetNominalTypeBindings(
      absl::flat_hash_map<std::string, InterpValue> bindings) {
    for (const std::string& name : explicit_nominal_type_dim_names_) {
      CHECK(bindings.contains(name));
    }
    nominal_type_bindings_ = std::move(bindings);
  }

  bool HasNamedMember(std::string_view target) const;

  int64_t size() const { return members_.size(); }

  const std::vector<std::unique_ptr<Type>>& members() const { return members_; }

  const StructDefBase& struct_def_base() const { return struct_def_base_; }

 private:
  std::vector<std::unique_ptr<Type>> members_;
  const StructDefBase& struct_def_base_;
  // Explicit-argument provenance is independent of the resolved binding value.
  std::vector<std::string> explicit_nominal_type_dim_names_;
  absl::flat_hash_map<std::string, InterpValue> nominal_type_bindings_;
};

// Represents a struct type -- these are similar in spirit to "tuples with named
// fields", but they also identify the nominal struct that they correspond to --
// things like type comparisons
class StructType : public StructTypeBase {
 public:
  static std::string GetDebugName() { return "StructType"; }

  StructType(std::vector<std::unique_ptr<Type>> members,
             const StructDef& struct_def,
             absl::flat_hash_map<std::string, TypeDim>
                 nominal_type_dims_by_identifier = {})
      : StructTypeBase(std::move(members), struct_def,
                       std::move(nominal_type_dims_by_identifier)) {}

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleStruct(*this);
  }

  std::unique_ptr<Type> CloneToUnique() const override {
    auto result =
        std::make_unique<StructType>(CloneSpan(members()), nominal_type(),
                                     nominal_type_dims_by_identifier());
    result->SetNominalTypeBindings(nominal_type_bindings());
    return result;
  }

  const StructDef& nominal_type() const {
    return *dynamic_cast<const StructDef*>(&struct_def_base());
  }

  std::string ToInlayHintString() const override {
    return nominal_type().identifier();
  }
};

// Represents a proc that is formatted like a struct and may contain members
// that are instances of procs (hence the need for a type class). There is no
// counterpart for original style procs.
class ProcType : public StructTypeBase {
 public:
  ProcType(std::vector<std::unique_ptr<Type>> members,
           const ProcDef& struct_def,
           absl::flat_hash_map<std::string, TypeDim>
               nominal_type_dims_by_identifier = {})
      : StructTypeBase(std::move(members), struct_def,
                       std::move(nominal_type_dims_by_identifier)) {}

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleProc(*this);
  }

  std::unique_ptr<Type> CloneToUnique() const override {
    auto result =
        std::make_unique<ProcType>(CloneSpan(members()), nominal_type(),
                                   nominal_type_dims_by_identifier());
    result->SetNominalTypeBindings(nominal_type_bindings());
    return result;
  }

  const ProcDef& nominal_type() const {
    return *dynamic_cast<const ProcDef*>(&struct_def_base());
  }

  std::string ToInlayHintString() const override {
    return nominal_type().identifier();
  }
};

// Represents a tuple type. Tuples have unnamed members.
class TupleType : public Type {
 public:
  static std::unique_ptr<TupleType> Create2(std::unique_ptr<Type> t0,
                                            std::unique_ptr<Type> t1) {
    std::vector<std::unique_ptr<Type>> members;
    members.push_back(std::move(t0));
    members.push_back(std::move(t1));
    return std::make_unique<TupleType>(std::move(members));
  }
  static std::unique_ptr<TupleType> Create3(std::unique_ptr<Type> t0,
                                            std::unique_ptr<Type> t1,
                                            std::unique_ptr<Type> t2) {
    std::vector<std::unique_ptr<Type>> members;
    members.push_back(std::move(t0));
    members.push_back(std::move(t1));
    members.push_back(std::move(t2));
    return std::make_unique<TupleType>(std::move(members));
  }

  explicit TupleType(std::vector<std::unique_ptr<Type>> members);

  std::string ToInlayHintString() const override;

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleTuple(*this);
  }

  bool operator==(const Type& other) const override;
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;
  std::string GetDebugTypeName() const override { return "tuple"; }

  bool HasEnum() const override;
  bool HasToken() const override;

  // Note: we treat nil as a non-aggregate because we often use it in a context
  // where we want to say "void" similar to a scalar.
  bool IsAggregate() const override { return !empty(); }

  std::optional<int64_t> IndexOf(const Type& e) const {
    for (int64_t i = 0; i < size(); ++i) {
      if (&GetMemberType(i) == &e) {
        return i;
      }
    }
    return std::nullopt;
  }

  std::unique_ptr<Type> CloneToUnique() const override;

  bool empty() const;
  int64_t size() const;

  bool CompatibleWith(const TupleType& other) const;

  Type& GetMemberType(int64_t i) { return *members_.at(i); }
  const Type& GetMemberType(int64_t i) const { return *members_.at(i); }
  const std::vector<std::unique_ptr<Type>>& members() const { return members_; }

  bool HasStruct() const override;

 private:
  std::vector<std::unique_ptr<Type>> members_;
};

// Represents an array type, with an element type and size.
//
// These will nest in the case of multidimensional arrays.
class ArrayType : public Type {
 public:
  struct InnerMostElementType {
    const Type& element_type;
    const ArrayType& array_type;
    bool all_dims_known;
  };
  static std::string GetDebugName() { return "ArrayType"; }

  ArrayType(std::unique_ptr<Type> element_type, const TypeDim& size);

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleArray(*this);
  }

  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;
  bool HasEnum() const override { return element_type_->HasEnum(); }
  bool HasToken() const override { return element_type_->HasToken(); }
  bool IsAggregate() const override { return true; }

  std::string ToInlayHintString() const override;

  bool operator==(const Type& other) const override;

  std::string GetDebugTypeName() const override { return "array"; }
  std::unique_ptr<Type> CloneToUnique() const override {
    return std::make_unique<ArrayType>(element_type_->CloneToUnique(),
                                       size_.Clone());
  }
  InnerMostElementType GetInnermostElementType() const;

  const Type& element_type() const { return *element_type_; }
  const TypeDim& size() const { return size_; }

  absl::optional_ref<const ChannelType> GetDirectOrElementChannelType()
      const override {
    ArrayType::InnerMostElementType innermost_element_type =
        GetInnermostElementType();
    if (innermost_element_type.element_type.IsChannel()) {
      return innermost_element_type.element_type.AsChannel();
    }
    return std::nullopt;
  }

  // Returns the number of dimensions (i.e., nested ArrayTypes)
  // within this ArrayType. This is in contrast to GetAllDims
  // which is for parametric dimensions, e.g., the N in uN[N]
  int ArrayDimensions() const;

  bool HasStruct() const override;

 private:
  std::unique_ptr<Type> element_type_;
  TypeDim size_;
};

// Represents an enum type.
class EnumType : public Type {
 public:
  EnumType(const EnumDef& enum_def, TypeDim bit_count, bool is_signed,
           const std::vector<InterpValue>& members)
      : enum_def_(enum_def),
        size_(std::move(bit_count)),
        is_signed_(is_signed),
        members_(members) {}

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleEnum(*this);
  }

  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::vector<TypeDim> GetAllDims() const override;
  bool HasEnum() const override { return true; }
  bool HasToken() const override { return false; }
  bool IsAggregate() const override { return false; }
  std::string GetDebugTypeName() const override { return "enum"; }
  absl::StatusOr<TypeDim> GetTotalBitCount() const override {
    return size_.Clone();
  }
  bool operator==(const Type& other) const override {
    if (auto* o = dynamic_cast<const EnumType*>(&other)) {
      return &enum_def_ == &o->enum_def_ && size_ == o->size_ &&
             is_signed_ == o->is_signed_;
    }
    return false;
  }
  std::unique_ptr<Type> CloneToUnique() const override {
    return std::make_unique<EnumType>(enum_def_, size_.Clone(), is_signed_,
                                      members_);
  }

  const EnumDef& nominal_type() const { return enum_def_; }
  const TypeDim& size() const { return size_; }
  const std::vector<InterpValue>& members() const { return members_; }

  bool is_signed() const { return is_signed_; }

 private:
  const EnumDef& enum_def_;           // Definition AST node.
  TypeDim size_;                      // Underlying size in bits.
  bool is_signed_;                    // Signedness of the underlying bits type.
  std::vector<InterpValue> members_;  // Member values of the enum.
};

// Represents one constructor inside a fully typed `SumType`.
//
// The payload shape is part of the typed value itself, so callers construct
// unit/tuple/struct variants through the matching named factory instead of
// providing an unchecked parallel payload vector. The containing `SumType`
// keeps these variants in canonical `SumDef` order, so variant position
// remains the source of truth for tag numbering and payload-slot layout.
class SumTypeVariant {
  struct TuplePayload {
    std::vector<std::unique_ptr<Type>> members;
  };

  struct StructPayload {
    std::vector<std::unique_ptr<Type>> members;
  };

  using Payload = std::variant<std::monostate, TuplePayload, StructPayload>;

 public:
  static SumTypeVariant MakeUnit(const SumVariant& variant);
  static SumTypeVariant MakeTuple(
      const SumVariant& variant,
      std::vector<std::unique_ptr<Type>> payload_members);
  static SumTypeVariant MakeStruct(
      const SumVariant& variant,
      std::vector<std::unique_ptr<Type>> payload_members);

  SumTypeVariant(const SumTypeVariant&) = delete;
  SumTypeVariant& operator=(const SumTypeVariant&) = delete;
  SumTypeVariant(SumTypeVariant&&) = default;
  SumTypeVariant& operator=(SumTypeVariant&&) = delete;

  bool operator==(const SumTypeVariant& other) const;
  SumTypeVariant Clone() const;

  bool is_unit() const {
    return std::holds_alternative<std::monostate>(payload_);
  }
  bool is_tuple() const {
    return std::holds_alternative<TuplePayload>(payload_);
  }
  bool is_struct() const {
    return std::holds_alternative<StructPayload>(payload_);
  }

  const SumVariant& variant() const { return variant_; }
  int64_t size() const;

  const Type& GetMemberType(int64_t i) const;

  std::string_view GetMemberName(int64_t i) const {
    CHECK(is_struct());
    return variant_.struct_members().at(i)->name();
  }

  std::vector<TypeDim> GetAllDims() const;
  absl::StatusOr<TypeDim> GetTotalBitCount() const;
  bool HasEnum() const;
  bool HasToken() const;

 private:
  SumTypeVariant(const SumVariant& variant, Payload payload);

  absl::Span<const std::unique_ptr<Type>> payload_members() const;

  const SumVariant& variant_;
  Payload payload_;
};

// Represents a semantic sum after typechecking.
//
// `variants()` is stored in the same order as the defining `SumDef`. That order
// determines the dense storage tag, flattened payload-slot layout, and the
// behavior of positional consumers such as equality, formatting, and
// serialization. Source-level discriminants are separate from storage tags.
//
// Storage contains one tag followed by the payload slots for every variant,
// including inactive variants. Consequently, `A(u8) | B(u16)` uses 25 bits:
// one tag bit plus both the eight-bit and sixteen-bit payload slots. The tag
// always occupies at least one bit, including for sums with zero or one
// variant.
class SumType : public Type {
 public:
  // `variants` must be in the same declaration order as `sum_def.variants()`.
  // `SumType` uses the vector order exactly as supplied when deriving tag
  // numbering and payload-slot layout.
  SumType(const SumDef& sum_def, std::vector<SumTypeVariant> variants)
      : sum_def_(sum_def), variants_(std::move(variants)) {
    CHECK_EQ(variants_.size(), sum_def_.variants().size());
    for (int64_t i = 0; i < variants_.size(); ++i) {
      CHECK_EQ(&variants_[i].variant(), sum_def_.variants()[i]);
    }
  }

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleSum(*this);
  }

  bool operator==(const Type& other) const override;
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::string ToErrorString() const override;
  std::string ToInlayHintString() const override {
    return nominal_type().identifier();
  }

  bool HasEnum() const override;
  bool HasToken() const override;
  bool IsAggregate() const override { return true; }

  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;
  std::string GetDebugTypeName() const override { return "sum"; }
  std::unique_ptr<Type> CloneToUnique() const override;

  const SumDef& nominal_type() const { return sum_def_; }
  const std::vector<SumTypeVariant>& variants() const { return variants_; }

  int64_t variant_count() const { return variants_.size(); }
  // Returns the dense storage-tag width, not the source discriminant width.
  TypeDim storage_tag_bit_count() const;

 private:
  const SumDef& sum_def_;
  std::vector<SumTypeVariant> variants_;
};

// This represents the type of annotations like:
//    bits
//    uN
//    sN
//    xN
//
// Note that the last one has parametric signedness.
class BitsConstructorType : public Type {
 public:
  explicit BitsConstructorType(TypeDim is_signed);

  ~BitsConstructorType() override;

  absl::Status Accept(TypeVisitor& v) const override;

  bool operator==(const Type& other) const override;
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::string GetDebugTypeName() const override;
  bool HasEnum() const override;
  bool HasToken() const override;
  bool IsAggregate() const override { return false; }

  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;
  std::unique_ptr<Type> CloneToUnique() const override;

  const TypeDim& is_signed() const { return is_signed_; }

 private:
  TypeDim is_signed_;
};

// Represents an existential type for a given module's identity. This
// representation allows us to place the type of a module-reference AST node
// into the type information mapping.
class ModuleType : public Type {
 public:
  explicit ModuleType(const Module& module) : module_(module) {}
  ~ModuleType() override;

  absl::Status Accept(TypeVisitor& v) const override;

  bool operator==(const Type& other) const override {
    if (auto* o = dynamic_cast<const ModuleType*>(&other)) {
      return &module_ == &o->module_;
    }
    return false;
  }

  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;

  bool HasEnum() const override { return false; }
  bool HasToken() const override { return false; }
  bool IsAggregate() const override { return false; }

  std::string GetDebugTypeName() const override { return "module"; }

  std::vector<TypeDim> GetAllDims() const override { return {}; }
  absl::StatusOr<TypeDim> GetTotalBitCount() const override {
    return absl::InvalidArgumentError("Module types have no size");
  }

  std::unique_ptr<Type> CloneToUnique() const override {
    return std::make_unique<ModuleType>(module_);
  }

  const Module& module() const { return module_; }

 private:
  const Module& module_;
};

// Represents a bits type (either signed or unsigned).
//
// Signedness is given by `is_signed()` and is always literal -- the type that
// can make the signedness parametric is given in `BitsConstructorType`.
//
// Note that there are related helpers IsUBits() and IsSBits() for concisely
// testing whether a `Type` is an unsigned or signed BitsType,
// respectively.
class BitsType : public Type {
 public:
  static std::string GetDebugName() { return "BitsType"; }

  static std::unique_ptr<BitsType> MakeU64() {
    return std::make_unique<BitsType>(false, 64);
  }
  static std::unique_ptr<BitsType> MakeU32() {
    return std::make_unique<BitsType>(false, 32);
  }
  static std::unique_ptr<BitsType> MakeS32() {
    return std::make_unique<BitsType>(true, 32);
  }
  static std::unique_ptr<BitsType> MakeU8() {
    return std::make_unique<BitsType>(false, 8);
  }
  static std::unique_ptr<BitsType> MakeU1() {
    return std::make_unique<BitsType>(false, 1);
  }

  BitsType(bool is_signed, int64_t size);

  BitsType(bool is_signed, TypeDim size);

  ~BitsType() override = default;

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleBits(*this);
  }

  bool operator==(const Type& other) const override;
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::string GetDebugTypeName() const override;
  bool HasEnum() const override { return false; }
  bool HasToken() const override { return false; }
  bool IsAggregate() const override { return false; }

  std::unique_ptr<BitsType> ToUBits() const;

  // Returns whether this bits type is a signed type.
  bool is_signed() const { return is_signed_; }

  // Returns the dize (dimension) for this bits type.
  const TypeDim& size() const { return size_; }

  std::vector<TypeDim> GetAllDims() const override {
    std::vector<TypeDim> result;
    result.push_back(size_.Clone());
    return result;
  }
  absl::StatusOr<TypeDim> GetTotalBitCount() const override {
    return size_.Clone();
  }
  std::unique_ptr<Type> CloneToUnique() const override {
    return std::make_unique<BitsType>(is_signed_, size_.Clone());
  }

 private:
  bool is_signed_;
  TypeDim size_;
};

// Represents a function type with params and a return type.
class FunctionType : public Type {
 public:
  static std::string GetDebugName() { return "FunctionType"; }

  FunctionType(std::vector<std::unique_ptr<Type>> params,
               std::unique_ptr<Type> return_type)
      : params_(std::move(params)), return_type_(std::move(return_type)) {
    CHECK(!return_type_->IsMeta());
  }

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleFunction(*this);
  }
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::string GetDebugTypeName() const override { return "function"; }
  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;

  bool operator==(const Type& other) const override;

  // Accessor for owned parameter (formal argument) type vector.
  const std::vector<std::unique_ptr<Type>>& params() const { return params_; }

  // Returns a (new value) vector of pointers to parameter types owned by this
  // FunctionType.
  std::vector<const Type*> GetParams() const;

  // Number of parameters (formal arguments) to this function.
  int64_t GetParamCount() const { return params_.size(); }

  bool HasEnum() const override {
    auto has_enum = [](const auto& param) { return param->HasEnum(); };
    return absl::c_any_of(params_, has_enum) || return_type_->HasEnum();
  }
  bool HasToken() const override {
    auto has_token = [](const auto& param) { return param->HasToken(); };
    return absl::c_any_of(params_, has_token) || return_type_->HasToken();
  }
  bool IsAggregate() const override { return true; }

  // Return type of the function.
  const Type& return_type() const { return *return_type_; }

  std::unique_ptr<Type> CloneToUnique() const override {
    std::vector<std::unique_ptr<Type>> params;
    params.reserve(params_.size());
    for (const auto& item : params_) {
      params.push_back(item->CloneToUnique());
    }
    return std::make_unique<FunctionType>(std::move(params),
                                          return_type_->CloneToUnique());
  }

 private:
  std::vector<std::unique_ptr<Type>> params_;
  std::unique_ptr<Type> return_type_;
};

// Represents the type of a channel (half-duplex), which effectively just wraps
// its payload type and has an associated direction.
//
// Attrs:
//  payload_type: The type of the values that flow through the channel. Note
//    that this cannot be a metatype (checked on construction).
class ChannelType : public Type {
 public:
  ChannelType(std::unique_ptr<Type> payload_type, ChannelDirection direction);

  absl::Status Accept(TypeVisitor& v) const override {
    return v.HandleChannel(*this);
  }
  std::string ToStringInternal(FullyQualify fully_qualify,
                               const FileTable* file_table) const override;
  std::string GetDebugTypeName() const override { return "channel"; }
  std::vector<TypeDim> GetAllDims() const override;
  absl::StatusOr<TypeDim> GetTotalBitCount() const override;
  bool operator==(const Type& other) const override;
  bool HasEnum() const override;
  bool HasToken() const override;
  bool IsAggregate() const override { return true; }
  std::unique_ptr<Type> CloneToUnique() const override;

  const Type& payload_type() const { return *payload_type_; }
  ChannelDirection direction() const { return direction_; }

  absl::optional_ref<const ChannelType> GetDirectOrElementChannelType()
      const override {
    return *this;
  }

 private:
  std::unique_ptr<Type> payload_type_;
  ChannelDirection direction_;
};

// Returns the channel direction of `type` if it is channel-like: a
// `ChannelType`, a `Source`/`Sink` io object, or a (nested) array of either.
std::optional<ChannelDirection> GetChannelLikeDirection(const Type& type);

// Helper for the case where we have a derived (i.e. non-abstract) Type,
// and want the clone to also be a unique_ptr of the derived type.
//
// Note: we explicitly instantiate it so we get better type error messages than
// exposing the parametric version directly to callers.
template <typename T>
inline std::unique_ptr<T> CloneToUniqueInternal(const T& type) {
  static_assert(std::is_base_of_v<Type, T>);
  std::unique_ptr<Type> cloned = type.CloneToUnique();
  return absl::WrapUnique<T>(dynamic_cast<T*>(cloned.release()));
}
inline std::unique_ptr<BitsType> CloneToUnique(const BitsType& type) {
  return CloneToUniqueInternal(type);
}
inline std::unique_ptr<TupleType> CloneToUnique(const TupleType& type) {
  return CloneToUniqueInternal(type);
}
inline std::unique_ptr<StructType> CloneToUnique(const StructType& type) {
  return CloneToUniqueInternal(type);
}
inline std::unique_ptr<FunctionType> CloneToUnique(const FunctionType& type) {
  return CloneToUniqueInternal(type);
}

// As above, but works on a vector of Type unique pointers.
inline std::vector<std::unique_ptr<Type>> CloneToUnique(
    absl::Span<const std::unique_ptr<Type>> types) {
  std::vector<std::unique_ptr<Type>> result;
  for (const auto& item : types) {
    result.push_back(item->CloneToUnique());
  }
  return result;
}

// As above, but works on a vector of Type unique pointers.
inline std::vector<std::unique_ptr<Type>> CloneToUnique(
    absl::Span<const Type* const> types) {
  std::vector<std::unique_ptr<Type>> result;
  for (const auto* item : types) {
    result.push_back(item->CloneToUnique());
  }
  return result;
}

inline bool IsBitsConstructor(const Type& t) {
  return dynamic_cast<const BitsConstructorType*>(&t) != nullptr;
}

// Returns whether `t` is an array that wraps a `BitsConstructorType` as its
// element type -- this indicates it is a value with signedness (from the
// element type) as well as size (from the array dimension).
inline bool IsArrayOfBitsConstructor(
    const Type& t, const BitsConstructorType** elem_type_out = nullptr) {
  if (auto* a = dynamic_cast<const ArrayType*>(&t)) {
    if (auto* bc =
            dynamic_cast<const BitsConstructorType*>(&a->element_type())) {
      if (elem_type_out != nullptr) {
        *elem_type_out = bc;
      }
      return true;
    }
  }
  return false;
}

// This predicate should be used when we want to know if a type is effectively a
// bits type -- this includes either the bits type itself or a sized array of
// bits-constructor type.
bool IsBitsLike(const Type& t);

struct BitsLikeProperties {
  TypeDim is_signed;
  TypeDim size;
};

// Returns true iff both the signedness and size of the `properties` are known
// constants and they indicate that the type is a `u1` AKA `bool`.
bool IsKnownU1(const BitsLikeProperties& properties);

// Returns true iff both the signedness and size of the `properties` are known
// constants and they indicate that the type is a `u32`.
bool IsKnownU32(const BitsLikeProperties& properties);

// Returns a string representation of the BitsLikeProperties that looks similar
// to a corresponding BitsType.
std::string ToTypeString(const BitsLikeProperties& properties);

inline BitsLikeProperties Clone(const BitsLikeProperties& properties) {
  return BitsLikeProperties{.is_signed = properties.is_signed.Clone(),
                            .size = properties.size.Clone()};
}

inline bool operator==(const BitsLikeProperties& a,
                       const BitsLikeProperties& b) {
  return a.is_signed == b.is_signed && a.size == b.size;
}

inline std::ostream& operator<<(std::ostream& os,
                                const BitsLikeProperties& properties) {
  return os << absl::StreamFormat("BitsLikeProperties{is_signed: %s, size: %s}",
                                  properties.is_signed.ToString(),
                                  properties.size.ToString());
}

// Returns ths "bits-like properties" for a given type `t` -- in practice this
// means that the type can either be a true `BitsType` or an instantiated
// `BitsConstructorType` -- from both of these forms we can retrieve information
// on the signedness and bit count.
//
// They are generally type compatible, so testing via this routine should always
// be preferred to dynamic casting.
std::optional<BitsLikeProperties> GetBitsLike(const Type& t);

inline bool IsBitsLikeWithNBitsAndSignedness(const Type& t, bool is_signed,
                                             int64_t size) {
  const TypeDim want = TypeDim::CreateU32(size);
  if (auto* b = dynamic_cast<const BitsType*>(&t)) {
    return b->is_signed() == is_signed && b->size() == want;
  }

  const BitsConstructorType* bc;
  if (IsArrayOfBitsConstructor(t, &bc)) {
    return bc->is_signed() == want &&
           absl::down_cast<const ArrayType&>(t).size() == want;
  }

  return false;
}

inline bool IsU8Array(const Type& t) {
  if (auto* array_type = dynamic_cast<const ArrayType*>(&t);
      array_type != nullptr &&
      IsBitsLikeWithNBitsAndSignedness(array_type->element_type(), false, 8)) {
    return true;
  }
  return false;
}

// Returns whether the given type is a bool (u1).
inline bool IsBool(const Type& t) {
  if (std::optional<BitsLikeProperties> p = GetBitsLike(t)) {
    return IsKnownU1(*p);
  }
  return false;
}

// Returns whether the given type, which should be either a bits or an enum
// type, is signed.
absl::StatusOr<bool> IsSigned(const Type& c);

// Returns whether a type is, or recursively contains, a semantic sum type.
// Formatting validation uses this to reject unsupported nested sum values.
bool TypeContainsSemanticSum(const Type& type);

}  // namespace xls::dslx

#endif  // XLS_DSLX_TYPE_SYSTEM_TYPE_H_
