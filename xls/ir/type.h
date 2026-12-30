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

#ifndef XLS_IR_TYPE_H_
#define XLS_IR_TYPE_H_

#include <cstdint>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/container/linked_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/ir/xls_type.pb.h"

namespace xls {

class BitsType;
class TupleType;
class ArrayType;
class TokenType;
class FunctionType;

enum class TypeKind { kTuple, kBits, kArray, kToken };

std::string TypeKindToString(TypeKind kind);
std::ostream& operator<<(std::ostream& os, TypeKind type_kind);

// Abstract base class for types represented in the IR.
//
// The abstract type base can be checked-downconverted via the As*() methods
// below.
class Type {
 public:
  virtual ~Type() = default;

  // Returns a proto representation of the type.
  virtual TypeProto ToProto() const = 0;

  TypeKind kind() const { return kind_; }

  // Returns true if this type and 'other' represent the same type.
  virtual bool IsEqualTo(const Type* other) const = 0;

  bool IsBits() const { return kind_ == TypeKind::kBits; }
  BitsType* AsBitsOrDie();
  const BitsType* AsBitsOrDie() const;
  absl::StatusOr<BitsType*> AsBits();

  bool IsTuple() const { return kind_ == TypeKind::kTuple; }
  TupleType* AsTupleOrDie();
  const TupleType* AsTupleOrDie() const;

  bool IsArray() const { return kind_ == TypeKind::kArray; }
  ArrayType* AsArrayOrDie();
  const ArrayType* AsArrayOrDie() const;
  absl::StatusOr<ArrayType*> AsArray();

  absl::StatusOr<TupleType*> AsTuple();

  bool IsToken() const { return kind_ == TypeKind::kToken; }
  TokenType* AsTokenOrDie();
  const TokenType* AsTokenOrDie() const;

  // Returns the count of bits required to represent the underlying type; e.g.
  // for tuples this will be the sum of the bit count from all its members, for
  // a "bits" type it will be the count of bits.
  int64_t GetFlatBitCount() const { return bit_count_; }

  // Returns the number of leaf Bits types in this object.
  int64_t leaf_count() const { return leaf_types_.size(); }

  virtual std::string ToString() const = 0;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Type& tpe) {
    absl::Format(&sink, "%s", tpe.ToString());
  }

  absl::Span<Type* const> leaf_types() const { return leaf_types_; }
  Type* leaf_type(int64_t leaf_index) const { return leaf_types_[leaf_index]; }

  absl::Span<const std::vector<int64_t>> tree_index_vectors() const {
    return tree_index_vectors_;
  }
  absl::Span<const int64_t> tree_index(int64_t leaf_index) const {
    return tree_index_vectors_[leaf_index];
  }

  // Find the subtype and first-leaf offset (in the flat `leaf_types` vector)
  // at the given `tree_index`, which is interpreted as a sequence of indices
  // into nested composite types (tuples and arrays).
  std::pair<Type*, int64_t> GetSubtypeAndOffset(
      absl::Span<const int64_t> tree_index);

  // Find the subtype at the given `tree_index`, which is interpreted as a
  // sequence of indices into nested composite types (tuples and arrays).
  Type* GetSubtype(absl::Span<const int64_t> tree_index) {
    return GetSubtypeAndOffset(tree_index).first;
  }

  // Find the offset of the first leaf (in the flat `leaf_types` vector)
  // belonging to the subtype at the given `tree_index`. `tree_index` is
  // interpreted as a sequence of indices into nested composite types (tuples
  // and arrays).
  int64_t GetLinearOffset(absl::Span<const int64_t> tree_index) {
    return GetSubtypeAndOffset(tree_index).second;
  }

 protected:
  explicit Type(TypeKind kind) : kind_(kind) {}

  int64_t bit_count_;

  // Structural metadata pre-populated during subclass construction
  absl::InlinedVector<Type*, 1> leaf_types_;
  absl::InlinedVector<std::vector<int64_t>, 1> tree_index_vectors_;

 private:
  TypeKind kind_;
};

std::ostream& operator<<(std::ostream& os, const Type& type);
std::ostream& operator<<(std::ostream& os, const Type* type);

// Represents a type that is vector of bits with a fixed bit_count().
class BitsType : public Type {
 public:
  explicit BitsType(int64_t bit_count);
  BitsType(const BitsType& other);
  BitsType(BitsType&& other);
  BitsType& operator=(const BitsType& other);
  BitsType& operator=(BitsType&& other);
  ~BitsType() override = default;
  int64_t bit_count() const { return bit_count_; }

  TypeProto ToProto() const override;
  bool IsEqualTo(const Type* other) const override;

  // Returns a string like "bits[32]".
  std::string ToString() const override;
};

// Represents a type that is a tuple (of values of other potentially different
// types).
//
// Note that tuples can be empty.
class TupleType : public Type {
 public:
  explicit TupleType(absl::Span<Type* const> members);
  ~TupleType() override = default;
  std::string ToString() const override;

  TypeProto ToProto() const override;
  bool IsEqualTo(const Type* other) const override;

  // Returns the number of elements of the tuple.
  int64_t size() const { return members_.size(); }

  // Returns the type of the given element.
  Type* element_type(int64_t index) const { return members_.at(index); }

  // Returns the element types of the tuple.
  absl::Span<Type* const> element_types() const { return members_; }

  absl::Span<const int64_t> member_leaf_offsets() const {
    return member_leaf_offsets_;
  }
  int64_t member_leaf_offset(int64_t index) const {
    return member_leaf_offsets_[index];
  }

 private:
  std::vector<Type*> members_;
  std::vector<int64_t> member_leaf_offsets_;
};

// Represents a type that is a one-dimensional array of identical types.
//
// Note that arrays can be empty.
class ArrayType : public Type {
 public:
  explicit ArrayType(int64_t size, Type* element_type);
  ~ArrayType() override = default;
  std::string ToString() const override;

  TypeProto ToProto() const override;
  bool IsEqualTo(const Type* other) const override;

  Type* element_type() const { return element_type_; }
  int64_t size() const { return size_; }
  bool empty() const { return size_ == 0; }

 private:
  int64_t size_;
  Type* element_type_;
};

// Represents a token type used for ordering channel accesses.
class TokenType : public Type {
 public:
  explicit TokenType();
  TokenType(const TokenType& other);
  TokenType(TokenType&& other);
  TokenType& operator=(const TokenType& other);
  TokenType& operator=(TokenType&& other);
  ~TokenType() override = default;
  std::string ToString() const override;

  TypeProto ToProto() const override;
  bool IsEqualTo(const Type* other) const override;
};

// Represents a type that is a function with parameters and return type.
class FunctionType {
 public:
  explicit FunctionType(absl::Span<Type* const> parameters, Type* return_type)
      : parameters_(parameters.begin(), parameters.end()),
        return_type_(return_type) {}
  ~FunctionType() = default;
  std::string ToString() const;

  FunctionTypeProto ToProto() const;
  bool IsEqualTo(const FunctionType* other) const;

  int64_t parameter_count() const { return parameters_.size(); }
  absl::Span<Type* const> parameters() const { return parameters_; }
  Type* parameter_type(int64_t i) const { return parameters_.at(i); }
  Type* return_type() const { return return_type_; }

 private:
  std::vector<Type*> parameters_;
  Type* return_type_;
};

// Represents a type that is an instantiation with input and output ports.
//
// Note that input and output types are stored in linked_hash_maps to preserve
// port order; we sometimes iterate over these maps.
class InstantiationType {
 public:
  explicit InstantiationType(
      absl::linked_hash_map<std::string, Type*> input_types,
      absl::linked_hash_map<std::string, Type*> output_types)
      : input_types_(std::move(input_types)),
        output_types_(std::move(output_types)) {}

  InstantiationType(const InstantiationType&) = default;
  InstantiationType(InstantiationType&&) = default;
  InstantiationType& operator=(const InstantiationType&) = default;
  InstantiationType& operator=(InstantiationType&&) = default;

  absl::StatusOr<Type*> GetInputPortType(std::string_view name) const;
  absl::StatusOr<Type*> GetOutputPortType(std::string_view name) const;

  const absl::linked_hash_map<std::string, Type*>& input_types() const {
    return input_types_;
  }
  const absl::linked_hash_map<std::string, Type*>& output_types() const {
    return output_types_;
  }

  bool operator==(const InstantiationType& o) const {
    return input_types_ == o.input_types_ && output_types_ == o.output_types_;
  }
  bool operator!=(const InstantiationType& it) const { return !(*this == it); }

  std::string ToString() const {
    std::vector<std::string> inputs;
    for (const auto& [name, type] : input_types_) {
      inputs.push_back(absl::StrCat(name, ": ", type->ToString()));
    }
    std::vector<std::string> outputs;
    for (const auto& [name, type] : output_types_) {
      outputs.push_back(absl::StrCat(name, ": ", type->ToString()));
    }
    return absl::StrFormat("InstantiationType(inputs=[%s], outputs=[%s])",
                           absl::StrJoin(inputs, ", "),
                           absl::StrJoin(outputs, ", "));
  }

 private:
  absl::linked_hash_map<std::string, Type*> input_types_;
  absl::linked_hash_map<std::string, Type*> output_types_;
};

// -- Inlines

inline const BitsType* Type::AsBitsOrDie() const {
  CHECK_EQ(kind(), TypeKind::kBits) << ToString();
  return absl::down_cast<const BitsType*>(this);
}

inline BitsType* Type::AsBitsOrDie() {
  CHECK_EQ(kind(), TypeKind::kBits) << ToString();
  return absl::down_cast<BitsType*>(this);
}

inline const TupleType* Type::AsTupleOrDie() const {
  CHECK_EQ(kind(), TypeKind::kTuple);
  return absl::down_cast<const TupleType*>(this);
}

inline TupleType* Type::AsTupleOrDie() {
  CHECK_EQ(kind(), TypeKind::kTuple);
  return absl::down_cast<TupleType*>(this);
}

inline const ArrayType* Type::AsArrayOrDie() const {
  CHECK_EQ(kind(), TypeKind::kArray);
  return absl::down_cast<const ArrayType*>(this);
}

inline ArrayType* Type::AsArrayOrDie() {
  CHECK_EQ(kind(), TypeKind::kArray);
  return absl::down_cast<ArrayType*>(this);
}

inline const TokenType* Type::AsTokenOrDie() const {
  CHECK_EQ(kind(), TypeKind::kToken);
  return absl::down_cast<const TokenType*>(this);
}

inline TokenType* Type::AsTokenOrDie() {
  CHECK_EQ(kind(), TypeKind::kToken);
  return absl::down_cast<TokenType*>(this);
}

// Returns type of the nested element inside of "type_to_index" resulting from
// indexing that type with an index containing "index_size" elements. As a
// degenerate case, "type_to_index" need not be an array type if "index_size" is
// zero. In this case, indexing is the identity operation.
//
// Examples:
//   GetIndexedElementType(bits[32][3][4][5], 0)
//     => bits[32][3][4][5]
//   GetIndexedElementType(bits[32][3][4][5], 2)
//     => bits[32][3]
//   GetIndexedElementType(bits[32][3][4][5], 3)
//     => bits[32]
//   GetIndexedElementType(bits[42], 0)
//     => bits[42]
absl::StatusOr<Type*> GetIndexedElementType(Type* type_to_index,
                                            int64_t index_size);

// Returns the number of array dimensions of the given type. A non-array type is
// considered to have zero array dimensions.
//
// Examples:
//   GetArrayDimensionCount(bits[32]) => 0
//   GetArrayDimensionCount((bits[32], bits[111])) => 0
//   GetArrayDimensionCount(bits[8][9]) => 1
//   GetArrayDimensionCount(bits[8][9][10]) => 2
//   GetArrayDimensionCount((bits[8][10], token)[42]) => 1
int64_t GetArrayDimensionCount(Type* type);

// Returns true if the given type is a token type or has a token type as a
// subelement.
bool TypeHasToken(Type* type);

// Validates that an ArrayType with the given `size` and `element_type` can be
// constructed without negative size, int64_t flat-bit-count overflow, or leaf
// count exceeding container limits.
absl::Status ValidateArrayTypeLimits(int64_t size, const Type* element_type);

// Validates that a TupleType with the given `element_types` can be constructed
// without int64_t flat-bit-count overflow or leaf count exceeding container
// limits.
absl::Status ValidateTupleTypeLimits(absl::Span<Type* const> element_types);

}  // namespace xls

#endif  // XLS_IR_TYPE_H_
