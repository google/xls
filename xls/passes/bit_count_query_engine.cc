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

#include "xls/passes/bit_count_query_engine.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "cppitertools/zip.hpp"
#include "xls/common/math_util.h"
#include "xls/common/source_location.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/interval_ops.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/dataflow_visitor.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/stateless_query_engine.h"

namespace xls {

namespace {
using LeadingBitsTree = LeafTypeTree<internal::LeadingBits>;
class BitCountVisitor : public DataflowVisitor<internal::LeadingBits> {
 public:
  absl::Status InjectValue(Node* node, const LeadingBitsTree* value) {
    if (value == nullptr) {
      return DefaultHandler(node);
    }
    return SetValue(node, value->AsView());
  }

  absl::Status DefaultHandler(Node* node) override {
    XLS_ASSIGN_OR_RETURN(
        LeadingBitsTree unknown,
        LeadingBitsTree::CreateFromFunction(
            node->GetType(),
            [](Type* leaf_type) -> absl::StatusOr<internal::LeadingBits> {
              if (leaf_type->IsBits() && leaf_type->GetFlatBitCount() != 0) {
                return internal::LeadingBits::Unconstrained();
              }
              // Invalid bit-count since non-bits leaf type.
              return internal::LeadingBits::ZeroSize();
            }));
    return SetValue(node, std::move(unknown));
  }

  absl::Status HandleLiteral(Literal* lit) override {
    XLS_ASSIGN_OR_RETURN(LeafTypeTree<Value> ltt,
                         ValueToLeafTypeTree(lit->value(), lit->GetType()));
    LeafTypeTree<internal::LeadingBits> res =
        leaf_type_tree::Map<internal::LeadingBits, Value>(
            ltt.AsView(), [](const Value& v) -> internal::LeadingBits {
              if (!v.IsBits() || v.bits().bit_count() == 0) {
                return internal::LeadingBits::ZeroSize();
              }
              int64_t leading_zeros = v.bits().CountLeadingZeros();
              if (leading_zeros != 0) {
                return internal::LeadingBits::KnownZeros(leading_zeros);
              }
              return internal::LeadingBits::KnownOnes(
                  v.bits().CountLeadingOnes());
            });
    return SetValue(lit, std::move(res));
  }

  absl::Status HandleSignExtend(ExtendOp* sign_ext) override {
    Node* input = sign_ext->operand(0);
    internal::LeadingBits input_cnt = GetValue(input).Get({});
    return SetSingleValue(
        sign_ext,
        input_cnt.ExtendBy(sign_ext->new_bit_count() - input->BitCountOrDie()));
  }

  absl::Status HandleZeroExtend(ExtendOp* zero_ext) override {
    Node* input = zero_ext->operand(0);
    internal::LeadingBits input_cnt = GetValue(input).Get({});
    int64_t extend_by = zero_ext->new_bit_count() - input->BitCountOrDie();
    if (extend_by == 0) {
      return SetSingleValue(zero_ext, input_cnt);
    }
    return SetSingleValue(zero_ext, internal::LeadingBits::KnownZeros(
                                        input_cnt.leading_zeros() + extend_by));
  }

  absl::Status HandleConcat(Concat* concat) override {
    Node* zero_op = nullptr;
    int64_t start = 0;
    for (start = 0; start < concat->operand_count(); ++start) {
      if (concat->operand(start)->BitCountOrDie() != 0) {
        zero_op = concat->operand(start);
        break;
      }
    }
    if (start == concat->operand_count()) {
      return SetSingleValue(concat, internal::LeadingBits::ZeroSize());
    }

    internal::LeadingBits cnts = GetValue(zero_op).Get({});
    if (cnts.leading_signs() == zero_op->BitCountOrDie()) {
      // The MSB are either all ones or all zeros so we can get bits from the
      // later ones.
      bool known_zero = cnts.leading_zeros() != 0;
      bool known_one = cnts.leading_ones() != 0;
      for (int64_t i = start + 1; i < concat->operand_count(); ++i) {
        Node* op = concat->operand(i);
        if (op->BitCountOrDie() == 0) {
          continue;
        }
        internal::LeadingBits last_cnt = GetValue(op).Get({});
        if ((last_cnt.leading_zeros() != 0 && known_zero) ||
            (last_cnt.leading_ones() != 0 && known_one) ||
            (!known_zero && !known_one && concat->operand(i) == zero_op)) {
          cnts = cnts.ExtendBy(last_cnt.leading_signs());
        } else {
          break;
        }
        if (last_cnt.leading_signs() != op->BitCountOrDie()) {
          break;
        }
      }
    }
    return SetSingleValue(concat, cnts);
  }

  // Z3 correctness proof in bit_count_query_engine_proofs_z3.py
  absl::Status HandleNeg(UnOp* neg) override {
    if (neg->BitCountOrDie() == 0) {
      return SetSingleValue(neg, internal::LeadingBits::ZeroSize());
    }
    Node* input = neg->operand(0);
    internal::LeadingBits cnts = GetValue(input).Get({});
    // Since 0 map to themselves only sign-bits stay the same unless
    // the value is exactly either 0. NB For int-min we could also stay the same
    // but we aren't able to recognize that.
    bool is_zero = cnts.leading_zeros() == input->BitCountOrDie();
    // int-min is 0b1000...000
    bool can_be_int_min =
        cnts.leading_signs() == 1 && cnts.value() != TernaryValue::kKnownZero;
    bool known_positive = cnts.leading_zeros() != 0;
    if (is_zero) {
      // If we know the input is exactly zero then we don't need to do anything.
    } else if (can_be_int_min) {
      cnts = internal::LeadingBits::SignValues(1);
    } else {
      if (!known_positive) {
        // NB Need to reduce the number of sign bits by one since, for example
        // i16{-1} has 16 sign bits but i16{1} only has 15.
        cnts = cnts.ShortenBy(1);
      }
      // Because we can't definitively say this is not zero we need to assume it
      // might be and go to sign bits.
      cnts = cnts.ToSignBits();
    }
    return SetSingleValue(neg, cnts);
  }

  absl::Status HandleNot(UnOp* not_op) override {
    Node* input = not_op->operand(0);
    internal::LeadingBits input_cnt = GetValue(input).Get({});
    switch (input_cnt.value()) {
      case TernaryValue::kUnknown:
        return SetSingleValue(not_op, input_cnt);
      case TernaryValue::kKnownZero:
        return SetSingleValue(not_op, internal::LeadingBits::KnownOnes(
                                          input_cnt.leading_zeros()));
      case TernaryValue::kKnownOne:
        return SetSingleValue(not_op, internal::LeadingBits::KnownZeros(
                                          input_cnt.leading_ones()));
    }
  }

  absl::Status HandleBitSlice(BitSlice* slice) override {
    if (slice->BitCountOrDie() == 0) {
      return SetSingleValue(slice, internal::LeadingBits::ZeroSize());
    }
    Node* input = slice->operand(0);
    internal::LeadingBits input_cnt = GetValue(input).Get({});
    int64_t last_bit_before = slice->start() + slice->width();
    int64_t input_width = input->BitCountOrDie();
    int64_t leading_bits_removed = input_width - last_bit_before;
    return SetSingleValue(slice, input_cnt.ShortenBy(leading_bits_removed)
                                     .LimitSizeTo(slice->BitCountOrDie()));
  }

  absl::Status HandleShll(BinOp* op) override {
    Node* lhs = op->operand(0);
    Node* rhs = op->operand(1);
    if (lhs->BitCountOrDie() == 0) {
      return SetSingleValue(op, internal::LeadingBits::ZeroSize());
    }
    internal::LeadingBits lhs_cnt = GetValue(lhs).Get({});
    StatelessQueryEngine sqe;
    std::optional<Value> rhs_value = sqe.KnownValue(rhs);
    if (rhs_value) {
      // Exactly known.
      int64_t rhs_int = rhs_value->bits().FitsInNBitsUnsigned(63)
                            ? rhs_value->bits().ToUint64().value()
                            : std::numeric_limits<int64_t>::max();
      if (rhs_int >= lhs->BitCountOrDie()) {
        // Clear the value by shifting out everything.
        return SetSingleValue(
            op, internal::LeadingBits::KnownZeros(lhs->BitCountOrDie()));
      }
      return SetSingleValue(op, lhs_cnt.ShortenBy(rhs_int));
    }
    // TODO(allight): Technically we can tell a bit about the range of values
    // using known-sign but not really worth doing anything. Be conservative.
    return SetSingleValue(op, internal::LeadingBits::Unconstrained());
  }

  absl::Status HandleShrl(BinOp* op) override {
    Node* lhs = op->operand(0);
    Node* rhs = op->operand(1);
    if (lhs->BitCountOrDie() == 0) {
      return SetSingleValue(op, internal::LeadingBits::ZeroSize());
    }
    internal::LeadingBits lhs_cnt = GetValue(lhs).Get({});
    StatelessQueryEngine sqe;
    std::optional<Value> rhs_value = sqe.KnownValue(rhs);
    if (rhs_value) {
      // Exactly known.
      int64_t rhs_int = rhs_value->bits().FitsInNBitsUnsigned(63)
                            ? rhs_value->bits().ToUint64().value()
                            : std::numeric_limits<int64_t>::max();
      if (rhs_int == 0) {
        return SetSingleValue(op, lhs_cnt);
      }
      int64_t new_lead_zeros =
          std::min(lhs_cnt.leading_zeros() != 0
                       ? SaturatingAdd(lhs_cnt.leading_zeros(), rhs_int).result
                       : rhs_int,
                   op->BitCountOrDie());
      return SetSingleValue(op,
                            internal::LeadingBits::KnownZeros(new_lead_zeros));
    }
    // TODO(allight): Technically we can tell a bit more about the range of
    // values using known-sign but not really worth doing anything. Be
    // conservative.
    return SetSingleValue(
        op, internal::LeadingBits::KnownZeros(lhs_cnt.leading_zeros()));
  }

  absl::Status HandleShra(BinOp* op) override {
    Node* lhs = op->operand(0);
    Node* rhs = op->operand(1);
    if (lhs->BitCountOrDie() == 0) {
      return SetSingleValue(op, internal::LeadingBits::ZeroSize());
    }
    internal::LeadingBits lhs_cnt = GetValue(lhs).Get({});
    StatelessQueryEngine sqe;
    std::optional<Value> rhs_value = sqe.KnownValue(rhs);
    if (rhs_value) {
      // Exactly known.
      int64_t rhs_int = rhs_value->bits().FitsInNBitsUnsigned(63)
                            ? rhs_value->bits().ToUint64().value()
                            : std::numeric_limits<int64_t>::max();
      return SetSingleValue(
          // Avoid possible overflow.
          op, lhs_cnt.ExtendBy(std::min(rhs_int, lhs->BitCountOrDie()),
                               /*limited_to=*/op->BitCountOrDie()));
    }
    // TODO(allight): Technically we can tell a bit about the range of values
    // using known-sign but not really worth doing anything. Be conservative,
    // counts are at least the current lhs values.
    return SetSingleValue(op, lhs_cnt);
  }

  // Z3 correctness proof in bit_count_query_engine_proofs_z3.py
  absl::Status HandleAdd(BinOp* add) override {
    if (add->BitCountOrDie() == 0) {
      return SetSingleValue(add, internal::LeadingBits::ZeroSize());
    }
    Node* lhs = add->operand(0);
    Node* rhs = add->operand(1);
    internal::LeadingBits lhs_cnt = GetValue(lhs).Get({});
    internal::LeadingBits rhs_cnt = GetValue(rhs).Get({});
    int64_t new_lead_zeros =
        std::min(lhs_cnt.leading_zeros(), rhs_cnt.leading_zeros()) - 1;
    if (new_lead_zeros > 0) {
      return SetSingleValue(add,
                            internal::LeadingBits::KnownZeros(new_lead_zeros));
    }
    int64_t new_lead_ones =
        std::min(lhs_cnt.leading_ones(), rhs_cnt.leading_ones()) - 1;
    if (new_lead_ones > 0) {
      return SetSingleValue(add,
                            internal::LeadingBits::KnownOnes(new_lead_ones));
    }
    int64_t new_lead_signs =
        std::max(std::min(lhs_cnt.leading_signs(), rhs_cnt.leading_signs()) - 1,
                 int64_t{1});
    return SetSingleValue(add,
                          internal::LeadingBits::SignValues(new_lead_signs));
  }

  // Z3 correctness proof in bit_count_query_engine_proofs_z3.py
  absl::Status HandleSub(BinOp* sub) override {
    if (sub->BitCountOrDie() == 0) {
      return SetSingleValue(sub, internal::LeadingBits::ZeroSize());
    }
    Node* lhs = sub->operand(0);
    Node* rhs = sub->operand(1);
    auto res =
        // TODO(allight): We should be able to get the leading zeros and ones
        // constrained somewhat. It's more complicated than ideal though since
        // the results are different depending on if the sides have the same
        // sign. Also the fact that 0 and INT_MIN are their own negatives causes
        // issues.
        internal::LeadingBits::SignValues(
            std::max(std::min(GetValue(lhs).Get({}).leading_signs(),
                              GetValue(rhs).Get({}).leading_signs()) -
                         1,
                     int64_t{1}));
    return SetSingleValue(sub, res);
  }

  // TODO(allight): SMul/UMul/Div can be handled.

 protected:
  absl::StatusOr<internal::LeadingBits> JoinElements(
      Type* element_type,
      absl::Span<const internal::LeadingBits* const> data_sources,
      absl::Span<const LeafTypeTreeView<internal::LeadingBits>> control_sources,
      Node* node, absl::Span<const int64_t> index) override {
    if (element_type->GetFlatBitCount() == 0) {
      return internal::LeadingBits::ZeroSize();
    }
    internal::LeadingBits res = *data_sources.front();
    int64_t leading_zeros = res.leading_zeros();
    int64_t leading_ones = res.leading_ones();
    int64_t leading_signs = res.leading_signs();
    // TODO(allight): In the case of priority/OHS we can actually do better than
    // this using leading bits of the control to eliminate some possibilities.
    for (const internal::LeadingBits* const data_source :
         data_sources.subspan(1)) {
      leading_zeros = std::min(leading_zeros, data_source->leading_zeros());
      leading_ones = std::min(leading_ones, data_source->leading_ones());
      leading_signs = std::min(leading_signs, data_source->leading_signs());
    }
    XLS_RET_CHECK(leading_zeros == 0 || leading_ones == 0);
    XLS_RET_CHECK_LE(leading_signs, element_type->GetFlatBitCount());
    XLS_RET_CHECK_LE(leading_zeros, element_type->GetFlatBitCount());
    XLS_RET_CHECK_LE(leading_ones, element_type->GetFlatBitCount());
    if (leading_zeros != 0) {
      XLS_RET_CHECK_EQ(leading_zeros, leading_signs);
      XLS_RET_CHECK_EQ(leading_ones, 0);
      return internal::LeadingBits::KnownZeros(leading_zeros);
    }
    if (leading_ones != 0) {
      XLS_RET_CHECK_EQ(leading_ones, leading_signs);
      return internal::LeadingBits::KnownOnes(leading_ones);
    }
    return internal::LeadingBits::SignValues(leading_signs);
  }

 private:
  absl::Status SetSingleValue(
      Node* node, internal::LeadingBits value,
      xabsl::SourceLocation loc = xabsl::SourceLocation::current()) {
    XLS_RET_CHECK_LE(value.leading_signs(), node->BitCountOrDie())
        << loc.file_name() << ":" << loc.line() << " -> " << node;
    return SetValue(
        node, LeadingBitsTree::CreateSingleElementTree(node->GetType(), value));
  }
};
}  // namespace

std::optional<SharedTernaryTree> BitCountQueryEngine::GetTernary(
    Node* node) const {
  if (node->GetType()->IsBits() && node->BitCountOrDie() == 0) {
    if (!IsTracked(node)) {
      return std::nullopt;
    }
    return LeafTypeTree<TernaryVector>::CreateSingleElementTree(node->GetType(),
                                                                {})
        .AsShared();
  }
  std::optional<SharedLeafTypeTree<internal::LeadingBits>> bits_tree =
      GetInfo(node);
  if (!bits_tree) {
    return std::nullopt;
  }
  // Fast path for not actually knowing anything.
  if (absl::c_all_of(bits_tree->elements(),
                     [](const internal::LeadingBits& bits) -> bool {
                       return bits.value() == TernaryValue::kUnknown;
                     })) {
    return std::nullopt;
  }
  auto res = leaf_type_tree::MapIndex<TernaryVector, internal::LeadingBits>(
      bits_tree->AsView(),
      [](Type* t, const internal::LeadingBits& bits,
         absl::Span<const int64_t> idx) -> absl::StatusOr<TernaryVector> {
        TernaryVector vec(t->GetFlatBitCount(), bits.value());
        for (int64_t i = 0; i < t->GetFlatBitCount() - bits.count(); ++i) {
          vec[i] = TernaryValue::kUnknown;
        }
        return vec;
      });
  CHECK_OK(res.status());
  return std::move(res).value().AsShared();
}

LeafTypeTree<IntervalSet> BitCountQueryEngine::GetIntervals(Node* node) const {
  std::optional<SharedLeafTypeTree<internal::LeadingBits>> bits_tree =
      GetInfo(node);
  if (!bits_tree) {
    auto res = IntervalSetTree::CreateFromFunction(
        node->GetType(), [](Type* leaf_type) -> absl::StatusOr<IntervalSet> {
          return IntervalSet::Maximal(leaf_type->GetFlatBitCount());
        });
    CHECK_OK(res.status());
    return std::move(res).value();
  }
  auto res = leaf_type_tree::MapIndex<IntervalSet, internal::LeadingBits>(
      bits_tree->AsView(),
      [](Type* t, const internal::LeadingBits& bits,
         absl::Span<const int64_t> idx) -> absl::StatusOr<IntervalSet> {
        if (bits.value() == TernaryValue::kUnknown && bits.count() == 1) {
          // No actual constraints.
          return IntervalSet::Maximal(t->GetFlatBitCount());
        }
        IntervalSet low =
            IntervalSet::Maximal(t->GetFlatBitCount() - bits.count());
        switch (bits.value()) {
          case TernaryValue::kKnownZero:
            return low.ZeroExtend(t->GetFlatBitCount());
          case TernaryValue::kKnownOne:
            return interval_ops::Concat(
                {IntervalSet::Precise(Bits::AllOnes(bits.count())), low});
          case TernaryValue::kUnknown: {
            IntervalSet neg = interval_ops::Concat(
                {IntervalSet::Precise(Bits::AllOnes(bits.count())), low});
            IntervalSet pos = low.ZeroExtend(t->GetFlatBitCount());
            return IntervalSet::Combine(neg, pos);
          }
        }
      });
  CHECK_OK(res.status());
  return std::move(res).value();
}

bool BitCountQueryEngine::IsFullyKnown(Node* n) const {
  std::optional<SharedLeafTypeTree<internal::LeadingBits>> bits_tree =
      GetInfo(n);
  if (!bits_tree) {
    return false;
  }
  bool fully_known = true;
  CHECK_OK(leaf_type_tree::ForEachIndex(
      bits_tree->AsView(),
      [&](Type* t, const internal::LeadingBits& bits,
          auto idx) -> absl::Status {
        fully_known = fully_known && bits.value() != TernaryValue::kUnknown &&
                      bits.leading_signs() == t->GetFlatBitCount();
        return absl::OkStatus();
      }));
  return fully_known;
}

std::optional<Value> BitCountQueryEngine::KnownValue(Node* n) const {
  std::optional<SharedLeafTypeTree<internal::LeadingBits>> bits_tree =
      GetInfo(n);
  if (!bits_tree) {
    return std::nullopt;
  }
  bool fully_known = true;
  auto mapped = leaf_type_tree::MapIndex<Value, internal::LeadingBits>(
      bits_tree->AsView(),
      [&](Type* t, const internal::LeadingBits& bits,
          auto idx) -> absl::StatusOr<Value> {
        fully_known = fully_known && bits.value() != TernaryValue::kUnknown &&
                      bits.leading_signs() == t->GetFlatBitCount();
        return bits.value() == TernaryValue::kKnownZero
                   ? Value(Bits(t->GetFlatBitCount()))
                   : Value(Bits::AllOnes(t->GetFlatBitCount()));
      });
  CHECK_OK(mapped.status());
  if (!fully_known) {
    return std::nullopt;
  }
  absl::StatusOr<Value> val = LeafTypeTreeToValue(mapped->AsView());
  CHECK_OK(val.status());
  return *val;
}

std::optional<bool> BitCountQueryEngine::KnownValue(
    const TreeBitLocation& loc) const {
  std::optional<SharedLeafTypeTree<internal::LeadingBits>> bits_tree =
      GetInfo(loc.node());
  if (!bits_tree) {
    return std::nullopt;
  }
  LeafTypeTreeView<internal::LeadingBits> view =
      bits_tree->AsView(loc.tree_index());
  const internal::LeadingBits& bits = view.Get({});
  Type* ty = view.type();
  if (bits.value() == TernaryValue::kUnknown) {
    return std::nullopt;
  }
  if (loc.bit_index() >= ty->GetFlatBitCount() - bits.count()) {
    return bits.value() == TernaryValue::kKnownOne;
  }
  return std::nullopt;
}

LeafTypeTree<internal::LeadingBits> BitCountQueryEngine::ComputeInfo(
    Node* node,
    absl::Span<const LeafTypeTree<internal::LeadingBits>* const> operand_infos)
    const {
  BitCountVisitor vis;
  for (const auto& [operand, operand_info] :
       iter::zip(node->operands(), operand_infos)) {
    CHECK_OK(vis.InjectValue(operand, operand_info));
  }
  CHECK_OK(node->VisitSingleNode(&vis));
  absl::flat_hash_map<
      Node*, std::unique_ptr<SharedLeafTypeTree<internal::LeadingBits>>>
      result = std::move(vis).ToStoredValues();
  return std::move(*result.at(node)).ToOwned();
}

absl::Status BitCountQueryEngine::MergeWithGiven(
    internal::LeadingBits& info, const internal::LeadingBits& given) const {
  int64_t leading_ones = std::max(info.leading_ones(), given.leading_ones());
  int64_t leading_zeros = std::max(info.leading_zeros(), given.leading_zeros());
  // For any LeadingBits `x`, `leading_signs()` returns `x.count_`, while
  // `leading_zeros()` / `leading_ones()` return `x.count_` when known and 0
  // otherwise. Thus `leading_signs` is always >= both `leading_zeros` and
  // `leading_ones` (e.g., merging KnownZeros(4) [zeros=4, signs=4] with
  // SignValues(2) [zeros=0, signs=2] yields leading_signs = max(4, 2) = 4,
  // whereas merging KnownZeros(2) with SignValues(4) yields max(2, 4) = 4).
  int64_t leading_signs = std::max(info.leading_signs(), given.leading_signs());
  XLS_RET_CHECK(leading_zeros == 0 || leading_ones == 0);
  if (leading_zeros != 0) {
    XLS_RET_CHECK_GE(leading_signs, leading_zeros);
    XLS_RET_CHECK_EQ(leading_ones, 0);
    // At least one leading bit is known zero and `leading_signs` leading bits
    // equal the sign bit, so all `leading_signs` leading bits are zero.
    info = internal::LeadingBits::KnownZeros(leading_signs);
  } else if (leading_ones != 0) {
    XLS_RET_CHECK_GE(leading_signs, leading_ones);
    // At least one leading bit is known one and `leading_signs` leading bits
    // equal the sign bit, so all `leading_signs` leading bits are one.
    info = internal::LeadingBits::KnownOnes(leading_signs);
  } else if (leading_signs == 0) {
    info = internal::LeadingBits::ZeroSize();
  } else {
    info = internal::LeadingBits::SignValues(leading_signs);
  }
  return absl::OkStatus();
}

bool BitCountQueryEngine::AtLeastOneTrue(
    absl::Span<TreeBitLocation const> bits) const {
  for (const TreeBitLocation& bit : bits) {
    std::optional<SharedLeafTypeTree<internal::LeadingBits>> info =
        GetInfo(bit.node());
    if (!info) {
      continue;
    }
    LeafTypeTreeView<internal::LeadingBits> view =
        info->AsView(bit.tree_index());
    const internal::LeadingBits& cnt = view.Get({});
    Type* ty = view.type();
    if (cnt.leading_ones() >= (ty->GetFlatBitCount() - bit.bit_index())) {
      return true;
    }
  }
  return false;
}

bool BitCountQueryEngine::KnownEquals(const TreeBitLocation& a,
                                      const TreeBitLocation& b) const {
  if (a.node() != b.node() || !absl::c_equal(a.tree_index(), b.tree_index())) {
    return false;
  }
  // NB nodes and index are the same.
  std::optional<SharedLeafTypeTree<internal::LeadingBits>> info =
      GetInfo(a.node());
  if (!info) {
    return false;
  }
  LeafTypeTreeView<internal::LeadingBits> view = info->AsView(a.tree_index());
  const internal::LeadingBits& cnt = view.Get({});
  // If both bits are in the same leaf and are in the sign-bits portion they are
  // definitely equal.
  int64_t leaf_bit_count = view.type()->GetFlatBitCount();
  return cnt.leading_signs() >= (leaf_bit_count - a.bit_index()) &&
         cnt.leading_signs() >= (leaf_bit_count - b.bit_index());
}

}  // namespace xls
