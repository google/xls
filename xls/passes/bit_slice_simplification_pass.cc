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

#include "xls/passes/bit_slice_simplification_pass.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/interval_ops.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/source_location.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/passes/cached_state_element_query_engine.h"
#include "xls/passes/critical_path_delay_analysis.h"
#include "xls/passes/lazy_ternary_query_engine.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/partial_info_query_engine.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/stateless_query_engine.h"
#include "xls/passes/union_query_engine.h"

namespace xls {
namespace {

static absl::StatusOr<UnionQueryEngine> GetQueryEngine(
    FunctionBase* f, int64_t opt_level, OptimizationContext& context) {
  QueryEngine* base_query_engine;
  if (opt_level >= 3) {
    // High opt level, use the range analysis too.
    base_query_engine =
        CachedStateElementQueryEngine::FromContext<PartialInfoQueryEngine>(
            context, f);
  } else {
    // Normal use only the ternary alone.
    base_query_engine =
        CachedStateElementQueryEngine::FromContext<LazyTernaryQueryEngine>(
            context, f);
  }
  UnionQueryEngine query_engine =
      UnionQueryEngine::Of(StatelessQueryEngine(), base_query_engine);
  XLS_RETURN_IF_ERROR(query_engine.Populate(f).status());
  return std::move(query_engine);
}

// If we can identify `scaled_index` as a known multiple of `scale`, return the
// unscaled value.
absl::StatusOr<std::optional<Node*>> GetUnscaledIndex(
    Node* scaled_index, int64_t scale, QueryEngine* query_engine) {
  if (scale > 1 && IsPowerOfTwo(static_cast<uint64_t>(scale))) {
    int64_t bits_to_remove = FloorOfLog2(scale);

    // Check whether `scaled_index` has enough low zero-bits for us to take a
    // slice of it as the unscaled version.
    XLS_RET_CHECK(scaled_index->GetType()->IsBits());
    std::optional<SharedLeafTypeTree<TernaryVector>> ternary =
        query_engine->GetTernary(scaled_index);
    if (!ternary.has_value()) {
      return std::nullopt;
    }
    TernaryVector known_bits = ternary->Get({});
    if (known_bits.size() < bits_to_remove) {
      return std::nullopt;
    }
    if (!absl::c_all_of(
            absl::MakeConstSpan(known_bits).subspan(0, bits_to_remove),
            [](const TernaryValue& value) {
              return value == TernaryValue::kKnownZero;
            })) {
      return std::nullopt;
    }

    XLS_ASSIGN_OR_RETURN(
        Node * unscaled_index,
        scaled_index->function_base()->MakeNode<BitSlice>(
            scaled_index->loc(), scaled_index,
            /*start=*/bits_to_remove,
            /*width=*/scaled_index->BitCountOrDie() - bits_to_remove));
    return unscaled_index;
  }

  // We only need to handle actual multiplication by a constant; all other cases
  // (shift, concat) should be handled by the power-of-two case above.
  if (scaled_index->op() != Op::kUMul) {
    return std::nullopt;
  }

  std::optional<Bits> scalar_bits =
      query_engine->KnownValueAsBits(scaled_index->operand(1));
  if (!scalar_bits.has_value()) {
    // We don't know the scalar, so there's nothing we can do.
    return std::nullopt;
  }

  XLS_ASSIGN_OR_RETURN(uint64_t potential_scalar, scalar_bits->ToUint64(),
                       std::nullopt);
  if (potential_scalar >
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    return std::nullopt;
  }
  int64_t scalar = static_cast<int64_t>(potential_scalar);

  // We could also handle the case where `scalar` is divisible by `scale`,
  // reducing the product to multiplication by a smaller literal... but that
  // involves another multiplication (even if just by a constant), so that might
  // not be especially area-efficient.
  if (scalar != scale) {
    return std::nullopt;
  }
  Node* unscaled_index = scaled_index->operand(0);
  XLS_RET_CHECK(unscaled_index->GetType()->IsBits());

  // If the multiplication can overflow, there's nothing we can do; the
  // wraparound can cause all sorts of chaos.
  Bits max_scaled_bits = Bits::AllOnes(scaled_index->BitCountOrDie());
  Bits max_unscaled_bits = bits_ops::UDiv(max_scaled_bits, *scalar_bits);
  std::optional<Bits> upper_bound_bits =
      query_engine->GetIntervals(unscaled_index).Get({}).UpperBound();
  if (!upper_bound_bits.has_value() ||
      bits_ops::UGreaterThan(*upper_bound_bits, max_unscaled_bits)) {
    return std::nullopt;
  }
  return unscaled_index;
}

// Replaces a zero-width slice with the only possible bits[0] value.
absl::StatusOr<bool> SimplifyZeroWidthSlice(Node* slice) {
  // Replaced slices remain in the graph until DCE. Don't create another
  // literal if the pass runs again before then.
  if (slice->IsDead()) {
    return false;
  }
  VLOG(3) << absl::StreamFormat(
      "Replacing zero-width bitslice with literal: %s", slice->GetName());
  XLS_RETURN_IF_ERROR(
      slice->ReplaceUsesWithNew<Literal>(Value(UBits(0, 0))).status());
  return true;
}

struct SliceBounds {
  Bits min;
  Bits max;
  std::optional<Bits> precise;
};

// Returns unsigned bounds for `node[start + width - 1 : start]`, intersecting
// ternary and interval knowledge so known low bits beneath unknown high bits
// are preserved even when interval conversion approximates high bits. Returns
// std::nullopt if the slice's interval set is empty/contradictory.
std::optional<SliceBounds> GetSliceBounds(Node* node, int64_t start,
                                          int64_t width,
                                          const QueryEngine* query_engine) {
  CHECK_GT(width, 0);
  Bits min(width);
  Bits max = Bits::AllOnes(width);
  if (std::optional<SharedLeafTypeTree<TernaryVector>> ternary =
          query_engine->GetTernary(node);
      ternary.has_value()) {
    TernarySpan slice_ternary =
        absl::MakeConstSpan(ternary->Get({})).subspan(start, width);
    min = ternary_ops::ToKnownBitsValues(slice_ternary, /*default_set=*/false);
    max = ternary_ops::ToKnownBitsValues(slice_ternary, /*default_set=*/true);
  }
  IntervalSet intervals = interval_ops::BitSlice(
      query_engine->GetIntervals(node).Get({}), start, width);
  if (intervals.IsEmpty()) {
    return std::nullopt;
  }
  Bits interval_min = *intervals.LowerBound();
  Bits interval_max = *intervals.UpperBound();
  if (bits_ops::UGreaterThan(interval_min, min)) {
    min = std::move(interval_min);
  }
  if (bits_ops::ULessThan(interval_max, max)) {
    max = std::move(interval_max);
  }
  if (bits_ops::UGreaterThan(min, max)) {
    return std::nullopt;
  }
  std::optional<Bits> precise =
      (min == max) ? std::optional<Bits>(min) : std::nullopt;
  return SliceBounds{
      .min = std::move(min),
      .max = std::move(max),
      .precise = std::move(precise),
  };
}

// Returns the provably constant carry-out (for kAdd) or borrow-out (for kSub)
// of two same-width unsigned slices, or std::nullopt if not constant.
std::optional<bool> KnownCarryOrBorrow(Op op, const SliceBounds& a,
                                       const SliceBounds& b) {
  if (op == Op::kAdd) {
    // a + b < 2^W  <=>  a <= (2^W - 1) - b = ~b.
    if (bits_ops::ULessThanOrEqual(a.max, bits_ops::Not(b.max))) {
      return false;
    }
    if (bits_ops::UGreaterThan(a.min, bits_ops::Not(b.min))) {
      return true;
    }
    return std::nullopt;
  }
  CHECK_EQ(op, Op::kSub);
  if (bits_ops::UGreaterThanOrEqual(a.min, b.max)) {
    return false;
  }
  if (bits_ops::ULessThan(a.max, b.min)) {
    return true;
  }
  return std::nullopt;
}

// Returns the width `t <= n` of the lowest bits that provably cannot generate
// a carry/borrow into bit `t` (starting from carry/borrow-in 0 at bit 0).
int64_t FindCarryFreePrefixWidth(Op op, Node* a, Node* b, int64_t n,
                                 const QueryEngine* query_engine) {
  for (int64_t i = 0; i < n; ++i) {
    bool no_carry_out = (op == Op::kAdd)
                            ? (query_engine->IsZero(TreeBitLocation(a, i)) ||
                               query_engine->IsZero(TreeBitLocation(b, i)))
                            : (query_engine->IsZero(TreeBitLocation(b, i)) ||
                               query_engine->IsOne(TreeBitLocation(a, i)));
    if (!no_carry_out) {
      return i;
    }
  }
  return n;
}

// Tracks speculatively created candidate nodes in `f`, rolling them back (and
// restoring the package's next node ID) if the rewrite is rejected.
class SpeculativeBuilder {
 public:
  explicit SpeculativeBuilder(FunctionBase* f)
      : f_(f), saved_next_node_id_(f->package()->next_node_id()) {}

  ~SpeculativeBuilder() {
    if (committed_) {
      return;
    }
    for (auto it = created_nodes_.rbegin(); it != created_nodes_.rend(); ++it) {
      CHECK_OK(f_->RemoveNode(*it));
    }
    f_->package()->set_next_node_id(saved_next_node_id_);
  }

  SpeculativeBuilder(const SpeculativeBuilder&) = delete;
  SpeculativeBuilder& operator=(const SpeculativeBuilder&) = delete;

  template <typename NodeT, typename... Args>
  absl::StatusOr<NodeT*> MakeNode(Args&&... args) {
    XLS_ASSIGN_OR_RETURN(NodeT * node,
                         f_->MakeNode<NodeT>(std::forward<Args>(args)...));
    created_nodes_.push_back(node);
    return node;
  }

  absl::StatusOr<Node*> Slice(Node* node, int64_t start, int64_t width) {
    if (start == 0 && width == node->BitCountOrDie()) {
      return node;
    }
    return MakeNode<BitSlice>(node->loc(), node, start, width);
  }

  absl::Span<Node* const> created_nodes() const { return created_nodes_; }

  absl::Status Commit(BitSlice* bit_slice, Node* root,
                      std::deque<BitSlice*>* worklist) {
    XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(root));
    committed_ = true;
    for (Node* node : created_nodes_) {
      if (node->Is<BitSlice>()) {
        worklist->push_back(node->As<BitSlice>());
      }
    }
    return absl::OkStatus();
  }

 private:
  FunctionBase* f_;
  int64_t saved_next_node_id_;
  std::vector<Node*> created_nodes_;
  bool committed_ = false;
};

absl::StatusOr<CriticalPathDelayAnalysis*> GetDelayAnalysis(
    FunctionBase* f, const OptimizationPassOptions& options,
    OptimizationContext& context, CriticalPathDelayAnalysis*& delay_analysis) {
  if (options.delay_estimator == nullptr) {
    return nullptr;
  }
  if (delay_analysis == nullptr) {
    XLS_ASSIGN_OR_RETURN(delay_analysis,
                         context.SharedNodeData<CriticalPathDelayAnalysis>(
                             f, options.delay_estimator));
  }
  return delay_analysis;
}

absl::StatusOr<bool> IsCarryRewriteProfitable(
    BitSlice* bit_slice, Node* op, Node* root,
    absl::Span<Node* const> created_nodes, bool conservatively_profitable,
    const OptimizationPassOptions& options,
    CriticalPathDelayAnalysis* delay_analysis) {
  if ((options.delay_estimator == nullptr ||
       options.area_estimator == nullptr) &&
      !conservatively_profitable) {
    return false;
  }
  if (options.delay_estimator != nullptr) {
    XLS_RET_CHECK(delay_analysis != nullptr);
    const int64_t* old_delay = delay_analysis->GetInfo(bit_slice);
    const int64_t* new_delay = delay_analysis->GetInfo(root);
    if (old_delay == nullptr || new_delay == nullptr) {
      if (!conservatively_profitable) {
        return false;
      }
    } else if (*new_delay > *old_delay) {
      return false;
    }
  }
  if (options.area_estimator != nullptr) {
    absl::StatusOr<double> op_area =
        options.area_estimator->GetOperationAreaInSquareMicrons(op);
    absl::StatusOr<double> slice_area =
        options.area_estimator->GetOperationAreaInSquareMicrons(bit_slice);
    if (!op_area.ok() || !slice_area.ok()) {
      return conservatively_profitable;
    }
    double new_area = 0.0;
    for (Node* node : created_nodes) {
      absl::StatusOr<double> node_area =
          options.area_estimator->GetOperationAreaInSquareMicrons(node);
      if (!node_area.ok()) {
        return conservatively_profitable;
      }
      new_area += *node_area;
    }
    if (new_area > *op_area + *slice_area) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<bool> TryCommitCarryRewrite(
    BitSlice* bit_slice, Node* operand, SpeculativeBuilder& builder, Node* root,
    bool conservatively_profitable, const OptimizationPassOptions& options,
    CriticalPathDelayAnalysis*& delay_analysis, OptimizationContext& context,
    std::deque<BitSlice*>* worklist) {
  XLS_ASSIGN_OR_RETURN(CriticalPathDelayAnalysis * da,
                       GetDelayAnalysis(bit_slice->function_base(), options,
                                        context, delay_analysis));
  XLS_ASSIGN_OR_RETURN(bool profitable,
                       IsCarryRewriteProfitable(
                           bit_slice, operand, root, builder.created_nodes(),
                           conservatively_profitable, options, da));
  if (!profitable) {
    return false;
  }
  VLOG(3) << absl::StreamFormat(
      "Simplifying 1-bit slice %s of %s(%s, %s) at bit %d => %s",
      bit_slice->GetName(), OpToString(operand->op()),
      operand->operand(0)->GetName(), operand->operand(1)->GetName(),
      bit_slice->start(), root->ToString());
  XLS_RETURN_IF_ERROR(builder.Commit(bit_slice, root, worklist));
  return true;
}

// Simplifies `a[n] ^ b[n] ^ carry` when `carry` is either a constant
// (`carry_src == std::nullopt`) or a single bit `(*carry_src)[carry_bit]`
// (optionally inverted by `carry_flip`). Zero-gate folds (literals and bare
// wires) apply unconditionally even when `operand` is shared.
absl::StatusOr<bool> TrySimplifySimpleCarry(
    BitSlice* bit_slice, Node* operand, std::optional<bool> a_n,
    std::optional<bool> b_n, std::optional<Node*> carry_src, int64_t carry_bit,
    bool carry_flip, bool can_replace_op,
    const OptimizationPassOptions& options,
    CriticalPathDelayAnalysis*& delay_analysis, OptimizationContext& context,
    std::deque<BitSlice*>* worklist) {
  FunctionBase* f = bit_slice->function_base();
  Node* a = operand->operand(0);
  Node* b = operand->operand(1);
  const int64_t n = bit_slice->start();
  const bool flip = (a_n.value_or(false) != b_n.value_or(false)) != carry_flip;

  std::vector<std::pair<Node*, int64_t>> bit_terms;
  if (!a_n.has_value()) {
    bit_terms.push_back({a, n});
  }
  if (!b_n.has_value()) {
    bit_terms.push_back({b, n});
  }
  if (carry_src.has_value()) {
    bit_terms.push_back({*carry_src, carry_bit});
  }

  // Zero-gate literal fold (always profitable, even if `operand` is shared).
  if (bit_terms.empty()) {
    VLOG(3) << absl::StreamFormat(
        "Simplifying 1-bit slice %s of %s at bit %d => literal(%d)",
        bit_slice->GetName(), OpToString(operand->op()), n, flip ? 1 : 0);
    XLS_RETURN_IF_ERROR(
        bit_slice->ReplaceUsesWithNew<Literal>(Value(UBits(flip ? 1 : 0, 1)))
            .status());
    return true;
  }

  // Zero-gate bare wire fold (always profitable, even if `operand` is shared).
  if (bit_terms.size() == 1 && !flip) {
    SpeculativeBuilder builder(f);
    XLS_ASSIGN_OR_RETURN(
        Node * wire, builder.Slice(bit_terms[0].first, bit_terms[0].second, 1));
    VLOG(3) << absl::StreamFormat(
        "Simplifying 1-bit slice %s of %s at bit %d => %s",
        bit_slice->GetName(), OpToString(operand->op()), n, wire->ToString());
    XLS_RETURN_IF_ERROR(builder.Commit(bit_slice, wire, worklist));
    return true;
  }

  // Defer remaining non-zero-gate bit-0 cases (two unknown inputs, or one
  // unknown input paired with 1) with constant carry 0 to the existing low-bit
  // arithmetic narrowing rule.
  if (!can_replace_op || (n == 0 && !carry_src.has_value())) {
    return false;
  }

  SpeculativeBuilder builder(f);
  std::vector<Node*> terms;
  terms.reserve(bit_terms.size());
  for (const auto& [src, bit] : bit_terms) {
    XLS_ASSIGN_OR_RETURN(Node * s, builder.Slice(src, bit, 1));
    terms.push_back(s);
  }
  Node* root = terms[0];
  if (terms.size() > 1) {
    XLS_ASSIGN_OR_RETURN(
        root, builder.MakeNode<NaryOp>(bit_slice->loc(), terms, Op::kXor));
  }
  if (flip) {
    XLS_ASSIGN_OR_RETURN(
        root, builder.MakeNode<UnOp>(bit_slice->loc(), root, Op::kNot));
  }
  const bool conservatively_profitable =
      (terms.size() == 1) || (terms.size() == 2 && !flip);
  return TryCommitCarryRewrite(bit_slice, operand, builder, root,
                               conservatively_profitable, options,
                               delay_analysis, context, worklist);
}

// Attempts to build a single `full_width`-bit comparison for a periodic
// function of `v` whose MSB equals `value_below_t_lo` on `[0, t_lo) U [t_hi,
// 2^full_width)` and `!value_below_t_lo` on `[t_lo, t_hi)`, whenever
// `v_bounds` crosses at most one of the two flip boundaries `t_lo < t_hi`.
absl::StatusOr<std::optional<Node*>> BuildSingleCrossingComparison(
    SpeculativeBuilder& builder, const SourceInfo& loc, Node* v,
    const SliceBounds& v_bounds, const Bits& t_lo, const Bits& t_hi,
    bool value_below_t_lo, int64_t start, int64_t full_width) {
  Op cmp_op;
  const Bits* threshold = nullptr;
  if (bits_ops::ULessThan(v_bounds.max, t_hi)) {
    cmp_op = value_below_t_lo ? Op::kULt : Op::kUGe;
    threshold = &t_lo;
  } else if (bits_ops::UGreaterThanOrEqual(v_bounds.min, t_lo)) {
    cmp_op = value_below_t_lo ? Op::kUGe : Op::kULt;
    threshold = &t_hi;
  } else {
    return std::nullopt;
  }
  XLS_ASSIGN_OR_RETURN(Node * v_slice, builder.Slice(v, start, full_width));
  XLS_ASSIGN_OR_RETURN(Node * rhs,
                       builder.MakeNode<Literal>(loc, Value(*threshold)));
  XLS_ASSIGN_OR_RETURN(Node * cmp,
                       builder.MakeNode<CompareOp>(loc, v_slice, rhs, cmp_op));
  return cmp;
}

// Attempts to simplify `(a +/- b)[n]` when bit `n` is unknown on one side and
// `[n : t]` is constant on the other into a single `(eff_width + 1)`-bit
// comparison (with no `xor`), when the dynamic operand's range crosses at most
// one bit-`eff_width` flip boundary.
absl::StatusOr<std::optional<Node*>> TryBuildSingleCrossing(
    SpeculativeBuilder& builder, const SourceInfo& loc, Op op, Node* a, Node* b,
    int64_t t, int64_t eff_width, const QueryEngine* query_engine) {
  const int64_t full_width = eff_width + 1;
  std::optional<SliceBounds> a_full =
      GetSliceBounds(a, t, full_width, query_engine);
  std::optional<SliceBounds> b_full =
      GetSliceBounds(b, t, full_width, query_engine);
  if (!a_full.has_value() || !b_full.has_value() ||
      a_full->precise.has_value() == b_full->precise.has_value()) {
    return std::nullopt;
  }

  if (op == Op::kAdd || b_full->precise.has_value()) {
    // Handles `a + k`, `k + b`, and `a - k == a + (-k) (mod 2^(eff_width+1))`.
    // Flip boundaries are T_lo = 2^eff_width - k_low and
    // T_hi = 2^(eff_width+1) - k_low.
    const bool b_const = b_full->precise.has_value();
    Node* v = b_const ? a : b;
    const SliceBounds& v_bounds = b_const ? *a_full : *b_full;
    const Bits k = (op == Op::kSub)
                       ? bits_ops::Negate(*b_full->precise)
                       : (b_const ? *b_full->precise : *a_full->precise);
    const Bits k_low = k.Slice(0, eff_width);
    if (k_low.IsZero()) {
      return std::nullopt;
    }
    const Bits t_lo = bits_ops::ZeroExtend(bits_ops::Negate(k_low), full_width);
    const Bits t_hi = bits_ops::Negate(bits_ops::ZeroExtend(k_low, full_width));
    return BuildSingleCrossingComparison(builder, loc, v, v_bounds, t_lo, t_hi,
                                         k.msb(), t, full_width);
  }

  // `k - b (mod 2^(eff_width+1))` flips bit `eff_width` at
  // T_lo = k_low + 1 and T_hi = 2^eff_width + k_low + 1.
  const Bits& k = *a_full->precise;
  const Bits k_low = k.Slice(0, eff_width);
  if (k_low.IsAllOnes()) {
    return std::nullopt;
  }
  const Bits t_lo =
      bits_ops::Increment(bits_ops::ZeroExtend(k_low, full_width));
  const Bits t_hi = bits_ops::Increment(bits_ops::Concat({UBits(1, 1), k_low}));
  return BuildSingleCrossingComparison(builder, loc, b, *b_full, t_lo, t_hi,
                                       k.msb(), t, full_width);
}

struct CarryComparisonResult {
  Node* node;
  bool added_not;
};

// Builds the `eff_width`-bit carry/borrow comparison (negated in-place when
// `flip` is true) for `(a +/- b)[n-1 : t]`.
absl::StatusOr<CarryComparisonResult> BuildCarryComparison(
    SpeculativeBuilder& builder, const SourceInfo& loc, Op op, Node* a, Node* b,
    const SliceBounds& a_low_bounds, const SliceBounds& b_low_bounds, int64_t t,
    int64_t eff_width, bool flip, const OptimizationPassOptions& options,
    CriticalPathDelayAnalysis*& delay_analysis, OptimizationContext& context) {
  if (op == Op::kSub) {
    if (a_low_bounds.precise.has_value() && !b_low_bounds.precise.has_value()) {
      // Constant LHS: k_low < b_low <=> b_low > k_low (canonical constant RHS).
      XLS_ASSIGN_OR_RETURN(Node * b_low, builder.Slice(b, t, eff_width));
      XLS_ASSIGN_OR_RETURN(Node * rhs, builder.MakeNode<Literal>(
                                           loc, Value(*a_low_bounds.precise)));
      XLS_ASSIGN_OR_RETURN(
          Node * cmp, builder.MakeNode<CompareOp>(loc, b_low, rhs,
                                                  flip ? Op::kULe : Op::kUGt));
      return CarryComparisonResult{.node = cmp, .added_not = false};
    }
    XLS_ASSIGN_OR_RETURN(Node * a_low, builder.Slice(a, t, eff_width));
    Node* rhs = nullptr;
    if (b_low_bounds.precise.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          rhs, builder.MakeNode<Literal>(loc, Value(*b_low_bounds.precise)));
    } else {
      XLS_ASSIGN_OR_RETURN(rhs, builder.Slice(b, t, eff_width));
    }
    XLS_ASSIGN_OR_RETURN(
        Node * cmp, builder.MakeNode<CompareOp>(loc, a_low, rhs,
                                                flip ? Op::kUGe : Op::kULt));
    return CarryComparisonResult{.node = cmp, .added_not = false};
  }

  // Op::kAdd: carry is a_low > ~b_low (negated: a_low <= ~b_low).
  if (a_low_bounds.precise.has_value() || b_low_bounds.precise.has_value()) {
    const bool b_const = b_low_bounds.precise.has_value();
    Node* v = b_const ? a : b;
    const Bits& k_low = b_const ? *b_low_bounds.precise : *a_low_bounds.precise;
    XLS_ASSIGN_OR_RETURN(Node * v_low, builder.Slice(v, t, eff_width));
    XLS_ASSIGN_OR_RETURN(Node * rhs, builder.MakeNode<Literal>(
                                         loc, Value(bits_ops::Not(k_low))));
    XLS_ASSIGN_OR_RETURN(
        Node * cmp, builder.MakeNode<CompareOp>(loc, v_low, rhs,
                                                flip ? Op::kULe : Op::kUGt));
    return CarryComparisonResult{.node = cmp, .added_not = false};
  }
  if (eff_width == 1) {
    // 1-bit dynamic add carry is a[t] & b[t].
    XLS_ASSIGN_OR_RETURN(Node * a_bit, builder.Slice(a, t, 1));
    XLS_ASSIGN_OR_RETURN(Node * b_bit, builder.Slice(b, t, 1));
    XLS_ASSIGN_OR_RETURN(Node * cmp, builder.MakeNode<NaryOp>(
                                         loc, std::vector<Node*>{a_bit, b_bit},
                                         flip ? Op::kNand : Op::kAnd));
    return CarryComparisonResult{.node = cmp, .added_not = false};
  }

  Node* direct = a;
  Node* inv_low = nullptr;
  bool added_not = false;
  if (b->op() == Op::kNot) {
    XLS_ASSIGN_OR_RETURN(inv_low, builder.Slice(b->operand(0), t, eff_width));
  } else if (a->op() == Op::kNot) {
    direct = b;
    XLS_ASSIGN_OR_RETURN(inv_low, builder.Slice(a->operand(0), t, eff_width));
  } else {
    // Put the new inverter on the earlier-arriving operand when a delay model
    // is available so it stays off the critical path.
    Node* to_inv = b;
    XLS_ASSIGN_OR_RETURN(
        CriticalPathDelayAnalysis * da,
        GetDelayAnalysis(a->function_base(), options, context, delay_analysis));
    if (da != nullptr) {
      const int64_t* a_delay = da->GetInfo(a);
      const int64_t* b_delay = da->GetInfo(b);
      if (a_delay != nullptr && b_delay != nullptr && *a_delay < *b_delay) {
        to_inv = a;
        direct = b;
      }
    }
    XLS_ASSIGN_OR_RETURN(Node * to_inv_low,
                         builder.Slice(to_inv, t, eff_width));
    XLS_ASSIGN_OR_RETURN(inv_low,
                         builder.MakeNode<UnOp>(loc, to_inv_low, Op::kNot));
    added_not = true;
  }
  XLS_ASSIGN_OR_RETURN(Node * direct_low, builder.Slice(direct, t, eff_width));
  XLS_ASSIGN_OR_RETURN(Node * cmp,
                       builder.MakeNode<CompareOp>(loc, direct_low, inv_low,
                                                   flip ? Op::kULe : Op::kUGt));
  return CarryComparisonResult{.node = cmp, .added_not = added_not};
}

// Simplifies a 1-bit slice of `add(a, b)` or `sub(a, b)` at bit `N` using the
// mod-2^(N+1) carry/borrow identities:
//   (a + b)[N] = a[N] ^ b[N] ^ ugt(a[N-1:0], ~b[N-1:0])
//   (a - b)[N] = a[N] ^ b[N] ^ ult(a[N-1:0],  b[N-1:0])
//
// Zero-gate folds (literals and bare wires) apply unconditionally; replacements
// that eliminate a single-use add/sub delegate cost checks to the configured
// delay/area estimators (staying conservative to single-op replacements when
// either estimator is absent).
absl::StatusOr<bool> SimplifyBitSliceOfAddOrSub(
    BitSlice* bit_slice, const OptimizationPassOptions& options,
    const QueryEngine* query_engine, CriticalPathDelayAnalysis*& delay_analysis,
    OptimizationContext& context, std::deque<BitSlice*>* worklist) {
  if (bit_slice->IsDead() || bit_slice->width() != 1) {
    return false;
  }
  Node* operand = bit_slice->operand(0);
  const Op op = operand->op();
  if (op != Op::kAdd && op != Op::kSub) {
    return false;
  }

  FunctionBase* f = bit_slice->function_base();
  const int64_t n = bit_slice->start();
  Node* a = operand->operand(0);
  Node* b = operand->operand(1);

  // If the query engine already proved bit N of the add/sub constant (e.g.
  // through multi-interval range analysis), fold directly to a literal.
  if (std::optional<bool> known_result =
          query_engine->KnownValue(TreeBitLocation(operand, n));
      known_result.has_value()) {
    VLOG(3) << absl::StreamFormat(
        "Folding known 1-bit slice %s of %s at bit %d => literal(%d)",
        bit_slice->GetName(), OpToString(op), n, *known_result ? 1 : 0);
    XLS_RETURN_IF_ERROR(bit_slice
                            ->ReplaceUsesWithNew<Literal>(
                                Value(UBits(*known_result ? 1 : 0, 1)))
                            .status());
    return true;
  }

  const std::optional<bool> a_n =
      query_engine->KnownValue(TreeBitLocation(a, n));
  const std::optional<bool> b_n =
      query_engine->KnownValue(TreeBitLocation(b, n));
  const int64_t t = FindCarryFreePrefixWidth(op, a, b, n, query_engine);
  const int64_t eff_width = n - t;
  const bool can_replace_op =
      NarrowingEnabled(options.opt_level) && HasSingleUse(operand);

  // Case 1: Carry/borrow out of `[n-1 : t]` is provably constant.
  if (eff_width == 0) {
    return TrySimplifySimpleCarry(bit_slice, operand, a_n, b_n,
                                  /*carry_src=*/std::nullopt, /*carry_bit=*/0,
                                  /*carry_flip=*/false, can_replace_op, options,
                                  delay_analysis, context, worklist);
  }
  std::optional<SliceBounds> a_low_bounds =
      GetSliceBounds(a, t, eff_width, query_engine);
  std::optional<SliceBounds> b_low_bounds =
      GetSliceBounds(b, t, eff_width, query_engine);
  if (!a_low_bounds.has_value() || !b_low_bounds.has_value()) {
    return false;
  }
  if (std::optional<bool> const_carry =
          KnownCarryOrBorrow(op, *a_low_bounds, *b_low_bounds);
      const_carry.has_value()) {
    return TrySimplifySimpleCarry(bit_slice, operand, a_n, b_n,
                                  /*carry_src=*/std::nullopt, /*carry_bit=*/0,
                                  /*carry_flip=*/*const_carry, can_replace_op,
                                  options, delay_analysis, context, worklist);
  }

  // Case 2: Effective width is 1 with one constant bit at `n - 1`, so the
  // carry/borrow is a single bit wire (possibly inverted).
  if (eff_width == 1 && (a_low_bounds->precise.has_value() ||
                         b_low_bounds->precise.has_value())) {
    Node* wire_src = nullptr;
    bool wire_inv = false;
    if (op == Op::kAdd) {
      // Carry is a[n-1] & b[n-1]; the constant side must be 1 (0 hit Case 1).
      wire_src = b_low_bounds->precise.has_value() ? a : b;
    } else if (a_low_bounds->precise.has_value()) {
      // Borrow is ~a[n-1] & b[n-1]; constant a[n-1] must be 0.
      wire_src = b;
    } else {
      // Constant b[n-1] must be 1, so borrow is ~a[n-1].
      wire_src = a;
      wire_inv = true;
    }
    return TrySimplifySimpleCarry(bit_slice, operand, a_n, b_n, wire_src,
                                  /*carry_bit=*/n - 1, /*carry_flip=*/wire_inv,
                                  can_replace_op, options, delay_analysis,
                                  context, worklist);
  }

  if (!can_replace_op) {
    return false;
  }

  // Case 3: Single-crossing range case (collapses to one comparison, no `xor`).
  if (!a_n.has_value() || !b_n.has_value()) {
    SpeculativeBuilder builder(f);
    XLS_ASSIGN_OR_RETURN(
        std::optional<Node*> single_cmp,
        TryBuildSingleCrossing(builder, bit_slice->loc(), op, a, b, t,
                               eff_width, query_engine));
    if (single_cmp.has_value()) {
      return TryCommitCarryRewrite(bit_slice, operand, builder, *single_cmp,
                                   /*conservatively_profitable=*/true, options,
                                   delay_analysis, context, worklist);
    }
  }

  // Case 4: General `eff_width`-bit carry/borrow comparison, combined with
  // `xor` for any unknown bit(s) at position `n`.
  SpeculativeBuilder builder(f);
  const bool flip = a_n.value_or(false) != b_n.value_or(false);
  XLS_ASSIGN_OR_RETURN(
      CarryComparisonResult cmp_result,
      BuildCarryComparison(builder, bit_slice->loc(), op, a, b, *a_low_bounds,
                           *b_low_bounds, t, eff_width, flip, options,
                           delay_analysis, context));
  Node* root = cmp_result.node;
  bool conservatively_profitable = !cmp_result.added_not;
  if (!a_n.has_value() || !b_n.has_value()) {
    std::vector<Node*> xor_ops;
    if (!a_n.has_value()) {
      XLS_ASSIGN_OR_RETURN(Node * a_bit, builder.Slice(a, n, 1));
      xor_ops.push_back(a_bit);
    }
    if (!b_n.has_value()) {
      XLS_ASSIGN_OR_RETURN(Node * b_bit, builder.Slice(b, n, 1));
      xor_ops.push_back(b_bit);
    }
    xor_ops.push_back(cmp_result.node);
    XLS_ASSIGN_OR_RETURN(
        root, builder.MakeNode<NaryOp>(bit_slice->loc(), xor_ops, Op::kXor));
    conservatively_profitable = false;
  }
  return TryCommitCarryRewrite(bit_slice, operand, builder, root,
                               conservatively_profitable, options,
                               delay_analysis, context, worklist);
}

// Attempts to replace the given bit slice with a simpler or more canonical
// form. Returns true if the bit slice was replaced. Any newly created
// bit-slices are added to the worklist.
absl::StatusOr<bool> SimplifyBitSlice(
    BitSlice* bit_slice, const OptimizationPassOptions& options,
    const QueryEngine* query_engine, CriticalPathDelayAnalysis*& delay_analysis,
    OptimizationContext& context, std::deque<BitSlice*>* worklist) {
  const int64_t opt_level = options.opt_level;
  Node* operand = bit_slice->operand(0);
  BitsType* operand_type = operand->GetType()->AsBitsOrDie();

  // Creates a new bit slice and adds it to the worklist.
  auto make_bit_slice = [&](const SourceInfo& loc, Node* operand, int64_t start,
                            int64_t width) -> absl::StatusOr<BitSlice*> {
    XLS_ASSIGN_OR_RETURN(BitSlice * new_bit_slice,
                         bit_slice->function_base()->MakeNode<BitSlice>(
                             loc, operand, start, width));
    worklist->push_back(new_bit_slice);
    return new_bit_slice;
  };

  if (bit_slice->width() == 0) {
    return SimplifyZeroWidthSlice(bit_slice);
  }

  // A full width slice is a nop.
  if (bit_slice->start() == 0 &&
      bit_slice->width() == operand_type->bit_count()) {
    XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(operand));
    return true;
  }

  // A slice of a slice can be replaced by a single slice.
  //    BitSlice(BitSlice(val, ...), ...) -> BitSlice(val, ...)
  if (operand->Is<BitSlice>()) {
    BitSlice* operand_bit_slice = operand->As<BitSlice>();
    XLS_ASSIGN_OR_RETURN(BitSlice * new_bitslice,
                         make_bit_slice(bit_slice->loc(), operand->operand(0),
                                        /*start=*/bit_slice->start() +
                                            operand_bit_slice->start(),
                                        /*width=*/bit_slice->width()));
    VLOG(3) << absl::StreamFormat(
        "Replacing bitslice(bitslice(x)) => bitslice(x): %s",
        bit_slice->GetName());
    XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(new_bitslice));
    return true;
  }

  // A slice can be hoisted above a concat. The new concat will have a subset of
  // the original concats operands. The first and last operand of the concat may
  // themselves be sliced. Example:
  //
  //   BitSlice(Concat(a, b, c, d), ..) -> Concat(BitSlice(b), c, BitSlice(d))
  //
  if (NarrowingEnabled(opt_level) && operand->Is<Concat>()) {
    Concat* concat = operand->As<Concat>();
    std::vector<Node*> new_operands;
    // Inclusive bounds of the start/end of the bit slice. Values are bit
    // indices within the output of the concat.
    const int64_t slice_start = bit_slice->start();
    const int64_t slice_end = bit_slice->start() + bit_slice->width() - 1;

    // Start index of the current operand in the iteration.
    int64_t operand_start = 0;

    // Iterate through the operands in reverse order because this is the
    // increasing order of bit indices.
    for (int64_t i = concat->operand_count() - 1; i >= 0; --i) {
      Node* concat_operand = concat->operand(i);
      const int64_t concat_operand_width = concat_operand->BitCountOrDie();
      // Inclusive bound on the bit offset of the operand in the concat
      // operation.
      const int64_t operand_end = operand_start + concat_operand_width - 1;

      if (operand_start > slice_end) {
        // Operand (and all subsequent operands) is entirely after the end of
        // the slice.
        break;
      }

      if (slice_start > operand_end) {
        // Operand is entirely before the beginning of the slice (lower bit
        // index).
      } else if (slice_start <= operand_start && slice_end >= operand_end) {
        // Operand is entirely within the slice.
        new_operands.push_back(concat_operand);
      } else {
        // Operand is partially within the slice. Slice out the part of the
        // operand which is within the slice and add it to the list of operands
        // for the replacement concat.
        const int64_t operand_slice_start =
            std::max(slice_start, operand_start);
        const int64_t operand_slice_end = std::min(slice_end, operand_end);
        XLS_ASSIGN_OR_RETURN(
            Node * operand_slice,
            make_bit_slice(bit_slice->loc(), concat_operand,
                           /*start=*/operand_slice_start - operand_start,
                           operand_slice_end - operand_slice_start + 1));
        new_operands.push_back(operand_slice);
      }
      operand_start += concat_operand_width;
    }
    absl::c_reverse(new_operands);
    VLOG(3) << absl::StreamFormat(
        "Replacing bitslice(concat(...)) => concat(bitslice(), ...): %s",
        bit_slice->GetName());
    // Preserve `concat`'s source location (and its assigned name if `bit_slice`
    // is unnamed, such as a synthetic narrowing slice) on the narrowed concat,
    // rather than using `ReplaceUsesWithNew` which would overwrite them with
    // `bit_slice`'s location and name.
    XLS_ASSIGN_OR_RETURN(Concat * new_concat,
                         bit_slice->function_base()->MakeNode<Concat>(
                             concat->loc(), new_operands));
    XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(new_concat));
    if (!new_concat->HasAssignedName() && concat->HasAssignedName()) {
      new_concat->SetName(concat->GetNameView());
    }
    return true;
  }

  // Simplify single-bit slices of add/sub via carry/borrow extraction before
  // general slice pushing.
  XLS_ASSIGN_OR_RETURN(
      bool add_sub_changed,
      SimplifyBitSliceOfAddOrSub(bit_slice, options, query_engine,
                                 delay_analysis, context, worklist));
  if (add_sub_changed) {
    return true;
  }

  // Bit slice that is the sole consumer of an op can often lead the slice to
  // propagate into the operands to reduce the work the op has to do.
  if (NarrowingEnabled(opt_level) && HasSingleUse(operand)) {
    // For bitwise operations we can always slice the operands (because it's a
    // bit-parallel operation).
    //
    // For arithmetic operations that carry low bits into high bits, where the
    // slice starts at the LSb, we can slice the operands instead of the output.
    // (Note this is not possible for operations that carry high bits into low
    // bits like right shifts.)
    //
    // Note we can't simplify a shll without clamping the RHS; e.g.
    //
    //    x: bits[4]
    //    y: bits[4]
    //    (x << y)[2:0]
    //
    // Where "y = 8" would cause the shift amount to go from "total" to "zero"
    // if we sliced the "y" value.
    bool low_bits_of_arith_output =
        bit_slice->start() == 0 &&
        (operand->op() == Op::kAdd || operand->op() == Op::kSub ||
         operand->op() == Op::kNeg);
    if (OpIsBitWise(operand->op()) || low_bits_of_arith_output) {
      std::vector<Node*> sliced_operands;
      for (Node* o : operand->operands()) {
        XLS_ASSIGN_OR_RETURN(Node * new_operand,
                             make_bit_slice(o->loc(), o, bit_slice->start(),
                                            bit_slice->width()));
        sliced_operands.push_back(new_operand);
      }
      XLS_ASSIGN_OR_RETURN(Node * pre_sliced, operand->Clone(sliced_operands));
      VLOG(3) << absl::StreamFormat(
          "Replacing bitslice(op(...)) => op(bitslice(), bitslice(), ...): %s",
          bit_slice->GetName());
      XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(pre_sliced));
      return true;
    }
  }

  // Hoist slices above sign-extends. Let:
  //
  //   X = ...
  //   ext = sign_ext(X, new_width=nw)
  //   slice = bit_slice(ext, start=s, width=w)
  //
  // Represent ext as 'ssssssssXXXXXXXX' where the 's's are the extended sign
  // bits and the 'X's are the bits of the value being extended. Depending on
  // where the slice falls relative to the sign bit:
  //
  //   * Slice entirely in sign-extend operand:
  //
  //       ssssssssssssXXXXXXXXXXXX
  //                    | slice |
  //
  //     Transformation: replace the slice of the sign-extend with a slice of X
  //     (the sign-extend's operand).
  //
  //   * Slice spans the sign bit of the sign-extend operand:
  //
  //       ssssssssssssXXXXXXXXXXXX
  //              | slice |
  //
  //     Transformation: slice the most-significant bits from X and sign-extend
  //     the result.
  //
  //   * Slice is entirely within the sign-extended bits:
  //
  //       ssssssssssssXXXXXXXXXXXX
  //        | slice |
  //
  //     Transformation: slice the sign bit from X and sign-extend the result.
  //
  // To avoid introducing an additional sign-extension, the second and third
  // transformations are only performed if the bit-slice is the only user of the
  // sign-extend.
  if (NarrowingEnabled(opt_level) &&
      bit_slice->operand(0)->op() == Op::kSignExt) {
    ExtendOp* ext = bit_slice->operand(0)->As<ExtendOp>();
    Node* x = ext->operand(0);
    int64_t x_bit_count = x->BitCountOrDie();
    if (bit_slice->start() + bit_slice->width() <= x_bit_count) {
      // Slice entirely inside sign-extend's operand.
      XLS_ASSIGN_OR_RETURN(
          Node * replacement,
          make_bit_slice(bit_slice->loc(), x, bit_slice->start(),
                         bit_slice->width()));
      VLOG(3) << absl::StreamFormat(
          "Replacing bitslice(ext(x)) => bitslice(x): %s",
          bit_slice->GetName());
      XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(replacement));
      return true;
    }
    if (HasSingleUse(ext)) {
      if (bit_slice->start() < x_bit_count) {
        // Slice straddles the sign bit.
        XLS_ASSIGN_OR_RETURN(
            Node * x_slice,
            make_bit_slice(bit_slice->loc(), x, /*start=*/bit_slice->start(),
                           /*width=*/x_bit_count - bit_slice->start()));
        VLOG(3) << absl::StreamFormat(
            "Replacing bitslice(ext(x)) => ext(bitslice(x)): %s",
            bit_slice->GetName());
        XLS_RETURN_IF_ERROR(
            bit_slice
                ->ReplaceUsesWithNew<ExtendOp>(
                    x_slice,
                    /*new_bit_count=*/bit_slice->BitCountOrDie(), Op::kSignExt)
                .status());
      } else {
        // Slice includes only the extended bits.
        XLS_ASSIGN_OR_RETURN(
            Node * x_sign_bit,
            make_bit_slice(bit_slice->loc(), x,
                           /*start=*/x_bit_count - 1, /*width=*/1));
        VLOG(3) << absl::StreamFormat(
            "Replacing bitslice(signext(x)) => ext(signbit(x)): %s",
            bit_slice->GetName());
        XLS_RETURN_IF_ERROR(
            bit_slice
                ->ReplaceUsesWithNew<ExtendOp>(
                    x_sign_bit,
                    /*new_bit_count=*/bit_slice->BitCountOrDie(), Op::kSignExt)
                .status());
      }
      return true;
    }
  }

  // Are all users of the operand slices entirely contained within this slice?
  // If so, we may be able to narrow the operand & eliminate this slice.
  auto all_operand_users_are_subslices = [operand, bit_slice] {
    return !operand->function_base()->HasImplicitUse(operand) &&
           absl::c_all_of(operand->users(), [bit_slice](Node* user) {
             return user->Is<BitSlice>() &&
                    user->As<BitSlice>()->start() >= bit_slice->start() &&
                    user->As<BitSlice>()->start() +
                            user->As<BitSlice>()->width() <=
                        bit_slice->start() + bit_slice->width();
           });
  };

  // Hoist slices above left shift if the slice starts at zero and above right
  // shifts if the slice ends at the MSB. Only perform this if all users are
  // slices entirely contained within this slice.
  if (((bit_slice->start() == 0 && operand->op() == Op::kShll) ||
       ((bit_slice->start() + bit_slice->width() == operand->BitCountOrDie()) &&
        (operand->op() == Op::kShrl || operand->op() == Op::kShra))) &&
      all_operand_users_are_subslices()) {
    Node* shift = operand;
    Node* to_shift = shift->operand(0);
    Node* shift_amount = shift->operand(1);
    // Attach `to_shift->loc()` to the hoisted slice and `shift->loc()` to the
    // narrowed shift (rather than `bit_slice->loc()`, which may be empty if
    // created by a narrowing pass or point to a downstream consumer) so each
    // narrowed upstream node retains its original source location as the slice
    // propagates up the graph.
    XLS_ASSIGN_OR_RETURN(
        Node * sliced_to_shift,
        make_bit_slice(to_shift->loc(), to_shift, bit_slice->start(),
                       bit_slice->width()));
    VLOG(3) << absl::StreamFormat(
        "Replacing bitslice(shift(x, y)) => shift(bitslice(x), y): %s",
        bit_slice->GetName());
    XLS_ASSIGN_OR_RETURN(
        BinOp * new_shift,
        bit_slice->function_base()->MakeNode<BinOp>(
            shift->loc(), sliced_to_shift, shift_amount, shift->op()));
    XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(new_shift));
    if (!new_shift->HasAssignedName() && shift->HasAssignedName()) {
      new_shift->SetName(shift->GetNameView());
    }
    std::vector<Node*> users(operand->users().begin(), operand->users().end());
    for (Node* user : users) {
      if (user == bit_slice) {
        continue;
      }
      VLOG(3) << absl::StreamFormat("Replacing %s with %s in: %s",
                                    operand->GetName(), new_shift->GetName(),
                                    user->ToString());
      XLS_ASSIGN_OR_RETURN(
          BitSlice * new_user,
          make_bit_slice(user->loc(), new_shift,
                         user->As<BitSlice>()->start() - bit_slice->start(),
                         user->As<BitSlice>()->width()));
      XLS_RETURN_IF_ERROR(user->ReplaceUsesWith(new_user));
    }
    return true;
  }

  // Combine slices with decode if the slice starts at zero. Only perform this
  // if all users are slices entirely contained within this slice.
  if (bit_slice->start() == 0 && operand->op() == Op::kDecode &&
      !operand->function_base()->HasImplicitUse(operand) &&
      all_operand_users_are_subslices()) {
    VLOG(3) << absl::StreamFormat(
        "Replacing bitslice(decode(x), 0, %d) => decode<u%d>(x): %s",
        bit_slice->width(), bit_slice->width(), bit_slice->GetName());
    XLS_ASSIGN_OR_RETURN(Decode * new_decode,
                         bit_slice->ReplaceUsesWithNew<Decode>(
                             operand->operand(0), bit_slice->width()));
    std::vector<Node*> users(operand->users().begin(), operand->users().end());
    for (Node* user : users) {
      if (user == bit_slice) {
        continue;
      }
      VLOG(3) << absl::StreamFormat("Replacing %s with %s in: %s",
                                    operand->GetName(), new_decode->GetName(),
                                    user->ToString());
      XLS_ASSIGN_OR_RETURN(
          BitSlice * new_user,
          make_bit_slice(user->loc(), new_decode,
                         user->As<BitSlice>()->start() - bit_slice->start(),
                         user->As<BitSlice>()->width()));
      XLS_RETURN_IF_ERROR(user->ReplaceUsesWith(new_user));
    }
    return true;
  }

  // Hoist slices above selects, priority-selects, and one-hot-selects. Only
  // perform this if all users are slices entirely contained within this slice.
  if (NarrowingEnabled(opt_level) &&
      (operand->Is<Select>() || operand->Is<OneHotSelect>() ||
       operand->Is<PrioritySelect>()) &&
      all_operand_users_are_subslices()) {
    Node* select = operand;
    std::vector<Node*> new_operands;
    // Operand 0 is the selector in all Select/PrioritySelect/OneHotSelect
    // operations and is unchanged.
    new_operands.push_back(select->operand(0));
    // The remaining operands are the cases and should all be sliced. Use each
    // case operand's `loc()` (matching the bitwise/arithmetic hoisting above)
    // rather than `bit_slice->loc()` so that as the hoisted slices propagate
    // into each arm, they preserve that arm's source location rather than
    // stamping the downstream (or synthetic) slice's location onto every case.
    for (int64_t i = 1; i < select->operand_count(); ++i) {
      XLS_ASSIGN_OR_RETURN(
          Node * sliced_operand,
          make_bit_slice(select->operand(i)->loc(), select->operand(i),
                         bit_slice->start(), bit_slice->width()));

      new_operands.push_back(sliced_operand);
    }
    XLS_ASSIGN_OR_RETURN(Node * new_select, select->Clone(new_operands));
    VLOG(3) << absl::StreamFormat(
        "Replacing bitslice(%s(s, [...])) => %s(s, [bitslice(), ...]): %s",
        xls::OpToString(select->op()), xls::OpToString(new_select->op()),
        bit_slice->GetName());
    XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(new_select));
    std::vector<Node*> users(operand->users().begin(), operand->users().end());
    for (Node* user : users) {
      if (user == bit_slice) {
        continue;
      }
      VLOG(3) << absl::StreamFormat("Replacing %s with %s in: %s",
                                    operand->GetName(), new_select->GetName(),
                                    user->ToString());
      XLS_ASSIGN_OR_RETURN(
          BitSlice * new_user,
          make_bit_slice(user->loc(), new_select,
                         user->As<BitSlice>()->start() - bit_slice->start(),
                         user->As<BitSlice>()->width()));
      XLS_RETURN_IF_ERROR(user->ReplaceUsesWith(new_user));
    }
    return true;
  }

  return false;
}

// Replace bit slice updates with out-of-bounds start indices with a no-op.
absl::StatusOr<bool> SimplifyOutOfBoundsBitSliceUpdate(
    BitSliceUpdate* update, QueryEngine* query_engine) {
  int64_t operand_width = update->to_update()->BitCountOrDie();

  const Bits min_start = query_engine->MinUnsignedValue(update->start());
  if (bits_ops::ULessThan(min_start, operand_width)) {
    return false;
  }

  VLOG(3) << absl::StreamFormat(
      "Removing known-out-of-bounds bit-slice-update %s", update->GetName());
  XLS_RETURN_IF_ERROR(update->ReplaceUsesWith(update->to_update()));
  return true;
}

// Creates a node equivalent to a bit slice update of `to_update` starting at
// `start` with the given `update_value`. Per documentation, out-of-bounds bits
// are ignored.
absl::StatusOr<Node*> EquivalentStaticBitSliceUpdate(
    Node* to_update, const Value& start, Node* update_value,
    const SourceInfo& loc = SourceInfo()) {
  int64_t orig_width = to_update->BitCountOrDie();
  int64_t update_width = update_value->BitCountOrDie();

  XLS_RET_CHECK(start.IsBits());
  if (bits_ops::UGreaterThanOrEqual(start.bits(), orig_width)) {
    // Bit slice update is entirely out of bounds. This is a no-op.
    return to_update;
  }
  int64_t start_index = static_cast<int64_t>(*start.bits().ToUint64());

  std::vector<Node*> concat_operands;
  if (start_index + update_width < orig_width) {
    // Bit slice update is entirely in bounds and the most-significant
    // bit(s) of the original vector are not updated.
    //
    //            0                              N
    //  original: |==============================|
    //  update  :      |=============|
    //
    //
    //  concat(bitslice(original, start=0), update, bitslice(original, ...)
    XLS_ASSIGN_OR_RETURN(
        Node * slice, to_update->function_base()->MakeNode<BitSlice>(
                          loc, to_update,
                          /*start=*/start_index + update_width,
                          /*width=*/orig_width - (start_index + update_width)));
    concat_operands.push_back(slice);
    concat_operands.push_back(update_value);
  } else if (start_index + update_width == orig_width) {
    // Bit slice update extends right up to end of updated vector.
    //
    //            0                              N
    //  original: |==============================|
    //  update  :                  |=============|
    //
    //
    //  concat(bitslice(original, start=0), update)
    concat_operands.push_back(update_value);
  } else {
    // The update value is partially out of bounds.
    //
    //            0                              N
    //  original: |==============================|
    //  update  :                       |=============|
    //
    //
    //  concat(bitslice(original, start=0), bitslice(update))
    XLS_RET_CHECK_GT(start_index + update_width, orig_width);
    int64_t excess = start_index + update_width - orig_width;
    XLS_ASSIGN_OR_RETURN(Node * slice,
                         to_update->function_base()->MakeNode<BitSlice>(
                             loc, update_value,
                             /*start=*/0,
                             /*width=*/update_width - excess));
    concat_operands.push_back(slice);
  }
  if (start_index > 0) {
    XLS_ASSIGN_OR_RETURN(
        Node * slice,
        to_update->function_base()->MakeNode<BitSlice>(loc, to_update,
                                                       /*start=*/0,
                                                       /*width=*/start_index));
    concat_operands.push_back(slice);
  }

  if (concat_operands.size() == 1) {
    return concat_operands.front();
  }
  return to_update->function_base()->MakeNode<Concat>(loc, concat_operands);
}

// Replace bit_slice_update operations where the start index is constant with
// bit slices and concats.
absl::StatusOr<bool> SimplifyLiteralBitSliceUpdate(BitSliceUpdate* update,
                                                   QueryEngine* query_engine) {
  const std::optional<Value> start = query_engine->KnownValue(update->start());
  if (!start.has_value()) {
    return false;
  }
  VLOG(3) << absl::StreamFormat(
      "Replacing bitslice update %s with constant start index with concat "
      "and bitslice operations",
      update->GetName());
  XLS_ASSIGN_OR_RETURN(
      Node * new_update,
      EquivalentStaticBitSliceUpdate(update->to_update(), *start,
                                     update->update_value(), update->loc()));
  XLS_RETURN_IF_ERROR(update->ReplaceUsesWith(new_update));
  return true;
}

bool IsSelectOfLiterals(GenericSelect sel, QueryEngine* query_engine) {
  // Only allow OneHotSelect if the selector is actually one-hot.
  if (sel.kind() == GenericSelect::Kind::kOneHotSel &&
      !query_engine->ExactlyOneBitTrue(sel.selector())) {
    return false;
  }

  auto is_literal_or_select_of_literals = [&](Node* node) {
    if (query_engine->IsFullyKnown(node)) {
      return true;
    }
    if (!GenericSelect::IsSelect(node)) {
      return false;
    }
    absl::StatusOr<GenericSelect> node_sel = GenericSelect::From(node);
    CHECK_OK(node_sel);
    return IsSelectOfLiterals(*std::move(node_sel), query_engine);
  };

  if (!absl::c_all_of(sel.cases(), [&](Node* case_value) {
        return is_literal_or_select_of_literals(case_value);
      })) {
    return false;
  }
  if (sel.default_value().has_value()) {
    return is_literal_or_select_of_literals(*sel.default_value());
  }
  return true;
}

absl::StatusOr<Node*> LiftThroughSelectsOfLiterals(
    Node* node, QueryEngine* query_engine,
    const std::function<absl::StatusOr<Node*>(const Value&)>& lift_to_literal) {
  if (std::optional<Value> known_value = query_engine->KnownValue(node);
      known_value.has_value()) {
    return lift_to_literal(*known_value);
  }

  XLS_ASSIGN_OR_RETURN(GenericSelect sel, GenericSelect::From(node));

  std::vector<Node*> new_cases;
  std::optional<Node*> new_default_value = std::nullopt;
  new_cases.reserve(sel.cases().size());
  for (Node* case_value : sel.cases()) {
    XLS_ASSIGN_OR_RETURN(Node * new_case_value,
                         LiftThroughSelectsOfLiterals(case_value, query_engine,
                                                      lift_to_literal));
    new_cases.push_back(new_case_value);
  }
  if (sel.default_value().has_value()) {
    XLS_ASSIGN_OR_RETURN(new_default_value, LiftThroughSelectsOfLiterals(
                                                *sel.default_value(),
                                                query_engine, lift_to_literal));
  }

  return sel.CloneSelectLike(sel.selector(), new_cases, new_default_value);
}

// Hoist bit slice updates above selects of literals, where they can be turned
// into static operations.
absl::StatusOr<bool> SimplifySelectOfLiteralsBitSliceUpdate(
    BitSliceUpdate* update, QueryEngine* query_engine) {
  Node* start = update->start();
  if (!GenericSelect::IsSelect(start)) {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(GenericSelect sel, GenericSelect::From(start));
  if (!IsSelectOfLiterals(sel, query_engine)) {
    return false;
  }

  VLOG(3) << absl::StreamFormat(
      "Hoisting bit-slice-update %s into its start (a select of literals)",
      update->GetName());
  XLS_ASSIGN_OR_RETURN(Node * rewritten_slice,
                       LiftThroughSelectsOfLiterals(
                           start, query_engine,
                           [&](const Value& literal) -> absl::StatusOr<Node*> {
                             return EquivalentStaticBitSliceUpdate(
                                 update->to_update(),
                                 /*start=*/literal, update->update_value(),
                                 update->loc());
                           }));
  XLS_RETURN_IF_ERROR(update->ReplaceUsesWith(rewritten_slice));
  return true;
}

// Replace dynamic bit slices with out-of-bounds start indices with a literal
// zero.
absl::StatusOr<bool> SimplifyOutOfBoundsDynamicBitSlice(
    DynamicBitSlice* bit_slice, QueryEngine* query_engine) {
  int64_t result_width = bit_slice->width();
  int64_t operand_width = bit_slice->to_slice()->BitCountOrDie();

  const Bits min_start = query_engine->MinUnsignedValue(bit_slice->start());
  if (bits_ops::ULessThan(min_start, operand_width)) {
    return false;
  }

  VLOG(3) << absl::StreamFormat(
      "Replacing known-out-of-bounds dynamic bitslice %s with literal zero",
      bit_slice->GetName());
  XLS_RETURN_IF_ERROR(
      bit_slice->ReplaceUsesWithNew<Literal>(Value(UBits(0, result_width)))
          .status());
  return true;
}

// Creates a static-slice node equivalent to a dynamic bit slice of `to_slice`
// starting at `start` with the given `width`. Per documentation, this means
// that any bits sliced past the end of `to_slice` are treated as zeros.
absl::StatusOr<Node*> EquivalentStaticBitSlice(
    Node* to_slice, const Value& start, int64_t width,
    const SourceInfo& loc = SourceInfo()) {
  int64_t operand_width = to_slice->BitCountOrDie();

  XLS_RET_CHECK(start.IsBits());
  if (bits_ops::UGreaterThanOrEqual(start.bits(), operand_width)) {
    return to_slice->function_base()->MakeNode<Literal>(loc,
                                                        Value(UBits(0, width)));
  }
  int64_t start_index = static_cast<int64_t>(*start.bits().ToUint64());

  XLS_ASSIGN_OR_RETURN(Node * static_slice,
                       to_slice->function_base()->MakeNode<BitSlice>(
                           loc, to_slice,
                           /*start=*/start_index,
                           /*width=*/
                           std::min(width, operand_width - start_index)));
  if (static_slice->BitCountOrDie() < width) {
    XLS_ASSIGN_OR_RETURN(static_slice,
                         to_slice->function_base()->MakeNode<ExtendOp>(
                             loc, static_slice, width, Op::kZeroExt));
  }
  return static_slice;
}

// Replace dynamic bit slices with literal starts with a static bit slice.
absl::StatusOr<bool> SimplifyLiteralDynamicBitSlice(DynamicBitSlice* bit_slice,
                                                    QueryEngine* query_engine) {
  const std::optional<Value> start =
      query_engine->KnownValue(bit_slice->start());
  if (!start.has_value()) {
    return false;
  }

  XLS_ASSIGN_OR_RETURN(
      Node * static_slice,
      EquivalentStaticBitSlice(bit_slice->to_slice(), *start,
                               bit_slice->width(), bit_slice->loc()));
  VLOG(3) << absl::StreamFormat(
      "Replacing dynamic bitslice %s with static equivalent",
      bit_slice->GetName());
  XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(static_slice));
  return true;
}

// Hoist dynamic bit slices above selects of literals, where they can be
// turned into static bit slices. For example:
//
//   ...
//   start1: bits[32] = literal(value=5)
//   start2: bits[32] = literal(value=25)
//   p: bits[32] = select(x, cases=[start1, start2])
//   q: bits[45] = dynamic_bit_slice(to_slice, p, width=45)
//   ...
//
// becomes:
//
//   ...
//   slice1: bits[45] = bit_slice(to_slice, start=5, width=45)
//   slice2: bits[45] = bit_slice(to_slice, start=25, width=45)
//   q: bits[45] = select(x, cases=[slice1, slice2])
//   ...
//
absl::StatusOr<bool> SimplifySelectOfLiteralsDynamicBitSlice(
    DynamicBitSlice* bit_slice, QueryEngine* query_engine) {
  Node* start = bit_slice->start();
  if (!GenericSelect::IsSelect(start)) {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(GenericSelect sel, GenericSelect::From(start));
  if (!IsSelectOfLiterals(sel, query_engine)) {
    return false;
  }

  VLOG(3) << absl::StreamFormat(
      "Hoisting dynamic bitslice %s into its start (a select of literals)",
      bit_slice->GetName());
  XLS_ASSIGN_OR_RETURN(Node * rewritten_slice,
                       LiftThroughSelectsOfLiterals(
                           start, query_engine,
                           [&](const Value& literal) -> absl::StatusOr<Node*> {
                             return EquivalentStaticBitSlice(
                                 bit_slice->to_slice(),
                                 /*start=*/literal, bit_slice->width(),
                                 bit_slice->loc());
                           }));
  XLS_RETURN_IF_ERROR(bit_slice->ReplaceUsesWith(rewritten_slice));
  return true;
}

// Optimize dynamic_bit_slice operations with a start index scaled by the
// width (where both evenly divide the bit count) by converting the bits[N]
// operand into an array, updating the array, and converting the result back.
absl::StatusOr<bool> SimplifyScaledDynamicBitSlice(DynamicBitSlice* bit_slice,
                                                   QueryEngine* query_engine) {
  int64_t bit_count = bit_slice->to_slice()->BitCountOrDie();
  int64_t width = bit_slice->width();
  Node* start = bit_slice->start();

  XLS_ASSIGN_OR_RETURN(std::optional<Node*> index,
                       GetUnscaledIndex(start, width, query_engine));
  if (!index.has_value()) {
    return false;
  }

  std::vector<Node*> array_elements;
  array_elements.reserve((bit_count / width) +
                         static_cast<int64_t>(bit_count % width != 0));
  for (int64_t element_start = 0; element_start < bit_count;
       element_start += width) {
    Node* array_element;
    if (element_start + width <= bit_count) {
      XLS_ASSIGN_OR_RETURN(array_element,
                           bit_slice->function_base()->MakeNode<BitSlice>(
                               bit_slice->loc(), bit_slice->to_slice(),
                               /*start=*/element_start,
                               /*width=*/width));
    } else {
      XLS_ASSIGN_OR_RETURN(Node * slice,
                           bit_slice->function_base()->MakeNode<BitSlice>(
                               bit_slice->loc(), bit_slice->to_slice(),
                               /*start=*/element_start,
                               /*width=*/bit_count - element_start));
      XLS_ASSIGN_OR_RETURN(
          array_element,
          bit_slice->function_base()->MakeNode<ExtendOp>(
              MergeLocs({bit_slice, slice}), slice, width, Op::kZeroExt));
    }
    array_elements.push_back(array_element);
  }

  // We would represent this as an ArrayIndex, but we need the past-the-end
  // value (if needed) to be zero rather than clamped to the last element.
  std::optional<Node*> past_the_end = std::nullopt;
  // How many items could we select from?
  uint64_t addressable_items =
      SaturatingLeftShift(uint64_t{1}, index.value()->BitCountOrDie()).result;
  if (addressable_items > array_elements.size()) {
    XLS_ASSIGN_OR_RETURN(past_the_end,
                         bit_slice->function_base()->MakeNode<Literal>(
                             bit_slice->loc(), Value(UBits(0, width))));
    addressable_items = array_elements.size();
  }
  XLS_ASSIGN_OR_RETURN(
      Node * select,
      bit_slice->ReplaceUsesWithNew<Select>(
          // We can't have inaccessible items as options in the select.
          *index, absl::MakeSpan(array_elements).subspan(0, addressable_items),
          /*default_value=*/past_the_end));
  VLOG(3) << absl::StreamFormat(
      "Replacing dynamic bit slice %s with constant-scaled start index with: "
      "select %s",
      bit_slice->GetName(), select->GetName());
  return true;
}

absl::StatusOr<bool> SimplifyDynamicBitSlice(DynamicBitSlice* bit_slice,
                                             QueryEngine* query_engine) {
  if (bit_slice->width() == 0) {
    return SimplifyZeroWidthSlice(bit_slice);
  }

  XLS_ASSIGN_OR_RETURN(
      bool oob_bit_slice_changed,
      SimplifyOutOfBoundsDynamicBitSlice(bit_slice, query_engine));
  if (oob_bit_slice_changed) {
    return true;
  }

  XLS_ASSIGN_OR_RETURN(bool literal_bit_slice_changed,
                       SimplifyLiteralDynamicBitSlice(bit_slice, query_engine));
  if (literal_bit_slice_changed) {
    return true;
  }

  XLS_ASSIGN_OR_RETURN(
      bool sol_bit_slice_changed,
      SimplifySelectOfLiteralsDynamicBitSlice(bit_slice, query_engine));
  if (sol_bit_slice_changed) {
    return true;
  }

  XLS_ASSIGN_OR_RETURN(bool scaled_bit_slice_changed,
                       SimplifyScaledDynamicBitSlice(bit_slice, query_engine));
  if (scaled_bit_slice_changed) {
    return true;
  }

  return false;
}

// Optimize bit_slice_update operations with a start index scaled by the width
// (where both evenly divide the bit count) by converting the bits[N] operand
// into an array, updating the array, and converting the result back.
absl::StatusOr<bool> SimplifyScaledBitSliceUpdate(BitSliceUpdate* update,
                                                  QueryEngine* query_engine) {
  int64_t bit_count = update->to_update()->BitCountOrDie();
  int64_t width = update->update_value()->BitCountOrDie();
  Node* start = update->start();

  XLS_ASSIGN_OR_RETURN(std::optional<Node*> index,
                       GetUnscaledIndex(start, width, query_engine));
  if (!index.has_value()) {
    return false;
  }

  std::vector<Node*> array_elements;
  array_elements.reserve((bit_count / width) +
                         static_cast<int64_t>(bit_count % width != 0));
  for (int64_t element_start = 0; element_start < bit_count;
       element_start += width) {
    Node* array_element;
    if (element_start + width <= bit_count) {
      XLS_ASSIGN_OR_RETURN(array_element,
                           update->function_base()->MakeNode<BitSlice>(
                               update->loc(), update->to_update(),
                               /*start=*/element_start,
                               /*width=*/width));
    } else {
      XLS_ASSIGN_OR_RETURN(Node * slice,
                           update->function_base()->MakeNode<BitSlice>(
                               update->loc(), update->to_update(),
                               /*start=*/element_start,
                               /*width=*/bit_count - element_start));
      XLS_ASSIGN_OR_RETURN(
          array_element,
          update->function_base()->MakeNode<ExtendOp>(
              MergeLocs({update, slice}), slice, width, Op::kZeroExt));
    }
    array_elements.push_back(array_element);
  }
  XLS_ASSIGN_OR_RETURN(Node * array, update->function_base()->MakeNode<Array>(
                                         update->loc(), array_elements,
                                         array_elements.front()->GetType()));

  XLS_ASSIGN_OR_RETURN(Node * array_update,
                       update->function_base()->MakeNode<ArrayUpdate>(
                           update->loc(), array, update->update_value(),
                           std::vector<Node*>({*index})));

  std::vector<Node*> updated_array_elements;
  updated_array_elements.reserve(array_elements.size());
  const int64_t index_width =
      array_elements.size() > 1
          ? Bits::MinBitCountUnsigned(array_elements.size() - 1)
          : 1;
  for (int64_t i = 0; i < array_elements.size(); ++i) {
    XLS_ASSIGN_OR_RETURN(
        Literal * element_index,
        array_update->function_base()->MakeNode<Literal>(
            array_update->loc(), Value(UBits(i, index_width))));
    XLS_ASSIGN_OR_RETURN(Node * updated_array_element,
                         array_update->function_base()->MakeNode<ArrayIndex>(
                             array_update->loc(), array_update,
                             /*indices=*/std::vector<Node*>({element_index})));
    if (bit_count - (i * width) < width) {
      CHECK_EQ(i, array_elements.size() - 1);

      // Disregard any bits past the end of the original bit vector.
      XLS_ASSIGN_OR_RETURN(updated_array_element,
                           array_update->function_base()->MakeNode<BitSlice>(
                               MergeLocs({array_update, updated_array_element}),
                               updated_array_element,
                               /*start=*/0,
                               /*width=*/bit_count - (i * width)));
    }
    updated_array_elements.push_back(updated_array_element);
  }

  // Flip the order so the concat works correctly.
  absl::c_reverse(updated_array_elements);
  XLS_ASSIGN_OR_RETURN(Node * updated_bits, update->ReplaceUsesWithNew<Concat>(
                                                updated_array_elements));
  VLOG(3) << absl::StreamFormat(
      "Replacing bitslice update %s with constant-scaled start index with: "
      "array conversion %s, array update %s, and flattening %s",
      update->GetName(), array->GetName(), array_update->GetName(),
      updated_bits->GetName());
  return true;
}

absl::StatusOr<bool> SimplifyBitSliceUpdate(BitSliceUpdate* update,
                                            QueryEngine* query_engine) {
  XLS_ASSIGN_OR_RETURN(bool oob_update_changed,
                       SimplifyOutOfBoundsBitSliceUpdate(update, query_engine));
  if (oob_update_changed) {
    return true;
  }

  XLS_ASSIGN_OR_RETURN(bool literal_update_changed,
                       SimplifyLiteralBitSliceUpdate(update, query_engine));
  if (literal_update_changed) {
    return true;
  }

  XLS_ASSIGN_OR_RETURN(
      bool sol_update_changed,
      SimplifySelectOfLiteralsBitSliceUpdate(update, query_engine));
  if (sol_update_changed) {
    return true;
  }

  XLS_ASSIGN_OR_RETURN(bool scaled_bit_slice_changed,
                       SimplifyScaledBitSliceUpdate(update, query_engine));
  if (scaled_bit_slice_changed) {
    return true;
  }

  return false;
}

}  // namespace

RedundancyGuard BitSliceSimplificationPass::GetRedundancyGuard(
    const OptimizationPassOptions& options,
    OptimizationContext& context) const {
  return RedundancyGuard::CanSkip(absl::StrFormat(
      "O%d,delay_%s,area_%s", options.opt_level,
      options.delay_estimator ? options.delay_estimator->name() : "none",
      options.area_estimator ? options.area_estimator->name() : "none"));
}

absl::StatusOr<bool> BitSliceSimplificationPass::RunOnFunctionBaseInternal(
    FunctionBase* f, const OptimizationPassOptions& options,
    PassResults* results, OptimizationContext& context) const {
  bool changed = false;

  XLS_ASSIGN_OR_RETURN(UnionQueryEngine query_engine,
                       GetQueryEngine(f, options.opt_level, context));
  CriticalPathDelayAnalysis* delay_analysis = nullptr;

  // Iterating through these operations in reverse topological order makes sure
  // we don't need to re-populate the query engine between nodes.
  //
  // Also, since these simplifications never generate more nodes of the same
  // type, we don't need to worry about running them to fixed-point.
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> reverse_topo_sort_nodes,
                       context.ReverseTopoSort(f));
  for (Node* node : reverse_topo_sort_nodes) {
    bool node_changed = false;
    if (node->Is<DynamicBitSlice>()) {
      XLS_ASSIGN_OR_RETURN(
          node_changed,
          SimplifyDynamicBitSlice(node->As<DynamicBitSlice>(), &query_engine));
    } else if (node->Is<BitSliceUpdate>()) {
      XLS_ASSIGN_OR_RETURN(
          node_changed,
          SimplifyBitSliceUpdate(node->As<BitSliceUpdate>(), &query_engine));
    }

    if (node_changed) {
      changed = true;
    }
  }

  std::deque<BitSlice*> worklist;
  for (Node* node : f->nodes()) {
    if (node->Is<BitSlice>()) {
      worklist.push_back(node->As<BitSlice>());
    }
  }
  while (!worklist.empty()) {
    BitSlice* bit_slice = worklist.front();
    worklist.pop_front();
    XLS_ASSIGN_OR_RETURN(bool node_changed,
                         SimplifyBitSlice(bit_slice, options, &query_engine,
                                          delay_analysis, context, &worklist));
    changed = changed || node_changed;
  }

  return changed;
}

}  // namespace xls
