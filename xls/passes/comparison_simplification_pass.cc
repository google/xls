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

#include "xls/passes/comparison_simplification_pass.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_ops.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/value.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/partial_info_query_engine.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/stateless_query_engine.h"

namespace xls {
namespace {

constexpr int64_t kMaxRangeEquivalenceIntervals = 32;

// An abstraction representing the condition that node `node` holds a value in
// `range`.
struct RangeEquivalence {
  Node* node;
  IntervalSet range;
};

// If `eq.node` is a `bit_slice(target, 0, N)` and the high bits of `target`
// above `N` take at most two possible values (e.g., a known constant prefix or
// a single unknown MSB), lifts `eq` to an equivalent range on `target`.
std::optional<RangeEquivalence> LiftLowBitSliceEquivalence(
    const RangeEquivalence& eq, Node* target,
    const PartialInfoQueryEngine& range_query_engine) {
  if (!eq.node->Is<BitSlice>()) {
    return std::nullopt;
  }
  BitSlice* slice = eq.node->As<BitSlice>();
  if (slice->operand(0) != target || slice->start() != 0 ||
      slice->width() == 0 || slice->width() >= target->BitCountOrDie()) {
    return std::nullopt;
  }
  const int64_t target_width = target->BitCountOrDie();
  const int64_t hi_width = target_width - slice->width();
  IntervalSet hi =
      interval_ops::BitSlice(range_query_engine.GetIntervals(target).Get({}),
                             slice->width(), hi_width);
  if (hi.IsEmpty()) {
    return std::nullopt;
  }
  std::optional<int64_t> hi_size = hi.Size();
  if (!hi_size.has_value() || *hi_size > 2) {
    return std::nullopt;
  }
  // Construct the lifted interval set directly rather than via
  // `interval_ops::Concat`, which calls `MinimizeIntervals` and could
  // over-approximate instead of preserving an exact equivalence.
  IntervalSet lifted(target_width);
  for (const Bits& prefix : hi.Values()) {
    for (const Interval& interval : eq.range.Intervals()) {
      lifted.AddInterval(
          Interval::Closed(bits_ops::Concat({prefix, interval.LowerBound()}),
                           bits_ops::Concat({prefix, interval.UpperBound()})));
    }
  }
  lifted.Normalize();
  if (lifted.NumberOfIntervals() > kMaxRangeEquivalenceIntervals) {
    return std::nullopt;
  }
  return RangeEquivalence{.node = target, .range = std::move(lifted)};
}

// Reduce the ranges of the given equivalences using the given reduction
// function. If the equivalences do not concern a common node (even after
// lifting low bit-slices to the widest operand node), return nullopt. If
// `complement` is true then the range is complemented before returning.
std::optional<RangeEquivalence> ReduceEquivalence(
    Node* node, absl::Span<const RangeEquivalence> equivalences,
    const std::function<IntervalSet(const IntervalSet&, const IntervalSet&)>&
        reduce,
    bool complement, const PartialInfoQueryEngine& range_query_engine) {
  if (equivalences.empty()) {
    return std::nullopt;
  }
  // Pick the widest referenced node as the common target so narrower
  // `bit_slice(target, 0, N)` equivalences can be lifted to match it.
  Node* target = equivalences[0].node;
  for (const RangeEquivalence& eq : equivalences.subspan(1)) {
    if (eq.node->BitCountOrDie() > target->BitCountOrDie()) {
      target = eq.node;
    }
  }
  auto range_on_target =
      [&](const RangeEquivalence& eq) -> std::optional<IntervalSet> {
    if (eq.node == target) {
      return eq.range;
    }
    std::optional<RangeEquivalence> lifted =
        LiftLowBitSliceEquivalence(eq, target, range_query_engine);
    if (!lifted.has_value()) {
      return std::nullopt;
    }
    return std::move(lifted->range);
  };
  std::optional<IntervalSet> first = range_on_target(equivalences[0]);
  if (!first.has_value()) {
    return std::nullopt;
  }
  IntervalSet result = std::move(*first);
  for (int64_t i = 1; i < equivalences.size(); ++i) {
    std::optional<IntervalSet> next = range_on_target(equivalences[i]);
    if (!next.has_value()) {
      return std::nullopt;
    }
    result = reduce(result, *next);
    if (result.NumberOfIntervals() > kMaxRangeEquivalenceIntervals) {
      return std::nullopt;
    }
  }
  result.Normalize();
  if (complement) {
    result = IntervalSet::Complement(result);
  }
  if (result.NumberOfIntervals() > kMaxRangeEquivalenceIntervals) {
    return std::nullopt;
  }
  return RangeEquivalence{target, std::move(result)};
}

// Returns a range over which which the comparison `x < limit` holds.
IntervalSet MakeULtRange(const Bits& limit) {
  IntervalSet result(limit.bit_count());
  if (limit.IsZero()) {
    // ULt(x, 0) => empty range
    return result;
  }
  // ULt(x, C) => [0, C-1]
  result.AddInterval(
      Interval(Bits(limit.bit_count()), bits_ops::Decrement(limit)));
  result.Normalize();
  return result;
}

// Returns a range over which which the comparison `x > limit` holds.
IntervalSet MakeUGtRange(const Bits& limit) {
  IntervalSet result(limit.bit_count());
  if (limit.IsAllOnes()) {
    // ULt(x, MAX) => empty range
    return result;
  }
  // ULt(x, C) => [C+1, MAX]
  result.AddInterval(
      Interval(bits_ops::Increment(limit), Bits::AllOnes(limit.bit_count())));
  result.Normalize();
  return result;
}

// Returns a range equivalence for node `node` or std::nullopt if one cannot be
// determined.
std::optional<RangeEquivalence> ComputeRangeEquivalence(
    Node* node,
    const absl::flat_hash_map<Node*, RangeEquivalence>& equivalences,
    QueryEngine& query_engine,
    const PartialInfoQueryEngine& range_query_engine) {
  if (!node->GetType()->IsBits() || node->BitCountOrDie() != 1 ||
      (OpIsCompare(node->op()) && !node->operand(0)->GetType()->IsBits())) {
    return std::nullopt;
  }

  // A 1-bit MSB slice `bit_slice(x, W - 1, 1)` is equivalent to
  // `x in [2^(W - 1), 2^W - 1]`.
  if (node->Is<BitSlice>()) {
    BitSlice* slice = node->As<BitSlice>();
    Node* operand = slice->operand(0);
    const int64_t operand_width = operand->BitCountOrDie();
    if (operand_width >= 2 && slice->width() == 1 &&
        slice->start() == operand_width - 1) {
      Bits half = Bits::PowerOfTwo(operand_width - 1, operand_width);
      return RangeEquivalence{.node = operand,
                              .range = IntervalSet::Of({Interval::Closed(
                                  half, Bits::AllOnes(operand_width))})};
    }
    return std::nullopt;
  }

  // A compare operation with a literal operand trivially has a range
  // equivalence.
  if (OpIsCompare(node->op()) &&
      (query_engine.IsFullyKnown(node->operand(0)) ||
       query_engine.IsFullyKnown(node->operand(1)))) {
    Bits constant_operand;
    Node* other_operand;
    bool constant_on_rhs;
    if (query_engine.IsFullyKnown(node->operand(0))) {
      constant_operand = *query_engine.KnownValueAsBits(node->operand(0));
      other_operand = node->operand(1);
      constant_on_rhs = false;
    } else {
      constant_operand = *query_engine.KnownValueAsBits(node->operand(1));
      other_operand = node->operand(0);
      constant_on_rhs = true;
    }
    switch (node->op()) {
      case Op::kEq:
        return RangeEquivalence{
            .node = other_operand,
            .range = IntervalSet::Precise(constant_operand)};
      case Op::kNe:
        return RangeEquivalence{.node = other_operand,
                                .range = IntervalSet::Complement(
                                    IntervalSet::Precise(constant_operand))};
      // We only need to consider the strict comparisons (kUGt, kULt) because
      // canonicalization transforms non-strict comparisons (kULe, kUGe) with
      // literals into the strict form.
      case Op::kULt:
        // ULt(x, C)  =>  [0, C-1]
        // ULt(C, x)  =>  [C+1, MAX]
        return RangeEquivalence{.node = other_operand,
                                .range = constant_on_rhs
                                             ? MakeULtRange(constant_operand)
                                             : MakeUGtRange(constant_operand)};
      case Op::kUGt:
        // UGt(x, C)  =>  [C+1, MAX]
        // UGt(C, x)  =>  [0, C-1]
        return RangeEquivalence{.node = other_operand,
                                .range = constant_on_rhs
                                             ? MakeUGtRange(constant_operand)
                                             : MakeULtRange(constant_operand)};
      default:
        return std::nullopt;
    }
  }

  // Range equivalence for logical operations can be computed from the
  // equivalences (if any) of their operand.
  std::vector<RangeEquivalence> operand_equivalences;
  for (Node* operand : node->operands()) {
    if (!equivalences.contains(operand)) {
      return std::nullopt;
    }
    operand_equivalences.push_back(equivalences.at(operand));
  }
  switch (node->op()) {
    case Op::kAnd:
      return ReduceEquivalence(node, operand_equivalences,
                               IntervalSet::Intersect,
                               /*complement=*/false, range_query_engine);
    case Op::kOr:
      return ReduceEquivalence(node, operand_equivalences, IntervalSet::Combine,
                               /*complement=*/false, range_query_engine);
    case Op::kNot:
      // Not(x) is equivalent to Nand(x).
    case Op::kNand:
      return ReduceEquivalence(node, operand_equivalences,
                               IntervalSet::Intersect,
                               /*complement=*/true, range_query_engine);
    case Op::kNor:
      return ReduceEquivalence(node, operand_equivalences, IntervalSet::Combine,
                               /*complement=*/true, range_query_engine);
    case Op::kXor:
      return ReduceEquivalence(
          node, operand_equivalences,
          [](const IntervalSet& a, const IntervalSet& b) {
            return IntervalSet::Combine(
                IntervalSet::Intersect(a, IntervalSet::Complement(b)),
                IntervalSet::Intersect(IntervalSet::Complement(a), b));
          },
          /*complement=*/false, range_query_engine);
    default:
      break;
  }

  return std::nullopt;
}

// Returns the unique value in `[lo, hi]` with the maximum number of trailing
// zeros (which is also the largest power of two in `[lo, hi]` if one exists,
// including after stripping any shared leading prefix). Requires `0 < lo <=
// hi`.
Bits PickBoundaryWithMaxTrailingZeros(const Bits& lo, const Bits& hi) {
  if (lo == hi) {
    return lo;
  }
  const int64_t width = lo.bit_count();
  // Highest bit where `lo` and `hi` differ: lo[p] == 0 and hi[p] == 1.
  const int64_t p = width - 1 - bits_ops::Xor(lo, hi).CountLeadingZeros();
  // Either `lo` itself already has > p trailing zeros, or clearing bits
  // [p-1:0] of `hi` gives the unique value in (lo, hi] with p trailing zeros.
  if (lo.CountTrailingZeros() > p) {
    return lo;
  }
  return bits_ops::Concat({hi.Slice(p, width - p), Bits(p)});
}

// If `true_range` and `false_range` are separated by a single threshold `C`
// such that `x < C` holds on `true_range` and fails on `false_range`, returns
// the threshold in `[true_hi + 1, false_lo]` with the maximum number of
// trailing zeros. Both inputs must be non-empty.
std::optional<Bits> GetULtLimit(const IntervalSet& true_range,
                                const IntervalSet& false_range) {
  if (bits_ops::ULessThan(*true_range.UpperBound(),
                          *false_range.LowerBound())) {
    return PickBoundaryWithMaxTrailingZeros(
        bits_ops::Increment(*true_range.UpperBound()),
        *false_range.LowerBound());
  }
  return std::nullopt;
}

// If `true_range` and `false_range` are separated by a single threshold `C`
// such that `x > C` holds on `true_range` and fails on `false_range`, returns
// the threshold in `[false_hi, true_lo - 1]` with the maximum number of
// trailing ones. Both inputs must be non-empty.
std::optional<Bits> GetUGtLimit(const IntervalSet& true_range,
                                const IntervalSet& false_range) {
  if (bits_ops::ULessThan(*false_range.UpperBound(),
                          *true_range.LowerBound())) {
    // Maximizing trailing ones of C in [false_hi, true_lo - 1] is equivalent to
    // maximizing trailing zeros of B = C + 1 in [false_hi + 1, true_lo].
    return bits_ops::Decrement(PickBoundaryWithMaxTrailingZeros(
        bits_ops::Increment(*false_range.UpperBound()),
        *true_range.LowerBound()));
  }
  return std::nullopt;
}

// Hashable encapsulation of a comparison operation.
struct Comparison {
  Node* lhs;
  Node* rhs;
  Op op;

  friend bool operator==(const Comparison&, const Comparison&) = default;
  template <typename H>
  friend H AbslHashValue(H h, const Comparison& c) {
    return H::combine(std::move(h), c.lhs, c.rhs, c.op);
  }
};

// Removes a non-wrapping unit offset from an ordered comparison:
//   a < b + 1 => a <= b
//   a >= b + 1 => a > b
//   a <= b - 1 => a < b
//   a > b - 1 => a >= b
// The reversed and signed forms are handled in the same way.
absl::StatusOr<bool> SimplifyComparisonWithUnitOffset(
    CompareOp* compare, const QueryEngine& query_engine,
    OptimizationContext& context) {
  if (!compare->operand(0)->GetType()->IsBits() ||
      compare->operand(0)->BitCountOrDie() == 0 ||
      compare->OpIn({Op::kEq, Op::kNe})) {
    return false;
  }

  const int64_t width = compare->operand(0)->BitCountOrDie();
  const bool is_signed =
      compare->OpIn({Op::kSLt, Op::kSLe, Op::kSGt, Op::kSGe});
  for (int64_t adjusted_operand = 1; adjusted_operand >= 0;
       --adjusted_operand) {
    Op op = compare->op();
    if (adjusted_operand == 0) {
      XLS_ASSIGN_OR_RETURN(op, ReverseComparisonOp(op));
    }

    // With the adjusted operand on the right, the removable offset is +1 for
    // < and >=, and -1 for <= and >.
    const bool increment =
        op == Op::kULt || op == Op::kUGe || op == Op::kSLt || op == Op::kSGe;
    const Bits offset = increment ? UBits(1, width) : Bits::AllOnes(width);
    Node* adjusted = compare->operand(adjusted_operand);
    Node* base = nullptr;
    if (adjusted->op() == Op::kAdd) {
      if (query_engine.KnownValueAsBits(adjusted->operand(1)) == offset) {
        base = adjusted->operand(0);
      } else if (query_engine.KnownValueAsBits(adjusted->operand(0)) ==
                 offset) {
        base = adjusted->operand(1);
      }
    } else if (adjusted->op() == Op::kSub &&
               query_engine.KnownValueAsBits(adjusted->operand(1)) ==
                   bits_ops::Negate(offset)) {
      base = adjusted->operand(0);
    }
    if (base == nullptr) {
      continue;
    }

    // Unit offsets wrap only at the corresponding endpoint of the range.
    const Bits boundary =
        is_signed
            ? (increment ? Bits::MaxSigned(width) : Bits::MinSigned(width))
            : (increment ? Bits::AllOnes(width) : Bits(width));
    const PartialInfoQueryEngine* range_query_engine =
        context.SharedQueryEngine<PartialInfoQueryEngine>(
            compare->function_base());
    if (range_query_engine->Covers(base, boundary)) {
      continue;
    }

    // Inverting and reversing toggles strictness while preserving direction.
    XLS_ASSIGN_OR_RETURN(Op replacement_op, InvertComparisonOp(op));
    XLS_ASSIGN_OR_RETURN(replacement_op, ReverseComparisonOp(replacement_op));
    if (adjusted_operand == 0) {
      XLS_ASSIGN_OR_RETURN(replacement_op, ReverseComparisonOp(replacement_op));
    }
    VLOG(2) << "Removing non-wrapping unit offset from comparison: "
            << compare->ToString();
    XLS_RETURN_IF_ERROR(
        compare
            ->ReplaceUsesWithNew<CompareOp>(
                adjusted_operand == 0 ? base : compare->operand(0),
                adjusted_operand == 1 ? base : compare->operand(1),
                replacement_op)
            .status());
    return true;
  }
  return false;
}

// Replaces all comparisons which can be trivially derived from other
// comparisons. For example, assuming `a > b` already exists in the graph, then
// the following optimizations are possible:
//
//  b < a    =>    a > b
//  a <= b   =>  !(a > b)
//  b >= a   =>  !(a > b)
//
// This transformation saves a comparison at the (possible) cost of a single
// inverter which is a win. This optimization works across all comparison
// operations.
//
// Returns true if any transformations were performed.
absl::StatusOr<bool> TransformDerivedComparisons(FunctionBase* f,
                                                 OptimizationContext& context) {
  bool changed = false;
  absl::flat_hash_map<Comparison, Node*> comparisons;
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes, context.TopoSort(f));
  for (Node* node : topo_sort_nodes) {
    if (!node->Is<CompareOp>()) {
      continue;
    }
    // Try to replace with an op with commuted operands. Eg: a > b to b < a
    XLS_ASSIGN_OR_RETURN(Op commuted_op, ReverseComparisonOp(node->op()));
    Comparison commuted_comparison{
        .lhs = node->operand(1), .rhs = node->operand(0), .op = commuted_op};
    auto commuted_it = comparisons.find(commuted_comparison);
    if (commuted_it != comparisons.end()) {
      Node* equivalent_node = commuted_it->second;
      VLOG(2) << absl::StreamFormat(
          "Compare op is equivalent to op %s with commuted operands: %s",
          equivalent_node->GetName(), node->ToString());
      XLS_RETURN_IF_ERROR(node->ReplaceUsesWith(equivalent_node));
      changed = true;
      continue;
    }

    // Try to replace with an op with an inverted comparison.
    // Eg: a > b to !(a <= b)
    XLS_ASSIGN_OR_RETURN(Op inverted_op, InvertComparisonOp(node->op()));
    Comparison inverted_comparison{
        .lhs = node->operand(0), .rhs = node->operand(1), .op = inverted_op};
    auto inverted_it = comparisons.find(inverted_comparison);
    if (inverted_it != comparisons.end()) {
      Node* inverted_node = inverted_it->second;
      VLOG(2) << absl::StreamFormat("Compare op is inversion of op %s: %s",
                                    inverted_node->GetName(), node->ToString());
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<UnOp>(inverted_node, Op::kNot).status());
      changed = true;
      continue;
    }

    // Try to replace with an op with an inverted and commuted comparison.
    // Eg: a > b to !(b >= a)
    XLS_ASSIGN_OR_RETURN(Op commuted_and_inverted_op,
                         InvertComparisonOp(commuted_op));
    Comparison commuted_and_inverted_comparison{.lhs = node->operand(1),
                                                .rhs = node->operand(0),
                                                .op = commuted_and_inverted_op};
    auto commuted_and_inverted_it =
        comparisons.find(commuted_and_inverted_comparison);
    if (commuted_and_inverted_it != comparisons.end()) {
      Node* inverted_node = commuted_and_inverted_it->second;
      VLOG(2) << absl::StreamFormat(
          "Compare op is inversion of op %s with commuted operands: %s",
          inverted_node->GetName(), node->ToString());
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<UnOp>(inverted_node, Op::kNot).status());
      changed = true;
      continue;
    }

    comparisons[Comparison{
        .lhs = node->operand(0), .rhs = node->operand(1), .op = node->op()}] =
        node;
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> ComparisonSimplificationPass::RunOnFunctionBaseInternal(
    FunctionBase* f, const OptimizationPassOptions& options,
    PassResults* results, OptimizationContext& context) const {
  StatelessQueryEngine query_engine;
  const PartialInfoQueryEngine* range_query_engine =
      context.SharedQueryEngine<PartialInfoQueryEngine>(f);

  bool changed = false;

  // Compute range equivalences for all nodes. Single-bit node X has an
  // associated RangeEquivalence{Y, R} if the value of X is equivalent to node Y
  // having a value within range R. Examples:
  //
  //  Eq(x, 42)   => RangeEquivalence{x, [[42, 42]]}
  //  Ne(x, 42)   => RangeEquivalence{x, [[0, 41], [43, MAX]]}
  //  Nor(Eq(x, 42), Eq(x, 37))
  //              => RangeEquivalence{x, [[0, 36], [38, 41], [42, MAX]]}
  absl::flat_hash_map<Node*, RangeEquivalence> equivalences;
  VLOG(3) << absl::StreamFormat("Range equivalences for function `%s`:",
                                f->name());
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes, context.TopoSort(f));
  for (Node* node : topo_sort_nodes) {
    std::optional<RangeEquivalence> equivalence = ComputeRangeEquivalence(
        node, equivalences, query_engine, *range_query_engine);
    if (!equivalence.has_value()) {
      VLOG(3) << absl::StreamFormat("  %s : <none>", node->GetName());
      continue;
    }
    VLOG(3) << absl::StreamFormat("  %s : %s in %s", node->GetName(),
                                  equivalence.value().node->GetName(),
                                  equivalence.value().range.ToString());
    equivalences[node] = equivalence.value();
  }

  for (Node* node : topo_sort_nodes) {
    if (node->IsDead() || !equivalences.contains(node)) {
      continue;
    }

    auto is_eq_or_not_eq = [](Node* n) {
      return n->op() == Op::kEq || n->op() == Op::kNe;
    };
    // Returns true if `n` is an inverse of a compare op with multiple
    // users. These should not be replaced in this optimization. This is a guard
    // against undesired transformations which may increase the number of
    // comparison operations.  We don't transform instances like !(a == b) to a
    // != b if a == b has other uses.
    auto is_inverse_of_multiuse_compare_op = [](Node* n) {
      return n->op() == Op::kNot && n->operand(0)->Is<CompareOp>() &&
             !HasSingleUse(n->operand(0));
    };
    // Never replace a cheap single-bit slice (wire) or its negation with a
    // full-width comparison.
    auto is_cheap_bit_op = [](Node* n) {
      return n->Is<BitSlice>() ||
             (n->op() == Op::kNot && n->operand(0)->Is<BitSlice>());
    };

    const RangeEquivalence& eq = equivalences.at(node);
    const IntervalSet& range = eq.range;
    IntervalSet domain = range_query_engine->GetIntervals(eq.node).Get({});
    if (domain.IsEmpty()) {
      continue;
    }
    IntervalSet true_range = IntervalSet::Intersect(range, domain);
    IntervalSet false_range =
        IntervalSet::Intersect(IntervalSet::Complement(range), domain);

    auto get_compare_constant = [&](Node* n) -> std::optional<Bits> {
      if (!n->Is<CompareOp>()) {
        return std::nullopt;
      }
      if (n->operand(0) == eq.node) {
        return query_engine.KnownValueAsBits(n->operand(1));
      }
      if (n->operand(1) == eq.node) {
        return query_engine.KnownValueAsBits(n->operand(0));
      }
      return std::nullopt;
    };

    // First consider cases where the node can be replaced with a constant
    // zero or one.
    if (false_range.IsEmpty()) {
      // The condition holds for every reachable value in `domain`.
      VLOG(2) << absl::StreamFormat(
          "Compare op holds over domain, replacing with 1: %s",
          node->ToString());
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<Literal>(Value(UBits(1, 1))).status());
      changed = true;
    } else if (true_range.IsEmpty()) {
      // The condition never holds for any reachable value in `domain`.
      VLOG(2) << absl::StreamFormat(
          "Compare op never holds over domain, replacing with 0: %s",
          node->ToString());
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<Literal>(Value(UBits(0, 1))).status());
      changed = true;
    } else if (is_cheap_bit_op(node)) {
      continue;
    } else if (std::optional<Bits> precise_value = true_range.GetPreciseValue();
               precise_value.has_value()) {
      // The range is a single value C. Replace `node` with Eq(x, C).
      if (is_eq_or_not_eq(node) || is_inverse_of_multiuse_compare_op(node)) {
        // Skip if node is already a ne/eq.
        continue;
      }
      VLOG(2) << absl::StreamFormat(
          "Compare op has precise range, replacing with eq %s: %s",
          Value(precise_value.value()).ToString(), node->ToString());
      XLS_ASSIGN_OR_RETURN(
          Literal * literal,
          f->MakeNode<Literal>(node->loc(), Value(precise_value.value())));
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<CompareOp>(eq.node, literal, Op::kEq)
              .status());
      changed = true;
    } else if (std::optional<Bits> precise_value =
                   false_range.GetPreciseValue();
               precise_value.has_value()) {
      // The range is all values except a single value C. Replace `node`
      // with Ne(x, C).
      if (is_eq_or_not_eq(node) || is_inverse_of_multiuse_compare_op(node)) {
        // Skip if node is already a ne/eq.
        continue;
      }
      VLOG(2) << absl::StreamFormat(
          "Compare op has complementary range, replacing with ne %s: %s",
          Value(precise_value.value()).ToString(), node->ToString());
      XLS_ASSIGN_OR_RETURN(
          Literal * literal,
          f->MakeNode<Literal>(node->loc(), Value(precise_value.value())));
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<CompareOp>(eq.node, literal, Op::kNe)
              .status());
      changed = true;
    } else if (std::optional<Bits> limit = GetULtLimit(true_range, false_range);
               limit.has_value()) {
      // The range is [0, C) on `domain`. Replace `node` with ULt(x, C).
      if (is_inverse_of_multiuse_compare_op(node)) {
        continue;
      }
      if (node->Is<CompareOp>()) {
        std::optional<Bits> existing_limit = get_compare_constant(node);
        if (!options.narrowing_enabled() || !existing_limit.has_value() ||
            limit->CountTrailingZeros() <=
                existing_limit->CountTrailingZeros()) {
          continue;
        }
      }
      VLOG(2) << absl::StreamFormat("Compare op has range < %s, replacing: %s",
                                    Value(limit.value()).ToString(),
                                    node->ToString());
      XLS_ASSIGN_OR_RETURN(
          Literal * literal,
          f->MakeNode<Literal>(node->loc(), Value(limit.value())));
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<CompareOp>(eq.node, literal, Op::kULt)
              .status());
      changed = true;
    } else if (std::optional<Bits> limit = GetUGtLimit(true_range, false_range);
               limit.has_value()) {
      // The range is (C, MAX] on `domain`. Replace `node` with UGt(x, C).
      if (is_inverse_of_multiuse_compare_op(node)) {
        continue;
      }
      if (node->Is<CompareOp>()) {
        std::optional<Bits> existing_limit = get_compare_constant(node);
        if (!options.narrowing_enabled() || !existing_limit.has_value() ||
            limit->CountTrailingOnes() <= existing_limit->CountTrailingOnes()) {
          continue;
        }
      }
      VLOG(2) << absl::StreamFormat("Compare op has range > %s, replacing: %s",
                                    Value(limit.value()).ToString(),
                                    node->ToString());
      XLS_ASSIGN_OR_RETURN(
          Literal * literal,
          f->MakeNode<Literal>(node->loc(), Value(limit.value())));
      XLS_RETURN_IF_ERROR(
          node->ReplaceUsesWithNew<CompareOp>(eq.node, literal, Op::kUGt)
              .status());
      changed = true;
    }
  }

  for (Node* node : topo_sort_nodes) {
    if (!node->Is<CompareOp>() || node->IsDead()) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(bool offset_changed,
                         SimplifyComparisonWithUnitOffset(
                             node->As<CompareOp>(), query_engine, context));
    changed |= offset_changed;
  }

  XLS_ASSIGN_OR_RETURN(bool common_changed,
                       TransformDerivedComparisons(f, context));
  changed = changed || common_changed;

  return changed;
}

}  // namespace xls
