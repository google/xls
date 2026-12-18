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

#include "xls/ir/interval_ops.h"

#include <algorithm>
#include <compare>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/fixed_array.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/numeric/int128.h"
#include "absl/types/span.h"
#include "cppitertools/reversed.hpp"
#include "xls/common/iter_util.h"
#include "xls/common/iterator_range.h"
#include "xls/data_structures/inline_bitmap.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/node.h"
#include "xls/ir/ternary.h"
#include "xls/passes/ternary_evaluator.h"

namespace xls::interval_ops {

namespace {

// How many exact calculations we are willing to perform (or exact values we are
// willing to enumerate) before falling back to a conservative approximation.
static constexpr int64_t kMaxExactCalculations = 16;

// How many segments we are willing to have in our interval sets (as resulting
// from an operation) before merging them to make a conservative approximation.
static constexpr int64_t kMaxIntervalSegments = 16;

TernaryVector ExtractTernaryInterval(const Interval& interval) {
  Bits lcp = bits_ops::LongestCommonPrefixMSB(
      {interval.LowerBound(), interval.UpperBound()});
  int64_t size = interval.BitCount();
  TernaryVector result(size, TernaryValue::kUnknown);
  for (int64_t i = size - lcp.bit_count(), j = 0; i < size; ++i, ++j) {
    result[i] = lcp.Get(j) ? TernaryValue::kKnownOne : TernaryValue::kKnownZero;
  }
  return result;
}

// Returns the maximum popcount of any value less than or equal to `limit`.
int64_t MaxPopCountLessThanOrEqualTo(const Bits& limit) {
  if (limit.IsZero()) {
    return 0;
  }
  if (limit.IsAllOnes()) {
    return limit.bit_count();
  }

  // Compute the number of bits in the `limit` that aren't its leading zeros.
  // The numbers we're considering are all representable in `significant_bits`
  // bits, so the popcount is never more than this.
  int64_t significant_bits = limit.bit_count() - limit.CountLeadingZeros();

  // If the limit is of the form 2^significant_bits - 1 (i.e. all bits up to
  // the highest set bit are 1), then the limit itself is the maximum.
  if (limit.Slice(0, significant_bits).IsAllOnes()) {
    return significant_bits;
  }

  // Regardless, since `limit` has the `significant_bits` bit set, we know that
  // `01...1` (with `significant_bits - 1` ones) is less than `limit`. This has
  // a popcount of `significant_bits - 1`, and we already know we can't just set
  // all the significant bits to 1, so this is the best we can do.
  return significant_bits - 1;
}

}  // namespace

TernaryVector ExtractTernaryVector(const IntervalSet& intervals,
                                   std::optional<Node*> source) {
  CHECK(intervals.IsNormalized())
      << (source.has_value() ? source.value()->ToString() : "");
  CHECK(!intervals.IsEmpty())
      << (source.has_value() ? source.value()->ToString() : "");
  TernaryVector result = ExtractTernaryInterval(intervals.Intervals().front());
  for (const Interval& i : intervals.Intervals().subspan(1)) {
    TernaryVector t = ExtractTernaryInterval(i);
    ternary_ops::UpdateWithIntersection(result, t);
  }
  return result;
}

KnownBits ExtractKnownBits(const IntervalSet& intervals,
                           std::optional<Node*> source) {
  TernaryVector result = ExtractTernaryVector(intervals, source);
  return KnownBits{.known_bits = ternary_ops::ToKnownBits(result),
                   .known_bit_values = ternary_ops::ToKnownBitsValues(result)};
}

IntervalSet FromTernary(TernarySpan tern, int64_t max_interval_bits) {
  CHECK_GE(max_interval_bits, 0);
  if (ternary_ops::IsFullyKnown(tern)) {
    return IntervalSet::Precise(ternary_ops::ToKnownBitsValues(tern));
  }

  Bits lb = ternary_ops::ToKnownBitsValues(tern, /*default_set=*/false);
  Bits ub = ternary_ops::ToKnownBitsValues(tern, /*default_set=*/true);

  // How many trailing bits are unknown. This defines the size of each group.
  int64_t lsb_xs = absl::c_find_if(tern, ternary_ops::IsKnown) - tern.cbegin();
  // Find where we need to extend the unknown region to.
  std::deque<TernarySpan::const_iterator> x_locations;
  for (auto it = tern.cbegin() + lsb_xs; it != tern.cend(); ++it) {
    if (ternary_ops::IsUnknown(*it)) {
      x_locations.push_back(it);
      if (x_locations.size() > max_interval_bits + 1) {
        x_locations.pop_front();
      }
    }
  }
  if (x_locations.size() > max_interval_bits) {
    // Need to extend the x-s to avoid creating too many intervals.
    lsb_xs = (x_locations.front() - tern.cbegin()) + 1;
    x_locations.pop_front();

    // Make sure to include any contiguous X's in the trailing unknown region,
    // maintaining that `lsb_xs` points to the first known bit (that we retain),
    // and `x_locations` only includes the X's above that.
    while (!x_locations.empty() &&
           lsb_xs == (x_locations.front() - tern.cbegin())) {
      ++lsb_xs;
      x_locations.pop_front();
    }
  }

  // Capture the input ternary above the last lsb_x.
  TernarySpan prefix = tern.subspan(lsb_xs);

  if (x_locations.empty() || lsb_xs == tern.size()) {
    // All bits from 0 -> lsb_xs are unknown, and everything above it is known.
    Bits high_bits = ternary_ops::ToKnownBitsValues(prefix);
    return IntervalSet::Of({Interval::Closed(
        bits_ops::UMax(lb, bits_ops::Concat({high_bits, Bits(lsb_xs)})),
        bits_ops::UMin(ub,
                       bits_ops::Concat({high_bits, Bits::AllOnes(lsb_xs)})))});
  }

  std::vector<Interval> intervals;
  intervals.reserve(uint64_t{1} << x_locations.size());
  Bits lsbs_low(lsb_xs);
  Bits lsbs_high = Bits::AllOnes(lsb_xs);
  for (const Bits& v : ternary_ops::AllBitsValues(prefix)) {
    // Since prefix's LSB is known (see above), the intervals we create here
    // will never abut.
    intervals.push_back(
        Interval::Closed(bits_ops::UMax(lb, bits_ops::Concat({v, lsbs_low})),
                         bits_ops::UMin(ub, bits_ops::Concat({v, lsbs_high}))));
  }
  return IntervalSet::UnsafeFromNormalized(tern.size(), std::move(intervals));
}

bool CoversTernary(const Interval& interval, TernarySpan ternary) {
  if (interval.BitCount() != ternary.size()) {
    return false;
  }
  if (ternary_ops::IsFullyKnown(ternary)) {
    return interval.Covers(ternary_ops::ToKnownBitsValues(ternary));
  }
  if (interval.IsPrecise()) {
    return ternary_ops::IsCompatible(ternary, interval.LowerBound());
  }

  Bits lcp = bits_ops::LongestCommonPrefixMSB(
      {interval.LowerBound(), interval.UpperBound()});

  // We know the next bit of the bounds of `interval` differs, and the interval
  // is proper iff the upper bound has a 1 there.
  const bool proper = interval.UpperBound().GetFromMsb(lcp.bit_count());

  TernarySpan prefix = ternary.subspan(ternary.size() - lcp.bit_count());

  // If the interval is proper, then the interval only contains things with
  // this least-common prefix.
  if (proper && !ternary_ops::IsCompatible(prefix, lcp)) {
    return false;
  }

  // If the interval is improper, then it contains everything that doesn't share
  // this prefix. Therefore, unless `prefix` is fully-known and matches the
  // least-common prefix, `ternary` can definitely represent something in the
  // interval.
  if (!proper && !(ternary_ops::IsFullyKnown(prefix) &&
                   ternary_ops::ToKnownBitsValues(prefix) == lcp)) {
    return true;
  }

  // Take the leading value in `ternary`.
  TernaryValue x = ternary[ternary.size() - lcp.bit_count() - 1];

  // Drop all the bits we've already confirmed match, plus one more.
  Bits L = interval.LowerBound().Slice(0, ternary.size() - lcp.bit_count() - 1);
  Bits U = interval.UpperBound().Slice(0, ternary.size() - lcp.bit_count() - 1);
  TernarySpan t = ternary.subspan(0, ternary.size() - lcp.bit_count() - 1);

  auto could_be_le = [](TernarySpan t, const Bits& L) {
    for (int64_t i = static_cast<int64_t>(t.size()) - 1; i >= 0; --i) {
      if (L.Get(i)) {
        if (t[i] != TernaryValue::kKnownOne) {
          // If this bit is zero, it will make t < L.
          return true;
        }
      } else if (t[i] == TernaryValue::kKnownOne) {
        // We know t > L.
        return false;
      }
    }
    return true;
  };
  auto could_be_ge = [](TernarySpan t, const Bits& U) {
    for (int64_t i = static_cast<int64_t>(t.size()) - 1; i >= 0; --i) {
      if (U.Get(i)) {
        if (t[i] == TernaryValue::kKnownZero) {
          // We know t < U.
          return false;
        }
      } else if (t[i] != TernaryValue::kKnownZero) {
        // If this bit is one, it will make t > L.
        return true;
      }
    }
    return true;
  };

  // NOTE: At this point, we want to know:
  //
  //   if improper, whether it's possible to have:
  //     xt <= 0U || 1L <= xt, which is true iff
  //     (x == 0 && t <= U) || (x == 1 && L <= t).
  //
  //   if proper, whether it's possible to have:
  //     0L <= xt && xt <= 1U, which is true iff
  //     (x == 1 || L <= t) && (x == 0 || t <= U).
  //
  // If x is known, then this is easy:
  //   if x == 0 && proper: check if it's possible to have L <= t.
  //   if x == 1 && improper: check if it's possible to have L <= t.
  //   if x == 0 && improper: check if it's possible to have t <= U.
  //   if x == 1 && proper: check if it's possible to have t <= U.
  // In other words:
  //   if (x == 0) == proper, check if it's possible to have L <= t.
  //               Otherwise, check if it's possible to have t <= U.
  if (ternary_ops::IsKnown(x)) {
    if ((x == TernaryValue::kKnownZero) == proper) {
      return could_be_ge(t, L);
    }
    return could_be_le(t, U);
  }

  // If x is unknown, then we can choose whichever value we want. Therefore, we
  // just need to know:
  //   if improper, whether it's possible to have... well.
  //     if we take x == 0, then we just need to check if we can have t <= U.
  //     if we take x == 1, then we just need to check if we can have L <= t.
  //     Therefore, we just need to check whether it's possible to have:
  //       t <= U || L <= t.
  //   if proper, whether it's possible to have... well.
  //     If we take x == 1, then we just need to check if we can have t <= U.
  //     If we take x == 0, then we just need to check if we can have L <= t.
  //     Therefore, we just need to check whether it's possible to have:
  //       t <= U || L <= t.
  // The conclusion is the same whether the interval is proper or improper, so
  // we check this and we're done.
  return could_be_le(t, U) || could_be_ge(t, L);
}

bool CoversTernary(const IntervalSet& intervals, TernarySpan ternary) {
  if (intervals.BitCount() != ternary.size()) {
    return false;
  }
  return absl::c_any_of(intervals.Intervals(),
                        [&ternary](const Interval& interval) {
                          return CoversTernary(interval, ternary);
                        });
}

int64_t MaxPopCount(const Interval& interval) {
  if (interval.IsPrecise()) {
    return interval.LowerBound().PopCount();
  }
  Bits lower = interval.LowerBound();
  Bits upper = interval.UpperBound();

  // Find the longest common prefix shared by both bounds (from MSB).
  Bits prefix = bits_ops::LongestCommonPrefixMSB({lower, upper});
  int64_t prefix_pop = prefix.PopCount();

  // The first bit where they differ is just below the common prefix.
  int64_t divergence_bit_index = lower.bit_count() - 1 - prefix.bit_count();

  // We split the interval into two branches at divergence_bit_index:
  // Branch 1: The bit at divergence_bit_index is 0.
  // Branch 2: The bit at divergence_bit_index is 1.

  // Branch 1: The divergence bit is 0.
  // We can set all bits strictly below the divergence bit to 1 without
  // exceeding `upper`.
  int64_t candidate_lower_branch_pop = prefix_pop + divergence_bit_index;

  // Branch 2: The divergence bit is 1.
  // We must ensure the number remains <= upper. This reduces to finding the
  // maximum popcount of a number <= upper_remainder (the lower
  // 'divergence_bit_index' bits of 'upper').
  int64_t candidate_upper_branch_pop = 0;
  if (divergence_bit_index == 0) {
    candidate_upper_branch_pop =
        prefix_pop + 1;  // Divergence is at bit 0, no remainder.
  } else {
    Bits upper_remainder = upper.Slice(0, divergence_bit_index);
    candidate_upper_branch_pop =
        prefix_pop + 1 + MaxPopCountLessThanOrEqualTo(upper_remainder);
  }

  return std::max(candidate_lower_branch_pop, candidate_upper_branch_pop);
}

int64_t MaxPopCount(const IntervalSet& intervals) {
  int64_t max_pop_count = 0;
  for (const Interval& interval : intervals.Intervals()) {
    max_pop_count = std::max(max_pop_count, MaxPopCount(interval));
  }
  return max_pop_count;
}

int64_t MinPopCount(const Interval& interval) {
  if (interval.IsPrecise()) {
    return interval.LowerBound().PopCount();
  }
  Bits lower = interval.LowerBound();
  Bits upper = interval.UpperBound();

  // Find the longest common prefix shared by both bounds (from MSB).
  Bits prefix = bits_ops::LongestCommonPrefixMSB({lower, upper});

  // The first bit where they differ is just below the common prefix.
  int64_t divergence_bit_index = lower.bit_count() - 1 - prefix.bit_count();

  // If there are no bits below the divergence bit, or if the lower bits of
  // `lower` below the divergence bit are all zero, we can just use the prefix
  // padded with zeros.
  if (divergence_bit_index == 0 ||
      lower.Slice(0, divergence_bit_index).IsZero()) {
    return prefix.PopCount();
  }

  // Otherwise, we can achieve `prefix.PopCount() + 1` by setting the divergence
  // bit to 1 and all lower bits to 0. This value is guaranteed to be in the
  // interval.
  return prefix.PopCount() + 1;
}

int64_t MinPopCount(const IntervalSet& intervals) {
  if (intervals.IsEmpty()) {
    return 0;
  }
  int64_t min_pop_count = intervals.BitCount();
  for (const Interval& interval : intervals.Intervals()) {
    min_pop_count = std::min(min_pop_count, MinPopCount(interval));
  }
  return min_pop_count;
}

namespace {

enum class Tonicity : bool { Monotone, Antitone };

Tonicity Opposite(Tonicity tonicity) {
  return tonicity == Tonicity::Monotone ? Tonicity::Antitone
                                        : Tonicity::Monotone;
}

// What sort of behavior the argument exhibits
struct ArgumentBehavior {
  // Whether increasing the value of this argument causes the output value to
  // increase (monotone) or decrease (antitone). NB This ignores overflows.
  Tonicity tonicity;

  // Whether the argument is size-preserving; i.e., does changing the argument
  // by 1 cause a change in the output by 1 (either up or down depending on
  // tonicity).
  bool size_preserving;

  // Whether the operation has non-linear, discontinuous or otherwise unusual
  // behavior near the 'INT_MAX/INT_MIN' split point. For example the
  // sign-extend operation adjacent values in the pre-image remain adjacent
  // after the sign extend except for the (INT_MAX,INT_MIN) pair where the
  // results end up far away from each other.
  bool sign_sensitive;

  // The set of other arguments whose sign can flip this argument's tonicity.
  // For example, arithmetic shift-right is antitone in its second operand if
  // the first operand is positive, but monotone if the first operand is
  // negative.
  std::vector<int64_t> sign_sensitive_tonicity = {};

  constexpr ArgumentBehavior SignSensitive() const {
    return {
        .tonicity = tonicity,
        .size_preserving = size_preserving,
        .sign_sensitive = true,
        .sign_sensitive_tonicity = sign_sensitive_tonicity,
    };
  }

  constexpr ArgumentBehavior AddSignSensitiveTonicity(int64_t i) const {
    ArgumentBehavior res = *this;
    res.sign_sensitive_tonicity.push_back(i);
    return res;
  }
};

static constexpr ArgumentBehavior kMonotoneSizePreserving{
    .tonicity = Tonicity::Monotone,
    .size_preserving = true,
    .sign_sensitive = false};
static constexpr ArgumentBehavior kMonotoneNonSizePreserving{
    .tonicity = Tonicity::Monotone,
    .size_preserving = false,
    .sign_sensitive = false};
static constexpr ArgumentBehavior kAntitoneSizePreserving{
    .tonicity = Tonicity::Antitone,
    .size_preserving = true,
    .sign_sensitive = false};
static constexpr ArgumentBehavior kAntitoneNonSizePreserving{
    .tonicity = Tonicity::Antitone,
    .size_preserving = false,
    .sign_sensitive = false};

static_assert(kMonotoneSizePreserving.SignSensitive().size_preserving);
static_assert(kMonotoneSizePreserving.SignSensitive().sign_sensitive);
static_assert(!kMonotoneNonSizePreserving.SignSensitive().size_preserving);
static_assert(kAntitoneSizePreserving.SignSensitive().size_preserving);

TernaryValue OneBitRangeToTernary(const IntervalSet& is) {
  CHECK_EQ(is.BitCount(), 1);
  if (is.IsPrecise()) {
    return is.CoversZero() ? TernaryValue::kKnownZero : TernaryValue::kKnownOne;
  }
  return TernaryValue::kUnknown;
}

IntervalSet TernaryToOneBitRange(TernaryValue v) {
  switch (v) {
    case TernaryValue::kKnownZero:
      return IntervalSet::Precise(UBits(0, 1));
    case TernaryValue::kKnownOne:
      return IntervalSet::Precise(UBits(1, 1));
    case TernaryValue::kUnknown:
      return IntervalSet::Maximal(1);
  }
}

struct OverflowResult {
  Bits result;
  // Set if overflowed to 'inputs + 1' bits
  bool first_overflow_bit = false;
  // Set if overflowed to 'inputs + 2' bits
  bool second_overflow_bit = false;
};

template <typename Calculate>
  requires(
      std::is_invocable_r_v<OverflowResult, Calculate, absl::Span<Bits const>>)
std::optional<IntervalSet> MaybePerformExactCalculation(
    Calculate calc, absl::Span<ArgumentBehavior const> behaviors,
    absl::Span<IntervalSet const> input_operands, int64_t result_bit_size) {
  // If all arguments are size-preserving we don't need to do anything at all
  // since the preserving property ensures that precision is maintained.
  if (absl::c_all_of(behaviors, [](const ArgumentBehavior& b) {
        return b.size_preserving;
      })) {
    return std::nullopt;
  }
  int64_t required_calculations = 1;
  for (const IntervalSet& is : input_operands) {
    // required_calculations *= is.Size();
    auto size = is.Size();
    if (!size || *size > kMaxExactCalculations || *size <= 0 ||
        required_calculations * (*size) > kMaxExactCalculations) {
      return std::nullopt;
    }
    required_calculations *= *size;
  }

  VLOG(3) << "Doing " << required_calculations << " exact calculations";

  // We have a small number of actual values to try, just try all of them for
  // best precision.
  using ValueIter = xabsl::iterator_range<IntervalSet::ValuesIterator>;
  std::vector<ValueIter> intervals;
  intervals.reserve(input_operands.size());
  for (const IntervalSet& i : input_operands) {
    intervals.push_back(i.Values());
  }
  IntervalSet results(result_bit_size);
  auto handle_combo =
      [&](absl::Span<const IntervalSet::ValuesIterator> values_ptrs) -> bool {
    std::vector<Bits> values;
    values.reserve(values_ptrs.size());
    for (const auto& value_ptr : values_ptrs) {
      values.push_back(*value_ptr);
    }
    results.AddInterval(Interval::Precise(calc(values).result));
    return false;
  };
  IteratorProduct<ValueIter>(intervals, handle_combo);
  results.Normalize();
  return std::move(results);
}

// How many computations are we willing to do for a variadic operation.
static constexpr int64_t kMaxVariadicOperations = 1000000;

struct SafeMultiplyResult {
  bool overflow = false;
  uint64_t result = 0;
};

// TODO(allight): Replace this with safe_int_ops once it is available.
SafeMultiplyResult SafeMultiply(uint64_t a, uint64_t b) {
  absl::uint128 big_a = a;
  absl::uint128 big_b = b;
  absl::uint128 product = big_a * big_b;
  if (product > std::numeric_limits<uint64_t>::max()) {
    return {true, 0};
  }
  return {false, static_cast<uint64_t>(product)};
}

SafeMultiplyResult SafeMultiply(SafeMultiplyResult a, uint64_t b) {
  if (a.overflow) {
    return {true, 0};
  }
  return SafeMultiply(a.result, b);
}

// Heuristically reduce the specificity of the input interval sets to avoid
// exponential blow up. We do this by merging intervals which cause the least
// loss of precision iteratively until we are below the threshold.
std::vector<IntervalSet> ReduceIntervalFragmentationForOp(
    absl::Span<const IntervalSet> interval_sets) {
  // Since we do variadic ops the number of operations is proportional to the
  // product of the number of intervals in each interval set.
  std::vector<IntervalSet> results(interval_sets.begin(), interval_sets.end());

  int64_t max_bit_width = 0;
  int64_t total_intervals = 0;
  for (const auto& is : interval_sets) {
    max_bit_width = std::max(max_bit_width, is.BitCount());
    total_intervals += is.NumberOfIntervals();
    if (is.NumberOfIntervals() == 0) {
      // Nothing to actually do since this operation is unreachable.
      return results;
    }
  }

  if (interval_sets.empty()) {
    // Nothing to actually do since this operation is unreachable.
    return results;
  }

  // NB This will iterate at most the total number of intervals in all the
  // interval sets since we combine one at a time. We should always break before
  // we hit this limit but this is a good correctness check to stop us from
  // going on forever.
  for (int64_t i = 0; i < total_intervals; ++i) {
    auto [overflow, product] = absl::c_accumulate(
        results, SafeMultiplyResult{false, 1},
        [&](SafeMultiplyResult acc, const IntervalSet& is) {
          return SafeMultiply(acc,
                              static_cast<uint64_t>(is.NumberOfIntervals()));
        });

    if (!overflow && product <= kMaxVariadicOperations) {
      return results;
    }

    std::optional<int64_t> best_set_idx;
    std::optional<Bits> min_gap_size;

    // NB We could do this with min_element or something but this lets us keep
    // around the best measure too.
    for (int64_t i = 0; i < results.size(); ++i) {
      const auto& is = results[i];
      if (is.NumberOfIntervals() <= 1) {
        continue;
      }
      for (int64_t j = 0; j < is.NumberOfIntervals() - 1; ++j) {
        Bits gap_size = bits_ops::Sub(is.Intervals()[j + 1].LowerBound(),
                                      is.Intervals()[j].UpperBound());
        Bits extended_gap_size = bits_ops::ZeroExtend(gap_size, max_bit_width);

        if (!min_gap_size.has_value() ||
            bits_ops::ULessThan(extended_gap_size, *min_gap_size)) {
          min_gap_size = extended_gap_size;
          best_set_idx = i;
        }
      }
    }
    CHECK(best_set_idx.has_value());

    results[*best_set_idx] = MinimizeIntervals(
        results[*best_set_idx], results[*best_set_idx].NumberOfIntervals() - 1);
  }
  LOG(FATAL) << "Failed to reduce interval fragmentation. Expected to break "
                "before hitting "
             << total_intervals << " iterations";
}

template <typename Calculate>
  requires(
      std::is_invocable_r_v<OverflowResult, Calculate, absl::Span<Bits const>>)
IntervalSet PerformVariadicOp(Calculate calc,
                              absl::Span<ArgumentBehavior const> behaviors,
                              absl::Span<IntervalSet const> input_operands,
                              int64_t result_bit_size) {
  CHECK_EQ(input_operands.size(), behaviors.size());

  std::optional<IntervalSet> exact_result = MaybePerformExactCalculation(
      calc, behaviors, input_operands, result_bit_size);
  if (exact_result) {
    return *exact_result;
  }

  std::vector<IntervalSet> operands =
      ReduceIntervalFragmentationForOp(input_operands);

  if (absl::c_all_of(operands,
                     [](const IntervalSet& i) { return i.IsPrecise(); })) {
    // All inputs are fully known. The result is the one result of applying the
    // calculation. Overflow doesn't matter since the operation only occurs with
    // one set of values.
    std::vector<Bits> real_values;
    real_values.reserve(operands.size());
    for (const IntervalSet& i : operands) {
      real_values.push_back(*i.GetPreciseValue());
    }
    return IntervalSet::Precise(calc(real_values).result);
  }

  IntervalSet result_intervals(result_bit_size);
  bool overflow_is_size_preserving = true;
  bool any_sign_sensitive = absl::c_any_of(
      behaviors, [](const ArgumentBehavior& b) { return b.sign_sensitive; });
  int64_t count_non_precise = 0;
  for (int64_t i = 0; overflow_is_size_preserving && i < behaviors.size();
       ++i) {
    overflow_is_size_preserving =
        overflow_is_size_preserving &&
        (behaviors[i].size_preserving || operands[i].IsPrecise());
    if (!operands[i].IsPrecise()) {
      ++count_non_precise;
    }
  }
  // If there's only one non-precise argument and overflow caused by it is
  // size-preserving then overflow of the high-side (or low-side on antitone
  // operation) can't "catch-up" to the low-side meaning that '[f(low) %
  // (1<<bit_count), f(high) % (1 << bit_count)]' is always a valid range.
  overflow_is_size_preserving =
      overflow_is_size_preserving && count_non_precise == 1;

  // Each iteration of this do-while loop explores a different choice of
  // intervals from each interval set associated with a parameter.
  auto handle_combo =
      [&](auto /*absl::Span<Iterator of Interval>*/ values_ptrs) -> bool {
    enum class Sign : uint8_t { kPositive, kNegative, kUnknown };
    absl::InlinedVector<Sign, 4> signs;
    signs.reserve(values_ptrs.size());
    for (int64_t i = 0; i < values_ptrs.size(); ++i) {
      if (behaviors[i].sign_sensitive) {
        const Interval& interval = *values_ptrs[i];
        CHECK_EQ(interval.LowerBound().msb(), interval.UpperBound().msb());
        signs.push_back(interval.LowerBound().msb() ? Sign::kNegative
                                                    : Sign::kPositive);
      } else {
        signs.push_back(Sign::kUnknown);
      }
    }

    absl::InlinedVector<Bits, 4> lower_bounds;
    absl::InlinedVector<Bits, 4> upper_bounds;
    lower_bounds.reserve(values_ptrs.size());
    upper_bounds.reserve(values_ptrs.size());
    for (int64_t i = 0; i < values_ptrs.size(); ++i) {
      const Interval& interval = *values_ptrs[i];
      Tonicity tonicity = behaviors[i].tonicity;
      for (int64_t j : behaviors[i].sign_sensitive_tonicity) {
        CHECK(signs[j] != Sign::kUnknown);
        if (signs[j] == Sign::kNegative) {
          tonicity = Opposite(tonicity);
        }
      }
      switch (tonicity) {
        case Tonicity::Monotone: {
          // The essential property of a unary monotone function `f` is that
          // the codomain of `f` applied to `[x, y]` is `[f(x), f(y)]`.
          // For example, the cubing function applied to `[5, 8]` gives a
          // codomain of `[125, 512]`.
          lower_bounds.push_back(interval.LowerBound());
          upper_bounds.push_back(interval.UpperBound());
          break;
        }
        case Tonicity::Antitone: {
          // The essential property of a unary antitone function `f` is that
          // the codomain of `f` applied to `[x, y]` is `[f(y), f(x)]`.
          // For example, the negation function applied to `[10, 20]` gives
          // a codomain of `[-20, -10]`.
          lower_bounds.push_back(interval.UpperBound());
          upper_bounds.push_back(interval.LowerBound());
          break;
        }
      }
    }
    OverflowResult lower = calc(lower_bounds);
    OverflowResult upper = calc(upper_bounds);
    if (!lower.first_overflow_bit && !upper.first_overflow_bit) {
      // No overflow at all.
      result_intervals.AddInterval(Interval(lower.result, upper.result));
      return false;
    }
    // Size-preserving here means that only a single input is varying. In this
    // case the fact that it's size-preserving means that to overflow twice is
    // impossible since that would mean that there would need to be elements in
    // the output that are not mapped to. Since we are size-preserving the
    // difference between the input and output must remain the same so we can
    // just add the interval.
    if (overflow_is_size_preserving) {
      // Possibly improper interval.
      result_intervals.AddInterval(Interval(lower.result, upper.result));
      return false;
    }
    // Check for overflows that cover the entire output space.
    // If both sides overflowed then its unconstrained.
    if ((lower.first_overflow_bit && upper.first_overflow_bit) ||
        // If either overflowed twice it must be unconstrained.
        lower.second_overflow_bit || upper.second_overflow_bit ||
        // If neither of the other two are true but upper is still larger
        // then lower then one of them must have gone all the way around.
        bits_ops::UGreaterThan(upper.result, lower.result)) {
      // We're unconstrained so no need to continue searching the output
      // space.
      result_intervals.AddInterval(Interval::Maximal(result_bit_size));
      return true;
    }
    // We overflowed on one end of the intervals but not all the way past
    // the other bound so we have an intervals with the inverse of [high,
    // low].
    result_intervals.AddInterval(
        Interval(lower.result, Bits::AllOnes(result_bit_size)));
    result_intervals.AddInterval(Interval(Bits(result_bit_size), upper.result));
    return false;
  };
  if (any_sign_sensitive) {
    using SignedIntervalIter =
        decltype(std::declval<IntervalSet>().SignedIntervals());
    std::vector<SignedIntervalIter> intervals;
    intervals.reserve(operands.size());
    for (const IntervalSet& i : operands) {
      intervals.push_back(i.SignedIntervals());
    }
    IteratorProduct<SignedIntervalIter>(intervals, handle_combo);
  } else {
    using IntervalIter = absl::Span<Interval const>;
    std::vector<IntervalIter> intervals;
    intervals.reserve(operands.size());
    for (const IntervalSet& i : operands) {
      intervals.push_back(i.Intervals());
    }
    IteratorProduct<IntervalIter>(intervals, handle_combo);
  }

  result_intervals.Normalize();
  return MinimizeIntervals(result_intervals, /*size=*/kMaxIntervalSegments);
}

template <typename Calculate>
  requires(std::is_invocable_r_v<Bits, Calculate, absl::Span<Bits const>>)
IntervalSet PerformVariadicOp(Calculate calc,
                              absl::Span<ArgumentBehavior const> behaviors,
                              absl::Span<IntervalSet const> input_operands,
                              int64_t result_bit_size) {
  return PerformVariadicOp(
      [&](absl::Span<Bits const> a) -> OverflowResult {
        return {.result = calc(a)};
      },
      behaviors, input_operands, result_bit_size);
}

template <typename Calculate>
  requires(std::is_invocable_r_v<OverflowResult, Calculate, const Bits&,
                                 const Bits&>)
IntervalSet PerformBinOp(Calculate calc, const IntervalSet& lhs,
                         ArgumentBehavior lhs_behavior, const IntervalSet& rhs,
                         ArgumentBehavior rhs_behavior,
                         int64_t result_bit_size) {
  return PerformVariadicOp(
      [&](absl::Span<Bits const> bits) -> OverflowResult {
        CHECK_EQ(bits.size(), 2);
        return calc(bits[0], bits[1]);
      },
      {lhs_behavior, rhs_behavior}, {lhs, rhs}, result_bit_size);
}
template <typename Calculate>
  requires(std::is_invocable_r_v<Bits, Calculate, const Bits&, const Bits&>)
IntervalSet PerformBinOp(Calculate calc, const IntervalSet& lhs,
                         ArgumentBehavior lhs_behavior, const IntervalSet& rhs,
                         ArgumentBehavior rhs_behavior,
                         int64_t result_bit_size) {
  return PerformBinOp(
      [&calc](const Bits& l, const Bits& r) -> OverflowResult {
        return {.result = calc(l, r)};
      },
      lhs, lhs_behavior, rhs, rhs_behavior, result_bit_size);
}

template <typename Calculate>
  requires(std::is_invocable_r_v<Bits, Calculate, const Bits&>)
IntervalSet PerformUnaryOp(Calculate calc, const IntervalSet& arg,
                           ArgumentBehavior behavior, int64_t result_bit_size) {
  CHECK(behavior.sign_sensitive_tonicity.empty());
  if (arg.IsEmpty()) {
    return IntervalSet(result_bit_size);
  }
  if (!behavior.size_preserving) {
    // Non-size-preserving unary ops may benefit from pointwise evaluation on
    // small sets via PerformVariadicOp.
    return PerformVariadicOp(
        [&calc](absl::Span<Bits const> bits) -> OverflowResult {
          CHECK_EQ(bits.size(), 1);
          return {.result = calc(bits[0])};
        },
        {behavior}, {arg}, result_bit_size);
  }
  CHECK(arg.IsNormalized());
  if (std::optional<Bits> val = arg.GetPreciseValue(); val.has_value()) {
    return IntervalSet::Precise(calc(*val));
  }
  if (!behavior.sign_sensitive && result_bit_size == arg.BitCount() &&
      arg.IsMaximal()) {
    // Any non-sign-sensitive size-preserving map W -> W is a bijection on
    // [0, 2^W - 1].
    return IntervalSet::Maximal(result_bit_size);
  }

  std::vector<Interval> intervals;
  intervals.reserve(arg.NumberOfIntervals() +
                    (behavior.sign_sensitive ? 1 : 0));
  bool already_normalized = true;
  auto emit_interval = [&](const Interval& interval) {
    Bits lower = behavior.tonicity == Tonicity::Monotone
                     ? calc(interval.LowerBound())
                     : calc(interval.UpperBound());
    Bits upper = behavior.tonicity == Tonicity::Monotone
                     ? calc(interval.UpperBound())
                     : calc(interval.LowerBound());
    if (already_normalized) {
      if (bits_ops::UGreaterThan(lower, upper)) {
        already_normalized = false;
      } else if (!intervals.empty()) {
        const Bits& prev_upper = intervals.back().UpperBound();
        // Intervals must be strictly ordered and non-abutting:
        // prev_upper + 1 < lower.
        if (lower.IsZero() ||
            !bits_ops::ULessThan(prev_upper, bits_ops::Decrement(lower))) {
          already_normalized = false;
        }
      }
    }
    intervals.emplace_back(std::move(lower), std::move(upper));
  };

  auto visit_interval = [&](const Interval& interval) {
    if (!behavior.sign_sensitive ||
        interval.LowerBound().msb() == interval.UpperBound().msb()) {
      emit_interval(interval);
      return;
    }

    // Split the interval into positive and negative parts on the spot.
    Interval positive(interval.LowerBound(), Bits::MaxSigned(arg.BitCount()));
    Interval negative(Bits::MinSigned(arg.BitCount()), interval.UpperBound());
    if (behavior.tonicity == Tonicity::Antitone) {
      emit_interval(negative);
      emit_interval(positive);
    } else {
      emit_interval(positive);
      emit_interval(negative);
    }
  };

  if (behavior.tonicity == Tonicity::Antitone) {
    for (const Interval& interval : iter::reversed(arg.Intervals())) {
      visit_interval(interval);
    }
  } else {
    for (const Interval& interval : arg.Intervals()) {
      visit_interval(interval);
    }
  }

  IntervalSet result = [&]() {
    if (already_normalized) {
      return IntervalSet::UnsafeFromNormalized(result_bit_size,
                                               std::move(intervals));
    }
    IntervalSet unnormalized(result_bit_size);
    for (Interval& interval : intervals) {
      unnormalized.AddInterval(std::move(interval));
    }
    unnormalized.Normalize();
    return unnormalized;
  }();
  if (result.NumberOfIntervals() > kMaxIntervalSegments &&
      result.NumberOfIntervals() > arg.NumberOfIntervals()) {
    return MinimizeIntervals(std::move(result), /*size=*/kMaxIntervalSegments);
  }
  return result;
}

}  // namespace

// Minimize interval set to 'size' by merging intervals together. Intervals
// are chosen with a greedy algorithm that minimizes the number of additional
// values the overall interval set contains, by keeping the `size - 1` largest
// gaps between intervals (breaking ties in favor of keeping the later gaps).
IntervalSet MinimizeIntervals(IntervalSet interval_set, int64_t size) {
  // Check for easy cases first; empty interval sets, already small enough, and
  // size == 1 (aka, convex hull).
  if (interval_set.IsEmpty()) {
    return interval_set;
  }

  interval_set.Normalize();
  if (interval_set.NumberOfIntervals() <= size) {
    return interval_set;
  }
  if (size == 1) {
    return IntervalSet::UnsafeFromNormalized(interval_set.BitCount(),
                                             {*interval_set.ConvexHull()});
  }

  int64_t num_intervals = interval_set.NumberOfIntervals();
  absl::Span<const Interval> intervals = interval_set.Intervals();

  struct GapInfo {
    Bits distance;
    int64_t prev_interval_idx;  // Index of the interval before the gap
  };

  // Since the IntervalSet was normalized, we know that the intervals are
  // sorted, making it easy to find the gaps.
  std::vector<GapInfo> gaps;
  gaps.reserve(num_intervals - 1);
  for (int64_t i = 0; i < num_intervals - 1; ++i) {
    Bits distance =
        bits_ops::Sub(intervals[i + 1].LowerBound(), intervals[i].UpperBound());
    gaps.push_back(
        GapInfo{.distance = std::move(distance), .prev_interval_idx = i});
  }

  // We want to keep the `size - 1` largest gaps.
  // Gaps are ordered by distance descending, then by which comes later.
  auto gap_cmp = [](const GapInfo& l, const GapInfo& r) {
    int cmp = bits_ops::UCmp(l.distance, r.distance);
    if (cmp != 0) {
      return cmp > 0;
    }
    return l.prev_interval_idx > r.prev_interval_idx;
  };
  absl::c_nth_element(gaps, gaps.begin() + (size - 1), gap_cmp);

  // Collect the indices of the intervals before each surviving gap - and put
  // them in increasing order.
  // NOTE: All of these indices are less than `num_intervals - 1`.
  std::vector<int64_t> surviving_indices;
  surviving_indices.reserve(size - 1);
  for (int64_t i = 0; i < size - 1; ++i) {
    surviving_indices.push_back(gaps[i].prev_interval_idx);
  }
  absl::c_sort(surviving_indices);

  // Finally, we can construct the resulting interval set.
  std::vector<Interval> final_intervals;
  final_intervals.reserve(size);

  int64_t start_idx = 0;
  for (int64_t end_idx : surviving_indices) {
    // Merge all intervals between `start_idx` and the one before the gap.
    final_intervals.push_back(Interval(intervals[start_idx].LowerBound(),
                                       intervals[end_idx].UpperBound()));

    // The next interval starts after the gap.
    start_idx = end_idx + 1;
  }

  // Our last interval extends to the end of the input interval set.
  final_intervals.push_back(
      Interval(intervals[start_idx].LowerBound(),
               intervals[num_intervals - 1].UpperBound()));

  return IntervalSet::UnsafeFromNormalized(interval_set.BitCount(),
                                           std::move(final_intervals));
}

IntervalSet Add(const IntervalSet& a, const IntervalSet& b) {
  return PerformBinOp(
      [](const Bits& lhs, const Bits& rhs) -> OverflowResult {
        int64_t padded_size = std::max(lhs.bit_count(), rhs.bit_count()) + 1;
        Bits padded_lhs = bits_ops::ZeroExtend(lhs, padded_size);
        Bits padded_rhs = bits_ops::ZeroExtend(rhs, padded_size);
        Bits padded_result = bits_ops::Add(padded_lhs, padded_rhs);
        // If the MSB is 1, then we overflowed.
        bool overflow = padded_result.GetFromMsb(0);
        return OverflowResult{
            .result =
                bits_ops::Truncate(std::move(padded_result), padded_size - 1),
            .first_overflow_bit = overflow,
            .second_overflow_bit = false,
        };
      },
      a, kMonotoneSizePreserving, b, kMonotoneSizePreserving, a.BitCount());
}
IntervalSet Sub(const IntervalSet& a, const IntervalSet& b) {
  return PerformBinOp(
      [](const Bits& lhs, const Bits& rhs) -> OverflowResult {
        // x - y overflows if x < y
        return {.result = bits_ops::Sub(lhs, rhs),
                .first_overflow_bit = bits_ops::ULessThan(lhs, rhs)};
      },
      a, kMonotoneSizePreserving, b, kAntitoneSizePreserving, a.BitCount());
}
IntervalSet Neg(const IntervalSet& a) {
  return PerformUnaryOp(bits_ops::Negate, a, kAntitoneSizePreserving,
                        a.BitCount());
}
IntervalSet UMul(const IntervalSet& a, const IntervalSet& b,
                 int64_t output_bitwidth) {
  return PerformBinOp(
      [output_bitwidth](const Bits& lhs, const Bits& rhs) -> OverflowResult {
        Bits result = bits_ops::UMul(lhs, rhs);
        int64_t msb_set_bit =
            result.bit_count() - result.CountLeadingZeros() - 1;
        return {.result = Bits::FromBitmap(std::move(result).bitmap().WithSize(
                    output_bitwidth, /*new_data=*/false)),
                .first_overflow_bit = msb_set_bit >= output_bitwidth,
                .second_overflow_bit = msb_set_bit >= output_bitwidth + 1};
      },
      a, kMonotoneNonSizePreserving, b, kMonotoneNonSizePreserving,
      output_bitwidth);
}
IntervalSet UDiv(const IntervalSet& a, const IntervalSet& b) {
  if (a.IsEmpty() || b.IsEmpty()) {
    return IntervalSet(a.BitCount());
  }
  // Integer division is antitone on the second argument since
  // `\forall x,y \in \real: y > 1 \implies x / y <= x`. The one unsigned
  // integer value for which this implication does not hold is `0`. Our UDiv
  // implementation is defined such that UDiv(x, 0) == MAX_int so in cases where
  // zero is possible we add that in.
  if (!b.CoversZero()) {
    return PerformBinOp(bits_ops::UDiv, a, kMonotoneNonSizePreserving, b,
                        kAntitoneNonSizePreserving, a.BitCount());
  }
  IntervalSet nonzero_divisor =
      IntervalSet::Intersect(b, IntervalSet::NonZero(b.BitCount()));
  IntervalSet results(a.BitCount());
  if (!nonzero_divisor.IsEmpty()) {
    // We aren't *only* dividing by zero. Get the non-zero divisor ranges.
    results =
        PerformBinOp(bits_ops::UDiv, a, kMonotoneNonSizePreserving,
                     nonzero_divisor, kAntitoneNonSizePreserving, a.BitCount());
  }
  // Stick in the single value that division by zero yields.
  results.AddInterval(Interval::Precise(Bits::AllOnes(a.BitCount())));
  results.Normalize();
  return results;
}
IntervalSet UMod(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(a.BitCount());
  }
  // Integer modulus is a complex case. The result is restricted to be less than
  // `b` (and no larger than `a`), but we also can get more information out of
  // intervals in `a` if (e.g.) `b` is precise and `a` contains intervals with
  // fewer than `b` values in them.
  if (b.UpperBound()->IsZero()) {
    return IntervalSet::Of({Interval::Precise(Bits(a.BitCount()))});
  }
  // TODO(epastor): Extract more information when we can.
  Bits upper_bound =
      bits_ops::UMin(*a.UpperBound(), bits_ops::Decrement(*b.UpperBound()));
  return IntervalSet::Of({Interval::Closed(Bits(a.BitCount()), upper_bound)});
}
IntervalSet SMul(const IntervalSet& a, const IntervalSet& b,
                 int64_t output_bitwidth) {
  if (a.IsEmpty() || b.IsEmpty()) {
    return IntervalSet(output_bitwidth);
  }
  // Tonality depends on the sign of both sides so its easiest to simply
  // calculate the 4 segments and combine them.
  IntervalSet pos_a = a.PositiveIntervals(/*with_zero=*/false);
  IntervalSet pos_b = b.PositiveIntervals(/*with_zero=*/false);
  IntervalSet neg_a = a.NegativeAbsoluteIntervals();
  IntervalSet neg_b = b.NegativeAbsoluteIntervals();
  // Positive intervals
  IntervalSet pos_pos = UMul(pos_a, pos_b, output_bitwidth);
  IntervalSet neg_neg = UMul(neg_a, neg_b, output_bitwidth);
  IntervalSet positives = IntervalSet::Combine(pos_pos, neg_neg);
  if (a.CoversZero() || b.CoversZero()) {
    positives = IntervalSet::Combine(
        positives,
        IntervalSet::Of({Interval::Precise(UBits(0, output_bitwidth))}));
  }
  // Negative intervals
  IntervalSet pos_neg = UMul(pos_a, neg_b, output_bitwidth);
  IntervalSet neg_pos = UMul(neg_a, pos_b, output_bitwidth);
  IntervalSet negatives = Neg(IntervalSet::Combine(pos_neg, neg_pos));
  return IntervalSet::Combine(positives, negatives);
}

IntervalSet SDiv(const IntervalSet& a, const IntervalSet& b) {
  if (a.IsEmpty() || b.IsEmpty()) {
    return IntervalSet(a.BitCount());
  }
  // Tonality depends on the sign of both sides so its easiest to simply
  // calculate the 4 segments and combine them.
  IntervalSet pos_a = a.PositiveIntervals(/*with_zero=*/false);
  IntervalSet pos_b = b.PositiveIntervals(/*with_zero=*/false);
  IntervalSet neg_a = a.NegativeAbsoluteIntervals();
  IntervalSet neg_b = b.NegativeAbsoluteIntervals();

  IntervalSet pos_pos = UDiv(pos_a, pos_b);
  IntervalSet neg_neg = UDiv(neg_a, neg_b);
  IntervalSet positives = IntervalSet::Combine(pos_pos, neg_neg);
  IntervalSet pos_neg = UDiv(pos_a, neg_b);
  IntervalSet neg_pos = UDiv(neg_a, pos_b);
  IntervalSet negatives = Neg(IntervalSet::Combine(pos_neg, neg_pos));

  IntervalSet res = IntervalSet::Combine(positives, negatives);

  // Add in the values if there are zeros
  if (a.CoversZero()) {
    res.AddInterval(Interval::Precise(UBits(0, a.BitCount())));
  }
  if (b.CoversZero()) {
    if (!a.LowerBound() || !a.LowerBound()->msb()) {
      res.AddInterval(Interval::Precise(Bits::MaxSigned(a.BitCount())));
    }
    if (!a.UpperBound() || a.UpperBound()->msb()) {
      res.AddInterval(Interval::Precise(Bits::MinSigned(a.BitCount())));
    }
  }
  res.Normalize();
  return res;
}
IntervalSet SMod(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(a.BitCount());
  }
  // Integer modulus is a complex case. The result is restricted to be less than
  // `b` and at most `a` (in absolute value), but we also can get more
  // information out of intervals in `a` if (e.g.) `b` is precise and `a`
  // contains intervals with fewer than `b` values in them.

  // TODO(epastor): Extract more information when we can.
  Bits absolute_b_bound(b.BitCount());
  for (const Interval& i : b.SignedIntervals()) {
    absolute_b_bound =
        bits_ops::UMax(absolute_b_bound, bits_ops::Abs(i.LowerBound()));
    absolute_b_bound =
        bits_ops::UMax(absolute_b_bound, bits_ops::Abs(i.UpperBound()));
  }
  if (absolute_b_bound.IsZero()) {
    return IntervalSet::Of({Interval::Precise(Bits(a.BitCount()))});
  }

  Bits absolute_a_bound(a.BitCount());
  for (const Interval& i : a.SignedIntervals()) {
    absolute_a_bound =
        bits_ops::UMax(absolute_a_bound, bits_ops::Abs(i.LowerBound()));
    absolute_a_bound =
        bits_ops::UMax(absolute_a_bound, bits_ops::Abs(i.UpperBound()));
  }

  Bits absolute_bound =
      bits_ops::UMin(absolute_a_bound, bits_ops::Decrement(absolute_b_bound));
  return IntervalSet::Of(
      {Interval::Closed(bits_ops::Negate(absolute_bound), absolute_bound)});
}

IntervalSet Shll(const IntervalSet& a, const IntervalSet& b) {
  return PerformBinOp(
      [](const Bits& lhs, const Bits& rhs) -> OverflowResult {
        if (rhs.IsZero()) {
          return {.result = lhs};
        }
        int64_t shift_amount = bits_ops::UnsignedBitsToSaturatedInt64(rhs);
        if (shift_amount >= lhs.bit_count()) {
          // We must be overshifting; the result is zero.
          return {.result = Bits(lhs.bit_count()),
                  .first_overflow_bit = !lhs.IsZero(),
                  .second_overflow_bit =
                      !lhs.IsZero() &&
                      (shift_amount > lhs.bit_count() || !lhs.IsOne())};
        }
        Bits shifted_out =
            lhs.Slice(lhs.bit_count() - shift_amount, shift_amount);
        return {.result = bits_ops::ShiftLeftLogical(lhs, shift_amount),
                .first_overflow_bit = !shifted_out.IsZero(),
                .second_overflow_bit =
                    !shifted_out.IsZero() && !shifted_out.IsOne()};
      },
      a, kMonotoneNonSizePreserving, b, kMonotoneNonSizePreserving,
      a.BitCount());
}
namespace {

IntervalSet ShrlByConst(const IntervalSet& a, int64_t shift) {
  CHECK_GE(shift, 0);
  CHECK(a.IsNormalized());
  if (shift == 0 || a.IsEmpty()) {
    return a;
  }
  const int64_t bit_count = a.BitCount();
  if (shift >= bit_count) {
    return IntervalSet::Precise(Bits(bit_count));
  }
  if (a.IsMaximal()) {
    return IntervalSet::Of(
        {Interval(Bits(bit_count), bits_ops::ShiftRightLogical(
                                       Bits::AllOnes(bit_count), shift))});
  }
  if (a.IsPrecise()) {
    return IntervalSet::Precise(
        bits_ops::ShiftRightLogical(a.Intervals().front().LowerBound(), shift));
  }
  IntervalSet result(bit_count);
  for (const Interval& i : a.Intervals()) {
    result.AddInterval(
        Interval(bits_ops::ShiftRightLogical(i.LowerBound(), shift),
                 bits_ops::ShiftRightLogical(i.UpperBound(), shift)));
  }
  result.Normalize();
  return result;
}

}  // namespace

IntervalSet Shrl(const IntervalSet& a, const IntervalSet& b) {
  CHECK(a.IsNormalized());
  CHECK(b.IsNormalized());
  if (a.IsEmpty() || b.IsEmpty()) {
    return IntervalSet(a.BitCount());
  }
  if (b.IsPrecise()) {
    return ShrlByConst(a, bits_ops::UnsignedBitsToSaturatedInt64(
                              b.Intervals().front().LowerBound()));
  }
  return PerformBinOp(
      [](const Bits& lhs, const Bits& rhs) -> OverflowResult {
        absl::StatusOr<uint64_t> shift_amount = rhs.ToUint64();
        if (!shift_amount.ok() ||
            *shift_amount >
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          // We must be overshifting; the result is zero.
          return {.result = Bits(lhs.bit_count())};
        }
        return {.result = bits_ops::ShiftRightLogical(lhs, *shift_amount)};
      },
      a, kMonotoneNonSizePreserving, b, kAntitoneNonSizePreserving,
      a.BitCount());
}
IntervalSet Shra(const IntervalSet& a, const IntervalSet& b) {
  return PerformBinOp(
      [](const Bits& lhs, const Bits& rhs) -> OverflowResult {
        absl::StatusOr<uint64_t> shift_amount = rhs.ToUint64();
        if (!shift_amount.ok() ||
            *shift_amount >
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
          // We must be overshifting; the result is zero (if the sign bit was
          // zero) or all ones (if the sign bit was one).
          return {.result = lhs.msb() ? Bits::AllOnes(lhs.bit_count())
                                      : Bits(lhs.bit_count())};
        }
        return {.result = bits_ops::ShiftRightArith(lhs, *shift_amount)};
      },
      a, kMonotoneNonSizePreserving.SignSensitive(), b,
      kAntitoneNonSizePreserving.AddSignSensitiveTonicity(0), a.BitCount());
}
IntervalSet Decode(const IntervalSet& a, int64_t width) {
  IntervalSet result(width);
  // We step through the possible values `i` in `a`, up to `width`, and generate
  // the corresponding power-of-two as an interval. The good news is that we can
  // (and do) stop as soon as we reach `width` or any larger value, since all of
  // those encode the same point (0)... so this visits at most `width` elements.
  for (const Bits& b : a.Values()) {
    uint64_t bit = b.ToUint64().value_or(width);
    if (bit >= static_cast<uint64_t>(width)) {
      // We're done; no need to check later elements.
      result.AddInterval(Interval::Precise(UBits(0, width)));
      break;
    }

    result.AddInterval(
        Interval::Precise(Bits::PowerOfTwo(static_cast<int64_t>(bit), width)));
  }
  result.Normalize();
  return result;
}

IntervalSet Encode(const IntervalSet& a, int64_t width) {
  if (a.IsEmpty()) {
    return IntervalSet(width);
  }
  CHECK(a.IsNormalized());

  const int64_t input_width = a.BitCount();
  const int64_t output_width = width;

  IntervalSet result(output_width);
  for (const Interval& interval : a.Intervals()) {
    // For small intervals, compute the exact output by enumerating all possible
    // input values. This keeps Encode precise when the interval is small (such
    // as precise power-of-two points from OneHot), and avoids blowing up for
    // large intervals.
    if (std::optional<int64_t> sz = interval.Size();
        sz.has_value() && *sz <= kMaxExactCalculations) {
      for (const Bits& in : interval) {
        uint64_t out_value = 0;
        for (int64_t i = 0; i < input_width; ++i) {
          if (in.Get(i)) {
            out_value |= static_cast<uint64_t>(i);
          }
        }
        result.AddInterval(Interval::Precise(UBits(out_value, output_width)));
      }
      continue;
    }

    // Otherwise, fall back to extracting a ternary approximation for the
    // interval and computing the ternary of the OR-based encode operation.
    TernaryVector input_ternary = ExtractTernaryInterval(interval);
    TernaryVector output_ternary(output_width, TernaryValue::kKnownZero);
    for (int64_t j = 0; j < output_width; ++j) {
      bool any_one = false;
      bool any_unknown = false;
      for (int64_t i = 0; i < input_width; ++i) {
        if (((i >> j) & 1) == 0) {
          continue;
        }
        switch (input_ternary[i]) {
          case TernaryValue::kKnownZero:
            break;
          case TernaryValue::kKnownOne:
            any_one = true;
            break;
          case TernaryValue::kUnknown:
            any_unknown = true;
            break;
        }
        if (any_one) {
          break;
        }
      }
      if (any_one) {
        output_ternary[j] = TernaryValue::kKnownOne;
      } else if (any_unknown) {
        output_ternary[j] = TernaryValue::kUnknown;
      } else {
        output_ternary[j] = TernaryValue::kKnownZero;
      }
    }

    for (const Interval& out_interval :
         FromTernary(output_ternary, /*max_interval_bits=*/4).Intervals()) {
      result.AddInterval(out_interval);
    }
  }
  result.Normalize();
  return MinimizeIntervals(result, /*size=*/kMaxIntervalSegments);
}

IntervalSet SignExtend(const IntervalSet& a, int64_t width) {
  return PerformUnaryOp(
      [&](const Bits& b) -> Bits { return bits_ops::SignExtend(b, width); }, a,
      // NB Monotone in unsigned domain as all values either stay the same
      // (positive) or increase (2s complement negatives), and size-preserving
      // within each signed half.
      kMonotoneSizePreserving.SignSensitive(), width);
}
IntervalSet ZeroExtend(const IntervalSet& a, int64_t width) {
  return PerformUnaryOp(
      [&](const Bits& b) -> Bits { return bits_ops::ZeroExtend(b, width); }, a,
      kMonotoneSizePreserving, width);
}
IntervalSet Truncate(const IntervalSet& a, int64_t width) {
  CHECK_GE(width, 0);
  CHECK(a.IsNormalized());
  if (a.IsEmpty()) {
    return IntervalSet(width);
  }
  if (width == 0) {
    return IntervalSet::Maximal(0);
  }
  if (width == a.BitCount()) {
    return a;
  }
  if (a.IsMaximal() && width <= a.BitCount()) {
    return IntervalSet::Maximal(width);
  }
  if (a.IsPrecise()) {
    return IntervalSet::Precise(
        a.Intervals().front().LowerBound().Slice(0, width));
  }
  IntervalSet result(width);
  Bits output_space = Bits::AllOnes(width);
  for (const Interval& i : a.Intervals()) {
    if (bits_ops::UGreaterThan(bits_ops::Sub(i.UpperBound(), i.LowerBound()),
                               output_space)) {
      // Interval covers everything.
      return IntervalSet::Maximal(width);
    }
    Bits low = i.LowerBound().Slice(0, width);
    Bits high = i.UpperBound().Slice(0, width);
    // NB Improper intervals are automatically split once we do normalization.
    result.AddInterval(Interval(std::move(low), std::move(high)));
  }
  result.Normalize();
  return result;
}
IntervalSet BitSlice(const IntervalSet& a, int64_t start, int64_t width) {
  return Truncate(ShrlByConst(a, start), width);
}

IntervalSet DynamicBitSlice(const IntervalSet& to_slice,
                            const IntervalSet& start, int64_t width) {
  if (to_slice.IsEmpty() || start.IsEmpty()) {
    return IntervalSet(width);
  }
  CHECK(to_slice.IsNormalized());
  CHECK(start.IsNormalized());

  const int64_t input_width = to_slice.BitCount();

  // Fast path: if the start index is precise, we can compute the result
  // directly.
  if (start.IsPrecise()) {
    const int64_t shift_amount =
        bits_ops::UnsignedBitsToSaturatedInt64(*start.GetPreciseValue());
    if (shift_amount >= input_width) {
      return IntervalSet::Precise(UBits(0, width));
    }
    return BitSlice(to_slice, shift_amount, width);
  }

  // Exact path: enumerate possible start indices when the set is small enough.
  if (std::optional<int64_t> sz = start.Size();
      sz.has_value() && *sz <= kMaxExactCalculations) {
    IntervalSet result(width);
    for (const Bits& s : start.Values()) {
      const int64_t shift_amount = bits_ops::UnsignedBitsToSaturatedInt64(s);
      IntervalSet sliced = (shift_amount >= input_width)
                               ? IntervalSet::Precise(UBits(0, width))
                               : BitSlice(to_slice, shift_amount, width);
      result = IntervalSet::Combine(result, sliced);
      result.Normalize();
      if (result.IsMaximal()) {
        return result;
      }
    }
    result.Normalize();
    // Avoid unbounded growth if the union gets too large.
    if (result.NumberOfIntervals() > kMaxIntervalSegments) {
      result = MinimizeIntervals(std::move(result),
                                 /*size=*/kMaxIntervalSegments);
    }
    return result;
  }

  // If the start is always large enough to overshift, the result is always 0.
  if (std::optional<Bits> start_lb = start.LowerBound(); start_lb.has_value()) {
    const int64_t min_shift = bits_ops::UnsignedBitsToSaturatedInt64(*start_lb);
    if (min_shift >= input_width) {
      return IntervalSet::Precise(UBits(0, width));
    }
  }

  // Conservative fallback: if the start set is large, avoid enumeration.
  return IntervalSet::Maximal(width);
}

namespace {

struct ImpreciseOperand {
  const IntervalSet* interval_set;
  int64_t bit_offset;
};

void ConcatHelper(int64_t idx,
                  absl::Span<const ImpreciseOperand> imprecise_operands,
                  InlineBitmap& lower_bits, InlineBitmap& upper_bits,
                  std::vector<Interval>& result_intervals) {
  CHECK_LE(idx, imprecise_operands.size());
  if (idx == imprecise_operands.size()) {
    Bits lower = Bits::FromBitmap(lower_bits);
    Bits upper = Bits::FromBitmap(upper_bits);

    // Since we generate proper intervals in lexicographic order, we can
    // opportunistically merge with the last interval if we overlap or abut it,
    // and thus skip normalization at the end.
    if (!result_intervals.empty()) {
      Interval& last = result_intervals.back();
      if (bits_ops::UAtLeastPredecessor(last.UpperBound(), lower)) {
        if (bits_ops::UGreaterThan(upper, last.UpperBound())) {
          last = Interval(last.LowerBound(), upper);
        }
        return;
      }
    }
    result_intervals.push_back(Interval(std::move(lower), std::move(upper)));
    return;
  }

  const ImpreciseOperand& op = imprecise_operands[idx];
  for (const Interval& interval : op.interval_set->Intervals()) {
    lower_bits.Overwrite(interval.LowerBound().bitmap(), interval.BitCount(),
                         op.bit_offset);
    upper_bits.Overwrite(interval.UpperBound().bitmap(), interval.BitCount(),
                         op.bit_offset);

    ConcatHelper(idx + 1, imprecise_operands, lower_bits, upper_bits,
                 result_intervals);
  }
}

// Greedily keeps imprecise operands from MSB to LSB up to the interval budget,
// collapsing all remaining lower operands to their single ConvexHull.
std::vector<IntervalSet> PreFilterConcatOperands(
    absl::Span<const IntervalSet> operands,
    int64_t max_segments = kMaxIntervalSegments) {
  std::vector<IntervalSet> filtered;
  filtered.reserve(operands.size());
  int64_t accumulated_intervals = 1;
  for (const IntervalSet& op : operands) {
    if (op.NumberOfIntervals() <= 1 ||
        accumulated_intervals * op.NumberOfIntervals() <= max_segments) {
      accumulated_intervals *= op.NumberOfIntervals();
      filtered.push_back(op);
    } else {
      // Exceeds budget: safely bridge internal gaps with the single ConvexHull
      // [L_min, U_max]
      filtered.push_back(
          IntervalSet::UnsafeFromNormalized(op.BitCount(), {*op.ConvexHull()}));
    }
  }
  return filtered;
}

}  // namespace

IntervalSet Concat(absl::Span<IntervalSet const> sets) {
  int64_t result_bit_size = 0;
  bool any_empty = false;
  for (const IntervalSet& set : sets) {
    if (set.IsEmpty()) {
      any_empty = true;
    }
    result_bit_size += set.BitCount();
  }
  if (any_empty) {
    return IntervalSet(result_bit_size);
  }
  std::vector<IntervalSet> operands = PreFilterConcatOperands(sets);

  // Fill in all the precise operands directly into the workspaces, while
  // collecting the imprecise operands for recursive processing.
  std::vector<ImpreciseOperand> imprecise_operands;
  imprecise_operands.reserve(operands.size());
  InlineBitmap lower_bits(result_bit_size);
  // We iterate in reverse order to correctly accumulate the offsets in
  // LSB-to-MSB order.
  int64_t current_offset = 0;
  for (const IntervalSet& op : iter::reversed(operands)) {
    if (std::optional<Bits> val = op.GetPreciseValue(); val.has_value()) {
      lower_bits.Overwrite(val->bitmap(), val->bit_count(), current_offset);
    } else {
      imprecise_operands.push_back({&op, current_offset});
    }
    current_offset += op.BitCount();
  }
  if (imprecise_operands.empty()) {
    // All operands were precise, so we can just return the result.
    return IntervalSet::Precise(Bits::FromBitmap(lower_bits));
  }
  InlineBitmap upper_workspace = lower_bits;

  // We need to have our imprecise operands in MSB-to-LSB order to guarantee
  // that we build the intervals in increasing order, which lets us skip
  // normalization later.
  absl::c_reverse(imprecise_operands);

  std::vector<Interval> result_intervals;
  ConcatHelper(0, imprecise_operands, lower_bits, upper_workspace,
               result_intervals);

  return MinimizeIntervals(IntervalSet::UnsafeFromNormalized(
                               result_bit_size, std::move(result_intervals)),
                           /*size=*/kMaxIntervalSegments);
}

// Bit ops.
IntervalSet Not(const IntervalSet& a) {
  if (a.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(a.BitCount());
  }
  TernaryEvaluator eval;
  // Special case 1-bit version to avoid allocations.
  if (a.BitCount() == 1) {
    return TernaryToOneBitRange(eval.Not(OneBitRangeToTernary(a)));
  }
  TernaryVector vec = ExtractTernaryVector(a);
  TernaryVector res = eval.BitwiseNot(vec);
  return FromTernary(res);
}
IntervalSet And(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(a.BitCount());
  }
  // Special case 1-bit version to avoid allocations.
  TernaryEvaluator eval;
  if (a.BitCount() == 1) {
    return TernaryToOneBitRange(
        eval.And(OneBitRangeToTernary(a), OneBitRangeToTernary(b)));
  }
  // Special case AND with all ones.
  IntervalSet only_ones = IntervalSet::Precise(Bits::AllOnes(a.BitCount()));
  if (a == only_ones) {
    return b;
  }
  if (b == only_ones) {
    return a;
  }
  // Special case a mask-select i.e. 'AND with all zeros or all ones' case since
  // this can come up a lot due to select-simp turning small selects into masks.
  // NB Size is how many values evaluate as being inside the interval set. If
  // there are two values total and both 0b1111...111 and 0b0 are in it those
  // are the only two values.
  IntervalSet ones_or_zero =
      IntervalSet::Of({Interval::Precise(UBits(0, a.BitCount())),
                       Interval::Precise(Bits::AllOnes(a.BitCount()))});
  if (a == ones_or_zero) {
    return IntervalSet::Combine(b,
                                IntervalSet::Precise(UBits(0, b.BitCount())));
  }
  if (b == ones_or_zero) {
    return IntervalSet::Combine(a,
                                IntervalSet::Precise(UBits(0, a.BitCount())));
  }
  TernaryVector res =
      eval.BitwiseAnd(ExtractTernaryVector(a), ExtractTernaryVector(b));
  return FromTernary(res);
}
IntervalSet Or(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(a.BitCount());
  }
  TernaryEvaluator eval;
  if (a.BitCount() == 1) {
    return TernaryToOneBitRange(
        eval.Or(OneBitRangeToTernary(a), OneBitRangeToTernary(b)));
  }
  IntervalSet only_zero = IntervalSet::Precise(UBits(0, a.BitCount()));
  if (a == only_zero) {
    return b;
  }
  if (b == only_zero) {
    return a;
  }
  // Special case a mask-select i.e. 'OR with all zeros or all ones' which is
  // either the other value or all ones.
  // NB Size is how many values evaluate as being inside the interval set. If
  // there are two values total and both 0b1111...111 and 0b0 are in it those
  // are the only two values.
  IntervalSet ones_or_zero =
      IntervalSet::Of({Interval::Precise(UBits(0, a.BitCount())),
                       Interval::Precise(Bits::AllOnes(a.BitCount()))});
  if (a == ones_or_zero) {
    return IntervalSet::Combine(
        b, IntervalSet::Precise(Bits::AllOnes(a.BitCount())));
  }
  if (b == ones_or_zero) {
    return IntervalSet::Combine(
        a, IntervalSet::Precise(Bits::AllOnes(b.BitCount())));
  }
  TernaryVector res =
      eval.BitwiseOr(ExtractTernaryVector(a), ExtractTernaryVector(b));
  return FromTernary(res);
}

IntervalSet Xor(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(a.BitCount());
  }
  TernaryEvaluator eval;
  if (a.BitCount() == 1) {
    return TernaryToOneBitRange(
        eval.Xor(OneBitRangeToTernary(a), OneBitRangeToTernary(b)));
  }
  IntervalSet only_zero = IntervalSet::Precise(UBits(0, a.BitCount()));
  if (a == only_zero) {
    return b;
  }
  if (b == only_zero) {
    return a;
  }
  TernaryVector res =
      eval.BitwiseXor(ExtractTernaryVector(a), ExtractTernaryVector(b));
  return FromTernary(res);
}

IntervalSet AndReduce(const IntervalSet& a) {
  if (a.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(/*bit_count=*/1);
  }
  // Unless the intervals cover max, the and_reduce of the input must be 0.
  if (!a.CoversMax()) {
    return TernaryToOneBitRange(TernaryValue::kKnownZero);
  }
  // If the intervals is precise and covers max it must be 1.
  if (a.IsPrecise()) {
    return TernaryToOneBitRange(TernaryValue::kKnownOne);
  }
  // Not knowable
  return TernaryToOneBitRange(TernaryValue::kUnknown);
}

IntervalSet OrReduce(const IntervalSet& a) {
  if (a.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(/*bit_count=*/1);
  }
  // Unless the intervals cover 0, the or_reduce of the input must be 1.
  if (!a.CoversZero()) {
    return TernaryToOneBitRange(TernaryValue::kKnownOne);
  }
  // If the intervals are known to only cover 0, then the result must be 0.
  if (a.IsPrecise()) {
    return TernaryToOneBitRange(TernaryValue::kKnownZero);
  }
  // Not knowable
  return TernaryToOneBitRange(TernaryValue::kUnknown);
}
IntervalSet XorReduce(const IntervalSet& a) {
  if (a.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(/*bit_count=*/1);
  }
  // XorReduce determines the parity of the number of 1s in a bitstring.
  // Incrementing a bitstring always outputs in a bitstring with a different
  // parity of 1s (since even + 1 = odd and odd + 1 = even). Therefore, this
  // analysis cannot return anything but unknown when an interval is
  // imprecise. When the given set of intervals only contains precise
  // intervals, we can check whether they all have the same parity of 1s, and
  // return 1 or 0 if they are all the same, or unknown otherwise.
  if (!a.Intervals().front().IsPrecise()) {
    return TernaryToOneBitRange(TernaryValue::kUnknown);
  }
  Bits output = bits_ops::XorReduce(*a.Intervals().front().GetPreciseValue());
  for (const Interval& interval :
       absl::MakeConstSpan(a.Intervals()).subspan(1)) {
    if (!interval.IsPrecise() ||
        bits_ops::XorReduce(*interval.GetPreciseValue()) != output) {
      return TernaryToOneBitRange(TernaryValue::kUnknown);
    }
  }
  return TernaryToOneBitRange(output.IsOne() ? TernaryValue::kKnownOne
                                             : TernaryValue::kKnownZero);
}

// Cmp
IntervalSet Eq(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(/*bit_count=*/1);
  }

  if (a.IsPrecise() && b.IsPrecise()) {
    return TernaryToOneBitRange(
        bits_ops::UEqual(*a.GetPreciseValue(), *b.GetPreciseValue())
            ? TernaryValue::kKnownOne
            : TernaryValue::kKnownZero);
  }

  return TernaryToOneBitRange(IntervalSet::Disjoint(a, b)
                                  ? TernaryValue::kKnownZero
                                  : TernaryValue::kUnknown);
}

IntervalSet Ne(const IntervalSet& a, const IntervalSet& b) {
  return Not(Eq(a, b));
}

IntervalSet ULt(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(/*bit_count=*/1);
  }
  if (a.IsPrecise() && a.GetPreciseValue() == Bits::AllOnes(a.BitCount())) {
    // If a is all ones, then it is not less than any value.
    return TernaryToOneBitRange(TernaryValue::kKnownZero);
  }
  if (b.IsPrecise() && b.GetPreciseValue() == Bits(b.BitCount())) {
    // If b is zero, then it is not greater than any value.
    return TernaryToOneBitRange(TernaryValue::kKnownZero);
  }
  Interval lhs_hull = *a.ConvexHull();
  Interval rhs_hull = *b.ConvexHull();
  if (bits_ops::ULessThan(lhs_hull.UpperBound(), rhs_hull.LowerBound())) {
    // The LHS is entirely below the RHS, so all possibilities are less than.
    return TernaryToOneBitRange(TernaryValue::kKnownOne);
  }
  if (bits_ops::ULessThanOrEqual(rhs_hull.UpperBound(),
                                 lhs_hull.LowerBound())) {
    // The RHS is entirely below the LHS (except for at most a single point of
    // overlap), so the LHS can't be less than.
    return TernaryToOneBitRange(TernaryValue::kKnownZero);
  }
  return TernaryToOneBitRange(TernaryValue::kUnknown);
}

IntervalSet SLt(const IntervalSet& a, const IntervalSet& b) {
  CHECK_EQ(a.BitCount(), b.BitCount());
  if (a.IsEmpty() || b.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(/*bit_count=*/1);
  }
  if (a.BitCount() == 0) {
    return IntervalSet::Precise(UBits(0, 1));
  }
  CHECK(a.IsNormalized());
  CHECK(b.IsNormalized());
  auto is_all_negative = [](const IntervalSet& v) {
    return v.LowerBound()->GetFromMsb(0) && v.UpperBound()->GetFromMsb(0);
  };
  auto is_all_positive = [](const IntervalSet& v) {
    return !v.LowerBound()->GetFromMsb(0) && !v.UpperBound()->GetFromMsb(0);
  };
  // Avoid doing the add if possible.
  if ((is_all_positive(a) && is_all_positive(b)) ||
      (is_all_negative(a) && is_all_negative(b))) {
    // Entire range is positive or negative on both args. Can do an unsigned
    // compare.
    return ULt(a, b);
  }
  IntervalSet offset =
      IntervalSet::Precise(Bits::PowerOfTwo(a.BitCount() - 1, a.BitCount()));
  return ULt(Add(a, offset), Add(b, offset));
}

IntervalSet Gate(const IntervalSet& cond, const IntervalSet& val) {
  if (cond.IsEmpty() || val.IsEmpty()) {
    // If the input is empty, so is the output.
    return IntervalSet(val.BitCount());
  }
  if (cond.IsPrecise()) {
    if (cond.CoversZero()) {
      return IntervalSet::Precise(Bits(val.BitCount()));
    }
    return val;
  }
  if (cond.CoversZero()) {
    // has zero and some other value so mix.
    return IntervalSet::Combine(val,
                                IntervalSet::Precise(Bits(val.BitCount())));
  }
  // Definitely not zero.
  return val;
}

namespace {

class OneHotTestVector {
 public:
  OneHotTestVector(int64_t width, LsbOrMsb lsb_or_msb)
      : higher_priority_(lsb_or_msb == LsbOrMsb::kMsb
                             ? std::strong_ordering::greater
                             : std::strong_ordering::less),
        test_vector_storage_(width, TernaryValue::kUnknown) {}

  // Construct a test vector that has the `test_bit` set to 1, all
  // higher-priority bits set to 0, and all lower-priority bits set to unknown.
  // This describes every value that, when fed into a OneHot with the given
  // directionality, can lead to a result with the `test_bit` set.
  TernarySpan operator()(int64_t test_bit) {
    for (int64_t i = 0; i < test_vector_storage_.size(); ++i) {
      std::strong_ordering cmp = (i <=> test_bit);
      if (cmp == std::strong_ordering::equal) {
        test_vector_storage_[i] = TernaryValue::kKnownOne;
      } else if (cmp == higher_priority_) {
        test_vector_storage_[i] = TernaryValue::kKnownZero;
      } else {
        test_vector_storage_[i] = TernaryValue::kUnknown;
      }
    }
    return absl::MakeConstSpan(test_vector_storage_);
  }

 private:
  const std::strong_ordering higher_priority_;
  absl::FixedArray<TernaryValue> test_vector_storage_;
};

}  // namespace

IntervalSet OneHot(const IntervalSet& val, LsbOrMsb lsb_or_msb,
                   int64_t max_intervals) {
  const int64_t new_width = val.BitCount() + 1;
  if (val.IsEmpty()) {
    return IntervalSet(new_width);
  }

  IntervalSet result(new_width);
  OneHotTestVector test_vector(val.BitCount(), lsb_or_msb);
  for (int64_t i = 0; i < val.BitCount(); ++i) {
    if (CoversTernary(val, test_vector(i))) {
      result.AddInterval(Interval::Precise(Bits::PowerOfTwo(i, new_width)));
    }
  }
  if (val.CoversZero()) {
    result.AddInterval(
        Interval::Precise(Bits::PowerOfTwo(val.BitCount(), new_width)));
  }

  return MinimizeIntervals(std::move(result), max_intervals);
}

int64_t MinimumBitCount(const IntervalSet& a) {
  if (a.IsEmpty()) {
    return 0;
  }
  return a.BitCount() - a.UpperBound()->CountLeadingZeros();
}

int64_t MinimumSignedBitCount(const IntervalSet& a) {
  // Handle the extreme cases manually. No values or only the zero value are a
  // 0-bit integer.
  if (a.IsEmpty() || (a.GetPreciseValue() && a.GetPreciseValue()->IsZero())) {
    return 0;
  }
  if (a.Covers(Bits::MinSigned(a.BitCount())) ||
      a.Covers(Bits::MaxSigned(a.BitCount()))) {
    return a.BitCount();
  }
  IntervalSet positive = IntervalSet::Intersect(
      a, IntervalSet::Of({Interval::Closed(SBits(0, a.BitCount()),
                                           Bits::MaxSigned(a.BitCount()))}));
  // NB Intervals are unsigned and sbits are represented 2s complement so -1 is
  // the highest value possible in this bit-width. MinSigned is the next value
  // after MaxSigned in 2s complement representation.
  IntervalSet negative = IntervalSet::Intersect(
      a, IntervalSet::Of({Interval::Closed(Bits::MinSigned(a.BitCount()),
                                           SBits(-1, a.BitCount()))}));
  return std::max(positive.IsEmpty() ? 0 : MinimumBitCount(positive),
                  negative.IsEmpty()
                      ? 0
                      : (negative.BitCount() -
                         negative.LowerBound()->CountLeadingOnes())) +
         1;
}

}  // namespace xls::interval_ops
