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

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/algorithm/container.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/interval_test_utils.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/nodes.h"
#include "xls/ir/package.h"
#include "xls/ir/ternary.h"
#include "xls/solvers/prover_matchers.h"
#include "xls/solvers/solver.h"
#include "xls/solvers/z3_ir_translator.h"

namespace xls::interval_ops {

namespace {
using ::xls::solvers::IsProvenTrue;

IntervalSet SetOf(absl::Span<const Interval> intervals) {
  IntervalSet is(intervals.front().BitCount());
  absl::c_for_each(intervals, [&](auto v) { is.AddInterval(v); });
  is.Normalize();
  return is;
}

TEST(IntervalOpsTest, BitsPrecise) {
  IntervalSet is = SetOf({Interval::Precise(UBits(21, 8))});
  auto known = ExtractKnownBits(is);
  EXPECT_EQ(known.known_bits, Bits::AllOnes(8));
  EXPECT_EQ(known.known_bit_values, UBits(21, 8));
}

TEST(IntervalOpsTest, BitsMaximal) {
  IntervalSet is = SetOf({Interval::Maximal(8)});
  auto known = ExtractKnownBits(is);
  EXPECT_EQ(known.known_bits, Bits(8));
  EXPECT_EQ(known.known_bit_values, Bits(8));
}

TEST(IntervalOpsTest, BitsHalfFull) {
  IntervalSet is = SetOf({Interval::Maximal(4).ZeroExtend(8)});
  auto known = ExtractKnownBits(is);
  EXPECT_EQ(known.known_bits, UBits(0xf0, 8));
  EXPECT_EQ(known.known_bit_values, Bits(8));
}

TEST(IntervalOpsTest, MiddleOut) {
  IntervalSet is = SetOf({Interval(UBits(0, 8), UBits(0x4, 8)),
                          Interval(UBits(0x10, 8), UBits(0x14, 8))});
  auto known = ExtractKnownBits(is);
  EXPECT_EQ(known.known_bits, UBits(0xe8, 8));
  EXPECT_EQ(known.known_bit_values, Bits(8));
}

TEST(IntervalOpsTest, MiddleOutHigh) {
  IntervalSet is = SetOf({Interval(UBits(0xe0, 8), UBits(0xe4, 8)),
                          Interval(UBits(0xf0, 8), UBits(0xf4, 8))});
  auto known = ExtractKnownBits(is);
  EXPECT_EQ(known.known_bits, UBits(0xe8, 8));
  EXPECT_EQ(known.known_bit_values, UBits(0xe0, 8));
}

TEST(IntervalOpsTest, MiddleOutTernary) {
  IntervalSet is = SetOf({Interval(UBits(0, 8), UBits(0x4, 8)),
                          Interval(UBits(0x10, 8), UBits(0x14, 8))});
  auto known = ExtractTernaryVector(is);
  TernaryVector expected{
      TernaryValue::kUnknown,   TernaryValue::kUnknown,
      TernaryValue::kUnknown,   TernaryValue::kKnownZero,
      TernaryValue::kUnknown,   TernaryValue::kKnownZero,
      TernaryValue::kKnownZero, TernaryValue::kKnownZero,
  };
  EXPECT_EQ(known, expected);
}

IntervalSet FromSignedRanges(
    absl::Span<std::pair<int64_t, int64_t> const> ranges, int64_t bits) {
  IntervalSet res(bits);
  for (const auto& [l, h] : ranges) {
    res.AddInterval(Interval::Closed(SBits(l, bits), SBits(h, bits)));
  }
  res.Normalize();
  return res;
}
IntervalSet FromRanges(absl::Span<std::pair<int64_t, int64_t> const> ranges,
                       int64_t bits) {
  IntervalSet res(bits);
  for (const auto& [l, h] : ranges) {
    res.AddInterval(Interval::Closed(UBits(l, bits), UBits(h, bits)));
  }
  res.Normalize();
  return res;
}
IntervalSet FromValues(absl::Span<int64_t const> ranges, int64_t bits) {
  IntervalSet res(bits);
  for (const auto& v : ranges) {
    res.AddInterval(Interval::Precise(UBits(v, bits)));
  }
  res.Normalize();
  return res;
}

IntervalSet FromTernaryString(std::string_view sv,
                              int64_t max_unknown_bits = 4) {
  auto tern_status = StringToTernaryVector(sv);
  if (!tern_status.ok()) {
    ADD_FAILURE() << "Unable to parse ternary string " << sv << "\n"
                  << tern_status.status();
    return IntervalSet(1);
  }
  return interval_ops::FromTernary(tern_status.value(), max_unknown_bits);
}

TEST(IntervalOpsTest, FromTernaryExact) {
  EXPECT_EQ(FromTernaryString("0b111000"),
            IntervalSet::Precise(UBits(0b111000, 6)));
}

TEST(IntervalOpsTest, FromTernaryAllUnknown) {
  EXPECT_EQ(FromTernaryString("0bXXXXXX"), IntervalSet::Maximal(6));
}

TEST(IntervalOpsTest, FromTernaryUnknownTrailing) {
  EXPECT_EQ(FromTernaryString("0b1010XXX"),
            FromRanges({{0b1010000, 0b1010111}}, 7));
}

TEST(IntervalOpsTest, FromTernarySegments) {
  EXPECT_EQ(FromTernaryString("0bXX1010XXX"),
            FromRanges({{0b001010000, 0b001010111},
                        {0b011010000, 0b011010111},
                        {0b101010000, 0b101010111},
                        {0b111010000, 0b111010111}},
                       9));
  EXPECT_EQ(
      FromTernaryString("0b0X1010XXX"),
      FromRanges({{0b001010000, 0b001010111}, {0b011010000, 0b011010111}}, 9));
  EXPECT_EQ(FromTernaryString("0b1X0X1010XXX"),
            FromRanges({{0b10001010000, 0b10001010111},
                        {0b10011010000, 0b10011010111},
                        {0b11001010000, 0b11001010111},
                        {0b11011010000, 0b11011010111}},
                       11));
}
TEST(IntervalOpsTest, FromTernaryPreciseSegments) {
  XLS_ASSERT_OK_AND_ASSIGN(auto tern, StringToTernaryVector("0b1X0X1X0X1"));
  IntervalSet expected(tern.size());
  for (const Bits& v : ternary_ops::AllBitsValues(tern)) {
    expected.AddInterval(Interval::Precise(v));
  }
  expected.Normalize();
  EXPECT_EQ(interval_ops::FromTernary(tern, /*max_interval_bits=*/4), expected);
}
TEST(IntervalOpsTest, FromTernaryPreciseSegmentsBig) {
  XLS_ASSERT_OK_AND_ASSIGN(auto tern,
                           StringToTernaryVector("0b1X0X1XXXXXXXXX0X1"));
  IntervalSet expected(tern.size());
  for (const Bits& v : ternary_ops::AllBitsValues(tern)) {
    expected.AddInterval(Interval::Precise(v));
  }
  expected.Normalize();
  EXPECT_EQ(interval_ops::FromTernary(tern, /*max_interval_bits=*/12),
            expected);
}

TEST(IntervalOpsTest, FromTernarySegmentsExtended) {
  // Only allow 4 segments so first 5 bits are all considered unknown
  EXPECT_EQ(FromTernaryString("0bXX_1X_0X0X", /*max_unknown_bits=*/2),
            FromRanges({{0b00100000, 0b00111111},
                        {0b01100000, 0b01111111},
                        {0b10100000, 0b10111111},
                        {0b11100000, 0b11110101}},
                       8));
  // Only allow 2 segments
  EXPECT_EQ(
      FromTernaryString("0b1X1_X1X0X", /*max_unknown_bits=*/1),
      FromRanges({{0b10101000, 0b10111111}, {0b11100000, 0b11111101}}, 8));
  // Only allow 1 segment
  EXPECT_EQ(FromTernaryString("0b1X1_X1X0X", /*max_unknown_bits=*/0),
            FromRanges({{0b10101000, 0b11111101}}, 8));
}

TEST(IntervalOpsTest, FromTernaryAdjacentUnknownBits) {
  // Test case where advancing lsb_xs encounters adjacent unknown bits.
  EXPECT_EQ(FromTernaryString("0b0XX0XX", /*max_unknown_bits=*/1),
            FromRanges({{0b000000, 0b011011}}, 6));
}

TEST(IntervalOpsTest, ExactResultsForSmallRanges) {
  // Only 8 possible multiplies so try them all.
  IntervalSet lhs = FromRanges({{1234, 1235}}, 64);
  IntervalSet rhs = FromRanges({{0, 3}}, 64);
  IntervalSet res = FromValues(
      {
          0,  // 1234 * 0, 1235 * 0
          1234 * 1,
          1235 * 1,
          1234 * 2,
          1235 * 2,
          1234 * 3,
          1235 * 3,
      },
      128);
  EXPECT_EQ(UMul(lhs, rhs, 128), res);
}

void OpFuzz(
    std::string_view name,
    const std::function<BValue(FunctionBuilder&, absl::Span<BValue const>)>&
        ir_op,
    const std::function<IntervalSet(absl::Span<IntervalSet const>)>& op,
    absl::Span<absl::Span<std::pair<int64_t, int64_t> const> const> args,
    int64_t bits = 16) {
  std::vector<IntervalSet> is_args;
  is_args.reserve(args.size());
  for (const absl::Span<std::pair<int64_t, int64_t> const>& arg : args) {
    is_args.push_back(FromRanges(arg, bits));
  }
  IntervalSet res = op(is_args);
  VerifiedPackage p(name);
  FunctionBuilder fb(absl::StrCat(name, "_test_func"), &p);
  std::vector<BValue> params;
  params.reserve(args.size());
  for (int64_t i = 0; i < args.size(); ++i) {
    params.push_back(
        fb.Param(absl::StrFormat("param_%d", i), p.GetBitsType(bits)));
  }
  auto is_in_intervals = [&](const IntervalSet& set, BValue inp) -> BValue {
    std::vector<BValue> components;
    components.reserve(set.NumberOfIntervals());
    if (set.BitCount() > inp.BitCountOrDie()) {
      inp = fb.ZeroExtend(inp, set.BitCount());
    }
    for (const Interval& i : set.Intervals()) {
      components.push_back(fb.And(fb.UGe(inp, fb.Literal(i.LowerBound())),
                                  fb.ULe(inp, fb.Literal(i.UpperBound()))));
    }
    return fb.Or(components);
  };
  BValue result = ir_op(fb, params);
  std::vector<BValue> inputs_implication;
  inputs_implication.reserve(args.size());
  for (int64_t i = 0; i < args.size(); ++i) {
    inputs_implication.push_back(
        fb.Not(is_in_intervals(is_args[i], params[i])));
  }
  inputs_implication.push_back(is_in_intervals(res, result));
  // left_is_in_range && right_is_in_range \implies result_is_in_range
  BValue implication = fb.Or(inputs_implication);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedMaybeRecord smr_in("input_ranges", is_args);
  ScopedMaybeRecord smr_out("output_ranges", res);
  ScopedMaybeRecord smr_ir("ir", p.DumpIr());
  EXPECT_THAT(solvers::z3::TryProve(f, implication.node(),
                                    solvers::Predicate::NotEqualToZero(),
                                    absl::InfiniteDuration()),
              absl_testing::IsOkAndHolds(IsProvenTrue()));
}

void BinaryOpFuzz(
    std::string_view name,
    std::function<BValue(FunctionBuilder&, BValue, BValue)> ir_op,
    std::function<IntervalSet(const IntervalSet&, const IntervalSet&)> op,
    absl::Span<std::pair<int64_t, int64_t> const> lhs,
    absl::Span<std::pair<int64_t, int64_t> const> rhs, int64_t bits = 16) {
  OpFuzz(
      name, [&](auto& fb, auto args) { return ir_op(fb, args[0], args[1]); },
      [&](auto args) { return op(args[0], args[1]); }, {lhs, rhs}, bits);
}
void UnaryOpFuzz(std::string_view name,
                 std::function<BValue(FunctionBuilder&, BValue)> ir_op,
                 std::function<IntervalSet(const IntervalSet&)> op,
                 absl::Span<std::pair<int64_t, int64_t> const> lhs,
                 int64_t bits = 16) {
  OpFuzz(
      name, [&](auto& fb, auto args) { return ir_op(fb, args[0]); },
      [&](auto args) { return op(args[0]); }, {lhs}, bits);
}

auto BitsRange(int64_t bits) {
  return fuzztest::InRange(int64_t{0}, int64_t{1 << bits} - 1);
}
auto IntervalDomain(int64_t bits) {
  return fuzztest::UniqueElementsVectorOf(
             fuzztest::PairOf(BitsRange(bits), BitsRange(bits)))
      .WithMaxSize(8)
      .WithMinSize(1);
}

TEST(IntervalOpsTest, Add) {
  {
    IntervalSet lhs = FromRanges({{0, 0}}, 64);
    IntervalSet rhs = FromRanges({{1, 10}, {21, 30}}, 64);
    EXPECT_EQ(Add(lhs, rhs), rhs);
    EXPECT_EQ(Add(rhs, lhs), rhs);
  }
  {
    IntervalSet lhs = FromRanges({{5, 10}}, 64);
    IntervalSet rhs = FromRanges({{0, 10}, {20, 30}}, 64);
    EXPECT_EQ(Add(lhs, rhs), FromRanges({{5, 20}, {25, 40}}, 64));
  }
}

void AddZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "add",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.Add(l, r); }, Add,
      lhs, rhs, /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, AddZ3Fuzz)
    .WithDomains(IntervalDomain(16), IntervalDomain(16));

TEST(IntervalOpsTest, Sub) {
  {
    IntervalSet lhs = FromRanges({{1, 10}, {21, 30}}, 64);
    IntervalSet rhs = FromRanges({{0, 0}}, 64);
    EXPECT_EQ(Sub(lhs, rhs), lhs);
  }
  {
    IntervalSet lhs = FromRanges({{5, 10}, {20, 30}}, 64);
    IntervalSet rhs = FromRanges({{1, 4}}, 64);
    EXPECT_EQ(Sub(lhs, rhs), FromRanges({{1, 9}, {16, 29}}, 64));
  }
  {
    IntervalSet lhs = FromRanges({{5, 10}}, 8);
    IntervalSet rhs = FromRanges({{1, 6}}, 8);
    EXPECT_EQ(Sub(lhs, rhs), FromRanges({{255, 255}, {0, 9}}, 8));
  }
}

void SubZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "sub",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.Subtract(l, r); },
      Sub, lhs, rhs, /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, SubZ3Fuzz)
    .WithDomains(IntervalDomain(16), IntervalDomain(16));

// Test the transform used to perform signed comparisons (with some loss of
// precision).
void AddSubIntMaxIsIdentity(absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  auto l = IntervalSet::Precise(Bits::MinSigned(16));
  auto r = FromRanges(rhs, 16);
  if (r.NumberOfIntervals() > 5 || Add(l, r).NumberOfIntervals() > 5) {
    // Precision loss will happen before doing sub breaking identity.
    return;
  }
  EXPECT_EQ(Sub(Add(l, r), l), r)
      << "add is add(" << l << ", " << r << ") = " << Add(l, r);
}
FUZZ_TEST(IntervalOpsTest, AddSubIntMaxIsIdentity)
    .WithDomains(IntervalDomain(16));

void AddSubConstantIntIsIdentity(
    int64_t constant, absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  auto l = IntervalSet::Precise(UBits(constant, 8));
  auto r = FromRanges(rhs, 8);
  if (r.NumberOfIntervals() > 5 || Add(l, r).NumberOfIntervals() > 5) {
    // Precision loss will happen before doing sub breaking identity.
    return;
  }
  EXPECT_EQ(Sub(Add(l, r), l), r)
      << "add is add(" << l << ", " << r << ") = " << Add(l, r);
}
FUZZ_TEST(IntervalOpsTest, AddSubConstantIntIsIdentity)
    .WithDomains(
        fuzztest::InRange<int64_t>(0, std::numeric_limits<uint8_t>::max()),
        IntervalDomain(8));

MATCHER_P(IntervalSupersetOf, initial,
          absl::StrFormat("Is %sa superset of %s", negation ? "not " : "",
                          initial.ToString())) {
  const IntervalSet& target = initial;
  auto comp = IntervalSet::Complement(arg);
  return testing::ExplainMatchResult(
      testing::IsEmpty(), IntervalSet::Intersect(comp, target).Intervals(),
      result_listener);
}

void AddSubIsGeneralSuperset(
    absl::Span<std::pair<int64_t, int64_t> const> lhs,
    absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  auto l = FromRanges(lhs, 16);
  auto r = FromRanges(rhs, 16);
  EXPECT_THAT(Add(Sub(l, r), r), IntervalSupersetOf(l));
  EXPECT_THAT(Sub(Add(l, r), r), IntervalSupersetOf(l));
}
FUZZ_TEST(IntervalOpsTest, AddSubIsGeneralSuperset)
    .WithDomains(IntervalDomain(16), IntervalDomain(16));

TEST(IntervalOpsTest, Neg) {
  EXPECT_EQ(Neg(IntervalSet(8)), IntervalSet(8));
  EXPECT_EQ(Neg(IntervalSet::Maximal(0)), IntervalSet::Maximal(0));
  EXPECT_EQ(Neg(IntervalSet::Precise(UBits(5, 8))),
            IntervalSet::Precise(UBits(251, 8)));
  EXPECT_EQ(Neg(IntervalSet::Maximal(8)), IntervalSet::Maximal(8));
  {
    // Non-wrapping disjoint intervals (does not cover zero).
    IntervalSet v = FromRanges({{1, 3}, {9, 90}}, 64);
    EXPECT_EQ(Neg(v), FromRanges({{-90, -9}, {-3, -1}}, 64));
  }
  {
    // Singleton zero alongside positive interval wraps out of reverse order.
    IntervalSet v = FromRanges({{0, 0}, {5, 10}}, 64);
    EXPECT_EQ(Neg(v), FromRanges({{0, 0}, {-10, -5}}, 64));
  }
  {
    IntervalSet v = FromRanges({{0, 3}, {9, 90}}, 64);
    EXPECT_EQ(Neg(v), FromRanges({{0, 0}, {-3, -1}, {-90, -9}}, 64));
  }
}

void NegZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> vals) {
  UnaryOpFuzz(
      "neg", [](FunctionBuilder& fb, BValue v) { return fb.Negate(v); }, Neg,
      vals);
}
FUZZ_TEST(IntervalOpsTest, NegZ3Fuzz).WithDomains(IntervalDomain(16));

TEST(IntervalOpsTest, UMul) {
  {
    IntervalSet lhs = FromRanges({{1, 10}, {21, 30}}, 64);
    IntervalSet rhs = FromRanges({{0, 0}}, 64);
    EXPECT_EQ(UMul(lhs, rhs, 64), rhs);
    EXPECT_EQ(UMul(rhs, lhs, 64), rhs);
  }
  {
    IntervalSet lhs = FromRanges({{5, 10}, {200, 300}}, 64);
    IntervalSet rhs = FromRanges({{2, 4}}, 64);
    EXPECT_EQ(UMul(lhs, rhs, 64), FromRanges({{10, 40}, {400, 1200}}, 64));
    EXPECT_EQ(UMul(rhs, lhs, 64), FromRanges({{10, 40}, {400, 1200}}, 64));
  }
  {
    IntervalSet lhs = FromRanges({{2, 3}}, 8);
    IntervalSet rhs = FromRanges({{100, 100}}, 8);
    // (3 * 100) % 256 == 44
    EXPECT_EQ(UMul(lhs, rhs, 8), FromRanges({{200, 200}, {44, 44}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{2, 3}}, 8);
    IntervalSet rhs = FromRanges({{100, 110}}, 8);
    // (3 * 110) % 256 == 74
    EXPECT_EQ(UMul(lhs, rhs, 8), FromRanges({{200, 255}, {0, 74}}, 8));
  }
}

void UMulZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "umul",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.UMul(l, r, 10); },
      [](const auto& l, const auto& r) { return UMul(l, r, 10); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, UMulZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, UDiv) {
  {
    IntervalSet lhs = FromRanges({{2, 12}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{2, 2}}, 16);
    EXPECT_EQ(UDiv(lhs, rhs), FromRanges({{1, 6}, {50, 100}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 12}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 2}}, 16);
    EXPECT_EQ(UDiv(lhs, rhs),
              FromRanges({{1, 12}, {50, 200}, {0xffff, 0xffff}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 12}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 2}}, 16);
    EXPECT_EQ(UDiv(lhs, rhs), FromRanges({{1, 12}, {50, 200}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{0, 12}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 0}}, 16);
    EXPECT_EQ(UDiv(lhs, rhs), FromRanges({{0xffff, 0xffff}}, 16));
  }
}
void UDivZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "udiv",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.UDiv(l, r); },
      [](const auto& l, const auto& r) { return UDiv(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, UDivZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void UModZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "umod",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.UMod(l, r); },
      [](const auto& l, const auto& r) { return UMod(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, UModZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, SMul) {
  {
    IntervalSet lhs = FromSignedRanges({{1, 10}, {-30, -21}}, 64);
    IntervalSet rhs = FromSignedRanges({{0, 0}}, 64);
    EXPECT_EQ(SMul(lhs, rhs, 64), rhs);
    EXPECT_EQ(SMul(rhs, lhs, 64), rhs);
  }
  {
    IntervalSet lhs = FromSignedRanges({{-10, -5}, {200, 300}}, 64);
    IntervalSet rhs = FromSignedRanges({{2, 4}}, 64);
    EXPECT_EQ(SMul(lhs, rhs, 64),
              FromSignedRanges({{-40, -10}, {400, 1200}}, 64));
    EXPECT_EQ(SMul(rhs, lhs, 64),
              FromSignedRanges({{-40, -10}, {400, 1200}}, 64));
  }
  {
    // Overflow once.
    IntervalSet lhs = FromSignedRanges({{2, 3}}, 8);
    IntervalSet rhs = FromSignedRanges({{100, 100}}, 8);
    EXPECT_EQ(SMul(lhs, rhs, 8), FromSignedRanges({{44, 44}, {-56, -56}}, 8));
  }
  {
    // Overflow once without exact calculations.
    IntervalSet lhs = FromSignedRanges({{2, 3}}, 8);
    IntervalSet rhs = FromSignedRanges({{100, 110}}, 8);
    EXPECT_EQ(SMul(lhs, rhs, 8), FromSignedRanges({{0, 74}, {-56, -1}}, 8));
  }
  {
    // Overflow twice.
    IntervalSet lhs = FromSignedRanges({{-20, -2}}, 8);
    IntervalSet rhs = FromSignedRanges({{20, 60}}, 8);
    EXPECT_EQ(SMul(lhs, rhs, 8), FromSignedRanges({{0, -1}}, 8));
  }
  {
    // Multiply across sign boundary.
    IntervalSet lhs = FromRanges({{/*int_max*/ 0x7f, /*int_min*/ 0x80}}, 8);
    IntervalSet rhs = FromSignedRanges({{-2, -1}, {0, 2}}, 8);
    EXPECT_EQ(SMul(lhs, rhs, 12), FromSignedRanges({{0, 0},
                                                    {127, 128},
                                                    {254, 254},
                                                    {256, 256},
                                                    {-256, -256},
                                                    {-254, -254},
                                                    {-128, -127}},
                                                   12));
  }
  {
    // Multiply across sign boundary without exact calculations.
    IntervalSet lhs =
        FromRanges({{/*int_max - 0xf*/ 0x70, /*int_min + 0xf*/ 0x8f}}, 8);
    IntervalSet rhs = FromSignedRanges({{-2, -1}, {0, 2}}, 8);
    EXPECT_EQ(SMul(lhs, rhs, 12),
              FromSignedRanges({{0, 0}, {112, 256}, {-256, -112}}, 12));
  }
}

void SMulZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "smul",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.SMul(l, r, 10); },
      [](const auto& l, const auto& r) { return SMul(l, r, 10); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, SMulZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, SDiv) {
  {
    IntervalSet lhs = FromSignedRanges({{1, 10}, {-30, -21}}, 64);
    IntervalSet rhs = FromSignedRanges({{0, 0}}, 64);
    EXPECT_EQ(SDiv(lhs, rhs), FromSignedRanges(
                                  {
                                      {std::numeric_limits<int64_t>::max(),
                                       std::numeric_limits<int64_t>::max()},
                                      {std::numeric_limits<int64_t>::min(),
                                       std::numeric_limits<int64_t>::min()},
                                  },
                                  64));
    EXPECT_EQ(SDiv(rhs, lhs), FromRanges({{0, 0}}, 64));
  }
  {
    IntervalSet lhs = FromSignedRanges({{2, 12}, {100, 200}}, 16);
    IntervalSet rhs = FromSignedRanges({{-2, -2}, {2, 2}}, 16);
    EXPECT_EQ(SDiv(lhs, rhs),
              FromSignedRanges({{-100, -50}, {-6, -1}, {1, 6}, {50, 100}}, 16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{2, 12}, {100, 200}}, 16);
    IntervalSet rhs = FromSignedRanges({{-2, 2}}, 16);
    EXPECT_EQ(
        SDiv(lhs, rhs),
        FromSignedRanges(
            {{-12, -1}, {-200, -50}, {1, 12}, {50, 200}, {0x7fff, 0x7fff}},
            16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{-12, -2}, {-200, -100}}, 16);
    IntervalSet rhs = FromSignedRanges({{-2, 2}}, 16);
    EXPECT_EQ(SDiv(lhs, rhs),
              FromSignedRanges({{-12, -1},
                                {-200, -50},
                                {1, 12},
                                {50, 200},
                                {std::numeric_limits<int16_t>::min(),
                                 std::numeric_limits<int16_t>::min()}},
                               16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{-12, -2}, {2, 12}}, 16);
    IntervalSet rhs = FromSignedRanges({{-2, 2}}, 16);
    EXPECT_EQ(SDiv(lhs, rhs),
              FromSignedRanges({{-12, -1},
                                {1, 12},
                                {0x7fff, 0x7fff},
                                {std::numeric_limits<int16_t>::min(),
                                 std::numeric_limits<int16_t>::min()}},
                               16));
  }
}

void SDivZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "sdiv",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.SDiv(l, r); },
      [](const auto& l, const auto& r) { return SDiv(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, SDivZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, SMod) {
  IntervalSet lhs = FromSignedRanges({{-128, 127}}, 8);
  IntervalSet rhs = FromSignedRanges({{-1, 106}}, 8);
  EXPECT_EQ(SMod(lhs, rhs), FromSignedRanges({{-105, 105}}, 8));
}

void SModZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "smod",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.SMod(l, r); },
      [](const auto& l, const auto& r) { return SMod(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, SModZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, Shll) {
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 1}}, 16);
    EXPECT_EQ(Shll(lhs, rhs), FromRanges({{4, 22}, {200, 400}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 2}}, 16);
    EXPECT_EQ(Shll(lhs, rhs), FromRanges({{2, 44}, {100, 800}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 2}}, 16);
    EXPECT_EQ(Shll(lhs, rhs), FromRanges({{4, 44}, {200, 800}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{0, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 0}}, 16);
    EXPECT_EQ(Shll(lhs, rhs), FromRanges({{0, 11}, {100, 200}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 1}, {3, 3}}, 16);
    EXPECT_EQ(Shll(lhs, rhs),
              FromRanges({{2, 88}, {100, 400}, {800, 1600}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{0, 0}, {254, 255}}, 8);
    IntervalSet rhs = FromRanges({{1, 198}}, 8);
    EXPECT_EQ(Shll(lhs, rhs), FromRanges({{0, 255}}, 8));
  }
}
void ShllZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "shll",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.Shll(l, r); },
      [](const auto& l, const auto& r) { return Shll(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, ShllZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, Shra) {
  {
    IntervalSet lhs = FromSignedRanges({{-2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 1}}, 16);
    EXPECT_EQ(Shra(lhs, rhs), FromSignedRanges({{-1, 5}, {50, 100}}, 16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{-2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 2}}, 16);
    EXPECT_EQ(Shra(lhs, rhs), FromSignedRanges({{-2, 11}, {25, 200}}, 16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 2}}, 16);
    EXPECT_EQ(Shra(lhs, rhs), FromSignedRanges({{0, 5}, {25, 100}}, 16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{0, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 0}}, 16);
    EXPECT_EQ(Shra(lhs, rhs), FromSignedRanges({{0, 11}, {100, 200}}, 16));
  }
  {
    IntervalSet lhs = FromSignedRanges({{-2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 1}, {3, 3}}, 16);
    EXPECT_EQ(Shra(lhs, rhs), FromSignedRanges({{-2, 25}, {50, 200}}, 16));
  }
}
void ShraZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "shra",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.Shra(l, r); },
      [](const auto& l, const auto& r) { return Shra(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, ShraZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, Shrl) {
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 1}}, 16);
    EXPECT_EQ(Shrl(lhs, rhs), FromRanges({{1, 5}, {50, 100}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 2}}, 16);
    EXPECT_EQ(Shrl(lhs, rhs), FromRanges({{0, 11}, {25, 200}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{1, 2}}, 16);
    EXPECT_EQ(Shrl(lhs, rhs), FromRanges({{0, 5}, {25, 100}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{0, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 0}}, 16);
    EXPECT_EQ(Shrl(lhs, rhs), FromRanges({{0, 11}, {100, 200}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 11}, {100, 200}}, 16);
    IntervalSet rhs = FromRanges({{0, 1}, {3, 3}}, 16);
    EXPECT_EQ(Shrl(lhs, rhs), FromRanges({{0, 25}, {50, 200}}, 16));
  }
}
void ShrlZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "shrl",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.Shrl(l, r); },
      [](const auto& l, const auto& r) { return Shrl(l, r); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, ShrlZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, Concat) {
  {
    IntervalSet lhs = FromRanges({{2, 2}}, 2);
    IntervalSet rhs = FromRanges({{0x2, 0xb}, {0xba, 0xfa}}, 8);
    EXPECT_EQ(Concat({lhs, rhs}),
              FromRanges({{0x202, 0x20b}, {0x2ba, 0x2fa}}, 10));
  }
}

void ConcatZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                  absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "concat",
      [](FunctionBuilder& fb, BValue l, BValue r) { return fb.Concat({l, r}); },
      [](const auto& l, const auto& r) { return Concat({l, r}); }, lhs, rhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, ConcatZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, Decode) {
  {
    IntervalSet lhs = FromRanges({{2, 5}}, 4);
    EXPECT_EQ(Decode(lhs, 16),
              FromRanges({{4, 4}, {8, 8}, {16, 16}, {32, 32}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{2, 5}}, 4);
    EXPECT_EQ(Decode(lhs, 4), FromRanges({{0, 0}, {4, 4}, {8, 8}}, 4));
  }
  {
    IntervalSet lhs = FromRanges({{2, 3}, {5, 5}}, 4);
    EXPECT_EQ(Decode(lhs, 4), FromRanges({{0, 0}, {4, 4}, {8, 8}}, 4));
  }
  {
    IntervalSet lhs = FromRanges({{2, 3}, {5, 5}}, 4);
    EXPECT_EQ(Decode(lhs, 16), FromRanges({{4, 4}, {8, 8}, {32, 32}}, 16));
  }
  {
    IntervalSet lhs = FromRanges({{0, 0}, {2, 3}}, 4);
    EXPECT_EQ(Decode(lhs, 16), FromRanges({{1, 1}, {4, 4}, {8, 8}}, 16));
  }
}

TEST(IntervalOpsTest, Encode) {
  // 1-bit encode returns 0-bit output.
  EXPECT_EQ(Encode(FromValues({1}, /*bits=*/1), /*width=*/0),
            IntervalSet::Precise(Bits(0)));

  // Encode is "OR of indices" of set input bits.
  //
  // - onehot at index 2  => output 0b010 (2)
  // - onehot at index 5  => output 0b101 (5)
  // - both set (2 and 5) => output 0b111 (7)
  IntervalSet in = FromValues({(1 << 2), (1 << 5), (1 << 2) | (1 << 5)},
                              /*bits=*/8);
  EXPECT_EQ(Encode(in, /*width=*/3), FromValues({2, 5, 7}, /*bits=*/3));
}

TEST(IntervalOpsTest, EncodePerIntervalPrecision) {
  // 25 singleton one-hot intervals exceed kMaxExactCalculations (16) in total
  // size, but each interval has size <= 16 and is enumerated exactly rather
  // than widening to [0, 31].
  std::vector<int64_t> one_hot_points;
  one_hot_points.reserve(25);
  for (int64_t i = 0; i < 25; ++i) {
    one_hot_points.push_back(int64_t{1} << i);
  }
  IntervalSet one_hot = FromValues(one_hot_points, /*bits=*/25);
  EXPECT_EQ(Encode(one_hot, /*width=*/5), FromRanges({{0, 24}}, /*bits=*/5));

  // Each interval has size 32 (> kMaxExactCalculations = 16), so both use the
  // per-interval ternary fallback: [0, 31] -> 00XXX ([0, 7]) and
  // [(1 << 20), (1 << 20) + 31] -> 101XX ([20, 23]), avoiding the spurious
  // [16, 19] values produced by merging ternary across the whole IntervalSet.
  IntervalSet disjoint_large =
      FromRanges({{0, 31}, {(1 << 20), (1 << 20) + 31}}, /*bits=*/25);
  EXPECT_EQ(Encode(disjoint_large, /*width=*/5),
            FromRanges({{0, 7}, {20, 23}}, /*bits=*/5));

  // Mixing a large interval (> 16 points) with a small exact interval (size 1)
  // evaluates each with its respective strategy.
  IntervalSet mixed = FromRanges({{0, 31}, {1 << 18, 1 << 18}}, /*bits=*/25);
  EXPECT_EQ(Encode(mixed, /*width=*/5),
            FromRanges({{0, 7}, {18, 18}}, /*bits=*/5));
}

void EncodeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs) {
  UnaryOpFuzz(
      "encode", [&](FunctionBuilder& fb, BValue l) { return fb.Encode(l); },
      [&](const IntervalSet& l) { return Encode(l, /*width=*/3); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, EncodeZ3Fuzz).WithDomains(IntervalDomain(8));

void DecodeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                  std::optional<int64_t> width) {
  UnaryOpFuzz(
      "decode",
      [&](FunctionBuilder& fb, BValue l) { return fb.Decode(l, width); },
      [&](const auto& l) { return Decode(l, width.value_or(8)); }, lhs,
      /*bits=*/3);
}
FUZZ_TEST(IntervalOpsTest, DecodeZ3Fuzz)
    .WithDomains(IntervalDomain(3),
                 fuzztest::OptionalOf(fuzztest::InRange<int8_t>(1, 8)));

TEST(IntervalOpsTest, SignExtend) {
  EXPECT_EQ(SignExtend(IntervalSet(8), 32), IntervalSet(32));
  EXPECT_EQ(SignExtend(IntervalSet::Precise(UBits(0xfc, 8)), 32),
            IntervalSet::Precise(UBits(0xfffffffc, 32)));
  // Same-width sign-extend merges the split positive/negative halves back.
  EXPECT_EQ(SignExtend(IntervalSet::Maximal(8), 8), IntervalSet::Maximal(8));
  {
    IntervalSet lhs = FromRanges({{2, 12}}, 8);
    EXPECT_EQ(SignExtend(lhs, 32), FromRanges({{2, 12}}, 32));
  }
  {
    // NB This has the available values:
    // [12, 13, 14, ..., 126, 127, -128, -127, ..., -6, -5, -4]
    IntervalSet lhs = FromRanges({{12, 0xfc /* -4 */}}, 8);
    EXPECT_EQ(SignExtend(lhs, 32),
              FromRanges(
                  {
                      {12, 127},
                      {0xffffff80 /* -128 */, 0xfffffffc /* -4 */},
                  },
                  32));
  }
  {
    IntervalSet full = IntervalSet::Maximal(8);
    EXPECT_EQ(
        SignExtend(full, 32),
        FromRanges({{0, 127}, {0xffffff80 /* -128 */, 0xffffffff /* 128 */}},
                   32));
  }
  {
    // Splitting a 16-interval input across INT_MAX/INT_MIN would produce 17
    // intervals; growth past kMaxIntervalSegments (16) is minimized back to 16.
    std::vector<Interval> many;
    for (int i = 0; i < 15; ++i) {
      many.push_back(Interval::Precise(UBits(i * 2, 8)));
    }
    many.push_back(Interval::Closed(UBits(126, 8), UBits(130, 8)));
    IntervalSet res = SignExtend(IntervalSet::Of(many), 16);
    EXPECT_LE(res.NumberOfIntervals(), 16);
    EXPECT_TRUE(res.Covers(UBits(127, 16)));
    EXPECT_TRUE(res.Covers(UBits(0xff80, 16)));
  }
}

void SignExtendZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                      int8_t bits) {
  UnaryOpFuzz(
      "sign_extend",
      [&](FunctionBuilder& fb, BValue l) { return fb.SignExtend(l, bits); },
      [&](const auto& l) { return SignExtend(l, bits); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, SignExtendZ3Fuzz)
    .WithDomains(IntervalDomain(8), fuzztest::InRange<int8_t>(9, 16));

TEST(IntervalOpsTest, ZeroExtend) {
  EXPECT_EQ(ZeroExtend(IntervalSet(8), 32), IntervalSet(32));
  EXPECT_EQ(ZeroExtend(IntervalSet::Maximal(8), 8), IntervalSet::Maximal(8));
  EXPECT_EQ(ZeroExtend(IntervalSet::Maximal(8), 32),
            FromRanges({{0, 0xff}}, 32));
  {
    IntervalSet lhs = FromRanges({{2, 12}}, 8);
    EXPECT_EQ(ZeroExtend(lhs, 32), FromRanges({{2, 12}}, 32));
  }
  {
    IntervalSet lhs = FromRanges({{12, 0xfc /* -4 */}}, 8);
    EXPECT_EQ(ZeroExtend(lhs, 32), FromRanges({{12, 0xfc}}, 32));
  }
  {
    // Non-expanding unary ops preserve inputs with > kMaxIntervalSegments (16)
    // intervals without coarsening.
    std::vector<Interval> many;
    for (int i = 0; i < 17; ++i) {
      many.push_back(Interval::Precise(UBits(i * 2, 8)));
    }
    IntervalSet res = ZeroExtend(IntervalSet::Of(many), 16);
    EXPECT_EQ(res.NumberOfIntervals(), 17);
  }
}

void ZeroExtendZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                      int8_t bits) {
  UnaryOpFuzz(
      "zero_extend",
      [&](FunctionBuilder& fb, BValue l) { return fb.ZeroExtend(l, bits); },
      [&](const auto& l) { return ZeroExtend(l, bits); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, ZeroExtendZ3Fuzz)
    .WithDomains(IntervalDomain(8), fuzztest::InRange<int8_t>(9, 16));

TEST(IntervalOpsTest, Truncate) {
  {
    IntervalSet lhs = FromRanges({{0xaff, 0xfff}}, 12);
    EXPECT_EQ(Truncate(lhs, 8), FromRanges({{0, 0xff}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa30, 0xa40}}, 12);
    EXPECT_EQ(Truncate(lhs, 8), FromRanges({{0x30, 0x40}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa40, 0xb20}}, 12);
    EXPECT_EQ(Truncate(lhs, 8), FromRanges({{0, 0x20}, {0x40, 0xff}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa30, 0xa40}, {0xb50, 0xb60}}, 12);
    EXPECT_EQ(Truncate(lhs, 8), FromRanges({{0x30, 0x40}, {0x50, 0x60}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa40, 0xb20}, {0xc25, 0xc35}}, 12);
    EXPECT_EQ(Truncate(lhs, 8),
              FromRanges({{0, 0x20}, {0x25, 0x35}, {0x40, 0xff}}, 8));
  }
}

void TruncateZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                    int8_t bits) {
  UnaryOpFuzz(
      "truncate",
      [&](FunctionBuilder& fb, BValue l) { return fb.BitSlice(l, 0, bits); },
      [&](const auto& l) { return Truncate(l, bits); }, lhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, TruncateZ3Fuzz)
    .WithDomains(IntervalDomain(8), fuzztest::InRange<int8_t>(1, 15));

TEST(IntervalOpsTest, BitSlice) {
  {
    IntervalSet lhs = FromRanges({{0xafff, 0xfffa}}, 16);
    EXPECT_EQ(BitSlice(lhs, 4, 8), FromRanges({{0, 0xff}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa30f, 0xa40a}}, 16);
    EXPECT_EQ(BitSlice(lhs, 4, 8), FromRanges({{0x30, 0x40}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa40f, 0xb20a}}, 16);
    EXPECT_EQ(BitSlice(lhs, 4, 8), FromRanges({{0, 0x20}, {0x40, 0xff}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa30f, 0xa40a}, {0xb50c, 0xb60d}}, 16);
    EXPECT_EQ(BitSlice(lhs, 4, 8), FromRanges({{0x30, 0x40}, {0x50, 0x60}}, 8));
  }
  {
    IntervalSet lhs = FromRanges({{0xa40f, 0xb20a}, {0xc250, 0xc35f}}, 16);
    EXPECT_EQ(BitSlice(lhs, 4, 8),
              FromRanges({{0, 0x20}, {0x25, 0x35}, {0x40, 0xff}}, 8));
  }
}

TEST(IntervalOpsTest, BitSliceMatchesExhaustiveOracle) {
  auto oracle_shrl = [](const IntervalSet& a, int64_t start) {
    IntervalSet result(a.BitCount());
    for (const Interval& iv : a.Intervals()) {
      result.AddInterval(
          Interval(bits_ops::ShiftRightLogical(iv.LowerBound(), start),
                   bits_ops::ShiftRightLogical(iv.UpperBound(), start)));
    }
    result.Normalize();
    return result;
  };
  auto oracle_bitslice = [](const IntervalSet& a, int64_t start,
                            int64_t width) {
    IntervalSet shifted(width);
    if (a.IsEmpty()) {
      return shifted;
    }
    if (width == 0) {
      return IntervalSet::Maximal(0);
    }
    for (const Interval& iv : a.Intervals()) {
      int64_t lo = static_cast<int64_t>(*iv.LowerBound().ToUint64());
      int64_t hi = static_cast<int64_t>(*iv.UpperBound().ToUint64());
      for (int64_t v = lo; v <= hi; ++v) {
        Bits b = bits_ops::ShiftRightLogical(UBits(v, a.BitCount()), start);
        shifted.AddInterval(Interval::Precise(b.Slice(0, width)));
      }
    }
    shifted.Normalize();
    return shifted;
  };
  for (int64_t in_w = 0; in_w <= 4; ++in_w) {
    const int64_t max_val = (1 << in_w) - 1;
    // Empty input set.
    IntervalSet empty(in_w);
    for (int64_t start = 0; start <= in_w + 2; ++start) {
      EXPECT_EQ(Shrl(empty, IntervalSet::Precise(UBits(start, 64))), empty);
      for (int64_t width = 0; width <= in_w; ++width) {
        EXPECT_EQ(BitSlice(empty, start, width),
                  oracle_bitslice(empty, start, width))
            << "empty in_w=" << in_w << " start=" << start
            << " width=" << width;
      }
    }
    // Every single interval [lo, hi].
    for (int64_t lo = 0; lo <= max_val; ++lo) {
      for (int64_t hi = lo; hi <= max_val; ++hi) {
        IntervalSet single = FromRanges({{lo, hi}}, in_w);
        for (int64_t start = 0; start <= in_w + 2; ++start) {
          EXPECT_EQ(Shrl(single, IntervalSet::Precise(UBits(start, 64))),
                    oracle_shrl(single, start))
              << "shrl single=[" << lo << "," << hi << "] in_w=" << in_w
              << " start=" << start;
          for (int64_t width = 0; width <= in_w; ++width) {
            EXPECT_EQ(BitSlice(single, start, width),
                      oracle_bitslice(single, start, width))
                << "single=[" << lo << "," << hi << "] in_w=" << in_w
                << " start=" << start << " width=" << width;
          }
        }
      }
    }
  }
  // Precise oversized shift amounts (>= int64_t max and > uint64_t max) should
  // yield precise zero (or empty for empty LHS).
  IntervalSet lhs128 = IntervalSet::Of({
      Interval(bits_ops::Concat({UBits(0x1234, 64), UBits(0x00ff, 64)}),
               bits_ops::Concat({UBits(0x1234, 64), UBits(0x01ff, 64)})),
      Interval(bits_ops::Concat({UBits(0x5678, 64), UBits(0xf000, 64)}),
               bits_ops::Concat({UBits(0x5679, 64), UBits(0x0010, 64)})),
  });
  IntervalSet huge_shift =
      IntervalSet::Precise(bits_ops::Concat({UBits(1, 64), UBits(0, 64)}));
  EXPECT_EQ(Shrl(lhs128, IntervalSet::Precise(UBits(uint64_t{1} << 63, 64))),
            IntervalSet::Precise(Bits(128)));
  EXPECT_EQ(Shrl(lhs128, huge_shift), IntervalSet::Precise(Bits(128)));
  EXPECT_EQ(Shrl(IntervalSet(128), huge_shift), IntervalSet(128));
  EXPECT_EQ(Shrl(lhs128, IntervalSet(128)), IntervalSet(128));
  // Shift by a 0-bit precise zero leaves `a` unchanged.
  EXPECT_EQ(Shrl(FromRanges({{3, 7}}, 4), IntervalSet::Precise(Bits(0))),
            FromRanges({{3, 7}}, 4));
  // Multi-interval wraparound and wide (>64-bit) slices.
  for (int64_t start : {0, 4, 8, 60, 64, 120, 128, 200}) {
    EXPECT_EQ(Shrl(lhs128, IntervalSet::Precise(UBits(start, 64))),
              oracle_shrl(lhs128, start))
        << "wide shrl start=" << start;
    for (int64_t width : {0, 1, 8, 16, 64, 80}) {
      EXPECT_EQ(BitSlice(lhs128, start, width),
                Truncate(oracle_shrl(lhs128, start), width))
          << "wide start=" << start << " width=" << width;
    }
  }
  IntervalSet max_wide = IntervalSet::Maximal(128);
  for (int64_t start : {0, 63, 120, 127, 128}) {
    EXPECT_EQ(Shrl(max_wide, IntervalSet::Precise(UBits(start, 64))),
              oracle_shrl(max_wide, start))
        << "max_wide shrl start=" << start;
    for (int64_t width : {0, 1, 8, 16, 128}) {
      EXPECT_EQ(BitSlice(max_wide, start, width),
                Truncate(oracle_shrl(max_wide, start), width))
          << "max_wide start=" << start << " width=" << width;
    }
  }
}

void BitSliceZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                    int8_t start, int8_t bits) {
  if (start + bits > 16) {
    // Invalid slice
    return;
  }
  UnaryOpFuzz(
      "bit_slice",
      [&](FunctionBuilder& fb, BValue l) {
        return fb.BitSlice(l, start, bits);
      },
      [&](const auto& l) { return BitSlice(l, start, bits); }, lhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, BitSliceZ3Fuzz)
    .WithDomains(IntervalDomain(8), fuzztest::InRange<int8_t>(1, 15),
                 fuzztest::InRange<int8_t>(1, 15));

TEST(IntervalOpsTest, DynamicBitSlice) {
  IntervalSet x = FromRanges({{10, 200}}, 8);
  IntervalSet start = FromValues({0, 2, 7, 8}, 4);

  IntervalSet expected(4);
  expected = IntervalSet::Combine(expected, interval_ops::BitSlice(x, 0, 4));
  expected = IntervalSet::Combine(expected, interval_ops::BitSlice(x, 2, 4));
  expected = IntervalSet::Combine(expected, interval_ops::BitSlice(x, 7, 4));
  expected = IntervalSet::Combine(expected, IntervalSet::Precise(UBits(0, 4)));
  expected.Normalize();

  EXPECT_EQ(interval_ops::DynamicBitSlice(x, start, /*width=*/4), expected);
}

void DynamicBitSliceZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                           absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "dynamic_bit_slice",
      [](FunctionBuilder& fb, BValue l, BValue r) {
        return fb.DynamicBitSlice(l, r, /*width=*/4);
      },
      [](const IntervalSet& l, const IntervalSet& r) {
        return interval_ops::DynamicBitSlice(l, r, /*width=*/4);
      },
      lhs, rhs, /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, DynamicBitSliceZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void EqZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
              absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "eq",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.Eq(l, r); }, Eq,
      lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, EqZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void NeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
              absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "ne",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.Ne(l, r); }, Ne,
      lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, NeZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void SLtZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "slt",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.SLt(l, r); },
      SLt, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, SLtZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void SLeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "sle",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.SLe(l, r); },
      SLe, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, SLeZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void SGtZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "sgt",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.SGt(l, r); },
      SGt, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, SGtZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void SGeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "sge",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.SGe(l, r); },
      SGe, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, SGeZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void ULtZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "ult",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.ULt(l, r); },
      ULt, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, ULtZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void ULeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "ule",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.ULe(l, r); },
      ULe, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, ULeZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void UGtZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "ugt",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.UGt(l, r); },
      UGt, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, UGtZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

void UGeZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
               absl::Span<std::pair<int64_t, int64_t> const> rhs) {
  BinaryOpFuzz(
      "uge",
      [&](FunctionBuilder& fb, BValue l, BValue r) { return fb.UGe(l, r); },
      UGe, lhs, rhs,
      /*bits=*/16);
}
FUZZ_TEST(IntervalOpsTest, UGeZ3Fuzz)
    .WithDomains(IntervalDomain(8), IntervalDomain(8));

TEST(IntervalOpsTest, MinimumBitCount) {
  EXPECT_EQ(MinimumBitCount(IntervalSet(32)), 0);
  EXPECT_EQ(MinimumBitCount(IntervalSet::Precise(UBits(0, 32))), 0);
  EXPECT_EQ(MinimumBitCount(IntervalSet::Precise(UBits(32, 32))), 6);
  EXPECT_EQ(MinimumBitCount(FromRanges({{0, 3}, {4, 5}, {30, 33}}, 32)), 6);
}

TEST(IntervalOpsTest, MinimumSignedBitCount) {
  EXPECT_EQ(MinimumSignedBitCount(IntervalSet(32)), 0);
  EXPECT_EQ(MinimumSignedBitCount(IntervalSet::Precise(UBits(0, 32))), 0);
  EXPECT_EQ(MinimumSignedBitCount(IntervalSet::Precise(UBits(32, 32))), 7);
  EXPECT_EQ(MinimumSignedBitCount(IntervalSet::Precise(SBits(-33, 32))), 7);
  EXPECT_EQ(MinimumSignedBitCount(FromSignedRanges({{-1, 0}}, 32)), 1);
  EXPECT_EQ(MinimumSignedBitCount(
                FromSignedRanges({{0, 3}, {4, 5}, {30, 33}, {-34, -2}}, 32)),
            7);
}

TEST(IntervalOpsTest, MaxPopCount) {
  EXPECT_EQ(MaxPopCount(Interval::Precise(UBits(0, 8))), 0);
  EXPECT_EQ(MaxPopCount(Interval::Precise(UBits(255, 8))), 8);
  EXPECT_EQ(MaxPopCount(Interval::Closed(UBits(2, 8), UBits(4, 8))), 2);
  EXPECT_EQ(MaxPopCount(Interval::Closed(UBits(7, 8), UBits(11, 8))), 3);
}

TEST(IntervalOpsTest, MinPopCount) {
  EXPECT_EQ(MinPopCount(Interval::Precise(UBits(0, 8))), 0);
  EXPECT_EQ(MinPopCount(Interval::Precise(UBits(255, 8))), 8);
  EXPECT_EQ(MinPopCount(Interval::Closed(UBits(2, 8), UBits(4, 8))), 1);
  EXPECT_EQ(MinPopCount(Interval::Closed(UBits(7, 8), UBits(11, 8))), 1);
}

TEST(MinimizeIntervalsTest, PrefersEarlyIntervals) {
  // All 32 6-bit [0, 63] even numbers.
  IntervalSet even_numbers =
      FromTernaryString("0bXXXXX0", /*max_unknown_bits=*/5);

  EXPECT_EQ(MinimizeIntervals(even_numbers, 1), FromRanges({{0, 62}}, 6));

  EXPECT_EQ(MinimizeIntervals(even_numbers, 2),
            FromRanges(
                {
                    // earlier entries are preferred.
                    {62, 62},
                    {0, 60},
                },
                6));

  EXPECT_EQ(MinimizeIntervals(even_numbers, 4),
            FromRanges(
                {
                    // earlier entries are preferred.
                    {62, 62},
                    {60, 60},
                    {58, 58},
                    {0, 56},
                },
                6));

  // More than number of intervals
  EXPECT_EQ(MinimizeIntervals(even_numbers, 40), even_numbers);

  // exactly the number of intervals
  EXPECT_EQ(MinimizeIntervals(even_numbers, 32), even_numbers);
}

TEST(MinimizeIntervalsTest, PrefersSmallerGaps) {
  IntervalSet source_intervals =
      // 0 - 255 range. 8 segments
      FromRanges(
          {
              // 2 to the end.
              {253, 253},
              // 103 gap
              {150, 150},
              // 20 gap
              {130, 130},
              // 10 gap
              {120, 120},
              // 5 gap
              {115, 115},
              // 10 gap
              {105, 105},
              // 20 gap
              {85, 85},
              // 82 gap
              {2, 2},
              // 2 gap to 0
          },
          8);

  ASSERT_EQ(source_intervals.NumberOfIntervals(), 8);

  EXPECT_EQ(MinimizeIntervals(source_intervals, 7),
            FromRanges(
                {
                    // 2 to the end.
                    {253, 253},
                    // 103 gap
                    {150, 150},
                    // 20 gap
                    {130, 130},
                    // 10 gap
                    {115, 120},
                    // 5 gap
                    // {115, 115}, -- merged with above.
                    // 10 gap
                    {105, 105},
                    // 20 gap
                    {85, 85},
                    // 82 gap
                    {2, 2},
                    // 2 gap to 0
                },
                8));

  EXPECT_EQ(MinimizeIntervals(source_intervals, 6),
            FromRanges(
                {
                    // 2 to the end.
                    {253, 253},
                    // 103 gap
                    {150, 150},
                    // 20 gap
                    {130, 130},
                    // 10 gap
                    {105, 120},
                    // 5 gap
                    // {115, 115}, -- merged with above.
                    // 10 gap
                    // {105, 105}, -- merged with above.
                    // 20 gap
                    {85, 85},
                    // 82 gap
                    {2, 2},
                    // 2 gap to 0
                },
                8));

  EXPECT_EQ(MinimizeIntervals(source_intervals, 5),
            FromRanges(
                {
                    // 2 to the end.
                    {253, 253},
                    // 103 gap
                    {150, 150},
                    // 20 gap
                    {105, 130},
                    // 10 gap
                    // {120, 120}, -- merged with above
                    // 5 gap
                    // {115, 115}, -- merged with above.
                    // 10 gap
                    // {105, 105}, -- merged with above.
                    // 20 gap
                    {85, 85},
                    // 82 gap
                    {2, 2},
                    // 2 gap to 0
                },
                8));
}

TEST(MinimizeIntervalsTest, MergeMultipleGroups) {
  IntervalSet source_intervals = FromRanges(
      {
          {130, 138},
          // 1 gap
          {120, 128},
          // 21 gap
          {90, 98},
          // 1 gap
          {80, 88},
          // 21 gap
          {50, 58},
          // 1 gap
          {40, 48},
          // 21 gap
          {20, 28},
          // 1 gap
          {10, 18},
      },
      8);

  ASSERT_EQ(source_intervals.NumberOfIntervals(), 8);

  EXPECT_EQ(MinimizeIntervals(source_intervals, 7),
            FromRanges(
                {
                    {130, 138},
                    // 1 gap
                    {120, 128},
                    // 21 gap
                    {90, 98},
                    // 1 gap
                    {80, 88},
                    // 21 gap
                    {50, 58},
                    // 1 gap
                    {40, 48},
                    // 21 gap
                    {10, 28},
                    // 1 gap
                    // {10, 18}, -- merge with above.
                },
                8));

  EXPECT_EQ(MinimizeIntervals(source_intervals, 6),
            FromRanges(
                {
                    {130, 138},
                    // 1 gap
                    {120, 128},
                    // 21 gap
                    {90, 98},
                    // 1 gap
                    {80, 88},
                    // 21 gap
                    {40, 58},
                    // 1 gap
                    // {40, 48}, -- merge with above.
                    // 21 gap
                    {10, 28},
                    // 1 gap
                    // {10, 18}, -- merge with above.
                },
                8));

  EXPECT_EQ(MinimizeIntervals(source_intervals, 5),
            FromRanges(
                {
                    {130, 138},
                    // 1 gap
                    {120, 128},
                    // 21 gap
                    {80, 98},
                    // 1 gap
                    // {80, 88}, -- merge with above.
                    // 21 gap
                    {40, 58},
                    // 1 gap
                    // {40, 48}, -- merge with above.
                    // 21 gap
                    {10, 28},
                    // 1 gap
                    // {10, 18}, -- merge with above.
                },
                8));

  EXPECT_EQ(MinimizeIntervals(source_intervals, 4),
            FromRanges(
                {
                    {120, 138},
                    // 1 gap
                    // {120, 128}, -- merge with above
                    // 21 gap
                    {80, 98},
                    // 1 gap
                    // {80, 88}, -- merge with above.
                    // 21 gap
                    {40, 58},
                    // 1 gap
                    // {40, 48}, -- merge with above.
                    // 21 gap
                    {10, 28},
                    // 1 gap
                    // {10, 18}, -- merge with above.
                },
                8));
}

void MinimizeIntervalsGeneratesSuperset(
    const std::vector<std::pair<int64_t, int64_t>>& ranges,
    int64_t requested_size) {
  IntervalSet source = FromRanges(ranges, 64);
  IntervalSet minimized = MinimizeIntervals(source, requested_size);

  ASSERT_LE(minimized.NumberOfIntervals(), requested_size);
  ASSERT_EQ(IntervalSet::Intersect(source, minimized), source);
}
FUZZ_TEST(MinimizeIntervalsTest, MinimizeIntervalsGeneratesSuperset)
    .WithDomains(fuzztest::VectorOf<>(
                     fuzztest::PairOf(fuzztest::NonNegative<int64_t>(),
                                      fuzztest::NonNegative<int64_t>())),
                 fuzztest::InRange<int64_t>(1, 256));

void CoversTernaryWorksForIntervals(const Interval& interval,
                                    TernarySpan ternary) {
  bool exists = false;
  for (const Bits& element : interval) {
    if (ternary == ternary_ops::Intersection(
                       ternary_ops::BitsToTernary(element), ternary)) {
      exists = true;
      break;
    }
  }
  EXPECT_EQ(interval_ops::CoversTernary(interval, ternary), exists)
      << "interval: "
      << absl::StrFormat("[%s, %s]", interval.LowerBound().ToDebugString(),
                         interval.UpperBound().ToDebugString())
      << ", ternary: " << ToString(ternary);
}
FUZZ_TEST(IntervalOpsFuzzTest, CoversTernaryWorksForIntervals)
    .WithDomains(ArbitraryInterval(8),
                 fuzztest::VectorOf(fuzztest::ElementOf({
                                        TernaryValue::kKnownZero,
                                        TernaryValue::kKnownOne,
                                        TernaryValue::kUnknown,
                                    }))
                     .WithSize(8));

TEST(IntervalOpsTest, AndIdentity) {
  IntervalSet neg_one = IntervalSet::Precise(SBits(-1, 8));
  IntervalSet test_set = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {10, 28}}, 8);
  EXPECT_EQ(interval_ops::And(neg_one, test_set), test_set);
  EXPECT_EQ(interval_ops::And(test_set, neg_one), test_set);
}

TEST(IntervalOpsTest, AndMask) {
  IntervalSet mask = IntervalSet::Of(
      {Interval::Precise(UBits(0, 8)), Interval::Precise(SBits(-1, 8))});
  IntervalSet test_set = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {10, 28}}, 8);
  EXPECT_EQ(interval_ops::And(mask, test_set),
            IntervalSet::Combine(test_set, IntervalSet::Precise(UBits(0, 8))));
  EXPECT_EQ(interval_ops::And(test_set, mask),
            IntervalSet::Combine(test_set, IntervalSet::Precise(UBits(0, 8))));
}

TEST(IntervalOpsTest, OrIdentity) {
  IntervalSet identity = IntervalSet::Precise(UBits(0, 8));
  IntervalSet test_set = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {10, 28}}, 8);
  EXPECT_EQ(interval_ops::Or(identity, test_set), test_set);
  EXPECT_EQ(interval_ops::Or(test_set, identity), test_set);
}

TEST(IntervalOpsTest, OrMask) {
  IntervalSet mask = IntervalSet::Of(
      {Interval::Precise(UBits(0, 8)), Interval::Precise(SBits(-1, 8))});
  IntervalSet test_set = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {10, 28}}, 8);
  EXPECT_EQ(interval_ops::Or(mask, test_set),
            IntervalSet::Combine(test_set, IntervalSet::Precise(SBits(-1, 8))));
  EXPECT_EQ(interval_ops::Or(test_set, mask),
            IntervalSet::Combine(test_set, IntervalSet::Precise(SBits(-1, 8))));
}

TEST(IntervalOpsTest, XorIdentity) {
  IntervalSet identity = IntervalSet::Precise(UBits(0, 8));
  IntervalSet test_set = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {10, 28}}, 8);
  EXPECT_EQ(interval_ops::Xor(identity, test_set), test_set);
  EXPECT_EQ(interval_ops::Xor(test_set, identity), test_set);
}

TEST(IntervalOpsTest, ZeroBitBitwiseOps) {
  IntervalSet zero_bits = IntervalSet::Maximal(0);
  EXPECT_EQ(interval_ops::And(zero_bits, zero_bits), zero_bits);
  EXPECT_EQ(interval_ops::Or(zero_bits, zero_bits), zero_bits);
  EXPECT_EQ(interval_ops::Xor(zero_bits, zero_bits), zero_bits);
}

TEST(IntervalOpsTest, OneHot) {
  IntervalSet test_set1 = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {10, 28}}, 8);
  EXPECT_EQ(
      interval_ops::OneHot(test_set1, LsbOrMsb::kLsb, /*max_intervals=*/4),
      FromRanges({{1, 8}, {16, 16}, {32, 32}, {128, 128}}, 9));
  EXPECT_EQ(
      interval_ops::OneHot(test_set1, LsbOrMsb::kLsb, /*max_intervals=*/16),
      FromValues({1, 2, 4, 8, 16, 32, 128}, 9));
  EXPECT_EQ(
      interval_ops::OneHot(test_set1, LsbOrMsb::kMsb, /*max_intervals=*/4),
      FromRanges({{8, 16}, {32, 32}, {64, 64}, {128, 128}}, 9));
  EXPECT_EQ(
      interval_ops::OneHot(test_set1, LsbOrMsb::kMsb, /*max_intervals=*/16),
      FromValues({8, 16, 32, 64, 128}, 9));

  IntervalSet test_set2 = FromRanges(
      {{130, 138}, {120, 128}, {90, 98}, {80, 88}, {40, 58}, {0, 28}}, 8);
  EXPECT_EQ(
      interval_ops::OneHot(test_set2, LsbOrMsb::kLsb, /*max_intervals=*/4),
      FromRanges({{1, 16}, {32, 32}, {128, 128}, {256, 256}}, 9));
  EXPECT_EQ(
      interval_ops::OneHot(test_set2, LsbOrMsb::kMsb, /*max_intervals=*/4),
      FromRanges({{1, 32}, {64, 64}, {128, 128}, {256, 256}}, 9));
}

void OneHotZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs,
                  LsbOrMsb lsb_or_msb) {
  UnaryOpFuzz(
      "one_hot",
      [&](FunctionBuilder& fb, BValue l) { return fb.OneHot(l, lsb_or_msb); },
      [&](const auto& l) { return OneHot(l, lsb_or_msb); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, OneHotZ3Fuzz)
    .WithDomains(IntervalDomain(8),
                 fuzztest::ElementOf({LsbOrMsb::kLsb, LsbOrMsb::kMsb}));

TEST(IntervalOpsTest, EmptyAndReduce) {
  EXPECT_EQ(AndReduce(IntervalSet(/*bit_count=*/5)), FromRanges({}, 1));
}

void AndReduceZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs) {
  UnaryOpFuzz(
      "and_reduce",
      [&](FunctionBuilder& fb, BValue l) { return fb.AndReduce(l); },
      [&](const auto& l) { return AndReduce(l); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, AndReduceZ3Fuzz).WithDomains(IntervalDomain(8));

TEST(IntervalOpsTest, EmptyOrReduce) {
  EXPECT_EQ(OrReduce(IntervalSet(/*bit_count=*/5)), FromRanges({}, 1));
}

void OrReduceZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs) {
  UnaryOpFuzz(
      "or_reduce",
      [&](FunctionBuilder& fb, BValue l) { return fb.OrReduce(l); },
      [&](const auto& l) { return OrReduce(l); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, OrReduceZ3Fuzz).WithDomains(IntervalDomain(8));

TEST(IntervalOpsTest, EmptyXorReduce) {
  EXPECT_EQ(XorReduce(IntervalSet(/*bit_count=*/5)), FromRanges({}, 1));
}

void XorReduceZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> lhs) {
  UnaryOpFuzz(
      "xor_reduce",
      [&](FunctionBuilder& fb, BValue l) { return fb.XorReduce(l); },
      [&](const auto& l) { return XorReduce(l); }, lhs,
      /*bits=*/8);
}
FUZZ_TEST(IntervalOpsTest, XorReduceZ3Fuzz).WithDomains(IntervalDomain(8));

TEST(IntervalOpsTest, ReduceIntervalFragmentation) {
  // Create a set with 10 separate intervals.
  IntervalSet lhs = FromValues({0, 2, 4, 6, 8, 10, 12, 14, 16, 18}, 8);
  IntervalSet rhs = lhs;

  IntervalSet result = Add(lhs, rhs);

  // The result should not be merged into a single interval because we didn't
  // aggressively reduce the inputs.
  EXPECT_GT(result.NumberOfIntervals(), 1);

  // Also verify that odd numbers in the range are NOT covered,
  // e.g., 7 is not covered because it's not generated by adding even numbers
  // and wasn't merged.
  // It would be nice to be more specific about what we expect but the merging
  // behavior is complicated and we don't want to force particular choices with
  // this test.
  EXPECT_FALSE(result.Covers(UBits(7, 8)));
}

TEST(IntervalOpsTest, ConcatEmptyAndZeroBit) {
  IntervalSet empty_concat = Concat({IntervalSet::Maximal(8), IntervalSet(4)});
  EXPECT_EQ(empty_concat.BitCount(), 12);
  EXPECT_TRUE(empty_concat.IsEmpty());

  IntervalSet zero_empty = Concat({});
  EXPECT_EQ(zero_empty.BitCount(), 0);
  EXPECT_EQ(zero_empty, IntervalSet::Precise(Bits(0)));

  IntervalSet zero_arg = Concat({IntervalSet::Maximal(0)});
  EXPECT_EQ(zero_arg.BitCount(), 0);
  EXPECT_EQ(zero_arg, IntervalSet::Precise(Bits(0)));
}

TEST(IntervalOpsTest, EmptyInputsPropagateForUDivSMulSDiv) {
  IntervalSet zero = IntervalSet::Precise(UBits(0, 8));
  IntervalSet empty(8);

  EXPECT_EQ(UDiv(empty, zero), IntervalSet(8));
  EXPECT_EQ(UDiv(zero, empty), IntervalSet(8));
  EXPECT_EQ(SMul(empty, zero, 8), IntervalSet(8));
  EXPECT_EQ(SMul(zero, empty, 8), IntervalSet(8));
  EXPECT_EQ(SDiv(empty, zero), IntervalSet(8));
  EXPECT_EQ(SDiv(zero, empty), IntervalSet(8));
}

TEST(IntervalOpsTest, ZeroBitSLtReturnsFalse) {
  EXPECT_EQ(SLt(IntervalSet::Maximal(0), IntervalSet::Maximal(0)),
            IntervalSet::Precise(UBits(0, 1)));
}

TEST(IntervalOpsTest, CoversTernarySingleDifferingLsb) {
  // Bounds differ only at the LSB, so CoversTernary's trailing subspan `t` is
  // empty. Leaving the MSB unknown prevents the `IsFullyKnown` early return so
  // both `could_be_ge` (x == 0, proper) and `could_be_le` (x == 1, proper) run
  // with `t.empty()`.
  Interval interval(UBits(0b10, 2), UBits(0b11, 2));
  EXPECT_TRUE(CoversTernary(
      interval, {TernaryValue::kKnownZero, TernaryValue::kUnknown}));
  EXPECT_TRUE(CoversTernary(interval,
                            {TernaryValue::kKnownOne, TernaryValue::kUnknown}));
  EXPECT_TRUE(CoversTernary(interval,
                            {TernaryValue::kUnknown, TernaryValue::kKnownOne}));
  EXPECT_FALSE(CoversTernary(
      interval, {TernaryValue::kUnknown, TernaryValue::kKnownZero}));
}

TEST(IntervalOpsTest, NotExactIntervals) {
  EXPECT_EQ(Not(IntervalSet(4)), IntervalSet(4));
  EXPECT_EQ(Not(IntervalSet::Maximal(0)), IntervalSet::Maximal(0));
  EXPECT_EQ(Not(IntervalSet::Precise(UBits(0, 1))),
            IntervalSet::Precise(UBits(1, 1)));
  EXPECT_EQ(Not(IntervalSet::Precise(UBits(1, 1))),
            IntervalSet::Precise(UBits(0, 1)));
  EXPECT_EQ(Not(IntervalSet::Maximal(1)), IntervalSet::Maximal(1));

  // Previously degraded to maximal via ternary conversion since [0, 9] has no
  // known bits in 4-bit width.
  EXPECT_EQ(Not(SetOf({Interval::Closed(UBits(0, 4), UBits(9, 4))})),
            SetOf({Interval::Closed(UBits(6, 4), UBits(15, 4))}));

  // Multiple disjoint intervals invert and reverse order exactly.
  IntervalSet multi = SetOf({Interval::Closed(UBits(1, 4), UBits(3, 4)),
                             Interval::Closed(UBits(10, 4), UBits(12, 4))});
  EXPECT_EQ(Not(multi), SetOf({Interval::Closed(UBits(3, 4), UBits(5, 4)),
                               Interval::Closed(UBits(12, 4), UBits(14, 4))}));
  EXPECT_EQ(Not(Not(multi)), multi);

  // Inputs with more than kMaxIntervalSegments (16) intervals stay exact since
  // Not never increases interval count.
  std::vector<Interval> many;
  for (int i = 0; i < 17; ++i) {
    many.push_back(Interval::Precise(UBits(i * 2, 8)));
  }
  IntervalSet many_set = IntervalSet::Of(many);
  EXPECT_EQ(Not(many_set).NumberOfIntervals(), 17);
  EXPECT_EQ(Not(Not(many_set)), many_set);
}

void NotZ3Fuzz(absl::Span<std::pair<int64_t, int64_t> const> vals) {
  UnaryOpFuzz(
      "not", [](FunctionBuilder& fb, BValue v) { return fb.Not(v); }, Not,
      vals);
}
FUZZ_TEST(IntervalOpsTest, NotZ3Fuzz).WithDomains(IntervalDomain(16));

}  // namespace
}  // namespace xls::interval_ops
