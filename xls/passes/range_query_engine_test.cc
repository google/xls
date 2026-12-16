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

#include "xls/passes/range_query_engine.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/math_util.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/dfs_visitor.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_ops.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/interval_set_test_utils.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/package.h"
#include "xls/ir/ternary.h"
#include "xls/ir/topo_sort.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_builder.h"
#include "xls/passes/query_engine.h"

namespace xls {
namespace {

class RangeQueryEngineTest : public IrTestBase {};

IntervalSet CreateIntervalSet(
    int64_t bit_count, absl::Span<const std::pair<int64_t, int64_t>> bounds) {
  CHECK(!bounds.empty());
  IntervalSet interval_set(bit_count);
  for (const auto& [lb, ub] : bounds) {
    interval_set.AddInterval(
        Interval(UBits(lb, bit_count), UBits(ub, bit_count)));
  }
  interval_set.Normalize();
  return interval_set;
}

LeafTypeTree<IntervalSet> BitsLTT(
    Node* node, absl::Span<const std::pair<int64_t, int64_t>> bounds) {
  CHECK(node->GetType()->IsBits());
  LeafTypeTree<IntervalSet> result(node->GetType());
  result.Set({}, CreateIntervalSet(node->BitCountOrDie(), bounds));
  return result;
}

LeafTypeTree<IntervalSet> BitsLTT(Node* node,
                                  absl::Span<const Interval> intervals) {
  CHECK(!intervals.empty());
  IntervalSet interval_set = IntervalSet::Of(intervals);
  CHECK(node->GetType()->IsBits());
  LeafTypeTree<IntervalSet> result(node->GetType());
  result.Set({}, interval_set);
  return result;
}

MATCHER_P(IntervalsAre, expected,
          absl::StrFormat("%smatch interval set of %s",
                          negation ? "doesn't " : "does ",
                          expected.ToString())) {
  return testing::ExplainMatchResult(testing::Eq(expected.type()), arg.type(),
                                     result_listener) &&
         testing::ExplainMatchResult(
             testing::ElementsAreArray(expected.elements()), arg.elements(),
             result_listener);
}

TEST_F(RangeQueryEngineTest, Add) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.Add(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 20), UBits(48, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(0, 20), UBits(15, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // We know that at most 6 bits are used, since 48 + 15 = 63 <= 2^6 - 1
  EXPECT_EQ("0b0000_0000_0000_00XX_XXXX", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(1048566, 20), Bits::AllOnes(20))}));
  engine.SetIntervalSetTree(
      y.node(),
      BitsLTT(y.node(), {Interval(UBits(1048566, 20), UBits(1048570, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Nothing is known because of the potential for overflow, even though the
  // result of additions in those ranges have a common suffix (little-endian).
  EXPECT_EQ("0bXXXX_XXXX_XXXX_XXXX_XXXX", engine.ToString(expr.node()));

  EXPECT_EQ(IntervalSetTreeToString(engine.GetIntervalSetTree(expr.node())),
            "[[0, 1048575]]");
}

TEST_F(RangeQueryEngineTest, EncodeExhaustiveSmallWidth) {
  constexpr int64_t kN = 6;

  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(kN));
  BValue y = fb.Encode(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Compute the Encode() result for a single concrete input value.
  //
  // Encode() produces ceil(log2(kN)) output bits, where each output bit is an
  // OR of a subset of the input bits. Specifically, for output bit j, we OR
  // together input bits i where the j'th bit of i is 1.
  auto eval_encode = [](const Bits& in) -> Bits {
    const int64_t out_w = CeilOfLog2(in.bit_count());
    Bits out(out_w);
    for (int64_t j = 0; j < out_w; ++j) {
      bool bit = false;
      for (int64_t i = 0; i < in.bit_count(); ++i) {
        if (((i >> j) & 1) == 0) {
          continue;
        }
        if (in.Get(i)) {
          bit = true;
          break;
        }
      }
      out = out.UpdateWithSet(j, bit);
    }
    return out;
  };

  // This test exhaustively checks Encode() across all ternary masks for a small
  // input width.
  //
  // For each ternary mask of width kN (3^kN masks), we construct the exact set
  // of possible concrete input values and compute the exact set of possible
  // outputs. We then require RangeQueryEngine's result to be a conservative
  // superset of the exact result.
  //
  // We choose kN=6 so 3^kN is manageable (729 cases), and for each case the
  // number of concrete values is at most 2^kN (64 values).
  int64_t total_patterns = 1;
  for (int64_t i = 0; i < kN; ++i) {
    total_patterns *= 3;
  }

  TernaryVector pattern(kN, TernaryValue::kKnownZero);
  for (int64_t code = 0; code < total_patterns; ++code) {
    int64_t tmp = code;
    for (int64_t i = 0; i < kN; ++i) {
      int64_t digit = tmp % 3;
      tmp /= 3;
      pattern[i] = (digit == 0)   ? TernaryValue::kKnownZero
                   : (digit == 1) ? TernaryValue::kKnownOne
                                  : TernaryValue::kUnknown;
    }

    // Turn the ternary mask into an interval set representing exactly the set
    // of concrete values that match the mask. Using max_interval_bits=kN-1
    // avoids internal heuristics that would intentionally lose precision for
    // larger masks.
    IntervalSet input_is =
        interval_ops::FromTernary(pattern, /*max_interval_bits=*/kN - 1);
    ASSERT_TRUE(input_is.IsNormalized());

    // Ground truth: evaluate Encode() for every concrete input value.
    IntervalSet expected(CeilOfLog2(kN));
    for (const Bits& in_val : input_is.Values()) {
      expected.AddInterval(Interval::Precise(eval_encode(in_val)));
    }
    expected.Normalize();

    // Provide the input range as a given, run analysis, and compare.
    RangeQueryEngine engine;
    LeafTypeTree<IntervalSet> input_ltt(x.node()->GetType());
    input_ltt.Set({}, input_is);
    engine.SetIntervalSetTree(x.node(), input_ltt);
    XLS_ASSERT_OK(engine.Populate(f));

    IntervalSet got = engine.GetIntervals(y.node()).Get({});
    EXPECT_EQ(IntervalSet::Intersect(got, expected), expected)
        << "pattern=" << ToString(pattern) << "\n  got=" << got.ToString()
        << "\n  expected=" << expected.ToString();
  }
}

TEST_F(RangeQueryEngineTest, Array) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue expr = fb.Array({x, y}, p->GetBitsType(10));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(x_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({0}));
  EXPECT_EQ(y_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({1}));

  EXPECT_EQ(IntervalSetTreeToString(engine.GetIntervalSetTree(expr.node())),
            R"([
  [[100, 150]]
  [[200, 250]]
]
)");
}

TEST_F(RangeQueryEngineTest, ArrayConcat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue w = fb.Param("w", p->GetBitsType(10));
  BValue array1 = fb.Array({x, y}, p->GetBitsType(10));
  BValue array2 = fb.Array({z, w}, p->GetBitsType(10));
  BValue expr = fb.ArrayConcat({array1, array2, array1});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(z.node(), {Interval(UBits(300, 10), UBits(350, 10))});
  IntervalSetTree w_ist =
      BitsLTT(w.node(), {Interval(UBits(400, 10), UBits(450, 10))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(w.node(), w_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(x_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({0}));
  EXPECT_EQ(y_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({1}));
  EXPECT_EQ(z_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({2}));
  EXPECT_EQ(w_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({3}));
  EXPECT_EQ(x_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({4}));
  EXPECT_EQ(y_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({5}));
}

TEST_F(RangeQueryEngineTest, ArrayIndex1D) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue array = fb.Array({x, y, z}, p->GetBitsType(10));
  BValue index0 = fb.ArrayIndex(array, {fb.Literal(UBits(0, 2))});
  BValue index1 = fb.ArrayIndex(array, {fb.Literal(UBits(1, 2))});
  BValue index2 = fb.ArrayIndex(array, {fb.Literal(UBits(2, 2))});
  BValue oob_index = fb.ArrayIndex(array, {fb.Literal(UBits(3, 2))});
  BValue i = fb.Param("i", p->GetBitsType(2));
  BValue index12 = fb.ArrayIndex(array, {i});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(z.node(), {Interval(UBits(300, 10), UBits(350, 10))});
  IntervalSetTree i_ist =
      BitsLTT(i.node(), {Interval(UBits(1, 2), UBits(2, 2))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(i.node(), i_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(x_ist.Get({}), engine.GetIntervalSetTree(index0.node()).Get({}));
  EXPECT_EQ(y_ist.Get({}), engine.GetIntervalSetTree(index1.node()).Get({}));
  EXPECT_EQ(z_ist.Get({}), engine.GetIntervalSetTree(index2.node()).Get({}));
  // An out-of-bounds index returns the highest-index element.
  EXPECT_EQ(z_ist.Get({}), engine.GetIntervalSetTree(oob_index.node()).Get({}));
  EXPECT_EQ(IntervalSet::Combine(y_ist.Get({}), z_ist.Get({})),
            engine.GetIntervalSetTree(index12.node()).Get({}));
}

TEST_F(RangeQueryEngineTest, ArrayIndex3D) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  // Dimension = [5, 6, 3]
  BValue array = fb.Literal(Value::ArrayOrDie({*Value::UBits2DArray(
                                                   {
                                                       {1, 2, 3},
                                                       {4, 5, 6},
                                                       {7, 8, 9},
                                                       {10, 11, 12},
                                                       {13, 14, 15},
                                                       {16, 17, 18},
                                                   },
                                                   32),
                                               *Value::UBits2DArray(
                                                   {
                                                       {19, 20, 21},
                                                       {22, 23, 24},
                                                       {25, 26, 27},
                                                       {28, 29, 30},
                                                       {31, 32, 33},
                                                       {34, 35, 36},
                                                   },
                                                   32),
                                               *Value::UBits2DArray(
                                                   {
                                                       {37, 38, 39},
                                                       {40, 41, 42},
                                                       {43, 44, 45},
                                                       {46, 47, 48},
                                                       {49, 50, 51},
                                                       {52, 53, 54},
                                                   },
                                                   32),
                                               *Value::UBits2DArray(
                                                   {
                                                       {55, 56, 57},
                                                       {58, 59, 60},
                                                       {61, 62, 63},
                                                       {64, 65, 66},
                                                       {67, 68, 69},
                                                       {70, 71, 72},
                                                   },
                                                   32),
                                               *Value::UBits2DArray(
                                                   {
                                                       {73, 74, 75},
                                                       {76, 77, 78},
                                                       {79, 80, 81},
                                                       {82, 83, 84},
                                                       {85, 86, 87},
                                                       {88, 89, 90},
                                                   },
                                                   32)}));
  BValue index = fb.ArrayIndex(array, {x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(2, 10), UBits(3, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(2, 10), UBits(4, 10))});
  IntervalSetTree z_ist =
      BitsLTT(z.node(), {Interval(UBits(1, 10), UBits(1, 10))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  // array[2, 2, 1] = 44
  // array[2, 3, 1] = 47
  // array[2, 4, 1] = 50
  // array[3, 2, 1] = 62
  // array[3, 3, 1] = 65
  // array[3, 4, 1] = 68

  IntervalSet expected = IntervalSet::Of({
      Interval::Precise(UBits(44, 32)),
      Interval::Precise(UBits(47, 32)),
      Interval::Precise(UBits(50, 32)),
      Interval::Precise(UBits(62, 32)),
      Interval::Precise(UBits(65, 32)),
      Interval::Precise(UBits(68, 32)),
  });

  EXPECT_EQ(expected, engine.GetIntervalSetTree(index.node()).Get({}));
}

TEST_F(RangeQueryEngineTest, ArraySlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue a = fb.Param("a", p->GetBitsType(10));
  BValue b = fb.Param("b", p->GetBitsType(10));
  BValue c = fb.Param("c", p->GetBitsType(10));
  BValue w = fb.Param("w", p->GetBitsType(10));
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue array = fb.Array({a, b, c, w, x, y, z}, p->GetBitsType(10));
  BValue slice0_3 = fb.ArraySlice(array, fb.Literal(UBits(0, 3)), 3);
  BValue slice3_4 = fb.ArraySlice(array, fb.Literal(UBits(3, 3)), 4);
  BValue slice4_8 = fb.ArraySlice(array, fb.Literal(UBits(4, 3)), 8);
  BValue i = fb.Param("i", p->GetBitsType(2));
  BValue slice12_2 = fb.ArraySlice(array, i, 2);
  BValue big_i = fb.Param("big_i", p->GetBitsType(20));
  BValue slice_oob = fb.ArraySlice(array, big_i, 2);
  BValue unbound_i = fb.Param("unbound_i", p->GetBitsType(20));
  BValue slice_unbound = fb.ArraySlice(array, unbound_i, 1);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree a_ist =
      BitsLTT(a.node(), {Interval(UBits(400, 10), UBits(450, 10))});
  IntervalSetTree b_ist =
      BitsLTT(b.node(), {Interval(UBits(500, 10), UBits(550, 10))});
  IntervalSetTree c_ist =
      BitsLTT(c.node(), {Interval(UBits(600, 10), UBits(650, 10))});
  IntervalSetTree w_ist =
      BitsLTT(w.node(), {Interval(UBits(0, 10), UBits(50, 10))});
  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(z.node(), {Interval(UBits(300, 10), UBits(350, 10))});
  IntervalSetTree i_ist =
      BitsLTT(i.node(), {Interval(UBits(1, 2), UBits(2, 2))});
  IntervalSetTree big_i_ist =
      BitsLTT(big_i.node(), {Interval(UBits(20, 20), UBits(30, 20))});

  IntervalSetTree abc_ist =
      IntervalSetTree(p->GetArrayType(3, p->GetBitsType(10)));
  abc_ist.Set({0}, a_ist.Get({}));
  abc_ist.Set({1}, b_ist.Get({}));
  abc_ist.Set({2}, c_ist.Get({}));

  IntervalSetTree wxyz_ist =
      IntervalSetTree(p->GetArrayType(4, p->GetBitsType(10)));
  wxyz_ist.Set({0}, w_ist.Get({}));
  wxyz_ist.Set({1}, x_ist.Get({}));
  wxyz_ist.Set({2}, y_ist.Get({}));
  wxyz_ist.Set({3}, z_ist.Get({}));

  IntervalSetTree xyzzzzzz_ist =
      IntervalSetTree(p->GetArrayType(8, p->GetBitsType(10)));
  xyzzzzzz_ist.Set({0}, x_ist.Get({}));
  xyzzzzzz_ist.Set({1}, y_ist.Get({}));
  xyzzzzzz_ist.Set({2}, z_ist.Get({}));
  xyzzzzzz_ist.Set({3}, z_ist.Get({}));
  xyzzzzzz_ist.Set({4}, z_ist.Get({}));
  xyzzzzzz_ist.Set({5}, z_ist.Get({}));
  xyzzzzzz_ist.Set({6}, z_ist.Get({}));
  xyzzzzzz_ist.Set({7}, z_ist.Get({}));

  IntervalSetTree bc_or_cw_ist =
      IntervalSetTree(p->GetArrayType(2, p->GetBitsType(10)));
  bc_or_cw_ist.Set({0}, IntervalSet::Combine(b_ist.Get({}), c_ist.Get({})));
  bc_or_cw_ist.Set({1}, IntervalSet::Combine(c_ist.Get({}), w_ist.Get({})));

  IntervalSetTree zz_ist =
      IntervalSetTree(p->GetArrayType(2, p->GetBitsType(10)));
  zz_ist.Set({0}, z_ist.Get({}));
  zz_ist.Set({1}, z_ist.Get({}));

  IntervalSetTree unbound_ist =
      IntervalSetTree(p->GetArrayType(1, p->GetBitsType(10)));
  unbound_ist.Set({0}, CreateIntervalSet(10, {{0, 50},
                                              {100, 150},
                                              {200, 250},
                                              {300, 350},
                                              {400, 450},
                                              {500, 550},
                                              {600, 650}}));

  engine.SetIntervalSetTree(a.node(), a_ist);
  engine.SetIntervalSetTree(b.node(), b_ist);
  engine.SetIntervalSetTree(c.node(), c_ist);
  engine.SetIntervalSetTree(w.node(), w_ist);
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(i.node(), i_ist);
  engine.SetIntervalSetTree(big_i.node(), big_i_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_THAT(engine.GetIntervalSetTree(slice0_3.node()),
              IntervalsAre(abc_ist));
  EXPECT_THAT(engine.GetIntervalSetTree(slice3_4.node()),
              IntervalsAre(wxyz_ist));
  EXPECT_THAT(engine.GetIntervalSetTree(slice4_8.node()),
              IntervalsAre(xyzzzzzz_ist));
  EXPECT_THAT(engine.GetIntervalSetTree(slice12_2.node()),
              IntervalsAre(bc_or_cw_ist));
  EXPECT_THAT(engine.GetIntervalSetTree(slice_unbound.node()),
              IntervalsAre(unbound_ist));
  EXPECT_THAT(engine.GetIntervalSetTree(slice_oob.node()),
              IntervalsAre(zz_ist));
}

TEST_F(RangeQueryEngineTest, ArrayUpdate1D) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue value = fb.Param("value", p->GetBitsType(10));
  BValue array = fb.Array({x, y, z}, p->GetBitsType(10));
  BValue update0 = fb.ArrayUpdate(array, value, {fb.Literal(UBits(0, 2))});
  BValue update1 = fb.ArrayUpdate(array, value, {fb.Literal(UBits(1, 2))});
  BValue update2 = fb.ArrayUpdate(array, value, {fb.Literal(UBits(2, 2))});
  BValue oob_update = fb.ArrayUpdate(array, value, {fb.Literal(UBits(3, 2))});
  BValue i = fb.Param("i", p->GetBitsType(2));
  BValue update12 = fb.ArrayUpdate(array, value, {i});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(z.node(), {Interval(UBits(300, 10), UBits(350, 10))});
  IntervalSetTree value_ist =
      BitsLTT(value.node(), {Interval(UBits(400, 10), UBits(450, 10))});
  IntervalSetTree i_ist =
      BitsLTT(i.node(), {Interval(UBits(1, 2), UBits(2, 2))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(value.node(), value_ist);
  engine.SetIntervalSetTree(i.node(), i_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  auto array_ist = [array_type = array.GetType()](const IntervalSet& x,
                                                  const IntervalSet& y,
                                                  const IntervalSet& z) {
    return IntervalSetTree(array_type, std::vector<IntervalSet>{x, y, z});
  };

  EXPECT_EQ(array_ist(value_ist.Get({}), y_ist.Get({}), z_ist.Get({})),
            engine.GetIntervalSetTree(update0.node()));
  EXPECT_EQ(array_ist(x_ist.Get({}), value_ist.Get({}), z_ist.Get({})),
            engine.GetIntervalSetTree(update1.node()));
  EXPECT_EQ(array_ist(x_ist.Get({}), y_ist.Get({}), value_ist.Get({})),
            engine.GetIntervalSetTree(update2.node()));
  // An out-of-bounds update leaves the array unchanged.
  EXPECT_EQ(array_ist(x_ist.Get({}), y_ist.Get({}), z_ist.Get({})),
            engine.GetIntervalSetTree(oob_update.node()));
  // If multiple elements could be updated, we get the union of each element's
  // initial value & the updated value.
  EXPECT_EQ(array_ist(x_ist.Get({}),
                      IntervalSet::Combine(y_ist.Get({}), value_ist.Get({})),
                      IntervalSet::Combine(z_ist.Get({}), value_ist.Get({}))),
            engine.GetIntervalSetTree(update12.node()));
}

TEST_F(RangeQueryEngineTest, ArrayUpdateBigArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  constexpr int64_t kMaxX = 3;
  constexpr int64_t kSetValue = 100;
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue idx = fb.ZeroExtend(x, 3);
  BValue y = fb.Literal(UBits(kSetValue, 8));
  XLS_ASSERT_OK_AND_ASSIGN(
      Value arr, ValueBuilder::UBitsArray(
                     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 8)
                     .Build());
  BValue target = fb.Literal(arr);
  BValue update = fb.ArrayUpdate(target, y, {idx});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      IntervalSetTree ist,
      IntervalSetTree::CreateFromFunction(
          update.GetType(),
          [&](Type* t, absl::Span<const int64_t> idx) -> IntervalSet {
            Interval existing = Interval::Precise(arr.element(idx[0]).bits());
            if (idx[0] <= kMaxX) {
              return IntervalSet::Of(
                  {Interval::Precise(UBits(kSetValue, 8)), existing});
            }
            return IntervalSet::Of({existing});
          }));

  EXPECT_THAT(engine.GetIntervalSetTree(update.node()), IntervalsAre(ist));
}

TEST_F(RangeQueryEngineTest, ArrayUpdateBigArrayIsAlwaysConstrained) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  constexpr int64_t kMaxX = 3;
  constexpr int64_t kSetValue = 100;
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue y = fb.Literal(UBits(kSetValue, 8));
  XLS_ASSERT_OK_AND_ASSIGN(
      Value arr, ValueBuilder::UBitsArray(
                     {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, 8)
                     .Build());
  BValue target = fb.Literal(arr);
  BValue update = fb.ArrayUpdate(target, y, {x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      IntervalSetTree ist,
      IntervalSetTree::CreateFromFunction(
          update.GetType(),
          [&](Type* t, absl::Span<const int64_t> idx) -> IntervalSet {
            Interval existing = Interval::Precise(arr.element(idx[0]).bits());
            if (idx[0] <= kMaxX) {
              return IntervalSet::Of(
                  {Interval::Precise(UBits(kSetValue, 8)), existing});
            }
            return IntervalSet::Of({existing});
          }));

  EXPECT_THAT(engine.GetIntervalSetTree(update.node()), IntervalsAre(ist));
}

TEST_F(RangeQueryEngineTest, ArrayUpdate3D) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Dimension = [5, 6, 3]
  XLS_ASSERT_OK_AND_ASSIGN(Value array_value,
                           ValueBuilder::Array({ValueBuilder::UBits2DArray(
                                                    {
                                                        {1, 2, 3},
                                                        {4, 5, 6},
                                                        {7, 8, 9},
                                                        {10, 11, 12},
                                                        {13, 14, 15},
                                                        {16, 17, 18},
                                                    },
                                                    32),
                                                ValueBuilder::UBits2DArray(
                                                    {
                                                        {19, 20, 21},
                                                        {22, 23, 24},
                                                        {25, 26, 27},
                                                        {28, 29, 30},
                                                        {31, 32, 33},
                                                        {34, 35, 36},
                                                    },
                                                    32),
                                                ValueBuilder::UBits2DArray(
                                                    {
                                                        {37, 38, 39},
                                                        {40, 41, 42},
                                                        {43, 44, 45},
                                                        {46, 47, 48},
                                                        {49, 50, 51},
                                                        {52, 53, 54},
                                                    },
                                                    32),
                                                ValueBuilder::UBits2DArray(
                                                    {
                                                        {55, 56, 57},
                                                        {58, 59, 60},
                                                        {61, 62, 63},
                                                        {64, 65, 66},
                                                        {67, 68, 69},
                                                        {70, 71, 72},
                                                    },
                                                    32),
                                                ValueBuilder::UBits2DArray(
                                                    {
                                                        {73, 74, 75},
                                                        {76, 77, 78},
                                                        {79, 80, 81},
                                                        {82, 83, 84},
                                                        {85, 86, 87},
                                                        {88, 89, 90},
                                                    },
                                                    32)})
                               .Build());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue array = fb.Literal(array_value);
  BValue value = fb.Param("value", p->GetBitsType(32));
  BValue update = fb.ArrayUpdate(array, value, {x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(2, 10), UBits(3, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(2, 10), UBits(4, 10))});
  IntervalSetTree z_ist =
      BitsLTT(z.node(), {Interval(UBits(1, 10), UBits(1, 10))});
  IntervalSetTree value_ist =
      BitsLTT(value.node(), {Interval(UBits(500, 32), UBits(500, 32))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(value.node(), value_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  // Could update any of:
  //   array[2, 2, 1],
  //   array[2, 3, 1],
  //   array[2, 4, 1],
  //   array[3, 2, 1],
  //   array[3, 3, 1], or
  //   array[3, 4, 1].
  XLS_ASSERT_OK_AND_ASSIGN(
      IntervalSetTree expected,
      IntervalSetTree::CreateFromFunction(
          array.GetType(),
          [&](Type*,
              absl::Span<const int64_t> index) -> absl::StatusOr<IntervalSet> {
            return IntervalSet::Precise(array_value.element(index[0])
                                            .element(index[1])
                                            .element(index[2])
                                            .bits());
          }));
  expected.Set({2, 2, 1}, IntervalSet::Combine(expected.Get({2, 2, 1}),
                                               value_ist.Get({})));
  expected.Set({2, 3, 1}, IntervalSet::Combine(expected.Get({2, 3, 1}),
                                               value_ist.Get({})));
  expected.Set({2, 4, 1}, IntervalSet::Combine(expected.Get({2, 4, 1}),
                                               value_ist.Get({})));
  expected.Set({3, 2, 1}, IntervalSet::Combine(expected.Get({3, 2, 1}),
                                               value_ist.Get({})));
  expected.Set({3, 3, 1}, IntervalSet::Combine(expected.Get({3, 3, 1}),
                                               value_ist.Get({})));
  expected.Set({3, 4, 1}, IntervalSet::Combine(expected.Get({3, 4, 1}),
                                               value_ist.Get({})));

  EXPECT_EQ(expected, engine.GetIntervalSetTree(update.node()));
}

TEST_F(RangeQueryEngineTest, AndReduce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.AndReduce(x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 20), UBits(48, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval does not cover 2^20 - 1, so the result is known to be 0.
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(500, 20), Bits::AllOnes(20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval does cover 2^20 - 1, so we don't know the value.
  EXPECT_EQ("0bX", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(Bits::AllOnes(20), Bits::AllOnes(20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval only covers 2^20 - 1, so the result is known to be 1.
  EXPECT_EQ("0b1", engine.ToString(expr.node()));
}

void ConcatIsCorrect(const IntervalSet& x_intervals,
                     const IntervalSet& y_intervals,
                     const IntervalSet& z_intervals) {
  constexpr std::string_view kTestName =
      "RangeQueryEngineFuzzTest.ConcatIsCorrect";

  auto p = std::make_unique<VerifiedPackage>(kTestName);
  FunctionBuilder fb(kTestName, p.get());
  BValue x = fb.Param("x", p->GetBitsType(x_intervals.BitCount()));
  BValue y = fb.Param("y", p->GetBitsType(y_intervals.BitCount()));
  BValue z = fb.Param("z", p->GetBitsType(z_intervals.BitCount()));
  BValue expr = fb.Concat({x, y, z});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(),
                            BitsLTT(x.node(), x_intervals.Intervals()));
  engine.SetIntervalSetTree(y.node(),
                            BitsLTT(y.node(), y_intervals.Intervals()));
  engine.SetIntervalSetTree(z.node(),
                            BitsLTT(z.node(), z_intervals.Intervals()));
  XLS_ASSERT_OK(engine.Populate(f));

  for (const Bits& bits_x : x_intervals.Values()) {
    for (const Bits& bits_y : y_intervals.Values()) {
      for (const Bits& bits_z : z_intervals.Values()) {
        Bits concatenated = bits_ops::Concat({bits_x, bits_y, bits_z});
        EXPECT_TRUE(engine.GetIntervalSetTree(expr.node())
                        .Get({})
                        .Covers(concatenated));
      }
    }
  }
}
FUZZ_TEST(RangeQueryEngineFuzzTest, ConcatIsCorrect)
    .WithDomains(NonemptyNormalizedIntervalSet(6),
                 NonemptyNormalizedIntervalSet(5),
                 NonemptyNormalizedIntervalSet(3));

// This is a property test: for all concrete x/start values allowed by the
// given interval sets, the range analysis result must cover the concrete
// DynamicBitSlice(x, start, 4) value.
//
// We use Covers() (not equality) because RangeQueryEngine is allowed to be
// conservative; this test is intended to detect unsoundness.
void DynamicBitSliceIsCorrect(const IntervalSet& x_intervals,
                              const IntervalSet& start_intervals) {
  constexpr std::string_view kTestName =
      "RangeQueryEngineFuzzTest.DynamicBitSliceIsCorrect";

  auto p = std::make_unique<VerifiedPackage>(kTestName);
  FunctionBuilder fb(kTestName, p.get());
  BValue x = fb.Param("x", p->GetBitsType(x_intervals.BitCount()));
  BValue start = fb.Param("start", p->GetBitsType(start_intervals.BitCount()));
  BValue expr = fb.DynamicBitSlice(x, start, /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(),
                            BitsLTT(x.node(), x_intervals.Intervals()));
  engine.SetIntervalSetTree(start.node(),
                            BitsLTT(start.node(), start_intervals.Intervals()));
  XLS_ASSERT_OK(engine.Populate(f));

  for (const Bits& x_bits : x_intervals.Values()) {
    for (const Bits& start_bits : start_intervals.Values()) {
      const int64_t shift_amount =
          bits_ops::UnsignedBitsToSaturatedInt64(start_bits);
      Bits out(4);
      if (shift_amount < x_bits.bit_count()) {
        out = bits_ops::ShiftRightLogical(x_bits, shift_amount)
                  .Slice(0, /*width=*/4);
      }
      EXPECT_TRUE(engine.GetIntervalSetTree(expr.node()).Get({}).Covers(out));
    }
  }
}

FUZZ_TEST(RangeQueryEngineFuzzTest, DynamicBitSliceIsCorrect)
    .WithDomains(NonemptyNormalizedIntervalSet(6),
                 NonemptyNormalizedIntervalSet(3));

TEST_F(RangeQueryEngineTest, Decode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue expr = fb.Decode(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(2, 4), UBits(4, 4)),
                                   Interval::Precise(UBits(9, 4))}));
  XLS_ASSERT_OK(engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(IntervalSetTreeView intervals_tree_1,
                           engine.GetIntervalSetTreeView(expr.node()));
  EXPECT_EQ(intervals_tree_1.Get({}),
            IntervalSet::Of({Interval::Precise(Bits::PowerOfTwo(2, 16)),
                             Interval::Precise(Bits::PowerOfTwo(3, 16)),
                             Interval::Precise(Bits::PowerOfTwo(4, 16)),
                             Interval::Precise(Bits::PowerOfTwo(9, 16))}));
}

TEST_F(RangeQueryEngineTest, DecodePrecise) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue expr = fb.Decode(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(9, 4))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0000_0010_0000_0000", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, DecodePreciseOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue expr = fb.Decode(x, /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(10, 4))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b00_0000_0000", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(13, 4))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b00_0000_0000", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, DynamicBitSlicePreciseStart) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue start = fb.Literal(UBits(2, 3));
  BValue expr = fb.DynamicBitSlice(x, start, /*width=*/4);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  IntervalSet x_intervals =
      IntervalSet::Of({Interval(UBits(10, 8), UBits(200, 8))});
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(),
                            BitsLTT(x.node(), x_intervals.Intervals()));
  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSet expected =
      interval_ops::BitSlice(x_intervals, /*start=*/2, /*width=*/4);
  IntervalSet got = engine.GetIntervals(expr.node()).Get({});
  EXPECT_EQ(got, expected);
}

TEST_F(RangeQueryEngineTest, DynamicBitSliceSmallStartSet) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue start = fb.Param("start", p->GetBitsType(4));
  BValue expr = fb.DynamicBitSlice(x, start, /*width=*/4);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  IntervalSet x_intervals =
      IntervalSet::Of({Interval(UBits(10, 8), UBits(200, 8))});
  IntervalSet start_intervals = IntervalSet::Of(
      {Interval::Precise(UBits(0, 4)), Interval::Precise(UBits(2, 4)),
       Interval::Precise(UBits(7, 4)), Interval::Precise(UBits(8, 4))});
  start_intervals.Normalize();

  IntervalSet expected(4);
  expected.Normalize();
  expected =
      IntervalSet::Combine(expected, interval_ops::BitSlice(x_intervals, 0, 4));
  expected =
      IntervalSet::Combine(expected, interval_ops::BitSlice(x_intervals, 2, 4));
  expected =
      IntervalSet::Combine(expected, interval_ops::BitSlice(x_intervals, 7, 4));
  expected.AddInterval(Interval::Precise(UBits(0, 4)));
  expected.Normalize();

  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(),
                            BitsLTT(x.node(), x_intervals.Intervals()));
  engine.SetIntervalSetTree(start.node(),
                            BitsLTT(start.node(), start_intervals.Intervals()));
  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSet got = engine.GetIntervals(expr.node()).Get({});
  EXPECT_EQ(got, expected);
}

TEST_F(RangeQueryEngineTest, DynamicBitSliceAlwaysOvershiftIsZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue start = fb.Param("start", p->GetBitsType(4));
  BValue expr = fb.DynamicBitSlice(x, start, /*width=*/4);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  IntervalSet x_intervals =
      IntervalSet::Of({Interval(UBits(10, 8), UBits(200, 8))});
  IntervalSet start_intervals =
      IntervalSet::Of({Interval(UBits(8, 4), UBits(15, 4))});
  start_intervals.Normalize();

  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(),
                            BitsLTT(x.node(), x_intervals.Intervals()));
  engine.SetIntervalSetTree(start.node(),
                            BitsLTT(start.node(), start_intervals.Intervals()));
  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSet got = engine.GetIntervals(expr.node()).Get({});
  EXPECT_EQ(got, IntervalSet::Precise(UBits(0, 4)));
}

TEST_F(RangeQueryEngineTest, DynamicBitSliceLargeStartFallsBackToMaximal) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue start = fb.Param("start", p->GetBitsType(16));
  BValue expr = fb.DynamicBitSlice(x, start, /*width=*/4);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  IntervalSet x_intervals =
      IntervalSet::Of({Interval(UBits(10, 8), UBits(200, 8))});
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(),
                            BitsLTT(x.node(), x_intervals.Intervals()));
  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSet got = engine.GetIntervals(expr.node()).Get({});
  EXPECT_TRUE(got.IsMaximal());
}

TEST_F(RangeQueryEngineTest, DecodeUnconstrained) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue expr = fb.Decode(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // With an unconstrained input (and only 16 possible outputs), we get a full
  // interval set.
  RangeQueryEngine engine = RangeQueryEngine();
  engine = RangeQueryEngine();
  XLS_ASSERT_OK(engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(IntervalSetTreeView intervals_tree,
                           engine.GetIntervalSetTreeView(expr.node()));
  EXPECT_EQ(intervals_tree.Get({}),
            IntervalSet::Of({
                Interval(Bits::PowerOfTwo(0, 16), Bits::PowerOfTwo(1, 16)),
                Interval::Precise(Bits::PowerOfTwo(2, 16)),
                Interval::Precise(Bits::PowerOfTwo(3, 16)),
                Interval::Precise(Bits::PowerOfTwo(4, 16)),
                Interval::Precise(Bits::PowerOfTwo(5, 16)),
                Interval::Precise(Bits::PowerOfTwo(6, 16)),
                Interval::Precise(Bits::PowerOfTwo(7, 16)),
                Interval::Precise(Bits::PowerOfTwo(8, 16)),
                Interval::Precise(Bits::PowerOfTwo(9, 16)),
                Interval::Precise(Bits::PowerOfTwo(10, 16)),
                Interval::Precise(Bits::PowerOfTwo(11, 16)),
                Interval::Precise(Bits::PowerOfTwo(12, 16)),
                Interval::Precise(Bits::PowerOfTwo(13, 16)),
                Interval::Precise(Bits::PowerOfTwo(14, 16)),
                Interval::Precise(Bits::PowerOfTwo(15, 16)),
            }));
}

TEST_F(RangeQueryEngineTest, DecodeUnconstrainedOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue expr = fb.Decode(x, /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // With an unconstrained input (and only 10 possible outputs), we get a full
  // interval set - including 0, since overflow is possible.
  RangeQueryEngine engine = RangeQueryEngine();
  engine = RangeQueryEngine();
  XLS_ASSERT_OK(engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(IntervalSetTreeView intervals_tree,
                           engine.GetIntervalSetTreeView(expr.node()));
  EXPECT_EQ(intervals_tree.Get({}),
            IntervalSet::Of({
                Interval(UBits(0, 10), Bits::PowerOfTwo(1, 10)),
                Interval::Precise(Bits::PowerOfTwo(2, 10)),
                Interval::Precise(Bits::PowerOfTwo(3, 10)),
                Interval::Precise(Bits::PowerOfTwo(4, 10)),
                Interval::Precise(Bits::PowerOfTwo(5, 10)),
                Interval::Precise(Bits::PowerOfTwo(6, 10)),
                Interval::Precise(Bits::PowerOfTwo(7, 10)),
                Interval::Precise(Bits::PowerOfTwo(8, 10)),
                Interval::Precise(Bits::PowerOfTwo(9, 10)),
            }));
}

TEST_F(RangeQueryEngineTest, DecodeUnconstrainedWide) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(5));
  BValue expr = fb.Decode(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // With an unconstrained input (and 32 possible outputs), we get a minimized
  // interval set, collapsing the first several intervals.
  RangeQueryEngine engine = RangeQueryEngine();
  engine = RangeQueryEngine();
  XLS_ASSERT_OK(engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(IntervalSetTreeView intervals_tree,
                           engine.GetIntervalSetTreeView(expr.node()));
  EXPECT_EQ(intervals_tree.Get({}),
            IntervalSet::Of({
                Interval(Bits::PowerOfTwo(0, 32), Bits::PowerOfTwo(16, 32)),
                Interval::Precise(Bits::PowerOfTwo(17, 32)),
                Interval::Precise(Bits::PowerOfTwo(18, 32)),
                Interval::Precise(Bits::PowerOfTwo(19, 32)),
                Interval::Precise(Bits::PowerOfTwo(20, 32)),
                Interval::Precise(Bits::PowerOfTwo(21, 32)),
                Interval::Precise(Bits::PowerOfTwo(22, 32)),
                Interval::Precise(Bits::PowerOfTwo(23, 32)),
                Interval::Precise(Bits::PowerOfTwo(24, 32)),
                Interval::Precise(Bits::PowerOfTwo(25, 32)),
                Interval::Precise(Bits::PowerOfTwo(26, 32)),
                Interval::Precise(Bits::PowerOfTwo(27, 32)),
                Interval::Precise(Bits::PowerOfTwo(28, 32)),
                Interval::Precise(Bits::PowerOfTwo(29, 32)),
                Interval::Precise(Bits::PowerOfTwo(30, 32)),
                Interval::Precise(Bits::PowerOfTwo(31, 32)),
            }));
}

TEST_F(RangeQueryEngineTest, Eq) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.Eq(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise and equivalent, we know they are
  // equal.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(560, 20), UBits(560, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(560, 20), UBits(560, 20)),
                                   Interval(UBits(560, 20), UBits(560, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the interval sets overlap, we don't know anything about them.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(100, 20), UBits(200, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(150, 20), UBits(300, 20)),
                                   Interval(UBits(400, 20), UBits(500, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0bX", engine.ToString(expr.node()));

  // When the interval sets are disjoint, we know they are not equal.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(100, 20), UBits(200, 20)),
                                      Interval(UBits(550, 20), UBits(600, 20)),
                                      Interval(UBits(850, 20), UBits(900, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(400, 20), UBits(500, 20)),
                                   Interval(UBits(700, 20), UBits(800, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Gate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.Gate(cond, x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  LeafTypeTree<IntervalSet> interval_set =
      BitsLTT(x.node(), {Interval(UBits(600, 20), UBits(700, 20))});
  engine.SetIntervalSetTree(x.node(), interval_set);
  XLS_ASSERT_OK(engine.Populate(f));

  // Gate can either produce zero or the data operand value.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(x.node(), {{0, 0}, {600, 700}}));
}

TEST_F(RangeQueryEngineTest, GateWithConditionTrue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue cond = fb.Literal(Value(UBits(1, 1)));
  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.Gate(cond, x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(), BitsLTT(x.node(), {{600, 700}}));
  XLS_ASSERT_OK(engine.Populate(f));

  // With the gated condition true the gate operation produces the original
  // value.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(x.node(), {{600, 700}}));
}

TEST_F(RangeQueryEngineTest, GateWithConditionFalse) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue cond = fb.Literal(Value(UBits(0, 1)));
  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.Gate(cond, x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(x.node(), BitsLTT(x.node(), {{600, 700}}));
  XLS_ASSERT_OK(engine.Populate(f));

  // With the gated condition false the gate operation is the identity.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(x.node(), {{0, 0}}));
}

TEST_F(RangeQueryEngineTest, GateWithCompoundType) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue tuple = fb.Tuple({x, y, y});
  BValue gate = fb.Gate(cond, tuple);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  engine.SetIntervalSetTree(x.node(), BitsLTT(x.node(), {{100, 150}}));
  engine.SetIntervalSetTree(y.node(), BitsLTT(y.node(), {{20000, 25000}}));
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(engine.GetIntervalSetTree(gate.node()).Get({0}),
            CreateIntervalSet(10, {{0, 0}, {100, 150}}));
  EXPECT_EQ(engine.GetIntervalSetTree(gate.node()).Get({1}),
            CreateIntervalSet(20, {{0, 0}, {20000, 25000}}));
  EXPECT_EQ(engine.GetIntervalSetTree(gate.node()).Get({2}),
            CreateIntervalSet(20, {{0, 0}, {20000, 25000}}));
}

TEST_F(RangeQueryEngineTest, Identity) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.Identity(x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  LeafTypeTree<IntervalSet> interval_set =
      BitsLTT(x.node(), {Interval(UBits(600, 20), UBits(700, 20))});
  engine.SetIntervalSetTree(x.node(), interval_set);
  XLS_ASSERT_OK(engine.Populate(f));

  // Identity function should leave intervals unaffected.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()), interval_set);
}

TEST_F(RangeQueryEngineTest, LiteralSimple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue lit = fb.Literal(UBits(57, 20));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  // The interval set of a literal should be a single interval starting and
  // ending at its value.
  EXPECT_EQ(engine.GetIntervalSetTree(lit.node()),
            BitsLTT(lit.node(), {Interval(UBits(57, 20), UBits(57, 20))}));
}

TEST_F(RangeQueryEngineTest, LiteralNonBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue lit = fb.Literal(
      Value::TupleOwned({Value(UBits(100, 123)), Value(UBits(140, 200)),
                         *Value::UBitsArray({27, 53, 62}, 10)}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  // The interval set of a literal should be a single interval starting and
  // ending at its value.
  LeafTypeTree<IntervalSet> expected(lit.node()->GetType());
  expected.Set({0}, IntervalSet::Precise(UBits(100, 123)));
  expected.Set({1}, IntervalSet::Precise(UBits(140, 200)));
  expected.Set({2, 0}, IntervalSet::Precise(UBits(27, 10)));
  expected.Set({2, 1}, IntervalSet::Precise(UBits(53, 10)));
  expected.Set({2, 2}, IntervalSet::Precise(UBits(62, 10)));

  EXPECT_EQ(engine.GetIntervalSetTree(lit.node()), expected);
}

TEST_F(RangeQueryEngineTest, And) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue z = fb.Param("z", p->GetBitsType(8));
  BValue expr = fb.And({x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise, we know the exact result.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(0b1111'0000, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1000_0000", engine.ToString(expr.node()));

  // With one imprecise interval, things are less certain.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1111'0000, 8), Bits::AllOnes(8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1000_X000", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Nand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue z = fb.Param("z", p->GetBitsType(8));
  BValue expr = fb.Nand({x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise, we know the exact result.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(0b1111'0000, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0111_1111", engine.ToString(expr.node()));

  // With one imprecise interval, things are less certain.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1111'0000, 8), Bits::AllOnes(8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0111_X111", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Nor) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue z = fb.Param("z", p->GetBitsType(8));
  BValue expr = fb.Nor({x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise, we know the exact result.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(0b1111'0000, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0000_0001", engine.ToString(expr.node()));

  // With one imprecise interval, things are less certain.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1111'0000, 8), Bits::AllOnes(8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0000_000X", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Or) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue z = fb.Param("z", p->GetBitsType(8));
  BValue expr = fb.Or({x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise, we know the exact result.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(0b1111'0000, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1111_1110", engine.ToString(expr.node()));

  // With one imprecise interval, things are less certain.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1111'0000, 8), Bits::AllOnes(8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1111_111X", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Xor) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue z = fb.Param("z", p->GetBitsType(8));
  BValue expr = fb.Xor({x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise, we know the exact result.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval::Precise(UBits(0b1111'0000, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1001_0110", engine.ToString(expr.node()));

  // With one imprecise interval, things are less certain.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1111'0000, 8), Bits::AllOnes(8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval::Precise(UBits(0b1100'1100, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval::Precise(UBits(0b1010'1010, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1001_XXXX", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Ne) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.Ne(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are precise and equivalent, we know they are
  // equal.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(560, 20), UBits(560, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(560, 20), UBits(560, 20)),
                                   Interval(UBits(560, 20), UBits(560, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the interval sets overlap, we don't know anything about them.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(100, 20), UBits(200, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(150, 20), UBits(300, 20)),
                                   Interval(UBits(400, 20), UBits(500, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0bX", engine.ToString(expr.node()));

  // When the interval sets are disjoint, we know they are not equal.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(100, 20), UBits(200, 20)),
                                      Interval(UBits(550, 20), UBits(600, 20)),
                                      Interval(UBits(850, 20), UBits(900, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(400, 20), UBits(500, 20)),
                                   Interval(UBits(700, 20), UBits(800, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Neg) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.Negate(x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(SBits(600, 20), SBits(700, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Negation is antitone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(x.node(), {Interval(SBits(-700, 20), SBits(-600, 20))}));
}

TEST_F(RangeQueryEngineTest, OrReduce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.OrReduce(x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(1, 20), UBits(48, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval does not cover 0, so the result is known to be 1.
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 20), UBits(48, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval does cover 0, so we don't know the value.
  EXPECT_EQ("0bX", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 20), UBits(0, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval only covers 0, so the result is known to be 0.
  EXPECT_EQ("0b0", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, Param) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  // The interval set of a param should be a single interval covering all bit
  // patterns with the bit count of the param.
  EXPECT_EQ(engine.GetIntervalSetTree(x.node()),
            BitsLTT(x.node(), {Interval(Bits(20), Bits::AllOnes(20))}));
}

TEST_F(RangeQueryEngineTest, Sel) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(10));
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue def = fb.Param("def", p->GetBitsType(10));
  BValue expr = fb.Select(selector, {x, y, z}, def);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(y.node(), {Interval(UBits(300, 10), UBits(350, 10))});
  IntervalSetTree def_ist =
      BitsLTT(y.node(), {Interval(UBits(1023, 10), UBits(1023, 10))});

  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(0, 10), UBits(1, 10))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(def.node(), def_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  // Usual test case where only part of the valid inputs are covered.
  EXPECT_EQ(IntervalSet::Combine(x_ist.Get({}), y_ist.Get({})),
            engine.GetIntervalSetTree(expr.node()).Get({}));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(2, 10), UBits(10, 10))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(def.node(), def_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  // Test case where default is covered.
  EXPECT_EQ(IntervalSet::Combine(z_ist.Get({}), def_ist.Get({})),
            engine.GetIntervalSetTree(expr.node()).Get({}));
}

TEST_F(RangeQueryEngineTest, SelHugeSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(100));
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue def = fb.Param("def", p->GetBitsType(10));
  BValue expr = fb.Select(selector, {x, y, z}, def);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(y.node(), {Interval(UBits(300, 10), UBits(350, 10))});
  IntervalSetTree def_ist =
      BitsLTT(y.node(), {Interval(UBits(1023, 10), UBits(1023, 10))});

  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(),
              {Interval::Precise(bits_ops::Concat(
                  {UBits(0, 10), UBits(1, 1), UBits(0, 89)}))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  engine.SetIntervalSetTree(def.node(), def_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  // Test case where default is covered.
  EXPECT_EQ(def_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({}));
}

TEST_F(RangeQueryEngineTest, OneHotSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(3));
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue expr = fb.OneHotSelect(selector, {x, y, z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  // Usual test case where only part of the valid inputs are covered.
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(32, 10), UBits(33, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(64, 10), UBits(66, 10))});
  IntervalSetTree z_ist =
      BitsLTT(y.node(), {Interval(UBits(128, 10), UBits(135, 10))});

  IntervalSet x_exactly = x_ist.Get({});
  IntervalSet y_exactly = y_ist.Get({});
  IntervalSet z_exactly = z_ist.Get({});
  IntervalSet x_or_not =
      IntervalSet::Combine(x_exactly, IntervalSet::Precise(UBits(0, 10)));
  IntervalSet y_or_not =
      IntervalSet::Combine(y_exactly, IntervalSet::Precise(UBits(0, 10)));
  IntervalSet z_or_not =
      IntervalSet::Combine(z_exactly, IntervalSet::Precise(UBits(0, 10)));

  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(1, 3), UBits(3, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(interval_ops::Or(x_or_not, y_or_not),
            engine.GetIntervalSetTree(expr.node()).Get({}));

  // Test case with non-overlapping bits for selector
  // TODO(epastor): Fix test once this is better-supported by RQE.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(1, 3), UBits(2, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(interval_ops::Or(x_or_not, y_or_not),
            engine.GetIntervalSetTree(expr.node()).Get({}));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(2, 3), UBits(6, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(interval_ops::Or(interval_ops::Or(x_or_not, y_or_not), z_or_not),
            engine.GetIntervalSetTree(expr.node()).Get({}));

  // Test case where default is covered.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(0, 3), UBits(1, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(x_or_not, engine.GetIntervalSetTree(expr.node()).Get({}));

  // Test case where x is always selected, and y may or may not be.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(1, 3), UBits(1, 3)),
                                Interval(UBits(3, 3), UBits(3, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(interval_ops::Or(x_exactly, y_or_not),
            engine.GetIntervalSetTree(expr.node()).Get({}));
}

TEST_F(RangeQueryEngineTest, PrioritySel) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(3));
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  BValue d = fb.Literal(UBits(0, 10));
  BValue expr = fb.PrioritySelect(selector, {x, y, z}, d);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  // Usual test case where only part of the valid inputs are covered.
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(200, 10), UBits(250, 10))});
  IntervalSetTree z_ist =
      BitsLTT(y.node(), {Interval(UBits(300, 10), UBits(350, 10))});

  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(1, 3), UBits(2, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(IntervalSet::Combine(x_ist.Get({}), y_ist.Get({})),
            engine.GetIntervalSetTree(expr.node()).Get({}));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval::Precise(UBits(4, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(z_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({}));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(1, 3), UBits(4, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(
      IntervalSet::Combine(IntervalSet::Combine(x_ist.Get({}), y_ist.Get({})),
                           z_ist.Get({})),
      engine.GetIntervalSetTree(expr.node()).Get({}));

  // Test case with overlapping bits for selector.
  // TODO(epastor): Fix test once this is better supported.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(5, 3), UBits(7, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(IntervalSet::Combine(x_ist.Get({}), y_ist.Get({})),
            engine.GetIntervalSetTree(expr.node()).Get({}));

  // Test case where default is covered.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      selector.node(),
      BitsLTT(selector.node(), {Interval(UBits(0, 3), UBits(1, 3))}));
  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  engine.SetIntervalSetTree(z.node(), z_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(
      IntervalSet::Combine(x_ist.Get({}), IntervalSet::Precise(UBits(0, 10))),
      engine.GetIntervalSetTree(expr.node()).Get({}));
}

TEST_F(RangeQueryEngineTest, SignExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.SignExtend(x, 40);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(SBits(-500, 20), SBits(700, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Sign extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(SBits(-500, 40), SBits(700, 40))}));
  EXPECT_EQ(engine.KnownLeadingSignBits(expr.node()), 30);
  EXPECT_EQ(engine.KnownLeadingZeros(expr.node()), 0);
  EXPECT_EQ(engine.KnownLeadingOnes(expr.node()), 0);
}

TEST_F(RangeQueryEngineTest, SignExtendPositive) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.SignExtend(x, 40);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(SBits(0, 20), SBits(700, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Sign extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(SBits(0, 40), SBits(700, 40))}));
  EXPECT_EQ(engine.KnownLeadingSignBits(expr.node()), 30);
  EXPECT_EQ(engine.KnownLeadingZeros(expr.node()), 30);
  EXPECT_EQ(engine.KnownLeadingOnes(expr.node()), 0);
}

TEST_F(RangeQueryEngineTest, SignExtendNegative) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.SignExtend(x, 40);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(SBits(-700, 20), SBits(-1, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Sign extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(SBits(-700, 40), SBits(-1, 40))}));
  EXPECT_EQ(engine.KnownLeadingSignBits(expr.node()), 30);
  EXPECT_EQ(engine.KnownLeadingZeros(expr.node()), 0);
  EXPECT_EQ(engine.KnownLeadingOnes(expr.node()), 30);
}

TEST_F(RangeQueryEngineTest, SignExtendNegativeWithZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.SignExtend(x, 40);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(SBits(-700, 20), SBits(0, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Sign extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(SBits(-700, 40), SBits(0, 40))}));
  EXPECT_EQ(engine.KnownLeadingSignBits(expr.node()), 30);
  EXPECT_EQ(engine.KnownLeadingZeros(expr.node()), 0);
  EXPECT_EQ(engine.KnownLeadingOnes(expr.node()), 0);
}

TEST_F(RangeQueryEngineTest, SignExtendFromUnknown) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue expr = fb.SignExtend(x, 40);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  // Sign extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(SBits(-128, 40), SBits(127, 40))}));
  EXPECT_EQ(engine.KnownLeadingSignBits(expr.node()), 33);
  EXPECT_EQ(engine.KnownLeadingZeros(expr.node()), 0);
  EXPECT_EQ(engine.KnownLeadingOnes(expr.node()), 0);
}

TEST_F(RangeQueryEngineTest, UnknownLeading) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue expr = fb.Param("x", p->GetBitsType(8));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  // Sign extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(SBits(-128, 8), SBits(127, 8))}));
  EXPECT_EQ(engine.KnownLeadingSignBits(expr.node()), 1);
  EXPECT_EQ(engine.KnownLeadingZeros(expr.node()), 0);
  EXPECT_EQ(engine.KnownLeadingOnes(expr.node()), 0);
}

TEST_F(RangeQueryEngineTest, Sub) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.Subtract(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(500, 20), UBits(1200, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(200, 20), UBits(400, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Subtraction is monotone-antitone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(UBits(100, 20), UBits(1000, 20))}));
}

TEST_F(RangeQueryEngineTest, Tuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.Tuple({x, y, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(20000, 20), UBits(25000, 20))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(x_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({0}));
  EXPECT_EQ(y_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({1}));
  EXPECT_EQ(y_ist.Get({}), engine.GetIntervalSetTree(expr.node()).Get({2}));

  EXPECT_EQ(IntervalSetTreeToString(engine.GetIntervalSetTree(expr.node())),
            R"((
  [[100, 150]]
  [[20000, 25000]]
  [[20000, 25000]]
)
)");
}

TEST_F(RangeQueryEngineTest, TupleIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue tuple = fb.Tuple({x, y, y});
  BValue index0 = fb.TupleIndex(tuple, 0);
  BValue index1 = fb.TupleIndex(tuple, 1);
  BValue index2 = fb.TupleIndex(tuple, 2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(150, 10))});
  IntervalSetTree y_ist =
      BitsLTT(y.node(), {Interval(UBits(20000, 20), UBits(25000, 20))});

  engine.SetIntervalSetTree(x.node(), x_ist);
  engine.SetIntervalSetTree(y.node(), y_ist);
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(x_ist, engine.GetIntervalSetTree(index0.node()));
  EXPECT_EQ(y_ist, engine.GetIntervalSetTree(index1.node()));
  EXPECT_EQ(y_ist, engine.GetIntervalSetTree(index2.node()));
}

TEST_F(RangeQueryEngineTest, UDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.UDiv(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(16384, 20), UBits(32768, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(4, 20), UBits(16, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Unsigned division is monotone-antitone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(UBits(1024, 20), UBits(8192, 20))}));
}

TEST_F(RangeQueryEngineTest, SDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.SDiv(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(16384, 20), UBits(32768, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(4, 20), UBits(16, 20)),
                                   Interval(SBits(-16, 20), SBits(-4, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(
      engine.GetIntervalSetTree(expr.node()),
      BitsLTT(expr.node(), {
                               Interval(UBits(1024, 20), UBits(8192, 20)),
                               Interval(SBits(-8192, 20), SBits(-1024, 20)),
                           }));
}

TEST_F(RangeQueryEngineTest, UGe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.UGe(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are disjoint and greater than, returns true.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the interval sets are precise and equal, returns true.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the interval sets are disjoint and less than, returns false.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the convex hulls overlap, we don't know anything.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(100, 20), UBits(200, 20)),
                                      Interval(UBits(550, 20), UBits(600, 20)),
                                      Interval(UBits(850, 20), UBits(900, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(400, 20), UBits(500, 20)),
                                   Interval(UBits(700, 20), UBits(800, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0bX", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, UGt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.UGt(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are disjoint and greater than, returns true.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the interval sets are precise and equal, returns false.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the interval sets are disjoint and less than, returns false.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the convex hulls overlap, we don't know anything.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(100, 20), UBits(200, 20)),
                                      Interval(UBits(550, 20), UBits(600, 20)),
                                      Interval(UBits(850, 20), UBits(900, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(400, 20), UBits(500, 20)),
                                   Interval(UBits(700, 20), UBits(800, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0bX", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, ULe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.ULe(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are disjoint and greater than, returns false.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the interval sets are precise and equal, returns true.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the interval sets are disjoint and less than, returns true.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the convex hulls overlap, we don't know anything.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(100, 20), UBits(200, 20)),
                                      Interval(UBits(550, 20), UBits(600, 20)),
                                      Interval(UBits(850, 20), UBits(900, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(400, 20), UBits(500, 20)),
                                   Interval(UBits(700, 20), UBits(800, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0bX", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, ULt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue y = fb.Param("y", p->GetBitsType(20));
  BValue expr = fb.ULt(x, y);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  // When the interval sets are disjoint and greater than, returns false.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the interval sets are precise and equal, returns false.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {
                                      Interval(UBits(200, 20), UBits(200, 20)),
                                  }));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b0", engine.ToString(expr.node()));

  // When the interval sets are disjoint and less than, returns true.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(50, 20), UBits(100, 20)),
                                   Interval(UBits(120, 20), UBits(180, 20))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(200, 20), UBits(300, 20)),
                                   Interval(UBits(500, 20), UBits(600, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  // When the convex hulls overlap, we don't know anything.
  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {
                                      Interval(UBits(100, 20), UBits(200, 20)),
                                      Interval(UBits(550, 20), UBits(600, 20)),
                                      Interval(UBits(850, 20), UBits(900, 20)),
                                  }));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(400, 20), UBits(500, 20)),
                                   Interval(UBits(700, 20), UBits(800, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ("0bX", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, SMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue expr = fb.SMul(x, y, 8);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(SBits(-2, 8), SBits(-1, 8)),
                                   Interval(UBits(0, 8), UBits(2, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(10, 8), UBits(20, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Unsigned multiplication is monotone-monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {
                                     Interval(SBits(-40, 8), SBits(-10, 8)),
                                     Interval(UBits(0, 8), UBits(0, 8)),
                                     Interval(UBits(10, 8), UBits(40, 8)),
                                 }));
}

TEST_F(RangeQueryEngineTest, UMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(7));
  BValue y = fb.Param("y", p->GetBitsType(7));
  BValue expr = fb.UMul(x, y, 14);
  BValue overflow = fb.UMul(x, y, 12);
  BValue overflow2 = fb.UMul(x, y, 8);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(50, 7), UBits(100, 7))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(10, 7), UBits(20, 7))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Unsigned multiplication is monotone-monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(UBits(500, 14), UBits(2000, 14))}));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(62, 7), UBits(67, 7))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(61, 7), UBits(70, 7))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // If the multiplication can overflow without covering the whole range.
  // 62 * 61 == 3782, 67 * 70 == 4690, 1 << 12 == 4096
  // Overflows top once but not bottom so range can be split
  EXPECT_EQ(engine.GetIntervalSetTree(overflow.node()),
            BitsLTT(overflow.node(),
                    {Interval(UBits(0, 12), UBits((67 * 70) % (1 << 12), 12)),
                     Interval(UBits(3782, 12), UBits(4095, 12))}));
  // If the multiplication can overflow on both the low and the high side we
  // currently don't try to determine the range and fallback to maximal.
  EXPECT_EQ(engine.GetIntervalSetTree(overflow2.node()),
            BitsLTT(overflow2.node(), {Interval::Maximal(8)}));
}

TEST_F(RangeQueryEngineTest, UMulOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue expr = fb.UMul(x, y, 8);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 8), UBits(4, 8))}));
  engine.SetIntervalSetTree(y.node(),
                            BitsLTT(y.node(), {Interval::Maximal(8)}));

  XLS_ASSERT_OK(engine.Populate(f));

  // Overflow so we have maximal range
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval::Maximal(8)}));
}

TEST_F(RangeQueryEngineTest, UMulNoOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue expr = fb.UMul(x, y, 8);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 8), UBits(4, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(0, 8), UBits(4, 8))}));

  XLS_ASSERT_OK(engine.Populate(f));

  // None of the results can overflow so we have a real range.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(UBits(0, 8), UBits(16, 8))}));
}

TEST_F(RangeQueryEngineTest, XorReduce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.XorReduce(x);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;

  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1, 20), UBits(0b1, 20)),
                         Interval(UBits(0b1110, 20), UBits(0b1110, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval set covers only numbers with an odd number of 1s, so result
  // is 1.
  EXPECT_EQ("0b1", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(0, 20), UBits(48, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval is not precise, so result is unknown.
  EXPECT_EQ("0bX", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b1110, 20), UBits(0b1110, 20)),
                         Interval(UBits(0b1001, 20), UBits(0b1001, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Intervals are precise, but don't match parity of 1s, so result is
  // unknown.
  EXPECT_EQ("0bX", engine.ToString(expr.node()));

  engine = RangeQueryEngine();
  engine.SetIntervalSetTree(
      x.node(),
      BitsLTT(x.node(), {Interval(UBits(0b11, 20), UBits(0b11, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Interval only covers numbers with an even number of 1s, so result is 0.
  EXPECT_EQ("0b0", engine.ToString(expr.node()));
}

TEST_F(RangeQueryEngineTest, ZeroExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue x = fb.Param("x", p->GetBitsType(20));
  BValue expr = fb.ZeroExtend(x, 40);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(500, 20), UBits(700, 20))}));
  XLS_ASSERT_OK(engine.Populate(f));

  // Zero extension is monotone.
  EXPECT_EQ(engine.GetIntervalSetTree(expr.node()),
            BitsLTT(expr.node(), {Interval(UBits(500, 40), UBits(700, 40))}));
}

class IntervalRangeGivens : public RangeDataProvider {
 public:
  explicit IntervalRangeGivens(absl::Span<Node* const> topo_sort)
      : topo_sort_(topo_sort) {}
  std::optional<RangeData> GetKnownIntervals(Node* node) override {
    return std::nullopt;
  }

  absl::Status IterateFunction(DfsVisitor* visitor) override {
    for (Node* n : topo_sort_) {
      XLS_RETURN_IF_ERROR(n->VisitSingleNode(visitor));
    }
    return absl::OkStatus();
  }

 private:
  absl::Span<Node* const> topo_sort_;
};

// Make sure we can bail out of a range analysis if we have enough data.
TEST_F(RangeQueryEngineTest, EarlyBailout) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(10));
  BValue z = fb.Param("z", p->GetBitsType(10));
  // pretend we only care about this value for some reason and are ok with not
  // tracking data after it.
  BValue xy = fb.Add(x, y);
  BValue xyz = fb.Add(xy, z);
  // Always true (200 + 20 + 5) < 250
  BValue ltxyz = fb.ULt(xyz, fb.Literal(UBits(250, 10)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  // Give inputs ranges.
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(100, 10), UBits(200, 10))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(10, 10), UBits(20, 10))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval(UBits(1, 10), UBits(5, 10))}));

  XLS_ASSERT_OK_AND_ASSIGN(std::vector<Node*> sort, TopoSort(f));
  // Get the topological sort list up to and including xy
  IntervalRangeGivens test_givens(
      absl::MakeSpan(&*sort.begin(), &*(absl::c_find(sort, xy.node()) + 1)));
  XLS_ASSERT_OK(engine.PopulateWithGivens(test_givens));

  // We should stop after calculating xy so xyz should not have any info
  // beyond type based.
  EXPECT_EQ(engine.GetIntervalSetTree(xyz.node()),
            BitsLTT(xyz.node(), {Interval::Maximal(10)}));
  EXPECT_EQ(engine.GetIntervalSetTree(ltxyz.node()),
            BitsLTT(ltxyz.node(), {Interval::Maximal(1)}));

  // XY should have correct information though.
  EXPECT_EQ(engine.GetIntervalSetTree(xy.node()),
            BitsLTT(xy.node(), {Interval(UBits(110, 10), UBits(220, 10))}));
}

template <typename FKnown>
class LambdaRangeGivens : public RangeDataProvider {
 public:
  LambdaRangeGivens(FunctionBase* func, FKnown known)
      : func_(func), known_func_(known) {}
  std::optional<RangeData> GetKnownIntervals(Node* node) override {
    return known_func_(node);
  }

  absl::Status IterateFunction(DfsVisitor* visitor) override {
    return func_->Accept(visitor);
  }

 private:
  FunctionBase* func_;
  FKnown known_func_;
};

template <typename F>
LambdaRangeGivens(FunctionBase*, F) -> LambdaRangeGivens<F>;

TEST_F(RangeQueryEngineTest, ExactGivenValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  // NB z is [0,4]
  BValue z = fb.Param("z", p->GetBitsType(2));
  BValue z_extended = fb.ZeroExtend(z, 8);
  // We will have a precise known-value of 12 for this.
  BValue xy = fb.Add(x, y);
  BValue xyz = fb.Add(xy, z_extended);
  // Always true: 12 + [0,3] == [12,15] < 25
  BValue ltxyz = fb.ULt(xyz, fb.Literal(UBits(25, 8)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  // Inputs have Maximal range.
  // Given xy an a-priori exact value.
  auto intervals = [&](Node* n) -> std::optional<RangeData> {
    if (n == xy.node()) {
      return RangeData{
          .ternary = ternary_ops::FromKnownBits(
              /*known_bits=*/UBits(0xff, 8),
              /*known_bits_values=*/UBits(/* decimal 12 */ 0b00001100, 8)),
          .interval_set = BitsLTT(n, {Interval::Precise(UBits(12, 8))})};
    }
    return std::nullopt;
  };
  LambdaRangeGivens test_givens(f, intervals);
  XLS_ASSERT_OK(engine.PopulateWithGivens(test_givens));
  EXPECT_EQ(engine.GetIntervalSetTree(x.node()),
            BitsLTT(x.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(y.node()),
            BitsLTT(y.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(z.node()),
            BitsLTT(z.node(), {Interval::Maximal(2)}));
  EXPECT_EQ(engine.GetIntervalSetTree(z_extended.node()),
            BitsLTT(z_extended.node(), {Interval::Maximal(2).ZeroExtend(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(xy.node()),
            BitsLTT(xy.node(), {Interval::Precise(UBits(12, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(xyz.node()),
            BitsLTT(xyz.node(), {Interval(UBits(12, 8), UBits(15, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(ltxyz.node()),
            BitsLTT(ltxyz.node(), {Interval::Precise(UBits(1, 1))}));
}

TEST_F(RangeQueryEngineTest, RangeGivenValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  // NB z is [0,4]
  BValue z = fb.Param("z", p->GetBitsType(2));
  BValue z_extended = fb.ZeroExtend(z, 8);
  // We will have a known range of [0, 12] for this
  BValue xy = fb.Add(x, y);
  BValue xyz = fb.Add(xy, z_extended);
  // Always true: [0, 12] + [0,3] == [0,15] < 25
  BValue ltxyz = fb.ULt(xyz, fb.Literal(UBits(25, 8)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  // Inputs have Maximal range.
  // Given xy an a-priori range.
  auto intervals = [&](Node* n) -> std::optional<RangeData> {
    if (n == xy.node()) {
      return RangeData{
          .ternary = ternary_ops::FromKnownBits(
              /*known_bits=*/UBits(0xf0, 8),
              /*known_bits_values=*/UBits(0b00000000, 8)),
          .interval_set = BitsLTT(n, {Interval(UBits(0, 8), UBits(12, 8))})};
    }
    return std::nullopt;
  };
  LambdaRangeGivens test_givens(f, intervals);
  XLS_ASSERT_OK(engine.PopulateWithGivens(test_givens));
  EXPECT_EQ(engine.GetIntervalSetTree(x.node()),
            BitsLTT(x.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(y.node()),
            BitsLTT(y.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(z.node()),
            BitsLTT(z.node(), {Interval::Maximal(2)}));
  EXPECT_EQ(engine.GetIntervalSetTree(z_extended.node()),
            BitsLTT(z_extended.node(), {Interval::Maximal(2).ZeroExtend(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(xy.node()),
            BitsLTT(xy.node(), {Interval(UBits(0, 8), UBits(12, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(xyz.node()),
            BitsLTT(xyz.node(), {Interval(UBits(0, 8), UBits(15, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(ltxyz.node()),
            BitsLTT(ltxyz.node(), {Interval::Precise(UBits(1, 1))}));
}

TEST_F(RangeQueryEngineTest, KnownGateValueZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("x", p->GetBitsType(1));
  BValue gate = fb.Gate(param, fb.Literal(UBits(0, 8)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ(engine.GetIntervalSetTree(gate.node()),
            BitsLTT(gate.node(), {Interval::Precise(UBits(0, 8))}));
}

TEST_F(RangeQueryEngineTest, KnownGateValueConditionOne) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("x", p->GetBitsType(8));
  BValue gate = fb.Gate(fb.Literal(UBits(1, 1)), param);

  auto intervals = [&](Node* n) -> std::optional<RangeData> {
    if (n == param.node()) {
      return RangeData{
          .ternary = ternary_ops::FromKnownBits(
              /*known_bits=*/UBits(0xff, 8),
              /*known_bits_values=*/UBits(/* decimal 12 */ 0b00001100, 8)),
          .interval_set = BitsLTT(n, {Interval::Precise(UBits(12, 8))})};
    }
    return std::nullopt;
  };
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  LambdaRangeGivens test_givens(f, intervals);
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.PopulateWithGivens(test_givens));
  EXPECT_EQ(engine.GetIntervalSetTree(gate.node()),
            BitsLTT(gate.node(), {Interval::Precise(UBits(12, 8))}));
}

TEST_F(RangeQueryEngineTest, KnownGateValueConditionZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("x", p->GetBitsType(8));
  BValue gate = fb.Gate(fb.Literal(UBits(0, 1)), param);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ(engine.GetIntervalSetTree(gate.node()),
            BitsLTT(gate.node(), {Interval::Precise(UBits(0, 8))}));
}

TEST_F(RangeQueryEngineTest, TupleRangeGivenValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // let x = ...
  // let y = ...
  // let xy = (x, y) -- given ranges [[0,12], [0,3]]
  // let (x2, y2) = xy
  // x2 + y2 -- range [0,15]
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue xy = fb.Tuple({x, y});
  BValue x2 = fb.TupleIndex(xy, 0);
  BValue y2 = fb.TupleIndex(xy, 1);
  BValue ret = fb.Add(x2, y2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  // Inputs have Maximal range.
  // Given xy an a-priori range.

  IntervalSetTree xy_tree(fb.GetType(xy));
  IntervalSet x_interval =
      IntervalSet::Of({Interval(UBits(0, 8), UBits(12, 8))});
  IntervalSet y_interval = IntervalSet::Of({
      Interval(UBits(0, 8), UBits(3, 8)),
  });
  y_interval.Normalize();
  xy_tree.Set({0}, x_interval);
  xy_tree.Set({1}, y_interval);
  auto intervals = [&](Node* n) -> std::optional<RangeData> {
    if (n == xy.node()) {
      return RangeData{
          .ternary = std::nullopt,
          .interval_set = xy_tree,
      };
    }
    return std::nullopt;
  };
  LambdaRangeGivens test_givens(f, intervals);
  XLS_ASSERT_OK(engine.PopulateWithGivens(test_givens));

  EXPECT_EQ(engine.GetIntervalSetTree(x.node()),
            BitsLTT(x.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(y.node()),
            BitsLTT(y.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(xy.node()), xy_tree);
  EXPECT_EQ(engine.GetIntervalSetTree(x2.node()),
            BitsLTT(x2.node(), {Interval(UBits(0, 8), UBits(12, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(y2.node()),
            BitsLTT(y2.node(), {Interval(UBits(0, 8), UBits(3, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(ret.node()),
            BitsLTT(ret.node(), {Interval(UBits(0, 8), UBits(15, 8))}));
}

TEST_F(RangeQueryEngineTest, MultipleRangeGivenValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  // We will have a known range of [0,3] for this.
  BValue z = fb.Param("z", p->GetBitsType(8));
  // We will have a known range of [0, 12] for this
  BValue xy = fb.Add(x, y);
  BValue xyz = fb.Add(xy, z);
  // Always true: [0, 12] + [0,3] == [0,15] < 25
  BValue ltxyz = fb.ULt(xyz, fb.Literal(UBits(25, 8)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  // Inputs have Maximal range.
  // Give xy and z an a-priori range
  auto intervals = [&](Node* n) -> std::optional<RangeData> {
    if (n == xy.node()) {
      return RangeData{
          .ternary = ternary_ops::FromKnownBits(
              /*known_bits=*/UBits(0xf0, 8),
              /*known_bits_values=*/UBits(0b00000000, 8)),
          .interval_set = BitsLTT(n, {Interval(UBits(0, 8), UBits(12, 8))})};
    }
    if (n == z.node()) {
      return RangeData{
          .ternary = ternary_ops::FromKnownBits(
              /*known_bits=*/UBits(0xfb, 8),
              /*known_bits_values=*/UBits(0b00000000, 8)),
          .interval_set =
              BitsLTT(z.node(), {Interval::Maximal(2).ZeroExtend(8)}),
      };
    }
    return std::nullopt;
  };
  LambdaRangeGivens test_givens(f, intervals);
  XLS_ASSERT_OK(engine.PopulateWithGivens(test_givens));
  EXPECT_EQ(engine.GetIntervalSetTree(x.node()),
            BitsLTT(x.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(y.node()),
            BitsLTT(y.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(z.node()),
            BitsLTT(z.node(), {Interval::Maximal(2).ZeroExtend(8)}));
  EXPECT_EQ(engine.GetIntervalSetTree(xy.node()),
            BitsLTT(xy.node(), {Interval(UBits(0, 8), UBits(12, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(xyz.node()),
            BitsLTT(xyz.node(), {Interval(UBits(0, 8), UBits(15, 8))}));
  EXPECT_EQ(engine.GetIntervalSetTree(ltxyz.node()),
            BitsLTT(ltxyz.node(), {Interval::Precise(UBits(1, 1))}));
}

TEST_F(RangeQueryEngineTest, SmallNegativeSelectChain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue inp = fb.Param("inp", u1);
  // exp is [[-1], [0]]
  BValue exp = fb.SignExtend(inp, 32);
  BValue s1 = fb.Select(fb.Param("a", u1), exp, fb.Literal(UBits(0, 32)));
  BValue s2 = fb.Select(fb.Param("b", u1), s1, fb.Literal(UBits(1, 32)));
  BValue s3 = fb.Select(fb.Param("c", u1), s2, fb.Literal(UBits(2, 32)));
  BValue s4 = fb.Select(fb.Param("d", u1), s3, fb.Literal(UBits(3, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f).status());

  EXPECT_EQ(engine.GetIntervalSetTree(exp.node()),
            BitsLTT(exp.node(), {Interval::Precise(SBits(-1, 32)),
                                 Interval::Precise(UBits(0, 32))}));
  EXPECT_EQ(engine.GetIntervalSetTree(s4.node()),
            BitsLTT(s4.node(), {Interval::Precise(SBits(-1, 32)),
                                Interval(UBits(0, 32), UBits(3, 32))}));
  EXPECT_EQ(interval_ops::MinimumSignedBitCount(
                engine.GetIntervalSetTree(s4.node()).Get({})),
            3);
}

TEST_F(RangeQueryEngineTest, MaxMinUnsignedValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // We will have a known range of [3, 12] for this
  BValue x = fb.Param("x", p->GetBitsType(8));
  // We will have a known range of [0, 3] for this
  BValue y = fb.Param("y", p->GetBitsType(8));
  // We will have a known range of [1, 4] for this.
  BValue z = fb.Param("z", p->GetBitsType(8));

  // [3, 12] + [0, 3] == [3, 15]
  BValue xy = fb.Add(x, y);
  // [3, 15] + [1,4] == [4,19]
  BValue xyz = fb.Add(xy, z);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(3, 8), UBits(12, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(0, 8), UBits(3, 8))}));
  engine.SetIntervalSetTree(
      z.node(), BitsLTT(z.node(), {Interval(UBits(1, 8), UBits(4, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(engine.MaxUnsignedValue(xyz.node()), UBits(19, 8));
  EXPECT_EQ(engine.MaxUnsignedValue(xy.node()), UBits(15, 8));
  EXPECT_EQ(engine.MinUnsignedValue(xyz.node()), UBits(4, 8));
  EXPECT_EQ(engine.MinUnsignedValue(xy.node()), UBits(3, 8));
}

// Returns `RangeData` for a node known to be exactly `value`.
RangeData PreciseRangeData(Node* n, const Bits& value) {
  return RangeData{
      .ternary = ternary_ops::BitsToTernary(value),
      .interval_set = BitsLTT(n, {Interval::Precise(value)}),
  };
}

TEST_F(RangeQueryEngineTest, AddOfUMulpUsesMulOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue umulp = fb.UMulp(x, y, /*width=*/8);
  BValue sum = fb.Add(fb.TupleIndex(umulp, 0), fb.TupleIndex(umulp, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Range analysis should use the umulp operands rather than the unconstrained
  // partial products.
  RangeQueryEngine engine;
  engine.SetIntervalSetTree(
      x.node(), BitsLTT(x.node(), {Interval(UBits(3, 8), UBits(5, 8))}));
  engine.SetIntervalSetTree(
      y.node(), BitsLTT(y.node(), {Interval(UBits(2, 8), UBits(4, 8))}));
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ(engine.GetIntervalSetTree(sum.node()),
            BitsLTT(sum.node(), {Interval::Precise(UBits(6, 8)),
                                 Interval(UBits(8, 8), UBits(10, 8)),
                                 Interval::Precise(UBits(12, 8)),
                                 Interval(UBits(15, 8), UBits(16, 8)),
                                 Interval::Precise(UBits(20, 8))}));
}

TEST_F(RangeQueryEngineTest, AddOfUMulpWithKnownPartialProductIsSound) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue umulp = fb.UMulp(x, y, /*width=*/8);
  BValue p1 = fb.TupleIndex(umulp, 1);
  BValue sum = fb.Add(fb.TupleIndex(umulp, 0), p1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Constraining a partial product (e.g., p1 == 0) must not collapse p0 + p1 to
  // 0 by multiplying the partial products together.
  RangeQueryEngine engine;
  LambdaRangeGivens givens(f, [&](const Node* n) -> std::optional<RangeData> {
    if (n == x.node()) {
      return PreciseRangeData(x.node(), UBits(13, 8));
    }
    if (n == y.node()) {
      return PreciseRangeData(y.node(), UBits(6, 8));
    }
    if (n == p1.node()) {
      return PreciseRangeData(p1.node(), UBits(0, 8));
    }
    return std::nullopt;
  });
  XLS_ASSERT_OK(engine.PopulateWithGivens(givens));
  EXPECT_EQ(engine.GetIntervalSetTree(sum.node()),
            BitsLTT(sum.node(), {Interval::Precise(UBits(78, 8))}));
}

TEST_F(RangeQueryEngineTest, AddOfUMulpWithConflictingGivensDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue umulp = fb.UMulp(x, y, /*width=*/8);
  BValue p0 = fb.TupleIndex(umulp, 0);
  BValue p1 = fb.TupleIndex(umulp, 1);
  BValue sum = fb.Add(p0, p1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Conflicting givens (e.g., an unreachable branch where p0 + p1 != x * y)
  // must not crash with an empty IntervalSet.
  RangeQueryEngine engine;
  LambdaRangeGivens givens(f, [&](const Node* n) -> std::optional<RangeData> {
    if (n == x.node()) {
      return PreciseRangeData(x.node(), UBits(13, 8));
    }
    if (n == y.node()) {
      return PreciseRangeData(y.node(), UBits(6, 8));
    }
    if (n == p0.node()) {
      return PreciseRangeData(p0.node(), UBits(1, 8));
    }
    if (n == p1.node()) {
      return PreciseRangeData(p1.node(), UBits(2, 8));
    }
    return std::nullopt;
  });
  XLS_ASSERT_OK(engine.PopulateWithGivens(givens));
  EXPECT_EQ(engine.GetIntervalSetTree(sum.node()),
            BitsLTT(sum.node(), {Interval::Precise(UBits(3, 8))}));
}

TEST_F(RangeQueryEngineTest, TupleEqAndNeCombineWithAndOr) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue t1 = fb.Tuple({fb.Literal(UBits(1, 8)), fb.Literal(UBits(1, 8))});
  BValue t2 = fb.Tuple({fb.Literal(UBits(1, 8)), fb.Literal(UBits(2, 8))});
  BValue eq_node = fb.Eq(t1, t2);
  BValue ne_node = fb.Ne(t1, t2);
  BValue empty_a = fb.Tuple({});
  BValue empty_b = fb.Tuple({});
  BValue empty_eq = fb.Eq(empty_a, empty_b);
  BValue empty_ne = fb.Ne(empty_a, empty_b);
  fb.Tuple({eq_node, ne_node, empty_eq, empty_ne});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ(engine.KnownValue(eq_node.node()), Value(UBits(0, 1)));
  EXPECT_EQ(engine.KnownValue(ne_node.node()), Value(UBits(1, 1)));
  EXPECT_EQ(engine.KnownValue(empty_eq.node()), Value(UBits(1, 1)));
  EXPECT_EQ(engine.KnownValue(empty_ne.node()), Value(UBits(0, 1)));
}

TEST_F(RangeQueryEngineTest, TupleEqEqualAndUnknownElements) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue t1 = fb.Tuple({x, fb.Literal(UBits(1, 8))});
  BValue t2 = fb.Tuple({x, fb.Literal(UBits(2, 8))});
  BValue eq_node = fb.Eq(t1, t2);
  BValue ne_node = fb.Ne(t1, t2);
  BValue t3 = fb.Tuple({x, fb.Literal(UBits(1, 8))});
  BValue t4 = fb.Tuple({fb.Literal(UBits(5, 8)), fb.Literal(UBits(1, 8))});
  BValue maybe_eq = fb.Eq(t3, t4);
  BValue maybe_ne = fb.Ne(t3, t4);
  fb.Tuple({eq_node, ne_node, maybe_eq, maybe_ne});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));
  EXPECT_EQ(engine.KnownValue(eq_node.node()), Value(UBits(0, 1)));
  EXPECT_EQ(engine.KnownValue(ne_node.node()), Value(UBits(1, 1)));
  EXPECT_EQ(engine.KnownValue(maybe_eq.node()), std::nullopt);
  EXPECT_EQ(engine.KnownValue(maybe_ne.node()), std::nullopt);
}

TEST_F(RangeQueryEngineTest, TupleEqAndNeWithEmptyLeafReturnsInternalError) {
  for (bool is_eq : {true, false}) {
    auto p = CreatePackage();
    FunctionBuilder fb(is_eq ? "eq_fn" : "ne_fn", p.get());
    BValue t1 =
        fb.Param("t1", p->GetTupleType({p->GetBitsType(8), p->GetBitsType(8)}));
    BValue t2 = fb.Tuple({fb.Literal(UBits(1, 8)), fb.Literal(UBits(2, 8))});
    if (is_eq) {
      fb.Eq(t1, t2);
    } else {
      fb.Ne(t1, t2);
    }
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

    // Give `t1` an invalid empty first leaf.
    auto intervals = [&](Node* n) -> std::optional<RangeData> {
      if (n == t1.node()) {
        return RangeData{
            .ternary = std::nullopt,
            .interval_set = IntervalSetTree(
                n->GetType(), {IntervalSet(/*bit_count=*/8),
                               IntervalSet::Precise(UBits(1, 8))})};
      }
      return std::nullopt;
    };
    RangeQueryEngine engine;
    LambdaRangeGivens test_givens(f, intervals);
    absl::StatusOr<ReachedFixpoint> status =
        engine.PopulateWithGivens(test_givens);
    EXPECT_EQ(status.status().code(), absl::StatusCode::kInternal)
        << status.status();
  }
}

}  // namespace
}  // namespace xls
