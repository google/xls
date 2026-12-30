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

#include <cstdint>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;

class ComparisonSimplificationPassTest : public IrTestBase {
 protected:
  ComparisonSimplificationPassTest() = default;

  absl::StatusOr<bool> Run(Package* p, int64_t opt_level = kMaxOptLevel) {
    PassResults results;
    OptimizationContext context;
    return ComparisonSimplificationPass().Run(
        p, OptimizationPassOptions().WithOptLevel(opt_level), &results,
        context);
  }
};

TEST_F(ComparisonSimplificationPassTest, UnsignedIncrementWithMultipleUses) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.ZeroExtend(fb.Param("a", p->GetBitsType(3)), 4);
  BValue b = fb.ZeroExtend(fb.Param("b", p->GetBitsType(3)), 4);
  BValue incremented = fb.Add(b, fb.Literal(UBits(1, 4)));
  fb.Tuple({fb.ULt(a, incremented), incremented});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::ULe(a.node(), b.node()), incremented.node()));
}

TEST_F(ComparisonSimplificationPassTest, SignedIncrement) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.SignExtend(fb.Param("b", p->GetBitsType(3)), 4);
  fb.SGe(a, fb.Add(b, fb.Literal(UBits(1, 4))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::SGt(a.node(), b.node()));
}

TEST_F(ComparisonSimplificationPassTest, UnsignedDecrement) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b =
      fb.Concat({fb.Literal(UBits(1, 1)), fb.Param("b", p->GetBitsType(3))});
  fb.ULe(a, fb.Subtract(b, fb.Literal(UBits(1, 4))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ULt(a.node(), b.node()));
}

TEST_F(ComparisonSimplificationPassTest, SignedDecrementOnLhs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.SignExtend(fb.Param("b", p->GetBitsType(3)), 4);
  fb.SLt(fb.Subtract(b, fb.Literal(UBits(1, 4))), a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::SLe(b.node(), a.node()));
}

TEST_F(ComparisonSimplificationPassTest, UnsignedIncrementMayWrap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue incremented = fb.Add(b, fb.Literal(UBits(1, 4)));
  fb.ULt(a, incremented);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::ULt(a.node(), incremented.node()));
}

TEST_F(ComparisonSimplificationPassTest, UnsignedDecrementMayWrap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue decremented = fb.Subtract(b, fb.Literal(UBits(1, 4)));
  fb.ULe(a, decremented);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::ULe(a.node(), decremented.node()));
}

TEST_F(ComparisonSimplificationPassTest, SignedIncrementMayWrap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue incremented = fb.Add(b, fb.Literal(UBits(1, 4)));
  fb.SLt(a, incremented);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::SLt(a.node(), incremented.node()));
}

TEST_F(ComparisonSimplificationPassTest, SignedDecrementMayWrap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue decremented = fb.Subtract(b, fb.Literal(UBits(1, 4)));
  fb.SLe(a, decremented);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::SLe(a.node(), decremented.node()));
}

TEST_F(ComparisonSimplificationPassTest, UnitOffsetUsesPropagatedRange) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue base = fb.UMod(b, fb.Literal(UBits(3, 4)));
  fb.ULt(a, fb.Add(base, fb.Literal(UBits(1, 4))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ULe(a.node(), base.node()));
}

TEST_F(ComparisonSimplificationPassTest, OrOfEqAndNe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue x_ne_42 = fb.Ne(x, fb.Literal(UBits(42, 32)));
  BValue x_eq_37 = fb.Eq(x, fb.Literal(UBits(37, 32)));
  fb.And(x_ne_42, x_eq_37);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Eq(x.node(), m::Literal(37)));
}

TEST_F(ComparisonSimplificationPassTest, EqWithNonliterals) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue x_ne_42 = fb.Ne(x, fb.Literal(UBits(42, 32)));
  BValue x_eq_y = fb.Eq(x, y);
  fb.And(x_ne_42, x_eq_y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));

  EXPECT_THAT(f->return_value(), m::And(m::Ne(), m::Eq()));
}

TEST_F(ComparisonSimplificationPassTest, ComparisonsWithDifferentVariables) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue x_ne_42 = fb.Ne(fb.Literal(UBits(42, 32)), x);
  BValue y_eq_37 = fb.Eq(y, fb.Literal(UBits(37, 32)));
  fb.And(x_ne_42, y_eq_37);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  // The comparisons are between different variables `x` and `y` so should not
  // be transformed.
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));

  EXPECT_THAT(f->return_value(), m::And());
}

TEST_F(ComparisonSimplificationPassTest, EmptyRange) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue x_eq_42 = fb.Eq(x, fb.Literal(UBits(42, 32)));
  BValue x_eq_37 = fb.Eq(fb.Literal(UBits(37, 32)), x);
  fb.And(x_eq_42, x_eq_37);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ComparisonSimplificationPassTest, MaximalRange) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue x_ne_42 = fb.Ne(x, fb.Literal(UBits(42, 32)));
  BValue x_ne_37 = fb.Ne(fb.Literal(UBits(37, 32)), x);
  fb.Or(x_ne_42, x_ne_37);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(1));
}

TEST_F(ComparisonSimplificationPassTest, NotNeLiteral) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Not(fb.Ne(x, fb.Literal(UBits(42, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Eq(x.node(), m::Literal(42)));
}

TEST_F(ComparisonSimplificationPassTest, EqsWithPreciseGap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue x_eq_0 = fb.Eq(x, fb.Literal(UBits(0, 2)));
  BValue x_eq_1 = fb.Eq(x, fb.Literal(UBits(1, 2)));
  BValue x_eq_3 = fb.Eq(x, fb.Literal(UBits(3, 2)));
  fb.Not(fb.Or({x_eq_0, x_eq_1, x_eq_3}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Eq(x.node(), m::Literal(2)));
}

TEST_F(ComparisonSimplificationPassTest, NotAndOfNeqsPrecise) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue x_ne_0 = fb.Ne(x, fb.Literal(UBits(0, 2)));
  BValue x_ne_1 = fb.Ne(x, fb.Literal(UBits(1, 2)));
  BValue x_ne_3 = fb.Ne(x, fb.Literal(UBits(3, 2)));
  fb.Not(fb.And({x_ne_0, x_ne_1, x_ne_3}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Ne(x.node(), m::Literal(2)));
}

TEST_F(ComparisonSimplificationPassTest, NotAndOfNeqsButNot) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue x_ne_0 = fb.Ne(x, fb.Literal(UBits(0, 3)));
  BValue x_ne_1 = fb.Ne(x, fb.Literal(UBits(1, 3)));
  BValue x_ne_3 = fb.Ne(x, fb.Literal(UBits(3, 3)));
  fb.Not(fb.And({x_ne_0, x_ne_1, x_ne_3}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));

  EXPECT_THAT(f->return_value(), m::Not(m::And()));
}

TEST_F(ComparisonSimplificationPassTest, RedundantULt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue x_lt_42 = fb.ULt(x, fb.Literal(UBits(42, 8)));
  BValue x_lt_123 = fb.ULt(x, fb.Literal(UBits(123, 8)));
  fb.And({x_lt_42, x_lt_123});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::ULt(x.node(), m::Literal(42)));
}

TEST_F(ComparisonSimplificationPassTest, UltOrEq) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue x_lt_42 = fb.ULt(x, fb.Literal(UBits(42, 8)));
  BValue x_eq_42 = fb.Eq(x, fb.Literal(UBits(42, 8)));
  fb.Or({x_lt_42, x_eq_42});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::ULt(x.node(), m::Literal(43)));
}

TEST_F(ComparisonSimplificationPassTest, UltAndUgt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue x_lt_42 = fb.ULt(x, fb.Literal(UBits(42, 8)));
  BValue x_gt_12 = fb.UGt(x, fb.Literal(UBits(12, 8)));
  fb.And({x_lt_42, x_gt_12});
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ComparisonSimplificationPassTest, RedundantUGt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue x_gt_42 = fb.UGt(x, fb.Literal(UBits(42, 8)));
  BValue x_gt_123 = fb.UGt(x, fb.Literal(UBits(123, 8)));
  fb.And({x_gt_42, x_gt_123});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::UGt(x.node(), m::Literal(123)));
}

TEST_F(ComparisonSimplificationPassTest, ULtZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.ULt(x, fb.Literal(UBits(0, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ComparisonSimplificationPassTest, ULtMax) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.ULt(x, fb.Literal(UBits(255, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Ne(m::Param("x"), m::Literal(255)));
}

TEST_F(ComparisonSimplificationPassTest, UGtZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.UGt(x, fb.Literal(UBits(0, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Ne(m::Param("x"), m::Literal(0)));
}

TEST_F(ComparisonSimplificationPassTest, UGtMax) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.UGt(x, fb.Literal(UBits(255, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ComparisonSimplificationPassTest, EqAndNe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  fb.Tuple({fb.Eq(x, y), fb.Ne(x, y)});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Eq(m::Param("x"), m::Param("y")),
                       m::Not(m::Eq(m::Param("x"), m::Param("y")))));
}

TEST_F(ComparisonSimplificationPassTest, LtAndCommutedGe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  fb.Tuple({fb.ULt(x, y), fb.UGt(y, x)});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Tuple(m::ULt(m::Param("x"), m::Param("y")),
                       m::ULt(m::Param("x"), m::Param("y"))));
}

TEST_F(ComparisonSimplificationPassTest, SltAndCommutedSgt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  fb.Tuple({fb.SLt(x, y), fb.SGt(y, x)});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Tuple(m::SLt(m::Param("x"), m::Param("y")),
                       m::SLt(m::Param("x"), m::Param("y"))));
}

TEST_F(ComparisonSimplificationPassTest, UltAndCommutedSle) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  fb.Tuple({fb.ULt(x, y), fb.ULe(y, x)});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Tuple(m::ULt(m::Param("x"), m::Param("y")),
                       m::Not(m::ULt(m::Param("x"), m::Param("y")))));
}

TEST_F(ComparisonSimplificationPassTest, DomainFoldsComparisonsToConstants) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x =
      fb.UMod(fb.Param("raw", p->GetBitsType(4)), fb.Literal(UBits(10, 4)));
  fb.Tuple({fb.ULt(x, fb.Literal(UBits(12, 4))),
            fb.UGt(x, fb.Literal(UBits(12, 4)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Tuple(m::Literal(1), m::Literal(0)));
  // Re-running without DCE must skip the now-dead original comparisons.
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ComparisonSimplificationPassTest, DomainReducesComparisonsToEqOrNe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [0, 9]: (x > 8) iff x == 9, and (x < 9) iff x != 9.
  BValue x =
      fb.UMod(fb.Param("raw", p->GetBitsType(4)), fb.Literal(UBits(10, 4)));
  fb.Tuple(
      {fb.UGt(x, fb.Literal(UBits(8, 4))), fb.ULt(x, fb.Literal(UBits(9, 4)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Tuple(m::Eq(x.node(), m::Literal(9)),
                                          m::Ne(x.node(), m::Literal(9))));
}

TEST_F(ComparisonSimplificationPassTest, DomainCollapsesOrOfEqsToULtAndUGt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [5, 10]: (x == 5 || x == 6) iff x < 7, and (x == 9 || x == 10) iff
  // x > 8.
  BValue x = fb.Add(
      fb.UMod(fb.Param("raw", p->GetBitsType(4)), fb.Literal(UBits(6, 4))),
      fb.Literal(UBits(5, 4)));
  BValue low = fb.Or(fb.Eq(x, fb.Literal(UBits(5, 4))),
                     fb.Eq(x, fb.Literal(UBits(6, 4))));
  BValue high = fb.Or(fb.Eq(x, fb.Literal(UBits(9, 4))),
                      fb.Eq(x, fb.Literal(UBits(10, 4))));
  fb.Tuple({low, high});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Tuple(m::ULt(x.node(), m::Literal(7)),
                                          m::UGt(x.node(), m::Literal(8))));
}

TEST_F(ComparisonSimplificationPassTest, NotOfMultiUseULtNotReplacedByUGt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue cmp = fb.ULt(x, fb.Literal(UBits(5, 4)));
  fb.Tuple({cmp, fb.Not(cmp)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Tuple(cmp.node(), m::Not(cmp.node())));
}

TEST_F(ComparisonSimplificationPassTest, DomainPicksPowerOfTwoAcrossGap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [4, 5] U [8, 10] (via select over two bounded ranges).
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue lo = fb.Add(fb.ZeroExtend(fb.Param("a", p->GetBitsType(1)), 4),
                     fb.Literal(UBits(4, 4)));
  BValue hi =
      fb.Add(fb.UMod(fb.Param("b", p->GetBitsType(4)), fb.Literal(UBits(3, 4))),
             fb.Literal(UBits(8, 4)));
  BValue x = fb.Select(sel, {lo, hi});
  // Newly folded comparisons pick 8 (for ULt) and 7 (for UGt) across the [6, 7]
  // gap even when narrowing is disabled.
  BValue is_lo = fb.Or(fb.Eq(x, fb.Literal(UBits(4, 4))),
                       fb.Eq(x, fb.Literal(UBits(5, 4))));
  BValue is_hi = fb.Or({fb.Eq(x, fb.Literal(UBits(8, 4))),
                        fb.Eq(x, fb.Literal(UBits(9, 4))),
                        fb.Eq(x, fb.Literal(UBits(10, 4)))});
  fb.Tuple({is_lo, is_hi});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get(), /*opt_level=*/1), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Tuple(m::ULt(x.node(), m::Literal(8)),
                                          m::UGt(x.node(), m::Literal(7))));
}

TEST_F(ComparisonSimplificationPassTest,
       DomainUpgradesExistingCompareAcrossGapWhenNarrowingEnabled) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [0, 5] U [8, 15].
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue lo =
      fb.UMod(fb.Param("a", p->GetBitsType(4)), fb.Literal(UBits(6, 4)));
  BValue hi = fb.Add(fb.ZeroExtend(fb.Param("b", p->GetBitsType(3)), 4),
                     fb.Literal(UBits(8, 4)));
  BValue x = fb.Select(sel, {lo, hi});
  fb.Tuple(
      {fb.ULt(x, fb.Literal(UBits(6, 4))), fb.UGt(x, fb.Literal(UBits(5, 4)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);

  // Reuse one OptimizationContext across opt_level=1 -> opt_level=2 to verify
  // both the narrowing gate and GetRedundancyGuard.
  PassResults results;
  OptimizationContext context;
  ComparisonSimplificationPass pass;
  ASSERT_THAT(pass.Run(p.get(), OptimizationPassOptions().WithOptLevel(1),
                       &results, context),
              IsOkAndHolds(false));
  ASSERT_THAT(pass.Run(p.get(), OptimizationPassOptions().WithOptLevel(2),
                       &results, context),
              IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Tuple(m::ULt(x.node(), m::Literal(8)),
                                          m::UGt(x.node(), m::Literal(7))));
  EXPECT_THAT(pass.Run(p.get(), OptimizationPassOptions().WithOptLevel(2),
                       &results, context),
              IsOkAndHolds(false));
}

TEST_F(ComparisonSimplificationPassTest,
       DomainUpgradesCompareToPrefixRelativePowerOfTwoAndMaxTrailingBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  // x in [0x50, 0x55] U [0x58, 0x5F]: gap [0x56, 0x58] picks 0x58 / 0x57.
  BValue x_lo =
      fb.Add(fb.UMod(fb.Param("a", p->GetBitsType(8)), fb.Literal(UBits(6, 8))),
             fb.Literal(UBits(0x50, 8)));
  BValue x_hi = fb.Add(fb.ZeroExtend(fb.Param("b", p->GetBitsType(3)), 8),
                       fb.Literal(UBits(0x58, 8)));
  BValue x = fb.Select(sel, {x_lo, x_hi});

  // y in [0, 9] U [13, 15]: no power of two in [10, 13], picks 12 (2 trailing
  // zeros) for ULt and 11 (2 trailing ones) for UGt.
  BValue y_lo =
      fb.UMod(fb.Param("c", p->GetBitsType(4)), fb.Literal(UBits(10, 4)));
  BValue y_hi =
      fb.Add(fb.UMod(fb.Param("d", p->GetBitsType(4)), fb.Literal(UBits(3, 4))),
             fb.Literal(UBits(13, 4)));
  BValue y = fb.Select(sel, {y_lo, y_hi});

  // z in [0, 7] U [12, 15]: lower bound 8 of [8, 12] has more trailing zeros
  // (3) than 12 (2), so picks 8 for ULt and 7 for UGt.
  BValue z_lo = fb.ZeroExtend(fb.Param("e", p->GetBitsType(3)), 4);
  BValue z_hi = fb.Add(fb.ZeroExtend(fb.Param("f", p->GetBitsType(2)), 4),
                       fb.Literal(UBits(12, 4)));
  BValue z = fb.Select(sel, {z_lo, z_hi});

  fb.Tuple({fb.ULt(x, fb.Literal(UBits(0x56, 8))),
            fb.UGt(x, fb.Literal(UBits(0x55, 8))),
            fb.ULt(y, fb.Literal(UBits(10, 4))),
            fb.UGt(y, fb.Literal(UBits(9, 4))),
            fb.ULt(z, fb.Literal(UBits(10, 4))),
            fb.UGt(z, fb.Literal(UBits(9, 4)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Tuple(m::ULt(x.node(), m::Literal(0x58)),
                                          m::UGt(x.node(), m::Literal(0x57)),
                                          m::ULt(y.node(), m::Literal(12)),
                                          m::UGt(y.node(), m::Literal(11)),
                                          m::ULt(z.node(), m::Literal(8)),
                                          m::UGt(z.node(), m::Literal(7))));
}

TEST_F(ComparisonSimplificationPassTest, XorOfEqsCollapsesToULt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(2));
  fb.Xor(fb.Eq(x, fb.Literal(UBits(0, 2))), fb.Eq(x, fb.Literal(UBits(1, 2))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ULt(x.node(), m::Literal(2)));
}

TEST_F(ComparisonSimplificationPassTest,
       CorrelatedXorCarryFoldsToOneWhenRangeStraddlesMsb) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue raw = fb.Param("raw", p->GetBitsType(3));
  // x in [5, 12], straddling 8 (bit 3 unknown on its own).
  BValue x = fb.Add(fb.ZeroExtend(raw, 4), fb.Literal(UBits(5, 4)));
  // Equivalent to (x + 3)[3], which is 1 iff x in [5, 12].
  fb.Xor(fb.BitSlice(x, 3, 1),
         fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(1));
}

TEST_F(ComparisonSimplificationPassTest,
       CorrelatedXorCarryFoldsToZeroOutsideInterval) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue raw = fb.Param("raw", p->GetBitsType(4));
  // x in [0, 4].
  BValue x = fb.UMod(raw, fb.Literal(UBits(5, 4)));
  fb.Xor(fb.BitSlice(x, 3, 1),
         fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ComparisonSimplificationPassTest,
       CorrelatedXorCarryCollapsesToUGtWithoutWraparound) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue raw = fb.Param("raw", p->GetBitsType(4));
  // x in [0, 12], so x + 3 cannot wrap past 16; (x + 3)[3] == (x > 4).
  BValue x = fb.UMod(raw, fb.Literal(UBits(13, 4)));
  fb.Xor(fb.BitSlice(x, 3, 1),
         fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::UGt(x.node(), m::Literal(4)));
}

TEST_F(ComparisonSimplificationPassTest,
       CorrelatedXorCarryCollapsesToULtAboveLowerThreshold) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue raw = fb.Param("raw", p->GetBitsType(4));
  // x in [5, 15], so (x + 3)[3] == (x < 13).
  BValue x =
      fb.Add(fb.UMod(raw, fb.Literal(UBits(11, 4))), fb.Literal(UBits(5, 4)));
  fb.Xor(fb.BitSlice(x, 3, 1),
         fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ULt(x.node(), m::Literal(13)));
}

TEST_F(ComparisonSimplificationPassTest,
       CorrelatedXorCarryUnchangedWhenBothCrossingsPossible) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  fb.Xor(fb.BitSlice(x, 3, 1),
         fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Xor(m::BitSlice(), m::UGt()));
}

TEST_F(ComparisonSimplificationPassTest, MsbBitSliceNotReplacedByComparison) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.Tuple({fb.BitSlice(x, 7, 1), fb.Not(fb.BitSlice(x, 7, 1))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Tuple(m::BitSlice(x.node(), 7, 1),
                                          m::Not(m::BitSlice(x.node(), 7, 1))));
}

TEST_F(ComparisonSimplificationPassTest,
       MsbBitSliceNotReplacedByEqWhenDomainMakesItPrecise) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [0, 128]: bit 7 is 1 iff x == 128, but a wire slice and its negation
  // must not be replaced by full-width eq/ne comparisons.
  BValue x =
      fb.UMod(fb.Param("raw", p->GetBitsType(8)), fb.Literal(UBits(129, 8)));
  fb.Tuple({fb.BitSlice(x, 7, 1), fb.Not(fb.BitSlice(x, 7, 1))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Tuple(m::BitSlice(x.node(), 7, 1),
                                          m::Not(m::BitSlice(x.node(), 7, 1))));
}

TEST_F(ComparisonSimplificationPassTest,
       MsbBitSliceFoldsToConstantWhenKnownInDomain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [0, 127]: bit 7 is always 0.
  BValue x =
      fb.UMod(fb.Param("raw", p->GetBitsType(8)), fb.Literal(UBits(128, 8)));
  fb.BitSlice(x, 7, 1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ComparisonSimplificationPassTest,
       AndOfMsbBitSliceAndLowSliceComparison) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  // x[3] && (x[2:0] > 4) iff x in [13, 15] iff x > 12.
  fb.And(fb.BitSlice(x, 3, 1),
         fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::UGt(x.node(), m::Literal(12)));
}

TEST_F(ComparisonSimplificationPassTest,
       LowSliceLiftedWithKnownMultiBitPrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [0x50, 0x5F]: high nibble is known to be 0x5, so lifting x[3:0] > 5
  // yields x > 0x55 and And(x > 0x52, x[3:0] > 5) simplifies to x > 0x55.
  BValue x = fb.Add(fb.ZeroExtend(fb.Param("raw", p->GetBitsType(4)), 8),
                    fb.Literal(UBits(0x50, 8)));
  fb.And(fb.UGt(x, fb.Literal(UBits(0x52, 8))),
         fb.UGt(fb.BitSlice(x, 0, 4), fb.Literal(UBits(5, 4))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::UGt(x.node(), m::Literal(0x55)));
}

TEST_F(ComparisonSimplificationPassTest,
       LowSliceLiftWithMoreThan16IntervalsRemainsExact) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // x in [0, 63] with high bit known 0; `even_pred` holds on 17 disjoint even
  // values (0, 2, ..., 32), exceeding interval_ops::Concat's 16-segment cap.
  BValue x = fb.ZeroExtend(fb.Param("raw", p->GetBitsType(6)), 7);
  BValue low = fb.BitSlice(x, 0, 6);
  std::vector<BValue> terms;
  for (int i = 0; i <= 32; i += 2) {
    terms.push_back(fb.Eq(low, fb.Literal(UBits(i, 6))));
  }
  BValue even_pred = fb.Or(terms);
  // x == 1 is disjoint from all 17 even intervals, so the conjunction must
  // fold to 0 rather than over-approximating across a gap.
  fb.And(fb.Eq(x, fb.Literal(UBits(1, 7))), even_pred);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

void IrFuzzComparisonSimplification(
    FuzzPackageWithArgs fuzz_package_with_args) {
  ComparisonSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzComparisonSimplification)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
