// Copyright 2024 The XLS Authors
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

#include "xls/passes/back_propagate_range_analysis.h"

#include <cstdint>
#include <string_view>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/op.h"
#include "xls/passes/range_query_engine.h"

namespace m = xls::op_matchers;
namespace xls {
namespace {

using ::testing::ElementsAre;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

class BackPropagateRangeAnalysisTest : public IrTestBase {
 public:
  auto LiteralPair(const Bits& value) {
    return Pair(m::Literal(value), IntervalSet::Precise(value));
  }
};

// Super basic check that we can call this without issues.
TEST_F(BackPropagateRangeAnalysisTest, PropagateNothing) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto arg = fb.Param("arg", p->GetBitsType(4));
  // There is nothing that can be gained from (== 0 (and-reduce X)) since all it
  // means is at least one bit is 0.
  auto target = fb.AndReduce(arg);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, target.node(), UBits(0, 1)));
  EXPECT_THAT(results, ElementsAre(Pair(target.node(),
                                        IntervalSet::Precise(UBits(0, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, SignedLessThanX) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto arg = fb.Param("arg", p->GetBitsType(4));
  auto target = fb.SLt(arg, fb.Literal(UBits(2, 4)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, target.node(), UBits(1, 1)));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(2, 4)),
          Pair(target.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(arg.node(),
               IntervalSet::Of(
                   {Interval::Closed(UBits(0, 4), UBits(1, 4)),
                    Interval::Closed(Bits::MinSigned(4), SBits(-1, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, LessThanX) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto arg = fb.Param("arg", p->GetBitsType(4));
  auto target = fb.ULt(arg, fb.Literal(UBits(2, 4)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, target.node(), UBits(1, 1)));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(2, 4)),
          Pair(target.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(arg.node(),
               IntervalSet::Of({Interval::Closed(UBits(0, 4), UBits(1, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, Between) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto arg = fb.Param("arg", p->GetBitsType(4));
  auto target = fb.And(fb.UGt(arg, fb.Literal(UBits(0, 4))),
                       fb.ULt(arg, fb.Literal(UBits(5, 4))));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, target.node(), UBits(1, 1)));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(0, 4)), LiteralPair(UBits(5, 4)),
          Pair(target.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(arg.node(),
               IntervalSet::Of({Interval::Closed(UBits(1, 4), UBits(4, 4))})),
          Pair(target.node()->operand(0), IntervalSet::Precise(UBits(1, 1))),
          Pair(target.node()->operand(1), IntervalSet::Precise(UBits(1, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, UnsignedAdd) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto param = fb.Param("foo", p->GetBitsType(8));
  auto add_four = fb.Add(param, fb.Literal(UBits(4, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  auto add_four_interval =
      IntervalSet::Of({Interval(UBits(4, 8), UBits(32, 8))});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results,
      PropagateOneGivenBackwards(qe, add_four.node(), add_four_interval));

  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(4, 8)), Pair(add_four.node(), add_four_interval),
          Pair(param.node(),
               IntervalSet::Of({Interval(UBits(0, 8), UBits(28, 8))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, UnsignedAddCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto param = fb.Param("foo", p->GetBitsType(8));
  auto add_four = fb.Add(param, fb.Literal(UBits(4, 8)));
  auto compare = fb.ULe(add_four, fb.Literal(UBits(32, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(
                        qe, compare.node(), IntervalSet::Precise(UBits(1, 1))));

  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(4, 8)), LiteralPair(UBits(32, 8)),
          Pair(compare.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(add_four.node(),
               IntervalSet::Of({Interval(UBits(0, 8), UBits(32, 8))})),
          Pair(param.node(),
               IntervalSet::Of({Interval(UBits(0, 8), UBits(28, 8)),
                                Interval(SBits(-4, 8), UBits(0xff, 8))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, UnsignedAddMulti) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto param = fb.Param("foo", p->GetBitsType(8));
  auto l1 = fb.Literal(UBits(1, 8));
  auto a1 = fb.Add(param, l1);
  auto a2 = fb.Add(a1, l1);
  auto a3 = fb.Add(a2, l1);
  auto a4 = fb.Add(a3, l1);
  auto a5 = fb.Add(a4, l1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results,
      PropagateOneGivenBackwards(
          qe, a5.node(),
          IntervalSet::Of({Interval(UBits(10, 8), UBits(20, 8))})));

  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(1, 8)),
          Pair(a5.node(),
               IntervalSet::Of({Interval(UBits(10, 8), UBits(20, 8))})),
          Pair(a4.node(),
               IntervalSet::Of({Interval(UBits(9, 8), UBits(19, 8))})),
          Pair(a3.node(),
               IntervalSet::Of({Interval(UBits(8, 8), UBits(18, 8))})),
          Pair(a2.node(),
               IntervalSet::Of({Interval(UBits(7, 8), UBits(17, 8))})),
          Pair(a1.node(),
               IntervalSet::Of({Interval(UBits(6, 8), UBits(16, 8))})),
          Pair(param.node(),
               IntervalSet::Of({Interval(UBits(5, 8), UBits(15, 8))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, MultipleGivens) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto param = fb.Param("foo", p->GetBitsType(8));
  auto secret_limit = fb.Param("secret_limit", p->GetBitsType(8));
  auto compare = fb.ULe(param, secret_limit);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results,
      PropagateGivensBackwards(
          qe, f,
          {{compare.node(), IntervalSet::Precise(UBits(1, 1))},
           {secret_limit.node(), IntervalSet::Precise(UBits(32, 8))}}));

  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          Pair(secret_limit.node(), IntervalSet::Precise(UBits(32, 8))),
          Pair(compare.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(param.node(),
               IntervalSet::Of({Interval(UBits(0, 8), UBits(32, 8))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, And) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(1));
  auto a2 = fb.Param("a2", p->GetBitsType(1));
  auto a3 = fb.Param("a3", p->GetBitsType(1));
  auto a4 = fb.Param("a4", p->GetBitsType(1));
  auto a5 = fb.Param("a5", p->GetBitsType(1));
  auto a6 = fb.Param("a6", p->GetBitsType(1));
  auto comp = fb.And({a1, a2, a3, a4, a5, a6});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(1, 1))}}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(0, 1))}}));

  EXPECT_THAT(
      results_true,
      UnorderedElementsAre(Pair(comp.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a1.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a2.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a3.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a4.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a5.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a6.node(), IntervalSet::Precise(UBits(1, 1)))));
  EXPECT_THAT(results_false,
              UnorderedElementsAre(
                  Pair(comp.node(), IntervalSet::Precise(UBits(0, 1)))));
}
TEST_F(BackPropagateRangeAnalysisTest, Or) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(1));
  auto a2 = fb.Param("a2", p->GetBitsType(1));
  auto a3 = fb.Param("a3", p->GetBitsType(1));
  auto a4 = fb.Param("a4", p->GetBitsType(1));
  auto a5 = fb.Param("a5", p->GetBitsType(1));
  auto a6 = fb.Param("a6", p->GetBitsType(1));
  auto comp = fb.Or({a1, a2, a3, a4, a5, a6});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(1, 1))}}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(0, 1))}}));

  EXPECT_THAT(
      results_false,
      UnorderedElementsAre(Pair(comp.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a1.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a2.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a3.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a4.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a5.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a6.node(), IntervalSet::Precise(UBits(0, 1)))));
  EXPECT_THAT(results_true,
              UnorderedElementsAre(
                  Pair(comp.node(), IntervalSet::Precise(UBits(1, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, Nand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(1));
  auto a2 = fb.Param("a2", p->GetBitsType(1));
  auto a3 = fb.Param("a3", p->GetBitsType(1));
  auto a4 = fb.Param("a4", p->GetBitsType(1));
  auto a5 = fb.Param("a5", p->GetBitsType(1));
  auto a6 = fb.Param("a6", p->GetBitsType(1));
  auto comp = fb.AddNaryOp(Op::kNand, {a1, a2, a3, a4, a5, a6});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(1, 1))}}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(0, 1))}}));

  EXPECT_THAT(
      results_false,
      UnorderedElementsAre(Pair(comp.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a1.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a2.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a3.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a4.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a5.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a6.node(), IntervalSet::Precise(UBits(1, 1)))));
  EXPECT_THAT(results_true,
              UnorderedElementsAre(
                  Pair(comp.node(), IntervalSet::Precise(UBits(1, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, Nor) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(1));
  auto a2 = fb.Param("a2", p->GetBitsType(1));
  auto a3 = fb.Param("a3", p->GetBitsType(1));
  auto a4 = fb.Param("a4", p->GetBitsType(1));
  auto a5 = fb.Param("a5", p->GetBitsType(1));
  auto a6 = fb.Param("a6", p->GetBitsType(1));
  auto comp = fb.AddNaryOp(Op::kNor, {a1, a2, a3, a4, a5, a6});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(1, 1))}}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{comp.node(), IntervalSet::Precise(UBits(0, 1))}}));

  EXPECT_THAT(
      results_true,
      UnorderedElementsAre(Pair(comp.node(), IntervalSet::Precise(UBits(1, 1))),
                           Pair(a1.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a2.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a3.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a4.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a5.node(), IntervalSet::Precise(UBits(0, 1))),
                           Pair(a6.node(), IntervalSet::Precise(UBits(0, 1)))));
  EXPECT_THAT(results_false,
              UnorderedElementsAre(
                  Pair(comp.node(), IntervalSet::Precise(UBits(0, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, Concat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(4));
  auto cmp = fb.ULe(a1, fb.Literal(UBits(2, 4)));
  auto cc = fb.Concat({fb.Literal(UBits(0b1010, 4)), cmp});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{cc.node(), IntervalSet::Precise(UBits(0b10101, 5))}}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{cc.node(), IntervalSet::Precise(UBits(0b10100, 5))}}));

  EXPECT_THAT(results_true,
              UnorderedElementsAre(
                  LiteralPair(UBits(2, 4)), LiteralPair(UBits(0b1010, 4)),
                  Pair(cc.node(), IntervalSet::Precise(UBits(0b10101, 5))),
                  Pair(cmp.node(), IntervalSet::Precise(UBits(1, 1))),
                  Pair(a1.node(),
                       IntervalSet::Of({Interval(UBits(0, 4), UBits(2, 4))}))));
  EXPECT_THAT(
      results_false,
      UnorderedElementsAre(
          LiteralPair(UBits(2, 4)), LiteralPair(UBits(0b1010, 4)),
          Pair(cc.node(), IntervalSet::Precise(UBits(0b10100, 5))),
          Pair(cmp.node(), IntervalSet::Precise(UBits(0, 1))),
          Pair(a1.node(),
               IntervalSet::Of({Interval(UBits(3, 4), Bits::AllOnes(4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, SignExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(4));
  auto target = fb.SignExtend(a1, 64);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results,
      PropagateGivensBackwards(
          qe, f,
          {{target.node(),
            IntervalSet::Of({Interval(SBits(-6, 64), SBits(-4, 64)),
                             Interval(SBits(-2, 64), SBits(-1, 64))})}}));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          Pair(target.node(),
               IntervalSet::Of({Interval(SBits(-6, 64), SBits(-4, 64)),
                                Interval(SBits(-2, 64), SBits(-1, 64))})),
          Pair(a1.node(),
               IntervalSet::Of({Interval(SBits(-6, 4), SBits(-4, 4)),
                                Interval(SBits(-2, 4), SBits(-1, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, ZeroExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(4));
  auto target = fb.ZeroExtend(a1, 64);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results,
      PropagateGivensBackwards(
          qe, f,
          {{target.node(),
            IntervalSet::Of({Interval(SBits(-6, 64), SBits(-4, 64)),
                             Interval(SBits(-2, 64), SBits(-1, 64))})}}));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          Pair(target.node(),
               IntervalSet::Of({Interval(SBits(-6, 64), SBits(-4, 64)),
                                Interval(SBits(-2, 64), SBits(-1, 64))})),
          Pair(a1.node(),
               IntervalSet::Of({Interval(SBits(-6, 4), SBits(-4, 4)),
                                Interval(SBits(-2, 4), SBits(-1, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, AndReduce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(4));
  auto target = fb.AndReduce(a1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{target.node(), IntervalSet::Precise(UBits(1, 1))}}));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{target.node(), IntervalSet::Precise(UBits(0, 1))}}));
  EXPECT_THAT(results_true,
              UnorderedElementsAre(
                  Pair(target.node(), IntervalSet::Precise(UBits(1, 1))),
                  Pair(a1.node(), IntervalSet::Precise(Bits::AllOnes(4)))));
  EXPECT_THAT(results_false,
              UnorderedElementsAre(
                  Pair(target.node(), IntervalSet::Precise(UBits(0, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, OrReduce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a1 = fb.Param("a1", p->GetBitsType(4));
  auto target = fb.OrReduce(a1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{target.node(), IntervalSet::Precise(UBits(1, 1))}}));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{target.node(), IntervalSet::Precise(UBits(0, 1))}}));
  EXPECT_THAT(results_false,
              UnorderedElementsAre(
                  Pair(target.node(), IntervalSet::Precise(UBits(0, 1))),
                  Pair(a1.node(), IntervalSet::Precise(Bits(4)))));
  EXPECT_THAT(results_true,
              UnorderedElementsAre(
                  Pair(target.node(), IntervalSet::Precise(UBits(1, 1)))));
}

TEST_F(BackPropagateRangeAnalysisTest, ImpossibleSignedCmp) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // Impossible comparison.
  auto cmp = fb.SGt(fb.Literal(UBits(1, 32)), fb.Literal(UBits(9, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  EXPECT_THAT(PropagateGivensBackwards(
                  qe, f, {{cmp.node(), IntervalSet::Precise(UBits(1, 1))}}),
              absl_testing::IsOk());
}

// Strength-reduce sometimes transforms comparisons to equality checks on the
// high-bits of a value if the comparison was to a constant power of 2.
// Recognize and see through this pattern.
TEST_F(BackPropagateRangeAnalysisTest, BitsliceComparisonGt) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue inp = fb.Param("foo", p->GetBitsType(32));
  // inp > 8
  BValue slice = fb.BitSlice(inp, 3, 29);
  BValue cmp = fb.Ne(slice, fb.Literal(UBits(0, 29)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateGivensBackwards(
          qe, f, {{cmp.node(), IntervalSet::Precise(UBits(1, 1))}}));
  EXPECT_THAT(
      results_true,
      UnorderedElementsAre(
          Pair(cmp.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(inp.node(),
               IntervalSet::Of({Interval(UBits(8, 32), Bits::AllOnes(32))})),
          Pair(slice.node(),
               IntervalSet::Complement(IntervalSet::Precise(UBits(0, 29))))));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateGivensBackwards(
          qe, f, {{cmp.node(), IntervalSet::Precise(UBits(0, 1))}}));
  EXPECT_THAT(
      results_false,
      UnorderedElementsAre(
          LiteralPair(UBits(0, 29)),
          Pair(cmp.node(), IntervalSet::Precise(UBits(0, 1))),
          Pair(inp.node(), IntervalSet::Of({Interval(Bits(32), UBits(7, 32))})),
          Pair(slice.node(), IntervalSet::Precise(UBits(0, 29)))));
}

TEST_F(BackPropagateRangeAnalysisTest, BitSliceStartZeroWithKnownPrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(4));
  // x is in [0x50, 0x5F], so its high 4 bits are known to be 0x5.
  BValue zext = fb.ZeroExtend(param, 8);
  BValue x = fb.Add(zext, fb.Literal(UBits(0x50, 8)));
  BValue slice = fb.BitSlice(x, 0, 4);
  BValue cmp = fb.UGt(slice, fb.Literal(UBits(7, 4)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, cmp.node(), UBits(1, 1)));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(0x50, 8)), LiteralPair(UBits(7, 4)),
          Pair(cmp.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(slice.node(),
               IntervalSet::Of({Interval::Closed(UBits(8, 4), UBits(15, 4))})),
          Pair(x.node(), IntervalSet::Of({Interval::Closed(UBits(0x58, 8),
                                                           UBits(0x5F, 8))})),
          Pair(zext.node(),
               IntervalSet::Of({Interval::Closed(UBits(8, 8), UBits(15, 8))})),
          Pair(param.node(), IntervalSet::Of({Interval::Closed(
                                 UBits(8, 4), UBits(15, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest,
       BitSliceStartZeroWithSingleUnknownHighBit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue slice = fb.BitSlice(x, 0, 3);
  BValue cmp = fb.UGt(slice, fb.Literal(UBits(4, 3)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, cmp.node(), UBits(1, 1)));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(4, 3)),
          Pair(cmp.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(slice.node(),
               IntervalSet::Of({Interval::Closed(UBits(5, 3), UBits(7, 3))})),
          Pair(x.node(), IntervalSet::Of(
                             {Interval::Closed(UBits(5, 4), UBits(7, 4)),
                              Interval::Closed(UBits(13, 4), UBits(15, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest,
       BitSliceStartZeroBailsOutAboveHighPrefixCap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue raw = fb.Param("raw", p->GetBitsType(5));
  // x in [0, 23], so bits [4:3] take 3 values ({0, 1, 2}) — above the cap of 2.
  BValue x = fb.UMod(raw, fb.Literal(UBits(24, 5)));
  BValue slice = fb.BitSlice(x, 0, 3);
  BValue cmp = fb.UGt(slice, fb.Literal(UBits(4, 3)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, cmp.node(), UBits(1, 1)));
  EXPECT_THAT(
      results,
      UnorderedElementsAre(
          LiteralPair(UBits(4, 3)),
          Pair(cmp.node(), IntervalSet::Precise(UBits(1, 1))),
          Pair(slice.node(),
               IntervalSet::Of({Interval::Closed(UBits(5, 3), UBits(7, 3))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, BitSliceHighGeneralRange) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue slice = fb.BitSlice(x, 4, 4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  IntervalSet given =
      IntervalSet::Of({Interval::Closed(UBits(2, 4), UBits(3, 4))});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateGivensBackwards(qe, f, {{slice.node(), given}}));
  EXPECT_THAT(results,
              UnorderedElementsAre(
                  Pair(slice.node(), given),
                  Pair(x.node(), IntervalSet::Of({Interval::Closed(
                                     UBits(0x20, 8), UBits(0x3F, 8))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, BitSliceHighManySegmentsPreservesGaps) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue slice = fb.BitSlice(x, 2, 6);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // 17 disjoint intervals spanning [0, 63] so ConvexHull() is maximal.
  IntervalSet given(6);
  for (int64_t i = 0; i < 16; ++i) {
    given.AddInterval(Interval::Precise(UBits(2 * i, 6)));
  }
  given.AddInterval(Interval::Precise(UBits(63, 6)));
  given.Normalize();

  IntervalSet expected_x(8);
  expected_x.AddInterval(Interval::Closed(UBits(0, 8), UBits(0x0B, 8)));
  for (int64_t i = 2; i < 16; ++i) {
    expected_x.AddInterval(
        Interval::Closed(UBits(8 * i, 8), UBits(8 * i + 3, 8)));
  }
  expected_x.AddInterval(Interval::Closed(UBits(0xFC, 8), UBits(0xFF, 8)));
  expected_x.Normalize();

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateGivensBackwards(qe, f, {{slice.node(), given}}));
  EXPECT_THAT(results, UnorderedElementsAre(Pair(slice.node(), given),
                                            Pair(x.node(), expected_x)));
}

TEST_F(BackPropagateRangeAnalysisTest, BitSliceLowManySegmentsPreservesGaps) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(6));
  BValue x = fb.ZeroExtend(param, 7);
  BValue slice = fb.BitSlice(x, 0, 6);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // 17 disjoint intervals spanning [0, 63] so ConvexHull() is maximal.
  IntervalSet given(6);
  for (int64_t i = 0; i < 16; ++i) {
    given.AddInterval(Interval::Precise(UBits(2 * i, 6)));
  }
  given.AddInterval(Interval::Precise(UBits(63, 6)));
  given.Normalize();

  IntervalSet expected_x(7);
  expected_x.AddInterval(Interval::Closed(UBits(0, 7), UBits(2, 7)));
  for (int64_t i = 2; i < 16; ++i) {
    expected_x.AddInterval(Interval::Precise(UBits(2 * i, 7)));
  }
  expected_x.AddInterval(Interval::Precise(UBits(63, 7)));
  expected_x.Normalize();

  IntervalSet expected_param(6);
  expected_param.AddInterval(Interval::Closed(UBits(0, 6), UBits(2, 6)));
  for (int64_t i = 2; i < 16; ++i) {
    expected_param.AddInterval(Interval::Precise(UBits(2 * i, 6)));
  }
  expected_param.AddInterval(Interval::Precise(UBits(63, 6)));
  expected_param.Normalize();

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateGivensBackwards(qe, f, {{slice.node(), given}}));
  EXPECT_THAT(results,
              UnorderedElementsAre(Pair(slice.node(), given),
                                   Pair(x.node(), expected_x),
                                   Pair(param.node(), expected_param)));
}

TEST_F(BackPropagateRangeAnalysisTest, BitSliceMiddleWithKnownPrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(4));
  // x is in [0x20, 0x2F], so bits [5:4] are known to be 0b10.
  BValue zext = fb.ZeroExtend(param, 6);
  BValue x = fb.Add(zext, fb.Literal(UBits(0x20, 6)));
  BValue slice = fb.BitSlice(x, 2, 2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateOneGivenBackwards(qe, slice.node(), UBits(3, 2)));
  EXPECT_THAT(results,
              UnorderedElementsAre(
                  LiteralPair(UBits(0x20, 6)),
                  Pair(slice.node(), IntervalSet::Precise(UBits(3, 2))),
                  Pair(x.node(), IntervalSet::Of({Interval::Closed(
                                     UBits(0x2C, 6), UBits(0x2F, 6))})),
                  Pair(zext.node(), IntervalSet::Of({Interval::Closed(
                                        UBits(0xC, 6), UBits(0xF, 6))})),
                  Pair(param.node(), IntervalSet::Of({Interval::Closed(
                                         UBits(0xC, 4), UBits(0xF, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, ConcatNonPreciseInterval) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue cc = fb.Concat({fb.Literal(UBits(0, 1)), a});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  IntervalSet given =
      IntervalSet::Of({Interval::Closed(UBits(5, 5), UBits(10, 5))});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateGivensBackwards(qe, f, {{cc.node(), given}}));
  EXPECT_THAT(results, UnorderedElementsAre(
                           LiteralPair(UBits(0, 1)), Pair(cc.node(), given),
                           Pair(a.node(), IntervalSet::Of({Interval::Closed(
                                              UBits(5, 4), UBits(10, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, ConcatMultiOperandNonPrecise) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue cc = fb.Concat({a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  IntervalSet given =
      IntervalSet::Of({Interval::Closed(UBits(0x20, 8), UBits(0x3F, 8))});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results, PropagateGivensBackwards(qe, f, {{cc.node(), given}}));
  EXPECT_THAT(results, UnorderedElementsAre(
                           Pair(cc.node(), given),
                           Pair(a.node(), IntervalSet::Of({Interval::Closed(
                                              UBits(2, 4), UBits(3, 4))}))));
}

TEST_F(BackPropagateRangeAnalysisTest, XorWithConstantOperand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue cmp = fb.UGt(x, fb.Literal(UBits(5, 4)));
  BValue inverted = fb.Xor(cmp, fb.Literal(UBits(1, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(auto results, PropagateOneGivenBackwards(
                                             qe, inverted.node(), UBits(1, 1)));
  EXPECT_EQ(results.at(x.node()),
            IntervalSet::Of({Interval::Closed(UBits(0, 4), UBits(5, 4))}));
}

TEST_F(BackPropagateRangeAnalysisTest, XorCorrelatedMsbAndLowSlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  // Equivalent to bit 3 of (x + 3): x[3] ^ (x[2:0] > 4).
  BValue carry_bit =
      fb.Xor(fb.BitSlice(x, 3, 1),
             fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateOneGivenBackwards(qe, carry_bit.node(), UBits(1, 1)));
  EXPECT_EQ(results_true.at(x.node()),
            IntervalSet::Of({Interval::Closed(UBits(5, 4), UBits(12, 4))}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateOneGivenBackwards(qe, carry_bit.node(), UBits(0, 1)));
  EXPECT_EQ(results_false.at(x.node()),
            IntervalSet::Of({Interval::Closed(UBits(0, 4), UBits(4, 4)),
                             Interval::Closed(UBits(13, 4), UBits(15, 4))}));
}

TEST_F(BackPropagateRangeAnalysisTest, XorWithOneInfeasibleBranch) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  // (x > 5) ^ (x < 10): false iff x in [6, 9] (since x <= 5 && x >= 10 is
  // impossible), true iff x in [0, 5] U [10, 15].
  BValue pred = fb.Xor(fb.UGt(x, fb.Literal(UBits(5, 4))),
                       fb.ULt(x, fb.Literal(UBits(10, 4))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_false,
      PropagateOneGivenBackwards(qe, pred.node(), UBits(0, 1)));
  EXPECT_EQ(results_false.at(x.node()),
            IntervalSet::Of({Interval::Closed(UBits(6, 4), UBits(9, 4))}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto results_true,
      PropagateOneGivenBackwards(qe, pred.node(), UBits(1, 1)));
  EXPECT_EQ(results_true.at(x.node()),
            IntervalSet::Of({Interval::Closed(UBits(0, 4), UBits(5, 4)),
                             Interval::Closed(UBits(10, 4), UBits(15, 4))}));
}

TEST_F(BackPropagateRangeAnalysisTest, XorWithZeroAndMultiBitConstants) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue z = fb.Param("z", p->GetBitsType(4));

  BValue xor_zero =
      fb.Xor(fb.UGt(x, fb.Literal(UBits(5, 4))), fb.Literal(UBits(0, 1)));
  BValue xor_ones = fb.Xor(y, fb.Literal(UBits(0b1111, 4)));
  BValue xor_mask = fb.Xor(z, fb.Literal(UBits(0b0101, 4)));
  fb.Tuple({xor_zero, xor_ones, xor_mask});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_zero,
      PropagateOneGivenBackwards(qe, xor_zero.node(), UBits(1, 1)));
  EXPECT_EQ(res_zero.at(x.node()),
            IntervalSet::Of({Interval::Closed(UBits(6, 4), UBits(15, 4))}));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_ones,
      PropagateOneGivenBackwards(qe, xor_ones.node(), UBits(0b1010, 4)));
  EXPECT_EQ(res_ones.at(y.node()), IntervalSet::Precise(UBits(0b0101, 4)));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_mask,
      PropagateOneGivenBackwards(qe, xor_mask.node(), UBits(0b0110, 4)));
  EXPECT_EQ(res_mask.at(z.node()), IntervalSet::Precise(UBits(0b0011, 4)));
}

TEST_F(BackPropagateRangeAnalysisTest, XorContradictions) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(1));

  BValue all_precise = fb.Xor(fb.Literal(UBits(1, 1)), fb.Literal(UBits(0, 1)));
  BValue self_xor = fb.Xor(b, b);
  // (x > 10) and (x < 11) are exact complements, so their XOR is never 0.
  BValue always_one = fb.Xor(fb.UGt(x, fb.Literal(UBits(10, 4))),
                             fb.ULt(x, fb.Literal(UBits(11, 4))));
  fb.Tuple({all_precise, self_xor, always_one});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  RangeQueryEngine qe;
  XLS_ASSERT_OK(qe.Populate(f).status());

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_precise,
      PropagateOneGivenBackwards(qe, all_precise.node(), UBits(0, 1)));
  EXPECT_TRUE(res_precise.at(all_precise.node()).IsEmpty());

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_self_one,
      PropagateOneGivenBackwards(qe, self_xor.node(), UBits(1, 1)));
  EXPECT_TRUE(res_self_one.at(b.node()).IsEmpty());

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_self_zero,
      PropagateOneGivenBackwards(qe, self_xor.node(), UBits(0, 1)));
  EXPECT_FALSE(res_self_zero.contains(b.node()));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto res_both_infeasible,
      PropagateOneGivenBackwards(qe, always_one.node(), UBits(0, 1)));
  EXPECT_TRUE(res_both_infeasible.at(always_one.node()->operand(0)).IsEmpty());
}

}  // namespace
}  // namespace xls
