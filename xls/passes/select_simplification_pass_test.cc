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

#include "xls/passes/select_simplification_pass.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/substitute.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::Contains;
using ::testing::Eq;

enum class AnalysisType {
  kTernary,
  kRange,
};
std::ostream& operator<<(std::ostream& os, AnalysisType a) {
  switch (a) {
    case AnalysisType::kTernary:
      return os << "Ternary";
    case AnalysisType::kRange:
      return os << "Range";
  }
}

absl::StatusOr<bool> RunSelectSimplification(FunctionBase* f,
                                             AnalysisType analysis,
                                             int64_t opt_level = kMaxOptLevel) {
  PassResults results;
  OptimizationContext context;
  OptimizationPassOptions options =
      OptimizationPassOptions().WithOptLevel(opt_level);
  if (analysis == AnalysisType::kTernary) {
    SelectSimplificationPass tern_pass;
    XLS_ASSIGN_OR_RETURN(bool changed, tern_pass.RunOnFunctionBase(
                                           f, options, &results, context));
    return changed;
  }
  SelectRangeSimplificationPass range_pass;
  XLS_ASSIGN_OR_RETURN(bool changed, range_pass.RunOnFunctionBase(
                                         f, options, &results, context));
  return changed;
}

absl::StatusOr<bool> RunDce(FunctionBase* f) {
  PassResults results;
  OptimizationContext context;
  DeadCodeEliminationPass dce_pass;
  return dce_pass.RunOnFunctionBase(f, OptimizationPassOptions(), &results,
                                    context);
}

class SelectSimplificationPassTest
    : public IrTestBase,
      public testing::WithParamInterface<AnalysisType> {
 protected:
  absl::StatusOr<bool> Run(FunctionBase* f, int64_t opt_level = kMaxOptLevel) {
    return RunSelectSimplification(f, GetParam(), opt_level);
  }
};

class BinarySelectParallelPolarityTest
    : public IrTestBase,
      public testing::WithParamInterface<std::tuple<AnalysisType, bool, bool>> {
 protected:
  AnalysisType analysis() const { return std::get<0>(GetParam()); }
  bool true_base_in_c1() const { return std::get<1>(GetParam()); }
  bool false_base_in_c1() const { return std::get<2>(GetParam()); }
  absl::StatusOr<bool> Run(FunctionBase* f) {
    return RunSelectSimplification(f, analysis());
  }
};

std::string BinarySelectParallelPolarityTestName(
    const testing::TestParamInfo<std::tuple<AnalysisType, bool, bool>>& info) {
  const auto& [analysis, true_base_in_c1, false_base_in_c1] = info.param;
  return absl::StrCat(analysis == AnalysisType::kTernary ? "Ternary" : "Range",
                      "_", true_base_in_c1 ? "TrueC1" : "TrueC0", "_",
                      false_base_in_c1 ? "FalseC1" : "FalseC0");
}

TEST_P(SelectSimplificationPassTest, BinaryTupleSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[1], x: bits[8], y: bits[8], z: bits[8]) -> (bits[8], bits[8]) {
        tuple.1: (bits[8], bits[8]) = tuple(x, y)
        tuple.2: (bits[8], bits[8]) = tuple(y, z)
        ret sel.3: (bits[8], bits[8]) = sel(p, cases=[tuple.2, tuple.1])
     }
  )",
                                                       p.get()));

  EXPECT_TRUE(f->return_value()->Is<Select>());
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Select(m::Param("p"),
                                 /*cases=*/{m::TupleIndex(m::Tuple(), 0),
                                            m::TupleIndex(m::Tuple(), 0)}),
                       m::Select(m::Param("p"),
                                 /*cases=*/{m::TupleIndex(m::Tuple(), 1),
                                            m::TupleIndex(m::Tuple(), 1)})));
}

TEST_P(SelectSimplificationPassTest, BinaryTupleOneHotSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[8], y: bits[8], z: bits[8]) -> (bits[8], bits[8]) {
        tuple.1: (bits[8], bits[8]) = tuple(x, y)
        tuple.2: (bits[8], bits[8]) = tuple(y, z)
        ret result: (bits[8], bits[8]) = one_hot_sel(p, cases=[tuple.2, tuple.1])
     }
  )",
                                                       p.get()));

  EXPECT_TRUE(f->return_value()->Is<OneHotSelect>());
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::OneHotSelect(m::Param("p"),
                               /*cases=*/{m::TupleIndex(m::Tuple(), 0),
                                          m::TupleIndex(m::Tuple(), 0)}),
               m::OneHotSelect(m::Param("p"),
                               /*cases=*/{m::TupleIndex(m::Tuple(), 1),
                                          m::TupleIndex(m::Tuple(), 1)})));
}

TEST_P(SelectSimplificationPassTest, BinaryTuplePrioritySelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[8], y: bits[8], z: bits[8]) -> (bits[8], bits[8]) {
        tuple.1: (bits[8], bits[8]) = tuple(x, y)
        tuple.2: (bits[8], bits[8]) = tuple(y, z)
        tuple.3: (bits[8], bits[8]) = tuple(x, z)
        ret result: (bits[8], bits[8]) = priority_sel(p, cases=[tuple.2, tuple.1], default=tuple.3)
     }
  )",
                                                       p.get()));

  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::PrioritySelect(
                   m::Param("p"),
                   /*cases=*/
                   {m::TupleIndex(m::Tuple(), 0), m::TupleIndex(m::Tuple(), 0)},
                   /*default_value=*/m::TupleIndex(m::Tuple(), 0)),
               m::PrioritySelect(
                   m::Param("p"),
                   /*cases=*/
                   {m::TupleIndex(m::Tuple(), 1), m::TupleIndex(m::Tuple(), 1)},
                   /*default_value=*/m::TupleIndex(m::Tuple(), 1))));
}

TEST_P(SelectSimplificationPassTest,
       PushCompareThroughSelectLikeWithMostlyLiteralArms) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(2));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue param_p = fb.Param("p", p->GetBitsType(1));

  BValue lit0 = fb.Literal(Value(UBits(0, 8)));
  BValue lit1 = fb.Literal(Value(UBits(1, 8)));
  BValue lit2 = fb.Literal(Value(UBits(2, 8)));

  BValue pr = fb.PrioritySelect(s, /*cases=*/{lit1, x}, /*default_value=*/lit2);
  BValue eq_pr = fb.Eq(pr, lit0);

  BValue se = fb.Select(s, /*cases=*/{lit1, x}, /*default_value=*/lit2);
  BValue eq_se = fb.Eq(se, lit0);

  // Selector is provably exactly-one-hot: concat(not(p), p).
  BValue not_p = fb.Not(param_p);
  BValue oh = fb.Concat({not_p, param_p});
  BValue ohs = fb.OneHotSelect(oh, /*cases=*/{lit1, x});
  BValue eq_ohs = fb.Eq(ohs, lit0);

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Tuple({eq_pr, eq_se, eq_ohs})));
  EXPECT_TRUE(f->return_value()->Is<Tuple>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::PrioritySelect(m::Param("s"),
                                 {m::Eq(m::Literal(1), m::Literal(0)),
                                  m::Eq(m::Param("x"), m::Literal(0))},
                                 m::Eq(m::Literal(2), m::Literal(0))),
               m::Select(m::Param("s"),
                         {m::Eq(m::Literal(1), m::Literal(0)),
                          m::Eq(m::Param("x"), m::Literal(0))},
                         m::Eq(m::Literal(2), m::Literal(0))),
               m::OneHotSelect(m::Concat(m::Not(m::Param("p")), m::Param("p")),
                               {m::Eq(m::Literal(1), m::Literal(0)),
                                m::Eq(m::Param("x"), m::Literal(0))})));
}

TEST_P(SelectSimplificationPassTest,
       PushNonCommutativeCompareThroughSelectPreservesOrder) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(2));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue lit0 = fb.Literal(Value(UBits(0, 8)));
  BValue lit1 = fb.Literal(Value(UBits(1, 8)));
  BValue lit2 = fb.Literal(Value(UBits(2, 8)));

  BValue se = fb.Select(s, /*cases=*/{lit1, x}, /*default_value=*/lit2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.ULt(lit0, se)));
  EXPECT_TRUE(f->return_value()->Is<CompareOp>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("s"),
                        {m::ULt(m::Literal(0), m::Literal(1)),
                         m::ULt(m::Literal(0), m::Param("x"))},
                        m::ULt(m::Literal(0), m::Literal(2))));
}

TEST_P(SelectSimplificationPassTest,
       PushCompareThroughSelectLikeWithAllLiteralArms) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(2));
  BValue param_p = fb.Param("p", p->GetBitsType(1));

  BValue lit0 = fb.Literal(Value(UBits(0, 8)));
  BValue lit1 = fb.Literal(Value(UBits(1, 8)));
  BValue lit2 = fb.Literal(Value(UBits(2, 8)));

  BValue pr =
      fb.PrioritySelect(s, /*cases=*/{lit0, lit1}, /*default_value=*/lit2);
  BValue eq_pr = fb.Eq(pr, lit0);

  BValue se = fb.Select(s, /*cases=*/{lit0, lit1}, /*default_value=*/lit2);
  BValue eq_se = fb.Eq(se, lit0);

  BValue not_p = fb.Not(param_p);
  BValue oh = fb.Concat({not_p, param_p});
  BValue ohs = fb.OneHotSelect(oh, /*cases=*/{lit0, lit1});
  BValue eq_ohs = fb.Eq(ohs, lit0);

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Tuple({eq_pr, eq_se, eq_ohs})));
  EXPECT_TRUE(f->return_value()->Is<Tuple>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  // Key invariant: after pushdown, no compare should directly compare a
  // select-like node (sel/priority_sel/one_hot_sel) against the literal.
  for (Node* n : f->nodes()) {
    if (!n->Is<CompareOp>()) {
      continue;
    }
    if (n->operand(0)->OpIn({Op::kPrioritySel, Op::kSel, Op::kOneHotSel}) ||
        n->operand(1)->OpIn({Op::kPrioritySel, Op::kSel, Op::kOneHotSel})) {
      // The pushed-down compares can still exist (e.g. eq(lit0, lit0)), but the
      // compare itself should no longer be comparing the select-like result to
      // the literal.
      FAIL() << "Unexpected compare of select-like value: " << n->ToString();
    }
  }
}

TEST_P(SelectSimplificationPassTest,
       CompareThroughSelectLikeWithTwoNonLiteralArmsDoesNotHoist) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(2));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue lit0 = fb.Literal(Value(UBits(0, 8)));
  BValue lit2 = fb.Literal(Value(UBits(2, 8)));

  // Two non-literal arms => profitability guard should block the rewrite.
  BValue se = fb.Select(s, /*cases=*/{x, y}, /*default_value=*/lit2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Eq(se, lit0)));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::Eq(m::Select(m::Param("s"),
                              /*cases=*/{m::Param("x"), m::Param("y")},
                              /*default_value=*/m::Literal(2)),
                    m::Literal(0)));
}

TEST_P(SelectSimplificationPassTest, FourWayTupleSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[8], y: bits[8], z: bits[8]) -> (bits[8], bits[8]) {
        tuple.1: (bits[8], bits[8]) = tuple(x, y)
        tuple.2: (bits[8], bits[8]) = tuple(y, z)
        tuple.3: (bits[8], bits[8]) = tuple(x, z)
        tuple.4: (bits[8], bits[8]) = tuple(z, z)
        ret sel.5: (bits[8], bits[8]) = sel(p, cases=[tuple.1, tuple.2, tuple.3, tuple.4])
     }
  )",
                                                       p.get()));

  EXPECT_TRUE(f->return_value()->Is<Select>());
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Select(m::Param("p"),
                                 /*cases=*/{m::TupleIndex(m::Tuple(), 0),
                                            m::TupleIndex(m::Tuple(), 0),
                                            m::TupleIndex(m::Tuple(), 0),
                                            m::TupleIndex(m::Tuple(), 0)}),
                       m::Select(m::Param("p"),
                                 /*cases=*/{m::TupleIndex(m::Tuple(), 1),
                                            m::TupleIndex(m::Tuple(), 1),
                                            m::TupleIndex(m::Tuple(), 1),
                                            m::TupleIndex(m::Tuple(), 1)})));
}

TEST_P(SelectSimplificationPassTest, SelectWithConstantZeroSelector) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42]) -> bits[42] {
        literal.1: bits[1] = literal(value=0)
        ret sel.2: bits[42] = sel(literal.1, cases=[x, y])
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<Select>());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_P(SelectSimplificationPassTest, SelectWithConstantOneSelector) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42]) -> bits[42] {
        literal.1: bits[1] = literal(value=1)
        ret sel.2: bits[42] = sel(literal.1, cases=[x, y])
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<Select>());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("y"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithConstantZeroSelector) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=0)
        ret priority_sel.2: bits[42] = priority_sel(literal.1, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("d"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithConstantOneSelector) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=1)
        ret priority_sel.2: bits[42] = priority_sel(literal.1, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithConstantTwoSelector) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=2)
        ret priority_sel.2: bits[42] = priority_sel(literal.1, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("y"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithConstantThreeSelector) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=3)
        ret priority_sel.2: bits[42] = priority_sel(literal.1, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorLowBitSet) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=1)
        or.2: bits[3] = or(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(or.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorMidBitSet) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=2)
        or.2: bits[3] = or(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(or.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::BitSlice(m::Or()), {m::Param("x")}, m::Param("y")));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorHighBitSet) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=4)
        or.2: bits[3] = or(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(or.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::BitSlice(m::Or()),
                                {m::Param("x"), m::Param("y")}, m::Param("z")));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorLowBitUnset) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=6)
        and.2: bits[3] = and(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(and.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::BitSlice(m::And()),
                                {m::Param("y"), m::Param("z")}, m::Param("d")));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorMidBitUnset) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=5)
        and.2: bits[3] = and(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(and.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(
                  m::Concat(m::BitSlice(m::And(), /*start=*/2, /*width=*/1),
                            m::BitSlice(m::And(), /*start=*/0, /*width=*/1)),
                  {m::Param("x"), m::Param("z")}, m::Param("d")));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorHighBitUnset) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=3)
        and.2: bits[3] = and(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(and.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::BitSlice(m::And()),
                                {m::Param("x"), m::Param("y")}, m::Param("d")));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithSelectorBitsUnset) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[3], x: bits[42], y: bits[42], z: bits[42], d: bits[42]) -> bits[42] {
        literal.1: bits[3] = literal(value=2)
        and.2: bits[3] = and(s, literal.1)
        ret priority_sel.3: bits[42] = priority_sel(and.2, cases=[x, y, z], default=d)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<PrioritySelect>());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::BitSlice(m::And()), {m::Param("y")}, m::Param("d")));
}

TEST_P(SelectSimplificationPassTest, OneHotSelectWithConstantSelector) {
  std::string tmpl = R"(
     fn f(x: bits[42], y: bits[42]) -> bits[42] {
        literal.1: bits[2] = literal(value=$0)
        ret result: bits[42] = one_hot_sel(literal.1, cases=[x, y])
     }
  )";
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f, ParseFunction(absl::Substitute(tmpl, "0"), p.get()));
    EXPECT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Literal("bits[42]:0"));
  }
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f, ParseFunction(absl::Substitute(tmpl, "1"), p.get()));
    EXPECT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Param("x"));
  }
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f, ParseFunction(absl::Substitute(tmpl, "2"), p.get()));
    EXPECT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Param("y"));
  }
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f, ParseFunction(absl::Substitute(tmpl, "3"), p.get()));
    EXPECT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Or());
  }
}

TEST_P(SelectSimplificationPassTest, OneHotSelectWithIdenticalCases) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[2], x: bits[42]) -> bits[42] {
        ret result: bits[42] = one_hot_sel(s, cases=[x, x])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Ne(m::Param("s"), m::Literal("bits[2]:0")),
                        {m::Literal("bits[42]:0"), m::Param("x")}));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithTwoDistinctCases) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[2], x: bits[42], y: bits[42]) -> bits[42] {
        ret result: bits[42] = priority_sel(s, cases=[x, y], default=x)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Eq(m::Param("s"), m::Literal("bits[2]:0b10")),
                        {m::Param("y")}, /*default_value=*/m::Param("x")));
}

TEST_P(SelectSimplificationPassTest,
       ComplexPrioritySelectWithTwoDistinctCases) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[5], x: bits[42], y: bits[42]) -> bits[42] {
        ret result: bits[42] = priority_sel(s, cases=[y, x, y, x, y], default=x)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Or(m::BitSlice(m::Param("s"), /*start=*/0, /*width=*/1),
                m::Eq(m::BitSlice(m::Param("s"), /*start=*/0, /*width=*/3),
                      m::Literal("bits[3]:0b100")),
                m::Eq(m::Param("s"), m::Literal("bits[5]:0b10000"))),
          {m::Param("y")}, /*default_value=*/m::Param("x")));
}

TEST_P(SelectSimplificationPassTest, UselessSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[1]) -> bits[32] {
        literal.1: bits[32] = literal(value=0)
        ret sel.2: bits[32] = sel(x, cases=[literal.1, literal.1])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal("bits[32]:0"));
}

TEST_P(SelectSimplificationPassTest, UselessOneHotSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[2]) -> bits[32] {
        literal.1: bits[32] = literal(value=42)
        ret result: bits[32] = one_hot_sel(x, cases=[literal.1, literal.1])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Ne(m::Param("x"), m::Literal("bits[2]:0")),
                        /*cases=*/{m::Literal("bits[32]:0"),
                                   m::Literal("bits[32]:42")}));
}

TEST_P(SelectSimplificationPassTest, MeaningfulSelect) {
  auto p = CreatePackage();
  const std::string program =
      R"(fn f(s: bits[1], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
  add.1: bits[32] = add(x, y)
  add.2: bits[32] = add(x, z)
  ret sel.3: bits[32] = sel(s, cases=[add.1, add.2])
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, Useless3ArySelectWithDefault) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[2]) -> bits[32] {
        literal.1: bits[32] = literal(value=0)
        ret sel.2: bits[32] = sel(x, cases=[literal.1, literal.1, literal.1], default=literal.1)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal("bits[32]:0"));
}

TEST_P(SelectSimplificationPassTest, Meaningful3ArySelectViaDefault) {
  auto p = CreatePackage();
  const std::string program = R"(fn f(x: bits[3]) -> bits[8] {
  literal.1: bits[8] = literal(value=0)
  literal.2: bits[8] = literal(value=129)
  ret sel.3: bits[8] = sel(x, cases=[literal.1, literal.1, literal.1], default=literal.2)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::And(m::Literal("bits[8]:129"),
                     m::SignExt(m::UGe(m::Param("x"), m::Literal(3)))));
}

TEST_P(SelectSimplificationPassTest, MeaningfulArrayTyped3ArySelectViaDefault) {
  auto p = CreatePackage();
  const std::string program = R"(fn f(x: bits[3]) -> bits[4][2] {
  literal.1: bits[4][2] = literal(value=[0, 0])
  literal.2: bits[4][2] = literal(value=[3, 1])
  ret sel.3: bits[4][2] = sel(x, cases=[literal.1, literal.1, literal.1], default=literal.2)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(
      Value default_value,
      Value::Array({Value(UBits(3, 4)), Value(UBits(1, 4))}));
  XLS_ASSERT_OK_AND_ASSIGN(
      Value zero_value, Value::Array({Value(UBits(0, 4)), Value(UBits(0, 4))}));
  EXPECT_THAT(f->return_value(), m::Select(m::UGe(m::Param("x"), m::Literal(3)),
                                           /*cases=*/
                                           {m::Literal(zero_value)},
                                           /*default_value=*/
                                           m::Literal(default_value)));
}

TEST_P(SelectSimplificationPassTest, OneBitMuxSel) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(s: bits[1], a: bits[1]) -> bits[1] {
       ret sel.3: bits[1] = sel(s, cases=[s, a])
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->return_value()->op(), Op::kSel);

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Or(m::And(m::Param("s"), m::Param("a")),
                    m::And(m::Not(m::Param("s")), m::Param("s"))));
}

TEST_P(SelectSimplificationPassTest, OneBitMuxPrioritySel) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(s: bits[1], a: bits[1]) -> bits[1] {
       ret priority_sel.3: bits[1] = priority_sel(s, cases=[s], default=a)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->return_value()->op(), Op::kPrioritySel);

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Or(m::And(m::Param("s"), m::Param("s")),
                    m::And(m::Not(m::Param("s")), m::Param("a"))));
}

TEST_P(SelectSimplificationPassTest, OneBitMuxOneHotSel) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(s: bits[1], a: bits[1]) -> bits[1] {
       ret one_hot_sel.3: bits[1] = one_hot_sel(s, cases=[a])
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->return_value()->op(), Op::kOneHotSel);

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::And(m::Param("s"), m::Param("a")));
}

TEST_P(SelectSimplificationPassTest, SelSqueezing) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(s: bits[2]) -> bits[3] {
  literal.1: bits[3] = literal(value=0b010)
  literal.2: bits[3] = literal(value=0b000)
  ret sel.3: bits[3] = sel(s, cases=[literal.1, literal.2], default=literal.1)
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Literal("bits[1]:0"),
                        m::Select(m::Param("s"),
                                  /*cases=*/{m::BitSlice(), m::BitSlice()},
                                  /*default_value=*/m::BitSlice()),
                        m::Literal("bits[1]:0")));
}

TEST_P(SelectSimplificationPassTest, OneHotSelSqueezing) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(s: bits[3], x: bits[8]) -> bits[8] {
  literal.1: bits[8] = literal(value=0b01011001)
  literal.2: bits[8] = literal(value=0b01100101)
  ret one_hot_sel.3: bits[8] = one_hot_sel(s, cases=[x, literal.1, literal.2])
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  // Should be decomposed into a concat of three OneHotSelects. The first and
  // last should select among two cases. The middle should select among three
  // cases.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(
          m::OneHotSelect(m::Param("s"),
                          /*cases=*/{m::BitSlice(/*start=*/6, /*width=*/2),
                                     m::BitSlice(/*start=*/6, /*width=*/2),
                                     m::BitSlice(/*start=*/6, /*width=*/2)}),
          m::OneHotSelect(m::Param("s"),
                          /*cases=*/{m::BitSlice(/*start=*/2, /*width=*/4),
                                     m::BitSlice(/*start=*/2, /*width=*/4),
                                     m::BitSlice(/*start=*/2, /*width=*/4)}),
          m::OneHotSelect(m::Param("s"),
                          /*cases=*/{m::BitSlice(/*start=*/0, /*width=*/2),
                                     m::BitSlice(/*start=*/0, /*width=*/2),
                                     m::BitSlice(/*start=*/0, /*width=*/2)})));
}

TEST_P(SelectSimplificationPassTest, OneHotSelectCommoning) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(s: bits[4], x: bits[3], y: bits[3]) -> bits[3] {
  ret one_hot_sel.2: bits[3] = one_hot_sel(s, cases=[x, y, x, y])
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::OneHotSelect(m::Concat(m::Or(m::BitSlice(/*start=*/1, /*width=*/1),
                                      m::BitSlice(/*start=*/3, /*width=*/1)),
                                m::Or(m::BitSlice(/*start=*/0, /*width=*/1),
                                      m::BitSlice(/*start=*/2, /*width=*/1))),
                      /*cases=*/{m::Param("x"), m::Param("y")}));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectCommoning) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(s: bits[6], x: bits[3], y: bits[3], z: bits[3]) -> bits[3] {
  ret priority_sel.2: bits[3] = priority_sel(s, cases=[x, y, y, y, z, z], default=z)
}
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(
                  m::Concat(m::OrReduce(m::BitSlice(/*start=*/4, /*width=*/2)),
                            m::OrReduce(m::BitSlice(/*start=*/1, /*width=*/3)),
                            m::BitSlice(/*start=*/0, /*width=*/1)),
                  /*cases=*/{m::Param("x"), m::Param("y"), m::Param("z")},
                  /*default_value=*/m::Param("z")));
}

TEST_F(IrTestBase, SimplifyPrioritySelectDuplicateCases_Adjacent) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue s = fb.Param("s", p->GetBitsType(3));
  BValue prio = fb.PrioritySelect(s, {b, b, a}, a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(prio));
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_THAT(
      SimplifyPrioritySelectDuplicateCases(prio.node()->As<PrioritySelect>()),
      IsOkAndHolds(m::PrioritySelect(
          m::Concat(m::BitSlice(m::Param("s"), /*start=*/2, /*width=*/1),
                    m::OrReduce(m::BitSlice(m::Param("s"), /*start=*/0,
                                            /*width=*/2))),
          /*cases=*/{m::Param("b"), m::Param("a")},
          /*default_value=*/m::Param("a"))));
}

TEST_P(SelectSimplificationPassTest, OneHotSelectWithLiteralZeroArms) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[6], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       literal.2: bits[32] = literal(value=0)
       literal.3: bits[32] = literal(value=0)
       ret one_hot_sel.4: bits[32] = one_hot_sel(p, cases=[literal.1, x, y, literal.2, literal.3, z])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::OneHotSelect(m::Concat(),
                      /*cases=*/{m::Param("x"), m::Param("y"), m::Param("z")}));
}

TEST_P(SelectSimplificationPassTest,
       OneHotSelectWithLiteralZeroArmAndZeroSelectorBits) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[5], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       zero0: bits[32] = literal(value=0)
       zero1: bits[32] = literal(value=0)
       mask: bits[5] = literal(value=0b10111)
       masked_p: bits[5] = and(p, mask)
       ret one_hot_sel.4: bits[32] = one_hot_sel(masked_p, cases=[zero0, x, zero1, y, z])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::OneHotSelect(m::Concat(),
                              /*cases=*/{m::Param("x"), m::Param("z")}));
}

TEST_P(SelectSimplificationPassTest,
       PrioritySelectWithLiteralZeroArmsAndZeroSelectorBits) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[6], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       zero: bits[32] = literal(value=0)
       mask: bits[6] = literal(value=0b110111)
       masked_p: bits[6] = and(p, mask)
       ret result: bits[32] = priority_sel(masked_p, cases=[zero, x, zero, y, z, zero], default=zero)
     }
  )",
                                                       p.get()));
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(
                  m::Concat(),
                  /*cases=*/
                  {m::Literal(0), m::Param("x"), m::Literal(0), m::Param("z")},
                  /*default_value=*/m::Literal(0)));
}

TEST_P(SelectSimplificationPassTest, OneHotSelectWithOnlyLiteralZeroArms) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[3]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       literal.2: bits[32] = literal(value=0)
       literal.3: bits[32] = literal(value=0)
       ret one_hot_sel.4: bits[32] = one_hot_sel(p, cases=[literal.1, literal.2, literal.3])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal("bits[32]:0"));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithOnlyLiteralZeroArms) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[3]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       literal.2: bits[32] = literal(value=0)
       literal.3: bits[32] = literal(value=0)
       literal.4: bits[32] = literal(value=0)
       ret result: bits[32] = priority_sel(p, cases=[literal.1, literal.2, literal.3], default=literal.4)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal("bits[32]:0"));
}

TEST_P(SelectSimplificationPassTest,
       OneHotSelectWithOnlyLiteralZeroArmsAndZeroSelectorBits) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[5], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       zero0: bits[32] = literal(value=0)
       zero1: bits[32] = literal(value=0)
       mask: bits[5] = literal(value=0b00101)
       masked_p: bits[5] = and(p, mask)
       ret one_hot_sel.4: bits[32] = one_hot_sel(masked_p, cases=[zero0, x, zero1, y, z])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal("bits[32]:0"));
}

TEST_P(SelectSimplificationPassTest,
       PrioritySelectWithOnlyLiteralZeroArmsAndZeroSelectorBits) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[5], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       zero0: bits[32] = literal(value=0)
       zero1: bits[32] = literal(value=0)
       zero2: bits[32] = literal(value=0)
       mask: bits[5] = literal(value=0b00101)
       masked_p: bits[5] = and(p, mask)
       ret result: bits[32] = priority_sel(masked_p, cases=[zero0, x, zero1, y, z], default=zero2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal("bits[32]:0"));
}

TEST_P(SelectSimplificationPassTest, SelectWithOnlyNonzeroCaseZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[1], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret sel.2: bits[32] = sel(p, cases=[x, literal.1])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"), m::SignExt(m::Not(m::Param("p")))));
}

TEST_P(SelectSimplificationPassTest, SelectWithOnlyNonzeroCaseOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[1], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret sel.2: bits[32] = sel(p, cases=[literal.1, x])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"), m::SignExt(m::Param("p"))));
}

TEST_P(SelectSimplificationPassTest, LargerSelectWithOnlyNonzeroCaseZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret sel.2: bits[32] = sel(p, cases=[x, literal.1, literal.1, literal.1])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::And(m::Param("x"), m::SignExt(m::Eq(m::Param("p"), m::Literal(0)))));
}

TEST_P(SelectSimplificationPassTest, LargerSelectWithOnlyNonzeroCaseTwo) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret sel.2: bits[32] = sel(p, cases=[literal.1, literal.1, x, literal.1])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::And(m::Param("x"), m::SignExt(m::Eq(m::Param("p"), m::Literal(2)))));
}

TEST_P(SelectSimplificationPassTest, LargerSelectWithOnlyNonzeroCaseDefault) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret sel.2: bits[32] = sel(p, cases=[literal.1, literal.1], default=x)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::And(m::Param("x"), m::SignExt(m::UGe(m::Param("p"), m::Literal(2)))));
}

TEST_P(SelectSimplificationPassTest, OneHotSelectWithOnlyNonzeroCaseZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret one_hot_sel.2: bits[32] = one_hot_sel(p, cases=[x, literal.1])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"),
                     m::SignExt(m::BitSlice(m::Param("p"), /*start=*/Eq(0),
                                            /*width=*/Eq(1)))));
}

TEST_P(SelectSimplificationPassTest, OneHotSelectWithOnlyNonzeroCaseOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       ret one_hot_sel.2: bits[32] = one_hot_sel(p, cases=[literal.1, x])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"),
                     m::SignExt(m::BitSlice(m::Param("p"), /*start=*/Eq(1),
                                            /*width=*/Eq(1)))));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithOnlyNonzeroCaseZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       literal.2: bits[32] = literal(value=0)
       ret priority_sel.3: bits[32] = priority_sel(p, cases=[x, literal.1], default=literal.2)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"),
                     m::SignExt(m::BitSlice(m::Param("p"), /*start=*/Eq(0),
                                            /*width=*/Eq(1)))));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithOnlyNonzeroCaseOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       literal.2: bits[32] = literal(value=0)
       ret priority_sel.3: bits[32] = priority_sel(p, cases=[literal.1, x], default=literal.2)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"),
                     m::SignExt(m::Eq(m::Param("p"), m::Literal(0b10)))));
}

TEST_P(SelectSimplificationPassTest, PrioritySelectWithOnlyNonzeroCaseDefault) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32]) -> bits[32] {
       literal.1: bits[32] = literal(value=0)
       literal.2: bits[32] = literal(value=0)
       ret priority_sel.3: bits[32] = priority_sel(p, cases=[literal.1, literal.2], default=x)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"),
                     m::SignExt(m::Eq(m::Param("p"), m::Literal(0b00)))));
}

TEST_P(SelectSimplificationPassTest, TwoWayOneHotSelectWhichIsNotOneHot) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32]) -> bits[32] {
       ret one_hot_sel.1: bits[32] = one_hot_sel(p, cases=[x, y])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, LsbOneHotFeedingOneHotSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       one_hot.1: bits[3] = one_hot(p, lsb_prio=true)
       ret one_hot_sel.2: bits[32] = one_hot_sel(one_hot.1, cases=[x, y, z])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Param("p"),
                                /*cases=*/{m::Param("x"), m::Param("y")},
                                /*default_value=*/m::Param("z")));
}

TEST_P(SelectSimplificationPassTest,
       LsbOneHotFeedingOneHotSelectWithMultipleUses) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       one_hot.1: bits[3] = one_hot(p, lsb_prio=true)
       sign_ext.2: bits[32] = sign_ext(one_hot.1, new_bit_count=32)
       xor.3: bits[32] = xor(sign_ext.2, z)
       ret one_hot_sel.4: bits[32] = one_hot_sel(one_hot.1, cases=[x, y, xor.3])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, LsbOneHotFeedingMultipleOneHotSelects) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> (bits[32], bits[32]) {
       one_hot.1: bits[3] = one_hot(p, lsb_prio=true)
       one_hot_sel.2: bits[32] = one_hot_sel(one_hot.1, cases=[x, y, z])
       one_hot_sel.3: bits[32] = one_hot_sel(one_hot.1, cases=[y, z, x])
       ret tuple.4: (bits[32], bits[32]) = tuple(one_hot_sel.2, one_hot_sel.3)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::PrioritySelect(m::Param("p"),
                                 /*cases=*/{m::Param("x"), m::Param("y")},
                                 /*default_value=*/m::Param("z")),
               m::PrioritySelect(m::Param("p"),
                                 /*cases=*/{m::Param("y"), m::Param("z")},
                                 /*default_value=*/m::Param("x"))));
}

TEST_P(SelectSimplificationPassTest, MsbOneHotFeedingOneHotSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       one_hot.1: bits[3] = one_hot(p, lsb_prio=false)
       ret one_hot_sel.2: bits[32] = one_hot_sel(one_hot.1, cases=[x, y, z])
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Reverse(m::Param("p")),
                                /*cases=*/{m::Param("y"), m::Param("x")},
                                /*default_value=*/m::Param("z")));
}

TEST_P(SelectSimplificationPassTest,
       MsbOneHotFeedingOneHotSelectWithMultipleUses) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
       one_hot.1: bits[3] = one_hot(p, lsb_prio=false)
       sign_ext.2: bits[32] = sign_ext(one_hot.1, new_bit_count=32)
       xor.3: bits[32] = xor(sign_ext.2, z)
       ret one_hot_sel.4: bits[32] = one_hot_sel(one_hot.1, cases=[x, y, xor.3])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, MsbOneHotFeedingMultipleOneHotSelects) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> (bits[32], bits[32]) {
       one_hot.1: bits[3] = one_hot(p, lsb_prio=false)
       one_hot_sel.2: bits[32] = one_hot_sel(one_hot.1, cases=[x, y, z])
       one_hot_sel.3: bits[32] = one_hot_sel(one_hot.1, cases=[y, z, x])
       ret tuple.4: (bits[32], bits[32]) = tuple(one_hot_sel.2, one_hot_sel.3)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::PrioritySelect(m::Reverse(m::Param("p")),
                                 /*cases=*/{m::Param("y"), m::Param("x")},
                                 /*default_value=*/m::Param("z")),
               m::PrioritySelect(m::Reverse(m::Param("p")),
                                 /*cases=*/{m::Param("z"), m::Param("y")},
                                 /*default_value=*/m::Param("x"))));
}

TEST_P(SelectSimplificationPassTest, OneBitOneHot) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[1]) -> bits[2] {
       ret one_hot.1: bits[2] = one_hot(p, lsb_prio=true)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Not(m::Param("p")), m::Param("p")));
}

TEST_P(SelectSimplificationPassTest, SplittableOneHotSelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[3], x: bits[8], y: bits[4]) -> bits[8] {
       literal.1: bits[4] = literal(value=0b1001)
       literal.2: bits[4] = literal(value=0b1000)
       bit_slice.3: bits[2] = bit_slice(x, start=0, width=2)
       concat.4: bits[8] = concat(literal.1, bit_slice.3, bit_slice.3)
       concat.5: bits[8] = concat(literal.2, y)
       ret result: bits[8] = one_hot_sel(p, cases=[concat.4, concat.5, x])
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  // Should be split into a concat of three OneHotSelects. The first and
  // last should select among two cases. The middle should select among three
  // cases.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(
          m::OneHotSelect(m::Param("p"),
                          /*cases=*/{m::BitSlice(/*start=*/5, /*width=*/3),
                                     m::BitSlice(/*start=*/5, /*width=*/3),
                                     m::BitSlice(/*start=*/5, /*width=*/3)}),
          m::OneHotSelect(m::Param("p"),
                          /*cases=*/{m::BitSlice(/*start=*/2, /*width=*/3),
                                     m::BitSlice(/*start=*/2, /*width=*/3),
                                     m::BitSlice(/*start=*/2, /*width=*/3)}),
          m::OneHotSelect(m::Param("p"),
                          /*cases=*/{m::BitSlice(/*start=*/0, /*width=*/2),
                                     m::BitSlice(/*start=*/0, /*width=*/2),
                                     m::BitSlice(/*start=*/0, /*width=*/2)})));
}

TEST_P(SelectSimplificationPassTest, SplittablePrioritySelect) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(p: bits[2], x: bits[8], y: bits[4]) -> bits[8] {
       literal.1: bits[4] = literal(value=0b1001)
       literal.2: bits[4] = literal(value=0b1000)
       bit_slice.3: bits[2] = bit_slice(x, start=0, width=2)
       concat.4: bits[8] = concat(literal.1, bit_slice.3, bit_slice.3)
       concat.5: bits[8] = concat(literal.2, y)
       ret result: bits[8] = priority_sel(p, cases=[concat.4, concat.5], default=x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  // Should be split into a concat of three PrioritySelects. The first and
  // last should select among two cases. The middle should select among three
  // cases.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::PrioritySelect(m::Param("p"),
                                  /*cases=*/
                                  {m::BitSlice(/*start=*/5, /*width=*/3),
                                   m::BitSlice(/*start=*/5, /*width=*/3)},
                                  /*default_value=*/
                                  m::BitSlice(/*start=*/5, /*width=*/3)),
                m::PrioritySelect(
                    m::Param("p"),
                    /*cases=*/
                    {m::BitSlice(/*start=*/2, /*width=*/3),
                     m::BitSlice(/*start=*/2, /*width=*/3)},
                    /*default_value=*/m::BitSlice(/*start=*/2, /*width=*/3)),
                m::PrioritySelect(
                    m::Param("p"),
                    /*cases=*/
                    {m::BitSlice(/*start=*/0, /*width=*/2),
                     m::BitSlice(/*start=*/0, /*width=*/2)},
                    /*default_value=*/m::BitSlice(/*start=*/0, /*width=*/2))));
}

TEST_P(SelectSimplificationPassTest, SelectsWithCommonCase0) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u1 = p->GetBitsType(1);
  BValue x = fb.Param("x", u32);
  BValue sel1 = fb.Select(fb.Param("p1", u1), {x, fb.Param("y", u32)});
  fb.Select(fb.Param("p0", u1), {x, sel1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Nand(m::Param("p0"), m::Param("p1")),
                        {m::Param("y"), m::Param("x")}));
}

TEST_P(SelectSimplificationPassTest, SelectsWithCommonCase1) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u1 = p->GetBitsType(1);
  BValue x = fb.Param("x", u32);
  BValue sel1 = fb.Select(fb.Param("p1", u1), {x, fb.Param("y", u32)});
  fb.Select(fb.Param("p0", u1), {sel1, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Or(m::Param("p0"), m::Not(m::Param("p1"))),
                        {m::Param("y"), m::Param("x")}));
}

TEST_P(SelectSimplificationPassTest, SelectsWithCommonCase2) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u1 = p->GetBitsType(1);
  BValue x = fb.Param("x", u32);
  BValue sel1 = fb.Select(fb.Param("p1", u1), {fb.Param("y", u32), x});
  fb.Select(fb.Param("p0", u1), {x, sel1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Or(m::Not(m::Param("p0")), m::Param("p1")),
                        {m::Param("y"), m::Param("x")}));
}

TEST_P(SelectSimplificationPassTest, SelectsWithCommonCase3) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u1 = p->GetBitsType(1);
  BValue x = fb.Param("x", u32);
  BValue sel1 = fb.Select(fb.Param("p1", u1), {fb.Param("y", u32), x});
  fb.Select(fb.Param("p0", u1), {sel1, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Or(m::Param("p0"), m::Param("p1")),
                        {m::Param("y"), m::Param("x")}));
}

// Performs the following:
//
//  fn f(x: bool) {
//    one_hot(1 ++ x, lsb_prio)
//  }
//
// Which can simplify to: if x { 0b001 } else { 0b010 }
TEST_P(SelectSimplificationPassTest, OneHotWithSingleUnknownBit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue x = fb.Param("x", u1);
  BValue concat = fb.Concat({fb.Literal(UBits(1, 1)), x});
  BValue one_hot = fb.OneHot(concat, LsbOrMsb::kLsb);
  (void)one_hot;  // retval
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  // Note: this doesn't simplify the concat/slice but if it did the selector
  // would be 'x'.
  EXPECT_THAT(
      f->return_value(),
      m::Select(
          m::BitSlice(m::Concat(m::Literal("bits[1]:1"), m::Param("x")), 0, 1),
          {m::Literal("bits[3]:0b010"), m::Literal("bits[3]:0b001")}));
}

TEST_P(SelectSimplificationPassTest, ReorderableAffineSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue selector = fb.Subtract(fb.Literal(UBits(2, 2)), fb.Param("p1", u2));
  fb.Select(selector, {fb.Param("a", u32), fb.Param("b", u32),
                       fb.Param("c", u32), fb.Param("d", u32)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("p1"), {m::Param("c"), m::Param("b"),
                                         m::Param("a"), m::Param("d")}));
}

TEST_P(SelectSimplificationPassTest, ReorderableSelectWithOperandReuse) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue p1 = fb.Param("p1", u2);
  BValue selector = fb.UMul(p1, p1);
  fb.Select(selector, {fb.Param("a", u32), fb.Param("b", u32),
                       fb.Param("c", u32), fb.Param("d", u32)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("p1"), {m::Param("a"), m::Param("b"),
                                         m::Param("a"), m::Param("b")}));
}

TEST_P(SelectSimplificationPassTest, UnchangedBitsSelSqueeze) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue high = fb.Param("high", p->GetBitsType(10));
  BValue left_a = fb.Param("left_a", p->GetBitsType(10));
  BValue right_a = fb.Param("right_a", p->GetBitsType(10));
  BValue mid = fb.Param("mid", p->GetBitsType(10));
  BValue left_b = fb.Param("left_b", p->GetBitsType(10));
  BValue right_b = fb.Param("right_b", p->GetBitsType(10));
  BValue low = fb.Param("low", p->GetBitsType(10));
  BValue left_concat =
      fb.Concat({high, left_a, mid, left_b, low}, SourceInfo(), "left_concat");
  BValue right_concat = fb.Concat({high, right_a, mid, right_b, low},
                                  SourceInfo(), "right_concat");
  fb.Tuple({
      fb.Select(fb.Param("sel_selector", p->GetBitsType(1)),
                {left_concat, right_concat}, std::nullopt, SourceInfo(),
                "choose_sel"),
      fb.PrioritySelect(fb.Param("prio", p->GetBitsType(1)), {left_concat},
                        right_concat, SourceInfo(), "choose_prio"),
      fb.OneHotSelect(fb.OneHot(fb.Param("ohs_selector", p->GetBitsType(1)),
                                LsbOrMsb::kLsb),
                      {left_concat, right_concat}, SourceInfo(), "choose_ohs"),
  });
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  ASSERT_THAT(
      f->return_value(),
      m::Tuple(m::Concat(high.node(), m::TupleIndex(m::Select(), 1), mid.node(),
                         m::TupleIndex(m::Select(), 0), low.node()),
               m::Concat(high.node(), m::TupleIndex(m::PrioritySelect(), 1),
                         mid.node(), m::TupleIndex(m::PrioritySelect(), 0),
                         low.node()),
               m::Concat(high.node(), m::TupleIndex(m::OneHotSelect(), 1),
                         mid.node(), m::TupleIndex(m::OneHotSelect(), 0),
                         low.node())));
  EXPECT_EQ(f->return_value()->operand(0)->operand(1)->operand(
                0),  // first tuple-index
            f->return_value()->operand(0)->operand(3)->operand(
                0));  // second tuple-index
  EXPECT_EQ(f->return_value()->operand(1)->operand(1)->operand(
                0),  // first tuple-index
            f->return_value()->operand(1)->operand(3)->operand(
                0));  // second tuple-index
  EXPECT_EQ(f->return_value()->operand(2)->operand(1)->operand(
                0),  // first tuple-index
            f->return_value()->operand(2)->operand(3)->operand(
                0));  // second tuple-index
}

TEST_P(SelectSimplificationPassTest, NarrowWithRangeAnalysis) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue inp = fb.Param("inp", u1);
  // exp is [[-1], [0]]
  BValue exp = fb.SignExtend(inp, 32);
  BValue s1 = fb.Select(fb.Param("a", u1), exp, fb.Literal(UBits(1, 32)));
  BValue s2 = fb.Select(fb.Param("b", u1), s1, fb.Literal(UBits(2, 32)));
  BValue s3 = fb.Select(fb.Param("c", u1), s2, fb.Literal(UBits(3, 32)));
  fb.Select(fb.Param("d", u1), s3, fb.Literal(UBits(3, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  if (GetParam() == AnalysisType::kTernary) {
    ASSERT_THAT(Run(f), IsOkAndHolds(false));
    return;
  }
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  // NB other passes need to do a lot of cleanup to get rid of chained
  // '(bit-slice (sign-ext ...))'. Just do a basic check for the first level.
  EXPECT_THAT(f->return_value(),
              m::SignExt(m::Select(m::Param("d"),
                                   {m::BitSlice(m::Literal()),
                                    m::BitSlice(m::SignExt(m::Select()))})));
}

// Regression test for https://github.com/google/xls/issues/2673; checks that we
// work correctly (and don't crash) when processing a single-bit select with a
// default value. (This is usually canonicalized to two cases first, but we
// can handle it correctly either way... and with enough other noise in the
// program, it isn't always canonicalized.)
TEST_P(SelectSimplificationPassTest, SingleBitSelectWithDefaultRegression) {
  const std::string program = R"(
fn FuzzTest(p0: bits[1] id=1, p6: bits[64] id=12) -> bits[1] {
  literal.6: bits[1] = literal(value=0, id=6)
  eq.7: bits[1] = eq(p0, literal.6, id=7)
  concat.8: bits[1] = concat(eq.7, id=8)
  not.28: bits[1] = not(p0, id=28)
  literal.4: bits[1] = literal(value=0, id=4)
  not.32: bits[1] = not(concat.8, id=32)
  literal.2: bits[1] = literal(value=0, id=2)
  literal.13: bits[64] = literal(value=0, id=13)
  literal.14: bits[64] = literal(value=0, id=14)
  and.27: bits[1] = and(p0, p0, id=27)
  and.29: bits[1] = and(not.28, literal.4, id=29)
  and.31: bits[1] = and(concat.8, literal.6, id=31)
  and.33: bits[1] = and(not.32, p0, id=33)
  nand.3: bits[1] = nand(literal.2, id=3)
  sel.5: bits[1] = sel(p0, cases=[literal.4], default=p0, id=5)
  priority_sel.9: bits[1] = priority_sel(concat.8, cases=[literal.6], default=p0, id=9)
  zero_ext.10: bits[1] = zero_ext(p0, new_bit_count=1, id=10)
  sgt.11: bits[1] = sgt(p0, p0, id=11)
  priority_sel.15: bits[64] = priority_sel(p0, cases=[literal.13], default=literal.14, id=15)
  or.30: bits[1] = or(and.27, and.29, id=30)
  or.34: bits[1] = or(and.31, and.33, id=34)
  literal.35: bits[64] = literal(value=0, id=35)
  ret or_reduce.16: bits[1] = or_reduce(p0, id=16)
})";

  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));

  solvers::ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(f), IsOk());
}

// sel(ugt, [sel(ult, [eq_result, ult_result]), ugt_result]) becomes
// sel(ugt, [sel(eq, [ult_result, eq_result]), ugt_result])
TEST_P(SelectSimplificationPassTest, NormalThreeWayCompareWithSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue ugt_result = fb.Param("ugt_result", u32);
  BValue ult_result = fb.Param("ult_result", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ugt = fb.UGt(a, b);
  BValue ult = fb.ULt(a, b);
  BValue sub_select = fb.Select(ult, {eq_result, ult_result});
  fb.Select(ugt, {sub_select, ugt_result});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::UGt(m::Param("a"), m::Param("b")),
                {m::Select(m::Eq(m::Param("a"), m::Param("b")),
                           {m::Param("ult_result"), m::Param("eq_result")}),
                 m::Param("ugt_result")}));
}

// If the compare nodes are the same and the compare uses the same lhs and rhs,
// we should not do the three way compare optimization.
TEST_P(SelectSimplificationPassTest, ThreeWayCompareWithSameCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue ugt_result_1 = fb.Param("ugt_result_1", u32);
  BValue ugt_result_2 = fb.Param("ugt_result_2", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ugt = fb.UGt(a, a);
  BValue sub_select = fb.Select(ugt, {eq_result, ugt_result_2});
  fb.Select(ugt, {sub_select, ugt_result_1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::UGt(m::Param("a"), m::Param("a")),
                        {m::Param("eq_result"), m::Param("ugt_result_1")}));
}

// sel(ugt_1, [sel(ugt_2, [eq_result, ugt_2_result]), ugt_1_result]) becomes
// sel(ugt_1, [sel(eq, [ugt_2_result, eq_result]), ugt_1_result])
TEST_P(SelectSimplificationPassTest,
       NormalThreeWayCompareWithSelectAndSameCompareOps) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue ugt_1_result = fb.Param("ugt_1_result", u32);
  BValue ugt_2_result = fb.Param("ugt_2_result", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ugt_1 = fb.UGt(b, a);
  BValue ugt_2 = fb.UGt(a, b);
  BValue sub_select = fb.Select(ugt_2, {eq_result, ugt_2_result});
  fb.Select(ugt_1, {sub_select, ugt_1_result});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::UGt(m::Param("b"), m::Param("a")),
                {m::Select(m::Eq(m::Param("a"), m::Param("b")),
                           {m::Param("ugt_2_result"), m::Param("eq_result")}),
                 m::Param("ugt_1_result")}));
}

// sel(ule, [ugt_result, sel(uge, [ult_result, eq_result])) becomes
// sel(ule, [ugt_result, sel(eq, [ult_result, eq_result])])
TEST_P(SelectSimplificationPassTest,
       ThreeWayCompareWithSelectAndInversedCompareOps) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue ugt_result = fb.Param("ugt_result", u32);
  BValue ult_result = fb.Param("ult_result", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ule = fb.ULe(a, b);
  BValue uge = fb.UGe(a, b);
  BValue sub_select = fb.Select(uge, {ult_result, eq_result});
  fb.Select(ule, {ugt_result, sub_select});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::ULe(m::Param("a"), m::Param("b")),
                {m::Param("ugt_result"),
                 m::Select(m::Eq(m::Param("a"), m::Param("b")),
                           {m::Param("ult_result"), m::Param("eq_result")})}));
}

// priority_sel(concat(ugt, ult), [ult_result, ugt_result], eq_result) becomes
// priority_sel(concat(ugt, eq), [eq_result, ugt_result], ult_result)
TEST_P(SelectSimplificationPassTest, ThreeWayCompareWithSinglePrioritySelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue ugt_result = fb.Param("ugt_result", u32);
  BValue ult_result = fb.Param("ult_result", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ugt = fb.UGt(a, b);
  BValue ult = fb.ULt(a, b);
  BValue concat = fb.Concat({ugt, ult});
  fb.PrioritySelect(concat, {ult_result, ugt_result}, eq_result);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Concat(m::UGt(m::Param("a"), m::Param("b")),
                                          m::Eq(m::Param("a"), m::Param("b"))),
                                {m::Param("eq_result"), m::Param("ugt_result")},
                                m::Param("ult_result")));
}

// priority_sel(ugt, [ugt_result], priority_sel(ult, [ult_result], eq_result))
// becomes
// priority_sel(ugt, [ugt_result], priority_sel(eq, [eq_result], ult_result))
TEST_P(SelectSimplificationPassTest, ThreeWayCompareWithNestedPrioritySelects) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue ugt_result = fb.Param("ugt_result", u32);
  BValue ult_result = fb.Param("ult_result", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ugt = fb.UGt(a, b);
  BValue ult = fb.ULt(a, b);
  BValue sub_select = fb.PrioritySelect(ult, {ult_result}, eq_result);
  fb.PrioritySelect(ugt, {ugt_result}, sub_select);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::UGt(m::Param("a"), m::Param("b")), {m::Param("ugt_result")},
          m::PrioritySelect(m::Eq(m::Param("a"), m::Param("b")),
                            {m::Param("eq_result")}, m::Param("ult_result"))));
}

// priority_sel(ule, [priority_sel(uge, [eq_result], ult_result)], ugt_result)
// becomes
// priority_sel(ule, [priority_sel(eq, [eq_result], ult_result)], ugt_result)
TEST_P(SelectSimplificationPassTest,
       ThreeWayCompareWithNestedAndInversedPrioritySelects) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue ugt_result = fb.Param("ugt_result", u32);
  BValue ult_result = fb.Param("ult_result", u32);
  BValue eq_result = fb.Param("eq_result", u32);
  BValue ule = fb.ULe(a, b);
  BValue uge = fb.UGe(a, b);
  BValue sub_select = fb.PrioritySelect(uge, {eq_result}, ult_result);
  fb.PrioritySelect(ule, {sub_select}, ugt_result);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::ULe(m::Param("a"), m::Param("b")),
          {m::PrioritySelect(m::Eq(m::Param("a"), m::Param("b")),
                             {m::Param("eq_result")}, m::Param("ult_result"))},
          m::Param("ugt_result")));
}

TEST_P(SelectSimplificationPassTest, PredicatedStateReadFeedSelector) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BStateElement state_element1 = pb.StateElement("state1", Value(UBits(0, 1)),
                                                 /*non_synthesizable=*/false);
  BStateElement state_element2 = pb.StateElement("state2", Value(UBits(0, 1)),
                                                 /*non_synthesizable=*/false);
  BReceiveChannel in1 = pb.AddInputChannel("in1", p->GetBitsType(32));
  BReceiveChannel in2 = pb.AddInputChannel("in2", p->GetBitsType(32));
  BValue sr1 = pb.StateRead(state_element1);
  BValue sr2 = pb.StateRead(state_element2, sr1);
  BValue update = pb.BitSlice(
      pb.Select(sr2, {pb.ReceiveIf(in1, sr1), pb.ReceiveIf(in2, sr1)}), 0, 1);
  pb.Next(state_element1, sr1);
  pb.Next(state_element2, update, /*pred=*/sr1);
  pb.Next(state_element2, sr1, /*pred=*/pb.Not(sr1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  EXPECT_THAT(Run(proc), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest,
       SimplifyOneHotSelectConstantSelectorZeroActiveTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* tuple_type = p->GetTupleType({p->GetBitsType(32), p->GetBitsType(32)});
  BValue selector = fb.Literal(UBits(0, 2));
  BValue t0 = fb.Param("t0", tuple_type);
  BValue t1 = fb.Param("t1", tuple_type);
  fb.OneHotSelect(selector, {t0, t1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(ZeroOfType(tuple_type)));
}

TEST_P(SelectSimplificationPassTest,
       SimplifyOneHotSelectConstantSelectorOneActiveArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* array_type = p->GetArrayType(3, p->GetBitsType(32));
  BValue selector = fb.Literal(UBits(2, 2));
  BValue a0 = fb.Param("a0", array_type);
  BValue a1 = fb.Param("a1", array_type);
  fb.OneHotSelect(selector, {a0, a1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("a1"));
}

TEST_P(SelectSimplificationPassTest, SimplifyOneHotSelectIdenticalCasesTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* tuple_type = p->GetTupleType({p->GetBitsType(32), p->GetBitsType(32)});
  BValue selector = fb.Param("selector", p->GetBitsType(2));
  BValue t0 = fb.Param("t0", tuple_type);
  fb.OneHotSelect(selector, {t0, t0});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Ne(m::Param("selector"), m::Literal(UBits(0, 2))),
                        {m::Literal(ZeroOfType(tuple_type)), m::Param("t0")}));
}

TEST_P(SelectSimplificationPassTest,
       SimplifyOneHotSelectConstantSelectorMultiActiveTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* tuple_type = p->GetTupleType({p->GetBitsType(32), p->GetBitsType(32)});
  BValue selector = fb.Literal(UBits(3, 2));  // Both bits active (11b)
  BValue t0 = fb.Param("t0", tuple_type);
  BValue t1 = fb.Param("t1", tuple_type);
  fb.OneHotSelect(selector, {t0, t1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Or(m::TupleIndex(m::Param("t0"), 0),
                             m::TupleIndex(m::Param("t1"), 0)),
                       m::Or(m::TupleIndex(m::Param("t0"), 1),
                             m::TupleIndex(m::Param("t1"), 1))));
}

TEST_P(SelectSimplificationPassTest, MixedSignednessThreeWayCompareSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue r_eq = fb.Param("r_eq", p->GetBitsType(8));
  BValue r_lt = fb.Param("r_lt", p->GetBitsType(8));
  BValue r_gt = fb.Param("r_gt", p->GetBitsType(8));
  BValue sgt = fb.SGt(a, b);
  BValue ult = fb.ULt(a, b);
  BValue inner = fb.Select(ult, {r_eq, r_lt});
  fb.Select(sgt, {inner, r_gt});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  // At a = 0xff (-1 signed, 255 unsigned), b = 0: sgt=0, ult=0 => r_eq.
  // Rewriting ult to eq would wrongly return r_lt.
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, MixedSignednessThreeWayCompareInversed) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue r_gt = fb.Param("r_gt", p->GetBitsType(8));
  BValue r_lt = fb.Param("r_lt", p->GetBitsType(8));
  BValue r_eq = fb.Param("r_eq", p->GetBitsType(8));
  BValue ule = fb.ULe(a, b);
  BValue sge = fb.SGe(a, b);
  BValue inner = fb.Select(sge, {r_lt, r_eq});
  fb.Select(ule, {r_gt, inner});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest,
       MixedSignednessThreeWayComparePrioritySelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue r_eq = fb.Param("r_eq", p->GetBitsType(8));
  BValue r_lt = fb.Param("r_lt", p->GetBitsType(8));
  BValue r_gt = fb.Param("r_gt", p->GetBitsType(8));
  BValue sgt = fb.SGt(a, b);
  BValue ult = fb.ULt(a, b);
  BValue sel = fb.Concat({sgt, ult});
  fb.PrioritySelect(sel, {r_lt, r_gt}, r_eq);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest,
       ThreeWayCompareInversedPrioritySelectSharedSubSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue r_eq = fb.Param("r_eq", p->GetBitsType(8));
  BValue r_lt = fb.Param("r_lt", p->GetBitsType(8));
  BValue r_gt = fb.Param("r_gt", p->GetBitsType(8));
  BValue ule = fb.ULe(a, b);
  BValue uge = fb.UGe(a, b);
  BValue sub_sel = fb.PrioritySelect(uge, {r_eq}, r_lt);
  BValue outer = fb.PrioritySelect(ule, {sub_sel}, r_gt);
  // Keep `sub_sel` referenced by another user so it must not be replaced/cloned
  // by the three-way compare rewrite.
  fb.Tuple({outer, sub_sel});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, EmptyCasesSelectConstantSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Literal(UBits(0, 1));
  BValue d = fb.Param("d", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(d));
  XLS_ASSERT_OK_AND_ASSIGN(Select * sel,
                           f->MakeNode<Select>(SourceInfo(), s.node(),
                                               std::vector<Node*>{}, d.node()));
  XLS_ASSERT_OK(f->set_return_value(sel));
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("d"));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectDepth1CommonCaseWithSelectBaseOnCase0) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue sb = fb.Param("sb", u1);
  BValue p0 = fb.Param("p0", u1);
  BValue p1 = fb.Param("p1", u1);
  BValue a = fb.Param("a", u4);
  BValue b = fb.Param("b", u4);
  BValue v = fb.Param("v", u4);
  // Both case 0 (`base`) and case 1 (`inner`) are 2-way selects, and `inner`
  // shares `base`. Previously, checking `case(0)` with `else if` skipped
  // checking `case(1)`.
  BValue base = fb.Select(sb, {a, b});
  BValue inner = fb.Select(p1, {base, v});
  fb.Select(p0, {base, inner});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Nand(m::Param("p0"), m::Param("p1")),
                        {m::Param("v"), base.node()}));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectSameSelectorPrefersInPlaceCollapse) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue p0 = fb.Param("p0", u1);
  BValue v = fb.Param("v", u4);
  BValue a = fb.Param("a", u4);
  // Same-selector collapse should run before depth-1 common-case folding so no
  // redundant `Or(p0, p0)` selector is created.
  BValue inner = fb.Select(p0, {v, a});
  fb.Select(p0, {inner, a});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("p0"), {m::Param("v"), m::Param("a")}));
  EXPECT_THAT(f->nodes(), Contains(m::Or()).Times(0));
}

TEST_P(BinarySelectParallelPolarityTest, EqualLeafDiamondMergesSelectors) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue base = fb.Param("base", u4);
  BValue v = fb.Param("v", u4);
  BValue on_true =
      true_base_in_c1() ? fb.Select(a, {v, base}) : fb.Select(a, {base, v});
  BValue on_false =
      false_base_in_c1() ? fb.Select(b, {v, base}) : fb.Select(b, {base, v});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  if (true_base_in_c1()) {
    EXPECT_THAT(f->return_value(),
                m::Select(m::Select(), {m::Param("v"), m::Param("base")}));
  } else {
    EXPECT_THAT(f->return_value(),
                m::Select(m::Select(), {m::Param("base"), m::Param("v")}));
  }
  EXPECT_THAT(f->nodes(), Contains(m::Not()).Times(
                              true_base_in_c1() == false_base_in_c1() ? 0 : 1));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelEqualLeafSameSelectorReusesArm) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue a = fb.Param("a", u1);
  BValue base = fb.Param("base", u4);
  BValue v = fb.Param("v", u4);
  BValue on_true = fb.Select(a, {v, base});
  BValue on_false = fb.Select(a, {v, base});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  const int64_t nodes_before = f->node_count();
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(f->return_value(), on_true.node());
  EXPECT_EQ(f->node_count(), nodes_before);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelEqualLeafNestedSelectorDiamond) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue p0 = fb.Param("p0", u1);
  BValue p1 = fb.Param("p1", u1);
  BValue s_base = fb.Param("s_base", u1);
  BValue s_val = fb.Param("s_val", u1);
  BValue base = fb.Param("base", u4);
  BValue v = fb.Param("v", u4);
  BValue a_sel = fb.Select(p0, {s_base, s_val});
  BValue b_sel = fb.Select(p1, {s_base, s_val});
  BValue on_true = fb.Select(a_sel, {base, v});
  BValue on_false = fb.Select(b_sel, {base, v});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  XLS_ASSERT_OK(RunDce(f));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  XLS_ASSERT_OK(RunDce(f));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Select(m::Select(m::Param("cond"),
                                            {m::Param("p1"), m::Param("p0")}),
                                  {m::Param("s_base"), m::Param("s_val")}),
                        {m::Param("base"), m::Param("v")}));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

int64_t CountSelectPathsToNode(const Node* root, const Node* target) {
  constexpr int64_t kCap = int64_t{1} << 30;
  absl::flat_hash_map<const Node*, int64_t> memo;
  auto dfs = [&](auto& self, const Node* cur) -> int64_t {
    if (cur == nullptr) {
      return 0;
    }
    if (cur == target) {
      return 1;
    }
    if (auto it = memo.find(cur); it != memo.end()) {
      return it->second;
    }
    int64_t total = 0;
    if (cur->Is<Select>()) {
      const Select* sel = cur->As<Select>();
      for (const Node* c : sel->cases()) {
        total = std::min(kCap, total + self(self, c));
      }
      if (sel->default_value().has_value()) {
        total = std::min(kCap, total + self(self, *sel->default_value()));
      }
    }
    memo.emplace(cur, total);
    return total;
  };
  return dfs(dfs, root);
}

int64_t CountTotalSelectLeafPaths(const Node* root) {
  constexpr int64_t kCap = int64_t{1} << 30;
  absl::flat_hash_map<const Node*, int64_t> memo;
  auto dfs = [&](auto& self, const Node* cur) -> int64_t {
    if (cur == nullptr || !cur->Is<Select>()) {
      return 1;
    }
    if (auto it = memo.find(cur); it != memo.end()) {
      return it->second;
    }
    int64_t total = 0;
    const Select* sel = cur->As<Select>();
    for (const Node* c : sel->cases()) {
      total = std::min(kCap, total + self(self, c));
    }
    if (sel->default_value().has_value()) {
      total = std::min(kCap, total + self(self, *sel->default_value()));
    }
    memo.emplace(cur, total);
    return total;
  };
  return dfs(dfs, root);
}

struct SpineFixture {
  BValue base;
  BValue spine_root;
  BValue outer;
};

SpineFixture BuildDepthNSpine(FunctionBuilder& fb, int64_t depth, Type* u1,
                              Type* u4) {
  BValue cond = fb.Param("cond", u1);
  BValue base = fb.Param("base", u4);
  BValue cur = base;
  for (int64_t i = 0; i < depth; ++i) {
    BValue pi = fb.Param(absl::StrCat("p", i), u1);
    BValue vi = fb.Param(absl::StrCat("v", i), u4);
    cur = fb.Select(pi, {cur, vi});
  }
  BValue outer = fb.Select(cond, {base, cur});
  return {.base = base, .spine_root = cur, .outer = outer};
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectMultiLevelMixedPolaritySpineOnTrueArm) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base = fb.Param("base", u4);
  BValue v0 = fb.Param("v0", u4);
  BValue v1 = fb.Param("v1", u4);
  BValue v2 = fb.Param("v2", u4);
  // Mixed spine polarities: c0, c1, c0.
  BValue s0 = fb.Select(fb.Param("p0", u1), {base, v0});
  BValue s1 = fb.Select(fb.Param("p1", u1), {v1, s0});
  BValue s2 = fb.Select(fb.Param("p2", u1), {s1, v2});
  fb.Select(cond, {base, s2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
  EXPECT_THAT(
      f->return_value(),
      m::Select(testing::_,
                {m::Select(testing::_, {m::Select(testing::_, {m::Param("base"),
                                                               m::Param("v0")}),
                                        m::Param("v1")}),
                 m::Param("v2")}));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectMultiLevelMixedPolaritySpineOnFalseArm) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base = fb.Param("base", u4);
  BValue v0 = fb.Param("v0", u4);
  BValue v1 = fb.Param("v1", u4);
  BValue v2 = fb.Param("v2", u4);
  // Mixed spine polarities: c0, c1, c0.
  BValue s0 = fb.Select(fb.Param("p0", u1), {base, v0});
  BValue s1 = fb.Select(fb.Param("p1", u1), {v1, s0});
  BValue s2 = fb.Select(fb.Param("p2", u1), {s1, v2});
  fb.Select(cond, {s2, base});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
  EXPECT_THAT(
      f->return_value(),
      m::Select(testing::_,
                {m::Select(testing::_, {m::Select(testing::_, {m::Param("base"),
                                                               m::Param("v0")}),
                                        m::Param("v1")}),
                 m::Param("v2")}));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectSpineBfsSkipsDeepUnrelatedSibling) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue p_root = fb.Param("p_root", u1);
  BValue p_spine = fb.Param("p_spine", u1);
  BValue base = fb.Param("base", u4);
  BValue leaf = fb.Param("leaf", u4);

  // Build a full depth-5 unrelated select tree (31 selects) on cases[0] using
  // distinct selectors and leaf params so it is not simplified away before the
  // outer select is visited. A budget-16 DFS descending cases[0] first would
  // starve before reaching the depth-2 spine on cases[1].
  int64_t node_id = 0;
  auto make_full_tree = [&](auto& self, int64_t depth) -> BValue {
    if (depth == 0) {
      return fb.Param(absl::StrCat("u", node_id++), u4);
    }
    BValue lo = self(self, depth - 1);
    BValue hi = self(self, depth - 1);
    return fb.Select(fb.Param(absl::StrCat("sp", node_id++), u1), {lo, hi});
  };
  BValue deep_unrelated = make_full_tree(make_full_tree, 5);
  BValue spine_arm = fb.Select(p_spine, {base, leaf});
  BValue spine_root = fb.Select(p_root, {deep_unrelated, spine_arm});
  fb.Select(cond, {base, spine_root});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
}

TEST_P(SelectSimplificationPassTest, BinarySelectSpineFoldsAtMaxDepth8) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  SpineFixture fix =
      BuildDepthNSpine(fb, /*depth=*/8, p->GetBitsType(1), p->GetBitsType(4));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), fix.base.node()), 1);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectSpineDoesNotFoldAboveMaxDepth8) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  SpineFixture fix =
      BuildDepthNSpine(fb, /*depth=*/9, p->GetBitsType(1), p->GetBitsType(4));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), fix.base.node()), 2);
}

TEST_P(SelectSimplificationPassTest, BinarySelectSpineRespectsVisitBudget) {
  // Visit-budget boundary: `base` at the rightmost leaf of a full depth-5 tree
  // (31 internal selects > budget 16) stays unfolded.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base = fb.Param("base", u4);
  int64_t node_id = 0;
  auto make_tree = [&](auto& self, int64_t depth, bool rightmost) -> BValue {
    if (depth == 0) {
      return rightmost ? base : fb.Param(absl::StrCat("u", node_id++), u4);
    }
    BValue lo = self(self, depth - 1, /*rightmost=*/false);
    BValue hi = self(self, depth - 1, rightmost);
    return fb.Select(fb.Param(absl::StrCat("sp", node_id++), u1), {lo, hi});
  };
  BValue wide_tree = make_tree(make_tree, 5, /*rightmost=*/true);
  fb.Select(cond, {base, wide_tree});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectMultiUseSpineWithLeafBaseStaysUnfolded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  SpineFixture fix = BuildDepthNSpine(fb, /*depth=*/2, u1, u4);
  // Keep `spine_root` alive via another use.
  fb.Add(fix.outer, fix.spine_root);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(
      CountSelectPathsToNode(f->return_value()->operand(0), fix.base.node()),
      2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectMultiUseSpineWithSelectBaseStaysUnfolded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base =
      fb.Select(fb.Param("sb", u1), {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue s0 = fb.Select(fb.Param("p0", u1), {base, fb.Param("v0", u4)});
  BValue s1 = fb.Select(fb.Param("p1", u1), {s0, fb.Param("v1", u4)});
  BValue outer = fb.Select(cond, {base, s1});
  // Keep `s1` alive via another use.
  fb.Add(outer, s1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value()->operand(0), base.node()),
            2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectSpineMultiOperandInstanceGuard) {
  // At opt_level 1 (`NarrowingEnabled` is false so 1-bit mux gate explosion
  // does not preempt nested binary select folding), `outer = sel(s1, [base,
  // s1])` uses `s1` twice (as both selector and case 1). Even though
  // `HasSingleUse(s1)` is true, `OperandInstanceCount(s1) == 2` prevents
  // treating `s1` as dead after replacing `outer`, so the depth-2 spine over a
  // non-select leaf stays unfolded.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue p0 = fb.Param("p0", u1);
  BValue p1 = fb.Param("p1", u1);
  BValue base = fb.Param("base", u1);
  BValue v0 = fb.Param("v0", u1);
  BValue v1 = fb.Param("v1", u1);
  BValue s0 = fb.Select(p0, {base, v0});
  BValue s1 = fb.Select(p1, {s0, v1});
  fb.Select(s1, {base, s1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f, /*opt_level=*/1), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
}

TEST_P(SelectSimplificationPassTest, BinarySelectZeroBitSpine) {
  // Zero-bit (`bits[0]`) depth-2 spine folds safely at opt_level 2 (where mask
  // conversion does not preempt binary select folding).
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u0 = p->GetBitsType(0);
  BValue cond = fb.Param("cond", u1);
  BValue p0 = fb.Param("p0", u1);
  BValue p1 = fb.Param("p1", u1);
  BValue base = fb.Param("base", u0);
  BValue v0 = fb.Param("v0", u0);
  BValue v1 = fb.Param("v1", u0);
  BValue inner = fb.Select(p1, {fb.Select(p0, {base, v0}), v1});
  fb.Select(cond, {base, inner});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f, /*opt_level=*/2), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
  XLS_ASSERT_OK(RunDce(f));
  EXPECT_THAT(Run(f, /*opt_level=*/2), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectSpineNegatedSelectorDeduplicatesNotAndAnd) {
  // False-arm depth-2 spine where the inner link uses `cond` with
  // `spine_is_c0 == false` (`!cond & !cond`): should reuse `not(cond)` directly
  // without allocating a second `Not(cond)` or an `And(not(cond), not(cond))`.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue p1 = fb.Param("p1", u1);
  BValue base = fb.Param("base", u4);
  BValue v0 = fb.Param("v0", u4);
  BValue v1 = fb.Param("v1", u4);
  BValue s0 = fb.Select(cond, {v0, base});
  BValue s1 = fb.Select(p1, {s0, v1});
  fb.Select(cond, {s1, base});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
  EXPECT_THAT(f->nodes(), Contains(m::Not()).Times(1));
  EXPECT_THAT(f->nodes(), Contains(m::And()).Times(1));
}

BValue BuildParallelMultiLevelDiamond(FunctionBuilder& fb, int64_t mt,
                                      int64_t mf, Type* u1, Type* u4) {
  BValue cond = fb.Param("cond", u1);
  BValue sb = fb.Param("sb", u1);
  BValue base = fb.Select(sb, {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue on_true = fb.Select(fb.Param("t0", u1), {base, fb.Param("vt0", u4)});
  if (mt == 2) {
    on_true = fb.Select(fb.Param("t1", u1), {fb.Param("vt1", u4), on_true});
  }
  BValue on_false = fb.Select(fb.Param("f0", u1), {fb.Param("vf0", u4), base});
  if (mf == 2) {
    on_false = fb.Select(fb.Param("f1", u1), {on_false, fb.Param("vf1", u4)});
  }
  fb.Select(cond, {on_false, on_true});
  return base;
}

TEST_P(BinarySelectParallelPolarityTest,
       DistinctLeafSharedBaseDiamondCollapsesLinearly) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue base = fb.Param("base", u4);
  BValue vt = fb.Param("vt", u4);
  BValue vf = fb.Param("vf", u4);
  BValue on_true =
      true_base_in_c1() ? fb.Select(a, {vt, base}) : fb.Select(a, {base, vt});
  BValue on_false =
      false_base_in_c1() ? fb.Select(b, {vf, base}) : fb.Select(b, {base, vf});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
  EXPECT_THAT(
      f->return_value(),
      m::Select(testing::_, {m::Select(testing::_, {base.node(), testing::_}),
                             testing::_}));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelBothArmsMultiUseWithLeafBaseStaysUnfolded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base = fb.Param("base", u4);
  BValue on_true = fb.Select(fb.Param("a", u1), {base, fb.Param("vt", u4)});
  BValue on_false = fb.Select(fb.Param("b", u1), {base, fb.Param("vf", u4)});
  BValue outer = fb.Select(cond, {on_false, on_true});
  fb.Add(outer, fb.Add(on_true, on_false));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value()->operand(0), base.node()),
            2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelBothArmsMultiUseWithSelectBaseStaysUnfolded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base =
      fb.Select(fb.Param("sb", u1), {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue on_true = fb.Select(fb.Param("a", u1), {base, fb.Param("vt", u4)});
  BValue on_false = fb.Select(fb.Param("b", u1), {base, fb.Param("vf", u4)});
  BValue outer = fb.Select(cond, {on_false, on_true});
  fb.Add(outer, fb.Add(on_true, on_false));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value()->operand(0), base.node()),
            2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelDepth2And1Diamond) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue base = BuildParallelMultiLevelDiamond(
      fb, /*mt=*/2, /*mf=*/1, p->GetBitsType(1), p->GetBitsType(4));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelDepth1And2Diamond) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue base = BuildParallelMultiLevelDiamond(
      fb, /*mt=*/1, /*mf=*/2, p->GetBitsType(1), p->GetBitsType(4));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelDepth2And2Diamond) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue base = BuildParallelMultiLevelDiamond(
      fb, /*mt=*/2, /*mf=*/2, p->GetBitsType(1), p->GetBitsType(4));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelNonSelectBaseStaysUnfolded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue leaf_base = fb.Param("leaf_base", u4);
  BValue on_true = fb.Select(
      fb.Param("t1", u1),
      {fb.Select(fb.Param("t0", u1), {leaf_base, fb.Param("vt0", u4)}),
       fb.Param("vt1", u4)});
  BValue on_false =
      fb.Select(fb.Param("f0", u1), {leaf_base, fb.Param("vf0", u4)});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), leaf_base.node()), 2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelAboveMaxDepthStaysUnfolded) {
  // (5, 4) combined depth 9 > 8 stays unfolded even with a 2-way select base.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base =
      fb.Select(fb.Param("sb", u1), {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue on_true = base;
  for (int64_t i = 0; i < 5; ++i) {
    on_true = fb.Select(fb.Param(absl::StrCat("tp", i), u1),
                        {on_true, fb.Param(absl::StrCat("tv", i), u4)});
  }
  BValue on_false = base;
  for (int64_t i = 0; i < 4; ++i) {
    on_false = fb.Select(fb.Param(absl::StrCat("fp", i), u1),
                         {on_false, fb.Param(absl::StrCat("fv", i), u4)});
  }
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelSelectOffSpineLeafStaysUnfolded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base =
      fb.Select(fb.Param("sb", u1), {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue nested_leaf =
      fb.Select(fb.Param("sl", u1), {fb.Param("l0", u4), fb.Param("l1", u4)});
  BValue on_true =
      fb.Select(fb.Param("t1", u1),
                {fb.Select(fb.Param("t0", u1), {base, fb.Param("vt0", u4)}),
                 nested_leaf});
  BValue on_false = fb.Select(fb.Param("f0", u1), {base, fb.Param("vf0", u4)});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelMultiUseTrueArmStaysUnfolded) {
  // (2, 1) sharing `on_true` leaves only 1 dead inner mux (< 2), so it stays
  // unfolded to avoid adding an extra data-path mux.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base =
      fb.Select(fb.Param("sb", u1), {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue on_true =
      fb.Select(fb.Param("t1", u1),
                {fb.Select(fb.Param("t0", u1), {base, fb.Param("vt0", u4)}),
                 fb.Param("vt1", u4)});
  BValue on_false = fb.Select(fb.Param("f0", u1), {base, fb.Param("vf0", u4)});
  BValue outer = fb.Select(cond, {on_false, on_true});
  fb.Add(outer, on_true);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value()->operand(0), base.node()),
            2);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelMultiLevelMultiUseFalseArmFoldsWithoutExtraMux) {
  // (2, 1) sharing only `on_false` leaves 2 dead inner muxes (>= 2), so it
  // folds without increasing mux count.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue base =
      fb.Select(fb.Param("sb", u1), {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue on_true =
      fb.Select(fb.Param("t1", u1),
                {fb.Select(fb.Param("t0", u1), {base, fb.Param("vt0", u4)}),
                 fb.Param("vt1", u4)});
  BValue on_false = fb.Select(fb.Param("f0", u1), {base, fb.Param("vf0", u4)});
  BValue outer = fb.Select(cond, {on_false, on_true});
  fb.Add(outer, on_false);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value()->operand(0), base.node()),
            1);
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectParallelPrefersSelectBaseOverLeaf) {
  // Both arms share `shared_leaf` at depth (1, 1) and `base_sel` (a 2-way
  // select) at depth (2, 2). Parallel folding must prefer `base_sel` over
  // `shared_leaf` so the select diamond collapses to 1 path to `base_sel`.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", u1);
  BValue sb = fb.Param("sb", u1);
  BValue t0 = fb.Param("t0", u1);
  BValue t1 = fb.Param("t1", u1);
  BValue f0 = fb.Param("f0", u1);
  BValue f1 = fb.Param("f1", u1);
  BValue shared_leaf = fb.Param("shared_leaf", u4);
  BValue base_sel = fb.Select(sb, {fb.Param("b0", u4), fb.Param("b1", u4)});
  BValue on_true = fb.Select(
      t1, {fb.Select(t0, {base_sel, fb.Param("vt0", u4)}), shared_leaf});
  BValue on_false = fb.Select(
      f1, {fb.Select(f0, {base_sel, fb.Param("vf0", u4)}), shared_leaf});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base_sel.node()), 2);
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), shared_leaf.node()), 2);
  // Pass 1 picks `base_sel` over `shared_leaf` (collapsing `base_sel` to 1 path
  // while leaving `shared_leaf` on both rebuilt spine steps).
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base_sel.node()), 1);
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), shared_leaf.node()), 2);
  XLS_ASSERT_OK(RunDce(f));
  // Pass 2 folds the remaining duplicate `shared_leaf` along the linear chain.
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base_sel.node()), 1);
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), shared_leaf.node()), 1);
  XLS_ASSERT_OK(RunDce(f));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest, BinarySelectArrayTypedParallelDiamond) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* arr_ty = p->GetArrayType(2, p->GetBitsType(4));
  BValue cond = fb.Param("cond", u1);
  BValue sb = fb.Param("sb", u1);
  BValue t0 = fb.Param("t0", u1);
  BValue t1 = fb.Param("t1", u1);
  BValue f0 = fb.Param("f0", u1);
  BValue base = fb.Select(sb, {fb.Param("b0", arr_ty), fb.Param("b1", arr_ty)});
  BValue on_true =
      fb.Select(t1, {fb.Select(t0, {base, fb.Param("vt0", arr_ty)}),
                     fb.Param("vt1", arr_ty)});
  BValue on_false = fb.Select(f0, {base, fb.Param("vf0", arr_ty)});
  fb.Select(cond, {on_false, on_true});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 2);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value(), base.node()), 1);
  XLS_ASSERT_OK(RunDce(f));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_P(SelectSimplificationPassTest,
       BinarySelectStackedNestedAndParallelDiamondsCollapseLinearly) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u4 = p->GetBitsType(4);
  constexpr int64_t kIters = 10;

  BValue init = fb.Param("init", u4);
  BValue init_flag = fb.Param("init_flag", u1);
  BValue flag_val = fb.Param("flag_val", u1);
  BValue cur = init;
  BValue cur_flag = init_flag;
  for (int64_t i = 0; i < kIters; ++i) {
    BValue g_outer = fb.Param(absl::StrCat("go", i), u1);
    BValue g_inner = fb.Param(absl::StrCat("gi", i), u1);
    BValue p0 = fb.Param(absl::StrCat("p0_", i), u1);
    BValue p1 = fb.Param(absl::StrCat("p1_", i), u1);
    BValue p2 = fb.Param(absl::StrCat("p2_", i), u1);
    BValue r0 = fb.Param(absl::StrCat("r0_", i), u4);
    BValue r1 = fb.Param(absl::StrCat("r1_", i), u4);
    BValue r2 = fb.Param(absl::StrCat("r2_", i), u4);

    BValue x1 = fb.Select(p0, {cur, r0});
    BValue x2 = fb.Select(p1, {x1, r1});
    BValue x3 = fb.Select(g_inner, {cur, x2});
    BValue x4 = fb.Select(p2, {x3, r2});
    cur = fb.Select(g_outer, {cur, x4});

    BValue f0 = fb.Select(p0, {cur_flag, flag_val});
    BValue f1 = fb.Select(p1, {cur_flag, flag_val});
    BValue f2 = fb.Select(g_inner, {f0, f1});
    cur_flag = fb.Select(g_outer, {cur_flag, f2});
  }
  fb.Tuple({cur, cur_flag});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};

  EXPECT_GE(CountSelectPathsToNode(f->return_value()->operand(0), init.node()),
            10000);
  EXPECT_GE(
      CountSelectPathsToNode(f->return_value()->operand(1), init_flag.node()),
      10000);

  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(CountSelectPathsToNode(f->return_value()->operand(0), init.node()),
            1);
  EXPECT_LE(CountTotalSelectLeafPaths(f->return_value()->operand(0)),
            1 + 3 * kIters);
  EXPECT_EQ(
      CountSelectPathsToNode(f->return_value()->operand(1), init_flag.node()),
      1);
  XLS_ASSERT_OK(RunDce(f));
  // Fixed point: a second run makes no further changes.
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

INSTANTIATE_TEST_SUITE_P(SelectSimplificationPassTest,
                         SelectSimplificationPassTest,
                         testing::Values(AnalysisType::kTernary,
                                         AnalysisType::kRange),
                         testing::PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(
    BinarySelectParallelPolarityTest, BinarySelectParallelPolarityTest,
    testing::Combine(testing::Values(AnalysisType::kTernary,
                                     AnalysisType::kRange),
                     testing::Bool(), testing::Bool()),
    BinarySelectParallelPolarityTestName);

void IrFuzzSelectSimplification(FuzzPackageWithArgs fuzz_package_with_args) {
  SelectSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzSelectSimplification)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

void IrFuzzSelectRangeSimplification(
    FuzzPackageWithArgs fuzz_package_with_args) {
  SelectRangeSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzSelectRangeSimplification)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
