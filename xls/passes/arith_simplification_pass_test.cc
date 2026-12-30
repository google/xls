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

#include "xls/passes/arith_simplification_pass.h"

#include <stdint.h>  // NOLINT(modernize-deprecated-headers) needed for UINT64_C

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xls/common/math_util.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_test_utils.h"
#include "xls/ir/events.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/value.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/repopulate_cached_proc_state_info_pass.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

constexpr absl::Duration kProverTimeout = absl::Seconds(10);

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::xls::solvers::ScopedVerifyEquivalence;
using ::xls::solvers::ScopedVerifyProcEquivalence;

using ::testing::_;
using ::testing::AllOf;

class ArithSimplificationPassTest : public IrTestBase {
 protected:
  ArithSimplificationPassTest() = default;

  absl::StatusOr<bool> Run(Package* p, bool with_dce = false) {
    PassResults results;
    OptimizationContext context;
    OptimizationCompoundPass passes("passes", "test passes");
    passes.Add<ArithSimplificationPass>();
    if (with_dce) {
      passes.Add<DeadCodeEliminationPass>();
    }
    return passes.Run(p, OptimizationPassOptions().WithOptLevel(kMaxOptLevel),
                      &results, context);
  }

  void CheckUnsignedDivideBy(int divisor, int bit_count);
  void CheckUnsignedDivideOf(int dividend, int bit_count);
  void CheckSignedDivideByPowerOfTwo(int n, int divisor);
  void CheckSignedDivideByNotPowerOfTwo(int n, int divisor);
  void CheckSignedDivideOf(int bit_count, int dividend);
};

TEST_F(ArithSimplificationPassTest, Arith1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
   fn double_shift(x:bits[32]) -> bits[32] {
     three:bits[32] = literal(value=3)
     two:bits[32] = literal(value=2)
     xshrl3:bits[32] = shrl(x, three)
     xshrl3_shrl2:bits[32] = shrl(xshrl3, two)
     ret result: bits[32] = add(xshrl3_shrl2, xshrl3_shrl2)
   }
   )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Add(m::Concat(m::Literal(0), m::BitSlice()),
                     m::Concat(m::Literal(0), m::BitSlice())));
}

class CompareCancellationTest : public ArithSimplificationPassTest,
                                public testing::WithParamInterface<
                                    std::tuple<int64_t, Op, Op, bool, bool>> {
 public:
  // Name each width, operation, and operand ordering independently in test
  // output.
  static std::string ParamName(const testing::TestParamInfo<ParamType>& info) {
    const auto& [width, arithmetic_op, comparison_op, reverse_arithmetic,
                 reverse_comparison] = info.param;
    return absl::StrFormat("Bits%d_%s_%s_ArithReversed%d_CompareReversed%d",
                           width, OpToString(arithmetic_op),
                           OpToString(comparison_op), reverse_arithmetic,
                           reverse_comparison);
  }
};

// Check both comparison orders, both commutative operand orders, and a live
// second use of the arithmetic result. The solver quantifies all input bits at
// each width, including wrapping addition and subtraction.
TEST_P(CompareCancellationTest, CompareCancelsSharedArithmeticOperand) {
  const auto& [width, arithmetic_op, comparison_op, reverse_arithmetic,
               reverse_comparison] = GetParam();
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(width));
  BValue y = fb.Param("y", p->GetBitsType(width));
  BValue lhs = reverse_arithmetic ? y : x;
  BValue rhs = reverse_arithmetic ? x : y;
  BValue arithmetic = arithmetic_op == Op::kXor
                          ? fb.Xor(lhs, rhs)
                          : fb.AddBinOp(arithmetic_op, lhs, rhs);
  BValue comparison =
      fb.AddCompareOp(comparison_op, reverse_comparison ? x : arithmetic,
                      reverse_comparison ? arithmetic : x);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Tuple({arithmetic, comparison})));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  Node* simplified = f->return_value()->operand(1);
  EXPECT_EQ(f->return_value()->operand(0), arithmetic.node());
  EXPECT_EQ(simplified->op(), comparison_op);
  EXPECT_EQ(simplified->operand(0), y.node());
  EXPECT_THAT(simplified->operand(1), m::Literal(Bits(width)));
}

INSTANTIATE_TEST_SUITE_P(Commutative, CompareCancellationTest,
                         testing::Combine(testing::Values(1, 2, 8, 32, 64, 128),
                                          testing::Values(Op::kAdd, Op::kXor),
                                          testing::Values(Op::kEq, Op::kNe),
                                          testing::Bool(), testing::Bool()),
                         CompareCancellationTest::ParamName);

// Subtraction can cancel only its left operand.
INSTANTIATE_TEST_SUITE_P(Subtraction, CompareCancellationTest,
                         testing::Combine(testing::Values(1, 2, 8, 32, 64, 128),
                                          testing::Values(Op::kSub),
                                          testing::Values(Op::kEq, Op::kNe),
                                          testing::Values(false),
                                          testing::Bool()),
                         CompareCancellationTest::ParamName);

TEST_F(ArithSimplificationPassTest, CompareCancellationRemovesDeadArithmetic) {
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Eq(fb.Add(x, y), x)));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(m::Param("y"), m::Literal(0)));
  EXPECT_EQ(f->node_count(), 4);  // Two parameters, a zero literal and eq.
}

class UnmatchedCompareCancellationTest
    : public ArithSimplificationPassTest,
      public testing::WithParamInterface<std::tuple<Op, bool>> {};

// Neither subtraction's right operand nor an unrelated value can be cancelled.
TEST_P(UnmatchedCompareCancellationTest, CompareDoesNotCancelUnmatchedOperand) {
  const auto& [comparison_op, reverse_comparison] = GetParam();
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));
  BValue sub = fb.Subtract(x, y);
  BValue add = fb.Add(x, y);
  BValue wrong_sub_operand =
      fb.AddCompareOp(comparison_op, reverse_comparison ? y : sub,
                      reverse_comparison ? sub : y);
  BValue unrelated =
      fb.AddCompareOp(comparison_op, reverse_comparison ? z : add,
                      reverse_comparison ? add : z);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Tuple({wrong_sub_operand, unrelated})));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

INSTANTIATE_TEST_SUITE_P(
    EqualityComparisons, UnmatchedCompareCancellationTest,
    testing::Combine(testing::Values(Op::kEq, Op::kNe), testing::Bool()),
    ([](const testing::TestParamInfo<
         UnmatchedCompareCancellationTest::ParamType>& info) {
      const auto& [comparison_op, reverse_comparison] = info.param;
      return absl::StrFormat("%s_CompareReversed%d", OpToString(comparison_op),
                             reverse_comparison);
    }));

class OrderedCompareCancellationTest
    : public ArithSimplificationPassTest,
      public testing::WithParamInterface<std::tuple<Op, Op, bool>> {};

TEST_P(OrderedCompareCancellationTest,
       OrderedCompareDoesNotCancelSharedOperand) {
  const auto& [comparison_op, arithmetic_op, reverse_comparison] = GetParam();
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue arithmetic = arithmetic_op == Op::kXor
                          ? fb.Xor(x, y)
                          : fb.AddBinOp(arithmetic_op, x, y);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.AddCompareOp(
                        comparison_op, reverse_comparison ? x : arithmetic,
                        reverse_comparison ? arithmetic : x)));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

INSTANTIATE_TEST_SUITE_P(
    OrderedComparisons, OrderedCompareCancellationTest,
    testing::Combine(testing::Values(Op::kULt, Op::kULe, Op::kUGt, Op::kUGe,
                                     Op::kSLt, Op::kSLe, Op::kSGt, Op::kSGe),
                     testing::Values(Op::kAdd, Op::kSub, Op::kXor),
                     testing::Bool()),
    ([](const testing::TestParamInfo<OrderedCompareCancellationTest::ParamType>&
            info) {
      const auto& [comparison_op, arithmetic_op, reverse_comparison] =
          info.param;
      return absl::StrFormat("%s_%s_CompareReversed%d",
                             OpToString(arithmetic_op),
                             OpToString(comparison_op), reverse_comparison);
    }));

TEST_F(ArithSimplificationPassTest, CompareEqNegated) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        ret result: bits[1] = eq(neg1, neg2)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(), m::Eq(m::Neg(), m::Neg()));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(m::Param("x"), m::Param("y")));
}

TEST_F(ArithSimplificationPassTest, CompareEqNegatedConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[1] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        ret result: bits[1] = eq(neg_x, k)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Eq(m::Neg(), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(m::Param("x"), m::Literal(253)));
}

TEST_F(ArithSimplificationPassTest, CompareEqTwosComplementNegatedConstant) {
  auto p = CreatePackage();
  FunctionBuilder fb("compare_twos_complement_neg", p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue twos_comp_neg_x =
      fb.Add(fb.Not(x), fb.Literal(UBits(1, /*bit_count=*/8)));
  BValue k = fb.Literal(UBits(3, /*bit_count=*/8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Eq(twos_comp_neg_x, k)));
  EXPECT_THAT(
      f->return_value(),
      m::Eq(m::Add(m::Not(m::Param("x")), m::Literal(1)), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(m::Param("x"), m::Literal(253)));
}

TEST_F(ArithSimplificationPassTest, AddNotPlusOneIsNeg) {
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue one = fb.Literal(UBits(1, /*bit_count=*/32));
  BValue not_x = fb.Not(x);
  BValue a = fb.Add(not_x, one);
  BValue b = fb.Add(one, not_x);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Tuple(std::vector<BValue>{a, b})));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Add(m::Not(m::Param("x")), m::Literal(1)),
                       m::Add(m::Literal(1), m::Not(m::Param("x")))));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Neg(m::Param("x")), m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CompareEqNegatedWithOneUsedElsewhere) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[9] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        cmp:bits[1] = eq(neg1, neg2)
        ret result: bits[9] = concat(cmp, neg1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::Eq(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x"))));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Concat(m::Eq(m::Param("x"), m::Param("y")),
                                           m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CompareEqTwosComplementNegated) {
  auto p = CreatePackage();
  FunctionBuilder fb("compare_twos_complement_neg", p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue one = fb.Literal(UBits(1, /*bit_count=*/8));
  BValue twos_comp_neg_x = fb.Add(fb.Not(x), one);
  BValue twos_comp_neg_y = fb.Add(fb.Not(y), one);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Eq(twos_comp_neg_x, twos_comp_neg_y)));
  EXPECT_THAT(f->return_value(),
              m::Eq(m::Add(m::Not(m::Param("x")), m::Literal(1)),
                    m::Add(m::Not(m::Param("y")), m::Literal(1))));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(m::Param("x"), m::Param("y")));
}

TEST_F(ArithSimplificationPassTest, CompareEqNegatedWithBothUsedElsewhere) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[17] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        cmp:bits[1] = eq(neg1, neg2)
        ret result: bits[17] = concat(cmp, neg1, neg2)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::Eq(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x")), m::Neg(m::Param("y"))));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::Eq(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x")), m::Neg(m::Param("y"))));
}

TEST_F(ArithSimplificationPassTest, CompareEqNegatedConstantWithOtherUse) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[9] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        cmp:bits[1] = eq(neg_x, k)
        ret result: bits[9] = concat(cmp, neg_x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Eq(m::Neg(m::Param("x")), m::Literal(3)),
                        m::Neg(m::Param("x"))));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Eq(m::Neg(m::Param("x")), m::Literal(3)),
                        m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CompareNeNegated) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        ret result: bits[1] = ne(neg1, neg2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Ne(m::Neg(), m::Neg()));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Ne(m::Param("x"), m::Param("y")));
}

TEST_F(ArithSimplificationPassTest, CompareNeNegatedConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[1] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        ret result: bits[1] = ne(neg_x, k)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Ne(m::Neg(), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Ne(m::Param("x"), m::Literal(253)));
}

TEST_F(ArithSimplificationPassTest, CompareNeNegatedWithOneUsedElsewhere) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[9] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        cmp:bits[1] = ne(neg1, neg2)
        ret result: bits[9] = concat(cmp, neg1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::Ne(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x"))));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Concat(m::Ne(m::Param("x"), m::Param("y")),
                                           m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CompareNeNegatedWithBothUsedElsewhere) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[17] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        cmp:bits[1] = ne(neg1, neg2)
        ret result: bits[17] = concat(cmp, neg1, neg2)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::Ne(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x")), m::Neg(m::Param("y"))));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::Ne(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x")), m::Neg(m::Param("y"))));
}

TEST_F(ArithSimplificationPassTest, CompareNeNegatedConstantWithOtherUse) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[9] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        cmp:bits[1] = ne(neg_x, k)
        ret result: bits[9] = concat(cmp, neg_x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Ne(m::Neg(m::Param("x")), m::Literal(3)),
                        m::Neg(m::Param("x"))));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Ne(m::Neg(m::Param("x")), m::Literal(3)),
                        m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedLtNegated) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        ret result: bits[1] = slt(neg1, neg2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SLt(m::Neg(), m::Neg()));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SGt(m::Param("x"), m::Param("y")),
                                        m::Ne(m::Param(), m::Literal(128)),
                                        m::Ne(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedLtNegatedConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        ret result: bits[1] = slt(neg_x, k)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SLt(m::Neg(), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SGt(m::Param("x"), m::Literal(253)),
                                        m::Eq(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest,
       CompareSignedLtNegatedWithOneUsedElsewhere) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[9] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        cmp:bits[1] = slt(neg1, neg2)
        ret result: bits[9] = concat(cmp, neg1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::SLt(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x"))));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Xor(m::SGt(m::Param("x"), m::Param("y")),
                               m::Ne(m::Param("x"), m::Literal(128)),
                               m::Ne(m::Param("y"), m::Literal(128))),
                        m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest,
       CompareSignedLtNegatedWithBothUsedElsewhere) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[17] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        cmp:bits[1] = slt(neg1, neg2)
        ret result: bits[17] = concat(cmp, neg1, neg2)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::SLt(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x")), m::Neg(m::Param("y"))));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  ASSERT_THAT(f->return_value(),
              m::Concat(m::SLt(m::Neg(m::Param("x")), m::Neg(m::Param("y"))),
                        m::Neg(m::Param("x")), m::Neg(m::Param("y"))));
}

TEST_F(ArithSimplificationPassTest,
       CompareSignedLtNegatedConstantWithOtherUse) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[9] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        cmp:bits[1] = slt(neg_x, k)
        ret result: bits[9] = concat(cmp, neg_x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::SLt(m::Neg(m::Param("x")), m::Literal(3)),
                        m::Neg(m::Param("x"))));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::SLt(m::Neg(m::Param("x")), m::Literal(3)),
                        m::Neg(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedGtNegated) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        ret result: bits[1] = sgt(neg1, neg2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SGt(m::Neg(), m::Neg()));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SLt(m::Param("x"), m::Param("y")),
                                        m::Ne(m::Param(), m::Literal(128)),
                                        m::Ne(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedGtNegatedConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        ret result: bits[1] = sgt(neg_x, k)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SGt(m::Neg(), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SLt(m::Param("x"), m::Literal(253)),
                                        m::Eq(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedLeNegated) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        ret result: bits[1] = sle(neg1, neg2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SLe(m::Neg(), m::Neg()));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SGe(m::Param("x"), m::Param("y")),
                                        m::Ne(m::Param(), m::Literal(128)),
                                        m::Ne(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedLeNegatedConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[1] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        ret result: bits[1] = sle(neg_x, k)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SLe(m::Neg(), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SGe(m::Param("x"), m::Literal(253)),
                                        m::Eq(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedGeNegated) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8], y:bits[8]) -> bits[1] {
        neg1:bits[8] = neg(x)
        neg2:bits[8] = neg(y)
        ret result: bits[1] = sge(neg1, neg2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SGe(m::Neg(), m::Neg()));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SLe(m::Param("x"), m::Param("y")),
                                        m::Ne(m::Param(), m::Literal(128)),
                                        m::Ne(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, CompareSignedGeNegatedConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn compare_neg(x:bits[8]) -> bits[1] {
        neg_x:bits[8] = neg(x)
        k:bits[8] = literal(value=3)
        ret result: bits[1] = sge(neg_x, k)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::SGe(m::Neg(), m::Literal(3)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Xor(m::SLe(m::Param("x"), m::Literal(253)),
                                        m::Eq(m::Param(), m::Literal(128))));
}

TEST_F(ArithSimplificationPassTest, MulBy42) {
  auto p = CreatePackage();
  XLS_ASSERT_OK(ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=42)
        ret result: bits[8] = umul(x, literal.1)
     }
  )",
                              p.get())
                    .status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ArithSimplificationPassTest, MulBy5) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=5)
        ret result: bits[8] = umul(x, literal.1)
     }
  )",
                                                       p.get()));
  solvers::ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Add(m::Param("x"),
                     m::Concat(m::BitSlice(m::Param("x")), m::Literal(0, 2))));
}

TEST_F(ArithSimplificationPassTest, MulBy6) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=6)
        ret result: bits[8] = umul(x, literal.1)
     }
  )",
                                                       p.get()));
  solvers::ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Add(m::Concat(m::BitSlice(m::Param("x")), m::Literal(0, 1)),
                     m::Concat(m::BitSlice(m::Param("x")), m::Literal(0, 2))));
}

TEST_F(ArithSimplificationPassTest, MulBy7) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=7)
        ret result: bits[8] = umul(x, literal.1)
     }
  )",
                                                       p.get()));
  solvers::ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Sub(m::Concat(m::BitSlice(m::Param("x")), m::Literal(0, 3)),
                     m::Param("x")));
}

TEST_F(ArithSimplificationPassTest, MulBy11) {
  auto p = CreatePackage();
  XLS_ASSERT_OK(ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=11)
        ret result: bits[8] = umul(x, literal.1)
     }
  )",
                              p.get())
                    .status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ArithSimplificationPassTest, SMulBy1SignExtendedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[16] {
        one: bits[8] = literal(value=1)
        ret result: bits[16] = smul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::SignExt(m::Param("x")));
}

TEST_F(ArithSimplificationPassTest, SMulBy16SignExtendedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[16] {
        one: bits[8] = literal(value=16)
        ret result: bits[16] = smul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::SignExt(m::Param("x"))),
                        m::Literal(UBits(0, 4))));
}

TEST_F(ArithSimplificationPassTest, UMulBy1ZeroExtendedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[16] {
        one: bits[8] = literal(value=1)
        ret result: bits[16] = umul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ZeroExt(m::Param("x")));
}

TEST_F(ArithSimplificationPassTest, UMulBy256ZeroExtendedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[16] {
        one: bits[12] = literal(value=256)
        ret result: bits[16] = umul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::ZeroExt(m::Param("x"))),
                        m::Literal(UBits(0, 8))));
}

TEST_F(ArithSimplificationPassTest, UMulByDecode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(3));
  BValue power = fb.Decode(k, 5);
  fb.UMul(x, power, 7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::ULt(m::Param("k"), m::Literal(5)),
                        {m::Literal(0),
                         m::Shll(m::ZeroExt(m::Param("x")), m::Param("k"))}));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodeCommutedWithoutGuard) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(2));
  BValue power = fb.Decode(k, 4);
  fb.UMul(power, x, 7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::ZeroExt(m::Param("x")), m::Param("k")));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodeWiderThanResultWithoutGuard) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(4));
  BValue power = fb.Decode(k, 8);
  fb.UMul(x, power, 5);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::ZeroExt(m::Param("x")), m::Param("k")));
}

TEST_F(ArithSimplificationPassTest,
       UMulVariablePowersPreferUnguardedDecodeForBothOperandOrders) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue decode_shift = fb.Param("decode_shift", p->GetBitsType(3));
  BValue shll_shift = fb.Param("shll_shift", p->GetBitsType(3));
  BValue decoded = fb.Decode(decode_shift, 7);
  BValue shifted_one = fb.Shll(fb.Literal(UBits(1, 5)), shll_shift);
  BValue decode_first = fb.UMul(decoded, shifted_one, 7);
  BValue decode_second = fb.UMul(shifted_one, decoded, 7);
  fb.Tuple({decode_first, decode_second});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Shll(m::ZeroExt(m::Decode(m::Param("shll_shift"))),
                               m::Param("decode_shift")),
                       m::Shll(m::ZeroExt(m::Decode(m::Param("shll_shift"))),
                               m::Param("decode_shift"))));
}

TEST_F(ArithSimplificationPassTest,
       UMulVariablePowersPreferUnguardedShiftedOneForBothOperandOrders) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue decode_shift = fb.Param("decode_shift", p->GetBitsType(3));
  BValue shll_shift = fb.Param("shll_shift", p->GetBitsType(3));
  BValue decoded = fb.Decode(decode_shift, 5);
  BValue shifted_one = fb.Shll(fb.Literal(UBits(1, 7)), shll_shift);
  BValue decode_first = fb.UMul(decoded, shifted_one, 7);
  BValue decode_second = fb.UMul(shifted_one, decoded, 7);
  fb.Tuple({decode_first, decode_second});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Shll(m::ZeroExt(m::Decode(m::Param("decode_shift"))),
                               m::Param("shll_shift")),
                       m::Shll(m::ZeroExt(m::Decode(m::Param("decode_shift"))),
                               m::Param("shll_shift"))));
}

TEST_F(ArithSimplificationPassTest, UMulByShiftedOne) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(3));
  BValue one = fb.Literal(UBits(1, 5));
  BValue power = fb.Shll(one, k);
  fb.UMul(x, power, 7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::ULt(m::Param("k"), m::Literal(5)),
                        {m::Literal(0),
                         m::Shll(m::ZeroExt(m::Param("x")), m::Param("k"))}));
}

TEST_F(ArithSimplificationPassTest, UMulByShiftedPowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(3));
  fb.UMul(x, fb.Shll(fb.Literal(UBits(4, 5)), k), 7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The pass can simplify k < 3 to bitwise logic. Equivalence checks the
  // bounds condition independently of that representation.
  EXPECT_THAT(f->return_value(),
              m::Select(_, {m::Literal(0), m::Shll(_, m::Param("k"))}));
}

TEST_F(ArithSimplificationPassTest,
       UMulByShiftedPowerOfTwoWithNarrowShiftAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(1));
  fb.UMul(fb.Shll(fb.Literal(UBits(4, 4)), k), x, 7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shll(_, m::Param("k")));
}

TEST_F(ArithSimplificationPassTest,
       UMulByShiftedPowerOfTwoWiderThanResultWithoutGuard) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(3));
  fb.UMul(x, fb.Shll(fb.Literal(UBits(4, 8)), k), 5);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shll(_, m::Param("k")));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodeEqualResultWidthWithoutGuard) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(4));
  fb.UMul(x, fb.Decode(k, 5), 5);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::ZeroExt(m::Param("x")), m::Param("k")));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodeTruncatesMultiplicand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(9));
  BValue k = fb.Param("k", p->GetBitsType(3));
  fb.UMul(x, fb.Decode(k, 5), 7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::ULt(m::Param("k"), m::Literal(5)),
                {m::Literal(0),
                 m::Shll(m::BitSlice(m::Param("x"), 0, 7), m::Param("k"))}));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodeZeroWidthMultiplicand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  BValue k = fb.Param("k", p->GetBitsType(3));
  BValue power = fb.Decode(k, 5);
  fb.Tuple({fb.UMul(x, power, 7), fb.UMul(power, x, 7)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Literal(UBits(0, 7)), m::Literal(UBits(0, 7))));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodePreservesOtherUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue k = fb.Param("k", p->GetBitsType(3));
  BValue power = fb.Decode(k, 5);
  fb.Tuple({fb.UMul(x, power, 7), power});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::Select(m::ULt(m::Param("k"), m::Literal(5)),
                         {m::Literal(0),
                          m::Shll(m::ZeroExt(m::Param("x")), m::Param("k"))}),
               m::Decode(m::Param("k"))));
}

TEST_F(ArithSimplificationPassTest, UMulByDecodeShape) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(5));
  BValue k = fb.Param("k", p->GetBitsType(32));
  BValue power = fb.Decode(k, 27);
  fb.UMul(x, power, 32);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::ULt(m::Param("k"), m::Literal(27)),
                        {m::Literal(0),
                         m::Shll(m::ZeroExt(m::Param("x")), m::Param("k"))}));
}

TEST_F(ArithSimplificationPassTest, UModBy4) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_power_of_two(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=4)
        ret result: bits[16] = umod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::ZeroExt(m::BitSlice(0, 2)));
}

TEST_F(ArithSimplificationPassTest, UModBy1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_power_of_two(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=1)
        ret result: bits[16] = umod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, UModBy512) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_power_of_two(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=512)
        ret result: bits[16] = umod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::ZeroExt(m::BitSlice(m::Param("x"), 0, 9)));
}

TEST_F(ArithSimplificationPassTest, UModBy42) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_non_power_of_two(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=42)
        ret result: bits[8] = umod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Sub(m::Param("x"), m::UMul(_, m::Literal(42))));
}

TEST_F(ArithSimplificationPassTest, UModBy0) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_zero(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=0)
        ret result: bits[16] = umod(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, UModByVariable) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod(x:bits[16], y:bits[16]) -> bits[16] {
        ret result: bits[16] = umod(x, y)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::UMod());
}

TEST_F(ArithSimplificationPassTest, UModShiftedOneBitDivisor) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // Even for a wide shift, only bit kShift can be set in the divisor.
  constexpr int64_t kWidth = 257;
  constexpr int64_t kShift = 2;
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue divisor =
      fb.Shll(fb.ZeroExtend(b, kWidth), fb.Literal(UBits(kShift, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.UMod(fb.ZeroExtend(x, kWidth), divisor)));

  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Select(
          m::BitSlice(_, /*start=*/kShift, /*width=*/1),
          /*cases=*/{m::Literal(UBits(0, kWidth)),
                     m::ZeroExt(m::BitSlice(m::ZeroExt(m::Param("x")),
                                            /*start=*/0, /*width=*/kShift))}));
}

TEST_F(ArithSimplificationPassTest, UModBySelectedPowersOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue divisor =
      fb.Select(b, fb.Literal(UBits(32, 6)), fb.Literal(UBits(1, 6)));
  fb.Tuple({fb.UMod(x, divisor), fb.SMod(x, divisor),
            fb.UMod(fb.Literal(UBits(0, 6)), divisor)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::And(m::Param("x"), m::Sub(m::Select(), m::Literal(1))),
               m::SMod(), m::Literal(0)));
}

TEST_F(ArithSimplificationPassTest, UModByComplementaryBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue divisor = fb.Concat(
      {fb.Literal(UBits(0, 1)), b, fb.Not(b), fb.Literal(UBits(0, 3))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.UMod(x, divisor)));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("x"), m::Sub(m::Concat(), m::Literal(1))));
}

TEST_F(ArithSimplificationPassTest, UModByPowerOfTwoOrZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue shift = fb.Param("shift", p->GetBitsType(3));
  // Shifts by six or seven leave a zero divisor.
  BValue divisor = fb.Shrl(fb.Literal(UBits(32, 6)), shift);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.UMod(x, divisor)));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::And(m::Param("x"), _));
}

TEST_F(ArithSimplificationPassTest, UModByIndependentBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue divisor =
      fb.Concat({fb.Literal(UBits(0, 1)), a, b, fb.Literal(UBits(0, 3))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.UMod(x, divisor)));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::UMod());
}

TEST_F(ArithSimplificationPassTest, UModOf13) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_of_constant(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=13)
        ret result: bits[8] = umod(literal.1, x)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Eq(m::Param("x"), m::Literal(0)), {m::Literal(0)},
                        m::Sub(m::Literal(13), m::UMul(_, m::Param("x")))));
}

TEST_F(ArithSimplificationPassTest, UModOf0) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn umod_of_constant(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=0)
        ret result: bits[8] = umod(literal.1, x)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, SModBy4) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_power_of_two(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=4)
        ret result: bits[16] = smod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  auto nonnegative_result = m::ZeroExt(m::BitSlice(0, 2));
  EXPECT_THAT(f->return_value(),
              m::Select(m::And(m::Ne(m::BitSlice(0, 2), m::Literal(0)),
                               m::BitSlice(m::Param(), 15, 1)),
                        {nonnegative_result,
                         m::Sub(nonnegative_result, m::Literal(4))}));
}

TEST_F(ArithSimplificationPassTest, SModBy1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_power_of_two(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=1)
        ret result: bits[16] = smod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, SModBy512) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_power_of_two(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=512)
        ret result: bits[16] = smod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  auto nonnegative_result = m::ZeroExt(m::BitSlice(0, 9));
  EXPECT_THAT(f->return_value(),
              m::Select(m::And(m::Ne(m::BitSlice(0, 9), m::Literal(0)),
                               m::BitSlice(m::Param(), 15, 1)),
                        {nonnegative_result,
                         m::Sub(nonnegative_result, m::Literal(512))}));
}

TEST_F(ArithSimplificationPassTest, SModBy42) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_non_power_of_two(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=42)
        ret result: bits[8] = smod(x, literal.1)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Sub(m::Param("x"), m::SMul(_, m::Literal(42))));
}

TEST_F(ArithSimplificationPassTest, SModBy0) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_zero(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=0)
        ret result: bits[16] = smod(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, SModByVariable) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod(x:bits[16], y:bits[16]) -> bits[16] {
        ret result: bits[16] = smod(x, y)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::SMod());
}

TEST_F(ArithSimplificationPassTest, SModOf13) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_non_power_of_two(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=13)
        ret result: bits[8] = smod(literal.1, x)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Eq(m::Param("x"), m::Literal(0)), {m::Literal(0)},
                        m::Sub(m::Literal(13), m::SMul(_, m::Param("x")))));
}

TEST_F(ArithSimplificationPassTest, SModOfNegative13) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_non_power_of_two(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=-13)
        ret result: bits[8] = smod(literal.1, x)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Eq(m::Param("x"), m::Literal(0)), {m::Literal(0)},
          m::Sub(m::Literal(SBits(-13, 8)), m::SMul(_, m::Param("x")))));
}

TEST_F(ArithSimplificationPassTest, SModOf0) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn smod_non_power_of_two(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=0)
        ret result: bits[8] = smod(literal.1, x)
     }
  )",
                                                       p.get()));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, UDivByVariablePowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(8));
  BValue one = fb.Literal(UBits(1, 8));
  BValue divisor = fb.Shll(one, k);
  fb.UDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::UGe(),
                        {m::Shrl(m::Param("x"), m::Param("k")), m::Literal()}));
}

TEST_F(ArithSimplificationPassTest, UDivByShiftedVariablePowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(8));
  BValue four = fb.Literal(UBits(4, 8));
  BValue divisor = fb.Shll(four, k);
  fb.UDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::UGe(),
                {m::Shrl(m::Concat(m::Literal(0),
                                   m::BitSlice(m::Param("x"), /*start=*/2,
                                               /*width=*/6)),
                         m::Param("k")),
                 m::Literal(Bits::AllOnes(8))}));
}

TEST_F(ArithSimplificationPassTest, SDivByVariablePowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(8));
  BValue one = fb.Literal(UBits(1, 8));
  BValue divisor = fb.Shll(one, k);
  fb.SDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::PrioritySelect());
}

TEST_F(ArithSimplificationPassTest, ZeroWidthSDivByDecode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue d = fb.Decode(x, /*width=*/0);
  fb.SDiv(d, d);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(Value(Bits())));
}

TEST_F(ArithSimplificationPassTest, SDivByShiftedVariablePowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(8));
  BValue four = fb.Literal(UBits(4, 8));
  BValue divisor = fb.Shll(four, k);
  fb.SDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::PrioritySelect());
}

TEST_F(ArithSimplificationPassTest, UDivByDecode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(8));
  BValue divisor = fb.Decode(k, /*width=*/8);
  fb.UDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::UGe(),
                        {m::Shrl(m::Param("x"), m::Param("k")), m::Literal()}));
}

TEST_F(ArithSimplificationPassTest, SDivByDecode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(8));
  BValue divisor = fb.Decode(k, /*width=*/8);
  fb.SDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::PrioritySelect());
}

TEST_F(ArithSimplificationPassTest, UDivBy4) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=4)
        ret result: bits[16] = udiv(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Literal(UBits(0, 2)), m::BitSlice(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, SDivBy1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn sdiv_by_1(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=1)
        ret result: bits[16] = sdiv(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(ArithSimplificationPassTest, OneBitSDivByMinus1) {
  // 0b1 is -1 for a bits[1] type so sdiv by literal one should not apply.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn one_bit_sdiv(x:bits[1]) -> bits[1] {
        literal.1: bits[1] = literal(value=1)
        ret result: bits[1] = sdiv(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Neg());

  auto interp_and_check = [&f](int x, int expected) {
    constexpr int N = 1;
    XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> r,
                             InterpretFunction(f, {Value(SBits(x, N))}));
    EXPECT_EQ(r.value, Value(SBits(expected, N)));
  };
  // Even though the operation is negate, a 1-bit value can't be negated so the
  // overall effect is no change.
  interp_and_check(0, 0);
  interp_and_check(-1, -1);
}

TEST_F(ArithSimplificationPassTest, SDivWithLiteralDivisorSweep) {
  // Sweep all possible values for a Bits[3] SDIV with a literal divisor.
  for (int64_t divisor = -4; divisor <= 3; ++divisor) {
    for (int64_t dividend = -4; dividend <= 3; ++dividend) {
      auto p = CreatePackage();
      Type* u3 = p->GetBitsType(3);
      FunctionBuilder fb(TestName(), p.get());
      fb.SDiv(fb.Param("dividend", u3), fb.Literal(SBits(divisor, 3)));
      XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

      Value expected;
      // XLS divide by zero semantics are to return the maximal
      // positive/negative value.
      if (divisor == 0) {
        expected = Value(SBits(dividend >= 0 ? 3 : -4, 3));
      } else if (dividend == -4 && divisor == -1) {
        // Overflow. In this case we just return the truncated twos-complement
        // result (0b0100 => 0b100).
        expected = Value(SBits(-4, 3));
      } else {
        expected = Value(SBits(dividend / divisor, 3));
      }
      VLOG(1) << absl::StreamFormat("%d / %d = %d (%s)", dividend, divisor,
                                    expected.bits().ToInt64().value(),
                                    expected.ToString());
      XLS_ASSERT_OK_AND_ASSIGN(
          InterpreterResult<Value> before_result,
          InterpretFunction(f, {Value(SBits(dividend, 3))}));
      XLS_ASSERT_OK_AND_ASSIGN(Value before_value,
                               InterpreterResultToStatusOrValue(before_result));
      EXPECT_EQ(before_value, expected)
          << absl::StreamFormat("Before: %d / %d", dividend, divisor);

      XLS_ASSERT_OK(Run(p.get()));

      XLS_ASSERT_OK_AND_ASSIGN(
          InterpreterResult<Value> after_result,
          InterpretFunction(f, {Value(SBits(dividend, 3))}));
      XLS_ASSERT_OK_AND_ASSIGN(Value after_value,
                               InterpreterResultToStatusOrValue(after_result));
      EXPECT_EQ(after_result.value, expected)
          << absl::StreamFormat("After: %d / %d", dividend, divisor);
    }
  }
}

bool Contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

// Optimizes the IR for an unsigned divide by the given non-power of two. Checks
// that optimized IR matches expected IR. Numerically validates (via
// interpretation) the optimized IR, exhaustively up to 2^n.
void ArithSimplificationPassTest::CheckUnsignedDivideBy(int divisor,
                                                        int bit_count) {
  auto p = CreatePackage();
  FunctionBuilder fb("UnsignedDivideBy" + std::to_string(divisor), p.get());
  fb.UDiv(fb.Param("x", p->GetBitsType(bit_count)),
          fb.Literal(Value(UBits(divisor, bit_count))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  // A non-power of two divisor will be rewritten to shifts (which are further
  // rewritten to slices), mul. No div, add, or sub.
  EXPECT_TRUE(Contains(optimized_ir, "bit_slice"));
  EXPECT_TRUE(Contains(optimized_ir, "umul"));
  EXPECT_FALSE(Contains(optimized_ir, "div"));
  EXPECT_FALSE(Contains(optimized_ir, "add"));
  EXPECT_FALSE(Contains(optimized_ir, "sub"));

  // compute x/divisor. assert result == expected
  auto interp_and_check = [bit_count, &f](int x, int expected) {
    XLS_ASSERT_OK_AND_ASSIGN(
        InterpreterResult<Value> r,
        InterpretFunction(f, {Value(UBits(x, bit_count))}));
    EXPECT_EQ(r.value, Value(UBits(expected, bit_count)));
  };

  // compute RoundToZero(i/divisor)
  auto div_rt0 = [=](int i) { return i / divisor; };

  for (int i = 0; i < Exp2<int>(bit_count); ++i) {
    interp_and_check(i, div_rt0(i));
  }
}

// Exhaustively test unsigned division. Vary n and divisor (excluding powers of
// two).
TEST_F(ArithSimplificationPassTest,
       UnsignedDivideByAllNonPowersOfTwoExhaustive) {
  constexpr int kTestUpToN = 10;
  for (int divisor = 1; divisor < Exp2<int>(kTestUpToN); ++divisor) {
    if (!IsPowerOfTwo(static_cast<unsigned int>(divisor))) {
      for (int n = Bits::MinBitCountUnsigned(divisor); n <= kTestUpToN; ++n) {
        CheckUnsignedDivideBy(divisor, n);
      }
    }
  }
}

// Regression test for
// https://github.com/google/xls/issues/736
TEST_F(ArithSimplificationPassTest, UDivWrongIssue736) {
  constexpr uint64_t nBits = 43;
  constexpr uint64_t divisor = UINT64_C(1876853526877);

  auto p = CreatePackage();
  FunctionBuilder fb("UnsignedDivideBy" + std::to_string(divisor), p.get());
  fb.UDiv(fb.Param("x", p->GetBitsType(nBits)),
          fb.Literal(Value(UBits(divisor, nBits))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  // A non-power of two divisor will be rewritten to shifts (which are further
  // rewritten to slices), mul. No div, add, or sub.
  EXPECT_TRUE(Contains(optimized_ir, "bit_slice"));
  EXPECT_TRUE(Contains(optimized_ir, "umul"));
  EXPECT_FALSE(Contains(optimized_ir, "div"));
  EXPECT_FALSE(Contains(optimized_ir, "add"));
  EXPECT_FALSE(Contains(optimized_ir, "sub"));

  // compute x/divisor. assert result == expected
  auto interp_and_check = [&f](uint64_t x, uint64_t expected) {
    XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> r,
                             InterpretFunction(f, {Value(UBits(x, nBits))}));
    EXPECT_EQ(r.value, Value(UBits(expected, nBits)));
  };

  // compute RoundToZero(i/divisor)
  auto div_rt0 = [=](uint64_t i) { return i / divisor; };

  // The input that triggered the bug
  uint64_t x = UINT64_C(5864062014805);  // 0x555_5555_5555
  interp_and_check(x, div_rt0(x));
}

// Regression test for
// https://github.com/google/xls/issues/736
TEST_F(ArithSimplificationPassTest, SDivWrongIssue736) {
  constexpr uint64_t nBits = 66;
  constexpr int64_t divisor =
      INT64_C(2305843009213693950);  // floor(dividend/2 - 1) = 2^61 - 2

  auto p = CreatePackage();
  FunctionBuilder fb("UnsignedDivideBy" + std::to_string(divisor), p.get());
  fb.SDiv(fb.Param("x", p->GetBitsType(nBits)),
          fb.Literal(Value(SBits(divisor, nBits))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  // A non-power of two divisor will be rewritten to shifts (which are further
  // rewritten to slices), mul, sub. No div or add.
  EXPECT_TRUE(Contains(optimized_ir, "bit_slice"));
  EXPECT_TRUE(Contains(optimized_ir, "smul"));
  EXPECT_TRUE(Contains(optimized_ir, "sub"));
  EXPECT_FALSE(Contains(optimized_ir, "div"));
  EXPECT_FALSE(Contains(optimized_ir, "add"));

  // compute x/divisor. assert result == expected
  auto interp_and_check = [&f](int64_t x, int64_t expected) {
    XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> r,
                             InterpretFunction(f, {Value(UBits(x, nBits))}));
    EXPECT_EQ(r.value, Value(UBits(expected, nBits)));
  };

  // compute RoundToZero(i/divisor)
  auto div_rt0 = [=](int64_t i) { return i / divisor; };

  // The input that triggered the bug
  int64_t x = INT64_C(4611686018427387903);  // 2^62 - 1

  // obviously, this should be 2
  interp_and_check(x, div_rt0(x));
}

TEST_F(ArithSimplificationPassTest, UDivOfSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb("UDivOfSelect", p.get());
  fb.UDiv(fb.Param("foo", p->GetBitsType(12)),
          fb.Select(fb.Param("c", p->GetBitsType(1)),
                    {fb.Literal(Value(UBits(4, 12))),
                     fb.Literal(Value(UBits(8, 12)))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get(), /*with_dce=*/true), IsOkAndHolds(true));
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  EXPECT_THAT(f->nodes(), testing::Not(testing::Contains(m::UDiv())));
}

TEST_F(ArithSimplificationPassTest, SDivOfSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb("SDivOfSelect", p.get());
  fb.SDiv(
      fb.Param("foo", p->GetBitsType(8)),
      fb.Select(
          fb.Param("c", p->GetBitsType(2)),
          {fb.Literal(Value(SBits(-128, 8))), fb.Literal(Value(SBits(-4, 8))),
           fb.Literal(Value(SBits(-1, 8))), fb.Literal(Value(SBits(6, 8)))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get(), /*with_dce=*/true), IsOkAndHolds(true));
  EXPECT_THAT(f->nodes(), testing::Not(testing::Contains(m::SDiv())));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Concat(m::Eq(), m::Eq(), m::Eq(), m::Eq()),
          {m::Sub(), m::Neg(), m::Neg(), m::Neg(m::Param("foo"))},
          m::Select(m::BitSlice(m::Param("foo"), /*start=*/7, /*width=*/1),
                    {m::Literal(SBits(127, 8)), m::Literal(SBits(-128, 8))})));
}

TEST_F(ArithSimplificationPassTest, SDivOfSelectNonPowersOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb("SDivOfSelectNonPowersOfTwo", p.get());
  fb.SDiv(fb.Param("foo", p->GetBitsType(8)),
          fb.Select(fb.Param("c", p->GetBitsType(1)),
                    {fb.Literal(Value(SBits(-3, 8))),
                     fb.Literal(Value(SBits(5, 8)))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get(), /*with_dce=*/true), IsOkAndHolds(true));
  EXPECT_THAT(f->nodes(), testing::Not(testing::Contains(m::SDiv())));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Eq(), {m::Sub()},
                                /*default_value=*/m::Neg(m::Sub())));
}

TEST_F(ArithSimplificationPassTest, UDivOf64) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn udiv_of_64(x: bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=64)
        ret result: bits[16] = udiv(literal.1, x)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::ULe(m::Param("x"), m::Literal(64)),
                                {m::ArrayIndex(m::Literal(), {m::Param("x")})},
                                m::Literal(UBits(0, 16))));
}

TEST_F(ArithSimplificationPassTest, UDivOf65) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn udiv_of_65(x: bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=65)
        ret result: bits[16] = udiv(literal.1, x)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::ULe(m::Param("x"), m::Literal(65)),
                                {m::ArrayIndex(m::Literal(), {m::Param("x")})},
                                m::Literal(UBits(0, 16))));
}

TEST_F(ArithSimplificationPassTest, UDivOf128) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn udiv_of_128(x: bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=128)
        ret result: bits[16] = udiv(literal.1, x)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Concat(m::ULe(m::Param("x"), m::Literal(128)),
                                  m::ULe(m::Param("x"), m::Literal(64))),
                        {m::ArrayIndex(m::Literal(), {m::Param("x")}),
                         m::Literal(UBits(1, 16))},
                        m::Literal(UBits(0, 16))));
}

// Optimizes the IR for an unsigned divide of the given constant dividend.
// Checks that optimized IR matches expected IR. Numerically validates (via
// interpretation) the optimized IR for all possible divisors.
void ArithSimplificationPassTest::CheckUnsignedDivideOf(int dividend,
                                                        int bit_count) {
  auto p = CreatePackage();
  FunctionBuilder fb("UnsignedDivideOf" + std::to_string(dividend), p.get());
  fb.UDiv(fb.Literal(Value(UBits(dividend, bit_count))),
          fb.Param("x", p->GetBitsType(bit_count)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  // A small dividend will be rewritten to a lookup table with comparisons. No
  // mul, div, add, or sub.
  EXPECT_FALSE(Contains(optimized_ir, "mul"));
  EXPECT_FALSE(Contains(optimized_ir, "div"));
  EXPECT_FALSE(Contains(optimized_ir, "add"));
  EXPECT_FALSE(Contains(optimized_ir, "sub"));

  // compute dividend/x. assert result == expected
  auto interp_and_check = [&](int x, int expected) {
    XLS_ASSERT_OK_AND_ASSIGN(
        InterpreterResult<Value> r,
        InterpretFunction(f, {Value(UBits(x, bit_count))}));
    EXPECT_EQ(r.value, Value(UBits(expected, bit_count)))
        << "dividend: " << dividend << ", x: " << x
        << ", bit_count: " << bit_count;
  };

  // compute RoundToZero(dividend/i)
  auto div_rt0 = [=](int i) {
    if (i == 0) {
      return (1 << bit_count) - 1;
    }
    return dividend / i;
  };

  for (int i = 0; i < Exp2<int>(bit_count); ++i) {
    interp_and_check(i, div_rt0(i));
  }
}

// Exhaustively test unsigned division of a constant dividend, for varying
// dividends and divisor widths.
TEST_F(ArithSimplificationPassTest, ExhaustiveUnsignedDivideOfConstant) {
  constexpr int kTestUpToDividend = 100;
  constexpr int kTestUpToDivisorWidth = 10;
  for (int dividend = 0;
       dividend <=
       std::min(kTestUpToDividend, Exp2<int>(kTestUpToDivisorWidth) - 1);
       ++dividend) {
    for (int divisor_width =
             std::max(Bits::MinBitCountUnsigned(dividend), int64_t{1});
         divisor_width <= kTestUpToDivisorWidth; ++divisor_width) {
      CheckUnsignedDivideOf(dividend, divisor_width);
    }
  }
}

// Optimizes the IR for a divide by a power of two (which may be negative or
// positive). Checks that optimized IR matches expected IR. Numerically
// validates (via interpretation) the optimized IR, exhaustively up to 2^N.
void ArithSimplificationPassTest::CheckSignedDivideByPowerOfTwo(int n,
                                                                int divisor) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.SDiv(fb.Param("x", p->GetBitsType(n)),
          fb.Literal(Value(SBits(divisor, n))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  if (std::abs(divisor) > 1) {
    // A power of two divisor will be rewritten to shifts (which are further
    // rewritten to slices) and an add. There will be no multiply (unlike other
    // divisors).
    EXPECT_TRUE(Contains(optimized_ir, "bit_slice"));
    EXPECT_TRUE(Contains(optimized_ir, "add"));
    EXPECT_FALSE(Contains(optimized_ir, "div"));
    EXPECT_FALSE(Contains(optimized_ir, "mul"));
  } else if (divisor == 1) {
    EXPECT_FALSE(Contains(optimized_ir, "neg"));
    EXPECT_FALSE(Contains(optimized_ir, "bit_slice"));
    EXPECT_FALSE(Contains(optimized_ir, "add"));
    EXPECT_FALSE(Contains(optimized_ir, "div"));
    EXPECT_FALSE(Contains(optimized_ir, "mul"));
  } else if (divisor == -1) {
    EXPECT_TRUE(Contains(optimized_ir, "neg"));
    EXPECT_FALSE(Contains(optimized_ir, "bit_slice"));
    EXPECT_FALSE(Contains(optimized_ir, "add"));
    EXPECT_FALSE(Contains(optimized_ir, "div"));
    EXPECT_FALSE(Contains(optimized_ir, "mul"));
  }

  // compute x/divisor. assert result == expected
  auto interp_and_check = [n, &f](int x, int expected) {
    XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> r,
                             InterpretFunction(f, {Value(SBits(x, n))}));
    EXPECT_EQ(r.value, Value(SBits(expected, n)));
  };
  // compute RoundToZero(i/divisor)
  auto div_rt0 = [=](int i) {
    const int q = std::abs(i) / std::abs(divisor);
    const bool exactly_one_negative =
        (i < 0 || divisor < 0) && !(i < 0 && divisor < 0);
    return exactly_one_negative ? -q : q;
  };

  // N-1 because we create signed values
  for (int i = 0; i < Exp2<unsigned int>(n - 1); ++i) {
    interp_and_check(i, div_rt0(i));
    interp_and_check(-i, div_rt0(-i));
  }

  // Avoid overflow: -2^(N-1) * -1 = 2^(N-1) which won't fit in a signed N-bit
  // integer.
  if (divisor != -1) {
    const int last = -Exp2<unsigned int>(n - 1);
    interp_and_check(last, div_rt0(last));
  }
}

// Exhaustively test signed division by power of two. Vary N and divisor.
TEST_F(ArithSimplificationPassTest, SignedDivideAllPowersOfTwoExhaustive) {
  const int kTestUpToN = 14;
  // first divisor = 2^0 = 1
  for (int exp = 0; exp <= kTestUpToN; ++exp) {
    const int divisor = Exp2<int>(exp);
    for (int n = Bits::MinBitCountSigned(divisor); n <= kTestUpToN; ++n) {
      CheckSignedDivideByPowerOfTwo(n, divisor);
      CheckSignedDivideByPowerOfTwo(n, -divisor);
    }
  }
}

void ArithSimplificationPassTest::CheckSignedDivideByNotPowerOfTwo(
    int n, int divisor) {
  auto p = CreatePackage();
  FunctionBuilder fb("SignedDivideBy" + std::to_string(divisor), p.get());
  fb.SDiv(fb.Param("x", p->GetBitsType(n)),
          fb.Literal(Value(SBits(divisor, n))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  // A non-power of two divisor will be rewritten to shifts (which are further
  // rewritten to slices), mul, sub. No div or add.
  EXPECT_TRUE(Contains(optimized_ir, "bit_slice"));
  EXPECT_TRUE(Contains(optimized_ir, "smul"));
  EXPECT_TRUE(Contains(optimized_ir, "sub"));
  EXPECT_FALSE(Contains(optimized_ir, "div"));
  EXPECT_FALSE(Contains(optimized_ir, "add"));

  // compute x/divisor. assert result == expected
  auto interp_and_check = [n, &f](int x, int expected) {
    XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> r,
                             InterpretFunction(f, {Value(SBits(x, n))}));
    EXPECT_EQ(r.value, Value(SBits(expected, n)));
  };

  // compute RoundToZero(i/divisor)
  auto div_rt0 = [=](int i) {
    const int q = std::abs(i) / std::abs(divisor);
    const bool exactly_one_negative =
        (i < 0 || divisor < 0) && !(i < 0 && divisor < 0);
    return exactly_one_negative ? -q : q;
  };

  // N-1 because we create signed values
  for (int i = 0; i < Exp2<unsigned int>(n - 1); ++i) {
    interp_and_check(i, div_rt0(i));
    interp_and_check(-i, div_rt0(-i));
  }
  const int last = -Exp2<unsigned int>(n - 1);
  interp_and_check(last, div_rt0(last));
}

void ArithSimplificationPassTest::CheckSignedDivideOf(int bit_count,
                                                      int dividend) {
  auto p = CreatePackage();
  FunctionBuilder fb("SignedDivideOf" + std::to_string(dividend), p.get());
  fb.SDiv(fb.Literal(Value(SBits(dividend, bit_count))),
          fb.Param("x", p->GetBitsType(bit_count)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // Clean up the dumped IR
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(DeadCodeEliminationPass().Run(p.get(), OptimizationPassOptions(),
                                            &results, context),
              IsOkAndHolds(true));

  std::string optimized_ir = f->DumpIr();

  // A small dividend will be rewritten to a lookup table with comparisons, plus
  // handling for negative divisors. No mul, div, add, or sub.
  EXPECT_TRUE(Contains(optimized_ir, "priority_sel("));
  EXPECT_TRUE(Contains(optimized_ir, "neg("));
  EXPECT_FALSE(Contains(optimized_ir, "mul"));
  EXPECT_FALSE(Contains(optimized_ir, "div"));
  EXPECT_FALSE(Contains(optimized_ir, "add"));
  EXPECT_FALSE(Contains(optimized_ir, "sub"));

  // compute dividend/x. assert result == expected
  auto interp_and_check = [&](int x, int expected) {
    XLS_ASSERT_OK_AND_ASSIGN(
        InterpreterResult<Value> r,
        InterpretFunction(f, {Value(SBits(x, bit_count))}));
    EXPECT_EQ(r.value, Value(SBits(expected, bit_count)))
        << "dividend / x: " << dividend << " / " << x
        << ", expected: " << expected << "\n\nIR:\n"
        << f->DumpIr();
  };

  // compute RoundToZero(dividend/i)
  auto div_rt0 = [=](int i) {
    if (i == 0) {
      if (dividend < 0) {
        return (-1) << (bit_count - 1);
      } else {
        return (1 << (bit_count - 1)) - 1;
      }
    }
    const int q = std::abs(dividend) / std::abs(i);
    const bool exactly_one_negative = ((i < 0) != (dividend < 0));
    return exactly_one_negative ? -q : q;
  };

  // N-1 because we create signed values
  for (int i = 0; i < Exp2<unsigned int>(bit_count - 1); ++i) {
    interp_and_check(i, div_rt0(i));
    interp_and_check(-i, div_rt0(-i));
  }
  const int last = -Exp2<unsigned int>(bit_count - 1);
  interp_and_check(last, div_rt0(last));
}

// Exhaustively test signed division. For divisor, test all non-powers of 2, up
// to...
TEST_F(ArithSimplificationPassTest, SignedDivideByAllNonPowersOfTwoExhaustive) {
  constexpr int kTestUpToN = 10;
  for (int divisor = 1; divisor < Exp2<int>(kTestUpToN - 1); ++divisor) {
    if (!IsPowerOfTwo(static_cast<unsigned int>(divisor))) {
      for (int n = Bits::MinBitCountSigned(divisor); n <= kTestUpToN; ++n) {
        CheckSignedDivideByNotPowerOfTwo(n, divisor);
        CheckSignedDivideByNotPowerOfTwo(n, -divisor);
      }
    }
  }
}
// For constant dividend, test all values up to a given dividend bound & divisor
// width.
TEST_F(ArithSimplificationPassTest, ExhaustiveSignedDivideOfConstant) {
  constexpr int kTestUpToDividend = 100;
  constexpr int kTestUpToDivisorWidth = 10;
  for (int dividend = 0;
       dividend <=
       std::min(kTestUpToDividend, Exp2<int>(kTestUpToDivisorWidth) - 1);
       ++dividend) {
    for (int divisor_width =
             std::max(Bits::MinBitCountSigned(dividend), int64_t{1});
         divisor_width <= kTestUpToDivisorWidth; ++divisor_width) {
      CheckSignedDivideOf(divisor_width, dividend);
      CheckSignedDivideOf(divisor_width, -dividend);
    }
  }
}

TEST_F(ArithSimplificationPassTest, MulBy1NarrowedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[3] {
        one: bits[8] = literal(value=1)
        ret result: bits[3] = umul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/3));
}

TEST_F(ArithSimplificationPassTest, UMulByMaxPowerOfTwo) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[16]) -> bits[16] {
        literal.1: bits[8] = literal(value=128)
        ret result: bits[16] = umul(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::Param("x")), m::Literal(UBits(0, 7))));
}

TEST_F(ArithSimplificationPassTest, UMulWithSlicedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[16]) -> (bits[8], bits[8]) {
        literal.1: bits[8] = literal(value=25)
        umul.2: bits[16] = umul(x, literal.1)
        lo_bits: bits[8] = bit_slice(umul.2, start=0, width=8)
        mid_bits: bits[8] = bit_slice(umul.2, start=4, width=8)
        ret tuple.10: (bits[8], bits[8]) = tuple(lo_bits, mid_bits)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::BitSlice(AllOf(m::UMul(), m::Type("bits[12]"))),
                       m::BitSlice(AllOf(m::UMul(), m::Type("bits[12]")))));
}

TEST_F(ArithSimplificationPassTest, SMulByMinNegative) {
  // The minimal negative number has only one bit set like powers of two do, but
  // the mul-by-power-of-two optimization should not kick in.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        literal.1: bits[8] = literal(value=128)
        ret result: bits[8] = smul(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::SMul());
}

TEST_F(ArithSimplificationPassTest, SMulByMinusOne) {
  // A single-bit value of 1 is a -1 when interpreted as a signed number. The
  // Mul-by-power-of-two optimization should not kick in this case.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[3] {
        one: bits[1] = literal(value=1)
        ret result: bits[3] = smul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::SMul());
}

TEST_F(ArithSimplificationPassTest, SMulWithSlicedResult) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[16]) -> (bits[8], bits[8]) {
        literal.1: bits[8] = literal(value=25)
        smul.2: bits[16] = smul(x, literal.1)
        lo_bits: bits[8] = bit_slice(smul.2, start=0, width=8)
        mid_bits: bits[8] = bit_slice(smul.2, start=4, width=8)
        ret tuple.10: (bits[8], bits[8]) = tuple(lo_bits, mid_bits)
     }
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::BitSlice(AllOf(m::SMul(), m::Type("bits[12]"))),
                       m::BitSlice(AllOf(m::SMul(), m::Type("bits[12]")))));
}

TEST_F(ArithSimplificationPassTest, UDivBy1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn div_one(x:bits[8]) -> bits[8] {
        one:bits[8] = literal(value=1)
        ret result: bits[8] = udiv(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(ArithSimplificationPassTest, UDivByShiftedValue) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn func(x: bits[8], k: bits[2]) -> bits[8] {
  literal_3: bits[8] = literal(value=3)
  shll_1: bits[8] = shll(literal_3, k)
  ret udiv_1: bits[8] = udiv(x, shll_1)
}
)",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, SDivByShiftedValue) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn func(x: bits[8], k: bits[2]) -> bits[8] {
  literal_3: bits[8] = literal(value=3)
  shll_1: bits[8] = shll(literal_3, k)
  ret sdiv_1: bits[8] = sdiv(x, shll_1)
}
)",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, UDivByShiftedValueShiftOverflow) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn func(x: bits[8], k: bits[3]) -> bits[8] {
  literal_96: bits[8] = literal(value=96)
  shll_1: bits[8] = shll(literal_96, k)
  ret udiv_1: bits[8] = udiv(x, shll_1)
}
)",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get(), /*with_dce=*/true), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::PrioritySelect());
}

TEST_F(ArithSimplificationPassTest, SDivByShiftedValueShiftOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(3));
  fb.SDiv(x, fb.Shll(fb.Literal(UBits(96, 8)), k));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get(), /*with_dce=*/true), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Concat(m::Eq(), m::Eq(), m::Eq()), {m::Sub(), m::Neg(), m::Neg()},
          m::Select(m::BitSlice(m::Param("x"), /*start=*/7, /*width=*/1),
                    {m::Literal(SBits(127, 8)), m::Literal(SBits(-128, 8))})));
}

TEST_F(ArithSimplificationPassTest, MulBy1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn mul_zero(x:bits[8]) -> bits[8] {
        one:bits[8] = literal(value=1)
        ret result: bits[8] = umul(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(ArithSimplificationPassTest, OverlargeShiftAfterSimp) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[2]) -> bits[2] {
        literal.1: bits[2] = literal(value=2)
        shrl.2: bits[2] = shrl(x, literal.1)
        ret result: bits[2] = shrl(shrl.2, literal.1)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, ShiftRightArithmeticByLiteral) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=13)
        ret result: bits[16] = shra(x, literal.1)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::SignExt(m::BitSlice(m::Param("x"), /*start=*/13, /*width=*/3)));
}

TEST_F(ArithSimplificationPassTest, OverlargeShiftRightArithmeticByLiteral) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[16]) -> bits[16] {
        literal.1: bits[16] = literal(value=1234)
        ret result: bits[16] = shra(x, literal.1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(m::BitSlice(/*start=*/15, /*width=*/1)));
}

TEST_F(ArithSimplificationPassTest, ArithmeticShiftRightOfConstantOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[10]) -> bits[42] {
        literal.1: bits[42] = literal(value=1)
        ret result: bits[42] = shra(literal.1, x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Shra());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ZeroExt(m::Eq(m::Param(), m::Literal(0))));
}

TEST_F(ArithSimplificationPassTest, LogicalShiftRightOfConstantOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[10]) -> bits[42] {
        literal.1: bits[42] = literal(value=1)
        ret result: bits[42] = shrl(literal.1, x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Shrl());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ZeroExt(m::Eq(m::Param(), m::Literal(0))));
}

TEST_F(ArithSimplificationPassTest, ArithmeticShiftRightOfOneBitUnknown) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[10], y:bits[1]) -> bits[1] {
        ret result: bits[1] = shra(y, x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Shra());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("y"));
}

TEST_F(ArithSimplificationPassTest, ArithmeticShiftRightOfOneBitOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[10]) -> bits[1] {
        literal.1: bits[1] = literal(value=1)
        ret result: bits[1] = shra(literal.1, x)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Shra());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(1));
}

TEST_F(ArithSimplificationPassTest, CreateLsbMaskByDecodeAndSub) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[6]) -> bits[16] {
        literal.1: bits[16] = literal(value=1)
        decode.2: bits[16] = decode(x, width=16)
        ret result: bits[16] = sub(decode.2, literal.1)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Not(m::Shll(m::Literal(UBits(65535, 16)), m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CreateLsbMaskByDecodeAndAddLeft) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[6]) -> bits[16] {
        literal.1: bits[16] = literal(value=-1)
        decode.2: bits[16] = decode(x, width=16)
        ret result: bits[16] = add(decode.2, literal.1)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Not(m::Shll(m::Literal(UBits(65535, 16)), m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, CreateLsbMaskByDecodeAndAddRight) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[6]) -> bits[16] {
        literal.1: bits[16] = literal(value=-1)
        decode.2: bits[16] = decode(x, width=16)
        ret result: bits[16] = add(literal.1, decode.2)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Not(m::Shll(m::Literal(UBits(65535, 16)), m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, OneBitDecode) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[10]) -> bits[1] {
        ret result: bits[1] = decode(x, width=1)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Decode());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(m::Param("x"), m::Literal(0)));
}

TEST_F(ArithSimplificationPassTest, DecodeOfOneBit) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[1]) -> bits[2] {
        ret result: bits[2] = decode(x, width=2)
     }
  )",
                                                       p.get()));
  EXPECT_THAT(f->return_value(), m::Decode());

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Param("x"), m::Not(m::Param("x"))));
}

TEST_F(ArithSimplificationPassTest, SignExtTwice) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[8]) -> bits[32] {
        sign_ext.2: bits[24] = sign_ext(x, new_bit_count=24)
        ret result: bits[32] = sign_ext(sign_ext.2, new_bit_count=32)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::SignExt(m::Param()));
}

TEST_F(ArithSimplificationPassTest, ZeroWidthMulOperand) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn id_or(x: bits[0], y: bits[32]) -> bits[32] {
       ret result: bits[32] = smul(x, y, pos=[(0,1,5)])
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 32)));
}

TEST_F(ArithSimplificationPassTest, SltZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn slt_zero(x: bits[32]) -> bits[1] {
      zero: bits[32] = literal(value=0)
      ret result: bits[1] = slt(x, zero)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::BitSlice(m::Param("x"), /*start=*/31, /*width=*/1));
}

TEST_F(ArithSimplificationPassTest, SGeZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn sge_zero(x: bits[32]) -> bits[1] {
      zero: bits[32] = literal(value=0)
      ret result: bits[1] = sge(x, zero)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Not(m::BitSlice(m::Param("x"), /*start=*/31, /*width=*/1)));
}

TEST_F(ArithSimplificationPassTest, InvertedComparison) {
  {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    Type* u32 = p->GetBitsType(32);
    fb.Not(fb.ULt(fb.Param("x", u32), fb.Param("y", u32)));
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::UGe(m::Param("x"), m::Param("y")));
  }
  {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    Type* u32 = p->GetBitsType(32);
    fb.Not(fb.SGe(fb.Param("x", u32), fb.Param("y", u32)));
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::SLt(m::Param("x"), m::Param("y")));
  }
  {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    Type* u32 = p->GetBitsType(32);
    fb.Not(fb.Eq(fb.Param("x", u32), fb.Param("y", u32)));
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Ne(m::Param("x"), m::Param("y")));
  }
}

TEST_F(ArithSimplificationPassTest, InvertedComparisonWithMultipleUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue lt = fb.ULt(fb.Param("x", u32), fb.Param("y", u32));
  BValue not_lt = fb.Not(lt);
  fb.Tuple({lt, not_lt});
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ArithSimplificationPassTest, ULtMask) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn f(x: bits[4]) -> bits[1] {
      literal.1: bits[4] = literal(value=0b0011)
      ret result: bits[1] = ult(x, literal.1)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Nor(
          m::OrReduce(m::BitSlice(m::Param("x"), /*start=*/2, /*width=*/2)),
          m::AndReduce(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/2))));
}

TEST_F(ArithSimplificationPassTest, ULeMask) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn f(x: bits[4]) -> bits[1] {
      literal.1: bits[4] = literal(value=0b0011)
      ret result: bits[1] = ule(x, literal.1)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Not(m::OrReduce(
                  m::BitSlice(m::Param("x"), /*start=*/2, /*width=*/2))));
}

TEST_F(ArithSimplificationPassTest, UGtMask) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn f(x: bits[4]) -> bits[1] {
      literal.1: bits[4] = literal(value=0b0011)
      ret result: bits[1] = ugt(x, literal.1)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::OrReduce(m::BitSlice(
                                     m::Param("x"), /*start=*/2, /*width=*/2)));
}

TEST_F(ArithSimplificationPassTest, UGeMask) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn f(x: bits[4]) -> bits[1] {
      literal.1: bits[4] = literal(value=0b0011)
      ret result: bits[1] = uge(x, literal.1)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Or(
          m::OrReduce(m::BitSlice(m::Param("x"), /*start=*/2, /*width=*/2)),
          m::AndReduce(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/2))));
}

TEST_F(ArithSimplificationPassTest, UGtMaskMinusOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn f(x: bits[4]) -> bits[1] {
      literal.1: bits[4] = literal(value=0b0010)
      ret result: bits[1] = ugt(x, literal.1)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Or(
          m::OrReduce(m::BitSlice(m::Param("x"), /*start=*/2, /*width=*/2)),
          m::AndReduce(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/2))));
}

TEST_F(ArithSimplificationPassTest, UGtMaskAllOnes) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn f(x: bits[4]) -> bits[1] {
      literal.1: bits[4] = literal(value=0b1111)
      ret result: bits[1] = ugt(x, literal.1)
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(ArithSimplificationPassTest, ShiftByConcatWithZeroValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shll(fb.Param("x", p->GetBitsType(32)),
          fb.Concat({fb.Literal(Value(UBits(0, 24))),
                     fb.Param("y", p->GetBitsType(8))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("x"), m::Param("y")));
}

TEST_F(ArithSimplificationPassTest, ShiftByConcatWithZeroValueAndOthers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shll(fb.Param("x", p->GetBitsType(32)),
          fb.Concat({fb.Literal(Value(UBits(0, 16))),
                     fb.Param("y", p->GetBitsType(8)),
                     fb.Param("z", p->GetBitsType(8))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::Param("x"), m::Concat(m::Param("y"), m::Param("z"))));
}

TEST_F(ArithSimplificationPassTest, DecodeTrivialConcat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Concat({fb.Literal(Value(UBits(0, 32)))}),
            /*width=*/128);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Literal(/*value=*/0, /*width=*/32)),
                    m::Type("bits[128]")));
}

TEST_F(ArithSimplificationPassTest, DecodeConcatWithZeroValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Concat({fb.Literal(Value(UBits(0, 24))),
                       fb.Param("y", p->GetBitsType(8))}),
            /*width=*/128);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Param("y")), m::Type("bits[128]")));
}

TEST_F(ArithSimplificationPassTest, DecodeConcatWithZeroValueAndOthers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Concat({fb.Literal(Value(UBits(0, 16))),
                       fb.Param("y", p->GetBitsType(8)),
                       fb.Param("z", p->GetBitsType(8))}),
            /*width=*/128);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Concat(m::Param("y"), m::Param("z"))),
                    m::Type("bits[128]")));
}

TEST_F(ArithSimplificationPassTest, DecodeNarrowedConcatWithZeroValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Concat({fb.Literal(Value(UBits(0, 24))),
                       fb.Param("y", p->GetBitsType(8))}),
            /*width=*/1024);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      AllOf(m::ZeroExt(AllOf(m::Decode(m::Param("y")), m::Type("bits[256]"))),
            m::Type("bits[1024]")));
}

TEST_F(ArithSimplificationPassTest, GuardedShiftOperation) {
  // Test that a shift amount clamped to the shift's width is removed.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(100));
  BValue amt = fb.Param("amt", p->GetBitsType(32));
  BValue limit = fb.Literal(Value(UBits(100, 32)));
  BValue clamped_amt =
      fb.Select(fb.UGt(amt, limit), /*on_true=*/limit, /*on_false=*/amt);
  fb.Shll(x, clamped_amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("x"), m::Param("amt")));
}

TEST_F(ArithSimplificationPassTest, GuardedShiftOperationWithDefault) {
  // Test that a shift amount clamped to the shift's width is removed.
  // Uses the default element of a sel.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(100));
  BValue amt = fb.Param("amt", p->GetBitsType(32));
  BValue limit = fb.Literal(Value(UBits(100, 32)));
  BValue clamped_amt =
      fb.Select(fb.UGt(amt, limit), /*cases=*/absl::MakeConstSpan({amt}),
                /*default_value=*/limit);
  fb.Shll(x, clamped_amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(
      f->return_value(),
      m::Shll(m::Param("x"), m::Select(m::UGt(), /*cases=*/{m::Param("amt")},
                                       /*default_value=*/m::Literal())));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("x"), m::Param("amt")));
}

TEST_F(ArithSimplificationPassTest, GuardedShiftOperationWithPrioritySelect) {
  // Test that a shift amount clamped to the shift's width is removed.
  // Uses a priority select.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(100));
  BValue amt = fb.Param("amt", p->GetBitsType(32));
  BValue limit = fb.Literal(Value(UBits(100, 32)));
  BValue clamped_amt = fb.PrioritySelect(fb.UGt(amt, limit), /*cases=*/{limit},
                                         /*default_value=*/amt);
  fb.Shll(x, clamped_amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("x"), m::Param("amt")));
}

TEST_F(ArithSimplificationPassTest, GuardedArithShiftOperation) {
  // Test that a shift amount clamped to the shift's width is removed for
  // arithmetic shift right.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(100));
  BValue amt = fb.Param("amt", p->GetBitsType(32));
  BValue limit = fb.Literal(Value(UBits(100, 32)));
  BValue clamped_amt =
      fb.Select(fb.UGt(amt, limit), /*on_true=*/limit, /*on_false=*/amt);
  fb.Shra(x, clamped_amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shra(m::Param("x"), m::Param("amt")));
}

TEST_F(ArithSimplificationPassTest, GuardedShiftOperationHighLimit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(100));
  BValue amt = fb.Param("amt", p->GetBitsType(32));
  // Set a clamp limit higher than the width of the shift, the end result is the
  // same as if the limit were the shift amount.
  BValue limit = fb.Literal(Value(UBits(1234, 32)));
  BValue clamped_amt =
      fb.Select(fb.UGt(amt, limit), /*on_true=*/limit, /*on_false=*/amt);
  fb.Shrl(x, clamped_amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Shrl(m::Param("x"), m::Param("amt")));
}

TEST_F(ArithSimplificationPassTest, GuardedShiftOperationLowLimit) {
  // Test that a shift amount clamped to a value less that the shift's width is
  // not removed.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(100));
  BValue amt = fb.Param("amt", p->GetBitsType(32));
  BValue limit = fb.Literal(Value(UBits(99, 32)));
  BValue clamped_amt =
      fb.Select(fb.UGt(amt, limit), /*on_true=*/limit, /*on_false=*/amt);
  fb.Shll(x, clamped_amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("x"), m::Select()));
}

TEST_F(ArithSimplificationPassTest, LogicalShiftLeftOfOneBitUnknownAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue amt = fb.Param("amt", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(1));
  fb.Shll(y, amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("y"), m::Eq(m::Param("amt"), m::Literal(0))));
}

TEST_F(ArithSimplificationPassTest, LogicalShiftRightOfOneBitUnknownAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue amt = fb.Param("amt", p->GetBitsType(10));
  BValue y = fb.Param("y", p->GetBitsType(1));
  fb.Shrl(y, amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("y"), m::Eq(m::Param("amt"), m::Literal(0))));
}

TEST_F(ArithSimplificationPassTest, UMulCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Eq(fb.Literal(UBits(1000, 50)),
        fb.UMul(x, fb.Literal(UBits(100, 32)), 50));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Eq(m::ZeroExt(x.node()), m::Literal(UBits(10, 50))));
}

TEST_F(ArithSimplificationPassTest, UMulCompareOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  // This can overflow which makes getting the inverse more difficult.
  // TODO(allight): It might be nice to do this when we can.
  fb.Eq(fb.Literal(UBits(1, 8)), fb.UMul(x, fb.Literal(UBits(170, 8)), 8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ArithSimplificationPassTest, UMulCompareZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  // Make sure that x*<foo> == 0 is x == 0
  fb.Eq(fb.Literal(UBits(0, 6)), fb.UMul(x, fb.Literal(UBits(7, 3)), 6));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Eq(x.node(), m::Literal(UBits(0, 3))))
      << f->DumpIr();
}

TEST_F(ArithSimplificationPassTest, UMulMulAndCompareZero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(3));
  fb.Eq(fb.Literal(UBits(0, 3)), fb.UMul(x, fb.Literal(UBits(0, 3)), 3));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  // Just make sure that whatever we create for a vacuously true x*0 == 0 is
  // consistent.
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOk());
}

TEST_F(ArithSimplificationPassTest, UMulCompareImpossible) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Eq(fb.Literal(UBits(1001, 50)),
        fb.UMul(x, fb.Literal(UBits(100, 32)), 50));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(Value::Bool(false)));
}

void UmulFuzz(const Bits& multiplicand, const Bits& result, int64_t var_width,
              bool const_on_right, bool var_on_right) {
  VerifiedPackage p("umul_fuzz");
  FunctionBuilder fb("umul_fuzz", &p);
  BValue eq_const = fb.Literal(result);
  BValue mul_const = fb.Literal(multiplicand);
  BValue var = fb.Param("param_val", p.GetBitsType(var_width));
  BValue mul;
  if (var_on_right) {
    mul = fb.UMul(mul_const, var, result.bit_count());
  } else {
    mul = fb.UMul(var, mul_const, result.bit_count());
  }
  if (const_on_right) {
    fb.Eq(mul, eq_const);
  } else {
    fb.Eq(eq_const, mul);
  }
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(&p);
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(ArithSimplificationPass().Run(
                  &p, OptimizationPassOptions().WithOptLevel(kMaxOptLevel),
                  &results, context),
              absl_testing::IsOk());
}

FUZZ_TEST(ArithSimplificationPassFuzzTest, UmulFuzz)
    .WithDomains(ArbitraryBits(16), ArbitraryBits(16), fuzztest::InRange(1, 40),
                 fuzztest::Arbitrary<bool>(), fuzztest::Arbitrary<bool>());

// Test for rewriting add(sign_ext(c: bits[1]), K) to Select(c, [K, K-1]).
TEST_F(ArithSimplificationPassTest, AddSignExtPlusConstant) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn add_sign_ext(c:bits[1]) -> bits[4] {
       s:bits[4] = sign_ext(c, new_bit_count=4)
       k:bits[4] = literal(value=3)
       ret result: bits[4] = add(s, k)
     }
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // Expect Select(c, [3, 2]) since sign_ext(c) is 0 or -1 (0xF) => 0+3=3,
  // -1+3=2
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("c"), {m::Literal(3), m::Literal(2)}));
}

TEST_F(ArithSimplificationPassTest, UmulOverflowDecode) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn FuzzTest() -> bits[1] {
  literal.268: bits[1] = literal(value=0, id=268)
  literal.1: bits[64] = literal(value=15625477333024561368, id=1)
  literal.2: bits[808] = literal(value=0x0, id=2)
  concat.5: bits[873] = concat(literal.268, literal.1, literal.2, id=5)
  umul.6: bits[359] = umul(concat.5, literal.1, id=6)
  ret decode.11: bits[1] = decode(umul.6, width=1, id=11)
}
  )",
                                                       p.get()));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, SDivByZeroShift) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn FuzzTest() -> bits[8] {
  literal.28: bits[8] = literal(value=0, id=28)
  udiv.5: bits[8] = udiv(literal.28, literal.28, id=5)
  shll.6: bits[8] = shll(udiv.5, udiv.5, id=6)
  ret sdiv.8: bits[8] = sdiv(udiv.5, shll.6, id=8)
}
  )",
                                                       p.get()));
  ScopedRecordIr sri(p.get());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, UDivByZeroShift) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn FuzzTest(x: bits[8], y: bits[8]) -> bits[8] {
  five: bits[8] = literal(value=5, id=1)
  shll.2: bits[8] = shll(y, five, id=2)
  ret udiv.3: bits[8] = udiv(x, shll.2, id=3)
}
  )",
                                                       p.get()));
  ScopedRecordIr sri(p.get());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, UDivByShiftedVariablePowerOfTwoWideShift) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(128));
  BValue zero = fb.Literal(UBits(0, 8));
  BValue divisor = fb.Shll(zero, k);
  fb.UDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(255, 8)));
}

TEST_F(ArithSimplificationPassTest, SDivByShiftedVariablePowerOfTwoWideShift) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue k = fb.Param("k", p->GetBitsType(128));
  BValue zero = fb.Literal(UBits(0, 8));
  BValue divisor = fb.Shll(zero, k);
  fb.SDiv(x, divisor);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::BitSlice(m::Param("x"), /*start=*/7, /*width=*/1),
                {m::Literal(SBits(127, 8)), m::Literal(SBits(-128, 8))}));
}

TEST_F(ArithSimplificationPassTest, FuzzTestInvalidSDivTransform) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue literal_10 = fb.Literal(UBits(127, 7));
  Bits all_ones_1000 = Bits::AllOnes(1000);
  BValue literal_16 = fb.Literal(all_ones_1000);
  BValue zero_ext_6 = fb.ZeroExtend(literal_10, 64);
  BValue shrl_7 = fb.Shrl(literal_16, zero_ext_6);
  BValue shll_8 = fb.Shll(shrl_7, zero_ext_6);
  BValue sdiv_9 = fb.SDiv(shll_8, shll_8);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sdiv_9));

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOk());
}

TEST_F(ArithSimplificationPassTest, SmallNumberUDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(1));
  fb.UDiv(x, fb.ZeroExtend(y, 8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, SmallNumberSDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(1));
  fb.SDiv(x, fb.ZeroExtend(y, 8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Eq(m::ZeroExt(m::Param("y")), m::Literal(1)), {m::Param("x")},
          m::Select(m::BitSlice(m::Param("x"), /*start=*/7, /*width=*/1),
                    {m::Literal(SBits(127, 8)), m::Literal(SBits(-128, 8))})));
}

TEST_F(ArithSimplificationPassTest, SmallSignedNumberSDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(3));
  fb.SDiv(x, fb.SignExtend(y, 8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get(), /*with_dce=*/true), IsOkAndHolds(true));
  EXPECT_THAT(f->nodes(), testing::Not(testing::Contains(m::SDiv())));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Concat(),
          {m::Sub(), m::Neg(), m::Param("x"), m::SignExt(), m::Neg(), m::Neg(),
           m::Neg()},
          m::Select(m::BitSlice(m::Param("x"), /*start=*/7, /*width=*/1),
                    {m::Literal(SBits(127, 8)), m::Literal(SBits(-128, 8))})));
}

TEST_F(ArithSimplificationPassTest, StateElementUDivOperation) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  auto st = pb.StateElement("st", Value(UBits(1, 6)));
  auto div = pb.StateRead(st);
  auto div_lt_4 = pb.ULt(div, pb.Literal(UBits(4, 6)));
  pb.Next(st, pb.Add(div, pb.Literal(UBits(1, 6))), div_lt_4);
  pb.Next(st, pb.Literal(UBits(1, 6)), pb.Not(div_lt_4));
  auto chan = pb.AddInputChannel("quot", p->GetBitsType(6));
  auto quot = pb.Receive(chan);
  auto out = pb.AddOutputChannel("res", p->GetBitsType(6));
  pb.Send(out, pb.UDiv(quot, div));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  ScopedVerifyProcEquivalence svpe(proc, 6);
  ScopedRecordIr sri(p.get(), "sri_ir");

  OptimizationCompoundPass passes("passes", "test passes");
  passes.Add<RepopulateCachedProcStateInfoPass>();
  passes.Add<ArithSimplificationPass>();
  passes.Add<DeadCodeEliminationPass>();
  OptimizationContext context;
  PassResults results;
  ASSERT_THAT(passes.Run(p.get(), {}, &results, context), IsOkAndHolds(true));
}

TEST_F(ArithSimplificationPassTest, StateElementSDivOperation) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  auto st = pb.StateElement("st", Value(SBits(-3, 6)));
  auto div = pb.StateRead(st);
  auto div_lt_3 = pb.SLt(div, pb.Literal(SBits(3, 6)));
  pb.Next(st, pb.Add(div, pb.Literal(UBits(1, 6))), div_lt_3);
  pb.Next(st, pb.Literal(SBits(-3, 6)), pb.Not(div_lt_3));
  auto chan = pb.AddInputChannel("quot", p->GetBitsType(6));
  auto quot = pb.Receive(chan);
  auto out = pb.AddOutputChannel("res", p->GetBitsType(6));
  pb.Send(out, pb.SDiv(quot, div));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  ScopedVerifyProcEquivalence svpe(proc, 8);
  ScopedRecordIr sri(p.get(), "sri_ir");

  OptimizationCompoundPass passes("passes", "test passes");
  passes.Add<RepopulateCachedProcStateInfoPass>();
  passes.Add<ArithSimplificationPass>();
  passes.Add<DeadCodeEliminationPass>();
  OptimizationContext context;
  PassResults results;
  ASSERT_THAT(passes.Run(p.get(), {}, &results, context), IsOkAndHolds(true));
  EXPECT_THAT(proc->nodes(), testing::Not(testing::Contains(m::SDiv())));
}

TEST_F(ArithSimplificationPassTest, UDivByEnormousPowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue x_ext = fb.Concat({x, fb.Literal(UBits(0, 124))});
  BValue k = fb.Param("k", p->GetBitsType(7));
  BValue one = fb.Literal(UBits(1, 128));
  fb.UDiv(x_ext, fb.Shll(one, k));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedRecordIr sri(p.get(), "sri_");
  // NB Intentionally not doing a VerifyEquivalence here because it takes z3
  // minutes to verify even when I reduce the input set as much as possible.
  // ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::UGe(), {m::Shrl(), m::Literal()}));
}

TEST_F(ArithSimplificationPassTest, SDivByEnormousPowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue x_ext = fb.Concat({x, fb.Literal(UBits(0, 124))});
  BValue k = fb.Param("k", p->GetBitsType(7));
  BValue one = fb.Literal(UBits(1, 128));
  fb.SDiv(x_ext, fb.Shll(one, k));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedRecordIr sri(p.get(), "sri_");
  // NB Intentionally not doing a VerifyEquivalence here because it takes z3
  // minutes to verify even when I reduce the input set as much as possible.
  // ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Concat(), {m::Select(), m::Select()},
                                m::Shra(m::Select(), m::Param("k"))));
}

TEST_F(ArithSimplificationPassTest, ZeroBitSDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  BValue y = fb.Param("y", p->GetBitsType(0));
  fb.SDiv(x, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 0)));
}

TEST_F(ArithSimplificationPassTest, UModOfLargeUnsignedWithMsbSet) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.UMod(fb.Literal(UBits(65535, 16)), fb.Param("x", p->GetBitsType(16)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::UMod());
}

TEST_F(ArithSimplificationPassTest, Int64MinDividendSDiv) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.SDiv(fb.Literal(Bits::MinSigned(64)), fb.Param("x", p->GetBitsType(64)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::SDiv());
}

TEST_F(ArithSimplificationPassTest, ShiftByEmptyConcatDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.Shll(x, fb.Concat({}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  // Note: ScopedVerifyEquivalence (Z3) is skipped because
  // `IrTranslator::HandleShift` does not support shifting a non-zero-width
  // value by a `bits[0]` amount.
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(ArithSimplificationPassTest, DecodeEmptyConcatDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue empty = fb.Concat({});
  BValue d1 = fb.Decode(empty, /*width=*/1);
  // width=0 previously bypassed the 1-wide/2-wide decode rules and hit the
  // decode({0, b}) concat check directly.
  BValue d0 = fb.Decode(empty, /*width=*/0);
  fb.Tuple({d1, d0});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Literal(UBits(1, 1)), m::Literal(UBits(0, 0))));
}

TEST_F(ArithSimplificationPassTest, ZeroBitShraByNonZeroLiteralDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  fb.Shra(x, fb.Literal(UBits(1, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 0)));
}

TEST_F(ArithSimplificationPassTest, ZeroBitSignedCompareZeroDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  BValue z = fb.Literal(UBits(0, 0));
  BValue lt = fb.SLt(x, z);
  BValue ge = fb.SGe(x, z);
  fb.Tuple({lt, ge});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Literal(UBits(0, 1)), m::Literal(UBits(1, 1))));
}

TEST_F(ArithSimplificationPassTest, ZeroBitSignedCompareOfNegDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  BValue y = fb.Param("y", p->GetBitsType(0));
  BValue nx = fb.Negate(x);
  BValue ny = fb.Negate(y);
  BValue c1 = fb.SLt(nx, ny);
  BValue c2 = fb.SLt(fb.Negate(fb.Param("w", p->GetBitsType(0))),
                     fb.Literal(UBits(0, 0)));
  fb.Tuple({c1, c2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Literal(UBits(0, 1)), m::Literal(UBits(0, 1))));
}

TEST_F(ArithSimplificationPassTest, ZeroBitUDivByShiftedDoesNotCrash) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  BValue y = fb.Param("y", p->GetBitsType(0));
  BValue k = fb.Param("k", p->GetBitsType(0));
  fb.UDiv(x, fb.Shll(y, k));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 0)));
}

void IrFuzzArithSimplification(FuzzPackageWithArgs fuzz_package_with_args) {
  ArithSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
void IrFuzzArithSimplificationOnlyBits(
    FuzzPackageWithArgs fuzz_package_with_args) {
  ArithSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzArithSimplification)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));
FUZZ_TEST(IrFuzzTest, IrFuzzArithSimplificationOnlyBits)
    .WithDomains(PackageWithArgsDomainBuilder(/*arg_set_count=*/10)
                     .WithOnlyBitsOperations()
                     .Build());

}  // namespace
}  // namespace xls
