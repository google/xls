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

#include "xls/passes/narrowing_pass.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/base/log_severity.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/logging/scoped_vlog_level.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/value.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

using ::absl::ScopedMockLog;
using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::xls::solvers::ScopedVerifyEquivalence;
using ::xls::solvers::ScopedVerifyProcEquivalence;

using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::HasSubstr;

// The test is parameterized on whether to use range analysis or not.
class NarrowingPassTestBase : public IrTestBase {
 protected:
  NarrowingPassTestBase() = default;

  virtual NarrowingPass::AnalysisType analysis() const = 0;

  absl::StatusOr<bool> Run(Package* p) {
    PassResults results;
    OptimizationPassOptions options;
    options.convert_array_index_to_select = 2;
    OptimizationContext context;
    return NarrowingPass(analysis()).Run(p, options, &results, context);
  }
};

class NarrowingPassTest
    : public NarrowingPassTestBase,
      public ::testing::WithParamInterface<NarrowingPass::AnalysisType> {
 protected:
  NarrowingPass::AnalysisType analysis() const override { return GetParam(); }
};

class ContextNarrowingPassTest : public NarrowingPassTestBase {
 protected:
  NarrowingPass::AnalysisType analysis() const override {
    return NarrowingPass::AnalysisType::kRangeWithContext;
  }
};

// This was found by fuzzing. The range-query-engine deep inside of context-qe
// had a bug where it incorrectly check-failed instead of returning unknown.
TEST_P(NarrowingPassTest, RequestsUntrackedNode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto param = fb.Param("param", p->GetBitsType(1));
  fb.Add(fb.UMod(param, param), param);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(
      Run(p.get()),
      IsOkAndHolds(analysis() != NarrowingPass::AnalysisType::kTernary));
}

TEST_P(NarrowingPassTest, ZeroWidthAddAndSub) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(0));
  BValue y = fb.Param("y", p->GetBitsType(0));
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  fb.Tuple({fb.Add(x, y), fb.Subtract(x, y), fb.Add(a, b)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  // The bits[0] values are vacuously known, but replacing the tuple's add and
  // sub operands with literals changes the graph exactly once.
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Literal(UBits(0, 0)), m::Literal(UBits(0, 0)),
                       m::Add(m::Param("a"), m::Param("b"))));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, NarrowSub) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(4));
  auto y = fb.Param("y", p->GetBitsType(4));
  // NB The ternary qe only passes because stateless can see the extends.
  auto x_wide = fb.ZeroExtend(x, 32);
  // y_wide is always larger than x
  auto y_wide = fb.ZeroExtend(fb.Concat({fb.Literal(UBits(1, 1)), y}), 32);
  fb.Subtract(y_wide, x_wide);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ZeroExt(AllOf(m::Sub(_, _), m::Type("bits[5]"))));
}

// This is just an edge case where the operands to the subtract are exactly '0'
// or '-1'.
TEST_P(NarrowingPassTest, NarrowSubAllSignBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(1));
  auto y = fb.Param("y", p->GetBitsType(1));
  // NB The ternary qe only passes because stateless can see the extends.
  auto x_wide = fb.SignExtend(x, 32);
  auto y_wide = fb.SignExtend(y, 32);
  fb.Subtract(y_wide, x_wide);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Sub(_, _), m::Type("bits[2]"))));
}

// This is just an edge case where the operands to the subtract are exactly '0'
// or '-1'.
TEST_P(NarrowingPassTest, NarrowAddAllSignBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(1));
  auto y = fb.Param("y", p->GetBitsType(1));
  // NB The ternary qe only passes because stateless can see the extends.
  auto x_wide = fb.SignExtend(x, 32);
  auto y_wide = fb.SignExtend(y, 32);
  fb.Add(y_wide, x_wide);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Add(_, _), m::Type("bits[2]"))));
}

TEST_P(NarrowingPassTest, NarrowSubKnownNegativeKeepsSignBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(1));
  auto x_wide = fb.ZeroExtend(fb.Concat({fb.Literal(UBits(1, 1)), x}), 32);
  auto y = fb.Literal(UBits(0, 32));
  fb.Subtract(y, x_wide);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Sub(_, _), m::Type("bits[3]"))));
}

TEST_P(NarrowingPassTest, AddDoNotNarrowToSameBitWidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto x_wide = fb.SignExtend(x, 33);
  auto y = fb.Literal(SBits(-1, 33));
  fb.Add(x_wide, y);
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, NarrowableSubNegative) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(4));
  auto y = fb.Param("y", p->GetBitsType(4));
  // NB The ternary qe only passes because stateless can see the extends.
  // x_wide is [0, 15]
  auto x_wide = fb.ZeroExtend(x, 32);
  // y_wide is always larger than x (range [16, 31])
  auto y_wide = fb.ZeroExtend(fb.Concat({fb.Literal(UBits(1, 1)), y}), 32);
  fb.Subtract(x_wide, y_wide);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Sub(_, _), m::Type("bits[6]"))));
}

TEST_P(NarrowingPassTest, NarrowableSubNegativeGeneric) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(4));
  auto y = fb.Param("y", p->GetBitsType(4));
  // NB The ternary qe only passes because stateless can see the extends.
  auto x_wide = fb.ZeroExtend(x, 32);
  auto y_wide = fb.ZeroExtend(y, 32);
  fb.Subtract(x_wide, y_wide);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Sub(_, _), m::Type("bits[5]"))));
}

TEST_P(NarrowingPassTest, NarrowableSubPositive) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(4));
  auto y = fb.Param("y", p->GetBitsType(4));
  auto x_wide = fb.ZeroExtend(x, 32);
  // NB The range analysis is able to see much better
  // y_wide is always larger than x
  auto y_narrow = fb.Concat({fb.Literal(UBits(1, 1)), y});
  auto y_wide = fb.ZeroExtend(y_narrow, 32);
  fb.Subtract(y_wide, x_wide);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ZeroExt(m::Sub(y_narrow.node(),
                        m::BitSlice(x_wide.node(), /*start=*/0, /*width=*/5))));
}

TEST_P(NarrowingPassTest, NarrowableNegOneBit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // -1 * -b0000000X
  auto param = fb.Param("x", p->GetBitsType(1));
  auto ext = fb.ZeroExtend(param, 32);
  fb.Negate(ext);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(m::BitSlice(ext.node(), /*start=*/0, /*width=*/1)));
}

TEST_P(NarrowingPassTest, NarrowableNegThreeBit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // -1 * -b00000XXX
  auto param = fb.Param("x", p->GetBitsType(3));
  auto ext = fb.ZeroExtend(param, 32);
  fb.Negate(ext);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::SignExt(m::Neg(m::BitSlice(ext.node(), /*start=*/0, /*width=*/4))));
}

TEST_P(NarrowingPassTest, NegOfSignExtendThatCannotBeMinVal) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param("in", p->GetBitsType(8));
  BValue const_value_10 = fb.Literal(SBits(10, 8));
  BValue const_value_3 = fb.Literal(SBits(3, 8));
  BValue comp_condition = fb.SLt(in, const_value_10);
  BValue v = fb.Select(comp_condition, const_value_10, const_value_3);
  BValue first_op = fb.Add(v, const_value_3);
  BValue second_op = fb.SMul(first_op, const_value_10);
  BValue sign_ext = fb.SignExtend(second_op, 16);
  fb.Negate(sign_ext);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_P(NarrowingPassTest, NegOfSignExtendThatCanBeMinVal) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue i = fb.Param("i", p->GetBitsType(8));
  BValue sign_ext = fb.SignExtend(i, 16);
  fb.Negate(sign_ext);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  bool expected_return_value =
      (analysis() == NarrowingPass::AnalysisType::kRangeWithContext);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(expected_return_value));
  if (expected_return_value) {
    EXPECT_THAT(
        f->return_value(),
        m::SignExt(m::Neg(AllOf(m::Type("bits[9]"), m::SignExt(i.node())))));
  }
}

TEST_P(NarrowingPassTest, UnnarrowableShift) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shra(fb.Param("in", p->GetBitsType(32)),
          fb.Param("amt", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Shra(m::Param("in"), m::Param("amt")));
}

TEST_P(NarrowingPassTest, NarrowableShift) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shll(
      fb.Param("in", p->GetBitsType(32)),
      fb.ZeroExtend(fb.Param("amt", p->GetBitsType(3)), /*new_bit_count=*/123));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::Param("in"), m::BitSlice(/*start=*/0, /*width=*/3)));
}

TEST_P(NarrowingPassTest, ShiftWithKnownZeroShiftAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shll(fb.Param("in", p->GetBitsType(32)), fb.Literal(UBits(0, 27)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("in"));
}

TEST_P(NarrowingPassTest, ShiftWithKnownOnePrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shll(fb.Param("in", p->GetBitsType(32)),
          fb.Concat({fb.Literal(UBits(0b111, 3)),
                     fb.Param("amt", p->GetBitsType(2))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false)) << f->DumpIr();
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("in"), m::Concat()));
}

TEST_P(NarrowingPassTest, ShiftWithKnownZeroPrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Shll(fb.Param("in", p->GetBitsType(32)),
          fb.Concat({fb.Literal(UBits(0b000, 3)),
                     fb.Param("amt", p->GetBitsType(2))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::Param("in"), m::BitSlice(/*start=*/0, /*width=*/2)));
}

TEST_P(NarrowingPassTest, ShiftWithKnownTrailingZerosNarrowed) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param("in", p->GetBitsType(16));
  BValue amt = fb.Param("amt", p->GetBitsType(4));
  // in_with_zeros has 8 trailing zeros and 16 + 8 = 24 bits.
  BValue in_with_zeros = fb.Concat({in, fb.Literal(UBits(0, 8))});
  fb.Shll(in_with_zeros, amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Shll(m::Type("bits[16]"), m::Param("amt")),
                        m::Literal(UBits(0, 8))));
}

TEST_P(NarrowingPassTest, ShraNarrowValueAndAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shift_val = fb.Param("val", p->GetBitsType(3));
  BValue shift_amnt = fb.Param("amnt", p->GetBitsType(3));
  // Max 6-bit signed value
  BValue shift_val_big =
      fb.Add(fb.SignExtend(shift_val, 256),
             fb.SignExtend(fb.Param("add_val", p->GetBitsType(5)), 256));
  // 4 bits.
  BValue shift_amnt_big =
      fb.And(fb.SignExtend(shift_amnt, 256), fb.Literal(UBits(0b1111, 256)));
  fb.Shra(shift_val_big, shift_amnt_big);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Shra(m::Type("bits[6]"), m::Type("bits[4]")),
                               m::Type("bits[6]"))));
}

TEST_P(NarrowingPassTest, ShrlNarrowValueAndAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shift_val = fb.Param("val", p->GetBitsType(3));
  BValue shift_amnt = fb.Param("amnt", p->GetBitsType(3));
  // Max 6-bit unsigned value
  BValue shift_val_big =
      fb.Add(fb.ZeroExtend(shift_val, 256),
             fb.ZeroExtend(fb.Param("add_val", p->GetBitsType(5)), 256));
  // 4 bits.
  BValue shift_amnt_big =
      fb.And(fb.SignExtend(shift_amnt, 256), fb.Literal(UBits(0b1111, 256)));
  fb.Shrl(shift_val_big, shift_amnt_big);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ZeroExt(AllOf(m::Shrl(m::Type("bits[6]"), m::Type("bits[4]")),
                               m::Type("bits[6]"))));
}

TEST_P(NarrowingPassTest, ShllKnownLeadingNarrowValueAndAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shift_val = fb.Param("val", p->GetBitsType(3));
  BValue shift_amnt = fb.Param("amnt", p->GetBitsType(3));
  // Max 6-bit unsigned value
  BValue shift_val_big =
      fb.Add(fb.ZeroExtend(shift_val, 256),
             fb.ZeroExtend(fb.Param("add_val", p->GetBitsType(5)), 256));
  // 4 bits max of 15.
  BValue shift_amnt_big =
      fb.And(fb.SignExtend(shift_amnt, 256), fb.Literal(UBits(0b1111, 256)));
  fb.Shll(shift_val_big, shift_amnt_big);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Literal(),
                        AllOf(m::Shll(m::Type("bits[21]"), m::Type("bits[4]")),
                              m::Type("bits[21]"))));
}

TEST_P(NarrowingPassTest, ShllUnknownLeadingNarrowValueAndAmount) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shift_val = fb.Param("val", p->GetBitsType(3));
  BValue shift_amnt = fb.Param("amnt", p->GetBitsType(3));
  // Max 6-bit signed value
  BValue shift_val_big =
      fb.Add(fb.SignExtend(shift_val, 256),
             fb.SignExtend(fb.Param("add_val", p->GetBitsType(5)), 256));
  // 4 bits max of 15.
  BValue shift_amnt_big =
      fb.And(fb.SignExtend(shift_amnt, 256), fb.Literal(UBits(0b1111, 256)));
  fb.Shll(shift_val_big, shift_amnt_big);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(AllOf(m::Shll(m::Type("bits[21]"), m::Type("bits[4]")),
                               m::Type("bits[21]"))));
}

TEST_P(NarrowingPassTest, ShiftAmountWithLeadingSignBitsNarrowed) {
  for (Op op : {Op::kShll, Op::kShrl, Op::kShra}) {
    SCOPED_TRACE(OpToString(op));
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    BValue in = fb.Param("in", p->GetBitsType(7));
    // 5-bit value sign-extended to 16 bits. Since 2^(5-1) = 16 >= 7, negative
    // values still saturate the 7-bit shift when sliced back to 5 bits.
    BValue amt = fb.SignExtend(fb.Param("amt", p->GetBitsType(5)), 16);
    fb.AddBinOp(op, in, amt);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

    ScopedVerifyEquivalence stays_equivalent{f};
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_EQ(f->return_value()->op(), op);
    EXPECT_THAT(f->return_value()->operand(0), m::Param("in"));
    EXPECT_THAT(f->return_value()->operand(1),
                m::BitSlice(amt.node(), /*start=*/0, /*width=*/5));
  }
}

TEST_P(NarrowingPassTest, ShiftAmountWithLeadingSignBitsClampedToSaturation) {
  // For width 8 (power of two), min saturating signed width is ceil(log2(8))+1
  // = 4. A 3-bit signed value cannot be narrowed to 3 bits because -1 (0b111 =
  // 7) < 8 does not saturate, whereas sign_ext(-1, 16) >= 8 does.
  for (Op op : {Op::kShll, Op::kShrl, Op::kShra}) {
    SCOPED_TRACE(OpToString(op));
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    BValue in = fb.Param("in", p->GetBitsType(8));
    BValue amt = fb.SignExtend(fb.Param("amt", p->GetBitsType(3)), 16);
    fb.AddBinOp(op, in, amt);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

    ScopedVerifyEquivalence stays_equivalent{f};
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_EQ(f->return_value()->op(), op);
    EXPECT_THAT(f->return_value()->operand(0), m::Param("in"));
    EXPECT_THAT(f->return_value()->operand(1),
                m::BitSlice(amt.node(), /*start=*/0, /*width=*/4));
  }

  // For width 9 (2^k + 1), min saturating signed width is ceil(log2(9))+1 = 5.
  // A 4-bit signed value cannot be narrowed to 4 bits because -8 (0b1000 = 8)
  // < 9 does not saturate for logical shifts.
  for (Op op : {Op::kShll, Op::kShrl, Op::kShra}) {
    SCOPED_TRACE(OpToString(op));
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    BValue in = fb.Param("in", p->GetBitsType(9));
    BValue amt = fb.SignExtend(fb.Param("amt", p->GetBitsType(4)), 16);
    fb.AddBinOp(op, in, amt);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

    ScopedVerifyEquivalence stays_equivalent{f};
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_EQ(f->return_value()->op(), op);
    EXPECT_THAT(f->return_value()->operand(0), m::Param("in"));
    EXPECT_THAT(f->return_value()->operand(1),
                m::BitSlice(amt.node(), /*start=*/0, /*width=*/5));
  }
}

TEST_P(NarrowingPassTest,
       ShiftAmountWithLeadingSignBitsAlreadyAtSaturationWidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param("in", p->GetBitsType(8));
  BValue amt = fb.SignExtend(fb.Param("amt", p->GetBitsType(2)), 4);
  fb.Shll(in, amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("in"), amt.node()));
}

TEST_P(NarrowingPassTest, ShiftAmountWithLeadingSignBitsBelowSaturationWidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param("in", p->GetBitsType(8));
  // Width 3 is below the 4-bit saturation width for 8-bit shifts (-2 = 6 < 8
  // does not saturate), so narrowing would change shift semantics.
  BValue amt = fb.SignExtend(fb.Param("amt", p->GetBitsType(2)), 3);
  fb.Shll(in, amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Shll(m::Param("in"), amt.node()));
}

TEST_P(NarrowingPassTest, ShiftAmountPrioritySelectWithLeadingSignBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param("in", p->GetBitsType(8));
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue signed_arm = fb.SignExtend(fb.Param("a", p->GetBitsType(5)), 16);
  // 11 leading zeros (11 leading sign bits), vs 12 for signed_arm, so the
  // select has 11 leading sign bits and narrows to 16 - 11 + 1 = 6 bits.
  BValue unsigned_arm =
      fb.Concat({fb.Literal(UBits(0, 11)), fb.Param("b", p->GetBitsType(5))});
  BValue amt = fb.PrioritySelect(sel, {signed_arm}, unsigned_arm);
  fb.Shll(in, amt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::Param("in"),
                      m::BitSlice(amt.node(), /*start=*/0, /*width=*/6)));
}

TEST_P(NarrowingPassTest, DynamicBitSliceNarrowerThanResult) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue slice_val = fb.Param("val", p->GetBitsType(3));
  BValue slice_start = fb.Literal(UBits(1, 12));
  fb.DynamicBitSlice(slice_val, slice_start, /*width=*/3);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ZeroExt(m::BitSlice(m::Type("bits[3]"), 1, 2)));
}

TEST_P(NarrowingPassTest, DynamicBitSliceSmallStart) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue slice_val = fb.Literal(UBits(6, 4));
  BValue slice_start = fb.Param("amnt", p->GetBitsType(1));
  fb.DynamicBitSlice(slice_val, slice_start, /*width=*/3);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::DynamicBitSlice(m::Type("bits[3]"), m::Param("amnt")));
}

TEST_P(NarrowingPassTest, DynamicBitSliceStartDomain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue slice_val = fb.Param("val", p->GetBitsType(256));
  // Max 7
  BValue slice_start = fb.Param("amnt", p->GetBitsType(3));
  fb.DynamicBitSlice(slice_val, slice_start, /*width=*/2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::DynamicBitSlice(m::Type("bits[9]"), m::Param("amnt")));
}

TEST_P(NarrowingPassTest, DynamicBitSliceLeadingZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue slice_val = fb.Param("val", p->GetBitsType(3));
  BValue slice_start = fb.Param("amnt", p->GetBitsType(3));
  // Max 6-bit unsigned value
  BValue slice_val_big =
      fb.Add(fb.ZeroExtend(slice_val, 256),
             fb.ZeroExtend(fb.Param("add_val", p->GetBitsType(5)), 256));
  // 4 bits max of 15.
  BValue slice_start_big =
      fb.And(fb.SignExtend(slice_start, 256), fb.Literal(UBits(0b1111, 256)));
  // Only actually 5 bits are even possibly interesting, rest are 0s
  fb.DynamicBitSlice(slice_val_big, slice_start_big, /*width=*/2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::DynamicBitSlice(m::Type("bits[6]"), m::Type("bits[4]")));
}

TEST_P(NarrowingPassTest, DynamicBitSliceLeadingZerosTooBig) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue slice_val = fb.Param("val", p->GetBitsType(3));
  BValue slice_start = fb.Param("amnt", p->GetBitsType(3));
  // Max 6-bit unsigned value
  BValue slice_val_big =
      fb.Add(fb.ZeroExtend(slice_val, 256),
             fb.ZeroExtend(fb.Param("add_val", p->GetBitsType(5)), 256));
  // 4 bits max of 15.
  BValue slice_start_big =
      fb.And(fb.SignExtend(slice_start, 256), fb.Literal(UBits(0b1111, 256)));
  // Only actually 5 bits are even possibly interesting, rest are 0s
  fb.DynamicBitSlice(slice_val_big, slice_start_big, /*width=*/8);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ZeroExt(m::DynamicBitSlice(
                                     m::Type("bits[6]"), m::Type("bits[4]"))));
}

TEST_P(NarrowingPassTest, DecodeWithKnownZeroIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Literal(UBits(0, 13)), /*width=*/27);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(/*value=*/1, /*width=*/27));
}

TEST_P(NarrowingPassTest, ZeroWidthDecodeWithKnownZeroIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Literal(UBits(0, 64)), /*width=*/0);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(/*value=*/0, /*width=*/0));
}

TEST_P(NarrowingPassTest, DecodeWithKnownOnePrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Concat(
      {fb.Literal(UBits(0b111, 3)), fb.Param("amt", p->GetBitsType(2))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false)) << f->DumpIr();
  EXPECT_THAT(f->return_value(), m::Decode(m::Concat()));
}

TEST_P(NarrowingPassTest, DecodeWithKnownZeroPrefix) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Decode(fb.Concat(
      {fb.Literal(UBits(0b000, 3)), fb.Param("amt", p->GetBitsType(2))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ZeroExt(m::Decode(m::BitSlice(/*start=*/0, /*width=*/2))));
}

TEST_P(NarrowingPassTest, NarrowableArrayIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayIndex(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                {fb.ZeroExtend(fb.Param("idx", p->GetBitsType(8)),
                               /*new_bit_count=*/123)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayIndex(m::Param("a"), /*indices=*/{
                                m::BitSlice(/*start=*/0, /*width=*/8)}));
}

TEST_P(NarrowingPassTest, LiteralArrayIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetArrayType(4, p->GetBitsType(32)));
  fb.ArrayIndex(a, {fb.Literal(Value(UBits(0, 32)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArrayIndex(m::Param("a"), /*indices=*/{m::Literal(UBits(0, 2))}));
}

TEST_P(NarrowingPassTest, LiteralArrayIndex3d) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* array_type = p->GetArrayType(
      42, p->GetArrayType(4, p->GetArrayType(3, p->GetBitsType(32))));
  BValue a = fb.Param("a", array_type);
  fb.ArrayIndex(
      a, {fb.Literal(Value(UBits(0, 32))), fb.Literal(Value(UBits(5, 16))),
          fb.Literal(Value(UBits(1, 64)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ArrayIndex(m::Param("a"), /*indices=*/{
                                                   m::Literal(UBits(0, 6)),
                                                   m::Literal(UBits(4, 3)),
                                                   m::Literal(UBits(1, 2))}));
}

TEST_P(NarrowingPassTest, LiteralArrayIndexOddNumberOfElements) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetArrayType(5, p->GetBitsType(32)));
  fb.ArrayIndex(a, {fb.Literal(Value(UBits(0, 32)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArrayIndex(m::Param("a"), /*indices=*/{m::Literal(UBits(0, 3))}));
}

TEST_P(NarrowingPassTest, NonzeroLiteralArrayIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayIndex(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                {fb.Literal(Value(UBits(0x0f, 8)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArrayIndex(m::Param("a"), /*indices=*/{m::Literal(UBits(0x0f, 6))}));
}

TEST_P(NarrowingPassTest, OutofBoundsLiteralArrayIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayIndex(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                {fb.Literal(Value(UBits(123, 64)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArrayIndex(m::Param("a"), /*indices=*/{m::Literal(UBits(42, 6))}));
}

TEST_P(NarrowingPassTest, NarrowableArrayIndexAllZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayIndex(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                {fb.And(fb.Param("idx", p->GetBitsType(8)),
                        fb.Literal(Value(UBits(0, 8))))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArrayIndex(m::Param("a"), /*indices=*/{m::Literal(UBits(0, 6))}));
}

TEST_P(NarrowingPassTest, NarrowableArrayUpdate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayUpdate(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                 fb.Param("v", p->GetBitsType(32)),
                 {fb.ZeroExtend(fb.Param("idx", p->GetBitsType(8)),
                                /*new_bit_count=*/123)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArrayUpdate(m::Param("a"), m::Param("v"),
                     /*indices=*/{m::BitSlice(/*start=*/0, /*width=*/8)},
                     m::NotAssumedInBounds()));
}

TEST_P(NarrowingPassTest, LiteralArrayUpdate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetArrayType(4, p->GetBitsType(32)));
  BValue v = fb.Param("v", p->GetBitsType(32));
  fb.ArrayUpdate(a, v, {fb.Literal(Value(UBits(0, 32)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("v"),
                             /*indices=*/{m::Literal(UBits(0, 2))},
                             m::AssumedInBounds()));
}

TEST_P(NarrowingPassTest, LiteralArrayUpdate3d) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* array_type = p->GetArrayType(
      42, p->GetArrayType(4, p->GetArrayType(3, p->GetBitsType(32))));
  BValue a = fb.Param("a", array_type);
  BValue v = fb.Param("v", p->GetBitsType(32));
  fb.ArrayUpdate(
      a, v,
      {fb.Literal(Value(UBits(0, 32))), fb.Literal(Value(UBits(5, 16))),
       fb.Literal(Value(UBits(1, 64)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("v"),
                             /*indices=*/
                             {m::Literal(UBits(0, 6)), m::Literal(UBits(4, 3)),
                              m::Literal(UBits(1, 2))},
                             m::NotAssumedInBounds()));
}

TEST_P(NarrowingPassTest, OutofBoundsLiteralArrayUpdate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayUpdate(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                 fb.Param("v", p->GetBitsType(32)),
                 {fb.Literal(Value(UBits(123, 64)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("v"),
                             /*indices=*/{m::Literal(UBits(42, 6))},
                             m::NotAssumedInBounds()));
}

TEST_P(NarrowingPassTest, NarrowableArrayUpdateAllZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArrayUpdate(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                 fb.Param("v", p->GetBitsType(32)),
                 {fb.And(fb.Param("idx", p->GetBitsType(8)),
                         fb.Literal(Value(UBits(0, 8))))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("v"),
                             /*indices=*/{m::Literal(UBits(0, 6))},
                             m::AssumedInBounds()));
}

TEST_P(NarrowingPassTest, NarrowableArraySlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArraySlice(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                fb.ZeroExtend(fb.Param("start", p->GetBitsType(8)),
                              /*new_bit_count=*/123),
                /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArraySlice(m::Param("a"), m::BitSlice(/*start=*/0, /*width=*/8),
                    /*width=*/4));
}

TEST_P(NarrowingPassTest, LiteralArraySlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetArrayType(42, p->GetBitsType(32)));
  fb.ArraySlice(a, fb.Literal(Value(UBits(0x0f, 8))), /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArraySlice(m::Param("a"), m::Literal(UBits(0x0f, 6)), /*width=*/4));
}

TEST_P(NarrowingPassTest, OutofBoundsLiteralArraySlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArraySlice(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                fb.Literal(Value(UBits(123, 64))), /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArraySlice(m::Param("a"), m::Literal(UBits(42, 6)), /*width=*/4));
}

TEST_P(NarrowingPassTest, NarrowableArraySliceAllZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ArraySlice(fb.Param("a", p->GetArrayType(42, p->GetBitsType(32))),
                fb.And(fb.Param("start", p->GetBitsType(8)),
                       fb.Literal(Value(UBits(0, 8)))),
                /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ArraySlice(m::Param("a"), m::Literal(UBits(0, 6)), /*width=*/4));
}

TEST_P(NarrowingPassTest, MultiplyWiderThanSumOfOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  fb.SMul(fb.Param("lhs", u8), fb.Param("rhs", u8), /*result_width=*/42);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      AllOf(m::Type("bits[42]"),
            m::SignExt(AllOf(m::Type("bits[16]"),
                             m::SMul(m::Param("lhs"), m::Param("rhs"))))));
}

TEST_P(NarrowingPassTest, MultiplyOperandsWiderThanResult) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u42 = p->GetBitsType(42);
  fb.UMul(fb.Param("lhs", u17), fb.Param("rhs", u42), /*result_width=*/9);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::UMul(AllOf(m::Type("bits[9]"),
                    m::BitSlice(m::Param("lhs"), /*start=*/0, /*width=*/9)),
              AllOf(m::Type("bits[9]"),
                    m::BitSlice(m::Param("rhs"), /*start=*/0, /*width=*/9))));
}

TEST_P(NarrowingPassTest, ExtendedUMulOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  fb.UMul(fb.ZeroExtend(fb.Param("lhs", u17), 32),
          fb.SignExtend(fb.Param("rhs", u17), 54),
          /*result_width=*/62);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // Only the zero-extend should have been elided.
  EXPECT_THAT(f->return_value(),
              m::UMul(m::Param("lhs"), m::SignExt(m::Param("rhs"))));
}

TEST_P(NarrowingPassTest, ExtendedUMulSignAgnosticToUMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  fb.UMul(fb.ZeroExtend(fb.Param("lhs", u17), 21),
          fb.SignExtend(fb.Param("rhs", u20), 21),
          /*result_width=*/21);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down.
  EXPECT_THAT(f->return_value(),
              m::UMul(m::Param("lhs"), m::SignExt(m::Param("rhs"))));
}

// Regression: repeated invocations of NarrowingPass without an interleaved DCE
// (as in a pipeline like `--passes "[ narrow(Ternary) ]"`) used to never reach
// a fixed point. Replaced nodes (e.g. by ReplaceUsesWith) are left in the
// graph as dead nodes until a DCE pass runs; narrowing such dead nodes created
// new dead nodes and reported spurious changes, so every invocation changed
// the function again. The fixed-point loop below must converge well before the
// iteration cap.
TEST_P(NarrowingPassTest, FixedPointConvergesWithoutDce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  // A live multiply by a power of two: the first invocation narrows it (umul ->
  // concat(NarrowedMult, TrailingBits)), leaving the original umul dead.
  fb.UMul(fb.ZeroExtend(fb.Param("x", u32), 256), fb.Literal(UBits(8, 256)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  bool changed = true;
  int64_t iters = 0;
  for (; changed && iters < 8; ++iters) {
    XLS_ASSERT_OK_AND_ASSIGN(changed, Run(p.get()));
  }
  // Guard against the transformation silently stopping to fire: at least the
  // first invocation must have changed the function, otherwise the fixed-point
  // check above would trivially pass.
  EXPECT_NE(iters, 0);
  EXPECT_LT(iters, 8);
}

TEST_P(NarrowingPassTest, ExtendedUMulSignAgnosticToSMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  fb.UMul(fb.ZeroExtend(fb.Param("lhs", u20), 21),
          fb.SignExtend(fb.Param("rhs", u17), 21),
          /*result_width=*/21);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The sign-extended operand should be sliced down to the sign bit, and the
  // product switched to an SMul.
  EXPECT_THAT(f->return_value(),
              m::SMul(m::ZeroExt(m::Param("lhs")), m::Param("rhs")));
}

TEST_P(NarrowingPassTest, ExtendedSMulOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  fb.SMul(fb.ZeroExtend(fb.Param("lhs", u17), 21),
          fb.SignExtend(fb.Param("rhs", u17), 23),
          /*result_width=*/29);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(f->return_value(),
              m::SMul(m::BitSlice(m::ZeroExt(m::Param("lhs")), /*start=*/0,
                                  /*width=*/18),
                      m::Param("rhs")));
}

TEST_P(NarrowingPassTest, ExtendedSMulSignAgnosticToUMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  fb.SMul(fb.ZeroExtend(fb.Param("lhs", u17), 21),
          fb.SignExtend(fb.Param("rhs", u20), 21),
          /*result_width=*/21);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down, and the product switched
  // to a UMul.
  EXPECT_THAT(f->return_value(),
              m::UMul(m::Param("lhs"), m::SignExt(m::Param("rhs"))));
}

TEST_P(NarrowingPassTest, ExtendedSMulSignAgnosticToSMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  fb.SMul(fb.ZeroExtend(fb.Param("lhs", u20), 21),
          fb.SignExtend(fb.Param("rhs", u17), 21),
          /*result_width=*/21);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The sign-extended operand should be sliced down to the sign bit.
  EXPECT_THAT(f->return_value(),
              m::SMul(m::ZeroExt(m::Param("lhs")), m::Param("rhs")));
}

TEST_P(NarrowingPassTest, PartialMultiplyWiderThanSumOfOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  BValue smulp =
      fb.SMulp(fb.Param("lhs", u8), fb.Param("rhs", u8), /*result_width=*/42);
  BValue product = fb.Add(fb.TupleIndex(smulp, 0), fb.TupleIndex(smulp, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(product));
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_THAT(f->return_value(),
              AllOf(m::Type("bits[42]"), m::SignExt(m::Type("bits[16]"))));
  EXPECT_THAT(
      f->nodes(),
      AllOf(
          // Smulp
          Contains(AllOf(m::Type("(bits[16], bits[16])"),
                         m::SMulp(m::Type("bits[8]"), m::Type("bits[8]")))),
          // Two tuple indices
          Contains(m::TupleIndex(std::optional<int64_t>(0))),
          Contains(m::TupleIndex(1)),
          // Sum
          Contains(AllOf(m::Type("bits[16]"),
                         m::Add(m::Type("bits[16]"), m::Type("bits[16]")))),
          // Return value
          Contains(
              AllOf(m::Type("bits[42]"), m::SignExt(m::Type("bits[16]"))))));
}

TEST_P(NarrowingPassTest, MultiplyWithZeroWidthOperand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue empty = fb.Concat({});
  BValue z = fb.Param("z", p->GetBitsType(0));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue s0 = fb.SMul(empty, empty, /*result_width=*/1);
  BValue s1 = fb.SMul(z, y, /*result_width=*/8);
  BValue u0 = fb.UMul(z, z, /*result_width=*/4);
  fb.Tuple({s0, s1, u0});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Literal(Value::Tuple({Value(UBits(0, 1)), Value(UBits(0, 8)),
                                       Value(UBits(0, 4))})));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, PartialMultiplySumWithZeroWidthOperand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue z = fb.Param("z", p->GetBitsType(0));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue smulp = fb.SMulp(z, z, /*result_width=*/4);
  BValue smul_sum = fb.Add(fb.TupleIndex(smulp, 0), fb.TupleIndex(smulp, 1));
  BValue umulp = fb.UMulp(z, y, /*result_width=*/8);
  BValue umul_sum = fb.Add(fb.TupleIndex(umulp, 0), fb.TupleIndex(umulp, 1));
  fb.Tuple({smul_sum, umul_sum});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Literal(Value::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))})));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, PartialMultiplyOperandsWiderThanResult) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u42 = p->GetBitsType(42);
  fb.UMulp(fb.Param("lhs", u17), fb.Param("rhs", u42), /*result_width=*/9);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::UMulp(AllOf(m::Type("bits[9]"),
                     m::BitSlice(m::Param("lhs"), /*start=*/0, /*width=*/9)),
               AllOf(m::Type("bits[9]"),
                     m::BitSlice(m::Param("rhs"), /*start=*/0, /*width=*/9))));
}

TEST_P(NarrowingPassTest, ExtendedUMulpOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  BValue mul = fb.UMulp(fb.ZeroExtend(fb.Param("lhs", u17), 32),
                        fb.SignExtend(fb.Param("rhs", u17), 54),
                        /*result_width=*/62);
  fb.Add(fb.TupleIndex(mul, 0), fb.TupleIndex(mul, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // Only the zero-extend should have been elided.
  auto mul_match = m::UMulp(m::Param("lhs"), m::SignExt(m::Param("rhs")));
  EXPECT_THAT(f->return_value(),
              m::Add(m::TupleIndex(mul_match, 0), m::TupleIndex(mul_match, 1)));
}

TEST_P(NarrowingPassTest, ExtendedUMulpSignAgnosticToUMulp) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  BValue prod = fb.UMulp(fb.ZeroExtend(fb.Param("lhs", u17), 21),
                         fb.SignExtend(fb.Param("rhs", u20), 21),
                         /*result_width=*/21);
  fb.Add(fb.TupleIndex(prod, 0), fb.TupleIndex(prod, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down.
  EXPECT_THAT(f->return_value(),
              m::Add(m::TupleIndex(m::UMulp(m::Param("lhs"),
                                            m::SignExt(m::Param("rhs")))),
                     m::TupleIndex()));
}

TEST_P(NarrowingPassTest, ExtendedUMulpSignAgnosticToSMulp) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  BValue prod = fb.UMulp(fb.ZeroExtend(fb.Param("lhs", u20), 21),
                         fb.SignExtend(fb.Param("rhs", u17), 21),
                         /*result_width=*/21);
  fb.Add(fb.TupleIndex(prod, 0), fb.TupleIndex(prod, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The sign-extended operand should be sliced down to the sign bit, and the
  // product switched to an SMulp.
  EXPECT_THAT(f->return_value(),
              m::Add(m::TupleIndex(m::SMulp(m::ZeroExt(m::Param("lhs")),
                                            m::Param("rhs"))),
                     m::TupleIndex()));
}

TEST_P(NarrowingPassTest, ExtendedSMulpOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  BValue mul = fb.SMulp(fb.ZeroExtend(fb.Param("lhs", u17), 21),
                        fb.SignExtend(fb.Param("rhs", u17), 23),
                        /*result_width=*/29);
  fb.Add(fb.TupleIndex(mul, 0), fb.TupleIndex(mul, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  auto mul_match =
      m::SMulp(m::BitSlice(m::ZeroExt(m::Param("lhs")), /*start=*/0,
                           /*width=*/18),
               m::Param("rhs"));
  EXPECT_THAT(f->return_value(),
              m::Add(m::TupleIndex(mul_match, 0), m::TupleIndex(mul_match, 1)));
}

TEST_P(NarrowingPassTest, ExtendedSMulpSignAgnosticToUMulp) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  BValue prod = fb.SMulp(fb.ZeroExtend(fb.Param("lhs", u17), 21),
                         fb.SignExtend(fb.Param("rhs", u20), 21),
                         /*result_width=*/21);
  fb.Add(fb.TupleIndex(prod, 0), fb.TupleIndex(prod, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down, and the product switched
  // to a UMulp.
  EXPECT_THAT(f->return_value(),
              m::Add(m::TupleIndex(m::UMulp(m::Param("lhs"),
                                            m::SignExt(m::Param("rhs")))),
                     m::TupleIndex()));
}

TEST_P(NarrowingPassTest, ExtendedSMulpSignAgnosticToSMulp) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u17 = p->GetBitsType(17);
  Type* u20 = p->GetBitsType(20);
  BValue prod = fb.SMulp(fb.ZeroExtend(fb.Param("lhs", u20), 21),
                         fb.SignExtend(fb.Param("rhs", u17), 21),
                         /*result_width=*/21);
  fb.Add(fb.TupleIndex(prod, 0), fb.TupleIndex(prod, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The sign-extended operand should be sliced down to the sign bit.
  EXPECT_THAT(f->return_value(),
              m::Add(m::TupleIndex(m::SMulp(m::ZeroExt(m::Param("lhs")),
                                            m::Param("rhs"))),
                     m::TupleIndex()));
}

TEST_P(NarrowingPassTest, UMulTrailingZerosRight) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue l = fb.Param("l", p->GetBitsType(20));
  BValue r = fb.Param("r", p->GetBitsType(16));
  BValue r_wide = fb.Shll(fb.ZeroExtend(r, 20), fb.Literal(UBits(4, 3)));
  fb.UMul(l, r_wide, 40);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::UMul(l.node(),
                        m::BitSlice(r_wide.node(), /*start=*/4, /*width=*/16)),
                m::Literal(UBits(0, 4))));
}

TEST_P(NarrowingPassTest, UMulTrailingZerosLeft) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue l = fb.Param("l", p->GetBitsType(16));
  BValue r = fb.Param("r", p->GetBitsType(20));
  BValue l_wide = fb.Shll(fb.ZeroExtend(l, 20), fb.Literal(UBits(4, 3)));
  fb.UMul(l_wide, r, 40);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::UMul(m::BitSlice(l_wide.node(), /*start=*/4, /*width=*/16),
                        r.node()),
                m::Literal(UBits(0, 4))));
}

TEST_P(NarrowingPassTest, UMulTrailingZerosBoth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue l = fb.Param("l", p->GetBitsType(4));
  BValue r = fb.Param("r", p->GetBitsType(4));
  BValue l_wide = fb.Shll(fb.ZeroExtend(l, 10), fb.Literal(UBits(6, 3)));
  BValue r_wide = fb.Shll(fb.ZeroExtend(r, 10), fb.Literal(UBits(6, 3)));
  fb.UMul(l_wide, r_wide, 20);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::UMul(m::BitSlice(l_wide.node(), /*start=*/6, /*width=*/4),
                        m::BitSlice(r_wide.node(), /*start=*/6, /*width=*/4)),
                m::Literal(UBits(0, 12))));
}

TEST_P(NarrowingPassTest, SMulTrailingZerosRight) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue l = fb.Param("l", p->GetBitsType(20));
  BValue r = fb.Param("r", p->GetBitsType(16));
  BValue r_wide = fb.Shll(fb.ZeroExtend(r, 20), fb.Literal(UBits(4, 3)));
  fb.SMul(l, r_wide, 40);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::SMul(l.node(),
                        m::BitSlice(r_wide.node(), /*start=*/4, /*width=*/16)),
                m::Literal(UBits(0, 4))));
}

TEST_P(NarrowingPassTest, SMulTrailingZerosLeft) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue l = fb.Param("l", p->GetBitsType(16));
  BValue r = fb.Param("r", p->GetBitsType(20));
  BValue l_wide = fb.Shll(fb.ZeroExtend(l, 20), fb.Literal(UBits(4, 3)));
  fb.SMul(l_wide, r, 40);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::SMul(m::BitSlice(l_wide.node(), /*start=*/4, /*width=*/16),
                        r.node()),
                m::Literal(UBits(0, 4))));
}

TEST_P(NarrowingPassTest, SMulTrailingZerosBoth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue l = fb.Param("l", p->GetBitsType(4));
  BValue r = fb.Param("r", p->GetBitsType(4));
  BValue l_wide = fb.Shll(fb.ZeroExtend(l, 10), fb.Literal(UBits(6, 3)));
  BValue r_wide = fb.Shll(fb.ZeroExtend(r, 10), fb.Literal(UBits(6, 3)));
  fb.SMul(l_wide, r_wide, 20);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // The zero-extended operand should be sliced down to the (zero) sign bit.
  EXPECT_THAT(
      f->return_value(),
      m::Concat(m::SMul(m::BitSlice(l_wide.node(), /*start=*/6, /*width=*/4),
                        m::BitSlice(r_wide.node(), /*start=*/6, /*width=*/4)),
                m::Literal(UBits(0, 12))));
}

TEST_P(NarrowingPassTest, UnsignedCompareWithKnownZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u23 = p->GetBitsType(23);
  fb.UGt(fb.ZeroExtend(fb.Param("lhs", p->GetBitsType(17)), 42),
         fb.ZeroExtend(fb.Param("rhs", u23), 42));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::UGt(m::Type(u23), m::Type(u23)));
}

TEST_P(NarrowingPassTest, LeadingZerosOfUnsignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.UGt(fb.ZeroExtend(fb.Param("lhs", p->GetBitsType(17)), 42),
         fb.ZeroExtend(fb.Param("rhs", p->GetBitsType(23)), 42));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::UGt(
          m::BitSlice(m::ZeroExt(m::Param("lhs")), /*start=*/0, /*width=*/23),
          m::BitSlice(m::ZeroExt(m::Param("rhs")), /*start=*/0, /*width=*/23)));
}

TEST_P(NarrowingPassTest, LeadingZerosOneOneSideOfUnsignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // Leading zeros on only one side of the unsigned comparison should not result
  // in any transformation.
  fb.UGt(fb.Param("lhs", p->GetBitsType(42)),
         fb.ZeroExtend(fb.Param("rhs", p->GetBitsType(23)), 42));
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, MatchedLeadingBitsOfUnsignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.ULe(fb.Concat({fb.Literal(UBits(0b001101, 6)),
                    fb.Param("lhs", p->GetBitsType(13))}),
         fb.Concat({fb.Literal(UBits(0b0011, 4)),
                    fb.Param("rhs", p->GetBitsType(15))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ULe(m::BitSlice(m::Concat(), /*start=*/0, /*width=*/15),
                     m::BitSlice(m::Concat(), /*start=*/0, /*width=*/15)));
}

TEST_P(NarrowingPassTest, MatchedLeadingAndTrailingBitsOfUnsignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // Four matching leading bits and five irrelevant trailing bits (bits 0..2 and
  // 4 match, and bit 3 has lhs=0 <= rhs=1, so all 5 trailing bits satisfy
  // lhs_lo <= rhs_lo for ULe).
  fb.ULe(fb.Concat({fb.Literal(UBits(0b001101, 6)),
                    fb.Param("lhs", p->GetBitsType(13)),
                    fb.Literal(UBits(0b10101, 5))}),
         fb.Concat({fb.Literal(UBits(0b0011, 4)),
                    fb.Param("rhs", p->GetBitsType(15)),
                    fb.Literal(UBits(0b11101, 5))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ULe(m::BitSlice(m::Concat(), /*start=*/5, /*width=*/15),
                     m::BitSlice(m::Concat(), /*start=*/5, /*width=*/15)));
}

TEST_P(NarrowingPassTest, OrderedUnsignedCompareIrrelevantTrailingBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue a = fb.Param("a", p->GetBitsType(6));
  BValue b = fb.Param("b", p->GetBitsType(8));
  // 0x58 = 0b0101_1000 (3 trailing zeros), 0x57 = 0b0101_0111 (3 trailing ones)
  BValue ult_c = fb.ULt(x, fb.Literal(UBits(0x58, 8)));
  BValue uge_c = fb.UGe(x, fb.Literal(UBits(0x58, 8)));
  BValue ugt_c = fb.UGt(x, fb.Literal(UBits(0x57, 8)));
  BValue ule_c = fb.ULe(x, fb.Literal(UBits(0x57, 8)));
  // Known-one trailing bits on LHS of ULt and known-zero trailing bits on LHS
  // of UGt are also irrelevant.
  BValue ult_lhs_ones = fb.ULt(fb.Concat({a, fb.Literal(UBits(0b11, 2))}), b);
  BValue ugt_lhs_zeros = fb.UGt(fb.Concat({a, fb.Literal(UBits(0b00, 2))}), b);
  // Stop where trailing bits can flip the tie: ULe(a ++ 0b1101, b ++ 0b0101)
  // only strips the 3 matching LSBs, not bit 3.
  BValue ule_stop = fb.ULe(fb.Concat({fb.Param("p", p->GetBitsType(4)),
                                      fb.Literal(UBits(0b1101, 4))}),
                           fb.Concat({fb.Param("q", p->GetBitsType(4)),
                                      fb.Literal(UBits(0b0101, 4))}));
  fb.Tuple({ult_c, uge_c, ugt_c, ule_c, ult_lhs_ones, ugt_lhs_zeros, ule_stop});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::ULt(m::BitSlice(x.node(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Literal(0x58), /*start=*/3, /*width=*/5)),
               m::UGe(m::BitSlice(x.node(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Literal(0x58), /*start=*/3, /*width=*/5)),
               m::UGt(m::BitSlice(x.node(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Literal(0x57), /*start=*/3, /*width=*/5)),
               m::ULe(m::BitSlice(x.node(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Literal(0x57), /*start=*/3, /*width=*/5)),
               m::ULt(m::BitSlice(m::Concat(), /*start=*/2, /*width=*/6),
                      m::BitSlice(b.node(), /*start=*/2, /*width=*/6)),
               m::UGt(m::BitSlice(m::Concat(), /*start=*/2, /*width=*/6),
                      m::BitSlice(b.node(), /*start=*/2, /*width=*/6)),
               m::ULe(m::BitSlice(m::Concat(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Concat(), /*start=*/3, /*width=*/5))));
}

TEST_P(NarrowingPassTest,
       OrderedSignedCompareIrrelevantTrailingBitsPreservesSignBit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  // -8 = 0b1111_1000 (3 trailing zeros), -9 = 0b1111_0111 (3 trailing ones).
  // 0 and -1 have 7 irrelevant trailing bits; the sign bit must be preserved.
  BValue slt_neg8 = fb.SLt(x, fb.Literal(SBits(-8, 8)));
  BValue sge_zero = fb.SGe(x, fb.Literal(SBits(0, 8)));
  BValue sgt_neg9 = fb.SGt(x, fb.Literal(SBits(-9, 8)));
  BValue sgt_neg1 = fb.SGt(x, fb.Literal(SBits(-1, 8)));
  BValue sle_63 = fb.SLe(x, fb.Literal(SBits(63, 8)));
  fb.Tuple({slt_neg8, sge_zero, sgt_neg9, sgt_neg1, sle_63});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::SLt(m::BitSlice(x.node(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Literal(), /*start=*/3, /*width=*/5)),
               m::SGe(m::BitSlice(x.node(), /*start=*/7, /*width=*/1),
                      m::BitSlice(m::Literal(), /*start=*/7, /*width=*/1)),
               m::SGt(m::BitSlice(x.node(), /*start=*/3, /*width=*/5),
                      m::BitSlice(m::Literal(), /*start=*/3, /*width=*/5)),
               m::SGt(m::BitSlice(x.node(), /*start=*/7, /*width=*/1),
                      m::BitSlice(m::Literal(), /*start=*/7, /*width=*/1)),
               m::SLe(m::BitSlice(x.node(), /*start=*/6, /*width=*/2),
                      m::BitSlice(m::Literal(), /*start=*/6, /*width=*/2))));
}

TEST_P(NarrowingPassTest, EqAndNeDoNotStripMismatchedTrailingZerosOrOnes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.Tuple({fb.Eq(x, fb.Literal(UBits(0x58, 8))),
            fb.Ne(x, fb.Literal(UBits(0x57, 8)))});
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, LeadingZerosSignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.SGt(fb.ZeroExtend(fb.Param("lhs", p->GetBitsType(17)), 42),
         fb.ZeroExtend(fb.Param("rhs", p->GetBitsType(23)), 42));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // Signed comparison with zero-extended operands becomes an unsigned
      // comparison.
      m::UGt(
          m::BitSlice(m::ZeroExt(m::Param("lhs")), /*start=*/0, /*width=*/23),
          m::BitSlice(m::ZeroExt(m::Param("rhs")), /*start=*/0, /*width=*/23)));
}

TEST_P(NarrowingPassTest, LeadingOnesOfSignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.SLe(fb.Concat({fb.Literal(UBits(0b111101, 6)),
                    fb.Param("lhs", p->GetBitsType(12))}),
         fb.Concat({fb.Literal(UBits(0b111, 3)),
                    fb.Param("rhs", p->GetBitsType(15))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // Signed comparison with known equal MSB becomes unsigned comparison.
      m::ULe(m::BitSlice(m::Concat(), /*start=*/0, /*width=*/15),
             m::BitSlice(m::Concat(), /*start=*/0, /*width=*/15)));
}

TEST_P(NarrowingPassTest, SignExtendedOperandsOfSignedCompare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.SGe(fb.SignExtend(fb.Param("lhs", p->GetBitsType(17)), 42),
         fb.SignExtend(fb.Param("rhs", p->GetBitsType(23)), 42));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::SGe(
          m::BitSlice(m::SignExt(m::Param("lhs")), /*start=*/0, /*width=*/23),
          m::BitSlice(m::SignExt(m::Param("rhs")), /*start=*/0, /*width=*/23)));
}

TEST_P(NarrowingPassTest, SignedCompareSignExtendComparedWithLiteral) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_ge_lit = fb.SGe(fb.SignExtend(fb.Param("x", p->GetBitsType(17)), 42),
                           fb.Literal(UBits(0, 42)));
  BValue lit_ge_x =
      fb.SGe(fb.Literal(UBits(0, 42)),
             fb.SignExtend(fb.Param("y", p->GetBitsType(17)), 42));
  fb.Concat({x_ge_lit, lit_ge_x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // `x >= 0` narrows directly to the sign bit (41 trailing zeros on RHS);
      // `0 >= y` narrows to the 17-bit sign-extended width.
      m::Concat(m::SGe(m::BitSlice(m::SignExt(m::Param("x")),
                                   /*start=*/41, /*width=*/1),
                       m::BitSlice(m::Literal(0), /*start=*/41, /*width=*/1)),
                m::SGe(m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17),
                       m::BitSlice(m::SignExt(m::Param("y")), /*start=*/0,
                                   /*width=*/17))));
}

TEST_P(NarrowingPassTest, SignedCompareZeroExtendComparedWithLiteral) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_gt_lit = fb.SGt(fb.ZeroExtend(fb.Param("x", p->GetBitsType(17)), 42),
                           fb.Literal(UBits(0, 42)));
  BValue lit_lt_x =
      fb.SLt(fb.Literal(UBits(0, 42)),
             fb.ZeroExtend(fb.Param("y", p->GetBitsType(17)), 42));
  fb.Concat({x_gt_lit, lit_lt_x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // The bit-slices would be removed later by the optimization pipeline.
      // Signed comparison with zero-extended operands becomes unsigned
      // comparison.
      m::Concat(m::UGt(m::BitSlice(m::ZeroExt(m::Param("x")),
                                   /*start=*/0, /*width=*/17),
                       m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17)),
                m::ULt(m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17),
                       m::BitSlice(m::ZeroExt(m::Param("y")), /*start=*/0,
                                   /*width=*/17))));
}

TEST_P(NarrowingPassTest, SignedCompareZeroExtendComparedWithSignExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_gt_y = fb.SGt(fb.ZeroExtend(fb.Param("x", p->GetBitsType(17)), 42),
                         fb.SignExtend(fb.Param("y", p->GetBitsType(19)), 42));
  BValue a_lt_b = fb.SLt(fb.ZeroExtend(fb.Param("a", p->GetBitsType(19)), 42),
                         fb.SignExtend(fb.Param("b", p->GetBitsType(17)), 42));
  fb.Concat({x_gt_y, a_lt_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // The bit-slices would be removed later by the optimization pipeline.
      m::Concat(m::SGt(m::BitSlice(m::ZeroExt(m::Param("x")),
                                   /*start=*/0, /*width=*/19),
                       m::BitSlice(m::SignExt(m::Param("y")), /*start=*/0,
                                   /*width=*/19)),
                m::SLt(m::BitSlice(m::ZeroExt(m::Param("a")),
                                   /*start=*/0, /*width=*/20),
                       m::BitSlice(m::SignExt(m::Param("b")), /*start=*/0,
                                   /*width=*/20))));
}

TEST_P(NarrowingPassTest, SignExtendAdd) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Add(fb.SignExtend(fb.Param("foo", p->GetBitsType(8)), 128),
         fb.Literal(UBits(1, 128)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::SignExt(AllOf(m::Add(_, _), m::Type("bits[9]"))),
                    m::Type("bits[128]")));
}

TEST_P(NarrowingPassTest, SignExtendAddTree) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u3 = p->GetBitsType(3);
  fb.Add(fb.Add(fb.SignExtend(fb.Param("a", u3), 32),
                fb.SignExtend(fb.Param("b", u3), 32)),
         fb.Add(fb.SignExtend(fb.Param("c", u3), 32),
                fb.SignExtend(fb.Param("d", u3), 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::SignExt(AllOf(m::Add(_, _), m::Type("bits[5]"))),
                    m::Type("bits[32]")));
}

TEST_P(NarrowingPassTest, AddNegativeNumber) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Add(fb.ZeroExtend(fb.Param("foo", p->GetBitsType(8)), 128),
         fb.Concat(
             {fb.Literal(SBits(-1, 124)), fb.Param("bar", p->GetBitsType(4))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::SignExt(AllOf(m::Add(_, _), m::Type("bits[9]"))),
                    m::Type("bits[128]")));
}

TEST_P(NarrowingPassTest, UnsignedCompareSignExtendComparedWithLiteral) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_gt_lit = fb.UGt(fb.SignExtend(fb.Param("x", p->GetBitsType(17)), 42),
                           fb.Literal(UBits(0, 42)));
  BValue lit_lt_x =
      fb.ULt(fb.Literal(UBits(0, 42)),
             fb.SignExtend(fb.Param("y", p->GetBitsType(17)), 42));
  fb.Concat({x_gt_lit, lit_lt_x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // The bit-slices would be removed later by the optimization pipeline.
      m::Concat(m::UGt(m::BitSlice(m::SignExt(m::Param("x")),
                                   /*start=*/0, /*width=*/17),
                       m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17)),
                m::ULt(m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17),
                       m::BitSlice(m::SignExt(m::Param("y")), /*start=*/0,
                                   /*width=*/17))));
}

TEST_P(NarrowingPassTest, UnsignedCompareZeroExtendComparedWithLiteral) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_gt_lit = fb.UGt(fb.ZeroExtend(fb.Param("x", p->GetBitsType(17)), 42),
                           fb.Literal(UBits(0, 42)));
  BValue lit_lt_x =
      fb.ULt(fb.Literal(UBits(0, 42)),
             fb.ZeroExtend(fb.Param("y", p->GetBitsType(17)), 42));
  fb.Concat({x_gt_lit, lit_lt_x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // The bit-slices would be removed later by the optimization pipeline.
      m::Concat(m::UGt(m::BitSlice(m::ZeroExt(m::Param("x")),
                                   /*start=*/0, /*width=*/17),
                       m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17)),
                m::ULt(m::BitSlice(m::Literal(0), /*start=*/0, /*width=*/17),
                       m::BitSlice(m::ZeroExt(m::Param("y")), /*start=*/0,
                                   /*width=*/17))));
}

TEST_P(NarrowingPassTest, UnsignedCompareZeroExtendComparedWithSignExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_gt_y = fb.UGt(fb.ZeroExtend(fb.Param("x", p->GetBitsType(17)), 42),
                         fb.SignExtend(fb.Param("y", p->GetBitsType(19)), 42));
  BValue a_lt_b = fb.ULt(fb.ZeroExtend(fb.Param("a", p->GetBitsType(19)), 42),
                         fb.SignExtend(fb.Param("b", p->GetBitsType(17)), 42));
  fb.Concat({x_gt_y, a_lt_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // The bit-slices would be removed later by the optimization pipeline.
      m::Concat(m::UGt(m::BitSlice(m::ZeroExt(m::Param("x")),
                                   /*start=*/0, /*width=*/19),
                       m::BitSlice(m::SignExt(m::Param("y")), /*start=*/0,
                                   /*width=*/19)),
                m::ULt(m::BitSlice(m::ZeroExt(m::Param("a")),
                                   /*start=*/0, /*width=*/20),
                       m::BitSlice(m::SignExt(m::Param("b")), /*start=*/0,
                                   /*width=*/20))));
}

TEST_P(NarrowingPassTest, SignedCompareWithKnownMSBs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x_gt_y = fb.SGt(fb.Concat({fb.Literal(Value(UBits(0, 1))),
                                    fb.Param("x", p->GetBitsType(17))}),
                         fb.Literal(Value(UBits(0, 18))));
  BValue lit_lt_a = fb.SLt(fb.Literal(Value(UBits(0x80000ull, 20))),
                           fb.Concat({fb.Literal(Value(UBits(2, 2))),
                                      fb.Param("a", p->GetBitsType(18))}));
  BValue lit_lt_b = fb.SLt(fb.Literal(Value(UBits(0x80000ull, 20))),
                           fb.Concat({fb.Literal(Value(UBits(1, 1))),
                                      fb.Param("b", p->GetBitsType(19))}));
  fb.Concat({x_gt_y, lit_lt_a, lit_lt_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence stays_equivalent{f};
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      // Signed comparisons with known-equal MSBs become unsigned comparisons.
      m::Concat(m::UGt(m::BitSlice(m::Concat(m::Literal(0), m::Param("x")),
                                   /*start=*/0, /*width=*/17),
                       m::BitSlice(m::Literal(0))),
                m::ULt(m::BitSlice(m::Literal(0x80000ull)),
                       m::BitSlice(m::Concat(m::Literal(2), m::Param("a")),
                                   /*start=*/0, /*width=*/18)),
                m::ULt(m::BitSlice(m::Literal(0x80000ull)),
                       m::BitSlice(m::Concat(m::Literal(1), m::Param("b")),
                                   /*start=*/0,
                                   /*width=*/19))));
}

TEST_P(NarrowingPassTest, AddWithLeadingZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Add(fb.ZeroExtend(fb.Param("lhs", p->GetBitsType(10)), 42),
         fb.ZeroExtend(fb.Param("rhs", p->GetBitsType(30)), 42));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ZeroExt(m::Add(m::BitSlice(m::ZeroExt(m::Param("lhs")),
                                            /*start=*/0, /*width=*/31),
                                m::BitSlice(m::ZeroExt(m::Param("rhs")),
                                            /*start=*/0, /*width=*/31))));
}

TEST_P(NarrowingPassTest, AddWithOnlyOneOperandLeadingZeros) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Add(fb.Param("lhs", p->GetBitsType(42)),
         fb.ZeroExtend(fb.Param("rhs", p->GetBitsType(30)), 42));
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, ArrayIndexWithAllSameValue) {
  // An array index that, under range analysis, is determined to always index
  // into positions in the array that all have the same precisely known value,
  // should be replaced with a literal containing that value.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue index = fb.Select(fb.Param("selector", p->GetBitsType(2)),
                           {
                               fb.Literal(Value(UBits(4, 4))),
                               fb.Literal(Value(UBits(7, 4))),
                               fb.Literal(Value(UBits(2, 4))),
                               fb.Literal(Value(UBits(6, 4))),
                           },
                           std::nullopt);
  BValue array = fb.Array(
      {
          fb.Literal(Value(UBits(500, 32))),
          fb.Literal(Value(UBits(501, 32))),
          fb.Literal(Value(UBits(600, 32))),
          fb.Literal(Value(UBits(503, 32))),
          fb.Literal(Value(UBits(600, 32))),
          fb.Literal(Value(UBits(505, 32))),
          fb.Literal(Value(UBits(600, 32))),
          fb.Literal(Value(UBits(600, 32))),
          fb.Literal(Value(UBits(508, 32))),
          fb.Literal(Value(UBits(509, 32))),
      },
      p->GetBitsType(32));
  fb.ArrayIndex(array, {index});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  if (analysis() == NarrowingPass::AnalysisType::kRange) {
    ScopedVerifyEquivalence sve(f);
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Literal(600));
  }
}

TEST_P(NarrowingPassTest, ConvertArrayIndexToSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue index = fb.Select(
      fb.Param("s", p->GetBitsType(1)),
      /*cases=*/
      {fb.Literal(Value(UBits(3, 4))), fb.Literal(Value(UBits(7, 4)))},
      /*default_value=*/std::nullopt);
  BValue array = fb.Literal(Value::ArrayOrDie({
      Value(UBits(0, 4)),
      Value(UBits(1, 4)),
      Value(UBits(2, 4)),
      Value(UBits(3, 4)),
      Value(UBits(4, 4)),
      Value(UBits(5, 4)),
      Value(UBits(6, 4)),
      Value(UBits(7, 4)),
      Value(UBits(8, 4)),
      Value(UBits(9, 4)),
  }));
  fb.ArrayIndex(array, /*indices=*/{index});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  if (analysis() == NarrowingPass::AnalysisType::kRange) {
    ScopedVerifyEquivalence sve(f);
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::Select(m::And(m::Eq(index.node(), m::Literal(7))),
                          /*cases=*/
                          {
                              m::ArrayIndex(array.node(), {m::Literal(3)}),
                              m::ArrayIndex(array.node(), {m::Literal(7)}),
                          },
                          /*default_value=*/std::nullopt));
  }
}

TEST_P(NarrowingPassTest, SideEffectfulButNarrowable) {
  auto p = CreatePackage();
  Block* to_instantiate = nullptr;
  {
    BlockBuilder bb("to_instantiate", p.get());
    bb.OutputPort("output", bb.Literal(UBits(0, 0)));
    XLS_ASSERT_OK_AND_ASSIGN(to_instantiate, bb.Build());
  }
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * instantiation,
      bb.block()->AddBlockInstantiation("instantiation", to_instantiate));
  bb.InstantiationOutput(instantiation, "output");
  XLS_ASSERT_OK(bb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, KnownZeroValueGateRemoved) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("x", p->GetBitsType(1));
  BValue known_zero = fb.Literal(UBits(0, 8));
  fb.Gate(param, known_zero);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 8)));
}

TEST_P(NarrowingPassTest, KnownNonZeroGateConditionRemovedIfConstant) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Literal(UBits(12, 8));
  BValue known_nonzero = fb.Literal(UBits(1, 1));
  fb.Gate(known_nonzero, param);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(f->return_value(), m::Literal(UBits(12, 8)));
}

TEST_P(NarrowingPassTest, KnownZeroGateConditionRemoved) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("x", p->GetBitsType(8));
  BValue known_zero = fb.Literal(UBits(0, 1));
  fb.Gate(known_zero, param);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 8)));
}

TEST_P(NarrowingPassTest, NarrowableArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("s", p->GetBitsType(4));
  BValue array = fb.Literal(Value::ArrayOrDie({
      Value(UBits(1, 32)),
      Value(UBits(3, 32)),
      Value(UBits(5, 32)),
      Value(UBits(7, 32)),
      Value(UBits(11, 32)),
      Value(UBits(13, 32)),
      Value(UBits(15, 32)),
      Value(UBits((uint64_t{1U} << 20) + 1, 32)),
  }));
  fb.ArrayIndex(array, /*indices=*/{param});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Literal(UBits(0, 11)),
                        m::BitSlice(m::ArrayIndex(m::Literal(), {_}), 3, 1),
                        m::Literal(UBits(0, 16)),
                        m::BitSlice(m::ArrayIndex(m::Literal(), {_}), 0, 3),
                        m::Literal(UBits(1, 1))));
}

TEST_P(NarrowingPassTest, EliminableArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("s", p->GetBitsType(7));
  std::vector<Value> array_elements(118, Value(UBits(0, 8)));
  BValue array = fb.Literal(Value::ArrayOrDie(array_elements));
  fb.ArrayIndex(array, /*indices=*/{param});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 8)));
}

TEST_F(ContextNarrowingPassTest, ExactMatch) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(64));
  BValue lit_10 = fb.Literal(UBits(10, 64));
  BValue add_10 = fb.Add(param, lit_10);
  BValue result = fb.Select(param, {lit_10, add_10, lit_10, add_10}, lit_10);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_EQ(f->return_value(), result.node());
  ASSERT_THAT(result.node(),
              m::Select(param.node(),
                        {m::Literal(UBits(10, 64)), m::Literal(UBits(11, 64)),
                         m::Literal(UBits(10, 64)), m::Literal(UBits(13, 64))},
                        m::Literal(UBits(10, 64))))
      << f->DumpIr();
}

TEST_F(ContextNarrowingPassTest, ExactMatchWithEq) {
  auto p = CreatePackage();
  // fn (x) { if (x == 10) { x + 10 } else { 13 } }
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(64));
  BValue lit_10 = fb.Literal(UBits(10, 64));
  BValue add_10 = fb.Add(param, lit_10);
  BValue result =
      fb.Select(fb.Eq(param, lit_10), {fb.Literal(UBits(13, 64)), add_10});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_EQ(f->return_value(), result.node());
  ASSERT_THAT(result.node(), m::Select(m::Eq(m::Param(), m::Literal()),
                                       {m::Literal(UBits(13, 64)),
                                        m::Literal(UBits(20, 64))}));
}

TEST_F(ContextNarrowingPassTest, ExactMatchWithEq2) {
  auto p = CreatePackage();
  // fn (x) { if (x == 10) { x + 10 } else { x } }
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(64));
  BValue lit_10 = fb.Literal(UBits(10, 64));
  BValue add_10 = fb.Add(param, lit_10);
  BValue result = fb.Select(fb.Eq(param, lit_10), {param, add_10});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_EQ(f->return_value(), result.node());
  ASSERT_THAT(result.node(),
              m::Select(m::Eq(m::Param(), m::Literal()),
                        {param.node(), m::Literal(UBits(20, 64))}));
}

TEST_F(ContextNarrowingPassTest, MaxSizeShift) {
  auto p = CreatePackage();
  // fn (x:u64, y:u64) { if (x < 4) { y << x } else { y } }
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(64));
  BValue y = fb.Param("y", p->GetBitsType(64));
  BValue lit_4 = fb.Literal(UBits(4, 64));
  BValue shift_l = fb.Shll(y, x);
  BValue cond = fb.ULt(x, lit_4);
  BValue result = fb.Select(cond, {y, shift_l});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_EQ(f->return_value(), result.node());
  ASSERT_THAT(
      result.node(),
      m::Select(m::ULt(m::BitSlice(m::Param("x"), /*start=*/2, /*width=*/62),
                       m::BitSlice(m::Literal(UBits(4, 64)), /*start=*/2,
                                   /*width=*/62)),
                {m::Param("y"),
                 m::Shll(m::Param("y"), m::BitSlice(m::Param("x"), 0, 2))}));
}

TEST_F(ContextNarrowingPassTest, KnownSmallAdd) {
  auto p = CreatePackage();
  // fn (x:u64, y:u4) { if (x < 4) { (y as u64) + x } else { x } }
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(64));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue lit_4 = fb.Literal(UBits(4, 64));
  BValue add = fb.Add(fb.ZeroExtend(y, 64), x);
  BValue cond = fb.ULt(x, lit_4);
  BValue result = fb.Select(cond, {x, add});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_EQ(f->return_value(), result.node());
  ASSERT_THAT(
      result.node(),
      m::Select(m::ULt(m::BitSlice(m::Param("x"), /*start=*/2, /*width=*/62),
                       m::BitSlice(m::Literal(UBits(4, 64)), /*start=*/2,
                                   /*width=*/62)),
                {m::Param("x"), m::ZeroExt()}))
      << f->DumpIr();
}

TEST_F(ContextNarrowingPassTest,
       ArrayBoundsPreservedAfterTrailingBitCompareNarrowing) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(16));
  fb.ArrayIndex(fb.Param("arr", p->GetArrayType(10, p->GetBitsType(32))),
                {fb.Select(fb.ULt(idx, fb.Literal(UBits(10, 16))),
                           {fb.Literal(UBits(0, 16)), idx})});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);

  // First narrow `idx < 10` to `idx[15:1] < 5` using Ternary narrowing,
  // matching the default pipeline's `simp` phase before context narrowing.
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(NarrowingPass(NarrowingPass::AnalysisType::kTernary)
                  .Run(p.get(), OptimizationPassOptions(), &results, context),
              IsOkAndHolds(true));
  // Context-sensitive narrowing must still recover `idx < 10` through the
  // sliced comparison and prove the array index in-bounds.
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::ArrayIndex(_, {_}, m::AssumedInBounds()));
}

TEST_P(NarrowingPassTest, FullNegativeNarrowLit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue v = fb.PrioritySelect(sel, {fb.Literal(UBits(127, 8))},
                               fb.Literal(UBits(255, 8)));
  BValue nv = fb.Not(v);
  fb.UMul(nv, nv);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 8)));
}

TEST_P(NarrowingPassTest, FullNegativeNarrow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue lb = fb.Param("lb", p->GetBitsType(1));
  BValue rb = fb.Param("rb", p->GetBitsType(1));
  BValue v = fb.PrioritySelect(sel, {fb.Concat({lb, fb.Literal(SBits(-1, 7))})},
                               fb.Concat({rb, fb.Literal(SBits(-1, 7))}));
  BValue nv = fb.Not(v);
  fb.UMul(nv, nv);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 8)));
}

TEST_P(NarrowingPassTest, AnalysisLogOutput) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Add(fb.ZeroExtend(fb.Param("foo", p->GetBitsType(8)), 128),
         fb.Literal(UBits(1, 128)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedSetVlogLevel vlog("narrowing_pass", 3);
  ScopedVerifyEquivalence stays_equivalent{f};
  ScopedMockLog log;
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kInfo, _, HasSubstr("literal shrinkable")));
  log.StartCapturingLogs();
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  log.StopCapturingLogs();
  EXPECT_THAT(f->return_value(),
              m::ZeroExt(m::Add(m::BitSlice(m::ZeroExt(m::Param("foo"))),
                                m::BitSlice(m::Literal()))));
}

TEST_P(NarrowingPassTest, TracksUpdates) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(2));
  // decoded is 0b00...0XXXX
  BValue decoded = fb.Decode(fb.ZeroExtend(param, 8), 256);
  // Should be able to do a 4 or 5-bit adder (need range analysis to see that 4
  // bits is safe)
  fb.Add(fb.Literal(UBits(1, 256)), decoded);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  // TODO(allight): We should be able to recognize this as only needing 4 bit
  // add for range analyses.
  EXPECT_THAT(
      f->return_value(),
      m::ZeroExt(AllOf(m::Type("bits[5]"),
                       m::Add(_, m::BitSlice(m::ZeroExt(AllOf(
                                     m::Type("bits[4]"), m::Decode())))))));
}

TEST_P(NarrowingPassTest, NarrowingDoesNotReplaceLiteralWithItself) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Select(fb.Param("foo", p->GetBitsType(1)),
            fb.Param("param", p->GetBitsType(16)), fb.Literal(UBits(12, 16)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, ProcStateInformationIsUsed) {
  if (analysis() == NarrowingPass::AnalysisType::kTernary) {
    GTEST_SKIP() << "Ternary narrowing does not take into account proc-state "
                    "information";
  }
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan, p->CreateSingleValueChannel("chan", ChannelOps::kSendOnly,
                                             p->GetBitsType(1)));
  ProcBuilder pb(TestName(), p.get());
  BValue state_read = pb.ReadStateElement("foo", UBits(0, 64));
  // The sent value is always true.
  BValue snd = pb.Send(chan, pb.Literal(Value::Token()),
                       pb.ULt(state_read, pb.Literal(UBits(12, 64))));
  BValue incr =
      pb.Next(state_read, pb.Add(state_read, pb.Literal(UBits(1, 64))),
              pb.ULt(state_read, pb.Literal(UBits(10, 64))));
  BValue rst = pb.Next(state_read, pb.Literal(UBits(0, 64)),
                       pb.UGe(state_read, pb.Literal(UBits(10, 64))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  // Narrowing won't actually mess with the state variables themselves so we can
  // ensure they remain consistent.
  ScopedVerifyProcEquivalence sve(pr, /*activation_count=*/25,
                                  /*include_state=*/true);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(snd.node(),
              m::Send(m::Literal(Value::Token()), m::Literal(UBits(1, 1))));
  EXPECT_THAT(incr.node(),
              m::Next(m::StateElement("foo"), m::ZeroExt(m::Add()),
                      m::ULt(m::Type("bits[3]"), m::Type("bits[3]"))));
  EXPECT_THAT(rst.node(),
              m::Next(m::StateElement("foo"), m::Literal(),
                      m::UGe(m::Type("bits[3]"), m::Type("bits[3]"))));
}

TEST_P(NarrowingPassTest, ArrayBoundsContextual) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(16));
  fb.ArrayIndex(fb.Param("arr", p->GetArrayType(10, p->GetBitsType(32))),
                {fb.Select(fb.ULt(idx, fb.Literal(UBits(10, 16))),
                           {fb.Literal(UBits(0, 16)), idx})});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  bool is_context_analysis =
      analysis() == NarrowingPass::AnalysisType::kRangeWithContext;
  // `idx < 10` narrows across all analyses (10 has a trailing zero), while only
  // context-sensitive analysis proves the array index in bounds.
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  if (is_context_analysis) {
    EXPECT_THAT(f->return_value(), m::ArrayIndex(_, {_}, m::AssumedInBounds()));
  } else {
    EXPECT_THAT(f->return_value(),
                ::testing::Not(m::ArrayIndex(_, {_}, m::AssumedInBounds())));
  }
}

TEST_P(NarrowingPassTest, ArrayBoundsProof) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(3));
  // 5 bits
  fb.ArrayIndex(fb.Param("arr", p->GetArrayType(32, p->GetBitsType(32))),
                // Definitely less than 24 even with ternary.
                {fb.Add(fb.Literal(UBits(16, 32)), fb.ZeroExtend(idx, 32))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayIndex(_, {m::BitSlice(/*start=*/0, /*width=*/5)},
                            m::AssumedInBounds()));
}

TEST_P(NarrowingPassTest, ArrayUpdateBoundsContextual) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(4));
  fb.ArrayUpdate(fb.Param("arr", p->GetArrayType(10, p->GetBitsType(32))),
                 fb.Param("val", p->GetBitsType(32)),
                 {fb.Select(fb.ULt(idx, fb.Literal(UBits(10, 4))),
                            {fb.Literal(UBits(0, 4)), idx})});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  bool is_context_analysis =
      analysis() == NarrowingPass::AnalysisType::kRangeWithContext;
  // `idx < 10` narrows across all analyses (10 has a trailing zero), while only
  // context-sensitive analysis proves the array update in bounds.
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  if (is_context_analysis) {
    EXPECT_THAT(f->return_value(),
                m::ArrayUpdate(_, _, {_}, m::AssumedInBounds()));
  } else {
    EXPECT_THAT(f->return_value(), ::testing::Not(m::ArrayUpdate(
                                       _, _, {_}, m::AssumedInBounds())));
  }
}

TEST_P(NarrowingPassTest, ArrayUpdateBoundsProof) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(3));
  // 5 bits
  fb.ArrayUpdate(fb.Param("arr", p->GetArrayType(32, p->GetBitsType(32))),
                 fb.Param("val", p->GetBitsType(32)),
                 // Definitely less than 24 even with ternary.
                 {fb.Add(fb.Literal(UBits(16, 32)), fb.ZeroExtend(idx, 32))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(_, _, {m::BitSlice(/*start=*/0, /*width=*/5)},
                             m::AssumedInBounds()));
}

TEST_P(NarrowingPassTest, NarrowingSliceDoesntOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.DynamicBitSlice(fb.Literal(UBits(0, 1487)),
                     fb.Literal(Bits::AllOnes(1975)), 1487);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 1487)));
}

TEST_P(NarrowingPassTest, ShiftNoOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue amnt = fb.Param("amnt", p->GetBitsType(63));
  BValue to_shift = fb.Param("shifter", p->GetBitsType(100));
  fb.Shll(to_shift, amnt);
  XLS_ASSERT_OK(fb.Build().status());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_P(NarrowingPassTest, UninterestingBitSlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param("param", p->GetBitsType(11));
  BValue zero = fb.Literal(UBits(0, 258));
  BValue bit_slice = fb.BitSlice(param, 0, 4);
  BValue dynamic_bit_slice = fb.DynamicBitSlice(zero, bit_slice, 243);
  fb.Tuple({dynamic_bit_slice});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Literal(Value::Tuple({Value(UBits(0, 243))})));
}

TEST_P(NarrowingPassTest, Reproducer_4d97dfa3ad3738ac) {
  // NOTE: We use the exact program here, as matching this with a
  //       FunctionBuilder didn't reproduce the error.
  const std::string program = R"(
fn FuzzTest() -> bits[1] {
  literal.21: bits[1] = literal(value=0, id=21)
  identity.6: bits[1] = identity(literal.21, id=6)
  ret sel.8: bits[1] = sel(literal.21, cases=[literal.21], default=identity.6, id=8)
})";

  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));

  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOk());
}

TEST_P(NarrowingPassTest, NoSignedOverflow) {
  // Found in narrowing fuzz test. UBSan signed overflow.
  // package FuzzTest

  // top fn FuzzTest() -> bits[1000] {
  //   literal.1: bits[1000] = literal(value=<all-ones>, id=1)
  //   ret shrl.2: bits[1000] = shrl(literal.1, literal.1, id=2)
  // }
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue huge = fb.Literal(Bits::AllOnes(1000));
  fb.Shrl(huge, huge);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOk());
}

// This was found by the fuzzer. It needs to have the sdiv so that the bit-count
// can see this is constant but ternary can't and due to the way they worked
// this information was not synthesized in this specific case.
TEST_P(NarrowingPassTest, ZeroShiftLeft) {
  const std::string program = R"ir(
fn FuzzTest() -> bits[1000] {
  literal.1: bits[64] = literal(value=0, id=1)
  literal.3: bits[64] = literal(value=0, id=3)
  zero_ext.2: bits[1000] = zero_ext(literal.1, new_bit_count=1000, id=2)
  zero_ext.4: bits[1000] = zero_ext(literal.3, new_bit_count=1000, id=4)
  sdiv.5: bits[1000] = sdiv(zero_ext.2, zero_ext.4, id=5)
  shrl.6: bits[1000] = shrl(sdiv.5, sdiv.5, id=6)
  ret shll.7: bits[1000] = shll(sdiv.5, shrl.6, id=7)
}
  )ir";
  auto p = CreatePackage();

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));
  ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

// Found via ir fuzzing.
TEST_P(NarrowingPassTest, DynamicBitSliceFails) {
  constexpr std::string_view kProgram = R"ir(
package FuzzTest

top fn FuzzTest() -> bits[1000] {
  literal.1: bits[64] = literal(value=0, id=1)
  dynamic_bit_slice.3: bits[1] = dynamic_bit_slice(literal.1, literal.1, width=1, id=3)
  literal.56: bits[1000] = literal(value=0x0, id=56)
  zero_ext.27: bits[1000] = zero_ext(dynamic_bit_slice.3, new_bit_count=1000, id=27)
  ret sel.28: bits[1000] = sel(dynamic_bit_slice.3, cases=[literal.56], default=zero_ext.27, id=28)
}
)ir";
  XLS_ASSERT_OK_AND_ASSIGN(auto p, ParsePackage(kProgram));
  ScopedVerifyEquivalence sve(*p->GetTopAsFunction());
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

INSTANTIATE_TEST_SUITE_P(
    NarrowingPassTestInstantiation, NarrowingPassTest,
    ::testing::Values(NarrowingPass::AnalysisType::kTernary,
                      NarrowingPass::AnalysisType::kRange,
                      NarrowingPass::AnalysisType::kRangeWithContext),
    ::testing::PrintToStringParamName());

void IrFuzzNarrowingTernary(FuzzPackageWithArgs fuzz_package_with_args) {
  NarrowingPass pass(NarrowingPass::AnalysisType::kTernary);
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzNarrowingTernary)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

void IrFuzzNarrowingRange(FuzzPackageWithArgs fuzz_package_with_args) {
  NarrowingPass pass(NarrowingPass::AnalysisType::kRange);
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzNarrowingRange)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

void IrFuzzNarrowingRangeWithContext(
    FuzzPackageWithArgs fuzz_package_with_args) {
  NarrowingPass pass(NarrowingPass::AnalysisType::kRangeWithContext);
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzNarrowingRangeWithContext)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
