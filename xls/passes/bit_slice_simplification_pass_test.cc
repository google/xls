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

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/statusor.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/area_model/area_estimators.h"
#include "xls/estimators/delay_model/delay_estimators.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/events.h"
#include "xls/ir/fileno.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

constexpr absl::Duration kProverTimeout = absl::Seconds(10);

using ::absl_testing::IsOkAndHolds;
using ::xls::solvers::ScopedVerifyEquivalence;

using ::testing::AllOf;
using ::testing::ElementsAre;

class BitSliceSimplificationPassTest : public IrTestBase {
 protected:
  BitSliceSimplificationPassTest() = default;

  absl::StatusOr<bool> Run(Function* f,
                           const OptimizationPassOptions& options = {}) {
    PassResults results;
    OptimizationContext context;
    XLS_ASSIGN_OR_RETURN(bool changed,
                         BitSliceSimplificationPass().RunOnFunctionBase(
                             f, options, &results, context));
    XLS_RETURN_IF_ERROR(DeadCodeEliminationPass()
                            .RunOnFunctionBase(f, options, &results, context)
                            .status());
    return changed;
  }
};

TEST_F(BitSliceSimplificationPassTest, FullWidthSlice) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn FullWidthSlice(x: bits[42]) -> bits[42] {
        ret full_slice: bits[42] = bit_slice(x, start=0, width=42)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->node_count(), 2);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(f->node_count(), 1);
  EXPECT_TRUE(f->return_value()->Is<Param>());
}

TEST_F(BitSliceSimplificationPassTest, SliceOfASlice) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn SliceOfASlice(x: bits[123]) -> bits[32] {
        slice: bits[74] = bit_slice(x, start=30, width=74)
        ret result: bits[32] = bit_slice(slice, start=15, width=32)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->node_count(), 3);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(f->node_count(), 2);
  EXPECT_THAT(f->return_value(),
              m::BitSlice(m::Param(), /*start=*/45, /*width=*/32));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfTrivialConcat) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn SliceOfTrivialConcat(x: bits[42]) -> bits[10] {
        concat.1: bits[42] = concat(x)
        ret result: bits[10] = bit_slice(concat.1, start=5, width=10)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->node_count(), 3);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(f->node_count(), 3);
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::Param(), /*start=*/5, /*width=*/10)));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfConcats) {
  const char fn_template[] = R"(
package SliceOfConcats

top fn main(x: bits[4], y: bits[1], z: bits[4]) -> bits[$1] {
    concat.1: bits[9] = concat(x, y, z)
    ret result: bits[$1] = bit_slice(concat.1, start=$0, width=$1)
})";
  auto gen_fn = [&](int64_t start, int64_t width) {
    return absl::Substitute(fn_template, start, width);
  };

  const int64_t kInputWidth = 9;
  const Value x = Value(UBits(0xa, 4));
  const Value y = Value(UBits(1, 1));
  const Value z = Value(UBits(0x5, 4));

  // Try all possible combinations of start and width. Verify that the
  // interpreted IR generates the same value before and after.
  for (int64_t start = 0; start < kInputWidth; ++start) {
    for (int64_t width = 1; width < kInputWidth - start; ++width) {
      XLS_ASSERT_OK_AND_ASSIGN(auto p, ParsePackage(gen_fn(start, width)));
      XLS_ASSERT_OK_AND_ASSIGN(Function * entry, p->GetTopAsFunction());
      XLS_ASSERT_OK_AND_ASSIGN(
          Value expected,
          DropInterpreterEvents(InterpretFunction(entry, {x, y, z})));

      EXPECT_TRUE(entry->return_value()->Is<BitSlice>());
      EXPECT_THAT(Run(entry), IsOkAndHolds(true));
      EXPECT_TRUE(entry->return_value()->Is<Concat>());

      XLS_ASSERT_OK_AND_ASSIGN(
          Value actual,
          DropInterpreterEvents(InterpretFunction(entry, {x, y, z})));
      EXPECT_EQ(expected, actual);
    }
  }
}

TEST_F(BitSliceSimplificationPassTest, SoleSliceOfAnd) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42]) -> bits[32] {
        and.3: bits[42] = and(x, y)
        ret result: bits[32] = bit_slice(and.3, start=7, width=32)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<BitSlice>());
  XLS_ASSERT_OK(Run(f));
  EXPECT_THAT(f->return_value(),
              m::And(m::BitSlice(/*start=*/7, /*width=*/32),
                     m::BitSlice(/*start=*/7, /*width=*/32)));
}

TEST_F(BitSliceSimplificationPassTest, SoleSliceLowBitsOfAdd) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x: bits[42], y: bits[42]) -> bits[32] {
        add.3: bits[42] = add(x, y)
        ret result: bits[32] = bit_slice(add.3, start=0, width=32)
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<BitSlice>());
  XLS_ASSERT_OK(Run(f));
  EXPECT_THAT(f->return_value(),
              m::Add(m::BitSlice(/*start=*/0, /*width=*/32),
                     m::BitSlice(/*start=*/0, /*width=*/32)));
}

TEST_F(BitSliceSimplificationPassTest,
       SoleSliceNotLowBitsOfAddDoesNotOptimize) {
  auto p = CreatePackage();
  const std::string program = R"(fn f(x: bits[42], y: bits[42]) -> bits[32] {
  add.3: bits[42] = add(x, y)
  ret result: bits[32] = bit_slice(add.3, start=1, width=32)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(program, p.get()));
  EXPECT_TRUE(f->return_value()->Is<BitSlice>());
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(BitSliceSimplificationPassTest,
       NotSoleSliceLowBitsOfAddDoesNotOptimize) {
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  auto u42 = p->GetBitsType(42);
  BValue add = fb.Add(fb.Param("x", u42), fb.Param("y", u42));
  fb.BitSlice(add, /*start=*/0, /*width=*/32);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(add));
  EXPECT_THAT(f->return_value(), m::Add());
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfSignExtCaseOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[8]) -> bits[5] {
    sign_ext.2: bits[24] = sign_ext(x, new_bit_count=24)
    ret result: bits[5] = bit_slice(sign_ext.2, start=2, width=5)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::Param()));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfSignExtCaseOneStartingAtZero) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[8]) -> bits[16] {
    sign_ext.2: bits[24] = sign_ext(x, new_bit_count=24)
    ret result: bits[16] = bit_slice(sign_ext.2, start=0, width=16)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::SignExt(m::Param()));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfSignExtCaseTwo) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[8]) -> bits[5] {
    sign_ext.2: bits[24] = sign_ext(x, new_bit_count=24)
    ret result: bits[5] = bit_slice(sign_ext.2, start=4, width=5)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(m::BitSlice(m::Param(), /*start=*/4, /*width=*/4)));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfSignExtCaseTwoExactlyTheSignBit) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[8]) -> bits[5] {
    sign_ext.2: bits[24] = sign_ext(x, new_bit_count=24)
    ret result: bits[5] = bit_slice(sign_ext.2, start=7, width=5)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(m::BitSlice(m::Param(), /*start=*/7, /*width=*/1)));
}

TEST_F(BitSliceSimplificationPassTest, SliceOfSignExtCaseCaseThree) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[8]) -> bits[5] {
    sign_ext.2: bits[24] = sign_ext(x, new_bit_count=24)
    ret result: bits[5] = bit_slice(sign_ext.2, start=12, width=5)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::SignExt(m::BitSlice(m::Param(), /*start=*/7, /*width=*/1)));
}

TEST_F(BitSliceSimplificationPassTest, ZeroWidthSlicesConvergeWithoutDce) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue start = fb.Param("start", p->GetBitsType(3));
  BValue sum = fb.Add(x, y);
  fb.Tuple({fb.BitSlice(sum, /*start=*/0, /*width=*/0),
            fb.DynamicBitSlice(sum, start, /*width=*/0)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Run the pass directly so DCE doesn't remove the replaced slices.
  BitSliceSimplificationPass pass;
  OptimizationPassOptions options;
  PassResults results;
  OptimizationContext context;
  ASSERT_THAT(pass.RunOnFunctionBase(f, options, &results, context),
              IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Tuple(m::Literal(UBits(0, 0)), m::Literal(UBits(0, 0))));
  EXPECT_THAT(pass.RunOnFunctionBase(f, options, &results, context),
              IsOkAndHolds(false));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceLiteralStart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42]) -> bits[15] {
    literal.1: bits[23] = literal(value=6)
    ret result: bits[15] = dynamic_bit_slice(x, literal.1, width=15)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::BitSlice(m::Param(), /*start=*/6, /*width=*/15));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceLiteralStartPartialOob) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42]) -> bits[15] {
    literal.1: bits[23] = literal(value=35)
    ret result: bits[15] = dynamic_bit_slice(x, literal.1, width=15)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::ZeroExt(m::BitSlice(m::Param("x"), /*start=*/35, /*width=*/7)));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceLiteralStartFullyOob) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42]) -> bits[15] {
    literal.1: bits[23] = literal(value=64)
    ret result: bits[15] = dynamic_bit_slice(x, literal.1, width=15)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceSelectOfLiteralStart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42], c: bits[2]) -> bits[15] {
    literal.1: bits[23] = literal(value=5)
    literal.2: bits[23] = literal(value=35)
    literal.3: bits[23] = literal(value=64)
    start: bits[23] = priority_sel(c, cases=[literal.1, literal.2], default=literal.3)
    ret result: bits[15] = dynamic_bit_slice(x, start, width=15)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Param("c"),
                        /*cases=*/
                        {
                            m::BitSlice(m::Param("x"), 5, 15),
                            m::ZeroExt(m::BitSlice(m::Param("x"), 35, 7)),
                        },
                        /*default_value=*/m::Literal(0)));
}

TEST_F(BitSliceSimplificationPassTest,
       DynamicBitSliceNestedSelectOfLiteralStart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42], c1: bits[2], c2: bits[1]) -> bits[15] {
    literal.1: bits[23] = literal(value=5)
    literal.2: bits[23] = literal(value=10)
    literal.3: bits[23] = literal(value=35)
    literal.4: bits[23] = literal(value=64)
    sel.5: bits[23] = sel(c2, cases=[literal.2, literal.3])
    start: bits[23] = priority_sel(c1, cases=[literal.1, sel.5], default=literal.4)
    ret result: bits[15] = dynamic_bit_slice(x, start, width=15)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Param("c1"),
          /*cases=*/
          {
              m::BitSlice(m::Param("x"), 5, 15),
              m::Select(m::Param("c2"),
                        /*cases=*/
                        {
                            m::BitSlice(m::Param("x"), 10, 15),
                            m::ZeroExt(m::BitSlice(m::Param("x"), 35, 7)),
                        }),
          },
          /*default_value=*/m::Literal(0)));
}

TEST_F(BitSliceSimplificationPassTest,
       DynamicBitSliceOneHotSelectOfLiteralStart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[12]) -> bits[21] {
    bit_slice.1: bits[6] = bit_slice(x, start=0, width=6)
    literal.2: bits[39] = literal(value=549755813887)
    literal.3: bits[39] = literal(value=0)
    literal.4: bits[21] = literal(value=0)
    one_hot_sel.5: bits[39] = one_hot_sel(bit_slice.1, cases=[literal.3, literal.2, literal.2, literal.2, literal.2, literal.3])
    ret bit_slice_update.6: bits[21] = bit_slice_update(literal.4, one_hot_sel.5, x)
}
  )",
                                                       p.get()));
  // We can't simplify this, since our update's start might actually be the OR
  // of selected values, not just one of them.
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::BitSliceUpdate(m::Literal(), m::OneHotSelect(), m::Param()));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceLiteralInput) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[30]) -> bits[15] {
    literal.1: bits[30] = literal(value=6)
    ret result: bits[15] = dynamic_bit_slice(literal.1, x, width=15)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::DynamicBitSlice(m::Literal(), m::Param()));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceNonLiteral) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42], y: bits[33]) -> bits[35] {
    ret result: bits[35] = dynamic_bit_slice(x, y, width=35)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::DynamicBitSlice(m::Param(), m::Param()));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftLeft) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  fb.BitSlice(fb.Shll(fb.Param("in", u32), fb.Param("amt", u32)), /*start=*/0,
              /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shll(m::BitSlice(m::Param("in"), /*start=*/0,
                                  /*width=*/10),
                      m::Param("amt")));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftLeftMultipleUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue shift = fb.Shll(fb.Param("in", u32), fb.Param("amt", u32));
  fb.Add(shift, shift);
  fb.BitSlice(shift, /*start=*/0, /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::Shll()));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftLeftMultipleSliceUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue shift = fb.Shll(fb.Param("in", u32), fb.Param("amt", u32));
  BValue shift_slice1 = fb.BitSlice(shift, /*start=*/3, /*width=*/5);
  BValue shift_slice2 = fb.BitSlice(shift, /*start=*/0, /*width=*/10);
  fb.Concat({shift_slice1, shift_slice2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  auto sliced_shift = m::Shll(m::BitSlice(m::Param("in"), /*start=*/0,
                                          /*width=*/10),
                              m::Param("amt"));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(sliced_shift, /*start=*/3, /*width=*/5),
                        sliced_shift));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftLeftStartNonzero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  fb.BitSlice(fb.Shll(fb.Param("in", u32), fb.Param("amt", u32)), /*start=*/12,
              /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::Shll()));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftRight) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  fb.BitSlice(fb.Shrl(fb.Param("in", u32), fb.Param("amt", u32)), /*start=*/22,
              /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Shrl(m::BitSlice(m::Param("in"), /*start=*/22,
                                  /*width=*/10),
                      m::Param("amt")));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftRightDoesNotEndAtMsb) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  fb.BitSlice(fb.Shrl(fb.Param("in", u32), fb.Param("amt", u32)), /*start=*/16,
              /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::Shrl()));
}

TEST_F(BitSliceSimplificationPassTest, SlicedShiftRightMultipleSliceUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue shift = fb.Shrl(fb.Param("in", u32), fb.Param("amt", u32));
  BValue shift_slice1 = fb.BitSlice(shift, /*start=*/16, /*width=*/10);
  BValue shift_slice2 = fb.BitSlice(shift, /*start=*/14, /*width=*/18);
  fb.Concat({shift_slice1, shift_slice2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  auto sliced_shift = m::Shrl(m::BitSlice(m::Param("in"), /*start=*/14,
                                          /*width=*/18),
                              m::Param("amt"));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(sliced_shift, /*start=*/2, /*width=*/10),
                        sliced_shift));
}

TEST_F(BitSliceSimplificationPassTest, SlicedDecode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  fb.BitSlice(fb.Decode(fb.Param("amt", u32), /*width=*/32), /*start=*/0,
              /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Param("amt")), m::Type("bits[10]")));
}

TEST_F(BitSliceSimplificationPassTest, SlicedDecodeMultipleUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue decode = fb.Decode(fb.Param("amt", u32), /*width=*/32);
  fb.Add(decode, decode);
  fb.BitSlice(decode, /*start=*/0, /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(AllOf(m::Decode(), m::Type(u32))));
}

TEST_F(BitSliceSimplificationPassTest, SlicedDecodeMultipleSliceUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue decode = fb.Decode(fb.Param("amt", u32), /*width=*/32);
  BValue decode_slice1 = fb.BitSlice(decode, /*start=*/0, /*width=*/11);
  BValue decode_slice2 = fb.BitSlice(decode, /*start=*/1, /*width=*/9);
  fb.Concat({decode_slice1, decode_slice2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  auto narrowed_decode =
      AllOf(m::Decode(m::Param("amt")), m::Type(p->GetBitsType(11)));
  EXPECT_THAT(
      f->return_value(),
      m::Concat(narrowed_decode,
                m::BitSlice(narrowed_decode, /*start=*/1, /*width=*/9)));
}

TEST_F(BitSliceSimplificationPassTest, SlicedDecodeStartNonzero) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  fb.BitSlice(fb.Decode(fb.Param("amt", u32), /*width=*/32), /*start=*/12,
              /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(AllOf(m::Decode(), m::Type(u32))));
}

TEST_F(BitSliceSimplificationPassTest, SlicedOhs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue ohs = fb.OneHotSelect(fb.Param("p", u2),
                               {fb.Param("x", u32), fb.Param("y", u32)});
  fb.BitSlice(ohs, /*start=*/10, /*width=*/7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::OneHotSelect(m::Param("p"),
                              /*cases=*/{m::BitSlice(m::Param("x"), 10, 7),
                                         m::BitSlice(m::Param("y"), 10, 7)}));
}

TEST_F(BitSliceSimplificationPassTest, SlicedOhsWithMoreThanOneUser) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue ohs = fb.OneHotSelect(fb.Param("p", u2),
                               {fb.Param("x", u32), fb.Param("y", u32)});
  fb.Add(ohs, ohs);
  fb.BitSlice(ohs, /*start=*/12, /*width=*/15);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::OneHotSelect()));
}

TEST_F(BitSliceSimplificationPassTest, SlicedOhsWithMultipleSliceUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue ohs = fb.OneHotSelect(fb.Param("p", u2),
                               {fb.Param("x", u32), fb.Param("y", u32)});
  BValue ohs_slice1 = fb.BitSlice(ohs, /*start=*/10, /*width=*/7);
  BValue ohs_slice2 = fb.BitSlice(ohs, /*start=*/12, /*width=*/15);
  BValue ohs_slice3 = fb.BitSlice(ohs, /*start=*/10, /*width=*/18);
  fb.Concat({ohs_slice1, ohs_slice2, ohs_slice3});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  auto sliced_ohs =
      m::OneHotSelect(m::Param("p"),
                      /*cases=*/{m::BitSlice(m::Param("x"), 10, 18),
                                 m::BitSlice(m::Param("y"), 10, 18)});
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(sliced_ohs, /*start=*/0, /*width=*/7),
                        m::BitSlice(sliced_ohs, /*start=*/2, /*width=*/15),
                        sliced_ohs));
}

TEST_F(BitSliceSimplificationPassTest, SlicedPrioritySelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue sel = fb.PrioritySelect(fb.Param("p", u2),
                                 {fb.Param("x", u32), fb.Param("y", u32)},
                                 fb.Param("d", u32));
  fb.BitSlice(sel, /*start=*/10, /*width=*/7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Param("p"),
                        /*cases=*/
                        {m::BitSlice(m::Param("x"), 10, 7),
                         m::BitSlice(m::Param("y"), 10, 7)},
                        /*default_value=*/m::BitSlice(m::Param("d"), 10, 7)));
}

TEST_F(BitSliceSimplificationPassTest,
       SlicedPrioritySelectWithMoreThanOneUser) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue sel = fb.PrioritySelect(fb.Param("p", u2),
                                 {fb.Param("x", u32), fb.Param("y", u32)},
                                 fb.Param("d", u32));
  fb.Add(sel, sel);
  fb.BitSlice(sel, /*start=*/12, /*width=*/15);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::PrioritySelect()));
}

TEST_F(BitSliceSimplificationPassTest,
       SlicedPrioritySelectWithMultipleSliceUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u2 = p->GetBitsType(2);
  BValue sel = fb.PrioritySelect(fb.Param("p", u2),
                                 {fb.Param("x", u32), fb.Param("y", u32)},
                                 fb.Param("d", u32));
  BValue sel_slice1 = fb.BitSlice(sel, /*start=*/10, /*width=*/7);
  BValue sel_slice2 = fb.BitSlice(sel, /*start=*/12, /*width=*/15);
  BValue sel_slice3 = fb.BitSlice(sel, /*start=*/10, /*width=*/18);
  fb.Concat({sel_slice1, sel_slice2, sel_slice3});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  auto sliced_sel = m::PrioritySelect(
      m::Param("p"),
      /*cases=*/
      {m::BitSlice(m::Param("x"), 10, 18), m::BitSlice(m::Param("y"), 10, 18)},
      /*default_value=*/m::BitSlice(m::Param("d"), 10, 18));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(sliced_sel, /*start=*/0, /*width=*/7),
                        m::BitSlice(sliced_sel, /*start=*/2, /*width=*/15),
                        sliced_sel));
}

TEST_F(BitSliceSimplificationPassTest, SlicedSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u1 = p->GetBitsType(1);
  BValue ohs =
      fb.Select(fb.Param("p", u1), {fb.Param("x", u32), fb.Param("y", u32)});
  fb.BitSlice(ohs, /*start=*/10, /*width=*/7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("p"),
                        /*cases=*/{m::BitSlice(m::Param("x"), 10, 7),
                                   m::BitSlice(m::Param("y"), 10, 7)}));
}

TEST_F(BitSliceSimplificationPassTest, SlicedSelectWithDefault) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue ohs =
      fb.Select(fb.Param("p", u3), {fb.Param("x", u32), fb.Param("y", u32)},
                fb.Param("default", u32));
  fb.BitSlice(ohs, /*start=*/10, /*width=*/7);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("p"),
                        /*cases=*/
                        {m::BitSlice(m::Param("x"), 10, 7),
                         m::BitSlice(m::Param("y"), 10, 7)},
                        m::BitSlice(m::Param("default"), 10, 7)));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateStart0) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u3);
  fb.BitSliceUpdate(x, fb.Literal(UBits(0, 32)), y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::Param("x"), 3, 29), m::Param("y")));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateAllInBounds) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u3);
  fb.BitSliceUpdate(x, fb.Literal(UBits(3, 32)), y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::Param("x"), 6, 26), m::Param("y"),
                        m::BitSlice(m::Param("x"), 0, 3)));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateEndsAtMsb) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u3);
  fb.BitSliceUpdate(x, fb.Literal(UBits(29, 32)), y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Param("y"), m::BitSlice(m::Param("x"), 0, 29)));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdatePartialInBounds) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u3);
  fb.BitSliceUpdate(x, fb.Literal(UBits(30, 32)), y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Concat(m::BitSlice(m::Param("y"), 0, 2),
                                           m::BitSlice(m::Param("x"), 0, 30)));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateWideUpdate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u300 = p->GetBitsType(300);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u300);
  fb.BitSliceUpdate(x, fb.Literal(UBits(0, 32)), y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::Param("y"), 0, 32));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateOutOfBounds) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u3);
  fb.BitSliceUpdate(x, fb.Literal(UBits(32, 32)), y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateSelectOfLiteralStart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42], c: bits[2], v: bits[15]) -> bits[42] {
    literal.1: bits[23] = literal(value=5)
    literal.2: bits[23] = literal(value=35)
    literal.3: bits[23] = literal(value=64)
    start: bits[23] = priority_sel(c, cases=[literal.1, literal.2], default=literal.3)
    ret result: bits[42] = bit_slice_update(x, start, v)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Param("c"),
          /*cases=*/
          {
              m::Concat(m::BitSlice(m::Param("x"), 20, 22), m::Param("v"),
                        m::BitSlice(m::Param("x"), 0, 5)),
              m::Concat(m::BitSlice(m::Param("v"), 0, 7),
                        m::BitSlice(m::Param("x"), 0, 35)),
          },
          /*default_value=*/m::Param("x")));
}

TEST_F(BitSliceSimplificationPassTest,
       BitSliceUpdateNestedSelectOfLiteralStart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
 fn f(x: bits[42], c1: bits[2], c2: bits[1], v: bits[15]) -> bits[42] {
    literal.1: bits[23] = literal(value=5)
    literal.2: bits[23] = literal(value=10)
    literal.3: bits[23] = literal(value=35)
    literal.4: bits[23] = literal(value=64)
    sel.5: bits[23] = sel(c2, cases=[literal.2, literal.3])
    start: bits[23] = priority_sel(c1, cases=[literal.1, sel.5], default=literal.4)
    ret result: bits[42] = bit_slice_update(x, start, v)
 }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Param("c1"),
          /*cases=*/
          {
              m::Concat(m::BitSlice(m::Param("x"), 20, 22), m::Param("v"),
                        m::BitSlice(m::Param("x"), 0, 5)),
              m::Select(m::Param("c2"),
                        /*cases=*/
                        {
                            m::Concat(m::BitSlice(m::Param("x"), 25, 17),
                                      m::Param("v"),
                                      m::BitSlice(m::Param("x"), 0, 10)),
                            m::Concat(m::BitSlice(m::Param("v"), 0, 7),
                                      m::BitSlice(m::Param("x"), 0, 35)),
                        }),
          },
          /*default_value=*/m::Param("x")));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceWithScaledIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u23 = p->GetBitsType(23);
  Type* u2 = p->GetBitsType(2);
  BValue x = fb.Param("x", u23);
  BValue z = fb.Param("z", u2);
  BValue index = fb.UMul(fb.ZeroExtend(z, 5), fb.Literal(UBits(10, 5)));
  fb.DynamicBitSlice(x, index, /*width=*/10);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  ASSERT_THAT(
      f->return_value(),
      m::Select(
          m::ZeroExt(m::Param("z")),
          {
              m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/10),
              m::BitSlice(m::Param("x"), /*start=*/10, /*width=*/10),
              m::ZeroExt(m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/3)),
          },
          m::Literal(0)));
}

TEST_F(BitSliceSimplificationPassTest,
       DynamicBitSliceWithPowerOfTwoScaledIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue z = fb.Param("z", u3);
  BValue index = fb.UMul(fb.ZeroExtend(z, 5), fb.Literal(UBits(4, 5)));
  fb.DynamicBitSlice(x, index, /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  ASSERT_THAT(
      f->return_value(),
      m::Select(m::BitSlice(m::UMul(m::ZeroExt(m::Param("z")), m::Literal(4)),
                            /*start=*/2, /*width=*/3),
                {
                    m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/8, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/12, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/16, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/24, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/28, /*width=*/4),
                }));
}

TEST_F(BitSliceSimplificationPassTest, DynamicBitSliceWithShiftedIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue z = fb.Param("z", u3);
  BValue index = fb.Shll(fb.ZeroExtend(z, 5), fb.Literal(UBits(2, 5)));
  fb.DynamicBitSlice(x, index, /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  ASSERT_THAT(
      f->return_value(),
      m::Select(m::BitSlice(m::Shll(m::ZeroExt(m::Param("z")), m::Literal(2)),
                            /*start=*/2, /*width=*/3),
                {
                    m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/8, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/12, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/16, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/24, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/28, /*width=*/4),
                }));
}

TEST_F(BitSliceSimplificationPassTest,
       DynamicBitSliceWithShiftedIndexByConcat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue z = fb.Param("z", u3);
  BValue index = fb.Concat({z, fb.Literal(UBits(0, 2))});
  fb.DynamicBitSlice(x, index, /*width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  ASSERT_THAT(
      f->return_value(),
      m::Select(m::Concat(m::Param("z")),
                {
                    m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/8, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/12, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/16, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/24, /*width=*/4),
                    m::BitSlice(m::Param("x"), /*start=*/28, /*width=*/4),
                }));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateWithScaledIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u23 = p->GetBitsType(23);
  Type* u10 = p->GetBitsType(10);
  Type* u2 = p->GetBitsType(2);
  BValue x = fb.Param("x", u23);
  BValue y = fb.Param("y", u10);
  BValue z = fb.Param("z", u2);
  BValue index = fb.UMul(fb.ZeroExtend(z, 5), fb.Literal(UBits(10, 5)));
  fb.BitSliceUpdate(x, index, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  auto array = m::Array(
      m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/10),
      m::BitSlice(m::Param("x"), /*start=*/10, /*width=*/10),
      m::ZeroExt(m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/3)));
  auto array_update =
      m::ArrayUpdate(array, m::Param("y"), {m::ZeroExt(m::Param("z"))});
  ASSERT_THAT(
      f->return_value(),
      m::Concat(m::BitSlice(m::ArrayIndex(array_update, {m::Literal(2)}),
                            /*start=*/0, /*width=*/3),
                m::ArrayIndex(array_update, {m::Literal(1)}),
                m::ArrayIndex(array_update, {m::Literal(0)})));
}

TEST_F(BitSliceSimplificationPassTest,
       BitSliceUpdateWithScaledIndexThatCanOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u23 = p->GetBitsType(23);
  Type* u10 = p->GetBitsType(10);
  Type* u4 = p->GetBitsType(4);
  BValue x = fb.Param("x", u23);
  BValue y = fb.Param("y", u10);
  BValue z = fb.Param("z", u4);
  BValue index = fb.UMul(fb.ZeroExtend(z, 5), fb.Literal(UBits(10, 5)));
  fb.BitSliceUpdate(x, index, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(BitSliceSimplificationPassTest,
       BitSliceUpdateWithPowerOfTwoScaledIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u4 = p->GetBitsType(4);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u4);
  BValue z = fb.Param("z", u3);
  BValue index = fb.UMul(fb.ZeroExtend(z, 5), fb.Literal(UBits(4, 5)));
  fb.BitSliceUpdate(x, index, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  auto array = m::Array(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/8, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/12, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/16, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/24, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/28, /*width=*/4));
  auto array_update = m::ArrayUpdate(
      array, m::Param("y"),
      {m::BitSlice(m::UMul(m::ZeroExt(m::Param("z")), m::Literal(4)),
                   /*start=*/2,
                   /*width=*/3)});
  ASSERT_THAT(f->return_value(),
              m::Concat(m::ArrayIndex(array_update, {m::Literal(7)}),
                        m::ArrayIndex(array_update, {m::Literal(6)}),
                        m::ArrayIndex(array_update, {m::Literal(5)}),
                        m::ArrayIndex(array_update, {m::Literal(4)}),
                        m::ArrayIndex(array_update, {m::Literal(3)}),
                        m::ArrayIndex(array_update, {m::Literal(2)}),
                        m::ArrayIndex(array_update, {m::Literal(1)}),
                        m::ArrayIndex(array_update, {m::Literal(0)})));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateWithShiftedIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u4 = p->GetBitsType(4);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u4);
  BValue z = fb.Param("z", u3);
  BValue index = fb.Shll(fb.ZeroExtend(z, 5), fb.Literal(UBits(2, 5)));
  fb.BitSliceUpdate(x, index, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  auto array = m::Array(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/8, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/12, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/16, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/24, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/28, /*width=*/4));
  auto array_update = m::ArrayUpdate(
      array, m::Param("y"),
      {m::BitSlice(m::Shll(m::ZeroExt(m::Param("z")), m::Literal(2)),
                   /*start=*/2,
                   /*width=*/3)});
  ASSERT_THAT(f->return_value(),
              m::Concat(m::ArrayIndex(array_update, {m::Literal(7)}),
                        m::ArrayIndex(array_update, {m::Literal(6)}),
                        m::ArrayIndex(array_update, {m::Literal(5)}),
                        m::ArrayIndex(array_update, {m::Literal(4)}),
                        m::ArrayIndex(array_update, {m::Literal(3)}),
                        m::ArrayIndex(array_update, {m::Literal(2)}),
                        m::ArrayIndex(array_update, {m::Literal(1)}),
                        m::ArrayIndex(array_update, {m::Literal(0)})));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceUpdateWithShiftedIndexByConcat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  Type* u4 = p->GetBitsType(4);
  Type* u3 = p->GetBitsType(3);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u4);
  BValue z = fb.Param("z", u3);
  BValue index = fb.Concat({z, fb.Literal(UBits(0, 2))});
  fb.BitSliceUpdate(x, index, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  auto array = m::Array(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/8, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/12, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/16, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/20, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/24, /*width=*/4),
                        m::BitSlice(m::Param("x"), /*start=*/28, /*width=*/4));
  auto array_update =
      m::ArrayUpdate(array, m::Param("y"), {m::Concat(m::Param("z"))});
  ASSERT_THAT(f->return_value(),
              m::Concat(m::ArrayIndex(array_update, {m::Literal(7)}),
                        m::ArrayIndex(array_update, {m::Literal(6)}),
                        m::ArrayIndex(array_update, {m::Literal(5)}),
                        m::ArrayIndex(array_update, {m::Literal(4)}),
                        m::ArrayIndex(array_update, {m::Literal(3)}),
                        m::ArrayIndex(array_update, {m::Literal(2)}),
                        m::ArrayIndex(array_update, {m::Literal(1)}),
                        m::ArrayIndex(array_update, {m::Literal(0)})));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceSelectorMassive) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue bit_selector = fb.Param("x", p->GetBitsType(70));
  BValue scaled = fb.Concat({bit_selector, fb.Literal(UBits(0, 1))});
  BValue bit_source = fb.Param("y", p->GetBitsType(16));
  // Can only be selected from the first 16 bits.
  fb.DynamicBitSlice(bit_source, scaled, 2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Select(m::Concat(m::Param("x")),
                                           {
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                           },
                                           m::Literal(UBits(0, 2))));
}

TEST_F(BitSliceSimplificationPassTest, BitSliceCannotReachAllBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue bit_selector = fb.Param("x", p->GetBitsType(2));
  BValue scaled = fb.Concat({bit_selector, fb.Literal(UBits(0, 1))});
  BValue bit_source = fb.Param("y", p->GetBitsType(256));
  // Can only be selected from the first 16 bits.
  fb.DynamicBitSlice(bit_source, scaled, 2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Select(m::Concat(m::Param("x")),
                                           {
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                               m::BitSlice(m::Param("y")),
                                           }));
}

TEST_F(
    BitSliceSimplificationPassTest,
    SimplifySelectOfLiteralsDynamicBitSliceWithOneHotSelectAndOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue to_slice = fb.Param("to_slice", p->GetBitsType(30));
  BValue x = fb.Param("x", p->GetBitsType(1));
  BValue selector = fb.Concat({x, fb.Not(x)});
  BValue start_index = fb.OneHotSelect(
      selector, {fb.Literal(UBits(5, 32)), fb.Literal(UBits(25, 32))});
  fb.DynamicBitSlice(to_slice, start_index, /*width=*/15);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::OneHotSelect(
          m::Concat(m::Param("x"), m::Not(m::Param("x"))),
          {
              m::BitSlice(m::Param("to_slice"), /*start=*/5, /*width=*/15),
              m::ZeroExt(
                  m::BitSlice(m::Param("to_slice"), /*start=*/25, /*width=*/5)),
          }));
}

TEST_F(BitSliceSimplificationPassTest, HoistedSlicesPreserveSourceLocations) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[1], a: bits[16], b: bits[16], c: bits[32], amt: bits[32]) -> (bits[16], bits[10]) {
        concat_ab: bits[32] = concat(a, b, pos=[(0,10,1)])
        not_c: bits[32] = not(c, pos=[(0,15,1)])
        shll_c: bits[32] = shll(not_c, amt, pos=[(0,20,1)])
        sel_val: bits[32] = sel(s, cases=[concat_ab, c], pos=[(0,30,1)])
        sliced_sel: bits[16] = bit_slice(sel_val, start=0, width=16, pos=[(0,40,1)])
        sliced_shift: bits[10] = bit_slice(shll_c, start=0, width=10, pos=[(0,50,1)])
        ret result: (bits[16], bits[10]) = tuple(sliced_sel, sliced_shift)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  Node* narrowed_sel = f->return_value()->operand(0);
  ASSERT_THAT(narrowed_sel,
              m::Select(m::Param("s"),
                        /*cases=*/{m::Concat(m::Param("b")),
                                   m::BitSlice(m::Param("c"), 0, 16)}));
  EXPECT_THAT(narrowed_sel->loc().locations,
              ElementsAre(SourceLocation(Fileno(0), Lineno(30), Colno(1))));
  // The narrowed concat in case 0 should preserve concat_ab's source location.
  EXPECT_THAT(narrowed_sel->operand(1)->loc().locations,
              ElementsAre(SourceLocation(Fileno(0), Lineno(10), Colno(1))));

  Node* narrowed_shift = f->return_value()->operand(1);
  ASSERT_THAT(narrowed_shift, m::Shll(m::BitSlice(m::Not(m::Param("c")), 0, 10),
                                      m::Param("amt")));
  EXPECT_THAT(narrowed_shift->loc().locations,
              ElementsAre(SourceLocation(Fileno(0), Lineno(20), Colno(1))));
  EXPECT_THAT(narrowed_shift->operand(0)->loc().locations,
              ElementsAre(SourceLocation(Fileno(0), Lineno(15), Colno(1))));
}

TEST_F(BitSliceSimplificationPassTest, HoistedSlicesPreserveNodeNames) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(s: bits[1], a: bits[3], b: bits[16], c: bits[13], d: bits[32], amt: bits[32]) -> (bits[29], bits[10], bits[16]) {
        m_padded: bits[32] = concat(a, b, c)
        sel.10: bits[32] = sel(s, cases=[m_padded, d])
        bit_slice.11: bits[29] = bit_slice(sel.10, start=0, width=29)
        named_shift: bits[32] = shll(d, amt)
        bit_slice.12: bits[10] = bit_slice(named_shift, start=0, width=10)
        other_concat: bits[32] = concat(a, b, c)
        explicitly_named_slice: bits[16] = bit_slice(other_concat, start=13, width=16)
        ret result: (bits[29], bits[10], bits[16]) = tuple(bit_slice.11, bit_slice.12, explicitly_named_slice)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(f), IsOkAndHolds(true));

  Node* narrowed_sel = f->return_value()->operand(0);
  ASSERT_THAT(narrowed_sel,
              m::Select(m::Param("s"),
                        /*cases=*/{m::Concat(m::Param("b"), m::Param("c")),
                                   m::BitSlice(m::Param("d"), 0, 29)}));
  EXPECT_EQ(narrowed_sel->operand(1)->GetName(), "m_padded__1");

  Node* narrowed_shift = f->return_value()->operand(1);
  ASSERT_THAT(narrowed_shift,
              m::Shll(m::BitSlice(m::Param("d"), 0, 10), m::Param("amt")));
  EXPECT_EQ(narrowed_shift->GetName(), "named_shift__1");

  Node* named_slice = f->return_value()->operand(2);
  ASSERT_THAT(named_slice, m::Concat(m::Param("b")));
  EXPECT_EQ(named_slice->GetName(), "explicitly_named_slice");
}

TEST_F(BitSliceSimplificationPassTest, ZeroWidthSliceOfSignExtend) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue ext = fb.SignExtend(x, 8);
  BValue slice = fb.BitSlice(ext, /*start=*/5, /*width=*/0);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(slice));
  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 0)));
}

TEST_F(BitSliceSimplificationPassTest, AddCarryExtractionConstantOperand) {
  // k[8] == 0: bit_slice(add(concat(0, x), 127), 8, 1) -> ugt(x, 128).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("k_msb_zero", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue sum = fb.Add(z, fb.Literal(UBits(127, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::UGt(m::Concat(m::Param("x")), m::Literal(128)));
  }

  // k[8] == 1 and reversed operand order:
  // bit_slice(add(383, concat(0, x)), 8, 1) -> ule(x, 128).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("k_msb_one_reversed", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue sum = fb.Add(fb.Literal(UBits(256 + 127, 9)), z);
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::ULe(m::Concat(m::Param("x")), m::Literal(128)));
  }

  // Known leading one: bit_slice(add(concat(1, x), 127), 8, 1) -> ule(x, 128).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("leading_one", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue o = fb.Concat({fb.Literal(UBits(1, 1)), x});
    BValue sum = fb.Add(o, fb.Literal(UBits(127, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::ULe(m::Concat(m::Param("x")), m::Literal(128)));
  }
}

TEST_F(BitSliceSimplificationPassTest, SubBorrowExtractionConstantAndDynamic) {
  // sub(concat(0, x), k) with k[8] == 0 -> ult(x, k_low).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("sub_const_rhs", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue diff = fb.Subtract(z, fb.Literal(UBits(53, 9)));
    BValue borrow = fb.BitSlice(diff, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(borrow));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::ULt(m::Concat(m::Param("x")), m::Literal(53)));
  }

  // sub(k, concat(0, x)) with k[8] == 1 and even k_low -> ule(x, k_low).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("sub_const_lhs", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue diff = fb.Subtract(fb.Literal(UBits(256 + 52, 9)), z);
    BValue borrow = fb.BitSlice(diff, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(borrow));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::ULe(m::Concat(m::Param("x")), m::Literal(52)));
  }

  // sub(k, concat(0, x)) with trailing 1s in k skips borrow-free LSBs:
  // 53 = 0b00110101 has 1 trailing 1 -> narrows to 7-bit ule(x[7:1], 26).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("sub_const_lhs_trailing_ones", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue diff = fb.Subtract(fb.Literal(UBits(256 + 53, 9)), z);
    BValue borrow = fb.BitSlice(diff, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(borrow));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(
        f->return_value(),
        m::ULe(m::Concat(m::BitSlice(m::Param("x"), 1, 7)), m::Literal(26)));
  }

  // Dynamic sub with both top bits known (works without estimators).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("sub_dynamic", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue y = fb.Param("y", p->GetBitsType(8));
    BValue zx = fb.Concat({fb.Literal(UBits(1, 1)), x});
    BValue zy = fb.Concat({fb.Literal(UBits(0, 1)), y});
    BValue diff = fb.Subtract(zx, zy);
    BValue borrow = fb.BitSlice(diff, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(borrow));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::UGe(m::Concat(m::Param("x")), m::Concat(m::Param("y"))));
  }
}

TEST_F(BitSliceSimplificationPassTest, AddCarryExtractionDynamicAndEstimators) {
  auto make_dynamic_add = [](Package* p) -> absl::StatusOr<Function*> {
    FunctionBuilder fb("dyn_add", p);
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue y = fb.Param("y", p->GetBitsType(8));
    BValue zx = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue zy = fb.Concat({fb.Literal(UBits(0, 1)), y});
    BValue sum = fb.Add(zx, zy);
    return fb.BuildWithReturnValue(fb.BitSlice(sum, /*start=*/8, /*width=*/1));
  };

  // Without estimators, inserting a new `not` is conservatively skipped.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, make_dynamic_add(p.get()));
    EXPECT_THAT(Run(f), IsOkAndHolds(false));
  }

  // Under unit estimators, `not + ugt` has delay 2 > 1 and is rejected.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, make_dynamic_add(p.get()));
    OptimizationPassOptions opts;
    XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));
    XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("unit"));
    EXPECT_THAT(Run(f, opts), IsOkAndHolds(false));
  }

  // Under asap7 estimators, `ugt(x, not(y))` strictly wins and is emitted.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, make_dynamic_add(p.get()));
    OptimizationPassOptions opts;
    XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("asap7"));
    XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("asap7"));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f, opts), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::UGt(m::Concat(m::Param("x")),
                                          m::Not(m::Concat(m::Param("y")))));
  }

  // When one operand is already `not`, unwrapping it needs no new inverter and
  // succeeds even without estimators.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("dyn_add_existing_not", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue y = fb.Param("y", p->GetBitsType(8));
    BValue zx = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue ny = fb.Not(fb.Concat({fb.Literal(UBits(1, 1)), y}));
    BValue sum = fb.Add(zx, ny);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.BitSlice(
                                               sum, /*start=*/8, /*width=*/1)));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::UGt(m::Concat(m::Param("x")), m::Concat(m::Param("y"))));
  }

  // With asymmetric arrival times under asap7, `not` goes on the earlier
  // operand (`x` is a Param, `y` is delayed by a multiply).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("dyn_add_asymmetric_delay", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue y = fb.Param("y", p->GetBitsType(8));
    BValue slow_y = fb.UMul(y, y);
    BValue zx = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue zy = fb.Concat({fb.Literal(UBits(0, 1)), slow_y});
    BValue sum = fb.Add(zx, zy);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.BitSlice(
                                               sum, /*start=*/8, /*width=*/1)));
    OptimizationPassOptions opts;
    XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("asap7"));
    XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("asap7"));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f, opts), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::UGt(m::Concat(m::UMul()), m::Not(m::Concat(m::Param("x")))));
  }
}

TEST_F(BitSliceSimplificationPassTest,
       AddSubCarryExtractionTrailingZeroSkipAndZeroGateFolds) {
  // Shared add with k = 128 (7 trailing zeros): carry is bare wire x[7].
  {
    auto p = CreatePackage();
    FunctionBuilder fb("shared_power_of_two_wire", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue sum = fb.Add(z, fb.Literal(UBits(128, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             fb.BuildWithReturnValue(fb.Tuple({sum, carry})));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(
        f->return_value(),
        m::Tuple(m::Add(), m::Concat(m::BitSlice(m::Param("x"), 7, 1))));
  }

  // Unknown x[8] with k = 128 (eff_width = 1): single xor(x[8], x[7]).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("unknown_top_bit_power_of_two", p.get());
    BValue x = fb.Param("x", p->GetBitsType(9));
    BValue sum = fb.Add(x, fb.Literal(UBits(128, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::Xor(m::BitSlice(m::Param("x"), 8, 1),
                                          m::BitSlice(m::Param("x"), 7, 1)));
  }

  // Constant carry = 0 with shared add and unknown x[8] -> bare wire x[8].
  {
    auto p = CreatePackage();
    FunctionBuilder fb("shared_const_carry_wire", p.get());
    BValue x = fb.Param("x", p->GetBitsType(9));
    BValue sum = fb.Add(x, fb.Literal(UBits(0, 9)));
    BValue bit8 = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             fb.BuildWithReturnValue(fb.Tuple({sum, bit8})));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::Tuple(m::Add(), m::BitSlice(m::Param("x"), 8, 1)));
  }

  // Trailing zeros narrow the comparison width to eff_width = 4.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("trailing_zeros_narrow_cmp", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue sum = fb.Add(z, fb.Literal(UBits(0x70, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(
        f->return_value(),
        m::UGt(m::Concat(m::BitSlice(m::Param("x"), 4, 4)), m::Literal(8)));
  }

  // 1-bit dynamic effective carry -> and(x, y).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("eff_width_one_dynamic_add", p.get());
    BValue x = fb.Param("x", p->GetBitsType(1));
    BValue y = fb.Param("y", p->GetBitsType(1));
    BValue a = fb.Concat({fb.Literal(UBits(0, 1)), x, fb.Literal(UBits(0, 3))});
    BValue b = fb.Concat({fb.Literal(UBits(0, 1)), y, fb.Literal(UBits(0, 3))});
    BValue sum = fb.Add(a, b);
    BValue carry = fb.BitSlice(sum, /*start=*/4, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::And(m::Concat(m::Param("x")), m::Concat(m::Param("y"))));
  }

  // eff_width == 1 sub borrow wires:
  // - constant a[n-1] = 0 -> bare wire b[n-1] (even if sub is shared)
  // - constant b[n-1] = 1 -> not(a[n-1])
  {
    auto p = CreatePackage();
    FunctionBuilder fb("eff_width_one_sub_const_lhs", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue diff = fb.Subtract(fb.Literal(UBits(0x7f, 9)), z);
    BValue borrow = fb.BitSlice(diff, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             fb.BuildWithReturnValue(fb.Tuple({diff, borrow})));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(
        f->return_value(),
        m::Tuple(m::Sub(), m::Concat(m::BitSlice(m::Param("x"), 7, 1))));
  }
  {
    auto p = CreatePackage();
    FunctionBuilder fb("eff_width_one_sub_const_rhs", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue diff = fb.Subtract(z, fb.Literal(UBits(0x80, 9)));
    BValue borrow = fb.BitSlice(diff, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(borrow));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::Not(m::Concat(m::BitSlice(m::Param("x"), 7, 1))));
  }

  // Constant carry = 1 with a[n] = 1 and unknown b[n] -> bare wire b[n]
  // (even when the add is shared).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("shared_const_carry_one_wire", p.get());
    BValue hi = fb.Param("hi", p->GetBitsType(1));
    BValue lo = fb.Param("lo", p->GetBitsType(2));
    BValue a = fb.Concat({fb.Literal(UBits(1, 1)), fb.Literal(UBits(7, 3))});
    BValue b = fb.Concat({hi, fb.Literal(UBits(1, 1)), lo});
    BValue sum = fb.Add(a, b);
    BValue bit3 = fb.BitSlice(sum, /*start=*/3, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             fb.BuildWithReturnValue(fb.Tuple({sum, bit3})));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(),
                m::Tuple(m::Add(), m::Concat(m::Param("hi"))));
  }
}

TEST_F(BitSliceSimplificationPassTest, AddSubCarryExtractionSingleCrossing) {
  // x in [0, 19] (unknown bit 4), k = 11 -> T_lo = 5, T_hi = 21.
  // Since max(x) = 19 < 21, (x + 11)[4] == uge(x, 5) with no xor.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("add_single_crossing_no_wrap", p.get());
    BValue sel = fb.Param("sel", p->GetBitsType(1));
    BValue a = fb.Param("a", p->GetBitsType(3));
    BValue b = fb.Param("b", p->GetBitsType(2));
    BValue lo = fb.Concat({fb.Literal(UBits(0, 2)), a});      // [0, 7]
    BValue hi = fb.Concat({fb.Literal(UBits(0b100, 3)), b});  // [16, 19]
    BValue x = fb.Select(sel, {lo, hi});                      // [0, 19]
    BValue sum = fb.Add(x, fb.Literal(UBits(11, 5)));
    BValue bit4 = fb.BitSlice(sum, /*start=*/4, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(bit4));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::UGe(m::Select(), m::Literal(5)));
  }

  // x in [8, 23] (unknown bit 4, low bits cover [0, 15] so carry is dynamic),
  // k = 11 -> T_lo = 5, T_hi = 21. Since min(x) = 8 >= 5,
  // (x + 11)[4] == ult(x, 21) with no xor.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("add_single_crossing_lower_bounded", p.get());
    BValue sel = fb.Param("sel", p->GetBitsType(1));
    BValue a = fb.Param("a", p->GetBitsType(3));
    BValue b = fb.Param("b", p->GetBitsType(3));
    BValue lo = fb.Concat({fb.Literal(UBits(0b01, 2)), a});  // [8, 15]
    BValue hi = fb.Concat({fb.Literal(UBits(0b10, 2)), b});  // [16, 23]
    BValue x = fb.Select(sel, {lo, hi});                     // [8, 23]
    BValue sum = fb.Add(x, fb.Literal(UBits(11, 5)));
    BValue bit4 = fb.BitSlice(sum, /*start=*/4, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(bit4));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::ULt(m::Select(), m::Literal(21)));
  }

  // sub(x, const) single-crossing: x in [0, 9], k = 3 (4-bit) ->
  // -k = 13 -> T_lo = 3, T_hi = 11. Since max(x) = 9 < 11 and neg_k[3] = 1,
  // (x - 3)[3] == ult(x, 3) with no xor.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("sub_const_rhs_single_crossing", p.get());
    BValue sel = fb.Param("sel", p->GetBitsType(1));
    BValue a = fb.Param("a", p->GetBitsType(3));
    BValue b = fb.Param("b", p->GetBitsType(1));
    BValue lo = fb.Concat({fb.Literal(UBits(0, 1)), a});      // [0, 7]
    BValue hi = fb.Concat({fb.Literal(UBits(0b100, 3)), b});  // [8, 9]
    BValue x = fb.Select(sel, {lo, hi});                      // [0, 9]
    BValue diff = fb.Subtract(x, fb.Literal(UBits(3, 4)));
    BValue bit3 = fb.BitSlice(diff, /*start=*/3, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(bit3));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::ULt(m::Select(), m::Literal(3)));
  }

  // sub(const, x) single-crossing: k = 4 (k_low = 4, k_n = 0, even so t = 0)
  // in 4 bits -> T_lo = 5, T_hi = 13. With x in [0, 11] (low bits [0, 7]
  // straddle 4, and max < 13), (4 - x)[3] == uge(x, 5).
  {
    auto p = CreatePackage();
    FunctionBuilder fb("sub_const_lhs_single_crossing", p.get());
    BValue sel = fb.Param("sel", p->GetBitsType(1));
    BValue a = fb.Param("a", p->GetBitsType(3));
    BValue b = fb.Param("b", p->GetBitsType(2));
    BValue lo = fb.Concat({fb.Literal(UBits(0, 1)), a});     // [0, 7]
    BValue hi = fb.Concat({fb.Literal(UBits(0b10, 2)), b});  // [8, 11]
    BValue x = fb.Select(sel, {lo, hi});                     // [0, 11]
    BValue diff = fb.Subtract(fb.Literal(UBits(4, 4)), x);
    BValue bit3 = fb.BitSlice(diff, /*start=*/3, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(bit3));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value(), m::UGe(m::Select(), m::Literal(5)));
  }
}

TEST_F(BitSliceSimplificationPassTest,
       AddSubCarryExtractionUnknownTopBitXorDelegatesToEstimators) {
  auto make_unknown_msb_add = [](Package* p,
                                 int64_t n) -> absl::StatusOr<Function*> {
    FunctionBuilder fb("unknown_msb_add", p);
    BValue x = fb.Param("x", p->GetBitsType(n + 1));
    BValue sum = fb.Add(x, fb.Literal(UBits(5, n + 1)));
    return fb.BuildWithReturnValue(fb.BitSlice(sum, /*start=*/n, /*width=*/1));
  };

  // No estimators: conservatively skipped.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, make_unknown_msb_add(p.get(), 8));
    EXPECT_THAT(Run(f), IsOkAndHolds(false));
  }

  // Unit estimators: rejected (xor + cmp has depth 2 > 1).
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, make_unknown_msb_add(p.get(), 8));
    OptimizationPassOptions opts;
    XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));
    XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("unit"));
    EXPECT_THAT(Run(f, opts), IsOkAndHolds(false));
  }

  // asap7 estimators at N = 8: accepted -> xor(x[8], ugt(x[7:0], 250)).
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, make_unknown_msb_add(p.get(), 8));
    OptimizationPassOptions opts;
    XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("asap7"));
    XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("asap7"));
    ScopedVerifyEquivalence sve(f, kProverTimeout);
    ASSERT_THAT(Run(f, opts), IsOkAndHolds(true));
    EXPECT_THAT(
        f->return_value(),
        m::Xor(m::BitSlice(m::Param("x"), 8, 1),
               m::UGt(m::BitSlice(m::Param("x"), 0, 8), m::Literal(250))));
  }

  // sky130 estimators: narrow N = 2 is rejected (xor area intercept exceeds
  // 3-bit adder savings), while wide N = 8 is accepted.
  {
    auto p_narrow = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f_narrow,
                             make_unknown_msb_add(p_narrow.get(), 2));
    OptimizationPassOptions opts;
    XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("sky130"));
    XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("sky130"));
    EXPECT_THAT(Run(f_narrow, opts), IsOkAndHolds(false));

    auto p_wide = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f_wide,
                             make_unknown_msb_add(p_wide.get(), 8));
    ScopedVerifyEquivalence sve(f_wide, kProverTimeout);
    ASSERT_THAT(Run(f_wide, opts), IsOkAndHolds(true));
    EXPECT_THAT(
        f_wide->return_value(),
        m::Xor(m::BitSlice(m::Param("x"), 8, 1),
               m::UGt(m::BitSlice(m::Param("x"), 0, 8), m::Literal(250))));
  }
}

TEST_F(BitSliceSimplificationPassTest, AddCarryExtractionSharedAndLowOptLevel) {
  // Shared add does not emit a duplicate comparator.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("shared_add", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue sum = fb.Add(z, fb.Literal(UBits(127, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             fb.BuildWithReturnValue(fb.Tuple({sum, carry})));
    EXPECT_THAT(Run(f), IsOkAndHolds(false));
  }

  // opt_level < 2 (narrowing disabled) skips single-use comparator emission.
  {
    auto p = CreatePackage();
    FunctionBuilder fb("low_opt_level", p.get());
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue z = fb.Concat({fb.Literal(UBits(0, 1)), x});
    BValue sum = fb.Add(z, fb.Literal(UBits(127, 9)));
    BValue carry = fb.BitSlice(sum, /*start=*/8, /*width=*/1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(carry));
    OptimizationPassOptions opts;
    opts.opt_level = 1;
    EXPECT_THAT(Run(f, opts), IsOkAndHolds(false));
  }
}

TEST_F(BitSliceSimplificationPassTest,
       AddCarryExtractionKnownResultBitFromMultiIntervalHole) {
  // x in [0, 3] U [12, 15], k = 4 -> (x + 4) in [4, 7] U [0, 3] -> bit 3 is
  // always 0 even though min(x) = 0 < T_lo = 4 and max(x) = 15 >= T_hi = 12.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(2));
  BValue b = fb.Param("b", p->GetBitsType(2));
  BValue lo = fb.Concat({fb.Literal(UBits(0b00, 2)), a});
  BValue hi = fb.Concat({fb.Literal(UBits(0b11, 2)), b});
  BValue x = fb.Select(sel, {lo, hi});
  BValue sum = fb.Add(x, fb.Literal(UBits(4, 4)));
  BValue bit3 = fb.BitSlice(sum, /*start=*/3, /*width=*/1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(bit3));
  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 1)));
}

void IrFuzzBitSliceSimplification(FuzzPackageWithArgs fuzz_package_with_args) {
  BitSliceSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzBitSliceSimplification)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

void IrFuzzBitSliceSimplificationWithEstimators(
    FuzzPackageWithArgs fuzz_package_with_args) {
  BitSliceSimplificationPass pass;
  OptimizationPassOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(options.delay_estimator, GetDelayEstimator("asap7"));
  XLS_ASSERT_OK_AND_ASSIGN(options.area_estimator, GetAreaEstimator("asap7"));
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass,
                                 options);
}
FUZZ_TEST(IrFuzzTest, IrFuzzBitSliceSimplificationWithEstimators)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
