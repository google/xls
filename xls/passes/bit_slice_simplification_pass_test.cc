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
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/statusor.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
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

  absl::StatusOr<bool> Run(Function* f) {
    PassResults results;
    OptimizationContext context;
    XLS_ASSIGN_OR_RETURN(bool changed,
                         BitSliceSimplificationPass().RunOnFunctionBase(
                             f, OptimizationPassOptions(), &results, context));
    XLS_RETURN_IF_ERROR(
        DeadCodeEliminationPass()
            .RunOnFunctionBase(f, OptimizationPassOptions(), &results, context)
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

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRight) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(128));
  BValue amount = fb.Param("amount", p->GetBitsType(32));
  fb.BitSlice(fb.Shrl(x, amount), 0, 8);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::DynamicBitSlice(m::Param("x"), m::Param("amount"), 8));
  // The canonical form should not be turned back into a full-width shift.
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRightSeparateUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shifted = fb.Shrl(fb.Param("x", p->GetBitsType(128)),
                           fb.Param("amount", p->GetBitsType(32)));
  std::vector<BValue> bits;
  for (int64_t i = 0; i < 8; ++i) {
    bits.push_back(fb.BitSlice(shifted, i, 1));
  }
  fb.Tuple(bits);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  Node* shared_slice = f->return_value()->operand(0)->operand(0);
  EXPECT_THAT(shared_slice, m::DynamicBitSlice(m::Param(), m::Param(), 8));
  for (int64_t i = 0; i < 8; ++i) {
    EXPECT_THAT(f->return_value()->operand(i), m::BitSlice(shared_slice, i, 1));
  }
}

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRightOverlappingUsers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shifted = fb.Shrl(fb.Param("x", p->GetBitsType(128)),
                           fb.Param("amount", p->GetBitsType(32)));
  fb.Tuple({fb.BitSlice(shifted, 0, 5), fb.BitSlice(shifted, 3, 5)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(f), IsOkAndHolds(true));
  Node* shared_slice = f->return_value()->operand(0)->operand(0);
  EXPECT_THAT(shared_slice, m::DynamicBitSlice(m::Param(), m::Param(), 8));
  EXPECT_THAT(f->return_value(), m::Tuple(m::BitSlice(shared_slice, 0, 5),
                                          m::BitSlice(shared_slice, 3, 5)));
}

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRightWithWideUser) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shifted = fb.Shrl(fb.Param("x", p->GetBitsType(128)),
                           fb.Param("amount", p->GetBitsType(32)));
  fb.Tuple({fb.BitSlice(shifted, 0, 8), shifted});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence equivalent(f, kProverTimeout);
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Tuple(m::BitSlice(m::Shrl()), m::Shrl()));
}

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRightCoveringFullWidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shifted = fb.Shrl(fb.Param("x", p->GetBitsType(128)),
                           fb.Param("amount", p->GetBitsType(32)));
  fb.Tuple({fb.BitSlice(shifted, 0, 8), fb.BitSlice(shifted, 120, 8)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedVerifyEquivalence equivalent(f, kProverTimeout);
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Tuple(m::BitSlice(m::Shrl(), 0, 8),
                                          m::BitSlice(m::Shrl(), 120, 8)));
}

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRightWithImplicitUse) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue shifted = fb.Shrl(fb.Param("x", p->GetBitsType(128)),
                           fb.Param("amount", p->GetBitsType(32)));
  fb.BitSlice(shifted, 0, 8);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(shifted));
  ASSERT_TRUE(f->HasImplicitUse(shifted.node()));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::Shrl());
}

TEST_F(BitSliceSimplificationPassTest,
       LowBitsOfArithmeticShiftAreNotZeroFilled) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.BitSlice(fb.Shra(fb.Param("x", p->GetBitsType(128)),
                      fb.Param("amount", p->GetBitsType(32))),
              0, 8);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(), m::BitSlice(m::Shra()));
}

TEST_F(BitSliceSimplificationPassTest,
       LowBitsOfShiftRightPartialAndFullOvershift) {
  for (int64_t amount :
       std::vector<int64_t>{0, 120, 121, 127, 128, 129, 0xffffffffLL}) {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    fb.BitSlice(fb.Shrl(fb.Param("x", p->GetBitsType(128)),
                        fb.Literal(UBits(amount, 32))),
                0, 8);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
    ScopedVerifyEquivalence equivalent(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
  }
}

TEST_F(BitSliceSimplificationPassTest, LowBitsOfShiftRightScaledIndex) {
  for (int64_t index_width : {4, 32}) {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    BValue index = fb.Param("index", p->GetBitsType(index_width));
    BValue amount = fb.Concat({index, fb.Literal(UBits(0, 3))});
    fb.BitSlice(fb.Shrl(fb.Param("x", p->GetBitsType(128)), amount), 0, 8);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
    ScopedVerifyEquivalence equivalent(f, kProverTimeout);
    ASSERT_THAT(Run(f), IsOkAndHolds(true));
    ASSERT_TRUE(f->return_value()->Is<Select>());
    Select* select = f->return_value()->As<Select>();
    EXPECT_EQ(select->cases().size(), 16);
    EXPECT_EQ(select->default_value().has_value(), index_width > 4);
    if (select->default_value().has_value()) {
      EXPECT_THAT(*select->default_value(), m::Literal(0));
    }
  }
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

void IrFuzzBitSliceSimplification(FuzzPackageWithArgs fuzz_package_with_args) {
  BitSliceSimplificationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzBitSliceSimplification)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
