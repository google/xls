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

#include "xls/passes/stateless_query_engine.h"

#include <optional>
#include <string_view>

#include "gtest/gtest.h"
#include "absl/log/log.h"
#include "xls/common/status/matchers.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/package.h"
#include "xls/ir/ternary.h"

namespace xls {
namespace {

class StatelessQueryEngineTest : public IrTestBase {};

TEST_F(StatelessQueryEngineTest, ArbitraryNode) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.Add(fb.Literal(UBits(65, 7)), fb.Literal(Bits::AllOnes(7)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0bXXX_XXXX");
  EXPECT_FALSE(query_engine.AtLeastOneBitTrue(f->return_value()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(f->return_value()));
  EXPECT_FALSE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, Literal) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.Literal(UBits(65, 7));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b100_0001");
  EXPECT_TRUE(query_engine.AtLeastOneBitTrue(f->return_value()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(f->return_value()));
  EXPECT_FALSE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, ZeroLiteral) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.Literal(UBits(0, 7));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b000_0000");
  EXPECT_FALSE(query_engine.AtLeastOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(f->return_value()));
  EXPECT_FALSE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, OneHotLiteral) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.Literal(UBits(16, 7));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b001_0000");
  EXPECT_TRUE(query_engine.AtLeastOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, OneHotLsb) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.OneHot(fb.Param("p", p.GetBitsType(13)), LsbOrMsb::kLsb);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0bXX_XXXX_XXXX_XXXX");
  EXPECT_TRUE(query_engine.AtLeastOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, OneHotMsb) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.OneHot(fb.Param("p", p.GetBitsType(13)), LsbOrMsb::kMsb);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0bXX_XXXX_XXXX_XXXX");
  EXPECT_TRUE(query_engine.AtLeastOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(f->return_value()));
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, ExactlyOneBitTrueConcatNotXAndX) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", p.GetBitsType(1));
  BValue selector = fb.Concat({fb.Not(x), x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(selector));
  VLOG(3) << f->DumpIr();

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, ComplementaryBitsWithLiteralZero) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue zero = fb.Literal(UBits(0, 1));
  BValue selector = fb.Concat({fb.Not(zero), zero});
  XLS_ASSERT_OK(fb.Build().status());

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(selector.node()));
}

TEST_F(StatelessQueryEngineTest, ComplementaryBitsWithZeroPadding) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", p.GetBitsType(1));
  BValue zero = fb.Literal(UBits(0, 3));
  BValue one_hot = fb.Concat({zero, x, zero, fb.Not(x), zero});
  BValue extra_bit = fb.Concat({x, fb.Not(x), x});
  BValue wide = fb.Param("wide", p.GetBitsType(2));
  BValue two_hot = fb.Concat({wide, fb.Not(wide)});
  XLS_ASSERT_OK(fb.Build().status());

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(one_hot.node()));
  EXPECT_TRUE(query_engine.AtLeastOneBitTrue(one_hot.node()));
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(one_hot.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(extra_bit.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(two_hot.node()));
}

TEST_F(StatelessQueryEngineTest, ExactlyOneBitTrueConcatEqXZeroAndX) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", p.GetBitsType(1));
  BValue zero = fb.Literal(UBits(0, 1));
  BValue selector = fb.Concat({fb.Eq(x, zero), x});
  BValue commuted = fb.Concat({fb.Eq(zero, x), x});
  BValue unrelated = fb.Concat({fb.Eq(x, zero), zero});
  XLS_ASSERT_OK(fb.Build().status());

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(selector.node()));
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(commuted.node()));
  EXPECT_FALSE(query_engine.AtLeastOneBitTrue(unrelated.node()));
}

TEST_F(StatelessQueryEngineTest, AtMostOneBitTrueDecode) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue index = fb.Param("index", p.GetBitsType(7));
  BValue decoded = fb.Decode(index, /*width=*/64);
  XLS_ASSERT_OK(fb.Build().status());

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(decoded.node()));
  EXPECT_FALSE(query_engine.AtLeastOneBitTrue(decoded.node()));
}

TEST_F(StatelessQueryEngineTest, AtMostOneBitTrueLogicalShifts) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", p.GetBitsType(4));
  BValue amt = fb.Param("amt", p.GetBitsType(4));
  BValue shll_one = fb.Shll(fb.Literal(UBits(1, 8)), amt);
  BValue shrl_one_hot = fb.Shrl(fb.OneHot(x, LsbOrMsb::kLsb), amt);
  BValue chained_shift = fb.Shrl(shll_one, amt);
  BValue shll_unknown = fb.Shll(x, amt);
  BValue shll_two_bits = fb.Shll(fb.Literal(UBits(0b11, 8)), amt);
  XLS_ASSERT_OK(fb.Build().status());

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(shll_one.node()));
  EXPECT_FALSE(query_engine.AtLeastOneBitTrue(shll_one.node()));
  EXPECT_FALSE(query_engine.ExactlyOneBitTrue(shll_one.node()));

  EXPECT_TRUE(query_engine.AtMostOneBitTrue(shrl_one_hot.node()));
  EXPECT_FALSE(query_engine.AtLeastOneBitTrue(shrl_one_hot.node()));
  EXPECT_FALSE(query_engine.ExactlyOneBitTrue(shrl_one_hot.node()));

  EXPECT_TRUE(query_engine.AtMostOneBitTrue(chained_shift.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(shll_unknown.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(shll_two_bits.node()));
}

TEST_F(StatelessQueryEngineTest, AtMostOneBitTrueArithmeticShiftRight) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", p.GetBitsType(4));
  BValue one_bit = fb.Param("one_bit", p.GetBitsType(1));
  BValue amt = fb.Param("amt", p.GetBitsType(4));
  BValue one_hot = fb.OneHot(x, LsbOrMsb::kLsb);
  BValue shra_positive_lit = fb.Shra(fb.Literal(UBits(0b0100, 4)), amt);
  BValue shra_zext_one_bit = fb.Shra(fb.ZeroExtend(one_bit, 4), amt);
  BValue shra_negative_lit = fb.Shra(fb.Literal(UBits(0b1000, 4)), amt);
  BValue shra_msb_one_bit =
      fb.Shra(fb.Concat({one_bit, fb.Literal(UBits(0, 3))}), amt);
  BValue shra_unknown_sign = fb.Shra(one_hot, amt);
  XLS_ASSERT_OK(fb.Build().status());

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(shra_positive_lit.node()));
  EXPECT_TRUE(query_engine.AtMostOneBitTrue(shra_zext_one_bit.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(shra_negative_lit.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(shra_msb_one_bit.node()));
  EXPECT_FALSE(query_engine.AtMostOneBitTrue(shra_unknown_sign.node()));
}

TEST_F(StatelessQueryEngineTest, ExactlyOneBitTrueConcatEqShiftedOneZero) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue amt = fb.Param("amt", p.GetBitsType(3));
  BValue shifted = fb.Shll(fb.Literal(UBits(1, 8)), amt);
  BValue shifted_eq_zero = fb.Eq(shifted, fb.Literal(UBits(0, 8)));
  BValue selector = fb.Concat({shifted_eq_zero, shifted});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(selector));

  StatelessQueryEngine query_engine;
  EXPECT_TRUE(query_engine.ExactlyOneBitTrue(f->return_value()));
}

TEST_F(StatelessQueryEngineTest, ZeroExtend) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.ZeroExtend(fb.Param("p", p.GetBitsType(13)), 16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b000X_XXXX_XXXX_XXXX");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 0);
}

TEST_F(StatelessQueryEngineTest, SignExtendOfConcat) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.SignExtend(
      fb.Concat({fb.Literal(UBits(0, 1)), fb.Param("p", p.GetBitsType(13))}),
      16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b000X_XXXX_XXXX_XXXX");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 0);
}

TEST_F(StatelessQueryEngineTest, SignExtendOfNegativeConcat) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.SignExtend(
      fb.Concat({fb.Literal(UBits(1, 1)), fb.Param("p", p.GetBitsType(13))}),
      16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b111X_XXXX_XXXX_XXXX");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 0);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 3);
}

TEST_F(StatelessQueryEngineTest, SignExtendOfParam) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.SignExtend(fb.Param("foo", p.GetBitsType(3)), 16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0bXXXX_XXXX_XXXX_XXXX");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 14);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), std::nullopt);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), std::nullopt);
}

TEST_F(StatelessQueryEngineTest, ZeroExtendOfLiteral) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.ZeroExtend(fb.Literal(UBits(0b101, 3)), 16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b0000_0000_0000_0101");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 13);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 13);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 0);
}

TEST_F(StatelessQueryEngineTest, SignExtendOfNegativeLiteral) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.SignExtend(fb.Literal(UBits(1, 1)), 16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b1111_1111_1111_1111");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 16);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 0);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 16);
}

TEST_F(StatelessQueryEngineTest, SignExtendOfLiteral) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.SignExtend(fb.Literal(UBits(0, 1)), 16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b0000_0000_0000_0000");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 16);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 16);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 0);
}

TEST_F(StatelessQueryEngineTest, Concat) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.Concat({fb.Literal(UBits(0b101, 3)), fb.Param("p", p.GetBitsType(10)),
             fb.Literal(UBits(0b010, 3))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b101X_XXXX_XXXX_X010");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 1);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 0);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 1);
}

TEST_F(StatelessQueryEngineTest, ZeroExtendConcat) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  fb.Concat({fb.Literal(UBits(0, 3)), fb.Param("p", p.GetBitsType(13))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  StatelessQueryEngine query_engine;
  EXPECT_EQ(query_engine.ToString(f->return_value()), "0b000X_XXXX_XXXX_XXXX");
  EXPECT_EQ(query_engine.KnownLeadingSignBits(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingZeros(f->return_value()), 3);
  EXPECT_EQ(query_engine.KnownLeadingOnes(f->return_value()), 0);
}

TEST_F(StatelessQueryEngineTest, KnownNotEqualsOneHot) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x1 = fb.Param("x1", p.GetBitsType(1));
  BValue x2 = fb.Param("x2", p.GetBitsType(2));
  BValue oh2 = fb.OneHot(x1, LsbOrMsb::kLsb);
  BValue oh3 = fb.OneHot(x2, LsbOrMsb::kLsb);
  fb.Tuple({oh2, oh3});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  (void)f;

  StatelessQueryEngine query_engine;
  // Distinct bits of a OneHot node with an unknown input are not assumed
  // unequal; in particular, width-3 one_hot can have two bits both equal to 0
  // (e.g. x2 == 0 yields 0b100, where bit 0 == bit 1 == 0).
  EXPECT_FALSE(query_engine.KnownNotEquals(TreeBitLocation(oh2.node(), 0),
                                           TreeBitLocation(oh2.node(), 1)));
  EXPECT_FALSE(query_engine.KnownNotEquals(TreeBitLocation(oh3.node(), 0),
                                           TreeBitLocation(oh3.node(), 1)));
  EXPECT_FALSE(query_engine.KnownNotEquals(TreeBitLocation(oh3.node(), 0),
                                           TreeBitLocation(oh3.node(), 2)));
  EXPECT_FALSE(query_engine.KnownNotEquals(TreeBitLocation(oh3.node(), 1),
                                           TreeBitLocation(oh3.node(), 2)));
}

TEST_F(StatelessQueryEngineTest, ZeroBitGetTernary) {
  Package p("test_package");
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", p.GetBitsType(0));
  XLS_ASSERT_OK(fb.Build());

  StatelessQueryEngine query_engine;
  std::optional<SharedLeafTypeTree<TernaryVector>> ternary =
      query_engine.GetTernary(x.node());
  ASSERT_TRUE(ternary.has_value());
  EXPECT_EQ(ternary->Get({}), TernaryVector{});
}

}  // namespace
}  // namespace xls
