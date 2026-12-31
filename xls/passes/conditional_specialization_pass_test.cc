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

#include "xls/passes/conditional_specialization_pass.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/package.h"
#include "xls/ir/value.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::A;
using ::testing::Optional;

class ConditionalSpecializationPassTest : public IrTestBase {
 protected:
  absl::StatusOr<bool> Run(
      FunctionBase* f, bool use_bdd = true,
      bool optimize_for_best_case_throughput = false,
      bool eliminate_noop_next = true,
      std::optional<bool> decouple_state_access = std::nullopt) {
    PassResults results;
    OptimizationPassOptions options;
    options.optimize_for_best_case_throughput =
        optimize_for_best_case_throughput;
    options.eliminate_noop_next = eliminate_noop_next;
    if (decouple_state_access.has_value()) {
      options.decouple_state_access = *decouple_state_access;
    }
    OptimizationContext context;
    XLS_ASSIGN_OR_RETURN(
        bool changed, ConditionalSpecializationPass(use_bdd).RunOnFunctionBase(
                          f, options, &results, context));
    return changed;
  }
  absl::StatusOr<bool> Run(
      Package* p, bool use_bdd = true,
      bool optimize_for_best_case_throughput = false,
      bool eliminate_noop_next = true,
      std::optional<bool> decouple_state_access = std::nullopt) {
    PassResults results;
    OptimizationPassOptions options;
    options.optimize_for_best_case_throughput =
        optimize_for_best_case_throughput;
    options.eliminate_noop_next = eliminate_noop_next;
    if (decouple_state_access.has_value()) {
      options.decouple_state_access = *decouple_state_access;
    }
    OptimizationContext context;
    return ConditionalSpecializationPass(use_bdd).Run(p, options, &results,
                                                      context);
  }
};

// Builds the flag equations from google/xls#5152. Keeping the comparisons
// inline makes the pass test independent of DSLX function inlining.
absl::StatusOr<Function*> BuildRedundantFlagRepro(Package* p, bool with_mux) {
  FunctionBuilder fb(with_mux ? "repro_mux" : "repro_direct", p);
  std::optional<BValue> sel;
  if (with_mux) {
    sel = fb.Param("sel", p->GetBitsType(1));
  }
  BValue is_a = fb.Param("is_a", p->GetBitsType(1));
  BValue is_b = fb.Param("is_b", p->GetBitsType(1));
  BValue a_in = fb.Param("a_in", p->GetBitsType(8));
  BValue b_in = fb.Param("b_in", p->GetBitsType(8));
  std::optional<BValue> b_alt;
  if (with_mux) {
    b_alt = fb.Param("b_alt", p->GetBitsType(8));
  }
  BValue b_val = b_in;
  if (with_mux) {
    b_val = fb.Select(*sel, *b_alt, b_in);
  }

  BValue a_c0 = fb.Select(is_a, fb.Eq(a_in, fb.Literal(UBits(0x5a, 8))),
                          fb.Eq(fb.BitSlice(a_in, /*start=*/1, /*width=*/7),
                                fb.Literal(UBits(0x31, 7))));
  BValue a_c1_cmp = fb.Eq(fb.BitSlice(a_in, /*start=*/4, /*width=*/4),
                          fb.Literal(UBits(0xa, 4)));
  BValue a_c1 = fb.And(is_a, a_c1_cmp);
  BValue a_c2 = fb.Eq(fb.BitSlice(a_in, /*start=*/0, /*width=*/5),
                      fb.Literal(UBits(0x11, 5)));

  BValue b_c0 = fb.Select(is_b, fb.Eq(b_val, fb.Literal(UBits(0x5a, 8))),
                          fb.Eq(fb.BitSlice(b_val, /*start=*/1, /*width=*/7),
                                fb.Literal(UBits(0x31, 7))));
  BValue b_c1_cmp = fb.Eq(fb.BitSlice(b_val, /*start=*/4, /*width=*/4),
                          fb.Literal(UBits(0xa, 4)));
  BValue b_c1 = fb.And(is_b, b_c1_cmp);
  BValue b_c2 = fb.Eq(fb.BitSlice(b_val, /*start=*/0, /*width=*/5),
                      fb.Literal(UBits(0x11, 5)));

  BValue c0 = fb.Or({a_c0, b_c0, fb.And({a_c2, is_b, b_c1_cmp}),
                     fb.And({is_a, a_c1_cmp, b_c2})});
  BValue c1 = fb.And(fb.Or({a_c1, b_c1}), fb.Not(c0));
  BValue c2 = fb.And({fb.Or({a_c2, b_c2}), fb.Not(c0), fb.Not(c1)});
  return fb.BuildWithReturnValue(fb.Tuple({c0, c1, c2}));
}

TEST_F(ConditionalSpecializationPassTest,
       RemovesRedundantNegatedTermAcrossMuxedOperand) {
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f, BuildRedundantFlagRepro(p.get(), /*with_mux=*/false));
    solvers::ScopedVerifyEquivalence sve{f};
    EXPECT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value()->As<Tuple>()->operand(2),
                m::And(m::Or(), m::Not(), m::Literal(1)));
  }
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f, BuildRedundantFlagRepro(p.get(), /*with_mux=*/true));
    solvers::ScopedVerifyEquivalence sve{f};
    EXPECT_THAT(Run(f), IsOkAndHolds(true));
    EXPECT_THAT(f->return_value()->As<Tuple>()->operand(2),
                m::And(m::Or(), m::Not(), m::Literal(1)));
  }
}

TEST_F(ConditionalSpecializationPassTest, SpecializeSelectSimple) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[1], b: bits[31], z: bits[32]) -> bits[32] {
  concat: bits[32] = concat(a, b)
  ret sel.2: bits[32] = sel(a, cases=[z, concat])
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::Param("a"),
                {m::Param("z"), m::Concat(m::Literal(1), m::Param("b"))}));
}

TEST_F(ConditionalSpecializationPassTest, SpecializeSelectMultipleBranches) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
  add.1: bits[32] = add(a, x)
  add.2: bits[32] = add(a, y)
  add.3: bits[32] = add(a, z)
  ret sel.4: bits[32] = sel(a, cases=[add.1, add.2, add.3], default=a)
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("a"),
                        {m::Add(m::Literal(0), m::Param("x")),
                         m::Add(m::Literal(1), m::Param("y")),
                         m::Add(m::Literal(2), m::Param("z"))},
                        m::Param("a")));
}

TEST_F(ConditionalSpecializationPassTest, SpecializeSelectSelectorExpression) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], x: bits[1]) -> bits[1] {
  literal.1: bits[32] = literal(value=7)
  ult.2: bits[1] = ult(a, literal.1)
  not.3: bits[1] = not(ult.2)
  ret sel.4: bits[1] = sel(ult.2, cases=[not.3, x])
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::ULt(m::Param("a"), m::Literal(7)),
                                           {m::Literal(1), m::Param("x")}));
}

TEST_F(ConditionalSpecializationPassTest, SpecializeSelectNegative0) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], x: bits[32], y: bits[32]) -> bits[32] {
  not.1: bits[32] = not(a)
  add.2: bits[32] = add(not.1, x)
  add.3: bits[32] = add(not.1, y)
  ret sel.4: bits[32] = sel(a, cases=[add.2, add.3], default=a)
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("a"),
                        /*cases=*/
                        {m::Add(m::Literal(0xffffffff), m::Param("x")),
                         m::Add(m::Literal(0xfffffffe), m::Param("y"))},
                        /*default_value=*/m::Param("a")));
}

TEST_F(ConditionalSpecializationPassTest, SpecializeSelectNegative1) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], x: bits[32], y: bits[32]) -> bits[32] {
  add.1: bits[32] = add(a, y)
  sel.2: bits[32] = sel(a, cases=[x, add.1], default=a)
  ret add.3: bits[32] = add(add.1, sel.2)
}
  )",
                                                       p.get()));
  // Similar to the negative test above, the select arm could be specialized
  // by creating a separate copy of the add.1 Node to be used in the return
  // value, and then replacing only the one used in the select arm.
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializeSelectWithDuplicateCaseArms) {
  // If an expression is used as more than one arm of the select it should not
  // be transformed because the same expression is used for multiple case
  // values.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], y: bits[32]) -> bits[32] {
  add: bits[32] = add(a, y)
  ret sel: bits[32] = sel(a, cases=[add, add], default=a)
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, Consecutive2WaySelects) {
  //
  //  a   b
  //   \ /
  //   sel1 ----+-- p         a
  //    |       |       =>    |
  //    |  c    |             |  c
  //    | /     |             | /
  //   sel0 ----+            sel0 ----- p
  //    |                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue pred = fb.Param("pred", p->GetBitsType(1));

  BValue sel1 = fb.Select(pred, {a, b});
  fb.Select(pred, {sel1, c});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(), m::Select(m::Param("pred"),
                                           /*cases=*/
                                           {m::Param("a"), m::Param("c")}));
}

TEST_F(ConditionalSpecializationPassTest,
       Consecutive2WaySelectsWithImplicitUse) {
  //
  //    a
  //    |  c
  //    | /
  //   sel1 ----+ p
  //    |       |
  //   neg      |
  //    |       |
  //    |  d    |
  //    | /     |
  //   sel0 ----+
  //    |
  //
  // Where neg and sel0 are next-state elements of a proc. This should prevent
  // any transformations.
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  Type* u1 = p->GetBitsType(1);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a,
      p->CreateStreamingChannel("a", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b,
      p->CreateStreamingChannel("b", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_c,
      p->CreateStreamingChannel("c", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_pred,
      p->CreateStreamingChannel("pred", ChannelOps::kReceiveOnly, u1));

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue a = pb.Receive(ch_a);
  BValue b = pb.Receive(ch_b);
  BValue c = pb.Receive(ch_c);
  BValue pred = pb.Receive(ch_pred);

  pb.ReadStateElement("st0", Value(UBits(0, 32)));
  pb.ReadStateElement("st1", Value(UBits(0, 32)));

  BValue sel1 = pb.Select(pred, {a, b});
  BValue neg = pb.Negate(sel1);
  BValue sel0 = pb.Select(pred, {neg, c});

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({sel0, neg}));

  EXPECT_THAT(Run(proc), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, Consecutive2WaySelectsCase2) {
  //
  //    a   b
  //     \ /
  //     sel1 -+-- p          b
  //      |    |              |
  //   c  |    |      =>   c  |
  //    \ |    |            \ |
  //     sel0 -+             sel0 ---- p
  //      |                   |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue pred = fb.Param("pred", p->GetBitsType(1));

  BValue sel1 = fb.Select(pred, {a, b});
  fb.Select(pred, {c, sel1});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Select(m::Param("pred"),
                        /*cases=*/{m::Param("c"), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, DuplicateArmSpecialization) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(s: bits[1], x: bits[8], y: bits[8]) -> bits[8] {
   sel0: bits[8] = sel(s, cases=[x,y])
   neg_sel0: bits[8] = neg(sel0)
   sel1: bits[8] = sel(s, cases=[neg_sel0, y])
   neg_sel1: bits[8] = neg(sel1)
   ret sel2: bits[8] = sel(s, cases=[neg_sel1, y])
}
  )",
                                                       p.get()));
  // 's' operand of sel0 can be specialized 0 due to sel1 *and* sel2 arm
  // specialization.  This should not cause a crash.
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::Select(m::Param("s"), {m::Neg(m::Neg(m::Param("x"))), m::Param("y")}));
}

TEST_F(ConditionalSpecializationPassTest, SpecializePrioritySelectSimple) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[2], b: bits[30], case0: bits[32], case_d: bits[32]) -> bits[32] {
  case1: bits[32] = concat(a, b)
  ret priority_sel.2: bits[32] = priority_sel(a, cases=[case0, case1], default=case_d)
}
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Param("a"),
                        /*cases=*/
                        {m::Param("case0"),
                         m::Concat(m::Literal("bits[2]:0b10"), m::Param("b"))},
                        /*default_value=*/m::Param("case_d")));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializePrioritySelectMultipleBranches) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[3], x: bits[32], y: bits[32], z: bits[32], q: bits[32]) -> bits[32] {
  a_p0: bits[1] = bit_slice(a, start=0, width=1)
  addend0: bits[32] = zero_ext(a_p0, new_bit_count=32)
  a_p1: bits[2] = bit_slice(a, start=0, width=2)
  addend1: bits[32] = zero_ext(a_p1, new_bit_count=32)
  addend2: bits[32] = zero_ext(a, new_bit_count=32)
  case0: bits[32] = add(addend0, x)
  case1: bits[32] = add(addend1, y)
  case2: bits[32] = add(addend2, z)
  case_d: bits[32] = add(addend2, q)
  ret priority_sel.4: bits[32] = priority_sel(a, cases=[case0, case1, case2], default=case_d)
}
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Param("a"),
                                {m::Add(m::Literal(1), m::Param("x")),
                                 m::Add(m::Literal(2), m::Param("y")),
                                 m::Add(m::Literal(4), m::Param("z"))},
                                m::Add(m::Literal(0), m::Param("q"))));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializePrioritySelectSelectorExpression) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], x: bits[1]) -> bits[1] {
  literal.1: bits[32] = literal(value=7)
  ult.2: bits[1] = ult(a, literal.1)
  not.3: bits[1] = not(ult.2)
  selector: bits[2] = concat(not.3, ult.2)
  ret priority_sel.5: bits[1] = priority_sel(selector, cases=[ult.2, x], default=x)
}
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(
                  m::Concat(m::Not(), m::ULt(m::Param("a"), m::Literal(7))),
                  {m::Literal(1), m::Param("x")}, m::Param("x")));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializePrioritySelectSelectorExpressionNegative) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32], x: bits[1]) -> bits[1] {
  literal.1: bits[32] = literal(value=7)
  ult.2: bits[1] = ult(a, literal.1)
  not.3: bits[1] = not(ult.2)
  selector: bits[2] = concat(ult.2, not.3)
  ret priority_sel.5: bits[1] = priority_sel(selector, cases=[ult.2, x], default=x)
}
  )",
                                                       p.get()));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(
                  m::Concat(m::ULt(m::Param("a"), m::Literal(7)), m::Not()),
                  {m::Literal(0), m::Param("x")}, m::Param("x")));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializePrioritySelectWithDuplicateCaseArms) {
  // If an expression is used as more than one arm of the select it should not
  // be transformed because the same expression is used for multiple case
  // values.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[2], y: bits[32]) -> bits[32] {
  zero_ext.1: bits[32] = zero_ext(a, new_bit_count=32)
  add: bits[32] = add(zero_ext.1, y)
  ret sel: bits[32] = priority_sel(a, cases=[add, add], default=add)
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, SpecializeSelectOnArrayUpdate) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32][8], i: bits[16], z: bits[32], q: bits[32]) -> bits[32][8] {
  array_bound: bits[16] = literal(value=8)
  is_in_bounds: bits[1] = ult(i, array_bound)
  update_val: bits[32] = sel(is_in_bounds, cases=[q, z])
  ret new_a: bits[32][8] = array_update(a, update_val, indices=[i])
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("z"), {m::Param("i")}));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializeSelectOnNonPowerOfTwoArrayUpdate) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[32][7], i: bits[16], z: bits[32], q: bits[32]) -> bits[32][7] {
  array_bound: bits[16] = literal(value=7)
  is_in_bounds: bits[1] = ult(i, array_bound)
  update_val: bits[32] = sel(is_in_bounds, cases=[q, z])
  ret new_a: bits[32][7] = array_update(a, update_val, indices=[i])
}
  )",
                                                       p.get()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("z"), {m::Param("i")}));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdate2DExactWidthOuterIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type = p->GetArrayType(2, p->GetArrayType(4, u4));
  BValue a = fb.Param("a", arr_type);
  BValue i = fb.Param("i", p->GetBitsType(1));
  BValue j = fb.Param("j", p->GetBitsType(2));
  BValue val = fb.ZeroExtend(fb.BitSlice(j, /*start=*/1, /*width=*/1), 4);
  fb.ArrayUpdate(a, val, {i, j});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdate2DLiteralOuterIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type = p->GetArrayType(2, p->GetArrayType(4, u4));
  BValue a = fb.Param("a", arr_type);
  BValue i = fb.Literal(UBits(0, 1));
  BValue j = fb.Param("j", p->GetBitsType(2));
  BValue val = fb.ZeroExtend(fb.BitSlice(j, /*start=*/1, /*width=*/1), 4);
  fb.ArrayUpdate(a, val, {i, j});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdate2DNoBddLiteralOuterIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type = p->GetArrayType(1, p->GetArrayType(4, u4));
  BValue a = fb.Param("a", arr_type);
  BValue i = fb.Literal(UBits(0, 1));
  BValue j = fb.Param("j", p->GetBitsType(2));
  BValue val = fb.ZeroExtend(j, 4);
  fb.ArrayUpdate(a, val, {i, j});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest,
       ArrayUpdate2DSpecializeInnerAfterSkippedOuter) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type = p->GetArrayType(4, p->GetArrayType(3, u4));
  BValue a = fb.Param("a", arr_type);
  BValue i = fb.Param("i", p->GetBitsType(2));
  BValue j = fb.Param("j", u4);
  BValue q = fb.Param("q", u4);
  BValue z = fb.Param("z", u4);
  BValue val = fb.Select(fb.ULt(j, fb.Literal(UBits(3, 4))), {q, z});
  fb.ArrayUpdate(a, val, {i, j});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("z"),
                             {m::Param("i"), m::Param("j")}));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdate3DMixedIndices) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type =
      p->GetArrayType(2, p->GetArrayType(8, p->GetArrayType(5, u4)));
  BValue a = fb.Param("a", arr_type);
  BValue i0 = fb.Literal(UBits(0, 1));
  BValue i1 = fb.Param("i1", p->GetBitsType(3));
  BValue i2 = fb.Param("i2", p->GetBitsType(3));
  BValue q = fb.Param("q", u4);
  BValue in_bounds_val =
      fb.ZeroExtend(fb.BitSlice(i2, /*start=*/2, /*width=*/1), 4);
  BValue val =
      fb.Select(fb.ULt(i2, fb.Literal(UBits(5, 3))), {q, in_bounds_val});
  fb.ArrayUpdate(a, val, {i0, i1, i2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"),
                             m::ZeroExt(m::BitSlice(m::Param("i2"), /*start=*/2,
                                                    /*width=*/1)),
                             {m::Literal(0), m::Param("i1"), m::Param("i2")}));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdateZeroBitOuterIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type = p->GetArrayType(1, p->GetArrayType(4, u4));
  BValue a = fb.Param("a", arr_type);
  BValue i = fb.Param("i", p->GetBitsType(0));
  BValue j = fb.Param("j", p->GetBitsType(2));
  BValue val = fb.ZeroExtend(j, 4);
  fb.ArrayUpdate(a, val, {i, j});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::ZeroExt(m::Param("j")),
                             {m::Param("i"), m::Param("j")}));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdateZeroElementArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  BValue a = fb.Param("a", p->GetArrayType(0, u4));
  BValue i = fb.Param("i", p->GetBitsType(2));
  BValue v = fb.Param("v", u4);
  fb.ArrayUpdate(a, v, {i});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Literal(0), {m::Param("i")}));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest,
       ArrayUpdateZeroElementArrayZeroBitIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  BValue a = fb.Param("a", p->GetArrayType(0, u4));
  BValue i = fb.Param("i", p->GetBitsType(0));
  BValue v = fb.Param("v", u4);
  fb.ArrayUpdate(a, v, {i});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Literal(0), {m::Param("i")}));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, ArrayUpdate2DZeroElementInnerArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u4 = p->GetBitsType(4);
  Type* arr_type = p->GetArrayType(2, p->GetArrayType(0, u4));
  BValue a = fb.Param("a", arr_type);
  BValue i = fb.Literal(UBits(0, 1));
  BValue j = fb.Param("j", p->GetBitsType(2));
  BValue v = fb.Param("v", u4);
  fb.ArrayUpdate(a, v, {i, j});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Literal(0),
                             {m::Literal(0), m::Param("j")}));
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, LongSelectChain) {
  // Build a long transformable select chain (first and last select share a
  // selector).
  //
  //  s0 = sel(s[0], cases=[a, b])
  //  s1 = sel(s[1], cases=[x[0], s0)
  //  s2 = sel(s[2], cases=[x[1], s1)
  //  ...
  //  s{n-1} = sel(s[n-1], cases=[x[n], s{n-2}])
  //  s{n} = sel(s[0], cases[x[n+1], s{n-1}])
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  const int64_t kChainSize = 50;
  BValue s = fb.Param("s", p->GetBitsType(kChainSize));
  BValue x = fb.Param("x", p->GetBitsType(kChainSize + 1));
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  std::vector<BValue> selects;
  BValue sel;
  for (int64_t i = 0; i <= kChainSize; ++i) {
    if (i == 0) {
      sel = fb.Select(fb.BitSlice(s, /*start=*/0, /*width=*/1), {a, b});
    } else if (i == kChainSize) {
      sel = fb.Select(fb.BitSlice(s, /*start=*/0, /*width=*/1),
                      {fb.BitSlice(x, /*start=*/i, /*width=*/1), sel});
    } else {
      sel = fb.Select(fb.BitSlice(s, /*start=*/i, /*width=*/1),
                      {fb.BitSlice(x, /*start=*/i, /*width=*/1), sel});
    }
    selects.push_back(sel);
  }

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // The second select should have it's case-1 redirected to "b".
  EXPECT_THAT(selects[1].node(),
              m::Select(m::BitSlice(), {m::BitSlice(), m::Select()}));

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(selects[1].node(),
              m::Select(m::BitSlice(), {m::BitSlice(), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, TooLongSelectChain) {
  // Build an otherwise transformable but too long select chain (first and last
  // select share a selector) but the chain is too long so the condition set
  // size is maxed out and the transformation doesn't occur.
  //
  //  s0 = sel(s[0], cases=[a, b])
  //  s1 = sel(s[1], cases=[x[0], s0)
  //  s2 = sel(s[2], cases=[x[1], s1)
  //  ...
  //  s{n-1} = sel(s[n-1], cases=[x[n], s{n-2}])
  //  s{n} = sel(s[0], cases[x[n+1], s{n-1}])
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  const int64_t kChainSize = 100;
  BValue s = fb.Param("s", p->GetBitsType(kChainSize));
  BValue x = fb.Param("x", p->GetBitsType(kChainSize + 1));
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue sel;
  for (int64_t i = 0; i <= kChainSize; ++i) {
    if (i == 0) {
      sel = fb.Select(fb.BitSlice(s, /*start=*/0, /*width=*/1), {a, b});
    } else if (i == kChainSize) {
      sel = fb.Select(fb.BitSlice(s, /*start=*/0, /*width=*/1),
                      {fb.BitSlice(x, /*start=*/i, /*width=*/1), sel});
    } else {
      sel = fb.Select(fb.BitSlice(s, /*start=*/i, /*width=*/1),
                      {fb.BitSlice(x, /*start=*/i, /*width=*/1), sel});
    }
  }

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedSelectorValueUsingOr) {
  // r implies r|s.
  //
  //    a   b
  //     \ /
  //     sel1 ---- r|s         b
  //      |                    |
  //   c  |              => c  |
  //    \ |                  \ |
  //     sel0 ---- r         sel0 ---- r
  //      |                    |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue r = fb.Param("r", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));

  BValue r_or_s = fb.Or(r, s);
  BValue sel1 = fb.Select(r_or_s, {a, b});
  BValue sel0 = fb.Select(r, {c, sel1});

  // Keep r_or_s alive to the return value to avoid replacing r in the
  // expression with one (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Concat({sel0, r_or_s})));

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::Select(m::Param("r"),
                        /*cases=*/{m::Param("c"), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, NotImpliedSelectorValueUsingAnd) {
  // No transformation because r does not imply r&s&t is true or false.
  //
  //    a   b
  //     \ /
  //     sel1 ---- r&s&t
  //      |
  //   c  |
  //    \ |
  //     sel0 ---- r
  //      |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue r = fb.Param("r", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue t = fb.Param("t", p->GetBitsType(1));

  BValue r_and_s_and_t = fb.And({r, s, t});
  BValue sel1 = fb.Select(r_and_s_and_t, {a, b});
  BValue sel0 = fb.Select(r, {c, sel1});

  // Keep r_and_s alive to the return value to avoid replacing r in the
  // expression with one (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, r_and_s_and_t})));

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, NotImpliedSelectorValueUsingOr) {
  // No transformation because !r does not imply r|s|t is true or false.
  //
  //    a   b
  //     \ /
  //     sel1 ---- r|s|t
  //      |
  //      |   c
  //      |  /
  //     sel0 ---- r
  //      |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue r = fb.Param("r", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue t = fb.Param("t", p->GetBitsType(1));

  BValue r_or_s_or_t = fb.Or({r, s, t});
  BValue sel1 = fb.Select(r_or_s_or_t, {a, b});
  BValue sel0 = fb.Select(r, {sel1, c});

  // Keep r_or_s_or_t alive to the return value to avoid replacing r in the
  // expression with zero (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, r_or_s_or_t})));

  EXPECT_THAT(Run(f), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedSelectorValueUsingAnd) {
  // !r implies !(r&s).
  //
  //    a   b
  //     \ /
  //     sel1 ---- r&s         a
  //      |                    |
  //      |  c           =>    |  c
  //      | /                  | /
  //     sel0 ---- r          sel0 ---- r
  //      |                    |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue r = fb.Param("r", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));

  BValue r_and_s = fb.And(r, s);
  BValue sel1 = fb.Select(r_and_s, {a, b});
  BValue sel0 = fb.Select(r, {sel1, c});

  // Keep r_and_s alive to the return value to avoid replacing r in the
  // expression with zero (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Concat({sel0, r_and_s})));

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::Select(m::Param("r"),
                        /*cases=*/{m::Param("a"), m::Param("c")}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedSelectorValueWithOtherUses) {
  // r implies r|s.
  //
  //    a   b                a   b ------------
  //     \ /                  \ /              \
  //     sel1 ---- r|s        sel1 ---- r|s     \
  //      | \                  |                |
  //   c  |  ...         =>   ...            c  |
  //    \ |                                   \ |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);
  BValue c = fb.Param("c", u32);
  BValue r = fb.Param("r", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));

  BValue r_or_s = fb.Or(r, s);
  BValue sel1 = fb.Select(r_or_s, {a, b});
  BValue sel0 = fb.Select(r, {c, sel1});

  // Keep r_or_s alive to the return value to avoid replacing r in the
  // expression with one (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, sel1, r_or_s})));

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::Select(m::Param("r"),
                        /*cases=*/{m::Param("c"), m::Param("b")}));
  EXPECT_THAT(f->return_value()->operand(1),
              m::Select(m::Or(m::Param("r"), m::Param("s")),
                        /*cases=*/{m::Param("a"), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest,
       ImpliedPrioritySelectorValueWithOtherUses) {
  // r implies r|s.
  //
  //        a                    a ------------
  //       /                    /              \
  //     sel1 ---- r|s        sel1 ---- r|s     \
  //      | \                  |                |
  //      |  ...         =>   ...               |
  //      |                                     |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue r = fb.Param("r", p->GetBitsType(2));
  BValue s = fb.Param("s", p->GetBitsType(2));

  BValue r_or_s = fb.Or(r, s);
  BValue other_value = fb.Literal(UBits(42, 32));
  BValue sel1 =
      fb.PrioritySelect(r_or_s, {a, other_value}, fb.Literal(UBits(0, 32)));
  BValue sel0 =
      fb.PrioritySelect(r, {sel1, other_value}, fb.Literal(UBits(0, 32)));

  // Keep r_or_s alive to the return value to avoid replacing r in the
  // expression with one (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, sel1, r_or_s})));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::PrioritySelect(m::Param("r"),
                                /*cases=*/{m::Param("a"), m::Literal(42)},
                                /*default_value=*/m::Literal(0)));
  EXPECT_THAT(f->return_value()->operand(1),
              m::PrioritySelect(m::Or(m::Param("r"), m::Param("s")),
                                /*cases=*/{m::Param("a"), m::Literal(42)},
                                /*default_value=*/m::Literal(0)));
}

TEST_F(ConditionalSpecializationPassTest,
       ImpliedPrioritySelectorDefaultValueWithOtherUses) {
  // r implies r|s.
  //
  //        d                    d ------------
  //       /                    /              \
  //     sel1 ---- r&s        sel1 ---- r&s     \
  //      | \                  |                |
  //      |  ...         =>   ...               |
  //      |                                     |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue r = fb.Param("r", p->GetBitsType(2));
  BValue s = fb.Param("s", p->GetBitsType(2));

  BValue r_and_s = fb.And(r, s);
  BValue other_value = fb.Literal(UBits(42, 32));
  BValue sel1 = fb.PrioritySelect(r_and_s, {a, other_value},
                                  /*default_value=*/fb.Literal(UBits(85, 32)));
  BValue sel0 = fb.PrioritySelect(r, {a, other_value},
                                  /*default_value=*/sel1);

  // Keep r_and_s alive to the return value to avoid replacing r in the
  // expression (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, sel1, r_and_s})));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::PrioritySelect(m::Param("r"),
                                /*cases=*/{m::Param("a"), m::Literal(42)},
                                /*default_value=*/m::Literal(85)));
  EXPECT_THAT(f->return_value()->operand(1),
              m::PrioritySelect(m::And(m::Param("r"), m::Param("s")),
                                /*cases=*/{m::Param("a"), m::Literal(42)},
                                /*default_value=*/m::Literal(85)));
}

TEST_F(ConditionalSpecializationPassTest,
       ImpliedOneHotSelectorValueWithOtherUses) {
  // r implies r|s.
  //
  //        a                    a ------------
  //       /                    /              \
  //     sel1 ---- r|s        sel1 ---- r|s     \
  //      | \                  |                |
  //      |  ...         =>   ...               |
  //      |                                     |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue r = fb.Param("r", p->GetBitsType(2));
  BValue s = fb.Param("s", p->GetBitsType(2));

  BValue r_or_s = fb.Or(r, s);
  BValue other_value = fb.Literal(UBits(42, 32));
  BValue sel1 = fb.OneHotSelect(fb.BitSlice(r, /*start=*/0, /*width=*/1), {a});
  BValue sel0 =
      fb.PrioritySelect(r, {sel1, other_value}, fb.Literal(UBits(0, 32)));

  // Keep r_or_s alive to the return value to avoid replacing r in the
  // expression with one (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, sel1, r_or_s})));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::PrioritySelect(m::Param("r"),
                                /*cases=*/{m::Param("a"), m::Literal(42)},
                                /*default_value=*/m::Literal(0)));
  EXPECT_THAT(
      f->return_value()->operand(1),
      m::OneHotSelect(m::BitSlice(m::Param("r"), /*start=*/0, /*width=*/1),
                      /*cases=*/{m::Param("a")}));
}

TEST_F(ConditionalSpecializationPassTest,
       ImpliedOneHotSelectorDefaultValueWithOtherUses) {
  // !r implies !(r&s).
  //
  //        d                    d ------------
  //       /                    /              \
  //     sel1 ---- r&s        sel1 ---- r&s     \
  //      | \                  |                |
  //      |  ...         =>   ...               |
  //      |                                     |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue a = fb.Param("a", u32);
  BValue r = fb.Param("r", p->GetBitsType(2));
  BValue s = fb.Param("s", p->GetBitsType(2));

  BValue r_and_s = fb.And(r, s);
  BValue other_value = fb.Literal(UBits(42, 32));
  BValue sel1 = fb.OneHotSelect(r_and_s, {a, other_value});
  BValue sel0 = fb.PrioritySelect(r, {a, other_value},
                                  /*default_value=*/sel1);

  // Keep r_and_s alive to the return value to avoid replacing r in the
  // expression (this is not what we're testing).
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Concat({sel0, sel1, r_and_s})));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::PrioritySelect(m::Param("r"),
                                /*cases=*/{m::Param("a"), m::Literal(42)},
                                /*default_value=*/m::Literal(0)));
  EXPECT_THAT(f->return_value()->operand(1),
              m::OneHotSelect(m::And(m::Param("r"), m::Param("s")),
                              /*cases=*/{m::Param("a"), m::Literal(42)}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedValueThroughAnd) {
  // r implies r|s.
  //
  //    r   a                r   a ------------
  //     \ /                  \ /              \
  //     and                  and               \
  //      | \                  |                |
  //      |  ...         =>   ...               |
  //      |                                     |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue r = fb.Param("r", u1);

  BValue r_and_a = fb.And(r, a);
  BValue sel0 = fb.PrioritySelect(r, {r_and_a}, fb.Literal(UBits(0, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Concat({sel0, r_and_a})));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::PrioritySelect(m::Param("r"),
                                /*cases=*/{m::Param("a")},
                                /*default_value=*/m::Literal(0)));
  EXPECT_THAT(f->return_value()->operand(1),
              m::And(m::Param("r"), m::Param("a")));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedValueThroughOr) {
  //
  //    r    a               r    a -----------
  //     \  /                 \  /             \
  //      or                   or               \
  //      | \                  |                |
  //      |  ...         =>   ...               |
  //      |                                     |
  //     sel0 ---- r                          sel0 ---- r
  //      |                                     |
  //
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue r = fb.Param("r", u1);

  BValue r_or_a = fb.Or(r, a);
  BValue sel0 = fb.PrioritySelect(r, {fb.Literal(UBits(0, 1))}, r_or_a);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Concat({sel0, r_or_a})));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value()->operand(0),
              m::PrioritySelect(m::Param("r"),
                                /*cases=*/{m::Literal(0)},
                                /*default_value=*/m::Param("a")));
  EXPECT_THAT(f->return_value()->operand(1),
              m::Or(m::Param("r"), m::Param("a")));
}

TEST_F(ConditionalSpecializationPassTest, SendNoChangeLiteralPred) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package
      chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

      top proc Delay_proc(value1: bits[32], value2: bits[32], init={1, 2}) {
        tkn: token = literal(value=token, id=1000)
        literal.2: bits[1] = literal(value=1, id=2)
        literal.5: bits[32] = literal(value=400, id=5)
        eq.3: bits[1] = eq(value1, literal.5, id=3)
        sel.4: bits[32] = sel(eq.3, cases=[literal.5, value2], id=4)
        send.1: token = send(tkn, sel.4, predicate=literal.2, channel=out, id=1)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, SendNoChangeUnprovable) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package
      chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

      top proc Delay_proc(value1: bits[32], value2: bits[32], init={1, 2}) {
        tkn: token = literal(value=token, id=1000)
        literal.2: bits[1] = literal(value=1, id=2)
        literal.5: bits[32] = literal(value=400, id=5)
        literal.6: bits[32] = literal(value=55, id=6)
        eq.3: bits[1] = eq(value1, literal.5, id=3)
        ugt.4: bits[1] = ugt(value1, literal.6, id=4)
        sel.4: bits[32] = sel(eq.3, cases=[literal.5, value2], id=4)
        send.1: token = send(tkn, sel.4, predicate=ugt.4, channel=out, id=1)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, SendChange) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package
      chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

      top proc Delay_proc(value1: bits[32], value2: bits[32], init={1, 2}) {
        tkn: token = literal(value=token, id=1000)
        literal.2: bits[1] = literal(value=1, id=2)
        literal.5: bits[32] = literal(value=400, id=5)
        eq.3: bits[1] = eq(value1, literal.5, id=3)
        sel.4: bits[32] = sel(eq.3, cases=[literal.5, value2], id=4)
        send.1: token = send(tkn, sel.4, predicate=eq.3, channel=out, id=1)
        next (value1, value2)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * f, p->GetProc("Delay_proc"));
  EXPECT_THAT(f->GetNode("send.1"),
              IsOkAndHolds(m::Send(
                  /*token=*/A<const Node*>(), /*data=*/m::StateRead("value2"),
                  /*predicate=*/A<const Node*>())));
}

TEST_F(ConditionalSpecializationPassTest, DoesNotSpecializeSendPredicate) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package
      chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

      top proc Delay_proc(value1: bits[32], value2: bits[32], tkn: token, init={1, 2, token}) {
        literal.2: bits[1] = literal(value=1, id=2)
        literal.5: bits[32] = literal(value=400, id=5)
        eq.3: bits[1] = eq(value1, literal.5, id=3)
        sel.4: bits[32] = sel(eq.3, cases=[literal.5, value2], id=4)
        send.1: token = send(tkn, sel.4, predicate=eq.3, channel=out, id=1)
        next_value.6: () = next_value(state_element=value1, value=value1, id=6)
        next_value.7: () = next_value(state_element=value2, value=value2, id=7)
        next_value.8: () = next_value(state_element=tkn, value=send.1, predicate=eq.3, id=8)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * f, p->GetProc("Delay_proc"));
  EXPECT_THAT(f->GetNode("send.1"), IsOkAndHolds(m::Send(
                                        /*token=*/m::StateRead("tkn"),
                                        /*data=*/m::StateRead("value2"),
                                        /*predicate=*/m::Eq())));
}

TEST_F(ConditionalSpecializationPassTest, NextValueNoChangeLiteralPred) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package

      top proc Delay_proc(value1: bits[32], value2: bits[32], init={1, 2}) {
        tkn: token = literal(value=token, id=1000)
        literal.1: bits[1] = literal(value=1, id=1)
        literal.2: bits[32] = literal(value=400, id=2)
        eq.3: bits[1] = eq(value1, literal.2, id=3)
        sel.4: bits[32] = sel(eq.3, cases=[literal.2, value2], id=4)
        next_value.5: () = next_value(state_element=value1, value=sel.4, predicate=literal.1, id=5)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, NextValueNoChangeUnprovable) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package

      top proc Delay_proc(value1: bits[32], value2: bits[32], init={1, 2}) {
        tkn: token = literal(value=token, id=1000)
        literal.1: bits[32] = literal(value=400, id=1)
        literal.2: bits[32] = literal(value=55, id=2)
        eq.3: bits[1] = eq(value1, literal.1, id=3)
        ugt.4: bits[1] = ugt(value1, literal.2, id=4)
        sel.5: bits[32] = sel(eq.3, cases=[literal.1, value2], id=5)
        next_value.6: () = next_value(state_element=value1, value=sel.5, predicate=ugt.4, id=6)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest, NextValueChange) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xls::Package> p,
                           ParsePackageNoVerify(R"(
      package my_package

      top proc Delay_proc(value1: bits[32], value2: bits[32], init={1, 2}) {
        tkn: token = literal(value=token, id=1000)
        literal.1: bits[32] = literal(value=400, id=1)
        eq.2: bits[1] = eq(value1, literal.1, id=2)
        sel.3: bits[32] = sel(eq.2, cases=[literal.1, value2], id=3)
        next_value.4: () = next_value(state_element=value1, value=sel.3, predicate=eq.2, id=4)
      }
    )"));
  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * f, p->GetProc("Delay_proc"));
  EXPECT_THAT(f->next_values(f->GetStateElement(0)),
              ElementsAre(m::Next(m::StateElement("value1"),
                                  m::StateRead("value2"), m::Eq())));
}

TEST_F(ConditionalSpecializationPassTest, NextValueChangeDecoupled) {
  auto p = CreatePackage();
  ProcBuilder pb("my_proc", p.get());

  BStateElement state_element_1 = pb.StateElement("value1", Value(UBits(1, 32)),
                                                  /*non_synthesizable=*/false);
  BStateElement state_element_2 = pb.StateElement("value2", Value(UBits(2, 32)),
                                                  /*non_synthesizable=*/false);

  BValue read_value1 = pb.StateRead(state_element_1);
  BValue read_value2 = pb.StateRead(state_element_2);

  BValue literal_400 = pb.Literal(UBits(400, 32));
  BValue eq_cond = pb.Eq(read_value1, literal_400);
  BValue sel_val = pb.Select(eq_cond, {literal_400, read_value2});

  pb.Next(state_element_1, sel_val, eq_cond);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  EXPECT_THAT(Run(proc), IsOkAndHolds(true));
  // The next state_element should be optimized to simply be value_2 in the case
  // the predicate is true.
  EXPECT_THAT(proc->next_values(state_element_1.state_element()),
              ElementsAre(m::Next(state_element_1.state_element(),
                                  m::StateRead("value2"), m::Eq())));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughNot) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Not(a);
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Not(m::Param("a")), {m::Literal(1), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughEq) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Eq(b, fb.Literal(UBits(1, 1)));
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::Eq(m::Param("b"), m::Literal(1)),
                                           {m::Param("a"), m::Literal(1)}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughNe) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Ne(a, fb.Literal(UBits(1, 1)));
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::Ne(m::Param("a"), m::Literal(1)),
                                           {m::Literal(1), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughOr) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Or(a, b);
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::Or(m::Param("a"), m::Param("b")),
                                           {m::Literal(0), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughAnd) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.And(a, b);
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::And(m::Param("a"), m::Param("b")),
                                           {m::Param("a"), m::Literal(1)}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughNor) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Nor(a, b);
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::Nor(m::Param("a"), m::Param("b")),
                                           {m::Param("a"), m::Literal(0)}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughNand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Nand(a, b);
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::Select(m::Nand(m::Param("a"), m::Param("b")),
                        {m::Literal(1), m::Param("b")}));
}

TEST_F(ConditionalSpecializationPassTest, ImpliedConditionThroughIteratedNot) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue s = fb.Not(fb.Not(b));
  BValue result = fb.Select(s, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f, /*use_bdd=*/false), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Select(m::Not(m::Not(m::Param("b"))),
                                           {m::Param("a"), m::Literal(1)}));
}

TEST_F(ConditionalSpecializationPassTest, StateReadSpecialization) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 1));
  BValue index_is_0 = pb.Not(index);
  BValue index_is_1 = index;
  BValue counter0 = pb.ReadStateElement("counter0", UBits(0, 32));
  BValue counter1 = pb.ReadStateElement("counter1", UBits(5, 32));
  BValue selected_counter =
      pb.Select(index_is_1, {counter1}, /*on_false=*/counter0);
  BValue incremented_counter =
      pb.Add(selected_counter, pb.Literal(UBits(1, 32)));
  pb.Next(index, index_is_0);
  // counter0 has an explicit increment, and an implicit unchanged state.
  pb.Next(counter0, incremented_counter, /*pred=*/index_is_0);
  // counter1 has an explicit unchanged state and an explicit increment.
  pb.Next(counter1, counter1, /*pred=*/index_is_0);
  pb.Next(counter1, incremented_counter, /*pred=*/index_is_1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ScopedRecordIr sri(p.get());
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/true),
      IsOkAndHolds(true));

  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("counter0"))
          ->predicate(),
      Optional(m::Not(m::StateRead("index"))));
  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("counter1"))
          ->predicate(),
      Optional(m::StateRead("index")));
}

TEST_F(ConditionalSpecializationPassTest, EliminateDecoupledNoopNext) {
  auto p = CreatePackage();
  ProcBuilder pb("my_proc", p.get());

  BStateElement state_element_0 = pb.StateElement("state0", Value(UBits(0, 32)),
                                                  /*non_synthesizable=*/false);
  BStateElement state_element_1 = pb.StateElement("state1", Value(UBits(0, 32)),
                                                  /*non_synthesizable=*/false);

  BValue read_0 = pb.StateRead(state_element_0);

  pb.Next(state_element_0, read_0);
  pb.Next(state_element_1, pb.Literal(UBits(42, 32)));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  EXPECT_THAT(proc->next_values(), testing::SizeIs(2));

  EXPECT_THAT(Run(proc), IsOkAndHolds(true));

  EXPECT_THAT(proc->next_values(), testing::SizeIs(1));
  EXPECT_THAT(proc->next_values(),
              testing::Contains(
                  m::Next(state_element_1.state_element(), m::Literal(42))));
}

TEST_F(ConditionalSpecializationPassTest, HarderStateReadSpecialization) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 2));
  BValue counter0 = pb.ReadStateElement("counter0", UBits(0, 32));
  BValue counter1 = pb.ReadStateElement("counter1", UBits(5, 32));
  BValue counter2 = pb.ReadStateElement("counter2", UBits(10, 32));
  BValue index_not_0 = pb.Ne(index, pb.Literal(UBits(0, 2)));
  BValue index_not_1 = pb.Ne(index, pb.Literal(UBits(1, 2)));
  BValue selected_counter = pb.Select(
      index_not_0, {counter0, pb.Select(index_not_1, {counter1, counter2})});
  BValue incremented_counter =
      pb.Add(selected_counter, pb.Literal(UBits(1, 32)));
  BValue index_is_0 = pb.Eq(index, pb.Literal(UBits(0, 2)));
  BValue index_is_1 = pb.Eq(index, pb.Literal(UBits(1, 2)));
  pb.Next(index, pb.Add(index, pb.Literal(UBits(1, 2))));
  pb.Next(counter0, incremented_counter, /*pred=*/index_is_0);
  pb.Next(counter1, incremented_counter, /*pred=*/index_is_1);
  pb.Next(counter2, incremented_counter,
          /*pred=*/pb.And(index_not_0, index_not_1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyProcEquivalence sve(proc, /*activation_count=*/5,
                                           /*include_state=*/true);
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/true),
      IsOkAndHolds(true));

  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("counter0"))
          ->predicate(),
      Optional(m::Eq(m::StateRead("index"), m::Literal(0))));
  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("counter1"))
          ->predicate(),
      Optional(m::Eq(m::StateRead("index"), m::Literal(1))));
  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("counter2"))
          ->predicate(),
      Optional(m::And(
          // High bit of index is set
          m::Eq(m::BitSlice(m::StateRead("index"), 1, 1), m::Literal(1)),
          // index is not 0 or 1; this is redundant with the high-bit check, but
          // can be simplified away by other passes.
          m::Ne(m::StateRead("index"), m::Literal(1)),
          m::Ne(m::StateRead("index"), m::Literal(0)))));
}

TEST_F(ConditionalSpecializationPassTest,
       StateReadSpecializationMultipleNexts) {
  auto p = CreatePackage();

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                               p->GetBitsType(32)));
  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 3));
  BValue accum = pb.ReadStateElement("accum", UBits(0, 32));
  BValue index_is_0 = pb.Eq(index, pb.Literal(UBits(0, 3)));
  BValue index_is_1 = pb.Eq(index, pb.Literal(UBits(1, 3)));
  BValue index_is_2 = pb.Eq(index, pb.Literal(UBits(2, 3)));
  pb.SendIf(out, /*pred=*/index_is_2, /*data=*/accum);
  pb.Next(index, pb.Add(index, pb.Literal(UBits(1, 3))));
  // `accum` is written (with non-noop values) when `index` is 0 or 1, and read
  // when `index` is 2. Its state read must remain enabled whenever it is read
  // OR written (i.e., `index <= 2`), not just when read (`index == 2`).
  pb.Next(accum, pb.Literal(UBits(10, 32)), /*pred=*/index_is_0);
  pb.Next(accum, pb.Literal(UBits(20, 32)), /*pred=*/index_is_1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyProcEquivalence sve(proc, /*activation_count=*/5);
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/true),
      IsOkAndHolds(true));

  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("accum"))
          ->predicate(),
      Optional(m::ULe(m::StateRead("index"), m::Literal(2))));
}

TEST_F(ConditionalSpecializationPassTest,
       StateReadSpecializationExhaustiveNexts) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 1));
  BValue index_is_0 = pb.Not(index);
  BValue index_is_1 = index;
  BValue accum = pb.ReadStateElement("accum", UBits(0, 32));
  pb.Next(index, index_is_0);
  // `accum` is only read when `index == 1`, but has non-noop writes across all
  // possible values of `index`, so its state read cannot be specialized in
  // coupled mode.
  pb.Next(accum, pb.Literal(UBits(0, 32)), /*pred=*/index_is_0);
  pb.Next(accum, pb.Add(accum, pb.Literal(UBits(1, 32))), /*pred=*/index_is_1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ScopedRecordIr sri(p.get());
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/true),
      IsOkAndHolds(false));

  EXPECT_EQ(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("accum"))
          ->predicate(),
      std::nullopt);
}

TEST_F(ConditionalSpecializationPassTest,
       StateReadSpecializationDecoupledBlindWrite) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 1));
  BValue index_is_0 = pb.Not(index);
  BValue index_is_1 = index;
  BValue accum = pb.ReadStateElement("accum", UBits(0, 32));
  pb.Next(index, index_is_0);
  // `accum` is only read when `index == 1`, and blindly overwritten with 0 when
  // `index == 0`; decoupled state access specializes its state read to
  // `index == 1`.
  pb.Next(accum, pb.Literal(UBits(0, 32)), /*pred=*/index_is_0);
  pb.Next(accum, pb.Add(accum, pb.Literal(UBits(1, 32))), /*pred=*/index_is_1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyProcEquivalence sve(proc, /*activation_count=*/5,
                                           /*include_state=*/true);
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/true,
          /*eliminate_noop_next=*/true, /*decouple_state_access=*/true),
      IsOkAndHolds(true));

  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("accum"))
          ->predicate(),
      Optional(m::StateRead("index")));
}

TEST_F(ConditionalSpecializationPassTest,
       StateReadSpecializationWriteOnlyMarksReadInactive) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue accum = pb.ReadStateElement("accum", UBits(0, 32));
  pb.Next(accum, pb.Literal(UBits(42, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  solvers::ScopedVerifyProcEquivalence sve(proc, /*activation_count=*/2,
                                           /*include_state=*/true);
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/false, /*optimize_for_best_case_throughput=*/false,
          /*eliminate_noop_next=*/true, /*decouple_state_access=*/true),
      IsOkAndHolds(true));
  EXPECT_THAT(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("accum"))
          ->predicate(),
      Optional(m::Literal(0)));
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/false, /*optimize_for_best_case_throughput=*/false,
          /*eliminate_noop_next=*/true, /*decouple_state_access=*/true),
      IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest,
       StateReadSpecializationPredicatedUnusedReadMarksReadInactive) {
  auto p = CreatePackage();

  ProcBuilder pb(TestName(), p.get());
  BStateElement cond_elem =
      pb.StateElement("cond", Value(UBits(1, 1)), /*non_synthesizable=*/false);
  BStateElement accum_elem = pb.StateElement("accum", Value(UBits(0, 32)),
                                             /*non_synthesizable=*/false);
  BValue cond = pb.StateRead(cond_elem);
  pb.StateRead(accum_elem, /*predicate=*/cond);
  pb.Next(cond_elem, pb.Not(cond));
  pb.Next(accum_elem, pb.Literal(UBits(42, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  solvers::ScopedVerifyProcEquivalence sve(proc, /*activation_count=*/3,
                                           /*include_state=*/true);
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/false, /*optimize_for_best_case_throughput=*/false,
          /*eliminate_noop_next=*/true, /*decouple_state_access=*/true),
      IsOkAndHolds(true));
  EXPECT_THAT(
      proc->GetStateReadByStateElement(accum_elem.state_element())->predicate(),
      Optional(m::Literal(0)));
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/false, /*optimize_for_best_case_throughput=*/false,
          /*eliminate_noop_next=*/true, /*decouple_state_access=*/true),
      IsOkAndHolds(false));
}

TEST_F(ConditionalSpecializationPassTest,
       StateReadSpecializationLegacyModePreservesReadOnBlindWrite) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 1));
  BValue index_is_0 = pb.Not(index);
  BValue index_is_1 = index;
  BValue accum = pb.ReadStateElement("accum", UBits(0, 32));
  BValue write_only = pb.ReadStateElement("write_only", UBits(0, 32));
  BValue noop = pb.ReadStateElement("noop", UBits(0, 8));
  pb.Next(index, index_is_0);
  pb.Next(accum, pb.Literal(UBits(0, 32)), /*pred=*/index_is_0);
  pb.Next(accum, pb.Add(accum, pb.Literal(UBits(1, 32))), /*pred=*/index_is_1);
  pb.Next(write_only, pb.Literal(UBits(42, 32)));
  pb.Next(noop, noop, /*pred=*/index_is_0);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  solvers::ScopedVerifyProcEquivalence sve(proc, /*activation_count=*/5,
                                           /*include_state=*/true);
  // Pre-legalization coupled mode (`eliminate_noop_next=true`,
  // `decouple_state_access=false`) still eliminates no-op `Next`s while keeping
  // `StateRead`s unpredicated whenever `Next` writes can fire.
  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/true,
          /*eliminate_noop_next=*/true, /*decouple_state_access=*/false),
      IsOkAndHolds(true));
  EXPECT_TRUE(proc->next_values(*proc->GetStateElementByName("noop")).empty());
  EXPECT_EQ(
      proc->GetStateReadByStateElement(*proc->GetStateElementByName("accum"))
          ->predicate(),
      std::nullopt);
  EXPECT_EQ(proc->GetStateReadByStateElement(
                    *proc->GetStateElementByName("write_only"))
                ->predicate(),
            std::nullopt);
}

TEST_F(ConditionalSpecializationPassTest, StateReadSpecializationDisabled) {
  auto p = CreatePackage();

  TokenlessProcBuilder pb(TestName(), "tkn", p.get());
  BValue index = pb.ReadStateElement("index", UBits(0, 1));
  BValue index_is_0 = pb.Not(index);
  BValue index_is_1 = index;
  BValue counter0 = pb.ReadStateElement("counter0", UBits(0, 32));
  BValue counter1 = pb.ReadStateElement("counter1", UBits(5, 32));
  BValue selected_counter =
      pb.Select(index_is_1, {counter1}, /*on_false=*/counter0);
  BValue incremented_counter =
      pb.Add(selected_counter, pb.Literal(UBits(1, 32)));
  pb.Next(index, index_is_0);
  pb.Next(counter0, incremented_counter, /*pred=*/index_is_0);
  pb.Next(counter1, incremented_counter, /*pred=*/index_is_1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  EXPECT_THAT(
      Run(proc, /*use_bdd=*/true, /*optimize_for_best_case_throughput=*/false),
      IsOkAndHolds(false));
}

void IrFuzzConditionalSpecialization(
    FuzzPackageWithArgs fuzz_package_with_args) {
  ConditionalSpecializationPass pass(/*use_bdd=*/false);
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzConditionalSpecialization)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

void IrFuzzConditionalSpecializationWithBdd(
    FuzzPackageWithArgs fuzz_package_with_args) {
  ConditionalSpecializationPass pass(/*use_bdd=*/true);
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzConditionalSpecializationWithBdd)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

TEST_F(ConditionalSpecializationPassTest, SimplifySiblingAndOperand) {
  auto p = CreatePackage();
  // Verify that we can use conditions implied by one operand of an AND to
  // simplify another operand.
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(state: bits[4], r0: bits[1], something_else: bits[1]) -> bits[1] {
  literal.1: bits[4] = literal(value=3)
  state_le_3: bits[1] = ule(state, literal.1)
  r0_sel: bits[1] = and(state_le_3, r0)
  literal.4: bits[4] = literal(value=4)
  state_gt_4: bits[1] = ugt(state, literal.4)
  literal.5: bits[4] = literal(value=5)
  state_le_5: bits[1] = ule(state, literal.5)
  range_check: bits[1] = and(state_le_5, state_gt_4)
  term2: bits[1] = or(r0_sel, something_else)
  ret result: bits[1] = and(range_check, term2)
}
  )",
                                                       p.get()));
  // When assessing `term2 = r0_sel || something_else` in the context of
  // `range_check && term2`, we can assume 'range_check' to be true (since
  // `term2`'s value wouldn't matter otherwise), so we know:
  //   `state <= 5 && state > 4`.
  // (In other words, `state == 5`.)
  //
  // `r0_sel` is `(state <= 3) && r0`. Since 'state' is 5, `state <= 3` is
  // false, so `r0_sel` is 0.
  //
  // Since 0 is the identity element for OR, `term2 = r0_sel || something_else`
  // simplifies to `something_else` in this context.

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(),
              m::And(m::Name("range_check"), m::Param("something_else")));
}

TEST_F(ConditionalSpecializationPassTest, SimplifySymmetricBooleanOps) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
fn f(a: bits[1], b: bits[1]) -> bits[1] {
  term1: bits[1] = or(a, b)
  term2: bits[1] = or(b, a)
  ret result: bits[1] = and(term1, term2)
}
  )",
                                                       p.get()));
  // One term should be replaced with a literal 1, because (A || B) implies
  // (B || A) and vice-versa. However, it should only simplify one term, as we'd
  // otherwise end up changing the meaning by accidentally removing all of the
  // inputs; e.g., `and(term1, term2)` would become `and(1, 1)`.

  solvers::ScopedVerifyEquivalence sve{f};
  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(f));
  EXPECT_TRUE(changed);
  EXPECT_THAT(f->return_value(),
              m::And(m::Literal(1), m::Or(m::Param("b"), m::Param("a"))));
}

TEST_F(ConditionalSpecializationPassTest,
       SpecializesWithSubsetWhenFullPredicateExceedsBddComplexityLimit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  constexpr int64_t kWidth = 11;
  BValue a = fb.Param("a", p->GetBitsType(kWidth));
  BValue b = fb.Param("b", p->GetBitsType(kWidth));
  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue fallback = fb.Param("fallback", p->GetBitsType(8));

  // Under XLS BDD variable ordering (`a` bits precede `b` bits), conjoining all
  // 11 bit constraints `a[i] ^ b[i] == 0` exceeds
  // `BddQueryEngine::kDefaultComplexityLimit` (1024). `SpecializeGiven` keeps a
  // valid prefix along with `cond == 1`, whereas redundantly passing all
  // predicates to `ImpliedNodeValue` previously exceeded the complexity limit
  // and discarded the `cond == 1` implication on `not_cond`.
  BValue diff = fb.Xor(a, b);
  BValue not_cond = fb.Not(cond);
  BValue inner = fb.Select(not_cond, {x, y});
  BValue guarded_by_cond = fb.Select(cond, {fallback, inner});
  std::vector<BValue> psel_cases(kWidth, fallback);
  fb.PrioritySelect(diff, psel_cases, guarded_by_cond);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  solvers::ScopedVerifyEquivalence sve{f};
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  // The `inner` arm must be bypassed directly to `x` inside `guarded_by_cond`.
  std::vector<::testing::Matcher<const Node*>> case_matchers(
      kWidth, m::Param("fallback"));
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(
          m::Xor(), /*cases=*/case_matchers,
          m::Select(m::Param("cond"), {m::Param("fallback"), m::Param("x")})));
}

}  // namespace
}  // namespace xls
