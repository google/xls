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

#include "xls/passes/optimization_pass_pipeline.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/examples/sample_packages.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/verifier_checker.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

constexpr absl::Duration kProverTimeout = absl::Seconds(10);

using ::absl_testing::IsOkAndHolds;
using ::testing::Contains;
using ::testing::Not;
using ::testing::NotNull;
using ::testing::UnorderedElementsAre;
using ::xls::solvers::ScopedVerifyEquivalence;
using ::xls::solvers::ScopedVerifyProcEquivalence;

class OptimizationPipelineTest : public IrTestBase {
 protected:
  OptimizationPipelineTest() = default;

  absl::StatusOr<bool> Run(Package* p, int64_t opt_level = kMaxOptLevel) {
    return RunOptimizationPassPipeline(p, opt_level);
  }

  absl::StatusOr<bool> RunPipeline(std::string_view pipeline_spec, Package* p,
                                   int64_t opt_level = kMaxOptLevel) {
    XLS_ASSIGN_OR_RETURN(
        std::unique_ptr<OptimizationCompoundPass> pipeline,
        GetOptimizationPipelineGenerator().GeneratePipeline(pipeline_spec));
    OptimizationPassOptions options;
    options.opt_level = opt_level;
    PassResults results;
    OptimizationContext ctx;
    return pipeline->Run(p, options, &results, ctx);
  }

  void TestAssociativeWithConstants(std::string_view xls_op, Op op,
                                    int64_t value,
                                    int64_t opt_level = kMaxOptLevel) {
    auto p = CreatePackage();
    std::string xls_func = absl::StrFormat(R"(
     fn simple_assoc(x:bits[8]) -> bits[8] {
        lit1: bits[8] = literal(value=7)
        lit2: bits[8] = literal(value=12)
        %s1: bits[8] = %s(lit1, x)
        ret res: bits[8] = %s(%s1, lit2)
     }
  )",
                                           xls_op, xls_op, xls_op, xls_op);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(xls_func, p.get()));
    ASSERT_THAT(Run(p.get(), opt_level), IsOkAndHolds(true));
    EXPECT_EQ(f->return_value()->op(), op);
    EXPECT_EQ(f->return_value()->operand(1)->op(), Op::kLiteral);
    EXPECT_EQ(f->return_value()->operand(1)->As<Literal>()->value().bits(),
              UBits(value, 8));
  }

  void TestAddSubWithConstants(std::string_view xls_op1, Op op1,
                               std::string_view xls_op2, int8_t value) {
    auto p = CreatePackage();
    std::string xls_func = absl::StrFormat(R"(
     fn addsub(x:bits[8]) -> bits[8] {
        lit1: bits[8] = literal(value=7)
        lit2: bits[8] = literal(value=12)
        %s1: bits[8] = %s(x, lit1)
        ret res: bits[8] = %s(%s1, lit2)
     }
  )",
                                           xls_op1, xls_op1, xls_op2, xls_op1);
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(xls_func, p.get()));
    ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
    EXPECT_EQ(f->return_value()->op(), op1);
    EXPECT_EQ(f->return_value()->operand(1)->op(), Op::kLiteral);
    EXPECT_EQ(f->return_value()->operand(1)->As<Literal>()->value().bits(),
              SBits(value, 8));
  }
};

TEST_F(OptimizationPipelineTest, ZeroWidthSliceOfSum) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  fb.BitSlice(fb.Add(a, b), /*start=*/0, /*width=*/0);
  XLS_ASSERT_OK(fb.SetAsTop());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(0, 0)));
}

TEST_F(OptimizationPipelineTest, IdentityRemoval) {
  auto p = CreatePackage();
  std::unique_ptr<OptimizationCompoundPass> pass_mgr =
      CreateOptimizationPassPipeline();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn simple_neg(x:bits[8]) -> bits[8] {
        one: bits[8] = literal(value=1)
        v1:  bits[8] = identity(x)
        add: bits[8] = add(v1, one)
        v2:  bits[8] = identity(add)
        v3:  bits[8] = identity(v2)
        v4:  bits[8] = identity(v3)
        v5:  bits[8] = identity(v4)
        v6:  bits[8] = identity(v5)
        v7:  bits[8] = identity(v6)
        v8:  bits[8] = identity(v7)
        v9:  bits[8] = identity(v8)
        ret add2:bits[8] = sub(v9, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
  EXPECT_EQ(f->node_count(), 1);
}

// Rrot by fixed amount.
// The goal of this test is to generate 'bitextract patterns' which
// allow to translate this directly into Verilog wire-concat constructs.
TEST_F(OptimizationPipelineTest, RrotAndBitExtract) {
  std::pair<std::unique_ptr<Package>, Function*> rrot_fixed =
      sample_packages::BuildRrot8Fixed();
  Package* p = rrot_fixed.first.get();
  ASSERT_THAT(Run(p), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, p->GetTopAsFunction());
  EXPECT_THAT(f->return_value(),
              m::Concat(m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/3),
                        m::BitSlice(m::Param("x"), /*start=*/3, /*width=*/5)));
}

// Double nested loop. The goal is to prepare for control generation
// using shared FSMs.
TEST_F(OptimizationPipelineTest, TwoLoops) {
  std::pair<std::unique_ptr<Package>, Function*> two_loops =
      sample_packages::BuildTwoLoops(
          /*same_trip_count=*/true, /*dependent_loops=*/true);
  Package* p = two_loops.first.get();
  ASSERT_THAT(Run(p), IsOkAndHolds(true));
}

TEST_F(OptimizationPipelineTest, SubOfLiteral) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn simple_neg(x:bits[2]) -> bits[2] {
        one:bits[2] = literal(value=1)
        ret subval: bits[2] = sub(x, one)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Add(m::Param(), m::Literal(SBits(-1, 2))));
}

TEST_F(OptimizationPipelineTest, Canonicalize) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn simple_canon(x:bits[2]) -> bits[2] {
        one:bits[2] = literal(value=1)
        ret addval: bits[2] = add(one, x)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Add(m::Param(), m::Literal(1)));
}

TEST_F(OptimizationPipelineTest, DoubleNeg) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn simple_neg(x:bits[2]) -> bits[2] {
        neg1:bits[2] = neg(x)
        ret neg2: bits[2] = neg(neg1)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param());
}

TEST_F(OptimizationPipelineTest, AssociateAdd) {
  TestAssociativeWithConstants("add", Op::kAdd, 7 + 12);
}

TEST_F(OptimizationPipelineTest, AssociateXor) {
  TestAssociativeWithConstants("xor", Op::kXor, 7 ^ 12, /*opt_level=*/2);
}

TEST_F(OptimizationPipelineTest, SubSubTest) {
  TestAddSubWithConstants("sub", Op::kAdd, "sub", -7 - 12);
}

TEST_F(OptimizationPipelineTest, SubAddTest) {
  TestAddSubWithConstants("sub", Op::kAdd, "add", 12 - 7);
}

TEST_F(OptimizationPipelineTest, AddSubTest) {
  TestAddSubWithConstants("add", Op::kAdd, "sub", 7 - 12);
}

TEST_F(OptimizationPipelineTest, IdentityRemovalFromParam) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn simple_param(x:bits[8]) -> bits[8] {
        ret res: bits[8] = identity(x)
     }
  )",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param());
}

TEST_F(OptimizationPipelineTest, CompareBoolAgainstZero) {
  // This requires canonicalization to get the constant on the RHS of the eq,
  // then simplification to replace with NOT(x).
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn f(x:bits[1]) -> bits[1] {
        literal.1: bits[1] = literal(value=0)
        ret eq.2: bits[1] = eq(literal.1,x )
     }
  )",
                                                       p.get()));
  EXPECT_TRUE(f->return_value()->Is<CompareOp>());
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Not(m::Param()));
}

TEST_F(OptimizationPipelineTest, SelectNegEqZero) {
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue sign = fb.BitSlice(x, /*start=*/7, /*width=*/1);
  BValue nx = fb.Negate(x);
  BValue a = fb.Select(sign, std::vector<BValue>{x, nx});
  BValue z = fb.Literal(UBits(0, /*bit_count=*/8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Eq(a, z)));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_TRUE(f->return_value()->Is<CompareOp>());
  CompareOp* cmp = f->return_value()->As<CompareOp>();
  EXPECT_EQ(cmp->op(), Op::kEq);
  EXPECT_THAT(cmp->operand(0), m::Param("x"));
  ASSERT_TRUE(cmp->operand(1)->Is<Literal>());
  EXPECT_EQ(cmp->operand(1)->As<Literal>()->value().bits(), UBits(0, 8));
}

TEST_F(OptimizationPipelineTest, SelectNegNeZero) {
  auto p = CreatePackage();
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue sign = fb.BitSlice(x, /*start=*/7, /*width=*/1);
  BValue nx = fb.Negate(x);
  BValue a = fb.Select(sign, std::vector<BValue>{x, nx});
  BValue z = fb.Literal(UBits(0, /*bit_count=*/8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Ne(a, z)));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  ASSERT_TRUE(f->return_value()->Is<CompareOp>());
  CompareOp* cmp = f->return_value()->As<CompareOp>();
  EXPECT_EQ(cmp->op(), Op::kNe);
  EXPECT_THAT(cmp->operand(0), m::Param("x"));
  ASSERT_TRUE(cmp->operand(1)->Is<Literal>());
  EXPECT_EQ(cmp->operand(1)->As<Literal>()->value().bits(), UBits(0, 8));
}

TEST_F(OptimizationPipelineTest, MultiplyBy16StrengthReduction) {
  // This requires canonicalization to get the constant on the RHS of the eq,
  // then strength reduction to replace the mul with a shift left. The shift
  // left is then replaced with a concat.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(x: bits[42]) -> bits[42] {
       literal.1: bits[42] = literal(value=16)
       ret umul.2: bits[42] = umul(literal.1, x)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->return_value()->op(), Op::kUMul);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Concat());
}

TEST_F(OptimizationPipelineTest, UModShiftedOneBitDivisorSimplified) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue divisor = fb.Shll(fb.ZeroExtend(b, 8), fb.Literal(UBits(2, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.UMod(x, divisor)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->nodes(), testing::Not(testing::Contains(m::UMod())));
}

TEST_F(OptimizationPipelineTest, UModByShiftedPowerOfTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue shift =
      fb.Select(b, fb.Literal(UBits(1, 32)), fb.Literal(UBits(2, 32)));
  BValue divisor = fb.BitSlice(fb.Shrl(fb.Literal(UBits(32, 32)), shift),
                               /*start=*/0, /*width=*/6);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.UMod(x, divisor)));

  ScopedVerifyEquivalence sve(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->nodes(), Not(Contains(m::UMod())));
}

TEST_F(OptimizationPipelineTest, LogicAbsorption) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
   // x & (x | y) -> x
   fn id_and(x: bits[32], y: bits[32]) -> bits[32] {
      or.3: bits[32] = or(x, y, pos=[(0,1,10)])
      ret and.4: bits[32] = and(x, or.3, pos=[(0,1,5)])
    }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(OptimizationPipelineTest, LogicCombining) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
   // (x & y) | (x | ~y) -> x
  fn id_and(x: bits[32], y: bits[32]) -> bits[32] {
    not.4: bits[32] = not(y, pos=[(0,1,18)])
    and.3: bits[32] = and(x, y, pos=[(0,1,6)])
    and.5: bits[32] = and(x, not.4, pos=[(0,1,16)])
    ret or.6: bits[32] = or(and.3, and.5, pos=[(0,1,11)])
  }
)",
                                                       p.get()));
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(OptimizationPipelineTest, ProcScopedChannels) {
  auto p = CreatePackage();

  // Create leaf proc which adds one to its input.
  Proc* leaf;
  {
    TokenlessProcBuilder pb(NewStyleProc(), "myleaf", "tkn", p.get());
    BReceiveChannel in = pb.AddInputChannel("in", p->GetBitsType(32));
    BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

    // Create an optimization opportunity (constant folding).
    BValue one = pb.Add(pb.Literal(UBits(0, 32)), pb.Literal(UBits(1, 32)));

    pb.Send(out, pb.Add(pb.Receive(in), one));
    XLS_ASSERT_OK_AND_ASSIGN(leaf, pb.Build());
  }

  // Create a top proc which instantiates two leaf procs and sends an input
  // value through the chain, accumulates it and then sends to the output.
  {
    TokenlessProcBuilder pb(NewStyleProc(), "myproc", "tkn", p.get());
    BReceiveChannel in = pb.AddInputChannel("in", p->GetBitsType(32));
    BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

    BChannelWithInterfaces tmp0_ch = pb.AddChannel("tmp0", p->GetBitsType(32));
    BChannelWithInterfaces tmp1_ch = pb.AddChannel("tmp1", p->GetBitsType(32));

    BValue accum = pb.ReadStateElement("accum", Value(UBits(0, 32)));
    pb.InstantiateProc("inst0", leaf, {in, tmp0_ch.send_interface});
    pb.InstantiateProc("inst1", leaf,
                       {tmp0_ch.receive_interface, tmp1_ch.send_interface});
    BValue next_accum = pb.Add(pb.Receive(tmp1_ch.receive_interface), accum);
    pb.Send(out, next_accum);
    XLS_ASSERT_OK(pb.SetAsTop());
    XLS_ASSERT_OK(pb.Build({next_accum}));
  }

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
}

TEST_F(OptimizationPipelineTest, SplitNextValueSelectByDefault) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc(), "myproc", "tkn", p.get());
  BReceiveChannel in = pb.AddInputChannel("in", p->GetBitsType(2));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(8));
  BValue state = pb.ReadStateElement("st", Value(UBits(0, 8)));
  BValue sel_idx = pb.Receive(in);
  BValue next_st =
      pb.Select(sel_idx, {pb.Add(state, pb.Literal(UBits(1, 8))),
                          pb.Add(state, pb.Literal(UBits(2, 8))),
                          pb.Add(state, pb.Literal(UBits(3, 8))), state});
  pb.Send(out, state);
  XLS_ASSERT_OK(pb.SetAsTop());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({next_st}));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(proc->next_values().size(), 3);
}

TEST_F(OptimizationPipelineTest, HackersDelightBitReversal) {
  auto p = CreatePackage();
  FunctionBuilder fb("rev32", p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));

  // x16 = ((x & 0x55555555) << 1) | ((x >> 1) & 0x55555555)
  BValue c55 = fb.Literal(UBits(0x55555555, 32));
  BValue x16 = fb.Or(fb.Shll(fb.And(x, c55), fb.Literal(UBits(1, 32))),
                     fb.And(fb.Shrl(x, fb.Literal(UBits(1, 32))), c55));

  // x8 = ((x16 & 0x33333333) << 2) | ((x16 >> 2) & 0x33333333)
  BValue c33 = fb.Literal(UBits(0x33333333, 32));
  BValue x8 = fb.Or(fb.Shll(fb.And(x16, c33), fb.Literal(UBits(2, 32))),
                    fb.And(fb.Shrl(x16, fb.Literal(UBits(2, 32))), c33));

  // x4 = ((x8 & 0x0F0F0F0F) << 4) | ((x8 >> 4) & 0x0F0F0F0F)
  BValue c0f = fb.Literal(UBits(0x0f0f0f0f, 32));
  BValue x4 = fb.Or(fb.Shll(fb.And(x8, c0f), fb.Literal(UBits(4, 32))),
                    fb.And(fb.Shrl(x8, fb.Literal(UBits(4, 32))), c0f));

  // x2 = ((x4 & 0x00FF00FF) << 8) | ((x4 >> 8) & 0x00FF00FF)
  BValue cff = fb.Literal(UBits(0x00ff00ff, 32));
  BValue x2 = fb.Or(fb.Shll(fb.And(x4, cff), fb.Literal(UBits(8, 32))),
                    fb.And(fb.Shrl(x4, fb.Literal(UBits(8, 32))), cff));

  // ret = (x2 << 16) | (x2 >> 16)
  BValue ret = fb.Or(fb.Shll(x2, fb.Literal(UBits(16, 32))),
                     fb.Shrl(x2, fb.Literal(UBits(16, 32))));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ret));
  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  // The entire software bit-reversal collapses into a single reverse operation,
  // completely eliminating all shifters, masks, and OR gates.
  EXPECT_THAT(f->return_value(), m::Reverse(m::Param("x")));
}

// Wait for 1 million passes (http://memegen/9906133131144705) to run before we
// decide we're stuck in an infinite loop.
//
// TODO(allight): Ideally we'd check that we run this many passes in a single
// fixedpoint combinator.
// TODO(allight): It would be nice if we had a more principled way to do this.
// TODO(allight): We could check whether the results remain consistent but this
// is more about not getting into inf-loops.
static constexpr int64_t kMaxPassCount = 1000000;
void DefaultPipelineFinishes(std::shared_ptr<Package> package) {
  auto pipeline = CreateOptimizationPassPipeline();
  OptimizationPassOptions options;
  options.bisect_limit = kMaxPassCount;
  PassResults res;
  OptimizationContext ctx;
  XLS_ASSERT_OK(pipeline->Run(package.get(), options, &res, ctx).status());
  ASSERT_LT(res.total_invocations(), kMaxPassCount)
      << "Took an unreasonable amount of passes to finish.";
}

FUZZ_TEST(IrFuzzTest, DefaultPipelineFinishes).WithDomains(IrFuzzDomain());

void DefaultPipelinePreservesOutputs(
    FuzzPackageWithArgs fuzz_package_with_args) {
  std::unique_ptr<OptimizationCompoundPass> pipeline =
      CreateOptimizationPassPipeline();
  OptimizationPassOptions options;
  options.bisect_limit = kMaxPassCount;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), *pipeline,
                                 options);
}
FUZZ_TEST(IrFuzzTest, DefaultPipelinePreservesOutputs)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

TEST_F(OptimizationPipelineTest, ArrayUpdateOptimizationsConverge) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue p0 = fb.Param("p0", p->GetBitsType(2));
  BValue bit_slice = fb.BitSlice(p0, /*start=*/0, /*width=*/1);
  BValue zero = fb.Literal(UBits(0, 1));
  BValue lit_array =
      fb.Literal(Value::ArrayOrDie({Value(UBits(0, 1)), Value(UBits(1, 1))}));
  BValue array_update0 = fb.ArrayUpdate(lit_array, bit_slice, {zero});
  BValue array_index = fb.ArrayIndex(array_update0, {p0});
  BValue array_update1 = fb.ArrayUpdate(lit_array, array_index, {array_index});
  fb.Tuple({p0, lit_array, array_update0, array_index, array_update1});
  XLS_ASSERT_OK(fb.Build().status());
  DefaultPipelineFinishes(std::move(p));
}

TEST_F(OptimizationPipelineTest,
       PromotesUniquifiedNameWhenCollidingNodeEliminated) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  // Dead node takes the name "sum".
  BValue dead_sum = fb.Add(x, y, SourceInfo(), "sum");
  // Live return value requests "sum" and initially gets "sum__1".
  BValue live_sum = fb.Add(x, fb.Literal(UBits(1, 32)), SourceInfo(), "sum");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(live_sum));

  EXPECT_EQ(dead_sum.node()->GetName(), "sum");
  EXPECT_EQ(f->return_value()->GetName(), "sum__1");

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(f->return_value()->GetName(), "sum");
}

TEST_F(OptimizationPipelineTest, EquivalencePassGroupsResolve) {
  for (std::string_view pass_name :
       {"equiv_simp", "optimize_for_equivalence_proc",
        "optimize_for_equivalence", "optimize_for_equivalence_miter"}) {
    EXPECT_THAT(GetOptimizationPipelineGenerator().GeneratePipeline(pass_name),
                IsOkAndHolds(NotNull()))
        << "Failed to resolve pass group: " << pass_name;
  }
}

TEST_F(OptimizationPipelineTest, OptimizeForEquivalenceSimplifiesFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue tok = fb.AfterAll({});
  BValue tautology = fb.Eq(fb.Xor(x, x), fb.Literal(UBits(0, 8)));
  fb.Assert(tok, tautology, "always_true");
  BValue simplified = fb.Or(fb.And(x, y), fb.And(x, fb.Not(y)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(simplified));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(RunPipeline("optimize_for_equivalence", p.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Param("x"));
  EXPECT_THAT(f->nodes(), Not(Contains(m::Assert())));
}

TEST_F(OptimizationPipelineTest, OptimizeForEquivalenceCapsOptLevelAtTwo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(16));
  BValue mask = fb.Literal(UBits(0x0ff0, 16));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Or(x, mask)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  // Even when invoked with opt_level=3, cap_opt_level: 2 prevents O3-only
  // bitwise mask decomposition into Concat(BitSlice, Literal, BitSlice).
  ASSERT_THAT(RunPipeline("optimize_for_equivalence", p.get(), /*opt_level=*/3),
              IsOkAndHolds(false));
  EXPECT_THAT(f->return_value(),
              m::Or(m::Param("x"), m::Literal(UBits(0x0ff0, 16))));
}

TEST_F(OptimizationPipelineTest, OptimizeForEquivalenceDoesNotMutateProcState) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc(), "myproc", "tkn", p.get());
  BReceiveChannel in = pb.AddInputChannel("in", p->GetBitsType(8));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(8));
  BValue state = pb.ReadStateElement(
      "st", Value::Tuple({Value(UBits(0, 8)), Value(UBits(0, 8))}));
  BValue s0 = pb.TupleIndex(state, 0);
  BValue one = pb.Add(pb.Literal(UBits(0, 8)), pb.Literal(UBits(1, 8)));
  BValue next_s0 = pb.Add(s0, pb.Add(pb.Receive(in), one));
  BValue next_state = pb.Tuple({next_s0, pb.Literal(UBits(0, 8))});
  pb.Send(out, s0);
  XLS_ASSERT_OK(pb.SetAsTop());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({next_state}));

  ScopedVerifyProcEquivalence stays_equivalent(
      proc, /*activation_count=*/3, /*include_state=*/true, kProverTimeout);
  ASSERT_THAT(RunPipeline("optimize_for_equivalence", p.get()),
              IsOkAndHolds(true));
  ASSERT_EQ(proc->StateElements().size(), 1);
  EXPECT_TRUE(proc->GetStateElement(0)->type()->IsTuple());
}

TEST_F(OptimizationPipelineTest,
       OptimizeForEquivalenceProcOptimizesStateAndCapsSplits) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc(), "myproc", "tkn", p.get());
  BReceiveChannel in = pb.AddInputChannel("in", p->GetBitsType(2));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(8));
  BValue state = pb.ReadStateElement(
      "st", Value::Tuple({Value(UBits(0, 8)), Value(UBits(0, 8))}));
  BValue narrowable = pb.ReadStateElement("narrowable", Value(UBits(0, 8)));
  BValue s0 = pb.TupleIndex(state, 0);
  BValue sel_idx = pb.Receive(in);
  BValue next_s0 =
      pb.Select(sel_idx, {pb.Add(s0, pb.Literal(UBits(1, 8))),
                          pb.Add(s0, pb.Literal(UBits(2, 8))),
                          pb.Add(s0, pb.Literal(UBits(3, 8))), s0});
  BValue next_state = pb.Tuple({next_s0, pb.Literal(UBits(0, 8))});
  BValue next_narrowable =
      pb.ZeroExtend(pb.Add(pb.BitSlice(narrowable, /*start=*/0, /*width=*/4),
                           pb.ZeroExtend(sel_idx, 4)),
                    8);
  pb.Send(out, pb.Add(s0, narrowable));
  XLS_ASSERT_OK(pb.SetAsTop());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           pb.Build({next_state, next_narrowable}));

  ScopedVerifyProcEquivalence stays_equivalent(
      proc, /*activation_count=*/3, /*include_state=*/false, kProverTimeout);
  ASSERT_THAT(
      RunPipeline("optimize_for_equivalence_proc", p.get(), /*opt_level=*/3),
      IsOkAndHolds(true));
  // Tuple state is flattened, the dead second tuple element is eliminated,
  // `narrowable` is narrowed from bits[8] to bits[4], and no ghost state
  // elements remain after proc_state_narrow -> proc_state_elimination ->
  // proc_state_provenance_narrow -> proc_state_elimination.
  ASSERT_EQ(proc->StateElements().size(), 2);
  EXPECT_THAT(std::vector<Type*>({proc->GetStateElement(0)->type(),
                                  proc->GetStateElement(1)->type()}),
              UnorderedElementsAre(p->GetBitsType(8), p->GetBitsType(4)));
  // cap_opt_level: 2 keeps next_value_opt from splitting the 4-way Select
  // (1 Next per remaining state element).
  EXPECT_EQ(proc->next_values().size(), 2);
}

TEST_F(OptimizationPipelineTest,
       OptimizeForEquivalenceMiterCollapsesEquivalentSubcones) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  // Distinct UMul nodes act as BDD barriers until syntactic CSE merges them.
  BValue m1 = fb.UMul(x, y);
  BValue m2 = fb.UMul(x, y);
  BValue lhs = fb.Xor(m1, x);
  BValue rhs = fb.Xor(fb.Not(m2), fb.Not(x));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Eq(lhs, rhs)));

  ScopedVerifyEquivalence stays_equivalent(f, kProverTimeout);
  ASSERT_THAT(RunPipeline("optimize_for_equivalence_miter", p.get()),
              IsOkAndHolds(true));
  EXPECT_THAT(f->return_value(), m::Literal(UBits(1, 1)));
}

TEST_F(OptimizationPipelineTest,
       StandardPipelineCollapsesStackedBinarySelectDiamondsInProc) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  Type* u1 = p->GetBitsType(1);
  Type* u8 = p->GetBitsType(8);
  Type* state_ty = p->GetTupleType({u8, u1});
  constexpr int64_t kIters = 10;

  BReceiveChannel in = pb.AddInputChannel("in", p->GetBitsType(5 * kIters));
  BSendChannel out = pb.AddOutputChannel("out", state_ty);
  BValue state = pb.ReadStateElement(
      "st", Value::Tuple({Value(UBits(0, 8)), Value(UBits(0, 1))}));
  BValue bits = pb.Receive(in);

  // Use distinct TupleIndex projections and small literals across stacked
  // multi-level spines and parallel shared-base diamonds so the standard
  // pipeline must combine CSE/dataflow with binary select diamond folding
  // before NextValueOptimizationPass runs.
  //
  // Roughly, each of the `kIters` unrolled steps updates `(cur, cur_flag)` as:
  //
  //   let x3 = if g_inner {
  //     if p1 { r1 } else if p0 { r0 } else { cur }
  //   } else { base_ref };  // fresh state.0 projection on iter 0, else cur
  //   let cur = if g_outer { if p2 { r2 } else { x3 } } else { base_ref };
  //   let f0 = if p0 { true } else { cur_flag };
  //   let f1 = if p1 { true } else { cur_flag };
  //   let f2 = if g_inner { f1 } else { f0 };
  //   let cur_flag = if g_outer { f2 } else { cur_flag };
  BValue cur = pb.TupleIndex(state, 0);
  BValue cur_flag = pb.TupleIndex(state, 1);
  for (int64_t i = 0; i < kIters; ++i) {
    BValue g_outer = pb.BitSlice(bits, 5 * i + 0, 1);
    BValue g_inner = pb.BitSlice(bits, 5 * i + 1, 1);
    BValue p0 = pb.BitSlice(bits, 5 * i + 2, 1);
    BValue p1 = pb.BitSlice(bits, 5 * i + 3, 1);
    BValue p2 = pb.BitSlice(bits, 5 * i + 4, 1);
    BValue r0 = pb.Literal(UBits((1 + 3 * i) & 0xff, 8));
    BValue r1 = pb.Literal(UBits((2 + 3 * i) & 0xff, 8));
    BValue r2 = pb.Literal(UBits((3 + 3 * i) & 0xff, 8));

    BValue base_ref = (i == 0) ? pb.TupleIndex(state, 0) : cur;
    BValue x1 = pb.Select(p0, {cur, r0});
    BValue x2 = pb.Select(p1, {x1, r1});
    BValue x3 = pb.Select(g_inner, {base_ref, x2});
    BValue x4 = pb.Select(p2, {x3, r2});
    cur = pb.Select(g_outer, {base_ref, x4});

    BValue f0 = pb.Select(p0, {cur_flag, pb.Literal(UBits(1, 1))});
    BValue f1 = pb.Select(p1, {cur_flag, pb.Literal(UBits(1, 1))});
    BValue f2 = pb.Select(g_inner, {f0, f1});
    cur_flag = pb.Select(g_outer, {cur_flag, f2});
  }
  BValue next_state = pb.Tuple({cur, cur_flag});
  pb.Send(out, next_state);
  XLS_ASSERT_OK(pb.SetAsTop());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({next_state}));

  ScopedVerifyProcEquivalence stays_equivalent(
      proc, /*activation_count=*/2, /*include_state=*/false, kProverTimeout);
  ASSERT_THAT(RunOptimizationPassPipeline(p.get(), kMaxOptLevel,
                                          /*debug_optimizations=*/true),
              IsOkAndHolds(true));
  // Without diamond folding, NextValueOptimizationPass splits exponentially
  // across the stacked diamonds (hundreds to thousands of Next nodes, timing
  // out optimization). With linear spine folding, each remaining state element
  // has at most O(kIters) Next nodes.
  EXPECT_LE(proc->next_values().size(),
            4 * kIters * std::max<int64_t>(1, proc->StateElements().size()))
      << "state_elements=" << proc->StateElements().size()
      << " next_values=" << proc->next_values().size();
  for (StateElement* se : proc->StateElements()) {
    EXPECT_LE(proc->next_values(se).size(), 3 * kIters + 1)
        << "state_element=" << se->name();
  }
}

void PipelineFinishes(std::string_view pipeline_spec,
                      std::shared_ptr<Package> package) {
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OptimizationCompoundPass> pipeline,
      GetOptimizationPipelineGenerator().GeneratePipeline(pipeline_spec));
  pipeline->AddWeakInvariantChecker<VerifierChecker>();
  OptimizationPassOptions options;
  options.bisect_limit = kMaxPassCount;
  PassResults res;
  OptimizationContext ctx;
  XLS_ASSERT_OK(pipeline->Run(package.get(), options, &res, ctx).status());
  ASSERT_LT(res.total_invocations(), kMaxPassCount)
      << "Took an unreasonable amount of passes to finish for pipeline: "
      << pipeline_spec;
}

void OptimizeForEquivalenceFinishes(std::shared_ptr<Package> package) {
  PipelineFinishes("optimize_for_equivalence", std::move(package));
}

void OptimizeForEquivalenceProcFinishes(std::shared_ptr<Package> package) {
  PipelineFinishes("optimize_for_equivalence_proc", std::move(package));
}

void OptimizeForEquivalenceMiterFinishes(std::shared_ptr<Package> package) {
  PipelineFinishes("optimize_for_equivalence_miter", std::move(package));
}

FUZZ_TEST(IrFuzzTest, OptimizeForEquivalenceFinishes)
    .WithDomains(IrFuzzDomain());
FUZZ_TEST(IrFuzzTest, OptimizeForEquivalenceProcFinishes)
    .WithDomains(IrFuzzDomain());
FUZZ_TEST(IrFuzzTest, OptimizeForEquivalenceMiterFinishes)
    .WithDomains(IrFuzzDomain());

}  // namespace
}  // namespace xls
