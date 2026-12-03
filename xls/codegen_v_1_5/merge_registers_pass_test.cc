// Copyright 2026 The XLS Authors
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

#include "xls/codegen_v_1_5/merge_registers_pass.h"

#include <memory>
#include <optional>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/statusor.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/block_conversion_wrapper_pass.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/scheduled_builder.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/passes/cse_pass.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {
namespace {

using ::absl_testing::IsOkAndHolds;

class MergeRegistersPassTest : public IrTestBase {
 protected:
  absl::StatusOr<bool> Run(
      Package* p,
      verilog::CodegenOptions::RegisterMergeStrategy strategy =
          verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly) {
    verilog::CodegenOptions codegen_options;
    codegen_options.register_merge_strategy(strategy);
    BlockConversionPassOptions options{
        .codegen_options = codegen_options,
    };
    PassResults results;
    BlockConversionContext context;
    return MergeRegistersPass().Run(p, options, &results, context);
  }
};

TEST_F(MergeRegistersPassTest, DisabledByStrategy) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue in = bb.InputPort("in", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_a, bb.block()->AddRegister("reg_a", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_b, bb.block()->AddRegister("reg_b", p->GetBitsType(32)));
  bb.RegisterWrite(reg_a, in);
  bb.RegisterWrite(reg_b, in);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(
      Run(p.get(), verilog::CodegenOptions::RegisterMergeStrategy::kDontMerge),
      IsOkAndHolds(false));
  EXPECT_EQ(block->GetRegisters().size(), 2);
}

TEST_F(MergeRegistersPassTest, MergeSimpleRegisters) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue in = bb.InputPort("in", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_a, bb.block()->AddRegister("reg_a", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_b, bb.block()->AddRegister("reg_b", p->GetBitsType(32)));
  bb.RegisterWrite(reg_a, in);
  bb.RegisterWrite(reg_b, in);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(block->GetRegisters().size(), 1);

  // Both output ports should now read from the same single register.
  OutputPort* out_a = block->GetOutputPorts()[0];
  OutputPort* out_b = block->GetOutputPorts()[1];
  EXPECT_EQ(out_a->operand(0), out_b->operand(0));
}

TEST_F(MergeRegistersPassTest, MergeRegistersWithLoadEnableAndReset) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  bb.AddClockPort("clk");
  BValue rst = bb.ResetPort(
      "rst", ResetBehavior{.asynchronous = false, .active_low = false});
  BValue in = bb.InputPort("in", p->GetBitsType(32));
  BValue load_en = bb.InputPort("load_en", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg_a,
                           bb.block()->AddRegister("reg_a", p->GetBitsType(32),
                                                   Value(UBits(0, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg_b,
                           bb.block()->AddRegister("reg_b", p->GetBitsType(32),
                                                   Value(UBits(0, 32))));
  bb.RegisterWrite(reg_a, in, load_en, rst);
  bb.RegisterWrite(reg_b, in, load_en, rst);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(block->GetRegisters().size(), 1);
  EXPECT_EQ(block->GetOutputPorts()[0]->operand(0),
            block->GetOutputPorts()[1]->operand(0));
}

TEST_F(MergeRegistersPassTest, DistinctDataInputsNotMerged) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  bb.AddClockPort("clk");
  BValue in_a = bb.InputPort("in_a", p->GetBitsType(32));
  BValue in_b = bb.InputPort("in_b", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_a, bb.block()->AddRegister("reg_a", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_b, bb.block()->AddRegister("reg_b", p->GetBitsType(32)));
  bb.RegisterWrite(reg_a, in_a);
  bb.RegisterWrite(reg_b, in_b);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_EQ(block->GetRegisters().size(), 2);
}

TEST_F(MergeRegistersPassTest, DistinctLoadEnablesNotMerged) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  bb.AddClockPort("clk");
  BValue in = bb.InputPort("in", p->GetBitsType(32));
  BValue le_a = bb.InputPort("le_a", p->GetBitsType(1));
  BValue le_b = bb.InputPort("le_b", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_a, bb.block()->AddRegister("reg_a", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_b, bb.block()->AddRegister("reg_b", p->GetBitsType(32)));
  bb.RegisterWrite(reg_a, in, le_a);
  bb.RegisterWrite(reg_b, in, le_b);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_EQ(block->GetRegisters().size(), 2);
}

TEST_F(MergeRegistersPassTest, DistinctResetValuesNotMerged) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  bb.AddClockPort("clk");
  BValue rst = bb.ResetPort(
      "rst", ResetBehavior{.asynchronous = false, .active_low = false});
  BValue in = bb.InputPort("in", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg_a,
                           bb.block()->AddRegister("reg_a", p->GetBitsType(32),
                                                   Value(UBits(0, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg_b,
                           bb.block()->AddRegister("reg_b", p->GetBitsType(32),
                                                   Value(UBits(1, 32))));
  bb.RegisterWrite(reg_a, in, /*load_enable=*/std::nullopt, rst);
  bb.RegisterWrite(reg_b, in, /*load_enable=*/std::nullopt, rst);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(false));
  EXPECT_EQ(block->GetRegisters().size(), 2);
}

TEST_F(MergeRegistersPassTest,
       CascadingMultiStageRegisterMergeInFixedPointPipeline) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue in = bb.InputPort("in", p->GetBitsType(32));

  // Stage 1 registers (initially identical D-inputs)
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_a1, bb.block()->AddRegister("reg_a1", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_b1, bb.block()->AddRegister("reg_b1", p->GetBitsType(32)));
  bb.RegisterWrite(reg_a1, in);
  bb.RegisterWrite(reg_b1, in);
  BValue read_a1 = bb.RegisterRead(reg_a1);
  BValue read_b1 = bb.RegisterRead(reg_b1);

  // Compute downstream of Stage 1
  BValue add_a = bb.Add(read_a1, bb.Literal(UBits(42, 32)));
  BValue add_b = bb.Add(read_b1, bb.Literal(UBits(42, 32)));

  // Stage 2 registers (initially distinct D-inputs: add_a vs add_b)
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_a2, bb.block()->AddRegister("reg_a2", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_b2, bb.block()->AddRegister("reg_b2", p->GetBitsType(32)));
  bb.RegisterWrite(reg_a2, add_a);
  bb.RegisterWrite(reg_b2, add_b);
  bb.OutputPort("out_a", bb.RegisterRead(reg_a2));
  bb.OutputPort("out_b", bb.RegisterRead(reg_b2));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_EQ(block->GetRegisters().size(), 4);

  verilog::CodegenOptions codegen_options;
  codegen_options.register_merge_strategy(
      verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly);
  BlockConversionPassOptions options{
      .codegen_options = codegen_options,
  };
  PassResults results;
  BlockConversionContext context;

  BlockConversionFixedPointCompoundPass pipeline(
      "test_pipeline",
      "Simple fixed-point pipeline: [merge_registers dce cse dce]");
  pipeline.Add<MergeRegistersPass>();
  pipeline.Add<BlockConversionWrapperPass>(
      std::make_unique<DeadCodeEliminationPass>());
  pipeline.Add<BlockConversionWrapperPass>(std::make_unique<CsePass>());
  pipeline.Add<BlockConversionWrapperPass>(
      std::make_unique<DeadCodeEliminationPass>());

  EXPECT_THAT(pipeline.Run(p.get(), options, &results, context),
              IsOkAndHolds(true));

  // Both Stage 1 (a1/b1) and Stage 2 (a2/b2) should have merged down to 2 total
  // registers.
  EXPECT_EQ(block->GetRegisters().size(), 2);
  EXPECT_EQ(block->GetOutputPorts()[0]->operand(0),
            block->GetOutputPorts()[1]->operand(0));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockUnstagesAuthoritativeReadWhenDupeReadIsUnstaged) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(1)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);
  // `dupe_read` is unstaged (e.g. a scoreboard register read used in stage
  // control logic outside stages).
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  sbb.OutputPort("out_dupe", dupe_read);

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue auth_read = sbb.RegisterRead(reg_auth);
  sbb.OutputPort("out_auth", auth_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_TRUE(sb->IsStaged(auth_read.node()));
  ASSERT_FALSE(sb->IsStaged(dupe_read.node()));

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  EXPECT_EQ(sb->GetOutputPorts()[0]->operand(0), auth_read.node());
  EXPECT_EQ(sb->GetOutputPorts()[1]->operand(0), auth_read.node());
  EXPECT_FALSE(sb->IsStaged(auth_read.node()));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockMovesAuthoritativeReadToEarlierDupeStage) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(32)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);

  // Stage 0 reads `reg_dupe`, while Stage 1 reads `reg_auth`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  sbb.OutputPort("out_dupe", dupe_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue auth_read = sbb.RegisterRead(reg_auth);
  sbb.OutputPort("out_auth", auth_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_THAT(sb->GetStageIndex(dupe_read.node()), IsOkAndHolds(0));
  ASSERT_THAT(sb->GetStageIndex(auth_read.node()), IsOkAndHolds(1));

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  EXPECT_EQ(sb->GetOutputPorts()[0]->operand(0), auth_read.node());
  EXPECT_EQ(sb->GetOutputPorts()[1]->operand(0), auth_read.node());
  EXPECT_THAT(sb->GetStageIndex(auth_read.node()), IsOkAndHolds(0));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockDetachesAuthoritativeReadStageControlWhenUnstaging) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(1)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  sbb.OutputPort("out_dupe", dupe_read);

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue auth_read = sbb.RegisterRead(reg_auth);
  sbb.OutputPort("out_auth", auth_read);
  sbb.EndStage(auth_read, sbb.Literal(UBits(1, 1)), auth_read);

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_TRUE(sb->IsStaged(auth_read.node()));
  ASSERT_FALSE(sb->IsStaged(dupe_read.node()));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyScheduledBlock(sb));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  EXPECT_FALSE(sb->IsStaged(auth_read.node()));
  EXPECT_EQ(sb->GetOutputPorts()[0]->operand(0), auth_read.node());
  EXPECT_EQ(sb->GetOutputPorts()[1]->operand(0), auth_read.node());

  Node* active_inputs_valid = sb->stages()[0].active_inputs_valid();
  Node* outputs_valid = sb->stages()[0].outputs_valid();
  EXPECT_NE(active_inputs_valid, outputs_valid);
  ASSERT_EQ(active_inputs_valid->op(), Op::kIdentity);
  EXPECT_EQ(active_inputs_valid->operand(0), auth_read.node());
  EXPECT_THAT(sb->GetStageIndex(active_inputs_valid), IsOkAndHolds(0));
  ASSERT_EQ(outputs_valid->op(), Op::kIdentity);
  EXPECT_EQ(outputs_valid->operand(0), auth_read.node());
  EXPECT_THAT(sb->GetStageIndex(outputs_valid), IsOkAndHolds(0));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockDetachesAuthoritativeReadStageControlWhenMovingEarlier) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(1)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  sbb.OutputPort("out_dupe", dupe_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue auth_read = sbb.RegisterRead(reg_auth);
  sbb.OutputPort("out_auth", auth_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)), auth_read);

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_THAT(sb->GetStageIndex(dupe_read.node()), IsOkAndHolds(0));
  ASSERT_THAT(sb->GetStageIndex(auth_read.node()), IsOkAndHolds(1));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyScheduledBlock(sb));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  EXPECT_THAT(sb->GetStageIndex(auth_read.node()), IsOkAndHolds(0));
  EXPECT_EQ(sb->GetOutputPorts()[0]->operand(0), auth_read.node());
  EXPECT_EQ(sb->GetOutputPorts()[1]->operand(0), auth_read.node());

  Node* outputs_valid = sb->stages()[1].outputs_valid();
  ASSERT_EQ(outputs_valid->op(), Op::kIdentity);
  EXPECT_EQ(outputs_valid->operand(0), auth_read.node());
  EXPECT_THAT(sb->GetStageIndex(outputs_valid), IsOkAndHolds(1));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockDetachesDupeReadStageControlWhenAuthReadIsEarlier) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(1)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue auth_read = sbb.RegisterRead(reg_auth);
  sbb.OutputPort("out_auth", auth_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  BValue not_dupe = sbb.Not(dupe_read);
  sbb.OutputPort("out_dupe", not_dupe);
  sbb.EndStage(dupe_read, sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_THAT(sb->GetStageIndex(auth_read.node()), IsOkAndHolds(0));
  ASSERT_THAT(sb->GetStageIndex(dupe_read.node()), IsOkAndHolds(1));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyScheduledBlock(sb));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  EXPECT_THAT(sb->GetStageIndex(auth_read.node()), IsOkAndHolds(0));
  // Ordinary data consumers still read `auth_read` directly (no identity),
  // preserving cascading multi-stage register merging.
  EXPECT_EQ(not_dupe.node()->operand(0), auth_read.node());

  Node* active_inputs_valid = sb->stages()[1].active_inputs_valid();
  ASSERT_EQ(active_inputs_valid->op(), Op::kIdentity);
  EXPECT_EQ(active_inputs_valid->operand(0), auth_read.node());
  EXPECT_THAT(sb->GetStageIndex(active_inputs_valid), IsOkAndHolds(1));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockDetachesDupeReadStageControlWhenAuthReadIsUnstaged) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(1)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);
  BValue auth_read = sbb.RegisterRead(reg_auth);

  // Stage 0 consumes the unstaged `auth_read`; pulling `auth_read` into stage 1
  // during replacement would violate stage ordering.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue s0_use = sbb.Not(auth_read);
  sbb.OutputPort("out_auth", s0_use);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  sbb.OutputPort("out_dupe", dupe_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), dupe_read, sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_FALSE(sb->IsStaged(auth_read.node()));
  ASSERT_THAT(sb->GetStageIndex(dupe_read.node()), IsOkAndHolds(1));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyScheduledBlock(sb));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  EXPECT_FALSE(sb->IsStaged(auth_read.node()));
  EXPECT_EQ(s0_use.node()->operand(0), auth_read.node());
  EXPECT_EQ(sb->GetOutputPorts()[1]->operand(0), auth_read.node());

  Node* active_outputs_ready = sb->stages()[1].active_outputs_ready();
  ASSERT_EQ(active_outputs_ready->op(), Op::kIdentity);
  EXPECT_EQ(active_outputs_ready->operand(0), auth_read.node());
  EXPECT_THAT(sb->GetStageIndex(active_outputs_ready), IsOkAndHolds(1));
}

TEST_F(MergeRegistersPassTest,
       ScheduledBlockCreatesMissingAuthoritativeReadInDupeStage) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get(), /*should_verify=*/false);
  XLS_ASSERT_OK(sbb.block()->AddClockPort("clk"));
  BValue in = sbb.InputPort("in", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_auth,
      sbb.block()->AddRegister("reg_auth", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg_dupe,
      sbb.block()->AddRegister("reg_dupe", p->GetBitsType(32)));
  sbb.RegisterWrite(reg_auth, in);
  sbb.RegisterWrite(reg_dupe, in);

  // Only `reg_dupe` has a read, staged in stage 0.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue dupe_read = sbb.RegisterRead(reg_dupe);
  sbb.OutputPort("out_dupe", dupe_read);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  ASSERT_THAT(sb->GetStageIndex(dupe_read.node()), IsOkAndHolds(0));

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyScheduledBlock(sb));
  EXPECT_EQ(sb->GetRegisters().size(), 1);
  XLS_ASSERT_OK_AND_ASSIGN(RegisterRead * auth_read,
                           sb->GetRegisterRead(reg_auth));
  EXPECT_EQ(sb->GetOutputPorts()[0]->operand(0), auth_read);
  EXPECT_THAT(sb->GetStageIndex(auth_read), IsOkAndHolds(0));
}

}  // namespace
}  // namespace xls::codegen
