// Copyright 2025 The XLS Authors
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

#include "xls/codegen_v_1_5/idle_insertion_pass.h"

#include <memory>
#include <optional>
#include <string_view>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/scheduled_builder.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::IsEmpty;
using ::testing::Not;

namespace m = ::xls::op_matchers;

class IdleInsertionPassTest : public IrTestBase {
 protected:
  IdleInsertionPassTest() = default;

  absl::StatusOr<bool> Run(Package* p,
                           const BlockConversionPassOptions& options) {
    PassResults results;
    BlockConversionContext context;
    return IdleInsertionPass().Run(p, options, &results, context);
  }
};

TEST_F(IdleInsertionPassTest, PassDoesNothingIfAddIdleOutputIsFalse) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  BValue in = sbb.InputPort("in", p->GetBitsType(32));
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue out = sbb.Add(in, sbb.Literal(UBits(1, 32)));
  sbb.OutputPort("out", out);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * block, sbb.Build());
  block->SetSource(std::make_unique<Function>(TestName(), p.get()));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(false);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(false));
}

TEST_F(IdleInsertionPassTest, IdleIsFalseForFunctionWithNoValidControl) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  BValue in = sbb.InputPort("in", p->GetBitsType(32));
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue out = sbb.Add(in, sbb.Literal(UBits(1, 32)));
  sbb.OutputPort("out", out);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * scheduled_block, sbb.Build());
  scheduled_block->SetSource(std::make_unique<Function>(TestName(), p.get()));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock(TestName()));
  EXPECT_THAT(block->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(m::Literal(UBits(0, 1)))));
}

TEST_F(IdleInsertionPassTest, SingleStagePipeline) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  BValue in = sbb.InputPort("in", p->GetBitsType(32));
  sbb.StartStage(
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"inputs_valid"),
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"outputs_ready"));
  BValue out = sbb.Add(in, sbb.Literal(UBits(1, 32)));
  sbb.OutputPort("out", out);
  // outputs_valid=1, outputs_ready=1
  sbb.EndStage(
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"aiv"),
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"aor"),
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"outputs_valid"));
  XLS_ASSERT_OK(sbb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock(TestName()));
  XLS_ASSERT_OK_AND_ASSIGN(Node * idle_output, block->GetOutputPort("idle"));

  // Check structure:
  // stage_idle =
  //   NAND(inputs_valid, active_inputs_valid, OR(NOT(outputs_valid),
  //                                              outputs_ready))
  // idle = stage_idle (since 1 stage)

  EXPECT_THAT(idle_output,
              m::OutputPort(m::Nand(m::Name("inputs_valid"), m::Name("aiv"),
                                    m::Or(m::Not(m::Name("outputs_valid")),
                                          m::Name("outputs_ready")))));
}

TEST_F(IdleInsertionPassTest, MultiStagePipeline) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  BValue in = sbb.InputPort("in", p->GetBitsType(32));

  // Stage 0
  sbb.StartStage(
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"p0_inputs_valid"),
      sbb.Literal(UBits(1, 1), SourceInfo(),
                  /*name=*/"p0_outputs_ready"));
  BValue p0 = sbb.Add(in, sbb.Literal(UBits(1, 32)));
  sbb.EndStage(
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"p0_active_inputs_valid"),
      sbb.Literal(UBits(1, 1), SourceInfo(),
                  /*name=*/"p0_active_outputs_ready"),
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"p0_outputs_valid"));

  // Stage 1
  sbb.StartStage(
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"p1_inputs_valid"),
      sbb.Literal(UBits(1, 1), SourceInfo(),
                  /*name=*/"p1_outputs_ready"));
  BValue out = sbb.UMul(p0, sbb.Literal(UBits(2, 32)));
  sbb.OutputPort("out", out);
  sbb.EndStage(
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"p1_active_inputs_valid"),
      sbb.Literal(UBits(1, 1), SourceInfo(),
                  /*name=*/"p1_active_outputs_ready"),
      sbb.Literal(UBits(1, 1), SourceInfo(), /*name=*/"p1_outputs_valid"));

  XLS_ASSERT_OK(sbb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock(TestName()));
  XLS_ASSERT_OK_AND_ASSIGN(Node * idle_output, block->GetOutputPort("idle"));

  // Check structure:
  // stage_idle =
  //   NAND(inputs_valid, active_inputs_valid, OR(NOT(outputs_valid),
  //                                              outputs_ready))
  // idle = AND(stage_0_idle, stage_1_idle)
  EXPECT_THAT(idle_output,
              m::OutputPort(m::And(
                  AllOf(m::Name("stage_0_idle"),
                        m::Nand(m::Name("p0_inputs_valid"),
                                m::Name("p0_active_inputs_valid"),
                                m::Or(m::Not(m::Name("p0_outputs_valid")),
                                      m::Name("p0_outputs_ready")))),
                  AllOf(m::Name("stage_1_idle"),
                        m::Nand(m::Name("p1_inputs_valid"),
                                m::Name("p1_active_inputs_valid"),
                                m::Or(m::Not(m::Name("p1_outputs_valid")),
                                      m::Name("p1_outputs_ready")))))));
}

// Builds a single-stage scheduled block named `name` with some logic in its
// stage. If `blocking_input` is true, the stage waits on an `in_vld` input, as
// a stage with a blocking streaming receive does.
absl::StatusOr<ScheduledBlock*> BuildSingleStageBlock(
    std::string_view name, Package* p, bool blocking_input = false) {
  ScheduledBlockBuilder sbb(name, p);
  BValue one = sbb.Literal(UBits(1, 1));
  sbb.StartStage(one, one);
  sbb.OutputPort("out",
                 sbb.Add(sbb.Literal(UBits(1, 32)), sbb.Literal(UBits(2, 32))));
  BValue active_inputs_valid =
      blocking_input ? sbb.InputPort("in_vld", p->GetBitsType(1)) : one;
  sbb.EndStage(active_inputs_valid, one, sbb.And(one, active_inputs_valid));
  return sbb.Build();
}

// Instantiates a new single-stage block named `child` in `parent`, and returns
// the instantiation.
absl::StatusOr<Instantiation*> InstantiateChild(ScheduledBlock* parent) {
  Package* p = parent->package();
  XLS_ASSIGN_OR_RETURN(ScheduledBlock * child,
                       BuildSingleStageBlock("child", p));
  XLS_ASSIGN_OR_RETURN(Instantiation * child_inst,
                       parent->AddBlockInstantiation("child_inst", child));
  XLS_RETURN_IF_ERROR(
      parent->MakeNode<InstantiationOutput>(SourceInfo(), child_inst, "out")
          .status());
  return child_inst;
}

TEST_F(IdleInsertionPassTest, CombinesIdleOutputOfInstantiatedBlock) {
  auto p = CreatePackage();
  // Build the instantiating block first, so that it precedes the instantiated
  // block in the package.
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduledBlock * parent,
      BuildSingleStageBlock("parent", p.get(), /*blocking_input=*/true));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));
  Block* child =
      child_inst->AsBlockInstantiation().value()->instantiated_block();

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(child->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(m::Name("stage_0_idle"))));
  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("stage_0_idle"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest, FreeRunningStatelessPipelineHasNoStageIdleTerms) {
  auto p = CreatePackage();
  // A stage with logic of its own (like a top that fans a single-value input
  // out to the blocks it instantiates) that can never block or stall.
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent,
                           BuildSingleStageBlock("parent", p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  // Its stage-idle term would be constantly 0; the block is idle iff its child
  // is.
  EXPECT_THAT(
      parent->GetOutputPort("idle"),
      IsOkAndHolds(m::OutputPort(m::InstantiationOutput("idle", child_inst))));
}

TEST_F(IdleInsertionPassTest, BlockWithoutInstantiationsKeepsStageIdleTerms) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * block,
                           BuildSingleStageBlock("leaf", p.get()));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(block->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(m::Name("stage_0_idle"))));
}

TEST_F(IdleInsertionPassTest, ContainerThatCanStallKeepsStageIdleTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb("parent", p.get());
  BValue one = sbb.Literal(UBits(1, 1));
  sbb.StartStage(one, one);
  // The stage waits for a ready signal, as a send with flow control does.
  BValue active_outputs_ready = sbb.InputPort("out_rdy", p->GetBitsType(1));
  sbb.EndStage(one, active_outputs_ready, one);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("stage_0_idle"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest, ContainerThatCanBlockKeepsStageIdleTerms) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduledBlock * parent,
      BuildSingleStageBlock("parent", p.get(), /*blocking_input=*/true));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("stage_0_idle"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest,
       ContainerWithLocalValidOnlySendKeepsStageIdleTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb("parent", p.get());
  BValue one = sbb.Literal(UBits(1, 1));
  sbb.StartStage(one, one);
  sbb.OutputPort("out", sbb.Literal(UBits(1, 32)));
  sbb.OutputPort("out_vld", one);
  sbb.EndStage(one, one, one);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK(parent->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = "out",
                          .type = p->GetBitsType(32),
                          .direction = ChannelDirection::kSend,
                          .channel_kind = ChannelKind::kStreaming,
                          .flop_kind = FlopKind::kNone,
                          .data_port = "out",
                          .valid_port = "out_vld",
                          .ready_port = std::nullopt}));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  // A local valid-only send is driven by the stage's valid signal, so the
  // block keeps its stage-idle term AND suppresses idle whenever out_vld == 1.
  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * idle_port,
                           parent->GetOutputPort("idle"));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(m::Name("stage_0_idle")));
  EXPECT_THAT(
      idle_port->output_source()->operands(),
      Contains(AllOf(m::Name("__out_inactive"), m::Not(m::Literal(1)))));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(m::InstantiationOutput("idle", child_inst)));
}

TEST_F(IdleInsertionPassTest,
       ContainerWithForwardedValidOnlyPortsAddsInactiveTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder child_sbb("child", p.get());
  BValue c_one = child_sbb.Literal(UBits(1, 1));
  child_sbb.StartStage(c_one, c_one);
  BValue c_in_vld = child_sbb.InputPort("c_in_vld", p->GetBitsType(1));
  child_sbb.OutputPort("c_out_vld", c_in_vld);
  child_sbb.EndStage(c_in_vld, c_one, c_in_vld);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * child, child_sbb.Build());

  ScheduledBlockBuilder sbb("parent", p.get());
  BValue one = sbb.Literal(UBits(1, 1));
  sbb.StartStage(one, one);
  sbb.EndStage(one, one, one);
  BValue in_vld = sbb.InputPort("in_vld", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           parent->AddBlockInstantiation("child_inst", child));
  XLS_ASSERT_OK(parent
                    ->MakeNode<InstantiationInput>(SourceInfo(), in_vld.node(),
                                                   child_inst, "c_in_vld")
                    .status());
  XLS_ASSERT_OK_AND_ASSIGN(Node * child_out_vld,
                           parent->MakeNode<InstantiationOutput>(
                               SourceInfo(), child_inst, "c_out_vld"));
  XLS_ASSERT_OK(parent->AddOutputPort("out_vld", child_out_vld).status());
  XLS_ASSERT_OK(parent->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = "in",
                          .type = p->GetBitsType(32),
                          .direction = ChannelDirection::kReceive,
                          .channel_kind = ChannelKind::kStreaming,
                          .flop_kind = FlopKind::kNone,
                          .data_port = std::nullopt,
                          .valid_port = "in_vld",
                          .ready_port = std::nullopt}));
  XLS_ASSERT_OK(parent->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = "out",
                          .type = p->GetBitsType(32),
                          .direction = ChannelDirection::kSend,
                          .channel_kind = ChannelKind::kStreaming,
                          .flop_kind = FlopKind::kNone,
                          .data_port = std::nullopt,
                          .valid_port = "out_vld",
                          .ready_port = std::nullopt}));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * idle_port,
                           parent->GetOutputPort("idle"));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Not(Contains(m::Name("stage_0_idle"))));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(AllOf(m::Name("__in_inactive"),
                             m::Not(m::InputPort("in_vld")))));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(AllOf(m::Name("__out_inactive"),
                             m::Not(m::InstantiationOutput("c_out_vld")))));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(m::InstantiationOutput("idle", child_inst)));
}

TEST_F(IdleInsertionPassTest,
       ContainerWithLocalNonBlockingReceiveKeepsStageIdleTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb("parent", p.get());
  BValue one = sbb.Literal(UBits(1, 1));
  BValue in_vld = sbb.InputPort("in_vld", p->GetBitsType(1));
  sbb.StartStage(one, one);
  // A non-blocking receive uses `in_vld` in-stage while leaving
  // `active_inputs_valid == 1`.
  sbb.OutputPort("seen", sbb.Identity(in_vld));
  sbb.EndStage(one, one, one);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK(parent->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = "in",
                          .type = p->GetBitsType(32),
                          .direction = ChannelDirection::kReceive,
                          .channel_kind = ChannelKind::kStreaming,
                          .flop_kind = FlopKind::kNone,
                          .data_port = std::nullopt,
                          .valid_port = "in_vld",
                          .ready_port = std::nullopt}));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * idle_port,
                           parent->GetOutputPort("idle"));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(m::Name("stage_0_idle")));
  EXPECT_THAT(idle_port->output_source()->operands(),
              Contains(m::InstantiationOutput("idle", child_inst)));
}

TEST_F(IdleInsertionPassTest, ContainerWithUnstagedAssertKeepsStageIdleTerms) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent,
                           BuildSingleStageBlock("parent", p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));
  // Add an unstaged Assert (as ChannelToPortIoLoweringPass does for
  // assert_on_valid_data_not_ready).
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * tkn, parent->MakeNode<Literal>(SourceInfo(), Value::Token()));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * cond, parent->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  XLS_ASSERT_OK(parent
                    ->MakeNode<Assert>(SourceInfo(), tkn, cond, "msg",
                                       std::nullopt, std::nullopt)
                    .status());

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("stage_0_idle"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest,
       ContainerWithLiveFlowControlRegKeepsStageIdleTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb("parent", p.get());
  sbb.AddClockPort("clk");
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * fc_reg,
      sbb.block()->AddRegister("p0_inputs_valid_reg", p->GetBitsType(1)));
  BValue one = sbb.Literal(UBits(1, 1));
  sbb.StartStage(one, one);
  sbb.EndStage(one, one, one);
  sbb.RegisterWrite(fc_reg, one);
  BValue p1_iv = sbb.RegisterRead(fc_reg);
  sbb.StartStage(p1_iv, one);
  sbb.EndStage(one, one, p1_iv);
  // Observable sink reading the flow-control valid register.
  sbb.OutputPort("obs", p1_iv);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("pipeline_idle"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest, UncontrolledStageReturnsError) {
  auto p = std::make_unique<Package>(TestName());
  ScheduledBlockBuilder sbb("parent", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * block, sbb.Build());
  // Add an uncontrolled stage via the non-virtual base method.
  static_cast<FunctionBase*>(block)->AddStage(Stage());
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst, InstantiateChild(block));
  ASSERT_NE(child_inst, nullptr);

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), Not(IsOk()));
}

TEST_F(IdleInsertionPassTest, BlockWithoutStagesIncludesChannelIoIdleTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  BValue in_vld = sbb.InputPort("in_vld", p->GetBitsType(1));
  sbb.OutputPort("in_rdy", sbb.Literal(UBits(1, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK(parent->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = "in",
                          .type = p->GetBitsType(32),
                          .direction = ChannelDirection::kReceive,
                          .channel_kind = ChannelKind::kStreaming,
                          .flop_kind = FlopKind::kNone,
                          .data_port = std::nullopt,
                          .valid_port = "in_vld",
                          .ready_port = "in_rdy"}));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));
  (void)in_vld;

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("__in_inactive"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest,
       FifoWithRegisterPopOutputsAndNoBypassAddsPendingPopIdleTerm) {
  for (bool register_pop : {false, true}) {
    for (bool bypass : {false, true}) {
      auto p = CreatePackage();
      ScheduledBlockBuilder sbb(TestName(), p.get());
      sbb.AddClockPort("clk");
      BValue rst = sbb.ResetPort("rst", ResetBehavior{});
      BValue push_vld = sbb.InputPort("push_vld", p->GetBitsType(1));
      BValue push_data = sbb.InputPort("push_data", p->GetBitsType(32));
      BValue pop_rdy = sbb.InputPort("pop_rdy", p->GetBitsType(1));
      XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * block, sbb.Build());
      XLS_ASSERT_OK_AND_ASSIGN(
          FifoInstantiation * fifo_inst,
          block->AddFifoInstantiation(
              "fifo_ch",
              FifoConfig(/*depth=*/2, /*bypass=*/bypass,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/register_pop),
              p->GetBitsType(32), "ch"));
      XLS_ASSERT_OK(block
                        ->MakeNode<InstantiationInput>(
                            SourceInfo(), rst.node(), fifo_inst,
                            FifoInstantiation::kResetPortName)
                        .status());
      XLS_ASSERT_OK(block
                        ->MakeNode<InstantiationInput>(
                            SourceInfo(), push_vld.node(), fifo_inst,
                            FifoInstantiation::kPushValidPortName)
                        .status());
      XLS_ASSERT_OK(block
                        ->MakeNode<InstantiationInput>(
                            SourceInfo(), push_data.node(), fifo_inst,
                            FifoInstantiation::kPushDataPortName)
                        .status());
      XLS_ASSERT_OK(block
                        ->MakeNode<InstantiationInput>(
                            SourceInfo(), pop_rdy.node(), fifo_inst,
                            FifoInstantiation::kPopReadyPortName)
                        .status());
      XLS_ASSERT_OK(block
                        ->MakeNode<InstantiationOutput>(
                            SourceInfo(), fifo_inst,
                            FifoInstantiation::kPushReadyPortName)
                        .status());
      XLS_ASSERT_OK(
          block
              ->MakeNode<InstantiationOutput>(
                  SourceInfo(), fifo_inst, FifoInstantiation::kPopValidPortName)
              .status());
      XLS_ASSERT_OK(
          block
              ->MakeNode<InstantiationOutput>(
                  SourceInfo(), fifo_inst, FifoInstantiation::kPopDataPortName)
              .status());
      XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                               InstantiateChild(block));

      BlockConversionPassOptions options;
      options.codegen_options.add_idle_output(true);
      EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

      const bool expect_pending_pop = register_pop && !bypass;
      if (expect_pending_pop) {
        EXPECT_EQ(block->GetRegisters().size(), 1);
        EXPECT_THAT(
            block->GetOutputPort("idle"),
            IsOkAndHolds(m::OutputPort(m::And(
                m::InstantiationOutput("idle", child_inst),
                AllOf(
                    m::Name("fifo_ch_idle"),
                    m::Or(m::Not(m::RegisterRead("fifo_ch_pending_pop")),
                          m::InstantiationOutput("pop_valid", fifo_inst)))))));
      } else {
        EXPECT_THAT(block->GetRegisters(), IsEmpty());
        EXPECT_THAT(block->GetOutputPort("idle"),
                    IsOkAndHolds(m::OutputPort(
                        m::InstantiationOutput("idle", child_inst))));
      }
    }
  }
}

TEST_F(IdleInsertionPassTest,
       ContainerWithStagedRegisterReadKeepsStageIdleTerms) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb("parent", p.get());
  sbb.AddClockPort("clk");
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg,
                           sbb.block()->AddRegister("r", p->GetBitsType(32)));
  BValue one = sbb.Literal(UBits(1, 1));
  // Stage 0 writes `r` (covering both pipeline registers and lowered state
  // where `cycle(Next) < cycle(StateRead)`).
  sbb.StartStage(one, one);
  BValue in_data = sbb.InputPort("in_data", p->GetBitsType(32));
  sbb.EndStage(one, one, one);
  sbb.RegisterWrite(reg, in_data);
  // Stage 1 reads `r`.
  sbb.StartStage(one, one);
  BValue reg_read = sbb.RegisterRead(reg);
  sbb.OutputPort("out", reg_read);
  sbb.EndStage(one, one, one);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           InstantiateChild(parent));

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(parent->GetOutputPort("idle"),
              IsOkAndHolds(m::OutputPort(
                  m::And(m::Name("pipeline_idle"),
                         m::InstantiationOutput("idle", child_inst)))));
}

TEST_F(IdleInsertionPassTest, BlockWithoutStagesCombinesInstantiatedIdle) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * parent, sbb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * child,
                           BuildSingleStageBlock("child", p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * child_inst,
                           parent->AddBlockInstantiation("child_inst", child));
  XLS_ASSERT_OK(
      parent->MakeNode<InstantiationOutput>(SourceInfo(), child_inst, "out")
          .status());

  BlockConversionPassOptions options;
  options.codegen_options.add_idle_output(true);
  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));

  EXPECT_THAT(
      parent->GetOutputPort("idle"),
      IsOkAndHolds(m::OutputPort(m::InstantiationOutput("idle", child_inst))));
}

}  // namespace
}  // namespace xls::codegen
