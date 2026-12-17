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

#include "xls/codegen_v_1_5/proc_instantiation_lowering_pass.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/ram_configuration.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/block_conversion_utils.h"
#include "xls/codegen_v_1_5/channel_to_port_io_lowering_pass.h"
#include "xls/codegen_v_1_5/global_channel_block_stitching_pass.h"
#include "xls/codegen_v_1_5/scheduled_block_conversion_pass.h"
#include "xls/codegen_v_1_5/scheduling_pass.h"
#include "xls/codegen_v_1_5/state_to_register_io_lowering_pass.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc.h"
#include "xls/ir/proc_elaboration.h"
#include "xls/ir/verifier.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/scheduling_result.h"
#include "xls/tools/schedule.h"

namespace xls::codegen {
namespace {

namespace m = xls::op_matchers;

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

class ProcInstantiationLoweringPassTest : public IrTestBase {
 protected:
  void SetUp() override {
    p_ = CreatePackage();
    ran_pass_ = false;
  }

  void TearDown() override {
    if (!ran_pass_) {
      return;
    }

    for (const auto& [_, proc] :
         GetScheduledBlocksWithProcSources(p_.get(), /*new_style_only=*/true)) {
      EXPECT_THAT(proc->channels(), IsEmpty());
      EXPECT_THAT(proc->interface(), IsEmpty());
      EXPECT_THAT(proc->proc_instantiations(), IsEmpty());
    }
  }

  absl::StatusOr<BlockConversionPassOptions> CreateOptions(
      Package* p, int64_t pipeline_stages,
      ::xls::verilog::CodegenOptions codegen_options =
          ::xls::verilog::CodegenOptions().clock_name("clk").reset("rst", false,
                                                                   false,
                                                                   false)) {
    TestDelayEstimator delay_estimator;
    XLS_ASSIGN_OR_RETURN(SchedulingResult scheduling_result,
                         Schedule(p,
                                  SchedulingOptions()
                                      .opt_level(0)
                                      .pipeline_stages(pipeline_stages)
                                      .schedule_all_procs(true),
                                  &delay_estimator));

    return BlockConversionPassOptions{
        .codegen_options = std::move(codegen_options),
        .package_schedule = std::move(scheduling_result.package_schedule),
    };
  }

  absl::StatusOr<bool> Run(Package* p, int64_t pipeline_stages,
                           ::xls::verilog::CodegenOptions codegen_options =
                               ::xls::verilog::CodegenOptions()
                                   .clock_name("clk")
                                   .reset("rst", false, false, false)) {
    PassResults results;
    BlockConversionContext context;

    XLS_ASSIGN_OR_RETURN(
        BlockConversionPassOptions options,
        CreateOptions(p, pipeline_stages, std::move(codegen_options)));
    XLS_RETURN_IF_ERROR(
        SchedulingPass().Run(p, options, &results, context).status());

    XLS_RETURN_IF_ERROR(ScheduledBlockConversionPass()
                            .Run(p, options, &results, context)
                            .status());

    XLS_RETURN_IF_ERROR(StateToRegisterIoLoweringPass()
                            .Run(p, options, &results, context)
                            .status());

    XLS_RETURN_IF_ERROR(ChannelToPortIoLoweringPass()
                            .Run(p, options, &results, context)
                            .status());

    XLS_ASSIGN_OR_RETURN(bool result, ProcInstantiationLoweringPass().Run(
                                          p, options, &results, context));
    ran_pass_ = true;

    // In case of global channels, the package would not be valid if we were to
    // run channel lowering without block stitching.
    XLS_RETURN_IF_ERROR(GlobalChannelBlockStitchingPass()
                            .Run(p, options, &results, context)
                            .status());

    VLOG(5) << "IR after instantiation lowering: " << p_->DumpIr();
    return result;
  }

  std::unique_ptr<VerifiedPackage> p_;
  bool ran_pass_;
};

TEST_F(ProcInstantiationLoweringPassTest, NoProcs) {
  FunctionBuilder fb("f", p_.get());
  BValue a = fb.Param("a", p_->GetBitsType(32));
  BValue b = fb.Param("b", p_->GetBitsType(32));
  BValue c = fb.Param("c", p_->GetBitsType(32));
  BValue res = fb.UMul(c, fb.Add(a, b));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(res));
  XLS_ASSERT_OK(p_->SetTop(f));

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  EXPECT_FALSE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(block->GetInstantiations(), IsEmpty());
}

TEST_F(ProcInstantiationLoweringPassTest, ProcWithGlobalChannels) {
  p_->AcceptInvalid();
  Type* u32 = p_->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p_->CreateStreamingChannel("in_ch", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p_->CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", p_.get());
  BValue value = pb.Receive(in_ch);
  pb.Send(out_ch, value);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p_->SetTop(proc));

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  EXPECT_FALSE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(block->GetInstantiations(), IsEmpty());
}

TEST_F(ProcInstantiationLoweringPassTest, NoInstantiations) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                          p_.get());
  BReceiveChannel in_ch = pb.AddInputChannel("in_ch", p_->GetBitsType(32));
  BSendChannel out_ch = pb.AddOutputChannel("out_ch", p_->GetBitsType(32));
  BValue value = pb.Receive(in_ch);
  pb.Send(out_ch, value);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p_->SetTop(proc));

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  // In this scenario, all that changes is the removal of the channels from the
  // source proc.
  EXPECT_TRUE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(block->GetInstantiations(), IsEmpty());
}

TEST_F(ProcInstantiationLoweringPassTest, OneInstantiation) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel in_ch =
        pb_leaf.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch =
        pb_leaf.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_leaf.Send(out_ch, pb_leaf.Receive(in_ch));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_main(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                               p_.get());
  {
    ChannelConfig channel_config = ChannelConfig()
                                       .WithFifoConfig(FifoConfig(
                                           /*depth=*/1,
                                           /*bypass=*/false,
                                           /*register_push_outputs=*/true,
                                           /*register_pop_outputs=*/false))
                                       .WithInputFlopKind(FlopKind::kNone)
                                       .WithOutputFlopKind(FlopKind::kNone);

    BChannelWithInterfaces internal_ch_to_leaf = pb_main.AddChannel(
        "internal_ch_to_leaf", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});
    BChannelWithInterfaces internal_ch_from_leaf = pb_main.AddChannel(
        "internal_ch_from_leaf", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});
    BReceiveChannel in_ch =
        pb_main.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch =
        pb_main.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_main.Send(internal_ch_to_leaf.send_interface, pb_main.Receive(in_ch));
    pb_main.Send(out_ch,
                 pb_main.Receive(internal_ch_from_leaf.receive_interface));
    pb_main.InstantiateProc(leaf->name(), leaf,
                            {internal_ch_to_leaf.receive_interface,
                             internal_ch_from_leaf.send_interface});
  }

  XLS_ASSERT_OK_AND_ASSIGN(Proc * main, pb_main.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab_main,
                           ProcElaboration::Elaborate(main));

  XLS_ASSERT_OK(p_->SetTop(main));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  EXPECT_TRUE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(block->GetInstantiations(),
              UnorderedElementsAre(
                  m::Instantiation(HasSubstr("fifo_internal_ch_to_leaf"),
                                   InstantiationKind::kFifo),
                  m::Instantiation(HasSubstr("fifo_internal_ch_from_leaf"),
                                   InstantiationKind::kFifo),
                  m::Instantiation(HasSubstr(absl::StrCat(TestName(), "_leaf")),
                                   InstantiationKind::kBlock)));

  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * fifo_internal_ch_to_leaf,
                           block->GetInstantiation("fifo_internal_ch_to_leaf"));
  EXPECT_THAT(block->GetInstantiationInputs(fifo_internal_ch_to_leaf),
              UnorderedElementsAre(m::InstantiationInput(_, "rst"),
                                   m::InstantiationInput(_, "push_data"),
                                   m::InstantiationInput(_, "push_valid"),
                                   m::InstantiationInput(_, "pop_ready")));
  EXPECT_THAT(block->GetInstantiationOutputs(fifo_internal_ch_to_leaf),
              UnorderedElementsAre(m::InstantiationOutput("push_ready"),
                                   m::InstantiationOutput("pop_data"),
                                   m::InstantiationOutput("pop_valid")));

  XLS_ASSERT_OK_AND_ASSIGN(
      Instantiation * fifo_internal_ch_from_leaf,
      block->GetInstantiation("fifo_internal_ch_from_leaf"));
  EXPECT_THAT(block->GetInstantiationInputs(fifo_internal_ch_from_leaf),
              UnorderedElementsAre(m::InstantiationInput(_, "rst"),
                                   m::InstantiationInput(_, "push_data"),
                                   m::InstantiationInput(_, "push_valid"),
                                   m::InstantiationInput(_, "pop_ready")));
  EXPECT_THAT(block->GetInstantiationOutputs(fifo_internal_ch_from_leaf),
              UnorderedElementsAre(m::InstantiationOutput("push_ready"),
                                   m::InstantiationOutput("pop_data"),
                                   m::InstantiationOutput("pop_valid")));
}

TEST_F(ProcInstantiationLoweringPassTest, MultiInstantiation) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel in_ch =
        pb_leaf.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch =
        pb_leaf.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_leaf.Send(out_ch, pb_leaf.Receive(in_ch));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_main(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                               p_.get());
  {
    ChannelConfig channel_config = ChannelConfig()
                                       .WithFifoConfig(FifoConfig(
                                           /*depth=*/1,
                                           /*bypass=*/false,
                                           /*register_push_outputs=*/true,
                                           /*register_pop_outputs=*/false))
                                       .WithInputFlopKind(FlopKind::kNone)
                                       .WithOutputFlopKind(FlopKind::kNone);

    BChannelWithInterfaces internal_ch_to_leaf1 = pb_main.AddChannel(
        "internal_ch_to_leaf1", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});
    BChannelWithInterfaces internal_ch_from_leaf1 = pb_main.AddChannel(
        "internal_ch_from_leaf1", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});

    BChannelWithInterfaces internal_ch_to_leaf2 = pb_main.AddChannel(
        "internal_ch_to_leaf2", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});
    BChannelWithInterfaces internal_ch_from_leaf2 = pb_main.AddChannel(
        "internal_ch_from_leaf2", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});

    BReceiveChannel in_ch =
        pb_main.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch =
        pb_main.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_main.Send(internal_ch_to_leaf1.send_interface, pb_main.Receive(in_ch));
    pb_main.Send(internal_ch_to_leaf2.send_interface,
                 pb_main.Receive(internal_ch_from_leaf1.receive_interface));
    pb_main.Send(out_ch,
                 pb_main.Receive(internal_ch_from_leaf2.receive_interface));
    pb_main.InstantiateProc(absl::StrCat(leaf->name(), "1"), leaf,
                            {internal_ch_to_leaf1.receive_interface,
                             internal_ch_from_leaf1.send_interface});
    pb_main.InstantiateProc(absl::StrCat(leaf->name(), "2"), leaf,
                            {internal_ch_to_leaf2.receive_interface,
                             internal_ch_from_leaf2.send_interface});
  }

  XLS_ASSERT_OK_AND_ASSIGN(Proc * main, pb_main.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab_main,
                           ProcElaboration::Elaborate(main));

  XLS_ASSERT_OK(p_->SetTop(main));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/3));
  EXPECT_TRUE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(
      block->GetInstantiations(),
      UnorderedElementsAre(
          m::Instantiation(HasSubstr("fifo_internal_ch_to_leaf1"),
                           InstantiationKind::kFifo),
          m::Instantiation(HasSubstr("fifo_internal_ch_from_leaf1"),
                           InstantiationKind::kFifo),
          m::Instantiation(HasSubstr("fifo_internal_ch_to_leaf2"),
                           InstantiationKind::kFifo),
          m::Instantiation(HasSubstr("fifo_internal_ch_from_leaf2"),
                           InstantiationKind::kFifo),
          m::Instantiation(HasSubstr(absl::StrCat(TestName(), "_leaf1")),
                           InstantiationKind::kBlock),
          m::Instantiation(HasSubstr(absl::StrCat(TestName(), "_leaf2")),
                           InstantiationKind::kBlock)));

  for (int i = 1; i <= 2; i++) {
    XLS_ASSERT_OK_AND_ASSIGN(
        Instantiation * fifo_internal_ch_to_leaf,
        block->GetInstantiation(absl::StrCat("fifo_internal_ch_to_leaf", i)));
    EXPECT_THAT(block->GetInstantiationInputs(fifo_internal_ch_to_leaf),
                UnorderedElementsAre(m::InstantiationInput(_, "rst"),
                                     m::InstantiationInput(_, "push_data"),
                                     m::InstantiationInput(_, "push_valid"),
                                     m::InstantiationInput(_, "pop_ready")));
    EXPECT_THAT(block->GetInstantiationOutputs(fifo_internal_ch_to_leaf),
                UnorderedElementsAre(m::InstantiationOutput("push_ready"),
                                     m::InstantiationOutput("pop_data"),
                                     m::InstantiationOutput("pop_valid")));

    XLS_ASSERT_OK_AND_ASSIGN(
        Instantiation * fifo_internal_ch_from_leaf,
        block->GetInstantiation(absl::StrCat("fifo_internal_ch_from_leaf", i)));
    EXPECT_THAT(block->GetInstantiationInputs(fifo_internal_ch_from_leaf),
                UnorderedElementsAre(m::InstantiationInput(_, "rst"),
                                     m::InstantiationInput(_, "push_data"),
                                     m::InstantiationInput(_, "push_valid"),
                                     m::InstantiationInput(_, "pop_ready")));
    EXPECT_THAT(block->GetInstantiationOutputs(fifo_internal_ch_from_leaf),
                UnorderedElementsAre(m::InstantiationOutput("push_ready"),
                                     m::InstantiationOutput("pop_data"),
                                     m::InstantiationOutput("pop_valid")));
  }
}

TEST_F(ProcInstantiationLoweringPassTest,
       SingleValueOutputChannelInferfaceInLeaf) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel in_ch =
        pb_leaf.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch = pb_leaf.AddOutputChannel(
        "out_ch", p_->GetBitsType(32), ChannelKind::kSingleValue);
    pb_leaf.Send(out_ch, pb_leaf.Receive(in_ch));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_main(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                               p_.get());
  {
    ChannelConfig channel_config = ChannelConfig()
                                       .WithFifoConfig(FifoConfig(
                                           /*depth=*/1,
                                           /*bypass=*/false,
                                           /*register_push_outputs=*/true,
                                           /*register_pop_outputs=*/false))
                                       .WithInputFlopKind(FlopKind::kNone)
                                       .WithOutputFlopKind(FlopKind::kNone);

    BChannelWithInterfaces internal_ch_to_leaf = pb_main.AddChannel(
        "internal_ch_to_leaf", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});
    BReceiveChannel in_ch =
        pb_main.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch = pb_main.AddOutputChannel(
        "out_ch", p_->GetBitsType(32), ChannelKind::kSingleValue);
    pb_main.Send(internal_ch_to_leaf.send_interface, pb_main.Receive(in_ch));
    pb_main.InstantiateProc(leaf->name(), leaf,
                            {internal_ch_to_leaf.receive_interface, out_ch});
  }

  XLS_ASSERT_OK_AND_ASSIGN(Proc * main, pb_main.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab_main,
                           ProcElaboration::Elaborate(main));

  XLS_ASSERT_OK(p_->SetTop(main));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  EXPECT_TRUE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(block->GetInstantiations(),
              UnorderedElementsAre(
                  m::Instantiation(HasSubstr("fifo_internal_ch_to_leaf"),
                                   InstantiationKind::kFifo),
                  m::Instantiation(HasSubstr(absl::StrCat(TestName(), "_leaf")),
                                   InstantiationKind::kBlock)));

  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * fifo_internal_ch_to_leaf,
                           block->GetInstantiation("fifo_internal_ch_to_leaf"));
  EXPECT_THAT(block->GetInstantiationInputs(fifo_internal_ch_to_leaf),
              UnorderedElementsAre(m::InstantiationInput(_, "rst"),
                                   m::InstantiationInput(_, "push_data"),
                                   m::InstantiationInput(_, "push_valid"),
                                   m::InstantiationInput(_, "pop_ready")));
  EXPECT_THAT(block->GetInstantiationOutputs(fifo_internal_ch_to_leaf),
              UnorderedElementsAre(m::InstantiationOutput("push_ready"),
                                   m::InstantiationOutput("pop_data"),
                                   m::InstantiationOutput("pop_valid")));
}

TEST_F(ProcInstantiationLoweringPassTest,
       SingleValueInputChannelInferfaceInLeaf) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel in_ch = pb_leaf.AddInputChannel(
        "in_ch", p_->GetBitsType(32), ChannelKind::kSingleValue);
    BSendChannel out_ch =
        pb_leaf.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_leaf.Send(out_ch, pb_leaf.Receive(in_ch));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_main(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                               p_.get());
  {
    ChannelConfig channel_config = ChannelConfig()
                                       .WithFifoConfig(FifoConfig(
                                           /*depth=*/1,
                                           /*bypass=*/false,
                                           /*register_push_outputs=*/true,
                                           /*register_pop_outputs=*/false))
                                       .WithInputFlopKind(FlopKind::kNone)
                                       .WithOutputFlopKind(FlopKind::kNone);

    BChannelWithInterfaces internal_ch_from_leaf = pb_main.AddChannel(
        "internal_ch_from_leaf", p_->GetBitsType(32), ChannelKind::kStreaming,
        /*initial_values=*/{},
        ChannelOptions{.channel_config = channel_config});
    BReceiveChannel in_ch = pb_main.AddInputChannel(
        "in_ch", p_->GetBitsType(32), ChannelKind::kSingleValue);
    BSendChannel out_ch =
        pb_main.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_main.Send(out_ch,
                 pb_main.Receive(internal_ch_from_leaf.receive_interface));
    pb_main.InstantiateProc(leaf->name(), leaf,
                            {in_ch, internal_ch_from_leaf.send_interface});
  }

  XLS_ASSERT_OK_AND_ASSIGN(Proc * main, pb_main.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab_main,
                           ProcElaboration::Elaborate(main));

  XLS_ASSERT_OK(p_->SetTop(main));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  EXPECT_TRUE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p_->GetTopAsBlock());
  EXPECT_THAT(block->GetInstantiations(),
              UnorderedElementsAre(
                  m::Instantiation(HasSubstr("fifo_internal_ch_from_leaf"),
                                   InstantiationKind::kFifo),
                  m::Instantiation(HasSubstr(absl::StrCat(TestName(), "_leaf")),
                                   InstantiationKind::kBlock)));

  XLS_ASSERT_OK_AND_ASSIGN(
      Instantiation * fifo_internal_ch_from_leaf,
      block->GetInstantiation("fifo_internal_ch_from_leaf"));
  EXPECT_THAT(block->GetInstantiationInputs(fifo_internal_ch_from_leaf),
              UnorderedElementsAre(m::InstantiationInput(_, "rst"),
                                   m::InstantiationInput(_, "push_data"),
                                   m::InstantiationInput(_, "push_valid"),
                                   m::InstantiationInput(_, "pop_ready")));
  EXPECT_THAT(block->GetInstantiationOutputs(fifo_internal_ch_from_leaf),
              UnorderedElementsAre(m::InstantiationOutput("push_ready"),
                                   m::InstantiationOutput("pop_data"),
                                   m::InstantiationOutput("pop_valid")));
}

TEST_F(ProcInstantiationLoweringPassTest,
       ForwardedExternalPortsFloppedAtTopOnlyAndRespectExplicitNone) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel in_ch =
        pb_leaf.AddInputChannel("in_ch", p_->GetBitsType(32));
    BSendChannel out_ch =
        pb_leaf.AddOutputChannel("out_ch", p_->GetBitsType(32));
    pb_leaf.Send(out_ch, pb_leaf.Receive(in_ch));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_main(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                               p_.get());
  {
    ChannelConfig fifo_cfg = ChannelConfig().WithFifoConfig(FifoConfig(
        /*depth=*/1, /*bypass=*/false, /*register_push_outputs=*/true,
        /*register_pop_outputs=*/false));
    BChannelWithInterfaces mid_ch = pb_main.AddChannel(
        "mid_ch", p_->GetBitsType(32), ChannelKind::kStreaming, {},
        ChannelOptions{.channel_config = fifo_cfg});
    BReceiveChannel flopped_in =
        pb_main.AddInputChannel("flopped_in", p_->GetBitsType(32));
    BSendChannel unflopped_out =
        pb_main.AddOutputChannel("unflopped_out", p_->GetBitsType(32));
    unflopped_out.channel_interface()->SetFlopKind(FlopKind::kNone);

    pb_main.InstantiateProc("leaf0", leaf, {flopped_in, mid_ch.send_interface});
    pb_main.InstantiateProc("leaf1", leaf,
                            {mid_ch.receive_interface, unflopped_out});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * main, pb_main.Build());
  XLS_ASSERT_OK(p_->SetTop(main));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  ::xls::verilog::CodegenOptions codegen_options =
      ::xls::verilog::CodegenOptions()
          .clock_name("clk")
          .reset("rst", false, false, false)
          .flop_inputs(true)
          .flop_outputs(true);
  XLS_ASSERT_OK_AND_ASSIGN(
      bool changed, Run(p_.get(), /*pipeline_stages=*/2, codegen_options));
  EXPECT_TRUE(changed);

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p_->GetTopAsBlock());
  XLS_ASSERT_OK_AND_ASSIGN(Block * leaf_block,
                           p_->GetBlock(absl::StrCat(TestName(), "_leaf")));

  // Top forwarded input with unset flop_kind gets top-level I/O flops and wires
  // the post-flop register outputs to leaf0.
  EXPECT_THAT(top_block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__flopped_in_reg"))));
  EXPECT_THAT(top_block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__flopped_in_valid_reg"))));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * leaf0_inst,
                           top_block->GetInstantiation("leaf0"));
  EXPECT_THAT(top_block->GetInstantiationInputs(leaf0_inst),
              Contains(m::InstantiationInput(
                  m::RegisterRead(HasSubstr("__flopped_in_reg")), "in_ch")));
  EXPECT_THAT(
      top_block->GetInstantiationInputs(leaf0_inst),
      Contains(m::InstantiationInput(
          m::RegisterRead(HasSubstr("__flopped_in_valid_reg")), "in_ch_vld")));

  // Explicit FlopKind::kNone on unflopped_out suppresses the global
  // flop_outputs=true default.
  EXPECT_THAT(top_block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__unflopped_out")))));

  // Internal FIFO and child proc interfaces must NOT get spurious I/O flops.
  EXPECT_THAT(top_block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__mid_ch")))));
  EXPECT_THAT(leaf_block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__in_ch")))));
  EXPECT_THAT(leaf_block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__out_ch")))));
}

TEST_F(ProcInstantiationLoweringPassTest,
       MultiLevelForwardedPortsFloppedOnlyAtTop) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel leaf_in =
        pb_leaf.AddInputChannel("leaf_in", p_->GetBitsType(32));
    BSendChannel leaf_out =
        pb_leaf.AddOutputChannel("leaf_out", p_->GetBitsType(32));
    pb_leaf.Send(leaf_out, pb_leaf.Receive(leaf_in));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_mid(NewStyleProc(), absl::StrCat(TestName(), "_mid"),
                              /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel mid_in =
        pb_mid.AddInputChannel("mid_in", p_->GetBitsType(32));
    BSendChannel mid_out =
        pb_mid.AddOutputChannel("mid_out", p_->GetBitsType(32));
    pb_mid.InstantiateProc("leaf_inst", leaf, {mid_in, mid_out});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * mid, pb_mid.Build());

  TokenlessProcBuilder pb_top(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                              p_.get());
  {
    BReceiveChannel top_in =
        pb_top.AddInputChannel("top_in", p_->GetBitsType(32));
    BSendChannel top_out =
        pb_top.AddOutputChannel("top_out", p_->GetBitsType(32));
    pb_top.InstantiateProc("mid_inst", mid, {top_in, top_out});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());
  XLS_ASSERT_OK(p_->SetTop(top));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  EXPECT_THAT(Run(p_.get(), /*pipeline_stages=*/2,
                  ::xls::verilog::CodegenOptions()
                      .clock_name("clk")
                      .reset("rst", false, false, false)
                      .flop_inputs(true)
                      .flop_outputs(true)),
              IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p_->GetTopAsBlock());
  XLS_ASSERT_OK_AND_ASSIGN(Block * mid_block,
                           p_->GetBlock(absl::StrCat(TestName(), "_mid")));

  // The top boundary is flopped, and `mid_inst` is driven by the flop.
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * mid_inst,
                           top_block->GetInstantiation("mid_inst"));
  EXPECT_THAT(top_block->GetInstantiationInputs(mid_inst),
              Contains(m::InstantiationInput(m::RegisterRead("__top_in_reg"),
                                             "mid_in")));
  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * top_out,
                           top_block->GetOutputPort("top_out"));
  EXPECT_THAT(top_out,
              m::OutputPort("top_out", m::RegisterRead("__top_out_reg")));

  // The forwarded ports of the intermediate proc are not top-level ports, so
  // they get neither flops nor a flop kind in their metadata.
  EXPECT_THAT(mid_block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__mid_")))));
  EXPECT_THAT(
      mid_block->GetChannelPortMetadata("mid_in", ChannelDirection::kReceive),
      IsOkAndHolds(Field(&ChannelPortMetadata::flop_kind, FlopKind::kNone)));
  EXPECT_THAT(
      mid_block->GetChannelPortMetadata("mid_out", ChannelDirection::kSend),
      IsOkAndHolds(Field(&ChannelPortMetadata::flop_kind, FlopKind::kNone)));
}

TEST_F(ProcInstantiationLoweringPassTest,
       ForwardedSingleValuePortFollowsFlopSingleValueChannels) {
  for (bool flop_single_value_channels : {false, true}) {
    p_ = CreatePackage();
    TokenlessProcBuilder pb_leaf(NewStyleProc(),
                                 absl::StrCat(TestName(), "_leaf"),
                                 /*token_name=*/"tkn", p_.get());
    {
      BReceiveChannel leaf_cfg = pb_leaf.AddInputChannel(
          "leaf_cfg", p_->GetBitsType(32), ChannelKind::kSingleValue);
      BSendChannel leaf_out =
          pb_leaf.AddOutputChannel("leaf_out", p_->GetBitsType(32));
      pb_leaf.Send(leaf_out, pb_leaf.Receive(leaf_cfg));
    }
    XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

    TokenlessProcBuilder pb_top(NewStyleProc(), TestName(),
                                /*token_name=*/"tkn", p_.get());
    {
      BReceiveChannel cfg = pb_top.AddInputChannel("cfg", p_->GetBitsType(32),
                                                   ChannelKind::kSingleValue);
      BSendChannel out = pb_top.AddOutputChannel("out", p_->GetBitsType(32));
      pb_top.InstantiateProc("leaf_inst", leaf, {cfg, out});
    }
    XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());
    XLS_ASSERT_OK(p_->SetTop(top));
    XLS_ASSERT_OK(VerifyPackage(p_.get()));
    p_->AcceptInvalid();

    EXPECT_THAT(
        Run(p_.get(), /*pipeline_stages=*/1,
            ::xls::verilog::CodegenOptions()
                .clock_name("clk")
                .reset("rst", false, false, false)
                .flop_inputs(true)
                .flop_single_value_channels(flop_single_value_channels)),
        IsOkAndHolds(true));

    XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p_->GetTopAsBlock());
    XLS_ASSERT_OK_AND_ASSIGN(Instantiation * leaf_inst,
                             top_block->GetInstantiation("leaf_inst"));
    if (flop_single_value_channels) {
      EXPECT_THAT(top_block->GetInstantiationInputs(leaf_inst),
                  Contains(m::InstantiationInput(m::RegisterRead("__cfg_reg"),
                                                 "leaf_cfg")));
    } else {
      EXPECT_THAT(
          top_block->GetInstantiationInputs(leaf_inst),
          Contains(m::InstantiationInput(m::InputPort("cfg"), "leaf_cfg")));
    }
  }
}

TEST_F(ProcInstantiationLoweringPassTest,
       SingleValuePortUsedLocallyAndForwardedGetsOneFlop) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel leaf_cfg = pb_leaf.AddInputChannel(
        "leaf_cfg", p_->GetBitsType(32), ChannelKind::kSingleValue);
    BSendChannel leaf_out =
        pb_leaf.AddOutputChannel("leaf_out", p_->GetBitsType(32));
    pb_leaf.Send(leaf_out, pb_leaf.Receive(leaf_cfg));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_top(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                              p_.get());
  {
    BReceiveChannel cfg = pb_top.AddInputChannel("cfg", p_->GetBitsType(32),
                                                 ChannelKind::kSingleValue);
    BSendChannel local_out =
        pb_top.AddOutputChannel("local_out", p_->GetBitsType(32));
    BSendChannel leaf_out =
        pb_top.AddOutputChannel("leaf_out", p_->GetBitsType(32));
    pb_top.Send(local_out, pb_top.Receive(cfg));
    pb_top.InstantiateProc("leaf_inst", leaf, {cfg, leaf_out});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());
  XLS_ASSERT_OK(p_->SetTop(top));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  EXPECT_THAT(Run(p_.get(), /*pipeline_stages=*/1,
                  ::xls::verilog::CodegenOptions()
                      .clock_name("clk")
                      .reset("rst", false, false, false)
                      .flop_inputs(true)
                      .flop_single_value_channels(true)),
              IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p_->GetTopAsBlock());
  // Exactly one flop: the port feeds only its register, and both the local
  // logic and the instantiation read the register.
  XLS_ASSERT_OK_AND_ASSIGN(InputPort * cfg_port,
                           top_block->GetInputPort("cfg"));
  EXPECT_THAT(cfg_port->users(), ElementsAre(m::RegisterWrite("__cfg_reg")));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * leaf_inst,
                           top_block->GetInstantiation("leaf_inst"));
  EXPECT_THAT(top_block->GetInstantiationInputs(leaf_inst),
              Contains(m::InstantiationInput(m::RegisterRead("__cfg_reg"),
                                             "leaf_cfg")));
}

TEST_F(ProcInstantiationLoweringPassTest,
       StreamingPortUsedLocallyAndForwardedIsError) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel leaf_in =
        pb_leaf.AddInputChannel("leaf_in", p_->GetBitsType(32));
    BSendChannel leaf_out =
        pb_leaf.AddOutputChannel("leaf_out", p_->GetBitsType(32));
    pb_leaf.Send(leaf_out, pb_leaf.Receive(leaf_in));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_top(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                              p_.get());
  {
    BReceiveChannel in = pb_top.AddInputChannel("in", p_->GetBitsType(32));
    BSendChannel local_out =
        pb_top.AddOutputChannel("local_out", p_->GetBitsType(32));
    BSendChannel leaf_out =
        pb_top.AddOutputChannel("leaf_out", p_->GetBitsType(32));
    pb_top.Send(local_out, pb_top.Receive(in));
    pb_top.InstantiateProc("leaf_inst", leaf, {in, leaf_out});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());
  XLS_ASSERT_OK(p_->SetTop(top));
  p_->AcceptInvalid();

  EXPECT_THAT(Run(p_.get(), /*pipeline_stages=*/1),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("only single-value receive interfaces may "
                                 "be shared")));
}

TEST_F(ProcInstantiationLoweringPassTest,
       StreamingPortForwardedToTwoInstantiationsIsError) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel leaf_in =
        pb_leaf.AddInputChannel("leaf_in", p_->GetBitsType(32));
    BSendChannel leaf_out =
        pb_leaf.AddOutputChannel("leaf_out", p_->GetBitsType(32));
    pb_leaf.Send(leaf_out, pb_leaf.Receive(leaf_in));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_top(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                              p_.get());
  {
    BReceiveChannel in = pb_top.AddInputChannel("in", p_->GetBitsType(32));
    BSendChannel out0 = pb_top.AddOutputChannel("out0", p_->GetBitsType(32));
    BSendChannel out1 = pb_top.AddOutputChannel("out1", p_->GetBitsType(32));
    pb_top.InstantiateProc("leaf0", leaf, {in, out0});
    pb_top.InstantiateProc("leaf1", leaf, {in, out1});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());
  XLS_ASSERT_OK(p_->SetTop(top));
  p_->AcceptInvalid();

  EXPECT_THAT(Run(p_.get(), /*pipeline_stages=*/1),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("only single-value receive interfaces may "
                                 "be shared")));
}

TEST_F(ProcInstantiationLoweringPassTest, ForwardedRamChannelsAreNotFlopped) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel resp =
        pb_leaf.AddInputChannel("leaf_resp", p_->GetBitsType(32));
    BSendChannel req =
        pb_leaf.AddOutputChannel("leaf_req", p_->GetBitsType(32));
    pb_leaf.Send(req, pb_leaf.Receive(resp));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_top(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                              p_.get());
  {
    BReceiveChannel resp =
        pb_top.AddInputChannel("ram_resp", p_->GetBitsType(32));
    BSendChannel req = pb_top.AddOutputChannel("ram_req", p_->GetBitsType(32));
    pb_top.InstantiateProc("leaf_inst", leaf, {resp, req});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());
  XLS_ASSERT_OK(p_->SetTop(top));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  XLS_ASSERT_OK_AND_ASSIGN(::xls::verilog::RamConfiguration ram_config,
                           ::xls::verilog::ParseRamConfiguration(
                               "ram:1RW:ram_req:ram_resp:ram_wr_comp"));
  EXPECT_THAT(Run(p_.get(), /*pipeline_stages=*/1,
                  ::xls::verilog::CodegenOptions()
                      .clock_name("clk")
                      .reset("rst", false, false, false)
                      .flop_inputs(true)
                      .flop_outputs(true)
                      .ram_configurations({ram_config})),
              IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p_->GetTopAsBlock());
  EXPECT_THAT(top_block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__ram_")))));
  EXPECT_THAT(
      top_block->GetChannelPortMetadata("ram_resp", ChannelDirection::kReceive),
      IsOkAndHolds(Field(&ChannelPortMetadata::flop_kind, FlopKind::kNone)));
  EXPECT_THAT(
      top_block->GetChannelPortMetadata("ram_req", ChannelDirection::kSend),
      IsOkAndHolds(Field(&ChannelPortMetadata::flop_kind, FlopKind::kNone)));
}

TEST_F(ProcInstantiationLoweringPassTest, InternalSingleValueChannelFanOut) {
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p_.get());
  {
    BReceiveChannel cfg = pb_leaf.AddInputChannel("cfg", p_->GetBitsType(32),
                                                  ChannelKind::kSingleValue);
    BSendChannel out = pb_leaf.AddOutputChannel("out", p_->GetBitsType(32),
                                                ChannelKind::kSingleValue);
    pb_leaf.Send(out, pb_leaf.Receive(cfg));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_main(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                               p_.get());
  {
    BReceiveChannel ext_in = pb_main.AddInputChannel(
        "ext_in", p_->GetBitsType(32), ChannelKind::kSingleValue);
    BSendChannel out0 = pb_main.AddOutputChannel("out0", p_->GetBitsType(32),
                                                 ChannelKind::kSingleValue);
    BSendChannel out1 = pb_main.AddOutputChannel("out1", p_->GetBitsType(32),
                                                 ChannelKind::kSingleValue);
    BChannelWithInterfaces internal_sv = pb_main.AddChannel(
        "internal_sv", p_->GetBitsType(32), ChannelKind::kSingleValue);
    pb_main.Send(internal_sv.send_interface, pb_main.Receive(ext_in));
    pb_main.InstantiateProc("leaf0", leaf,
                            {internal_sv.receive_interface, out0});
    pb_main.InstantiateProc("leaf1", leaf,
                            {internal_sv.receive_interface, out1});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * main, pb_main.Build());
  XLS_ASSERT_OK(p_->SetTop(main));
  XLS_ASSERT_OK(VerifyPackage(p_.get()));
  p_->AcceptInvalid();

  XLS_ASSERT_OK_AND_ASSIGN(bool changed, Run(p_.get(), /*pipeline_stages=*/2));
  EXPECT_TRUE(changed);

  // The internal single-value channel is a zero-latency delay line which the
  // parent drives and both children read.
  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p_->GetTopAsBlock());
  EXPECT_THAT(
      top_block->GetInstantiations(),
      UnorderedElementsAre(m::Instantiation("leaf0", InstantiationKind::kBlock),
                           m::Instantiation("leaf1", InstantiationKind::kBlock),
                           m::Instantiation("delay_line_internal_sv",
                                            InstantiationKind::kDelayLine)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Instantiation * delay_line,
      top_block->GetInstantiation("delay_line_internal_sv"));
  EXPECT_THAT(top_block->GetInstantiationInputs(delay_line),
              UnorderedElementsAre(
                  m::InstantiationInput(_, "rst"),
                  m::InstantiationInput(
                      m::TupleIndex(m::Tuple(_, m::InputPort("ext_in")), 1),
                      "push_data")));
  for (std::string_view leaf_name : {"leaf0", "leaf1"}) {
    XLS_ASSERT_OK_AND_ASSIGN(Instantiation * leaf_inst,
                             top_block->GetInstantiation(leaf_name));
    EXPECT_THAT(top_block->GetInstantiationInputs(leaf_inst),
                Contains(m::InstantiationInput(
                    m::InstantiationOutput("pop_data"), "cfg")))
        << leaf_name;
  }
}

}  // namespace
}  // namespace xls::codegen
