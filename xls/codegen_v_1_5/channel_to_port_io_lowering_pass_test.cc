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

#include "xls/codegen_v_1_5/channel_to_port_io_lowering_pass.h"

#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "cppitertools/reversed.hpp"
#include "cppitertools/zip.hpp"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/ram_configuration.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/scheduled_block_conversion_pass.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/register.h"
#include "xls/ir/scheduled_builder.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {
namespace {

namespace m = ::xls::op_matchers;

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Contains;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

class ChannelToPortIoLoweringPassTest : public IrTestBase {
 protected:
  absl::StatusOr<bool> Run(
      Package* p,
      BlockConversionPassOptions options = BlockConversionPassOptions(),
      bool add_default_reset = true) {
    PassResults results;
    BlockConversionContext context;

    // Set default options if not provided
    if (!options.codegen_options.clock_name().has_value()) {
      options.codegen_options.clock_name("clk");
    }
    if (add_default_reset && !options.codegen_options.reset().has_value()) {
      options.codegen_options.reset("rst", false, false, false);
    }

    // 1. Convert scheduled_proc -> scheduled_block
    // We assume the input package has a scheduled proc as top.
    XLS_RETURN_IF_ERROR(ScheduledBlockConversionPass()
                            .Run(p, options, &results, context)
                            .status());

    // 2. Run the pass under test
    return ChannelToPortIoLoweringPass().Run(p, options, &results, context);
  }
};

TEST_F(ChannelToPortIoLoweringPassTest, LowerSingleInputChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetInputPort("a_in"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_in_vld"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_in_rdy"), IsOk());
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerSingleInputChannelValidData) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in =
      pb.AddInputChannel("a_in", p->GetBitsType(32), ChannelKind::kStreaming,
                         std::nullopt, FlowControl::kValidData);
  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetInputPort("a_in"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_in_vld"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_in_rdy"), Not(IsOk()));
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerSingleOutputChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetOutputPort("a_out"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_out_vld"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_out_rdy"), IsOk());
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerSingleOutputChannelValidData) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out =
      pb.AddOutputChannel("a_out", p->GetBitsType(32), ChannelKind::kStreaming,
                          std::nullopt, FlowControl::kValidData);
  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetOutputPort("a_out"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_out_vld"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_out_rdy"), Not(IsOk()));
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerInternalLoopbackChannelOldStyle) {
  auto p = std::make_unique<Package>("test");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * internal_ch,
      p->CreateStreamingChannel("internal_ch", ChannelOps::kSendReceive,
                                p->GetBitsType(32), {},
                                ChannelConfig()
                                    .WithFifoConfig(FifoConfig(
                                        /*depth=*/1,
                                        /*bypass=*/false,
                                        /*register_push_outputs=*/true,
                                        /*register_pop_outputs=*/false))
                                    .WithInputFlopKind(FlopKind::kNone)
                                    .WithOutputFlopKind(FlopKind::kNone)));
  ScheduledProcBuilder pb("test_main", p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(internal_ch, tkn, lit);
  pb.Receive(internal_ch, tkn);
  XLS_ASSERT_OK(pb.Build());

  ASSERT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Should NOT have ports for internal channel
  EXPECT_THAT(block->GetInputPort("internal_ch"), Not(IsOk()));
  EXPECT_THAT(block->GetOutputPort("internal_ch"), Not(IsOk()));

  // Should have FIFO instantiation
  EXPECT_THAT(block->nodes(), Contains(AnyOf(m::InstantiationInput(),
                                             m::InstantiationOutput())));
}

TEST_F(ChannelToPortIoLoweringPassTest, MultiOutputWithOneShotLogic) {
  // Two output channels, not mutually exclusive. Should generate one-shot logic
  // (already_done registers).
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel ch_a = pb.AddOutputChannel("ch_a", p->GetBitsType(32));
  BSendChannel ch_b = pb.AddOutputChannel("ch_b", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(ch_a, tkn, lit);
  pb.Send(ch_b, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Check for registers named something like "*already_done_reg"
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("already_done_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, NoOneShotLogicForSingleValueChannel) {
  // Three output channels, not mutually exclusive, one of them single-value.
  // Should generate one-shot logic (already_done registers) but only for the
  // streaming ones.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel ch_a = pb.AddOutputChannel("ch_a", p->GetBitsType(32));
  BSendChannel ch_b = pb.AddOutputChannel("ch_b", p->GetBitsType(32));

  BSendChannel ch_c = pb.AddOutputChannel("ch_c", p->GetBitsType(32),
                                          ChannelKind::kSingleValue);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(ch_a, tkn, lit);
  pb.Send(ch_b, tkn, lit);
  pb.Send(ch_c, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Check for registers named something like "*already_done_reg"
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("ch_a_already_done_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("ch_b_already_done_reg"))));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("ch_c_already_done_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       MutuallyExclusiveOutputsNoOneShotLogic) {
  // Two output channels, strictly mutually exclusive. Should NOT generate
  // one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel ch_in = pb.AddInputChannel("ch_in", p->GetBitsType(1));
  BSendChannel ch_a = pb.AddOutputChannel("ch_a", p->GetBitsType(32));
  BSendChannel ch_b = pb.AddOutputChannel("ch_b", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  BValue recv = pb.Receive(ch_in, tkn);
  BValue pred = pb.TupleIndex(recv, 1);
  BValue not_pred = pb.Not(pred);
  BValue recv_tkn = pb.TupleIndex(recv, 0);

  pb.SendIf(ch_a, recv_tkn, pred, lit);
  pb.SendIf(ch_b, recv_tkn, not_pred, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Check for registers named something like "*already_done_reg"
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       OneShotLogicForSendBeforeStallingStage) {
  // A single send, followed by a blocking receive in the next stage. While the
  // receive is stalled, the send's stage can't advance, even if the send has
  // completed; the send needs one-shot logic so it doesn't fire again.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel ch_out = pb.AddOutputChannel("ch_out", p->GetBitsType(32));
  BReceiveChannel ch_in = pb.AddInputChannel("ch_in", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue send = pb.Send(ch_out, tkn, pb.Literal(Value(UBits(123, 32))));
  pb.EndStage();
  pb.Receive(ch_in, send);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("ch_out_already_done_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       NoOneShotLogicForSendBeforeNonStallingStage) {
  // A single send, followed by a stage that can't stall; once the send
  // completes, its stage can always advance, so the send doesn't need one-shot
  // logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel ch_out = pb.AddOutputChannel("ch_out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  pb.Send(ch_out, tkn, pb.Literal(Value(UBits(123, 32))));
  pb.EndStage();
  pb.Literal(Value(UBits(456, 32)));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest, OneShotLogicRequiresReset) {
  // Two output channels, not mutually exclusive, in a block without a reset.
  // Without a reset, one-shot logic could silently drop a send after power-up,
  // so this is an error.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel ch_a = pb.AddOutputChannel("ch_a", p->GetBitsType(32));
  BSendChannel ch_b = pb.AddOutputChannel("ch_b", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(ch_a, tkn, lit);
  pb.Send(ch_b, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(
      Run(p.get(), BlockConversionPassOptions(),
          /*add_default_reset=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must have a reset signal for send one-shot logic")));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       OneShotLogicForNonBlockingReceiveInStageWithSend) {
  // A non-blocking receive in the same stage as a stalling send. While the send
  // is stalled, the stage is active and unable to advance; the non-blocking
  // receive needs one-shot logic so an empty receive does not flip to valid
  // mid-activation.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel ch_in = pb.AddInputChannel("ch_in", p->GetBitsType(32));
  BSendChannel ch_out = pb.AddOutputChannel("ch_out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.ReceiveNonBlocking(ch_in, tkn);
  BValue recv_tkn = pb.TupleIndex(recv, 0);
  BValue recv_data = pb.TupleIndex(recv, 1);
  pb.Send(ch_out, recv_tkn, recv_data);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       OneShotLogicForNonBlockingReceiveBeforeStallingStage) {
  // A non-blocking receive, followed by a blocking receive in the next stage.
  // While the later stage is stalled, the first stage can be active and unable
  // to advance; the non-blocking receive needs one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel ch_nb = pb.AddInputChannel("ch_nb", p->GetBitsType(32));
  BReceiveChannel ch_blk = pb.AddInputChannel("ch_blk", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue nb_recv = pb.ReceiveNonBlocking(ch_nb, tkn);
  BValue nb_tkn = pb.TupleIndex(nb_recv, 0);
  pb.EndStage();
  pb.Receive(ch_blk, nb_tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       NoOneShotLogicForNonBlockingReceiveBeforeNonStallingStage) {
  // A non-blocking receive in a stage with no stalling outputs, followed by a
  // stage with only a non-blocking receive (which can't stall); once active,
  // the first stage can always advance, so neither receive needs one-shot
  // logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel ch_nb0 = pb.AddInputChannel("ch_nb0", p->GetBitsType(32));
  BReceiveChannel ch_nb1 = pb.AddInputChannel("ch_nb1", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue nb_recv0 = pb.ReceiveNonBlocking(ch_nb0, tkn);
  BValue nb_tkn0 = pb.TupleIndex(nb_recv0, 0);
  pb.EndStage();
  pb.ReceiveNonBlocking(ch_nb1, nb_tkn0);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       OneShotLogicForNonBlockingReceiveRequiresReset) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel ch_in = pb.AddInputChannel("ch_in", p->GetBitsType(32));
  BSendChannel ch_out = pb.AddOutputChannel("ch_out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.ReceiveNonBlocking(ch_in, tkn);
  BValue recv_tkn = pb.TupleIndex(recv, 0);
  BValue recv_data = pb.TupleIndex(recv, 1);
  pb.Send(ch_out, recv_tkn, recv_data);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(
      Run(p.get(), BlockConversionPassOptions(),
          /*add_default_reset=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must have a reset signal for non-blocking receive "
                         "one-shot logic")));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SameStageMutuallyExclusiveNonBlockingReceiveAndSendSkipOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue nb_recv =
      pb.ReceiveIfNonBlocking(nb_in, pb.TupleIndex(sel_recv, 0), sel);
  pb.SendIf(out, pb.TupleIndex(nb_recv, 0), pb.Not(sel),
            pb.Literal(Value(UBits(10, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SameStageAsymmetricNonBlockingReceivesOnlyLatchCoFiringReceive) {
  // Two non-blocking receives in the same stage as a stallable send:
  // `nb_a` co-fires with `out` (both predicated on `!sel`) and is processed
  // first alphabetically; `nb_b` is mutually exclusive with `out` (`sel`) and
  // needs no one-shot latch.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_a = pb.AddInputChannel("nb_a", p->GetBitsType(32));
  BReceiveChannel nb_b = pb.AddInputChannel("nb_b", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue not_sel = pb.Not(sel);
  BValue recv_a = pb.ReceiveIfNonBlocking(nb_a, pb.TupleIndex(sel_recv, 0),
                                          not_sel, SourceInfo(), "nb_a_recv");
  BValue recv_b = pb.ReceiveIfNonBlocking(nb_b, pb.TupleIndex(recv_a, 0), sel,
                                          SourceInfo(), "nb_b_recv");
  pb.SendIf(out, pb.TupleIndex(recv_b, 0), not_sel, pb.TupleIndex(recv_a, 1));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(
      block->nodes(),
      Contains(m::RegisterRead(HasSubstr("nb_a_recv_not_latched_empty_reg"))));
  EXPECT_THAT(block->nodes(), Not(Contains(m::RegisterRead(HasSubstr(
                                  "nb_b_recv_not_latched_empty_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SameStageNonExclusiveNonBlockingReceiveAndSendAddOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel pred_in = pb.AddInputChannel("pred_in", p->GetBitsType(2));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue pred_recv = pb.Receive(pred_in, tkn);
  BValue preds = pb.TupleIndex(pred_recv, 1);
  BValue nb_recv = pb.ReceiveIfNonBlocking(nb_in, pb.TupleIndex(pred_recv, 0),
                                           pb.BitSlice(preds, 0, 1));
  pb.SendIf(out, pb.TupleIndex(nb_recv, 0), pb.BitSlice(preds, 1, 1),
            pb.TupleIndex(nb_recv, 1));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       MutuallyExclusiveNonBlockingReceiveBeforeStallingStageAddsOneShot) {
  // Stage 0's non-blocking receive is mutually exclusive with stage 0's send,
  // but stage 1 can stall on a blocking receive, so stage 0 can still stall
  // while the non-blocking receive is active.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BReceiveChannel blk_in = pb.AddInputChannel("blk_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue nb_recv =
      pb.ReceiveIfNonBlocking(nb_in, pb.TupleIndex(sel_recv, 0), sel);
  BValue s0 = pb.SendIf(out, pb.TupleIndex(nb_recv, 0), pb.Not(sel),
                        pb.Literal(Value(UBits(10, 32))));
  pb.EndStage();
  pb.Receive(blk_in, s0);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       NonBlockingReceiveWithSendPredicatedOnReceiveValidAddsOneShot) {
  // When `sel == 1` and `nb_in` is empty (`nb_valid == 0`), both the
  // non-blocking receive and the send predicated on `!nb_valid` are active in
  // the same cycle, so the receive must still latch empty.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue nb_recv =
      pb.ReceiveIfNonBlocking(nb_in, pb.TupleIndex(sel_recv, 0), sel);
  BValue nb_valid = pb.TupleIndex(nb_recv, 2);
  pb.SendIf(out, pb.TupleIndex(nb_recv, 0), pb.Not(nb_valid),
            pb.TupleIndex(nb_recv, 1));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       NonBlockingReceiveWithAlwaysFalseSendSkipsOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue always_false = pb.And(sel, pb.Not(sel));
  BValue nb_recv = pb.ReceiveNonBlocking(nb_in, pb.TupleIndex(sel_recv, 0));
  pb.SendIf(out, pb.TupleIndex(nb_recv, 0), always_false,
            pb.TupleIndex(nb_recv, 1));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       AlwaysFalseNonBlockingReceiveWithUnpredicatedSendSkipsOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue always_false = pb.And(sel, pb.Not(sel));
  BValue nb_recv =
      pb.ReceiveIfNonBlocking(nb_in, pb.TupleIndex(sel_recv, 0), always_false);
  pb.Send(out, pb.TupleIndex(nb_recv, 0), pb.TupleIndex(nb_recv, 1));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg")))));
}

TEST_F(
    ChannelToPortIoLoweringPassTest,
    MutuallyExclusiveNonBlockingReceiveWithPreexistingBackpressureAddsOneShot) {
  // Even when the non-blocking receive is mutually exclusive with the stage's
  // streaming send, a pre-existing non-trivial `active_outputs_ready` can still
  // stall the stage independently.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BReceiveChannel nb_in = pb.AddInputChannel("nb_in", p->GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue sel_recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(sel_recv, 1);
  BValue nb_recv =
      pb.ReceiveIfNonBlocking(nb_in, pb.TupleIndex(sel_recv, 0), sel);
  pb.SendIf(out, pb.TupleIndex(nb_recv, 0), pb.Not(sel),
            pb.Literal(Value(UBits(10, 32))));
  XLS_ASSERT_OK(pb.Build());

  PassResults results;
  BlockConversionContext context;
  BlockConversionPassOptions options;
  options.codegen_options.clock_name("clk");
  options.codegen_options.reset("rst", /*asynchronous=*/false,
                                /*active_low=*/false,
                                /*reset_data_path=*/false);
  XLS_ASSERT_OK(ScheduledBlockConversionPass()
                    .Run(p.get(), options, &results, context)
                    .status());

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  XLS_ASSERT_OK_AND_ASSIGN(
      InputPort * external_ready,
      block->AddInputPort("external_ready", p->GetBitsType(1)));
  XLS_ASSERT_OK(block->stages()[0].active_outputs_ready()->ReplaceUsesWith(
      external_ready));

  ASSERT_THAT(
      ChannelToPortIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("not_latched_empty_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerSingleValueInputChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in =
      pb.AddInputChannel("a_in", p->GetBitsType(32), ChannelKind::kSingleValue);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetInputPort("a_in"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_in_vld"), Not(IsOk()));
  EXPECT_THAT(block->GetOutputPort("a_in_rdy"), Not(IsOk()));
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerSingleValueOutputChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32),
                                           ChannelKind::kSingleValue);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetOutputPort("a_out"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_out_vld"), Not(IsOk()));
  EXPECT_THAT(block->GetInputPort("a_out_rdy"), Not(IsOk()));
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerMultipleSendsSameChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue lit1 = pb.Literal(Value(UBits(1, 32)));
  BValue lit2 = pb.Literal(Value(UBits(2, 32)));
  BValue p1 = pb.Literal(Value(UBits(1, 1)));
  BValue p2 = pb.Literal(Value(UBits(0, 1)));
  pb.SendIf(a_out, tkn, p1, lit1);
  pb.SendIf(a_out, tkn, p2, lit2);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Check that we have the ports.
  EXPECT_THAT(block->GetOutputPort("a_out"), IsOk());

  // Check that the data port is driven by a OneHotSelect (multiplexer)
  Node* data_port_driver =
      block->GetOutputPort("a_out").value()->output_source();
  EXPECT_THAT(data_port_driver, m::OneHotSelect());
}

TEST_F(ChannelToPortIoLoweringPassTest,
       LowerMultipleSendsSameChannelValidData) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out =
      pb.AddOutputChannel("a_out", p->GetBitsType(32), ChannelKind::kStreaming,
                          std::nullopt, FlowControl::kValidData);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit1 = pb.Literal(Value(UBits(1, 32)));
  BValue lit2 = pb.Literal(Value(UBits(2, 32)));
  BValue p1 = pb.Literal(Value(UBits(1, 1)));
  BValue p2 = pb.Literal(Value(UBits(0, 1)));
  pb.SendIf(a_out, tkn, p1, lit1);
  pb.SendIf(a_out, tkn, p2, lit2);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Check that we have the ports.
  EXPECT_THAT(block->GetOutputPort("a_out"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_out_vld"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_out_rdy"), Not(IsOk()));

  // Check that the data port is driven by a OneHotSelect (multiplexer)
  Node* data_port_driver =
      block->GetOutputPort("a_out").value()->output_source();
  EXPECT_THAT(data_port_driver, m::OneHotSelect());

  // Check that valid port is driven by OR of predicates
  Node* valid_port_driver =
      block->GetOutputPort("a_out_vld").value()->output_source();
  EXPECT_THAT(valid_port_driver, m::Or());
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerMultipleReceivesSameChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue p1 = pb.Literal(Value(UBits(1, 1)));
  BValue p2 = pb.Literal(Value(UBits(0, 1)));
  pb.ReceiveIf(a_in, tkn, p1);
  pb.ReceiveIf(a_in, tkn, p2);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetOutputPort("a_in_rdy"), IsOk());

  // Check that the ready port is driven by an OR of the individual receive
  // ready signals (which include predicates).
  Node* ready_port_driver =
      block->GetOutputPort("a_in_rdy").value()->output_source();
  // It should be an NaryOp(kOr) because we have multiple receives.
  EXPECT_THAT(ready_port_driver, m::Or());
}

TEST_F(ChannelToPortIoLoweringPassTest,
       LowerMultipleReceivesSameChannelValidData) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in =
      pb.AddInputChannel("a_in", p->GetBitsType(32), ChannelKind::kStreaming,
                         std::nullopt, FlowControl::kValidData);

  BValue tkn = pb.Literal(Value::Token());
  BValue p1 = pb.Literal(Value(UBits(1, 1)));
  BValue p2 = pb.Literal(Value(UBits(0, 1)));
  pb.ReceiveIf(a_in, tkn, p1);
  pb.ReceiveIf(a_in, tkn, p2);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->GetInputPort("a_in"), IsOk());
  EXPECT_THAT(block->GetInputPort("a_in_vld"), IsOk());
  EXPECT_THAT(block->GetOutputPort("a_in_rdy"), Not(IsOk()));
}

TEST_F(ChannelToPortIoLoweringPassTest, LowerInternalChannelNewStyle) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BChannelWithInterfaces internal_ch = pb.AddChannel(
      "internal_ch", p->GetBitsType(32), ChannelKind::kStreaming, {},
      ChannelConfig()
          .WithFifoConfig(FifoConfig(
              /*depth=*/1,
              /*bypass=*/false,
              /*register_push_outputs=*/true,
              /*register_pop_outputs=*/false))
          .WithInputFlopKind(FlopKind::kNone)
          .WithOutputFlopKind(FlopKind::kNone));

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  pb.Receive(internal_ch.receive_interface, tkn);
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(internal_ch.send_interface, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Should NOT have ports for internal channel
  EXPECT_THAT(block->GetInputPort("internal_ch"), Not(IsOk()));
  EXPECT_THAT(block->GetOutputPort("internal_ch"), Not(IsOk()));

  // Should have FIFO instantiation
  EXPECT_THAT(block->nodes(), Contains(AnyOf(m::InstantiationInput(),
                                             m::InstantiationOutput())));
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingInputFlop) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  a_in.channel_interface()->SetFlopKind(FlopKind::kFlop);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_valid_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingInputFlopValidData) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in =
      pb.AddInputChannel("a_in", p->GetBitsType(32), ChannelKind::kStreaming,
                         std::nullopt, FlowControl::kValidData);
  a_in.channel_interface()->SetFlopKind(FlopKind::kFlop);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Find the register writes
  RegisterWrite* data_write = nullptr;
  RegisterWrite* valid_write = nullptr;
  for (Node* node : block->nodes()) {
    if (node->Is<RegisterWrite>()) {
      RegisterWrite* w = node->As<RegisterWrite>();
      if (w->GetRegister()->name() == "__a_in_reg") {
        data_write = w;
      } else if (w->GetRegister()->name() == "__a_in_valid_reg") {
        valid_write = w;
      }
    }
  }
  ASSERT_NE(data_write, nullptr);
  ASSERT_NE(valid_write, nullptr);

  ASSERT_TRUE(valid_write->load_enable().has_value());
  EXPECT_THAT(*valid_write->load_enable(), m::Or());

  // Data register should be enabled by the input valid signal
  ASSERT_TRUE(data_write->load_enable().has_value());
  EXPECT_THAT(*data_write->load_enable(), m::And());
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingInputZeroLatency) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  a_in.channel_interface()->SetFlopKind(FlopKind::kZeroLatency);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_skid_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_valid_skid_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingInputSkid) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  a_in.channel_interface()->SetFlopKind(FlopKind::kSkid);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Expect skid registers
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_skid_reg"))));
  // Expect pipeline registers
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingOutputFlop) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));
  a_out.channel_interface()->SetFlopKind(FlopKind::kFlop);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_valid_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingOutputFlopValidData) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out =
      pb.AddOutputChannel("a_out", p->GetBitsType(32), ChannelKind::kStreaming,
                          std::nullopt, FlowControl::kValidData);
  a_out.channel_interface()->SetFlopKind(FlopKind::kFlop);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Find the register writes
  RegisterWrite* data_write = nullptr;
  RegisterWrite* valid_write = nullptr;
  for (Node* node : block->nodes()) {
    if (node->Is<RegisterWrite>()) {
      RegisterWrite* w = node->As<RegisterWrite>();
      if (w->GetRegister()->name() == "__a_out_reg") {
        data_write = w;
      } else if (w->GetRegister()->name() == "__a_out_valid_reg") {
        valid_write = w;
      }
    }
  }
  ASSERT_NE(data_write, nullptr);
  ASSERT_NE(valid_write, nullptr);

  EXPECT_FALSE(valid_write->load_enable().has_value());
  EXPECT_TRUE(data_write->load_enable().has_value());
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingOutputSkid) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));
  a_out.channel_interface()->SetFlopKind(FlopKind::kSkid);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_skid_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, SingleValueInputFlop) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in =
      pb.AddInputChannel("a_in", p->GetBitsType(32), ChannelKind::kSingleValue);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_single_value_channels(true);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, SingleValueOutputFlop) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32),
                                           ChannelKind::kSingleValue);

  BValue tkn = pb.Literal(Value::Token());
  BValue lit = pb.Literal(Value(UBits(123, 32)));
  pb.Send(a_out, tkn, lit);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_outputs(true);
  options.codegen_options.flop_single_value_channels(true);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_reg"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, GateRecvsWithPredicate) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  BValue pred = pb.Literal(Value(UBits(1, 1)));
  pb.ReceiveIf(a_in, tkn, pred);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(true);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(
      block->nodes(),
      Contains(m::Select(m::Literal(1),
                         /*cases=*/{m::Literal(0), m::InputPort("a_in")})));
}

TEST_F(ChannelToPortIoLoweringPassTest, GateRecvsNonBlocking) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  pb.ReceiveNonBlocking(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(true);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(
      block->nodes(),
      Contains(m::Select(m::InputPort("a_in_vld"),
                         /*cases=*/{m::Literal(0), m::InputPort("a_in")})));
}

TEST_F(ChannelToPortIoLoweringPassTest, GateRecvsNonBlockingWithPredicate) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  BValue pred = pb.Literal(Value(UBits(1, 1)));
  pb.ReceiveIfNonBlocking(a_in, tkn, pred);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(true);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(
      block->nodes(),
      Contains(m::Select(m::And(m::Literal(1), m::InputPort("a_in_vld")),
                         /*cases=*/{m::Literal(0), m::InputPort("a_in")})));
}

TEST_F(ChannelToPortIoLoweringPassTest, GateRecvsBlockingNoPredicate) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(true);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(), Contains(m::Tuple(m::Literal(Value::Token()),
                                                m::InputPort("a_in"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, NoGateRecvsWithPredicate) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  BValue pred = pb.Literal(Value(UBits(1, 1)));
  pb.ReceiveIf(a_in, tkn, pred);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(false);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(), Contains(m::Tuple(m::Literal(Value::Token()),
                                                m::InputPort("a_in"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, NoGateRecvsNonBlocking) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  pb.ReceiveNonBlocking(a_in, tkn);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(false);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(), Contains(m::Tuple(m::Literal(Value::Token()),
                                                m::InputPort("a_in"),
                                                m::InputPort("a_in_vld"))));
}

TEST_F(ChannelToPortIoLoweringPassTest, NoGateRecvsNonBlockingWithPredicate) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BValue tkn = pb.Literal(Value::Token());
  BValue pred = pb.Literal(Value(UBits(1, 1)));
  pb.ReceiveIfNonBlocking(a_in, tkn, pred);
  XLS_ASSERT_OK(pb.Build());

  BlockConversionPassOptions options;
  options.codegen_options.gate_recvs(false);

  EXPECT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(
      block->nodes(),
      Contains(m::Tuple(m::Literal(Value::Token()), m::InputPort("a_in"),
                        m::And(m::InputPort("a_in_vld"), m::Literal(1)))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       LowerThreeSendsSameChannelSelectorOrdering) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel p1_ch = pb.AddInputChannel("p1_ch", p->GetBitsType(1));
  BReceiveChannel p2_ch = pb.AddInputChannel("p2_ch", p->GetBitsType(1));
  BReceiveChannel p3_ch = pb.AddInputChannel("p3_ch", p->GetBitsType(1));
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue p1_recv = pb.Receive(p1_ch, tkn);
  BValue p2_recv = pb.Receive(p2_ch, tkn);
  BValue p3_recv = pb.Receive(p3_ch, tkn);
  BValue p1 = pb.TupleIndex(p1_recv, 1);
  BValue p2 = pb.TupleIndex(p2_recv, 1);
  BValue p3 = pb.TupleIndex(p3_recv, 1);
  BValue lit1 = pb.Literal(Value(UBits(1, 32)));
  BValue lit2 = pb.Literal(Value(UBits(2, 32)));
  BValue lit3 = pb.Literal(Value(UBits(3, 32)));
  pb.SendIf(a_out, tkn, p1, lit1);
  pb.SendIf(a_out, tkn, p2, lit2);
  pb.SendIf(a_out, tkn, p3, lit3);
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Check that we have the ports.
  EXPECT_THAT(block->GetOutputPort("a_out"), IsOk());

  // Check that the data port is driven by a OneHotSelect (multiplexer), where
  // the selector is a concat of the three predicates such that, read in
  // LSB-to-MSB order, they match the three cases.
  Node* output_port_data =
      block->GetOutputPort("a_out").value()->output_source();
  ASSERT_THAT(output_port_data, m::OneHotSelect());
  OneHotSelect* output_data_ohs = output_port_data->As<OneHotSelect>();
  ASSERT_THAT(output_data_ohs->selector(), m::Concat());
  absl::Span<Node* const> predicate_bits =
      output_data_ohs->selector()->As<Concat>()->operands();
  absl::Span<Node* const> cases = output_port_data->As<OneHotSelect>()->cases();
  ASSERT_THAT(cases, SizeIs(predicate_bits.size()));
  auto predicated_cases_it = iter::zip(iter::reversed(predicate_bits), cases);
  std::vector<std::tuple<Node*, Node*>> predicated_cases(
      predicated_cases_it.begin(), predicated_cases_it.end());
  EXPECT_THAT(
      predicated_cases,
      UnorderedElementsAre(
          FieldsAre(
              m::And(_, _,
                     m::TupleIndex(m::Tuple(_, m::InputPort("p1_ch")), 1)),
              m::Literal(1)),
          FieldsAre(
              m::And(_, _,
                     m::TupleIndex(m::Tuple(_, m::InputPort("p2_ch")), 1)),
              m::Literal(2)),
          FieldsAre(
              m::And(_, _,
                     m::TupleIndex(m::Tuple(_, m::InputPort("p3_ch")), 1)),
              m::Literal(3))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       MultiStageSingleSendPerStageSkipsOneShotOnFinalStage) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel out0 = pb.AddOutputChannel("out0", p->GetBitsType(32));
  BSendChannel out1 = pb.AddOutputChannel("out1", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue s0 = pb.Send(out0, tkn, pb.Literal(Value(UBits(10, 32))));
  pb.EndStage();
  pb.Send(out1, s0, pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // Stage 0 send needs one-shot logic because stage 1 can stall on out1_rdy,
  // while stage 1 send is alone in the final stage and needs no one-shot flop.
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out0_already_done_reg"))));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("out1_already_done_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SameStageMutuallyExclusiveStreamingSendsSkipOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BSendChannel out0 = pb.AddOutputChannel("out0", p->GetBitsType(32));
  BSendChannel out1 = pb.AddOutputChannel("out1", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(recv, 1);
  BValue s0 = pb.SendIf(out0, pb.TupleIndex(recv, 0), sel,
                        pb.Literal(Value(UBits(10, 32))));
  pb.SendIf(out1, s0, pb.Not(sel), pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SameStageNonExclusiveStreamingSendsAddOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel pred_in = pb.AddInputChannel("pred_in", p->GetBitsType(2));
  BSendChannel out0 = pb.AddOutputChannel("out0", p->GetBitsType(32));
  BSendChannel out1 = pb.AddOutputChannel("out1", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(pred_in, tkn);
  BValue preds = pb.TupleIndex(recv, 1);
  BValue s0 = pb.SendIf(out0, pb.TupleIndex(recv, 0), pb.BitSlice(preds, 0, 1),
                        pb.Literal(Value(UBits(10, 32))));
  pb.SendIf(out1, s0, pb.BitSlice(preds, 1, 1),
            pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out0_already_done"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out1_already_done"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SameChannelMultipleSendsInStageSkipOneShot) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(recv, 1);
  BValue s0 = pb.SendIf(out, pb.TupleIndex(recv, 0), sel,
                        pb.Literal(Value(UBits(10, 32))));
  pb.SendIf(out, s0, pb.Not(sel), pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       ReadyValidAndValidDataCoSendOnlyAddsOneShotOnValidDataChannel) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel rv_out = pb.AddOutputChannel("rv_out", p->GetBitsType(32));
  BSendChannel vd_out = pb.AddOutputChannel("vd_out", p->GetBitsType(32));
  vd_out.channel_interface()->SetFlowControl(FlowControl::kValidData);

  BValue tkn = pb.Literal(Value::Token());
  BValue s0 = pb.Send(rv_out, tkn, pb.Literal(Value(UBits(10, 32))));
  pb.Send(vd_out, s0, pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  // vd_out has no ready signal so it cannot stall rv_out, whereas rv_out can
  // stall the stage after vd_out has already pulsed valid.
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("rv_out_already_done")))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("vd_out_already_done"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       AsymmetricMutexSubsetOnlyAddsOneShotToCoFiringChannels) {
  // Three ready/valid channels A, B, C in one stage where A -> !B && A -> !C,
  // while B and C can co-fire: A fires solo and needs no one-shot logic, while
  // B and C both need one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(2));
  BSendChannel out_a = pb.AddOutputChannel("out_a", p->GetBitsType(32));
  BSendChannel out_b = pb.AddOutputChannel("out_b", p->GetBitsType(32));
  BSendChannel out_c = pb.AddOutputChannel("out_c", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(recv, 1);
  BValue pred_a = pb.Eq(sel, pb.Literal(Value(UBits(0, 2))));
  BValue pred_b = pb.Ne(sel, pb.Literal(Value(UBits(0, 2))));
  BValue pred_c = pb.Eq(sel, pb.Literal(Value(UBits(1, 2))));

  BValue s0 = pb.SendIf(out_a, pb.TupleIndex(recv, 0), pred_a,
                        pb.Literal(Value(UBits(10, 32))));
  BValue s1 = pb.SendIf(out_b, s0, pred_b, pb.Literal(Value(UBits(20, 32))));
  pb.SendIf(out_c, s1, pred_c, pb.Literal(Value(UBits(30, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("out_a_already_done")))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out_b_already_done"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out_c_already_done"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       IndependentValidOnlyCoFireSubsetSkipsOneShotOnSoloReadyValidChannels) {
  // Subset {rv_a (ready/valid), vd_b (valid-only)} co-fires when sel == 1, and
  // rv_c (ready/valid) fires when sel == 0: rv_a never co-fires with any other
  // stallable channel (vd_b cannot stall, rv_c is mutually exclusive), so only
  // vd_b needs one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BSendChannel rv_a = pb.AddOutputChannel("rv_a", p->GetBitsType(32));
  BSendChannel vd_b = pb.AddOutputChannel("vd_b", p->GetBitsType(32));
  vd_b.channel_interface()->SetFlowControl(FlowControl::kValidData);
  BSendChannel rv_c = pb.AddOutputChannel("rv_c", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(recv, 1);

  BValue s0 = pb.SendIf(rv_a, pb.TupleIndex(recv, 0), sel,
                        pb.Literal(Value(UBits(10, 32))));
  BValue s1 = pb.SendIf(vd_b, s0, sel, pb.Literal(Value(UBits(20, 32))));
  pb.SendIf(rv_c, s1, pb.Not(sel), pb.Literal(Value(UBits(30, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("rv_a_already_done")))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("vd_b_already_done"))));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("rv_c_already_done")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       LiteralAlwaysFalsePredicatedSendSkipsOneShotWithUnpredicatedSend) {
  // Literal always-false SendIf alongside an unpredicated Send: neither channel
  // can stall while the other completes, so neither needs one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel out_a = pb.AddOutputChannel("out_a", p->GetBitsType(32));
  BSendChannel out_b = pb.AddOutputChannel("out_b", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue s0 = pb.Send(out_a, tkn, pb.Literal(Value(UBits(10, 32))));
  pb.SendIf(out_b, s0, pb.Literal(Value(UBits(0, 1))),
            pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       BddProvenAlwaysFalsePredicatedSendSkipsOneShotWithUnpredicatedSend) {
  // Non-literal BDD-proven always-false predicate (`sel && !sel`) alongside an
  // unpredicated Send: neither channel needs one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BSendChannel out_a = pb.AddOutputChannel("out_a", p->GetBitsType(32));
  BSendChannel out_b = pb.AddOutputChannel("out_b", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(recv, 1);
  BValue always_false = pb.And(sel, pb.Not(sel));
  BValue s0 =
      pb.Send(out_a, pb.TupleIndex(recv, 0), pb.Literal(Value(UBits(10, 32))));
  pb.SendIf(out_b, s0, always_false, pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done")))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SatisfiablePredicatedSendTriggersOneShotWithUnpredicatedSend) {
  // Positive control: satisfiable predicated SendIf alongside an unpredicated
  // Send can co-fire when `sel == 1`, so both channels need one-shot logic.
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel sel_in = pb.AddInputChannel("sel_in", p->GetBitsType(1));
  BSendChannel out_a = pb.AddOutputChannel("out_a", p->GetBitsType(32));
  BSendChannel out_b = pb.AddOutputChannel("out_b", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(sel_in, tkn);
  BValue sel = pb.TupleIndex(recv, 1);
  BValue s0 =
      pb.Send(out_a, pb.TupleIndex(recv, 0), pb.Literal(Value(UBits(10, 32))));
  pb.SendIf(out_b, s0, sel, pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  EXPECT_THAT(Run(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out_a_already_done"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("out_b_already_done"))));
}

TEST_F(ChannelToPortIoLoweringPassTest,
       ValidlessStreamingOutputSkipsOneShotWithStallableCoSend) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BSendChannel rv_out = pb.AddOutputChannel("rv_out", p->GetBitsType(32));
  BSendChannel no_fc_out = pb.AddOutputChannel(
      "no_fc_out", p->GetBitsType(32), ChannelKind::kStreaming, std::nullopt,
      FlowControl::kNone);

  BValue tkn = pb.Literal(Value::Token());
  BValue s0 = pb.Send(rv_out, tkn, pb.Literal(Value(UBits(10, 32))));
  pb.Send(no_fc_out, s0, pb.Literal(Value(UBits(20, 32))));
  XLS_ASSERT_OK(pb.Build());

  PassResults results;
  BlockConversionContext context;
  BlockConversionPassOptions options;
  options.codegen_options.clock_name("clk");
  options.codegen_options.reset("rst", /*asynchronous=*/false,
                                /*active_low=*/false,
                                /*reset_data_path=*/false);
  XLS_ASSERT_OK(ScheduledBlockConversionPass()
                    .Run(p.get(), options, &results, context)
                    .status());

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * placeholder_data,
      block->MakeNode<xls::Literal>(SourceInfo(), Value(UBits(0, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * data_port,
                           block->AddOutputPort("no_fc_out", placeholder_data));
  XLS_ASSERT_OK(block->AddChannelPortMetadata(ChannelPortMetadata{
      .channel_name = "no_fc_out",
      .type = p->GetBitsType(32),
      .direction = ChannelDirection::kSend,
      .channel_kind = ChannelKind::kStreaming,
      .flop_kind = FlopKind::kNone,
      .data_port = data_port->GetName(),
      .valid_port = std::nullopt,
      .ready_port = std::nullopt,
  }));

  ASSERT_THAT(
      ChannelToPortIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("already_done")))));
}

void ExpectRegisterReset(Block* block, std::string_view reg_name,
                         bool expect_reset) {
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg, block->GetRegister(reg_name));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * reg_write,
                           block->GetUniqueRegisterWrite(reg));
  if (expect_reset) {
    EXPECT_TRUE(reg->reset_value().has_value()) << reg_name;
    EXPECT_EQ(reg_write->reset(), block->GetResetPort()) << reg_name;
  } else {
    EXPECT_FALSE(reg->reset_value().has_value()) << reg_name;
    EXPECT_FALSE(reg_write->reset().has_value()) << reg_name;
  }
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingIoFlopsRespectResetDataPath) {
  for (FlopKind flop_kind :
       {FlopKind::kFlop, FlopKind::kZeroLatency, FlopKind::kSkid}) {
    for (bool reset_data_path : {false, true}) {
      auto p = std::make_unique<Package>("test");
      ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
      BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
      BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));
      a_in.channel_interface()->SetFlopKind(flop_kind);
      a_out.channel_interface()->SetFlopKind(flop_kind);

      BValue tkn = pb.Literal(Value::Token());
      BValue recv = pb.Receive(a_in, tkn);
      pb.Send(a_out, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1));
      XLS_ASSERT_OK(pb.Build());

      BlockConversionPassOptions options;
      options.codegen_options.reset("rst", /*asynchronous=*/false,
                                    /*active_low=*/false,
                                    /*reset_data_path=*/reset_data_path);

      ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
      XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));
      XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

      if (flop_kind == FlopKind::kFlop || flop_kind == FlopKind::kSkid) {
        ExpectRegisterReset(block, "__a_in_reg", reset_data_path);
        ExpectRegisterReset(block, "__a_out_reg", reset_data_path);
        ExpectRegisterReset(block, "__a_in_valid_reg", /*expect_reset=*/true);
        ExpectRegisterReset(block, "__a_out_valid_reg", /*expect_reset=*/true);
      }
      if (flop_kind == FlopKind::kZeroLatency || flop_kind == FlopKind::kSkid) {
        ExpectRegisterReset(block, "__a_in_skid_reg", reset_data_path);
        ExpectRegisterReset(block, "__a_out_skid_reg", reset_data_path);
        ExpectRegisterReset(block, "__a_in_valid_skid_reg",
                            /*expect_reset=*/true);
        ExpectRegisterReset(block, "__a_out_valid_skid_reg",
                            /*expect_reset=*/true);
      }
    }
  }
}

TEST_F(ChannelToPortIoLoweringPassTest, StreamingIoFlopsWithoutResetPort) {
  for (FlopKind flop_kind :
       {FlopKind::kFlop, FlopKind::kZeroLatency, FlopKind::kSkid}) {
    auto p = std::make_unique<Package>("test");
    ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
    BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
    BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));
    a_in.channel_interface()->SetFlopKind(flop_kind);
    a_out.channel_interface()->SetFlopKind(flop_kind);

    BValue tkn = pb.Literal(Value::Token());
    BValue recv = pb.Receive(a_in, tkn);
    pb.Send(a_out, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1));
    XLS_ASSERT_OK(pb.Build());

    ASSERT_THAT(Run(p.get(), BlockConversionPassOptions(),
                    /*add_default_reset=*/false),
                IsOkAndHolds(true));
    XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

    for (Register* reg : block->GetRegisters()) {
      ExpectRegisterReset(block, reg->name(), /*expect_reset=*/false);
    }
  }
}

TEST_F(ChannelToPortIoLoweringPassTest,
       SingleValueIoFlopsRespectResetDataPath) {
  for (bool reset_data_path : {false, true}) {
    auto p = std::make_unique<Package>("test");
    ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
    BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32),
                                              ChannelKind::kSingleValue);
    BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32),
                                             ChannelKind::kSingleValue);

    BValue tkn = pb.Literal(Value::Token());
    BValue recv = pb.Receive(a_in, tkn);
    pb.Send(a_out, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
    XLS_ASSERT_OK(p->SetTop(proc));

    BlockConversionPassOptions options;
    options.codegen_options.flop_inputs(true);
    options.codegen_options.flop_outputs(true);
    options.codegen_options.flop_single_value_channels(true);
    options.codegen_options.reset("rst", /*asynchronous=*/false,
                                  /*active_low=*/false,
                                  /*reset_data_path=*/reset_data_path);

    ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
    XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

    ExpectRegisterReset(block, "__a_in_reg", reset_data_path);
    ExpectRegisterReset(block, "__a_out_reg", reset_data_path);
  }
}

TEST_F(ChannelToPortIoLoweringPassTest,
       IoFlopsWithoutBlockResetPortIgnoreResetDataPathOption) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel stream_in =
      pb.AddInputChannel("stream_in", p->GetBitsType(32));
  BReceiveChannel sv_in = pb.AddInputChannel("sv_in", p->GetBitsType(32),
                                             ChannelKind::kSingleValue);
  BSendChannel stream_out =
      pb.AddOutputChannel("stream_out", p->GetBitsType(32));
  BSendChannel sv_out = pb.AddOutputChannel("sv_out", p->GetBitsType(32),
                                            ChannelKind::kSingleValue);
  stream_in.channel_interface()->SetFlopKind(FlopKind::kSkid);
  stream_out.channel_interface()->SetFlopKind(FlopKind::kSkid);

  BValue tkn = pb.Literal(Value::Token());
  BValue recv_stream = pb.Receive(stream_in, tkn);
  BValue recv_sv = pb.Receive(sv_in, pb.TupleIndex(recv_stream, 0));
  BValue send_stream = pb.Send(stream_out, pb.TupleIndex(recv_sv, 0),
                               pb.TupleIndex(recv_stream, 1));
  pb.Send(sv_out, send_stream, pb.TupleIndex(recv_sv, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  PassResults results;
  BlockConversionContext context;
  BlockConversionPassOptions no_reset_options;
  no_reset_options.codegen_options.clock_name("clk");
  XLS_ASSERT_OK(ScheduledBlockConversionPass()
                    .Run(p.get(), no_reset_options, &results, context)
                    .status());

  BlockConversionPassOptions lowering_options = no_reset_options;
  lowering_options.codegen_options.flop_inputs(true);
  lowering_options.codegen_options.flop_outputs(true);
  lowering_options.codegen_options.flop_single_value_channels(true);
  lowering_options.codegen_options.reset("rst", /*asynchronous=*/false,
                                         /*active_low=*/false,
                                         /*reset_data_path=*/true);

  ASSERT_THAT(ChannelToPortIoLoweringPass().Run(p.get(), lowering_options,
                                                &results, context),
              IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));
  ASSERT_FALSE(block->GetResetPort().has_value());

  for (Register* reg : block->GetRegisters()) {
    ExpectRegisterReset(block, reg->name(), /*expect_reset=*/false);
  }
}

TEST_F(ChannelToPortIoLoweringPassTest,
       UnsetFlopKindInheritsCodegenOptionsForTopBoundaryPorts) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(32));
  BSendChannel a_out = pb.AddOutputChannel("a_out", p->GetBitsType(32));
  ASSERT_EQ(a_in.channel_interface()->flop_kind(), std::nullopt);
  ASSERT_EQ(a_out.channel_interface()->flop_kind(), std::nullopt);

  BValue tkn = pb.Literal(Value::Token());
  BValue recv = pb.Receive(a_in, tkn);
  pb.Send(a_out, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_inputs_kind(
      verilog::CodegenOptions::IOKind::kZeroLatencyBuffer);
  options.codegen_options.flop_outputs(true);
  options.codegen_options.flop_outputs_kind(
      verilog::CodegenOptions::IOKind::kSkidBuffer);

  ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_in_skid_reg"))));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__a_in_reg")))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__a_out_skid_reg"))));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata in_meta,
      block->GetChannelPortMetadata("a_in", ChannelDirection::kReceive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata out_meta,
      block->GetChannelPortMetadata("a_out", ChannelDirection::kSend));
  EXPECT_EQ(in_meta.flop_kind, FlopKind::kZeroLatency);
  EXPECT_EQ(out_meta.flop_kind, FlopKind::kSkid);
}

TEST_F(ChannelToPortIoLoweringPassTest,
       ExplicitFlopKindNoneOverridesCodegenOptions) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel unflopped_in =
      pb.AddInputChannel("unflopped_in", p->GetBitsType(32));
  BReceiveChannel default_in =
      pb.AddInputChannel("default_in", p->GetBitsType(32));
  BSendChannel unflopped_out =
      pb.AddOutputChannel("unflopped_out", p->GetBitsType(32));
  BSendChannel default_out =
      pb.AddOutputChannel("default_out", p->GetBitsType(32));

  unflopped_in.channel_interface()->SetFlopKind(FlopKind::kNone);
  unflopped_out.channel_interface()->SetFlopKind(FlopKind::kNone);

  BValue tkn = pb.Literal(Value::Token());
  BValue r0 = pb.Receive(unflopped_in, tkn);
  BValue r1 = pb.Receive(default_in, pb.TupleIndex(r0, 0));
  BValue s0 =
      pb.Send(unflopped_out, pb.TupleIndex(r1, 0), pb.TupleIndex(r0, 1));
  pb.Send(default_out, s0, pb.TupleIndex(r1, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_outputs(true);

  ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__unflopped_in_reg")))));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("__unflopped_in_valid_reg")))));
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__unflopped_out_reg")))));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("__unflopped_out_valid_reg")))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__default_in_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__default_out_reg"))));

  XLS_ASSERT_OK_AND_ASSIGN(ChannelPortMetadata unflopped_in_meta,
                           block->GetChannelPortMetadata(
                               "unflopped_in", ChannelDirection::kReceive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata unflopped_out_meta,
      block->GetChannelPortMetadata("unflopped_out", ChannelDirection::kSend));
  EXPECT_EQ(unflopped_in_meta.flop_kind, FlopKind::kNone);
  EXPECT_EQ(unflopped_out_meta.flop_kind, FlopKind::kNone);
}

TEST_F(ChannelToPortIoLoweringPassTest,
       InternalFifoConnectorDoesNotInheritGlobalFlopOptions) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel ext_in = pb.AddInputChannel("ext_in", p->GetBitsType(32));
  BSendChannel ext_out = pb.AddOutputChannel("ext_out", p->GetBitsType(32));
  BChannelWithInterfaces internal_ch = pb.AddChannel(
      "internal_ch", p->GetBitsType(32), ChannelKind::kStreaming, {},
      ChannelConfig().WithFifoConfig(FifoConfig(
          /*depth=*/1, /*bypass=*/false, /*register_push_outputs=*/true,
          /*register_pop_outputs=*/false)));

  BValue tkn = pb.Literal(Value::Token());
  BValue r_ext = pb.Receive(ext_in, tkn);
  BValue r_int = pb.Receive(internal_ch.receive_interface, tkn);
  pb.Send(internal_ch.send_interface, pb.TupleIndex(r_ext, 0),
          pb.TupleIndex(r_ext, 1));
  pb.Send(ext_out, pb.TupleIndex(r_int, 0), pb.TupleIndex(r_int, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_outputs(true);

  ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  // External boundary ports get I/O flops.
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__ext_in_reg"))));
  EXPECT_THAT(block->nodes(),
              Contains(m::RegisterRead(HasSubstr("__ext_out_reg"))));
  // Internal FIFO connectors must NOT get spurious I/O flops.
  EXPECT_THAT(block->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("__internal_ch_reg")))));
  EXPECT_THAT(
      block->nodes(),
      Not(Contains(m::RegisterRead(HasSubstr("__internal_ch_valid_reg")))));
}

TEST_F(ChannelToPortIoLoweringPassTest, UnusedTopInterfaceRecordsFlopKindNone) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel used_in = pb.AddInputChannel("used_in", p->GetBitsType(32));
  pb.AddInputChannel("unused_in", p->GetBitsType(32));
  pb.AddOutputChannel("unused_out", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(used_in, tkn);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_outputs(true);

  ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata used_in_meta,
      block->GetChannelPortMetadata("used_in", ChannelDirection::kReceive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata unused_in_meta,
      block->GetChannelPortMetadata("unused_in", ChannelDirection::kReceive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata unused_out_meta,
      block->GetChannelPortMetadata("unused_out", ChannelDirection::kSend));
  EXPECT_EQ(used_in_meta.flop_kind, FlopKind::kFlop);
  EXPECT_EQ(unused_in_meta.flop_kind, FlopKind::kNone);
  EXPECT_EQ(unused_out_meta.flop_kind, FlopKind::kNone);
}

TEST_F(ChannelToPortIoLoweringPassTest,
       UnusedTopInterfaceWithExplicitFlopKindRecordsFlopKindNone) {
  auto p = std::make_unique<Package>("test");
  ScheduledProcBuilder pb(NewStyleProc(), "test_main", p.get());
  BReceiveChannel used_in = pb.AddInputChannel("used_in", p->GetBitsType(32));
  BReceiveChannel unused_in =
      pb.AddInputChannel("unused_in", p->GetBitsType(32));
  BSendChannel unused_out =
      pb.AddOutputChannel("unused_out", p->GetBitsType(32));
  unused_in.channel_interface()->SetFlopKind(FlopKind::kSkid);
  unused_out.channel_interface()->SetFlopKind(FlopKind::kSkid);

  BValue tkn = pb.Literal(Value::Token());
  pb.Receive(used_in, tkn);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_outputs(true);

  ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata unused_in_meta,
      block->GetChannelPortMetadata("unused_in", ChannelDirection::kReceive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata unused_out_meta,
      block->GetChannelPortMetadata("unused_out", ChannelDirection::kSend));
  EXPECT_EQ(unused_in_meta.flop_kind, FlopKind::kNone);
  EXPECT_EQ(unused_out_meta.flop_kind, FlopKind::kNone);
}

TEST_F(ChannelToPortIoLoweringPassTest,
       GlobalRamChannelMetadataRecordsFlopKindNone) {
  auto p = std::make_unique<Package>("test");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ram_req,
      p->CreateStreamingChannel("ram_req", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ram_resp,
      p->CreateStreamingChannel("ram_resp", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ram_wr_comp,
      p->CreateStreamingChannel("ram_wr_comp", ChannelOps::kReceiveOnly,
                                p->GetTupleType({})));

  ScheduledProcBuilder pb("test_main", p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue r = pb.Receive(ram_resp, tkn);
  BValue wc = pb.Receive(ram_wr_comp, pb.TupleIndex(r, 0));
  pb.Send(ram_req, pb.TupleIndex(wc, 0), pb.TupleIndex(r, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true);
  options.codegen_options.flop_outputs(true);
  options.codegen_options.ram_configurations({verilog::Ram1RWConfiguration(
      "ram", /*latency=*/1, "ram_req", "ram_resp", "ram_wr_comp")});

  ASSERT_THAT(Run(p.get(), options), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("test_main"));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata req_meta,
      block->GetChannelPortMetadata("ram_req", ChannelDirection::kSend));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata resp_meta,
      block->GetChannelPortMetadata("ram_resp", ChannelDirection::kReceive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata wr_comp_meta,
      block->GetChannelPortMetadata("ram_wr_comp", ChannelDirection::kReceive));
  EXPECT_EQ(req_meta.flop_kind, FlopKind::kNone);
  EXPECT_EQ(resp_meta.flop_kind, FlopKind::kNone);
  EXPECT_EQ(wr_comp_meta.flop_kind, FlopKind::kNone);
}

}  // namespace
}  // namespace xls::codegen
