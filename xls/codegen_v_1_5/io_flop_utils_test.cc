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

#include "xls/codegen_v_1_5/io_flop_utils.h"

#include <cstdint>
#include <memory>
#include <optional>

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/codegen/ram_configuration.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc.h"

namespace m = ::xls::op_matchers;

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

namespace xls::codegen {
namespace {

class IoFlopUtilsTest : public IrTestBase {};

// Signals of a streaming receive endpoint `x` on a block whose consumers are
// the `y` (data) and `y_vld` (valid) output ports.
struct ReceiveEndpoint {
  Block* block;
  Node* data;
  Node* valid;
  Node* ready;
};

absl::StatusOr<ReceiveEndpoint> BuildReceiveBlock(Package* p) {
  BlockBuilder bb("receiver", p);
  bb.AddClockPort("clk");
  BValue data = bb.InputPort("x", p->GetBitsType(32));
  BValue valid = bb.InputPort("x_vld", p->GetBitsType(1));
  BValue ready = bb.OutputPort("x_rdy", bb.Literal(UBits(1, 1)));
  bb.OutputPort("y", data);
  bb.OutputPort("y_vld", valid);
  XLS_ASSIGN_OR_RETURN(Block * block, bb.Build());
  return ReceiveEndpoint{.block = block,
                         .data = data.node(),
                         .valid = valid.node(),
                         .ready = ready.node()};
}

// Signals of a streaming send endpoint `x` on a block that sends `d` with valid
// `v`, and whose `rdy_out` output port consumes the incoming ready signal.
struct SendEndpoint {
  Block* block;
  Node* data;
  Node* valid;
  Node* ready;
};

absl::StatusOr<SendEndpoint> BuildSendBlock(Package* p) {
  BlockBuilder bb("sender", p);
  bb.AddClockPort("clk");
  BValue data = bb.OutputPort("x", bb.InputPort("d", p->GetBitsType(32)));
  BValue valid = bb.OutputPort("x_vld", bb.InputPort("v", p->GetBitsType(1)));
  BValue ready = bb.InputPort("x_rdy", p->GetBitsType(1));
  bb.OutputPort("rdy_out", ready);
  XLS_ASSIGN_OR_RETURN(Block * block, bb.Build());
  return SendEndpoint{.block = block,
                      .data = data.node(),
                      .valid = valid.node(),
                      .ready = ready.node()};
}

TEST_F(IoFlopUtilsTest, GetRamChannelNames) {
  BlockConversionPassOptions options;
  EXPECT_THAT(GetRamChannelNames(options), IsEmpty());

  options.codegen_options.ram_configurations(
      {verilog::Ram1RWConfiguration("ram0", /*latency=*/1, "req0", "resp0",
                                    "wr_comp0"),
       verilog::Ram1R1WConfiguration("ram1", /*latency=*/1, "rd_req1",
                                     "rd_resp1", "wr_req1", "wr_comp1")});
  EXPECT_THAT(GetRamChannelNames(options),
              UnorderedElementsAre("req0", "resp0", "wr_comp0", "rd_req1",
                                   "rd_resp1", "wr_req1", "wr_comp1"));
}

TEST_F(IoFlopUtilsTest, ReceiveWithoutFlops) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      x.block, FlopKind::kNone, ChannelKind::kStreaming, "x", x.data, x.valid,
      x.ready, std::nullopt, BlockConversionPassOptions()));

  EXPECT_THAT(x.block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::InputPort("x"))));
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
}

TEST_F(IoFlopUtilsTest, ReceiveWithFlop) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      x.block, FlopKind::kFlop, ChannelKind::kStreaming, "x", x.data, x.valid,
      x.ready, std::nullopt, BlockConversionPassOptions()));

  EXPECT_THAT(x.block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::RegisterRead("__x_reg"))));
  EXPECT_THAT(x.block->GetOutputPort("y_vld"),
              IsOkAndHolds(m::OutputPort(m::RegisterRead("__x_valid_reg"))));
  EXPECT_THAT(x.ready,
              m::OutputPort(m::Or(m::Literal(1),
                                  m::Not(m::RegisterRead("__x_valid_reg")))));
}

TEST_F(IoFlopUtilsTest, ReceiveWithZeroLatencyBuffer) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      x.block, FlopKind::kZeroLatency, ChannelKind::kStreaming, "x", x.data,
      x.valid, x.ready, std::nullopt, BlockConversionPassOptions()));

  // Data passes through combinationally unless the skid register holds it.
  EXPECT_THAT(x.block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::Select(
                  m::RegisterRead("__x_valid_skid_reg"),
                  {m::InputPort("x"), m::RegisterRead("__x_skid_reg")}))));
  EXPECT_THAT(x.ready,
              m::OutputPort(m::Not(m::RegisterRead("__x_valid_skid_reg"))));
}

TEST_F(IoFlopUtilsTest, ReceiveWithSkidBuffer) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      x.block, FlopKind::kSkid, ChannelKind::kStreaming, "x", x.data, x.valid,
      x.ready, std::nullopt, BlockConversionPassOptions()));

  // A register feeding a zero-latency buffer.
  EXPECT_THAT(
      x.block->GetOutputPort("y"),
      IsOkAndHolds(m::OutputPort(m::Select(
          m::RegisterRead("__x_valid_skid_reg"),
          {m::RegisterRead("__x_reg"), m::RegisterRead("__x_skid_reg")}))));
}

TEST_F(IoFlopUtilsTest, ReceiveWithoutReadyUsesConsumerReady) {
  auto p = CreatePackage();
  BlockBuilder bb("receiver", p.get());
  bb.AddClockPort("clk");
  BValue data = bb.InputPort("x", p->GetBitsType(32));
  BValue valid = bb.InputPort("x_vld", p->GetBitsType(1));
  BValue commit = bb.InputPort("commit", p->GetBitsType(1));
  bb.OutputPort("y", data);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      block, FlopKind::kFlop, ChannelKind::kStreaming, "x", data.node(),
      valid.node(), /*ready=*/std::nullopt, /*consumer_ready=*/commit.node(),
      BlockConversionPassOptions()));

  // The flop drains when the receive commits.
  XLS_ASSERT_OK_AND_ASSIGN(Node * consumer_ready,
                           block->GetNode("x_consumer_ready"));
  EXPECT_THAT(consumer_ready,
              m::Identity(m::Or(m::InputPort("commit"),
                                m::Not(m::RegisterRead("__x_valid_reg")))));
  EXPECT_THAT(block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::RegisterRead("__x_reg"))));
}

TEST_F(IoFlopUtilsTest, SingleValueReceiveWithFlop) {
  auto p = CreatePackage();
  BlockBuilder bb("receiver", p.get());
  bb.AddClockPort("clk");
  BValue data = bb.InputPort("x", p->GetBitsType(32));
  bb.OutputPort("y", data);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());
  BlockConversionPassOptions options;
  options.codegen_options.flop_inputs(true).flop_single_value_channels(true);

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      block, FlopKind::kFlop, ChannelKind::kSingleValue, "x", data.node(),
      std::nullopt, std::nullopt, std::nullopt, options));

  EXPECT_THAT(block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::RegisterRead("__x_reg"))));
}

TEST_F(IoFlopUtilsTest, SendWithoutFlops) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForSend(x.block, FlopKind::kNone,
                                  ChannelKind::kStreaming, "x", x.data, x.valid,
                                  x.ready, BlockConversionPassOptions()));

  EXPECT_THAT(x.data, m::OutputPort(m::InputPort("d")));
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
}

TEST_F(IoFlopUtilsTest, SendWithFlop) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForSend(x.block, FlopKind::kFlop,
                                  ChannelKind::kStreaming, "x", x.data, x.valid,
                                  x.ready, BlockConversionPassOptions()));

  EXPECT_THAT(x.data, m::OutputPort(m::RegisterRead("__x_reg")));
  EXPECT_THAT(x.valid, m::OutputPort(m::RegisterRead("__x_valid_reg")));
  // Internal consumers of the ready signal see the flop's ready.
  EXPECT_THAT(
      x.block->GetOutputPort("rdy_out"),
      IsOkAndHolds(m::OutputPort(m::Identity(m::Or(
          m::InputPort("x_rdy"), m::Not(m::RegisterRead("__x_valid_reg")))))));
}

TEST_F(IoFlopUtilsTest, SendWithZeroLatencyBuffer) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForSend(x.block, FlopKind::kZeroLatency,
                                  ChannelKind::kStreaming, "x", x.data, x.valid,
                                  x.ready, BlockConversionPassOptions()));

  // Data passes through combinationally unless the skid register holds it.
  EXPECT_THAT(x.data,
              m::OutputPort(m::Select(
                  m::RegisterRead("__x_valid_skid_reg"),
                  {m::Name("__x_buf"), m::RegisterRead("__x_skid_reg")})));
}

TEST_F(IoFlopUtilsTest, SendWithSkidBuffer) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForSend(x.block, FlopKind::kSkid,
                                  ChannelKind::kStreaming, "x", x.data, x.valid,
                                  x.ready, BlockConversionPassOptions()));

  EXPECT_THAT(x.data,
              m::OutputPort(m::Select(m::RegisterRead("__x_valid_skid_reg"),
                                      {m::RegisterRead("__x_reg"),
                                       m::RegisterRead("__x_skid_reg")})));
}

TEST_F(IoFlopUtilsTest, SendWithoutReadyFlopsDataAndValid) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForSend(
      x.block, FlopKind::kFlop, ChannelKind::kStreaming, "x", x.data, x.valid,
      /*ready=*/std::nullopt, BlockConversionPassOptions()));

  EXPECT_THAT(x.data, m::OutputPort(m::RegisterRead("__x_reg")));
  EXPECT_THAT(x.valid, m::OutputPort(m::RegisterRead("__x_valid_reg")));
  EXPECT_THAT(x.block->GetOutputPort("rdy_out"),
              IsOkAndHolds(m::OutputPort(m::InputPort("x_rdy"))));
}

TEST_F(IoFlopUtilsTest, SendWithoutReadyZeroLatencyIsNoOp) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));
  const int64_t initial_node_count = x.block->node_count();

  XLS_ASSERT_OK(AddIOFlopsForSend(
      x.block, FlopKind::kZeroLatency, ChannelKind::kStreaming, "x", x.data,
      x.valid, /*ready=*/std::nullopt, BlockConversionPassOptions()));

  EXPECT_EQ(x.block->node_count(), initial_node_count);
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
  EXPECT_THAT(x.data, m::OutputPort(m::InputPort("d")));
  EXPECT_THAT(x.valid, m::OutputPort(m::InputPort("v")));
}

TEST_F(IoFlopUtilsTest, SendWithoutReadySkidDegradesToFlop) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForSend(
      x.block, FlopKind::kSkid, ChannelKind::kStreaming, "x", x.data, x.valid,
      /*ready=*/std::nullopt, BlockConversionPassOptions()));

  EXPECT_THAT(x.data, m::OutputPort(m::RegisterRead("__x_reg")));
  EXPECT_THAT(x.valid, m::OutputPort(m::RegisterRead("__x_valid_reg")));
  EXPECT_EQ(x.block->GetRegisters().size(), 2);
}

TEST_F(IoFlopUtilsTest, ReceiveWithoutReadyOrConsumerReadyZeroLatencyIsNoOp) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));
  const int64_t initial_node_count = x.block->node_count();

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      x.block, FlopKind::kZeroLatency, ChannelKind::kStreaming, "x", x.data,
      x.valid, /*ready=*/std::nullopt, /*consumer_ready=*/std::nullopt,
      BlockConversionPassOptions()));

  EXPECT_EQ(x.block->node_count(), initial_node_count);
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
  EXPECT_THAT(x.block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::InputPort("x"))));
  EXPECT_THAT(x.block->GetOutputPort("y_vld"),
              IsOkAndHolds(m::OutputPort(m::InputPort("x_vld"))));
}

TEST_F(IoFlopUtilsTest, ReceiveWithoutReadyOrConsumerReadySkidDegradesToFlop) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));

  XLS_ASSERT_OK(AddIOFlopsForReceive(
      x.block, FlopKind::kSkid, ChannelKind::kStreaming, "x", x.data, x.valid,
      /*ready=*/std::nullopt, /*consumer_ready=*/std::nullopt,
      BlockConversionPassOptions()));

  EXPECT_THAT(x.block->GetOutputPort("y"),
              IsOkAndHolds(m::OutputPort(m::RegisterRead("__x_reg"))));
  EXPECT_THAT(x.block->GetOutputPort("y_vld"),
              IsOkAndHolds(m::OutputPort(m::RegisterRead("__x_valid_reg"))));
  EXPECT_EQ(x.block->GetRegisters().size(), 2);
}

TEST_F(IoFlopUtilsTest, ReceiveWithNonUnaryReadyReturnsErrorWithoutMutation) {
  for (FlopKind flop_kind :
       {FlopKind::kFlop, FlopKind::kZeroLatency, FlopKind::kSkid}) {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(ReceiveEndpoint x, BuildReceiveBlock(p.get()));
    const int64_t initial_node_count = x.block->node_count();

    // `x.valid` is an InputPort (0 operands), so passing it as `ready` fails
    // operand-count validation before any block mutation.
    EXPECT_THAT(
        AddIOFlopsForReceive(x.block, flop_kind, ChannelKind::kStreaming, "x",
                             x.data, x.valid, /*ready=*/x.valid, std::nullopt,
                             BlockConversionPassOptions()),
        Not(IsOk()));

    EXPECT_EQ(x.block->node_count(), initial_node_count);
    EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
    EXPECT_THAT(x.block->GetOutputPort("y"),
                IsOkAndHolds(m::OutputPort(m::InputPort("x"))));
    EXPECT_THAT(x.block->GetOutputPort("y_vld"),
                IsOkAndHolds(m::OutputPort(m::InputPort("x_vld"))));
  }
}

TEST_F(IoFlopUtilsTest, SendWithNonUnaryDataReturnsErrorWithoutMutation) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));
  const int64_t initial_node_count = x.block->node_count();

  // `x.ready` is an InputPort (0 operands).
  EXPECT_THAT(AddIOFlopsForSend(x.block, FlopKind::kFlop,
                                ChannelKind::kStreaming, "x", /*data=*/x.ready,
                                x.valid, x.ready, BlockConversionPassOptions()),
              Not(IsOk()));

  EXPECT_EQ(x.block->node_count(), initial_node_count);
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
  EXPECT_THAT(x.data, m::OutputPort(m::InputPort("d")));
  EXPECT_THAT(x.valid, m::OutputPort(m::InputPort("v")));
}

TEST_F(IoFlopUtilsTest, SendWithNonUnaryValidReturnsErrorWithoutMutation) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));
  const int64_t initial_node_count = x.block->node_count();

  // `x.ready` is an InputPort (0 operands).
  EXPECT_THAT(AddIOFlopsForSend(x.block, FlopKind::kFlop,
                                ChannelKind::kStreaming, "x", x.data,
                                /*valid=*/x.ready, x.ready,
                                BlockConversionPassOptions()),
              Not(IsOk()));

  EXPECT_EQ(x.block->node_count(), initial_node_count);
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
  EXPECT_THAT(x.data, m::OutputPort(m::InputPort("d")));
  EXPECT_THAT(x.valid, m::OutputPort(m::InputPort("v")));
}

TEST_F(IoFlopUtilsTest, SendStreamingWithoutValidReturnsErrorWithoutMutation) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(SendEndpoint x, BuildSendBlock(p.get()));
  const int64_t initial_node_count = x.block->node_count();

  EXPECT_THAT(AddIOFlopsForSend(x.block, FlopKind::kFlop,
                                ChannelKind::kStreaming, "x", x.data,
                                /*valid=*/std::nullopt, x.ready,
                                BlockConversionPassOptions()),
              Not(IsOk()));

  EXPECT_EQ(x.block->node_count(), initial_node_count);
  EXPECT_THAT(x.data, m::OutputPort(m::InputPort("d")));
  EXPECT_THAT(x.block->GetRegisters(), IsEmpty());
}

TEST_F(IoFlopUtilsTest, SingleValueSendWithFlop) {
  auto p = CreatePackage();
  BlockBuilder bb("sender", p.get());
  bb.AddClockPort("clk");
  BValue data = bb.OutputPort("x", bb.InputPort("d", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());
  BlockConversionPassOptions options;
  options.codegen_options.flop_outputs(true).flop_single_value_channels(true);

  XLS_ASSERT_OK(AddIOFlopsForSend(block, FlopKind::kFlop,
                                  ChannelKind::kSingleValue, "x", data.node(),
                                  std::nullopt, std::nullopt, options));

  EXPECT_THAT(data.node(), m::OutputPort(m::RegisterRead("__x_reg")));
}

TEST_F(IoFlopUtilsTest, IsForwardedToProcInstantiation) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb_leaf(NewStyleProc(),
                               absl::StrCat(TestName(), "_leaf"),
                               /*token_name=*/"tkn", p.get());
  BReceiveChannel leaf_in = pb_leaf.AddInputChannel("in", p->GetBitsType(32));
  BSendChannel leaf_out = pb_leaf.AddOutputChannel("out", p->GetBitsType(32));
  pb_leaf.Send(leaf_out, pb_leaf.Receive(leaf_in));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, pb_leaf.Build());

  TokenlessProcBuilder pb_top(NewStyleProc(), TestName(), /*token_name=*/"tkn",
                              p.get());
  BReceiveChannel forwarded_in =
      pb_top.AddInputChannel("forwarded_in", p->GetBitsType(32));
  BSendChannel forwarded_out =
      pb_top.AddOutputChannel("forwarded_out", p->GetBitsType(32));
  BReceiveChannel local_in =
      pb_top.AddInputChannel("local_in", p->GetBitsType(32));
  BSendChannel local_out =
      pb_top.AddOutputChannel("local_out", p->GetBitsType(32));
  pb_top.Send(local_out, pb_top.Receive(local_in));
  pb_top.InstantiateProc("leaf_inst", leaf, {forwarded_in, forwarded_out});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb_top.Build());

  EXPECT_TRUE(
      IsForwardedToProcInstantiation(top, forwarded_in.channel_interface()));
  EXPECT_TRUE(
      IsForwardedToProcInstantiation(top, forwarded_out.channel_interface()));
  EXPECT_FALSE(
      IsForwardedToProcInstantiation(top, local_in.channel_interface()));
  EXPECT_FALSE(
      IsForwardedToProcInstantiation(top, local_out.channel_interface()));
  EXPECT_FALSE(
      IsForwardedToProcInstantiation(leaf, leaf_in.channel_interface()));
}

TEST_F(IoFlopUtilsTest, AddIOFlopsForChannelPortsMovesConsumersBehindFlop) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  bb.AddClockPort("clk");
  BValue data = bb.InputPort("x", p->GetBitsType(32));
  bb.InputPort("x_vld", p->GetBitsType(1));
  bb.OutputPort("x_rdy", bb.Literal(UBits(1, 1)));
  bb.OutputPort("y", data);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());
  ChannelPortMetadata metadata{.channel_name = "x",
                               .type = p->GetBitsType(32),
                               .direction = ChannelDirection::kReceive,
                               .channel_kind = ChannelKind::kStreaming,
                               .flop_kind = FlopKind::kFlop,
                               .data_port = "x",
                               .valid_port = "x_vld",
                               .ready_port = "x_rdy"};
  XLS_ASSERT_OK(block->AddChannelPortMetadata(metadata));

  XLS_ASSERT_OK(
      AddIOFlopsForChannelPorts(block, metadata, BlockConversionPassOptions()));

  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * y, block->GetOutputPort("y"));
  EXPECT_THAT(y, m::OutputPort("y", m::RegisterRead("__x_reg")));
  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * x_rdy, block->GetOutputPort("x_rdy"));
  EXPECT_THAT(
      x_rdy,
      m::OutputPort("x_rdy", m::Or(m::Literal(1),
                                   m::Not(m::RegisterRead("__x_valid_reg")))));
}

}  // namespace
}  // namespace xls::codegen
