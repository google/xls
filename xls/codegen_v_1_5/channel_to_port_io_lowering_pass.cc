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

#include <compare>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/optimization.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/container/linked_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "cppitertools/zip.hpp"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/conversion_utils.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/io_flop_utils.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/function_base.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/bdd_query_engine.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/stateless_query_engine.h"
#include "xls/passes/union_query_engine.h"
#include "xls/public/function_builder.h"

namespace xls::codegen {

namespace {

using DirectedChannelRef = std::pair<ChannelRef, ChannelDirection>;

enum class ConnectionKind { kInternal, kExternal };

struct Connector {
 public:
  ChannelDirection direction;
  ConnectionKind kind;

  Node* data;
  std::optional<Node*> valid;
  std::optional<Node*> ready;

  // If present, this is a connector where the output is committed at a specific
  // time. (Usually used for Sends)
  std::optional<Node*> commit;

  bool is_one_shot = false;

  // Used only for one-shot connections.
  std::optional<std::pair<Node*, /*operand_no=*/int64_t>> incoming_valid;
  std::optional<Node*> ready_port;

  absl::Status MakeOneShot(Node* new_outgoing_valid,
                           std::optional<Node*> visible_ready,
                           std::pair<Node*, int64_t> incoming_valid_operand);

  // Replaces the value driving the data/ready/valid port with the given
  // node.
  absl::Status ReplaceDataSignal(Node* value) const;
  absl::Status ReplaceValidSignal(Node* value) const;
  absl::Status ReplaceReadySignal(Node* value) const;

  // Returns the value driving the data/ready/valid port.
  Node* DataSignal() const;
  std::optional<Node*> ValidSignal() const;
  std::optional<Node*> ReadySignal() const;
};

struct DirectedNameLessThan {
  bool operator()(DirectedChannelRef a, DirectedChannelRef b) const {
    auto cmp = ChannelRefName(a.first) <=> ChannelRefName(b.first);
    if (cmp == std::strong_ordering::equal) {
      return a.second < b.second;
    }
    return cmp == std::strong_ordering::less;
  }
};

absl::StatusOr<Connector> MakeConnector(const ChannelPortMetadata& metadata,
                                        Block* block) {
  XLS_ASSIGN_OR_RETURN(Node * data, block->GetPortNode(*metadata.data_port));
  std::optional<Node*> valid;
  std::optional<Node*> ready;
  if (metadata.valid_port.has_value()) {
    XLS_ASSIGN_OR_RETURN(valid, block->GetPortNode(*metadata.valid_port));
  }
  if (metadata.ready_port.has_value()) {
    XLS_ASSIGN_OR_RETURN(ready, block->GetPortNode(*metadata.ready_port));
  }
  return Connector{
      .direction = metadata.direction,
      .kind = ConnectionKind::kExternal,
      .data = data,
      .valid = valid,
      .ready = ready,
  };
}

struct ConnectorPair {
  Connector input;
  Connector output;
};

Node* Connector::DataSignal() const {
  CHECK_EQ(direction, ChannelDirection::kSend);
  if (data->Is<OutputPort>()) {
    return data->As<OutputPort>()->output_source();
  }
  CHECK(data->Is<InstantiationInput>());
  return data->As<InstantiationInput>()->data();
}

absl::Status Connector::ReplaceDataSignal(Node* value) const {
  XLS_RET_CHECK_EQ(direction, ChannelDirection::kSend);
  if (data->Is<OutputPort>()) {
    return data->ReplaceOperandNumber(OutputPort::kOperandOperand, value);
  }
  XLS_RET_CHECK(data->Is<InstantiationInput>());
  return data->ReplaceOperandNumber(InstantiationInput::kDataOperand, value);
}

std::optional<Node*> Connector::ValidSignal() const {
  CHECK_EQ(direction, ChannelDirection::kSend);
  if (incoming_valid.has_value()) {
    // One-shot connector; the signal we see internally is the *incoming* valid
    // signal, before it's filtered by the one-shot logic.
    return incoming_valid->first->operand(incoming_valid->second);
  }
  if (!valid.has_value()) {
    return std::nullopt;
  }
  if (valid.value()->Is<OutputPort>()) {
    return valid.value()->As<OutputPort>()->output_source();
  }
  CHECK(valid.value()->Is<InstantiationInput>());
  return valid.value()->As<InstantiationInput>()->data();
}

absl::Status Connector::ReplaceValidSignal(Node* value) const {
  XLS_RET_CHECK_EQ(direction, ChannelDirection::kSend);
  XLS_RET_CHECK(valid.has_value());
  if (incoming_valid.has_value()) {
    // One-shot connector; the signal we need to replace is the *incoming* valid
    // signal, before it's filtered by the one-shot logic.
    return incoming_valid->first->ReplaceOperandNumber(incoming_valid->second,
                                                       value);
  }
  if (valid.value()->Is<OutputPort>()) {
    return valid.value()->ReplaceOperandNumber(OutputPort::kOperandOperand,
                                               value);
  }
  XLS_RET_CHECK(valid.value()->Is<InstantiationInput>());
  return valid.value()->ReplaceOperandNumber(InstantiationInput::kDataOperand,
                                             value);
}

std::optional<Node*> Connector::ReadySignal() const {
  CHECK_EQ(direction, ChannelDirection::kReceive);
  if (!ready.has_value()) {
    return std::nullopt;
  }
  if (ready.value()->Is<OutputPort>()) {
    return ready.value()->As<OutputPort>()->output_source();
  }
  CHECK(ready.value()->Is<InstantiationInput>());
  return ready.value()->As<InstantiationInput>()->data();
}

absl::Status Connector::ReplaceReadySignal(Node* value) const {
  XLS_RET_CHECK_EQ(direction, ChannelDirection::kReceive);
  XLS_RET_CHECK(ready.has_value());
  if (ready.value()->Is<OutputPort>()) {
    return ready.value()->ReplaceOperandNumber(OutputPort::kOperandOperand,
                                               value);
  }
  XLS_RET_CHECK(ready.value()->Is<InstantiationInput>());
  return ready.value()->ReplaceOperandNumber(InstantiationInput::kDataOperand,
                                             value);
}

absl::Status Connector::MakeOneShot(
    Node* new_outgoing_valid, std::optional<Node*> visible_ready,
    std::pair<Node*, int64_t> incoming_valid_operand) {
  CHECK(!is_one_shot);
  CHECK_EQ(direction, ChannelDirection::kSend);
  CHECK(valid.has_value());

  XLS_RETURN_IF_ERROR(ReplaceValidSignal(new_outgoing_valid));

  is_one_shot = true;
  incoming_valid = incoming_valid_operand;
  ready_port = ready;
  ready = visible_ready;

  return absl::OkStatus();
}

std::optional<std::string> GetOptionalNodeName(std::optional<Node*> n) {
  if (n.has_value()) {
    return (*n)->GetName();
  }
  return std::nullopt;
};

absl::StatusOr<absl::btree_set<Channel*, struct Channel::NameLessThan>>
GetLoopbackChannels(ScheduledBlock* block) {
  XLS_RET_CHECK_NE(block->source(), nullptr);
  XLS_RET_CHECK(block->source()->IsProc());
  XLS_RET_CHECK(!block->source()->AsProcOrDie()->is_new_style_proc());
  absl::flat_hash_set<Channel*> send_channels;
  absl::flat_hash_set<Channel*> receive_channels;
  for (Node* node : block->nodes()) {
    if (node->Is<ChannelNode>()) {
      XLS_ASSIGN_OR_RETURN(Channel * channel,
                           GetChannelUsedByNode(node->As<ChannelNode>()));
      if (node->Is<Send>()) {
        send_channels.insert(channel);
      } else if (node->Is<Receive>()) {
        receive_channels.insert(channel);
      }
    }
  }
  absl::btree_set<Channel*, struct Channel::NameLessThan> loopback_channels;
  for (Channel* c : send_channels) {
    if (receive_channels.contains(c)) {
      loopback_channels.insert(c);
    }
  }
  return loopback_channels;
}

FlopKind GetDefaultFlopKind(bool enabled,
                            ::xls::verilog::CodegenOptions::IOKind kind) {
  if (!enabled) {
    return FlopKind::kNone;
  }
  return ::xls::verilog::CodegenOptions::IOKindToFlopKind(kind);
}

// Returns true if `interface` is on the interface of the top-level proc, i.e.,
// if it is lowered to boundary ports of the top block. Global
// `--flop_inputs`/`--flop_outputs` defaults apply only to these ports, never to
// proc-internal channels or to the interfaces of instantiated procs.
bool IsTopExternalChannelInterface(ChannelInterface* interface,
                                   ScheduledBlock* block) {
  return block->package()->IsTop(block) && block->source() != nullptr &&
         block->source()->IsProc() &&
         block->source()->AsProcOrDie()->IsOnProcInterface(interface);
}

absl::StatusOr<FlopKind> GetFlopKind(
    ChannelRef channel, ChannelDirection direction, ScheduledBlock* block,
    const absl::flat_hash_set<std::string>& ram_channel_names,
    const BlockConversionPassOptions& options) {
  if (ram_channel_names.contains(ChannelRefName(channel))) {
    // RAM channels are buffered by RamRewritePass, never by I/O flops.
    return FlopKind::kNone;
  }

  if (ChannelRefKind(channel) == ChannelKind::kSingleValue) {
    // NOTE: We control the flop insertion for single-value channels globally,
    // with no per-channel configuration. This matches the behavior in codegen
    // v1.0. For proc-scoped channels, only top-level boundary ports are
    // flopped.
    if (std::holds_alternative<ChannelInterface*>(channel) &&
        !IsTopExternalChannelInterface(std::get<ChannelInterface*>(channel),
                                       block)) {
      return FlopKind::kNone;
    }
    if (!options.codegen_options.flop_single_value_channels()) {
      return FlopKind::kNone;
    }
    switch (direction) {
      case ChannelDirection::kSend: {
        if (!options.codegen_options.flop_outputs()) {
          return FlopKind::kNone;
        }
        return FlopKind::kFlop;
      }
      case ChannelDirection::kReceive: {
        if (!options.codegen_options.flop_inputs()) {
          return FlopKind::kNone;
        }
        return FlopKind::kFlop;
      }
    }
    ABSL_UNREACHABLE();
    return absl::InternalError(
        absl::StrFormat("Unknown channel direction %d", direction));
  }

  if (std::holds_alternative<Channel*>(channel)) {
    XLS_RET_CHECK(!block->package()->ChannelsAreProcScoped())
        << "For proc-scoped channels, the flop kind is set on the interface.";
    XLS_RET_CHECK_EQ(ChannelRefKind(channel), ChannelKind::kStreaming);
    StreamingChannel* streaming_channel =
        absl::down_cast<StreamingChannel*>(std::get<Channel*>(channel));
    switch (direction) {
      case ChannelDirection::kSend:
        return streaming_channel->channel_config().output_flop_kind().value_or(
            GetDefaultFlopKind(options.codegen_options.flop_outputs(),
                               options.codegen_options.flop_outputs_kind()));
      case ChannelDirection::kReceive:
        return streaming_channel->channel_config().input_flop_kind().value_or(
            GetDefaultFlopKind(options.codegen_options.flop_inputs(),
                               options.codegen_options.flop_inputs_kind()));
    }
    ABSL_UNREACHABLE();
    return absl::InternalError(
        absl::StrFormat("Unknown channel direction %d", direction));
  }

  ChannelInterface* interface = std::get<ChannelInterface*>(channel);
  if (interface->flop_kind().has_value()) {
    return *interface->flop_kind();
  }
  if (!IsTopExternalChannelInterface(interface, block)) {
    return FlopKind::kNone;
  }
  switch (direction) {
    case ChannelDirection::kSend:
      return GetDefaultFlopKind(options.codegen_options.flop_outputs(),
                                options.codegen_options.flop_outputs_kind());
    case ChannelDirection::kReceive:
      return GetDefaultFlopKind(options.codegen_options.flop_inputs(),
                                options.codegen_options.flop_inputs_kind());
  }
  ABSL_UNREACHABLE();
  return absl::InternalError(
      absl::StrFormat("Unknown channel direction %d", direction));
}

absl::StatusOr<Connector> AddPortsForSend(
    ChannelRef channel, ScheduledBlock* block,
    const absl::flat_hash_set<std::string>& ram_channel_names,
    const BlockConversionPassOptions& options, bool is_used = true) {
  std::string_view data_suffix =
      (ChannelRefKind(channel) == ChannelKind::kStreaming)
          ? options.codegen_options.streaming_channel_data_suffix()
          : "";
  XLS_ASSIGN_OR_RETURN(Node * placeholder_data,
                       block->MakeNode<xls::Literal>(
                           SourceInfo(), ZeroOfType(ChannelRefType(channel))));
  XLS_ASSIGN_OR_RETURN(
      Node * data,
      block->AddOutputPort(absl::StrCat(ChannelRefName(channel), data_suffix),
                           placeholder_data));

  if (std::optional<PackageInterfaceProto::Channel> c =
          ::xls::verilog::FindChannelInterface(
              options.codegen_options.package_interface(),
              ChannelRefName(channel));
      c && c->has_sv_type()) {
    data->As<OutputPort>()->set_system_verilog_type(c->sv_type());
  }

  std::optional<Node*> valid;
  std::optional<Node*> ready;
  std::optional<Node*> placeholder_commit;
  if (ChannelRefKind(channel) == ChannelKind::kStreaming) {
    XLS_ASSIGN_OR_RETURN(
        Node * placeholder_valid,
        block->MakeNode<xls::Literal>(SourceInfo(), Value(UBits(1, 1))));
    XLS_ASSIGN_OR_RETURN(
        valid,
        block->AddOutputPort(
            absl::StrCat(
                ChannelRefName(channel),
                options.codegen_options.streaming_channel_valid_suffix()),
            placeholder_valid));
    if (ChannelRefFlowControl(channel) != FlowControl::kValidData) {
      XLS_ASSIGN_OR_RETURN(
          ready,
          block->AddInputPort(
              absl::StrCat(
                  ChannelRefName(channel),
                  options.codegen_options.streaming_channel_ready_suffix()),
              block->package()->GetBitsType(1)));
    }
    XLS_ASSIGN_OR_RETURN(
        placeholder_commit,
        block->MakeNode<xls::Literal>(SourceInfo(), Value(UBits(0, 1))));
  }

  Connector connector{.direction = ChannelDirection::kSend,
                      .kind = ConnectionKind::kExternal,
                      .data = data,
                      .valid = valid,
                      .ready = ready,
                      .commit = placeholder_commit};

  FlopKind flop_kind = FlopKind::kNone;
  if (is_used) {
    XLS_ASSIGN_OR_RETURN(flop_kind,
                         GetFlopKind(channel, ChannelDirection::kSend, block,
                                     ram_channel_names, options));
  }
  XLS_RETURN_IF_ERROR(block->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = std::string(ChannelRefName(channel)),
                          .type = ChannelRefType(channel),
                          .direction = ChannelDirection::kSend,
                          .channel_kind = ChannelRefKind(channel),
                          .flop_kind = flop_kind,
                          .data_port = data->GetName(),
                          .valid_port = GetOptionalNodeName(valid),
                          .ready_port = GetOptionalNodeName(ready)}));

  return connector;
}

absl::StatusOr<Connector> AddPortsForReceive(
    ChannelRef channel, ScheduledBlock* block,
    const absl::flat_hash_set<std::string>& ram_channel_names,
    const BlockConversionPassOptions& options, bool is_used = true) {
  std::string_view data_suffix =
      (ChannelRefKind(channel) == ChannelKind::kStreaming)
          ? options.codegen_options.streaming_channel_data_suffix()
          : "";

  XLS_ASSIGN_OR_RETURN(
      Node * data,
      block->AddInputPort(absl::StrCat(ChannelRefName(channel), data_suffix),
                          ChannelRefType(channel)));
  if (std::optional<PackageInterfaceProto::Channel> c =
          ::xls::verilog::FindChannelInterface(
              options.codegen_options.package_interface(),
              ChannelRefName(channel));
      c.has_value() && c->has_sv_type()) {
    data->As<InputPort>()->set_system_verilog_type(c->sv_type());
  }

  std::optional<Node*> valid;
  std::optional<Node*> ready;
  if (ChannelRefKind(channel) == ChannelKind::kStreaming) {
    XLS_ASSIGN_OR_RETURN(
        valid,
        block->AddInputPort(
            absl::StrCat(
                ChannelRefName(channel),
                options.codegen_options.streaming_channel_valid_suffix()),
            block->package()->GetBitsType(1)));
    if (ChannelRefFlowControl(channel) != FlowControl::kValidData) {
      XLS_ASSIGN_OR_RETURN(
          Node * placeholder_ready,
          block->MakeNode<xls::Literal>(SourceInfo(), Value(UBits(1, 1))));
      XLS_ASSIGN_OR_RETURN(
          ready,
          block->AddOutputPort(
              absl::StrCat(
                  ChannelRefName(channel),
                  options.codegen_options.streaming_channel_ready_suffix()),
              placeholder_ready));
    }
  }

  Connector connector{.direction = ChannelDirection::kReceive,
                      .kind = ConnectionKind::kExternal,
                      .data = data,
                      .valid = valid,
                      .ready = ready};

  FlopKind flop_kind = FlopKind::kNone;
  if (is_used) {
    XLS_ASSIGN_OR_RETURN(flop_kind,
                         GetFlopKind(channel, ChannelDirection::kReceive, block,
                                     ram_channel_names, options));
  }
  XLS_RETURN_IF_ERROR(block->AddChannelPortMetadata(
      ChannelPortMetadata{.channel_name = std::string(ChannelRefName(channel)),
                          .type = ChannelRefType(channel),
                          .direction = ChannelDirection::kReceive,
                          .channel_kind = ChannelRefKind(channel),
                          .flop_kind = flop_kind,
                          .data_port = data->GetName(),
                          .valid_port = GetOptionalNodeName(valid),
                          .ready_port = GetOptionalNodeName(ready)}));

  return connector;
}

// Adds a FIFO instantiation to the given block which backs the given channel.
absl::StatusOr<ConnectorPair> AddFifoInstantiation(StreamingChannel* channel,
                                                   Block* block) {
  XLS_RET_CHECK(channel->channel_config().fifo_config().has_value())
      << absl::StreamFormat("Channel %s has no fifo config.", channel->name());

  std::string inst_name = absl::StrFormat("fifo_%s", channel->name());
  XLS_ASSIGN_OR_RETURN(xls::FifoInstantiation * instantiation,
                       block->AddFifoInstantiation(
                           inst_name, *channel->channel_config().fifo_config(),
                           channel->type(), channel->name()));
  XLS_RETURN_IF_ERROR(block
                          ->MakeNode<xls::InstantiationInput>(
                              SourceInfo(), block->GetResetPort().value(),
                              instantiation,
                              xls::FifoInstantiation::kResetPortName)
                          .status());
  XLS_ASSIGN_OR_RETURN(
      Node * dummy_data,
      block->MakeNode<xls::Literal>(SourceInfo(), ZeroOfType(channel->type())));
  XLS_ASSIGN_OR_RETURN(Node * one, block->MakeNode<xls::Literal>(
                                       SourceInfo(), Value(UBits(1, 1))));

  XLS_ASSIGN_OR_RETURN(
      InstantiationConnection * push_data,
      block->MakeNode<xls::InstantiationInput>(SourceInfo(), dummy_data,
                                               instantiation, "push_data"));
  XLS_ASSIGN_OR_RETURN(InstantiationConnection * push_valid,
                       block->MakeNode<xls::InstantiationInput>(
                           SourceInfo(), one, instantiation, "push_valid"));
  XLS_ASSIGN_OR_RETURN(InstantiationConnection * push_ready,
                       block->MakeNode<xls::InstantiationOutput>(
                           SourceInfo(), instantiation, "push_ready"));
  Connector input{.direction = ChannelDirection::kSend,
                  .kind = ConnectionKind::kInternal,
                  .data = push_data,
                  .valid = push_valid,
                  .ready = push_ready};

  XLS_ASSIGN_OR_RETURN(InstantiationConnection * pop_data,
                       block->MakeNode<xls::InstantiationOutput>(
                           SourceInfo(), instantiation, "pop_data"));
  XLS_ASSIGN_OR_RETURN(InstantiationConnection * pop_valid,
                       block->MakeNode<xls::InstantiationOutput>(
                           SourceInfo(), instantiation, "pop_valid"));
  XLS_ASSIGN_OR_RETURN(InstantiationConnection * pop_ready,
                       block->MakeNode<xls::InstantiationInput>(
                           SourceInfo(), one, instantiation, "pop_ready"));
  Connector output{.direction = ChannelDirection::kReceive,
                   .kind = ConnectionKind::kInternal,
                   .data = pop_data,
                   .valid = pop_valid,
                   .ready = pop_ready};

  return ConnectorPair{.input = std::move(input), .output = std::move(output)};
}

// Adds a zero-latency delay line to the given block which backs the given
// single-value channel. A single-value channel has no flow control, so this is
// just a wire, but naming the channel on the instantiation lets later passes
// find both of its ends (see
// `Block::GetDataInstantiationConnectionForChannel`).
absl::StatusOr<ConnectorPair> AddZeroLatencyDelayLine(Channel* channel,
                                                      Block* block) {
  if (channel->type()->GetFlatBitCount() == 0) {
    return absl::UnimplementedError(absl::StrFormat(
        "Zero-width internal single-value channel `%s` is not supported.",
        channel->name()));
  }
  XLS_ASSIGN_OR_RETURN(
      Node * dummy_data,
      block->MakeNode<xls::Literal>(SourceInfo(), ZeroOfType(channel->type())));
  XLS_ASSIGN_OR_RETURN(Block::DelayLineInstantiationAndConnections delay_line,
                       block->AddAndConnectDelayLineInstantiation(
                           absl::StrFormat("delay_line_%s", channel->name()),
                           /*latency=*/0, dummy_data, channel->name()));
  return ConnectorPair{
      .input = Connector{.direction = ChannelDirection::kSend,
                         .kind = ConnectionKind::kInternal,
                         .data = delay_line.data_input},
      .output = Connector{.direction = ChannelDirection::kReceive,
                          .kind = ConnectionKind::kInternal,
                          .data = delay_line.data_output},
  };
}

absl::StatusOr<
    std::pair<bool, absl::flat_hash_map<DirectedChannelRef, Connector>>>
LowerChannelsToConnectors(
    ScheduledBlock* block,
    const absl::flat_hash_set<std::string>& ram_channel_names,
    const BlockConversionPassOptions& options) {
  std::pair<bool, absl::flat_hash_map<DirectedChannelRef, Connector>> result =
      std::make_pair(false,
                     absl::flat_hash_map<DirectedChannelRef, Connector>());
  auto& [changed, connections] = result;

  if (block->source() == nullptr || !block->source()->IsProc()) {
    return result;
  }

  Proc* source = block->source()->AsProcOrDie();
  if (source->is_new_style_proc()) {
    absl::flat_hash_set<ChannelInterface*> locally_used_interfaces;
    for (Node* node : block->nodes()) {
      if (!node->Is<ChannelNode>()) {
        continue;
      }
      XLS_ASSIGN_OR_RETURN(ChannelRef channel_ref,
                           node->As<ChannelNode>()->GetChannelRef());
      if (std::holds_alternative<ChannelInterface*>(channel_ref)) {
        locally_used_interfaces.insert(
            std::get<ChannelInterface*>(channel_ref));
      }
    }

    // Iterate through interface and add data/valid/ready ports as needed.
    for (ChannelInterface* interface : source->interface()) {
      if (block->HasChannelPortMetadata(interface->name(),
                                        interface->direction())) {
        XLS_ASSIGN_OR_RETURN(ChannelPortMetadata metadata,
                             block->GetChannelPortMetadata(
                                 interface->name(), interface->direction()));
        XLS_ASSIGN_OR_RETURN(Connector connector,
                             MakeConnector(metadata, block));
        connections.emplace(
            DirectedChannelRef{interface, interface->direction()}, connector);
        continue;
      }
      // Unused interfaces receive no I/O flops in either LowerIoToPorts or
      // ProcInstantiationLoweringPass, so record FlopKind::kNone to keep
      // ChannelPortMetadata and the generated signature consistent with RTL.
      const bool is_used = locally_used_interfaces.contains(interface) ||
                           IsForwardedToProcInstantiation(source, interface);
      if (interface->direction() == ChannelDirection::kSend) {
        XLS_ASSIGN_OR_RETURN(
            Connector connection,
            AddPortsForSend(interface, block, ram_channel_names, options,
                            is_used));
        changed = true;
        connections.emplace(
            DirectedChannelRef{interface, interface->direction()}, connection);
      } else {
        CHECK_EQ(interface->direction(), ChannelDirection::kReceive);
        XLS_ASSIGN_OR_RETURN(
            Connector connection,
            AddPortsForReceive(interface, block, ram_channel_names, options,
                               is_used));
        changed = true;
        connections.emplace(
            DirectedChannelRef{interface, interface->direction()}, connection);
      }
    }

    // Create a FIFO instantiation for each streaming channel declared in the
    // proc, and a zero-latency delay line for each single-value channel.
    //
    // Note: channels need to be lowered differently depending on whether or not
    // the channel is a loopback channel; if it is, we create connectors for
    // both ends and also instantiate the FIFO. We also want to avoid creating
    // connectors for the same channel twice, so we try to reuse
    // ChannelPortMetadata when available (which should also help handle if
    // we're invoked on a partially-lowered proc).
    for (Channel* channel : source->channels()) {
      if (block->HasChannelPortMetadata(channel->name(),
                                        ChannelDirection::kSend) &&
          block->HasChannelPortMetadata(channel->name(),
                                        ChannelDirection::kReceive)) {
        XLS_ASSIGN_OR_RETURN(ChannelPortMetadata input_metadata,
                             block->GetChannelPortMetadata(
                                 channel->name(), ChannelDirection::kSend));
        XLS_ASSIGN_OR_RETURN(Connector input,
                             MakeConnector(input_metadata, block));
        connections.emplace(
            DirectedChannelRef{channel, ChannelDirection::kSend}, input);

        XLS_ASSIGN_OR_RETURN(ChannelPortMetadata output_metadata,
                             block->GetChannelPortMetadata(
                                 channel->name(), ChannelDirection::kReceive));
        XLS_ASSIGN_OR_RETURN(Connector output,
                             MakeConnector(output_metadata, block));
        connections.emplace(
            DirectedChannelRef{channel, ChannelDirection::kReceive}, output);
        continue;
      }

      XLS_RET_CHECK(!block->HasChannelPortMetadata(channel->name(),
                                                   ChannelDirection::kSend))
          << "Channel " << channel->name()
          << " already has send port metadata but no receive port metadata.";
      XLS_RET_CHECK(!block->HasChannelPortMetadata(channel->name(),
                                                   ChannelDirection::kReceive))
          << "Channel " << channel->name()
          << " already has receive port metadata but no send port metadata.";

      XLS_ASSIGN_OR_RETURN(
          ConnectorPair channel_connections,
          channel->kind() == ChannelKind::kSingleValue
              ? AddZeroLatencyDelayLine(channel, block)
              : AddFifoInstantiation(
                    absl::down_cast<StreamingChannel*>(channel), block));
      changed = true;

      XLS_ASSIGN_OR_RETURN(ChannelInterface * send_interface,
                           source->GetSendChannelInterface(channel->name()));
      connections.emplace(
          DirectedChannelRef{send_interface, ChannelDirection::kSend},
          channel_connections.input);

      XLS_ASSIGN_OR_RETURN(ChannelInterface * recv_interface,
                           source->GetReceiveChannelInterface(channel->name()));
      connections.emplace(
          DirectedChannelRef{recv_interface, ChannelDirection::kReceive},
          channel_connections.output);
    }
  } else {
    // Add a FIFO instantiation for each loopback channel.
    XLS_ASSIGN_OR_RETURN(
        (absl::btree_set<Channel*, struct Channel::NameLessThan>
             loopback_channels),
        GetLoopbackChannels(block));
    for (Channel* channel : loopback_channels) {
      if (block->HasChannelPortMetadata(channel->name(),
                                        ChannelDirection::kSend) &&
          block->HasChannelPortMetadata(channel->name(),
                                        ChannelDirection::kReceive)) {
        XLS_ASSIGN_OR_RETURN(ChannelPortMetadata input_metadata,
                             block->GetChannelPortMetadata(
                                 channel->name(), ChannelDirection::kSend));
        XLS_ASSIGN_OR_RETURN(Connector input,
                             MakeConnector(input_metadata, block));
        connections.emplace(
            DirectedChannelRef{channel, ChannelDirection::kSend}, input);

        XLS_ASSIGN_OR_RETURN(ChannelPortMetadata output_metadata,
                             block->GetChannelPortMetadata(
                                 channel->name(), ChannelDirection::kReceive));
        XLS_ASSIGN_OR_RETURN(Connector output,
                             MakeConnector(output_metadata, block));
        connections.emplace(
            DirectedChannelRef{channel, ChannelDirection::kReceive}, output);
        continue;
      }

      XLS_ASSIGN_OR_RETURN(
          ConnectorPair fifo_connections,
          AddFifoInstantiation(absl::down_cast<StreamingChannel*>(channel),
                               block));
      changed = true;

      connections.emplace(DirectedChannelRef{channel, ChannelDirection::kSend},
                          fifo_connections.input);
      connections.emplace(
          DirectedChannelRef{channel, ChannelDirection::kReceive},
          fifo_connections.output);
    }

    // Iterate through nodes and add data/valid/ready ports for any non-loopback
    // channel node encountered.
    absl::btree_set<DirectedChannelRef, DirectedNameLessThan> channels;
    for (Node* node : block->nodes()) {
      if (node->Is<ChannelNode>()) {
        XLS_ASSIGN_OR_RETURN(Channel * channel,
                             GetChannelUsedByNode(node->As<ChannelNode>()));
        if (loopback_channels.contains(channel)) {
          // Loopback channels are handled above.
          continue;
        }
        if (node->Is<Receive>()) {
          channels.insert({channel, ChannelDirection::kReceive});
        } else if (node->Is<Send>()) {
          channels.insert({channel, ChannelDirection::kSend});
        }
      }
    }
    for (auto [channel, direction] : channels) {
      if (direction == ChannelDirection::kReceive) {
        XLS_ASSIGN_OR_RETURN(
            Connector connection,
            AddPortsForReceive(channel, block, ram_channel_names, options));
        changed = true;
        connections.emplace(DirectedChannelRef{channel, direction}, connection);
      } else {
        XLS_ASSIGN_OR_RETURN(
            Connector connection,
            AddPortsForSend(channel, block, ram_channel_names, options));
        changed = true;
        connections.emplace(DirectedChannelRef{channel, direction}, connection);
      }
    }
  }
  return result;
}

absl::StatusOr<Node*> MakeStagedUseIfNeeded(Node* operand, int64_t stage_index,
                                            ScheduledBlock* block,
                                            SourceInfo loc = SourceInfo()) {
  if (!block->IsStaged(operand)) {
    // Unstaged nodes don't need their uses to be stages.
    return operand;
  }
  if (stage_index == *block->GetStageIndex(operand)) {
    // Operand is already staged at the correct stage.
    return operand;
  }
  return block->MakeNodeInStage<UnOp>(stage_index, loc, operand, Op::kIdentity);
}

absl::Status ConnectReceivesToConnector(
    absl::Span<Node* const> receives, Connector& connector,
    ScheduledBlock* block, const BlockConversionPassOptions& options) {
  XLS_RET_CHECK_EQ(connector.direction, ChannelDirection::kReceive);

  std::vector<int64_t> stage_indices;
  stage_indices.reserve(receives.size());
  for (Node* receive : receives) {
    XLS_RET_CHECK(receive->Is<Receive>());
    XLS_ASSIGN_OR_RETURN(int64_t stage_index, block->GetStageIndex(receive));
    stage_indices.push_back(stage_index);
  }

  // Connect the data & valid lines to all users (passing tokens through).
  // Collect each stage's ready signal, and OR them together to form the
  // connector's ready signal.
  // In other words, we are ready to receive data from this connector if any
  // receive is active & ready.
  std::vector<Node*> ready_signals;
  ready_signals.reserve(receives.size());
  for (const auto& [receive, stage_index] :
       iter::zip(receives, stage_indices)) {
    Stage& stage = block->stages()[stage_index];
    Node* token = receive->As<Receive>()->token();
    bool is_blocking = receive->As<Receive>()->is_blocking();
    std::optional<Node*> predicate = receive->As<Receive>()->predicate();

    // If needed, add identity nodes to signal that the predicate needs to be
    // available at the receive's stage. (This enables pipeline register
    // insertion later.)
    if (predicate.has_value()) {
      XLS_ASSIGN_OR_RETURN(predicate,
                           MakeStagedUseIfNeeded(*predicate, stage_index, block,
                                                 receive->loc()));
    }

    // The ready signal from this receive is:
    //     (predicate AND stage_done)
    XLS_ASSIGN_OR_RETURN(Node * stage_done,
                         block->GetOrCreateStageDone(stage_index));
    Node* recv_finishing = stage_done;
    if (predicate.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          recv_finishing,
          block->MakeNode<NaryOp>(receive->loc(),
                                  absl::MakeConstSpan({stage_done, *predicate}),
                                  Op::kAnd));
    }
    ready_signals.push_back(recv_finishing);

    if (connector.valid.has_value() && is_blocking) {
      // This active input is valid iff the receive is inactive (!predicate)
      // or the valid signal is asserted.
      Node* recv_valid_or_inactive = *connector.valid;
      if (predicate.has_value()) {
        XLS_ASSIGN_OR_RETURN(
            Node * recv_inactive,
            block->MakeNodeInStage<UnOp>(stage_index, receive->loc(),
                                         *predicate, Op::kNot));
        XLS_ASSIGN_OR_RETURN(
            recv_valid_or_inactive,
            block->MakeNodeInStage<NaryOp>(
                stage_index, receive->loc(),
                absl::MakeConstSpan({*connector.valid, recv_inactive}),
                Op::kOr));
      }

      XLS_RETURN_IF_ERROR(ReplaceWithAnd(stage.active_inputs_valid(),
                                         recv_valid_or_inactive,
                                         /*combine_literals=*/false)
                              .status());
    }

    Node* data = connector.data;
    if (options.codegen_options.gate_recvs()) {
      std::vector<Node*> gate_conditions;
      gate_conditions.reserve(2);
      if (predicate.has_value()) {
        gate_conditions.push_back(*predicate);
      }
      if (!is_blocking && connector.valid.has_value()) {
        gate_conditions.push_back(*connector.valid);
      }

      Node* gate_condition = nullptr;
      if (gate_conditions.size() == 1) {
        gate_condition = gate_conditions.front();
      } else if (gate_conditions.size() > 1) {
        XLS_ASSIGN_OR_RETURN(gate_condition, block->MakeNodeInStage<NaryOp>(
                                                 stage_index, receive->loc(),
                                                 gate_conditions, Op::kAnd));
      }

      if (gate_condition != nullptr) {
        XLS_ASSIGN_OR_RETURN(Node * zero,
                             block->MakeNodeInStage<Literal>(
                                 stage_index, receive->loc(),
                                 ZeroOfType(connector.data->GetType())));
        XLS_ASSIGN_OR_RETURN(data,
                             block->MakeNodeInStage<Select>(
                                 stage_index, receive->loc(), gate_condition,
                                 absl::MakeConstSpan({zero, connector.data}),
                                 /*default_value=*/std::nullopt));
      }
    }

    std::vector<Node*> replacement_elements = {token, data};
    if (!is_blocking) {
      Node* valid = nullptr;
      if (connector.valid.has_value()) {
        valid = *connector.valid;
      } else {
        XLS_ASSIGN_OR_RETURN(
            valid, block->MakeNodeInStage<Literal>(stage_index, receive->loc(),
                                                   Value(UBits(1, 1))));
      }

      if (predicate.has_value()) {
        XLS_ASSIGN_OR_RETURN(
            valid, block->MakeNodeInStage<NaryOp>(
                       stage_index, receive->loc(),
                       absl::MakeConstSpan({valid, *predicate}), Op::kAnd));
      }

      replacement_elements.push_back(valid);
    }
    if (!connector.ready.has_value() &&
        options.codegen_options.assert_on_valid_data_not_ready() &&
        connector.valid.has_value()) {
      XLS_ASSIGN_OR_RETURN(Node * not_valid, block->MakeNodeInStage<UnOp>(
                                                 stage_index, receive->loc(),
                                                 *connector.valid, Op::kNot));
      XLS_ASSIGN_OR_RETURN(
          Node * not_valid_or_ready,
          block->MakeNodeInStage<NaryOp>(
              stage_index, receive->loc(),
              absl::MakeConstSpan({not_valid, recv_finishing}), Op::kOr));
      XLS_RETURN_IF_ERROR(
          block
              ->MakeNode<Assert>(
                  recv_finishing->loc(), token, not_valid_or_ready,
                  absl::StrCat("Unable to receive ", receive->GetName(),
                               " due to not ready signal."),
                  absl::StrCat(receive->GetName(), ".", stage_index),
                  std::nullopt)
              .status());
    }
    XLS_RETURN_IF_ERROR(receive
                            ->ReplaceUsesWithNewInStage<Tuple>(
                                stage_index, replacement_elements)
                            .status());
    XLS_RETURN_IF_ERROR(block->RemoveNode(receive));
  }
  if (!ready_signals.empty()) {
    XLS_ASSIGN_OR_RETURN(
        Node * ready_signal,
        JoinWithOr(block, ready_signals, /*combine_literals=*/false));

    if (connector.ready.has_value()) {
      XLS_RETURN_IF_ERROR(connector.ReplaceReadySignal(ready_signal));
    }

    // The receive is committed exactly when the ready signal is asserted (even
    // if we don't expose the ready signal).
    connector.commit = ready_signal;
  }

  return absl::OkStatus();
}

absl::Status ConnectSendsToConnector(
    absl::Span<Node* const> sends, Connector& connector, ScheduledBlock* block,
    const BlockConversionPassOptions& options) {
  XLS_RET_CHECK_EQ(connector.direction, ChannelDirection::kSend);
  SourceInfo loc = SourceInfo();
  for (Node* send : sends) {
    loc = loc.Extend(send->loc());
  }

  std::vector<int64_t> stage_indices;
  stage_indices.reserve(sends.size());
  for (Node* send : sends) {
    XLS_RET_CHECK(send->Is<Send>());
    XLS_ASSIGN_OR_RETURN(int64_t stage_index, block->GetStageIndex(send));
    stage_indices.push_back(stage_index);
  }

  // We assume that at most one send is active on a channel at a time, which
  // means we don't need any conflict-resolution logic. Instead, we:
  //
  // 1. Collect the data signals for each operation.
  // 2. Collect the valid conditions from each send; we'll use them to gate the
  //    data signals, and OR them together for the valid signal (if needed).
  //    In other words, the output is valid if any of our sends is actually
  //    sending valid data.
  // 3. Connect the ready-or-done signal (with appropriate predicate control) to
  //    each stage's `outputs_valid`.
  // 4. Use the predicates and a OneHotSelect to combine the data signals.
  std::vector<Node*> data_signals;
  std::vector<Node*> valid_conditions;
  data_signals.reserve(sends.size());
  valid_conditions.reserve(sends.size());
  for (const auto& [send, stage_index] : iter::zip(sends, stage_indices)) {
    Stage& stage = block->stages()[stage_index];
    Node* token = send->As<Send>()->token();

    Node* data = send->As<Send>()->data();
    std::optional<Node*> predicate = send->As<Send>()->predicate();

    // If needed, add identity nodes to signal that the predicate & data need to
    // be available at the send's stage. (This enables pipeline register
    // insertion later.)
    XLS_ASSIGN_OR_RETURN(
        data, MakeStagedUseIfNeeded(data, stage_index, block, send->loc()));
    if (predicate.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          predicate,
          MakeStagedUseIfNeeded(*predicate, stage_index, block, send->loc()));
    }

    data_signals.push_back(data);

    // This send is active if and only if the inputs are valid and the predicate
    // (if any) is true.
    absl::InlinedVector<Node*, 3> gate_conditions(
        {stage.inputs_valid(), stage.active_inputs_valid()});
    if (predicate.has_value()) {
      gate_conditions.push_back(*predicate);
    }
    XLS_ASSIGN_OR_RETURN(
        Node * valid_condition,
        block->MakeNode<NaryOp>(send->loc(), gate_conditions, Op::kAnd));
    valid_conditions.push_back(valid_condition);

    if (connector.ready.has_value()) {
      // The stage's output can't be valid until we've successfully sent on the
      // channel.
      Node* send_done_or_inactive = *connector.ready;
      if (predicate.has_value()) {
        XLS_ASSIGN_OR_RETURN(Node * send_inactive, block->MakeNodeInStage<UnOp>(
                                                       stage_index, send->loc(),
                                                       *predicate, Op::kNot));
        XLS_ASSIGN_OR_RETURN(
            send_done_or_inactive,
            block->MakeNodeInStage<NaryOp>(
                stage_index, send->loc(),
                absl::MakeConstSpan({*connector.ready, send_inactive}),
                Op::kOr));
      }

      XLS_RETURN_IF_ERROR(ReplaceWithAnd(stage.active_outputs_ready(),
                                         send_done_or_inactive,
                                         /*combine_literals=*/false)
                              .status());
    }

    // Make sure to update the commit signal with the finished condition for
    // this send.
    XLS_ASSIGN_OR_RETURN(Node * finished,
                         block->GetOrCreateStageDone(stage_index));
    if (predicate.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          finished, block->MakeNode<NaryOp>(
                        send->loc(),
                        absl::MakeConstSpan({*predicate, finished}), Op::kAnd));
    }
    if (!connector.commit.has_value()) {
      connector.commit = finished;
    } else {
      XLS_ASSIGN_OR_RETURN(*connector.commit,
                           ReplaceWithOr(*connector.commit, finished));
    }

    XLS_RETURN_IF_ERROR(send->ReplaceUsesWith(token));
    XLS_RETURN_IF_ERROR(block->RemoveNode(send));
  }

  if (connector.valid.has_value()) {
    // Since at most one send is active on a channel at a time, the output
    // data is valid iff at least one operation is trying to send data.
    if (valid_conditions.size() == 1) {
      XLS_RETURN_IF_ERROR(
          connector.ReplaceValidSignal(valid_conditions.front()));
    } else {
      XLS_ASSIGN_OR_RETURN(Node * valid_condition,
                           JoinWithOr(block, valid_conditions));
      XLS_RETURN_IF_ERROR(connector.ReplaceValidSignal(valid_condition));
    }
  }

  // Lastly, we connect up the data signals from the sends. Since we assume no
  // two sends can be active on the same channel at the same time, we can use
  // OneHotSelect.
  if (data_signals.size() == 1) {
    XLS_RETURN_IF_ERROR(connector.ReplaceDataSignal(data_signals.front()));
  } else {
    XLS_RET_CHECK_GT(data_signals.size(), 1);
    // Reverse the valid conditions, so LSB-to-MSB order will match each
    // condition up with its data signal.
    absl::c_reverse(valid_conditions);
    XLS_ASSIGN_OR_RETURN(
        Node * selector,
        block->MakeNode<Concat>(loc, absl::MakeConstSpan(valid_conditions)));
    XLS_ASSIGN_OR_RETURN(Node * data, block->MakeNode<OneHotSelect>(
                                          loc, selector, data_signals));
    XLS_RETURN_IF_ERROR(connector.ReplaceDataSignal(data));
  }

  return absl::OkStatus();
}

struct StageStreamingOutputs {
  // Whether `stage.active_outputs_ready()` already contained a non-trivial
  // backpressure condition before `LowerIoToPorts` wired in streaming channel
  // ready signals (for example, folded in by an earlier RAM or state lowering
  // pass). Because that condition can stall the stage independently of any
  // streaming `Send` predicate, any streaming `Send` or non-blocking `Receive`
  // in such a stage needs one-shot protection.
  bool has_preexisting_output_backpressure = false;

  // Number of distinct streaming output channels in this stage (used for
  // diagnostics in combinational mode).
  int64_t streaming_channel_count = 0;

  // Streaming `Send`s in this stage whose target channel has a `ready` signal
  // and can therefore stall `active_outputs_ready` when active.
  struct StallableSend {
    ChannelRef channel;
    std::optional<Node*> predicate;
  };
  std::vector<StallableSend> stallable_sends;

  bool CanStall() const {
    return has_preexisting_output_backpressure || !stallable_sends.empty();
  }
};

absl::StatusOr<StageStreamingOutputs> CollectStageStreamingOutputs(
    ScheduledBlock* block, int64_t stage_index,
    const absl::flat_hash_map<DirectedChannelRef, Connector>& connections) {
  StageStreamingOutputs info{
      .has_preexisting_output_backpressure = !IsLiteralUnsignedOne(
          block->stages()[stage_index].active_outputs_ready()),
  };
  absl::flat_hash_set<ChannelRef> distinct_streaming_channels;

  for (Node* node : block->stages()[stage_index]) {
    if (!node->Is<Send>()) {
      continue;
    }

    Send* send = node->As<Send>();
    XLS_ASSIGN_OR_RETURN(ChannelRef channel, send->GetChannelRef());
    if (ChannelRefKind(channel) != ChannelKind::kStreaming) {
      continue;
    }

    distinct_streaming_channels.insert(channel);
    auto conn_it =
        connections.find(DirectedChannelRef{channel, ChannelDirection::kSend});
    if (conn_it != connections.end() && conn_it->second.ready.has_value()) {
      info.stallable_sends.push_back(StageStreamingOutputs::StallableSend{
          .channel = channel,
          .predicate = send->predicate(),
      });
    }
  }

  info.streaming_channel_count = distinct_streaming_channels.size();
  return info;
}

// Returns true if an op guarded by `predicate` (unconditional if nullopt) is
// proven never to fire in the same cycle as any other output backpressure
// source in `stage_info`—neither pre-existing stage output backpressure nor a
// stallable streaming `Send` (excluding `excluded_send_channel`, if set, since
// a `Send` waits for its own `ready` signal).
bool FiresWithoutOtherStallableStageOutputs(
    std::optional<Node*> predicate,
    std::optional<ChannelRef> excluded_send_channel,
    const StageStreamingOutputs& stage_info, const QueryEngine& query_engine) {
  if (!stage_info.has_preexisting_output_backpressure &&
      absl::c_all_of(stage_info.stallable_sends,
                     [&](const StageStreamingOutputs::StallableSend& other) {
                       return other.channel == excluded_send_channel;
                     })) {
    return true;
  }

  // An op whose predicate is always false never activates, so it needs no
  // one-shot protection against other stage outputs.
  if (predicate.has_value() && query_engine.IsAllZeros(*predicate)) {
    return true;
  }
  if (stage_info.has_preexisting_output_backpressure) {
    return false;
  }

  absl::linked_hash_set<Node*> other_predicates;
  for (const StageStreamingOutputs::StallableSend& other :
       stage_info.stallable_sends) {
    if (other.channel == excluded_send_channel) {
      continue;
    }
    // `predicate` is not proven always-false above, so an unpredicated `other`
    // (or one sharing `predicate`) cannot be proven inactive when this op
    // fires.
    if (!other.predicate.has_value() || other.predicate == predicate) {
      return false;
    }
    other_predicates.insert(*other.predicate);
  }

  if (!predicate.has_value()) {
    return absl::c_all_of(other_predicates, [&](Node* other_pred) {
      return query_engine.IsAllZeros(other_pred);
    });
  }

  TreeBitLocation pred_bit(*predicate, 0);
  return absl::c_all_of(other_predicates, [&](Node* other_pred) {
    return query_engine.AtMostOneTrue(
        {pred_bit, TreeBitLocation(other_pred, 0)});
  });
}

// Adds logic to ensure that an output is not transferred more than once.
//
// A send can complete in a cycle where its stage is unable to advance; for
// example, in multiple-output blocks, even if all outputs are valid at the same
// time, it may not be the case that their destinations are ready. In this
// case, for N output sends, M<N sends may be completed. In subsequent cycles,
// more sends may yet be completed. Similarly, a later stage may stall, keeping
// the stage from advancing even after all of its sends complete.
//
// This logic is to ensure that in those subsequent cycles, sends that are
// already completed have valid set to zero to prevent sending an output twice.
absl::Status AddOneShotLogic(Connector& connector, ScheduledBlock* block,
                             const BlockConversionPassOptions& options,
                             std::string_view channel_name = "") {
  XLS_RET_CHECK_EQ(connector.direction, ChannelDirection::kSend);
  XLS_RET_CHECK(connector.valid.has_value());

  // Without a reset, the "already_done" register below could power up set,
  // which would silently drop the next send on this channel.
  if (!block->GetResetPort().has_value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Block `%s` must have a reset signal for send one-shot logic, which is "
        "needed for channel `%s`.",
        block->name(), channel_name));
  }

  std::string channel_prefix =
      channel_name.empty() ? "__" : absl::StrCat("__", channel_name, "_");

  // When implementing one-shot logic for a streaming send channel...
  // 1. We add a 1-bit "already_done" register, with a `RegisterRead`.
  // 2. We patch the outgoing valid signal, replacing it with:
  //    `AND(incoming_valid, !already_done)`.
  //    NOTE: updates should affect the "incoming_valid" signal component.
  // 3. We patch the visible "ready" signal, replacing it with:
  //    `OR(incoming_ready, already_done)`.
  // 4. We add the `RegisterWrite` for "already_done"; this needs to start out
  //    disabled, be set to 1 when the outgoing valid & incoming ready signals
  //    are both asserted, but be reset to 0 as soon as the "commit" signal is
  //    asserted.
  //    a. Set `data` to:
  //       `AND(outgoing_valid, incoming_ready, !commit)`.
  //    b. Set `load_enable` to:
  //       `OR(AND(outgoing_valid, incoming_ready), commit)`.

  Node* incoming_valid = *connector.ValidSignal();
  std::optional<Node*> incoming_ready = connector.ready;

  // Ensure `connector.commit` is populated.
  if (!connector.commit.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        connector.commit,
        block->MakeNode<Literal>(SourceInfo(), Value(UBits(0, 1))));
  }

  // 1. Add the "already_done" register.
  XLS_ASSIGN_OR_RETURN(
      Register * already_done_reg,
      block->AddRegister(absl::StrCat(channel_prefix, "already_done_reg"),
                         block->package()->GetBitsType(1), Value(UBits(0, 1))));
  XLS_ASSIGN_OR_RETURN(Node * already_done,
                       block->MakeNodeWithName<RegisterRead>(
                           SourceInfo(), already_done_reg,
                           absl::StrCat(channel_prefix, "_send_already_done")));
  XLS_ASSIGN_OR_RETURN(
      Node * not_done,
      block->MakeNode<UnOp>(SourceInfo(), already_done, Op::kNot));

  // 2. Patch the outgoing valid signal.
  XLS_ASSIGN_OR_RETURN(
      Node * outgoing_valid,
      block->MakeNode<NaryOp>(SourceInfo(),
                              absl::MakeConstSpan({incoming_valid, not_done}),
                              Op::kAnd));
  std::pair<Node*, int64_t> incoming_valid_location = {outgoing_valid, 0};

  // 3. Patch the visible "ready" signal.
  std::optional<Node*> visible_ready = std::nullopt;
  if (incoming_ready.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        visible_ready,
        block->MakeNode<NaryOp>(
            SourceInfo(), absl::MakeConstSpan({*incoming_ready, already_done}),
            Op::kOr));
  }

  // 4. Add the `RegisterWrite` for "already_done".
  std::vector<Node*> done_srcs = {outgoing_valid};
  if (incoming_ready.has_value()) {
    done_srcs.push_back(*incoming_ready);
  }
  XLS_ASSIGN_OR_RETURN(
      Node * done, block->MakeNode<NaryOp>(
                       SourceInfo(), absl::MakeConstSpan(done_srcs), Op::kAnd));
  XLS_ASSIGN_OR_RETURN(
      Node * not_resetting,
      block->MakeNode<UnOp>(SourceInfo(), *connector.commit, Op::kNot));
  XLS_ASSIGN_OR_RETURN(
      Node * already_done_data,
      block->MakeNode<NaryOp>(
          SourceInfo(), absl::MakeConstSpan({done, not_resetting}), Op::kAnd));
  XLS_ASSIGN_OR_RETURN(
      Node * already_done_load_enable,
      block->MakeNode<NaryOp>(SourceInfo(),
                              absl::MakeConstSpan({done, *connector.commit}),
                              Op::kOr));
  XLS_RETURN_IF_ERROR(
      block
          ->MakeNode<RegisterWrite>(SourceInfo(), already_done_data,
                                    already_done_load_enable,
                                    block->GetResetPort(), already_done_reg)
          .status());

  // Actually record all of these changes in the connector, so it can correctly
  // handle these signals.
  return connector.MakeOneShot(outgoing_valid, visible_ready,
                               incoming_valid_location);
}

// Adds logic to ensure that a non-blocking receive that observes an empty
// channel during a stall remains empty for the rest of the activation.
//
// Once a stage's inputs are valid, an active non-blocking receive immediately
// observes whether the channel is valid or empty, even if the stage cannot
// advance in that cycle. If the channel is empty (`!incoming_valid`) and the
// stage stalls, data arriving in a later cycle of the stall would otherwise:
//   1. flip the receive's combinational `(data, valid)` outputs mid-activation,
//      and
//   2. be consumed when the stage finally commits (`stage_done`), dropping the
//      input if downstream logic already acted on the earlier `valid = 0`.
//
// As elsewhere in codegen, this relies on standard ready/valid stability (once
// `valid` is asserted, `valid` and `data` remain fixed until `ready` completes
// the transaction), so only the empty (`!incoming_valid`) case needs latching.
//
// To prevent this, we clear `not_latched_empty` when an active receive sees an
// empty channel in a non-advancing cycle, restore it when `stage_done` asserts,
// and gate the receive's predicate with `not_latched_empty`.
absl::Status AddOneShotLogicForNonBlockingReceive(Receive* receive,
                                                  int64_t stage_index,
                                                  const Connector& connector,
                                                  ScheduledBlock* block) {
  XLS_RET_CHECK(!receive->is_blocking());
  XLS_RET_CHECK(connector.valid.has_value());

  // Without a reset, the "not_latched_empty" register below could power up
  // cleared, which would silently ignore the next receive on this channel.
  if (!block->GetResetPort().has_value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Block `%s` must have a reset signal for non-blocking receive "
        "one-shot logic, which is needed for `%s`.",
        block->name(), receive->GetName()));
  }

  Stage& stage = block->stages()[stage_index];
  Node* incoming_valid = *connector.valid;
  std::optional<Node*> predicate = receive->predicate();
  if (predicate.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        predicate,
        MakeStagedUseIfNeeded(*predicate, stage_index, block, receive->loc()));
  }

  // Add the "not_latched_empty" register (reset to 1). Storing the inverted bit
  // lets us gate the predicate directly and drive the register data from
  // `stage_done` without extra inverters.
  XLS_ASSIGN_OR_RETURN(
      Register * not_latched_empty_reg,
      block->AddRegister(
          absl::StrCat("__", receive->GetName(), "_not_latched_empty_reg"),
          block->package()->GetBitsType(1), Value(UBits(1, 1))));
  XLS_ASSIGN_OR_RETURN(
      Node * not_latched_empty,
      block->MakeNodeWithName<RegisterRead>(
          receive->loc(), not_latched_empty_reg,
          absl::StrCat("__", receive->GetName(), "_not_latched_empty")));

  // Gate the receive's predicate with `not_latched_empty` so that once it has
  // observed an empty channel, the receive is suppressed (with `valid = 0`,
  // `data = 0`, `ready = 0`) until the stage advances.
  //
  // This works because a non-blocking receive with its predicate off behaves
  // exactly like a non-blocking receive with its predicate on and an empty
  // channel.
  Node* active_predicate = not_latched_empty;
  if (predicate.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        active_predicate,
        block->MakeNodeInStage<NaryOp>(
            stage_index, receive->loc(),
            absl::MakeConstSpan({*predicate, not_latched_empty}), Op::kAnd));
  }
  XLS_RETURN_IF_ERROR(receive->SetPredicate(active_predicate));

  // Add the `RegisterWrite` for "not_latched_empty": clear to 0 when the
  // receive is active and sees an empty channel in a stalled cycle, and restore
  // to 1 when `stage_done` is asserted. With `load_enable = empty_read |
  // stage_done`, driving data directly from `stage_done` writes 1 on
  // `stage_done` and 0 on `empty_read && !stage_done`.
  XLS_ASSIGN_OR_RETURN(
      Node * not_incoming_valid,
      block->MakeNode<UnOp>(receive->loc(), incoming_valid, Op::kNot));
  absl::InlinedVector<Node*, 4> empty_read_conditions(
      {stage.inputs_valid(), stage.active_inputs_valid(), not_incoming_valid});
  if (predicate.has_value()) {
    empty_read_conditions.push_back(*predicate);
  }
  XLS_ASSIGN_OR_RETURN(
      Node * empty_read,
      block->MakeNode<NaryOp>(receive->loc(), empty_read_conditions, Op::kAnd));

  XLS_ASSIGN_OR_RETURN(Node * stage_done,
                       block->GetOrCreateStageDone(stage_index));
  XLS_ASSIGN_OR_RETURN(
      Node * not_latched_empty_load_enable,
      block->MakeNode<NaryOp>(receive->loc(),
                              absl::MakeConstSpan({empty_read, stage_done}),
                              Op::kOr));
  return block
      ->MakeNode<RegisterWrite>(receive->loc(), /*data=*/stage_done,
                                not_latched_empty_load_enable,
                                block->GetResetPort(), not_latched_empty_reg)
      .status();
}

absl::Status AddIOFlopsForConnector(
    Connector& connector, ChannelRef channel, ScheduledBlock* block,
    const absl::flat_hash_set<std::string>& ram_channel_names,
    const BlockConversionPassOptions& options) {
  if (connector.kind == ConnectionKind::kExternal) {
    XLS_ASSIGN_OR_RETURN(ChannelPortMetadata metadata,
                         block->GetChannelPortMetadata(ChannelRefName(channel),
                                                       connector.direction));
    return AddIOFlopsForChannelPorts(block, metadata, options,
                                     connector.commit);
  }

  // Internal connectors (e.g., FIFO endpoints) have no ports or port metadata,
  // so flop their signals directly.
  XLS_ASSIGN_OR_RETURN(FlopKind flop_kind,
                       GetFlopKind(channel, connector.direction, block,
                                   ram_channel_names, options));
  switch (connector.direction) {
    case ChannelDirection::kReceive:
      return AddIOFlopsForReceive(block, flop_kind, ChannelRefKind(channel),
                                  ChannelRefName(channel), connector.data,
                                  connector.valid, connector.ready,
                                  connector.commit, options);
    case ChannelDirection::kSend: {
      // One-shot connectors expose an internal ready signal; flop the real one.
      std::optional<Node*> ready;
      if (ChannelRefFlowControl(channel) != FlowControl::kValidData) {
        ready = connector.ready_port.has_value() ? connector.ready_port
                                                 : connector.ready;
      }
      return AddIOFlopsForSend(block, flop_kind, ChannelRefKind(channel),
                               ChannelRefName(channel), connector.data,
                               connector.valid, ready, options);
    }
  }
  ABSL_UNREACHABLE();
  return absl::InternalError(
      absl::StrFormat("Unknown channel direction %d", connector.direction));
}

// Returns whether `stage` might stall waiting for an active input (e.g., a
// blocking receive on a channel with a valid signal, or waiting for a previous
// activation to write a state element).
absl::StatusOr<bool> StageCanStallOnInput(
    const Stage& stage,
    const absl::flat_hash_map<DirectedChannelRef, Connector>& connections) {
  if (!IsLiteralUnsignedOne(stage.active_inputs_valid())) {
    return true;
  }
  for (Node* node : stage.active_inputs()) {
    if (!node->Is<Receive>() || !node->As<Receive>()->is_blocking()) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(ChannelRef channel,
                         node->As<Receive>()->GetChannelRef());
    auto it = connections.find({channel, ChannelDirection::kReceive});
    XLS_RET_CHECK(it != connections.end());
    const Connector& connector = it->second;
    // Only channels with a valid signal (e.g., streaming, not single-value) can
    // stall waiting for input.
    if (connector.valid.has_value()) {
      return true;
    }
  }
  return false;
}

// Returns the index of the last stage that can stall, i.e., that might be
// unable to complete in a cycle where it holds a valid activation; returns
// std::nullopt if no stage can stall.
absl::StatusOr<std::optional<int64_t>> LastStageThatCanStall(
    ScheduledBlock* block,
    absl::Span<const StageStreamingOutputs> stage_outputs,
    const absl::flat_hash_map<DirectedChannelRef, Connector>& connections) {
  for (int64_t stage_index = block->stages().size() - 1; stage_index >= 0;
       --stage_index) {
    if (stage_outputs[stage_index].CanStall()) {
      return stage_index;
    }
    XLS_ASSIGN_OR_RETURN(
        bool input_stall,
        StageCanStallOnInput(block->stages()[stage_index], connections));
    if (input_stall) {
      return stage_index;
    }
  }
  return std::nullopt;
}

// Sends and non-blocking receives act as soon as their stage's inputs are
// valid, without waiting for their stage to be able to advance. If the stage
// stalls after they act—either because an output in the same stage isn't ready
// yet, or because a later stage is stalled—we need "one-shot" logic to keep
// them from acting again before the stage advances:
//
// - A completed send must be suppressed so it doesn't fire a second time.
//   (Since a send already waits for its own `ready` signal, a same-stage output
//   stall requires another stallable streaming send or a pre-existing
//   `active_outputs_ready` condition that can be active in the same cycle.)
// - A non-blocking receive that observed an empty channel must latch that empty
//   result so data arriving mid-stall isn't seen mid-activation or consumed
//   when the stage commits. (It can skip latching when no later stage can stall
//   and no same-stage output backpressure source can be active in the same
//   cycle.)
absl::StatusOr<bool> AddOneShotLogicIfNeeded(
    ScheduledBlock* block,
    const absl::btree_map<DirectedChannelRef, std::vector<Node*>,
                          DirectedNameLessThan>& io_ops,
    absl::flat_hash_map<DirectedChannelRef, Connector>& connections,
    const BlockConversionPassOptions& options,
    BlockConversionContext& context) {
  // `BddQueryEngine` is a `LazyQueryEngine`, so `Populate(block)` only attaches
  // a change listener without evaluating node BDDs unless queried; reusing the
  // shared engine from `context.opt_context` lets downstream passes reuse any
  // computed BDDs.
  UnionQueryEngine mutual_exclusion_query_engine = UnionQueryEngine::Of(
      StatelessQueryEngine(),
      context.opt_context.SharedQueryEngine<BddQueryEngine>(block));
  XLS_RETURN_IF_ERROR(mutual_exclusion_query_engine.Populate(block).status());
  std::vector<StageStreamingOutputs> stage_outputs;
  stage_outputs.reserve(block->stages().size());
  for (int64_t s = 0; s < static_cast<int64_t>(block->stages().size()); ++s) {
    XLS_ASSIGN_OR_RETURN(StageStreamingOutputs stage_info,
                         CollectStageStreamingOutputs(block, s, connections));
    stage_outputs.push_back(std::move(stage_info));
  }

  bool changed = false;
  XLS_ASSIGN_OR_RETURN(
      std::optional<int64_t> last_stage_that_can_stall,
      LastStageThatCanStall(block, stage_outputs, connections));
  auto can_later_stage_stall = [&](int64_t stage_index) {
    return last_stage_that_can_stall.has_value() &&
           stage_index < *last_stage_that_can_stall;
  };
  for (const auto& [directed_channel, io_ops_for_channel] : io_ops) {
    if (directed_channel.second != ChannelDirection::kSend ||
        ChannelRefKind(directed_channel.first) != ChannelKind::kStreaming) {
      continue;
    }
    auto it = connections.find(directed_channel);
    XLS_RET_CHECK(it != connections.end());
    Connector& connector = it->second;
    if (!connector.valid.has_value()) {
      continue;
    }

    bool channel_needs_one_shot = false;
    for (Node* send : io_ops_for_channel) {
      XLS_ASSIGN_OR_RETURN(int64_t stage_index, block->GetStageIndex(send));
      const StageStreamingOutputs& stage_info = stage_outputs[stage_index];
      const bool fires_solo = FiresWithoutOtherStallableStageOutputs(
          send->As<Send>()->predicate(), directed_channel.first, stage_info,
          mutual_exclusion_query_engine);
      if (!fires_solo) {
        if (options.codegen_options.generate_combinational()) {
          return absl::UnimplementedError(absl::StrFormat(
              "Proc combinational generator only supports streaming output "
              "channels which can be determined to be mutually exclusive, got "
              "%d output channels which were not proven to be mutually "
              "exclusive",
              stage_info.streaming_channel_count));
        }
        channel_needs_one_shot = true;
      }
      channel_needs_one_shot |= can_later_stage_stall(stage_index);
    }
    if (!channel_needs_one_shot) {
      continue;
    }
    XLS_RETURN_IF_ERROR(AddOneShotLogic(
        connector, block, options, ChannelRefName(directed_channel.first)));
    changed = true;
  }

  if (options.codegen_options.generate_combinational()) {
    // Combinational blocks have no clock or registers, so non-blocking receives
    // don't need (and can't use) one-shot latches.
    return changed;
  }

  for (const auto& [directed_channel, io_ops_for_channel] : io_ops) {
    if (directed_channel.second != ChannelDirection::kReceive ||
        ChannelRefKind(directed_channel.first) != ChannelKind::kStreaming) {
      continue;
    }
    auto it = connections.find(directed_channel);
    XLS_RET_CHECK(it != connections.end());
    const Connector& connector = it->second;
    if (!connector.valid.has_value()) {
      continue;
    }

    for (Node* node : io_ops_for_channel) {
      Receive* receive = node->As<Receive>();
      if (receive->is_blocking()) {
        continue;
      }
      XLS_ASSIGN_OR_RETURN(int64_t stage_index, block->GetStageIndex(receive));
      const bool fires_solo = FiresWithoutOtherStallableStageOutputs(
          receive->predicate(), /*excluded_send_channel=*/std::nullopt,
          stage_outputs[stage_index], mutual_exclusion_query_engine);
      if (!fires_solo || can_later_stage_stall(stage_index)) {
        XLS_RETURN_IF_ERROR(AddOneShotLogicForNonBlockingReceive(
            receive, stage_index, connector, block));
        changed = true;
      }
    }
  }
  return changed;
}

absl::StatusOr<bool> LowerIoToPorts(
    ScheduledBlock* block,
    absl::flat_hash_map<DirectedChannelRef, Connector>& connections,
    const absl::flat_hash_set<std::string>& ram_channel_names,
    const BlockConversionPassOptions& options,
    BlockConversionContext& context) {
  absl::btree_map<DirectedChannelRef, std::vector<Node*>, DirectedNameLessThan>
      io_ops;
  for (Node* node : block->nodes()) {
    if (!node->Is<ChannelNode>()) {
      continue;
    }
    ChannelNode* io_op = node->As<ChannelNode>();
    XLS_ASSIGN_OR_RETURN(ChannelRef channel, io_op->GetChannelRef());
    DirectedChannelRef directed_channel{channel, io_op->direction()};
    io_ops[directed_channel].push_back(node);
  }

  XLS_ASSIGN_OR_RETURN(
      bool changed,
      AddOneShotLogicIfNeeded(block, io_ops, connections, options, context));

  for (const auto& [directed_channel, io_ops_for_channel] : io_ops) {
    auto it = connections.find(directed_channel);
    XLS_RET_CHECK(it != connections.end())
        << "Missing connector for channel: "
        << ChannelRefName(directed_channel.first) << " ("
        << ChannelDirectionToString(directed_channel.second) << ")";
    Connector& connector = it->second;
    if (connector.direction == ChannelDirection::kSend) {
      XLS_RET_CHECK(absl::c_all_of(
          io_ops_for_channel, [](Node* io_op) { return io_op->Is<Send>(); }));
      XLS_RETURN_IF_ERROR(ConnectSendsToConnector(io_ops_for_channel, connector,
                                                  block, options));
    } else {
      XLS_RET_CHECK_EQ(connector.direction, ChannelDirection::kReceive);
      XLS_RET_CHECK(absl::c_all_of(io_ops_for_channel, [](Node* io_op) {
        return io_op->Is<Receive>();
      }));
      XLS_RETURN_IF_ERROR(ConnectReceivesToConnector(
          io_ops_for_channel, connector, block, options));
    }

    // Add any configured I/O flops. RAM channels resolve to `FlopKind::kNone`
    // in `GetFlopKind` (RamRewritePass manages their buffering), so
    // `AddIOFlopsForConnector` is a no-op for them. Ports that are also
    // forwarded to a proc instantiation are flopped by
    // ProcInstantiationLoweringPass once the instantiation is connected, so
    // that the local logic and the instantiation share the same flop. Only a
    // single-value receive interface may be shared that way.
    const bool forwarded =
        std::holds_alternative<ChannelInterface*>(directed_channel.first) &&
        IsForwardedToProcInstantiation(
            block->source()->AsProcOrDie(),
            std::get<ChannelInterface*>(directed_channel.first));
    if (forwarded) {
      XLS_RET_CHECK(ChannelRefKind(directed_channel.first) ==
                        ChannelKind::kSingleValue &&
                    directed_channel.second == ChannelDirection::kReceive)
          << "Channel interface `" << ChannelRefName(directed_channel.first)
          << "` of proc `" << block->source()->name()
          << "` is used by local I/O operations and passed to a proc "
             "instantiation; only single-value receive interfaces may be "
             "shared.";
    }
    if (!forwarded) {
      XLS_RETURN_IF_ERROR(AddIOFlopsForConnector(connector,
                                                 directed_channel.first, block,
                                                 ram_channel_names, options));
    }

    changed = true;
  }

  return changed;
}

}  // namespace

absl::StatusOr<bool> ChannelToPortIoLoweringPass::RunInternal(
    Package* package, const BlockConversionPassOptions& options,
    PassResults* results, BlockConversionContext& context) const {
  const absl::flat_hash_set<std::string> ram_channel_names =
      GetRamChannelNames(options);
  bool changed = false;
  for (const std::unique_ptr<Block>& block : package->blocks()) {
    if (!block->IsScheduled()) {
      continue;
    }
    ScheduledBlock* scheduled_block =
        absl::down_cast<ScheduledBlock*>(block.get());
    if (scheduled_block->source() == nullptr ||
        !scheduled_block->source()->IsProc()) {
      continue;
    }

    XLS_ASSIGN_OR_RETURN(
        (auto [changed_connections, connections]),
        LowerChannelsToConnectors(scheduled_block, ram_channel_names, options));
    changed |= changed_connections;

    XLS_ASSIGN_OR_RETURN(bool changed_io,
                         LowerIoToPorts(scheduled_block, connections,
                                        ram_channel_names, options, context));
    changed |= changed_io;
  }

  return changed;
}

}  // namespace xls::codegen
