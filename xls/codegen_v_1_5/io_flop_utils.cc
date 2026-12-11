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

#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/base/optimization.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/codegen/ram_configuration.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"

namespace xls::codegen {

namespace {

// Returns true if registers on the data path of I/O flops should be reset.
bool ResetDataPath(Block* block, const BlockConversionPassOptions& options) {
  return block->GetResetPort().has_value() &&
         options.codegen_options.reset().has_value() &&
         options.codegen_options.reset()->reset_data_path();
}

// Adds a register between the node and all its downstream users.
// Returns the new register added.
absl::StatusOr<RegisterRead*> AddRegisterAfterNode(
    std::string_view name_prefix, std::optional<Node*> load_enable,
    bool reset_register, Node* node) {
  Block* block = node->function_base()->AsBlockOrDie();
  XLS_RET_CHECK(!reset_register || block->GetResetPort().has_value());

  Type* node_type = node->GetType();
  std::string name = absl::StrFormat("__%s_reg", name_prefix);

  std::optional<Value> reset_value;
  std::optional<Node*> reset_port;
  if (reset_register) {
    reset_value = ZeroOfType(node_type);
    reset_port = block->GetResetPort();
  }
  XLS_ASSIGN_OR_RETURN(Register * reg,
                       block->AddRegister(name, node_type, reset_value));

  XLS_ASSIGN_OR_RETURN(RegisterRead * reg_read,
                       block->MakeNodeWithName<RegisterRead>(
                           /*loc=*/node->loc(),
                           /*reg=*/reg,
                           /*name=*/name));

  XLS_RETURN_IF_ERROR(node->ReplaceUsesWith(reg_read));

  XLS_RETURN_IF_ERROR(block
                          ->MakeNode<RegisterWrite>(
                              /*loc=*/node->loc(),
                              /*data=*/node,
                              /*load_enable=*/load_enable,
                              /*reset=*/reset_port,
                              /*reg=*/reg)
                          .status());

  return reg_read;
}

// Replace load_en for the register with the given node.
absl::Status UpdateRegisterLoadEn(Node* load_en, Register* reg, Block* block) {
  XLS_ASSIGN_OR_RETURN(RegisterWrite * old_reg_write,
                       block->GetUniqueRegisterWrite(reg));

  XLS_RETURN_IF_ERROR(block
                          ->MakeNodeWithName<RegisterWrite>(
                              /*loc=*/old_reg_write->loc(),
                              /*data=*/old_reg_write->data(),
                              /*load_enable=*/load_en,
                              /*reset=*/old_reg_write->reset(),
                              /*reg=*/old_reg_write->GetRegister(),
                              /*name=*/old_reg_write->GetName())
                          .status());

  return block->RemoveNode(old_reg_write);
}

// Add a zero-latency buffer after a set of data/valid/ready signal.
//
// Latency: 0 cycles
// Capacity: 1
//
// Breaks the ready signal timing path, but allows combinational valid/data
// pass-through (zero latency).
//
// Logic will be inserted immediately after from_data and from node.
// Logic will be inserted immediately before from_rdy,
//   from_rdy must be a node with a single operand.
absl::Status AddZeroLatencyBufferToRDVNodes(Node* from_data, Node* from_valid,
                                            std::optional<Node*> from_rdy,
                                            std::string_view name_prefix,
                                            bool reset_data_path,
                                            Block* block) {
  bool has_ready = from_rdy.has_value();
  if (has_ready) {
    CHECK_EQ((*from_rdy)->operand_count(), 1);
  }

  // Add a node for load_enables (will be removed later).
  XLS_ASSIGN_OR_RETURN(Node * literal_1, block->MakeNode<xls::Literal>(
                                             SourceInfo(), Value(UBits(1, 1))));

  // Create data/valid and their skid counterparts.
  XLS_ASSIGN_OR_RETURN(
      RegisterRead * data_skid_reg_read,
      AddRegisterAfterNode(/*name_prefix=*/absl::StrCat(name_prefix, "_skid"),
                           /*load_enable=*/literal_1,
                           /*reset_register=*/reset_data_path, from_data));

  XLS_ASSIGN_OR_RETURN(
      RegisterRead * data_valid_skid_reg_read,
      AddRegisterAfterNode(
          /*name_prefix=*/absl::StrCat(name_prefix, "_valid_skid"),
          /*load_enable=*/literal_1,
          /*reset_register=*/block->GetResetPort().has_value(), from_valid));

  // If data_valid_skid_reg_read is 1, then data/valid outputs should
  // be selected from the skid set.
  XLS_ASSIGN_OR_RETURN(
      Node * to_valid,
      block->MakeNodeWithName<NaryOp>(
          /*loc=*/from_data->loc(),
          std::vector<Node*>{from_valid, data_valid_skid_reg_read}, Op::kOr,
          absl::StrCat(name_prefix, "_valid_or")));
  XLS_RETURN_IF_ERROR(data_valid_skid_reg_read->ReplaceUsesWith(to_valid));

  XLS_ASSIGN_OR_RETURN(
      Node * to_data,
      block->MakeNodeWithName<Select>(
          /*loc=*/from_data->loc(),
          /*selector=*/data_valid_skid_reg_read,
          /*cases=*/std::vector<Node*>{from_data, data_skid_reg_read},
          /*default_value=*/std::nullopt,
          /*name=*/absl::StrCat(name_prefix, "_select")));
  XLS_RETURN_IF_ERROR(data_skid_reg_read->ReplaceUsesWith(to_data));

  XLS_ASSIGN_OR_RETURN(
      Node * from_skid_rdy,
      block->MakeNodeWithName<UnOp>(
          /*loc=*/SourceInfo(), data_valid_skid_reg_read, Op::kNot,
          absl::StrCat(name_prefix, "_from_skid_rdy")));

  // Skid is loaded from 1st stage whenever
  //   a) the input is being read (input_ready_and_valid == 1) and
  //       --> which implies that the skid is invalid
  //   b) the output is not ready (to_is_ready == 0), if available
  std::vector<Node*> skid_data_load_en_srcs = {from_valid, from_skid_rdy};

  // Skid is reset to invalid (valid is set to zero) whenever
  //   a) skid is valid and
  //   b) output is ready, if available
  std::vector<Node*> skid_valid_set_zero_srcs = {data_valid_skid_reg_read};

  if (has_ready) {
    // Input can be accepted whenever the skid registers
    // are empty/invalid.
    Node* to_is_ready = (*from_rdy)->operand(0);
    XLS_RETURN_IF_ERROR((*from_rdy)->ReplaceOperandNumber(0, from_skid_rdy));
    XLS_ASSIGN_OR_RETURN(Node * to_is_not_rdy,
                         block->MakeNodeWithName<UnOp>(
                             /*loc=*/SourceInfo(), to_is_ready, Op::kNot,
                             absl::StrCat(name_prefix, "_to_is_not_rdy")));
    skid_data_load_en_srcs.push_back(to_is_not_rdy);
    skid_valid_set_zero_srcs.push_back(to_is_ready);
  }

  XLS_ASSIGN_OR_RETURN(
      Node * skid_data_load_en,
      block->MakeNodeWithName<NaryOp>(
          /*loc=*/SourceInfo(), skid_data_load_en_srcs, Op::kAnd,
          absl::StrCat(name_prefix, "_skid_data_load_en")));

  XLS_ASSIGN_OR_RETURN(
      Node * skid_valid_set_zero,
      block->MakeNodeWithName<NaryOp>(
          /*loc=*/SourceInfo(), skid_valid_set_zero_srcs, Op::kAnd,
          absl::StrCat(name_prefix, "_skid_valid_set_zero")));

  // Skid valid changes from 0 to 1 (load), or 1 to 0 (set zero).
  XLS_ASSIGN_OR_RETURN(
      Node * skid_valid_load_en,
      block->MakeNodeWithName<NaryOp>(
          /*loc=*/SourceInfo(),
          std::vector<Node*>{skid_data_load_en, skid_valid_set_zero}, Op::kOr,
          absl::StrCat(name_prefix, "_skid_valid_load_en")));

  XLS_RETURN_IF_ERROR(UpdateRegisterLoadEn(
      skid_data_load_en, data_skid_reg_read->GetRegister(), block));

  XLS_ASSIGN_OR_RETURN(
      RegisterWrite * data_valid_skid_reg_write,
      block->GetUniqueRegisterWrite(data_valid_skid_reg_read->GetRegister()));

  // If the skid valid is being set
  //   - If it's being set to 1, then the input is being read,
  //     and the prior data is being stored into the skid
  //   - If it's being set to 0, then the input is not being read
  //     and we are clearing the skid and sending the data to the output
  // this implies that
  //   skid_valid := skid_valid_load_en ? !skid_valid : skid_valid
  XLS_RETURN_IF_ERROR(data_valid_skid_reg_write->ReplaceOperandNumber(
      RegisterWrite::kDataOperand, from_skid_rdy));
  XLS_RETURN_IF_ERROR(UpdateRegisterLoadEn(
      skid_valid_load_en, data_valid_skid_reg_read->GetRegister(), block));

  return absl::OkStatus();
}

// Add flops after the data/valid of a set of three data, valid, and ready
// nodes.
//
// Latency: 1 cycle
// Capacity: 1
//
// Breaks the valid/data timing paths, but leaves the ready path combinational.
// Lower area than a skid buffer, but propagates a timing path backwards.
//
// Logic will be inserted immediately after from_data and from node.
// Logic will be inserted immediately before from_rdy,
//   from_rdy must be a node with a single operand.
//
absl::Status AddRegisterToRDVNodes(Node* from_data, Node* from_valid,
                                   std::optional<Node*> from_rdy,
                                   std::string_view name_prefix,
                                   bool reset_data_path, Block* block) {
  XLS_ASSIGN_OR_RETURN(
      RegisterRead * data_reg_read,
      AddRegisterAfterNode(/*name_prefix=*/name_prefix,
                           /*load_enable=*/std::nullopt,
                           /*reset_register=*/reset_data_path, from_data));
  XLS_ASSIGN_OR_RETURN(
      RegisterRead * valid_reg_read,
      AddRegisterAfterNode(/*name_prefix=*/absl::StrCat(name_prefix, "_valid"),
                           /*load_enable=*/std::nullopt,
                           /*reset_register=*/block->GetResetPort().has_value(),
                           from_valid));

  // 2. Construct and update the ready signal.
  Register* data_reg = data_reg_read->GetRegister();
  Register* valid_reg = valid_reg_read->GetRegister();

  std::string not_valid_name = absl::StrCat(name_prefix, "_valid_inv");
  XLS_ASSIGN_OR_RETURN(
      Node * not_valid,
      block->MakeNodeWithName<UnOp>(/*loc=*/SourceInfo(), valid_reg_read,
                                    Op::kNot, not_valid_name));

  Node* flop_rdy = nullptr;
  if (from_rdy.has_value()) {
    CHECK_EQ((*from_rdy)->operand_count(), 1);
    Node* from_rdy_src = (*from_rdy)->operand(0);

    // The flop is ready to receive new data if it's draining OR empty.
    XLS_ASSIGN_OR_RETURN(
        flop_rdy, block->MakeNodeWithName<NaryOp>(
                      /*loc=*/SourceInfo(),
                      absl::MakeConstSpan({from_rdy_src, not_valid}), Op::kOr,
                      absl::StrCat(name_prefix, "_flop_rdy")));
    XLS_RETURN_IF_ERROR((*from_rdy)->ReplaceOperandNumber(0, flop_rdy));
  }

  Node* data_load_en = nullptr;
  if (flop_rdy == nullptr) {
    // No backpressure, so the data just loads whenever the input is valid.
    data_load_en = from_valid;
  } else {
    // The data loads whenever the input is valid & we're ready to receive it.
    XLS_ASSIGN_OR_RETURN(
        data_load_en,
        block->MakeNodeWithName<NaryOp>(
            /*loc=*/SourceInfo(), absl::MakeConstSpan({from_valid, flop_rdy}),
            Op::kAnd, absl::StrCat(name_prefix, "_load_en")));
  }

  // 3. Update load enables for the data and valid registers.
  XLS_RETURN_IF_ERROR(UpdateRegisterLoadEn(data_load_en, data_reg, block));
  if (flop_rdy != nullptr) {
    XLS_RETURN_IF_ERROR(UpdateRegisterLoadEn(flop_rdy, valid_reg, block));
  }

  return absl::OkStatus();
}

// Add a skid buffer after the a set of data/valid/ready signal.
//
// Latency: 1 cycle
// Capacity: 2
//
// Breaks timing paths on all signals (ready, valid, and data) while maintaining
// full throughput (1 data per cycle).
//
// Logic will be inserted immediately after from_data and from node.
// Logic will be inserted immediately before from_rdy,
//   from_rdy must be a node with a single operand.
absl::Status AddSkidBufferToRDVNodes(Node* from_data, Node* from_valid,
                                     std::optional<Node*> from_rdy,
                                     std::string_view name_prefix,
                                     bool reset_data_path, Block* block) {
  // A skid buffer is composed of a zero-latency buffer (skid) fed by a
  // simple pipeline register.
  //
  //   [Data/Valid] -> [Register] -> [Skid Buffer] -> [Output]
  //
  // Note that the order of insertion is important because AddRegister... and
  // AddZeroLatency... both insert logic *at the location* of the inputs.
  //
  // If we insert the ZeroLatency buffer first, it consumes the original inputs.
  // Then if we insert the Register buffer on the *same* original inputs, it
  // effectively places the register *upstream* of the skid buffer, which is
  // exactly what we want.
  XLS_RETURN_IF_ERROR(AddZeroLatencyBufferToRDVNodes(
      from_data, from_valid, from_rdy, name_prefix, reset_data_path, block));

  XLS_RETURN_IF_ERROR(AddRegisterToRDVNodes(
      from_data, from_valid, from_rdy, name_prefix, reset_data_path, block));

  return absl::OkStatus();
}

absl::Status AddFlopToRDVNodes(FlopKind flop_kind, Node* data, Node* valid,
                               std::optional<Node*> ready,
                               std::string_view name_prefix,
                               bool reset_data_path, Block* block) {
  switch (flop_kind) {
    case FlopKind::kZeroLatency:
      return AddZeroLatencyBufferToRDVNodes(data, valid, ready, name_prefix,
                                            reset_data_path, block);
    case FlopKind::kSkid:
      return AddSkidBufferToRDVNodes(data, valid, ready, name_prefix,
                                     reset_data_path, block);
    case FlopKind::kFlop:
      return AddRegisterToRDVNodes(data, valid, ready, name_prefix,
                                   reset_data_path, block);
    case FlopKind::kNone:
      return absl::OkStatus();
  }
  ABSL_UNREACHABLE();
  return absl::InternalError(
      absl::StrFormat("Unknown flop kind %d", flop_kind));
}

}  // namespace

absl::flat_hash_set<std::string> GetRamChannelNames(
    const BlockConversionPassOptions& options) {
  absl::flat_hash_set<std::string> ram_channel_names;
  for (const ::xls::verilog::RamConfiguration& ram_config :
       options.codegen_options.ram_configurations()) {
    if (std::holds_alternative<::xls::verilog::Ram1RWConfiguration>(
            ram_config)) {
      const auto& config =
          std::get<::xls::verilog::Ram1RWConfiguration>(ram_config);
      ram_channel_names.insert(
          config.rw_port_configuration().request_channel_name);
      ram_channel_names.insert(
          config.rw_port_configuration().response_channel_name);
      ram_channel_names.insert(
          config.rw_port_configuration().write_completion_channel_name);
    } else if (std::holds_alternative<::xls::verilog::Ram1R1WConfiguration>(
                   ram_config)) {
      const auto& config =
          std::get<::xls::verilog::Ram1R1WConfiguration>(ram_config);
      ram_channel_names.insert(
          config.r_port_configuration().request_channel_name);
      ram_channel_names.insert(
          config.r_port_configuration().response_channel_name);
      ram_channel_names.insert(
          config.w_port_configuration().request_channel_name);
      ram_channel_names.insert(
          config.w_port_configuration().write_completion_channel_name);
    }
  }
  return ram_channel_names;
}

absl::Status AddIOFlopsForReceive(Block* block, FlopKind flop_kind,
                                  ChannelKind channel_kind,
                                  std::string_view channel_name, Node* data,
                                  std::optional<Node*> valid,
                                  std::optional<Node*> ready,
                                  std::optional<Node*> consumer_ready,
                                  const BlockConversionPassOptions& options) {
  const bool reset_data_path = ResetDataPath(block, options);
  // NOTE: We control the flop insertion for single-value channels globally,
  // ignoring the flop_kind parameter. This matches the behavior in codegen v1.
  if (channel_kind == ChannelKind::kSingleValue) {
    if (options.codegen_options.flop_inputs() &&
        options.codegen_options.flop_single_value_channels()) {
      return AddRegisterAfterNode(/*name_prefix=*/data->GetName(),
                                  /*load_enable=*/std::nullopt,
                                  /*reset_register=*/reset_data_path, data)
          .status();
    }
    // No flops needed
    return absl::OkStatus();
  }
  CHECK_EQ(channel_kind, ChannelKind::kStreaming);
  if (flop_kind == FlopKind::kNone) {
    return absl::OkStatus();
  }
  XLS_RET_CHECK(valid.has_value()) << "Streaming receive on channel `"
                                   << channel_name << "` has no valid signal.";

  std::optional<Node*> from_rdy = ready;
  if (!ready.has_value() && consumer_ready.has_value()) {
    // This is a kValidData receive; the consumer is ready exactly if the
    // operation is being committed.
    //
    // We wrap the commit signal in an identity operation to make sure later
    // operations don't interfere with it by trying to patch the signal.
    XLS_ASSIGN_OR_RETURN(
        from_rdy, block->MakeNodeWithName<UnOp>(
                      /*loc=*/SourceInfo(), *consumer_ready, Op::kIdentity,
                      absl::StrCat(channel_name, "_consumer_ready")));
  }
  return AddFlopToRDVNodes(flop_kind, data, *valid, from_rdy, channel_name,
                           reset_data_path, block);
}

absl::Status AddIOFlopsForSend(Block* block, FlopKind flop_kind,
                               ChannelKind channel_kind,
                               std::string_view channel_name, Node* data,
                               std::optional<Node*> valid,
                               std::optional<Node*> ready,
                               const BlockConversionPassOptions& options) {
  // NOTE: We control the flop insertion for single-value channels globally,
  // ignoring the flop_kind parameter. This matches the behavior in codegen v1.
  if (channel_kind == ChannelKind::kSingleValue) {
    if (options.codegen_options.flop_outputs() &&
        options.codegen_options.flop_single_value_channels()) {
      flop_kind = FlopKind::kFlop;
    } else {
      flop_kind = FlopKind::kNone;
    }
  }

  if (flop_kind == FlopKind::kNone) {
    return absl::OkStatus();
  }

  const bool should_flop =
      channel_kind == ChannelKind::kStreaming ||
      (channel_kind == ChannelKind::kSingleValue &&
       options.codegen_options.flop_outputs() &&
       options.codegen_options.flop_single_value_channels());
  if (!should_flop) {
    return absl::OkStatus();
  }

  const bool reset_data_path = ResetDataPath(block, options);
  std::string data_buf_name = absl::StrFormat("__%s_buf", channel_name);
  XLS_ASSIGN_OR_RETURN(
      Node * output_port_data_buf,
      block->MakeNodeWithName<UnOp>(/*loc=*/SourceInfo(), data->operand(0),
                                    Op::kIdentity, data_buf_name));
  XLS_RETURN_IF_ERROR(data->ReplaceOperandNumber(0, output_port_data_buf));

  if (channel_kind == ChannelKind::kSingleValue) {
    // We just need to flop the outgoing data, adding a register after the data
    // signal.
    return AddRegisterAfterNode(/*name_prefix=*/data->GetName(),
                                /*load_enable=*/std::nullopt,
                                /*reset_register=*/reset_data_path,
                                output_port_data_buf)
        .status();
  }
  CHECK_EQ(channel_kind, ChannelKind::kStreaming);
  CHECK(valid.has_value());
  // Re-calculate the port name for valid/ready to match what
  // StreamingIOName does (suffixing based on port type/etc), or just
  // use the name of the node.
  std::string valid_buf_name = absl::StrFormat("__%s_buf", (*valid)->GetName());
  std::optional<Node*> output_port_ready_buf;
  if (ready.has_value()) {
    std::string ready_buf_name =
        absl::StrFormat("__%s_buf", (*ready)->GetName());
    XLS_ASSIGN_OR_RETURN(
        output_port_ready_buf,
        block->MakeNodeWithName<UnOp>(/*loc=*/SourceInfo(), *ready,
                                      Op::kIdentity, ready_buf_name));

    XLS_RETURN_IF_ERROR((*ready)->ReplaceUsesWith(*output_port_ready_buf));
  }

  XLS_ASSIGN_OR_RETURN(
      Node * output_port_valid_buf,
      block->MakeNodeWithName<UnOp>(/*loc=*/SourceInfo(), (*valid)->operand(0),
                                    Op::kIdentity, valid_buf_name));
  XLS_RETURN_IF_ERROR((*valid)->ReplaceOperandNumber(0, output_port_valid_buf));

  return AddFlopToRDVNodes(flop_kind, output_port_data_buf,
                           output_port_valid_buf, output_port_ready_buf,
                           channel_name, reset_data_path, block);
}

absl::Status AddIOFlopsForChannelPorts(
    Block* block, const ChannelPortMetadata& metadata,
    const BlockConversionPassOptions& options,
    std::optional<Node*> consumer_ready) {
  XLS_RET_CHECK(metadata.data_port.has_value())
      << "Channel `" << metadata.channel_name << "` has no data port.";
  XLS_ASSIGN_OR_RETURN(Node * data, block->GetPortNode(*metadata.data_port));
  std::optional<Node*> valid;
  if (metadata.valid_port.has_value()) {
    XLS_ASSIGN_OR_RETURN(valid, block->GetPortNode(*metadata.valid_port));
  }
  std::optional<Node*> ready;
  if (metadata.ready_port.has_value()) {
    XLS_ASSIGN_OR_RETURN(ready, block->GetPortNode(*metadata.ready_port));
  }
  switch (metadata.direction) {
    case ChannelDirection::kReceive:
      return AddIOFlopsForReceive(block, metadata.flop_kind,
                                  metadata.channel_kind, metadata.channel_name,
                                  data, valid, ready, consumer_ready, options);
    case ChannelDirection::kSend:
      return AddIOFlopsForSend(block, metadata.flop_kind, metadata.channel_kind,
                               metadata.channel_name, data, valid, ready,
                               options);
  }
  ABSL_UNREACHABLE();
  return absl::InternalError(
      absl::StrFormat("Unknown channel direction %d", metadata.direction));
}

}  // namespace xls::codegen
