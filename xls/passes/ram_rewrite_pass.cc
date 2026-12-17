// Copyright 2023 The XLS Authors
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

#include "xls/passes/ram_rewrite_pass.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/name_uniquer.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc.h"
#include "xls/ir/proc_instantiation.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"

namespace xls {
namespace {

// Describes a channel used for communicating with a RAM.
struct RamChannel {
  RamLogicalChannel logical_channel;
  ChannelRef channel_ref;
};

// A btree is used for stable iteration.
using RamChannelMap = absl::btree_map<RamLogicalChannel, RamChannel>;

// Data structure gathering together information about a RAM prior to
// rewriting.
struct RamMetadata {
  const RamRewrite& rewrite;
  RamChannelMap channel_map;
  ChannelStrictness strictness;
  Type* data_type;
  // The name of the proc interfacing to the RAM (for proc-scoped channels
  // only).
  std::optional<Proc*> proc_scope;
};

// Returns the channel with the given name. If `proc_scope` is defined then a
// proc-scoped ChannelInterface is returned, otherwise a global channel is
// returned.
absl::StatusOr<ChannelRef> GetChannelRef(Package* p, std::string_view name,
                                         ChannelDirection direction,
                                         std::optional<Proc*> proc_scope) {
  if (proc_scope.has_value()) {
    XLS_RET_CHECK(p->ChannelsAreProcScoped());
    return proc_scope.value()->GetChannelInterface(name, direction);
  }
  XLS_RET_CHECK(!p->ChannelsAreProcScoped());
  return p->GetChannel(name);
}

absl::StatusOr<std::optional<Type*>> DataTypeFromChannelType(
    Type* channel_type, RamLogicalChannel logical_channel) {
  switch (logical_channel) {
    case RamLogicalChannel::kAbstractReadReq: {
      return std::nullopt;
    }
    case RamLogicalChannel::kAbstractReadResp: {
      if (!channel_type->IsTuple() ||
          channel_type->AsTupleOrDie()->size() != 1) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Abstract read resp must be tuple type with 1 element, got %s",
            channel_type->ToString()));
      }
      // data is the only element
      return channel_type->AsTupleOrDie()->element_type(0);
    }
    case RamLogicalChannel::kAbstractWriteReq: {
      if (!channel_type->IsTuple() ||
          channel_type->AsTupleOrDie()->size() != 3) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Abstract write req must be tuple type with 3 elements, got %s",
            channel_type->ToString()));
      }
      // data is the second element
      return channel_type->AsTupleOrDie()->element_type(1);
    }
    case RamLogicalChannel::k1RWReq: {
      if (!channel_type->IsTuple() ||
          channel_type->AsTupleOrDie()->size() != 4) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "1RW write req must be tuple type with 4 elements, got %s",
            channel_type->ToString()));
      }
      // data is the second element
      return channel_type->AsTupleOrDie()->element_type(1);
    }
    case RamLogicalChannel::k1RWResp: {
      if (!channel_type->IsTuple() ||
          channel_type->AsTupleOrDie()->size() != 1) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "1RW read resp must be tuple type with 1 element, got %s",
            channel_type->ToString()));
      }
      // data is the only element
      return channel_type->AsTupleOrDie()->element_type(0);
    }
    case RamLogicalChannel::k1R1WReadReq: {
      return std::nullopt;
    }
    case RamLogicalChannel::k1R1WReadResp: {
      if (!channel_type->IsTuple() ||
          channel_type->AsTupleOrDie()->size() != 1) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "1R1W read resp must be tuple type with 1 element, got %s",
            channel_type->ToString()));
      }
      // data is the only element
      return channel_type->AsTupleOrDie()->element_type(0);
    }
    case RamLogicalChannel::k1R1WWriteReq: {
      // write req is (addr, data, mask)
      if (!channel_type->IsTuple() ||
          channel_type->AsTupleOrDie()->size() != 3) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "1R1W write req must be tuple type with 3 elements, got %s",
            channel_type->ToString()));
      }
      // data is the second element
      return channel_type->AsTupleOrDie()->element_type(1);
    }
    case RamLogicalChannel::kWriteCompletion: {
      return std::nullopt;
    }
  }
}

absl::StatusOr<Type*> DataTypeFromChannels(
    const absl::btree_map<RamLogicalChannel, ChannelRef>& logical_to_channels) {
  std::optional<Type*> data_type;

  for (const auto& [logical_channel, channel_ref] : logical_to_channels) {
    XLS_ASSIGN_OR_RETURN(
        std::optional<Type*> new_data_type,
        DataTypeFromChannelType(ChannelRefType(channel_ref), logical_channel));
    if (data_type.has_value()) {
      if (new_data_type.has_value() &&
          !data_type.value()->IsEqualTo(new_data_type.value())) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Multiple data types detected, %s!=%s.",
            data_type.value()->ToString(), new_data_type.value()->ToString()));
      }
    } else {
      data_type = new_data_type;
    }
  }

  if (!data_type.has_value()) {
    return absl::InvalidArgumentError("No data type found in channels.");
  }
  return data_type.value();
}

absl::StatusOr<RamMetadata> GetRamMetadata(Package* p,
                                           std::optional<Proc*> proc_scope,
                                           const RamRewrite& rewrite) {
  absl::btree_map<RamLogicalChannel, ChannelRef> logical_channels;
  for (auto& [logical_name, physical_name] :
       rewrite.from_channels_logical_to_physical) {
    XLS_ASSIGN_OR_RETURN(RamLogicalChannel logical_channel,
                         RamLogicalChannelFromName(logical_name));
    XLS_ASSIGN_OR_RETURN(
        ChannelRef resolved_channel,
        GetChannelRef(p, physical_name,
                      GetRamLogicalChannelDirection(logical_channel),
                      proc_scope));
    auto [_, inserted] =
        logical_channels.insert({logical_channel, resolved_channel});
    XLS_RET_CHECK(inserted);
  }
  XLS_ASSIGN_OR_RETURN(Type * data_type,
                       DataTypeFromChannels(logical_channels));

  std::vector<ChannelStrictness> strictnesses;
  for (auto& [_, base_channel_ref] : logical_channels) {
    std::optional<ChannelStrictness> strictness =
        ChannelRefStrictness(base_channel_ref);
    XLS_RET_CHECK(strictness.has_value());
    strictnesses.push_back(strictness.value());
  }
  CHECK(!strictnesses.empty());
  CHECK(std::equal(strictnesses.begin() + 1, strictnesses.end(),
                   strictnesses.begin()));
  ChannelStrictness strictness = strictnesses.front();

  RamChannelMap channel_map;
  for (auto& [logical_channel, channel_ref] : logical_channels) {
    channel_map[logical_channel] = RamChannel{
        .logical_channel = logical_channel,
        .channel_ref = channel_ref,
    };
  }
  return RamMetadata{.rewrite = rewrite,
                     .channel_map = std::move(channel_map),
                     .strictness = strictness,
                     .data_type = data_type,
                     .proc_scope = proc_scope};
}

absl::StatusOr<RamChannel> CreateRamChannel(
    RamLogicalChannel logical_channel, Package* p, const RamMetadata& metadata,
    std::string_view name, Type* type, absl::Span<const Value> initial_values,
    std::optional<FifoConfig> fifo_config, FlowControl flow_control,
    ChannelStrictness strictness) {
  ChannelDirection direction = GetRamLogicalChannelDirection(logical_channel);
  if (metadata.proc_scope.has_value()) {
    XLS_RET_CHECK(p->ChannelsAreProcScoped());
    XLS_ASSIGN_OR_RETURN(ChannelInterface * channel_ref,
                         metadata.proc_scope.value()->AddInterfaceChannel(
                             name, direction, type, ChannelKind::kStreaming,
                             flow_control, strictness));

    return RamChannel{
        .logical_channel = logical_channel,
        .channel_ref = channel_ref,
    };
  }
  XLS_RET_CHECK(!p->ChannelsAreProcScoped());
  XLS_ASSIGN_OR_RETURN(
      Channel * channel,
      p->CreateStreamingChannel(
          name,
          direction == ChannelDirection::kSend ? ChannelOps::kSendOnly
                                               : ChannelOps::kReceiveOnly,
          type, initial_values, fifo_config, flow_control, strictness));
  return RamChannel{.logical_channel = logical_channel, .channel_ref = channel};
}

// Extract and returns the elements of `node`.
//
// Raises an error if `node` is not a Tuple with element types from
// `expected_type`. If an element of `expected_type` is nullopt, it matches
// anything.
template <size_t N>
absl::StatusOr<std::array<Node*, N>> ExtractTupleElements(
    Node* node,
    const std::array<std::optional<Type* const>, N>& expected_element_types,
    std::string_view tuple_name,
    const std::array<const std::string_view, N>& element_names = {}) {
  if (!node->GetType()->IsTuple()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected node %s in %s to have tuple type, but got type %s.",
        node->ToString(), tuple_name, node->GetType()->ToString()));
  }
  TupleType* node_type = node->GetType()->AsTupleOrDie();

  std::array<Node*, N> elements;

  for (int64_t idx = 0; idx < expected_element_types.size(); ++idx) {
    if (expected_element_types[idx].has_value()) {
      if (!expected_element_types[idx].value()->IsEqualTo(
              node_type->element_type(idx))) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Expected %s (tuple %s element %d of %d) to have type %s, got %s.",
            element_names[idx], tuple_name, idx, expected_element_types.size(),
            expected_element_types[idx].value()->ToString(),
            node_type->element_type(idx)->ToString()));
      }
    }
    XLS_ASSIGN_OR_RETURN(
        elements[idx],
        node->function_base()->MakeNode<TupleIndex>(node->loc(), node, idx));
  }
  return elements;
}

// Returns a mapping from logical names to channels for a new ram with config
// ram_config.
//
// If a model builder is supplied, invoke it and add the result to the current
// package. If a model builder is not supplied, call MakeChannels() to directly
// create bare channels for the given config.
absl::StatusOr<RamChannelMap> CreateChannelsForNewRam(
    Package* p, const RamMetadata& metadata) {
  RamChannelMap channels;

  int64_t addr_width = metadata.rewrite.to_config.addr_width();
  int64_t data_width = metadata.data_type->GetFlatBitCount();

  Type* addr_type = p->GetBitsType(addr_width);
  Type* mask_type =
      GetMaskType(p, metadata.rewrite.to_config.mask_width(data_width));

  switch (metadata.rewrite.to_config.kind) {
    case RamKind::kAbstract: {
      Type* read_req_type = p->GetTupleType({addr_type, mask_type});
      Type* read_resp_type = p->GetTupleType({metadata.data_type});
      Type* write_req_type =
          p->GetTupleType({addr_type, metadata.data_type, mask_type});
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::kAbstractReadReq],
          CreateRamChannel(
              RamLogicalChannel::kAbstractReadReq, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_read_req"),
              read_req_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));

      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::kAbstractReadResp],
          CreateRamChannel(
              RamLogicalChannel::kAbstractReadResp, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_read_resp"),
              read_resp_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::kAbstractWriteReq],
          CreateRamChannel(
              RamLogicalChannel::kAbstractWriteReq, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_write_req"),
              write_req_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::kWriteCompletion],
          CreateRamChannel(RamLogicalChannel::kWriteCompletion, p, metadata,
                           absl::StrCat(metadata.rewrite.to_name_prefix,
                                        "_write_completion"),
                           p->GetTupleType({}),
                           /*initial_values=*/{},
                           /*fifo_config=*/
                           FifoConfig(/*depth=*/0, /*bypass=*/true,
                                      /*register_push_outputs=*/false,
                                      /*register_pop_outputs=*/false),
                           /*flow_control=*/FlowControl::kReadyValid,
                           /*strictness=*/metadata.strictness));
      break;
    }
    case RamKind::k1RW: {
      Type* bool_type = p->GetBitsType(1);
      Type* req_type =
          p->GetTupleType({addr_type, metadata.data_type, mask_type, mask_type,
                           bool_type, bool_type});
      Type* resp_type = p->GetTupleType({metadata.data_type});
      Type* empty_tuple_type = p->GetTupleType({});

      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::k1RWReq],
          CreateRamChannel(
              RamLogicalChannel::k1RWReq, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_req"), req_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::k1RWResp],
          CreateRamChannel(
              RamLogicalChannel::k1RWResp, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_resp"), resp_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));

      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::kWriteCompletion],
          CreateRamChannel(RamLogicalChannel::kWriteCompletion, p, metadata,
                           absl::StrCat(metadata.rewrite.to_name_prefix,
                                        "_write_completion"),
                           empty_tuple_type,
                           /*initial_values=*/{},
                           /*fifo_config=*/
                           FifoConfig(/*depth=*/0, /*bypass=*/true,
                                      /*register_push_outputs=*/false,
                                      /*register_pop_outputs=*/false),
                           /*flow_control=*/FlowControl::kReadyValid,
                           /*strictness=*/metadata.strictness));
      break;
    }
    case RamKind::k1R1W: {
      Type* read_req_type = p->GetTupleType({addr_type, mask_type});
      Type* read_resp_type = p->GetTupleType({metadata.data_type});
      Type* write_req_type =
          p->GetTupleType({addr_type, metadata.data_type, mask_type});
      Type* empty_tuple_type = p->GetTupleType({});

      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::k1R1WReadReq],
          CreateRamChannel(
              RamLogicalChannel::k1R1WReadReq, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_read_req"),
              read_req_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::k1R1WReadResp],
          CreateRamChannel(
              RamLogicalChannel::k1R1WReadResp, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_read_resp"),
              read_resp_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::k1R1WWriteReq],
          CreateRamChannel(
              RamLogicalChannel::k1R1WWriteReq, p, metadata,
              absl::StrCat(metadata.rewrite.to_name_prefix, "_write_req"),
              write_req_type,
              /*initial_values=*/{},
              /*fifo_config=*/
              FifoConfig(/*depth=*/0, /*bypass=*/true,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false),
              /*flow_control=*/FlowControl::kReadyValid,
              /*strictness=*/metadata.strictness));
      XLS_ASSIGN_OR_RETURN(
          channels[RamLogicalChannel::kWriteCompletion],
          CreateRamChannel(RamLogicalChannel::kWriteCompletion, p, metadata,
                           absl::StrCat(metadata.rewrite.to_name_prefix,
                                        "_write_completion"),
                           empty_tuple_type,
                           /*initial_values=*/{},
                           /*fifo_config=*/
                           FifoConfig(/*depth=*/0, /*bypass=*/true,
                                      /*register_push_outputs=*/false,
                                      /*register_pop_outputs=*/false),
                           /*flow_control=*/FlowControl::kReadyValid,
                           /*strictness=*/metadata.strictness));
      break;
    }
    default: {
      return absl::UnimplementedError(
          absl::StrFormat("Cannot create channels for kind %s",
                          RamKindToString(metadata.rewrite.to_config.kind)));
    }
  }
  return channels;
}

// Map channels logical names from one ram kind to another, e.g. an abstract
// RAM's "read_req" channel should be rewritten to a 1RW RAM's "req" channel.
//
// TODO(rigge): do actual scheduling instead of this simple mapping.
absl::StatusOr<RamLogicalChannel> MapChannel(RamKind from_kind,
                                             RamLogicalChannel logical_channel,
                                             RamKind to_kind) {
  switch (from_kind) {
    case RamKind::kAbstract: {
      switch (to_kind) {
        case RamKind::k1RW: {
          switch (logical_channel) {
            case RamLogicalChannel::kAbstractReadReq:
            case RamLogicalChannel::kAbstractWriteReq:
              return RamLogicalChannel::k1RWReq;
            case RamLogicalChannel::kAbstractReadResp:
              return RamLogicalChannel::k1RWResp;
            case RamLogicalChannel::kWriteCompletion:
              return RamLogicalChannel::kWriteCompletion;
            default:
              return absl::InvalidArgumentError(
                  absl::StrFormat("Invalid logical channel %s for RAM kind %s.",
                                  RamLogicalChannelName(logical_channel),
                                  RamKindToString(from_kind)));
          }
        }
        case RamKind::k1R1W: {
          switch (logical_channel) {
            case RamLogicalChannel::kAbstractReadReq:
              return RamLogicalChannel::k1R1WReadReq;
            case RamLogicalChannel::kAbstractReadResp:
              return RamLogicalChannel::k1R1WReadResp;
            case RamLogicalChannel::kAbstractWriteReq:
              return RamLogicalChannel::k1R1WWriteReq;
            case RamLogicalChannel::kWriteCompletion:
              return RamLogicalChannel::kWriteCompletion;
            default:
              return absl::InvalidArgumentError(
                  absl::StrFormat("Invalid logical channel %s for RAM kind %s.",
                                  RamLogicalChannelName(logical_channel),
                                  RamKindToString(from_kind)));
          }
        }
        default: {
          return absl::UnimplementedError(absl::StrFormat(
              "Channel scheduling not implemented from kind %s to %s.",
              RamKindToString(from_kind), RamKindToString(to_kind)));
        }
      }
    }
    default: {
      return absl::UnimplementedError(absl::StrFormat(
          "Channel scheduling not implemented from kind %s to %s.",
          RamKindToString(from_kind), RamKindToString(to_kind)));
    }
  }
}

// Repack a tuple going into a send or coming out of a receive from one ram
// config to another. For example, an abstract RAM's read_req with (addr, mask)
// will be mapped to a 1RW RAM's req with (addr, data, we=0, re=1).
// It is recommended for new kinds of RAMs that any functionality more
// complicated than repacking, adding literals, dropping entries, or very simple
// operations be implemented in a wrapper proc rather than here if at all
// possible.
absl::StatusOr<Node*> RepackPayload(FunctionBase* fb, Node* operand,
                                    RamLogicalChannel logical_channel,
                                    const RamConfig& from_config,
                                    const RamConfig& to_config,
                                    Type* data_type) {
  Type* addr_type = fb->package()->GetBitsType(from_config.addr_width());
  int64_t data_width = data_type->GetFlatBitCount();
  Type* mask_type =
      GetMaskType(fb->package(), from_config.mask_width(data_width));
  Type* token_type = fb->package()->GetTokenType();

  if (from_config.kind == RamKind::kAbstract &&
      to_config.kind == RamKind::k1RW) {
    switch (logical_channel) {
      case RamLogicalChannel::kAbstractReadReq: {
        // Abstract read_req is (addr, mask).
        XLS_ASSIGN_OR_RETURN(
            auto addr_and_read_mask,
            ExtractTupleElements<2>(operand, {addr_type, mask_type}, "read_req",
                                    {"addr", "mask"}));
        auto& [addr, read_mask] = addr_and_read_mask;

        // Data can be anything on read, make a zero literal.
        XLS_ASSIGN_OR_RETURN(
            auto* data,
            fb->MakeNode<Literal>(operand->loc(), ZeroOfType(data_type)));
        // Write mask is unused on read req, make a zero literal.
        XLS_ASSIGN_OR_RETURN(
            auto* write_mask,
            fb->MakeNode<Literal>(operand->loc(), ZeroOfType(mask_type)));
        // Make a 0 and 1 literal for we and we, respectively.
        XLS_ASSIGN_OR_RETURN(
            auto* we, fb->MakeNode<Literal>(operand->loc(),
                                            Value(UBits(0, /*bit_count=*/1))));
        XLS_ASSIGN_OR_RETURN(
            auto* re, fb->MakeNode<Literal>(operand->loc(),
                                            Value(UBits(1, /*bit_count=*/1))));
        // TODO(rigge): update when 1RW supports mask.
        return fb->MakeNode<Tuple>(
            operand->loc(),
            std::vector<Node*>{addr, data, write_mask, read_mask, we, re});
      }
      case RamLogicalChannel::kAbstractReadResp: {
        // Abstract read_req is (tok, (data)), same for abstract and 1RW.
        // We'll extract the elements to check their type, but we aren't
        // actually repacking so we'll discard them when we're done.
        XLS_ASSIGN_OR_RETURN(
            auto tok_and_data_tuple,
            ExtractTupleElements<2>(
                operand, {token_type, fb->package()->GetTupleType({data_type})},
                "read_resp", {"token", "data"}));
        auto& [tok, data_tuple] = tok_and_data_tuple;
        XLS_RETURN_IF_ERROR(fb->RemoveNode(tok));
        XLS_RETURN_IF_ERROR(fb->RemoveNode(data_tuple));

        // After we're sure the type is OK, simply return unaltered.
        return operand;
      }
      case RamLogicalChannel::kAbstractWriteReq: {
        // Abstract write_req is (addr, data, mask). First, check operand's
        // type.
        XLS_ASSIGN_OR_RETURN(
            auto addr_data_and_write_mask,
            ExtractTupleElements<3>(operand, {addr_type, data_type, mask_type},
                                    "write_req", {"addr", "data", "mask"}));
        auto& [addr, data, write_mask] = addr_data_and_write_mask;
        // Read mask is unused on read req, make a zero literal.
        XLS_ASSIGN_OR_RETURN(
            auto* read_mask,
            fb->MakeNode<Literal>(operand->loc(), ZeroOfType(mask_type)));
        XLS_ASSIGN_OR_RETURN(
            auto* we, fb->MakeNode<Literal>(operand->loc(),
                                            Value(UBits(1, /*bit_count=*/1))));
        XLS_ASSIGN_OR_RETURN(
            auto* re, fb->MakeNode<Literal>(operand->loc(),
                                            Value(UBits(0, /*bit_count=*/1))));
        // TODO(rigge): update when 1RW supports mask.
        return fb->MakeNode<Tuple>(
            operand->loc(),
            std::vector<Node*>{addr, data, write_mask, read_mask, we, re});
      }
      case RamLogicalChannel::kWriteCompletion: {
        // write_completion is (tok, ()). First, check operand's type.
        XLS_RETURN_IF_ERROR(ExtractTupleElements<2>(
                                operand,
                                {token_type, fb->package()->GetTupleType({})},
                                "write_completion", {"token", "empty_tuple"})
                                .status());
        // After we're sure the type is OK, simply return unaltered.
        return operand;
      }
      default: {
        return absl::InvalidArgumentError(
            absl::StrFormat("Invalid logical channel %s for RAM kind %s.",
                            RamLogicalChannelName(logical_channel),
                            RamKindToString(from_config.kind)));
      }
    }
  }
  if (from_config.kind == RamKind::kAbstract &&
      to_config.kind == RamKind::k1R1W) {
    switch (logical_channel) {
      case RamLogicalChannel::kAbstractReadReq:
      case RamLogicalChannel::kAbstractReadResp:
      case RamLogicalChannel::kAbstractWriteReq:
      case RamLogicalChannel::kWriteCompletion:
        return operand;
      default:
        return absl::InvalidArgumentError(
            absl::StrFormat("Invalid logical channel %s for RAM kind %s.",
                            RamLogicalChannelName(logical_channel),
                            RamKindToString(from_config.kind)));
    }
  }

  return absl::UnimplementedError(absl::StrFormat(
      "Repacking not supported for %s -> %s", RamKindToString(from_config.kind),
      RamKindToString(to_config.kind)));
}

// For sends, first we update the payload, then we update the send to use the
// new payload. The old and new send both return the same thing: a single token.
absl::Status ReplaceSend(Proc* proc, Send* old_send,
                         RamLogicalChannel logical_channel,
                         const RamConfig& from_config,
                         const RamConfig& to_config, Type* data_type,
                         std::string_view new_channel) {
  XLS_ASSIGN_OR_RETURN(Node * new_payload,
                       RepackPayload(proc, old_send->data(), logical_channel,
                                     from_config, to_config, data_type));
  XLS_RETURN_IF_ERROR(
      old_send
          ->ReplaceUsesWithNew<Send>(old_send->token(), new_payload,
                                     old_send->predicate(), new_channel)
          .status());
  XLS_RETURN_IF_ERROR(proc->RemoveNode(old_send));
  return absl::OkStatus();
}

// Receives are different than sends: only the channel_id (and hence the type)
// change. The return value is different, though, so we need to hunt down all of
// those and replace them with a repacked version. The steps are as follows:
// 1. Add new receives that use the new channel.
// 2. Update the value returned by the new receive to look like the old
// receive.
// 3. Replace the old receive with the repacked new receives.
absl::Status ReplaceReceive(Proc* proc, Receive* old_receive,
                            RamLogicalChannel logical_channel,
                            const RamConfig& from_config,
                            const RamConfig& to_config, Type* data_type,
                            std::string_view new_channel,
                            Type* new_channel_type) {
  std::optional<Node*> new_receive;
  if (from_config.kind == RamKind::kAbstract &&
      (to_config.kind == RamKind::k1RW || to_config.kind == RamKind::k1R1W)) {
    switch (logical_channel) {
      case RamLogicalChannel::kAbstractReadResp: {
        XLS_ASSIGN_OR_RETURN(new_receive,
                             proc->MakeNode<Receive>(
                                 old_receive->loc(), old_receive->token(),
                                 old_receive->predicate(), new_channel,
                                 old_receive->is_blocking(), new_channel_type));
        break;
      }
      case RamLogicalChannel::kWriteCompletion: {
        XLS_ASSIGN_OR_RETURN(new_receive,
                             proc->MakeNode<Receive>(
                                 old_receive->loc(), old_receive->token(),
                                 old_receive->predicate(), new_channel,
                                 old_receive->is_blocking(), new_channel_type));
        break;
      }
      default: {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Invalid logical channel %s for receive on RAM kind %s.",
            RamLogicalChannelName(logical_channel),
            RamKindToString(from_config.kind)));
      }
    }
  } else {
    return absl::UnimplementedError(absl::StrFormat(
        "New receive not supported for %s -> %s",
        RamKindToString(from_config.kind), RamKindToString(to_config.kind)));
  }
  if (!new_receive.has_value()) {
    return absl::InternalError(
        "new_receive was not set and a more informative error should already "
        "have been returned.");
  }
  XLS_ASSIGN_OR_RETURN(Node * new_return_value,
                       RepackPayload(proc, new_receive.value(), logical_channel,
                                     from_config, to_config, data_type));

  XLS_RETURN_IF_ERROR(old_receive->ReplaceUsesWith(new_return_value));
  XLS_RETURN_IF_ERROR(proc->RemoveNode(old_receive));
  return absl::OkStatus();
}

// Replace sends and receives on old channels in `proc` with sends and receives
// on new channels. This involves:
// 1. Repacking the inputs to sends.
// 2. Making a new send with the old send's predicate and token and the repacked
// input on the new channel.
// 3. Replacing usages of the old send with the new send.
// 4. Making a new receive with the same arguments as the old using the new
// channel.
// 5. Repacking the output of the new receive to look like the output of the
// previous receive.
// 6. Replacing usages of the old receive with the new repacking.
// 7. For both sends and receives, remove the old send/receive when their usages
// have been replaced.
absl::Status ReplaceProcChannelReferences(
    Proc* proc, OptimizationContext& context, const RamMetadata& metadata,
    const absl::flat_hash_map<ChannelRef, RamLogicalChannel>&
        reverse_from_mapping,
    const RamChannelMap& to_mapping, std::optional<Proc*> proc_scope) {
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes,
                       context.TopoSort(proc));
  for (Node* node : topo_sort_nodes) {
    if (node->Is<Send>()) {
      Send* send = node->As<Send>();
      // If this send operates on a channel in our mapping, find the new
      // channel and replace this send with a new send to the new channel.
      XLS_ASSIGN_OR_RETURN(ChannelRef old_channel,
                           GetChannelRef(send->package(), send->channel_name(),
                                         ChannelDirection::kSend, proc_scope));
      auto it = reverse_from_mapping.find(old_channel);
      if (it == reverse_from_mapping.end()) {
        continue;
      }
      RamLogicalChannel logical_channel = it->second;
      XLS_ASSIGN_OR_RETURN(
          RamLogicalChannel new_logical_channel,
          MapChannel(metadata.rewrite.from_config.kind, logical_channel,
                     metadata.rewrite.to_config.kind));
      std::string_view new_channel_name =
          ChannelRefName(to_mapping.at(new_logical_channel).channel_ref);
      XLS_RETURN_IF_ERROR(ReplaceSend(
          proc, send, logical_channel, metadata.rewrite.from_config,
          metadata.rewrite.to_config, metadata.data_type, new_channel_name));
    } else if (node->Is<Receive>()) {
      Receive* receive = node->As<Receive>();
      // If this receive operates on a channel in our mapping, find the new
      // channel and replace this receive with a new receive to the new
      // channel, rewriting the output to match the old channel.
      XLS_ASSIGN_OR_RETURN(
          ChannelRef old_channel,
          GetChannelRef(receive->package(), receive->channel_name(),
                        ChannelDirection::kReceive, proc_scope));
      auto it = reverse_from_mapping.find(old_channel);
      if (it == reverse_from_mapping.end()) {
        continue;
      }
      RamLogicalChannel logical_channel = it->second;
      XLS_ASSIGN_OR_RETURN(
          RamLogicalChannel new_logical_channel,
          MapChannel(metadata.rewrite.from_config.kind, logical_channel,
                     metadata.rewrite.to_config.kind));
      ChannelRef new_channel = to_mapping.at(new_logical_channel).channel_ref;
      std::string_view new_channel_name = ChannelRefName(new_channel);
      Type* new_channel_type = ChannelRefType(new_channel);
      XLS_RETURN_IF_ERROR(ReplaceReceive(
          proc, receive, logical_channel, metadata.rewrite.from_config,
          metadata.rewrite.to_config, metadata.data_type, new_channel_name,
          new_channel_type));
    }
  }
  return absl::OkStatus();
}

absl::Status ReplaceGlobalChannelReferences(Package* p,
                                            OptimizationContext& context,
                                            const RamMetadata& metadata,
                                            const RamChannelMap& to_mapping) {
  XLS_RET_CHECK(!p->ChannelsAreProcScoped());
  absl::flat_hash_map<ChannelRef, RamLogicalChannel> reverse_from_mapping;
  for (const auto& [logical_channel, ram_channel] : metadata.channel_map) {
    if (auto [it, inserted] = reverse_from_mapping.try_emplace(
            ram_channel.channel_ref, logical_channel);
        !inserted) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Channel mapping must be one-to-one, got multiple "
                          "names for channel %s.",
                          ChannelRefName(ram_channel.channel_ref)));
    }
  }
  for (const std::unique_ptr<Proc>& proc : p->procs()) {
    XLS_RETURN_IF_ERROR(ReplaceProcChannelReferences(
        proc.get(), context, metadata, reverse_from_mapping, to_mapping,
        /*proc_scope=*/std::nullopt));
  }
  return absl::OkStatus();
}

// Validates that all old ChannelInterfaces mapping to a single rewritten
// channel share the same flop_kind.
absl::Status ValidateMatchingFlopKinds(
    absl::Span<ChannelInterface* const> old_interfaces) {
  for (int64_t i = 1; i < old_interfaces.size(); ++i) {
    if (old_interfaces[i]->flop_kind() != old_interfaces[0]->flop_kind()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "RAM rewrite merges channels `%s` and `%s` with mismatched "
          "flop_kind.",
          old_interfaces[0]->name(), old_interfaces[i]->name()));
    }
  }
  return absl::OkStatus();
}

// Describes the proc-scoped RAM channels to rewrite across `proc_scope` and
// any child procs reachable via forwarded `ProcInstantiation` channel args.
struct ProcScopedRamRewritePlan {
  // Procs participating in this RAM rewrite in DFS preorder starting from
  // `proc_scope` (no duplicates).
  std::vector<Proc*> procs;

  // For each proc in `procs`, maps each old RAM ChannelInterface* on that
  // proc's interface to its old RamLogicalChannel.
  absl::flat_hash_map<Proc*,
                      absl::flat_hash_map<ChannelInterface*, RamLogicalChannel>>
      old_interfaces_by_proc;

  // For each affected child proc (all procs in `procs` except `proc_scope`),
  // maps the child proc's interface index to the old RamLogicalChannel bound
  // to that slot. Every instantiation of a child proc in the package must agree
  // on this mapping so the child proc's interface can be rewritten
  // consistently.
  absl::flat_hash_map<Proc*, absl::btree_map<int64_t, RamLogicalChannel>>
      child_interface_bindings;
};

absl::btree_map<int64_t, RamLogicalChannel> ComputeChildRamBinding(
    Proc* parent, const ProcInstantiation* inst,
    const ProcScopedRamRewritePlan& plan) {
  absl::btree_map<int64_t, RamLogicalChannel> binding;
  auto parent_it = plan.old_interfaces_by_proc.find(parent);
  if (parent_it == plan.old_interfaces_by_proc.end()) {
    return binding;
  }
  const absl::flat_hash_map<ChannelInterface*, RamLogicalChannel>&
      parent_old_ifs = parent_it->second;
  absl::Span<ChannelInterface* const> args = inst->channel_args();
  for (int64_t i = 0; i < args.size(); ++i) {
    if (auto it = parent_old_ifs.find(args[i]); it != parent_old_ifs.end()) {
      binding[i] = it->second;
    }
  }
  return binding;
}

absl::Status CollectAffectedProcsDfs(Proc* parent,
                                     absl::flat_hash_set<Proc*>& on_stack,
                                     ProcScopedRamRewritePlan& plan) {
  on_stack.insert(parent);
  for (const std::unique_ptr<ProcInstantiation>& inst :
       parent->proc_instantiations()) {
    Proc* child = inst->proc();
    absl::btree_map<int64_t, RamLogicalChannel> binding =
        ComputeChildRamBinding(parent, inst.get(), plan);
    if (binding.empty()) {
      continue;
    }
    if (on_stack.contains(child)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Circular proc instantiation detected involving `%s`.",
          child->name()));
    }
    auto [it, inserted] =
        plan.child_interface_bindings.try_emplace(child, binding);
    if (!inserted) {
      if (it->second != binding) {
        return absl::UnimplementedError(absl::StrFormat(
            "Cannot rewrite RAM channels forwarded to proc `%s` because "
            "instantiation `%s` in proc `%s` binds different RAM channels "
            "than another instantiation of `%s`.",
            child->name(), inst->name(), parent->name(), child->name()));
      }
      continue;
    }
    XLS_RET_CHECK_EQ(inst->channel_args().size(), child->interface().size());
    absl::flat_hash_map<ChannelInterface*, RamLogicalChannel>& child_old_ifs =
        plan.old_interfaces_by_proc[child];
    for (const auto& [iface_idx, logical_channel] : binding) {
      child_old_ifs[child->interface()[iface_idx]] = logical_channel;
    }
    plan.procs.push_back(child);
    XLS_RETURN_IF_ERROR(CollectAffectedProcsDfs(child, on_stack, plan));
  }
  on_stack.erase(parent);
  return absl::OkStatus();
}

absl::StatusOr<ProcScopedRamRewritePlan> BuildProcScopedRamRewritePlan(
    Package* p, const RamMetadata& metadata) {
  XLS_RET_CHECK(metadata.proc_scope.has_value());
  Proc* root_proc = metadata.proc_scope.value();

  ProcScopedRamRewritePlan plan;
  plan.procs.push_back(root_proc);
  absl::flat_hash_map<ChannelInterface*, RamLogicalChannel>& root_old_ifs =
      plan.old_interfaces_by_proc[root_proc];
  for (const auto& [logical_channel, ram_channel] : metadata.channel_map) {
    ChannelInterface* iface =
        std::get<ChannelInterface*>(ram_channel.channel_ref);
    if (!root_proc->IsOnProcInterface(iface)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "RAM channel `%s` is not on the interface of proc `%s`.",
          iface->name(), root_proc->name()));
    }
    if (auto [_, inserted] = root_old_ifs.try_emplace(iface, logical_channel);
        !inserted) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Channel mapping must be one-to-one, got multiple "
                          "names for channel %s.",
                          iface->name()));
    }
  }

  absl::flat_hash_set<Proc*> on_stack;
  XLS_RETURN_IF_ERROR(CollectAffectedProcsDfs(root_proc, on_stack, plan));

  // Verify that `root_proc` is not itself instantiated by another proc (which
  // would leave its caller's channel_args mismatched when `!p->HasTop()`), and
  // that every instantiation of any affected child proc across the entire
  // package binds the exact same interface slots to this RAM's logical
  // channels (including instantiations passing no channels from this RAM).
  for (const std::unique_ptr<Proc>& proc : p->procs()) {
    for (const std::unique_ptr<ProcInstantiation>& inst :
         proc->proc_instantiations()) {
      if (inst->proc() == root_proc) {
        if (proc.get() == root_proc) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Circular proc instantiation detected involving `%s`.",
              root_proc->name()));
        }
        return absl::UnimplementedError(absl::StrFormat(
            "Cannot rewrite RAM channels on proc `%s` because it is "
            "instantiated by proc `%s`.",
            root_proc->name(), proc->name()));
      }
      auto it = plan.child_interface_bindings.find(inst->proc());
      if (it == plan.child_interface_bindings.end()) {
        continue;
      }
      absl::btree_map<int64_t, RamLogicalChannel> binding =
          ComputeChildRamBinding(proc.get(), inst.get(), plan);
      if (binding != it->second) {
        return absl::UnimplementedError(absl::StrFormat(
            "Cannot rewrite RAM channels forwarded to proc `%s` because "
            "instantiation `%s` in proc `%s` binds different channels than "
            "another instantiation of `%s`.",
            inst->proc()->name(), inst->name(), proc->name(),
            inst->proc()->name()));
      }
    }
  }

  return plan;
}

absl::Status RewriteProcScopedRam(Package* p, OptimizationContext& context,
                                  const RamMetadata& metadata) {
  XLS_RET_CHECK(p->ChannelsAreProcScoped());
  XLS_RET_CHECK(metadata.proc_scope.has_value());
  Proc* root_proc = metadata.proc_scope.value();

  XLS_ASSIGN_OR_RETURN(ProcScopedRamRewritePlan plan,
                       BuildProcScopedRamRewritePlan(p, metadata));

  // Group old ChannelInterfaces by their target new RamLogicalChannel for each
  // participating proc and validate flop_kind compatibility before mutating IR.
  absl::flat_hash_map<
      Proc*, absl::btree_map<RamLogicalChannel, std::vector<ChannelInterface*>>>
      new_logical_to_old_ifs_by_proc;
  for (const auto& [old_logical, ram_channel] : metadata.channel_map) {
    XLS_ASSIGN_OR_RETURN(
        RamLogicalChannel new_logical,
        MapChannel(metadata.rewrite.from_config.kind, old_logical,
                   metadata.rewrite.to_config.kind));
    new_logical_to_old_ifs_by_proc[root_proc][new_logical].push_back(
        std::get<ChannelInterface*>(ram_channel.channel_ref));
  }
  for (size_t idx = 1; idx < plan.procs.size(); ++idx) {
    Proc* child = plan.procs[idx];
    for (const auto& [iface_idx, old_logical] :
         plan.child_interface_bindings.at(child)) {
      XLS_ASSIGN_OR_RETURN(
          RamLogicalChannel new_logical,
          MapChannel(metadata.rewrite.from_config.kind, old_logical,
                     metadata.rewrite.to_config.kind));
      new_logical_to_old_ifs_by_proc[child][new_logical].push_back(
          child->interface()[iface_idx]);
    }
  }
  for (Proc* proc : plan.procs) {
    for (const auto& [_, old_ifs] : new_logical_to_old_ifs_by_proc[proc]) {
      XLS_RETURN_IF_ERROR(ValidateMatchingFlopKinds(old_ifs));
    }
  }

  // Reject any rewrite that would cause a rewritten streaming RAM interface on
  // a proc to be shared across multiple endpoints (e.g., merging Abstract read
  // and write requests into a single 1RW request channel across split child
  // procs, parent+child, or duplicate instantiations).
  for (Proc* parent : plan.procs) {
    absl::flat_hash_set<ChannelInterface*> locally_used_ifs;
    for (Node* node : parent->nodes()) {
      if (!node->Is<ChannelNode>()) {
        continue;
      }
      XLS_ASSIGN_OR_RETURN(ChannelRef channel_ref,
                           node->As<ChannelNode>()->GetChannelRef());
      if (std::holds_alternative<ChannelInterface*>(channel_ref)) {
        locally_used_ifs.insert(std::get<ChannelInterface*>(channel_ref));
      }
    }
    for (const auto& [new_logical, old_ifs] :
         new_logical_to_old_ifs_by_proc[parent]) {
      int64_t uses = 0;
      if (absl::c_any_of(old_ifs, [&](ChannelInterface* iface) {
            return locally_used_ifs.contains(iface);
          })) {
        ++uses;
      }
      for (const std::unique_ptr<ProcInstantiation>& inst :
           parent->proc_instantiations()) {
        auto child_it = new_logical_to_old_ifs_by_proc.find(inst->proc());
        if (child_it != new_logical_to_old_ifs_by_proc.end() &&
            child_it->second.contains(new_logical)) {
          ++uses;
        }
      }
      if (uses > 1) {
        return absl::UnimplementedError(absl::StrFormat(
            "Cannot rewrite RAM channel `%s` in proc `%s` because the "
            "rewritten streaming interface would be shared across %d endpoints "
            "(local I/O and/or proc instantiations).",
            RamLogicalChannelName(new_logical), parent->name(), uses));
      }
    }
  }

  // Create new RAM ChannelInterfaces on `root_proc`, then create matching
  // ChannelInterfaces for the needed new logical channels on each affected
  // child proc in deterministic RamLogicalChannel order.
  absl::flat_hash_map<Proc*, RamChannelMap> new_channels_by_proc;
  new_channels_by_proc.reserve(plan.procs.size());
  XLS_ASSIGN_OR_RETURN(RamChannelMap root_new_channels,
                       CreateChannelsForNewRam(p, metadata));
  for (const auto& [new_logical, old_ifs] :
       new_logical_to_old_ifs_by_proc[root_proc]) {
    if (!old_ifs.empty()) {
      std::get<ChannelInterface*>(root_new_channels.at(new_logical).channel_ref)
          ->SetFlopKind(old_ifs.front()->flop_kind());
    }
  }
  new_channels_by_proc.emplace(root_proc, std::move(root_new_channels));

  for (size_t idx = 1; idx < plan.procs.size(); ++idx) {
    Proc* child = plan.procs[idx];
    NameUniquer uniquer(/*separator=*/"__");
    for (Channel* channel : child->channels()) {
      if (uniquer.IsNameAvailable(channel->name())) {
        XLS_RETURN_IF_ERROR(uniquer.ReserveIdentifier(channel->name()));
      }
    }
    for (const std::unique_ptr<ChannelInterface>& ci :
         child->channel_interfaces()) {
      if (uniquer.IsNameAvailable(ci->name())) {
        XLS_RETURN_IF_ERROR(uniquer.ReserveIdentifier(ci->name()));
      }
    }

    const RamChannelMap& root_channels = new_channels_by_proc.at(root_proc);
    RamChannelMap child_new_channels;
    for (const auto& [new_logical, old_ifs] :
         new_logical_to_old_ifs_by_proc[child]) {
      ChannelInterface* root_new_if = std::get<ChannelInterface*>(
          root_channels.at(new_logical).channel_ref);
      std::string child_chan_name =
          uniquer.GetSanitizedUniqueName(root_new_if->name());
      XLS_ASSIGN_OR_RETURN(
          ChannelInterface * child_new_if,
          child->AddInterfaceChannel(child_chan_name, root_new_if->direction(),
                                     root_new_if->type(), root_new_if->kind(),
                                     root_new_if->flow_control(),
                                     root_new_if->strictness()));
      if (!old_ifs.empty()) {
        child_new_if->SetFlopKind(old_ifs.front()->flop_kind());
      }
      child_new_channels[new_logical] = RamChannel{
          .logical_channel = new_logical,
          .channel_ref = child_new_if,
      };
    }
    new_channels_by_proc.emplace(child, std::move(child_new_channels));
  }

  // Rewrite Send/Receive nodes across `root_proc` and all affected child procs.
  for (Proc* proc : plan.procs) {
    absl::flat_hash_map<ChannelRef, RamLogicalChannel> reverse_from_mapping;
    for (const auto& [old_if, old_logical] :
         plan.old_interfaces_by_proc.at(proc)) {
      reverse_from_mapping.emplace(ChannelRef(old_if), old_logical);
    }
    XLS_RETURN_IF_ERROR(ReplaceProcChannelReferences(
        proc, context, metadata, reverse_from_mapping,
        new_channels_by_proc.at(proc), proc));
  }

  // Update ProcInstantiation channel_args so non-RAM args stay in their
  // original relative order and new RAM args are appended in the exact same
  // RamLogicalChannel order in which the child proc's new interfaces were
  // added.
  for (Proc* parent : plan.procs) {
    bool has_affected_instantiation = false;
    for (const std::unique_ptr<ProcInstantiation>& inst :
         parent->proc_instantiations()) {
      if (plan.child_interface_bindings.contains(inst->proc())) {
        has_affected_instantiation = true;
        break;
      }
    }
    if (!has_affected_instantiation) {
      continue;
    }

    const absl::flat_hash_map<ChannelInterface*, RamLogicalChannel>&
        parent_old_ifs = plan.old_interfaces_by_proc.at(parent);
    const RamChannelMap& parent_new_channels = new_channels_by_proc.at(parent);

    XLS_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<ProcInstantiation>> old_instantiations,
        parent->RemoveAllProcInstantiations());
    for (const std::unique_ptr<ProcInstantiation>& inst : old_instantiations) {
      if (!plan.child_interface_bindings.contains(inst->proc())) {
        XLS_RETURN_IF_ERROR(parent
                                ->AddProcInstantiation(inst->name(),
                                                       inst->channel_args(),
                                                       inst->proc())
                                .status());
        continue;
      }
      const RamChannelMap& child_new_channels =
          new_channels_by_proc.at(inst->proc());
      std::vector<ChannelInterface*> new_args;
      new_args.reserve(inst->channel_args().size() + child_new_channels.size());
      for (ChannelInterface* arg : inst->channel_args()) {
        if (!parent_old_ifs.contains(arg)) {
          new_args.push_back(arg);
        }
      }
      for (const auto& [new_logical, _] : child_new_channels) {
        new_args.push_back(std::get<ChannelInterface*>(
            parent_new_channels.at(new_logical).channel_ref));
      }
      XLS_RETURN_IF_ERROR(
          parent->AddProcInstantiation(inst->name(), new_args, inst->proc())
              .status());
    }
  }

  // Remove old RAM ChannelInterfaces from all participating procs now that all
  // Send/Receive nodes and ProcInstantiation channel_args have been updated.
  for (Proc* proc : plan.procs) {
    for (const auto& [old_if, _] : plan.old_interfaces_by_proc.at(proc)) {
      XLS_RETURN_IF_ERROR(proc->RemoveChannelInterface(old_if));
    }
  }

  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<RamLogicalChannel> RamLogicalChannelFromName(
    std::string_view name) {
  if (name == "abstract_read_req") {
    return RamLogicalChannel::kAbstractReadReq;
  }
  if (name == "abstract_read_resp") {
    return RamLogicalChannel::kAbstractReadResp;
  }
  if (name == "abstract_write_req") {
    return RamLogicalChannel::kAbstractWriteReq;
  }
  if (name == "1rw_req") {
    return RamLogicalChannel::k1RWReq;
  }
  if (name == "1rw_resp") {
    return RamLogicalChannel::k1RWResp;
  }
  if (name == "1r1w_read_req") {
    return RamLogicalChannel::k1R1WReadReq;
  }
  if (name == "1r1w_read_resp") {
    return RamLogicalChannel::k1R1WReadResp;
  }
  if (name == "1r1w_write_req") {
    return RamLogicalChannel::k1R1WWriteReq;
  }
  if (name == "write_completion") {
    return RamLogicalChannel::kWriteCompletion;
  }
  return absl::InvalidArgumentError(
      absl::StrFormat("Unrecognized logical channel name for ram: %s.", name));
}

std::string_view RamLogicalChannelName(RamLogicalChannel logical_channel) {
  switch (logical_channel) {
    case RamLogicalChannel::kAbstractReadReq:
      return "abstract_read_req";
    case RamLogicalChannel::kAbstractReadResp:
      return "abstract_read_resp";
    case RamLogicalChannel::kAbstractWriteReq:
      return "abstract_write_req";
    case RamLogicalChannel::k1RWReq:
      return "1rw_req";
    case RamLogicalChannel::k1RWResp:
      return "1rw_resp";
    case RamLogicalChannel::k1R1WReadReq:
      return "1r1w_read_req";
    case RamLogicalChannel::k1R1WReadResp:
      return "1r1w_read_resp";
    case RamLogicalChannel::k1R1WWriteReq:
      return "1r1w_write_req";
    case RamLogicalChannel::kWriteCompletion:
      return "write_completion";
  }
}

ChannelDirection GetRamLogicalChannelDirection(
    RamLogicalChannel logical_channel) {
  switch (logical_channel) {
    case RamLogicalChannel::kAbstractReadReq:
    case RamLogicalChannel::kAbstractWriteReq:
    case RamLogicalChannel::k1RWReq:
    case RamLogicalChannel::k1R1WReadReq:
    case RamLogicalChannel::k1R1WWriteReq:
      return ChannelDirection::kSend;
    case RamLogicalChannel::kAbstractReadResp:
    case RamLogicalChannel::k1RWResp:
    case RamLogicalChannel::k1R1WReadResp:
    case RamLogicalChannel::kWriteCompletion:
      return ChannelDirection::kReceive;
  }
}

Type* GetMaskType(Package* package, std::optional<int64_t> mask_width) {
  if (mask_width.has_value()) {
    return package->GetBitsType(mask_width.value());
  }
  return package->GetTupleType({});
}

RedundancyGuard RamRewritePass::GetRedundancyGuard(
    const OptimizationPassOptions& options,
    OptimizationContext& context) const {
  std::vector<std::string> rewrite_strs;
  rewrite_strs.reserve(options.ram_rewrites.size());
  for (const RamRewrite& rw : options.ram_rewrites) {
    std::string channel_remap =
        absl::StrJoin(rw.from_channels_logical_to_physical, ",",
                      [](std::string* out, const auto& pair) {
                        absl::StrAppend(out, pair.first, ":", pair.second);
                      });
    if (rw.proc_name.has_value()) {
      rewrite_strs.push_back(
          absl::StrCat("[proc=", *rw.proc_name, ",", channel_remap, "]"));
    } else {
      rewrite_strs.push_back(absl::StrCat("[", channel_remap, "]"));
    }
  }
  return RedundancyGuard::CanSkip(absl::StrJoin(rewrite_strs, ","));
}

absl::StatusOr<bool> RamRewritePass::RunInternal(
    Package* p, const OptimizationPassOptions& options, PassResults* results,
    OptimizationContext& context) const {
  // Given the mapping from logical names (e.g. read_req) to physical names
  // (e.g. channel_for_read_req_0), build a new mapping from logical names ->
  // Channel objects.
  for (const RamRewrite& rewrite : options.ram_rewrites) {
    std::optional<Proc*> proc_scope;
    if (rewrite.proc_name.has_value() && !rewrite.proc_name->empty()) {
      if (!p->ChannelsAreProcScoped()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "RAM rewrite specifies proc_name `%s`, but package `%s` does not "
            "use proc-scoped channels.",
            *rewrite.proc_name, p->name()));
      }
      XLS_ASSIGN_OR_RETURN(proc_scope, p->GetProc(rewrite.proc_name.value()));
      if (p->HasTop() && p->GetTop().value() != proc_scope.value()) {
        return absl::UnimplementedError(absl::StrFormat(
            "Proc `%s` is the target of RAM rewrite but is not top",
            proc_scope.value()->name()));
      }
    } else if (p->ChannelsAreProcScoped()) {
      if (!p->HasTop() || !p->GetTop().value()->IsProc()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "RAM rewrite on proc-scoped package `%s` without `proc_name` "
            "requires top to be a proc.",
            p->name()));
      }
      proc_scope = p->GetTop().value()->AsProcOrDie();
    }

    XLS_ASSIGN_OR_RETURN(RamMetadata metadata,
                         GetRamMetadata(p, proc_scope, rewrite));

    if (proc_scope.has_value()) {
      XLS_RETURN_IF_ERROR(RewriteProcScopedRam(p, context, metadata));
    } else {
      XLS_ASSIGN_OR_RETURN(RamChannelMap new_logical_to_channels,
                           CreateChannelsForNewRam(p, metadata));
      XLS_RETURN_IF_ERROR(ReplaceGlobalChannelReferences(
          p, context, metadata, new_logical_to_channels));

      // ReplaceGlobalChannelReferences() removes old sends and receives, but
      // the old channels are still there.
      for (auto& [_, ram_channel] : metadata.channel_map) {
        XLS_RETURN_IF_ERROR(
            p->RemoveChannel(std::get<Channel*>(ram_channel.channel_ref)));
      }
    }
  }
  return !options.ram_rewrites.empty();
}

}  // namespace xls
