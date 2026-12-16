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

#ifndef XLS_CODEGEN_V_1_5_IO_FLOP_UTILS_H_
#define XLS_CODEGEN_V_1_5_IO_FLOP_UTILS_H_

#include <optional>
#include <string>
#include <string_view>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/node.h"
#include "xls/ir/proc.h"

namespace xls::codegen {

// Returns the set of all names of channels used for RAMs.
// These channels are handled specially by RamRewritePass and should be excluded
// from some codegen logic (especially I/O flopping).
absl::flat_hash_set<std::string> GetRamChannelNames(
    const BlockConversionPassOptions& options);

// Inserts I/O flops of kind `flop_kind` on the incoming side of a receive
// endpoint of channel `channel_name`, whose data/valid/ready signals as seen
// from inside `block` are `data`, `valid` and `ready`. `data` and `valid` are
// the nodes producing the incoming signals; `ready` is the node consuming the
// outgoing ready signal (a single-operand node such as an `OutputPort`).
//
// Flops are spliced in with `ReplaceUsesWith` and operand replacement, so every
// consumer that is already connected ends up on the internal side of the flop.
//
// If there is no `ready` signal, `consumer_ready` (the receive's commit signal)
// is used as the ready source of the flop; it is ignored otherwise. If neither
// `ready` nor `consumer_ready` is provided, `FlopKind::kZeroLatency` is a no-op
// and `FlopKind::kSkid` degrades to a plain pipeline register
// (`FlopKind::kFlop`).
//
// Single-value channels have no flow control, so any `flop_kind` other than
// `kNone` inserts a plain register on `data`.
absl::Status AddIOFlopsForReceive(Block* block, FlopKind flop_kind,
                                  ChannelKind channel_kind,
                                  std::string_view channel_name, Node* data,
                                  std::optional<Node*> valid,
                                  std::optional<Node*> ready,
                                  std::optional<Node*> consumer_ready,
                                  const BlockConversionPassOptions& options);

// Inserts I/O flops of kind `flop_kind` on the outgoing side of a send endpoint
// of channel `channel_name`, whose data/valid/ready signals as seen from inside
// `block` are `data`, `valid` and `ready`. `data` and `valid` are the nodes
// consuming the outgoing signals (operand 0 of each is the value sent, e.g. an
// `OutputPort` or `InstantiationInput`); `ready` is the node producing the
// incoming ready signal, or std::nullopt if the endpoint has no ready signal.
//
// Flops are spliced in with `ReplaceUsesWith` and operand replacement, so every
// driver or consumer that is already connected ends up on the internal side of
// the flop. When `ready` is std::nullopt, `FlopKind::kZeroLatency` is a no-op
// and `FlopKind::kSkid` degrades to a plain pipeline register
// (`FlopKind::kFlop`).
//
// Single-value channels have no flow control, so any `flop_kind` other than
// `kNone` inserts a plain register on `data`.
absl::Status AddIOFlopsForSend(Block* block, FlopKind flop_kind,
                               ChannelKind channel_kind,
                               std::string_view channel_name, Node* data,
                               std::optional<Node*> valid,
                               std::optional<Node*> ready,
                               const BlockConversionPassOptions& options);

// Inserts `metadata.flop_kind` I/O flops on the channel ports of `block` named
// by `metadata`, using `AddIOFlopsForReceive` or `AddIOFlopsForSend` according
// to `metadata.direction` (see those functions for the handling of single-value
// channels). `consumer_ready` is only used for a receive without a ready port
// (flow control `kValidData`), where it must be the receive's commit signal; it
// is ignored for sends and for receives with a ready port.
absl::Status AddIOFlopsForChannelPorts(
    Block* block, const ChannelPortMetadata& metadata,
    const BlockConversionPassOptions& options,
    std::optional<Node*> consumer_ready = std::nullopt);

// Returns true if `interface` is passed as a channel argument to any of the
// proc instantiations in `proc`.
bool IsForwardedToProcInstantiation(const Proc* proc,
                                    const ChannelInterface* interface);

}  // namespace xls::codegen

#endif  // XLS_CODEGEN_V_1_5_IO_FLOP_UTILS_H_
