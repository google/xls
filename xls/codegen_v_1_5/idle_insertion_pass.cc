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

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/call_graph.h"
#include "xls/ir/channel.h"
#include "xls/ir/function_base.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {
namespace {

// Returns true if `block` instantiates other blocks and its own pipeline is
// purely combinational and stateless:
//   1. It has at least one `BlockInstantiation` and no `DelayLineInstantiation`
//      with latency > 0.
//   2. It has no `Assert`, `Trace`, or `Cover` anywhere in the block.
//   3. Every stage's `active_inputs_valid` and `active_outputs_ready` are
//      literal 1, and no stage contains a non-zero-width `RegisterRead`.
//   4. No stage's `inputs_valid` or `outputs_valid` reaches an `OutputPort`,
//      `InstantiationInput`, or non-zero-width `RegisterWrite` outside the
//      pipeline's own `flow_control_regs` (covering live flow-control
//      registers, local valid-only sends, local non-blocking ready/valid
//      receives—external and FIFO—and flopped local non-blocking valid-only
//      receives via `stage_done`).
//   5. No external streaming receive's `valid_port` feeds a staged node
//      directly (covering unflopped local non-blocking receives, including
//      valid-only receives with no `ready` or flop load-enable path).
//
// Rules 3-5 rely on running directly after channel I/O and flow-control
// lowering, before constant folding or optimization passes simplify stage valid
// signals, and on `AddIOFlopsForReceive` wiring `stage_done` (via
// `consumer_ready`) into a `bits[1]` register's load-enable for flopped
// valid-only receives while unflopped receives consume `valid_port` directly in
// a stage.
//
// Even a pure container proc (whose only work is instantiating child procs, or
// fanning out single-value inputs combinationally) is scheduled with one or
// more stages whose `inputs_valid`, `active_inputs_valid`, and `outputs_ready`
// are all literal 1, which would otherwise make `stage_0_idle` constantly 0
// and pin the container's `idle` output to 0. For such a block, all stateful
// or pipelined activity lives in its I/O handshakes, internal FIFOs, and the
// blocks it instantiates.
//
// Scope limit: this only applies to blocks that instantiate other blocks,
// keeping `idle` unchanged for leaf blocks without instantiations.
absl::StatusOr<bool> IsCombinationalStatelessContainer(ScheduledBlock* block) {
  bool has_block_inst = false;
  for (Instantiation* inst : block->GetInstantiations()) {
    if (inst->kind() == InstantiationKind::kBlock) {
      has_block_inst = true;
    } else if (inst->kind() == InstantiationKind::kDelayLine) {
      XLS_ASSIGN_OR_RETURN(DelayLineInstantiation * delay_line,
                           inst->AsDelayLineInstantiation());
      if (delay_line->latency() > 0) {
        return false;
      }
    }
  }
  if (!has_block_inst) {
    return false;
  }

  for (Node* node : block->nodes()) {
    if (node->Is<Assert>() || node->Is<Trace>() || node->Is<Cover>()) {
      return false;
    }
  }

  absl::flat_hash_set<Register*> flow_control_regs;
  std::vector<Node*> worklist;
  absl::flat_hash_set<Node*> visited;
  auto enqueue = [&](Node* node) {
    if (visited.insert(node).second) {
      worklist.push_back(node);
    }
  };
  for (const Stage& stage : block->stages()) {
    if (!IsLiteralUnsignedOne(stage.active_inputs_valid()) ||
        !IsLiteralUnsignedOne(stage.active_outputs_ready())) {
      return false;
    }
    for (Node* node : stage) {
      if (node->Is<RegisterRead>() &&
          node->As<RegisterRead>()->GetRegister()->type()->GetFlatBitCount() >
              0) {
        return false;
      }
    }
    if (stage.inputs_valid()->Is<RegisterRead>()) {
      flow_control_regs.insert(
          stage.inputs_valid()->As<RegisterRead>()->GetRegister());
    }
    enqueue(stage.inputs_valid());
    enqueue(stage.outputs_valid());
  }

  // Reject if any stage valid signal reaches an observable sink (output port,
  // instantiation input, or non-zero-width non-flow-control register write).
  while (!worklist.empty()) {
    Node* node = worklist.back();
    worklist.pop_back();
    for (Node* user : node->users()) {
      if (user->Is<OutputPort>() || user->Is<InstantiationInput>()) {
        return false;
      }
      if (user->Is<RegisterWrite>()) {
        Register* reg = user->As<RegisterWrite>()->GetRegister();
        if (reg->type()->GetFlatBitCount() > 0 &&
            !flow_control_regs.contains(reg)) {
          return false;
        }
        continue;
      }
      enqueue(user);
    }
  }

  // Reject if any external streaming receive's valid port feeds a staged node
  // directly (e.g., an unflopped local non-blocking valid-only receive).
  for (const auto& [name, direction] : block->GetChannelsWithMappedPorts()) {
    if (direction != ChannelDirection::kReceive) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(ChannelPortMetadata metadata,
                         block->GetChannelPortMetadata(name, direction));
    if (!metadata.valid_port.has_value()) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(InputPort * valid_port,
                         block->GetInputPort(*metadata.valid_port));
    for (Node* user : valid_port->users()) {
      if (block->IsStaged(user)) {
        return false;
      }
    }
  }

  return true;
}

// Returns a signal that is 1 iff every stage of `scheduled_block`'s pipeline is
// effectively idle, or std::nullopt if the pipeline contributes no idle terms
// (see `IsCombinationalStatelessContainer`).
absl::StatusOr<std::optional<Node*>> PipelineIdleSignal(
    ScheduledBlock* scheduled_block) {
  for (const Stage& stage : scheduled_block->stages()) {
    XLS_RET_CHECK(stage.IsControlled());
  }
  XLS_ASSIGN_OR_RETURN(bool is_stateless_container,
                       IsCombinationalStatelessContainer(scheduled_block));
  if (is_stateless_container) {
    return std::nullopt;
  }

  std::vector<Node*> stage_idle_signals;
  stage_idle_signals.reserve(scheduled_block->stages().size());

  // The block is idle if *every* stage is effectively idle.
  // A stage is idle if it is:
  //   1. Empty (nothing coming down the pipeline),
  //   2. Blocked on active inputs, or
  //   3. All active outputs have resolved, but we're stalled due to internal
  //      backpressure (the next stage isn't ready).
  for (int64_t i = 0; i < scheduled_block->stages().size(); ++i) {
    const Stage& stage = scheduled_block->stages()[i];

    // NOTE: The stage is idle iff `empty || blocked || stalled`.
    //       That's equivalent to `NAND(!empty, !blocked, !stalled)`.
    //       Since `!empty` and `!blocked` correspond to existing flow-control
    //       signals, this requires fewer operation nodes.

    // The stage is not empty (pipeline inputs are present) iff `inputs_valid`
    // is 1.
    Node* stage_not_empty = stage.inputs_valid();

    // The stage is not blocked on active inputs (all active inputs are
    // present or disabled) iff `active_inputs_valid` is 1.
    Node* stage_not_blocked_on_active_inputs = stage.active_inputs_valid();

    // The stage is stalled due to internal backpressure iff `outputs_valid`
    // is 1 and `outputs_ready` is 0.
    // NOTE: `!stalled` is `!(outputs_valid && !outputs_ready)`. That's
    //       equivalent to `(!outputs_valid || outputs_ready)`, which requires
    //       fewer operations.
    XLS_ASSIGN_OR_RETURN(Node * outputs_not_finished,
                         scheduled_block->MakeNode<UnOp>(
                             SourceInfo(), stage.outputs_valid(), Op::kNot));
    XLS_ASSIGN_OR_RETURN(
        Node * stage_not_stalled,
        scheduled_block->MakeNode<NaryOp>(
            SourceInfo(),
            absl::MakeConstSpan({outputs_not_finished, stage.outputs_ready()}),
            Op::kOr));

    XLS_ASSIGN_OR_RETURN(
        Node * stage_idle,
        scheduled_block->MakeNodeWithName<NaryOp>(
            SourceInfo(),
            absl::MakeConstSpan({stage_not_empty,
                                 stage_not_blocked_on_active_inputs,
                                 stage_not_stalled}),
            Op::kNand, absl::StrFormat("stage_%d_idle", i)));
    stage_idle_signals.push_back(stage_idle);
  }

  XLS_ASSIGN_OR_RETURN(Node * pipeline_idle,
                       NaryAndIfNeeded(scheduled_block, stage_idle_signals,
                                       /*name=*/"pipeline_idle"));
  return pipeline_idle;
}

// Connects the `idle` output of every block instantiated by `block` (where
// present) and returns the resulting `InstantiationOutput` nodes.
absl::StatusOr<std::vector<Node*>> ConnectInstantiatedIdleOutputs(
    Block* block) {
  std::vector<Node*> idle_outputs;
  for (Instantiation* instantiation : block->GetInstantiations()) {
    if (instantiation->kind() != InstantiationKind::kBlock) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(BlockInstantiation * block_instantiation,
                         instantiation->AsBlockInstantiation());
    if (!block_instantiation->instantiated_block()->HasOutputPort("idle")) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(Node * idle_output,
                         block->MakeNode<InstantiationOutput>(
                             SourceInfo(), instantiation, "idle"));
    idle_outputs.push_back(idle_output);
  }
  return idle_outputs;
}

// For every `FifoInstantiation` in `block` configured with
// `register_pop_outputs=true` and `bypass=false`, synthesizes a 1-bit
// `pending_pop` register that detects the 1-cycle window where an item has been
// pushed into the internal buffer while `pop_valid` (the output register) is
// still 0, and returns the resulting per-FIFO idle signals.
//
// For all other FIFO configurations, `pop_valid` reflects buffered items
// immediately (or the producer/consumer handshakes already deassert idle), so
// no extra registers are added.
absl::StatusOr<std::vector<Node*>> AddFifoPendingPopIdleSignals(Block* block) {
  std::vector<Node*> fifo_idle_signals;
  Type* u1 = block->package()->GetBitsType(1);
  for (Instantiation* instantiation : block->GetInstantiations()) {
    if (instantiation->kind() != InstantiationKind::kFifo) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(FifoInstantiation * fifo_inst,
                         instantiation->AsFifoInstantiation());
    if (!fifo_inst->fifo_config().register_pop_outputs() ||
        fifo_inst->fifo_config().bypass()) {
      continue;
    }

    Node* push_valid = nullptr;
    Node* pop_ready = nullptr;
    for (InstantiationInput* in : block->GetInstantiationInputs(fifo_inst)) {
      if (in->port_name() == FifoInstantiation::kPushValidPortName) {
        push_valid = in->data();
      } else if (in->port_name() == FifoInstantiation::kPopReadyPortName) {
        pop_ready = in->data();
      }
    }
    Node* pop_valid = nullptr;
    Node* push_ready = nullptr;
    for (InstantiationOutput* out : block->GetInstantiationOutputs(fifo_inst)) {
      if (out->port_name() == FifoInstantiation::kPopValidPortName) {
        pop_valid = out;
      } else if (out->port_name() == FifoInstantiation::kPushReadyPortName) {
        push_ready = out;
      }
    }
    XLS_RET_CHECK(push_valid != nullptr && pop_ready != nullptr &&
                  pop_valid != nullptr)
        << "FIFO instantiation `" << fifo_inst->name()
        << "` is missing push_valid, pop_ready, or pop_valid connections.";

    Node* push_fire = push_valid;
    if (push_ready != nullptr) {
      XLS_ASSIGN_OR_RETURN(
          push_fire,
          block->MakeNode<NaryOp>(SourceInfo(),
                                  absl::MakeConstSpan({push_valid, push_ready}),
                                  Op::kAnd));
    }
    XLS_ASSIGN_OR_RETURN(
        Node * not_pop_valid,
        block->MakeNode<UnOp>(SourceInfo(), pop_valid, Op::kNot));
    XLS_ASSIGN_OR_RETURN(
        Node * pop_accepting,
        block->MakeNode<NaryOp>(SourceInfo(),
                                absl::MakeConstSpan({not_pop_valid, pop_ready}),
                                Op::kOr));
    XLS_ASSIGN_OR_RETURN(
        Node * pending_next,
        block->MakeNode<NaryOp>(SourceInfo(),
                                absl::MakeConstSpan({push_fire, pop_accepting}),
                                Op::kAnd));

    const std::string reg_name =
        absl::StrCat(fifo_inst->name(), "_pending_pop");
    XLS_ASSIGN_OR_RETURN(
        Register * pending_pop_reg,
        block->AddRegister(reg_name, u1,
                           block->GetResetPort().has_value()
                               ? std::make_optional(ZeroOfType(u1))
                               : std::nullopt));
    XLS_RETURN_IF_ERROR(
        block
            ->MakeNodeWithName<RegisterWrite>(SourceInfo(), pending_next,
                                              /*load_enable=*/std::nullopt,
                                              /*reset=*/block->GetResetPort(),
                                              pending_pop_reg,
                                              absl::StrCat(reg_name, "_write"))
            .status());
    XLS_ASSIGN_OR_RETURN(
        Node * pending_pop,
        block->MakeNodeWithName<RegisterRead>(SourceInfo(), pending_pop_reg,
                                              absl::StrCat(reg_name, "_read")));
    XLS_ASSIGN_OR_RETURN(
        Node * not_pending_pop,
        block->MakeNode<UnOp>(SourceInfo(), pending_pop, Op::kNot));
    XLS_ASSIGN_OR_RETURN(
        Node * fifo_idle,
        block->MakeNodeWithName<NaryOp>(
            SourceInfo(), absl::MakeConstSpan({not_pending_pop, pop_valid}),
            Op::kOr, absl::StrCat(fifo_inst->name(), "_idle")));
    fifo_idle_signals.push_back(fifo_idle);
  }
  return fifo_idle_signals;
}

}  // namespace

absl::StatusOr<bool> IdleInsertionPass::RunInternal(
    Package* package, const BlockConversionPassOptions& options,
    PassResults* results, BlockConversionContext& context) const {
  if (!options.codegen_options.add_idle_output()) {
    return false;
  }

  bool changed = false;
  // Visit instantiated blocks before the blocks that instantiate them, so that
  // each block's `idle` output exists before its instantiating block uses it.
  for (FunctionBase* function_base : FunctionsInPostOrder(package)) {
    if (!function_base->IsBlock() ||
        !function_base->AsBlockOrDie()->IsScheduled()) {
      continue;
    }
    ScheduledBlock* scheduled_block =
        absl::down_cast<ScheduledBlock*>(function_base->AsBlockOrDie());

    // A block is only idle if every block it instantiates is idle and no
    // internal registered-pop FIFO has a buffered item pending pop_valid.
    XLS_ASSIGN_OR_RETURN(std::vector<Node*> instantiated_idle_signals,
                         ConnectInstantiatedIdleOutputs(scheduled_block));
    XLS_ASSIGN_OR_RETURN(std::vector<Node*> fifo_idle_signals,
                         AddFifoPendingPopIdleSignals(scheduled_block));
    if (scheduled_block->stages().empty() &&
        instantiated_idle_signals.empty() && fifo_idle_signals.empty()) {
      continue;
    }

    // If the block represents a function without input-valid control, then it's
    // never idle.
    const bool is_function = scheduled_block->source() != nullptr &&
                             scheduled_block->source()->IsFunction();
    if (is_function && !options.codegen_options.valid_control().has_value()) {
      XLS_ASSIGN_OR_RETURN(
          Node * idle_signal,
          scheduled_block->MakeNode<Literal>(SourceInfo(), Value(UBits(0, 1))));
      XLS_RETURN_IF_ERROR(
          scheduled_block->AddOutputPort("idle", idle_signal).status());
      changed = true;
      continue;
    }

    std::vector<Node*> idle_signals;
    if (!scheduled_block->stages().empty()) {
      XLS_ASSIGN_OR_RETURN(std::optional<Node*> pipeline_idle,
                           PipelineIdleSignal(scheduled_block));
      if (pipeline_idle.has_value()) {
        idle_signals.push_back(*pipeline_idle);
      }
    }

    // Except... we also need to check if any I/O flops are active. The good
    // news is that they're only active in isolation when they are completing an
    // external-facing ready/valid handshake... *unless* we're flopping
    // function inputs, which gets a bit trickier.
    if (is_function) {
      // If we have no valid control, we shouldn't be here; we should have
      // returned earlier with an always-false idle signal.
      CHECK(options.codegen_options.valid_control().has_value());

      // If we're flopping function inputs with any latency, we need to signal
      // as active the same cycle that the input becomes valid, while it's still
      // propagating through the flop.
      if (options.codegen_options.flop_inputs() &&
          options.codegen_options.flop_inputs_kind() !=
              verilog::CodegenOptions::IOKind::kZeroLatencyBuffer) {
        CHECK(options.codegen_options.flop_inputs_kind() ==
                  verilog::CodegenOptions::IOKind::kFlop ||
              options.codegen_options.flop_inputs_kind() ==
                  verilog::CodegenOptions::IOKind::kSkidBuffer);
        XLS_ASSIGN_OR_RETURN(
            InputPort * input_port,
            scheduled_block->GetInputPort(
                options.codegen_options.valid_control()->input_name()));
        XLS_ASSIGN_OR_RETURN(Node * input_is_not_valid,
                             scheduled_block->MakeNode<UnOp>(
                                 SourceInfo(), input_port, Op::kNot));
        idle_signals.push_back(input_is_not_valid);
      }

      // If we're flopping function outputs with any latency, we need to signal
      // as active any time the output is valid - which means an additional
      // cycle after our last stage is active. (We have no incoming ready signal
      // that could cause us to stall.)
      if (options.codegen_options.flop_outputs() &&
          options.codegen_options.flop_outputs_kind() !=
              verilog::CodegenOptions::IOKind::kZeroLatencyBuffer) {
        CHECK(options.codegen_options.flop_outputs_kind() ==
                  verilog::CodegenOptions::IOKind::kFlop ||
              options.codegen_options.flop_outputs_kind() ==
                  verilog::CodegenOptions::IOKind::kSkidBuffer);
        // We need to synthesize a signal that's high when the output is valid;
        // i.e., one cycle after the last stage is active.
        XLS_RET_CHECK(!scheduled_block->stages().empty());
        const std::string flop_name =
            absl::StrCat(scheduled_block->name(), "_output_active_flop");
        Node* output_valid = scheduled_block->stages().back().outputs_valid();
        XLS_ASSIGN_OR_RETURN(
            Register * output_valid_flop,
            scheduled_block->AddRegister(
                flop_name, output_valid->GetType(),
                scheduled_block->GetResetPort().has_value()
                    ? std::make_optional(ZeroOfType(output_valid->GetType()))
                    : std::nullopt));
        XLS_RETURN_IF_ERROR(scheduled_block
                                ->MakeNodeWithName<RegisterWrite>(
                                    output_valid->loc(), output_valid,
                                    /*load_enable=*/std::nullopt,
                                    /*reset=*/scheduled_block->GetResetPort(),
                                    output_valid_flop,
                                    absl::StrCat(flop_name, "_write"))
                                .status());
        XLS_ASSIGN_OR_RETURN(Node * output_currently_valid,
                             scheduled_block->MakeNodeWithName<RegisterRead>(
                                 output_valid->loc(), output_valid_flop,
                                 absl::StrCat(flop_name, "_read")));
        XLS_ASSIGN_OR_RETURN(
            Node * output_is_not_valid,
            scheduled_block->MakeNode<UnOp>(SourceInfo(),
                                            output_currently_valid, Op::kNot));
        idle_signals.push_back(output_is_not_valid);
      }
    } else {
      for (const auto& [name, direction] :
           scheduled_block->GetChannelsWithMappedPorts()) {
        XLS_ASSIGN_OR_RETURN(
            ChannelPortMetadata metadata,
            scheduled_block->GetChannelPortMetadata(name, direction));

        // In case this signal is flopped (which could be due to channel
        // configuration, so we have to do this for every channel), we need to
        // suppress the idle signal any time the I/O handshake is completing
        // (for ready/valid) or valid is asserted (for valid-only).
        //
        // If the channel doesn't implement flow control (i.e., is a
        // single-value channel), it's presumed to never change in a way that
        // could affect idle status, regardless of flopping.
        Node* valid_signal = nullptr;
        Node* ready_signal = nullptr;
        if (metadata.valid_port.has_value()) {
          switch (direction) {
            case ChannelDirection::kSend: {
              XLS_ASSIGN_OR_RETURN(
                  OutputPort * valid_port,
                  scheduled_block->GetOutputPort(*metadata.valid_port));
              valid_signal = valid_port->output_source();
              if (metadata.ready_port.has_value()) {
                XLS_ASSIGN_OR_RETURN(
                    ready_signal,
                    scheduled_block->GetInputPort(*metadata.ready_port));
              }
              break;
            }
            case ChannelDirection::kReceive: {
              XLS_ASSIGN_OR_RETURN(valid_signal, scheduled_block->GetInputPort(
                                                     *metadata.valid_port));
              if (metadata.ready_port.has_value()) {
                XLS_ASSIGN_OR_RETURN(
                    OutputPort * ready_port,
                    scheduled_block->GetOutputPort(*metadata.ready_port));
                ready_signal = ready_port->output_source();
              }
              break;
            }
          }
        }
        if (valid_signal != nullptr && ready_signal != nullptr) {
          XLS_ASSIGN_OR_RETURN(
              Node * channel_inactive,
              scheduled_block->MakeNodeWithName<NaryOp>(
                  SourceInfo(),
                  absl::MakeConstSpan({valid_signal, ready_signal}), Op::kNand,
                  absl::StrCat("__", name, "_inactive")));
          idle_signals.push_back(channel_inactive);
        } else if (valid_signal != nullptr) {
          XLS_ASSIGN_OR_RETURN(Node * channel_inactive,
                               scheduled_block->MakeNodeWithName<UnOp>(
                                   SourceInfo(), valid_signal, Op::kNot,
                                   absl::StrCat("__", name, "_inactive")));
          idle_signals.push_back(channel_inactive);
        }
      }
    }

    idle_signals.insert(idle_signals.end(), instantiated_idle_signals.begin(),
                        instantiated_idle_signals.end());
    idle_signals.insert(idle_signals.end(), fifo_idle_signals.begin(),
                        fifo_idle_signals.end());
    XLS_ASSIGN_OR_RETURN(Node * idle_signal,
                         NaryAndIfNeeded(scheduled_block, idle_signals,
                                         /*name=*/"pipeline_and_io_idle"));

    XLS_RETURN_IF_ERROR(
        scheduled_block->AddOutputPort("idle", idle_signal).status());
    changed = true;
  }

  return changed;
}

}  // namespace xls::codegen
