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

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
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

// Returns true if `block` holds state, i.e., some stage reads a non-zero-width
// register that is written from that stage or a later one. (Lowered state
// elements are such registers; pipeline registers are only written from earlier
// stages, and I/O flop registers are not read inside any stage.)
absl::StatusOr<bool> HoldsState(ScheduledBlock* block) {
  for (int64_t stage_index = 0; stage_index < block->stages().size();
       ++stage_index) {
    for (Node* node : block->stages()[stage_index]) {
      if (!node->Is<RegisterRead>()) {
        continue;
      }
      Register* reg = node->As<RegisterRead>()->GetRegister();
      if (reg->type()->GetFlatBitCount() == 0) {
        continue;
      }
      XLS_ASSIGN_OR_RETURN(absl::Span<RegisterWrite* const> writes,
                           block->GetRegisterWrites(reg));
      for (RegisterWrite* write : writes) {
        // Pipeline registers always carry a value computed in an earlier
        // stage, so a register written with an unstaged value is
        // conservatively treated as state.
        if (!block->IsStaged(write->data())) {
          return true;
        }
        XLS_ASSIGN_OR_RETURN(int64_t write_stage,
                             block->GetStageIndex(write->data()));
        if (write_stage >= stage_index) {
          return true;
        }
      }
    }
  }
  return false;
}

// Returns true if `block`'s pipeline is free-running and stateless: no stage
// can ever block or stall (every stage's `active_inputs_valid` and
// `active_outputs_ready` are literal 1, so it has no flow-controlled I/O of its
// own), it holds no state, and it has no clocked side effects (assert, trace,
// cover). Such a pipeline recomputes a fixed function of its inputs every
// cycle, so its registers and outputs (including the valid signals of any
// streaming outputs without a ready signal) settle to constants, and freezing
// its clock is safe until an input changes; but its stage-idle terms would be
// constantly 0. Its observable activity is fully covered by the block's I/O
// handshake terms and the `idle` outputs of the blocks it instantiates.
//
// Known limitation: a non-blocking streaming receive does not affect
// `active_inputs_valid`, so data it receives that is still in flight through
// such a pipeline is not reflected in `idle`.
//
// Scope limit (not part of the argument above): this only applies to blocks
// that instantiate other blocks, which keeps `idle` unchanged for blocks
// without instantiations.
absl::StatusOr<bool> IsFreeRunningStatelessPipeline(ScheduledBlock* block) {
  if (!absl::c_any_of(block->GetInstantiations(), [](Instantiation* inst) {
        return inst->kind() == InstantiationKind::kBlock;
      })) {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(bool holds_state, HoldsState(block));
  if (holds_state) {
    return false;
  }
  for (const Stage& stage : block->stages()) {
    if (!IsLiteralUnsignedOne(stage.active_inputs_valid()) ||
        !IsLiteralUnsignedOne(stage.active_outputs_ready())) {
      return false;
    }
    for (Node* node : stage) {
      if (node->Is<Assert>() || node->Is<Trace>() || node->Is<Cover>()) {
        return false;
      }
    }
  }
  return true;
}

// Returns a signal that is 1 iff every stage of `scheduled_block`'s pipeline is
// effectively idle, or std::nullopt if the pipeline contributes no idle terms
// (see `IsFreeRunningStatelessPipeline`).
absl::StatusOr<std::optional<Node*>> PipelineIdleSignal(
    ScheduledBlock* scheduled_block) {
  XLS_ASSIGN_OR_RETURN(bool free_running_stateless,
                       IsFreeRunningStatelessPipeline(scheduled_block));
  if (free_running_stateless) {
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
    XLS_RET_CHECK(stage.IsControlled());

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

    // A block is only idle if every block it instantiates is idle.
    XLS_ASSIGN_OR_RETURN(std::vector<Node*> instantiated_idle_signals,
                         ConnectInstantiatedIdleOutputs(scheduled_block));
    if (scheduled_block->stages().empty()) {
      if (!instantiated_idle_signals.empty()) {
        XLS_ASSIGN_OR_RETURN(
            Node * idle_signal,
            NaryAndIfNeeded(scheduled_block, instantiated_idle_signals,
                            /*name=*/"instantiations_idle"));
        XLS_RETURN_IF_ERROR(
            scheduled_block->AddOutputPort("idle", idle_signal).status());
        changed = true;
      }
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
    XLS_ASSIGN_OR_RETURN(std::optional<Node*> pipeline_idle,
                         PipelineIdleSignal(scheduled_block));
    if (pipeline_idle.has_value()) {
      idle_signals.push_back(*pipeline_idle);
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
        // suppress the idle signal any time the I/O handshake is completing.
        //
        // If the channel doesn't implement a ready/valid handshake (i.e., is a
        // single-value channel), it's presumed to never change in a way that
        // could affect idle status, regardless of flopping.
        Node* valid_signal = nullptr;
        Node* ready_signal = nullptr;
        if (metadata.valid_port.has_value() &&
            metadata.ready_port.has_value()) {
          switch (direction) {
            case ChannelDirection::kSend: {
              XLS_ASSIGN_OR_RETURN(ready_signal, scheduled_block->GetInputPort(
                                                     *metadata.ready_port));
              XLS_ASSIGN_OR_RETURN(
                  OutputPort * valid_port,
                  scheduled_block->GetOutputPort(*metadata.valid_port));
              valid_signal = valid_port->output_source();
              break;
            }
            case ChannelDirection::kReceive: {
              XLS_ASSIGN_OR_RETURN(valid_signal, scheduled_block->GetInputPort(
                                                     *metadata.valid_port));
              XLS_ASSIGN_OR_RETURN(
                  OutputPort * ready_port,
                  scheduled_block->GetOutputPort(*metadata.ready_port));
              ready_signal = ready_port->output_source();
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
        }
      }
    }

    idle_signals.insert(idle_signals.end(), instantiated_idle_signals.begin(),
                        instantiated_idle_signals.end());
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
