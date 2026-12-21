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

#include "xls/codegen_v_1_5/state_to_register_io_lowering_pass.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/block.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {
namespace {

bool IsDatalessStateElementType(const Type* type) {
  if (type->IsToken()) {
    return true;
  }
  if (type->IsTuple()) {
    for (const Type* element : type->AsTupleOrDie()->element_types()) {
      if (!IsDatalessStateElementType(element)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Replaces `old_node` with `new_node` in the given block. Returns whether
// `old_node` was removed after the replacement.
absl::StatusOr<bool> ReplaceNode(ScheduledBlock* block, Node* old_node,
                                 Node* new_node,
                                 bool replace_implicit_uses = true) {
  XLS_RETURN_IF_ERROR(old_node->ReplaceUsesWith(
      new_node, [&](Node* n) { return n != new_node; }, replace_implicit_uses));

  if (old_node->Is<StateRead>()) {
    XLS_RETURN_IF_ERROR(block->RemoveNodeFromStage(old_node).status());
    XLS_RETURN_IF_ERROR(old_node->function_base()->RemoveNode(old_node));
    return false;
  }
  if (old_node->IsDead()) {
    XLS_RETURN_IF_ERROR(block->RemoveNode(old_node));
    return true;
  }
  return false;
}

bool IsResetActiveNode(const Node* n, const Node* reset_port, bool active_low) {
  if (!active_low) {
    return n == reset_port;
  }
  return IsNotOf(n, reset_port);
}

// Returns true if `cand` is an unstaged `Or(stage_done, reset_active)` load
// enable matching `CreatePipelineRegister` when `reset_data_path` is false.
bool IsStageDoneOrUnresetActive(Node* cand, const Node* stage_done,
                                const ScheduledBlock* block,
                                const Node* reset_port, bool active_low) {
  return cand->op() == Op::kOr && !block->IsStaged(cand) &&
         cand->operand_count() == 2 && cand->operand(0) == stage_done &&
         IsResetActiveNode(cand->operand(1), reset_port, active_low);
}

// Returns true if `reg_read` is a staged `RegisterRead` in `pipeline_regs`
// whose `RegisterWrite` updates unconditionally on `stage_done[reg_stage - 1]`
// (as opposed to being clock-gated by an `ObservableGate`).
absl::StatusOr<bool> IsUnconditionalStagePipelineRegister(
    RegisterRead* reg_read, const absl::flat_hash_set<Register*>& pipeline_regs,
    ScheduledBlock* block, const BlockConversionPassOptions& options) {
  Register* reg = reg_read->GetRegister();
  if (!pipeline_regs.contains(reg) || !block->IsStaged(reg_read)) {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(int64_t reg_stage, block->GetStageIndex(reg_read));
  if (reg_stage <= 0) {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(RegisterWrite * rw, block->GetUniqueRegisterWrite(reg));
  if (!rw->load_enable().has_value()) {
    return false;
  }
  Node* stage_done = block->stages()[reg_stage - 1].stage_done();
  if (stage_done == nullptr) {
    return false;
  }
  Node* le = *rw->load_enable();
  if (le == stage_done) {
    return true;
  }
  if (block->GetResetPort().has_value() &&
      options.codegen_options.reset().has_value() &&
      !options.codegen_options.reset()->reset_data_path() &&
      IsStageDoneOrUnresetActive(
          le, stage_done, block, *block->GetResetPort(),
          options.codegen_options.reset()->active_low())) {
    return true;
  }
  return false;
}

// Walks backward through `Op::kIdentity` wrappers and unconditional stage
// pipeline registers in `pipeline_regs` (stopping at any clock-gated
// `ObservableGate` register).
absl::StatusOr<Node*> UnwrapUnconditionalPipelineRegisters(
    Node* node, const absl::flat_hash_set<Register*>& pipeline_regs,
    ScheduledBlock* block, const BlockConversionPassOptions& options) {
  Node* cur = node;
  while (cur->op() == Op::kIdentity || cur->Is<RegisterRead>()) {
    if (cur->op() == Op::kIdentity) {
      cur = cur->operand(0);
      continue;
    }
    RegisterRead* rr = cur->As<RegisterRead>();
    XLS_ASSIGN_OR_RETURN(bool unconditional,
                         IsUnconditionalStagePipelineRegister(rr, pipeline_regs,
                                                              block, options));
    if (!unconditional) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(RegisterWrite * rw,
                         block->GetUniqueRegisterWrite(rr->GetRegister()));
    cur = rw->data();
  }
  return cur;
}

// Returns true if `pred_opt` is statically constant 0 (directly or through
// unconditional stage pipeline registers).
absl::StatusOr<bool> IsStaticallyZeroPredicate(
    std::optional<Node*> pred_opt,
    const absl::flat_hash_set<Register*>& pipeline_regs, ScheduledBlock* block,
    const BlockConversionPassOptions& options) {
  if (!pred_opt.has_value()) {
    return false;
  }
  XLS_ASSIGN_OR_RETURN(Node * unwrapped,
                       UnwrapUnconditionalPipelineRegisters(
                           *pred_opt, pipeline_regs, block, options));
  return IsLiteralZero(unwrapped);
}

// Returns true if `write` can actually modify its state element (excluding
// statically disabled literal-0-predicated writes and no-op self-assignments,
// including across unconditional single-activation pipeline registers).
absl::StatusOr<bool> IsActiveStateWrite(
    const Next* write, const absl::flat_hash_set<const Node*>& reads_set,
    const absl::flat_hash_set<Register*>& pipeline_regs, ScheduledBlock* block,
    const BlockConversionPassOptions& options) {
  XLS_ASSIGN_OR_RETURN(bool is_zero_pred,
                       IsStaticallyZeroPredicate(
                           write->predicate(), pipeline_regs, block, options));
  if (is_zero_pred) {
    return false;
  }
  // Unwrapping unconditional stage flops stays within one activation and
  // detects no-op self-assignments without treating clock-gated flops (which
  // can retain stale values) as no-ops.
  XLS_ASSIGN_OR_RETURN(Node * unwrapped_val,
                       UnwrapUnconditionalPipelineRegisters(
                           write->value(), pipeline_regs, block, options));
  return !reads_set.contains(unwrapped_val);
}

// Resolves `ub(pred, stage_k)`: the value of predicate `pred` available at
// `stage_k` if `s(pred) <= stage_k`, or `std::nullopt` (representing constant
// `1`) if `pred` is unpredicated, known `1`, clock-gated before `stage_k`, or
// not yet computed at `stage_k`.
absl::StatusOr<std::optional<Node*>> ResolvePredicateUpperBoundAtStage(
    std::optional<Node*> pred_opt, int64_t stage_k,
    const absl::flat_hash_set<Register*>& pipeline_regs, ScheduledBlock* block,
    const BlockConversionPassOptions& options) {
  if (!pred_opt.has_value() || IsLiteralUnsignedOne(*pred_opt)) {
    return std::nullopt;
  }
  Node* cur = *pred_opt;
  while (cur->Is<RegisterRead>()) {
    RegisterRead* rr = cur->As<RegisterRead>();
    Register* reg = rr->GetRegister();
    if (!pipeline_regs.contains(reg)) {
      break;
    }
    if (block->IsStaged(rr)) {
      XLS_ASSIGN_OR_RETURN(int64_t cur_stage, block->GetStageIndex(rr));
      if (cur_stage <= stage_k) {
        break;
      }
    }
    XLS_ASSIGN_OR_RETURN(bool unconditional,
                         IsUnconditionalStagePipelineRegister(rr, pipeline_regs,
                                                              block, options));
    if (!unconditional) {
      // Clock-gated (`kObservableGate`) pipeline flops can retain a stale `1`
      // when their gate condition is false, so `rw->data()` is not a sound
      // upper bound for earlier stages.
      return std::nullopt;
    }
    XLS_ASSIGN_OR_RETURN(RegisterWrite * rw,
                         block->GetUniqueRegisterWrite(reg));
    cur = rw->data();
  }
  if (IsLiteralUnsignedOne(cur)) {
    return std::nullopt;
  }
  if (!block->IsStaged(cur)) {
    return cur;
  }
  XLS_ASSIGN_OR_RETURN(int64_t cur_stage, block->GetStageIndex(cur));
  if (cur_stage <= stage_k) {
    return cur;
  }
  // Predicate is computed in a later stage (> stage_k); conservatively assume
  // active until that stage is reached. Note that
  // `PipelineRegisterInsertionPass::CalculateConcurrentStages` relies on this
  // conservative `1` upper bound prior to `cur_stage` for stage mutex sharing.
  return std::nullopt;
}

// Represents the disjunction of 1-bit predicates as either a static constant
// (`false` = always false, `true` = always true) or a dynamic IR `Node*`.
using DisjoinedPredicate = std::variant<bool, Node*>;

// Computes the disjunction (OR) of a list of optional 1-bit predicates where
// `std::nullopt` denotes constant `1`. When multiple distinct predicates are
// combined, the resulting `Or` node is staged in `stage_index`.
absl::StatusOr<DisjoinedPredicate> DisjoinPredicates(
    ScheduledBlock* block, absl::Span<const std::optional<Node*>> terms,
    int64_t stage_index, const SourceInfo& loc = SourceInfo()) {
  std::vector<Node*> unique_nodes;
  unique_nodes.reserve(terms.size());
  absl::flat_hash_set<Node*> seen_nodes;
  for (const std::optional<Node*>& term : terms) {
    if (!term.has_value() || IsLiteralUnsignedOne(*term)) {
      return true;
    }
    if (IsLiteralZero(*term)) {
      continue;
    }
    if (seen_nodes.insert(*term).second) {
      unique_nodes.push_back(*term);
    }
  }
  if (unique_nodes.empty()) {
    return false;
  }
  if (unique_nodes.size() == 1) {
    return unique_nodes.front();
  }
  XLS_ASSIGN_OR_RETURN(
      Node * disjoined,
      block->MakeNodeInStage<NaryOp>(stage_index, loc, unique_nodes, Op::kOr));
  return disjoined;
}

// Creates a 1-bit per-stage scoreboard register clocked on `stage_done[stage_s
// - 1]` using the same datapath reset behavior as `CreatePipelineRegister`.
// Returns an unstaged `RegisterRead` of the register.
absl::StatusOr<RegisterRead*> CreateScoreboardRegister(
    ScheduledBlock* block, std::string_view base_name, int64_t stage_s,
    Node* data, const SourceInfo& loc,
    const BlockConversionPassOptions& options) {
  Type* u1 = block->package()->GetBitsType(1);
  std::optional<Value> reset_value;
  std::optional<Node*> reset_signal;
  if (block->GetResetPort().has_value() &&
      options.codegen_options.reset().has_value() &&
      options.codegen_options.reset()->reset_data_path()) {
    reset_value = ZeroOfType(u1);
    reset_signal = block->GetResetPort();
  }

  std::string reg_name = block->UniquifyNodeName(base_name);
  XLS_ASSIGN_OR_RETURN(Register * reg,
                       block->AddRegister(reg_name, u1, reset_value, loc));

  XLS_ASSIGN_OR_RETURN(Node * stage_done,
                       block->GetOrCreateStageDone(stage_s - 1));
  Node* load_enable = stage_done;

  if (block->GetResetPort().has_value() &&
      options.codegen_options.reset().has_value() &&
      !options.codegen_options.reset()->reset_data_path()) {
    Node* reset_active = *block->GetResetPort();
    if (options.codegen_options.reset()->active_low()) {
      XLS_ASSIGN_OR_RETURN(reset_active, block->MakeNodeWithName<UnOp>(
                                             SourceInfo(), reset_active,
                                             Op::kNot, "reset_active"));
    }
    XLS_ASSIGN_OR_RETURN(
        load_enable,
        block->MakeNode<NaryOp>(
            loc, absl::MakeConstSpan({load_enable, reset_active}), Op::kOr));
  }

  XLS_RETURN_IF_ERROR(block
                          ->MakeNodeWithName<RegisterWrite>(
                              loc, data, load_enable, reset_signal, reg,
                              absl::StrCat(reg->name(), "_write"))
                          .status());
  return block->MakeNodeWithName<RegisterRead>(loc, reg, reg->name());
}

template <typename AccessNode>
absl::StatusOr<DisjoinedPredicate> ResolveDisjoinedUpperBoundBeforeStage(
    ScheduledBlock* block,
    const absl::btree_map<int64_t, std::vector<AccessNode*>>& accesses_by_stage,
    int64_t stage_s, const absl::flat_hash_set<Register*>& pipeline_regs,
    const BlockConversionPassOptions& options, const SourceInfo& loc) {
  XLS_RET_CHECK_GE(stage_s, 1);
  std::vector<std::optional<Node*>> ub_terms;
  for (auto it = accesses_by_stage.lower_bound(stage_s);
       it != accesses_by_stage.end(); ++it) {
    for (AccessNode* access : it->second) {
      XLS_ASSIGN_OR_RETURN(
          std::optional<Node*> ub,
          ResolvePredicateUpperBoundAtStage(access->predicate(), stage_s - 1,
                                            pipeline_regs, block, options));
      ub_terms.push_back(ub);
    }
  }
  return DisjoinPredicates(block, ub_terms, stage_s - 1, loc);
}

template <typename AccessNode>
absl::StatusOr<absl::flat_hash_map<int64_t, Node*>> BuildInFlightScoreboard(
    ScheduledBlock* block, const StateElement& state_element,
    const absl::btree_map<int64_t, std::vector<AccessNode*>>& accesses_by_stage,
    int64_t first_stage, int64_t last_stage, std::string_view suffix,
    const absl::flat_hash_set<Register*>& pipeline_regs,
    const BlockConversionPassOptions& options) {
  absl::flat_hash_map<int64_t, Node*> in_flight;
  for (int64_t s = first_stage; s <= last_stage; ++s) {
    XLS_ASSIGN_OR_RETURN(DisjoinedPredicate d,
                         ResolveDisjoinedUpperBoundBeforeStage(
                             block, accesses_by_stage, s, pipeline_regs,
                             options, state_element.loc()));
    if (const bool* constant = std::get_if<bool>(&d)) {
      if (*constant) {
        // Constant-1 folding: `pending_<suffix>[s]` is always 1 whenever stage
        // `s` holds a valid activation, so reuse `inputs_valid` directly.
        in_flight[s] = block->stages()[s].inputs_valid();
      }
      continue;
    }
    Node* stage_valid = block->stages()[s].inputs_valid();
    XLS_ASSIGN_OR_RETURN(
        RegisterRead * sb_read,
        CreateScoreboardRegister(
            block,
            absl::StrFormat("p%d_%s_%s", s - 1, state_element.name(), suffix),
            s, std::get<Node*>(d), state_element.loc(), options));
    XLS_ASSIGN_OR_RETURN(
        in_flight[s],
        block->MakeNode<NaryOp>(
            state_element.loc(),
            absl::MakeConstSpan({stage_valid, static_cast<Node*>(sb_read)}),
            Op::kAnd));
  }
  return in_flight;
}

// Collects unwrapped predicate disjuncts from `pred_opt` into `read_pred_terms`
// (decomposing top-level `Op::kOr` ops). Returns true if the read is
// unconditional (unpredicated or literal `1`).
absl::StatusOr<bool> CollectCoveringReadPredicates(
    std::optional<Node*> pred_opt,
    const absl::flat_hash_set<Register*>& pipeline_regs, ScheduledBlock* block,
    const BlockConversionPassOptions& options,
    absl::flat_hash_set<Node*>& read_pred_terms) {
  if (!pred_opt.has_value()) {
    return true;
  }
  std::vector<Node*> stack{*pred_opt};
  absl::flat_hash_set<Node*> visited;
  while (!stack.empty()) {
    Node* cur = stack.back();
    stack.pop_back();
    XLS_ASSIGN_OR_RETURN(cur, UnwrapUnconditionalPipelineRegisters(
                                  cur, pipeline_regs, block, options));
    if (IsLiteralUnsignedOne(cur)) {
      return true;
    }
    if (!visited.insert(cur).second) {
      continue;
    }
    read_pred_terms.insert(cur);
    if (cur->op() == Op::kOr) {
      for (Node* operand : cur->operands()) {
        stack.push_back(operand);
      }
    }
  }
  return false;
}

// Returns true if `write`'s predicate syntactically implies one of the
// unwrapped read predicate terms in `read_pred_terms` (decomposing top-level
// `Op::kAnd` conjuncts).
absl::StatusOr<bool> IsWriteCoveredByEarlierReads(
    const Next* write, const absl::flat_hash_set<Node*>& read_pred_terms,
    const absl::flat_hash_set<Register*>& pipeline_regs, ScheduledBlock* block,
    const BlockConversionPassOptions& options) {
  if (!write->predicate().has_value()) {
    return false;
  }
  std::vector<Node*> stack{*write->predicate()};
  absl::flat_hash_set<Node*> visited;
  while (!stack.empty()) {
    Node* cur = stack.back();
    stack.pop_back();
    XLS_ASSIGN_OR_RETURN(cur, UnwrapUnconditionalPipelineRegisters(
                                  cur, pipeline_regs, block, options));
    if (IsLiteralUnsignedOne(cur) || !visited.insert(cur).second) {
      continue;
    }
    if (read_pred_terms.contains(cur)) {
      return true;
    }
    if (cur->op() == Op::kAnd) {
      for (Node* operand : cur->operands()) {
        stack.push_back(operand);
      }
    }
  }
  return false;
}

// Determines whether cross-stage WAW write squashing should be activated on a
// state element: returns true iff writes span multiple stages (`w_min < w_max`)
// and at least one early write (`stage(w) < w_max`) is not provably serialized
// behind a `StateRead` at stage `<= stage(w)` (whose RAW hazard gate already
// prevents that write from overtaking any older in-flight write).
//
// This is a reachability filter rather than a profitability heuristic: it
// skips squashing only when overtaking is provably impossible, and enables it
// whenever a blind early write can overtake an older write (matching XLS's
// default preference for dynamic throughput without guessing issue frequency).
absl::StatusOr<bool> ShouldEnableWawSquashing(
    ScheduledBlock* block,
    const absl::btree_map<int64_t, std::vector<StateRead*>>& reads_by_stage,
    const absl::btree_map<int64_t, std::vector<Next*>>& writes_by_stage,
    const absl::flat_hash_set<Register*>& pipeline_regs,
    const BlockConversionPassOptions& options) {
  if (writes_by_stage.size() < 2) {
    return false;
  }
  const int64_t w_max = writes_by_stage.rbegin()->first;
  auto read_it = reads_by_stage.begin();
  absl::flat_hash_set<Node*> read_pred_terms;
  for (const auto& [write_stage, stage_writes] : writes_by_stage) {
    if (write_stage >= w_max) {
      break;
    }
    while (read_it != reads_by_stage.end() && read_it->first <= write_stage) {
      for (const StateRead* read : read_it->second) {
        XLS_ASSIGN_OR_RETURN(
            bool unconditional_read,
            CollectCoveringReadPredicates(read->predicate(), pipeline_regs,
                                          block, options, read_pred_terms));
        if (unconditional_read) {
          // Every activation reaching `write_stage` or any later stage has
          // already passed an unconditional RAW gate at `<= write_stage`, so no
          // remaining early write can overtake an older in-flight write.
          return false;
        }
      }
      ++read_it;
    }
    for (const Next* write : stage_writes) {
      XLS_ASSIGN_OR_RETURN(bool covered, IsWriteCoveredByEarlierReads(
                                             write, read_pred_terms,
                                             pipeline_regs, block, options));
      if (!covered) {
        return true;
      }
    }
  }
  return false;
}

// Adds a hazard gate `~access_pred | ~OR(in_flight_hazards)` into stage
// `stage_idx`'s `active_inputs_valid`.
absl::Status AddStageHazardGate(ScheduledBlock* block, int64_t stage_idx,
                                DisjoinedPredicate access_pred,
                                absl::Span<Node* const> in_flight_hazards) {
  if (in_flight_hazards.empty() || (std::holds_alternative<bool>(access_pred) &&
                                    !std::get<bool>(access_pred))) {
    return absl::OkStatus();
  }
  XLS_ASSIGN_OR_RETURN(Node * any_hazard,
                       NaryOrIfNeeded(block, in_flight_hazards));
  XLS_ASSIGN_OR_RETURN(
      Node * no_hazard,
      block->MakeNode<UnOp>(SourceInfo(), any_hazard, Op::kNot));
  Node* hazard_free_or_inactive = no_hazard;
  if (Node* const* access_node = std::get_if<Node*>(&access_pred)) {
    XLS_ASSIGN_OR_RETURN(Node * not_access,
                         block->MakeNodeInStage<UnOp>(stage_idx, SourceInfo(),
                                                      *access_node, Op::kNot));
    XLS_ASSIGN_OR_RETURN(
        hazard_free_or_inactive,
        block->MakeNodeInStage<NaryOp>(
            stage_idx, SourceInfo(), std::vector<Node*>{no_hazard, not_access},
            Op::kOr));
  }

  Stage& stage = block->stages()[stage_idx];
  Node* old_active_inputs_valid = stage.active_inputs_valid();
  XLS_RETURN_IF_ERROR(ReplaceWithAnd(old_active_inputs_valid,
                                     hazard_free_or_inactive,
                                     /*combine_literals=*/true)
                          .status());
  if (old_active_inputs_valid->IsDead()) {
    XLS_RETURN_IF_ERROR(block->RemoveNode(old_active_inputs_valid));
  }
  return absl::OkStatus();
}

absl::Status ReplaceNextsWithEmptyTuple(ScheduledBlock* block,
                                        absl::Span<Next* const> writes) {
  if (writes.empty()) {
    return absl::OkStatus();
  }
  XLS_ASSIGN_OR_RETURN(
      Node * empty_tuple,
      block->MakeNode<Tuple>(SourceInfo{}, absl::Span<Node*>{}));
  for (Next* write : writes) {
    XLS_ASSIGN_OR_RETURN(bool removed, ReplaceNode(block, write, empty_tuple));
    XLS_RET_CHECK(removed);
  }
  return absl::OkStatus();
}

struct PendingWriteToken {
  // 1-bit `p{s-1}_<state>_pending_write` register tracking whether the
  // activation currently in stage `s` still has an unsquashed write at `>= s`.
  Register* pending_flag_reg;
  // `RegisterRead` of `pending_flag_reg`.
  RegisterRead* pending_flag_read;
  // Conservative upper bound of write predicates at stages `>= s`, resolved at
  // stage `s - 1` (constant `1` if not yet computed at `s - 1` or clock-gated).
  DisjoinedPredicate remaining_write_upper_bound;
};

struct WriteSquashingScoreboard {
  absl::flat_hash_map<int64_t, Node*> in_flight_write;
  // Pending-write tokens for `s in [w_min + 1, w_max]`.
  absl::flat_hash_map<int64_t, PendingWriteToken> stage_tokens;
};

absl::StatusOr<WriteSquashingScoreboard> BuildWriteSquashingScoreboard(
    ScheduledBlock* block, const StateElement& state_element,
    const absl::btree_map<int64_t, std::vector<Next*>>& writes_by_stage,
    int64_t first_stage, int64_t w_min, int64_t w_max,
    const absl::flat_hash_set<Register*>& pipeline_regs,
    const BlockConversionPassOptions& options) {
  XLS_RET_CHECK_LE(first_stage, w_min + 1);
  WriteSquashingScoreboard scoreboard;
  // Stages `<= w_min` cannot be squashed by an earlier write, so they use the
  // standard in-flight write scoreboard.
  XLS_ASSIGN_OR_RETURN(scoreboard.in_flight_write,
                       BuildInFlightScoreboard(
                           block, state_element, writes_by_stage, first_stage,
                           w_min, "pending_write", pipeline_regs, options));

  Type* u1 = block->package()->GetBitsType(1);
  std::optional<Value> reset_value = block->GetResetPort().has_value()
                                         ? std::make_optional(ZeroOfType(u1))
                                         : std::nullopt;
  for (int64_t s = w_min + 1; s <= w_max; ++s) {
    XLS_ASSIGN_OR_RETURN(DisjoinedPredicate upper_bound_pred,
                         ResolveDisjoinedUpperBoundBeforeStage(
                             block, writes_by_stage, s, pipeline_regs, options,
                             state_element.loc()));
    // Pending-write token: allocate the Register and RegisterRead now;
    // emit its RegisterWrite after stage hazard gates finalize `stage_done`
    // and `commit_at`.
    std::string reg_name = block->UniquifyNodeName(
        absl::StrFormat("p%d_%s_pending_write", s - 1, state_element.name()));
    XLS_ASSIGN_OR_RETURN(
        Register * reg,
        block->AddRegister(reg_name, u1, reset_value, state_element.loc()));
    XLS_ASSIGN_OR_RETURN(RegisterRead * token_read,
                         block->MakeNodeWithName<RegisterRead>(
                             state_element.loc(), reg, reg->name()));
    scoreboard.stage_tokens[s] =
        PendingWriteToken{.pending_flag_reg = reg,
                          .pending_flag_read = token_read,
                          .remaining_write_upper_bound = upper_bound_pred};
    Node* stage_valid = block->stages()[s].inputs_valid();
    XLS_ASSIGN_OR_RETURN(
        scoreboard.in_flight_write[s],
        block->MakeNode<NaryOp>(
            state_element.loc(),
            absl::MakeConstSpan({stage_valid, static_cast<Node*>(token_read)}),
            Op::kAnd));
  }
  return scoreboard;
}

struct WriteSquashingSignals {
  // Pending-write token read for each stage `s in [w_min + 1, w_max]`.
  absl::flat_hash_map<int64_t, RegisterRead*> pending_write_reads;
  // Stage commit pulse for each write stage `w_stage < w_max`.
  absl::flat_hash_map<int64_t, Node*> commit_at;
};

absl::StatusOr<WriteSquashingSignals> FinalizeWriteSquashingScoreboard(
    ScheduledBlock* block, const StateElement& state_element,
    const absl::btree_map<int64_t, std::vector<Next*>>& writes_by_stage,
    const WriteSquashingScoreboard& scoreboard) {
  WriteSquashingSignals out;
  const int64_t w_min = writes_by_stage.begin()->first;
  const int64_t w_max = writes_by_stage.rbegin()->first;

  for (const auto& [s, token] : scoreboard.stage_tokens) {
    out.pending_write_reads[s] = token.pending_flag_read;
  }

  for (const auto& [w_stage, stage_writes] : writes_by_stage) {
    // `w_max` has no older write stages to squash or mask.
    if (w_stage == w_max) {
      continue;
    }
    std::vector<std::optional<Node*>> write_preds;
    write_preds.reserve(stage_writes.size());
    for (Next* write : stage_writes) {
      write_preds.push_back(write->predicate());
    }
    XLS_ASSIGN_OR_RETURN(DisjoinedPredicate write_at_w,
                         DisjoinPredicates(block, write_preds, w_stage));
    XLS_RET_CHECK(!std::holds_alternative<bool>(write_at_w) ||
                  std::get<bool>(write_at_w));
    XLS_ASSIGN_OR_RETURN(Node * stage_done_w,
                         block->GetOrCreateStageDone(w_stage));
    std::vector<Node*> commit_terms{stage_done_w};
    if (w_stage > w_min) {
      commit_terms.push_back(
          scoreboard.stage_tokens.at(w_stage).pending_flag_read);
    }
    if (Node* const* write_node = std::get_if<Node*>(&write_at_w)) {
      commit_terms.push_back(*write_node);
    }
    XLS_ASSIGN_OR_RETURN(out.commit_at[w_stage],
                         NaryAndIfNeeded(block, commit_terms));
  }

  for (int64_t s = w_min + 1; s <= w_max; ++s) {
    const PendingWriteToken& token = scoreboard.stage_tokens.at(s);
    XLS_RET_CHECK(
        !std::holds_alternative<bool>(token.remaining_write_upper_bound) ||
        std::get<bool>(token.remaining_write_upper_bound));
    std::vector<Node*> younger_commits;
    for (auto it = writes_by_stage.begin();
         it != writes_by_stage.end() && it->first < s; ++it) {
      younger_commits.push_back(out.commit_at.at(it->first));
    }
    XLS_ASSIGN_OR_RETURN(Node * squash_before_s,
                         NaryOrIfNeeded(block, younger_commits, /*name=*/"",
                                        state_element.loc()));
    XLS_ASSIGN_OR_RETURN(
        Node * not_squash,
        block->MakeNode<UnOp>(state_element.loc(), squash_before_s, Op::kNot));
    // The token for stage `s` holds 1 only when all three hold:
    // 1. No younger activation (stage `< s`) commits a write this cycle (also
    //    forces `token_data` to 0 when clearing a stalled token in place).
    std::vector<Node*> data_terms{not_squash};
    if (s - 1 > w_min) {
      // 2. The activation advancing from stage `s - 1` has not already been
      //    squashed in an earlier stage.
      data_terms.push_back(scoreboard.stage_tokens.at(s - 1).pending_flag_read);
    }
    if (Node* const* upper_bound_node =
            std::get_if<Node*>(&token.remaining_write_upper_bound)) {
      // 3. The advancing activation may still write at stage `>= s` (upper
      //    bound resolved at `s - 1`; constant `1` if not yet known there).
      data_terms.push_back(*upper_bound_node);
    }
    XLS_ASSIGN_OR_RETURN(
        Node * token_data,
        NaryAndIfNeeded(block, data_terms, /*name=*/"", state_element.loc()));

    XLS_ASSIGN_OR_RETURN(Node * stage_done_prev,
                         block->GetOrCreateStageDone(s - 1));
    // Latch either when stage `s - 1` advances into `s` or when a younger
    // write squashes stage `s` in place while `s` is stalled (`stage_done_prev`
    // is 0, in which case `not_squash` drives `token_data` to 0).
    XLS_ASSIGN_OR_RETURN(
        Node * token_load_enable,
        block->MakeNode<NaryOp>(
            state_element.loc(),
            absl::MakeConstSpan({stage_done_prev, squash_before_s}), Op::kOr));
    XLS_RETURN_IF_ERROR(
        block
            ->MakeNodeWithName<RegisterWrite>(
                state_element.loc(), token_data, token_load_enable,
                /*reset=*/block->GetResetPort(), token.pending_flag_reg,
                absl::StrCat(token.pending_flag_reg->name(), "_write"))
            .status());
  }
  return out;
}

// Builds the per-stage `active_stage` mask used by `EmitStateRegisterWrite`
// when cross-stage write squashing is enabled.
//
// `EmitStateRegisterWrite` separates when to write from which value to pick:
// - `load_enable` gates on `stage_done` (valid and downstream-ready), so the
//   register only latches when at least one write stage retires.
// - The `OneHotSelect` data mux gates each write on `active_stage & pred`.
//   Without squashing, it uses `inputs_valid & active_inputs_valid` instead of
//   `stage_done` to keep downstream readiness off the wide data-mux path.
//
// Invariant: whenever `load_enable` is 1, `active_stage[s]` must be 1 for the
// youngest (smallest-index) committing write stage and 0 for every other stage
// with an active write. When `load_enable` is 0, the mux output is ignored.
absl::StatusOr<absl::flat_hash_map<int64_t, Node*>>
BuildSquashingActiveStageMap(
    ScheduledBlock* block, const StateElement& state_element,
    const absl::btree_map<int64_t, std::vector<Next*>>& writes_by_stage,
    const absl::flat_hash_map<int64_t, Node*>& commit_at) {
  absl::flat_hash_map<int64_t, Node*> active_stage;
  const int64_t w_max = writes_by_stage.rbegin()->first;
  for (const auto& [w_stage, _] : writes_by_stage) {
    std::vector<Node*> younger_commits;
    for (auto it = writes_by_stage.begin();
         it != writes_by_stage.end() && it->first < w_stage; ++it) {
      younger_commits.push_back(commit_at.at(it->first));
    }
    std::optional<Node*> no_younger_commit;
    if (!younger_commits.empty()) {
      XLS_ASSIGN_OR_RETURN(Node * any_younger,
                           NaryOrIfNeeded(block, younger_commits, /*name=*/"",
                                          state_element.loc()));
      XLS_ASSIGN_OR_RETURN(
          no_younger_commit,
          block->MakeNode<UnOp>(state_element.loc(), any_younger, Op::kNot));
    }
    // If `w_stage` holds valid inputs but is stalled on downstream backpressure
    // (`outputs_ready` / `active_outputs_ready` is 0), omitting `stage_done`
    // can only collide with a different stage committing:
    if (w_stage < w_max) {
      // An older write stage (`> w_stage`) can commit while `w_stage` is
      // stalled, and older commits do not suppress `w_stage`, so it must gate
      // on full `stage_done`.
      XLS_ASSIGN_OR_RETURN(Node * stage_done_w,
                           block->GetOrCreateStageDone(w_stage));
      if (no_younger_commit.has_value()) {
        XLS_ASSIGN_OR_RETURN(
            active_stage[w_stage],
            NaryAndIfNeeded(block, absl::MakeConstSpan(
                                       {stage_done_w, *no_younger_commit})));
      } else {
        active_stage[w_stage] = stage_done_w;
      }
    } else {
      // At `w_max`, no older write stage exists. A younger commit clears
      // `no_younger_commit`, and if no stage commits then `load_enable` is 0.
      // Omitting `outputs_ready` and `active_outputs_ready` keeps them off the
      // data-mux path, matching the non-squashing case.
      Stage& st = block->stages()[w_max];
      std::vector<Node*> terms{st.inputs_valid(), st.active_inputs_valid()};
      if (no_younger_commit.has_value()) {
        terms.push_back(*no_younger_commit);
      }
      XLS_ASSIGN_OR_RETURN(active_stage[w_max], NaryAndIfNeeded(block, terms));
    }
  }
  return active_stage;
}

// Constructs per-stage scoreboard shift registers and stage hazard gates
// (RAW, WAW, WAR) for a state element with at least one non-noop write.
absl::StatusOr<std::optional<WriteSquashingSignals>> AddStateHazardGates(
    ScheduledBlock* block, const StateElement& state_element,
    const absl::btree_map<int64_t, std::vector<StateRead*>>& reads_by_stage,
    const absl::btree_map<int64_t, std::vector<Next*>>& writes_by_stage,
    const absl::flat_hash_set<Register*>& pipeline_regs,
    const BlockConversionPassOptions& options, bool enable_waw_squashing) {
  if (writes_by_stage.empty()) {
    return std::nullopt;
  }
  const int64_t w_min = writes_by_stage.begin()->first;
  const int64_t w_max = writes_by_stage.rbegin()->first;

  std::optional<int64_t> first_obs;
  if (reads_by_stage.begin()->first < w_max) {
    first_obs = reads_by_stage.begin()->first;
  }
  if (w_min < w_max) {
    first_obs = first_obs.has_value() ? std::min(*first_obs, w_min) : w_min;
  }

  absl::flat_hash_map<int64_t, Node*> in_flight_write;
  std::optional<WriteSquashingScoreboard> squashing_scoreboard;
  if (first_obs.has_value()) {
    if (!enable_waw_squashing) {
      XLS_ASSIGN_OR_RETURN(
          in_flight_write,
          BuildInFlightScoreboard(block, state_element, writes_by_stage,
                                  *first_obs + 1, w_max, "pending_write",
                                  pipeline_regs, options));
    } else {
      XLS_ASSIGN_OR_RETURN(
          squashing_scoreboard,
          BuildWriteSquashingScoreboard(block, state_element, writes_by_stage,
                                        *first_obs + 1, w_min, w_max,
                                        pipeline_regs, options));
      in_flight_write = squashing_scoreboard->in_flight_write;
    }
  }

  const int64_t r_max = reads_by_stage.rbegin()->first;
  absl::flat_hash_map<int64_t, Node*> in_flight_read;
  if (w_min < r_max) {
    XLS_ASSIGN_OR_RETURN(
        in_flight_read,
        BuildInFlightScoreboard(block, state_element, reads_by_stage, w_min + 1,
                                r_max, "pending_read", pipeline_regs, options));
  }

  // RAW hazard gates at each read stage r < w_max.
  for (const auto& [r_stage, stage_reads] : reads_by_stage) {
    if (r_stage >= w_max) {
      continue;
    }
    std::vector<Node*> raw_hazards;
    for (int64_t s = r_stage + 1; s <= w_max; ++s) {
      if (auto it = in_flight_write.find(s); it != in_flight_write.end()) {
        raw_hazards.push_back(it->second);
      }
    }
    if (raw_hazards.empty()) {
      continue;
    }
    std::vector<std::optional<Node*>> read_preds;
    read_preds.reserve(stage_reads.size());
    for (StateRead* r : stage_reads) {
      read_preds.push_back(r->predicate());
    }
    XLS_ASSIGN_OR_RETURN(DisjoinedPredicate read_at_r,
                         DisjoinPredicates(block, read_preds, r_stage));
    XLS_RETURN_IF_ERROR(
        AddStageHazardGate(block, r_stage, read_at_r, raw_hazards));
  }

  // WAW (w < w_max, when squashing is disabled) and WAR (w < r_max) hazard
  // gates at each write stage w.
  for (const auto& [w_stage, stage_writes] : writes_by_stage) {
    std::vector<Node*> write_hazards;
    if (!enable_waw_squashing) {
      for (int64_t s = w_stage + 1; s <= w_max; ++s) {
        if (auto it = in_flight_write.find(s); it != in_flight_write.end()) {
          write_hazards.push_back(it->second);
        }
      }
    }
    for (int64_t s = w_stage + 1; s <= r_max; ++s) {
      if (auto it = in_flight_read.find(s); it != in_flight_read.end()) {
        write_hazards.push_back(it->second);
      }
    }
    if (write_hazards.empty()) {
      continue;
    }
    std::vector<std::optional<Node*>> write_preds;
    write_preds.reserve(stage_writes.size());
    for (Next* w : stage_writes) {
      write_preds.push_back(w->predicate());
    }
    XLS_ASSIGN_OR_RETURN(DisjoinedPredicate write_at_w,
                         DisjoinPredicates(block, write_preds, w_stage));
    XLS_RETURN_IF_ERROR(
        AddStageHazardGate(block, w_stage, write_at_w, write_hazards));
  }

  if (enable_waw_squashing) {
    XLS_RET_CHECK(squashing_scoreboard.has_value());
    XLS_ASSIGN_OR_RETURN(
        WriteSquashingSignals squashing_signals,
        FinalizeWriteSquashingScoreboard(block, state_element, writes_by_stage,
                                         *squashing_scoreboard));
    return squashing_signals;
  }
  return std::nullopt;
}

// Emits the RegisterWrite for `state_register` driven by `non_noop_writes`.
// Must be called after stage `active_inputs_valid` gates are finalized so
// `stage_done` and `gates` observe the hazard-gated signals.
absl::Status EmitStateRegisterWrite(
    ScheduledBlock* block, const StateElement& state_element,
    Register* state_register, absl::Span<Next* const> non_noop_writes,
    const absl::btree_map<int64_t, std::vector<Next*>>& writes_by_stage,
    const std::optional<WriteSquashingSignals>& squashing_signals) {
  XLS_RET_CHECK(!non_noop_writes.empty());
  absl::flat_hash_map<int64_t, Node*> active_stage;
  if (squashing_signals.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        active_stage,
        BuildSquashingActiveStageMap(block, state_element, writes_by_stage,
                                     squashing_signals->commit_at));
  }

  std::vector<Node*> gates;
  std::vector<Node*> write_conditions;
  std::vector<Node*> values;
  gates.reserve(non_noop_writes.size());
  write_conditions.reserve(non_noop_writes.size());
  values.reserve(non_noop_writes.size());

  Next* last_write = non_noop_writes.back();
  SourceInfo last_value_loc = last_write->value()->loc();

  for (Next* write : non_noop_writes) {
    XLS_ASSIGN_OR_RETURN(int64_t stage_index, block->GetStageIndex(write));
    Stage& stage = block->stages()[stage_index];

    Node* value = write->value();
    if (block->IsStaged(value) && *block->GetStageIndex(value) != stage_index) {
      XLS_ASSIGN_OR_RETURN(
          value, block->MakeNodeInStage<UnOp>(stage_index, write->loc(), value,
                                              Op::kIdentity));
    }

    std::optional<Node*> predicate = write->predicate();
    if (predicate.has_value() && block->IsStaged(*predicate) &&
        *block->GetStageIndex(*predicate) != stage_index) {
      XLS_ASSIGN_OR_RETURN(
          predicate, block->MakeNodeInStage<UnOp>(stage_index, write->loc(),
                                                  *predicate, Op::kIdentity));
    }
    if (squashing_signals.has_value()) {
      if (auto it = squashing_signals->pending_write_reads.find(stage_index);
          it != squashing_signals->pending_write_reads.end()) {
        Node* token_read = it->second;
        if (predicate.has_value() && !IsLiteralUnsignedOne(*predicate)) {
          XLS_ASSIGN_OR_RETURN(
              predicate,
              block->MakeNode<NaryOp>(
                  write->loc(), absl::MakeConstSpan({*predicate, token_read}),
                  Op::kAnd));
        } else {
          predicate = token_read;
        }
      }
    }

    XLS_ASSIGN_OR_RETURN(Node * stage_done,
                         block->GetOrCreateStageDone(stage_index));
    std::vector<Node*> condition_operands({stage_done});
    if (predicate.has_value()) {
      condition_operands.push_back(*predicate);
    }
    XLS_ASSIGN_OR_RETURN(Node * condition,
                         NaryAndIfNeeded(block, condition_operands));

    if (non_noop_writes.size() > 1) {
      std::vector<Node*> gate_operands;
      if (squashing_signals.has_value()) {
        gate_operands.push_back(active_stage.at(stage_index));
      } else {
        gate_operands.push_back(stage.inputs_valid());
        gate_operands.push_back(stage.active_inputs_valid());
      }
      if (predicate.has_value()) {
        gate_operands.push_back(*predicate);
      }
      XLS_ASSIGN_OR_RETURN(Node * gate, NaryAndIfNeeded(block, gate_operands));
      gates.push_back(gate);
    }
    write_conditions.push_back(condition);
    values.push_back(value);
  }

  Node* final_value = nullptr;
  std::optional<Node*> write_load_enable;
  if (values.size() == 1) {
    final_value = values[0];
    write_load_enable = write_conditions[0];
  } else {
    XLS_ASSIGN_OR_RETURN(
        write_load_enable,
        block->MakeNode<NaryOp>(last_write->loc(), write_conditions, Op::kOr));
    XLS_ASSIGN_OR_RETURN(Node * selector, block->MakeNode<xls::Concat>(
                                              last_write->loc(), gates));
    // Reverse the order of the values, so they match up to the selector.
    std::reverse(values.begin(), values.end());
    XLS_ASSIGN_OR_RETURN(final_value, block->MakeNode<OneHotSelect>(
                                          last_write->loc(), selector, values));
  }

  return block
      ->MakeNode<RegisterWrite>(last_value_loc, final_value,
                                /*load_enable=*/write_load_enable,
                                /*reset=*/block->GetResetPort(), state_register)
      .status();
}

// Lowers a single proc `state_element` and its `StateRead`/`Next` nodes into a
// backing state register, per-stage RAW/WAW/WAR hazard gates, and a
// `RegisterWrite`:
// - No active reads (absent or all statically disabled) or no active writes
//   (only no-op self-writes or statically disabled writes): skips register and
//   hazard allocation, drops all writes, and queues `initial_value` literal
//   replacements for any reads in `deferred_read_replacements`.
// - Dataless state (tokens / empty tuples) with active reads and writes: skips
//   the backing register and `RegisterWrite`, but still inserts hazard gates.
// - Active data state: allocates `__<name>` at the earliest read stage, inserts
//   scoreboard hazard gates onto `active_inputs_valid`, and emits the
//   `RegisterWrite` (single-arm or `OneHotSelect`).
// `StateRead` replacements are queued in `deferred_read_replacements` rather
// than applied immediately so other state elements' scoreboards still see each
// `StateRead` at its true scheduled stage.
absl::Status LowerStateElement(
    ScheduledBlock* block, const StateElement& state_element,
    absl::Span<StateRead* const> reads_for_element, absl::Span<Next*> writes,
    const absl::flat_hash_set<Register*>& pipeline_regs,
    const BlockConversionPassOptions& options,
    std::vector<std::pair<StateRead*, Node*>>& deferred_read_replacements) {
  Type* type = state_element.type();
  const bool has_data = type->GetFlatBitCount() > 0;

  if (!has_data && !IsDatalessStateElementType(type)) {
    return absl::UnimplementedError(absl::StrFormat(
        "Proc has zero-width state element `%s`, but type is: %s, "
        "which is not token, empty tuple, or tuple of tokens.",
        state_element.name(), type->ToString()));
  }

  // Group active StateReads by stage (preserving stage order); statically
  // disabled (`pred = 0`) reads incur no hazards, while still sharing the
  // element's SSA replacement value so every use agrees with `IsNoOpNext`.
  absl::btree_map<int64_t, std::vector<StateRead*>> reads_by_stage;
  std::optional<int64_t> min_read_stage;
  StateRead* earliest_read = nullptr;
  for (StateRead* read : reads_for_element) {
    XLS_ASSIGN_OR_RETURN(int64_t read_stage, block->GetStageIndex(read));
    if (!min_read_stage.has_value() || read_stage < *min_read_stage) {
      min_read_stage = read_stage;
      earliest_read = read;
    }
    XLS_ASSIGN_OR_RETURN(bool is_zero_pred,
                         IsStaticallyZeroPredicate(
                             read->predicate(), pipeline_regs, block, options));
    if (is_zero_pred) {
      continue;
    }
    reads_by_stage[read_stage].push_back(read);
  }

  auto replace_reads_with_init_and_drop_writes = [&]() -> absl::Status {
    if (!reads_for_element.empty()) {
      XLS_ASSIGN_OR_RETURN(Node * init_val, block->MakeNode<xls::Literal>(
                                                earliest_read->loc(),
                                                state_element.initial_value()));
      for (StateRead* read : reads_for_element) {
        deferred_read_replacements.emplace_back(read, init_val);
      }
    }
    return ReplaceNextsWithEmptyTuple(block, writes);
  };

  if (reads_by_stage.empty()) {
    return replace_reads_with_init_and_drop_writes();
  }

  // Partition Nexts into active writes vs. no-op or statically disabled writes
  // BEFORE replacing StateRead nodes.
  absl::flat_hash_set<const Node*> reads_set(reads_for_element.begin(),
                                             reads_for_element.end());
  std::vector<Next*> non_noop_writes;
  non_noop_writes.reserve(writes.size());
  absl::btree_map<int64_t, std::vector<Next*>> writes_by_stage;
  for (Next* write : writes) {
    XLS_ASSIGN_OR_RETURN(
        bool is_active,
        IsActiveStateWrite(write, reads_set, pipeline_regs, block, options));
    if (!is_active) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(int64_t write_stage, block->GetStageIndex(write));
    non_noop_writes.push_back(write);
    writes_by_stage[write_stage].push_back(write);
  }

  if (non_noop_writes.empty()) {
    return replace_reads_with_init_and_drop_writes();
  }

  // Allocate state register (when needed) and record deferred StateRead
  // replacements.
  XLS_RET_CHECK(!reads_by_stage.empty());
  XLS_RET_CHECK(min_read_stage.has_value() && earliest_read != nullptr);
  Register* state_register = nullptr;
  Node* reg_read_or_zero = nullptr;
  if (has_data) {
    std::string name =
        block->UniquifyNodeName(absl::StrCat("__", state_element.name()));
    XLS_ASSIGN_OR_RETURN(
        state_register,
        block->AddRegister(name, state_element.type(),
                           state_element.initial_value(), state_element.loc()));
    XLS_ASSIGN_OR_RETURN(reg_read_or_zero,
                         block->MakeNodeWithNameInStage<RegisterRead>(
                             *min_read_stage, earliest_read->loc(),
                             state_register, /*name=*/state_register->name()));
  } else {
    XLS_ASSIGN_OR_RETURN(reg_read_or_zero, block->MakeNode<xls::Literal>(
                                               earliest_read->loc(),
                                               state_element.initial_value()));
  }

  for (StateRead* read : reads_for_element) {
    deferred_read_replacements.emplace_back(read, reg_read_or_zero);
  }

  XLS_ASSIGN_OR_RETURN(
      bool enable_waw_squashing,
      ShouldEnableWawSquashing(block, reads_by_stage, writes_by_stage,
                               pipeline_regs, options));
  XLS_ASSIGN_OR_RETURN(
      std::optional<WriteSquashingSignals> squashing_signals,
      AddStateHazardGates(block, state_element, reads_by_stage, writes_by_stage,
                          pipeline_regs, options, enable_waw_squashing));

  if (has_data && state_register != nullptr) {
    XLS_RETURN_IF_ERROR(EmitStateRegisterWrite(
        block, state_element, state_register, non_noop_writes, writes_by_stage,
        squashing_signals));
  }

  return ReplaceNextsWithEmptyTuple(block, writes);
}

absl::StatusOr<bool> LowerStateIoForBlock(
    ScheduledBlock* block, const BlockConversionPassOptions& options) {
  XLS_RET_CHECK(block->source() != nullptr);
  Proc* source_proc = block->source()->AsProcOrDie();
  if (source_proc->StateElements().empty()) {
    return false;
  }

  // Snapshot registers present prior to state lowering (all created by
  // PipelineRegisterInsertionPass) so we can trace pipelined predicates back to
  // earlier stages.
  absl::flat_hash_set<Register*> pipeline_regs(block->GetRegisters().begin(),
                                               block->GetRegisters().end());

  absl::flat_hash_map<StateElement*, std::vector<StateRead*>> state_reads;
  absl::flat_hash_map<StateElement*, std::vector<Next*>> next_values;

  for (int stage = 0; stage < block->stages().length(); ++stage) {
    for (Node* node : block->stages()[stage]) {
      if (node->Is<StateRead>()) {
        StateRead* state_read = node->As<StateRead>();
        state_reads[state_read->state_element()].push_back(state_read);
      } else if (node->Is<Next>()) {
        Next* next = node->As<Next>();
        next_values[next->state_element()].push_back(next);
      }
    }
  }

  std::vector<std::pair<StateRead*, Node*>> deferred_read_replacements;
  for (StateElement* state_element : source_proc->StateElements()) {
    XLS_RETURN_IF_ERROR(
        LowerStateElement(block, *state_element, state_reads[state_element],
                          absl::MakeSpan(next_values[state_element]),
                          pipeline_regs, options, deferred_read_replacements));
  }
  for (const auto& [read, replacement] : deferred_read_replacements) {
    XLS_ASSIGN_OR_RETURN(bool read_removed,
                         ReplaceNode(block, read, replacement,
                                     /*replace_implicit_uses=*/false));
    XLS_RET_CHECK(!read_removed);
  }

  XLS_RETURN_IF_ERROR(source_proc->RemoveAllStateElements());
  return true;
}

}  // namespace

absl::StatusOr<bool> StateToRegisterIoLoweringPass::RunInternal(
    Package* package, const BlockConversionPassOptions& options,
    PassResults* results, BlockConversionContext& context) const {
  bool changed = false;
  for (FunctionBase* fb : package->GetFunctionBases()) {
    if (fb->IsBlock() && fb->IsScheduled()) {
      ScheduledBlock* sb = absl::down_cast<ScheduledBlock*>(fb);
      if (sb->source() != nullptr && sb->source()->IsProc()) {
        XLS_ASSIGN_OR_RETURN(bool block_changed,
                             LowerStateIoForBlock(sb, options));
        changed |= block_changed;
      }
    }
  }
  return changed;
}

}  // namespace xls::codegen
