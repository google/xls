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

#include "xls/codegen_v_1_5/merge_registers_pass.h"

#include <algorithm>
#include <compare>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/linked_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/block.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {
namespace {

struct RegisterWriteSignature {
  Node* data;
  std::optional<Node*> load_enable;
  std::optional<Node*> reset;

  bool operator==(const RegisterWriteSignature& other) const = default;

  std::strong_ordering operator<=>(const RegisterWriteSignature& other) const {
    // This is an arbitrary ordering, but it lets us put writes in a canonical
    // order, which is all we need.
    //
    // For each field, a missing value always compares as "less than" a present
    // value.
    if (auto cmp = data->id() <=> other.data->id();
        cmp != std::strong_ordering::equal) {
      return cmp;
    }
    if (auto cmp = load_enable.has_value() <=> other.load_enable.has_value();
        cmp != std::strong_ordering::equal) {
      return cmp;
    }
    if (load_enable.has_value()) {
      if (auto cmp = (*load_enable)->id() <=> (*other.load_enable)->id();
          cmp != std::strong_ordering::equal) {
        return cmp;
      }
    }
    if (auto cmp = reset.has_value() <=> other.reset.has_value();
        cmp != std::strong_ordering::equal) {
      return cmp;
    }
    if (reset.has_value()) {
      if (auto cmp = (*reset)->id() <=> (*other.reset)->id();
          cmp != std::strong_ordering::equal) {
        return cmp;
      }
    }
    return std::strong_ordering::equal;
  }

  template <typename H>
  friend H AbslHashValue(H h, const RegisterWriteSignature& s) {
    return H::combine(std::move(h), s.data, s.load_enable, s.reset);
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const RegisterWriteSignature& s) {
    absl::Format(
        &sink, "{data: %s, load_enable: %s, reset: %s}", s.data->ToString(),
        s.load_enable.has_value() ? (*s.load_enable)->ToString() : "nullopt",
        s.reset.has_value() ? (*s.reset)->ToString() : "nullopt");
  }
};

struct RegisterSignature {
  Type* type;
  std::optional<Value> reset_value;
  std::vector<RegisterWriteSignature> writes;

  bool operator==(const RegisterSignature& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const RegisterSignature& s) {
    return H::combine(std::move(h), s.type, s.reset_value, s.writes);
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const RegisterSignature& s) {
    absl::Format(
        &sink, "{type: %s, reset_value: %s, writes: %s}", s.type->ToString(),
        s.reset_value.has_value() ? s.reset_value->ToString() : "nullopt",
        absl::StrJoin(s.writes, ", "));
  }
};

absl::StatusOr<RegisterSignature> GetRegisterSignature(Register* reg,
                                                       Block* block) {
  XLS_ASSIGN_OR_RETURN(absl::Span<RegisterWrite* const> writes,
                       block->GetRegisterWrites(reg));

  std::vector<RegisterWriteSignature> write_sigs;
  write_sigs.reserve(writes.size());
  for (RegisterWrite* write : writes) {
    write_sigs.push_back(RegisterWriteSignature{
        .data = write->data(),
        .load_enable = write->load_enable(),
        .reset = write->reset(),
    });
  }

  // Put the writes in a canonical order, for easy comparison.
  absl::c_sort(write_sigs);

  return RegisterSignature{
      .type = reg->type(),
      .reset_value = reg->reset_value(),
      .writes = std::move(write_sigs),
  };
}

// Detaches `node` from stage-owned control signal pointers
// (`active_inputs_valid`, `active_outputs_ready`, `outputs_valid`) in `block`
// by redirecting each matching signal to a stage-local `Op::kIdentity` of
// `replacement`.
absl::Status DetachStageControlUses(Block* block, Node* node,
                                    Node* replacement) {
  for (int64_t s = 0; s < block->stages().size(); ++s) {
    Stage& stage = block->stages()[s];
    if (stage.active_inputs_valid() == node) {
      XLS_ASSIGN_OR_RETURN(Node * ident,
                           block->MakeNodeInStage<UnOp>(
                               s, node->loc(), replacement, Op::kIdentity));
      stage.set_active_inputs_valid(ident);
    }
    if (stage.active_outputs_ready() == node) {
      XLS_ASSIGN_OR_RETURN(Node * ident,
                           block->MakeNodeInStage<UnOp>(
                               s, node->loc(), replacement, Op::kIdentity));
      stage.set_active_outputs_ready(ident);
    }
    if (stage.outputs_valid() == node) {
      XLS_ASSIGN_OR_RETURN(Node * ident,
                           block->MakeNodeInStage<UnOp>(
                               s, node->loc(), replacement, Op::kIdentity));
      stage.set_outputs_valid(ident);
    }
  }
  return absl::OkStatus();
}

// Ranks equivalent registers by how early their `RegisterRead` is available:
//   -1               : unstaged read (or any read on an unscheduled block)
//   0 .. num_stages-1: staged read at that stage index
//   int64_t::max()   : unread register (no `RegisterRead`)
//
// Choosing the minimum-rank register as authoritative ensures every duplicate's
// consumers can legally read it without moving, unstaging, or synthesizing
// `auth_read`.
absl::StatusOr<int64_t> GetRegisterReadRank(Register* reg, Block* block) {
  auto read_status = block->GetRegisterRead(reg);
  if (!read_status.ok()) {
    return std::numeric_limits<int64_t>::max();
  }
  RegisterRead* read = *read_status;
  if (!block->IsScheduled() || !block->IsStaged(read)) {
    return -1;
  }
  return block->GetStageIndex(read);
}

absl::StatusOr<Register*> SelectAuthoritativeRegister(
    absl::Span<Register* const> equivalents, Block* block) {
  XLS_RET_CHECK(!equivalents.empty());
  Register* best_reg = equivalents[0];
  XLS_ASSIGN_OR_RETURN(int64_t best_rank, GetRegisterReadRank(best_reg, block));
  for (Register* candidate : equivalents.subspan(1)) {
    XLS_ASSIGN_OR_RETURN(int64_t candidate_rank,
                         GetRegisterReadRank(candidate, block));
    if (candidate_rank < best_rank) {
      best_reg = candidate;
      best_rank = candidate_rank;
    }
  }
  return best_reg;
}

absl::Status MergeRegisters(Register* authoritative_reg, Register* dupe_reg,
                            Block* block) {
  auto dupe_read_status = block->GetRegisterRead(dupe_reg);
  if (dupe_read_status.ok()) {
    RegisterRead* dupe_read = *dupe_read_status;
    XLS_ASSIGN_OR_RETURN(RegisterRead * auth_read,
                         block->GetRegisterRead(authoritative_reg));
    if (block->IsScheduled()) {
      bool same_stage = false;
      if (block->IsStaged(auth_read)) {
        XLS_RET_CHECK(block->IsStaged(dupe_read))
            << "Authoritative register read " << auth_read->GetName()
            << " is staged, but duplicate register read "
            << dupe_read->GetName() << " is unstaged.";
        XLS_ASSIGN_OR_RETURN(int64_t auth_stage,
                             block->GetStageIndex(auth_read));
        XLS_ASSIGN_OR_RETURN(int64_t dupe_stage,
                             block->GetStageIndex(dupe_read));
        XLS_RET_CHECK_LE(auth_stage, dupe_stage)
            << "Authoritative register read " << auth_read->GetName()
            << " (stage " << auth_stage
            << ") must not be scheduled after duplicate register read "
            << dupe_read->GetName() << " (stage " << dupe_stage << ").";
        same_stage = (auth_stage == dupe_stage);
      }
      if (!same_stage) {
        // Detach stage-owned control uses of `dupe_read` before
        // `ReplaceUsesWith` so `ReplaceImplicitUsesWith` neither fails a
        // cross-stage check nor implicitly pulls an unstaged `auth_read` into
        // `dupe_read`'s stage.
        XLS_RETURN_IF_ERROR(
            DetachStageControlUses(block, dupe_read, auth_read));
      }
    }
    XLS_RETURN_IF_ERROR(dupe_read->ReplaceUsesWith(auth_read));
    XLS_RETURN_IF_ERROR(block->RemoveNode(dupe_read));
  }

  XLS_ASSIGN_OR_RETURN(absl::Span<RegisterWrite* const> dupe_writes,
                       block->GetRegisterWrites(dupe_reg));
  std::vector<RegisterWrite*> writes_to_remove(dupe_writes.begin(),
                                               dupe_writes.end());
  for (RegisterWrite* write : writes_to_remove) {
    XLS_RETURN_IF_ERROR(block->RemoveNode(write));
  }

  return block->RemoveRegister(dupe_reg);
}

absl::StatusOr<bool> MergeRegistersInBlock(Block* block) {
  bool changed = false;

  absl::linked_hash_map<RegisterSignature, std::vector<Register*>>
      equivalent_registers;
  equivalent_registers.reserve(block->GetRegisters().size());
  for (Register* reg : block->GetRegisters()) {
    XLS_ASSIGN_OR_RETURN(RegisterSignature sig,
                         GetRegisterSignature(reg, block));
    auto& equivalents = equivalent_registers[sig];
    equivalents.push_back(reg);
  }

  for (const auto& [sig, equivalents] : equivalent_registers) {
    if (equivalents.size() < 2) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(Register * authoritative_reg,
                         SelectAuthoritativeRegister(equivalents, block));
    for (Register* dupe_reg : equivalents) {
      if (dupe_reg == authoritative_reg) {
        continue;
      }
      XLS_RETURN_IF_ERROR(MergeRegisters(authoritative_reg, dupe_reg, block));
      changed = true;
    }
  }

  return changed;
}

}  // namespace

absl::StatusOr<bool> MergeRegistersPass::RunInternal(
    Package* package, const BlockConversionPassOptions& options,
    PassResults* results, BlockConversionContext& context) const {
  if (options.codegen_options.register_merge_strategy() ==
      verilog::CodegenOptions::RegisterMergeStrategy::kDontMerge) {
    return false;
  }

  bool changed = false;
  for (const std::unique_ptr<Block>& block : package->blocks()) {
    while (true) {
      XLS_ASSIGN_OR_RETURN(bool merged, MergeRegistersInBlock(block.get()));
      if (!merged) {
        break;
      }
      changed |= merged;
    }
  }
  return changed;
}

}  // namespace xls::codegen
