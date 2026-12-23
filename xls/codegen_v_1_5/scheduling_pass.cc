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

#include "xls/codegen_v_1_5/scheduling_pass.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/block_conversion_utils.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/name_uniquer.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/proc_instantiation.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/pipeline_schedule.pb.h"

namespace xls::codegen {
namespace {

bool ShouldConvertToScheduledIr(const FunctionBase* fb,
                                std::optional<FunctionBase*> top,
                                const BlockConversionPassOptions& options) {
  if (fb->IsFunction()) {
    if (fb->ForeignFunctionData().has_value()) {
      // Foreign functions are placeholders replaced late in codegen.
      return false;
    }
    if (options.codegen_options.generate_combinational()) {
      return !top.has_value() || *top == fb;
    }
    return options.package_schedule.schedules().contains(fb->name());
  }
  if (fb->IsProc()) {
    return options.codegen_options.generate_combinational() ||
           options.package_schedule.schedules().contains(fb->name());
  }
  return false;
}

template <typename ScheduledFunctionBase>
absl::Status ApplySchedule(ScheduledFunctionBase* fb,
                           const std::optional<PipelineSchedule>& schedule) {
  if (!schedule.has_value()) {
    fb->AddEmptyStages(1);
    for (Node* node : fb->nodes()) {
      XLS_ASSIGN_OR_RETURN(bool added, fb->AddNodeToStage(0, node));
      XLS_RET_CHECK(added) << "Failed to add node to stage: "
                           << node->ToString();
    }
    return absl::OkStatus();
  }

  fb->AddEmptyStages(schedule->length());
  for (Node* node : fb->nodes()) {
    if (schedule->IsScheduled(node)) {
      XLS_ASSIGN_OR_RETURN(bool added,
                           fb->AddNodeToStage(schedule->cycle(node), node));
      XLS_RET_CHECK(added) << "Failed to add node to stage: "
                           << node->ToString();
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<bool> SchedulingPass::RunInternal(
    Package* package, const BlockConversionPassOptions& options,
    PassResults* results, BlockConversionContext& context) const {
  NameUniquer uniquer("__");
  std::optional<FunctionBase*> top = package->GetTop();
  std::string top_name;
  if (top.has_value()) {
    top_name = uniquer.GetSanitizedUniqueName(
        options.codegen_options.module_name().value_or((*top)->name()));
  }

  // Parse and validate all schedules before mutating any FunctionBases so that
  // errors leave the package intact.
  struct ScheduledEntry {
    FunctionBase* old_fb;
    std::optional<PipelineSchedule> schedule;
  };
  std::vector<ScheduledEntry> to_schedule;
  absl::flat_hash_set<const Function*> functions_to_schedule;
  for (FunctionBase* old_fb : package->GetFunctionBases()) {
    if (!ShouldConvertToScheduledIr(old_fb, top, options)) {
      continue;
    }
    std::optional<PipelineSchedule> schedule;
    if (!options.codegen_options.generate_combinational()) {
      XLS_ASSIGN_OR_RETURN(schedule, PipelineSchedule::FromProto(
                                         old_fb, options.package_schedule));
    }
    if (old_fb->IsFunction()) {
      functions_to_schedule.insert(old_fb->AsFunctionOrDie());
    }
    to_schedule.push_back({.old_fb = old_fb, .schedule = std::move(schedule)});
  }

  // Reject any function selected for conversion that is still targeted by an
  // `invoke` node so `RemoveFunctionBase` cannot leave dangling `to_apply`
  // pointers.
  if (!functions_to_schedule.empty()) {
    for (FunctionBase* fb : package->GetFunctionBases()) {
      for (Node* node : fb->nodes()) {
        if (node->Is<Invoke>()) {
          Function* to_apply = node->As<Invoke>()->to_apply();
          if (functions_to_schedule.contains(to_apply)) {
            return absl::InternalError(absl::StrFormat(
                "Detected function call in IR to a non-FFI function `%s`. "
                "Probable cause: IR was not run through optimizer (opt_main) "
                "for inlining.",
                to_apply->name()));
          }
        }
      }
    }
  }

  // Original proc to `scheduled_proc`.
  absl::flat_hash_map<Proc*, Proc*> proc_map;
  bool changed = false;

  for (const ScheduledEntry& entry : to_schedule) {
    FunctionBase* old_fb = entry.old_fb;
    FunctionBase* new_fb = nullptr;
    if (old_fb->IsFunction()) {
      ScheduledFunction* new_fn =
          absl::down_cast<ScheduledFunction*>(package->AddFunction(
              std::make_unique<ScheduledFunction>(old_fb->name(), package)));
      new_fb = new_fn;
      new_fn->MoveFrom(*absl::down_cast<Function*>(old_fb));
      XLS_RETURN_IF_ERROR(ApplySchedule(new_fn, entry.schedule));
    } else if (old_fb->IsProc()) {
      ScheduledProc* new_proc =
          absl::down_cast<ScheduledProc*>(package->AddProc(
              std::make_unique<ScheduledProc>(old_fb->name(), package)));
      new_fb = new_proc;
      new_proc->MoveFrom(*absl::down_cast<Proc*>(old_fb));
      proc_map.emplace(absl::down_cast<Proc*>(old_fb), new_proc);
      XLS_RETURN_IF_ERROR(ApplySchedule(new_proc, entry.schedule));
    }

    if (new_fb != nullptr) {
      changed = true;
      if (top.has_value() && top == old_fb) {
        new_fb->SetName(top_name);
        XLS_RETURN_IF_ERROR(package->SetTop(new_fb));
      } else {
        new_fb->SetName(uniquer.GetSanitizedUniqueName(new_fb->name()));
      }

      if (!old_fb->IsProc()) {
        XLS_RETURN_IF_ERROR(package->RemoveFunctionBase(old_fb));
      }
    }
  }

  XLS_RETURN_IF_ERROR(UpdateProcInstantiationsAndRemoveOldProcs(proc_map));
  return changed;
}

}  // namespace xls::codegen
