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

#include "xls/passes/repopulate_cached_proc_state_info_pass.h"

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/proc.h"
#include "xls/passes/cached_state_element_query_engine.h"
#include "xls/passes/lazy_ternary_query_engine.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/partial_info_query_engine.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/proc_state_range_query_engine.h"

namespace xls {

absl::StatusOr<bool> RepopulateCachedProcStateInfoPass::RunOnProcInternal(
    Proc* proc, const OptimizationPassOptions& options, PassResults* results,
    OptimizationContext& context) const {
  using CachedQE = CachedStateElementQueryEngine;
  ProcStateRangeQueryEngine base_qe;
  XLS_RETURN_IF_ERROR(base_qe.Populate(proc).status())
      << "Failed to compute the inductive ranges for proc state on proc "
      << proc->name();
  XLS_RETURN_IF_ERROR(
      CachedQE::FromContext<PartialInfoQueryEngine>(context, proc)
          ->ComputeWithStateInfo(base_qe))
      << "Failed to compute the partial info for proc state on proc "
      << proc->name();
  XLS_RETURN_IF_ERROR(
      CachedQE::FromContext<LazyTernaryQueryEngine>(context, proc)
          ->ComputeWithStateInfo(base_qe))
      << "Failed to compute the ternary info for proc state on proc "
      << proc->name();
  return false;
}

}  // namespace xls
