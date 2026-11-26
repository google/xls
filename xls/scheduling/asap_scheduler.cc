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

#include "xls/scheduling/asap_scheduler.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/function_base.h"
#include "xls/scheduling/schedule_bounds.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

// Tighten `bounds` to the ASAP/ALAP bounds for each node. If `schedule_length`
// is given, then the ALAP bounds are computed with the given length. Otherwise,
// we use the minimum viable pipeline length, per the ASAP bounds.
//
// Both schedules will be feasible if no other scheduling constraints are
// applied.
/* static */ absl::Status ASAPScheduler::TightenBounds(
    sched::ScheduleBounds& bounds, std::optional<int64_t> schedule_length) {
  // If we have a schedule length, bound every node to [0, schedule_length - 1]
  // and pin any LastStageConstraint nodes to `schedule_length - 1` (matching
  // SDCSchedulingModel::SetPipelineLength).
  if (schedule_length.has_value()) {
    XLS_RETURN_IF_ERROR(bounds.TightenLastStage(*schedule_length - 1));
  }
  XLS_RETURN_IF_ERROR(bounds.PropagateBounds())
      << "Failed to schedule bounds for " << bounds.graph().name() << ".";
  if (std::optional<FunctionBase*> fb = bounds.graph().function_base();
      fb.has_value()) {
    VLOG(5) << "ASAP bounds: "
            << (*fb)->DumpIr(sched::ScheduleBoundsAnnotator(bounds));
  } else {
    VLOG(5) << "ASAP bounds:\n" << bounds.ToString();
  }
  return absl::OkStatus();
}
absl::Status ASAPScheduler::GenerateHelpfulError(
    absl::Status&& orig_status, std::optional<int64_t> pipeline_stages,
    int64_t clock_period_ps, std::optional<int64_t> worst_case_throughput,
    bool explain_infeasibility) {
  if (!absl::IsResourceExhausted(orig_status) &&
      !absl::IsInternal(orig_status)) {
    return std::move(orig_status);
  }
  absl::StatusBuilder status(std::move(orig_status));
  // Try to figure out what the actual required stages are.
  if (explain_infeasibility && pipeline_stages.has_value()) {
    auto no_length = ComputeBounds(/*pipeline_stages=*/std::nullopt,
                                   clock_period_ps, worst_case_throughput);
    no_length.IgnoreError();
    if (no_length.ok() &&
        no_length->max_lower_bound() + 1 > pipeline_stages.value()) {
      return (status << absl::StrFormat(
                  " Function %s cannot be scheduled in %d "
                  "stages. Computed minimum is --pipeline_stages=%d",
                  graph().name(), pipeline_stages.value(),
                  no_length->max_lower_bound() + 1))
          .SetCode(absl::StatusCode::kInvalidArgument);
    }
  }
  return (status << " Function " << graph().name()
                 << " cannot be scheduled in any number of stages via ASAP "
                    "bounds. Some constraints may be unsatisfiable or "
                    "require a full SDC schedule to resolve.")
      .SetCode(absl::StatusCode::kResourceExhausted);
}

absl::StatusOr<ScheduleCycleMap> ASAPScheduler::Schedule(
    std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
    SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> worst_case_throughput) {
  XLS_ASSIGN_OR_RETURN(
      sched::ScheduleBounds bounds,
      ComputeBounds(pipeline_stages, clock_period_ps, worst_case_throughput,
                    failure_behavior.explain_infeasibility));
  ScheduleCycleMap cycle_map;
  cycle_map.reserve(graph().nodes().size());
  XLS_RET_CHECK(!pipeline_stages.has_value() || pipeline_stages == 1 ||
                pipeline_stages >= bounds.max_lower_bound() + 1)
      << "Pipeline stages must be at least 1 or greater than or equal to "
         "the number of stages in the function. pipeline_stages: "
      << (pipeline_stages ? *pipeline_stages : -1)
      << " max_lower_bound: " << bounds.max_lower_bound();
  // Just schedule everything as soon as possible.
  for (const auto& sn : graph().nodes()) {
    cycle_map[sn.node] = bounds.lb(sn.node);
  }
  return cycle_map;
}

absl::StatusOr<sched::ScheduleBounds> ASAPScheduler::ComputeBounds(
    std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
    std::optional<int64_t> worst_case_throughput, bool explain_infeasibility) {
  VLOG(5) << "ASAP scheduler: graph: " << graph_.name();
  VLOG(5) << "                clock_period_ps: " << clock_period_ps;
  VLOG(5) << "                worst_case_throughput: "
          << worst_case_throughput.value_or(-1);
  VLOG(5) << "                constraints: "
          << absl::StrJoin(constraints_, ", ");
  if (!cached_base_constraints_.has_value()) {
    std::vector<SchedulingConstraint> static_constraints;
    static_constraints.reserve(constraints_.size());
    for (const SchedulingConstraint& constraint : constraints_) {
      if (!std::holds_alternative<BackedgeConstraint>(constraint)) {
        static_constraints.push_back(constraint);
      }
    }
    XLS_ASSIGN_OR_RETURN(
        std::vector<sched::ScheduleBounds::NodeSchedulingConstraint>
            base_constraints,
        sched::ScheduleBounds::ConvertSchedulingConstraints(
            graph_, static_constraints, /*ii=*/std::nullopt,
            sched::ScheduleBounds::kDefaultMaxUpperBound));
    // Add first and last stage constraints.
    using LastStageConstraint =
        sched::ScheduleBounds::NodeSchedulingConstraint::LastStageConstraint;
    for (const ScheduleNode& sn : graph_.nodes()) {
      if (IsUntimed(sn.node)) {
        continue;
      }
      if (sn.schedule_in_first_stage) {
        base_constraints.emplace_back(NodeInCycleConstraint{sn.node, 0});
      }
      if (sn.schedule_in_last_stage) {
        base_constraints.emplace_back(LastStageConstraint{sn.node});
      }
    }
    cached_base_constraints_ = std::move(base_constraints);
  }
  // TODO(allight): ScheduleBounds::Create takes `graph_` by value and copies
  // it, even though ScheduleBounds no longer mutates `graph_`. Since the graph
  // is not terribly large and this copy is only done once per call, keep the
  // value interface for now (also relied on by ComputeAsapAndAlapBounds) and
  // avoid the copy in a follow-up.
  XLS_ASSIGN_OR_RETURN(
      sched::ScheduleBounds bounds,
      sched::ScheduleBounds::Create(
          graph_, clock_period_ps, delay_estimator_, *cached_base_constraints_,
          sched::ScheduleBounds::kDefaultMaxUpperBound));
  if (has_backedge_constraint_ || worst_case_throughput.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        std::vector<sched::ScheduleBounds::NodeSchedulingConstraint>
            backedge_constraints,
        sched::ScheduleBounds::ConvertBackedgeConstraints(
            graph_, worst_case_throughput,
            sched::ScheduleBounds::kDefaultMaxUpperBound,
            arc_worst_case_throughput_, default_arc_worst_case_throughput_));
    for (const auto& constraint : backedge_constraints) {
      bounds.AddConstraint(constraint);
    }
  }
  absl::Status tighten_bounds_status = TightenBounds(bounds, pipeline_stages);
  if (!tighten_bounds_status.ok()) {
    return GenerateHelpfulError(std::move(tighten_bounds_status),
                                pipeline_stages, clock_period_ps,
                                worst_case_throughput, explain_infeasibility);
  }
  return bounds;
}

}  // namespace xls
