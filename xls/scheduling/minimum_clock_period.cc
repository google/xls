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

#include "xls/scheduling/minimum_clock_period.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/binary_search.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/node.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

namespace {

struct GraphDelayBounds {
  int64_t critical_path_ps = 0;
  int64_t max_node_delay_ps = 0;
};

// Returns the critical path and maximum single-node delay across live timed
// nodes in `graph` (ordered topologically).
absl::StatusOr<GraphDelayBounds> ComputeGraphDelayBounds(
    const ScheduleGraph& graph, const DelayEstimator& delay_estimator) {
  GraphDelayBounds bounds;
  absl::flat_hash_map<Node*, int64_t> node_cp;
  node_cp.reserve(graph.nodes().size());
  for (const ScheduleNode& sn : graph.nodes()) {
    if (sn.is_dead_after_synthesis || IsUntimed(sn.node)) {
      continue;
    }
    int64_t node_start = 0;
    for (Node* pred : sn.predecessors) {
      if (auto it = node_cp.find(pred); it != node_cp.end()) {
        node_start = std::max(node_start, it->second);
      }
    }
    XLS_ASSIGN_OR_RETURN(int64_t node_delay,
                         delay_estimator.GetOperationDelayInPs(sn.node));
    if (node_delay < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Node %s has a negative delay (%dps)",
                          sn.node->GetName(), node_delay));
    }
    SaturatedResult<int64_t> cp = SaturatingAdd(node_start, node_delay);
    if (cp.did_overflow) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Critical-path delay through node %s overflows int64_t",
          sn.node->GetName()));
    }
    node_cp[sn.node] = cp.result;
    bounds.critical_path_ps = std::max(bounds.critical_path_ps, cp.result);
    bounds.max_node_delay_ps = std::max(bounds.max_node_delay_ps, node_delay);
  }
  return bounds;
}

// Returns the maximum combinational stage delay achieved by `cycle_map` across
// live timed nodes in `graph` (ordered topologically).
absl::StatusOr<int64_t> ComputeMaxStageDelay(
    const ScheduleGraph& graph, const ScheduleCycleMap& cycle_map,
    const DelayEstimator& delay_estimator) {
  struct NodeStageTiming {
    int64_t cycle;
    int64_t delay;
  };
  int64_t max_stage_delay = 0;
  absl::flat_hash_map<Node*, NodeStageTiming> node_timing;
  node_timing.reserve(graph.nodes().size());
  for (const ScheduleNode& sn : graph.nodes()) {
    if (sn.is_dead_after_synthesis || IsUntimed(sn.node)) {
      continue;
    }
    auto cycle_it = cycle_map.find(sn.node);
    XLS_RET_CHECK(cycle_it != cycle_map.end())
        << "Live timed node missing from schedule: " << sn.node->GetName();
    const int64_t node_cycle = cycle_it->second;
    int64_t pred_delay = 0;
    for (Node* pred : sn.predecessors) {
      if (auto it = node_timing.find(pred);
          it != node_timing.end() && it->second.cycle == node_cycle) {
        pred_delay = std::max(pred_delay, it->second.delay);
      }
    }
    XLS_ASSIGN_OR_RETURN(int64_t node_delay,
                         delay_estimator.GetOperationDelayInPs(sn.node));
    if (node_delay < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Node %s has a negative delay (%dps)",
                          sn.node->GetName(), node_delay));
    }
    SaturatedResult<int64_t> delay = SaturatingAdd(pred_delay, node_delay);
    if (delay.did_overflow) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Stage delay through node %s overflows int64_t", sn.node->GetName()));
    }
    node_timing[sn.node] = {.cycle = node_cycle, .delay = delay.result};
    max_stage_delay = std::max(max_stage_delay, delay.result);
  }
  return max_stage_delay;
}

}  // namespace

absl::StatusOr<int64_t> ComputeCriticalPath(
    const ScheduleGraph& graph, const DelayEstimator& delay_estimator) {
  XLS_ASSIGN_OR_RETURN(GraphDelayBounds bounds,
                       ComputeGraphDelayBounds(graph, delay_estimator));
  return bounds.critical_path_ps;
}

absl::StatusOr<FeasibleSchedule> CheckFeasibleOrExplain(
    Scheduler& bounds_scheduler, std::optional<int64_t> pipeline_stages,
    int64_t clock_period_ps, SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> worst_case_throughput,
    std::optional<ExplainSchedulerFactory> explain_scheduler_factory) {
  absl::StatusOr<ScheduleCycleMap> cycle_map =
      bounds_scheduler.Schedule(pipeline_stages, clock_period_ps,
                                failure_behavior, worst_case_throughput);
  if (cycle_map.ok()) {
    return FeasibleSchedule{.scheduler = &bounds_scheduler,
                            .cycle_map = *std::move(cycle_map)};
  }
  if (explain_scheduler_factory.has_value()) {
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<Scheduler> explain_scheduler,
                         (*explain_scheduler_factory)());
    absl::StatusOr<ScheduleCycleMap> explain_cycle_map =
        explain_scheduler->Schedule(pipeline_stages, clock_period_ps,
                                    failure_behavior, worst_case_throughput);
    if (!explain_cycle_map.ok()) {
      return explain_cycle_map.status();
    }
    Scheduler* scheduler_ptr = explain_scheduler.get();
    return FeasibleSchedule{.owned_scheduler = std::move(explain_scheduler),
                            .scheduler = scheduler_ptr,
                            .cycle_map = *std::move(explain_cycle_map)};
  }
  return cycle_map.status();
}

absl::StatusOr<int64_t> FindMinimumClockPeriod(
    const ScheduleGraph& graph, std::optional<int64_t> pipeline_stages,
    std::optional<int64_t> worst_case_throughput,
    const DelayEstimator& delay_estimator, Scheduler& scheduler,
    SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> target_clock_period_ps,
    std::optional<ExplainSchedulerFactory> explain_scheduler_factory) {
  VLOG(4) << "FindMinimumClockPeriod()";
  VLOG(4) << "  graph = " << graph.name();
  VLOG(4) << "  scheduler = " << scheduler.name();
  VLOG(4) << "  pipeline stages = "
          << (pipeline_stages.has_value() ? absl::StrCat(*pipeline_stages)
                                          : "(unspecified)");
  VLOG(4) << "  worst case throughput = "
          << (worst_case_throughput.has_value()
                  ? absl::StrCat(*worst_case_throughput)
                  : "(unspecified)");
  VLOG(4) << "  target clock period = "
          << (target_clock_period_ps.has_value()
                  ? absl::StrCat(*target_clock_period_ps)
                  : "(unspecified)");
  XLS_ASSIGN_OR_RETURN(GraphDelayBounds delay_bounds,
                       ComputeGraphDelayBounds(graph, delay_estimator));

  // The upper bound of the search is the critical path of the entire graph.
  // The lower bound is at least the maximum single-node delay (since no
  // combinational operation can be split across stages) and, if
  // `pipeline_stages` is specified, the critical path evenly distributed
  // across stages (rounded up).
  int64_t pessimistic_clk_period_ps =
      std::max(int64_t{1}, delay_bounds.critical_path_ps);
  int64_t optimistic_clk_period_ps =
      std::max(int64_t{1}, delay_bounds.max_node_delay_ps);
  if (pipeline_stages.has_value()) {
    XLS_RET_CHECK_GT(*pipeline_stages, 0);
    optimistic_clk_period_ps =
        std::max(optimistic_clk_period_ps,
                 CeilOfRatio(delay_bounds.critical_path_ps, *pipeline_stages));
  }
  if (target_clock_period_ps.has_value()) {
    // Don't check any clock period less than the specified target.
    optimistic_clk_period_ps =
        std::max(optimistic_clk_period_ps, *target_clock_period_ps);
    pessimistic_clk_period_ps =
        std::max(pessimistic_clk_period_ps, *target_clock_period_ps);
  }
  VLOG(4) << absl::StreamFormat("Initial clock period search interval [%d, %d]",
                                optimistic_clk_period_ps,
                                pessimistic_clk_period_ps);

  // Check that it is in fact possible to schedule this graph at all; if not,
  // return a useful error.
  XLS_ASSIGN_OR_RETURN(
      FeasibleSchedule feasible,
      CheckFeasibleOrExplain(scheduler, pipeline_stages,
                             pessimistic_clk_period_ps, failure_behavior,
                             worst_case_throughput, explain_scheduler_factory),
      _.SetPrepend() << absl::StrFormat(
          "Impossible to schedule %s %s as specified with clock period %d",
          (graph.IsSingleProc() ? "proc" : "function"), graph.name(),
          pessimistic_clk_period_ps));
  XLS_ASSIGN_OR_RETURN(
      int64_t achieved_pessimistic_clk_period_ps,
      ComputeMaxStageDelay(graph, feasible.cycle_map, delay_estimator));
  XLS_RET_CHECK_LE(achieved_pessimistic_clk_period_ps,
                   pessimistic_clk_period_ps);
  pessimistic_clk_period_ps =
      std::max(optimistic_clk_period_ps, achieved_pessimistic_clk_period_ps);
  VLOG(4) << absl::StreamFormat("Binary searching over interval [%d, %d]",
                                optimistic_clk_period_ps,
                                pessimistic_clk_period_ps);

  // Don't waste time explaining infeasibility for the failing points in the
  // search.
  failure_behavior.explain_infeasibility = false;
  XLS_ASSIGN_OR_RETURN(
      int64_t min_clk_period_ps,
      BinarySearchMinTrueWithStatus(
          optimistic_clk_period_ps, pessimistic_clk_period_ps,
          [&](int64_t clk_period_ps) -> absl::StatusOr<std::optional<int64_t>> {
            absl::StatusOr<ScheduleCycleMap> sched =
                feasible.scheduler->Schedule(pipeline_stages, clk_period_ps,
                                             failure_behavior,
                                             worst_case_throughput);
            VLOG(4) << "FindMinClockPeriod(" << graph.name()
                    << ", pipeline_stages=" << pipeline_stages.value_or(-1)
                    << ", worst_case_throughput="
                    << worst_case_throughput.value_or(-1)
                    << ", clk_period_ps=" << clk_period_ps
                    << "): " << sched.status();
            if (!sched.ok()) {
              return std::nullopt;
            }
            return ComputeMaxStageDelay(graph, *sched, delay_estimator);
          },
          BinarySearchAssumptions::kEndKnownTrue));
  VLOG(4) << "minimum clock period = " << min_clk_period_ps;

  return min_clk_period_ps;
}

}  // namespace xls
