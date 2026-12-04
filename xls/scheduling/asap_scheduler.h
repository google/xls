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

#ifndef XLS_SCHEDULING_ASAP_SCHEDULER_H_
#define XLS_SCHEDULING_ASAP_SCHEDULER_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/scheduling/schedule_bounds.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

class ASAPScheduler : public Scheduler {
 public:
  ASAPScheduler(
      const ScheduleGraph& graph, DelayEstimator& delay_estimator,
      absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
          arc_worst_case_throughput = {},
      std::optional<int64_t> default_arc_worst_case_throughput = std::nullopt)
      : ASAPScheduler("ASAPScheduler", graph, delay_estimator,
                      std::move(arc_worst_case_throughput),
                      default_arc_worst_case_throughput) {}
  ~ASAPScheduler() override = default;

  absl::Status AddConstraints(
      absl::Span<const SchedulingConstraint> constraints) override {
    for (const SchedulingConstraint& constraint : constraints) {
      if (std::holds_alternative<BackedgeConstraint>(constraint)) {
        has_backedge_constraint_ = true;
      }
      constraints_.push_back(constraint);
    }
    cached_base_constraints_.reset();
    return absl::OkStatus();
  }

  absl::StatusOr<ScheduleCycleMap> Schedule(
      std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
      SchedulingFailureBehavior failure_behavior,
      std::optional<int64_t> worst_case_throughput = std::nullopt) override;

  const ScheduleGraph& graph() const { return graph_; }
  DelayEstimator& delay_estimator() const { return delay_estimator_; }
  absl::Span<const SchedulingConstraint> constraints() const {
    return constraints_;
  }

 protected:
  ASAPScheduler(
      std::string name, const ScheduleGraph& graph,
      DelayEstimator& delay_estimator,
      absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
          arc_worst_case_throughput = {},
      std::optional<int64_t> default_arc_worst_case_throughput = std::nullopt)
      : Scheduler(std::move(name)),
        graph_(graph),
        delay_estimator_(delay_estimator),
        arc_worst_case_throughput_(std::move(arc_worst_case_throughput)),
        default_arc_worst_case_throughput_(default_arc_worst_case_throughput) {}

  // If `explain_infeasibility` is false, skips the extra unconstrained
  // `ComputeBounds` pass used to suggest a minimum `--pipeline_stages`.
  absl::Status GenerateHelpfulError(
      absl::Status&& orig_status, std::optional<int64_t> pipeline_stages,
      int64_t clock_period_ps, std::optional<int64_t> worst_case_throughput,
      bool explain_infeasibility);

  // Exposed to allow for Min-cut and random to be built on top of this.
  absl::StatusOr<sched::ScheduleBounds> ComputeBounds(
      std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
      std::optional<int64_t> worst_case_throughput,
      bool explain_infeasibility = true);

  // Helper to tighten bounds using the ASAP/ALAP bounds.
  static absl::Status TightenBounds(sched::ScheduleBounds& bounds,
                                    std::optional<int64_t> schedule_length);
  const ScheduleGraph& graph_;
  DelayEstimator& delay_estimator_;
  std::vector<SchedulingConstraint> constraints_;
  bool has_backedge_constraint_ = false;
  // Clock-period- and `ii`-independent node constraints (converted from
  // `constraints_` excluding `BackedgeConstraint`, plus first/last-stage
  // constraints), cached across probes and invalidated by `AddConstraints`.
  std::optional<std::vector<sched::ScheduleBounds::NodeSchedulingConstraint>>
      cached_base_constraints_;
  absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
      arc_worst_case_throughput_;
  std::optional<int64_t> default_arc_worst_case_throughput_;
};

}  // namespace xls

#endif  // XLS_SCHEDULING_ASAP_SCHEDULER_H_
