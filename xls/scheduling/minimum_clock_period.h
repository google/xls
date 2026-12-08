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

#ifndef XLS_SCHEDULING_MINIMUM_CLOCK_PERIOD_H_
#define XLS_SCHEDULING_MINIMUM_CLOCK_PERIOD_H_

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

// Returns the critical path through `graph` in picoseconds, ignoring untimed
// nodes and nodes that will be dead after synthesis.
absl::StatusOr<int64_t> ComputeCriticalPath(
    const ScheduleGraph& graph, const DelayEstimator& delay_estimator);

// Returns the minimum clock period in picoseconds for which it is feasible to
// schedule `graph` using `scheduler`. If `target_clock_period_ps` is specified,
// does not search below that bound.
absl::StatusOr<int64_t> FindMinimumClockPeriod(
    const ScheduleGraph& graph, std::optional<int64_t> pipeline_stages,
    std::optional<int64_t> worst_case_throughput,
    const DelayEstimator& delay_estimator, Scheduler& scheduler,
    SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> target_clock_period_ps = std::nullopt);

}  // namespace xls

#endif  // XLS_SCHEDULING_MINIMUM_CLOCK_PERIOD_H_
