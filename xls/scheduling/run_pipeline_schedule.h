// Copyright 2023 The XLS Authors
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

#ifndef XLS_SCHEDULING_RUN_PIPELINE_SCHEDULE_H_
#define XLS_SCHEDULING_RUN_PIPELINE_SCHEDULE_H_

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "absl/types/optional_ref.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/fdo/synthesizer.h"
#include "xls/ir/function_base.h"
#include "xls/ir/package.h"
#include "xls/ir/proc_elaboration.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

namespace internal {

// Returns the minimum clock period in picoseconds for which it is feasible to
// schedule `graph` using `scheduler`. If `target_clock_period_ps` is specified,
// does not search below that bound.
absl::StatusOr<int64_t> FindMinimumClockPeriod(
    const ScheduleGraph& graph, std::optional<int64_t> pipeline_stages,
    std::optional<int64_t> worst_case_throughput,
    const DelayEstimator& delay_estimator, Scheduler& scheduler,
    SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> target_clock_period_ps = std::nullopt);

}  // namespace internal

// Produces a pipeline schedule using the given delay model and scheduling
// options. `elab` must be specified if scheduling a proc with proc-scoped
// channels.
absl::StatusOr<PipelineSchedule> RunPipelineSchedule(
    FunctionBase* f, const DelayEstimator& delay_estimator,
    const SchedulingOptions& options,
    absl::optional_ref<const ProcElaboration> elab = std::nullopt);

// Produce a pipeline schedule using feedback-directed scheduling.
absl::StatusOr<PipelineSchedule> RunPipelineScheduleWithFdo(
    FunctionBase* f, const DelayEstimator& delay_estimator,
    const SchedulingOptions& options, const synthesis::Synthesizer& synthesizer,
    absl::optional_ref<const ProcElaboration> elab = std::nullopt);

// Produces a pipeline schedule for the network of procs defined by `elab`. The
// schedule is for a synchronous proc implementation.
absl::StatusOr<PackageSchedule> RunSynchronousPipelineSchedule(
    Package* package, const DelayEstimator& delay_estimator,
    const SchedulingOptions& options, const ProcElaboration& elab);

}  // namespace xls

#endif  // XLS_SCHEDULING_RUN_PIPELINE_SCHEDULE_H_
