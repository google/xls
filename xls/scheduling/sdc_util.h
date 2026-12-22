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

#ifndef XLS_SCHEDULING_SDC_UTIL_H_
#define XLS_SCHEDULING_SDC_UTIL_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

// Power-of-two objective scaling factor separating lifetime / throughput terms
// from the unit ASAP tie-breaker term in SDC scheduling formulations.
inline constexpr int64_t kSdcObjectiveScaling = 1024;

// Upper bound on pipeline stage indices in SDC scheduling models.
inline constexpr int64_t kSdcMaxStages = int64_t{1} << 20;

// Computes each node's combinational delay in picoseconds using
// `delay_estimator`, assigning delay 0 to untimed and dead-after-synthesis
// nodes.
absl::StatusOr<absl::flat_hash_map<Node*, int64_t>> ComputeNodeDelays(
    const ScheduleGraph& graph, const DelayEstimator& delay_estimator);

// Returns the both-sides-minimal set of combinational delay constraints
// ensuring no path within a single stage exceeds `clock_period_ps` (both
// `clock_period_ps` and all delays in `delay_map` must be non-negative). Each
// key `a` maps to the list of nodes `b` that must satisfy
// `cycle(b) >= cycle(a) + 1`, where `(a, b)` is emitted iff critical-path delay
// `L(a, b) > clock_period_ps`, no strict predecessor `p` of `b` reachable from
// `a` has `L(a, p) > clock_period_ps`, and either `a == b` or
// `L(a, b) - delay(a) <= clock_period_ps`.
absl::flat_hash_map<Node*, std::vector<Node*>>
ComputeMinimalCombinationalDelayConstraints(
    const ScheduleGraph& graph, int64_t clock_period_ps,
    const absl::flat_hash_map<Node*, int64_t>& delay_map);

// Collects all live `(StateRead, Next)` pairs accessing the same state element
// whose predicates are not syntactically negated, in deterministic graph order.
std::vector<std::pair<StateRead*, Next*>> CollectStateReadBeforeWritePairs(
    const ScheduleGraph& graph);

// Collects all distinct `(source, target)` channel-operation pairs in `graph`
// matching `constraint`'s source and target channels and directions.
std::vector<std::pair<Node*, Node*>> CollectIOConstraintPairs(
    const ScheduleGraph& graph, const IOConstraint& constraint);

// Assigns cycles to all timed dead-after-synthesis nodes in `graph`, updating
// `cycle_map` in place. Uses ASAP scheduling via `ScheduleBounds` when
// `initiation_interval` is positive and dead-after-synthesis `Next` nodes exist
// so
// simulated non-synthesizable state elements respect the initiation interval.
absl::Status ScheduleDeadAfterSynthesisNodes(
    const ScheduleGraph& graph, std::optional<int64_t> initiation_interval,
    ScheduleCycleMap& cycle_map);

// Formats a single relaxed I/O constraint suggestion entry (e.g.,
// `"in→out with minimum latency ≤ 1, maximum latency ≥ 3"`), or `std::nullopt`
// if neither bound was relaxed.
std::optional<std::string> FormatInfeasibleIOEntry(
    const IOConstraint& constraint, std::optional<int64_t> relaxed_min_latency,
    std::optional<int64_t> relaxed_max_latency);

// Formats an infeasible schedule explanation combining stage/throughput
// problems and suggestions with relaxed I/O constraint entries.
absl::Status FormatInfeasibleScheduleError(
    std::string_view graph_name, absl::Span<const std::string> problems,
    absl::Span<const std::string> suggestions,
    absl::Span<const std::string> io_problems);

}  // namespace xls

#endif  // XLS_SCHEDULING_SDC_UTIL_H_
