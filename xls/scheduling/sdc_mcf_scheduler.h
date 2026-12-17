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

#ifndef XLS_SCHEDULING_SDC_MCF_SCHEDULER_H_
#define XLS_SCHEDULING_SDC_MCF_SCHEDULER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/common/strong_int.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/node.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/sdc_util.h"

namespace xls {

// A fast SDC scheduler that avoids general-purpose LP solver overhead by
// solving the problem's exact Dual Minimum-Cost Flow (Dual MCF) directly.
//
// The primal SDC scheduling problem minimizes a linear objective over cycle,
// lifetime, and optional inverse-throughput variables subject to pure
// difference constraints `x[v] - x[u] >= w` (anchored at `x[0] = 0`). Its LP
// dual is an uncapacitated minimum-cost network flow problem solved directly
// with OR-Tools' `SimpleMinCostFlow`. As an added benefit, recovering cycle
// assignments from the residual shortest-path tree produces exact integer
// solutions without floating-point LP tolerances.
class SdcMcfScheduler final : public Scheduler {
 public:
  // Dense index of a vertex in the difference-constraint graph.
  XLS_DEFINE_STRONG_INT_TYPE(VertexId, int32_t);

  static absl::StatusOr<std::unique_ptr<SdcMcfScheduler>> Create(
      const ScheduleGraph& graph, const DelayEstimator& delay_estimator,
      const SchedulingOptions& options);

  absl::Status AddConstraints(
      absl::Span<const SchedulingConstraint> constraints) override;

  // Solves the SDC scheduling problem for the given parameters. Unlike
  // `SDCScheduler`, this method does not mutate the base constraint model on
  // failure, so the same scheduler instance remains reusable across calls.
  // When `failure_behavior.explain_infeasibility` is true, infeasible schedules
  // are explained via a read-only pure-graph/MCF relaxation solver.
  absl::StatusOr<ScheduleCycleMap> Schedule(
      std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
      SchedulingFailureBehavior failure_behavior,
      std::optional<int64_t> worst_case_throughput = std::nullopt) override;

  void SetDynamicThroughputObjectiveWeight(std::optional<double> weight) {
    dynamic_throughput_objective_weight_ = weight;
  }
  std::optional<double> dynamic_throughput_objective_weight() const {
    return dynamic_throughput_objective_weight_;
  }

  // If set to true, ignores the objective and returns an earliest-feasible
  // schedule found directly via shortest-path feasibility checking.
  void SetCheckFeasibility(bool check_feasibility) {
    check_feasibility_ = check_feasibility;
  }
  bool check_feasibility() const { return check_feasibility_; }

 private:
  // Directed difference constraint `x[v] - x[u] >= weight`.
  struct DiffEdge {
    VertexId u;
    VertexId v;
    int64_t weight;
  };

  struct BaseVertex {
    // Null for synthetic vertices (anchor, last-stage, and optional sink).
    Node* node = nullptr;
    bool is_live_out = false;
    std::vector<VertexId> live_successors;
  };

  struct CachedTimingEdges {
    int64_t clock_period_ps;
    std::vector<DiffEdge> edges;
  };

  struct StoredIOConstraint {
    IOConstraint constraint;
    std::vector<std::pair<VertexId, VertexId>> pairs;
  };

  static constexpr VertexId kAnchorVertex = VertexId(0);
  static constexpr VertexId kLastStageVertex = VertexId(1);
  static constexpr VertexId kFirstNodeVertex = VertexId(2);

  SdcMcfScheduler(
      const ScheduleGraph& graph, absl::flat_hash_map<Node*, int64_t> delay_map,
      absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
          arc_worst_case_throughput,
      std::optional<int64_t> default_arc_worst_case_throughput);

  int32_t num_base_vertices() const {
    return static_cast<int32_t>(base_vertices_.size());
  }
  // One-past-the-end index of active IR-node vertices (excluding the optional
  // trailing `sink_vertex_`).
  VertexId node_vertex_end() const {
    return sink_vertex_.value_or(VertexId(num_base_vertices()));
  }

  // Sorts `edges` by `(u, v)` and retains only the tightest (maximum-weight)
  // edge for each parallel pair. Removes `u == v` edges when `drop_self_loops`
  // is true.
  static void DeduplicateDiffEdges(std::vector<DiffEdge>& edges,
                                   bool drop_self_loops);

  absl::Status InitializeBaseGraph();
  absl::Status AddSchedulingConstraint(const SchedulingConstraint& constraint);
  bool IsDeadAfterSynthesis(Node* node) const;
  absl::StatusOr<VertexId> GetActiveVertex(Node* node) const;
  int64_t ComputeThroughputScale() const;

  const std::vector<DiffEdge>& GetTimingEdges(int64_t clock_period_ps);

  absl::StatusOr<ScheduleCycleMap> BuildCycleMap(
      absl::Span<const int64_t> dist,
      std::optional<int64_t> worst_case_throughput) const;

  enum class EpigraphKind {
    // Auxiliary vertex `aux` satisfies `x[aux] >= x[v]` for every target `v`.
    kMax,
    // Auxiliary vertex `aux` satisfies `0 <= x[aux] <= x[v]` for every `v`.
    kMinNonNegative,
  };

  // Returns the sole vertex among `vertices` and optional `extra_vertex`, or
  // allocates a fresh auxiliary vertex constrained per `kind` with zero-weight
  // edges.
  static VertexId ResolveEpigraphVertex(EpigraphKind kind,
                                        absl::Span<const VertexId> vertices,
                                        std::optional<VertexId> extra_vertex,
                                        int32_t& num_mcf_nodes,
                                        std::vector<absl::int128>& primal_coeff,
                                        std::vector<DiffEdge>& mcf_edges);

  absl::StatusOr<std::vector<DiffEdge>> BuildHardEdges(
      absl::Span<const DiffEdge> timing_edges,
      absl::Span<const ResolvedBackedge> backedges,
      std::optional<int64_t> pipeline_stages) const;

  // Appends node lifetime objective terms. Objective coefficients are
  // accumulated in `absl::int128` because mixed-sign lifetime and throughput
  // terms can cancel at individual vertices and in the anchor balance sum even
  // when final net supplies fit in `int64_t`.
  void AddLifetimeObjective(int64_t obj_scale, int32_t& num_mcf_nodes,
                            std::vector<absl::int128>& primal_coeff,
                            std::vector<DiffEdge>& mcf_edges) const;

  // Appends dynamic throughput objective terms
  // (`--dynamic_throughput_objective_weight`). Returns `ResourceExhaustedError`
  // if weight scaling overflows `int64_t`.
  absl::Status AddDynamicThroughputObjective(
      int64_t obj_scale, int32_t& num_mcf_nodes,
      std::vector<absl::int128>& primal_coeff,
      std::vector<DiffEdge>& mcf_edges) const;

  // Validates OR-Tools `int64_t` capacity and cost bounds, solves the
  // uncapacitated Dual MCF, and recovers exact integer primal potentials via
  // residual SPFA. Returns `ResourceExhaustedError` if `int64_t` range checks
  // overflow.
  static absl::StatusOr<std::vector<int64_t>> SolveUncapacitatedDualMcf(
      int32_t num_mcf_nodes, absl::Span<const int64_t> supply,
      int64_t total_pos_supply, std::vector<DiffEdge> mcf_edges);

  // Builds and solves the compact Dual MCF problem with objective scale
  // `obj_scale`. Returns `ResourceExhaustedError` if `int64_t` range checks
  // overflow (the caller retries with `obj_scale = 1` when `obj_scale > 1`).
  absl::StatusOr<ScheduleCycleMap> SolveDualMcfWithScale(
      absl::Span<const DiffEdge> hard_edges,
      absl::Span<const int64_t> feasibility_dist,
      std::optional<int64_t> worst_case_throughput, int64_t obj_scale) const;

  absl::Status BuildInfeasibleError(
      std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
      SchedulingFailureBehavior failure_behavior,
      std::optional<int64_t> worst_case_throughput,
      absl::Span<const DiffEdge> timing_edges,
      absl::Span<const ResolvedBackedge> backedges) const;

  std::string VertexName(VertexId vertex) const;

  const ScheduleGraph& graph_;
  absl::flat_hash_map<Node*, int64_t> delay_map_;
  absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
      arc_worst_case_throughput_;
  std::optional<int64_t> default_arc_worst_case_throughput_;

  std::optional<VertexId> sink_vertex_;
  absl::flat_hash_map<Node*, VertexId> node_to_vertex_;
  absl::flat_hash_map<Node*, int64_t> dead_node_cycle_constraints_;
  // Indexed by vertex ID: `[kAnchorVertex, kLastStageVertex, active IR
  // nodes..., optional sink_vertex_]`.
  std::vector<BaseVertex> base_vertices_;
  // Ordered map ensures deterministic auxiliary vertex IDs and MCF arc order.
  absl::btree_map<VertexId, std::vector<VertexId>> state_reads_for_next_;

  std::vector<DiffEdge> base_edges_;
  std::vector<DiffEdge> static_constraint_edges_;
  std::vector<StoredIOConstraint> io_constraints_;

  std::optional<CachedTimingEdges> cached_timing_edges_;

  std::optional<double> dynamic_throughput_objective_weight_;
  bool check_feasibility_ = false;
};

}  // namespace xls

#endif  // XLS_SCHEDULING_SDC_MCF_SCHEDULER_H_
