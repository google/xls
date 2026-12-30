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

#include "xls/scheduling/sdc_mcf_scheduler.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "ortools/graph/min_cost_flow.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/strong_int.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/type.h"
#include "xls/scheduling/io_constraint.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/sdc_util.h"

namespace xls {

namespace {

using VertexId = SdcMcfScheduler::VertexId;

// Sentinel parent for shortest-path tree roots and unreached vertices.
constexpr VertexId kNoParent = VertexId(-1);

// Upper bound on the throughput objective scale (see `ComputeThroughputScale`).
// In the dual MCF, the scale multiplies primal objective weights—so it scales
// node supplies and `inf_cap` (not arc unit costs `-e.weight`). Cap the extra
// headroom at 10 bits here; `SolveDualMcfWithScale` still retries unscaled if
// `int64_t` supply/capacity bounds overflow.
//
// Must remain `<= INT32_MAX` so `std::lcm` over two values `<= kMaxLcmScale`
// cannot overflow `int64_t`.
constexpr int64_t kMaxLcmScale = 1024;
static_assert(kMaxLcmScale > 0 &&
              kMaxLcmScale <= std::numeric_limits<int32_t>::max());

// Directed shortest-path edge `u -> v` of length `len`.
struct ShortestPathEdge {
  VertexId u;
  VertexId v;
  int64_t len;
};

// Safely negates `value`, returning `InvalidArgumentError` if `value` is
// `INT64_MIN`.
absl::StatusOr<int64_t> CheckedNegate(int64_t value) {
  if (value == std::numeric_limits<int64_t>::min()) {
    return absl::InvalidArgumentError(
        "Constraint weight INT64_MIN cannot be negated without overflow.");
  }
  return -value;
}

// Returns the name of a `SimpleMinCostFlow` status. Not all OR-Tools releases
// provide `operations_research::StatusName` (e.g. 9.15 does not).
std::string_view MinCostFlowStatusName(
    operations_research::SimpleMinCostFlow::Status status) {
  switch (status) {
    case operations_research::SimpleMinCostFlow::NOT_SOLVED:
      return "NOT_SOLVED";
    case operations_research::SimpleMinCostFlow::OPTIMAL:
      return "OPTIMAL";
    case operations_research::SimpleMinCostFlow::FEASIBLE:
      return "FEASIBLE";
    case operations_research::SimpleMinCostFlow::INFEASIBLE:
      return "INFEASIBLE";
    case operations_research::SimpleMinCostFlow::UNBALANCED:
      return "UNBALANCED";
    case operations_research::SimpleMinCostFlow::BAD_RESULT:
      return "BAD_RESULT";
    case operations_research::SimpleMinCostFlow::BAD_COST_RANGE:
      return "BAD_COST_RANGE";
    case operations_research::SimpleMinCostFlow::BAD_CAPACITY_RANGE:
      return "BAD_CAPACITY_RANGE";
    default:
      return "UNKNOWN";
  }
}

// Compressed sparse row (CSR) adjacency list for cache-friendly SPFA traversal.
struct CsrGraph {
  struct AdjEntry {
    VertexId to;
    int64_t len;
  };

  // Builds a CSR graph for `[0, num_vertices)`. Returns `std::nullopt` early if
  // `edges` contains a negative-length self-loop.
  static std::optional<CsrGraph> Build(
      int32_t num_vertices, absl::Span<const ShortestPathEdge> edges) {
    CsrGraph graph;
    graph.offsets.assign(num_vertices + 1, 0);
    // Count outgoing edges per vertex into `offsets[u + 1]`.
    for (const ShortestPathEdge& e : edges) {
      if (e.u == e.v && e.len < 0) {
        return std::nullopt;
      }
      ++graph.offsets[e.u.value() + 1];
    }
    // Convert counts into exclusive prefix sums so `[offsets[u], offsets[u+1])`
    // is the slice of outgoing edges for `u`.
    absl::c_partial_sum(graph.offsets, graph.offsets.begin());
    graph.adj.resize(edges.size());
    std::vector<int32_t> write_cursor = graph.offsets;
    for (const ShortestPathEdge& e : edges) {
      graph.adj[write_cursor[e.u.value()]++] =
          AdjEntry{.to = e.v, .len = e.len};
    }
    return graph;
  }

  absl::Span<const AdjEntry> Outgoing(VertexId u) const {
    const int32_t i = u.value();
    return absl::MakeConstSpan(adj).subspan(offsets[i],
                                            offsets[i + 1] - offsets[i]);
  }

  std::vector<int32_t> offsets;
  std::vector<AdjEntry> adj;
};

// Detects cycles in a shortest-path parent-pointer tree using monotonically
// increasing visit stamps (avoiding clearing the stamp array on every check).
class ParentCycleDetector {
 public:
  explicit ParentCycleDetector(int32_t num_vertices)
      : visit_stamp_(num_vertices, 0) {}

  // Returns true if walking parent pointers from `start` reaches a cycle.
  bool HasCycle(VertexId start, absl::Span<const VertexId> parent) {
    const int64_t stamp = ++current_stamp_;
    VertexId cur = start;
    const int32_t limit = static_cast<int32_t>(parent.size());
    for (int32_t steps = 0; cur != kNoParent && steps <= limit; ++steps) {
      if (visit_stamp_[cur.value()] == stamp) {
        return true;
      }
      visit_stamp_[cur.value()] = stamp;
      cur = parent[cur.value()];
    }
    return false;
  }

 private:
  std::vector<int64_t> visit_stamp_;
  int64_t current_stamp_ = 0;
};

// Runs SPFA (Shortest Path Faster Algorithm) with Small-Label-First ordering
// (falling back to strict FIFO after a linear pop threshold to preserve
// `O(V * E)` worst-case runtime) and periodic parent-pointer cycle checks from
// `source`.
//
// Returns shortest-path distances from `source`, or `std::nullopt` if a
// negative cycle is reachable (infeasible). For difference constraints
// `x[v] - x[u] >= w` (encoded with `len = -w`), `x[i] = -dist[i]` is the
// pointwise minimum feasible solution with `x[source] = 0`.
// Returns `ResourceExhaustedError` if path distances overflow `int64_t`.
absl::StatusOr<std::optional<std::vector<int64_t>>> RunShortestPaths(
    int32_t num_vertices, VertexId source,
    absl::Span<const ShortestPathEdge> edges) {
  if (num_vertices == 0) {
    return std::vector<int64_t>{};
  }
  XLS_RET_CHECK_GE(source.value(), 0);
  XLS_RET_CHECK_LT(source.value(), num_vertices);

  std::optional<CsrGraph> graph = CsrGraph::Build(num_vertices, edges);
  if (!graph.has_value()) {
    return std::nullopt;
  }

  constexpr int64_t kUnreachable = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> dist(num_vertices, kUnreachable);
  std::vector<VertexId> parent(num_vertices, kNoParent);
  std::vector<int32_t> path_edges(num_vertices, 0);
  std::vector<uint64_t> relax_count(num_vertices, 0);
  std::vector<bool> in_queue(num_vertices, false);
  ParentCycleDetector cycle_detector(num_vertices);

  // Fall back from Small-Label-First (`push_front`) to strict FIFO
  // (`push_back`) after a linear number of pops to preserve `O(V * E)`
  // worst-case runtime on adversarial DAGs.
  const int64_t slf_pop_limit = 4 * static_cast<int64_t>(num_vertices);
  int64_t total_pops = 0;

  std::deque<VertexId> queue;
  dist[source.value()] = 0;
  in_queue[source.value()] = true;
  queue.push_back(source);

  while (!queue.empty()) {
    const VertexId u = queue.front();
    queue.pop_front();
    in_queue[u.value()] = false;
    ++total_pops;

    const int64_t d_u = dist[u.value()];
    const int32_t pe_u = path_edges[u.value()];
    for (const CsrGraph::AdjEntry& edge : graph->Outgoing(u)) {
      const SaturatedResult<int64_t> cand_sum = SaturatingAdd(d_u, edge.len);
      // Also reject INT64_MIN so every returned distance can be negated.
      if (cand_sum.did_overflow || cand_sum.result == kUnreachable ||
          cand_sum.result == std::numeric_limits<int64_t>::min()) {
        return absl::ResourceExhaustedError(
            "Difference-constraint shortest path overflowed int64_t.");
      }
      const int64_t cand = cand_sum.result;
      const int32_t to = edge.to.value();
      if (cand < dist[to]) {
        dist[to] = cand;
        parent[to] = u;
        path_edges[to] = pe_u + 1;
        const uint64_t rc = ++relax_count[to];
        // Walk parent pointers on power-of-two relaxations starting at 4 for
        // amortized early negative-cycle detection.
        if (path_edges[to] >= num_vertices ||
            (rc >= 4 && std::has_single_bit(rc) &&
             cycle_detector.HasCycle(edge.to, parent))) {
          return std::nullopt;
        }
        if (!in_queue[to]) {
          in_queue[to] = true;
          if (total_pops <= slf_pop_limit && !queue.empty() &&
              cand < dist[queue.front().value()]) {
            queue.push_front(edge.to);
          } else {
            queue.push_back(edge.to);
          }
        }
      }
    }
  }

  return dist;
}

}  // namespace

/* static */
absl::StatusOr<std::unique_ptr<SdcMcfScheduler>> SdcMcfScheduler::Create(
    const ScheduleGraph& graph, const DelayEstimator& delay_estimator,
    const SchedulingOptions& options) {
  XLS_ASSIGN_OR_RETURN(auto delay_map,
                       ComputeNodeDelays(graph, delay_estimator));
  for (const ScheduleNode& sn : graph.nodes()) {
    const int64_t delay = delay_map.at(sn.node);
    if (delay < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Node %s has negative delay %dps", sn.node->GetName(), delay));
    }
  }
  // The constructor is private, so `std::make_unique` cannot call it.
  auto scheduler = absl::WrapUnique(new SdcMcfScheduler(
      graph, std::move(delay_map), options.arc_worst_case_throughput(),
      options.default_arc_worst_case_throughput()));
  XLS_RETURN_IF_ERROR(scheduler->InitializeBaseGraph());
  return scheduler;
}

SdcMcfScheduler::SdcMcfScheduler(
    const ScheduleGraph& graph, absl::flat_hash_map<Node*, int64_t> delay_map,
    absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
        arc_worst_case_throughput,
    std::optional<int64_t> default_arc_worst_case_throughput)
    : Scheduler("SdcMcfScheduler"),
      graph_(graph),
      delay_map_(std::move(delay_map)),
      arc_worst_case_throughput_(std::move(arc_worst_case_throughput)),
      default_arc_worst_case_throughput_(default_arc_worst_case_throughput) {}

/* static */
void SdcMcfScheduler::DeduplicateDiffEdges(std::vector<DiffEdge>& edges,
                                           bool drop_self_loops) {
  absl::c_sort(edges, [](const DiffEdge& a, const DiffEdge& b) {
    return std::tie(a.u, a.v, b.weight) < std::tie(b.u, b.v, a.weight);
  });
  size_t write_idx = 0;
  for (const DiffEdge& e : edges) {
    if (drop_self_loops && e.u == e.v) {
      continue;
    }
    if (write_idx > 0 && edges[write_idx - 1].u == e.u &&
        edges[write_idx - 1].v == e.v) {
      continue;
    }
    edges[write_idx++] = e;
  }
  edges.resize(write_idx);
}

absl::Status SdcMcfScheduler::InitializeBaseGraph() {
  base_vertices_.assign(kFirstNodeVertex.value(), {});

  node_to_vertex_.reserve(graph_.nodes().size());
  bool has_live_out = false;
  for (const ScheduleNode& sn : graph_.nodes()) {
    if (IsUntimed(sn.node) || sn.is_dead_after_synthesis) {
      continue;
    }
    node_to_vertex_.emplace(sn.node, VertexId(num_base_vertices()));
    base_vertices_.push_back(
        BaseVertex{.node = sn.node, .is_live_out = sn.is_live_out});
    has_live_out |= sn.is_live_out;
  }
  if (has_live_out) {
    sink_vertex_ = VertexId(num_base_vertices());
    base_vertices_.push_back({});
  }

  std::vector<bool> has_nonneg_pred(num_base_vertices(), false);
  std::vector<bool> has_nonneg_succ(num_base_vertices(), false);

  // `last_stage >= 0`.
  base_edges_.push_back({kAnchorVertex, kLastStageVertex, 0});
  if (sink_vertex_.has_value()) {
    // `sink <= last_stage` (every live-out node is `<= last_stage`).
    base_edges_.push_back({*sink_vertex_, kLastStageVertex, 0});
  }

  for (const ScheduleNode& sn : graph_.nodes()) {
    auto it = node_to_vertex_.find(sn.node);
    if (it == node_to_vertex_.end()) {
      continue;
    }
    const VertexId u = it->second;

    if (sn.schedule_in_first_stage) {
      // `x[u] <= 0`.
      base_edges_.push_back({u, kAnchorVertex, 0});
    }
    if (sn.schedule_in_last_stage) {
      // If both first- and last-stage flags are set, emitting both edges still
      // allows a 1-stage schedule and reports infeasibility for `>= 2` stages
      // at `Schedule()` time (matching `ASAPScheduler`).
      // `x[u] >= last_stage`.
      base_edges_.push_back({kLastStageVertex, u, 0});
    }
    if (sn.is_live_out) {
      // `x[sink] >= x[u]`.
      base_edges_.push_back({u, *sink_vertex_, 0});
    }

    std::vector<VertexId>& succs = base_vertices_[u.value()].live_successors;
    succs.reserve(sn.successors.size());
    for (Node* succ : sn.successors) {
      auto succ_it = node_to_vertex_.find(succ);
      if (succ_it == node_to_vertex_.end()) {
        // Untimed and dead-after-synthesis users (e.g. asserts/traces) are not
        // active vertices.
        continue;
      }
      XLS_RET_CHECK_NE(succ_it->second, u)
          << "Self-loop successor on node " << sn.node->GetName();
      succs.push_back(succ_it->second);
    }
    absl::c_sort(succs);
    succs.erase(std::unique(succs.begin(), succs.end()), succs.end());

    for (VertexId v : succs) {
      Node* succ = base_vertices_[v.value()].node;
      int64_t min_delay = 0;
      if (succ->Is<MinDelay>()) {
        min_delay = succ->As<MinDelay>()->delay();
      }
      base_edges_.push_back({u, v, min_delay});
      if (min_delay >= 0) {
        has_nonneg_succ[u.value()] = true;
        has_nonneg_pred[v.value()] = true;
      }
    }
  }

  // Only connect anchor -> u when u has no non-negative causal predecessor,
  // and u -> last_stage when u has no non-negative causal successor. Because
  // active causal edges form a DAG, all other active nodes inherit
  // `0 <= x[u] <= last_stage` transitively while keeping anchor/last-stage
  // vertex degrees small for OR-Tools capacity-range headroom.
  for (VertexId v = kFirstNodeVertex; v < node_vertex_end(); ++v) {
    if (!has_nonneg_pred[v.value()]) {
      base_edges_.push_back({kAnchorVertex, v, 0});
    }
    if (!has_nonneg_succ[v.value()]) {
      base_edges_.push_back({v, kLastStageVertex, 0});
    }
  }

  // Enforce sequential state read-before-write (`x[next] >= x[read]`) and
  // record read sets per `Next` for optional dynamic throughput optimization.
  for (const auto& [read, next] : CollectStateReadBeforeWritePairs(graph_)) {
    XLS_ASSIGN_OR_RETURN(VertexId read_v, GetActiveVertex(read));
    XLS_ASSIGN_OR_RETURN(VertexId next_v, GetActiveVertex(next));
    base_edges_.push_back({read_v, next_v, 0});
    state_reads_for_next_[next_v].push_back(read_v);
  }
  for (auto& [next_v, reads] : state_reads_for_next_) {
    absl::c_sort(reads);
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
  }

  // Deduplicate once here (e.g. when a `Next` also uses its `StateRead` as a
  // direct operand) so repeated `Schedule()` calls do not carry parallel edges.
  DeduplicateDiffEdges(base_edges_, /*drop_self_loops=*/false);

  return absl::OkStatus();
}

bool SdcMcfScheduler::IsDeadAfterSynthesis(Node* node) const {
  return !IsUntimed(node) && graph_.contains(node) &&
         graph_.GetScheduleNode(node).is_dead_after_synthesis;
}

// Computes the integer objective scale used when dynamic throughput
// optimization is enabled: the LCM of `num_paths` across active `Next` nodes,
// which makes every `1 / num_paths` weight exact, or `kMaxLcmScale` when that
// LCM is larger, which still shrinks the rounding error by `kMaxLcmScale`x
// relative to the unscaled objective.
int64_t SdcMcfScheduler::ComputeThroughputScale() const {
  if (dynamic_throughput_objective_weight_.value_or(0.0) == 0.0) {
    return 1;
  }
  int64_t scale = 1;
  for (const auto& [next_v, reads] : state_reads_for_next_) {
    if (reads.empty()) {
      continue;
    }
    Next* next = base_vertices_[next_v.value()].node->As<Next>();
    int64_t num_paths =
        next->function_base()->next_values(next->state_element()).size();
    if (num_paths <= 1) {
      continue;
    }
    if (num_paths > kMaxLcmScale) {
      return kMaxLcmScale;
    }
    // Both `scale` and `num_paths` are in `[1, kMaxLcmScale]`, and
    // `kMaxLcmScale <= INT32_MAX`, so `std::lcm` cannot overflow `int64_t`.
    int64_t next_scale = std::lcm(scale, num_paths);
    if (next_scale > kMaxLcmScale) {
      return kMaxLcmScale;
    }
    scale = next_scale;
  }
  return scale;
}

absl::StatusOr<VertexId> SdcMcfScheduler::GetActiveVertex(Node* node) const {
  auto it = node_to_vertex_.find(node);
  if (it == node_to_vertex_.end()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Node %s is untimed, dead after synthesis, or not in schedule graph.",
        node->GetName()));
  }
  return it->second;
}

absl::Status SdcMcfScheduler::AddConstraints(
    absl::Span<const SchedulingConstraint> constraints) {
  for (const SchedulingConstraint& constraint : constraints) {
    XLS_RETURN_IF_ERROR(AddSchedulingConstraint(constraint));
  }
  return absl::OkStatus();
}

absl::Status SdcMcfScheduler::AddSchedulingConstraint(
    const SchedulingConstraint& constraint) {
  if (std::holds_alternative<IOConstraint>(constraint)) {
    const IOConstraint& io = std::get<IOConstraint>(constraint);
    StoredIOConstraint stored{.constraint = io};
    for (const auto& [source, target] : CollectIOConstraintPairs(graph_, io)) {
      XLS_ASSIGN_OR_RETURN(VertexId src_v, GetActiveVertex(source));
      XLS_ASSIGN_OR_RETURN(VertexId tgt_v, GetActiveVertex(target));
      stored.pairs.emplace_back(src_v, tgt_v);
    }
    io_constraints_.push_back(std::move(stored));
    return absl::OkStatus();
  }
  if (std::holds_alternative<NodeInCycleConstraint>(constraint)) {
    const auto& nic = std::get<NodeInCycleConstraint>(constraint);
    int64_t cycle = nic.GetCycle();
    if (IsDeadAfterSynthesis(nic.GetNode())) {
      // Incremental scheduling passes (e.g. `PipelineSchedulingPass`) emit
      // `NodeInCycleConstraint` for every timed node including
      // dead-after-synthesis nodes. Enforce consistency and `0 <= cycle <=
      // last_stage`; dead nodes are placed by
      // `ScheduleDeadAfterSynthesisNodes`.
      auto [it, inserted] =
          dead_node_cycle_constraints_.try_emplace(nic.GetNode(), cycle);
      if (cycle < 0 || (!inserted && it->second != cycle)) {
        static_constraint_edges_.push_back({kAnchorVertex, kAnchorVertex, 1});
      } else {
        static_constraint_edges_.push_back(
            {kAnchorVertex, kLastStageVertex, cycle});
      }
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(VertexId v, GetActiveVertex(nic.GetNode()));
    XLS_ASSIGN_OR_RETURN(int64_t neg_cycle, CheckedNegate(cycle));
    static_constraint_edges_.push_back({kAnchorVertex, v, cycle});
    static_constraint_edges_.push_back({v, kAnchorVertex, neg_cycle});
    return absl::OkStatus();
  }
  if (std::holds_alternative<DifferenceConstraint>(constraint)) {
    const auto& diff = std::get<DifferenceConstraint>(constraint);
    if (IsDeadAfterSynthesis(diff.GetA()) ||
        IsDeadAfterSynthesis(diff.GetB())) {
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(VertexId a_v, GetActiveVertex(diff.GetA()));
    XLS_ASSIGN_OR_RETURN(VertexId b_v, GetActiveVertex(diff.GetB()));
    // `x[a] - x[b] <= max_diff` <=> `x[b] - x[a] >= -max_diff`.
    XLS_ASSIGN_OR_RETURN(int64_t neg_max_diff,
                         CheckedNegate(diff.GetMaxDifference()));
    static_constraint_edges_.push_back({a_v, b_v, neg_max_diff});
    return absl::OkStatus();
  }
  if (std::holds_alternative<RecvsFirstSendsLastConstraint>(constraint)) {
    for (VertexId v = kFirstNodeVertex; v < node_vertex_end(); ++v) {
      Node* node = base_vertices_[v.value()].node;
      if (node->Is<Receive>()) {
        static_constraint_edges_.push_back({v, kAnchorVertex, 0});
      } else if (node->Is<Send>()) {
        static_constraint_edges_.push_back({kLastStageVertex, v, 0});
      }
    }
    return absl::OkStatus();
  }
  if (std::holds_alternative<SendThenRecvConstraint>(constraint)) {
    const auto& str = std::get<SendThenRecvConstraint>(constraint);
    XLS_RET_CHECK_GE(str.MinimumLatency(), 0);
    if (str.MinimumLatency() == 0) {
      return absl::OkStatus();
    }
    for (const auto& [send, recv] : CollectSendThenRecvPairs(graph_)) {
      XLS_ASSIGN_OR_RETURN(VertexId send_v, GetActiveVertex(send));
      XLS_ASSIGN_OR_RETURN(VertexId recv_v, GetActiveVertex(recv));
      static_constraint_edges_.push_back(
          {send_v, recv_v, str.MinimumLatency()});
    }
    return absl::OkStatus();
  }
  if (std::holds_alternative<SameChannelConstraint>(constraint)) {
    const auto& sc = std::get<SameChannelConstraint>(constraint);
    XLS_RET_CHECK_GE(sc.MinimumLatency(), 0);
    if (sc.MinimumLatency() == 0) {
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(std::vector<SameChannelPair> pairs,
                         CollectSameChannelPairs(graph_));
    for (const SameChannelPair& pair : pairs) {
      XLS_ASSIGN_OR_RETURN(VertexId pred_v, GetActiveVertex(pair.predecessor));
      XLS_ASSIGN_OR_RETURN(VertexId succ_v, GetActiveVertex(pair.successor));
      static_constraint_edges_.push_back({pred_v, succ_v, sc.MinimumLatency()});
    }
    return absl::OkStatus();
  }
  return absl::InternalError("Unhandled scheduling constraint type");
}

const std::vector<SdcMcfScheduler::DiffEdge>& SdcMcfScheduler::GetTimingEdges(
    int64_t clock_period_ps) {
  if (cached_timing_edges_.has_value() &&
      cached_timing_edges_->clock_period_ps == clock_period_ps) {
    return cached_timing_edges_->edges;
  }
  std::vector<DiffEdge> edges;
  absl::flat_hash_map<Node*, std::vector<Node*>> delay_constraints =
      ComputeMinimalCombinationalDelayConstraints(graph_, clock_period_ps,
                                                  delay_map_);
  for (const ScheduleNode& sn : graph_.nodes()) {
    auto src_it = node_to_vertex_.find(sn.node);
    if (src_it == node_to_vertex_.end()) {
      continue;
    }
    const VertexId src_v = src_it->second;
    for (Node* target : delay_constraints.at(sn.node)) {
      edges.push_back({src_v, node_to_vertex_.at(target), 1});
    }
  }
  cached_timing_edges_ = CachedTimingEdges{.clock_period_ps = clock_period_ps,
                                           .edges = std::move(edges)};
  return cached_timing_edges_->edges;
}

absl::StatusOr<ScheduleCycleMap> SdcMcfScheduler::BuildCycleMap(
    absl::Span<const int64_t> dist,
    std::optional<int64_t> worst_case_throughput) const {
  ScheduleCycleMap cycle_map;
  cycle_map.reserve(graph_.nodes().size());
  for (VertexId v = kFirstNodeVertex; v < node_vertex_end(); ++v) {
    XLS_RET_CHECK_NE(dist[v.value()], std::numeric_limits<int64_t>::max())
        << "Base vertex " << v << " unreachable from anchor.";
    cycle_map[base_vertices_[v.value()].node] = -dist[v.value()];
  }
  if (sink_vertex_.has_value()) {
    XLS_RET_CHECK_NE(dist[sink_vertex_->value()],
                     std::numeric_limits<int64_t>::max())
        << "Sink vertex " << *sink_vertex_ << " unreachable from anchor.";
  }
  XLS_RETURN_IF_ERROR(ScheduleDeadAfterSynthesisNodes(
      graph_, worst_case_throughput, cycle_map));
  return cycle_map;
}

/* static */
SdcMcfScheduler::VertexId SdcMcfScheduler::ResolveEpigraphVertex(
    EpigraphKind kind, absl::Span<const VertexId> vertices,
    std::optional<VertexId> extra_vertex, int32_t& num_mcf_nodes,
    std::vector<absl::int128>& primal_coeff, std::vector<DiffEdge>& mcf_edges) {
  const size_t count = vertices.size() + (extra_vertex.has_value() ? 1 : 0);
  DCHECK_GE(count, 1);
  if (count == 1) {
    return extra_vertex.has_value() ? *extra_vertex : vertices[0];
  }
  const VertexId aux = VertexId(num_mcf_nodes++);
  primal_coeff.push_back(0);
  if (kind == EpigraphKind::kMinNonNegative) {
    mcf_edges.push_back({kAnchorVertex, aux, 0});
  }
  auto add_edge = [&](VertexId v) {
    if (kind == EpigraphKind::kMax) {
      mcf_edges.push_back({v, aux, 0});
    } else {
      mcf_edges.push_back({aux, v, 0});
    }
  };
  for (VertexId v : vertices) {
    add_edge(v);
  }
  if (extra_vertex.has_value()) {
    add_edge(*extra_vertex);
  }
  return aux;
}

void SdcMcfScheduler::AddLifetimeObjective(
    int64_t obj_scale, int32_t& num_mcf_nodes,
    std::vector<absl::int128>& primal_coeff,
    std::vector<DiffEdge>& mcf_edges) const {
  for (VertexId u = kFirstNodeVertex; u < node_vertex_end(); ++u) {
    const BaseVertex& vertex = base_vertices_[u.value()];
    primal_coeff[u.value()] += obj_scale;

    const int64_t bit_count = vertex.node->GetType()->GetFlatBitCount();
    if (bit_count <= 0 ||
        (vertex.live_successors.empty() && !vertex.is_live_out)) {
      continue;
    }
    const absl::int128 w_life =
        absl::int128(obj_scale) * kSdcObjectiveScaling * bit_count;
    const VertexId end_v =
        ResolveEpigraphVertex(EpigraphKind::kMax, vertex.live_successors,
                              vertex.is_live_out ? sink_vertex_ : std::nullopt,
                              num_mcf_nodes, primal_coeff, mcf_edges);
    primal_coeff[end_v.value()] += w_life;
    primal_coeff[u.value()] -= w_life;
  }
}

absl::Status SdcMcfScheduler::AddDynamicThroughputObjective(
    int64_t obj_scale, int32_t& num_mcf_nodes,
    std::vector<absl::int128>& primal_coeff,
    std::vector<DiffEdge>& mcf_edges) const {
  if (dynamic_throughput_objective_weight_.value_or(0.0) <= 0.0) {
    return absl::OkStatus();
  }
  const double tp_weight = *dynamic_throughput_objective_weight_;
  for (const auto& [next_v, reads] : state_reads_for_next_) {
    if (reads.empty()) {
      continue;
    }
    Next* next = base_vertices_[next_v.value()].node->As<Next>();
    int64_t num_paths =
        next->function_base()->next_values(next->state_element()).size();
    double raw_w = static_cast<double>(obj_scale) *
                   static_cast<double>(kSdcObjectiveScaling) * tp_weight /
                   static_cast<double>(num_paths);
    if (!std::isfinite(raw_w) ||
        raw_w >= static_cast<double>(std::numeric_limits<int64_t>::max() / 4)) {
      return absl::ResourceExhaustedError(
          "Dynamic throughput objective weight overflows int64_t.");
    }
    int64_t w_tp = static_cast<int64_t>(std::llround(raw_w));
    if (w_tp <= 0) {
      continue;
    }
    const VertexId start_v = ResolveEpigraphVertex(
        EpigraphKind::kMinNonNegative, reads, std::nullopt, num_mcf_nodes,
        primal_coeff, mcf_edges);
    primal_coeff[next_v.value()] += w_tp;
    primal_coeff[start_v.value()] -= w_tp;
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<int64_t>> SdcMcfScheduler::SolveUncapacitatedDualMcf(
    int32_t num_mcf_nodes, absl::Span<const int64_t> supply,
    int64_t total_pos_supply, std::vector<DiffEdge> mcf_edges) {
  // Deduplicate parallel arcs `(u -> v)` keeping the tightest weight
  // (`max weight`), reducing arc count and vertex degrees.
  DeduplicateDiffEdges(mcf_edges, /*drop_self_loops=*/true);

  // Verify exact OR-Tools `CheckInputConsistency` and `ScaleCosts` bounds
  // before invoking `SimpleMinCostFlow`.
  constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
  const SaturatedResult<int64_t> inf_cap_res =
      SaturatingAdd<int64_t>(total_pos_supply, 1);
  if (inf_cap_res.did_overflow || inf_cap_res.result == kMaxInt64) {
    return absl::ResourceExhaustedError(
        "Dual MCF total supply overflows int64_t.");
  }
  const int64_t inf_cap = inf_cap_res.result;
  // `SimpleMinCostFlow::Solve()` moves supplies onto zero-cost arcs from an
  // augmented source (when `supply > 0`) or to an augmented sink (when
  // `supply < 0`), leaving each original node's excess at 0.
  std::vector<int64_t> max_excess(num_mcf_nodes, 0);
  std::vector<int64_t> min_excess(num_mcf_nodes, 0);
  for (int32_t i = 0; i < num_mcf_nodes; ++i) {
    max_excess[i] = std::max<int64_t>(0, supply[i]);
    min_excess[i] = std::min<int64_t>(0, supply[i]);
  }
  int64_t max_abs_cost = 0;
  for (const DiffEdge& e : mcf_edges) {
    SaturatedResult<int64_t> next_min =
        SaturatingSub(min_excess[e.u.value()], inf_cap);
    SaturatedResult<int64_t> next_max =
        SaturatingAdd(max_excess[e.v.value()], inf_cap);
    if (next_min.did_overflow || next_min.result <= -kMaxInt64 ||
        next_max.did_overflow || next_max.result >= kMaxInt64) {
      return absl::ResourceExhaustedError(
          "Dual MCF arc capacities overflow OR-Tools int64_t capacity range.");
    }
    min_excess[e.u.value()] = next_min.result;
    max_excess[e.v.value()] = next_max.result;
    XLS_ASSIGN_OR_RETURN(int64_t neg_w, CheckedNegate(e.weight));
    max_abs_cost = std::max(max_abs_cost, std::abs(neg_w));
  }
  // `SimpleMinCostFlow::Solve()` adds two auxiliary nodes (source and sink),
  // and `GenericMinCostFlow::ScaleCosts()` scales by `augmented_num_nodes + 1`
  // and rejects `|cost| > INT64_MAX / (2 * cost_scaling_factor)`.
  const int64_t cost_scaling_factor = int64_t{num_mcf_nodes} + 3;
  if (max_abs_cost > kMaxInt64 / (2 * cost_scaling_factor)) {
    return absl::ResourceExhaustedError(
        "Dual MCF arc unit cost overflows OR-Tools scaled cost range.");
  }

  operations_research::SimpleMinCostFlow mcf(
      num_mcf_nodes, static_cast<int32_t>(mcf_edges.size()));
  for (int32_t i = 0; i < num_mcf_nodes; ++i) {
    if (supply[i] != 0) {
      mcf.SetNodeSupply(i, supply[i]);
    }
  }
  for (const DiffEdge& e : mcf_edges) {
    mcf.AddArcWithCapacityAndUnitCost(e.u.value(), e.v.value(), inf_cap,
                                      -e.weight);
  }

  const operations_research::SimpleMinCostFlow::Status status = mcf.Solve();
  if (status == operations_research::SimpleMinCostFlow::BAD_CAPACITY_RANGE ||
      status == operations_research::SimpleMinCostFlow::BAD_COST_RANGE) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Dual MCF solver failed with range error: ",
                     MinCostFlowStatusName(status)));
  }
  if (status != operations_research::SimpleMinCostFlow::OPTIMAL) {
    return absl::InternalError(
        absl::StrCat("Dual MCF solver failed with unexpected status: ",
                     MinCostFlowStatusName(status)));
  }

  // Recover exact integer primal potentials `x[i] = -dist[i]` from the
  // uncapacitated residual graph. Every primal inequality retains its forward
  // residual edge `(u -> v, -w)`, and every active flow arc (`flow > 0`) adds
  // its tight complementary-slackness reverse edge `(v -> u, +w)`.
  std::vector<ShortestPathEdge> residual_edges;
  residual_edges.reserve(mcf_edges.size() * 2);
  for (int32_t arc = 0; arc < static_cast<int32_t>(mcf_edges.size()); ++arc) {
    const DiffEdge& e = mcf_edges[arc];
    residual_edges.push_back({e.u, e.v, -e.weight});
    if (mcf.Flow(arc) > 0) {
      residual_edges.push_back({e.v, e.u, e.weight});
    }
  }

  XLS_ASSIGN_OR_RETURN(
      std::optional<std::vector<int64_t>> primal_dist,
      RunShortestPaths(num_mcf_nodes, kAnchorVertex, residual_edges));
  XLS_RET_CHECK(primal_dist.has_value())
      << "Residual graph after optimal Dual MCF unexpectedly contained a "
         "negative cycle.";
  return std::move(*primal_dist);
}

absl::StatusOr<ScheduleCycleMap> SdcMcfScheduler::SolveDualMcfWithScale(
    absl::Span<const DiffEdge> hard_edges,
    absl::Span<const int64_t> feasibility_dist,
    std::optional<int64_t> worst_case_throughput, int64_t obj_scale) const {
  int32_t num_mcf_nodes = num_base_vertices();
  // `primal_coeff` and `non_anchor_sum` use `absl::int128` because mixed-sign
  // lifetime (`+w_life` on target / `-w_life` on producer) and throughput
  // terms can cancel at a vertex or across the anchor balance sum even when the
  // final net supplies fit in `int64_t`.
  std::vector<absl::int128> primal_coeff(num_base_vertices(), 0);
  std::vector<DiffEdge> mcf_edges(hard_edges.begin(), hard_edges.end());

  AddLifetimeObjective(obj_scale, num_mcf_nodes, primal_coeff, mcf_edges);
  XLS_RETURN_IF_ERROR(AddDynamicThroughputObjective(obj_scale, num_mcf_nodes,
                                                    primal_coeff, mcf_edges));

  // Balance anchor weight so `sum_i primal_coeff[i] == 0` and convert to
  // OR-Tools supplies `supply[i] = -primal_coeff[i]`.
  absl::int128 non_anchor_sum = 0;
  for (int32_t i = 1; i < num_mcf_nodes; ++i) {
    non_anchor_sum += primal_coeff[i];
  }
  primal_coeff[kAnchorVertex.value()] = -non_anchor_sum;

  std::vector<int64_t> supply(num_mcf_nodes, 0);
  int64_t total_pos_supply = 0;
  const absl::int128 kMaxInt64 = std::numeric_limits<int64_t>::max();
  const absl::int128 kMinInt64 = std::numeric_limits<int64_t>::min();
  for (int32_t i = 0; i < num_mcf_nodes; ++i) {
    absl::int128 s = -primal_coeff[i];
    if (s <= kMinInt64 || s >= kMaxInt64) {
      return absl::ResourceExhaustedError(
          "Dual MCF node supply overflows int64_t.");
    }
    supply[i] = static_cast<int64_t>(s);
    if (supply[i] > 0) {
      SaturatedResult<int64_t> next_total =
          SaturatingAdd(total_pos_supply, supply[i]);
      if (next_total.did_overflow) {
        return absl::ResourceExhaustedError(
            "Dual MCF total supply overflows int64_t.");
      }
      total_pos_supply = next_total.result;
    }
  }
  if (total_pos_supply == 0) {
    return BuildCycleMap(feasibility_dist, worst_case_throughput);
  }

  XLS_ASSIGN_OR_RETURN(
      std::vector<int64_t> primal_dist,
      SolveUncapacitatedDualMcf(num_mcf_nodes, supply, total_pos_supply,
                                std::move(mcf_edges)));
  return BuildCycleMap(primal_dist, worst_case_throughput);
}

absl::StatusOr<std::vector<SdcMcfScheduler::DiffEdge>>
SdcMcfScheduler::BuildHardEdges(absl::Span<const DiffEdge> timing_edges,
                                absl::Span<const ResolvedBackedge> backedges,
                                std::optional<int64_t> pipeline_stages) const {
  std::vector<DiffEdge> hard_edges;
  hard_edges.reserve(base_edges_.size() + static_constraint_edges_.size() +
                     timing_edges.size() + backedges.size() +
                     2 * io_constraints_.size() + 2);
  hard_edges.insert(hard_edges.end(), base_edges_.begin(), base_edges_.end());
  hard_edges.insert(hard_edges.end(), static_constraint_edges_.begin(),
                    static_constraint_edges_.end());
  hard_edges.insert(hard_edges.end(), timing_edges.begin(), timing_edges.end());

  for (const ResolvedBackedge& be : backedges) {
    if (graph_.GetScheduleNode(be.state_read).is_dead_after_synthesis ||
        graph_.GetScheduleNode(be.next_value).is_dead_after_synthesis) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(VertexId read_v, GetActiveVertex(be.state_read));
    XLS_ASSIGN_OR_RETURN(VertexId next_v, GetActiveVertex(be.next_value));
    // `x[next] - x[read] <= limit - 1` <=> `x[read] - x[next] >= 1 - limit`.
    XLS_RET_CHECK_GE(be.throughput_limit, 1);
    hard_edges.push_back({next_v, read_v, 1 - be.throughput_limit});
  }

  for (const StoredIOConstraint& stored : io_constraints_) {
    const int64_t min_lat = stored.constraint.MinimumLatency();
    const int64_t max_lat = stored.constraint.MaximumLatency();
    const bool has_min = min_lat != std::numeric_limits<int64_t>::min();
    const bool has_max = max_lat != std::numeric_limits<int64_t>::max();
    int64_t neg_max_lat = 0;
    if (has_max) {
      XLS_ASSIGN_OR_RETURN(neg_max_lat, CheckedNegate(max_lat));
    }
    for (const auto& [src_v, tgt_v] : stored.pairs) {
      if (has_min) {
        hard_edges.push_back({src_v, tgt_v, min_lat});
      }
      if (has_max) {
        hard_edges.push_back({tgt_v, src_v, neg_max_lat});
      }
    }
  }

  if (pipeline_stages.has_value()) {
    const int64_t last_stage = *pipeline_stages - 1;
    // `x[last_stage] == pipeline_stages - 1`.
    hard_edges.push_back({kAnchorVertex, kLastStageVertex, last_stage});
    hard_edges.push_back({kLastStageVertex, kAnchorVertex, -last_stage});
  } else {
    // Upper bound `x[last_stage] <= kSdcMaxStages`.
    hard_edges.push_back({kLastStageVertex, kAnchorVertex, -kSdcMaxStages});
  }
  return hard_edges;
}

absl::Status SdcMcfScheduler::BuildInfeasibleError() const {
  return absl::InternalError(
      absl::StrCat("The problem does not have an optimal solution for ",
                   graph_.name(), "; constraint system is infeasible."));
}

absl::StatusOr<ScheduleCycleMap> SdcMcfScheduler::Schedule(
    std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
    SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> worst_case_throughput) {
  if (clock_period_ps < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Clock period must be non-negative; got ", clock_period_ps));
  }
  XLS_RET_CHECK(worst_case_throughput != 0)
      << "WCT of zero should be represented as std::nullopt (no throughput "
         "requirements)";
  if (worst_case_throughput.has_value() && *worst_case_throughput < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("worst_case_throughput must be positive when set; got ",
                     *worst_case_throughput));
  }
  if (worst_case_throughput.has_value() && !graph_.IsSingleProc()) {
    return absl::UnimplementedError(
        "SetWorstCaseThroughput only supports procs, since it controls state "
        "backedges");
  }
  if (dynamic_throughput_objective_weight_.has_value() &&
      (!std::isfinite(*dynamic_throughput_objective_weight_) ||
       *dynamic_throughput_objective_weight_ < 0.0)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "dynamic_throughput_objective_weight must be finite and non-negative; "
        "got ",
        *dynamic_throughput_objective_weight_));
  }

  // Assemble the full difference-constraint edge list for this solve without
  // mutating any persistent constraint state.
  const std::vector<DiffEdge>& timing_edges = GetTimingEdges(clock_period_ps);
  XLS_ASSIGN_OR_RETURN(
      std::vector<ResolvedBackedge> backedges,
      CollectResolvedBackedges(graph_, arc_worst_case_throughput_,
                               default_arc_worst_case_throughput_,
                               worst_case_throughput));

  if (pipeline_stages.has_value() && *pipeline_stages <= 0) {
    return BuildInfeasibleError();
  }
  XLS_ASSIGN_OR_RETURN(
      std::vector<DiffEdge> hard_edges,
      BuildHardEdges(timing_edges, backedges, pipeline_stages));

  // Run shortest-path feasibility check from `kAnchorVertex`. Simultaneously
  // detects negative cycles (primal infeasibility), solves `check_feasibility_`
  // directly, and computes the exact minimum feasible pipeline length
  // `-dist[kLastStageVertex] + 1` when `pipeline_stages` is unspecified.
  std::vector<ShortestPathEdge> sp_edges;
  sp_edges.reserve(hard_edges.size());
  for (const DiffEdge& e : hard_edges) {
    XLS_ASSIGN_OR_RETURN(int64_t len, CheckedNegate(e.weight));
    sp_edges.push_back({e.u, e.v, len});
  }
  XLS_ASSIGN_OR_RETURN(
      std::optional<std::vector<int64_t>> feasibility_dist,
      RunShortestPaths(num_base_vertices(), kAnchorVertex, sp_edges));
  if (!feasibility_dist.has_value()) {
    return BuildInfeasibleError();
  }

  if (check_feasibility_) {
    return BuildCycleMap(*feasibility_dist, worst_case_throughput);
  }

  // Lock `last_stage` to its exact minimum feasible value when
  // `pipeline_stages` is unspecified. Because `-*feasibility_dist` already
  // satisfies every hard constraint with `x[last_stage] == min_last_stage`, the
  // locked graph remains guaranteed negative-cycle-free.
  if (!pipeline_stages.has_value()) {
    XLS_RET_CHECK_NE((*feasibility_dist)[kLastStageVertex.value()],
                     std::numeric_limits<int64_t>::max());
    const int64_t min_last_stage =
        -(*feasibility_dist)[kLastStageVertex.value()];
    hard_edges.push_back({kAnchorVertex, kLastStageVertex, min_last_stage});
    hard_edges.push_back({kLastStageVertex, kAnchorVertex, -min_last_stage});
  }

  const int64_t preferred_scale = ComputeThroughputScale();
  absl::StatusOr<ScheduleCycleMap> result = SolveDualMcfWithScale(
      hard_edges, *feasibility_dist, worst_case_throughput, preferred_scale);
  if (preferred_scale > 1 && absl::IsResourceExhausted(result.status())) {
    return SolveDualMcfWithScale(hard_edges, *feasibility_dist,
                                 worst_case_throughput, /*obj_scale=*/1);
  }
  return result;
}

}  // namespace xls
