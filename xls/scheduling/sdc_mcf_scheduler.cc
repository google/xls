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
#include "absl/strings/str_join.h"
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

// Indices into `edges` forming a simple negative cycle in forward traversal
// order.
struct NegativeCycle {
  std::vector<int32_t> edges;
};

using ShortestPathResult = std::variant<std::vector<int64_t>, NegativeCycle>;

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
    int32_t edge_idx;
  };

  // Builds a CSR graph for `[0, num_vertices)`. Returns a 1-edge
  // `NegativeCycle` early if `edges` contains a negative-length self-loop.
  static std::variant<CsrGraph, NegativeCycle> Build(
      int32_t num_vertices, absl::Span<const ShortestPathEdge> edges) {
    CsrGraph graph;
    graph.offsets.assign(num_vertices + 1, 0);
    // Count outgoing edges per vertex into `offsets[u + 1]`.
    for (int32_t i = 0; i < static_cast<int32_t>(edges.size()); ++i) {
      const ShortestPathEdge& e = edges[i];
      if (e.u == e.v && e.len < 0) {
        return NegativeCycle{.edges = {i}};
      }
      ++graph.offsets[e.u.value() + 1];
    }
    // Convert counts into exclusive prefix sums so `[offsets[u], offsets[u+1])`
    // is the slice of outgoing edges for `u`.
    absl::c_partial_sum(graph.offsets, graph.offsets.begin());
    graph.adj.resize(edges.size());
    std::vector<int32_t> write_cursor = graph.offsets;
    for (int32_t i = 0; i < static_cast<int32_t>(edges.size()); ++i) {
      const ShortestPathEdge& e = edges[i];
      graph.adj[write_cursor[e.u.value()]++] =
          AdjEntry{.to = e.v, .len = e.len, .edge_idx = i};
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

// Extracts the edge indices of a simple cycle reachable by walking `parent`
// backward from `start`.
std::vector<int32_t> ExtractParentCycleEdges(
    VertexId start, absl::Span<const VertexId> parent,
    absl::Span<const int32_t> parent_edge) {
  const int32_t num_vertices = static_cast<int32_t>(parent.size());
  VertexId cur = start;
  for (int32_t i = 0; i < num_vertices && cur != kNoParent; ++i) {
    cur = parent[cur.value()];
  }
  if (cur == kNoParent) {
    return {};
  }
  std::vector<int32_t> cycle_edges;
  VertexId v = cur;
  for (int32_t steps = 0; steps <= num_vertices; ++steps) {
    if (parent_edge[v.value()] < 0) {
      return {};
    }
    cycle_edges.push_back(parent_edge[v.value()]);
    v = parent[v.value()];
    if (v == cur) {
      absl::c_reverse(cycle_edges);
      return cycle_edges;
    }
    if (v == kNoParent) {
      return {};
    }
  }
  return {};
}

// Runs SPFA (Shortest Path Faster Algorithm) with Small-Label-First ordering
// (falling back to strict FIFO after a linear pop threshold to preserve
// `O(V * E)` worst-case runtime) and periodic parent-pointer cycle checks from
// `source`.
//
// Returns shortest-path distances from `source`, or a `NegativeCycle` (indices
// into `edges` in forward traversal order) if a negative cycle is reachable.
// For difference constraints `x[v] - x[u] >= w` (encoded with `len = -w`),
// `x[i] = -dist[i]` is the pointwise minimum feasible solution with
// `x[source] = 0`.
// Returns `ResourceExhaustedError` if path distances overflow `int64_t`.
absl::StatusOr<ShortestPathResult> RunShortestPaths(
    int32_t num_vertices, VertexId source,
    absl::Span<const ShortestPathEdge> edges) {
  if (num_vertices == 0) {
    return std::vector<int64_t>{};
  }
  XLS_RET_CHECK_GE(source.value(), 0);
  XLS_RET_CHECK_LT(source.value(), num_vertices);

  std::variant<CsrGraph, NegativeCycle> graph_or_cycle =
      CsrGraph::Build(num_vertices, edges);
  if (auto* cycle = std::get_if<NegativeCycle>(&graph_or_cycle)) {
    return std::move(*cycle);
  }
  const CsrGraph& graph = std::get<CsrGraph>(graph_or_cycle);

  constexpr int64_t kUnreachable = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> dist(num_vertices, kUnreachable);
  std::vector<VertexId> parent(num_vertices, kNoParent);
  std::vector<int32_t> parent_edge(num_vertices, -1);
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
    for (const CsrGraph::AdjEntry& edge : graph.Outgoing(u)) {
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
        parent_edge[to] = edge.edge_idx;
        path_edges[to] = pe_u + 1;
        const uint64_t rc = ++relax_count[to];
        // Walk parent pointers on power-of-two relaxations starting at 4 for
        // amortized early negative-cycle detection.
        if (path_edges[to] >= num_vertices ||
            (rc >= 4 && std::has_single_bit(rc) &&
             cycle_detector.HasCycle(edge.to, parent))) {
          return NegativeCycle{
              .edges = ExtractParentCycleEdges(edge.to, parent, parent_edge)};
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

// A soft difference constraint `x[v] - x[u] + slack >= weight` whose linear
// slack penalty per unit is `capacity`.
struct SoftDiffEdge {
  VertexId u;
  VertexId v;
  int64_t weight;
  int64_t capacity;
};

// Solves `min sum_e e.capacity * s_e` subject to `x[v] - x[u] >= w` for all
// hard edges (`hard_edges`, assumed negative-cycle-free) and
// `x[v] - x[u] + s_e >= e.weight, s_e >= 0` for all `soft_edges`, returning
// exact integer potentials `x` with `x[source] = 0`.
//
// By LP duality this is a zero-supply minimum-cost circulation where hard arcs
// have capacity `sum(e.capacity) + 1` and each soft arc has finite capacity
// `e.capacity`.
absl::StatusOr<std::vector<int64_t>> SolveMinCostSoftRelaxation(
    int32_t num_vertices, VertexId source,
    absl::Span<const ShortestPathEdge> hard_sp_edges,
    absl::Span<const SoftDiffEdge> soft_edges) {
  constexpr int64_t kMaxInt64 = std::numeric_limits<int64_t>::max();
  int64_t total_soft_cap = 0;
  for (const SoftDiffEdge& e : soft_edges) {
    XLS_RET_CHECK_GT(e.capacity, 0);
    SaturatedResult<int64_t> next_total =
        SaturatingAdd(total_soft_cap, e.capacity);
    if (next_total.did_overflow) {
      return absl::ResourceExhaustedError(
          "Relaxation circulation total soft capacity overflows int64_t.");
    }
    total_soft_cap = next_total.result;
  }
  const SaturatedResult<int64_t> hard_cap_res =
      SaturatingAdd<int64_t>(total_soft_cap, 1);
  if (hard_cap_res.did_overflow || hard_cap_res.result == kMaxInt64) {
    return absl::ResourceExhaustedError(
        "Relaxation circulation total soft capacity overflows int64_t.");
  }
  const int64_t hard_cap = hard_cap_res.result;

  // Deduplicate parallel hard edges keeping the smallest shortest-path length
  // (tightest constraint).
  std::vector<ShortestPathEdge> dedup_hard(hard_sp_edges.begin(),
                                           hard_sp_edges.end());
  absl::c_sort(dedup_hard,
               [](const ShortestPathEdge& a, const ShortestPathEdge& b) {
                 return std::tie(a.u, a.v, a.len) < std::tie(b.u, b.v, b.len);
               });
  std::vector<ShortestPathEdge> filtered_hard;
  filtered_hard.reserve(dedup_hard.size());
  for (const ShortestPathEdge& e : dedup_hard) {
    if (e.u == e.v) {
      continue;
    }
    if (!filtered_hard.empty() && filtered_hard.back().u == e.u &&
        filtered_hard.back().v == e.v) {
      continue;
    }
    filtered_hard.push_back(e);
  }

  std::vector<int64_t> in_cap(num_vertices, 0);
  std::vector<int64_t> out_cap(num_vertices, 0);
  int64_t max_abs_cost = 0;
  for (const ShortestPathEdge& e : filtered_hard) {
    SaturatedResult<int64_t> next_out =
        SaturatingAdd(out_cap[e.u.value()], hard_cap);
    SaturatedResult<int64_t> next_in =
        SaturatingAdd(in_cap[e.v.value()], hard_cap);
    if (next_out.did_overflow || next_out.result >= kMaxInt64 ||
        next_in.did_overflow || next_in.result >= kMaxInt64) {
      return absl::ResourceExhaustedError(
          "Relaxation circulation capacity overflows OR-Tools int64_t range.");
    }
    out_cap[e.u.value()] = next_out.result;
    in_cap[e.v.value()] = next_in.result;
    if (e.len == std::numeric_limits<int64_t>::min()) {
      return absl::ResourceExhaustedError(
          "Relaxation hard arc cost overflows int64_t.");
    }
    max_abs_cost = std::max(max_abs_cost, std::abs(e.len));
  }
  std::vector<int64_t> soft_costs;
  soft_costs.reserve(soft_edges.size());
  for (const SoftDiffEdge& e : soft_edges) {
    XLS_ASSIGN_OR_RETURN(int64_t cost, CheckedNegate(e.weight));
    soft_costs.push_back(cost);
    SaturatedResult<int64_t> next_out =
        SaturatingAdd(out_cap[e.u.value()], e.capacity);
    SaturatedResult<int64_t> next_in =
        SaturatingAdd(in_cap[e.v.value()], e.capacity);
    if (next_out.did_overflow || next_out.result >= kMaxInt64 ||
        next_in.did_overflow || next_in.result >= kMaxInt64) {
      return absl::ResourceExhaustedError(
          "Relaxation circulation capacity overflows OR-Tools int64_t range.");
    }
    out_cap[e.u.value()] = next_out.result;
    in_cap[e.v.value()] = next_in.result;
    max_abs_cost = std::max(max_abs_cost, std::abs(cost));
  }

  // `SimpleMinCostFlow` adds two auxiliary nodes and `ScaleCosts` requires
  // `|cost| <= INT64_MAX / (2 * (num_nodes + 1))`.
  const SaturatedResult<int64_t> scaled_cost =
      SaturatingMul<int64_t>(max_abs_cost, 2 * (int64_t{num_vertices} + 3));
  if (scaled_cost.did_overflow || scaled_cost.result == kMaxInt64) {
    return absl::ResourceExhaustedError(
        "Relaxation circulation cost overflows OR-Tools scaled cost range.");
  }

  operations_research::SimpleMinCostFlow mcf(
      num_vertices,
      static_cast<int32_t>(filtered_hard.size() + soft_edges.size()));
  for (const ShortestPathEdge& e : filtered_hard) {
    mcf.AddArcWithCapacityAndUnitCost(e.u.value(), e.v.value(), hard_cap,
                                      e.len);
  }
  const int32_t soft_arc_offset = static_cast<int32_t>(filtered_hard.size());
  for (int32_t i = 0; i < static_cast<int32_t>(soft_edges.size()); ++i) {
    const SoftDiffEdge& e = soft_edges[i];
    mcf.AddArcWithCapacityAndUnitCost(e.u.value(), e.v.value(), e.capacity,
                                      soft_costs[i]);
  }

  const operations_research::SimpleMinCostFlow::Status status = mcf.Solve();
  if (status == operations_research::SimpleMinCostFlow::BAD_CAPACITY_RANGE ||
      status == operations_research::SimpleMinCostFlow::BAD_COST_RANGE) {
    return absl::ResourceExhaustedError(
        absl::StrCat("Relaxation circulation exceeds OR-Tools range: ",
                     MinCostFlowStatusName(status)));
  }
  if (status != operations_research::SimpleMinCostFlow::OPTIMAL) {
    return absl::InternalError(
        absl::StrCat("Relaxation circulation failed with status: ",
                     MinCostFlowStatusName(status)));
  }

  std::vector<ShortestPathEdge> residual;
  residual.reserve(2 * (filtered_hard.size() + soft_edges.size()));
  for (int32_t i = 0; i < static_cast<int32_t>(filtered_hard.size()); ++i) {
    const ShortestPathEdge& e = filtered_hard[i];
    residual.push_back(e);
    if (mcf.Flow(i) > 0) {
      XLS_ASSIGN_OR_RETURN(int64_t rev_len, CheckedNegate(e.len));
      residual.push_back({e.v, e.u, rev_len});
    }
  }
  for (int32_t i = 0; i < static_cast<int32_t>(soft_edges.size()); ++i) {
    const SoftDiffEdge& e = soft_edges[i];
    const int64_t flow = mcf.Flow(soft_arc_offset + i);
    if (flow < e.capacity) {
      residual.push_back({e.u, e.v, soft_costs[i]});
    }
    if (flow > 0) {
      residual.push_back({e.v, e.u, e.weight});
    }
  }

  XLS_ASSIGN_OR_RETURN(ShortestPathResult primal,
                       RunShortestPaths(num_vertices, source, residual));
  const auto* primal_dist = std::get_if<std::vector<int64_t>>(&primal);
  XLS_RET_CHECK(primal_dist != nullptr)
      << "Residual graph after optimal relaxation circulation contained a "
         "negative cycle.";

  std::vector<int64_t> x(num_vertices, 0);
  for (int32_t i = 0; i < num_vertices; ++i) {
    XLS_RET_CHECK_NE((*primal_dist)[i], std::numeric_limits<int64_t>::max());
    x[i] = -(*primal_dist)[i];
  }
  return x;
}

struct IORelaxationSpec {
  const IOConstraint* constraint;
  absl::Span<const std::pair<VertexId, VertexId>> pairs;
};

struct IORelaxationResult {
  // Empty when `relaxation_failed` is true (fallback to cycle error).
  bool relaxation_failed = false;
  std::vector<ShortestPathEdge> io_sp;
  std::vector<int64_t> x_io;
  std::vector<std::string> io_problems;
  std::vector<int32_t> failed_cycle_edges;
};

// Tier 1 infeasibility relaxation: checks I/O constraints against `core_sp`
// (hard core) and, if infeasible, relaxes them via bounded-capacity min-cost
// circulation, returning exact relaxed constraints and suggestion entries.
absl::StatusOr<IORelaxationResult> ComputeIORelaxation(
    int32_t num_vertices, VertexId anchor_vertex,
    absl::Span<const ShortestPathEdge> core_sp,
    absl::Span<const IORelaxationSpec> io_specs) {
  IORelaxationResult out;
  out.io_sp.assign(core_sp.begin(), core_sp.end());
  for (const IORelaxationSpec& spec : io_specs) {
    const int64_t min_lat = spec.constraint->MinimumLatency();
    const int64_t max_lat = spec.constraint->MaximumLatency();
    const bool has_min = min_lat != std::numeric_limits<int64_t>::min();
    const bool has_max = max_lat != std::numeric_limits<int64_t>::max();
    for (const auto& [src_v, tgt_v] : spec.pairs) {
      if (has_min) {
        XLS_ASSIGN_OR_RETURN(int64_t len, CheckedNegate(min_lat));
        out.io_sp.push_back({src_v, tgt_v, len});
      }
      if (has_max) {
        out.io_sp.push_back({tgt_v, src_v, max_lat});
      }
    }
  }

  XLS_ASSIGN_OR_RETURN(
      ShortestPathResult io_res,
      RunShortestPaths(num_vertices, anchor_vertex, out.io_sp));
  if (const auto* io_dist = std::get_if<std::vector<int64_t>>(&io_res)) {
    out.x_io.assign(num_vertices, 0);
    for (int32_t i = 0; i < num_vertices; ++i) {
      out.x_io[i] = -(*io_dist)[i];
    }
    return out;
  }

  // `SDCScheduler` uses one shared slack per `IOConstraint`, but a slack shared
  // across several pairs is not a difference constraint, so it cannot be
  // expressed in the min-cost circulation. Instead, each pair gets its own
  // slack weighted by `1 / num_pairs` (scaled by the pairs' LCM, capped at
  // `kMaxLcmScale`), approximating the constraint's average slack; the
  // post-pass below then relaxes every pair by the constraint's maximum slack.
  // The reported relaxation is therefore always sufficient, but which
  // constraints it selects can differ from `SDCScheduler`'s choice.
  int64_t pair_lcm = 1;
  for (const IORelaxationSpec& spec : io_specs) {
    int64_t k = static_cast<int64_t>(spec.pairs.size());
    if (k > 1) {
      int64_t g = std::gcd(pair_lcm, k);
      SaturatedResult<int64_t> next = SaturatingMul(pair_lcm / g, k);
      if (!next.did_overflow && next.result <= kMaxLcmScale) {
        pair_lcm = next.result;
      }
    }
  }
  std::vector<SoftDiffEdge> io_soft;
  for (const IORelaxationSpec& spec : io_specs) {
    if (spec.pairs.empty()) {
      continue;
    }
    const int64_t min_lat = spec.constraint->MinimumLatency();
    const int64_t max_lat = spec.constraint->MaximumLatency();
    const bool has_min = min_lat != std::numeric_limits<int64_t>::min();
    const bool has_max = max_lat != std::numeric_limits<int64_t>::max();
    int64_t neg_max_lat = 0;
    if (has_max) {
      XLS_ASSIGN_OR_RETURN(neg_max_lat, CheckedNegate(max_lat));
    }
    int64_t cap = std::max<int64_t>(
        1, pair_lcm / static_cast<int64_t>(spec.pairs.size()));
    for (const auto& [src_v, tgt_v] : spec.pairs) {
      if (has_min) {
        io_soft.push_back({src_v, tgt_v, min_lat, cap});
      }
      if (has_max) {
        io_soft.push_back({tgt_v, src_v, neg_max_lat, cap});
      }
    }
  }

  absl::StatusOr<std::vector<int64_t>> relaxed_x =
      SolveMinCostSoftRelaxation(num_vertices, anchor_vertex, core_sp, io_soft);
  if (!relaxed_x.ok()) {
    if (!absl::IsResourceExhausted(relaxed_x.status())) {
      return relaxed_x.status();
    }
    out.relaxation_failed = true;
    out.failed_cycle_edges = std::move(std::get<NegativeCycle>(io_res).edges);
    return out;
  }
  out.x_io = std::move(*relaxed_x);

  out.io_sp.assign(core_sp.begin(), core_sp.end());
  for (const IORelaxationSpec& spec : io_specs) {
    const int64_t min_lat = spec.constraint->MinimumLatency();
    const int64_t max_lat = spec.constraint->MaximumLatency();
    const bool has_min = min_lat != std::numeric_limits<int64_t>::min();
    const bool has_max = max_lat != std::numeric_limits<int64_t>::max();
    const auto overflow_error = [&]() {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Relaxed I/O constraint %v overflows int64_t.", *spec.constraint));
    };
    int64_t min_slack = 0;
    int64_t max_slack = 0;
    for (const auto& [src_v, tgt_v] : spec.pairs) {
      const SaturatedResult<int64_t> diff =
          SaturatingSub(out.x_io[tgt_v.value()], out.x_io[src_v.value()]);
      if (diff.did_overflow) {
        return overflow_error();
      }
      if (has_min && diff.result < min_lat) {
        const SaturatedResult<int64_t> slack =
            SaturatingSub(min_lat, diff.result);
        if (slack.did_overflow) {
          return overflow_error();
        }
        min_slack = std::max(min_slack, slack.result);
      }
      if (has_max && diff.result > max_lat) {
        const SaturatedResult<int64_t> slack =
            SaturatingSub(diff.result, max_lat);
        if (slack.did_overflow) {
          return overflow_error();
        }
        max_slack = std::max(max_slack, slack.result);
      }
    }
    // Relaxed bounds must stay strictly inside the `int64_t` range so that the
    // `INT64_MIN`/`INT64_MAX` "unbounded" sentinels are never produced.
    int64_t relaxed_min_lat = min_lat;
    if (has_min) {
      const SaturatedResult<int64_t> relaxed =
          SaturatingSub(min_lat, min_slack);
      if (relaxed.did_overflow ||
          relaxed.result == std::numeric_limits<int64_t>::min()) {
        return overflow_error();
      }
      relaxed_min_lat = relaxed.result;
    }
    int64_t relaxed_max_lat = max_lat;
    if (has_max) {
      const SaturatedResult<int64_t> relaxed =
          SaturatingAdd(max_lat, max_slack);
      if (relaxed.did_overflow ||
          relaxed.result == std::numeric_limits<int64_t>::max()) {
        return overflow_error();
      }
      relaxed_max_lat = relaxed.result;
    }
    for (const auto& [src_v, tgt_v] : spec.pairs) {
      if (has_min) {
        out.io_sp.push_back({src_v, tgt_v, -relaxed_min_lat});
      }
      if (has_max) {
        out.io_sp.push_back({tgt_v, src_v, relaxed_max_lat});
      }
    }
    std::optional<int64_t> relaxed_min =
        min_slack > 0 ? std::make_optional(relaxed_min_lat) : std::nullopt;
    std::optional<int64_t> relaxed_max =
        max_slack > 0 ? std::make_optional(relaxed_max_lat) : std::nullopt;
    if (std::optional<std::string> entry =
            FormatInfeasibleIOEntry(*spec.constraint, relaxed_min, relaxed_max);
        entry.has_value()) {
      out.io_problems.push_back(std::move(*entry));
    }
  }
  return out;
}

struct LiveBackedge {
  StateRead* state_read;
  Next* next_value;
  VertexId read_v;
  VertexId next_v;
  int64_t throughput_limit;
};

struct BackedgeRelaxation {
  int64_t shared_slack = 0;
  std::vector<int64_t> per_edge_slack;
};

// Returns `throughput_limit - 1 + extra_slack` when the relaxed backedge bound
// is strictly tighter than `max_last_stage` and below `INT64_MAX`, or
// `std::nullopt` when the constraint is redundant (automatically satisfied by
// `0 <= x[read_v], x[next_v] <= max_last_stage`) or would overflow `int64_t`.
std::optional<int64_t> EffectiveBackedgeMaxDiff(int64_t throughput_limit,
                                                int64_t extra_slack,
                                                int64_t max_last_stage) {
  const SaturatedResult<int64_t> bound =
      SaturatingAdd(throughput_limit - 1, extra_slack);
  if (bound.did_overflow || bound.result >= max_last_stage ||
      bound.result == std::numeric_limits<int64_t>::max()) {
    return std::nullopt;
  }
  return bound.result;
}

struct PerBackedgeSlacks {
  // Sum of `slacks`.
  int64_t total = 0;
  // Extra slack needed by each live backedge, indexed like `live_backedges`.
  std::vector<int64_t> slacks;
};

// Returns the exact minimum total per-backedge integer slack (and the slack of
// each backedge) needed on top of `shared_slack` for `live_backedges` to be
// satisfiable over `io_sp`, via a unit-capacity min-cost circulation.
absl::StatusOr<PerBackedgeSlacks> ComputeMinPerBackedgeSlacks(
    int32_t num_vertices, VertexId anchor_vertex, int64_t max_last_stage,
    absl::Span<const ShortestPathEdge> io_sp,
    absl::Span<const LiveBackedge> live_backedges, int64_t shared_slack) {
  std::vector<SoftDiffEdge> soft;
  soft.reserve(live_backedges.size());
  for (const LiveBackedge& be : live_backedges) {
    if (std::optional<int64_t> max_diff = EffectiveBackedgeMaxDiff(
            be.throughput_limit, shared_slack, max_last_stage);
        max_diff.has_value()) {
      XLS_ASSIGN_OR_RETURN(int64_t neg_max_diff, CheckedNegate(*max_diff));
      soft.push_back(SoftDiffEdge{
          .u = be.next_v,
          .v = be.read_v,
          .weight = neg_max_diff,
          .capacity = 1,
      });
    }
  }
  XLS_ASSIGN_OR_RETURN(
      std::vector<int64_t> x,
      SolveMinCostSoftRelaxation(num_vertices, anchor_vertex, io_sp, soft));
  PerBackedgeSlacks out{
      .total = 0,
      .slacks = std::vector<int64_t>(live_backedges.size(), 0),
  };
  for (size_t i = 0; i < live_backedges.size(); ++i) {
    const LiveBackedge& be = live_backedges[i];
    std::optional<int64_t> max_diff = EffectiveBackedgeMaxDiff(
        be.throughput_limit, shared_slack, max_last_stage);
    if (!max_diff.has_value()) {
      continue;
    }
    const SaturatedResult<int64_t> span =
        SaturatingSub(x[be.next_v.value()], x[be.read_v.value()]);
    if (span.did_overflow) {
      return absl::ResourceExhaustedError(
          "Backedge stage span overflows int64_t.");
    }
    const SaturatedResult<int64_t> slack =
        SaturatingSub(span.result, *max_diff);
    if (!slack.did_overflow && slack.result > 0) {
      out.slacks[i] = slack.result;
      const SaturatedResult<int64_t> next_total =
          SaturatingAdd(out.total, slack.result);
      if (next_total.did_overflow) {
        return absl::ResourceExhaustedError(
            "Total per-backedge slack overflows int64_t.");
      }
      out.total = next_total.result;
    }
  }
  return out;
}

// Computes exact integer global and optional per-backedge slacks over `io_sp`
// (assumed negative-cycle-free) via shortest-path binary search and convex
// parametric search over unit-capacity min-cost circulations.
absl::StatusOr<BackedgeRelaxation> ComputeBackedgeRelaxation(
    int32_t num_vertices, VertexId anchor_vertex, int64_t max_last_stage,
    absl::Span<const ShortestPathEdge> io_sp, absl::Span<const int64_t> x_io,
    absl::Span<const LiveBackedge> live_backedges,
    std::optional<double> slack_pool) {
  BackedgeRelaxation result{
      .shared_slack = 0,
      .per_edge_slack = std::vector<int64_t>(live_backedges.size(), 0),
  };
  if (live_backedges.empty()) {
    return result;
  }

  auto is_global_slack_feasible = [&](int64_t k) -> absl::StatusOr<bool> {
    std::vector<ShortestPathEdge> trial(io_sp.begin(), io_sp.end());
    trial.reserve(io_sp.size() + live_backedges.size());
    for (const LiveBackedge& be : live_backedges) {
      if (std::optional<int64_t> max_diff =
              EffectiveBackedgeMaxDiff(be.throughput_limit, k, max_last_stage);
          max_diff.has_value()) {
        trial.push_back({be.next_v, be.read_v, *max_diff});
      }
    }
    XLS_ASSIGN_OR_RETURN(ShortestPathResult res,
                         RunShortestPaths(num_vertices, anchor_vertex, trial));
    return std::holds_alternative<std::vector<int64_t>>(res);
  };

  XLS_ASSIGN_OR_RETURN(bool zero_slack_ok, is_global_slack_feasible(0));
  if (zero_slack_ok) {
    return result;
  }

  int64_t hi = 0;
  for (const LiveBackedge& be : live_backedges) {
    const SaturatedResult<int64_t> span =
        SaturatingSub(x_io[be.next_v.value()], x_io[be.read_v.value()]);
    if (span.did_overflow) {
      return absl::ResourceExhaustedError(
          "Backedge stage span overflows int64_t.");
    }
    const SaturatedResult<int64_t> violation =
        SaturatingSub(span.result, be.throughput_limit - 1);
    if (!violation.did_overflow) {
      hi = std::max(hi, violation.result);
    }
  }
  int64_t lo = 1;
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    XLS_ASSIGN_OR_RETURN(bool ok, is_global_slack_feasible(mid));
    if (ok) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  const int64_t s_global_max = lo;

  if (!slack_pool.has_value()) {
    result.shared_slack = s_global_max;
    return result;
  }

  // Convex parametric search over integer `k in [0, s_global_max]` minimizing
  // `k + ((1 + 1e-6) / pool) * f(k)`, where `f(k)` is the exact minimum sum of
  // per-backedge integer slacks given shared slack `k`.
  const double per_edge_weight = (1.0 + 1e-6) / *slack_pool;
  struct PoolEval {
    double score = 0.0;
    std::vector<int64_t> slacks;
  };
  absl::flat_hash_map<int64_t, PoolEval> eval_cache;

  // Returns the scalar score by value (never a pointer into `eval_cache`) so
  // subsequent insertions that rehash `eval_cache` cannot invalidate callers,
  // or `std::nullopt` if the per-edge MCF solve hits `ResourceExhaustedError`
  // (e.g., OR-Tools cost-range overflow) so callers fall back to
  // `s_global_max`.
  auto eval_pool_score =
      [&](int64_t k) -> absl::StatusOr<std::optional<double>> {
    if (auto it = eval_cache.find(k); it != eval_cache.end()) {
      return it->second.score;
    }
    PerBackedgeSlacks per_edge{
        .total = 0,
        .slacks = std::vector<int64_t>(live_backedges.size(), 0),
    };
    if (k < s_global_max) {
      absl::StatusOr<PerBackedgeSlacks> min_per_edge_slacks =
          ComputeMinPerBackedgeSlacks(num_vertices, anchor_vertex,
                                      max_last_stage, io_sp, live_backedges,
                                      /*shared_slack=*/k);
      if (!min_per_edge_slacks.ok()) {
        if (absl::IsResourceExhausted(min_per_edge_slacks.status())) {
          return std::nullopt;
        }
        return min_per_edge_slacks.status();
      }
      per_edge = std::move(*min_per_edge_slacks);
    }
    const double score = static_cast<double>(k) +
                         per_edge_weight * static_cast<double>(per_edge.total);
    eval_cache.emplace(
        k, PoolEval{.score = score, .slacks = std::move(per_edge.slacks)});
    return score;
  };

  int64_t k_lo = 0;
  int64_t k_hi = s_global_max;
  while (k_lo < k_hi) {
    int64_t mid = k_lo + (k_hi - k_lo) / 2;
    XLS_ASSIGN_OR_RETURN(std::optional<double> score_mid, eval_pool_score(mid));
    if (!score_mid.has_value()) {
      result.shared_slack = s_global_max;
      return result;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<double> score_next,
                         eval_pool_score(mid + 1));
    if (!score_next.has_value()) {
      result.shared_slack = s_global_max;
      return result;
    }
    if (*score_next <= *score_mid) {
      k_lo = mid + 1;
    } else {
      k_hi = mid;
    }
  }
  XLS_ASSIGN_OR_RETURN(std::optional<double> score_lo, eval_pool_score(k_lo));
  if (!score_lo.has_value()) {
    result.shared_slack = s_global_max;
    return result;
  }
  result.shared_slack = k_lo;
  result.per_edge_slack = eval_cache.at(k_lo).slacks;
  return result;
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
      ShortestPathResult primal,
      RunShortestPaths(num_mcf_nodes, kAnchorVertex, residual_edges));
  auto* primal_dist = std::get_if<std::vector<int64_t>>(&primal);
  XLS_RET_CHECK(primal_dist != nullptr)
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

std::string SdcMcfScheduler::VertexName(VertexId vertex) const {
  if (vertex == kAnchorVertex) {
    return "anchor";
  }
  if (vertex == kLastStageVertex) {
    return "last_stage";
  }
  if (sink_vertex_.has_value() && vertex == *sink_vertex_) {
    return "sink";
  }
  if (vertex.value() >= 0 && vertex.value() < num_base_vertices() &&
      base_vertices_[vertex.value()].node != nullptr) {
    return base_vertices_[vertex.value()].node->GetName();
  }
  return absl::StrCat("v", vertex.value());
}

absl::Status SdcMcfScheduler::BuildInfeasibleError(
    std::optional<int64_t> pipeline_stages, int64_t /*clock_period_ps*/,
    SchedulingFailureBehavior failure_behavior,
    std::optional<int64_t> worst_case_throughput,
    absl::Span<const DiffEdge> timing_edges,
    absl::Span<const ResolvedBackedge> backedges) const {
  if (!failure_behavior.explain_infeasibility) {
    return absl::InternalError(
        absl::StrCat("The problem does not have an optimal solution for ",
                     graph_.name(), "; constraint system is infeasible."));
  }

  if (failure_behavior.infeasible_per_state_backedge_slack_pool.has_value()) {
    double pool = *failure_behavior.infeasible_per_state_backedge_slack_pool;
    if (std::isnan(pool) || pool <= 0.0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "infeasible_per_state_backedge_slack_pool must be positive; was ",
          pool));
    }
    // Reject pools so small that the per-edge slack weight
    // `(1 + 1e-6) / pool` (see `ComputeBackedgeRelaxation`) overflows
    // `double`, which would turn relaxation scores into NaN.
    if (!std::isfinite((1.0 + 1e-6) / pool)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "infeasible_per_state_backedge_slack_pool is too small; was ", pool));
    }
  }

  auto format_cycle = [&](absl::Span<const ShortestPathEdge> edges,
                          absl::Span<const int32_t> cycle_indices) {
    std::vector<std::string> parts;
    parts.reserve(cycle_indices.size());
    for (int32_t idx : cycle_indices) {
      const ShortestPathEdge& e = edges[idx];
      parts.push_back(absl::StrFormat("%s -> %s (min_diff >= %d)",
                                      VertexName(e.u), VertexName(e.v),
                                      -e.len));
    }
    if (parts.empty()) {
      return std::string("<cycle edges unavailable>");
    }
    return absl::StrJoin(parts, "; ");
  };

  // Step 0: Check the hard core (`base + static + timing + last_stage bounds`)
  // with all relaxable constraints (pipeline_stages upper bound, backedges,
  // I/O) dropped. Like `SDCScheduler::AddSlackVariables`, keep the
  // `last_stage >= *pipeline_stages - 1` lower bound hard when
  // `pipeline_stages > 0` so conflicts against fixed pipeline length (e.g.,
  // `RecvsFirstSendsLast` + max I/O latency) are explained rather than
  // disappearing. If already infeasible, return InternalError with the
  // negative-cycle IIS so callers such as `HandleScheduleFailure` still search
  // clock periods.
  std::vector<ShortestPathEdge> core_sp;
  core_sp.reserve(base_edges_.size() + static_constraint_edges_.size() +
                  timing_edges.size() + 2);
  for (absl::Span<const DiffEdge> group :
       {absl::MakeConstSpan(base_edges_),
        absl::MakeConstSpan(static_constraint_edges_), timing_edges}) {
    for (const DiffEdge& e : group) {
      XLS_ASSIGN_OR_RETURN(int64_t len, CheckedNegate(e.weight));
      core_sp.push_back({e.u, e.v, len});
    }
  }
  int64_t max_last_stage = kSdcMaxStages;
  if (pipeline_stages.has_value() && *pipeline_stages > 0) {
    const int64_t min_last_stage = *pipeline_stages - 1;
    XLS_ASSIGN_OR_RETURN(int64_t neg_min_last_stage,
                         CheckedNegate(min_last_stage));
    core_sp.push_back({kAnchorVertex, kLastStageVertex, neg_min_last_stage});
    max_last_stage = std::max(max_last_stage, min_last_stage);
  }
  core_sp.push_back({kLastStageVertex, kAnchorVertex, max_last_stage});

  XLS_ASSIGN_OR_RETURN(
      ShortestPathResult core_res,
      RunShortestPaths(num_base_vertices(), kAnchorVertex, core_sp));
  if (const auto* cycle = std::get_if<NegativeCycle>(&core_res)) {
    return absl::InternalError(
        absl::StrCat("The problem does not have an optimal solution for ",
                     graph_.name(), "; infeasible constraint cycle: ",
                     format_cycle(core_sp, cycle->edges)));
  }

  // Step 1 (Tier 1): Check and, if needed, relax I/O constraints against the
  // hard core.
  std::vector<IORelaxationSpec> io_specs;
  io_specs.reserve(io_constraints_.size());
  for (const StoredIOConstraint& stored : io_constraints_) {
    io_specs.push_back(
        {.constraint = &stored.constraint, .pairs = stored.pairs});
  }
  XLS_ASSIGN_OR_RETURN(IORelaxationResult io_relax,
                       ComputeIORelaxation(num_base_vertices(), kAnchorVertex,
                                           core_sp, io_specs));
  if (io_relax.relaxation_failed) {
    return absl::InternalError(absl::StrCat(
        "The problem does not have an optimal solution for ", graph_.name(),
        "; infeasible I/O constraint cycle: ",
        format_cycle(io_relax.io_sp, io_relax.failed_cycle_edges)));
  }

  // Step 2 (Tier 2): Minimize state backedge relaxation over `io_relax.io_sp`.
  std::vector<LiveBackedge> live_backedges;
  live_backedges.reserve(backedges.size());
  for (const ResolvedBackedge& be : backedges) {
    if (graph_.GetScheduleNode(be.state_read).is_dead_after_synthesis ||
        graph_.GetScheduleNode(be.next_value).is_dead_after_synthesis) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(VertexId read_v, GetActiveVertex(be.state_read));
    XLS_ASSIGN_OR_RETURN(VertexId next_v, GetActiveVertex(be.next_value));
    live_backedges.push_back(LiveBackedge{
        .state_read = be.state_read,
        .next_value = be.next_value,
        .read_v = read_v,
        .next_v = next_v,
        .throughput_limit = be.throughput_limit,
    });
  }
  XLS_ASSIGN_OR_RETURN(
      BackedgeRelaxation backedge_relax,
      ComputeBackedgeRelaxation(
          num_base_vertices(), kAnchorVertex, max_last_stage, io_relax.io_sp,
          io_relax.x_io, live_backedges,
          failure_behavior.infeasible_per_state_backedge_slack_pool));

  // Step 3 (Tier 3): Compute exact minimum `pipeline_stages` under the relaxed
  // I/O and backedge constraints.
  std::vector<ShortestPathEdge> final_sp = std::move(io_relax.io_sp);
  final_sp.reserve(final_sp.size() + live_backedges.size());
  for (size_t i = 0; i < live_backedges.size(); ++i) {
    const LiveBackedge& be = live_backedges[i];
    const SaturatedResult<int64_t> total_slack = SaturatingAdd(
        backedge_relax.shared_slack, backedge_relax.per_edge_slack[i]);
    if (total_slack.did_overflow) {
      continue;
    }
    if (std::optional<int64_t> max_diff = EffectiveBackedgeMaxDiff(
            be.throughput_limit, total_slack.result, max_last_stage);
        max_diff.has_value()) {
      final_sp.push_back({be.next_v, be.read_v, *max_diff});
    }
  }
  XLS_ASSIGN_OR_RETURN(
      ShortestPathResult final_res,
      RunShortestPaths(num_base_vertices(), kAnchorVertex, final_sp));
  const auto* final_dist = std::get_if<std::vector<int64_t>>(&final_res);
  XLS_RET_CHECK(final_dist != nullptr)
      << "Relaxed schedule graph unexpectedly remained infeasible.";

  std::vector<std::string> problems;
  std::vector<std::string> suggestions;
  if (pipeline_stages.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        int64_t last_stage,
        CheckedNegate((*final_dist)[kLastStageVertex.value()]));
    const SaturatedResult<int64_t> min_pipeline_length =
        SaturatingAdd<int64_t>(last_stage, 1);
    if (!min_pipeline_length.did_overflow &&
        min_pipeline_length.result > *pipeline_stages) {
      problems.push_back("the specified pipeline length");
      suggestions.push_back(
          absl::StrCat("`--pipeline_stages=", min_pipeline_length.result, "`"));
    }
  }
  const int64_t base_ii = worst_case_throughput.value_or(1);
  const std::string throughput_problem =
      base_ii == 1 ? "full throughput" : "the specified throughput";
  bool added_throughput_problem = false;
  if (backedge_relax.shared_slack > 0) {
    problems.push_back(throughput_problem);
    added_throughput_problem = true;
    const SaturatedResult<int64_t> suggested_wct =
        SaturatingAdd(base_ii, backedge_relax.shared_slack);
    if (!suggested_wct.did_overflow) {
      suggestions.push_back(
          absl::StrCat("`--worst_case_throughput=", suggested_wct.result, "`"));
    } else {
      suggestions.push_back(absl::StrCat("increasing throughput slack by ",
                                         backedge_relax.shared_slack));
    }
  }
  for (size_t i = 0; i < live_backedges.size(); ++i) {
    if (backedge_relax.per_edge_slack[i] > 0) {
      if (!added_throughput_problem) {
        problems.push_back(throughput_problem);
        added_throughput_problem = true;
      }
      suggestions.push_back(absl::StrFormat(
          "looking at paths between %v and %v (needs %d additional slack)",
          *live_backedges[i].state_read, *live_backedges[i].next_value,
          backedge_relax.per_edge_slack[i]));
    }
  }

  return FormatInfeasibleScheduleError(graph_.name(), problems, suggestions,
                                       io_relax.io_problems);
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
    return BuildInfeasibleError(pipeline_stages, clock_period_ps,
                                failure_behavior, worst_case_throughput,
                                timing_edges, backedges);
  }
  XLS_ASSIGN_OR_RETURN(
      std::vector<DiffEdge> hard_edges,
      BuildHardEdges(timing_edges, backedges, pipeline_stages));

  // Run shortest-path feasibility check from `kAnchorVertex`. Simultaneously
  // detects negative cycles (primal infeasibility), solves `check_feasibility_`
  // directly, and computes the exact minimum feasible pipeline length
  // `-dist[kLastStageVertex.value()] + 1` when `pipeline_stages` is
  // unspecified.
  std::vector<ShortestPathEdge> sp_edges;
  sp_edges.reserve(hard_edges.size());
  for (const DiffEdge& e : hard_edges) {
    XLS_ASSIGN_OR_RETURN(int64_t len, CheckedNegate(e.weight));
    sp_edges.push_back({e.u, e.v, len});
  }
  XLS_ASSIGN_OR_RETURN(
      ShortestPathResult feasibility,
      RunShortestPaths(num_base_vertices(), kAnchorVertex, sp_edges));
  const auto* feasibility_dist =
      std::get_if<std::vector<int64_t>>(&feasibility);
  if (feasibility_dist == nullptr) {
    return BuildInfeasibleError(pipeline_stages, clock_period_ps,
                                failure_behavior, worst_case_throughput,
                                timing_edges, backedges);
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
