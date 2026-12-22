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

#include "xls/scheduling/sdc_util.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/inline_bitmap.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc.h"
#include "xls/ir/state_element.h"
#include "xls/scheduling/schedule_bounds.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {

absl::StatusOr<absl::flat_hash_map<Node*, int64_t>> ComputeNodeDelays(
    const ScheduleGraph& graph, const DelayEstimator& delay_estimator) {
  absl::flat_hash_map<Node*, int64_t> result;
  result.reserve(graph.nodes().size());
  for (const ScheduleNode& schedule_node : graph.nodes()) {
    Node* node = schedule_node.node;
    if (IsUntimed(node) || schedule_node.is_dead_after_synthesis) {
      result[node] = 0;
    } else {
      XLS_ASSIGN_OR_RETURN(result[node],
                           delay_estimator.GetOperationDelayInPs(node));
    }
  }
  return result;
}

absl::flat_hash_map<Node*, std::vector<Node*>>
ComputeMinimalCombinationalDelayConstraints(
    const ScheduleGraph& graph, int64_t clock_period_ps,
    const absl::flat_hash_map<Node*, int64_t>& delay_map) {
  DCHECK_GE(clock_period_ps, 0);
  absl::flat_hash_map<Node*, std::vector<Node*>> result;
  result.reserve(graph.nodes().size());
  for (const ScheduleNode& sn : graph.nodes()) {
    result[sn.node];
  }

  // Index active timed nodes in topological order (`0..num_active-1`) and
  // positive-delay active nodes (`0..num_pos-1`). A zero-delay node `a` can
  // never be left-minimal when `clock_period_ps >= 0` because `L(a, u) > T`
  // implies `L(a, u) - delay(a) = L(a, u) > T`.
  std::vector<const ScheduleNode*> active_nodes;
  active_nodes.reserve(graph.nodes().size());
  absl::flat_hash_map<Node*, int32_t> node_to_active;
  node_to_active.reserve(graph.nodes().size());

  std::vector<Node*> pos_nodes;
  std::vector<int64_t> pos_delays;
  std::vector<int32_t> active_to_pos;
  active_to_pos.reserve(graph.nodes().size());

  for (const ScheduleNode& sn : graph.nodes()) {
    if (IsUntimed(sn.node) || sn.is_dead_after_synthesis) {
      continue;
    }
    int32_t idx = static_cast<int32_t>(active_nodes.size());
    active_nodes.push_back(&sn);
    node_to_active.emplace(sn.node, idx);
    int64_t delay = delay_map.at(sn.node);
    DCHECK_GE(delay, 0);
    if (delay > 0) {
      active_to_pos.push_back(static_cast<int32_t>(pos_nodes.size()));
      pos_nodes.push_back(sn.node);
      pos_delays.push_back(delay);
    } else {
      active_to_pos.push_back(-1);
    }
  }

  const int32_t num_active = static_cast<int32_t>(active_nodes.size());
  const int32_t num_pos = static_cast<int32_t>(pos_nodes.size());
  if (num_pos == 0) {
    return result;
  }

  // Build deduplicated active predecessor lists and remaining-user counts for
  // live-frontier memory reclamation.
  std::vector<std::vector<int32_t>> preds_of(num_active);
  std::vector<int32_t> rem_users(num_active, 0);
  for (int32_t u = 0; u < num_active; ++u) {
    auto& preds = preds_of[u];
    preds.reserve(active_nodes[u]->predecessors.size());
    for (Node* pred : active_nodes[u]->predecessors) {
      auto it = node_to_active.find(pred);
      if (it != node_to_active.end()) {
        preds.push_back(it->second);
      }
    }
    absl::c_sort(preds);
    preds.erase(std::unique(preds.begin(), preds.end()), preds.end());
    for (int32_t p : preds) {
      ++rem_users[p];
    }
  }

  // Notation:
  // - `T` is `clock_period_ps`.
  // - `L(a, u)` is the longest combinational path delay from the start of `a`
  //   to the end of `u`, including both endpoints' delays.
  // - Ancestors `a` are positive-delay nodes, indexed into `pos_nodes`.
  //
  // For each live node `u`, in topological order:
  // - `over_clock_ancestors[u]`: ancestors `a` with `L(a, u) > T`. Paths only
  //   grow, so once `a` is over the clock it is never tracked again.
  // - `within_clock_delays[u]`: `a -> L(a, u)` for ancestors with
  //   `L(a, u) <= T`.
  //
  // `newly_over_clock` maps each ancestor whose path first exceeds `T` at `u`
  // to its largest in-clock `L(a, p)` over predecessors `p`; each such `(a, u)`
  // is a candidate minimal constraint.
  std::vector<std::optional<InlineBitmap>> over_clock_ancestors(num_active);
  std::vector<absl::flat_hash_map<int32_t, int64_t>> within_clock_delays(
      num_active);

  absl::flat_hash_map<int32_t, int64_t> newly_over_clock;
  for (int32_t u = 0; u < num_active; ++u) {
    Node* node = active_nodes[u]->node;
    const int64_t delay_u = delay_map.at(node);

    InlineBitmap u_over_clock(num_pos, /*fill=*/false);
    for (int32_t p : preds_of[u]) {
      u_over_clock.Union(*over_clock_ancestors[p]);
    }

    absl::flat_hash_map<int32_t, int64_t> u_within_clock;
    newly_over_clock.clear();
    for (int32_t p : preds_of[u]) {
      for (const auto& [ancestor_pos, delay_a_to_p] : within_clock_delays[p]) {
        if (u_over_clock.Get(ancestor_pos)) {
          continue;
        }
        const SaturatedResult<int64_t> cand_sum =
            SaturatingAdd(delay_a_to_p, delay_u);
        const bool over_clock =
            (cand_sum.did_overflow && delay_u > 0) ||
            (!cand_sum.did_overflow && cand_sum.result > clock_period_ps);
        if (!over_clock) {
          const int64_t cand = cand_sum.result;
          auto [it, inserted] = u_within_clock.try_emplace(ancestor_pos, cand);
          if (!inserted && cand > it->second) {
            it->second = cand;
          }
        } else {
          // Track the largest `delay_a_to_p` (bounded by `T`) so the
          // left-minimality check `(L(a, p) - delay(a)) + delay_u <= T` stays
          // exact even when `delay_a_to_p + delay_u` exceeds `INT64_MAX`.
          auto [it, inserted] =
              newly_over_clock.try_emplace(ancestor_pos, delay_a_to_p);
          if (!inserted && delay_a_to_p > it->second) {
            it->second = delay_a_to_p;
          }
        }
      }
    }

    if (delay_u > 0) {
      int32_t self_pos = active_to_pos[u];
      if (delay_u <= clock_period_ps) {
        u_within_clock.emplace(self_pos, delay_u);
      } else {
        u_over_clock.Set(self_pos);
        result.at(node).push_back(node);
      }
    }

    for (const auto& [ancestor_pos, max_delay_a_to_p] : newly_over_clock) {
      u_over_clock.Set(ancestor_pos);
      u_within_clock.erase(ancestor_pos);
      const SaturatedResult<int64_t> tail_to_p =
          SaturatingSub(max_delay_a_to_p, pos_delays[ancestor_pos]);
      const SaturatedResult<int64_t> tail_to_u =
          SaturatingAdd(tail_to_p.result, delay_u);
      if (!tail_to_p.did_overflow && !tail_to_u.did_overflow &&
          tail_to_u.result <= clock_period_ps) {
        result.at(pos_nodes[ancestor_pos]).push_back(node);
      }
    }

    if (rem_users[u] > 0) {
      over_clock_ancestors[u] = std::move(u_over_clock);
      within_clock_delays[u] = std::move(u_within_clock);
    }

    // Reclaim predecessor state once all active users have consumed it.
    for (int32_t p : preds_of[u]) {
      if (--rem_users[p] == 0) {
        over_clock_ancestors[p].reset();
        absl::flat_hash_map<int32_t, int64_t>().swap(within_clock_delays[p]);
      }
    }
  }

  if (VLOG_IS_ON(4)) {
    VLOG(4) << absl::StrFormat(
        "Minimal timing constraints (clock period: %dps):", clock_period_ps);
    for (const ScheduleNode& schedule_node : graph.nodes()) {
      Node* node = schedule_node.node;
      VLOG(4) << absl::StrFormat("  %s: [%s]", node->GetName(),
                                 absl::StrJoin(result.at(node), ", "));
    }
  }
  return result;
}

std::vector<std::pair<StateRead*, Next*>> CollectStateReadBeforeWritePairs(
    const ScheduleGraph& graph) {
  std::vector<std::pair<StateRead*, Next*>> pairs;
  for (const ScheduleNode& schedule_node : graph.nodes()) {
    Node* node = schedule_node.node;
    if (!node->Is<StateRead>() || schedule_node.is_dead_after_synthesis) {
      continue;
    }
    StateRead* read = node->As<StateRead>();
    StateElement* state_element = read->state_element();
    Proc* proc = read->function_base()->AsProcOrDie();
    for (Next* next : proc->next_values(state_element)) {
      if (graph.GetScheduleNode(next).is_dead_after_synthesis) {
        continue;
      }
      if (ArePredicatesSyntacticallyNegated(read->predicate(),
                                            next->predicate())) {
        continue;
      }
      pairs.emplace_back(read, next);
    }
  }
  return pairs;
}

std::vector<std::pair<Node*, Node*>> CollectIOConstraintPairs(
    const ScheduleGraph& graph, const IOConstraint& constraint) {
  auto matches_channel_and_dir = [](Node* node, std::string_view channel_name,
                                    IODirection dir) -> bool {
    bool dir_matches = (node->Is<Send>() && dir == IODirection::kSend) ||
                       (node->Is<Receive>() && dir == IODirection::kReceive);
    return dir_matches &&
           node->As<ChannelNode>()->channel_name() == channel_name;
  };

  std::vector<Node*> sources;
  std::vector<Node*> targets;
  for (const ScheduleNode& schedule_node : graph.nodes()) {
    Node* node = schedule_node.node;
    if (matches_channel_and_dir(node, constraint.SourceChannel(),
                                constraint.SourceDirection())) {
      sources.push_back(node);
    }
    if (matches_channel_and_dir(node, constraint.TargetChannel(),
                                constraint.TargetDirection())) {
      targets.push_back(node);
    }
  }

  std::vector<std::pair<Node*, Node*>> pairs;
  pairs.reserve(sources.size() * targets.size());
  for (Node* source : sources) {
    for (Node* target : targets) {
      if (source == target) {
        continue;
      }
      pairs.emplace_back(source, target);
    }
  }
  return pairs;
}

absl::Status ScheduleDeadAfterSynthesisNodes(
    const ScheduleGraph& graph, std::optional<int64_t> initiation_interval,
    ScheduleCycleMap& cycle_map) {
  if (initiation_interval.value_or(0) <= 0 ||
      absl::c_none_of(graph.nodes(), [](const ScheduleNode& nd) {
        return nd.is_dead_after_synthesis && nd.node->Is<Next>();
      })) {
    VLOG(2) << "No initiation-interval or no dead-after-synthesis next nodes. "
               "Using simple post-operand scheduling for dead-after-synthesis "
               "nodes.";
    // Dead-after-synthesis nodes can be trivially placed after all of their
    // operands since we don't need to respect any particular II which is
    // the only constraint that could force them to be scheduled later.
    for (const ScheduleNode& schedule_node : graph.nodes()) {
      Node* node = schedule_node.node;
      if (IsUntimed(node) || !schedule_node.is_dead_after_synthesis) {
        continue;
      }
      auto to_cycle = [&](Node* operand) {
        CHECK(IsUntimed(operand) || cycle_map.contains(operand))
            << operand->ToString() << " not found for "
            << schedule_node.node->ToStringWithOperandTypes();
        return IsUntimed(operand) ? 0 : cycle_map.at(operand);
      };
      auto cmp = [&](Node* operand, Node* operand2) -> bool {
        return to_cycle(operand) < to_cycle(operand2);
      };
      absl::Span<Node* const> operands = schedule_node.node->operands();
      XLS_RET_CHECK(!cycle_map.contains(node))
          << "Node " << node << " already has a cycle assigned.";
      cycle_map[node] =
          operands.empty() ? 0 : to_cycle(*absl::c_max_element(operands, cmp));
      VLOG(3) << "  Dead after synth: " << node->ToString() << " at cycle "
              << cycle_map[node];
    }
    return absl::OkStatus();
  }
  VLOG(2)
      << "Using ASAP scheduler for dead-after-synthesis nodes to respect II of "
      << initiation_interval.value();
  class ZeroDelayEstimator : public DelayEstimator {
   public:
    using DelayEstimator::DelayEstimator;
    absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
      return 0;
    }
  };
  ZeroDelayEstimator zero_delay_estimator("dead_after_synthesis_delay");
  using NodeSchedulingConstraint =
      sched::ScheduleBounds::NodeSchedulingConstraint;
  using NodeDifferenceConstraint =
      NodeSchedulingConstraint::NodeDifferenceConstraint;
  std::vector<NodeSchedulingConstraint> constraints;
  constraints.reserve(graph.nodes().size());
  for (const auto& [node, cycle] : cycle_map) {
    constraints.emplace_back(NodeInCycleConstraint(node, cycle));
  }
  for (const ScheduleNode& schedule_node : graph.nodes()) {
    Node* node = schedule_node.node;
    if (!schedule_node.is_dead_after_synthesis || !node->Is<StateRead>()) {
      continue;
    }
    StateRead* read = node->As<StateRead>();
    for (Next* next : read->GetNextValues()) {
      constraints.emplace_back(NodeDifferenceConstraint{
          .anchor = read,
          .subject = next,
          .min_after = 0,
          .max_after = *initiation_interval - 1,
      });
    }
  }
  XLS_ASSIGN_OR_RETURN(
      sched::ScheduleBounds asap_sched,
      sched::ScheduleBounds::Create(graph, /*clock_period_ps=*/1,
                                    zero_delay_estimator, constraints));
  // This should not be possible to fail because by definition any non-synth
  // state read cannot be observable by normal IO so it must be free to be
  // placed as late as it wants.
  XLS_RETURN_IF_ERROR(asap_sched.PropagateBounds())
      << "Failed to find feasible schedule for dead-after-synthesis nodes.";
  for (const ScheduleNode& schedule_node : graph.nodes()) {
    Node* node = schedule_node.node;
    if (IsUntimed(node) || !schedule_node.is_dead_after_synthesis) {
      continue;
    }
    VLOG(3) << "  Dead after synth: " << node->ToString() << " at cycle "
            << asap_sched.lb(node);
    cycle_map[node] = asap_sched.lb(node);
  }
  return absl::OkStatus();
}

namespace {

std::string JoinListWithConjunction(absl::Span<const std::string> items,
                                    std::string_view conjunction) {
  if (items.size() <= 2) {
    return absl::StrJoin(items, absl::StrCat(" ", conjunction, " "));
  }
  return absl::StrCat(absl::StrJoin(items.subspan(0, items.size() - 1), ", "),
                      " ", conjunction, " ", items.back());
}

}  // namespace

std::optional<std::string> FormatInfeasibleIOEntry(
    const IOConstraint& constraint, std::optional<int64_t> relaxed_min_latency,
    std::optional<int64_t> relaxed_max_latency) {
  std::vector<std::string> latency_suggestions;
  if (relaxed_min_latency.has_value()) {
    latency_suggestions.push_back(
        absl::StrCat("minimum latency ≤ ", *relaxed_min_latency));
  }
  if (relaxed_max_latency.has_value()) {
    latency_suggestions.push_back(
        absl::StrCat("maximum latency ≥ ", *relaxed_max_latency));
  }
  if (latency_suggestions.empty()) {
    return std::nullopt;
  }
  return absl::StrCat(constraint.SourceChannel(), "→",
                      constraint.TargetChannel(), " with ",
                      absl::StrJoin(latency_suggestions, ", "));
}

absl::Status FormatInfeasibleScheduleError(
    std::string_view graph_name, absl::Span<const std::string> problems,
    absl::Span<const std::string> suggestions,
    absl::Span<const std::string> io_problems) {
  std::string formatted_io = absl::StrJoin(
      io_problems, ", ", [](std::string* out, const std::string& entry) {
        absl::StrAppend(out, "{", entry, "}");
      });
  if (!problems.empty() && !io_problems.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        graph_name, ": cannot satisfy the given I/O constraints or ",
        JoinListWithConjunction(problems, "or"), ". Try ",
        JoinListWithConjunction(suggestions, "and"),
        " and relaxing I/O constraints to: ", formatted_io));
  }
  if (!problems.empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat(graph_name, ": cannot achieve ",
                     JoinListWithConjunction(problems, "or"), ". Try ",
                     JoinListWithConjunction(suggestions, "and")));
  }
  if (!io_problems.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        graph_name,
        ": cannot satisfy the given I/O constraints. Would succeed with: ",
        formatted_io));
  }
  return absl::UnknownError(
      absl::StrCat("reason unknown for ", graph_name, "."));
}

}  // namespace xls
