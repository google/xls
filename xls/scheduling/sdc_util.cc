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

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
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

}  // namespace xls
