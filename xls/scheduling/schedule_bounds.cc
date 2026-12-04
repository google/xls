// Copyright 2020 The XLS Authors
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

#include "xls/scheduling/schedule_bounds.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "cppitertools/imap.hpp"
#include "xls/common/iterator_range.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/ir_annotator.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {
namespace sched {
namespace {

using NodeSchedulingConstraint = ScheduleBounds::NodeSchedulingConstraint;
using LastStageConstraint = NodeSchedulingConstraint::LastStageConstraint;
using NodeDifferenceConstraint =
    NodeSchedulingConstraint::NodeDifferenceConstraint;

// Clamps a minimum difference bound into [-max_ub, max_ub + 1]. Any difference
// <= -max_ub is vacuous on [0, max_ub], and any difference > max_ub is
// guaranteed infeasible on [0, max_ub] without risking int64_t overflow.
int64_t ClampMinAfter(int64_t min_after, int64_t max_ub) {
  return std::clamp(min_after, -max_ub,
                    SaturatingAdd(max_ub, int64_t{1}).result);
}

// Clamps a maximum difference bound into [-(max_ub + 1), max_ub]. Any
// difference >= max_ub is vacuous on [0, max_ub], and any difference < -max_ub
// is guaranteed infeasible on [0, max_ub] without risking int64_t overflow.
int64_t ClampMaxAfter(int64_t max_after, int64_t max_ub) {
  return std::clamp(max_after, SaturatingSub(-max_ub, int64_t{1}).result,
                    max_ub);
}

// Overflow-safe addition clamped to [-(max_ub + 1), max_ub + 1].
int64_t ClampedAdd(int64_t a, int64_t b, int64_t max_ub) {
  return std::clamp(SaturatingAdd(a, b).result,
                    SaturatingSub(-max_ub, int64_t{1}).result,
                    SaturatingAdd(max_ub, int64_t{1}).result);
}

// Overflow-safe subtraction clamped to [-(max_ub + 1), max_ub + 1].
int64_t ClampedSub(int64_t a, int64_t b, int64_t max_ub) {
  return std::clamp(SaturatingSub(a, b).result,
                    SaturatingSub(-max_ub, int64_t{1}).result,
                    SaturatingAdd(max_ub, int64_t{1}).result);
}

// Invokes `on_edge(read, next, clamped_max)` for each backedge in `graph` that
// has an effective worst-case throughput limit under `ii` and overrides.
template <typename Callback>
absl::Status ForEachBackedgeLimit(
    const ScheduleGraph& graph, std::optional<int64_t> ii,
    int64_t max_upper_bound,
    const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
        arc_worst_case_throughput,
    std::optional<int64_t> default_arc_worst_case_throughput,
    Callback&& on_edge) {
  XLS_RETURN_IF_ERROR(
      CheckAmbiguousArcWorstCaseThroughput(arc_worst_case_throughput));
  for (const ScheduleBackedge& backedge : graph.backedges()) {
    if (!backedge.distance.has_value() ||
        !std::holds_alternative<LessThanInitiationInterval>(
            *backedge.distance)) {
      return absl::UnimplementedError(
          "Unsupported backedge type in schedule bounds");
    }
    XLS_RET_CHECK(backedge.source->Is<Next>()) << backedge.source->ToString();
    XLS_RET_CHECK(backedge.destination->Is<StateRead>())
        << backedge.destination->ToString();
    Next* next = backedge.source->As<Next>();
    StateRead* read = backedge.destination->As<StateRead>();
    ResolvedThroughput resolved = GetResolvedThroughputLimit(
        next->label(), read->label(), arc_worst_case_throughput,
        default_arc_worst_case_throughput, ii);
    if (!resolved.limit.has_value()) {
      continue;
    }
    int64_t clamped_max = ClampMaxAfter(*resolved.limit - 1, max_upper_bound);
    on_edge(read, next, clamped_max);
  }
  return absl::OkStatus();
}

class ConstraintConverter {
 public:
  static absl::StatusOr<ConstraintConverter> Create(
      const ScheduleGraph& graph, std::optional<int64_t> ii,
      int64_t max_upper_bound,
      const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
          arc_worst_case_throughput,
      std::optional<int64_t> default_arc_worst_case_throughput) {
    ConstraintConverter converter(graph, ii, max_upper_bound,
                                  arc_worst_case_throughput,
                                  default_arc_worst_case_throughput);
    XLS_RETURN_IF_ERROR(converter.Init());
    return converter;
  }

  absl::Status AddConstraint(const SchedulingConstraint& constraint) {
    return std::visit([&](const auto& c) { return AddSpecificConstraint(c); },
                      constraint);
  }

  void AddNodeConstraint(const NodeSchedulingConstraint& constraint) {
    node_constraints_.push_back(constraint);
  }

  absl::Status AddSpecificConstraint(const NodeInCycleConstraint& nic) {
    XLS_RET_CHECK(graph_.contains(nic.GetNode()))
        << "NodeInCycleConstraint references node not in schedule graph: "
        << nic.GetNode()->ToString();
    node_constraints_.emplace_back(nic);
    return absl::OkStatus();
  }

  absl::Status AddSpecificConstraint(const DifferenceConstraint& dc) {
    XLS_RET_CHECK(graph_.contains(dc.GetA()))
        << "DifferenceConstraint references node not in schedule graph: "
        << dc.GetA()->ToString();
    XLS_RET_CHECK(graph_.contains(dc.GetB()))
        << "DifferenceConstraint references node not in schedule graph: "
        << dc.GetB()->ToString();
    // cycle(A) - cycle(B) <= max_difference.
    node_constraints_.emplace_back(NodeDifferenceConstraint{
        .anchor = dc.GetB(),
        .subject = dc.GetA(),
        .min_after = -max_upper_bound_,
        .max_after = ClampMaxAfter(dc.GetMaxDifference(), max_upper_bound_),
    });
    return absl::OkStatus();
  }

  absl::Status AddSpecificConstraint(const IOConstraint& io) {
    auto src_it = channel_nodes_by_name_.find(io.SourceChannel());
    auto tgt_it = channel_nodes_by_name_.find(io.TargetChannel());
    if (src_it == channel_nodes_by_name_.end() ||
        tgt_it == channel_nodes_by_name_.end()) {
      // Do not error if an IO constraint references channels with no
      // sends/receives in this graph (e.g., channels belonging to another proc
      // when scheduling single-proc graphs), matching
      // SDCSchedulingModel::AddIOConstraint.
      return absl::OkStatus();
    }
    auto node_matches_direction = [](ChannelNode* node,
                                     IODirection dir) -> bool {
      return (node->Is<Send>() && dir == IODirection::kSend) ||
             (node->Is<Receive>() && dir == IODirection::kReceive);
    };
    XLS_RET_CHECK_LE(io.MinimumLatency(), max_upper_bound_)
        << "Minimum latency is longer than the entire pipeline is allowed to "
           "be";
    if (io.MaximumLatency() > max_upper_bound_) {
      LOG(WARNING) << "Lowering maximum latency to " << max_upper_bound_
                   << " for " << io;
    }
    // Clamp unbounded/extreme latencies to [0, max_upper_bound_] equivalents so
    // bound arithmetic stays overflow-free while preserving exact feasibility.
    const int64_t min_after =
        ClampMinAfter(io.MinimumLatency(), max_upper_bound_);
    const int64_t max_after =
        ClampMaxAfter(io.MaximumLatency(), max_upper_bound_);
    for (ChannelNode* source : src_it->second) {
      if (!node_matches_direction(source, io.SourceDirection())) {
        continue;
      }
      for (ChannelNode* target : tgt_it->second) {
        if (!node_matches_direction(target, io.TargetDirection())) {
          continue;
        }
        // A channel node cannot constrain its own latency.
        if (source == target) {
          continue;
        }
        node_constraints_.emplace_back(NodeDifferenceConstraint{
            .anchor = source,
            .subject = target,
            .min_after = min_after,
            .max_after = max_after,
        });
      }
    }
    return absl::OkStatus();
  }

  absl::Status AddSpecificConstraint(
      const RecvsFirstSendsLastConstraint& rfsl) {
    for (const ScheduleNode& sn : graph_.nodes()) {
      if (sn.node->Is<Receive>()) {
        node_constraints_.emplace_back(NodeInCycleConstraint{sn.node, 0});
      } else if (sn.node->Is<Send>()) {
        node_constraints_.emplace_back(LastStageConstraint{sn.node});
      }
    }
    return absl::OkStatus();
  }

  absl::Status AddSpecificConstraint(const SendThenRecvConstraint& strc) {
    XLS_RET_CHECK_GE(strc.MinimumLatency(), 0);
    if (strc.MinimumLatency() == 0) {
      return absl::OkStatus();
    }
    const int64_t min_after =
        ClampMinAfter(strc.MinimumLatency(), max_upper_bound_);
    for (const auto& [send, recv] : CollectSendThenRecvPairs(graph_)) {
      node_constraints_.emplace_back(NodeDifferenceConstraint{
          .anchor = send,
          .subject = recv,
          .min_after = min_after,
          .max_after = max_upper_bound_,
      });
    }
    return absl::OkStatus();
  }

  absl::Status AddSpecificConstraint(const BackedgeConstraint& /*other*/) {
    if (backedge_constraint_added_) {
      return absl::OkStatus();
    }
    backedge_constraint_added_ = true;
    return ForEachBackedgeLimit(
        graph_, ii_, max_upper_bound_, arc_worst_case_throughput_,
        default_arc_worst_case_throughput_,
        [&](StateRead* read, Next* next, int64_t clamped_max) {
          RecordStateEdge(read, next).backedge_max_after = clamped_max;
        });
  }

  absl::Status AddSpecificConstraint(const SameChannelConstraint& other) {
    XLS_RET_CHECK_GE(other.MinimumLatency(), 0);
    if (other.MinimumLatency() == 0) {
      return absl::OkStatus();
    }
    const int64_t min_after =
        ClampMinAfter(other.MinimumLatency(), max_upper_bound_);

    XLS_ASSIGN_OR_RETURN(std::vector<SameChannelPair> pairs,
                         CollectSameChannelPairs(graph_));
    for (const SameChannelPair& pair : pairs) {
      node_constraints_.emplace_back(NodeDifferenceConstraint{
          .anchor = pair.predecessor,
          .subject = pair.successor,
          .min_after = min_after,
          .max_after = max_upper_bound_,
      });
    }
    return absl::OkStatus();
  }

  absl::StatusOr<std::vector<NodeSchedulingConstraint>> Finalize() && {
    if (ii_.has_value()) {
      // Match SDCSchedulingModel::SetWorstCaseThroughput and
      // PipelineSchedule::Verify, which enforce initiation-interval backedges
      // whenever an explicit worst_case_throughput is set even if
      // BackedgeConstraint was cleared from options.constraints().
      XLS_RETURN_IF_ERROR(AddSpecificConstraint(BackedgeConstraint()));
    }
    for (const auto& [read, next] : state_edge_order_) {
      const StateEdgeInfo& info = state_edges_.at({read, next});
      node_constraints_.emplace_back(NodeDifferenceConstraint{
          .anchor = read,
          .subject = next,
          .min_after = info.needs_rbw ? 0 : -max_upper_bound_,
          .max_after = info.backedge_max_after.value_or(max_upper_bound_),
      });
    }
    return std::move(node_constraints_);
  }

 private:
  struct StateEdgeInfo {
    bool needs_rbw = false;
    std::optional<int64_t> backedge_max_after;
  };

  ConstraintConverter(
      const ScheduleGraph& graph, std::optional<int64_t> ii,
      int64_t max_upper_bound,
      const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
          arc_worst_case_throughput,
      std::optional<int64_t> default_arc_worst_case_throughput)
      : graph_(graph),
        ii_(ii),
        max_upper_bound_(max_upper_bound),
        arc_worst_case_throughput_(arc_worst_case_throughput),
        default_arc_worst_case_throughput_(default_arc_worst_case_throughput) {
    node_constraints_.reserve(graph_.nodes().size());
  }

  StateEdgeInfo& RecordStateEdge(Node* read, Node* next) {
    auto [it, inserted] = state_edges_.try_emplace({read, next});
    if (inserted) {
      state_edge_order_.emplace_back(read, next);
    }
    return it->second;
  }

  absl::Status Init() {
    for (const ScheduleNode& sched_node : graph_.nodes()) {
      Node* node = sched_node.node;
      if (node->Is<Send>() || node->Is<Receive>()) {
        ChannelNode* channel_node = node->As<ChannelNode>();
        channel_nodes_by_name_[channel_node->channel_name()].push_back(
            channel_node);
      }
      if (!node->Is<StateRead>()) {
        continue;
      }
      StateRead* read = node->As<StateRead>();
      Proc* proc = read->function_base()->AsProcOrDie();
      // Unconditionally enforce state read-before-write for all state elements
      // (including dead-after-synthesis ones, matching PipelineSchedule::Verify
      // and SDCSchedulingModel::ScheduleDeadAfterSynthesisNodes), skipping
      // pairs whose predicates are syntactically negated.
      for (Next* next : proc->next_values(read->state_element())) {
        if (!graph_.contains(next)) {
          continue;
        }
        if (ArePredicatesSyntacticallyNegated(read->predicate(),
                                              next->predicate())) {
          continue;
        }
        RecordStateEdge(read, next).needs_rbw = true;
      }
    }
    return absl::OkStatus();
  }

  const ScheduleGraph& graph_;
  std::optional<int64_t> ii_;
  int64_t max_upper_bound_;
  const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
      arc_worst_case_throughput_;
  std::optional<int64_t> default_arc_worst_case_throughput_;

  std::vector<NodeSchedulingConstraint> node_constraints_;
  absl::flat_hash_map<std::string, std::vector<ChannelNode*>>
      channel_nodes_by_name_;
  std::vector<std::pair<Node*, Node*>> state_edge_order_;
  absl::flat_hash_map<std::pair<Node*, Node*>, StateEdgeInfo> state_edges_;
  bool backedge_constraint_added_ = false;
};

}  // namespace

/* static */ absl::StatusOr<std::vector<NodeSchedulingConstraint>>
ScheduleBounds::ConvertSchedulingConstraints(
    const ScheduleGraph& graph,
    absl::Span<const SchedulingConstraint> constraints,
    std::optional<int64_t> ii, int64_t max_upper_bound,
    const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
        arc_worst_case_throughput,
    std::optional<int64_t> default_arc_worst_case_throughput) {
  XLS_ASSIGN_OR_RETURN(
      ConstraintConverter converter,
      ConstraintConverter::Create(graph, ii, max_upper_bound,
                                  arc_worst_case_throughput,
                                  default_arc_worst_case_throughput));
  VLOG(2) << "For entity: " << graph.name();
  VLOG(2) << "  Max upper bound: " << max_upper_bound;
  VLOG(2) << "  Converting constraints: ["
          << absl::StrJoin(constraints, ", ",
                           [](std::string* out, const SchedulingConstraint& c) {
                             std::ostringstream ss;
                             std::visit([&](const auto& var) { ss << var; }, c);
                             absl::StrAppend(out, ss.str());
                           })
          << "]";
  for (const SchedulingConstraint& constraint : constraints) {
    XLS_RETURN_IF_ERROR(converter.AddConstraint(constraint))
        << "Could not add constraint for " << graph.name();
  }
  for (const ScheduleNode& node : graph.nodes()) {
    if (node.node->Is<MinDelay>()) {
      Node* operand = node.node->operand(0);
      // Match SDCSchedulingModel::AddAllDefUseConstraints for unused
      // dead-after-synthesis MinDelay nodes (which PipelineSchedule::Verify
      // does not check since they have no users), while keeping constraints
      // when the MinDelay has users (e.g. Assert, Trace, Cover) so ASAP/Random
      // schedules satisfy PipelineSchedule::Verify.
      if (graph.GetScheduleNode(operand).is_dead_after_synthesis &&
          node.node->users().empty()) {
        continue;
      }
      converter.AddNodeConstraint(
          NodeSchedulingConstraint(NodeDifferenceConstraint{
              .anchor = operand,
              .subject = node.node,
              .min_after = ClampMinAfter(node.node->As<MinDelay>()->delay(),
                                         max_upper_bound),
              .max_after = max_upper_bound,
          }));
    }
  }
  XLS_ASSIGN_OR_RETURN(std::vector<NodeSchedulingConstraint> node_constraints,
                       std::move(converter).Finalize());
  VLOG(2) << "  Node constraints are: ["
          << absl::StrJoin(node_constraints, ", ") << "]";
  return node_constraints;
}

/* static */ absl::StatusOr<std::vector<NodeSchedulingConstraint>>
ScheduleBounds::ConvertBackedgeConstraints(
    const ScheduleGraph& graph, std::optional<int64_t> ii,
    int64_t max_upper_bound,
    const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
        arc_worst_case_throughput,
    std::optional<int64_t> default_arc_worst_case_throughput) {
  std::vector<NodeSchedulingConstraint> constraints;
  constraints.reserve(graph.backedges().size());
  XLS_RETURN_IF_ERROR(ForEachBackedgeLimit(
      graph, ii, max_upper_bound, arc_worst_case_throughput,
      default_arc_worst_case_throughput,
      [&](StateRead* read, Next* next, int64_t clamped_max) {
        constraints.emplace_back(NodeDifferenceConstraint{
            .anchor = read,
            .subject = next,
            .min_after = -max_upper_bound,
            .max_after = clamped_max,
        });
      }));
  return constraints;
}

/* static */ absl::StatusOr<ScheduleBounds> ScheduleBounds::Create(
    ScheduleGraph graph, int64_t clock_period_ps,
    const DelayEstimator& delay_estimator, std::optional<int64_t> ii,
    absl::Span<const SchedulingConstraint> constraints, int64_t max_upper_bound,
    const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
        arc_worst_case_throughput,
    std::optional<int64_t> default_arc_worst_case_throughput) {
  XLS_ASSIGN_OR_RETURN(
      std::vector<NodeSchedulingConstraint> node_constraints,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, constraints, ii, max_upper_bound, arc_worst_case_throughput,
          default_arc_worst_case_throughput));
  return ScheduleBounds::Create(std::move(graph), clock_period_ps,
                                delay_estimator, std::move(node_constraints),
                                max_upper_bound);
}

/* static */ absl::StatusOr<ScheduleBounds> ScheduleBounds::Create(
    ScheduleGraph graph, int64_t clock_period_ps,
    const DelayEstimator& delay_estimator,
    absl::Span<NodeSchedulingConstraint const> constraints,
    int64_t max_upper_bound) {
  absl::flat_hash_map<Node*, std::vector<NodeSchedulingConstraint>>
      constraints_by_subject_lower_bound;
  absl::flat_hash_map<Node*, std::vector<NodeSchedulingConstraint>>
      constraints_by_subject_upper_bound;
  for (const NodeSchedulingConstraint& constraint : constraints) {
    NodeSchedulingConstraint lower = constraint.is_lower_bound_constraint()
                                         ? constraint
                                         : constraint.Reverse(max_upper_bound);
    NodeSchedulingConstraint upper = constraint.is_lower_bound_constraint()
                                         ? constraint.Reverse(max_upper_bound)
                                         : constraint;
    constraints_by_subject_lower_bound[lower.subject()].emplace_back(lower);
    constraints_by_subject_upper_bound[upper.subject()].emplace_back(upper);
  }
  return ScheduleBounds(std::move(graph), clock_period_ps, delay_estimator,
                        std::move(constraints_by_subject_lower_bound),
                        std::move(constraints_by_subject_upper_bound),
                        max_upper_bound);
}

void ScheduleBounds::Reset() {
  max_lower_bound_ = 0;
  max_before_upper_bound_ = 0;
  bounds_.clear();
  for (const ScheduleNode& sn : graph_.nodes()) {
    bounds_[sn.node] = {.after_min = 0, .before_max = 0};
  }
}

absl::Status ScheduleBounds::TightenLastStage(int64_t last_stage) {
  for (const ScheduleNode& sn : graph_.nodes()) {
    XLS_RETURN_IF_ERROR(TightenNodeUb(sn.node, last_stage));
  }
  for (const ScheduleNode& sn : graph_.nodes()) {
    auto it = constraints_by_subject_lower_bound_.find(sn.node);
    if (it == constraints_by_subject_lower_bound_.end()) {
      continue;
    }
    for (const NodeSchedulingConstraint& constraint : it->second) {
      if (constraint.Is<LastStageConstraint>()) {
        XLS_RETURN_IF_ERROR(TightenNodeLb(sn.node, last_stage));
      }
    }
  }
  return absl::OkStatus();
}

std::string ScheduleBounds::ToString() const {
  std::string out = "Bounds:\n";
  for (const ScheduleNode& sn : graph_.nodes()) {
    if (bounds_.contains(sn.node)) {
      absl::StrAppendFormat(&out, "  %s : [%d, %d]\n", sn.node->GetName(),
                            lb(sn.node), ub(sn.node));
    }
  }
  return out;
}

absl::StatusOr<int64_t> ScheduleBounds::GetDelay(Node* node) const {
  // Treat untimed nodes and nodes that will be dead after synthesis as having a
  // delay of 0.
  if (IsUntimed(node) || graph_.GetScheduleNode(node).is_dead_after_synthesis) {
    return 0;
  }
  return delay_estimator_->GetOperationDelayInPs(node);
}

namespace {
struct CycleInfo {
  // Upper or lower bound depending on the context.
  int64_t bound;
  int64_t in_cycle_delay;
  // First node in the current cycle along the critical in-cycle combinational
  // path reaching this node.
  Node* delay_origin;
};
struct BoundPropagationResult {
  bool changed = false;
  int64_t max_bound = 0;
  Node* max_bound_node = nullptr;
};
enum class BoundType { kLower, kUpper };

absl::Status TightenBound(int64_t& bound, int64_t value) {
  XLS_RET_CHECK_LE(bound, value)
      << "Bound " << bound << " is already greater than " << value;
  bound = value;
  return absl::OkStatus();
}

// Returns true if the functional parent-justification graph contains a cycle.
// Because every `parents[v] = u` edge is written only when `v`'s bound strictly
// increases via an unconditionally valid difference inequality from `u`, any
// cycle in `parents` proves a strictly positive constraint cycle (infeasible).
bool HasParentCycle(const absl::flat_hash_map<Node*, Node*>& parents) {
  enum class VisitState : uint8_t {
    kUnvisited = 0,
    kOnCurrentPath,
    kVerifiedAcyclic,
  };
  absl::flat_hash_map<Node*, VisitState> state;
  state.reserve(parents.size());
  for (const auto& [start, _] : parents) {
    if (state[start] != VisitState::kUnvisited) {
      continue;
    }
    Node* cur = start;
    while (cur != nullptr) {
      VisitState& cur_state = state[cur];
      if (cur_state == VisitState::kOnCurrentPath) {
        return true;
      }
      if (cur_state == VisitState::kVerifiedAcyclic) {
        break;
      }
      cur_state = VisitState::kOnCurrentPath;
      auto it = parents.find(cur);
      cur = (it == parents.end()) ? nullptr : it->second;
    }
    cur = start;
    while (cur != nullptr) {
      VisitState& cur_state = state[cur];
      if (cur_state == VisitState::kVerifiedAcyclic) {
        break;
      }
      cur_state = VisitState::kVerifiedAcyclic;
      auto it = parents.find(cur);
      cur = (it == parents.end()) ? nullptr : it->second;
    }
  }
  return false;
}

template <BoundType kBoundType>
absl::StatusOr<BoundPropagationResult> PropagateGenericBounds(
    /*in-out*/ absl::flat_hash_map<Node*, ScheduleBounds::NodeBound>& bounds,
    /*in-out*/ absl::flat_hash_map<Node*, Node*>* parents,
    const ScheduleGraph& graph,
    const absl::flat_hash_map<Node*, std::vector<NodeSchedulingConstraint>>&
        constraints_by_subject,
    int64_t clock_period_ps, const DelayEstimator& delay_estimator,
    int64_t max_upper_bound) {
  VLOG(4) << "PropagateInternalBounds()";
  auto get_delay = [&](const ScheduleNode& node) -> absl::StatusOr<int64_t> {
    if (IsUntimed(node.node) || node.is_dead_after_synthesis) {
      return 0;
    }
    return delay_estimator.GetOperationDelayInPs(node.node);
  };
  auto set_parent = [&](Node* node, Node* parent) {
    if (parents != nullptr) {
      (*parents)[node] = parent;
    }
  };
  auto cur_bound = [&](const auto& node) -> int64_t& {
    Node* real_node;
    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(node)>,
                                 ScheduleNode>) {
      real_node = node.node;
    } else {
      static_assert(std::is_same_v<std::remove_cvref_t<decltype(node)>, Node*>);
      real_node = node;
    }
    ScheduleBounds::NodeBound& bound = bounds.at(real_node);
    if constexpr (kBoundType == BoundType::kLower) {
      return bound.after_min;
    } else {
      return bound.before_max;
    }
  };
  auto predecessors = [&](const ScheduleNode& node) {
    auto to_schedule_node = [&](Node* n) -> const ScheduleNode& {
      return graph.GetScheduleNode(n);
    };
    if constexpr (kBoundType == BoundType::kLower) {
      return iter::imap(to_schedule_node, node.predecessors);
    } else {
      return iter::imap(to_schedule_node, node.successors);
    }
  };
  auto nodes = [&]() {
    if constexpr (kBoundType == BoundType::kLower) {
      return xabsl::make_range(graph.nodes().begin(), graph.nodes().end());
    } else {
      return xabsl::make_range(graph.nodes().rbegin(), graph.nodes().rend());
    }
  }();
  bool changed = false;
  // The delay in picoseconds from the beginning of a cycle to the start of
  // the node, and the cycle-boundary node where that combinational path began.
  absl::flat_hash_map<Node*, int64_t> in_cycle_delay;
  in_cycle_delay.reserve(graph.nodes().size());
  absl::flat_hash_map<Node*, Node*> delay_origin;
  delay_origin.reserve(graph.nodes().size());

  int64_t max_bound = 0;
  Node* max_bound_node = nullptr;
  auto add_bound = [&](Node* node, int64_t bound) {
    if (max_bound_node == nullptr || bound > max_bound) {
      max_bound = bound;
      max_bound_node = node;
    }
  };

  // Compute the bound of each node based on the bounds of its predecessors
  // (or successors for upper bounds).
  auto cycle_by_operands =
      [&](const ScheduleNode& node) -> absl::StatusOr<CycleInfo> {
    int64_t node_in_cycle_delay = 0;
    Node* origin_node = node.node;
    int64_t& node_cb = cur_bound(node);
    for (const ScheduleNode& operand : predecessors(node)) {
      int64_t operand_cb = cur_bound(operand);
      if (operand_cb < node_cb) {
        continue;
      }
      XLS_ASSIGN_OR_RETURN(int64_t operand_delay, get_delay(operand));
      if (operand_cb > node_cb) {
        VLOG(4) << absl::StreamFormat(
            "    tightened bound to %d because of operand %s", operand_cb,
            operand.node->GetName());
        XLS_RETURN_IF_ERROR(TightenBound(node_cb, operand_cb));
        set_parent(node.node, operand.node);
        changed = true;
        node_in_cycle_delay = in_cycle_delay.at(operand.node) + operand_delay;
        origin_node = delay_origin.at(operand.node);
        continue;
      }
      int64_t candidate_delay = in_cycle_delay.at(operand.node) + operand_delay;
      if (candidate_delay > node_in_cycle_delay) {
        node_in_cycle_delay = candidate_delay;
        origin_node = delay_origin.at(operand.node);
      }
    }
    XLS_ASSIGN_OR_RETURN(int64_t node_delay, get_delay(node));
    if (node_delay > clock_period_ps) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Node %s has a greater delay (%dps) than the clock period (%dps)",
          node.node->GetName(), node_delay, clock_period_ps));
    }
    if (node_in_cycle_delay + node_delay > clock_period_ps) {
      // Node does not fit in this cycle. Move to next cycle.
      int64_t next_cycle = ClampedAdd(node_cb, 1, max_upper_bound);
      VLOG(4) << "    overflows clock period, tightened bound to "
              << next_cycle;
      if (next_cycle > node_cb) {
        XLS_RETURN_IF_ERROR(TightenBound(node_cb, next_cycle));
        set_parent(node.node, origin_node);
        changed = true;
      }
      node_in_cycle_delay = 0;
      origin_node = node.node;
    }
    add_bound(node.node, node_cb);
    return CycleInfo{.bound = node_cb,
                     .in_cycle_delay = node_in_cycle_delay,
                     .delay_origin = origin_node};
  };

  for (const ScheduleNode& node : nodes) {
    int64_t& node_in_cycle_delay = in_cycle_delay[node.node];
    VLOG(4) << absl::StreamFormat("  %s : original bound=%d",
                                  node.node->GetName(), cur_bound(node));
    XLS_ASSIGN_OR_RETURN(CycleInfo cycle_info, cycle_by_operands(node));
    node_in_cycle_delay = cycle_info.in_cycle_delay;
    delay_origin[node.node] = cycle_info.delay_origin;
    int64_t& node_cb = cur_bound(node);
    if (auto it = constraints_by_subject.find(node.node);
        it != constraints_by_subject.end()) {
      for (const NodeSchedulingConstraint& constraint : it->second) {
        if (constraint.Is<LastStageConstraint>()) {
          // Handled later in PropagateGenericConstraints.
        } else if (constraint.Is<NodeInCycleConstraint>()) {
          auto nicc = constraint.As<NodeInCycleConstraint>();
          XLS_RET_CHECK_GE(nicc.GetCycle(), node_cb).SetNoLogging()
              << "Constraint "
              << (kBoundType == BoundType::kLower
                      ? constraint
                      : constraint.Reverse(max_upper_bound))
              << " is not compatible with " << node.node->ToString()
              << " due to delay requiring "
              << (kBoundType == BoundType::kLower ? "a later" : "an earlier")
              << " cycle ("
              << (kBoundType == BoundType::kLower ? node_cb
                                                  : max_upper_bound - node_cb)
              << ") than constraint";
          if (nicc.GetCycle() > node_cb) {
            node_in_cycle_delay = 0;
            delay_origin[node.node] = node.node;
            XLS_RETURN_IF_ERROR(TightenBound(node_cb, nicc.GetCycle()));
            set_parent(node.node, nullptr);
            changed = true;
          }
        } else {
          XLS_RET_CHECK(constraint.Is<NodeDifferenceConstraint>());
          auto ndc = constraint.As<NodeDifferenceConstraint>();
          int64_t required =
              ClampedAdd(cur_bound(ndc.anchor), ndc.min_after, max_upper_bound);
          if (required > node_cb) {
            XLS_RETURN_IF_ERROR(TightenBound(node_cb, required));
            set_parent(node.node, ndc.anchor);
            node_in_cycle_delay = 0;
            delay_origin[node.node] = node.node;
            changed = true;
          }
        }
      }
    }
    add_bound(node.node, node_cb);
  }
  return BoundPropagationResult{
      .changed = changed,
      .max_bound = max_bound,
      .max_bound_node = max_bound_node,
  };
}

template <BoundType kBoundType>
absl::StatusOr<bool> PropagateGenericConstraints(
    /*in-out*/ absl::flat_hash_map<Node*, ScheduleBounds::NodeBound>& bounds,
    /*in-out*/ absl::flat_hash_map<Node*, Node*>* parents,
    const ScheduleGraph& graph,
    const absl::flat_hash_map<Node*, std::vector<NodeSchedulingConstraint>>&
        constraints_by_subject,
    int64_t max_found_bound, Node* max_bound_node, int64_t max_upper_bound) {
  VLOG(4) << "PropagateGenericConstraints()";
  auto set_parent = [&](Node* node, Node* parent) {
    if (parents != nullptr) {
      (*parents)[node] = parent;
    }
  };
  auto cur_bound = [&](const auto& node) -> int64_t& {
    Node* real_node;
    if constexpr (std::is_same_v<std::remove_cvref_t<decltype(node)>,
                                 ScheduleNode>) {
      real_node = node.node;
    } else {
      static_assert(std::is_same_v<std::remove_cvref_t<decltype(node)>, Node*>);
      real_node = node;
    }
    ScheduleBounds::NodeBound& bound = bounds.at(real_node);
    if constexpr (kBoundType == BoundType::kLower) {
      return bound.after_min;
    } else {
      return bound.before_max;
    }
  };
  auto nodes = [&]() {
    if constexpr (kBoundType == BoundType::kLower) {
      return xabsl::make_range(graph.nodes().begin(), graph.nodes().end());
    } else {
      return xabsl::make_range(graph.nodes().rbegin(), graph.nodes().rend());
    }
  }();
  bool changed = false;
  std::vector<LastStageConstraint> last_stage_constraints;
  for (const ScheduleNode& sn : nodes) {
    auto it = constraints_by_subject.find(sn.node);
    if (it == constraints_by_subject.end()) {
      continue;
    }
    for (const NodeSchedulingConstraint& constraint : it->second) {
      if (constraint.Is<LastStageConstraint>()) {
        int64_t& subject = cur_bound(sn);
        if constexpr (kBoundType == BoundType::kLower) {
          int64_t last_stage = max_found_bound;
          if (last_stage > subject) {
            changed = true;
            XLS_RETURN_IF_ERROR(TightenBound(subject, last_stage));
            set_parent(sn.node, max_bound_node);
          }
        } else {
          last_stage_constraints.push_back(
              constraint.As<LastStageConstraint>());
        }
      } else if (constraint.Is<NodeDifferenceConstraint>()) {
        auto ndc = constraint.As<NodeDifferenceConstraint>();
        int64_t& anchor = cur_bound(ndc.anchor);
        int64_t& subject = cur_bound(ndc.subject);
        // Pull anchor forward so subject - anchor <= max_after.
        int64_t min_anchor =
            ClampedSub(subject, ndc.max_after, max_upper_bound);
        if (min_anchor > anchor) {
          changed = true;
          XLS_RETURN_IF_ERROR(TightenBound(anchor, min_anchor));
          set_parent(ndc.anchor, ndc.subject);
        }
        // Push subject forward so subject - anchor >= min_after.
        int64_t min_subject =
            ClampedAdd(anchor, ndc.min_after, max_upper_bound);
        if (min_subject > subject) {
          changed = true;
          XLS_RETURN_IF_ERROR(TightenBound(subject, min_subject));
          set_parent(ndc.subject, ndc.anchor);
        }
      } else {
        XLS_RET_CHECK(constraint.Is<NodeInCycleConstraint>()) << constraint;
      }
    }
  }
  if constexpr (kBoundType == BoundType::kUpper) {
    if (!last_stage_constraints.empty()) {
      int64_t earliest_bound = 0;
      Node* earliest_node = nullptr;
      for (const auto& constraint : last_stage_constraints) {
        int64_t cb = cur_bound(constraint.node);
        if (earliest_node == nullptr || cb > earliest_bound) {
          earliest_bound = cb;
          earliest_node = constraint.node;
        }
      }
      for (const ScheduleNode& node : graph.nodes()) {
        int64_t& bound = cur_bound(node);
        if (earliest_bound > bound) {
          changed = true;
          XLS_RETURN_IF_ERROR(TightenBound(bound, earliest_bound));
          set_parent(node.node, earliest_node);
        }
      }
    }
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> ScheduleBounds::PropagateLowerBounds(
    absl::flat_hash_map<Node*, Node*>& parents) {
  VLOG(4) << "PropagateLowerBounds()";
  XLS_ASSIGN_OR_RETURN(
      BoundPropagationResult push1,
      PropagateGenericBounds<BoundType::kLower>(
          bounds_, &parents, graph_, constraints_by_subject_lower_bound_,
          clock_period_ps_, *delay_estimator_, max_upper_bound_));
  XLS_ASSIGN_OR_RETURN(
      bool changed_pull,
      PropagateGenericConstraints<BoundType::kLower>(
          bounds_, &parents, graph_, constraints_by_subject_lower_bound_,
          /*max_found_bound=*/push1.max_bound, push1.max_bound_node,
          max_upper_bound_));
  XLS_ASSIGN_OR_RETURN(
      BoundPropagationResult push2,
      PropagateGenericBounds<BoundType::kLower>(
          bounds_, &parents, graph_, constraints_by_subject_lower_bound_,
          clock_period_ps_, *delay_estimator_, max_upper_bound_));
  max_lower_bound_ = push2.max_bound;
  return push1.changed || changed_pull || push2.changed;
}

absl::StatusOr<bool> ScheduleBounds::PropagateUpperBounds() {
  VLOG(4) << "PropagateUpperBounds()";
  XLS_ASSIGN_OR_RETURN(
      BoundPropagationResult push1,
      PropagateGenericBounds<BoundType::kUpper>(
          bounds_, /*parents=*/nullptr, graph_,
          constraints_by_subject_upper_bound_, clock_period_ps_,
          *delay_estimator_, max_upper_bound_));
  XLS_ASSIGN_OR_RETURN(bool changed_pull,
                       PropagateGenericConstraints<BoundType::kUpper>(
                           bounds_, /*parents=*/nullptr, graph_,
                           constraints_by_subject_upper_bound_,
                           /*max_found_bound=*/push1.max_bound,
                           push1.max_bound_node, max_upper_bound_));
  XLS_ASSIGN_OR_RETURN(
      BoundPropagationResult push2,
      PropagateGenericBounds<BoundType::kUpper>(
          bounds_, /*parents=*/nullptr, graph_,
          constraints_by_subject_upper_bound_, clock_period_ps_,
          *delay_estimator_, max_upper_bound_));
  max_before_upper_bound_ = push2.max_bound;
  return push1.changed || changed_pull || push2.changed;
}

absl::Status ScheduleBounds::PropagateBounds() {
  // Each iteration resolves arbitrary-length DAG delay chains plus at least one
  // explicit constraint edge, so any feasible constraint graph converges within
  // (# constrained nodes + virtual last-stage node) iterations plus a final
  // pass to confirm stability (Bellman-Ford bound). This bound alone
  // guarantees termination; the positive-cycle check below only lets
  // infeasible constraint sets fail before reaching it.
  absl::flat_hash_set<Node*> constrained_nodes;
  bool has_last_stage_constraint = false;
  for (const auto& [subject, constraints] :
       constraints_by_subject_lower_bound_) {
    constrained_nodes.insert(subject);
    for (const NodeSchedulingConstraint& constraint : constraints) {
      if (constraint.Is<NodeDifferenceConstraint>()) {
        constrained_nodes.insert(
            constraint.As<NodeDifferenceConstraint>().anchor);
      } else if (constraint.Is<LastStageConstraint>()) {
        has_last_stage_constraint = true;
      }
    }
  }
  const int64_t iteration_limit =
      static_cast<int64_t>(constrained_nodes.size()) +
      (has_last_stage_constraint ? 1 : 0) + 2;

  // Justification ("parent") graph for the lower bounds: whenever a node's
  // lower bound is strictly tightened, `lb_parents[node]` records the node
  // whose bound forced it (an operand, the start of an over-long combinational
  // path, the anchor or subject of a difference constraint, or the node that
  // defines the last stage), or nullptr if the bound came from a fixed cycle.
  // Each edge stands for a difference inequality `cycle(node) >= cycle(parent)
  // + w` (w >= 0) that every schedule must satisfy.
  //
  // As with Bellman-Ford's predecessor map, only the latest justification for
  // each node is kept, so this is a functional graph (out-degree <= 1).
  // Overwriting an entry can delay detection of an infeasible cycle but never
  // reports a false one: summing the inequalities around a cycle of parents,
  // using the bounds from just before the most recent tightening on the cycle,
  // shows that the cycle's weights sum to a strictly positive value, so the
  // constraints are unsatisfiable. A missed cycle is still caught when
  // `iteration_limit` is reached, so termination never depends on this check.
  //
  // Upper bounds propagate the same constraints in reverse, so any positive
  // cycle also keeps raising the lower bounds; tracking the lower bounds alone
  // is enough.
  absl::flat_hash_map<Node*, Node*> lb_parents;
  bool stable = false;
  bool cycle_detected = false;
  int64_t iterations_run = 0;
  while (iterations_run < iteration_limit) {
    VLOG(2) << "  Doing propagate bounds iteration: " << iterations_run;
    ++iterations_run;
    XLS_ASSIGN_OR_RETURN(bool changed_lb, PropagateLowerBounds(lb_parents));
    XLS_ASSIGN_OR_RETURN(bool changed_ub, PropagateUpperBounds());
    if (!changed_lb && !changed_ub) {
      stable = true;
      break;
    }
    XLS_RETURN_IF_ERROR(CheckBasicBounds());
    if (HasParentCycle(lb_parents)) {
      VLOG(2) << "  Detected positive constraint cycle on iteration "
              << iterations_run;
      cycle_detected = true;
      break;
    }
  }
  XLS_RETURN_IF_ERROR(CheckConstraints(iterations_run, stable, cycle_detected));
  return absl::OkStatus();
}

absl::Status ScheduleBounds::CheckBasicBounds() {
  for (const ScheduleNode& sn : graph_.nodes()) {
    Node* node = sn.node;
    const NodeBound& bounds = bounds_.at(node);
    if (bounds.after_min > max_upper_bound_) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Lower bound (%d) of %s is greater than maximum pipeline length of "
          "%d",
          bounds.after_min, node->ToString(), max_upper_bound_));
    }
    if (bounds.before_max > max_upper_bound_) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Upper bound (%d) of %s is less than 0 (maximum allowable pipeline "
          "length %d)",
          max_upper_bound_ - bounds.before_max, node->ToString(),
          max_upper_bound_));
    }
    if (bounds.after_min > max_upper_bound_ - bounds.before_max) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Upper bound (%d) of %s is less than lower bound (%d)",
          max_upper_bound_ - bounds.before_max, node->ToString(),
          bounds.after_min));
    }
  }
  return absl::OkStatus();
}

absl::Status ScheduleBounds::CheckConstraints(int64_t iterations_run,
                                              bool stabilized,
                                              bool cycle_detected) {
  auto main_result = [&]() -> absl::Status {
    if (graph_.nodes().empty()) {
      return absl::OkStatus();
    }
    int64_t before_max_last_stage_num = std::numeric_limits<int64_t>::max();
    for (const ScheduleNode& sn : graph_.nodes()) {
      before_max_last_stage_num =
          std::min(before_max_last_stage_num, bounds_.at(sn.node).before_max);
    }
    for (const ScheduleNode& sn : graph_.nodes()) {
      Node* node = sn.node;
      const NodeBound& bounds = bounds_.at(node);
      if (bounds.after_min > max_upper_bound_) {
        return absl::ResourceExhaustedError(absl::StrFormat(
            "Lower bound (%d) of %s is greater than maximum pipeline length of "
            "%d",
            bounds.after_min, node->ToString(), max_upper_bound_));
      }
      if (bounds.before_max > max_upper_bound_) {
        return absl::ResourceExhaustedError(absl::StrFormat(
            "Upper bound (%d) of %s is less than 0 (maximum pipeline length "
            "%d)",
            max_upper_bound_ - bounds.before_max, node->ToString(),
            max_upper_bound_));
      }
      if (bounds.after_min > max_upper_bound_ - bounds.before_max) {
        return absl::ResourceExhaustedError(absl::StrFormat(
            "Upper bound (%d) of %s is less than lower bound (%d)",
            max_upper_bound_ - bounds.before_max, node->ToString(),
            bounds.after_min));
      }
      if (absl::c_any_of(sn.predecessors, [&](Node* pred) {
            return bounds.after_min < bounds_.at(pred).after_min;
          })) {
        return absl::InternalError(absl::StrFormat(
            "Lower bound (%d) of %s is less than lower bound of a predecessor",
            bounds.after_min, node->ToString()));
      }
      if (absl::c_any_of(sn.successors, [&](Node* succ) {
            return bounds.before_max < bounds_.at(succ).before_max;
          })) {
        return absl::InternalError(absl::StrFormat(
            "Upper bound (%d) of %s is greater than upper bound of a successor",
            max_upper_bound_ - bounds.before_max, node->ToString()));
      }

      if (auto it = constraints_by_subject_lower_bound_.find(node);
          it != constraints_by_subject_lower_bound_.end()) {
        for (const NodeSchedulingConstraint& constraint : it->second) {
          if (constraint.Is<NodeDifferenceConstraint>()) {
            auto ndc = constraint.As<NodeDifferenceConstraint>();
            // Both lower bounds are non-negative, so their difference cannot
            // overflow int64_t.
            const int64_t diff =
                bounds.after_min - bounds_.at(ndc.anchor).after_min;
            if (diff < ndc.min_after) {
              return absl::InternalError(absl::StrFormat(
                  "Lower bound (%d) of %s potentially "
                  "incompatible with constraint "
                  "%v due to anchor being at a lower bound of %d",
                  lb(node), node->ToString(), constraint, lb(ndc.anchor)));
            }
            if (diff > ndc.max_after) {
              return absl::InternalError(absl::StrFormat(
                  "Lower bound (%d) of %s potentially "
                  "incompatible with constraint "
                  "%v due to anchor being at a lower bound of %d",
                  lb(node), node->ToString(), constraint, lb(ndc.anchor)));
            }
          } else if (constraint.Is<NodeInCycleConstraint>()) {
            auto nicc = constraint.As<NodeInCycleConstraint>();
            if (lb(node) != nicc.GetCycle()) {
              return absl::InternalError(absl::StrFormat(
                  "Lower bound (%d) of %s potentially incompatible with "
                  "constraint %v",
                  lb(node), node->ToString(), constraint));
            }
          } else {
            XLS_RET_CHECK(constraint.Is<LastStageConstraint>()) << constraint;
            if (bounds.after_min != max_lower_bound_) {
              return absl::InternalError(absl::StrFormat(
                  "Lower bound (%d) of %s incompatible with constraint %v due "
                  "to being greater than max lower bound of %d",
                  lb(node), node->ToString(), constraint, max_lower_bound_));
            }
          }
        }
      }
      if (auto it = constraints_by_subject_upper_bound_.find(node);
          it != constraints_by_subject_upper_bound_.end()) {
        for (const NodeSchedulingConstraint& constraint : it->second) {
          if (constraint.Is<NodeDifferenceConstraint>()) {
            auto ndc = constraint.As<NodeDifferenceConstraint>();
            // Both before_max values are non-negative, so their difference
            // cannot overflow int64_t.
            const int64_t diff =
                bounds.before_max - bounds_.at(ndc.anchor).before_max;
            if (diff < ndc.min_after) {
              return absl::InternalError(absl::StrFormat(
                  "Upper bound (%d) of %s potentially "
                  "incompatible with constraint "
                  "%v due to anchor being at an upper bound of %d",
                  ub(node), node->ToString(),
                  constraint.Reverse(max_upper_bound_), ub(ndc.anchor)));
            }
            if (diff > ndc.max_after) {
              return absl::InternalError(absl::StrFormat(
                  "Upper bound (%d) of %s potentially "
                  "incompatible with constraint "
                  "%v due to anchor being at an upper bound of %d",
                  ub(node), node->ToString(),
                  constraint.Reverse(max_upper_bound_), ub(ndc.anchor)));
            }
          } else if (constraint.Is<NodeInCycleConstraint>()) {
            auto nicc = constraint.As<NodeInCycleConstraint>();
            if (bounds.before_max != nicc.GetCycle()) {
              return absl::InternalError(absl::StrFormat(
                  "Upper bound (%d) of %s potentially incompatible with "
                  "constraint %v",
                  ub(node), node->ToString(),
                  constraint.Reverse(max_upper_bound_)));
            }
          } else {
            XLS_RET_CHECK(constraint.Is<LastStageConstraint>()) << constraint;
            if (bounds.before_max != before_max_last_stage_num) {
              return absl::InternalError(absl::StrFormat(
                  "Upper bound (%d) of %s incompatible with constraint %v due "
                  "to being greater than max upper bound of %d",
                  ub(node), node->ToString(), constraint,
                  max_upper_bound_ - before_max_last_stage_num));
            }
          }
        }
      }
    }
    return absl::OkStatus();
  }();
  if (main_result.ok()) {
    if (!cycle_detected) {
      return absl::OkStatus();
    }
    return absl::InternalError(absl::StrFormat(
        "Constraints failed to converge after %d iterations: detected a "
        "positive constraint cycle",
        iterations_run));
  }
  if (stabilized) {
    return main_result;
  }
  return absl::StatusBuilder(main_result).SetPrepend().SetNoLogging()
         << "Constraints failed to converge after " << iterations_run
         << " iterations. Result is not usable because: ";
}

namespace {
absl::Status PropagateBasicAsapAndAlapBounds(ScheduleBounds& b) {
  XLS_RETURN_IF_ERROR(b.PropagateBounds());
  VLOG(4) << "Setting all upper bounds to max-lower-bound "
          << b.max_lower_bound();
  for (const ScheduleNode& sn : b.graph().nodes()) {
    XLS_RETURN_IF_ERROR(b.TightenNodeUb(sn.node, b.max_lower_bound()));
  }
  XLS_RETURN_IF_ERROR(b.PropagateBounds());
  return absl::OkStatus();
}
}  // namespace

/* static */ absl::StatusOr<ScheduleBounds>
ScheduleBounds::ComputeAsapAndAlapBounds(
    FunctionBase* f, int64_t clock_period_ps,
    const DelayEstimator& delay_estimator, std::optional<int64_t> ii,
    absl::Span<const SchedulingConstraint> constraints, int64_t max_upper_bound,
    const absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>&
        arc_worst_case_throughput,
    std::optional<int64_t> default_arc_worst_case_throughput) {
  VLOG(4) << "ComputeAsapAndAlapBounds()";
  XLS_ASSIGN_OR_RETURN(absl::flat_hash_set<Node*> dead_after_synthesis,
                       GetDeadAfterSynthesisNodes(f));
  XLS_ASSIGN_OR_RETURN(ScheduleGraph graph,
                       ScheduleGraph::Create(f, dead_after_synthesis));
  XLS_ASSIGN_OR_RETURN(
      ScheduleBounds bounds,
      ScheduleBounds::Create(graph, clock_period_ps, delay_estimator, ii,
                             constraints, max_upper_bound,
                             arc_worst_case_throughput,
                             default_arc_worst_case_throughput));
  XLS_RETURN_IF_ERROR(PropagateBasicAsapAndAlapBounds(bounds));
  return bounds;
}

/* static */ absl::StatusOr<ScheduleBounds>
ScheduleBounds::ComputeAsapAndAlapBounds(
    FunctionBase* f, int64_t clock_period_ps,
    const DelayEstimator& delay_estimator,
    absl::Span<NodeSchedulingConstraint const> constraints,
    int64_t max_upper_bound) {
  VLOG(4) << "ComputeAsapAndAlapBoundsDirect()";
  XLS_ASSIGN_OR_RETURN(absl::flat_hash_set<Node*> dead_after_synthesis,
                       GetDeadAfterSynthesisNodes(f));
  XLS_ASSIGN_OR_RETURN(ScheduleGraph graph,
                       ScheduleGraph::Create(f, dead_after_synthesis));
  XLS_ASSIGN_OR_RETURN(
      ScheduleBounds bounds,
      ScheduleBounds::Create(graph, clock_period_ps, delay_estimator,
                             constraints, max_upper_bound));
  XLS_RETURN_IF_ERROR(PropagateBasicAsapAndAlapBounds(bounds));
  return bounds;
}

Annotation ScheduleBoundsAnnotator::NodeAnnotation(Node* node) const {
  if (!bounds_.graph().contains(node)) {
    return {};
  }
  return Annotation{.prefix = absl::StrFormat("[%d, %d]", bounds_.lb(node),
                                              bounds_.ub(node))};
}

}  // namespace sched
}  // namespace xls
