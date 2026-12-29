// Copyright 2025 The XLS Authors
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

#include "xls/passes/resource_sharing_pass.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/node_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "cppitertools/combinations.hpp"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/union_find.h"
#include "xls/estimators/area_model/area_estimator.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/passes/bdd_query_engine.h"
#include "xls/passes/bit_provenance_analysis.h"
#include "xls/passes/critical_path_delay_analysis.h"
#include "xls/passes/folding_graph.h"
#include "xls/passes/node_dependency_analysis.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/post_dominator_analysis.h"
#include "xls/passes/resource_sharing_equivalence.h"
#include "xls/passes/visibility_analysis.h"
#include "xls/passes/visibility_analysis_pairwise.h"
#include "xls/passes/visibility_expr_builder.h"
#include "xls/visualization/math_notation.h"

namespace xls {

namespace {
using NodeToMappings =
    absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>>;

// Computes arrival times for IR nodes and decomposed parts. For a decomposed
// part living in a temporary function, caches CriticalPathDelayAnalysis on that
// temporary function and adds the parent node's maximum operand arrival time.
//
// NOTE: This class would not be needed if LazyNodeData supported multiple
// functions, which CriticalPathDelayAnalysis is built upon.
class NodeOrPartDelay {
 public:
  explicit NodeOrPartDelay(const CriticalPathDelayAnalysis& node_delay)
      : node_delay_(node_delay) {}

  int64_t GetDelay(Node* node,
                   const std::optional<CompositionPart>& comp) const {
    if (!comp.has_value()) {
      return *node_delay_.GetInfo(node);
    }
    int64_t max_operand_delay = 0;
    for (Node* operand : node->operands()) {
      max_operand_delay =
          std::max(max_operand_delay, *node_delay_.GetInfo(operand));
    }
    FunctionBase* decomp_fn = comp->part->function_base();
    auto [it, inserted] =
        decomp_delays_.try_emplace(decomp_fn, node_delay_.delay_estimator());
    if (inserted) {
      CHECK_OK(it->second.Attach(decomp_fn).status());
    }
    return max_operand_delay + *it->second.GetInfo(comp->part);
  }

  const CriticalPathDelayAnalysis& base_delay() const { return node_delay_; }

  int64_t GetToDelay(const FoldingAction& action) const {
    return GetDelay(action.GetTo(), action.to_composition());
  }

  int64_t GetFromDelay(const BinaryFoldingAction& action) const {
    return GetDelay(action.GetFrom(), action.from_composition());
  }

  int64_t GetFromDelay(const NaryFoldingAction::NodeVisibility& from) const {
    return GetDelay(from.node, from.composition);
  }

 private:
  const CriticalPathDelayAnalysis& node_delay_;
  // node_hash_map keeps CriticalPathDelayAnalysis addresses stable since
  // LazyNodeData registers `this` as a ChangeListener.
  mutable absl::node_hash_map<FunctionBase*, CriticalPathDelayAnalysis>
      decomp_delays_;
};

}  // namespace

/* static */ absl::StatusOr<std::optional<NodeToMappings>>
ResourceSharingPass::CompatibleNaryMappings(
    absl::Span<BinaryFoldingAction* const> prev_folds,
    BinaryFoldingAction* next_fold, const NodeEquivalenceMapper& eq_mapper) {
  std::vector<BinaryFoldingAction*> all_folds;
  all_folds.reserve(prev_folds.size() + 1);
  absl::c_copy(prev_folds, std::back_inserter(all_folds));
  all_folds.push_back(next_fold);
  return CompatibleNaryMappings(all_folds, eq_mapper);
}

/* static */ absl::StatusOr<std::optional<NodeToMappings>>
ResourceSharingPass::CompatibleNaryMappings(
    absl::Span<BinaryFoldingAction* const> binary_folds,
    const NodeEquivalenceMapper& eq_mapper) {
  XLS_RET_CHECK(!binary_folds.empty());
  Node* target = binary_folds.front()->GetToOrPart();
  std::vector<Node*> sources;
  sources.reserve(binary_folds.size());
  for (const BinaryFoldingAction* fold : binary_folds) {
    XLS_RET_CHECK_EQ(fold->GetToOrPart(), target);
    sources.push_back(fold->GetFromOrPart());
  }
  return eq_mapper.ComputeMappings(sources, target);
}

// GetDelayIncrease computes the maximum difference in delay between any pair
// of folded nodes, used to determine whether @next_folding_action should be
// merged into the group of @current_folding_actions.
// NOTE: It is assumed all folding actions have the same destination.
int64_t GetDelayIncrease(
    const NodeOrPartDelay& node_delay,
    std::vector<BinaryFoldingAction*>& current_folding_actions,
    BinaryFoldingAction* next_folding_action = nullptr) {
  if (current_folding_actions.empty() && !next_folding_action) {
    return 0;
  }

  int64_t min_delay = 0;
  int64_t max_delay = 0;
  // Min/max delay of 0 is not valid because the delay must be the
  // critical path delay of a node, which is likely non-zero. Therefore, we
  // initialize the min/max delay to the destination of the folding actions.
  // If next_folding_action is not provided, we need to initialize min/max
  // delay to the first element in current_folding_actions.
  if (next_folding_action) {
    int64_t to_delay = node_delay.GetToDelay(*next_folding_action);
    int64_t from_delay = node_delay.GetFromDelay(*next_folding_action);
    std::tie(min_delay, max_delay) = std::minmax(to_delay, from_delay);
  } else {
    min_delay = node_delay.GetToDelay(*current_folding_actions[0]);
    max_delay = min_delay;
  }
  for (BinaryFoldingAction* folding : current_folding_actions) {
    int64_t from_delay = node_delay.GetFromDelay(*folding);
    min_delay = std::min(min_delay, from_delay);
    max_delay = std::max(max_delay, from_delay);
  }
  return max_delay - min_delay;
}

// Compute the spread of the delays between the sources and the destination
//
// We use the square distance rather than the distance because we prefer the
// following folding action over the next one:
// Preferred folding action:
//   Destination at delay 1
//   Two sources both at delay 3
//   Total distance = (3 - 1) + (3 - 1) = 4
//   Total square distance = (3 - 1)^2 + (3 - 1)^2 = 8
//
// Less preferred folding action:
//   Destination at delay 1
//   Two sources at delay 2 and 4
//   Total distance = (2 - 1) + (4 - 1) = 4
//   Total square distance = (2 - 1)^2 + (4 - 1)^2 = 10
//
// This is because the last folding action (the less preferred one) often
// creates a less beneficial folding due to the higher furthest-away source
// (4 in the above example).
double SquaredDelayDifference(int64_t one_delay, int64_t other_delay) {
  return std::pow(static_cast<double>(one_delay - other_delay), 2);
}

double GetDelaySpread(BinaryFoldingAction* folding_action,
                      const NodeOrPartDelay& node_delay) {
  return SquaredDelayDifference(node_delay.GetFromDelay(*folding_action),
                                node_delay.GetToDelay(*folding_action));
}

absl::Span<Node* const> GetCases(Node* select) {
  if (select->Is<PrioritySelect>()) {
    return select->As<PrioritySelect>()->cases();
  }
  if (select->Is<OneHotSelect>()) {
    return select->As<OneHotSelect>()->cases();
  }
  CHECK(select->Is<Select>());
  return select->As<Select>()->cases();
}

Node* GetSelector(Node* select) {
  if (select->Is<PrioritySelect>()) {
    return select->As<PrioritySelect>()->selector();
  }
  if (select->Is<OneHotSelect>()) {
    return select->As<OneHotSelect>()->selector();
  }
  CHECK(select->Is<Select>());
  return select->As<Select>()->selector();
}

std::optional<uint32_t> GetSelectCaseNumberOfNode(
    const NodeForwardDependencyAnalysis& nda, Node* node, Node* select_case,
    uint32_t select_case_number) {
  // Check if @node reaches the select case given as input
  if (!nda.IsDependent(node, select_case)) {
    return {};
  }

  // @node reaches the select case given as input.
  // Update the case number
  return select_case_number;
}

// Check if we are currently capable to potentially handle the node given as
// input for folding.
bool CanTarget(Node* n) {
  if (n->OpIn({Op::kUMul, Op::kSMul, Op::kAdd, Op::kSub, Op::kShrl, Op::kShra,
               Op::kShll, Op::kDynamicBitSlice}) ||
      n->OpIn(NaryOp::kOps) || OpIsCompare(n->op())) {
    return true;
  }

  return false;
}

Op GetEquivalenceFamily(Node* n) {
  Op op = n->op();
  if (op == Op::kAdd || op == Op::kSub || OpIsCompare(op)) {
    return Op::kSub;
  }
  switch (op) {
    case Op::kShll:
    case Op::kShrl:
    case Op::kShra:
      return Op::kShll;
    case Op::kUMul:
    case Op::kSMul:
      return Op::kUMul;
    default:
      return op;
  }
}

absl::StatusOr<absl::btree_set<ResourceSharingPass::MutuallyExclPair>>
ResourceSharingPass::ComputeMutualExclusionAnalysis(
    FunctionBase* f, OptimizationContext& context,
    absl::FunctionRef<bool(Node*)> should_target,
    const VisibilityAnalyses& visibility) {
  absl::btree_set<MutuallyExclPair> mutual_exclusivity;

  // Iterate in deterministic family and node-ID order so lazy BDD analyses
  // allocate variables and saturate identically across runs and IR dumps.
  absl::btree_map<Op, std::vector<Node*>> family_to_relevant_nodes;
  for (Node* node : f->nodes()) {
    if (!CanTarget(node) || !should_target(node)) {
      continue;
    }

    // Collect equivalence families of the node and all its decomposed parts.
    absl::btree_set<Op> families = {GetEquivalenceFamily(node)};
    XLS_ASSIGN_OR_RETURN(
        std::vector<std::shared_ptr<EquivalenceMapping>> decomps,
        GetNodeEquivalenceMapper().ComputeDecompositions(node));
    for (const std::shared_ptr<EquivalenceMapping>& decomp : decomps) {
      for (Node* part : decomp->dst()->function_base()->nodes()) {
        if (CanTarget(part) && should_target(part)) {
          families.insert(GetEquivalenceFamily(part));
        }
      }
    }
    for (Op family : families) {
      family_to_relevant_nodes[family].push_back(node);
    }
  }

  // Check pairs of nodes within each equivalence family
  absl::flat_hash_set<std::pair<Node*, Node*>> checked_pairs;
  for (auto& [family, relevant_nodes] : family_to_relevant_nodes) {
    SortByNodeId(&relevant_nodes);
    for (auto&& nodes : iter::combinations(relevant_nodes, 2)) {
      Node* one_node = nodes[0];
      Node* other_node = nodes[1];
      if (!checked_pairs.emplace(one_node, other_node).second) {
        continue;
      }

      // Leverage multiple visibility analyses in case some of the analyses
      // produced a conservative expression which is unable to prove mutual
      // exclusivity. The general analysis produces a conservative expression
      // should the BDD saturate. The single select analysis only produces an
      // expression where the node's visibility is entirely representable by a
      // single priority select descendant of the node. The pairwise analysis
      // minimizes the visibility expression for the pair by restricting
      // constraints to shared BDD variables; when neither node saturated in
      // general visibility, pruning edges can only weaken visibility and cannot
      // prove mutual exclusivity that general visibility missed.
      if (visibility.single_select.IsMutuallyExclusive(one_node, other_node) ||
          visibility.general.IsMutuallyExclusive(one_node, other_node) ||
          ((visibility.general.GetInfo(one_node)->saturated ||
            visibility.general.GetInfo(other_node)->saturated) &&
           visibility.pairwise.IsMutuallyExclusive(one_node, other_node))) {
        mutual_exclusivity.emplace(one_node, other_node);
      }
    }
  }

  // Print the mutual exclusivity relation
  if (VLOG_IS_ON(5)) {
    VLOG(5) << "Mutually exclusive graph";
    absl::flat_hash_map<Node*, absl::flat_hash_set<Node*>>
        node_to_mutual_exclusive_nodes;
    for (const auto& pair : mutual_exclusivity) {
      node_to_mutual_exclusive_nodes[pair.one].insert(pair.other);
      node_to_mutual_exclusive_nodes[pair.other].insert(pair.one);
    }
    for (const auto& [one, others] : node_to_mutual_exclusive_nodes) {
      VLOG(5) << one->ToString();
      for (Node* other : others) {
        VLOG(5) << "  <-> " << other->ToString() << " ";
      }
    }
  }

  return mutual_exclusivity;
}

namespace {

// Holds the visibility edges and sinks for one side of a folding pair.
struct VisibilityEdgesSinks {
  FoldingAction::VisibilityEdges edges;
  absl::flat_hash_set<Node*> sinks;
};

// Returns true if any node in `nodes` depends on a visibility edge's node or
// feeds any control condition governing that edge's visibility.
absl::StatusOr<bool> HasVisibilityEdgeDependency(
    const NodeForwardDependencyAnalysis& nda,
    const FoldingAction::VisibilityEdges& edges,
    absl::Span<Node* const> nodes) {
  for (const auto& edge : edges) {
    if (absl::c_any_of(
            nodes, [&](Node* n) { return nda.IsDependent(edge.node, n); })) {
      VLOG(4) << "Folded node depends on visibility edge node: " << edge.node;
      return true;
    }
    XLS_ASSIGN_OR_RETURN(
        bool independent,
        IsVisibilityIndependentOf(nda, edge.operand, edge.node, nodes));
    if (!independent) {
      VLOG(4) << "Visibility edge control condition depends on folded node: "
              << edge.node;
      return true;
    }
  }
  return false;
}

// Holds the visibility info needed to build foldings in either direction.
struct MutuallyExclusivePairVisibility {
  VisibilityEdgesSinks one;
  VisibilityEdgesSinks other;

  bool empty() const { return one.edges.empty() || other.edges.empty(); }

  // Computes visibility info needed to fold `one_node` and `other_node` in
  // either direction, or returns std::nullopt if no valid visibility expression
  // exists.
  static absl::StatusOr<std::optional<MutuallyExclusivePairVisibility>> Create(
      Node* one_node, Node* other_node,
      const ResourceSharingPass::VisibilityAnalyses& visibility,
      int64_t max_edges_to_handle) {
    MutuallyExclusivePairVisibility pair_vis;
    XLS_RETURN_IF_ERROR(pair_vis.PopulateFromSingleSelect(
        one_node, other_node, visibility.single_select));
    XLS_RETURN_IF_ERROR(pair_vis.PopulateFromAnalysisVariant(
        one_node, other_node, visibility.general, max_edges_to_handle));
    XLS_RETURN_IF_ERROR(pair_vis.PopulateFromAnalysisVariant(
        one_node, other_node, visibility.pairwise, max_edges_to_handle));

    if (pair_vis.empty()) {
      // This will only ever happen if visibility analysis returns no edges
      // because there were too many of them, more than the configured threshold
      // allows for. In this case, it isn't practical to fold.
      VLOG(4) << "Cannot determine visibility expression necessary to fold: "
              << one_node << " and " << other_node;
      return std::nullopt;
    }

    // Ensure neither folded node depends on or feeds any visibility edge.
    const std::array<Node*, 2> folded_nodes = {one_node, other_node};
    XLS_ASSIGN_OR_RETURN(
        bool one_has_dep,
        HasVisibilityEdgeDependency(*visibility.nda, pair_vis.one.edges,
                                    folded_nodes));
    if (one_has_dep) {
      return std::nullopt;
    }
    XLS_ASSIGN_OR_RETURN(
        bool other_has_dep,
        HasVisibilityEdgeDependency(*visibility.nda, pair_vis.other.edges,
                                    folded_nodes));
    if (other_has_dep) {
      return std::nullopt;
    }
    return pair_vis;
  }

  absl::Status PopulateFromSingleSelect(
      Node* one_node, Node* other_node,
      const SingleSelectVisibilityAnalysis& single_select) {
    if (!single_select.IsMutuallyExclusive(one_node, other_node)) {
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(one.edges,
                         single_select.GetEdgesForVisibilityExpr(one_node));
    other.edges.clear();
    // Only waste time computing other.edges if one.edges was computable.
    if (!one.edges.empty()) {
      XLS_ASSIGN_OR_RETURN(other.edges,
                           single_select.GetEdgesForVisibilityExpr(other_node));
    }
    if (!other.edges.empty()) {
      // Specifying a sink indicates that visibility through this node is
      // equivalent to visibility through all terminal nodes.
      one.sinks = {single_select.GetInfo(one_node)->select};
      other.sinks = {single_select.GetInfo(other_node)->select};
    }
    return absl::OkStatus();
  }

  template <typename VisibilityAnalysisT>
  absl::Status PopulateFromAnalysisVariant(Node* one_node, Node* other_node,
                                           const VisibilityAnalysisT& variant,
                                           int64_t max_edges_to_handle) {
    if (!empty() || !variant.IsMutuallyExclusive(one_node, other_node)) {
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(one.edges,
                         variant.GetEdgesForMutuallyExclusiveVisibilityExpr(
                             one_node, {other_node}, max_edges_to_handle));
    other.edges.clear();
    // Only waste time computing other.edges if one.edges was computable.
    if (!one.edges.empty()) {
      XLS_ASSIGN_OR_RETURN(other.edges,
                           variant.GetEdgesForMutuallyExclusiveVisibilityExpr(
                               other_node, {one_node}, max_edges_to_handle));
    }
    return absl::OkStatus();
  }
};

// Computes visibility edges and sinks for each source in `candidate_sources`
// folding into `destination`, requiring each source to exclude all later
// sources in `candidate_sources`, `destination`, and any
// `prior_sources_of_destination` already folded into `destination`. Reuses each
// source's precomputed edges/sinks when `single_select` covers all excluded
// nodes or when only one node is excluded. Drops sources without valid
// visibility or whose resulting edges have a dependency with any involved node.
absl::StatusOr<std::vector<NaryFoldingAction::NodeVisibility>>
BuildVisibilitiesForSourcesOfDestination(
    absl::Span<const NaryFoldingAction::NodeVisibility> candidate_sources,
    Node* destination, absl::Span<Node* const> prior_sources_of_destination,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const ResourceSharingPass::Config& config) {
  std::vector<NaryFoldingAction::NodeVisibility> visible_sources;
  visible_sources.reserve(candidate_sources.size());
  for (size_t i = 0; i < candidate_sources.size(); ++i) {
    const NaryFoldingAction::NodeVisibility& source = candidate_sources[i];
    std::vector<Node*> nodes_to_exclude;
    nodes_to_exclude.reserve(candidate_sources.size() - i +
                             prior_sources_of_destination.size() + 1);
    for (size_t j = i + 1; j < candidate_sources.size(); ++j) {
      nodes_to_exclude.push_back(candidate_sources[j].node);
    }
    nodes_to_exclude.push_back(destination);
    nodes_to_exclude.insert(nodes_to_exclude.end(),
                            prior_sources_of_destination.begin(),
                            prior_sources_of_destination.end());

    auto is_mut_excl_with = [&](const auto& analysis) -> bool {
      return absl::c_all_of(nodes_to_exclude, [&](Node* other) {
        return analysis.IsMutuallyExclusive(source.node, other);
      });
    };
    FoldingAction::VisibilityEdges edges;
    absl::flat_hash_set<Node*> sinks;
    if (is_mut_excl_with(visibility.single_select) ||
        nodes_to_exclude.size() == 1) {
      edges = source.edges;
      if (!edges.empty()) {
        sinks = source.sinks;
      }
    }
    if (edges.empty() && is_mut_excl_with(visibility.general)) {
      XLS_ASSIGN_OR_RETURN(
          edges,
          visibility.general.GetEdgesForMutuallyExclusiveVisibilityExpr(
              source.node, nodes_to_exclude, config.max_edges_to_handle));
    }
    if (edges.empty() && is_mut_excl_with(visibility.pairwise)) {
      XLS_ASSIGN_OR_RETURN(
          edges,
          visibility.pairwise.GetEdgesForMutuallyExclusiveVisibilityExpr(
              source.node, nodes_to_exclude, config.max_edges_to_handle));
    }
    if (edges.empty()) {
      continue;
    }
    if (visibility.nda != nullptr) {
      nodes_to_exclude.push_back(source.node);
      XLS_ASSIGN_OR_RETURN(bool has_edge_dependency,
                           HasVisibilityEdgeDependency(*visibility.nda, edges,
                                                       nodes_to_exclude));
      if (has_edge_dependency) {
        continue;
      }
    }
    visible_sources.push_back(NaryFoldingAction::NodeVisibility{
        .node = source.node,
        .edges = std::move(edges),
        .sinks = std::move(sinks),
        .composition = source.composition,
    });
  }
  return visible_sources;
}

struct VisiblePair {
  Node* one;
  Node* other;
  MutuallyExclusivePairVisibility pair_vis;
};

template <typename Fn>
absl::Status ForEachDirectedVisiblePair(absl::Span<const VisiblePair> pairs,
                                        Fn&& fn) {
  for (const VisiblePair& vp : pairs) {
    XLS_RETURN_IF_ERROR(
        fn(vp.one, vp.other, vp.pair_vis.one, vp.pair_vis.other));
    XLS_RETURN_IF_ERROR(
        fn(vp.other, vp.one, vp.pair_vis.other, vp.pair_vis.one));
  }
  return absl::OkStatus();
}

// Collects decompositions for every destination in `visible_pairs`, decomposing
// both the original IR node and any distinct virtual destination synthesized by
// an undecomposed fold in `undecomposed_actions`.
absl::StatusOr<absl::flat_hash_map<
    Node*, std::vector<std::shared_ptr<EquivalenceMapping>>>>
CollectDecompositionsForDestinations(
    absl::Span<const VisiblePair> visible_pairs,
    absl::Span<const std::unique_ptr<BinaryFoldingAction>>
        undecomposed_actions) {
  absl::flat_hash_map<Node*, std::vector<Node*>> seen_reps;
  absl::flat_hash_map<Node*, std::vector<std::shared_ptr<EquivalenceMapping>>>
      decompositions_of_destination;
  auto add_rep = [&](Node* destination, Node* rep) -> absl::Status {
    std::vector<Node*>& reps = seen_reps[destination];
    if (absl::c_any_of(reps, [rep](Node* existing) {
          return existing->IsDefinitelyEqualTo(rep);
        })) {
      return absl::OkStatus();
    }
    reps.push_back(rep);
    XLS_ASSIGN_OR_RETURN(
        std::vector<std::shared_ptr<EquivalenceMapping>> rep_decomps,
        GetNodeEquivalenceMapper().ComputeDecompositions(rep));
    std::vector<std::shared_ptr<EquivalenceMapping>>& decomps =
        decompositions_of_destination[destination];
    decomps.insert(decomps.end(), std::make_move_iterator(rep_decomps.begin()),
                   std::make_move_iterator(rep_decomps.end()));
    return absl::OkStatus();
  };
  for (const VisiblePair& vp : visible_pairs) {
    XLS_RETURN_IF_ERROR(add_rep(vp.one, vp.one));
    XLS_RETURN_IF_ERROR(add_rep(vp.other, vp.other));
  }
  for (const std::unique_ptr<BinaryFoldingAction>& action :
       undecomposed_actions) {
    Node* destination = action->GetTo();
    if (auto it = action->mappings().find(destination);
        it != action->mappings().end()) {
      XLS_RETURN_IF_ERROR(add_rep(destination, it->second->dst()));
    }
  }
  return decompositions_of_destination;
}

}  // namespace

absl::StatusOr<std::unique_ptr<BinaryFoldingAction>>
ResourceSharingPass::GetFoldableActionForMutuallyExclusiveNodes(
    Node* from_node, Node* to_node,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    int64_t max_edges_to_handle) {
  // CanTarget and ShouldTarget have already been vetted, so all that is left
  // is to see if the types and bit widths are compatible

  XLS_ASSIGN_OR_RETURN(
      std::optional<NodeToMappings> mappings,
      GetNodeEquivalenceMapper().ComputeMappings({from_node}, to_node));
  if (!mappings.has_value()) {
    return nullptr;
  }

  XLS_ASSIGN_OR_RETURN(
      std::optional<MutuallyExclusivePairVisibility> pair_vis,
      MutuallyExclusivePairVisibility::Create(from_node, to_node, visibility,
                                              max_edges_to_handle));
  if (!pair_vis.has_value()) {
    return nullptr;
  }

  VLOG(4) << "Adding folding action: " << from_node << " into " << to_node;
  // Only n-ary foldings are evaluated with area saving thresholds, so we
  // defer computing area saved until then
  return std::make_unique<BinaryFoldingAction>(
      from_node, to_node, std::move(pair_vis->one.edges),
      std::move(pair_vis->other.edges), 0.0, std::move(*mappings),
      std::move(pair_vis->one.sinks));
}

absl::StatusOr<std::vector<std::unique_ptr<BinaryFoldingAction>>>
ResourceSharingPass::ComputeFoldableActions(
    FunctionBase* f,
    const absl::btree_set<MutuallyExclPair>& mutual_exclusivity,
    const VisibilityAnalyses& visibility,
    absl::FunctionRef<bool(Node*)> should_target,
    const ResourceSharingPass::Config& config) {
  std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions;

  std::vector<VisiblePair> visible_pairs;
  visible_pairs.reserve(mutual_exclusivity.size());
  for (const auto& [one_node, other_node] : mutual_exclusivity) {
    XLS_ASSIGN_OR_RETURN(
        std::optional<MutuallyExclusivePairVisibility> pair_vis,
        MutuallyExclusivePairVisibility::Create(
            one_node, other_node, visibility, config.max_edges_to_handle));
    if (pair_vis.has_value()) {
      visible_pairs.push_back(VisiblePair{
          .one = one_node,
          .other = other_node,
          .pair_vis = std::move(*pair_vis),
      });
    }
  }

  auto emit_binary_folding_action =
      [&](Node* source, Node* destination,
          const VisibilityEdgesSinks& source_vis,
          const VisibilityEdgesSinks& destination_vis,
          std::optional<CompositionPart> destination_composition =
              std::nullopt) -> absl::Status {
    Node* target = destination_composition.has_value()
                       ? destination_composition->part
                       : destination;
    XLS_ASSIGN_OR_RETURN(
        std::optional<NodeToMappings> mappings,
        GetNodeEquivalenceMapper().ComputeMappings({source}, target));
    if (!mappings.has_value()) {
      return absl::OkStatus();
    }
    foldable_actions.push_back(std::make_unique<BinaryFoldingAction>(
        source, destination, source_vis.edges, destination_vis.edges, 0.0,
        std::move(*mappings), source_vis.sinks,
        /*from_composition=*/std::nullopt, std::move(destination_composition)));
    return absl::OkStatus();
  };

  // Create folding actions between visible pairs
  XLS_RETURN_IF_ERROR(
      ForEachDirectedVisiblePair(visible_pairs, emit_binary_folding_action));

  // Try and decompose every representation of each destination, the original
  // node and any virtual destination synthesized equivalence mappings, and find
  // folding actions on the decomposed parts.
  XLS_ASSIGN_OR_RETURN(
      (absl::flat_hash_map<Node*,
                           std::vector<std::shared_ptr<EquivalenceMapping>>>
           decompositions_of_destination),
      CollectDecompositionsForDestinations(visible_pairs, foldable_actions));

  XLS_RETURN_IF_ERROR(ForEachDirectedVisiblePair(
      visible_pairs,
      [&](Node* source, Node* destination,
          const VisibilityEdgesSinks& source_vis,
          const VisibilityEdgesSinks& destination_vis) -> absl::Status {
        const auto& decomps = decompositions_of_destination.at(destination);
        for (int64_t comp_id = 0; comp_id < decomps.size(); ++comp_id) {
          const std::shared_ptr<EquivalenceMapping>& decomp = decomps[comp_id];
          for (Node* part : decomp->dst()->function_base()->nodes()) {
            if (!CanTarget(part) ||
                GetEquivalenceFamily(part) != GetEquivalenceFamily(source) ||
                !should_target(part)) {
              continue;
            }
            XLS_RETURN_IF_ERROR(emit_binary_folding_action(
                source, destination, source_vis, destination_vis,
                CompositionPart{.mapping = decomp,
                                .part = part,
                                .composition_id = comp_id}));
          }
        }
        return absl::OkStatus();
      }));

  // Print the folding actions found
  VLOG(1) << "Possible folding actions: " << foldable_actions.size();
  if (VLOG_IS_ON(1)) {
    absl::flat_hash_set<Node*> foldables;
    foldables.reserve(foldable_actions.size() * 2);
    for (const std::unique_ptr<BinaryFoldingAction>& folding :
         foldable_actions) {
      foldables.insert(folding->GetFrom());
      foldables.insert(folding->GetTo());
    }
    VLOG(1) << "Instructions that can be folded: " << foldables.size();
  }
  if (VLOG_IS_ON(3)) {
    for (const std::unique_ptr<BinaryFoldingAction>& folding :
         foldable_actions) {
      VLOG(3) << "  From " << folding->GetFrom()->ToString();
      VLOG(3) << "  To " << folding->GetTo()->ToString();
    }
  }

  return foldable_actions;
}

absl::StatusOr<ResourceSharingPass::FunctionFoldingGraph>
ResourceSharingPass::ComputeFoldingGraph(
    FunctionBase* f, OptimizationContext& context,
    absl::FunctionRef<bool(Node*)> should_target, const Config& config) {
  XLS_ASSIGN_OR_RETURN(VisibilityAnalyses visibility,
                       VisibilityAnalyses::Create(f, config));
  XLS_ASSIGN_OR_RETURN(
      absl::btree_set<MutuallyExclPair> mutual_exclusivity,
      ComputeMutualExclusionAnalysis(f, context, should_target, visibility));
  XLS_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions,
      ComputeFoldableActions(f, mutual_exclusivity, visibility, should_target,
                             config));
  XLS_RETURN_IF_ERROR(VerifyUniqueCompositionIds(foldable_actions));
  auto graph = std::make_unique<FoldingGraph>(f, std::move(foldable_actions));
  return FunctionFoldingGraph{
      .graph = std::move(graph),
      .mutual_exclusivity = std::move(mutual_exclusivity),
      .visibility = std::move(visibility),
  };
}

bool GreaterBitwidthComparator(const BinaryFoldingAction* a0,
                               const BinaryFoldingAction* a1) {
  const Node* a0_source = a0->GetFromOrPart();
  const Node* a1_source = a1->GetFromOrPart();
  int64_t a0_bitwidth = a0_source->BitCountOrDie();
  int64_t a1_bitwidth = a1_source->BitCountOrDie();
  if (a0_bitwidth == a1_bitwidth) {
    // Use ID for a deterministic tiebreaker.
    return std::make_pair(a0->GetFromId(), a0->GetToId()) <
           std::make_pair(a1->GetFromId(), a1->GetToId());
  }
  return a0_bitwidth > a1_bitwidth;
}

absl::StatusOr<std::unique_ptr<NaryFoldingAction>>
ResourceSharingPass::MakeNaryFoldingAction(
    std::vector<BinaryFoldingAction*>& subset_of_edges_to_n, double area_saved,
    const VisibilityAnalyses& visibility, NodeToMappings mappings,
    const ResourceSharingPass::Config& config) {
  XLS_RET_CHECK_NE(subset_of_edges_to_n.size(), 0);
  std::vector<NaryFoldingAction::NodeVisibility> candidate_sources;
  candidate_sources.reserve(subset_of_edges_to_n.size());
  for (BinaryFoldingAction* edge : subset_of_edges_to_n) {
    candidate_sources.push_back(NaryFoldingAction::NodeVisibility{
        .node = edge->GetFrom(),
        .edges = edge->GetFromVisibilityEdges(),
        .sinks = edge->GetSinks(),
        .composition = edge->from_composition(),
    });
  }
  XLS_ASSIGN_OR_RETURN(
      std::vector<NaryFoldingAction::NodeVisibility> froms,
      BuildVisibilitiesForSourcesOfDestination(
          candidate_sources, subset_of_edges_to_n[0]->GetTo(),
          /*prior_sources_of_destination=*/{}, visibility, config));
  XLS_RET_CHECK_GT(froms.size(), 0);
  return std::make_unique<NaryFoldingAction>(
      std::move(froms), subset_of_edges_to_n[0]->GetTo(),
      subset_of_edges_to_n[0]->GetToVisibilityEdges(), area_saved,
      std::move(mappings), subset_of_edges_to_n[0]->to_composition());
}

// This function implements the heuristics that selects the sub-set of legal
// folding actions to perform based on the cliques of the folding graph.
// This function is a profitability guard of the resource sharing optimization.
//
// This heuristics works particularly well when folding actions are symmetric.
// For example, when only multiplications that have the same bit-widths are
// considered.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
SelectFoldingActionsBasedOnCliques(
    FoldingGraph* folding_graph,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const NodeEquivalenceMapper& eq_mapper,
    const ResourceSharingPass::Config& config) {
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;

  // Choose all of them matching the maximum cliques of the folding graph
  for (const absl::flat_hash_set<BinaryFoldingAction*>& clique :
       folding_graph->GetEdgeCliques()) {
    VLOG(3) << "  New clique";

    // Get the destination that is shared among all elements in the clique
    Node* to = (*clique.begin())->GetTo();
    VLOG(3) << "    To: " << to->ToString();

    // Get the nodes to map into the destination, grouped by target part. If no
    // decomposition of the destination is done, this will be a single group. If
    // a decomposition is done, this will be one group per destination part used
    // in folding(s) in the clique.
    //
    // This step requires to translate a clique into a star where the center is
    // the common destination chosen for the entire clique.
    // For now, we choose a random element of the clique as the center of the
    // start. Later, we should find a good heuristic to pick a candidate that
    // lead to a better PPA.
    absl::btree_map<NodeOrPartId, std::vector<BinaryFoldingAction*>>
        folds_by_target;
    for (BinaryFoldingAction* binary_folding : clique) {
      if (binary_folding->GetTo() != to) {
        // We can skip this binary folding because it doesn't target the
        // destination we chose.
        continue;
      }
      VLOG(3) << "    From: " << binary_folding->GetFrom()->ToString();
      folds_by_target[binary_folding->GetToId()].push_back(binary_folding);
    }

    for (auto& [target, folds] : folds_by_target) {
      absl::c_sort(folds, GreaterBitwidthComparator);

      // Confirm equivalence mapping can handle the sources simultaneously.
      XLS_ASSIGN_OR_RETURN(
          std::optional<NodeToMappings> mappings,
          ResourceSharingPass::CompatibleNaryMappings(folds, eq_mapper));
      if (!mappings.has_value()) {
        continue;
      }

      double area_saved = 0;
      for (BinaryFoldingAction* binary_folding : folds) {
        area_saved += binary_folding->area_saved();
      }

      // Create a single n-ary folding action for the whole clique
      std::unique_ptr<NaryFoldingAction> new_action;
      XLS_ASSIGN_OR_RETURN(
          new_action,
          ResourceSharingPass::MakeNaryFoldingAction(
              folds, area_saved, visibility, std::move(*mappings), config));
      folding_actions_to_perform.push_back(std::move(new_action));
    }
  }

  // Sort the cliques based on their size
  auto size_comparator = [](std::unique_ptr<NaryFoldingAction>& f0,
                            std::unique_ptr<NaryFoldingAction>& f1) -> bool {
    return f0->GetNumberOfFroms() > f1->GetNumberOfFroms();
  };
  absl::c_sort(folding_actions_to_perform, size_comparator);

  return folding_actions_to_perform;
}

absl::StatusOr<double> EstimateAreaForSelectingASingleInput(
    Node* destination, int64_t op_idx, const AreaEstimator& ae) {
  XLS_RET_CHECK_GE(op_idx, 0);
  XLS_RET_CHECK_LT(op_idx, destination->operand_count());
  // Get the type of the input that will need to be forwarded.
  //
  // Notice that we need to use the type of the operand of the destination of
  // the folding action because the source might have a lower bit-width.
  // In that case, the source input is extended to match the bit-width of the
  // operand of the destination of the folding action.
  Package p("area_check");
  XLS_ASSIGN_OR_RETURN(
      Type * input_type,
      p.MapTypeFromOtherPackage(destination->operand(op_idx)->GetType()));

  // Create the IR that selects which inputs to forward to a given operand of
  // the destination of the folding action.
  FunctionBuilder fb("area_check", &p);
  BValue selector = fb.Param("sel", p.GetBitsType(1));
  BValue select =
      fb.PrioritySelect(selector, {fb.Param("selected", input_type)},
                        fb.Param("n_zero", input_type));
  XLS_ASSIGN_OR_RETURN(Function * f, fb.Build());
  XLS_RET_CHECK_EQ(select.node(), f->return_value());

  // Estimate the area to select one input of the folding action
  XLS_ASSIGN_OR_RETURN(double area_select,
                       ae.GetOperationAreaInSquareMicrons(f->return_value()));

  return area_select;
}

absl::StatusOr<double> EstimateAreaForNegatingNode(Node* n,
                                                   const AreaEstimator& ae) {
  Package p("area_check");
  FunctionBuilder fb("area_check", &p);
  XLS_ASSIGN_OR_RETURN(Type * input_type,
                       p.MapTypeFromOtherPackage(n->GetType()));
  BValue value_to_negate = fb.Param("value_to_negate", input_type);
  fb.Negate(value_to_negate);
  XLS_ASSIGN_OR_RETURN(Function * f, fb.Build());
  XLS_ASSIGN_OR_RETURN(double area_select,
                       ae.GetOperationAreaInSquareMicrons(f->return_value()));

  return area_select;
}

// CanFoldTogether evaluates whether two binary foldings can be grouped together
// into a single n-ary folding on the same destination. Note that binary
// foldings are sorted by benefit (e.g maximizing area savings) in descending
// order, meaning 'previous' is more important than 'next'.
bool CanFoldTogether(
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const BinaryFoldingAction& next, const BinaryFoldingAction& previous) {
  if (previous.GetTo() != next.GetTo() ||
      previous.to_composition() != next.to_composition()) {
    return false;
  }
  Node* prev_from = previous.GetFrom();
  Node* next_from = next.GetFrom();
  // Don't fold a source into itself.
  if (prev_from == next_from) {
    return false;
  }
  if (mutual_exclusivity.contains(
          ResourceSharingPass::MutuallyExclPair(prev_from, next_from))) {
    return true;
  }
  VLOG(4) << "        Excluding the following source because it is not "
             "mutually exclusive with the previous source:";
  VLOG(4) << "          Source excluded = " << next_from->ToString();
  VLOG(4) << "          Previous source = " << prev_from->ToString();
  return false;
}

namespace {

absl::StatusOr<NaryFoldEstimate> SelectSubsetOfFoldsImpl(
    const std::vector<BinaryFoldingAction*>& possible_folds,
    const AreaEstimator& area_estimator, const NodeOrPartDelay& node_delay,
    VisibilityEstimator* visibility_estimator, double min_area,
    double max_delay_spread, uint64_t max_delay_increase,
    const ResourceSharingPass::Config& config) {
  std::vector<BinaryFoldingAction*> subset_of_folds;
  subset_of_folds.reserve(possible_folds.size());
  double area_saved = 0;
  double total_spread = 0;
  int64_t max_selector_delay_increase = 0;
  absl::flat_hash_map<Node*, std::vector<double>> dest_to_input_select_areas;
  for (BinaryFoldingAction* folding : possible_folds) {
    // Get the source of the binary folding
    Node* from = folding->GetFromOrPart();
    VLOG(4) << "        From " << from->ToString();

    // Estimate the area this folding will save
    XLS_ASSIGN_OR_RETURN(double area_of_from,
                         area_estimator.GetOperationAreaInSquareMicrons(from));
    VLOG(4) << "          Area of the source " << area_of_from;

    // Estimate the area overhead that will be paid to forward inputs of
    // the destination of the folding.
    Node* destination = folding->GetToOrPart();
    auto [it_cache, inserted] =
        dest_to_input_select_areas.try_emplace(destination);
    if (inserted) {
      it_cache->second.resize(destination->operand_count());
      for (int64_t op_idx = 0; op_idx < destination->operand_count();
           ++op_idx) {
        XLS_ASSIGN_OR_RETURN(it_cache->second[op_idx],
                             EstimateAreaForSelectingASingleInput(
                                 destination, op_idx, area_estimator));
        VLOG(4) << "          Area of selecting input " << op_idx << ": "
                << it_cache->second[op_idx];
      }
    }
    const std::vector<double>& area_input_select = it_cache->second;

    // Estimate the area the selector takes up: all instructions that did not
    // already exist in determining which source or destination is being used.
    XLS_ASSIGN_OR_RETURN(
        VisibilityEstimator::AreaDelay selector_cost,
        visibility_estimator->GetAreaAndDelayOfVisibilityExpr(
            folding->GetFrom(), folding->GetFromVisibilityEdges(),
            folding->GetSinks()));

    // Estimate the area overhead that will be paid to forward all inputs to
    // the destination of the current binary folding.
    double input_mux_overhead = 0.0;
    for (int64_t op_idx = 0; op_idx < destination->operand_count(); ++op_idx) {
      if (op_idx >= from->operand_count() ||
          destination->operand(op_idx) != from->operand(op_idx)) {
        input_mux_overhead += area_input_select[op_idx];
      }
    }
    double area_selects_overhead = input_mux_overhead + selector_cost.area;

    // Add overhead incurred by mapping operands and output
    // e.g. negation when folding between add/sub
    auto it = folding->mappings().find(from);
    XLS_RET_CHECK(it != folding->mappings().end());
    XLS_ASSIGN_OR_RETURN(double mapping_overhead,
                         it->second->EstimateAreaOverhead(
                             area_estimator, from->operands(), from));
    double area_overhead = area_selects_overhead + mapping_overhead;

    // Compute the net area saved
    double area_saved_by_current_folding = area_of_from - area_overhead;
    VLOG(4) << "          Potential area savings: "
            << area_saved_by_current_folding;
    if (area_saved_by_current_folding < min_area) {
      VLOG(4) << "            Excluding the current source of the folding "
                 "action because it does not generate enough benefits";
      continue;
    }

    double delay_spread = GetDelaySpread(folding, node_delay);
    if (total_spread + delay_spread > max_delay_spread) {
      VLOG(4) << "            Excluding the current source of the folding "
                 "action because delay spread is too large: "
              << total_spread + delay_spread << " > " << max_delay_spread;
      continue;
    }
    total_spread += delay_spread;

    uint64_t delay_increase =
        GetDelayIncrease(node_delay, subset_of_folds, folding);
    if (delay_increase + selector_cost.delay > max_delay_increase) {
      VLOG(4) << "            Excluding the current source of the folding "
                 "action because delay increase is too large: "
              << delay_increase << " > " << max_delay_increase;
      continue;
    }

    // We select this folding
    subset_of_folds.push_back(folding);

    // Update the total area saved by the n-ary folding we are defining
    area_saved += area_saved_by_current_folding;
    max_selector_delay_increase =
        std::max(max_selector_delay_increase, selector_cost.delay);
  }

  uint64_t total_delay_increase = max_selector_delay_increase +
                                  GetDelayIncrease(node_delay, subset_of_folds);
  return NaryFoldEstimate{.folds = subset_of_folds,
                          .area_saved = area_saved,
                          .delay_spread = total_spread,
                          .delay_increase = total_delay_increase};
}

// For any undecomposed batch mixing sources that only fold into the
// undecomposed destination with sources that can also fold into a decomposed
// part of the destination, appends a sub-batch of only the undecomposed-only
// sources so the destination can absorb them before being decomposed.
void AppendBatchesOfSourcesForUndecomposedDestinationOnly(
    absl::Span<BinaryFoldingAction* const> edges_to_destination,
    std::vector<std::vector<BinaryFoldingAction*>>& batches) {
  absl::flat_hash_set<Node*> sources_foldable_into_decomposed_destination;
  for (BinaryFoldingAction* edge : edges_to_destination) {
    if (edge->to_composition().has_value()) {
      sources_foldable_into_decomposed_destination.insert(edge->GetFrom());
    }
  }
  if (sources_foldable_into_decomposed_destination.empty()) {
    return;
  }
  size_t orig_batch_count = batches.size();
  for (size_t i = 0; i < orig_batch_count; ++i) {
    if (batches[i].front()->to_composition().has_value()) {
      continue;
    }
    std::vector<BinaryFoldingAction*> sources_for_undecomposed_only;
    for (BinaryFoldingAction* edge : batches[i]) {
      if (!sources_foldable_into_decomposed_destination.contains(
              edge->GetFrom())) {
        sources_for_undecomposed_only.push_back(edge);
      }
    }
    if (!sources_for_undecomposed_only.empty() &&
        sources_for_undecomposed_only.size() < batches[i].size()) {
      batches.push_back(std::move(sources_for_undecomposed_only));
    }
  }
}

}  // namespace

// Select the subset of folds. Note that the 'config' fields are not used in
// favor of the explicit max* parameters.
absl::StatusOr<NaryFoldEstimate> SelectSubsetOfFolds(
    const std::vector<BinaryFoldingAction*>& possible_folds,
    const AreaEstimator& area_estimator,
    const CriticalPathDelayAnalysis& critical_path_delay,
    VisibilityEstimator* visibility_estimator, double min_area,
    double max_delay_spread, uint64_t max_delay_increase,
    const ResourceSharingPass::Config& config) {
  NodeOrPartDelay node_delay(critical_path_delay);
  return SelectSubsetOfFoldsImpl(possible_folds, area_estimator, node_delay,
                                 visibility_estimator, min_area,
                                 max_delay_spread, max_delay_increase, config);
}

// Batching limits for `ListOfFoldingActionsWithDestination`.
//
// As the number of nodes folded together increases, it becomes very likely
// that too much delay is introduced and the folding will be discarded. Also,
// only one n-ary fold upon a given destination node, or part, will be selected
// in the very end.
//
// To bound complexity by some factor of O(folds) instead of O(folds^2) in our
// search for the best n-ary folds, we limit the number of nodes we attempt to
// fold together and the maximum number of alternative n-ary folds on a
// destination we consider, leveraging the above two properties.
struct DestinationFoldingLimits {
  int64_t max_batches = 10;
  int64_t max_batch_size = 20;
};

// Returns the list of legal and profitable n-ary folding actions that target a
// given node, or its decomposed parts.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
ListOfFoldingActionsWithDestination(
    Node* n, std::vector<BinaryFoldingAction*> edges_to_n,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const AreaEstimator& area_estimator, const NodeOrPartDelay& node_delay,
    const NodeEquivalenceMapper& eq_mapper,
    const ResourceSharingPass::Config& config,
    VisibilityEstimator* visibility_estimator,
    DestinationFoldingLimits limits = {}) {
  std::vector<std::unique_ptr<NaryFoldingAction>>
      potential_folding_actions_to_perform;
  if (edges_to_n.empty()) {
    return potential_folding_actions_to_perform;
  }
  VLOG(3) << "";
  VLOG(3) << "    [In-degree=" << edges_to_n.size() << "] " << n;

  // Remove folding actions that are from a node that is not mutually
  // exclusive with all the others.
  // To this end, we give priority to folding actions that save
  // higher bit-width operations.
  //
  // Step 0: Sort the folding actions based on the bit-width of the source
  absl::c_sort(edges_to_n, GreaterBitwidthComparator);

  // holds onto possible alternative sets of nodes, where for each set, each
  // instruction in the set is mutually exclusive with all other members. as
  // well as with the destination @n of that potential n-ary fold.
  std::vector<std::vector<BinaryFoldingAction*>> subsets_of_edges_to_n;
  // If a node is decomposed, we want the limit on number of batches to be
  // counted separately per part.
  absl::flat_hash_map<Node*, int64_t> batches_for_target;
  for (auto fold : edges_to_n) {
    bool found_batch = false;
    for (auto& batch : subsets_of_edges_to_n) {
      if (static_cast<int64_t>(batch.size()) >= limits.max_batch_size) {
        continue;
      }
      bool all_can_fold = true;
      for (auto* other_fold : batch) {
        if (!CanFoldTogether(mutual_exclusivity, *fold, *other_fold)) {
          all_can_fold = false;
          break;
        }
      }
      if (!all_can_fold) {
        continue;
      }
      // Confirm equivalence mapping can handle the sources simultaneously.
      XLS_ASSIGN_OR_RETURN(
          std::optional<NodeToMappings> mappings,
          ResourceSharingPass::CompatibleNaryMappings(batch, fold, eq_mapper));
      if (mappings.has_value()) {
        batch.push_back(fold);
        found_batch = true;
        break;
      }
    }
    if (!found_batch) {
      int64_t& num_batches = batches_for_target[fold->GetToOrPart()];
      if (num_batches >= limits.max_batches) {
        continue;
      }
      ++num_batches;
      subsets_of_edges_to_n.push_back({fold});
    }
  }

  AppendBatchesOfSourcesForUndecomposedDestinationOnly(edges_to_n,
                                                       subsets_of_edges_to_n);

  // For each set of mutually exclusive nodes with @n as destination, select a
  // subset of those nodes that meet area and delay constraints. Each resulting
  // n-ary fold will be an alternative where eventually at most one is selected.
  for (int i = 0; i < subsets_of_edges_to_n.size(); ++i) {
    // Select the sub-set of the edges that will result in a profitable folding
    VLOG(4)
        << "      Select the sub-set of the possible binary folding actions, "
           "which will generate a profitable outcome";
    XLS_ASSIGN_OR_RETURN(
        NaryFoldEstimate estimate,
        SelectSubsetOfFoldsImpl(subsets_of_edges_to_n[i], area_estimator,
                                node_delay, visibility_estimator,
                                config.min_area_savings,
                                config.max_delay_spread_squared,
                                config.max_delay_increase_per_fold, config));

    if (estimate.folds.empty()) {
      VLOG(4)
          << "      Excluding the current destination of the folding action "
             "because there are no binary edges with that node as "
             "destination that are profitable to consider";
      continue;
    }

    // Create mappings for selected foldings. This is guaranteed to be valid
    // because the full subsets_of_edges_to_n was checked for compatibility.
    XLS_ASSIGN_OR_RETURN(
        std::optional<NodeToMappings> mappings,
        ResourceSharingPass::CompatibleNaryMappings(estimate.folds, eq_mapper));
    XLS_RET_CHECK(mappings.has_value());

    // Create the hyper-edge by merging all these edges
    // Notice this is possible because all edges in @edges_to_n are guaranteed
    // to have @n as destination.
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<NaryFoldingAction> new_action,
                         ResourceSharingPass::MakeNaryFoldingAction(
                             estimate.folds, estimate.area_saved, visibility,
                             std::move(*mappings), config));
    potential_folding_actions_to_perform.push_back(std::move(new_action));
  }
  return potential_folding_actions_to_perform;
}

namespace {

// Tracks groups of folded IR nodes / decomposed parts using union-find, along
// with node to part maps for decomposed nodes.
class FoldedNodeGroups {
 public:
  // Merges the group `part_a` with `part_b`; parents are used to update node to
  // part maps.
  void Merge(Node* part_a, Node* parent_a, Node* part_b, Node* parent_b) {
    EnsureInserted(part_a, parent_a);
    EnsureInserted(part_b, parent_b);
    Node* rep_a = representatives_.Find(part_a);
    Node* rep_b = representatives_.Find(part_b);
    if (rep_a == rep_b) {
      return;
    }
    representatives_.Union(rep_a, rep_b);
    Node* new_rep = representatives_.Find(rep_a);
    Node* absorbed_rep = (new_rep == rep_a) ? rep_b : rep_a;
    absl::flat_hash_set<Node*> absorbed =
        std::move(rep_to_parts_.at(absorbed_rep));
    rep_to_parts_.erase(absorbed_rep);
    rep_to_parts_.at(new_rep).insert(absorbed.begin(), absorbed.end());
  }

  // Returns decomposed parts present in `part`'s group, or `std::nullopt` if
  // `part` has not been merged into any group.
  absl::optional_ref<const absl::flat_hash_set<Node*>> FindParts(Node* part) {
    if (!representatives_.Contains(part)) {
      return std::nullopt;
    }
    return rep_to_parts_.at(representatives_.Find(part));
  }

  // Returns the folded decomposed parts of `parent`, or `std::nullopt` if none
  // of `parent`'s decomposed parts have been folded.
  absl::optional_ref<const absl::flat_hash_set<Node*>> FindPartsOfParent(
      Node* parent) const {
    auto it = parent_to_parts_.find(parent);
    if (it == parent_to_parts_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  // Returns the parent IR node for `part`, or `part` itself if undecomposed.
  Node* ParentOf(Node* part) const {
    auto it = part_to_parent_.find(part);
    return it != part_to_parent_.end() ? it->second : part;
  }

  // Returns sorted, distinct parent nodes folded with `key`, excluding `key`.
  std::vector<Node*> FindOtherParentsInGroup(Node* key) {
    auto group = FindParts(key);
    if (!group.has_value()) {
      return {};
    }
    absl::flat_hash_set<Node*> seen;
    seen.reserve(group->size());
    std::vector<Node*> parents;
    parents.reserve(group->size());
    for (Node* member : *group) {
      Node* parent = ParentOf(member);
      if (parent != key && seen.insert(parent).second) {
        parents.push_back(parent);
      }
    }
    absl::c_sort(parents, Node::NodeIdLessThan{});
    return parents;
  }

 private:
  // Adds `part` to union-find struct; populates node to part maps.
  void EnsureInserted(Node* part, Node* parent) {
    if (!representatives_.Contains(part)) {
      representatives_.Insert(part);
      rep_to_parts_[part].insert(part);
    }
    if (part != parent) {
      part_to_parent_[part] = parent;
      parent_to_parts_[parent].insert(part);
    }
  }

  UnionFind<Node*> representatives_;
  absl::flat_hash_map<Node*, absl::flat_hash_set<Node*>> rep_to_parts_;
  absl::flat_hash_map<Node*, Node*> part_to_parent_;
  absl::flat_hash_map<Node*, absl::flat_hash_set<Node*>> parent_to_parts_;
};

// Tracks node dependency analysis per decomposed node's temporary function.
// Uses node_hash_map to avoid reattaching nda to function when rehashing.
using FunctionNdaMap =
    absl::node_hash_map<FunctionBase*, NodeBackwardDependencyAnalysis>;

// WillToUseFrom detects when `to_part` (on parent IR node `to_parent`) will
// depend on `from_part` (on parent IR node `from_parent`) after foldings and
// intra-decomposition dependencies are taken into account.
// For example, if Xs, Ys, and Zs are each in their own def-use chains X1 -...->
// Xn, Y1 -...-> Yn, Z1 -...-> Zn, and we fold (Xn, Y1), (Yn, Z1), then
// WillToUseFrom(X1, X1, Zn, Zn, ...) will return true.
absl::StatusOr<bool> WillToUseFrom(Node* from_part, Node* from_parent,
                                   Node* to_part, Node* to_parent,
                                   const NodeBackwardDependencyAnalysis& nda,
                                   FoldedNodeGroups& folded_parts,
                                   FunctionNdaMap& decomp_ndas) {
  absl::flat_hash_set<Node*> visited;
  std::queue<std::pair<Node*, Node*>> dependency_queue;
  auto enqueue = [&](Node* part, Node* parent) {
    if (visited.insert(part).second) {
      dependency_queue.push({part, parent});
    }
  };
  auto enqueue_folded = [&](Node* node) {
    if (auto merged_parts = folded_parts.FindParts(node);
        merged_parts.has_value()) {
      for (Node* peer : *merged_parts) {
        enqueue(peer, folded_parts.ParentOf(peer));
      }
    }
    if (auto child_parts = folded_parts.FindPartsOfParent(node);
        child_parts.has_value()) {
      for (Node* child_part : *child_parts) {
        enqueue(child_part, node);
      }
    }
  };

  enqueue(from_part, from_parent);
  while (!dependency_queue.empty()) {
    // Get the next node along the def use chain from `from_part`
    auto [current_part, current_parent] = dependency_queue.front();
    dependency_queue.pop();
    if (current_part == to_part) {
      return true;
    }

    // Traverse intra-decomposition dependencies in the temporary FunctionBase.
    if (current_part != current_parent) {
      // The part lives in a temporary FunctionBase which is why we create and
      // attach a separate instance of node dependency analysis.
      XLS_RET_CHECK_NE(current_parent->function_base(),
                       current_part->function_base());
      auto it = decomp_ndas.find(current_part->function_base());
      if (it == decomp_ndas.end()) {
        it = decomp_ndas.try_emplace(current_part->function_base()).first;
        XLS_RETURN_IF_ERROR(
            it->second.Attach(current_part->function_base()).status());
      }
      const absl::flat_hash_set<Node*>* part_users =
          it->second.GetInfo(current_part);
      if (part_users->contains(to_part)) {
        return true;
      }
      for (Node* part_user : *part_users) {
        enqueue_folded(part_user);
      }
    } else {
      // Reaching an undecomposed IR node reaches any part of it (its inputs
      // feed its decomposition) as well as its folded peers.
      if (current_parent == to_parent) {
        return true;
      }
      enqueue_folded(current_parent);
    }

    // Traverse users of `current_parent` (and, for a decomposed part of a
    // destination that previously absorbed undecomposed sources, users of
    // those sources).
    auto traverse_parent_users = [&](Node* parent_node) {
      for (Node* parent_user : *nda.GetInfo(parent_node)) {
        // Ignore reflexivity; part level nda handles when both parts belong to
        // the same parent node.
        if (parent_user == parent_node) {
          continue;
        }
        if (parent_user == to_parent) {
          return true;
        }
        enqueue_folded(parent_user);
      }
      return false;
    };
    if (traverse_parent_users(current_parent)) {
      return true;
    }
    if (current_part != current_parent) {
      for (Node* prior_parent :
           folded_parts.FindOtherParentsInGroup(current_parent)) {
        if (traverse_parent_users(prior_parent)) {
          return true;
        }
      }
    }
  }
  return false;
}

// Returns true if folding `from` into `(to_node, to_part)` alongside
// `legal_froms` would chain nodes onto the same hardware node/part that are not
// mutually exclusive.
bool HasPriorFoldingChainConflict(
    const NaryFoldingAction::NodeVisibility& from, Node* to_node, Node* to_part,
    absl::Span<const NaryFoldingAction::NodeVisibility> legal_froms,
    FoldedNodeGroups& folded_part_groups,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity) {
  auto any_in_group = [&](Node* key, auto&& pred) {
    auto parts = folded_part_groups.FindParts(key);
    return parts.has_value() && absl::c_any_of(*parts, [&](Node* member_part) {
             return pred(folded_part_groups.ParentOf(member_part));
           });
  };
  auto any_member = [&](Node* node, Node* part, auto&& pred) {
    bool part_matches = folded_part_groups.FindParts(part).has_value()
                            ? any_in_group(part, pred)
                            : pred(node);
    return part_matches || (part != node && any_in_group(node, pred));
  };
  auto conflicts_with_from = [&](Node* peer_node, Node* peer_part) {
    return any_member(from.node, from.GetNodeOrPart(), [&](Node* from_member) {
      return any_member(peer_node, peer_part, [&](Node* peer_member) {
        if (!mutual_exclusivity.contains({from_member, peer_member})) {
          VLOG(4) << "      Excluding chained folding between "
                  << from.node->ToString() << " and " << peer_node->ToString()
                  << " because " << from_member->ToString()
                  << " conflicts with " << peer_member->ToString();
          return true;
        }
        return false;
      });
    });
  };
  return conflicts_with_from(to_node, to_part) ||
         absl::c_any_of(legal_froms,
                        [&](const NaryFoldingAction::NodeVisibility& sibling) {
                          return conflicts_with_from(sibling.node,
                                                     sibling.GetNodeOrPart());
                        });
}

// Returns true if folding `from` creates a dependency cycle with `(to_node,
// to_part)` or any previously accepted source in `legal_froms`.
absl::StatusOr<bool> DoesSourceCauseCycle(
    const NaryFoldingAction::NodeVisibility& from, Node* to_node, Node* to_part,
    absl::Span<const NaryFoldingAction::NodeVisibility> legal_froms,
    const NodeBackwardDependencyAnalysis& nda,
    FoldedNodeGroups& folded_part_groups, FunctionNdaMap& decomp_ndas) {
  Node* source_part = from.GetNodeOrPart();
  auto causes_cycle_with = [&](Node* other_part,
                               Node* other_parent) -> absl::StatusOr<bool> {
    XLS_ASSIGN_OR_RETURN(
        bool forward,
        WillToUseFrom(source_part, from.node, other_part, other_parent, nda,
                      folded_part_groups, decomp_ndas));
    if (forward) {
      return true;
    }
    return WillToUseFrom(other_part, other_parent, source_part, from.node, nda,
                         folded_part_groups, decomp_ndas);
  };
  auto log_and_return = [&]() {
    VLOG(4) << "      Excluding the following source because it causes a"
               "use-chain between source and destination to become a cycle";
    VLOG(4) << "        Source removed = " << from.node->ToString();
    return true;
  };
  XLS_ASSIGN_OR_RETURN(bool cycle_with_to, causes_cycle_with(to_part, to_node));
  if (cycle_with_to) {
    return log_and_return();
  }
  for (const NaryFoldingAction::NodeVisibility& prior_from : legal_froms) {
    XLS_ASSIGN_OR_RETURN(
        bool cycle_with_sibling,
        causes_cycle_with(prior_from.GetNodeOrPart(), prior_from.node));
    if (cycle_with_sibling) {
      return log_and_return();
    }
  }
  return false;
}

// Clones equivalence mappings for given from nodes and the `folding` to node.
absl::StatusOr<NodeToMappings> CloneEquivalenceMappings(
    const NaryFoldingAction& folding,
    absl::Span<const NaryFoldingAction::NodeVisibility> subset_of_froms) {
  NodeToMappings legal_mappings;
  auto clone_if_exists = [&](Node* key) -> absl::StatusOr<bool> {
    if (auto map_it = folding.mappings().find(key);
        map_it != folding.mappings().end()) {
      auto [it, inserted] = legal_mappings.try_emplace(key);
      XLS_RET_CHECK(inserted);
      it->second = map_it->second->Clone();
      return true;
    }
    return false;
  };
  for (const NaryFoldingAction::NodeVisibility& from : subset_of_froms) {
    XLS_ASSIGN_OR_RETURN(bool cloned, clone_if_exists(from.GetNodeOrPart()));
    XLS_RET_CHECK(cloned);
  }
  XLS_RETURN_IF_ERROR(clone_if_exists(folding.GetToOrPart()).status());
  return legal_mappings;
}

// Returns the destination node resulting from an undecomposed `folding`
// (either its equivalence-mapped virtual destination or `GetTo()` itself).
Node* DestinationAfterFold(const NaryFoldingAction& folding) {
  Node* to_node = folding.GetTo();
  if (auto it = folding.mappings().find(to_node);
      it != folding.mappings().end()) {
    return it->second->dst();
  }
  return to_node;
}

struct ActionTiming {
  int64_t delay_increase = 0;
  double delay_spread = 0.0;
};

// Returns the delay increase and delay spread for the given folding action.
ActionTiming ComputeActionTiming(const NaryFoldingAction& folding,
                                 const NodeOrPartDelay& node_delay) {
  int64_t to_delay = node_delay.GetToDelay(folding);

  double delay_spread = 0.0;
  // Estimate the delay increase for the destination of the folding.
  int64_t min_delay = to_delay;
  int64_t max_delay = to_delay;
  for (const NaryFoldingAction::NodeVisibility& from : folding.GetFrom()) {
    int64_t from_delay = node_delay.GetFromDelay(from);
    delay_spread += SquaredDelayDifference(from_delay, to_delay);
    min_delay = std::min(min_delay, from_delay);
    max_delay = std::max(max_delay, from_delay);
  }
  return ActionTiming{
      .delay_increase = max_delay - min_delay,
      .delay_spread = delay_spread,
  };
}

absl::StatusOr<std::pair<std::vector<std::unique_ptr<NaryFoldingAction>>, bool>>
LegalizeSequenceOfFoldingImpl(
    absl::Span<const NaryFoldingAction* const>
        potential_folding_actions_to_perform,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const NodeBackwardDependencyAnalysis& nda,
    absl::optional_ref<const AreaEstimator> area_estimator,
    const ResourceSharingPass::Config& config,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const NodeOrPartDelay* node_delay = nullptr) {
  if (potential_folding_actions_to_perform.empty()) {
    return std::make_pair(std::vector<std::unique_ptr<NaryFoldingAction>>(),
                          false);
  }
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;
  bool modified = false;
  uint64_t remaining_delay_budget = config.max_delay_increase;

  // Track which nodes/parts are folded together for both mutual exclusivity
  // conflict and cycle detection.
  FoldedNodeGroups folded_part_groups;
  FunctionNdaMap decomp_ndas;

  // Remove folding actions (via removing either a whole n-ary folding or a
  // subset of the froms of a given n-ary folding) that overlaps.
  //
  // Notice that the overlap depends on the specific order chosen between the
  // n-ary folding actions. We iterate over the n-ary folding actions in
  // descending order based on the amount of area they save to give priority to
  // those that will have a bigger positive impact.
  VLOG(3) << "  Remove overlapping folding actions";
  absl::flat_hash_set<Node*> prior_source_parts;
  absl::flat_hash_set<Node*> prior_dest_parts;
  // Maps each parent IR node to the decomposition FunctionBase* committed by
  // prior accepted foldings, or nullptr if used undecomposed.
  absl::flat_hash_map<Node*, const FunctionBase*> node_decomposition;
  // Maps a node that was the destination of a prior undecomposed fold to the
  // destination node resulting from that fold (original or equivalence-mapped).
  absl::flat_hash_map<Node*, Node*> destination_after_undecomposed_fold;
  auto decomposition_of =
      [](const std::optional<CompositionPart>& comp) -> const FunctionBase* {
    return comp.has_value() ? comp->part->function_base() : nullptr;
  };
  auto has_incompatible_decomposition =
      [&](Node* node, const std::optional<CompositionPart>& comp) {
        auto it = node_decomposition.find(node);
        if (it == node_decomposition.end()) {
          return comp.has_value() &&
                 !comp->mapping->src()->IsDefinitelyEqualTo(node);
        }
        return it->second != decomposition_of(comp);
      };
  // Allows decomposing a node that was previously the destination of an
  // undecomposed fold.
  auto can_decompose_destination_after_undecomposed_fold =
      [&](Node* destination, const std::optional<CompositionPart>& comp) {
        if (!comp.has_value() || prior_source_parts.contains(destination)) {
          return false;
        }
        auto decomp_it = node_decomposition.find(destination);
        auto after_it = destination_after_undecomposed_fold.find(destination);
        return decomp_it != node_decomposition.end() &&
               decomp_it->second == nullptr &&
               after_it != destination_after_undecomposed_fold.end() &&
               comp->mapping->src()->IsDefinitelyEqualTo(after_it->second);
      };
  for (const NaryFoldingAction* folding :
       potential_folding_actions_to_perform) {
    // Print the n-ary folding
    VLOG(3) << "";
    VLOG(3) << "    To: " << folding->GetTo()->ToString();
    for (const NaryFoldingAction::NodeVisibility& from : folding->GetFrom()) {
      VLOG(3) << "      From: " << from.node->ToString();
    }
    std::optional<double> area_saved_without_overhead = folding->area_saved();
    if (area_saved_without_overhead.has_value()) {
      VLOG(2) << "      Area savings = " << *area_saved_without_overhead;
    }

    Node* to_node = folding->GetTo();
    Node* to_part = folding->GetToOrPart();

    // Even if safe, the current n-ary fold destination is also the destination
    // of a previous fold, which was more valuable since foldings have been
    // sorted by importance in descending order, or uses a different
    // decomposition than an earlier accepted fold on `to_node`.
    // NOTE: performing both folds is not ideal; if it was, the current fold's
    // nodes would have been merged with the previous fold's nodes upon the
    // construction of these n-ary folding actions.
    if (prior_dest_parts.contains(to_part) ||
        (has_incompatible_decomposition(to_node, folding->to_composition()) &&
         !can_decompose_destination_after_undecomposed_fold(
             to_node, folding->to_composition()))) {
      modified = true;
      continue;
    }

    // Check all sources of the current n-ary folding
    std::vector<NaryFoldingAction::NodeVisibility> legal_froms;
    legal_froms.reserve(folding->GetNumberOfFroms());
    double area_saved = area_saved_without_overhead.value_or(0.0);
    auto deduct_source_area = [&](Node* source_part) -> absl::Status {
      if (area_estimator.has_value()) {
        XLS_ASSIGN_OR_RETURN(
            double area_of_source,
            area_estimator->GetOperationAreaInSquareMicrons(source_part));
        area_saved -= area_of_source;
      }
      return absl::OkStatus();
    };
    for (const NaryFoldingAction::NodeVisibility& from : folding->GetFrom()) {
      Node* source = from.node;
      Node* source_part = from.GetNodeOrPart();
      // Ensure `source` isn't folded into multiple destinations (unless
      // decomposed, in which case distinct parts can fold separately), uses a
      // consistent decomposition, and does not decompose a prior undecomposed
      // destination as a source (earlier sources folded into it only excluded
      // that destination, not this action's destination).
      if (prior_source_parts.contains(source_part) ||
          has_incompatible_decomposition(source, from.composition) ||
          (from.composition.has_value() &&
           destination_after_undecomposed_fold.contains(source))) {
        VLOG(4)
            << "      Excluding the following source because it was already "
               "considered as a source of a previous n-ary folding action: ";
        VLOG(4) << "        " << source->ToString();

        XLS_RETURN_IF_ERROR(deduct_source_area(source_part));
        modified = true;
        continue;
      }

      // Ensure any folding chains via `to_node`, `source`, or previously
      // accepted siblings in `legal_froms` are valid.
      if (HasPriorFoldingChainConflict(from, to_node, to_part, legal_froms,
                                       folded_part_groups,
                                       mutual_exclusivity)) {
        XLS_RETURN_IF_ERROR(deduct_source_area(source_part));
        modified = true;
        continue;
      }

      // Ensure folding `source` into `to_node` does not create a cycle.
      XLS_ASSIGN_OR_RETURN(
          bool causes_cycle,
          DoesSourceCauseCycle(from, to_node, to_part, legal_froms, nda,
                               folded_part_groups, decomp_ndas));
      if (causes_cycle) {
        XLS_RETURN_IF_ERROR(deduct_source_area(source_part));
        modified = true;
        continue;
      }

      // The current from is legal
      legal_froms.push_back(from);
    }

    // When decomposing a destination that already absorbed sources from prior
    // undecomposed folds, recompute source visibilities to exclude those prior
    // sources as well.
    if (!legal_froms.empty() && folding->to_composition().has_value()) {
      std::vector<Node*> prior_sources_of_destination =
          folded_part_groups.FindOtherParentsInGroup(to_node);
      if (!prior_sources_of_destination.empty()) {
        XLS_ASSIGN_OR_RETURN(
            std::vector<NaryFoldingAction::NodeVisibility> visible_froms,
            BuildVisibilitiesForSourcesOfDestination(
                legal_froms, to_node, prior_sources_of_destination, visibility,
                config));

        // Deduct area of sources that are no longer legal.
        if (visible_froms.size() < legal_froms.size()) {
          size_t kept_idx = 0;
          for (const NaryFoldingAction::NodeVisibility& from : legal_froms) {
            if (kept_idx < visible_froms.size() &&
                visible_froms[kept_idx].GetNodeOrPart() ==
                    from.GetNodeOrPart()) {
              ++kept_idx;
              continue;
            }
            XLS_RETURN_IF_ERROR(deduct_source_area(from.GetNodeOrPart()));
          }
          modified = true;
        }
        legal_froms = std::move(visible_froms);
      }
    }
    if (legal_froms.empty()) {
      VLOG(4) << "      Excluding the current n-ary folding because it has no "
                 "sources left";
      modified = true;
      continue;
    }

    // The current n-ary folding is worth considering. Allocate a new n-ary
    // folding to capture it, cloning mappings for legal sources.
    XLS_ASSIGN_OR_RETURN(NodeToMappings legal_mappings,
                         CloneEquivalenceMappings(*folding, legal_froms));

    std::unique_ptr<NaryFoldingAction> new_folding =
        std::make_unique<NaryFoldingAction>(
            std::move(legal_froms), to_node, folding->GetToVisibilityEdges(),
            area_saved, std::move(legal_mappings), folding->to_composition());

    if (node_delay != nullptr) {
      uint64_t delay_increase =
          ComputeActionTiming(*new_folding, *node_delay).delay_increase;
      if (delay_increase > remaining_delay_budget) {
        modified = true;
        continue;
      }
      remaining_delay_budget -= delay_increase;
    }

    // Track merged parts and committed decompositions and used parts.
    prior_dest_parts.insert(to_part);
    node_decomposition[to_node] = decomposition_of(folding->to_composition());
    if (!folding->to_composition().has_value()) {
      destination_after_undecomposed_fold[to_node] =
          DestinationAfterFold(*folding);
    }
    for (const NaryFoldingAction::NodeVisibility& from :
         new_folding->GetFrom()) {
      Node* from_part = from.GetNodeOrPart();
      prior_source_parts.insert(from_part);
      node_decomposition[from.node] = decomposition_of(from.composition);
      folded_part_groups.Merge(from_part, from.node, to_part, to_node);
    }

    // Add the current n-ary folding to the list of folding to perform.
    folding_actions_to_perform.push_back(std::move(new_folding));
  }

  return std::make_pair(std::move(folding_actions_to_perform), modified);
}

std::vector<const NaryFoldingAction*> GetNaryFoldingActionPtrs(
    absl::Span<const std::unique_ptr<NaryFoldingAction>> folding_actions) {
  std::vector<const NaryFoldingAction*> action_ptrs;
  action_ptrs.reserve(folding_actions.size());
  for (const std::unique_ptr<NaryFoldingAction>& action : folding_actions) {
    action_ptrs.push_back(action.get());
  }
  return action_ptrs;
}

}  // namespace

absl::StatusOr<std::pair<std::vector<std::unique_ptr<NaryFoldingAction>>, bool>>
ResourceSharingPass::LegalizeSequenceOfFolding(
    absl::Span<const std::unique_ptr<NaryFoldingAction>>
        potential_folding_actions_to_perform,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const NodeBackwardDependencyAnalysis& nda,
    absl::optional_ref<const AreaEstimator> area_estimator,
    const ResourceSharingPass::Config& config,
    const VisibilityAnalyses& visibility) {
  return LegalizeSequenceOfFoldingImpl(
      GetNaryFoldingActionPtrs(potential_folding_actions_to_perform),
      mutual_exclusivity, nda, area_estimator, config, visibility);
}

absl::StatusOr<absl::flat_hash_map<NaryFoldingAction*, double>>
ComputeNaryFoldingNodeAreas(
    absl::Span<const std::unique_ptr<NaryFoldingAction>> folding_actions,
    const AreaEstimator& area_estimator) {
  absl::flat_hash_map<NaryFoldingAction*, double> nary_to_area;
  nary_to_area.reserve(folding_actions.size());
  for (const auto& action : folding_actions) {
    XLS_ASSIGN_OR_RETURN(
        double area,
        area_estimator.GetOperationAreaInSquareMicrons(action->GetToOrPart()));
    for (const NaryFoldingAction::NodeVisibility& from : action->GetFrom()) {
      XLS_ASSIGN_OR_RETURN(
          double from_area,
          area_estimator.GetOperationAreaInSquareMicrons(from.GetNodeOrPart()));
      area += from_area;
    }
    nary_to_area[action.get()] = area;
  }
  return nary_to_area;
}

// Sorts by total node area of the fold descending, ties broken by topo sort.
absl::Status SortFoldingActionsByDescendingNodeArea(
    FunctionBase* f,
    std::vector<std::unique_ptr<NaryFoldingAction>>& folding_actions,
    const absl::flat_hash_map<NaryFoldingAction*, double>& nary_to_area) {
  OptimizationContext context;
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_nodes, context.TopoSort(f));
  absl::flat_hash_map<Node*, int64_t> node_to_topo;
  node_to_topo.reserve(topo_nodes.size());
  for (int64_t i = 0; i < topo_nodes.size(); ++i) {
    node_to_topo[topo_nodes[i]] = i;
  }
  absl::c_sort(
      folding_actions, [&nary_to_area, &node_to_topo](
                           const std::unique_ptr<NaryFoldingAction>& a,
                           const std::unique_ptr<NaryFoldingAction>& b) {
        return std::make_tuple(-nary_to_area.at(a.get()),
                               node_to_topo.at(a->GetTo()), a->GetToId()) <
               std::make_tuple(-nary_to_area.at(b.get()),
                               node_to_topo.at(b->GetTo()), b->GetToId());
      });
  return absl::OkStatus();
}

absl::StatusOr<std::pair<std::vector<std::unique_ptr<NaryFoldingAction>>, bool>>
ResourceSharingPass::LegalizeBinaryFoldingActions(
    FunctionBase* f, absl::Span<BinaryFoldingAction* const> edges_selected,
    const absl::btree_set<MutuallyExclPair>& mutual_exclusivity,
    const VisibilityAnalyses& visibility, const NodeEquivalenceMapper& mapper,
    const AreaEstimator& area_estimator, const Config& config) {
  XLS_RETURN_IF_ERROR(VerifyUniqueCompositionIds(edges_selected));
  absl::btree_map<NodeOrPartId, std::vector<BinaryFoldingAction*>>
      edges_selected_by_destination;
  for (BinaryFoldingAction* edge : edges_selected) {
    edges_selected_by_destination[edge->GetToId()].push_back(edge);
  }

  bool modified = false;
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;
  for (auto& [dest_key, edges_to_dest] : edges_selected_by_destination) {
    XLS_ASSIGN_OR_RETURN(std::optional<NodeToMappings> mappings,
                         CompatibleNaryMappings(edges_to_dest, mapper));
    if (!mappings.has_value()) {
      modified = true;
      continue;
    }
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<NaryFoldingAction> new_action,
                         MakeNaryFoldingAction(edges_to_dest, 10, visibility,
                                               std::move(*mappings), config));
    if (new_action->GetFrom().size() != edges_to_dest.size()) {
      modified = true;
    }
    folding_actions_to_perform.push_back(std::move(new_action));
  }

  XLS_ASSIGN_OR_RETURN(
      (absl::flat_hash_map<NaryFoldingAction*, double> nary_to_area),
      ComputeNaryFoldingNodeAreas(folding_actions_to_perform, area_estimator));
  XLS_RETURN_IF_ERROR(SortFoldingActionsByDescendingNodeArea(
      f, folding_actions_to_perform, nary_to_area));

  XLS_ASSIGN_OR_RETURN(
      (auto [legalized, sequence_modified]),
      LegalizeSequenceOfFolding(folding_actions_to_perform, mutual_exclusivity,
                                *visibility.nda_backwards, std::nullopt, config,
                                visibility));
  return std::make_pair(std::move(legalized), modified || sequence_modified);
}

namespace {

using NaryFolds = std::vector<std::unique_ptr<NaryFoldingAction>>;
// Each function key is a temporary function created by an equivalence mapper to
// represent how a folded node is decomposed.
using DecompOverheadMap = absl::flat_hash_map<FunctionBase*, double>;

// Sorts folding entries in descending order of score (usually a function of
// area), breaking ties by timing impact (a function of delay increase and delay
// spread), then destination node/part ID, then source node/part IDs.
template <typename T, typename ScoreFn, typename ActionFn, typename TimingFn>
void SortFoldingsByDescendingScoreThenDelayAndNodeId(std::vector<T>& items,
                                                     ScoreFn score,
                                                     ActionFn representative,
                                                     TimingFn timing) {
  absl::c_stable_sort(items, [&](const T& item0, const T& item1) -> bool {
    // Prioritize folding actions with higher score.
    auto score_f0 = score(item0);
    auto score_f1 = score(item1);
    if (score_f0 > score_f1) {
      return true;
    }
    if (score_f0 < score_f1) {
      return false;
    }
    CHECK(score_f0 == score_f1);

    // The two folding actions given as input have the same score.
    // Prioritize folding actions that have:
    // - a smaller square distance between the delays of the IR nodes involved
    //   in them that have sources, and
    // - a smaller perturbation to the destination of the folding action.
    const NaryFoldingAction& f0 = representative(item0);
    const NaryFoldingAction& f1 = representative(item1);
    ActionTiming t0 = timing(f0);
    ActionTiming t1 = timing(f1);
    int64_t f0_id = f0.GetTo()->id();
    int64_t f1_id = f1.GetTo()->id();
    constexpr double kDelayDeltaWeight =
        1.01;  // We care more about the delay
               // increase to the destination of the
               // folding action than the delay spread.
    double f0_delay_total =
        (static_cast<double>(t0.delay_increase) * kDelayDeltaWeight) +
        t0.delay_spread;
    double f1_delay_total =
        (static_cast<double>(t1.delay_increase) * kDelayDeltaWeight) +
        t1.delay_spread;

    // Certain nodes (Add and DynamicBitSlice) behave differently than others.
    // They tend to lead to better area savings even when their folding leads to
    // higher delay spread. We ignore their delay information as those with
    // higher delay spread still can yield better area savings, and we
    // prioritize larger node IDs to maintain pre-existing arbitrary behavior.
    if (f0.GetTo()->OpIn({Op::kAdd, Op::kDynamicBitSlice})) {
      f0_delay_total = 0;
      f0_id *= -1;
    }
    if (f1.GetTo()->OpIn({Op::kAdd, Op::kDynamicBitSlice})) {
      f1_delay_total = 0;
      f1_id *= -1;
    }

    if (auto cmp = std::make_tuple(f0_delay_total, f0_id, f0.GetToId()) <=>
                   std::make_tuple(f1_delay_total, f1_id, f1.GetToId());
        cmp != 0) {
      return cmp < 0;
    }

    // Tie break on source nodes.
    return absl::c_lexicographical_compare(
        f0.GetFrom(), f1.GetFrom(),
        [](const NaryFoldingAction::NodeVisibility& a,
           const NaryFoldingAction::NodeVisibility& b) {
          return a.GetNodeOrPartId() < b.GetNodeOrPartId();
        });
  });
}

// Visits each decomposition function referenced by `action`. Yields the same
// function more than once if `action` folds 2+ parts of one decomposition.
void ForEachActionDecomp(const NaryFoldingAction& action,
                         absl::FunctionRef<void(FunctionBase*)> visitor) {
  if (action.to_composition().has_value()) {
    visitor(action.to_composition()->part->function_base());
  }
  for (const NaryFoldingAction::NodeVisibility& from : action.GetFrom()) {
    if (from.composition.has_value()) {
      visitor(from.composition->part->function_base());
    }
  }
}

// Returns unique decomposition functions referenced by `action` in
// `ForEachActionDecomp` visitation order.
std::vector<FunctionBase*> ActionDecompFuncs(const NaryFoldingAction& action) {
  std::vector<FunctionBase*> decomps;
  absl::flat_hash_set<FunctionBase*> seen;
  ForEachActionDecomp(action, [&](FunctionBase* decomp_fn) {
    if (seen.insert(decomp_fn).second) {
      decomps.push_back(decomp_fn);
    }
  });
  return decomps;
}

// Computes area overhead once per temporary decomposition function; ensures
// profitability checks do not double count shared overheads.
absl::StatusOr<DecompOverheadMap> ComputeDecompOverheads(
    const FoldingGraph& folding_graph, const AreaEstimator& area_estimator) {
  DecompOverheadMap decomp_overheads;
  auto record =
      [&](const std::optional<CompositionPart>& comp) -> absl::Status {
    if (!comp.has_value()) {
      return absl::OkStatus();
    }
    FunctionBase* decomp_fn = comp->part->function_base();
    auto [it, inserted] = decomp_overheads.try_emplace(decomp_fn, 0.0);
    if (!inserted) {
      return absl::OkStatus();
    }
    Node* decomp_src = comp->mapping->src();
    XLS_ASSIGN_OR_RETURN(
        double overhead,
        comp->mapping->EstimateAreaOverhead(
            area_estimator, decomp_src->operands(), decomp_src));
    it->second = overhead;
    return absl::OkStatus();
  };
  for (const BinaryFoldingAction* edge : folding_graph.GetEdges()) {
    XLS_RETURN_IF_ERROR(record(edge->to_composition()));
    XLS_RETURN_IF_ERROR(record(edge->from_composition()));
  }
  return decomp_overheads;
}

// A connected component of folding actions sharing temporary decomposition
// functions (`part->function_base()`) across sources/destinations. Individual
// action `area_saved()` only account for node/part savings. `net_area_saved`
// accounts for both decomposition overheads and all fold's `area_saved()`.
struct FoldingGroup {
  NaryFolds actions;
  double net_area_saved = 0.0;
};

struct DecompGroupScore {
  // Total area saved if performing all folds in the group after decomposing.
  double area_saved = 0.0;
  // The cost in area of decomposing if no sharing is performed.
  double decomp_overhead = 0.0;
  // Decomposition with the lowest margin (`incident_fold_savings -
  // decomp_overhead`), or `nullptr` when the group has no decomposed actions.
  FunctionBase* worst_decomp = nullptr;
  // When `worst_decomp_margin < 0`, assuming non-negative overheads, dropping
  // `worst_decomp` strictly increases net area saved.
  double worst_decomp_margin = 0.0;

  double net_area_saved() const { return area_saved - decomp_overhead; }
};

// Partitions `folding_actions` into connected components by shared temporary
// decomposition functions. Ensures determinism by preserving the order the
// foldings are passed in.
template <typename ActionPtr>
std::vector<std::vector<ActionPtr>> GroupActionsBySharedDecomp(
    std::vector<ActionPtr> folding_actions) {
  if (folding_actions.empty()) {
    return {};
  }

  // Union decomposition functions that both are used by the same folding.
  UnionFind<FunctionBase*> decomp_uf;
  std::vector<FunctionBase*> first_decomp(folding_actions.size(), nullptr);
  for (size_t i = 0; i < folding_actions.size(); ++i) {
    for (FunctionBase* decomp_fn : ActionDecompFuncs(*folding_actions[i])) {
      decomp_uf.Insert(decomp_fn);
      if (first_decomp[i] == nullptr) {
        first_decomp[i] = decomp_fn;
      } else {
        decomp_uf.Union(first_decomp[i], decomp_fn);
      }
    }
  }

  // Group folding actions by union-ed set of decomposition functions.
  std::vector<std::vector<ActionPtr>> groups;
  absl::flat_hash_map<FunctionBase*, size_t> root_to_group;
  for (size_t i = 0; i < folding_actions.size(); ++i) {
    if (first_decomp[i] == nullptr) {
      groups.emplace_back().push_back(std::move(folding_actions[i]));
      continue;
    }
    FunctionBase* root = decomp_uf.Find(first_decomp[i]);
    auto [it, inserted] = root_to_group.try_emplace(root, groups.size());
    if (inserted) {
      groups.emplace_back();
    }
    groups[it->second].push_back(std::move(folding_actions[i]));
  }
  return groups;
}

// Tallies area saved by a group of foldings actions, the decomposition
// overheads that are needed to perform the folds, and the decomposition with
// the smallest net area saved after decomposing/enabling folds in the group.
DecompGroupScore ScoreDecompGroup(
    absl::Span<const std::unique_ptr<NaryFoldingAction>> actions,
    const DecompOverheadMap& decomp_overheads) {
  double area_saved = 0.0;
  double total_decomp_overhead = 0.0;
  std::vector<FunctionBase*> decomp_order;
  absl::flat_hash_map<FunctionBase*, double> incident_fold_savings_by_decomp;
  for (const std::unique_ptr<NaryFoldingAction>& action : actions) {
    double action_area = action->area_saved();
    area_saved += action_area;
    for (FunctionBase* decomp_fn : ActionDecompFuncs(*action)) {
      auto [it, inserted] =
          incident_fold_savings_by_decomp.try_emplace(decomp_fn, 0.0);
      if (inserted) {
        decomp_order.push_back(decomp_fn);
        total_decomp_overhead += decomp_overheads.at(decomp_fn);
      }
      it->second += action_area;
    }
  }

  FunctionBase* worst_decomp = nullptr;
  double worst_decomp_margin = 0.0;
  for (FunctionBase* decomp_fn : decomp_order) {
    double incident_fold_savings =
        incident_fold_savings_by_decomp.at(decomp_fn);
    double decomp_overhead = decomp_overheads.at(decomp_fn);
    double margin = incident_fold_savings - decomp_overhead;
    if (worst_decomp == nullptr || margin < worst_decomp_margin) {
      worst_decomp = decomp_fn;
      worst_decomp_margin = margin;
    }
  }
  return DecompGroupScore{
      .area_saved = area_saved,
      .decomp_overhead = total_decomp_overhead,
      .worst_decomp = worst_decomp,
      .worst_decomp_margin = worst_decomp_margin,
  };
}

// Partitions `actions` into connected components by shared decomposition and
// keeps components whose net area saved (`area_saved - decomp_overhead`) meets
// `min_area_savings` and whose decompositions each have non-negative margin.
// Dropping negative-margin decompositions also drops actions that depend on it.
std::vector<FoldingGroup> PruneUnprofitableDecompositions(
    NaryFolds actions, const DecompOverheadMap& decomp_overheads,
    double min_area_savings) {
  // Preserves the original component's order of foldings.
  std::vector<NaryFolds> worklist;
  auto enqueue_components = [&](NaryFolds items) {
    std::vector<NaryFolds> groups =
        GroupActionsBySharedDecomp(std::move(items));
    worklist.insert(worklist.end(), std::make_move_iterator(groups.rbegin()),
                    std::make_move_iterator(groups.rend()));
  };
  enqueue_components(std::move(actions));

  std::vector<FoldingGroup> profitable;
  while (!worklist.empty()) {
    NaryFolds component = std::move(worklist.back());
    worklist.pop_back();

    DecompGroupScore score = ScoreDecompGroup(component, decomp_overheads);
    if (score.worst_decomp == nullptr ||
        (score.net_area_saved() >= min_area_savings &&
         score.worst_decomp_margin >= 0)) {
      profitable.push_back(FoldingGroup{
          .actions = std::move(component),
          .net_area_saved = score.net_area_saved(),
      });
      continue;
    }

    std::erase_if(component,
                  [&](const std::unique_ptr<NaryFoldingAction>& action) {
                    return absl::c_linear_search(ActionDecompFuncs(*action),
                                                 score.worst_decomp);
                  });
    enqueue_components(std::move(component));
  }
  return profitable;
}

// Legalizes and scores each candidate group — standalone undecomposed folds,
// standalone decomposed groups, and undecomposed folds paired before compatible
// decompositions on the same destination — sorts them by net area saved, and
// legalizes the flattened sequence.
struct PartitionedFoldingActions {
  std::vector<const NaryFoldingAction*> undecomposed_folds;
  std::vector<std::vector<const NaryFoldingAction*>> decomposed_groups;
  absl::flat_hash_map<Node*, std::vector<size_t>>
      decomposed_groups_by_destination;
};

PartitionedFoldingActions PartitionActionsByDecomposition(
    absl::Span<const std::unique_ptr<NaryFoldingAction>> actions) {
  PartitionedFoldingActions result;
  for (std::vector<const NaryFoldingAction*>& group :
       GroupActionsBySharedDecomp(GetNaryFoldingActionPtrs(actions))) {
    if (ActionDecompFuncs(*group.front()).empty()) {
      result.undecomposed_folds.push_back(group.front());
      continue;
    }
    size_t group_idx = result.decomposed_groups.size();
    absl::flat_hash_set<Node*> seen_destinations;
    for (const NaryFoldingAction* action : group) {
      if (action->to_composition().has_value() &&
          seen_destinations.insert(action->GetTo()).second) {
        result.decomposed_groups_by_destination[action->GetTo()].push_back(
            group_idx);
      }
    }
    result.decomposed_groups.push_back(std::move(group));
  }
  return result;
}

absl::StatusOr<NaryFolds> OrderAndLegalizeProfitableGroups(
    absl::Span<const std::unique_ptr<NaryFoldingAction>> actions,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const NodeBackwardDependencyAnalysis& nda,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const AreaEstimator& area_estimator, const NodeOrPartDelay& node_delay,
    const DecompOverheadMap& decomp_overheads,
    const ResourceSharingPass::Config& config) {
  PartitionedFoldingActions partitioned =
      PartitionActionsByDecomposition(actions);

  struct RankedGroup {
    std::vector<const NaryFoldingAction*> actions;
    double net_area_saved = 0.0;
  };
  std::vector<RankedGroup> ranked_groups;
  // Keeps newly legalized candidate actions alive until final legalization.
  std::vector<NaryFolds> owned_candidates;
  auto push_owned_group = [&](NaryFolds group_actions, double net_area_saved) {
    std::vector<const NaryFoldingAction*> ptrs =
        GetNaryFoldingActionPtrs(group_actions);
    owned_candidates.push_back(std::move(group_actions));
    ranked_groups.push_back(RankedGroup{
        .actions = std::move(ptrs),
        .net_area_saved = net_area_saved,
    });
  };

  // Legalizes `candidate_ptrs` and prunes unprofitable decompositions via
  // `PruneUnprofitableDecompositions` (which isolates undecomposed folds into
  // their own component so they never subsidize a follow-up decomposition).
  auto evaluate_candidate_group =
      [&](absl::Span<const NaryFoldingAction* const> candidate_ptrs,
          bool has_undecomposed_prefix) -> absl::Status {
    XLS_ASSIGN_OR_RETURN((auto [legalized, unused]),
                         LegalizeSequenceOfFoldingImpl(
                             candidate_ptrs, mutual_exclusivity, nda,
                             area_estimator, config, visibility, &node_delay));
    if (has_undecomposed_prefix &&
        (legalized.size() <= 1 || legalized[0]->to_composition().has_value())) {
      return absl::OkStatus();
    }
    std::vector<FoldingGroup> kept = PruneUnprofitableDecompositions(
        std::move(legalized), decomp_overheads, config.min_area_savings);
    if (!has_undecomposed_prefix) {
      for (FoldingGroup& group : kept) {
        push_owned_group(std::move(group.actions), group.net_area_saved);
      }
      return absl::OkStatus();
    }
    // Require at least one follow-up decomposition component to survive on its
    // own margin alongside the leading undecomposed fold.
    if (kept.size() <= 1) {
      return absl::OkStatus();
    }
    double bundle_area = 0.0;
    NaryFolds bundle_actions;
    for (FoldingGroup& group : kept) {
      bundle_area += group.net_area_saved;
      bundle_actions.insert(bundle_actions.end(),
                            std::make_move_iterator(group.actions.begin()),
                            std::make_move_iterator(group.actions.end()));
    }
    push_owned_group(std::move(bundle_actions), bundle_area);
    return absl::OkStatus();
  };

  for (const NaryFoldingAction* fold : partitioned.undecomposed_folds) {
    if (auto it =
            partitioned.decomposed_groups_by_destination.find(fold->GetTo());
        it != partitioned.decomposed_groups_by_destination.end()) {
      Node* destination = fold->GetTo();
      Node* destination_after_fold = DestinationAfterFold(*fold);
      for (size_t group_idx : it->second) {
        const std::vector<const NaryFoldingAction*>& group =
            partitioned.decomposed_groups[group_idx];
        bool has_matching_decomp = absl::c_any_of(
            group,
            [destination, destination_after_fold](const NaryFoldingAction* a) {
              return a->GetTo() == destination &&
                     a->to_composition().has_value() &&
                     a->to_composition()->mapping->src()->IsDefinitelyEqualTo(
                         destination_after_fold);
            });
        if (!has_matching_decomp) {
          continue;
        }
        std::vector<const NaryFoldingAction*> combined = {fold};
        combined.reserve(1 + group.size());
        combined.insert(combined.end(), group.begin(), group.end());
        XLS_RETURN_IF_ERROR(evaluate_candidate_group(
            combined, /*has_undecomposed_prefix=*/true));
      }
    }
    ranked_groups.push_back(RankedGroup{
        .actions = {fold},
        .net_area_saved = fold->area_saved(),
    });
  }

  for (const std::vector<const NaryFoldingAction*>& group :
       partitioned.decomposed_groups) {
    XLS_RETURN_IF_ERROR(
        evaluate_candidate_group(group, /*has_undecomposed_prefix=*/false));
  }

  SortFoldingsByDescendingScoreThenDelayAndNodeId(
      ranked_groups, [](const RankedGroup& g) { return g.net_area_saved; },
      [](const RankedGroup& g) -> const NaryFoldingAction& {
        return *g.actions.front();
      },
      [&](const NaryFoldingAction& f) {
        return ComputeActionTiming(f, node_delay);
      });

  std::vector<const NaryFoldingAction*> ordered;
  for (const RankedGroup& group : ranked_groups) {
    ordered.insert(ordered.end(), group.actions.begin(), group.actions.end());
  }
  XLS_ASSIGN_OR_RETURN((auto [legalized, unused]),
                       LegalizeSequenceOfFoldingImpl(
                           ordered, mutual_exclusivity, nda, area_estimator,
                           config, visibility, &node_delay));
  return std::move(legalized);
}

// Returns all unique temporary decomposition functions referenced by `actions`.
absl::flat_hash_set<FunctionBase*> CollectDecomps(
    absl::Span<const std::unique_ptr<NaryFoldingAction>> actions) {
  absl::flat_hash_set<FunctionBase*> decomps;
  for (const std::unique_ptr<NaryFoldingAction>& action : actions) {
    ForEachActionDecomp(
        *action, [&](FunctionBase* decomp_fn) { decomps.insert(decomp_fn); });
  }
  return decomps;
}

// Removes all actions referencing any decomposition in `decomps_to_drop` and
// returns the number of removed actions.
size_t EraseActionsWithDecomps(
    NaryFolds& actions,
    const absl::flat_hash_set<FunctionBase*>& decomps_to_drop) {
  return std::erase_if(
      actions, [&](const std::unique_ptr<NaryFoldingAction>& action) {
        bool dropped = false;
        ForEachActionDecomp(*action, [&](FunctionBase* decomp_fn) {
          dropped |= decomps_to_drop.contains(decomp_fn);
        });
        return dropped;
      });
}

// Applies `PruneUnprofitableDecompositions` per connected group. Stops at the
// first group that drops any decomposition and returns those pruned
// decompositions so the caller can remove them from candidates and re-legalize
// before judging lower-ranked groups.
std::pair<NaryFolds, absl::flat_hash_set<FunctionBase*>>
PruneUnprofitableGroups(NaryFolds legalized,
                        const DecompOverheadMap& decomp_overheads,
                        const ResourceSharingPass::Config& config) {
  NaryFolds selected;
  for (NaryFolds& group : GroupActionsBySharedDecomp(std::move(legalized))) {
    absl::flat_hash_set<FunctionBase*> group_decomps = CollectDecomps(group);

    absl::flat_hash_set<FunctionBase*> kept_decomps;
    for (FoldingGroup& kept : PruneUnprofitableDecompositions(
             std::move(group), decomp_overheads, config.min_area_savings)) {
      for (std::unique_ptr<NaryFoldingAction>& action : kept.actions) {
        ForEachActionDecomp(*action, [&](FunctionBase* decomp_fn) {
          kept_decomps.insert(decomp_fn);
        });
        selected.push_back(std::move(action));
      }
    }

    absl::flat_hash_set<FunctionBase*> pruned_decomps;
    for (FunctionBase* decomp_fn : group_decomps) {
      if (!kept_decomps.contains(decomp_fn)) {
        pruned_decomps.insert(decomp_fn);
      }
    }
    if (!pruned_decomps.empty()) {
      return std::make_pair(NaryFolds{}, std::move(pruned_decomps));
    }
  }
  return std::make_pair(std::move(selected),
                        absl::flat_hash_set<FunctionBase*>{});
}

// Legalizes `actions` within `max_delay_increase`. When `decomp_overheads` is
// provided, orders profitable decomposition groups first and drops any
// decomposition pruned after legalization/budgeting so it neither consumes
// delay budget nor evicts lower-ranked folds.
absl::StatusOr<NaryFolds> LegalizeAndFilterByDelayBudget(
    NaryFolds actions,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const NodeBackwardDependencyAnalysis& nda,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const AreaEstimator& area_estimator, const NodeOrPartDelay& node_delay,
    absl::optional_ref<const DecompOverheadMap> decomp_overheads,
    const ResourceSharingPass::Config& config) {
  if (!decomp_overheads.has_value() || decomp_overheads->empty()) {
    XLS_ASSIGN_OR_RETURN(
        (auto [legalized, unused]),
        LegalizeSequenceOfFoldingImpl(GetNaryFoldingActionPtrs(actions),
                                      mutual_exclusivity, nda, area_estimator,
                                      config, visibility, &node_delay));
    return std::move(legalized);
  }

  // Each iteration either finishes with no pruned decompositions or erases at
  // least one candidate action referencing a pruned decomposition.
  while (!actions.empty()) {
    XLS_ASSIGN_OR_RETURN(
        NaryFolds legalized,
        OrderAndLegalizeProfitableGroups(actions, mutual_exclusivity, nda,
                                         visibility, area_estimator, node_delay,
                                         *decomp_overheads, config));
    auto [selected, pruned_decomps] = PruneUnprofitableGroups(
        std::move(legalized), *decomp_overheads, config);
    if (pruned_decomps.empty()) {
      return std::move(selected);
    }
    XLS_RET_CHECK_GT(EraseActionsWithDecomps(actions, pruned_decomps), 0);
  }
  return NaryFolds{};
}

}  // namespace

// This function sorts the folding actions given as input in descending order
// based on the amount of area they save.
void SortFoldingActionsInDescendingOrderOfTheirAreaSavings(
    std::vector<std::unique_ptr<NaryFoldingAction>>& folding_actions,
    TimingAnalysis& ta) {
  SortFoldingsByDescendingScoreThenDelayAndNodeId(
      folding_actions,
      [](const std::unique_ptr<NaryFoldingAction>& f) {
        return f->area_saved();
      },
      [](const std::unique_ptr<NaryFoldingAction>& f)
          -> const NaryFoldingAction& { return *f; },
      [&ta](const NaryFoldingAction& f) {
        return ActionTiming{.delay_increase = ta.GetDelayIncrease(f),
                            .delay_spread = ta.GetDelaySpread(f)};
      });
}

// The edges that fold into the given destination node.
struct DestinationEdges {
  Node* destination;
  std::vector<BinaryFoldingAction*> edges;
};

// Groups folding graph edges by their parent IR destination node (`GetTo()`),
// sorted in descending order of incoming edge count with ties broken by node
// ID. Grouping across both [un]decomposed parts of a parent IR node ensures
// n-ary selection considers competing [un]decomposed foldings on the parent.
std::vector<DestinationEdges> GroupEdgesByDestinationInDescendingInDegreeOrder(
    FoldingGraph* folding_graph) {
  absl::flat_hash_map<Node*, std::vector<BinaryFoldingAction*>>
      edges_by_destination;
  for (BinaryFoldingAction* edge : folding_graph->GetEdges()) {
    edges_by_destination[edge->GetTo()].push_back(edge);
  }
  std::vector<DestinationEdges> grouped;
  grouped.reserve(edges_by_destination.size());
  for (auto& [destination, edges] : edges_by_destination) {
    grouped.push_back(DestinationEdges{
        .destination = destination,
        .edges = std::move(edges),
    });
  }
  absl::c_sort(grouped,
               [](const DestinationEdges& a, const DestinationEdges& b) {
                 if (a.edges.size() != b.edges.size()) {
                   return a.edges.size() > b.edges.size();
                 }
                 return a.destination->id() < b.destination->id();
               });
  return grouped;
}

// This function implements the heuristic that selects the sub-set of legal
// folding actions to perform based on the in-degree of the nodes of the
// folding graph.
// This function is a profitability guard of the resource sharing optimization.
//
// This heuristics works particularly well when folding actions are asymmetric
// and when there is a high correlation between bit-widths of a node and the
// number of compatible nodes that are mutually exclusive with it.
//
// This situation occurs when when multiplications with different bit-widths are
// considered and when many nodes can be folded into the few one that have high
// bit-widths.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
SelectFoldingActionsBasedOnInDegree(
    OptimizationContext& context, FoldingGraph* folding_graph,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const AreaEstimator& area_estimator, const NodeOrPartDelay& node_delay,
    const NodeEquivalenceMapper& eq_mapper,
    const ResourceSharingPass::Config& config,
    VisibilityEstimator* visibility_estimator) {
  std::vector<DestinationEdges> destinations =
      GroupEdgesByDestinationInDescendingInDegreeOrder(folding_graph);

  // Generate a list of all n-ary folding actions starting from targeting as
  // destination the node with the highest in-degree and go through the rest of
  // the nodes (as next potential folding destinations) in descending order of
  // their in-degree.
  VLOG(3) << "  Generate a list of possible n-ary folding actions to perform";
  std::vector<std::unique_ptr<NaryFoldingAction>>
      potential_folding_actions_to_perform;
  for (DestinationEdges& dest : destinations) {
    // Generate the list of profitable n-ary folding actions that have
    // `dest.destination` as destination.
    XLS_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<NaryFoldingAction>>
            foldings_with_n_as_destination,
        ListOfFoldingActionsWithDestination(
            dest.destination, std::move(dest.edges), mutual_exclusivity,
            visibility, area_estimator, node_delay, eq_mapper, config,
            visibility_estimator));

    // Append such list to the list of all profitable n-ary folding actions.
    for (std::unique_ptr<NaryFoldingAction>& folding :
         foldings_with_n_as_destination) {
      if (folding->area_saved() >= config.min_area_savings) {
        potential_folding_actions_to_perform.push_back(std::move(folding));
      }
    }
  }

  // Perform timing analysis, which will be used to decide which folding actions
  // to perform to maximize area while minimizing the risk of making the
  // overall critical path unacceptably worst.
  TimingAnalysis ta{potential_folding_actions_to_perform,
                    node_delay.base_delay()};

  // Filter out folding actions that are likely to generate timing problems
  std::vector<std::unique_ptr<NaryFoldingAction>>
      potential_folding_actions_to_perform_without_timing_problems;
  potential_folding_actions_to_perform_without_timing_problems.reserve(
      potential_folding_actions_to_perform.size());
  for (std::unique_ptr<NaryFoldingAction>& folding :
       potential_folding_actions_to_perform) {
    if (ta.GetDelaySpread(*folding) <= config.max_delay_spread_squared) {
      potential_folding_actions_to_perform_without_timing_problems.push_back(
          std::move(folding));
    }
  }

  // Sort the list of n-ary folding actions to give priority to those that will
  // save more area
  SortFoldingActionsInDescendingOrderOfTheirAreaSavings(
      potential_folding_actions_to_perform_without_timing_problems, ta);
  if (VLOG_IS_ON(5)) {
    VLOG(3) << "  List of all possible n-ary folding actions";
    for (const std::unique_ptr<NaryFoldingAction>& folding :
         potential_folding_actions_to_perform_without_timing_problems) {
      VLOG(5) << "";
      VLOG(5) << "    To [delay=" << node_delay.GetToDelay(*folding) << "] "
              << folding->GetTo()->ToString();
      for (const NaryFoldingAction::NodeVisibility& from : folding->GetFrom()) {
        VLOG(5) << "      From [delay=" << node_delay.GetFromDelay(from) << "] "
                << from.node->ToString();
      }
      VLOG(5) << "      Area savings = " << folding->area_saved();
      VLOG(5) << "      Time analysis = " << ta.GetDelaySpread(*folding) << ","
              << ta.GetDelayIncrease(*folding);
    }
  }

  return potential_folding_actions_to_perform_without_timing_problems;
}

// This function selects all legal n-ary folding actions.
//
// Notice that there is not a single longest sequence of legal n-ary folding
// actions. This is because we cannot have overlapping between such actions and
// therefore multiple longest sequences are possible. This is because there are
// multiple maximum cliques in the folding graph. This function prioritizes the
// longest sequence that is the closest to the one returned by
// @SelectFoldingActionsBasedOnInDegree (i.e., the default profitability guard
// of the resource sharing pass). In more detail,
// @SelectFoldingActionsBasedOnInDegree will always return a sub-sequence of the
// sequence returned by this function.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
SelectAllFoldingActions(
    OptimizationContext& context, FoldingGraph* folding_graph,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const AreaEstimator& area_estimator, const NodeOrPartDelay& node_delay,
    const NodeEquivalenceMapper& eq_mapper,
    const ResourceSharingPass::Config& config,
    VisibilityEstimator* visibility_estimator) {
  std::vector<DestinationEdges> destinations =
      GroupEdgesByDestinationInDescendingInDegreeOrder(folding_graph);

  // Generate a list of all n-ary folding actions starting from targeting as
  // destination the node with the highest in-degree and go through the rest of
  // the nodes (as next potential folding destinations) in descending order of
  // their in-degree.
  VLOG(3) << "  Generate a list of possible n-ary folding actions to perform";
  std::vector<std::unique_ptr<NaryFoldingAction>>
      potential_folding_actions_to_perform;
  const ResourceSharingPass::Config unlimited_delay_area_config{
      .min_area_savings = -std::numeric_limits<double>::infinity(),
      .max_delay_spread_squared = std::numeric_limits<double>::infinity(),
      .max_delay_increase = config.max_delay_increase,
      .max_delay_increase_per_fold = std::numeric_limits<uint64_t>::max(),
      .max_edges_to_handle = config.max_edges_to_handle,
      .max_complexity_for_edge_in_general_visibility_analysis =
          config.max_complexity_for_edge_in_general_visibility_analysis,
      .max_complexity_for_bdd_engine = config.max_complexity_for_bdd_engine,
  };
  const DestinationFoldingLimits unlimited_batches{
      .max_batches = std::numeric_limits<int64_t>::max(),
      .max_batch_size = std::numeric_limits<int64_t>::max(),
  };
  for (DestinationEdges& dest : destinations) {
    // Generate the list of legal n-ary folding actions to the destination.
    XLS_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<NaryFoldingAction>>
                             foldings_with_n_as_destination,
                         ListOfFoldingActionsWithDestination(
                             dest.destination, std::move(dest.edges),
                             mutual_exclusivity, visibility, area_estimator,
                             node_delay, eq_mapper, unlimited_delay_area_config,
                             visibility_estimator, unlimited_batches));

    // Append such list to the list of all profitable n-ary folding actions.
    for (std::unique_ptr<NaryFoldingAction>& folding :
         foldings_with_n_as_destination) {
      potential_folding_actions_to_perform.push_back(std::move(folding));
    }
  }
  if (VLOG_IS_ON(5)) {
    VLOG(3) << "  List of all possible n-ary folding actions";
    for (const std::unique_ptr<NaryFoldingAction>& folding :
         potential_folding_actions_to_perform) {
      VLOG(5) << "";
      VLOG(5) << "    To: " << folding->GetTo()->ToString();
      for (const NaryFoldingAction::NodeVisibility& from : folding->GetFrom()) {
        VLOG(5) << "      From: " << from.node->ToString();
      }
      VLOG(5) << "      Area savings = " << folding->area_saved();
    }
  }

  // Sort the list of n-ary folding actions to give priority to those that will
  // save more area
  TimingAnalysis ta{potential_folding_actions_to_perform,
                    node_delay.base_delay()};
  SortFoldingActionsInDescendingOrderOfTheirAreaSavings(
      potential_folding_actions_to_perform, ta);

  return potential_folding_actions_to_perform;
}

// This function implements the heuristic that randomly selects the sub-set of
// legal folding actions to perform. This function is a profitability guard of
// the resource sharing optimization.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
SelectRandomlyFoldingActions(
    FoldingGraph* folding_graph,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const ResourceSharingPass::Config& config,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const NodeEquivalenceMapper& eq_mapper) {
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;

  // Get all edges of the folding graph
  std::vector<BinaryFoldingAction*> edges = folding_graph->GetEdges();

  // Compute the number of edges we will choose
  uint64_t target_edges = edges.size() * 0.1;

  // Create the PRVG that we will use to select the edges.
  absl::BitGen prvg;

  // Select the sub-set of the edges chosen randomly
  absl::flat_hash_map<Node*, std::vector<uint64_t>> indexes_of_selected_edges;
  for (uint64_t i = 0; i < target_edges; i++) {
    // Choose a new edge
    //
    // Because we want all edges to have equal probability to be chosen, we use
    // the uniform distribution for the PRVG.
    uint64_t index = absl::Uniform(prvg, 0u, edges.size());
    XLS_RET_CHECK_LT(index, edges.size());
    BinaryFoldingAction* edge = edges[index];

    // Keep track of the current edge
    indexes_of_selected_edges[edge->GetToOrPart()].push_back(index);
  }

  // Merge chosen binary folding actions that have the same destination
  std::vector<BinaryFoldingAction*> folds;
  folds.reserve(indexes_of_selected_edges.size());
  for (auto& [destination, indexes] : indexes_of_selected_edges) {
    XLS_RET_CHECK_GT(indexes.size(), 0);
    folds.clear();

    NodeToMappings final_mappings;
    double area_saved = 0.0;
    for (int64_t index : indexes) {
      // Fetch the edge
      BinaryFoldingAction* edge = edges[index];
      if (!absl::c_all_of(folds, [&](auto* fold) {
            return CanFoldTogether(mutual_exclusivity, *edge, *fold);
          })) {
        continue;
      }
      XLS_ASSIGN_OR_RETURN(
          std::optional<NodeToMappings> mappings,
          ResourceSharingPass::CompatibleNaryMappings(folds, edge, eq_mapper));
      if (!mappings.has_value()) {
        continue;
      }
      folds.push_back(edge);
      area_saved += edge->area_saved();
      final_mappings = std::move(mappings.value());
    }
    if (folds.empty()) {
      continue;
    }

    // Create a single n-ary folding action
    std::unique_ptr<NaryFoldingAction> new_action;
    XLS_ASSIGN_OR_RETURN(new_action, ResourceSharingPass::MakeNaryFoldingAction(
                                         folds, area_saved, visibility,
                                         std::move(final_mappings), config));

    // Add the new n-ary folding action to the list of actions to perform
    folding_actions_to_perform.push_back(std::move(new_action));
  }

  return folding_actions_to_perform;
}

// This function chooses the subset of foldable actions to perform and decide
// their total order to perform them.
// This is part of the profitability guard of the resource sharing pass.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
SelectFoldingActions(
    OptimizationContext& context, FoldingGraph* folding_graph,
    ResourceSharingPass::ProfitabilityGuard heuristics,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const NodeBackwardDependencyAnalysis& nda,
    const AreaEstimator& area_estimator,
    const CriticalPathDelayAnalysis& critical_path_delay,
    const NodeEquivalenceMapper& eq_mapper,
    const ResourceSharingPass::Config& config,
    VisibilityEstimator* visibility_estimator) {
  // Verify that the folding graph has unique composition ids on decomposition
  // instances to ensure deterministic ordering.
  XLS_RETURN_IF_ERROR(VerifyUniqueCompositionIds(folding_graph->GetEdges()));
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;
  std::optional<DecompOverheadMap> decomp_overheads;
  NodeOrPartDelay node_delay(critical_path_delay);
  VLOG(3) << "Choosing the best folding actions";

  // Decide the sub-set of legal folding actions to perform
  switch (heuristics) {
    case ResourceSharingPass::ProfitabilityGuard::kInDegree: {
      XLS_ASSIGN_OR_RETURN(
          decomp_overheads,
          ComputeDecompOverheads(*folding_graph, area_estimator));
      XLS_ASSIGN_OR_RETURN(folding_actions_to_perform,
                           SelectFoldingActionsBasedOnInDegree(
                               context, folding_graph, mutual_exclusivity,
                               visibility, area_estimator, node_delay,
                               eq_mapper, config, visibility_estimator));
      break;
    }

    case ResourceSharingPass::ProfitabilityGuard::kCliques: {
      XLS_ASSIGN_OR_RETURN(folding_actions_to_perform,
                           SelectFoldingActionsBasedOnCliques(
                               folding_graph, visibility, eq_mapper, config));
      break;
    }

    case ResourceSharingPass::ProfitabilityGuard::kRandom: {
      XLS_ASSIGN_OR_RETURN(
          folding_actions_to_perform,
          SelectRandomlyFoldingActions(folding_graph, mutual_exclusivity,
                                       config, visibility, eq_mapper));
      break;
    }

    case ResourceSharingPass::ProfitabilityGuard::kAlways: {
      XLS_ASSIGN_OR_RETURN(
          folding_actions_to_perform,
          SelectAllFoldingActions(context, folding_graph, mutual_exclusivity,
                                  visibility, area_estimator, node_delay,
                                  eq_mapper, config, visibility_estimator));
      break;
    }
  }

  // Make the current sequence of n-ary folding legal and filter by delay
  // budget.
  //
  // In more detail, at this point, every n-ary folding action is legal in
  // isolation.
  // However, a given n-ary folding action might be illegal if another one run
  // before.
  XLS_ASSIGN_OR_RETURN(
      folding_actions_to_perform,
      LegalizeAndFilterByDelayBudget(
          std::move(folding_actions_to_perform), mutual_exclusivity, nda,
          visibility, area_estimator, node_delay,
          decomp_overheads.has_value()
              ? absl::optional_ref<const DecompOverheadMap>(*decomp_overheads)
              : std::nullopt,
          config));

  // Print the folding actions we selected
  if (VLOG_IS_ON(2)) {
    VLOG(2) << "  We selected " << folding_actions_to_perform.size()
            << " folding actions to perform";
    for (const std::unique_ptr<NaryFoldingAction>& folding :
         folding_actions_to_perform) {
      ActionTiming timing = ComputeActionTiming(*folding, node_delay);
      VLOG(2) << "    To: " << folding->GetTo()->ToString();
      for (const NaryFoldingAction::NodeVisibility& from : folding->GetFrom()) {
        VLOG(2) << "      From: " << from.node->ToString();
      }
      std::optional<double> area_saved = folding->area_saved();
      if (area_saved.has_value()) {
        VLOG(2) << "      Area saved (estimate): " << *area_saved;
      }
      VLOG(2) << "      Time analysis = " << timing.delay_spread << ","
              << timing.delay_increase;
    }
  }

  return folding_actions_to_perform;
}

absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
ResourceSharingPass::SelectFoldingActions(
    OptimizationContext& context, FoldingGraph* folding_graph,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const VisibilityAnalyses& visibility,
    const NodeBackwardDependencyAnalysis& nda,
    const CriticalPathDelayAnalysis& critical_path_delay,
    const NodeEquivalenceMapper& eq_mapper,
    const OptimizationPassOptions& options,
    VisibilityEstimator* visibility_estimator) const {
  // Pick the heuristic to use
  ResourceSharingPass::ProfitabilityGuard selection_heuristic =
      RealProfitabilityGuard(options);

  // Select the folding actions to perform
  XLS_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<NaryFoldingAction>>
          folding_actions_to_perform,
      ::xls::SelectFoldingActions(context, folding_graph, selection_heuristic,
                                  mutual_exclusivity, visibility, nda,
                                  *options.area_estimator, critical_path_delay,
                                  eq_mapper, config_, visibility_estimator));

  return folding_actions_to_perform;
}

absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
ResourceSharingPass::SelectFoldingActionsForGraph(
    FunctionBase* f, FoldingGraph* folding_graph,
    const absl::btree_set<MutuallyExclPair>& mutual_exclusivity,
    const VisibilityAnalyses& visibility,
    const NodeEquivalenceMapper& eq_mapper,
    const OptimizationPassOptions& options,
    OptimizationContext& context) const {
  if (options.area_estimator == nullptr) {
    return absl::InvalidArgumentError(
        "Selecting folding actions requires an area estimator");
  }
  if (options.delay_estimator == nullptr) {
    return absl::InvalidArgumentError(
        "Selecting folding actions requires a delay estimator");
  }

  auto critical_path_delay =
      std::make_unique<CriticalPathDelayAnalysis>(options.delay_estimator);
  XLS_RETURN_IF_ERROR(critical_path_delay->Attach(f).status());

  VisibilityEstimator visibility_estimator(
      visibility.bdd_engine.get(), *visibility.nda, *visibility.bpa,
      options.area_estimator, options.delay_estimator);

  return SelectFoldingActions(context, folding_graph, mutual_exclusivity,
                              visibility, *visibility.nda_backwards,
                              *critical_path_delay, eq_mapper, options,
                              &visibility_estimator);
}

namespace {

// Precomputes visibility IR expressions for all foldings on the unmodified
// def-use DAG. We defer accumulating expressions across chained foldings.
//
// Constructing these expressions on the unmodified def-use DAG prevents
// foldings from invalidating the analysis used to collect visibility edges.
// Chained visibility accumulation, i.e. OR-ing expressions of previously folded
// sources, is done during folding so skipped actions do not pollute selectors.
absl::StatusOr<
    absl::flat_hash_map<const NaryFoldingAction*, std::vector<Node*>>>
PrecomputeVisibilityExpressions(
    FunctionBase* f, VisibilityBuilder* visibility_builder,
    const std::vector<std::unique_ptr<NaryFoldingAction>>&
        folding_actions_to_perform) {
  absl::flat_hash_map<const NaryFoldingAction*, std::vector<Node*>>
      precomputed_from_used;
  precomputed_from_used.reserve(folding_actions_to_perform.size());
  for (const std::unique_ptr<NaryFoldingAction>& folding :
       folding_actions_to_perform) {
    std::vector<Node*> from_used_expressions;
    from_used_expressions.reserve(folding->GetFrom().size());
    for (const NaryFoldingAction::NodeVisibility& from : folding->GetFrom()) {
      XLS_ASSIGN_OR_RETURN(Node * expr,
                           visibility_builder->BuildVisibilityIRExpr(
                               f, from.node, from.edges, from.sinks));
      XLS_RET_CHECK(!IsLiteralUnsignedOne(expr));
      from_used_expressions.push_back(expr);
    }
    precomputed_from_used[folding.get()] = std::move(from_used_expressions);
  }

  return precomputed_from_used;
}

Node* ResolveReplacedNode(
    Node* initial, const absl::flat_hash_map<Node*, Node*>& replaced_nodes) {
  Node* current = initial;
  for (auto it = replaced_nodes.find(current); it != replaced_nodes.end();
       it = replaced_nodes.find(current)) {
    current = it->second;
  }
  return current;
}

// Materializes any unrealized decompositions referenced by `folding`, records
// newly decomposed nodes in `decomposed_nodes_to_remove`, propagates any
// accumulated visibilities onto realized parts, and returns a new
// `NaryFoldingAction` referencing the realized nodes (or `nullptr` if `folding`
// references no decompositions).
absl::StatusOr<std::unique_ptr<NaryFoldingAction>> RealizeActionDecompositions(
    FunctionBase* f, const NaryFoldingAction& folding,
    absl::flat_hash_map<Node*, Node*>& part_to_realized,
    absl::flat_hash_map<Node*, Node*>& replaced_nodes,
    absl::flat_hash_set<Node*>& decomposed_nodes_to_remove,
    absl::flat_hash_map<Node*, std::vector<Node*>>& accumulated_vis_exprs) {
  bool has_decomposition =
      folding.to_composition().has_value() ||
      absl::c_any_of(folding.GetFrom(),
                     [](const NaryFoldingAction::NodeVisibility& from) {
                       return from.composition.has_value();
                     });
  if (!has_decomposition) {
    return nullptr;
  }

  // Decomposes `node` (or its in-place replacement if previously promoted as a
  // destination) using `comp` and replaces uses with the decomposition output.
  auto get_realized_part =
      [&](Node* node, const CompositionPart& comp) -> absl::StatusOr<Node*> {
    auto it = part_to_realized.find(comp.part);
    if (it == part_to_realized.end()) {
      Node* target = ResolveReplacedNode(node, replaced_nodes);
      if (decomposed_nodes_to_remove.contains(node) ||
          decomposed_nodes_to_remove.contains(target)) {
        return absl::InternalError(absl::StrFormat(
            "Cannot decompose node %s because it was already decomposed; "
            "conflicting decompositions of the same node are not supported",
            node->ToString()));
      }
      if (!comp.mapping->src()->IsDefinitelyEqualTo(target)) {
        return absl::InternalError(absl::StrFormat(
            "Cannot decompose node %s because decomposition source %s does not "
            "match its current type",
            target->ToString(), comp.mapping->src()->ToString()));
      }

      absl::flat_hash_map<Node*, Node*> newly_realized;
      XLS_ASSIGN_OR_RETURN(
          Node * decomp_output,
          CloneWithMapping(target, *comp.mapping, newly_realized));
      XLS_RETURN_IF_ERROR(target->ReplaceUsesWith(decomp_output));
      replaced_nodes[target] = decomp_output;
      decomposed_nodes_to_remove.insert(node);
      decomposed_nodes_to_remove.insert(target);
      if (auto vis_it = accumulated_vis_exprs.extract(target);
          !vis_it.empty()) {
        for (const auto& [tmp_part, realized_part] : newly_realized) {
          accumulated_vis_exprs[realized_part] = vis_it.mapped();
        }
      }
      part_to_realized.merge(newly_realized);
      it = part_to_realized.find(comp.part);
      XLS_RET_CHECK(it != part_to_realized.end());
    }
    return it->second;
  };

  // Tracks newly realized parts to clone equivalence mappings used in making
  // a source and/or destination foldable with the rest. Do not mistake these
  // mappings for those used in decomposing a source or destination.
  absl::flat_hash_map<Node*, Node*> remap;
  auto realize_and_track =
      [&](Node* node,
          const std::optional<CompositionPart>& comp) -> absl::StatusOr<Node*> {
    Node* new_node = node;
    if (comp.has_value()) {
      XLS_ASSIGN_OR_RETURN(new_node, get_realized_part(node, *comp));
      remap[comp->part] = new_node;
    } else {
      remap[new_node] = new_node;
    }
    return new_node;
  };

  XLS_ASSIGN_OR_RETURN(
      Node * new_to,
      realize_and_track(folding.GetTo(), folding.to_composition()));

  std::vector<NaryFoldingAction::NodeVisibility> new_froms;
  new_froms.reserve(folding.GetFrom().size());
  for (const NaryFoldingAction::NodeVisibility& from : folding.GetFrom()) {
    XLS_ASSIGN_OR_RETURN(Node * new_from_node,
                         realize_and_track(from.node, from.composition));
    new_froms.push_back(NaryFoldingAction::NodeVisibility{
        .node = new_from_node,
        .edges = from.edges,
        .sinks = from.sinks,
    });
  }

  // Clone equivalence mappings used to make sources and/or destination foldable
  // with each other.
  absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>> new_mappings;
  new_mappings.reserve(folding.mappings().size());
  for (const auto& [key, mapping] : folding.mappings()) {
    // Track undecomposed nodes referenced by equivalence mapping
    remap.try_emplace(mapping->src(), mapping->src());
    remap.try_emplace(mapping->dst(), mapping->dst());

    // Clone the mapping and map the key if it was decomposed
    auto it = remap.find(key);
    Node* new_key = it != remap.end() ? it->second : key;
    XLS_ASSIGN_OR_RETURN(new_mappings[new_key], mapping->Clone(remap));
  }

  return std::make_unique<NaryFoldingAction>(
      std::move(new_froms), new_to, folding.GetToVisibilityEdges(),
      folding.area_saved(), std::move(new_mappings));
}

struct MappedNode {
  Node* node;
  EquivalenceMapping* mapping = nullptr;
  std::vector<Node*> coerced_operands;
};

struct MappedFoldingAction {
  MappedNode to;
  std::vector<MappedNode> froms;
};

// Resolves replaced nodes and applies operand equivalence mappings for a
// folding's destination and sources.
absl::StatusOr<MappedFoldingAction> MapFoldingAction(
    FunctionBase* f, const NaryFoldingAction& folding,
    const absl::flat_hash_map<Node*, Node*>& replaced_nodes) {
  auto map_node = [&](Node* mapping_key,
                      Node* node) -> absl::StatusOr<MappedNode> {
    MappedNode mapped{.node = node};
    if (auto it = folding.mappings().find(mapping_key);
        it != folding.mappings().end()) {
      mapped.mapping = it->second.get();
      XLS_ASSIGN_OR_RETURN(
          mapped.coerced_operands,
          mapped.mapping->ApplyToOperands(f, node->operands()));
    } else {
      absl::c_copy(node->operands(),
                   std::back_inserter(mapped.coerced_operands));
    }
    return mapped;
  };

  Node* target_to_node = ResolveReplacedNode(folding.GetTo(), replaced_nodes);
  XLS_ASSIGN_OR_RETURN(MappedNode to, map_node(target_to_node, target_to_node));

  std::vector<MappedNode> froms;
  froms.reserve(folding.GetFrom().size());
  for (const NaryFoldingAction::NodeVisibility& from : folding.GetFrom()) {
    Node* current_source = ResolveReplacedNode(from.node, replaced_nodes);
    XLS_ASSIGN_OR_RETURN(MappedNode mapped_from,
                         map_node(from.node, current_source));
    froms.push_back(std::move(mapped_from));
  }
  XLS_RET_CHECK(!froms.empty());

  return MappedFoldingAction{
      .to = std::move(to),
      .froms = std::move(froms),
  };
}

// Builds the input selector from visibility expressions of a folding's sources.
//
// Assumes each expression in `from_used_expressions` is a single-bit selector
// predicate for the corresponding source, concatenated in reverse order so
// index 0 occupies the LSB of the `PrioritySelect` selector.
absl::StatusOr<Node*> BuildSelectorForFolding(
    FunctionBase* f, Node* target_to_node, int64_t prior_existing_id,
    absl::Span<Node* const> from_used_expressions) {
  XLS_RET_CHECK(!from_used_expressions.empty());
  for (Node* from_used : from_used_expressions) {
    VLOG(4) << "        From used: "
            << ToMathNotation(from_used, [&](const Node* n) -> bool {
                 return n->id() <= prior_existing_id;
               });
  }
  Node* new_selector = nullptr;
  if (from_used_expressions.size() > 1) {
    std::vector<Node*> reversed_from_used(from_used_expressions.rbegin(),
                                          from_used_expressions.rend());
    XLS_ASSIGN_OR_RETURN(
        new_selector,
        f->MakeNode<Concat>(target_to_node->loc(), reversed_from_used));
  } else {
    new_selector = from_used_expressions.front();
  }
  XLS_RET_CHECK_NE(new_selector, nullptr);
  VLOG(3) << "        New selector: " << new_selector->ToString();
  return new_selector;
}

// Creates a priority select per operand of the folding target, when source and
// target operands differ, and verifies no dependency cycles are introduced.
absl::StatusOr<std::vector<Node*>> SelectFoldedOperands(
    FunctionBase* f, const NodeBackwardDependencyAnalysis& nda,
    const MappedFoldingAction& folding, Node* selector) {
  std::vector<Node*> new_operands;
  new_operands.reserve(folding.to.coerced_operands.size());
  for (int64_t op_id = 0; op_id < folding.to.coerced_operands.size(); ++op_id) {
    VLOG(4) << "        Operand " << op_id;
    Node* to_operand = folding.to.coerced_operands[op_id];

    // Check if all sources have the same operand of the destination.
    bool we_need_to_select_operand =
        absl::c_any_of(folding.froms, [&](const MappedNode& from) {
          return from.coerced_operands[op_id] != to_operand;
        });
    if (!we_need_to_select_operand) {
      VLOG(4) << "          No need for a select node";

      // The current operand is in common between all sources and the
      // destination of the folding.
      // Hence, we do not need to select between them.
      new_operands.push_back(to_operand);
      continue;
    }

    // The current operand is different between the sources and the
    // destination of the folding. Hence, we need to select which one to
    // forward to the shared operation (i.e., the one performed by the
    // destination of the folding).
    //
    // Generate all select cases, one for each source of the folding action.
    std::vector<Node*> operand_select_cases;
    operand_select_cases.reserve(folding.froms.size());
    for (const MappedNode& from : folding.froms) {
      VLOG(4) << "          Source from " << from.node->ToString();
      operand_select_cases.push_back(from.coerced_operands[op_id]);
    }

    // Generate a select between the sources of the folding
    XLS_ASSIGN_OR_RETURN(
        Node * operand_select,
        f->MakeNode<PrioritySelect>(folding.to.node->loc(), selector,
                                    operand_select_cases, to_operand));
    new_operands.push_back(operand_select);
    VLOG(3) << "          " << operand_select->ToString();
  }
  XLS_RET_CHECK_EQ(new_operands.size(), folding.to.coerced_operands.size());

  // Ensure the priority selects do not depend on any of the folded nodes.
  // This is to avoid creating a cycle and producing an unrecoverable error.
  for (Node* new_operand : new_operands) {
    auto make_error = [&](Node* folded_node, Node* select) {
      return absl::InternalError(absl::StrFormat(
          "Folding action input selection would create a cycle with node "
          "because selection depends on it: %s -> ... -> %s; there is a bug "
          "in the legalization of folding actions or in visibility analysis",
          folded_node->ToString(), select->ToString()));
    };
    for (const MappedNode& from : folding.froms) {
      if (nda.IsDependent(from.node, new_operand)) {
        return make_error(from.node, new_operand);
      }
    }
    if (nda.IsDependent(folding.to.node, new_operand)) {
      return make_error(folding.to.node, new_operand);
    }
  }
  return new_operands;
}

// Updates or clones the folding target with `new_operands`, applies output
// equivalence mappings, replaces uses of folded nodes, records them in
// `folded_nodes_to_remove` for deferred removal, records absorbed sources in
// `folded_sources` and promoted destination replacements in `replaced_nodes`,
// and returns the unified target node.
absl::StatusOr<Node*> UpdateTargetAndReplaceUses(
    FunctionBase* f, const MappedFoldingAction& folding,
    absl::Span<Node* const> new_operands,
    absl::flat_hash_map<Node*, Node*>& replaced_nodes,
    absl::flat_hash_set<Node*>& folded_sources,
    absl::flat_hash_set<Node*>& folded_nodes_to_remove) {
  Node* unified_node = nullptr;
  if (folding.to.mapping != nullptr) {
    XLS_ASSIGN_OR_RETURN(
        unified_node,
        folding.to.mapping->dst()->CloneInNewFunction(new_operands, f));
    VLOG(3) << "        Created unified node: " << unified_node->ToString();
  } else {
    unified_node = folding.to.node;
    XLS_RETURN_IF_ERROR(
        ReplaceOperandsIfChanged(folding.to.node, new_operands));
    VLOG(3) << "        " << folding.to.node->ToString();
  }

  auto replace_and_defer_removal =
      [&](const MappedNode& mapped) -> absl::Status {
    Node* replacement = unified_node;
    if (mapped.mapping != nullptr) {
      XLS_ASSIGN_OR_RETURN(replacement,
                           mapped.mapping->ApplyToOutput(f, unified_node));
    }
    XLS_RETURN_IF_ERROR(mapped.node->ReplaceUsesWith(replacement));
    folded_nodes_to_remove.insert(mapped.node);
    return absl::OkStatus();
  };
  for (const MappedNode& from : folding.froms) {
    XLS_RETURN_IF_ERROR(replace_and_defer_removal(from));
    folded_sources.insert(from.node);
  }
  if (folding.to.mapping != nullptr) {
    XLS_RETURN_IF_ERROR(replace_and_defer_removal(folding.to));
    replaced_nodes[folding.to.node] = unified_node;
  }
  return unified_node;
}

// Combines each source's base visibility expression with visibility exprs for
// nodes folded into it already, OR-ing them together, and updates the
// accumulation map.
absl::StatusOr<std::vector<Node*>> AccumulateVisibilityExpressions(
    FunctionBase* f, const MappedFoldingAction& mapped_folding,
    absl::Span<Node* const> base_from_used,
    absl::flat_hash_map<Node*, std::vector<Node*>>& accumulated_vis_exprs) {
  XLS_RET_CHECK_EQ(base_from_used.size(), mapped_folding.froms.size());
  // Collect visibility expressions for each source of this folding action.
  std::vector<Node*> from_used_expressions;
  from_used_expressions.reserve(mapped_folding.froms.size());
  // Collect visibility expressions to indicate all conditions under which the
  // destination is visible. To be used if the destination is subsequently
  // folded into something else in the future.
  std::vector<Node*> newly_accumulated;
  for (int64_t i = 0; i < mapped_folding.froms.size(); ++i) {
    std::vector<Node*> sub_exprs = {base_from_used[i]};
    if (auto it = accumulated_vis_exprs.find(mapped_folding.froms[i].node);
        it != accumulated_vis_exprs.end()) {
      sub_exprs.insert(sub_exprs.end(), it->second.begin(), it->second.end());
      accumulated_vis_exprs.erase(it);
    }
    newly_accumulated.insert(newly_accumulated.end(), sub_exprs.begin(),
                             sub_exprs.end());
    Node* from_used = sub_exprs.front();
    if (sub_exprs.size() > 1) {
      XLS_ASSIGN_OR_RETURN(from_used, f->MakeNode<NaryOp>(sub_exprs[0]->loc(),
                                                          sub_exprs, Op::kOr));
    }
    from_used_expressions.push_back(from_used);
  }
  if (!newly_accumulated.empty()) {
    std::vector<Node*>& to_exprs =
        accumulated_vis_exprs[mapped_folding.to.node];
    to_exprs.insert(to_exprs.end(), newly_accumulated.begin(),
                    newly_accumulated.end());
  }
  return from_used_expressions;
}

// Moves accumulated visibility expressions from `prev_to_node` to
// `unified_node` when the destination was mapped to a new node.
absl::Status TransferAccumulatedVisibility(
    Node* prev_to_node, Node* unified_node,
    absl::flat_hash_map<Node*, std::vector<Node*>>& accumulated_vis_exprs) {
  if (unified_node == prev_to_node) {
    return absl::OkStatus();
  }
  auto it = accumulated_vis_exprs.extract(prev_to_node);
  if (it.empty()) {
    return absl::OkStatus();
  }
  auto [it_unused, inserted] =
      accumulated_vis_exprs.try_emplace(unified_node, std::move(it.mapped()));
  XLS_RET_CHECK(inserted);
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<const NaryFoldingAction*>>
ResourceSharingPass::PerformFoldingActions(
    FunctionBase* f, VisibilityBuilder* visibility_builder,
    const NodeBackwardDependencyAnalysis& nda,
    const std::vector<std::unique_ptr<NaryFoldingAction>>&
        folding_actions_to_perform) {
  VLOG(2) << "There are " << folding_actions_to_perform.size()
          << " folding actions to perform";

  // Precompute visibility expressions for foldings prior to transforming.
  XLS_ASSIGN_OR_RETURN(
      (absl::flat_hash_map<const NaryFoldingAction*, std::vector<Node*>>
           precomputed_from_used),
      PrecomputeVisibilityExpressions(f, visibility_builder,
                                      folding_actions_to_perform));

  // Locates decomposition parts that have been created by decomposing a node.
  absl::flat_hash_map<Node*, Node*> part_to_realized;
  // Nodes that are decomposed or folded are removed at the end only if still
  // dead, keeping any node referenced directly as a precomputed or accumulated
  // visibility expression alive across folding steps.
  absl::flat_hash_set<Node*> decomposed_nodes_to_remove;
  absl::flat_hash_set<Node*> folded_nodes_to_remove;
  // Nodes absorbed as sources of an earlier folding action.
  absl::flat_hash_set<Node*> folded_sources;
  // Nodes replaced in place: a destination mapped to a unified node, or a node
  // replaced by its decomposition output.
  absl::flat_hash_map<Node*, Node*> replaced_nodes;

  auto is_already_folded = [&](Node* node,
                               const std::optional<CompositionPart>& comp) {
    if (comp.has_value()) {
      if (auto it = part_to_realized.find(comp->part);
          it != part_to_realized.end()) {
        return folded_sources.contains(it->second) ||
               replaced_nodes.contains(it->second);
      }
      // If the node was already decomposed BUT this composition `comp` was not
      // realized, we have a conflicting decomposition. Defer erroring out until
      // later for ease of implementation.
      if (decomposed_nodes_to_remove.contains(node)) {
        return false;
      }
      // Any live node (including a destination previously replaced by a
      // unified node) may be decomposed unless it was folded away as a source.
      return folded_sources.contains(node);
    }
    return folded_sources.contains(node) || replaced_nodes.contains(node);
  };

  // Accumulated visibility expressions for each node, i.e. OR-ing these covers
  // every case where the node is visible, accounting for nodes folded into it.
  absl::flat_hash_map<Node*, std::vector<Node*>> accumulated_vis_exprs;
  std::vector<const NaryFoldingAction*> performed_folding_actions;
  performed_folding_actions.reserve(folding_actions_to_perform.size());
  for (const std::unique_ptr<NaryFoldingAction>& folding :
       folding_actions_to_perform) {
    // Disable folding already folded sources / destinations because current
    // delay estimates are invalidated and do not take this into account.
    if (is_already_folded(folding->GetTo(), folding->to_composition()) ||
        absl::c_any_of(folding->GetFrom(),
                       [&](const NaryFoldingAction::NodeVisibility& from) {
                         return is_already_folded(from.node, from.composition);
                       })) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(
        std::unique_ptr<NaryFoldingAction> realized_folding,
        RealizeActionDecompositions(f, *folding, part_to_realized,
                                    replaced_nodes, decomposed_nodes_to_remove,
                                    accumulated_vis_exprs));
    const NaryFoldingAction& active_folding =
        realized_folding != nullptr ? *realized_folding : *folding;
    XLS_ASSIGN_OR_RETURN(MappedFoldingAction mapped_folding,
                         MapFoldingAction(f, active_folding, replaced_nodes));

    XLS_ASSIGN_OR_RETURN(
        std::vector<Node*> from_used_expressions,
        AccumulateVisibilityExpressions(f, mapped_folding,
                                        precomputed_from_used.at(folding.get()),
                                        accumulated_vis_exprs));

    VLOG(2) << "  Next folding to perform:\n";
    VLOG(2) << "    To: " << mapped_folding.to.node->ToString();
    for (const MappedNode& from : mapped_folding.froms) {
      VLOG(2) << "      From: " << from.node->ToString();
    }

    VLOG(3) << "      Step 0: generate the new selector";
    XLS_ASSIGN_OR_RETURN(
        Node * new_selector,
        BuildSelectorForFolding(f, mapped_folding.to.node,
                                visibility_builder->prior_existing_id(),
                                from_used_expressions));

    VLOG(3) << "      Step 1: generate the priority selects, one per input of "
               "the folding target";
    XLS_ASSIGN_OR_RETURN(
        std::vector<Node*> new_operands,
        SelectFoldedOperands(f, nda, mapped_folding, new_selector));

    VLOG(3) << "      Step 2: update the target of the folding transformation "
               "and replace uses of the folded nodes";
    Node* prev_to_node = mapped_folding.to.node;
    XLS_ASSIGN_OR_RETURN(Node * unified_node,
                         UpdateTargetAndReplaceUses(
                             f, mapped_folding, new_operands, replaced_nodes,
                             folded_sources, folded_nodes_to_remove));
    XLS_RETURN_IF_ERROR(TransferAccumulatedVisibility(
        prev_to_node, unified_node, accumulated_vis_exprs));
    VLOG(3) << "      Folding completed";

    performed_folding_actions.push_back(folding.get());
  }

  // Although less expensive than a full DCE execution, we should still consider
  // migrating to re-using DCE instead of having the builder support this.
  XLS_RETURN_IF_ERROR(visibility_builder->CleanUpUnusedNodes(f, [&](Node* n) {
    return folded_nodes_to_remove.contains(n) ||
           decomposed_nodes_to_remove.contains(n);
  }));

  return performed_folding_actions;
}

absl::StatusOr<std::vector<const NaryFoldingAction*>>
ResourceSharingPass::PerformFoldingActions(
    FunctionBase* f, const VisibilityAnalyses& visibility,
    const std::vector<std::unique_ptr<NaryFoldingAction>>&
        folding_actions_to_perform) {
  VisibilityBuilder visibility_builder(visibility.bdd_engine.get(),
                                       *visibility.nda, *visibility.bpa);
  return PerformFoldingActions(f, &visibility_builder,
                               *visibility.nda_backwards,
                               folding_actions_to_perform);
}

RedundancyGuard ResourceSharingPass::GetRedundancyGuard(
    const OptimizationPassOptions& options,
    OptimizationContext& context) const {
  if (!options.enable_resource_sharing) {
    return RedundancyGuard::CanSkip("disabled");
  }
  return RedundancyGuard::CanSkip(
      absl::StrFormat("%v,%v", RealProfitabilityGuard(options), config_));
}

// Check if we should consider the node given as input for folding.
// This is part of the profitability guard of the resource sharing pass.
bool ResourceSharingPass::ShouldTargetNodeForMutualExclusion(Node* node) const {
  // Additions are not always worth folding
  if (node->OpIn({Op::kAdd})) {
    // They are worth folding only if their bit-width is big enough
    if (node->BitCountOrDie() >= 18) {
      return true;
    }
    return false;
  }

  // Subtractions are not always worth folding
  if (node->OpIn({Op::kSub})) {
    // They are worth folding only if their bit-width is big enough
    if (node->BitCountOrDie() >= 33) {
      return true;
    }
    return false;
  }

  // Default: we consider folding a node potentially profitable.
  return true;
}

// static
absl::StatusOr<ResourceSharingPass::VisibilityAnalyses>
ResourceSharingPass::VisibilityAnalyses::Create(FunctionBase* f,
                                                const Config& config) {
  auto nda = std::make_unique<NodeForwardDependencyAnalysis>();
  XLS_RETURN_IF_ERROR(nda->Attach(f).status());

  auto nda_backwards = std::make_unique<NodeBackwardDependencyAnalysis>();
  XLS_RETURN_IF_ERROR(nda_backwards->Attach(f).status());

  auto post_dom = std::make_unique<LazyPostDominatorAnalysis>();
  XLS_RETURN_IF_ERROR(post_dom->Attach(f).status());

  auto bdd_engine =
      std::make_unique<BddQueryEngine>(config.max_complexity_for_bdd_engine);
  XLS_RETURN_IF_ERROR(bdd_engine->Populate(f).status());

  auto bpa = std::make_unique<BitProvenanceAnalysis>();

  XLS_ASSIGN_OR_RETURN(
      auto op_visibility,
      OperandVisibilityAnalysis::Create(
          config.max_complexity_for_edge_in_general_visibility_analysis,
          nda.get(), bdd_engine.get()));
  auto op_visibility_ptr =
      std::make_unique<OperandVisibilityAnalysis>(std::move(op_visibility));

  XLS_ASSIGN_OR_RETURN(auto visibility, VisibilityAnalysis::Create(
                                            op_visibility_ptr.get(),
                                            bdd_engine.get(), post_dom.get()));

  XLS_ASSIGN_OR_RETURN(auto op_vis_large, OperandVisibilityAnalysis::Create(
                                              bdd_engine->complexity_limit(),
                                              nda.get(), bdd_engine.get()));
  auto op_vis_large_ptr =
      std::make_unique<OperandVisibilityAnalysis>(std::move(op_vis_large));

  XLS_ASSIGN_OR_RETURN(
      auto single_select_visibility,
      SingleSelectVisibilityAnalysis::Create(op_vis_large_ptr.get(), nda.get(),
                                             bdd_engine.get()));

  XLS_ASSIGN_OR_RETURN(auto pairwise_visibility,
                       PairwiseVisibilityAnalysis::Create(
                           *op_visibility_ptr.get(), *visibility.get()));

  return VisibilityAnalyses(
      std::move(nda), std::move(nda_backwards), std::move(post_dom),
      std::move(bdd_engine), std::move(bpa), std::move(op_visibility_ptr),
      std::move(visibility), std::move(op_vis_large_ptr),
      std::move(single_select_visibility), std::move(pairwise_visibility));
}

// This function computes the resource sharing optimization for multiplication
// instructions. In more detail, this function folds a multiplication
// instruction into another multiplication instruction that has the same
// bit width for all operands as well as for the result.
//
// This folding operation is performed for all multiplication instructions that
// allow it (i.e., the transformation is legal).
absl::StatusOr<bool> ResourceSharingPass::RunOnFunctionBaseInternal(
    FunctionBase* f, const OptimizationPassOptions& options,
    PassResults* results, OptimizationContext& context) const {
  // Check if the pass is enabled
  if (!options.enable_resource_sharing) {
    return false;
  }
  // Check if we have an area estimator
  if (options.area_estimator == nullptr) {
    return absl::InvalidArgumentError(
        "Enabling resource sharing requires an area estimator");
  }
  if (options.delay_estimator == nullptr) {
    return absl::InvalidArgumentError(
        "Enabling resource sharing requires a delay estimator");
  }
  VLOG(2) << "Running resource sharing with the area model \""
          << options.area_estimator->name() << "\" and delay model \""
          << options.delay_estimator->name() << "\"";

  XLS_ASSIGN_OR_RETURN(
      FunctionFoldingGraph fg,
      ComputeFoldingGraph(
          f, context,
          [this](Node* n) { return ShouldTargetNodeForMutualExclusion(n); },
          config_));

  // Select the folding actions to perform
  XLS_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<NaryFoldingAction>>
          folding_actions_to_perform,
      SelectFoldingActionsForGraph(f, fg.graph.get(), fg.mutual_exclusivity,
                                   fg.visibility, GetNodeEquivalenceMapper(),
                                   options, context));

  // Perform the folding
  XLS_ASSIGN_OR_RETURN(
      std::vector<const NaryFoldingAction*> performed_folding_actions,
      PerformFoldingActions(f, fg.visibility, folding_actions_to_perform));
  return !performed_folding_actions.empty();
}

TimingAnalysis::TimingAnalysis(
    const std::vector<std::unique_ptr<NaryFoldingAction>>& folding_actions,
    const CriticalPathDelayAnalysis& node_delay) {
  NodeOrPartDelay part_delay(node_delay);
  for (const std::unique_ptr<NaryFoldingAction>& folding : folding_actions) {
    ActionTiming timing = ComputeActionTiming(*folding, part_delay);
    delay_spread_[folding.get()] = timing.delay_spread;
    delay_increase_[folding.get()] = timing.delay_increase;
  }
}

double TimingAnalysis::GetDelaySpread(
    const NaryFoldingAction& folding_action) const {
  auto it = delay_spread_.find(&folding_action);
  CHECK_NE(it, delay_spread_.end());
  return it->second;
}

int64_t TimingAnalysis::GetDelayIncrease(
    const NaryFoldingAction& folding_action) const {
  auto it = delay_increase_.find(&folding_action);
  CHECK_NE(it, delay_increase_.end());
  return it->second;
}

absl::Status ReplaceOperandsIfChanged(Node* node,
                                      absl::Span<Node* const> new_operands) {
  XLS_RET_CHECK_EQ(node->operand_count(), new_operands.size());
  for (int64_t i = 0; i < node->operand_count(); ++i) {
    if (node->operand(i) != new_operands[i]) {
      XLS_RETURN_IF_ERROR(node->ReplaceOperandNumber(i, new_operands[i], true));
    }
  }
  return absl::OkStatus();
}

}  // namespace xls
