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

#include "xls/passes/folding_graph.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "ortools/graph/cliques.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/node.h"
#include "xls/ir/op.h"
#include "xls/passes/node_dependency_analysis.h"
#include "xls/passes/resource_sharing_equivalence.h"
#include "xls/passes/visibility_analysis.h"
#include "ortools/graph/connected_components.h"

namespace xls {

namespace {

// This function permutes the order of the elements of the array
// @array_to_permute following the permutations listed in @permutation.
//
// This function is similar to util::Permute. There are only two differences
// between this function and util::Permute:
// 1) This function uses std::move rather than relying on the copy constructor.
//    This is important when using smart pointers.
// 2) This function relies on "typeof" to find the type of the elements of the
//    array to permute.
template <class IntVector, class Array>
void Permute(const IntVector& permutation, Array* array_to_permute) {
  if (permutation.empty()) {
    return;
  }
  std::vector<std::remove_reference_t<decltype((*array_to_permute)[0])>> temp(
      permutation.size());
  for (size_t i = 0; i < permutation.size(); ++i) {
    temp[i] = std::move((*array_to_permute)[i]);
  }
  for (size_t i = 0; i < permutation.size(); ++i) {
    (*array_to_permute)[static_cast<size_t>(permutation[i])] =
        std::move(temp[i]);
  }
}

}  // namespace

FoldingGraph::FoldingGraph(
    FunctionBase* f,
    std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions)
    : f_{f} {
  // Allocate the graph
  graph_ = std::make_unique<Graph>();

  // Ensure deterministic construction of FoldingGraph
  std::sort(foldable_actions.begin(), foldable_actions.end(),
            [](const std::unique_ptr<BinaryFoldingAction>& a,
               const std::unique_ptr<BinaryFoldingAction>& b) {
              return std::make_pair(a->GetFromId(), a->GetToId()) <
                     std::make_pair(b->GetFromId(), b->GetToId());
            });

  // Add the nodes
  AddNodes(foldable_actions);

  // Add the edges
  AddEdges(std::move(foldable_actions));

  // Build the graph
  std::vector<EdgeIndex> edge_permutations;
  graph_->Build(&edge_permutations);
  Permute(edge_permutations, &edges_);

  // Print the folding graph
  if (VLOG_IS_ON(2)) {
    VLOG(2) << "Folding graph";

    // Print the folding graph following outgoing edges
    VLOG(2) << "  Following outgoing edges:";
    for (NodeIndex node_index : graph_->AllNodes()) {
      if (graph_->OutDegree(node_index) == 0) {
        continue;
      }
      Node* from_node = nodes_[node_index];
      VLOG(2) << "    [" << node_index << "] " << from_node->ToString();
      for (EdgeIndex edge_index : graph_->OutgoingArcs(node_index)) {
        NodeIndex to_node_index = graph_->Head(edge_index);
        Node* to_node = nodes_[to_node_index];
        CHECK_EQ(edges_[edge_index]->GetFromOrPart(), from_node);
        CHECK_EQ(edges_[edge_index]->GetToOrPart(), to_node);
        VLOG(2) << "      -> [" << to_node_index << "] " << to_node->ToString();
      }
    }

    // Print the folding graph following incoming edges
    VLOG(2) << "  Following incoming edges:";
    for (NodeIndex node_index : graph_->AllNodes()) {
      if (graph_->InDegree(node_index) == 0) {
        continue;
      }
      Node* to_node = nodes_[node_index];
      VLOG(2) << "    [" << node_index << "] " << to_node->ToString();
      for (EdgeIndex edge_index : graph_->IncomingArcs(node_index)) {
        CHECK_EQ(graph_->Head(edge_index), node_index);
        NodeIndex from_node_index = graph_->Tail(edge_index);
        Node* from_node = nodes_[from_node_index];
        CHECK_EQ(edges_[edge_index]->GetFromOrPart(), from_node);
        CHECK_EQ(edges_[edge_index]->GetToOrPart(), to_node);
        VLOG(2) << "      <- [" << from_node_index << "] "
                << from_node->ToString();
      }
    }
  }
}

FunctionBase* FoldingGraph::function() const { return f_; }

void FoldingGraph::AddNodes(
    absl::Span<const std::unique_ptr<BinaryFoldingAction>> foldable_actions) {
  // Add all nodes involved in folding actions into the internal
  // representation.
  absl::flat_hash_set<Node*> already_added;
  for (const std::unique_ptr<BinaryFoldingAction>& f : foldable_actions) {
    // Add the nodes to our internal representation if they were not added
    // already
    Node* from_node = f->GetFromOrPart();
    Node* to_node = f->GetToOrPart();
    if (!already_added.contains(from_node)) {
      already_added.insert(from_node);
      nodes_.push_back(from_node);
    }
    if (!already_added.contains(to_node)) {
      already_added.insert(to_node);
      nodes_.push_back(to_node);
    }
  }

  // Add the mapping from Node to its index
  node_to_index_.reserve(nodes_.size());
  for (size_t i = 0; i < nodes_.size(); ++i) {
    node_to_index_[nodes_[i]] = i;
  }

  // Add the nodes to the graph
  for (size_t i = 0; i < nodes_.size(); ++i) {
    graph_->AddNode(i);
  }
}

void FoldingGraph::AddEdges(
    std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions) {
  // Add all edges to the graph
  for (std::unique_ptr<BinaryFoldingAction>& f : foldable_actions) {
    // Add a new edge into the graph to represent the current folding action
    NodeIndex from_index = node_to_index_.at(f->GetFromOrPart());
    NodeIndex to_index = node_to_index_.at(f->GetToOrPart());
    CHECK(graph_->IsNodeValid(from_index));
    CHECK(graph_->IsNodeValid(to_index));
    graph_->AddArc(from_index, to_index);

    // Add the current folding action to our internal representation
    edges_.push_back(std::move(f));
  }
}

void FoldingGraph::IdentifyCliques() {
  if (!this->cliques_.empty()) {
    return;
  }
  auto graph_descriptor = [this](int from_node, int to_node) -> bool {
    for (EdgeIndex outgoing_edge : this->graph_->OutgoingArcs(from_node)) {
      if (this->graph_->Head(outgoing_edge) == to_node) {
        return true;
      }
    }
    return false;
  };
  auto found_clique = [this](const std::vector<int>& clique) -> bool {
    absl::flat_hash_set<NodeIndex> clique_to_add;
    VLOG(3) << "New clique:";
    for (NodeIndex node : clique) {
      VLOG(3) << "  " << node;
      clique_to_add.insert(node);
    }
    this->cliques_.insert(clique_to_add);

    return false;
  };
  ::operations_research::FindCliques(graph_descriptor, nodes_.size(),
                                     found_clique);
}

std::vector<absl::flat_hash_set<BinaryFoldingAction*>>
FoldingGraph::GetConnectedComponents() {
  // Build the graph
  ConnectedComponentsFinder<NodeIndex> cc;
  for (NodeIndex i = 0; i < nodes_.size(); ++i) {
    cc.AddNode(i);
  }
  for (const auto& edge : edges_) {
    cc.AddEdge(node_to_index_.at(edge->GetFromOrPart()),
               node_to_index_.at(edge->GetToOrPart()));
  }

  // Find the connected components
  std::vector<std::vector<NodeIndex>> components = cc.FindConnectedComponents();
  std::vector<absl::flat_hash_set<BinaryFoldingAction*>>
      connected_components_edges;
  connected_components_edges.reserve(components.size());
  for (const auto& component : components) {
    absl::flat_hash_set<BinaryFoldingAction*> edge_component;
    for (NodeIndex node_idx : component) {
      for (EdgeIndex edge_idx : graph_->OutgoingArcs(node_idx)) {
        edge_component.insert(edges_[edge_idx].get());
      }
      for (EdgeIndex edge_idx : graph_->IncomingArcs(node_idx)) {
        edge_component.insert(edges_[edge_idx].get());
      }
    }
    if (!edge_component.empty()) {
      connected_components_edges.push_back(edge_component);
    }
  }

  return connected_components_edges;
}

absl::flat_hash_set<absl::flat_hash_set<BinaryFoldingAction*>>
FoldingGraph::GetEdgeCliques() {
  absl::flat_hash_set<absl::flat_hash_set<BinaryFoldingAction*>> cliques;

  // Identify the cliques within the graph
  IdentifyCliques();

  // Find all the cliques of edges
  for (const absl::flat_hash_set<NodeIndex>& node_clique : cliques_) {
    // Find all the edges within the clique
    absl::flat_hash_set<BinaryFoldingAction*> edge_clique;
    for (NodeIndex from_node_index : node_clique) {
      for (EdgeIndex outgoing_edge : graph_->OutgoingArcs(from_node_index)) {
        CHECK_LT(outgoing_edge, edges_.size());

        // Fetch the destination of the current outgoing edge
        NodeIndex to_node_index = graph_->Head(outgoing_edge);
        CHECK_NE(from_node_index, to_node_index);

        // Check if the current edge belongs to the clique
        if (!node_clique.contains(to_node_index)) {
          continue;
        }

        // We found a new edge that belongs to the clique
        BinaryFoldingAction* new_folding_action_within_clique =
            edges_[outgoing_edge].get();
        CHECK_NE(new_folding_action_within_clique, nullptr);
        edge_clique.insert(new_folding_action_within_clique);
      }
    }

    // Add the new edge clique
    cliques.insert(edge_clique);
  }

  return cliques;
}

std::vector<Node*> FoldingGraph::GetNodes() const { return nodes_; }

std::vector<BinaryFoldingAction*> FoldingGraph::GetEdges() const {
  std::vector<BinaryFoldingAction*> edges;

  // Collect all the edges
  for (auto& edge : edges_) {
    BinaryFoldingAction* edge_raw = edge.get();
    edges.push_back(edge_raw);
  }

  return edges;
}

uint64_t FoldingGraph::GetInDegree(Node* n) const {
  NodeIndex node_id = node_to_index_.at(n);
  uint64_t in_degree = graph_->InDegree(node_id);

  return in_degree;
}

uint64_t FoldingGraph::GetOutDegree(Node* n) const {
  NodeIndex node_id = node_to_index_.at(n);
  uint64_t out_degree = graph_->OutDegree(node_id);

  return out_degree;
}

std::vector<BinaryFoldingAction*> FoldingGraph::GetEdgesTo(Node* n) const {
  std::vector<BinaryFoldingAction*> edges_to_n;

  // Get the index of @n
  NodeIndex node_id = node_to_index_.at(n);

  // Get the indexes of the incoming edges of @n
  for (EdgeIndex edge_index : graph_->IncomingArcs(node_id)) {
    CHECK_EQ(graph_->Head(edge_index), node_id);

    // Get the edge
    BinaryFoldingAction* f = edges_[edge_index].get();

    // Add the current edge
    edges_to_n.push_back(f);
  }

  return edges_to_n;
}

BinaryFoldingAction* FoldingGraph::GetEdge(Node* from, Node* to) const {
  auto from_it = node_to_index_.find(from);
  auto to_it = node_to_index_.find(to);
  if (from_it == node_to_index_.end() || to_it == node_to_index_.end()) {
    return nullptr;
  }
  NodeIndex from_id = from_it->second;
  NodeIndex to_id = to_it->second;
  for (EdgeIndex edge_index : graph_->OutgoingArcs(from_id)) {
    if (graph_->Head(edge_index) == to_id) {
      return edges_[edge_index].get();
    }
  }
  return nullptr;
}

absl::StatusOr<std::unique_ptr<NaryFoldingAction>> NaryFoldingAction::Clone(
    const NaryFoldingAction& other,
    const absl::flat_hash_map<Node*, Node*>& original_node_to_clone) {
  // Fetch the information about the original n-ary action.
  absl::Span<const NaryFoldingAction::NodeVisibility> original_froms =
      other.GetFrom();
  const BinaryFoldingAction::VisibilityEdges& original_to_edges =
      other.GetToVisibilityEdges();

  absl::flat_hash_map<Node*, Node*> extended_node_to_clone =
      original_node_to_clone;
  absl::flat_hash_map<const EquivalenceMapping*,
                      std::shared_ptr<EquivalenceMapping>>
      cloned_decomp_mappings;
  auto clone_composition =
      [&](const CompositionPart& comp) -> absl::StatusOr<CompositionPart> {
    auto [it, inserted_unused] =
        extended_node_to_clone.try_emplace(comp.part, comp.part);
    std::shared_ptr<EquivalenceMapping>& shared_cloned =
        cloned_decomp_mappings[comp.mapping.get()];
    if (shared_cloned == nullptr) {
      XLS_ASSIGN_OR_RETURN(std::unique_ptr<EquivalenceMapping> cloned_mapping,
                           comp.mapping->Clone(extended_node_to_clone));
      shared_cloned = std::move(cloned_mapping);
    }
    return CompositionPart{
        .mapping = shared_cloned,
        .part = it->second,
        .composition_id = comp.composition_id,
    };
  };

  // Fetch the clones of the Node instances referenced by @other.
  std::vector<NaryFoldingAction::NodeVisibility> clone_froms;
  for (const NaryFoldingAction::NodeVisibility& original_from :
       original_froms) {
    FoldingAction::VisibilityEdges clone_visibility_edges;
    auto it = original_node_to_clone.find(original_from.node);
    if (it == original_node_to_clone.end()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Node %s not found in the clone", original_from.node->ToString()));
    }
    Node* clone_from = it->second;
    for (const auto [operand, node] : original_from.edges) {
      auto it = original_node_to_clone.find(operand);
      if (it == original_node_to_clone.end()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Node %s not found in the clone", operand->ToString()));
      }
      Node* clone_operand = it->second;
      auto node_it = original_node_to_clone.find(node);
      if (node_it == original_node_to_clone.end()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Node %s not found in the clone", node->ToString()));
      }
      Node* clone_node = node_it->second;
      clone_visibility_edges.insert({clone_operand, clone_node});
    }

    absl::flat_hash_set<Node*> clone_sinks;
    for (Node* sink : original_from.sinks) {
      auto sink_it = original_node_to_clone.find(sink);
      XLS_RET_CHECK(sink_it != original_node_to_clone.end());
      clone_sinks.insert(sink_it->second);
    }
    std::optional<CompositionPart> clone_from_composition;
    if (original_from.composition.has_value()) {
      XLS_ASSIGN_OR_RETURN(clone_from_composition,
                           clone_composition(*original_from.composition));
    }
    clone_froms.push_back(NaryFoldingAction::NodeVisibility{
        .node = clone_from,
        .edges = std::move(clone_visibility_edges),
        .sinks = std::move(clone_sinks),
        .composition = std::move(clone_from_composition)});
  }
  auto it = original_node_to_clone.find(other.GetTo());
  if (it == original_node_to_clone.end()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Node %s not found in the clone", other.GetTo()->ToString()));
  }
  Node* clone_to = it->second;
  BinaryFoldingAction::VisibilityEdges clone_to_edges;
  for (const OperandVisibilityAnalysis::OperandNode& visibility_edge :
       original_to_edges) {
    auto operand_it = original_node_to_clone.find(visibility_edge.operand);
    if (operand_it == original_node_to_clone.end()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Node %s not found in the clone",
                          visibility_edge.operand->ToString()));
    }
    Node* clone_operand = operand_it->second;
    auto node_it = original_node_to_clone.find(visibility_edge.node);
    if (node_it == original_node_to_clone.end()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Node %s not found in the clone", visibility_edge.node->ToString()));
    }
    Node* clone_node = node_it->second;
    clone_to_edges.insert({clone_operand, clone_node});
  }

  std::optional<CompositionPart> clone_to_composition;
  if (other.to_composition().has_value()) {
    XLS_ASSIGN_OR_RETURN(clone_to_composition,
                         clone_composition(*other.to_composition()));
  }

  absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>>
      clone_mappings;
  for (const auto& [orig_node, mapping] : other.mappings()) {
    auto it = extended_node_to_clone.find(orig_node);
    XLS_RET_CHECK(it != extended_node_to_clone.end())
        << "Mapped node " << orig_node->ToString()
        << " not found in original_node_to_clone map";
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<EquivalenceMapping> cloned_mapping,
                         mapping->Clone(extended_node_to_clone));
    clone_mappings[it->second] = std::move(cloned_mapping);
  }

  // Create the cloned object
  auto clone_action = std::make_unique<NaryFoldingAction>(
      std::move(clone_froms), clone_to, std::move(clone_to_edges),
      other.area_saved(), std::move(clone_mappings),
      std::move(clone_to_composition));

  return clone_action;
}

namespace {

class CompositionIdChecker {
 public:
  absl::Status Check(const Node* node,
                     const std::optional<CompositionPart>& comp) {
    if (!comp.has_value()) {
      return absl::OkStatus();
    }
    XLS_RET_CHECK(comp->part != nullptr);
    if (comp->composition_id == CompositionPart::kUnassignedCompositionId) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "CompositionPart for node %s has unassigned composition_id",
          node->ToString()));
    }
    const FunctionBase* fn = comp->part->function_base();
    const FunctionBase* recorded_fn =
        node_comp_id_to_fn_.try_emplace({node, comp->composition_id}, fn)
            .first->second;
    if (recorded_fn != fn) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Distinct decompositions of node %s share composition_id %d",
          node->ToString(), comp->composition_id));
    }
    int64_t recorded_id =
        node_fn_to_comp_id_.try_emplace({node, fn}, comp->composition_id)
            .first->second;
    if (recorded_id != comp->composition_id) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Decomposition of node %s has inconsistent composition_ids: %d vs %d",
          node->ToString(), recorded_id, comp->composition_id));
    }
    return absl::OkStatus();
  }

  absl::Status Check(const BinaryFoldingAction& action) {
    XLS_RETURN_IF_ERROR(Check(action.GetFrom(), action.from_composition()));
    return Check(action.GetTo(), action.to_composition());
  }

 private:
  absl::flat_hash_map<std::pair<const Node*, int64_t>, const FunctionBase*>
      node_comp_id_to_fn_;
  absl::flat_hash_map<std::pair<const Node*, const FunctionBase*>, int64_t>
      node_fn_to_comp_id_;
};

}  // namespace

absl::StatusOr<std::vector<CompositionPart>> DecomposeParts(
    Node* node, Op part_op, int64_t composition_id,
    std::optional<absl::FunctionRef<bool(FunctionBase*)>> decomp_filter) {
  XLS_ASSIGN_OR_RETURN(std::vector<std::shared_ptr<EquivalenceMapping>> decomps,
                       GetNodeEquivalenceMapper().ComputeDecompositions(node));
  for (const std::shared_ptr<EquivalenceMapping>& decomp : decomps) {
    FunctionBase* decomp_fn = decomp->dst()->function_base();
    if (decomp_filter.has_value() && !(*decomp_filter)(decomp_fn)) {
      continue;
    }
    std::vector<CompositionPart> parts;
    for (Node* part : decomp_fn->nodes()) {
      if (part->op() == part_op) {
        parts.push_back(CompositionPart{
            .mapping = decomp,
            .part = part,
            .composition_id = composition_id,
        });
      }
    }
    if (!parts.empty()) {
      std::sort(parts.begin(), parts.end(),
                [](const CompositionPart& a, const CompositionPart& b) {
                  return a.part->id() < b.part->id();
                });
      return parts;
    }
  }
  return std::vector<CompositionPart>();
}

absl::Status VerifyUniqueCompositionIds(
    absl::Span<BinaryFoldingAction* const> actions) {
  CompositionIdChecker checker;
  for (const BinaryFoldingAction* action : actions) {
    XLS_RET_CHECK(action != nullptr);
    XLS_RETURN_IF_ERROR(checker.Check(*action));
  }
  return absl::OkStatus();
}

absl::Status VerifyUniqueCompositionIds(
    absl::Span<const std::unique_ptr<BinaryFoldingAction>> actions) {
  CompositionIdChecker checker;
  for (const std::unique_ptr<BinaryFoldingAction>& action : actions) {
    XLS_RET_CHECK(action != nullptr);
    XLS_RETURN_IF_ERROR(checker.Check(*action));
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> WouldCommittingFoldingActionCreateDataCycle(
    const NodeForwardDependencyAnalysis& nda, const BinaryFoldingAction& fold) {
  const FunctionBase* f = nda.bound_function();
  XLS_RET_CHECK_EQ(fold.GetFrom()->operand_count(),
                   fold.GetTo()->operand_count());
  for (int64_t op_id = 0; op_id < fold.GetTo()->operand_count(); ++op_id) {
    Node* from_op = fold.GetFrom()->operand(op_id);
    Node* to_op = fold.GetTo()->operand(op_id);
    if (from_op != to_op && f->Contains(from_op) &&
        nda.IsDependent(fold.GetTo(), from_op)) {
      return true;
    }
  }
  return false;
}

absl::StatusOr<bool> WouldCommittingFoldingActionCreateVisibilityCycle(
    const NodeForwardDependencyAnalysis& nda, const BinaryFoldingAction& fold) {
  for (const FoldingAction::VisibilityEdges* edges :
       {&fold.GetFromVisibilityEdges(), &fold.GetToVisibilityEdges()}) {
    for (const auto& edge : *edges) {
      XLS_ASSIGN_OR_RETURN(
          bool is_independent,
          IsVisibilityIndependentOf(nda, edge.operand, edge.node,
                                    {fold.GetFrom(), fold.GetTo()}));
      if (!is_independent) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace xls
