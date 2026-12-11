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

#ifndef XLS_PASSES_FOLDING_GRAPH_H_
#define XLS_PASSES_FOLDING_GRAPH_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/ir/op.h"
#include "xls/passes/node_dependency_analysis.h"
#include "xls/passes/resource_sharing_equivalence.h"
#include "xls/passes/visibility_analysis.h"
#include "ortools/graph/graph.h"

namespace xls {

// Identifies a node `part` produced by an EquivalenceMapping application.
struct CompositionPart {
  // The EquivalenceMapping that produced the `part`, where the part is stored
  // in a temporary package created by the mapping.
  std::shared_ptr<EquivalenceMapping> mapping;
  Node* part;

  // Comparing mappings is non trivial; it is expensive to compare mapping's
  // destination temporary packages and not full proof: two mappings can produce
  // isomorphic temp IR and only differ in their operand/output handling. So we
  // require the folding graph user to provide a unique ID for each composition.
  // This is not optional, and the default value indicates the user forgot to
  // assign an ID which we use to return a status error.
  constexpr static int64_t kUnassignedCompositionId = -1;
  int64_t composition_id = kUnassignedCompositionId;

  // If the `part` node is the same, the mapping producing it is the same.
  bool operator==(const CompositionPart& other) const {
    return composition_id == other.composition_id && part == other.part;
  }
};

// Ordering key for sources and destinations of folding actions.
struct NodeOrPartId {
  int64_t node_id;
  std::optional<int64_t> composition_id = std::nullopt;
  std::optional<int64_t> part_id = std::nullopt;

  auto operator<=>(const NodeOrPartId&) const = default;
};

// This class represents a single folding action where the destination of the
// folding operation is a single IR node.
//
// Folding is the code transformation that re-uses a given hardware resource
// (e.g., multiplier) for multiple IR operations.
//
// Consider for example the following IR:
//   a2 = umul a1, a0
//   b2 = umul b1, b0
//   c  = sel(s, a2, b2)
//
// The code above can be rewritten into
//   lhs = sel(s, a1, b1)
//   rhs = sel(s, a0, b0)
//   c   = umul lhs, rhs
//
// The last version of the code is obtained by folding the two multiplications
// together.
//
// This class is meant to be extended with sub-classes that specify the sources
// (e.g., a single IR node, or a set of nodes) of the folding operation.
//
// Visibility is used to understand which inputs to select as the operands of
// the folded IR node. A node's visibility is an expression which evaluates to
// true whenever the node's value impacts the value of outputs from a function,
// stored in a proc's state, or sent via channels.
//
// Instead of pre-computing visibility expressions, folding actions store the
// edges in the def-use graph between operands and nodes that should be used to
// compose a visibility expression. Such an edge indicates that visibility of
// the operand through the node is conditional.
class FoldingAction {
 public:
  using VisibilityEdges =
      absl::flat_hash_set<OperandVisibilityAnalysis::OperandNode>;

  // This function returns the destination of the folding action.
  Node* GetTo() const { return to_; }

  // Returns the destination, or a decomposed part of it, of the folding action.
  Node* GetToOrPart() const {
    return to_composition_.has_value() ? to_composition_->part : to_;
  }

  // Returns an ordering key for the destination.
  NodeOrPartId GetToId() const {
    if (!to_composition_.has_value()) {
      return NodeOrPartId{.node_id = to_->id()};
    }
    return NodeOrPartId{.node_id = to_->id(),
                        .composition_id = to_composition_->composition_id,
                        .part_id = to_composition_->part->id()};
  }

  // The (operand -> node) edges that impact visibility of the 'to' node. Each
  // edge indicates that the visibility of operand through node is conditional.
  const VisibilityEdges& GetToVisibilityEdges() const { return to_edges_; }

  // This function returns true if the operation performed by the nodes involved
  // is signed (e.g., smul), false otherwise (e.g., umul).
  bool IsSigned() const { return GetToOrPart()->op() == Op::kSMul; }

  // Return the estimate on the amount of area that will be saved if this
  // folding is performed
  double area_saved() const { return area_saved_; }

  const absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>>&
  mappings() const {
    return mappings_;
  }

  const std::optional<CompositionPart>& to_composition() const {
    return to_composition_;
  }

 protected:
  FoldingAction(Node* to, VisibilityEdges to_edges, double area_saved,
                absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>>
                    mappings = {},
                std::optional<CompositionPart> to_composition = std::nullopt)
      : to_(to),
        to_edges_(std::move(to_edges)),
        area_saved_(area_saved),
        mappings_(std::move(mappings)),
        to_composition_(std::move(to_composition)) {}

 private:
  Node* to_;
  VisibilityEdges to_edges_;
  double area_saved_;
  absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>> mappings_;
  std::optional<CompositionPart> to_composition_;
};

// This class represents a single folding action from an IR node into another IR
// node.
//
// An example of such folding action is the following.
// Consider the following IR:
//   a2 = umul a1, a0
//   b2 = umul b1, b0
//   r  = priority_sel(s, cases=[a2, b2])
//
// An instance of the class BinaryFoldingAction where
// - @from is "a2"
// - @to is "b2"
// - @to_case_number is 1 and
// - @select is "r"
// is the folding that transforms the code above into the code below:
//   custom_s = bit_slice(s, start=0, width=1)
//   lhs = priority_sel(custom_s, cases=[a1], default=b1)
//   rhs = priority_sel(custom_s, cases=[a0], default=b0)
//   r   = umul lhs, rhs
class BinaryFoldingAction : public FoldingAction {
 public:
  BinaryFoldingAction(
      Node* from, Node* to, VisibilityEdges from_edges = {},
      VisibilityEdges to_edges = {}, double area_saved = 0.0,
      absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>> mappings =
          {},
      absl::flat_hash_set<Node*> sinks = {},
      std::optional<CompositionPart> from_composition = std::nullopt,
      std::optional<CompositionPart> to_composition = std::nullopt)
      : FoldingAction{to, std::move(to_edges), area_saved, std::move(mappings),
                      std::move(to_composition)},
        from_{from},
        from_edges_{std::move(from_edges)},
        sinks_{std::move(sinks)},
        from_composition_{std::move(from_composition)} {}

  Node* GetFrom() const { return from_; }

  // Returns the source, or a decomposed part of it, of the folding action.
  Node* GetFromOrPart() const {
    return from_composition_.has_value() ? from_composition_->part : from_;
  }

  // Returns an ordering key for the source.
  NodeOrPartId GetFromId() const {
    if (!from_composition_.has_value()) {
      return NodeOrPartId{.node_id = from_->id()};
    }
    return NodeOrPartId{.node_id = from_->id(),
                        .composition_id = from_composition_->composition_id,
                        .part_id = from_composition_->part->id()};
  }

  const VisibilityEdges& GetFromVisibilityEdges() const { return from_edges_; }

  const absl::flat_hash_set<Node*>& GetSinks() const { return sinks_; }

  const std::optional<CompositionPart>& from_composition() const {
    return from_composition_;
  }

  // Returns "FROM_NAME->TO_NAME" where each name is either "NODE_NAME" or
  // "NODE_NAME:COMPOSITION_ID:PART_NAME" if the node is being decomposed.
  std::string GetName() const {
    auto name_with_part = [](Node* node,
                             const std::optional<CompositionPart>& comp) {
      if (!comp.has_value()) {
        return node->GetName();
      }
      return absl::StrCat(node->GetName(), ":", comp->composition_id, ":",
                          comp->part->GetName());
    };
    return absl::StrCat(name_with_part(from_, from_composition_), "->",
                        name_with_part(GetTo(), to_composition()));
  }

 private:
  Node* from_;
  VisibilityEdges from_edges_;
  absl::flat_hash_set<Node*> sinks_;
  std::optional<CompositionPart> from_composition_;
};

// This class represents a single folding action from a set of IR nodes into
// another IR node.
//
// An example of such folding action is the following.
// Consider the following IR:
//   a2 = umul a1, a0
//   b2 = umul b1, b0
//   c2 = umul c1, c0
//   d2 = umul d1, d0
//   r  = priority_sel(s, cases=[a2, b2, c2, d2])
//
// An instance of the class NaryFoldingAction where
// - @from is "<a2, 0>, <b2, 1>, <c2, 2>"
// - @to is "d2"
// - @to_case_number is "3" and
// - @select is "r"
// is the folding the transforms the code above into the code below:
//   custom_s = bit_slice(s, start=0, width=3)
//   lhs = priority_sel(custom_s, cases=[a1, b1, c1], default=d1)
//   rhs = priority_sel(custom_s, cases=[a0, b0, c0], default=d0)
//   r   = umul lhs, rhs
class NaryFoldingAction : public FoldingAction {
 public:
  struct NodeVisibility {
    Node* node;
    VisibilityEdges edges;
    absl::flat_hash_set<Node*> sinks;
    std::optional<CompositionPart> composition = std::nullopt;

    Node* GetNodeOrPart() const {
      return composition.has_value() ? composition->part : node;
    }

    NodeOrPartId GetNodeOrPartId() const {
      if (!composition.has_value()) {
        return NodeOrPartId{.node_id = node->id()};
      }
      return NodeOrPartId{.node_id = node->id(),
                          .composition_id = composition->composition_id,
                          .part_id = composition->part->id()};
    }

    bool operator==(const NodeVisibility& other) const = default;
  };

  NaryFoldingAction(
      std::vector<NodeVisibility>&& froms, Node* to, VisibilityEdges to_edges,
      double area_saved = 0.0,
      absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>> mappings =
          {},
      std::optional<CompositionPart> to_composition = std::nullopt)
      : FoldingAction{to, std::move(to_edges), area_saved, std::move(mappings),
                      std::move(to_composition)},
        from_(std::move(froms)) {}

  absl::Span<const NodeVisibility> GetFrom() const { return from_; }

  // Returns the CompositionPart for the the given source node, or nullopt if
  // the source is not decomposed.
  std::optional<CompositionPart> from_composition(Node* from) const {
    for (const NodeVisibility& nv : from_) {
      if (nv.node == from) {
        return nv.composition;
      }
    }
    return std::nullopt;
  }

  // Returns the given source of the folding action, or the part of it that will
  // be shared once decomposed.
  Node* GetFromOrPart(Node* from) const {
    for (const NodeVisibility& nv : from_) {
      if (nv.node == from) {
        return nv.GetNodeOrPart();
      }
    }
    return from;
  }

  static absl::StatusOr<std::unique_ptr<NaryFoldingAction>> Clone(
      const NaryFoldingAction& other,
      const absl::flat_hash_map<Node*, Node*>& original_node_to_clone);

  uint64_t GetNumberOfFroms() const { return from_.size(); }

 private:
  std::vector<NodeVisibility> from_;
};

// This class organizes the set of binary folding given as input into a graph
// where a binary folding from node ni to the node nj is an edge from ni to nj.
class FoldingGraph {
 public:
  FoldingGraph(
      FunctionBase* f,
      std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions);

  // Returns a set of sets of edges, one outermost set per clique found.
  // Each outermost set includes the set of edges of the graph that creates a
  // clique within that graph.
  absl::flat_hash_set<absl::flat_hash_set<BinaryFoldingAction*>>
  GetEdgeCliques();

  // Returns the connected components of the folding graph.
  std::vector<absl::flat_hash_set<BinaryFoldingAction*>>
  GetConnectedComponents();

  // Returns the IR function that this folding graph represents.
  FunctionBase* function() const;

  // Returns all the nodes of the folding graph.
  std::vector<Node*> GetNodes() const;

  // Returns all the edges of the folding graph.
  std::vector<BinaryFoldingAction*> GetEdges() const;

  // Returns the in-degree of the node @n.
  uint64_t GetInDegree(Node* n) const;

  // Returns the out-degree of the node @n.
  uint64_t GetOutDegree(Node* n) const;

  // Returns all the edges of the folding graph that have @n as destination.
  // In other words, these are edges that have @n as head.
  std::vector<BinaryFoldingAction*> GetEdgesTo(Node* n) const;

  // Returns the edge that shares `from` into `to`, or nullptr if no such edge
  // exists. Each argument is a node or a part of a decomposition.
  BinaryFoldingAction* GetEdge(Node* from, Node* to) const;

 private:
  using NodeIndex = int32_t;
  using EdgeIndex = int32_t;
  using Graph = ::util::ReverseArcStaticGraph<NodeIndex, EdgeIndex>;
  FunctionBase* f_;
  std::unique_ptr<Graph> graph_;
  std::vector<Node*> nodes_;
  absl::flat_hash_map<Node*, NodeIndex> node_to_index_;
  std::vector<std::unique_ptr<BinaryFoldingAction>> edges_;
  absl::flat_hash_set<absl::flat_hash_set<NodeIndex>> cliques_;

  void AddNodes(
      absl::Span<const std::unique_ptr<BinaryFoldingAction>> foldable_actions);
  void AddEdges(
      std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions);
  void IdentifyCliques();
};

// Returns all nodes of `part_op` from the first decomposition of `node`
// matching `decomp_filter` (if provided) and containing at least one `part_op`
// node. The returned part nodes are sorted by node ID.
absl::StatusOr<std::vector<CompositionPart>> DecomposeParts(
    Node* node, Op part_op, int64_t composition_id = 0,
    std::optional<absl::FunctionRef<bool(FunctionBase*)>> decomp_filter =
        std::nullopt);

// Returns an error if any action's CompositionPart has an unassigned id, if
// distinct decompositions of the same node share an id, or if parts of the same
// decomposition use different ids.
absl::Status VerifyUniqueCompositionIds(
    absl::Span<BinaryFoldingAction* const> actions);
absl::Status VerifyUniqueCompositionIds(
    absl::Span<const std::unique_ptr<BinaryFoldingAction>> actions);

// Checks if building visibility expression as result of performing this folding
// would create a data cycle.
absl::StatusOr<bool> WouldCommittingFoldingActionCreateDataCycle(
    const NodeForwardDependencyAnalysis& nda, const BinaryFoldingAction& fold);

// Checks if building visibility expression as result of performing this folding
// would create a visibility cycle.
absl::StatusOr<bool> WouldCommittingFoldingActionCreateVisibilityCycle(
    const NodeForwardDependencyAnalysis& nda, const BinaryFoldingAction& fold);

inline absl::StatusOr<bool> WouldCommittingFoldingActionCreateCycle(
    const NodeForwardDependencyAnalysis& nda, const BinaryFoldingAction& fold) {
  XLS_ASSIGN_OR_RETURN(bool data_cycle,
                       WouldCommittingFoldingActionCreateDataCycle(nda, fold));
  if (data_cycle) {
    return true;
  }
  return WouldCommittingFoldingActionCreateVisibilityCycle(nda, fold);
}
}  // namespace xls

#endif  // XLS_PASSES_FOLDING_GRAPH_H_
