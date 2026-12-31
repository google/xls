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

#include "xls/passes/bdd_query_engine.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "cppitertools/enumerate.hpp"
#include "cppitertools/zip.hpp"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/data_structures/binary_decision_diagram.h"
#include "xls/data_structures/inline_bitmap.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/abstract_evaluator.h"
#include "xls/ir/abstract_node_evaluator.h"
#include "xls/ir/bits.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/bdd_evaluator.h"
#include "xls/passes/predicate_state.h"
#include "xls/passes/query_engine.h"

namespace xls {

namespace {

// BDD evaluation of very wide data paths for shifts and dynamic slices can
// grow exponentially and hang the fuzzer or optimizer. We restrict evaluations
// of these operations to nodes below this bit width threshold to prevent
// explosion.
constexpr int64_t kMaxBddShiftAndSliceBitWidth = 128;

// Ops which can cause BDD explosion when evaluated at very large bit widths
// due to O(N^2) expansion, and which do not benefit from early saturation.
constexpr auto kShiftAndSliceOps = std::to_array<Op>({
    Op::kShll,
    Op::kShrl,
    Op::kShra,
    Op::kDynamicBitSlice,
    Op::kBitSliceUpdate,
});

// Ops which don't really have any reasonable BDD interpretation or which we
// otherwise wish to ignore (eg Gate, Map etc).
constexpr auto kNonAnalyzableOps = std::to_array<Op>({
    Op::kAfterAll,
    Op::kMinDelay,
    Op::kArray,
    Op::kArrayConcat,
    Op::kArrayIndex,
    Op::kArraySlice,
    Op::kArrayUpdate,
    Op::kAssert,
    Op::kCountedFor,
    Op::kCover,
    Op::kGate,
    Op::kInputPort,
    Op::kInstantiationInput,
    Op::kInstantiationOutput,
    Op::kInvoke,
    Op::kMap,
    Op::kNewChannel,
    Op::kOutputPort,
    Op::kParam,
    Op::kStateRead,
    Op::kNext,
    Op::kReceive,
    Op::kRecvChannelEnd,
    Op::kRegisterRead,
    Op::kRegisterWrite,
    Op::kSend,
    Op::kSendChannelEnd,
    Op::kTrace,
    Op::kTuple,
    Op::kTupleIndex,
});

constexpr auto kMultiplicationOps = std::to_array<Op>({
    Op::kSMul,
    Op::kUMul,
    Op::kSMulp,
    Op::kUMulp,
    Op::kSDiv,
    Op::kUDiv,
    Op::kSMod,
    Op::kUMod,
});

// Returns whether the given op should be included in BDD computations.
bool ShouldEvaluate(const Node* node) {
  if (!node->GetType()->IsBits()) {
    return false;
  }
  if (node->OpIn(kShiftAndSliceOps)) {
    int64_t width = node->BitCountOrDie();
    if (node->op() == Op::kDynamicBitSlice) {
      width = std::max(width, node->operand(0)->BitCountOrDie());
    }
    if (width > kMaxBddShiftAndSliceBitWidth) {
      return false;
    }
  }
  return !(node->OpIn(kNonAnalyzableOps) || node->OpIn(kMultiplicationOps));
}

}  // namespace

class BddQueryEngine::AssumingQueryEngine final : public QueryEngine {
 public:
  AssumingQueryEngine(const BddQueryEngine* query_engine,
                      BddNodeIndex assumption)
      : query_engine_(query_engine), assumption_(assumption) {}
  AssumingQueryEngine(std::shared_ptr<BddQueryEngine> query_engine,
                      BddNodeIndex assumption)
      : query_engine_storage_(std::move(query_engine)),
        query_engine_(query_engine_storage_.get()),
        assumption_(assumption) {}

  absl::StatusOr<ReachedFixpoint> Populate(FunctionBase* f) override;
  bool IsTracked(Node* node) const override;
  std::optional<SharedLeafTypeTree<TernaryVector>> GetTernary(
      Node* node) const override;
  std::unique_ptr<QueryEngine> SpecializeGivenPredicate(
      const absl::btree_set<PredicateState>& state) const override;
  std::unique_ptr<QueryEngine> SpecializeGiven(
      const absl::btree_map<Node*, ValueKnowledge, Node::NodeIdLessThan>&
          givens) const override;
  LeafTypeTree<IntervalSet> GetIntervals(Node* node) const override;
  bool AtMostOneTrue(absl::Span<TreeBitLocation const> bits) const override;
  bool AtLeastOneTrue(absl::Span<TreeBitLocation const> bits) const override;
  bool Implies(const TreeBitLocation& a,
               const TreeBitLocation& b) const override;
  std::optional<Bits> ImpliedNodeValue(
      absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
      Node* node) const override;
  std::optional<TernaryVector> ImpliedNodeTernary(
      absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
      Node* node) const override;
  bool KnownEquals(const TreeBitLocation& a,
                   const TreeBitLocation& b) const override;
  bool KnownNotEquals(const TreeBitLocation& a,
                      const TreeBitLocation& b) const override;
  bool IsKnown(const TreeBitLocation& bit) const override;
  std::optional<bool> KnownValue(const TreeBitLocation& bit) const override;
  bool IsAllZeros(Node* n) const override;
  bool IsAllOnes(Node* n) const override;
  bool IsFullyKnown(Node* n) const override;

 private:
  std::shared_ptr<BddQueryEngine> query_engine_storage_;
  const BddQueryEngine* query_engine_;

  BddNodeIndex assumption_;
};

absl::StatusOr<ReachedFixpoint> BddQueryEngine::AssumingQueryEngine::Populate(
    FunctionBase* f) {
  return absl::UnimplementedError("Cannot populate forwarding engine!");
}

bool BddQueryEngine::AssumingQueryEngine::IsTracked(Node* node) const {
  return query_engine_->IsTracked(node);
}
std::optional<SharedLeafTypeTree<TernaryVector>>
BddQueryEngine::AssumingQueryEngine::GetTernary(Node* node) const {
  return query_engine_->GetTernary(node, assumption_);
};

std::unique_ptr<QueryEngine>
BddQueryEngine::AssumingQueryEngine::SpecializeGivenPredicate(
    const absl::btree_set<PredicateState>& state) const {
  return SpecializeGiven(PredicateStatesToGivens(state));
}

std::unique_ptr<QueryEngine>
BddQueryEngine::AssumingQueryEngine::SpecializeGiven(
    const absl::btree_map<Node*, ValueKnowledge, Node::NodeIdLessThan>& givens)
    const {
  BddNodeIndex new_assumption =
      query_engine_->ConjoinGivens(assumption_, givens);
  if (query_engine_storage_ != nullptr) {
    return std::make_unique<AssumingQueryEngine>(query_engine_storage_,
                                                 new_assumption);
  }
  return std::make_unique<AssumingQueryEngine>(query_engine_, new_assumption);
}

LeafTypeTree<IntervalSet> BddQueryEngine::AssumingQueryEngine::GetIntervals(
    Node* node) const {
  // The default QueryEngine::GetIntervals implementation will inherit the
  // specialization from GetTernary.
  return QueryEngine::GetIntervals(node);
}

bool BddQueryEngine::AssumingQueryEngine::AtMostOneTrue(
    absl::Span<TreeBitLocation const> bits) const {
  return query_engine_->AtMostOneTrue(bits, assumption_);
}

bool BddQueryEngine::AssumingQueryEngine::AtLeastOneTrue(
    absl::Span<TreeBitLocation const> bits) const {
  return query_engine_->AtLeastOneTrue(bits, assumption_);
}

bool BddQueryEngine::AssumingQueryEngine::Implies(
    const TreeBitLocation& a, const TreeBitLocation& b) const {
  if (!IsTracked(a.node()) || !IsTracked(b.node())) {
    return false;
  }

  std::optional<BddNodeIndex> a_bdd = query_engine_->GetBddNode(a);
  if (!a_bdd.has_value()) {
    return false;
  }

  std::optional<BddNodeIndex> b_bdd = query_engine_->GetBddNode(b);
  if (!b_bdd.has_value()) {
    return false;
  }

  if (assumption_ == query_engine_->bdd().one() || assumption_ == *a_bdd) {
    return query_engine_->Implies(*a_bdd, *b_bdd);
  }
  return query_engine_->Implies(query_engine_->bdd().And(*a_bdd, assumption_),
                                *b_bdd);
}

std::optional<Bits> BddQueryEngine::AssumingQueryEngine::ImpliedNodeValue(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    Node* node) const {
  return query_engine_->ImpliedNodeValue(predicate_bit_values, node,
                                         assumption_);
}

std::optional<TernaryVector>
BddQueryEngine::AssumingQueryEngine::ImpliedNodeTernary(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    Node* node) const {
  return query_engine_->ImpliedNodeTernary(predicate_bit_values, node,
                                           assumption_);
}

bool BddQueryEngine::AssumingQueryEngine::KnownEquals(
    const TreeBitLocation& a, const TreeBitLocation& b) const {
  return query_engine_->KnownEquals(a, b, assumption_);
}

bool BddQueryEngine::AssumingQueryEngine::KnownNotEquals(
    const TreeBitLocation& a, const TreeBitLocation& b) const {
  return query_engine_->KnownNotEquals(a, b, assumption_);
}

bool BddQueryEngine::AssumingQueryEngine::IsKnown(
    const TreeBitLocation& bit) const {
  return query_engine_->IsKnown(bit, assumption_);
}
std::optional<bool> BddQueryEngine::AssumingQueryEngine::KnownValue(
    const TreeBitLocation& bit) const {
  return query_engine_->KnownValue(bit, assumption_);
}
bool BddQueryEngine::AssumingQueryEngine::IsAllZeros(Node* n) const {
  return query_engine_->IsAllZeros(n, assumption_);
}
bool BddQueryEngine::AssumingQueryEngine::IsAllOnes(Node* n) const {
  return query_engine_->IsAllOnes(n, assumption_);
}
bool BddQueryEngine::AssumingQueryEngine::IsFullyKnown(Node* n) const {
  return query_engine_->IsFullyKnown(n, assumption_);
}

namespace {

using BddVector = std::vector<SaturatingBddNodeIndex>;
using BddSpan = absl::Span<const SaturatingBddNodeIndex>;
using BddTree = LeafTypeTree<BddVector>;
using BddTreeView = LeafTypeTreeView<BddVector>;
using SharedBddTree = SharedLeafTypeTree<BddVector>;

BddVector CreateUnknownVector(int64_t size, BinaryDecisionDiagram* bdd) {
  BddVector bdd_vector;
  bdd_vector.reserve(size);
  absl::c_move(bdd->NewVariables(size), std::back_inserter(bdd_vector));
  return bdd_vector;
}

absl::StatusOr<BddTree> CreateUnknownOfType(Type* type,
                                            BinaryDecisionDiagram* bdd) {
  return BddTree::CreateFromFunction(
      type, [bdd](Type* leaf_type) -> absl::StatusOr<BddVector> {
        return CreateUnknownVector(leaf_type->GetFlatBitCount(), bdd);
      });
}

class BddNodeEvaluator : public AbstractNodeEvaluator<SaturatingBddEvaluator> {
 public:
  BddNodeEvaluator(SaturatingBddEvaluator& evaluator,
                   std::function<BddTreeView(Node*)> get_variables)
      : AbstractNodeEvaluator(evaluator), get_variables_(get_variables) {}

  absl::Status InjectValue(Node* node, const BddTree* value) {
    if (value == nullptr) {
      return SetValue(node, get_variables_(node).AsShared());
    }
    return SetValue(node, value->AsView().AsShared());
  }

  absl::Status DefaultHandler(Node* node) override {
    return SetValue(node, get_variables_(node).AsShared());
  }

 private:
  std::function<BddTreeView(Node*)> get_variables_;
};

}  // namespace

BddTree BddQueryEngine::ComputeInfo(
    Node* node, absl::Span<const BddTree* const> operand_infos) const {
  if (!ShouldEvaluate(node)) {
    VLOG(3) << "  node filtered out by generic ShouldEvaluate heuristic.";
    return leaf_type_tree::Clone(GetVariablesFor(NodeRef(node)));
  }
  if (node_filter_.has_value() && !(*node_filter_)(node)) {
    VLOG(3) << "  node filtered out by configured filter.";
    return leaf_type_tree::Clone(GetVariablesFor(NodeRef(node)));
  }

  VLOG(3) << "  computing BDD value...";
  BddNodeEvaluator node_evaluator(*evaluator_, [this](Node* node) {
    return GetVariablesFor(NodeRef(node));
  });
  absl::flat_hash_set<Node*> injected_operands;
  injected_operands.reserve(node->operand_count());
  for (auto [operand, operand_info] :
       iter::zip(node->operands(), operand_infos)) {
    if (auto [_, inserted] = injected_operands.insert(operand); !inserted) {
      // We've already injected the value for this operand.
      continue;
    }
    CHECK_OK(node_evaluator.InjectValue(operand, operand_info));
  }
  CHECK_OK(node->VisitSingleNode(&node_evaluator));
  absl::flat_hash_map<Node*, SharedBddTree> values =
      std::move(node_evaluator).values();
  LeafTypeTree<BddVector> result = std::move(values.at(node)).ToOwned();
  int64_t new_variables = 0;
  CHECK_OK(leaf_type_tree::ForEachIndex(
      result.AsMutableView(),
      [&](Type* leaf_type, BddVector& bdd_vector,
          absl::Span<const int64_t> tree_index) -> absl::Status {
        for (auto [bit_index, bdd_node] : iter::enumerate(bdd_vector)) {
          // Associate a new BDD variable with each bit that exceeded the
          // complexity limit, so we can continue reasoning while acknowledging
          // that we no longer model this bit's value.
          if (ExceedsComplexityLimit(bdd_node)) {
            bdd_node =
                GetVariableFor(TreeBitLocation(node, bit_index, tree_index));
            new_variables++;
          }
        }
        return absl::OkStatus();
      }));
  if (new_variables > 0) {
    VLOG(3) << absl::StreamFormat(
        "  introduced %d new variables due to complexity limit.",
        new_variables);
  }
  return result;
}

absl::Status BddQueryEngine::MergeWithGiven(BddVector& info,
                                            const BddVector& given) const {
  XLS_RET_CHECK_EQ(info.size(), given.size());
  for (auto [bit, given_bit] : iter::zip(info, given)) {
    if (std::holds_alternative<BddSaturated>(given_bit)) {
      continue;
    }
    if (ExceedsComplexityLimit(bit) ||
        std::get<BddNodeIndex>(given_bit) == bdd_->zero() ||
        std::get<BddNodeIndex>(given_bit) == bdd_->one()) {
      bit = given_bit;
    }
  }
  return absl::OkStatus();
}

absl::btree_map<Node*, ValueKnowledge, Node::NodeIdLessThan>
BddQueryEngine::PredicateStatesToGivens(
    const absl::btree_set<PredicateState>& state) {
  absl::btree_map<Node*, ValueKnowledge, Node::NodeIdLessThan> givens;
  for (const PredicateState& ps : state) {
    if (ps.IsBasePredicate()) {
      continue;
    }
    if (ps.IsSelectPredicate()) {
      // Add the assumption that this arm of the select is taken.
      //
      // We need to build the equality assertion.
      Node* selector = ps.selector();
      CHECK(selector->GetType()->IsBits());
      if (ps.node()->Is<Select>()) {
        if (ps.IsDefaultArm()) {
          // The selector can be assumed to be past the end of the cases...
          // unless it doesn't fit, in which case this is impossible.
          int64_t num_cases = ps.node()->As<Select>()->cases().size();
          if (Bits::MinBitCountUnsigned(num_cases) <=
              selector->BitCountOrDie()) {
            IntervalSet intervals(selector->BitCountOrDie());
            intervals.AddInterval(
                Interval::Closed(UBits(ps.node()->As<Select>()->cases().size(),
                                       selector->BitCountOrDie()),
                                 Bits::AllOnes(selector->BitCountOrDie())));
            intervals.Normalize();

            if (auto it = givens.find(selector);
                it != givens.end() && it->second.intervals.has_value()) {
              intervals = IntervalSet::Intersect(intervals,
                                                 it->second.intervals->Get({}));
            }
            givens[selector].intervals =
                IntervalSetTree::CreateSingleElementTree(selector->GetType(),
                                                         std::move(intervals));
          } else {
            // TODO(epastor): Use the impossibility of the default case somehow.
          }
        } else {
          // The selector can be assumed equal to the arm index... unless it
          // doesn't fit, in which case this is impossible.
          if (Bits::MinBitCountUnsigned(ps.arm_index()) <=
              selector->BitCountOrDie()) {
            IntervalSet intervals = IntervalSet::Precise(
                UBits(ps.arm_index(), selector->BitCountOrDie()));
            if (auto it = givens.find(selector);
                it != givens.end() && it->second.intervals.has_value()) {
              intervals = IntervalSet::Intersect(intervals,
                                                 it->second.intervals->Get({}));
            }
            givens[selector].intervals =
                IntervalSetTree::CreateSingleElementTree(selector->GetType(),
                                                         std::move(intervals));
          } else {
            // TODO(epastor): Use the impossibility of this arm somehow.
          }
        }
      } else if (ps.node()->Is<PrioritySelect>()) {
        // PrioritySelect has a selector which is a vector of bits.
        Node* selector = ps.selector();
        CHECK(selector->GetType()->IsBits());
        if (ps.IsDefaultArm()) {
          // The default arm is taken iff all bits are zero.
          IntervalSet intervals =
              IntervalSet::Precise(UBits(0, selector->BitCountOrDie()));
          if (auto it = givens.find(selector);
              it != givens.end() && it->second.intervals.has_value()) {
            intervals = IntervalSet::Intersect(intervals,
                                               it->second.intervals->Get({}));
          }
          givens[selector].intervals = IntervalSetTree::CreateSingleElementTree(
              selector->GetType(), std::move(intervals));
        } else {
          // The arm is taken iff the corresponding bit is one and all previous
          // bits are zero.
          CHECK_LT(ps.arm_index(), selector->BitCountOrDie());
          TernaryVector ternary(selector->BitCountOrDie(),
                                TernaryValue::kUnknown);
          for (int64_t i = 0; i < ps.arm_index(); ++i) {
            ternary[i] = TernaryValue::kKnownZero;
          }
          ternary[ps.arm_index()] = TernaryValue::kKnownOne;

          if (auto it = givens.find(selector);
              it != givens.end() && it->second.ternary.has_value()) {
            if (!ternary_ops::UpdateWithUnion(ternary,
                                              it->second.ternary->Get({}))
                     .ok()) {
              // TODO(epastor): Use the impossibility of this arm somehow.
            }
          }
          givens[selector].ternary = TernaryTree::CreateSingleElementTree(
              selector->GetType(), std::move(ternary));
        }
      } else if (ps.node()->Is<OneHotSelect>()) {
        // OneHotSelect has a selector which is a vector of bits.
        Node* selector = ps.selector();
        CHECK(selector->GetType()->IsBits());
        // The arm is taken iff the corresponding bit is one.
        CHECK_LT(ps.arm_index(), selector->BitCountOrDie());
        TernaryVector ternary(selector->BitCountOrDie(),
                              TernaryValue::kUnknown);
        ternary[ps.arm_index()] = TernaryValue::kKnownOne;
        if (auto it = givens.find(selector);
            it != givens.end() && it->second.ternary.has_value()) {
          if (!ternary_ops::UpdateWithUnion(ternary,
                                            it->second.ternary->Get({}))
                   .ok()) {
            // TODO(epastor): Use the impossibility of this arm somehow.
          }
        }
        givens[selector].ternary = TernaryTree::CreateSingleElementTree(
            selector->GetType(), std::move(ternary));
      } else {
        LOG(FATAL) << "Unsupported select type: " << ps.node();
      }
    } else if (ps.IsArrayUpdatePredicate()) {
      VLOG(4) << "ArrayUpdatePredicate for: " << ps.node();
      // Add an assumption that the indices are in or out of bounds.
      std::vector<BddNodeIndex> in_bounds_checks;
      in_bounds_checks.reserve(ps.indices().size());
      Type* array_type = ps.node()->GetType();
      for (Node* index : ps.indices()) {
        CHECK(array_type->IsArray());
        const int64_t array_bound = array_type->AsArrayOrDie()->size();

        CHECK(index->GetType()->IsBits());
        if (index->BitCountOrDie() >= Bits::MinBitCountUnsigned(array_bound)) {
          // Could be out of bounds; add the check.
          IntervalSet intervals(index->BitCountOrDie());
          intervals.AddInterval(
              Interval::RightOpen(UBits(0, index->BitCountOrDie()),
                                  UBits(array_bound, index->BitCountOrDie())));
          intervals.Normalize();

          if (auto it = givens.find(index);
              it != givens.end() && it->second.intervals.has_value()) {
            intervals = IntervalSet::Intersect(intervals,
                                               it->second.intervals->Get({}));
          }
          givens[index].intervals = IntervalSetTree::CreateSingleElementTree(
              index->GetType(), std::move(intervals));
        }

        array_type = array_type->AsArrayOrDie()->element_type();
      }
    }
  }
  return givens;
}

std::unique_ptr<QueryEngine> BddQueryEngine::SpecializeGivenPredicate(
    const absl::btree_set<PredicateState>& state) const {
  return SpecializeGiven(PredicateStatesToGivens(state));
}

BddNodeIndex BddQueryEngine::ConjoinGivens(
    BddNodeIndex base_assumption,
    const absl::btree_map<Node*, ValueKnowledge, Node::NodeIdLessThan>& givens)
    const {
  if (base_assumption == bdd().zero()) {
    return bdd().zero();
  }
  std::vector<BddNodeIndex> assumptions;

  for (const auto& [node, value_knowledge] : givens) {
    if (value_knowledge.ternary.has_value()) {
      VLOG(3) << "Specializing on " << node->GetName() << " = "
              << value_knowledge.ternary->ToString(
                     [](TernarySpan span) { return xls::ToString(span); });
      CHECK_OK(leaf_type_tree::ForEachIndex(
          value_knowledge.ternary->AsView(),
          [&](Type*, TernarySpan ternary,
              absl::Span<const int64_t> tree_index) -> absl::Status {
            // Iterate from high to low bits; that way, if we prune some due to
            // exceeding the complexity limit, we will preferentially retain
            // high-order bit information.
            for (int64_t bit_index = static_cast<int64_t>(ternary.size()) - 1;
                 bit_index >= 0; --bit_index) {
              if (ternary_ops::IsUnknown(ternary[bit_index])) {
                continue;
              }
              std::optional<BddNodeIndex> bit =
                  GetBddNode(TreeBitLocation(node, bit_index, tree_index));
              if (!bit.has_value()) {
                continue;
              }
              assumptions.push_back(ternary[bit_index] ==
                                            TernaryValue::kKnownOne
                                        ? *bit
                                        : bdd().Not(*bit));
            }
            return absl::OkStatus();
          }));
    }
    if (value_knowledge.intervals.has_value()) {
      VLOG(3) << "Specializing on " << node->GetName() << " in "
              << value_knowledge.intervals->ToString();
      if (absl::c_any_of(value_knowledge.intervals->elements(),
                         [](const IntervalSet& intervals) {
                           return intervals.IsEmpty();
                         })) {
        // One of the interval sets is empty, so this is impossible to satisfy.
        return bdd().zero();
      }
      CHECK_OK(leaf_type_tree::ForEachIndex(
          value_knowledge.intervals->AsView(),
          [&](Type*, const IntervalSet& intervals,
              absl::Span<const int64_t> tree_index) -> absl::Status {
            if (intervals.IsMaximal()) {
              // No information; we can omit the checks.
              return absl::OkStatus();
            }
            std::optional<SharedBddTree> info = GetInfo(node);
            if (!info.has_value()) {
              return absl::OkStatus();
            }
            absl::Span<const SaturatingBddNodeIndex> bits =
                info->Get(tree_index);

            SaturatingBddNodeVector in_interval_checks;
            for (const Interval& interval : intervals.Intervals()) {
              if (std::optional<Bits> precise_value =
                      interval.GetPreciseValue();
                  precise_value.has_value()) {
                SaturatingBddNodeIndex is_value = evaluator_->Equals(
                    bits, evaluator_->BitsToVector(*precise_value));
                if (IsBddSaturated(is_value)) {
                  VLOG(3) << "SpecializeGiven exceeded complexity limit of "
                          << complexity_limit_ << " on: " << node->GetName()
                          << " in " << interval.ToString() << " (precise)";
                  // Since one of our checks exceeds the complexity limit, the
                  // result will also exceed it - so it will never have any
                  // effect.
                  return absl::OkStatus();
                }
                in_interval_checks.push_back(is_value);
                continue;
              }

              std::optional<SaturatingBddNodeIndex> lower_bound = std::nullopt;
              if (!interval.LowerBound().IsZero()) {
                lower_bound = evaluator_->UGreaterThanOrEqual(
                    bits, evaluator_->BitsToVector(interval.LowerBound()));
                if (IsBddSaturated(*lower_bound)) {
                  VLOG(3) << "SpecializeGiven exceeded complexity limit of "
                          << complexity_limit_ << " on: " << node->GetName()
                          << " in " << interval.ToString() << " (lower bound)";
                  // Since one of our checks exceeds the complexity limit, the
                  // result will also exceed it - so it will never have any
                  // effect.
                  return absl::OkStatus();
                }
              }

              std::optional<SaturatingBddNodeIndex> upper_bound = std::nullopt;
              if (!interval.UpperBound().IsAllOnes()) {
                upper_bound = evaluator_->ULessThanOrEqual(
                    bits, evaluator_->BitsToVector(interval.UpperBound()));
                if (IsBddSaturated(*upper_bound)) {
                  VLOG(3) << "SpecializeGiven exceeded complexity limit of "
                          << complexity_limit_ << " on: " << node->GetName()
                          << " in " << interval.ToString() << " (upper bound)";
                  // Since one of our checks exceeds the complexity limit, the
                  // result will also exceed it - so it will never have any
                  // effect.
                  return absl::OkStatus();
                }
              }

              // We should have at least one bound, since the interval set was
              // not maximal (checked above).
              XLS_RET_CHECK(lower_bound.has_value() || upper_bound.has_value());
              SaturatingBddNodeIndex in_interval;
              if (lower_bound.has_value() && upper_bound.has_value()) {
                in_interval = evaluator_->And(*lower_bound, *upper_bound);
                if (IsBddSaturated(in_interval)) {
                  VLOG(3) << "SpecializeGiven exceeded complexity limit of "
                          << complexity_limit_ << " on: " << node->GetName()
                          << " in " << interval.ToString() << " (joint)";
                  // Since one of our checks exceeds the complexity limit, the
                  // result will also exceed it - so it will never have any
                  // effect.
                  return absl::OkStatus();
                }
              } else if (lower_bound.has_value()) {
                in_interval = *lower_bound;
              } else {
                in_interval = *upper_bound;
              }
              in_interval_checks.push_back(in_interval);
            }
            SaturatingBddNodeIndex in_intervals =
                evaluator_->OrReduce(in_interval_checks).front();
            if (IsBddSaturated(in_intervals)) {
              VLOG(3) << "SpecializeGiven exceeded complexity limit of "
                      << complexity_limit_ << " on: " << node->GetName()
                      << " in " << intervals.ToString();
              return absl::OkStatus();
            }
            assumptions.push_back(ToBddNode(in_intervals));

            return absl::OkStatus();
          }));
    }
  }

  bool already_exceeded_limit = false;
  BddNodeIndex assumed = base_assumption;
  for (const BddNodeIndex& assumption : assumptions) {
    BddNodeIndex new_assumed = bdd().And(assumed, assumption);
    if (ExceedsComplexityLimit(new_assumed)) {
      if (!already_exceeded_limit) {
        VLOG(3) << "SpecializeGiven exceeded complexity limit of "
                << complexity_limit_;
        already_exceeded_limit = true;
      }
      continue;
    }
    assumed = new_assumed;
    if (assumed == bdd().zero()) {
      break;
    }
  }
  return assumed;
}

std::unique_ptr<QueryEngine> BddQueryEngine::SpecializeGiven(
    const absl::btree_map<Node*, ValueKnowledge, Node::NodeIdLessThan>& givens)
    const {
  return std::make_unique<AssumingQueryEngine>(
      this, ConjoinGivens(bdd().one(), givens));
}
bool BddQueryEngine::AtMostOneTrue(
    absl::Span<TreeBitLocation const> bits) const {
  return AtMostOneTrue(bits, std::nullopt);
}
bool BddQueryEngine::AtMostOneTrue(
    absl::Span<TreeBitLocation const> bits,
    std::optional<BddNodeIndex> assumption) const {
  // Computing this property is quadratic (at least) so limit the width.
  if (bits.size() > kOneHotSizeLimit) {
    return false;
  }

  if (bits.size() <= 1) {
    return true;
  }

  // Collect all the bits that are not known to be false; while we're at it, see
  // how many bits we have to assume to be true.
  std::vector<BddNodeIndex> bdd_bits;
  bdd_bits.reserve(bits.size());
  bool has_assumed_one = false;
  for (const TreeBitLocation& loc : bits) {
    if (IsTracked(loc.node())) {
      std::optional<BddNodeIndex> bdd_bit = GetBddNode(loc);
      if (bdd_bit.has_value()) {
        std::optional<bool> known_value = KnownValue(*bdd_bit, assumption);
        if (known_value.has_value() && !*known_value) {
          // This bit is known to be false, so we can ignore it.
          continue;
        }
        if (!known_value.has_value()) {
          bdd_bits.push_back(*bdd_bit);
          continue;
        }
      }
    }

    // This bit either has an unknown value or is known to be true.
    if (has_assumed_one) {
      // More than one unknown, so we can't have at most one true.
      return false;
    }
    has_assumed_one = true;
  }

  if (has_assumed_one) {
    // There's exactly one bit that is known (or must be assumed) to be set; to
    // have at most one true, the other bits must all be false... but all the
    // remaining bits are not statically known, so the answer is true if and
    // only if there are no remaining bits.
    return bdd_bits.empty();
  }

  if (bdd_bits.size() <= 1) {
    return true;
  }

  // Finally, we can just check that no two bits are simultaneously true.
  for (int64_t i = 0; i < bdd_bits.size() - 1; ++i) {
    BddNodeIndex lhs = bdd_bits[i];
    if (lhs == bdd().zero()) {
      continue;
    }
    if (assumption.has_value()) {
      lhs = bdd().And(*assumption, lhs);
      if (lhs == bdd().zero()) {
        continue;
      }
      if (ExceedsComplexityLimit(lhs)) {
        VLOG(3) << "AtMostOneTrue exceeded complexity limit of "
                << complexity_limit_;
        return false;
      }
    }

    for (int64_t j = i + 1; j < bdd_bits.size(); ++j) {
      if (!MutuallyExclusive(lhs, bdd_bits[j])) {
        return false;
      }
    }
  }
  return true;
}

std::optional<SharedLeafTypeTree<TernaryVector>> BddQueryEngine::GetTernary(
    Node* node) const {
  return GetTernary(node, /*assumption=*/std::nullopt);
}
std::optional<SharedLeafTypeTree<TernaryVector>> BddQueryEngine::GetTernary(
    Node* node, std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(node)) {
    return std::nullopt;
  }
  if (node->GetType()->IsBits() && node->BitCountOrDie() == 0) {
    return TernaryTree::CreateSingleElementTree(node->GetType(), {}).AsShared();
  }
  if (assumption.has_value() && *assumption == bdd().zero()) {
    return std::nullopt;
  }
  absl::StatusOr<TernaryTree> ltt = TernaryTree::CreateFromFunction(
      node->GetType(),
      [&](Type* leaf_type, absl::Span<const int64_t> tree_index)
          -> absl::StatusOr<TernaryVector> {
        TernaryVector ternary(leaf_type->GetFlatBitCount(),
                              TernaryValue::kUnknown);
        for (int64_t bit_index = 0; bit_index < leaf_type->GetFlatBitCount();
             ++bit_index) {
          std::optional<BddNodeIndex> bit =
              GetBddNode(TreeBitLocation(node, bit_index, tree_index));
          if (!bit.has_value()) {
            continue;
          }
          if (*bit == bdd().zero()) {
            ternary[bit_index] = TernaryValue::kKnownZero;
          } else if (*bit == bdd().one()) {
            ternary[bit_index] = TernaryValue::kKnownOne;
          } else if (assumption.has_value() &&
                     MutuallyExclusive(*assumption, *bit)) {
            ternary[bit_index] = TernaryValue::kKnownZero;
          } else if (assumption.has_value() && Implies(*assumption, *bit)) {
            ternary[bit_index] = TernaryValue::kKnownOne;
          }
        }
        return ternary;
      });
  if (!ltt.ok()) {
    return std::nullopt;
  }
  return std::move(ltt).value().AsShared();
}

bool BddQueryEngine::AtLeastOneTrue(
    absl::Span<TreeBitLocation const> bits) const {
  return AtLeastOneTrue(bits, std::nullopt);
}
bool BddQueryEngine::AtLeastOneTrue(
    absl::Span<TreeBitLocation const> bits,
    std::optional<BddNodeIndex> assumption) const {
  // At least one bit is true is equivalent to an OR-reduction of all the bits.
  std::vector<BddNodeIndex> bdd_bits;
  bdd_bits.reserve(bits.size());
  for (const TreeBitLocation& location : bits) {
    if (!IsTracked(location.node())) {
      // Unknown value - but we can still check if the remaining bits must have
      // at least one true.
      continue;
    }
    std::optional<BddNodeIndex> bdd_node = GetBddNode(location);
    if (!bdd_node.has_value()) {
      // Unknown value - but we can still check if the remaining bits must have
      // at least one true.
      continue;
    }

    if (*bdd_node == bdd().one()) {
      return true;
    }
    if (*bdd_node == bdd().zero()) {
      continue;
    }
    bdd_bits.push_back(*bdd_node);
  }
  if (bdd_bits.empty()) {
    return false;
  }

  BddNodeIndex or_reduce = bdd_bits.front();
  for (const BddNodeIndex& bit : absl::MakeConstSpan(bdd_bits).subspan(1)) {
    SaturatingBddNodeIndex new_or_reduce = evaluator_->Or(or_reduce, bit);
    if (IsBddSaturated(new_or_reduce)) {
      VLOG(3) << "AtLeastOneTrue exceeded complexity limit of "
              << complexity_limit_;
      // We can still check if the remaining bits force the result to true.
      continue;
    }
    or_reduce = ToBddNode(new_or_reduce);
    if (or_reduce == bdd().one()) {
      return true;
    }
  }

  // If we've gotten here, `or_reduce` isn't identically true - so we only
  // succeed if the assumption implies `or_reduce`.
  return assumption.has_value() && Implies(*assumption, or_reduce);
}

bool BddQueryEngine::Implies(const BddNodeIndex& a,
                             const BddNodeIndex& b) const {
  return bdd().DoesImply(a, b);
}

bool BddQueryEngine::MutuallyExclusive(const BddNodeIndex& a,
                                       const BddNodeIndex& b) const {
  return bdd().MutuallyExclusive(a, b);
}

bool BddQueryEngine::Implies(const TreeBitLocation& a,
                             const TreeBitLocation& b) const {
  if (!IsTracked(a.node()) || !IsTracked(b.node())) {
    return false;
  }
  std::optional<BddNodeIndex> a_bdd = GetBddNode(a);
  if (!a_bdd.has_value()) {
    return false;
  }
  std::optional<BddNodeIndex> b_bdd = GetBddNode(b);
  if (!b_bdd.has_value()) {
    return false;
  }
  return Implies(*a_bdd, *b_bdd);
}

std::optional<Bits> BddQueryEngine::ImpliedNodeValue(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    Node* node) const {
  return ImpliedNodeValue(predicate_bit_values, node,
                          /*assumption=*/std::nullopt);
}

std::optional<BddNodeIndex> BddQueryEngine::AndPredicates(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    std::optional<BddNodeIndex> assumption) const {
  if (assumption.has_value() && *assumption == bdd().zero()) {
    return bdd().zero();
  }
  if (predicate_bit_values.empty()) {
    return assumption.value_or(bdd().one());
  }

  SaturatingBddNodeVector bdd_predicate_bits;
  bdd_predicate_bits.reserve(predicate_bit_values.size());
  for (const auto& [conjunction_bit_location, conjunction_value] :
       predicate_bit_values) {
    std::optional<BddNodeIndex> conjunction_bit =
        GetBddNode(conjunction_bit_location);
    if (!conjunction_bit.has_value()) {
      // Skip this predicate; we don't recognize the node, so we can't see the
      // effects of assuming it.
      continue;
    }
    BddNodeIndex predicate_bit =
        conjunction_value ? *conjunction_bit : bdd().Not(*conjunction_bit);
    if (predicate_bit == bdd().zero()) {
      return bdd().zero();
    }
    if (predicate_bit == bdd().one()) {
      continue;
    }
    bdd_predicate_bits.push_back(predicate_bit);
  }
  if (bdd_predicate_bits.empty()) {
    return assumption.value_or(bdd().one());
  }
  SaturatingBddNodeIndex bdd_predicate =
      evaluator_->AndReduce(bdd_predicate_bits).front();
  if (assumption.has_value()) {
    bdd_predicate = evaluator_->And(bdd_predicate, *assumption);
  }
  if (IsBddSaturated(bdd_predicate)) {
    return std::nullopt;
  }
  return ToBddNode(bdd_predicate);
}

std::optional<Bits> BddQueryEngine::ImpliedNodeValue(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    Node* node, std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(node) || !node->GetType()->IsBits()) {
    return std::nullopt;
  }
  if (node->GetType()->GetFlatBitCount() == 0) {
    return Bits(0);
  }
  std::optional<BddNodeIndex> bdd_predicate =
      AndPredicates(predicate_bit_values, assumption);
  if (!bdd_predicate.has_value()) {
    return std::nullopt;
  }
  if (*bdd_predicate == bdd().zero()) {
    // If the predicate evaluates to false, we can't determine what node value
    // it implies: `!predicate || node_bit` is vacuously true for both 0 and 1.
    return std::nullopt;
  }

  // Check if bdd_predicate implies anything about the node.
  CHECK(node->GetType()->IsBits());
  InlineBitmap bitmap(node->BitCountOrDie());
  for (int node_idx = 0; node_idx < node->BitCountOrDie(); ++node_idx) {
    std::optional<BddNodeIndex> bit =
        GetBddNode(TreeBitLocation(node, node_idx));
    if (!bit.has_value()) {
      return std::nullopt;
    }
    std::optional<bool> bit_value = KnownValue(*bit, *bdd_predicate);
    if (!bit_value.has_value()) {
      return std::nullopt;
    }
    bitmap.Set(node_idx, *bit_value);
  }
  return Bits::FromBitmap(std::move(bitmap));
}

std::optional<TernaryVector> BddQueryEngine::ImpliedNodeTernary(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    Node* node) const {
  return ImpliedNodeTernary(predicate_bit_values, node,
                            /*assumption=*/std::nullopt);
}

std::optional<TernaryVector> BddQueryEngine::ImpliedNodeTernary(
    absl::Span<const std::pair<TreeBitLocation, bool>> predicate_bit_values,
    Node* node, std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(node) || !node->GetType()->IsBits()) {
    return std::nullopt;
  }
  std::optional<BddNodeIndex> bdd_predicate =
      AndPredicates(predicate_bit_values, assumption);
  if (!bdd_predicate.has_value()) {
    return std::nullopt;
  }
  if (*bdd_predicate == bdd().zero()) {
    // If the predicate evaluates to false, we can't determine what bit values
    // it implies: `!predicate || node_bit` is vacuously true for both 0 and 1.
    return std::nullopt;
  }

  auto implied_value = [&](int node_idx) -> TernaryValue {
    std::optional<BddNodeIndex> bdd_node_bit =
        GetBddNode(TreeBitLocation(node, node_idx));
    if (!bdd_node_bit.has_value()) {
      return TernaryValue::kUnknown;
    }
    if (MutuallyExclusive(*bdd_predicate, *bdd_node_bit)) {
      return TernaryValue::kKnownZero;
    }
    if (Implies(*bdd_predicate, *bdd_node_bit)) {
      return TernaryValue::kKnownOne;
    }
    return TernaryValue::kUnknown;
  };

  // Check if bdd_predicate implies anything about the node.
  CHECK(node->GetType()->IsBits());
  TernaryVector ternary(node->BitCountOrDie(), TernaryValue::kUnknown);
  for (int node_idx = 0; node_idx < node->BitCountOrDie(); ++node_idx) {
    ternary[node_idx] = implied_value(node_idx);
  }
  if (ternary_ops::AllUnknown(ternary)) {
    return std::nullopt;
  }
  return ternary;
}

bool BddQueryEngine::KnownEquals(const TreeBitLocation& a,
                                 const TreeBitLocation& b) const {
  return KnownEquals(a, b,
                     /*assumption=*/std::nullopt);
}

bool BddQueryEngine::KnownEquals(const TreeBitLocation& a,
                                 const TreeBitLocation& b,
                                 std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(a.node()) || !IsTracked(b.node())) {
    return false;
  }
  std::optional<BddNodeIndex> a_bdd = GetBddNode(a);
  if (!a_bdd.has_value()) {
    return false;
  }
  std::optional<BddNodeIndex> b_bdd = GetBddNode(b);
  if (!b_bdd.has_value()) {
    return false;
  }

  if (!assumption.has_value()) {
    // If there is no assumption, we can just compare the BDDs; canonicalization
    // means they have the same index if and only if they're equal.
    return *a_bdd == *b_bdd;
  }

  SaturatingBddNodeIndex equal = evaluator_->Xnor(*a_bdd, *b_bdd);
  if (IsBddSaturated(equal)) {
    return false;
  }
  return Implies(*assumption, ToBddNode(equal));
}

bool BddQueryEngine::KnownNotEquals(const TreeBitLocation& a,
                                    const TreeBitLocation& b) const {
  return KnownNotEquals(a, b,
                        /*assumption=*/std::nullopt);
}

bool BddQueryEngine::KnownNotEquals(
    const TreeBitLocation& a, const TreeBitLocation& b,
    std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(a.node()) || !IsTracked(b.node())) {
    return false;
  }
  std::optional<BddNodeIndex> a_bdd = GetBddNode(a);
  if (!a_bdd.has_value()) {
    return false;
  }
  std::optional<BddNodeIndex> b_bdd = GetBddNode(b);
  if (!b_bdd.has_value()) {
    return false;
  }

  if (!assumption.has_value()) {
    // If there is no assumption, we can just compare BDDs; canonicalization
    // means two expressions have the same index if and only if they're equal.
    return *a_bdd == bdd().Not(*b_bdd);
  }

  SaturatingBddNodeIndex not_equal = evaluator_->Xor(*a_bdd, *b_bdd);
  if (IsBddSaturated(not_equal)) {
    return false;
  }
  return Implies(*assumption, ToBddNode(not_equal));
}

bool BddQueryEngine::IsKnown(const TreeBitLocation& bit,
                             std::optional<BddNodeIndex> assumption) const {
  return KnownValue(bit, assumption).has_value();
}

bool BddQueryEngine::IsFullyUnconstrained(Node* node) const {
  auto it = node_variables_.find(NodeRef(node));
  return it != node_variables_.end() && it->second->type() == node->GetType();
}

std::optional<bool> BddQueryEngine::KnownValue(
    BddNodeIndex bdd_node, std::optional<BddNodeIndex> assumption) const {
  if (bdd_node == bdd().one()) {
    return true;
  }
  if (bdd_node == bdd().zero()) {
    return false;
  }

  if (assumption.has_value()) {
    if (Implies(*assumption, bdd_node)) {
      return true;
    }
    if (MutuallyExclusive(*assumption, bdd_node)) {
      return false;
    }
  }

  return std::nullopt;
}

std::optional<bool> BddQueryEngine::KnownValue(
    const TreeBitLocation& bit) const {
  return KnownValue(bit, /*assumption=*/std::nullopt);
}

std::optional<bool> BddQueryEngine::KnownValue(
    const TreeBitLocation& bit, std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(bit.node())) {
    return std::nullopt;
  }
  std::optional<BddNodeIndex> bdd_node = GetBddNode(bit);
  if (!bdd_node.has_value()) {
    return std::nullopt;
  }

  return KnownValue(*bdd_node, assumption);
}

std::optional<Value> BddQueryEngine::KnownValue(Node* node) const {
  return KnownValue(node, /*assumption=*/std::nullopt);
}

std::optional<Value> BddQueryEngine::KnownValue(
    Node* node, std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(node)) {
    return std::nullopt;
  }

  std::optional<SharedLeafTypeTree<SaturatingBddNodeVector>> info =
      GetInfo(node);
  if (!info.has_value()) {
    return std::nullopt;
  }

  // Scan to see if we can exit before constructing the full Value tree.
  for (const SaturatingBddNodeVector& leaf : info->elements()) {
    for (const SaturatingBddNodeIndex& bit : leaf) {
      if (std::holds_alternative<BddSaturated>(bit)) {
        return std::nullopt;
      }
      if (!KnownValue(ToBddNode(bit), assumption).has_value()) {
        return std::nullopt;
      }
    }
  }

  absl::StatusOr<LeafTypeTree<Value>> value =
      leaf_type_tree::MapIndex<Value, SaturatingBddNodeVector>(
          info->AsView(),
          [&](Type* leaf_type, const SaturatingBddNodeVector& leaf,
              absl::Span<const int64_t>) -> absl::StatusOr<Value> {
            if (leaf_type->IsToken()) {
              return Value::Token();
            }
            CHECK(leaf_type->IsBits());
            InlineBitmap leaf_bits(leaf_type->GetFlatBitCount());
            for (auto [bit_index, bit] : iter::enumerate(leaf)) {
              std::optional<bool> known_value =
                  KnownValue(ToBddNode(bit), assumption);
              CHECK(known_value.has_value());
              leaf_bits.Set(bit_index, *known_value);
            }
            return Value(Bits::FromBitmap(std::move(leaf_bits)));
          });
  CHECK_OK(value.status());
  absl::StatusOr<Value> result = LeafTypeTreeToValue(value->AsView());
  CHECK_OK(result.status());
  return *result;
}

bool BddQueryEngine::IsAllZeros(Node* n) const {
  return IsAllZeros(n, /*assumption=*/std::nullopt);
}

bool BddQueryEngine::IsAllZeros(Node* n,
                                std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(n) || TypeHasToken(n->GetType())) {
    return false;
  }

  std::optional<SharedLeafTypeTree<SaturatingBddNodeVector>> info = GetInfo(n);
  if (!info.has_value()) {
    return false;
  }

  for (const SaturatingBddNodeVector& leaf : info->elements()) {
    for (const SaturatingBddNodeIndex& bit : leaf) {
      if (std::holds_alternative<BddSaturated>(bit)) {
        return false;
      }
      BddNodeIndex bdd_node = ToBddNode(bit);
      if (bdd_node != bdd().zero() &&
          !(assumption.has_value() &&
            MutuallyExclusive(*assumption, bdd_node))) {
        return false;
      }
    }
  }
  return true;
}

bool BddQueryEngine::IsAllOnes(Node* n) const {
  return IsAllOnes(n, /*assumption=*/std::nullopt);
}

bool BddQueryEngine::IsAllOnes(Node* n,
                               std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(n) || TypeHasToken(n->GetType())) {
    return false;
  }

  std::optional<SharedLeafTypeTree<SaturatingBddNodeVector>> info = GetInfo(n);
  if (!info.has_value()) {
    return false;
  }

  for (const SaturatingBddNodeVector& leaf : info->elements()) {
    for (const SaturatingBddNodeIndex& bit : leaf) {
      if (std::holds_alternative<BddSaturated>(bit)) {
        return false;
      }
      BddNodeIndex bdd_node = ToBddNode(bit);
      if (bdd_node != bdd().one() &&
          !(assumption.has_value() && Implies(*assumption, bdd_node))) {
        return false;
      }
    }
  }
  return true;
}

bool BddQueryEngine::IsFullyKnown(Node* n) const {
  return IsFullyKnown(n, /*assumption=*/std::nullopt);
}

bool BddQueryEngine::IsFullyKnown(
    Node* n, std::optional<BddNodeIndex> assumption) const {
  if (!IsTracked(n) || TypeHasToken(n->GetType())) {
    return false;
  }

  std::optional<SharedLeafTypeTree<SaturatingBddNodeVector>> info = GetInfo(n);
  if (!info.has_value()) {
    return false;
  }

  for (const SaturatingBddNodeVector& leaf : info->elements()) {
    for (const SaturatingBddNodeIndex& bit : leaf) {
      if (std::holds_alternative<BddSaturated>(bit)) {
        return false;
      }
      BddNodeIndex bdd_node = ToBddNode(bit);
      if (bdd_node == bdd().one() || bdd_node == bdd().zero()) {
        continue;
      }
      if (assumption.has_value()) {
        if (Implies(*assumption, bdd_node) ||
            MutuallyExclusive(*assumption, bdd_node)) {
          continue;
        }
      }
      // Since we got here, we can't determine the value of the bit.
      return false;
    }
  }
  return true;
}

void BddQueryEngine::EraseFromBddToBitLocs(const BddTree& tree) const {
  for (const BddVector& bdd_vec : tree.elements()) {
    for (const SaturatingBddNodeIndex& bdd_node : bdd_vec) {
      if (const BddNodeIndex* idx = std::get_if<BddNodeIndex>(&bdd_node)) {
        bdd_to_bit_locs_.erase(*idx);
      }
    }
  }
}

bool BddQueryEngine::EraseBitVariablesFor(NodeRef node) const {
  if (bit_variables_.empty()) {
    return false;
  }
  if (auto bit_it = bit_variables_.find(node); bit_it != bit_variables_.end()) {
    for (const auto& [_, bdd_node] : bit_it->second) {
      bdd_to_bit_locs_.erase(bdd_node);
    }
    bit_variables_.erase(bit_it);
    return true;
  }
  return false;
}

bool BddQueryEngine::OnNodeDeleted(Node* node) {
  bool pruned = false;
  const NodeRef node_ref(node);
  if (auto it = node_variables_.find(node_ref); it != node_variables_.end()) {
    EraseFromBddToBitLocs(*it->second);
    node_variables_.erase(it);
    pruned = true;
  }
  if (EraseBitVariablesFor(node_ref)) {
    pruned = true;
  }
  return pruned;
}

void BddQueryEngine::OnFunctionBaseChanged() {
  node_variables_.clear();
  bit_variables_.clear();
  bdd_to_bit_locs_.clear();
  MarkGcNeeded();
}

BddNodeIndex BddQueryEngine::GetVariableFor(TreeBitLocation location) const {
  if (auto it = node_variables_.find(location.node_ref());
      it != node_variables_.end()) {
    if (it->second->type() == location.node()->GetType()) {
      return std::get<BddNodeIndex>(
          it->second->Get(location.tree_index()).at(location.bit_index()));
    }
    EraseFromBddToBitLocs(*it->second);
    node_variables_.erase(it);
    EraseBitVariablesFor(location.node_ref());
  }
  auto& node_bit_vars = bit_variables_[location.node_ref()];
  auto [it, inserted] = node_bit_vars.try_emplace(location);
  if (!inserted) {
    return it->second;
  }
  BddNodeIndex result = bdd_->NewVariable();
  it->second = result;
  CHECK(bdd_to_bit_locs_.emplace(result, location).second);
  return result;
}

BddTreeView BddQueryEngine::GetVariablesFor(NodeRef node) const {
  auto [it, inserted] = node_variables_.try_emplace(node);
  if (!inserted) {
    if (it->second->type() == node->GetType()) {
      return it->second->AsView();
    }
    // If a node has changed type, remove stale reverse mappings before
    // creating a new set of variables for it.
    EraseFromBddToBitLocs(*it->second);
  }
  // Clear any stale per-bit variables (e.g. if this node previously had
  // saturated bits before being evaluated as unknown).
  EraseBitVariablesFor(node);
  absl::StatusOr<BddTree> result =
      CreateUnknownOfType(node->GetType(), bdd_.get());
  CHECK_OK(result.status());
  CHECK_OK(leaf_type_tree::ForEachIndex(
      result->AsView(), [&](Type* type, const BddVector& bdd_vec,
                            absl::Span<const int64_t> tree_index) {
        for (const auto& [bit_index, bdd_node] : iter::enumerate(bdd_vec)) {
          if (std::holds_alternative<BddNodeIndex>(bdd_node)) {
            bdd_to_bit_locs_[ToBddNode(bdd_node)] =
                TreeBitLocation(node.node(), bit_index, tree_index);
          }
        }
        return absl::OkStatus();
      }));
  it->second = std::make_unique<BddTree>(*std::move(result));
  return it->second->AsView();
}

std::optional<TreeBitLocation> BddQueryEngine::GetTreeBitLocation(
    BddNodeIndex bdd_node) const {
  if (auto it = bdd_to_bit_locs_.find(bdd_node); it != bdd_to_bit_locs_.end()) {
    return it->second;
  }
  return std::nullopt;
}

absl::Status BddQueryEngine::PerformGarbageCollection() {
  const std::string_view bound_name =
      info().bound_function() != nullptr
          ? std::string_view(info().bound_function()->name())
          : std::string_view("<detached>");
  VLOG(1) << "Performing garbage collection on bdd for " << bound_name;
  if (bdd_->size() * 0.5 < bdd_->last_gc_node_size()) {
    VLOG(1) << "Skipping GC since not enough new nodes are present.";
    return absl::OkStatus();
  }
  // Fraction of available ids to skip collection on.
  using CacheState = typename QueryEngineNodeInfo::CacheState;
  // FunctionBase* bound = info().bound_function();
  std::vector<BddNodeIndex> bdd_roots{bdd_->zero(), bdd_->one()};
  InlineBitmap seen_nodes(bdd_->capacity());
  // Mark base zero and one. Don't do the recursive call as these are base
  // cases.
  seen_nodes.Set(bdd_->zero().value());
  seen_nodes.Set(bdd_->one().value());
  // Mark all living trees in the BDD.
  for (const auto& [_, nv] : node_variables_) {
    for (const auto& bdd_vec : nv->elements()) {
      for (const auto& bdd_node : bdd_vec) {
        if (std::holds_alternative<BddNodeIndex>(bdd_node)) {
          auto node = std::get<BddNodeIndex>(bdd_node);
          if (!seen_nodes.Get(node.value())) {
            seen_nodes.Set(node.value());
            bdd_roots.push_back(node);
          }
        }
      }
    }
  }
  for (const auto& [_, loc_map] : bit_variables_) {
    for (const auto& [_, bit] : loc_map) {
      if (!seen_nodes.Get(bit.value())) {
        seen_nodes.Set(bit.value());
        bdd_roots.push_back(bit);
      }
    }
  }
  for (const auto& [b, _] : bdd_to_bit_locs_) {
    if (!seen_nodes.Get(b.value())) {
      seen_nodes.Set(b.value());
      bdd_roots.push_back(b);
    }
  }
  for (const auto& [node, root] : this->qe_info().cache().entries()) {
    XLS_RET_CHECK(root.state != CacheState::kUnknown) << "Invalid bdd cache";
    for (const std::vector<SaturatingBddNodeIndex>& tree_entry :
         root.value->elements()) {
      for (SaturatingBddNodeIndex bdd_node : tree_entry) {
        std::visit(Visitor{[](BddSaturated) {},
                           [&](BddNodeIndex idx) {
                             if (!seen_nodes.Get(idx.value())) {
                               seen_nodes.Set(idx.value());
                               bdd_roots.push_back(idx);
                             }
                           }},
                   bdd_node);
      }
    }
  }
  XLS_ASSIGN_OR_RETURN(
      auto dead, bdd_->GarbageCollect(bdd_roots),
      _ << "Failed to GC on bdd-query-engine for '" << bound_name << "'");
  return absl::OkStatus();
}

}  // namespace xls
