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

#ifndef XLS_PASSES_DATA_FLOW_NODE_INFO_H_
#define XLS_PASSES_DATA_FLOW_NODE_INFO_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/proc.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/passes/lazy_dag_cache.h"
#include "xls/passes/lazy_node_data.h"
#include "xls/passes/lazy_node_info.h"
#include "xls/passes/query_engine.h"

namespace xls {

// Specialization of the LazyNodeInfo to track data (leaf nodes, eg bits)
// through compounds, eg tuples, and invokes.
//
// CRTP is used to instantiate one default-constructed sub-cache (of type
// Derived) per invoked callee function, reused across invoke sites in the bound
// function by re-binding all callee parameters via SetForced() on each invoke:
// - Derived must be default-constructible with the same configuration flags as
//   the caller instance (any extra per-instance state is not propagated).
// - ComputeInfoFor* and MergeInfos must be call-site-independent functions of
//   their arguments (any mutable Derived state must be pure memoization).
// - Info must be immutable once returned (including through shared pointers)
//   and have faithful operator==, as SetForced() skips invalidation on equal
//   Infos and invoke results are copied out.
// - Concurrent queries on the same instance are not thread-safe.
//
// The include_selectors flag controls whether or not dynamic selectors or
// indices are included in the output info. Even when this is turned on,
// selectors known at compile time (eg literals) will not be included. By
// selectors here are meant selectors for Op::kSel, indices for Op::ArrayIndex,
// and so on.
//
// The compute_tree_for_source flag controls which API is used to originate
// Infos.
//
// When compute_tree_for_source is turned off, ComputeInfoForBitsLiteral() and
// ComputeInfoForNode() provide a simple API to create an Info for a node
// or literal, which does not involved manipulating LeafTypeTrees. This comes at
// the cost of some flexibility.
// When compute_tree_for_source is turned on, ComputeInfoTreeForNode() gives
// the derived class full control by generating the full LeafTypeTree for a node
// itself.
//
// The default_info_source flag controls the default behavior for unsupported
// Node types, eg computations like add.
//
// If default_info_source is true, then they will introduce a new Info via the
// method indicated by compute_tree_for_source.
// If default_info_source is false, then the infos of the Node's operands will
// be merged (via MergeInfos) and duplicated into each element of the tree.
template <typename Derived, typename Info>
class DataFlowLazyNodeInfo : public LazyNodeInfo<Info> {
 public:
  // Only used if compute_tree_for_source = false.
  virtual Info ComputeInfoForBitsLiteral(const xls::Bits& literal) const = 0;
  // Only used if compute_tree_for_source = false.
  virtual Info ComputeInfoForTokenLiteral() const = 0;
  // Only used if compute_tree_for_source = false.
  virtual Info ComputeInfoForNode(Node* node) const = 0;
  // Only used if compute_tree_for_source = true.
  virtual xls::LeafTypeTree<Info> ComputeInfoTreeForNode(Node* node) const = 0;

  virtual Info MergeInfos(
      absl::Span<const absl::Span<const Info>> spans) const = 0;

  explicit DataFlowLazyNodeInfo(bool compute_tree_for_source,
                                bool default_info_source,
                                bool include_selectors)
      : LazyNodeInfo<Info>(DagCacheInvalidateDirection::kInvalidatesUsers),
        default_info_source_(default_info_source),
        compute_tree_for_source_(compute_tree_for_source),
        include_selectors_(include_selectors) {}

  DataFlowLazyNodeInfo(const DataFlowLazyNodeInfo& o)
      : LazyNodeInfo<Info>(o),
        query_engine_(o.query_engine_),
        default_info_source_(o.default_info_source_),
        compute_tree_for_source_(o.compute_tree_for_source_),
        include_selectors_(o.include_selectors_),
        parent_(o.parent_),
        parent_nodes_(o.parent_nodes_) {
    CHECK(!o.evaluating_invoke_);
    for (const auto& [callee, callee_info] : o.cached_callee_infos_) {
      DataFlowLazyNodeInfo<Derived, Info>* callee_base = callee_info.get();
      CHECK(!callee_base->evaluating_invoke_);
      auto new_info = std::make_unique<Derived>(*callee_info);
      new_info->query_engine_ = query_engine_;
      new_info->parent_ = this;
      cached_callee_infos_[callee] = std::move(new_info);
    }
  }

  absl::StatusOr<ReachedFixpoint> AttachWithGivens(
      FunctionBase* f,
      absl::flat_hash_map<Node*, LeafTypeTree<Info>> givens) final {
    CHECK(!evaluating_invoke_);
    if (this->bound_function() != f) {
      cached_callee_infos_.clear();
    }
    return LazyNodeInfo<Info>::AttachWithGivens(f, std::move(givens));
  }

  void set_query_engine(QueryEngine* query_engine) {
    CHECK(!evaluating_invoke_);
    if (query_engine_ == query_engine) {
      return;
    }
    query_engine_ = query_engine;
    cached_callee_infos_.clear();
    this->ClearCache();
  }

  Info GetSingleInfoForNode(Node* node) {
    SharedLeafTypeTree<Info> info = LazyNodeInfo<Info>::GetInfo(node);
    return MergeInfos({info.elements()});
  }

 private:
  void GetValueInfos(const xls::Value& value,
                     absl::InlinedVector<Info, 1>& infos) const {
    if (value.IsBits()) {
      infos.push_back(ComputeInfoForBitsLiteral(value.bits()));
      return;
    }
    if (value.IsToken()) {
      infos.push_back(ComputeInfoForTokenLiteral());
      return;
    }
    if (value.IsTuple() || value.IsArray()) {
      for (const xls::Value& element : value.elements()) {
        GetValueInfos(element, infos);
      }
      return;
    }
    LOG(FATAL) << "Unsupported value type";
  }

  LeafTypeTree<Info> ComputeInfo(
      Node* node,
      absl::Span<const LeafTypeTree<Info>* const> operand_infos) const final {
    CHECK_NE(query_engine_, nullptr);

    absl::InlinedVector<const LeafTypeTree<Info>*, 1> operand_infos_out;
    for (int64_t i = 0; i < operand_infos.size(); ++i) {
      operand_infos_out.push_back(operand_infos[i]);
    }

    xls::Type* ret_type = node->GetType();

    bool is_info_source = false;

    // A place to put a synthetic tree.
    LeafTypeTree<Info> selector_tree;

    switch (node->op()) {
      case xls::Op::kParam: {
        is_info_source = true;
        // Fall through to default handling
        break;
      }
      case xls::Op::kLiteral: {
        if (!compute_tree_for_source_) {
          CHECK(operand_infos.empty());
          absl::InlinedVector<Info, 1> infos;
          GetValueInfos(node->As<xls::Literal>()->value(), infos);
          return LeafTypeTree<Info>::CreateFromVector(ret_type,
                                                      std::move(infos));
        }

        is_info_source = true;
        // Fall through to default handling
        break;
      }
      case xls::Op::kTupleIndex: {
        const int64_t index = node->As<xls::TupleIndex>()->index();
        LeafTypeTreeView<Info> ret =
            operand_infos[xls::TupleIndex::kArgOperand]->AsView({index});
        return ret.AsShared().ToOwned();
      }
      case xls::Op::kArrayIndex: {
        const absl::Span<Node* const> indices =
            node->As<xls::ArrayIndex>()->indices();
        absl::InlinedVector<int64_t, 1> literal_indices;

        if (AllIndicesLiteral(indices, literal_indices,
                              node->operand(xls::ArrayIndex::kArgOperand)
                                  ->GetType()
                                  ->AsArrayOrDie())) {
          LeafTypeTreeView<Info> ret =
              operand_infos[xls::ArrayIndex::kArgOperand]->AsView(
                  literal_indices);
          return ret.AsShared().ToOwned();
        }

        // With dynamic indexing, merge all infos in the array, and optionally
        // the index
        operand_infos_out.clear();
        if (include_selectors_) {
          for (int64_t i = 0; i < indices.size(); ++i) {
            operand_infos_out.push_back(
                operand_infos[xls::ArrayIndex::kIndexOperandStart + i]);
          }
        }
        operand_infos_out.push_back(
            operand_infos[xls::ArrayIndex::kArgOperand]);

        // Fall through to default handling
        break;
      }
      case xls::Op::kArrayUpdate: {
        xls::ArrayUpdate* array_update = node->As<xls::ArrayUpdate>();

        // Should not include replaced element or index
        absl::InlinedVector<int64_t, 1> literal_indices;

        if (AllIndicesLiteral(array_update->indices(), literal_indices,
                              node->operand(xls::ArrayIndex::kArgOperand)
                                  ->GetType()
                                  ->AsArrayOrDie())) {
          LeafTypeTree<Info> ret = leaf_type_tree::Clone(
              operand_infos[xls::ArrayUpdate::kArgOperand]->AsView());
          CHECK_OK(leaf_type_tree::ReplaceElements(
              ret.AsMutableView(literal_indices),
              operand_infos[xls::ArrayUpdate::kUpdateValueOperand]->AsView()));
          return ret;
        }

        // Dynamic indexing
        const LeafTypeTree<Info>* to_update_info =
            operand_infos[xls::ArrayUpdate::kArgOperand];
        const LeafTypeTree<Info>* replace_info =
            operand_infos[xls::ArrayUpdate::kUpdateValueOperand];

        operand_infos_out.clear();
        operand_infos_out.push_back(to_update_info);
        operand_infos_out.push_back(replace_info);
        if (include_selectors_) {
          for (int64_t i = 0; i < array_update->indices().size(); ++i) {
            operand_infos_out.push_back(
                operand_infos[xls::ArrayUpdate::kIndexOperandStart + i]);
          }
        }

        // Fall through to default handling
        break;
      }
      case xls::Op::kIdentity: {
        CHECK_EQ(operand_infos.size(), 1);
        CHECK_EQ(operand_infos.size(), node->operand_count());
        return *operand_infos[0];
      }
      case xls::Op::kTuple: {
        xls::Tuple* tuple = node->As<xls::Tuple>();
        absl::InlinedVector<LeafTypeTreeView<Info>, 1> operand_infos_views;
        operand_infos_views.reserve(tuple->operands().size());
        for (const LeafTypeTree<Info>* operand_info : operand_infos) {
          operand_infos_views.push_back(operand_info->AsView());
        }

        auto retret = leaf_type_tree::CreateTuple<Info>(
            ret_type->AsTupleOrDie(), operand_infos_views);
        CHECK(retret.ok());
        LeafTypeTree<Info> ret = retret.value();
        return ret;
      }
      case xls::Op::kArray: {
        xls::Array* array = node->As<xls::Array>();
        absl::InlinedVector<LeafTypeTreeView<Info>, 1> operand_infos_views;
        operand_infos_views.reserve(array->operands().size());
        for (const LeafTypeTree<Info>* operand_info : operand_infos) {
          operand_infos_views.push_back(operand_info->AsView());
        }

        auto retret = leaf_type_tree::CreateArray<Info>(
            ret_type->AsArrayOrDie(), operand_infos_views);
        CHECK(retret.ok());
        LeafTypeTree<Info> ret = retret.value();
        return ret;
      }

      case xls::Op::kInvoke: {
        // Trace through the callee, reusing one attached cache per callee
        // function rather than deep-copying per invoke site (which causes
        // exponential blowup across nested call trees).
        xls::Invoke* invoke = node->As<xls::Invoke>();
        xls::Function* callee = invoke->to_apply();

        CHECK_NE(this->bound_function(), nullptr);
        for (const DataFlowLazyNodeInfo<Derived, Info>* ancestor = this;
             ancestor != nullptr; ancestor = ancestor->parent_) {
          CHECK_NE(ancestor->bound_function(), callee)
              << "Recursive invoke of " << callee->name()
              << " is not supported.";
        }

        auto [it, inserted] = cached_callee_infos_.try_emplace(callee);
        if (inserted) {
          auto new_cache = std::make_unique<Derived>();
          DataFlowLazyNodeInfo<Derived, Info>* new_cache_base = new_cache.get();
          CHECK_EQ(new_cache_base->default_info_source_, default_info_source_);
          CHECK_EQ(new_cache_base->compute_tree_for_source_,
                   compute_tree_for_source_);
          CHECK_EQ(new_cache_base->include_selectors_, include_selectors_);
          new_cache_base->query_engine_ = query_engine_;
          // See comment on mutability for cached_callee_infos_.
          new_cache_base->parent_ =
              const_cast<DataFlowLazyNodeInfo<Derived, Info>*>(this);
          CHECK_OK(new_cache_base->Attach(callee));
          CHECK(new_cache_base->givens().empty());
          CHECK(new_cache_base->cache().entries().empty());
          it->second = std::move(new_cache);
        }

        DataFlowLazyNodeInfo<Derived, Info>* callee_info = it->second.get();
        CHECK_EQ(callee_info->bound_function(), callee);
        CHECK(!callee_info->evaluating_invoke_)
            << "Re-entrant evaluation of cached callee info for "
            << callee->name();
        CHECK(callee_info->givens().empty());
        callee_info->evaluating_invoke_ = true;
        callee_info->parent_nodes_.insert(invoke);

        // Overwrite every callee parameter's forced value with this invoke's
        // operand info; SetForced() invalidates dependent callee nodes for any
        // parameter whose info differs from the prior invoke.
        CHECK_EQ(invoke->operand_count(), operand_infos.size());
        CHECK_EQ(invoke->operand_count(), callee->params().size());

        for (int64_t p = 0; p < callee->params().size(); ++p) {
          CHECK_OK(callee_info->SetForced(callee->params().at(p),
                                          *operand_infos[p]));
        }

        LeafTypeTree<Info> result =
            callee_info->GetInfo(callee->return_value()).ToOwned();
        callee_info->evaluating_invoke_ = false;
        return result;
      }
      case xls::Op::kSel: {
        operand_infos_out.clear();
        Node* selector = node->operand(Select::kSelectorOperand);
        std::optional<Value> selector_value_known =
            query_engine_->KnownValue(selector);

        if (selector_value_known.has_value()) {
          const Value& selector_value = selector_value_known.value();
          CHECK(selector_value.IsBits());
          const Bits& bits = selector_value.bits();
          int64_t selector_index =
              xls::bits_ops::UnsignedBitsToSaturatedInt64(bits);

          Select* select_node = node->As<Select>();
          if (selector_index >= select_node->cases().size()) {
            std::optional<Node*> default_node_opt =
                select_node->default_value();
            CHECK(default_node_opt.has_value());
            SharedLeafTypeTree<Info> default_info =
                this->GetInfo(default_node_opt.value());
            return default_info.ToOwned();
          }

          // Skip the selector
          CHECK_EQ(xls::Select::kSelectorOperand, 0);
          CHECK_LT(selector_index, operand_infos.size() - 1);
          operand_infos_out.push_back(operand_infos.at(1 + selector_index));
        } else {
          for (int64_t op = 0; op < operand_infos.size(); ++op) {
            if (op == xls::Select::kSelectorOperand) {
              if (!include_selectors_) {
                continue;
              }
              CHECK_EQ(operand_infos.at(op)->elements().size(), 1);
              selector_tree = LeafTypeTree<Info>(
                  node->GetType(), operand_infos.at(op)->elements().at(0));
              operand_infos_out.push_back(&selector_tree);
              continue;
            }
            operand_infos_out.push_back(operand_infos.at(op));
          }
        }

        return MergeParallelInfos(operand_infos_out);
      }
      default: {
        // Fall through to default handling
        if (default_info_source_) {
          is_info_source = true;
        }
        break;
      }
    };

    Info ret;
    if (is_info_source) {
      if (compute_tree_for_source_) {
        return ComputeInfoTreeForNode(node);
      }

      ret = ComputeInfoForNode(node);
    } else {
      // Merge all operand infos
      absl::InlinedVector<absl::Span<const Info>, 1> spans;
      spans.reserve(operand_infos_out.size());
      for (int64_t op = 0; op < operand_infos_out.size(); ++op) {
        spans.push_back(operand_infos_out[op]->elements());
      }

      CHECK(!spans.empty());

      ret = MergeInfos(spans);
    }

    return LeafTypeTree<Info>(ret_type, ret);
  }

  absl::Status MergeWithGiven(Info& info, const Info& given) const final {
    return absl::UnimplementedError(
        "DataFlowLazyNodeInfo::MergeWithGiven() Not implemented");
  }

  void NodeAdded(Node* node) final {
    LazyNodeInfo<Info>::NodeAdded(node);
    ReportChangeToParent();
  }
  void NodeDeleted(Node* node) final {
    LazyNodeInfo<Info>::NodeDeleted(node);
    // Delete now-unused caches for efficiency
    if (node->Is<xls::Invoke>()) {
      xls::Invoke* invoke = node->As<xls::Invoke>();
      auto it = cached_callee_infos_.find(invoke->to_apply());
      if (it != cached_callee_infos_.end()) {
        it->second->parent_nodes_.erase(invoke);
        if (it->second->parent_nodes_.empty()) {
          cached_callee_infos_.erase(it);
        }
      }
    }
    ReportChangeToParent();
  }

  void OperandChanged(Node* node, Node* old_operand,
                      absl::Span<const int64_t> operand_nos) final {
    LazyNodeInfo<Info>::OperandChanged(node, old_operand, operand_nos);
    ReportChangeToParent();
  }

  void OperandRemoved(Node* node, Node* old_operand) final {
    LazyNodeInfo<Info>::OperandRemoved(node, old_operand);
    ReportChangeToParent();
  }

  void OperandAdded(Node* node) final {
    LazyNodeInfo<Info>::OperandAdded(node);
    ReportChangeToParent();
  }

  void ReturnValueChanged(Function* function_base,
                          Node* old_return_value) final {
    LazyNodeInfo<Info>::ReturnValueChanged(function_base, old_return_value);
    ReportChangeToParent();
  }
  void NextStateElementChanged(Proc* proc, int64_t state_index,
                               Node* old_next_state_element) final {
    LazyNodeInfo<Info>::NextStateElementChanged(proc, state_index,
                                                old_next_state_element);
    ReportChangeToParent();
  }
  void FunctionBaseDeleted(FunctionBase* fb) final {
    CHECK(!evaluating_invoke_);
    cached_callee_infos_.clear();
    parent_nodes_.clear();
    LazyNodeInfo<Info>::FunctionBaseDeleted(fb);
  }

  void ReportChangeToParent() {
    if (parent_ != nullptr && !parent_nodes_.empty()) {
      for (xls::Node* parent_node : parent_nodes_) {
        parent_->ForceRecompute(parent_node);
      }
      parent_->ReportChangeToParent();
    }
  }

  bool AllIndicesLiteral(
      absl::Span<Node* const> indices,
      absl::InlinedVector<int64_t, 1>& literal_indices,
      std::optional<xls::ArrayType*> array_type_opt = std::nullopt) const {
    xls::ArrayType* array_type = array_type_opt.value_or(nullptr);

    bool all_indices_literal = true;
    for (Node* index_node : indices) {
      std::optional<Value> index_value_known =
          query_engine_->KnownValue(index_node);
      if (!index_value_known.has_value()) {
        all_indices_literal = false;
        break;
      }
      CHECK(index_value_known.value().IsBits());
      absl::StatusOr<uint64_t> index_ret =
          index_value_known.value().bits().ToUint64();
      CHECK(index_ret.ok());
      uint64_t index = index_ret.value();
      // Clamp out of bounds literal index
      if (array_type != nullptr && index >= array_type->size()) {
        index = array_type->size() - 1;
      }
      literal_indices.push_back(index);
      if (array_type != nullptr && array_type->element_type()->IsArray()) {
        array_type = array_type->element_type()->AsArrayOrDie();
      }
    }
    return all_indices_literal;
  }

  // For several trees of the same type, infos at the same element index are
  // merged independently. For example:
  // {{a}, {b}} + {{c}, {d}} -> {{a, c}, {b, d}}
  LeafTypeTree<Info> MergeParallelInfos(
      absl::Span<const LeafTypeTree<Info>* const> operand_infos) const {
    if (operand_infos.empty()) {
      return LeafTypeTree<Info>();
    }
    const LeafTypeTree<Info>* const first_info = operand_infos.at(0);

    for (int64_t op = 0; op < operand_infos.size(); ++op) {
      const LeafTypeTree<Info>* const this_info = operand_infos.at(op);
      CHECK(this_info->type()->IsEqualTo(first_info->type()));
    }

    absl::InlinedVector<Info, 1> infos_out;
    absl::InlinedVector<absl::Span<const Info>, 1> spans_this_elem;
    spans_this_elem.reserve(operand_infos.size());
    for (int64_t e = 0; e < first_info->elements().size(); ++e) {
      spans_this_elem.clear();
      for (int64_t op = 0; op < operand_infos.size(); ++op) {
        spans_this_elem.push_back(
            operand_infos.at(op)->elements().subspan(e, 1));
      }
      infos_out.push_back(MergeInfos(spans_this_elem));
    }
    return LeafTypeTree<Info>::CreateFromVector(first_info->type(),
                                                std::move(infos_out));
  }

  xls::QueryEngine* query_engine_ = nullptr;

  bool default_info_source_ = false;
  bool compute_tree_for_source_ = false;
  bool include_selectors_ = false;

  DataFlowLazyNodeInfo<Derived, Info>* parent_ = nullptr;
  absl::flat_hash_set<xls::Node*> parent_nodes_;
  bool evaluating_invoke_ = false;

  // One sub-cache per callee, shared across invoke sites (see class comment).
  // Op::kInvoke re-binds all callee params via SetForced() and copies out the
  // result on each evaluation. Mutable because ComputeInfo() is const.
  mutable absl::flat_hash_map<xls::Function*, std::unique_ptr<Derived>>
      cached_callee_infos_;
};

}  // namespace xls

#endif  // XLS_PASSES_DATA_FLOW_NODE_INFO_H_
