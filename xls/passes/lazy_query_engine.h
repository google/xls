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

#ifndef XLS_PASSES_LAZY_QUERY_ENGINE_H_
#define XLS_PASSES_LAZY_QUERY_ENGINE_H_

#include <optional>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/change_listener.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/passes/lazy_dag_cache.h"
#include "xls/passes/lazy_node_info.h"
#include "xls/passes/query_engine.h"

namespace xls {

namespace internal {

// A helper to represent a query engine that can be cached in some way. This
// should only be used as an internal implementation detail in the context
// classes or as an ABC for LazyQueryEngine. Note that
class CacheableQueryEngine : public QueryEngine {
 public:
  // Perform a GC of information stored in the query engine. Use best-effort to
  // guess whether a gc is even required and skip it if it looks unlikely to do
  // anything.
  virtual absl::Status MaybePerformGarbageCollection() = 0;
  // Perform a GC of internal qe information. Do this regardless of whether it
  // seems likely any garbage is present to be collected.
  virtual absl::Status ForcePerformGarbageCollection() = 0;
};
}  // namespace internal

// A base class for query engines that can be lazily populated; implements an
// invalidating/"re-validating" cache for any analysis that depends only on the
// transitive inputs to a node.
//
// Derived classes must implement:
// - `ComputeInfo`: called when a node's information needs to be recalculated,
//    and
// - `MergeWithGiven`: called to merge computed information with given
//    information,
// and then must implement all pure-virtual methods of `QueryEngine`, but may
// use `QueryInfo` to retrieve the information for a node.
//
// This abstracts away the details of the information being stored and the ways
// it's used to answer queries, allowing this class to focus entirely on the
// caching logic.
//
// This class implements a cache with a simple state machine; each node has
// either no recorded information (kUnknown), information that may be
// out-of-date (kUnverified), information that is valid if all inputs prove to
// be up-to-date (kInputsUnverified), or information that is known to be current
// & correct (kKnown).
//
// On populating with a FunctionBase, this class listens for change events. When
// a node changes, we mark its information as potentially out-of-date
// (kUnverified), and update all transitive users that are in state kKnown to
// kInputsUnverified. (In some exceptional circumstances, we can guess a node's
// value and mark it kUnverified if this would allow us to keep other nodes
// kInputsUnverified.)
//
// When a node `n` is queried, we query for the information for all of its
// operands, and then re-compute the information for `n` if absent or
// unverified. If `n` was in state kUnverified & this does change its associated
// information, we mark any direct users that were in state kInputsUnverified as
// kUnverified, since their inputs have changed.
//
// NOTE: If `n` is in state kInputsUnverified after we queried all of its
//       operands, then their values did not change, so we have verified that
//       `n`'s information is up-to-date without having to recompute it! This is
//       the main advantage of this cache over a more typical invalidating
//       cache.
template <typename Info>
class LazyQueryEngine : public internal::CacheableQueryEngine {
 protected:
  class QueryEngineNodeInfo : public LazyNodeInfo<Info> {
   public:
    using typename LazyNodeInfo<Info>::CacheState;
    explicit QueryEngineNodeInfo(LazyQueryEngine<Info>* owner)
        : LazyNodeInfo<Info>(DagCacheInvalidateDirection::kInvalidatesUsers),
          owner_(owner) {}
    QueryEngineNodeInfo(const QueryEngineNodeInfo&) = default;
    QueryEngineNodeInfo(QueryEngineNodeInfo&&) = default;
    QueryEngineNodeInfo& operator=(const QueryEngineNodeInfo&) = default;
    QueryEngineNodeInfo& operator=(QueryEngineNodeInfo&&) = default;

    QueryEngineNodeInfo WithOwner(LazyQueryEngine<Info>* owner) const& {
      QueryEngineNodeInfo info(*this);
      info.owner_ = owner;
      return info;
    }

    QueryEngineNodeInfo TakeOwner(LazyQueryEngine<Info>* owner) && {
      QueryEngineNodeInfo info(std::move(*this));
      info.owner_ = owner;
      return info;
    }

    // Only request GC if the deleted node actually had cached or engine-owned
    // state; deleting uncached nodes cannot make any query engine data dead.
    void NodeDeleted(Node* node) override {
      const bool was_cached =
          this->cache().GetCacheState(node) != CacheState::kUnknown;
      const bool owner_had_state = owner_->OnNodeDeleted(node);
      if (was_cached || owner_had_state) {
        owner_->MarkGcNeeded();
      }
      LazyNodeInfo<Info>::NodeDeleted(node);
    }

    void FunctionBaseDeleted(FunctionBase* fb) override {
      owner_->OnFunctionBaseChanged();
      LazyNodeInfo<Info>::FunctionBaseDeleted(fb);
    }

    absl::StatusOr<ReachedFixpoint> AttachWithGivens(
        FunctionBase* f,
        absl::flat_hash_map<Node*, LeafTypeTree<Info>> givens) override {
      if (this->bound_function() != f && this->bound_function() != nullptr) {
        owner_->OnFunctionBaseChanged();
      }
      return LazyNodeInfo<Info>::AttachWithGivens(f, std::move(givens));
    }

    // Allow direct access to the cache info to implement gc.
    using LazyNodeInfo<Info>::cache;

   protected:
    LeafTypeTree<Info> ComputeInfo(
        Node* node,
        absl::Span<const LeafTypeTree<Info>* const> operand_infos) const final;

    absl::Status MergeWithGiven(Info& info, const Info& given) const final;

   private:
    LazyQueryEngine<Info>* owner_;
  };

 public:
  LazyQueryEngine<Info>() : info_(this) {}
  ~LazyQueryEngine() override = default;

  LazyQueryEngine(const LazyQueryEngine<Info>& other)
      : info_(other.info_.WithOwner(this)) {}
  LazyQueryEngine& operator=(const LazyQueryEngine<Info>& other) {
    info_ = other.info_.WithOwner(this);
    return *this;
  }
  LazyQueryEngine(LazyQueryEngine<Info>&& other)
      : info_(std::move(other).info_.TakeOwner(this)) {}
  LazyQueryEngine& operator=(LazyQueryEngine<Info>&& other) {
    info_ = std::move(other).info_.TakeOwner(this);
    return *this;
  }

  absl::StatusOr<ReachedFixpoint> PopulateWithGivens(
      FunctionBase* f, absl::flat_hash_map<Node*, LeafTypeTree<Info>> givens) {
    return info_.AttachWithGivens(f, std::move(givens));
  }
  absl::StatusOr<ReachedFixpoint> Populate(FunctionBase* f) override {
    return info_.Attach(f);
  }

  bool IsTracked(Node* node) const override {
    return node->function_base() == info_.bound_function();
  }

  // Check that the query engine is consistent. Note that Forced values are
  // always considered consistent.
  absl::Status CheckConsistency() const override {
    return info_.CheckCacheConsistency();
  }

  // Access to the underlying data store for this query engine. Use this to
  // directly add givens if required.
  LazyNodeInfo<Info>& info() { return qe_info(); }

  // Access to the underlying data store for this query engine. Use this to
  // directly add givens if required.
  const LazyNodeInfo<Info>& info() const { return qe_info(); }

  std::optional<SharedLeafTypeTree<Info>> GetInfo(Node* node) const {
    return info_.GetInfo(node);
  }

  // Eagerly computes the values for all nodes in the function that do not have
  // known values. This is expensive and should only be used for testing and
  // measurement.
  absl::Status EagerlyPopulate(FunctionBase* f) {
    return info_.EagerlyPopulate(f);
  }

  void ForceRecompute(Node* node) { info_.ForceRecompute(node); }

  // Helpers for adding/removing givens.
  absl::StatusOr<ReachedFixpoint> AddGiven(Node* node,
                                           LeafTypeTree<Info> given_ltt) {
    return info_.AddGiven(node, std::move(given_ltt));
  }
  absl::StatusOr<ReachedFixpoint> ReplaceGiven(Node* node,
                                               LeafTypeTree<Info> given_ltt) {
    return info_.ReplaceGiven(node, std::move(given_ltt));
  }
  ReachedFixpoint RemoveGiven(Node* node) { return info_.RemoveGiven(node); }

  // Set the node to a single immutable forced value.
  //
  // This is different from Givens since it is not combined with the calculated
  // values from earlier in the tree but instead considered a-priori known.
  //
  // Note that any forced value may not have a given associated with it as the
  // given value will be ignored.
  //
  // Care should be taken when using this since existing information is utterly
  // ignored. In general AddGiven is a better choice.
  absl::StatusOr<ReachedFixpoint> SetForced(Node* node,
                                            LeafTypeTree<Info> forced_ltt) {
    return info_.SetForced(node, std::move(forced_ltt));
  }
  // Removed forced information.
  absl::StatusOr<ReachedFixpoint> RemoveForced(Node* node) {
    return info_.RemoveForced(node);
  }

  absl::Status ForcePerformGarbageCollection() override {
    needs_gc_ = false;
    return PerformGarbageCollection();
  }

  absl::Status MaybePerformGarbageCollection() override {
    if (needs_gc_) {
      needs_gc_ = false;
      return PerformGarbageCollection();
    }
    return absl::OkStatus();
  }

 protected:
  virtual LeafTypeTree<Info> ComputeInfo(
      Node* node,
      absl::Span<const LeafTypeTree<Info>* const> operand_infos) const = 0;

  virtual absl::Status MergeWithGiven(Info& info, const Info& given) const = 0;

  // Called when `node` is deleted from the attached FunctionBase so subclasses
  // can prune any per-node state. Returns true if any subclass-owned state was
  // removed (indicating that GC may reclaim resources).
  virtual bool OnNodeDeleted(Node* node) { return false; }

  // Called when the attached FunctionBase is deleted or replaced by a different
  // FunctionBase.
  virtual void OnFunctionBaseChanged() {}

  // Actually perform GC and remove unneeded data and minimize memory use as
  // appropriate for the query engine. By default does nothing. This is only
  // called if something has changed in the query engine since the last call.
  //
  // Note in general query engines should simply clean up garbage as they go.
  // This is only used for cases where that is not possible and a more involved
  // scan of values is required to determine dead information (eg Cleaning up
  // bdd nodes). Most query engines should not override this function.
  virtual absl::Status PerformGarbageCollection() { return absl::OkStatus(); }
  void MarkGcNeeded() { needs_gc_ = true; }

  // For MarkGcNeeded.
  friend class QueryEngineNodeInfo;

  // Get node-info as the internal QueryEngineNodeInfo to allow for more
  // visibility.
  QueryEngineNodeInfo& qe_info() { return info_; }
  // Get node-info as the internal QueryEngineNodeInfo to allow for more
  // visibility.
  const QueryEngineNodeInfo& qe_info() const { return info_; }

 private:
  QueryEngineNodeInfo info_;

  // Has any changes occurred that seem likely to have invalidated parts of the
  // query engine, allowing data to be gc'd.
  bool needs_gc_ = false;
};

template <typename Info>
absl::Status LazyQueryEngine<Info>::QueryEngineNodeInfo::MergeWithGiven(
    Info& info, const Info& given) const {
  // We are potentially invalidating things. Request a gc later.
  owner_->MarkGcNeeded();
  return owner_->MergeWithGiven(info, given);
}

template <typename Info>
LeafTypeTree<Info> LazyQueryEngine<Info>::QueryEngineNodeInfo::ComputeInfo(
    Node* node,
    absl::Span<const LeafTypeTree<Info>* const> operand_infos) const {
  // We are potentially invalidating things. Request a gc later.
  owner_->MarkGcNeeded();
  return owner_->ComputeInfo(node, operand_infos);
}

}  // namespace xls

#endif  // XLS_PASSES_LAZY_QUERY_ENGINE_H_
