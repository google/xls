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

#ifndef XLS_PASSES_OPTIMIZATION_PASS_H_
#define XLS_PASSES_OPTIMIZATION_PASS_H_

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeindex>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/estimators/area_model/area_estimator.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/change_listener.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/node.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/ram_rewrite.pb.h"
#include "xls/ir/value.h"
#include "xls/passes/lazy_query_engine.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/pass_pipeline.pb.h"
#include "xls/passes/pass_registry.h"
#include "xls/passes/pipeline_generator.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/query_engine_helpers.h"
#include "xls/scheduling/io_constraint.h"

namespace xls {

inline constexpr int64_t kMaxOptLevel = 3;
// TODO(rigge): Remove once benchmark_main and OptimizationPassOptions derive
// this default directly from OptFlagsProto.
inline constexpr int64_t kDefaultSplitNextValueSelects = 4;

// Metadata for RAMs.
// TODO(google/xls#873): Ideally this metadata should live in the IR.
//
// Kinds of RAMs.
enum class RamKind {
  kAbstract,
  k1RW,
  k1R1W,
  k2RW,
};

std::string_view RamKindToString(RamKind kind);
absl::StatusOr<RamKind> RamKindFromProto(RamKindProto proto);
absl::StatusOr<RamKindProto> RamKindToProto(RamKind kind);

// Configuration describing the behavior of a RAM.
struct RamConfig {
  RamKind kind;
  int64_t depth;
  // Determines granularity of mask.
  std::optional<int64_t> word_partition_size;
  // If nullopt, RAM has no initial value. Reading uninitialized memory is
  // undefined.
  std::optional<std::vector<Value>> initial_value = std::nullopt;

  // Computed address width: clog2(depth).
  int64_t addr_width() const;
  // Computed mask width: if word_partition_size is nullopt, 0, else
  // ceil(width/word_partition_size).
  std::optional<int64_t> mask_width(int64_t data_width) const;

  static absl::StatusOr<RamConfig> FromProto(const RamConfigProto& proto);
  absl::StatusOr<RamConfigProto> ToProto() const;

  bool operator==(const RamConfig& other) const = default;
  bool operator!=(const RamConfig& other) const = default;
};

// A configuration describing a desired RAM rewrite.
struct RamRewrite {
  // Configuration of RAM we start with.
  RamConfig from_config;
  // Mapping of the starting channels, from logical (e.g. read_req) to physical,
  // (the channel's name, e.g. foo_read_req).
  absl::flat_hash_map<std::string, std::string>
      from_channels_logical_to_physical;
  // Configuration of RAM we will rewrite the "from" RAM into.
  RamConfig to_config;
  // Name prefix for the new ram model
  std::string to_name_prefix;

  // For proc-scoped channels only, this specifies which proc the channels are
  // defined in.
  std::optional<std::string> proc_name;

  static absl::StatusOr<RamRewrite> FromProto(const RamRewriteProto& proto);
  absl::StatusOr<RamRewriteProto> ToProto() const;

  bool operator==(const RamRewrite& other) const = default;
  bool operator!=(const RamRewrite& other) const = default;
};

absl::StatusOr<std::vector<RamRewrite>> RamRewritesFromProto(
    const RamRewritesProto& proto);

// Abstract class that should be overridden if a class wants to store extra
// configuration. Those classes should cast this to the right type to access the
// real values.
class OptimizationPassOptionExtension {
 public:
  virtual ~OptimizationPassOptionExtension() = default;
  virtual std::string_view extension_name() const = 0;
};

struct OptimizationPassOptions : public PassOptionsBase {
  OptimizationPassOptions() = default;

  // Constructor which takes a base instance. This allows construction of
  // optimization pass options from scheduling and codegen options which is
  // required for wrapped passes.
  explicit OptimizationPassOptions(const PassOptionsBase& options_base)
      : PassOptionsBase(options_base) {}

  // What opt-level was requested for this pass. This might not be the top-level
  // --opt_level flag value as compound-passes might lower this for some of
  // their segments.
  int64_t opt_level = kMaxOptLevel;

  OptimizationPassOptions WithOptLevel(int64_t opt_level) const& {
    OptimizationPassOptions opt = *this;
    opt.opt_level = opt_level;
    return opt;
  }

  OptimizationPassOptions&& WithOptLevel(int64_t opt_level) && {
    this->opt_level = opt_level;
    return std::move(*this);
  }

  const DelayEstimator* delay_estimator = nullptr;
  const AreaEstimator* area_estimator = nullptr;

  // Whether narrowing is enabled in this config.
  bool narrowing_enabled() const;

  // Whether splits is enabled in this config.
  bool splits_enabled() const;

  // If this is not `std::nullopt`, convert array indexes with fewer than or
  // equal to the given number of possible indices (by range analysis) into
  // chains of selects. Otherwise, this optimization is skipped, since it can
  // sometimes reduce output quality.
  std::optional<int64_t> convert_array_index_to_select = std::nullopt;

  // If this is not `std::nullopt`, split `next_value`s that assign `sel`s to
  // state params if they have fewer than the given number of cases. Otherwise,
  // this optimization is skipped, since it can sometimes reduce output quality.
  std::optional<int64_t> split_next_value_selects =
      kDefaultSplitNextValueSelects;

  // List of RAM rewrites, generally lowering abstract RAMs into concrete
  // variants.
  absl::Span<RamRewrite const> ram_rewrites = {};

  // Use select context during narrowing range analysis.
  bool use_context_narrowing_analysis = false;

  // Whether to eliminate no-op Next nodes; this should be disabled after
  // proc-state legalization.
  bool eliminate_noop_next = true;

  OptimizationPassOptions WithEliminateNoopNext(
      bool eliminate_noop_next) const& {
    OptimizationPassOptions opt = *this;
    opt.eliminate_noop_next = eliminate_noop_next;
    return opt;
  }

  OptimizationPassOptions&& WithEliminateNoopNext(bool eliminate_noop_next) && {
    this->eliminate_noop_next = eliminate_noop_next;
    return std::move(*this);
  }

  // TODO(google/xls#5510): Remove once legacy coupled proc state lowering is
  // retired.
  // Whether proc StateRead and Next operations are decoupled (allowing writes
  // without an active StateRead, StateRead predicate specialization purely from
  // data uses, and removal of always-false StateReads).
  bool decouple_state_access = false;

  OptimizationPassOptions WithDecoupleStateAccess(
      bool decouple_state_access) const& {
    OptimizationPassOptions opt = *this;
    opt.decouple_state_access = decouple_state_access;
    return opt;
  }

  OptimizationPassOptions&& WithDecoupleStateAccess(
      bool decouple_state_access) && {
    this->decouple_state_access = decouple_state_access;
    return std::move(*this);
  }

  // Optimize for best case throughput, even at the cost of area.
  bool optimize_for_best_case_throughput = false;

  // Enable resource sharing to reduce area
  bool enable_resource_sharing = false;

  // Force resource sharing to apply the transformation when is legal
  bool force_resource_sharing = false;

  // Optional configured scheduling/timing constraints (e.g., from
  // SchedulingOptionsFlagsProto) used by optimization passes such as resource
  // sharing to estimate configured timing budgets.
  struct TimingConstraints {
    std::optional<int64_t> clock_period_ps;
    std::optional<int64_t> pipeline_stages;
    std::vector<IOConstraint> io_constraints;
  };
  TimingConstraints timing_constraints;

  OptimizationPassOptions WithDelayEstimator(
      const DelayEstimator* delay_estimator) const& {
    OptimizationPassOptions opt = *this;
    opt.delay_estimator = delay_estimator;
    return opt;
  }

  absl::Status AddExtension(
      std::unique_ptr<OptimizationPassOptionExtension> ext) {
    std::string_view name = ext->extension_name();
    XLS_RET_CHECK(!ext_options.contains(name))
        << "Another extensions with name " << name << " already exists.";
    ext_options.emplace(name, std::move(ext));
    return absl::OkStatus();
  }

  absl::optional_ref<const OptimizationPassOptionExtension> GetExtension(
      std::string_view name) const {
    auto it = ext_options.find(name);
    if (it == ext_options.end()) {
      return std::nullopt;
    }
    return *it->second;
  }

  template <typename T>
    requires(std::is_base_of_v<OptimizationPassOptionExtension, T>)
  absl::optional_ref<const T> GetExtension(
      std::string_view name = T::kExtensionName) const {
    if (auto ext = GetExtension(name); ext.has_value()) {
      const auto* res = dynamic_cast<const T*>(ext.as_pointer());
      CHECK_NE(res, nullptr);
      return *res;
    }
    return std::nullopt;
  }

  // Extensions to the pass options. Should not be directly used.
  absl::flat_hash_map<std::string,
                      std::shared_ptr<OptimizationPassOptionExtension>>
      ext_options;
};

class OptimizationContext {
 public:
  // Try to reduce memory use by asking query engines to perform full garbage
  // collection.
  absl::Status CollectGarbage();

  // Create or get a shared node data constructed using the given args. All args
  // must live at least as long as the entire compilation (including keeping
  // pointers allocated).
  //
  // IMPORTANT: This must be used purely as a performance optimization. Any
  // user of sharedNodeData should be able to replace the shared analysis with a
  // fully local one at the call site without affecting the pass behavior in any
  // way other than performance. All analyses stored using this must be fully
  // recreatable using only the IR.
  template <typename AnalysisT, typename... Args>
    requires(std::is_base_of_v<ChangeListener, AnalysisT> &&
             std::constructible_from<AnalysisT, Args...> &&
             std::copyable<std::tuple<Args...>>)
  absl::StatusOr<AnalysisT*> SharedNodeData(FunctionBase* f, Args... args) {
    ConstructorArguments key(typeid(AnalysisT), args...);
    auto& instance_analyses = shared_lazy_node_data_[f];
    auto it = instance_analyses.find(key);
    if (it == instance_analyses.end()) {
      auto analysis = std::make_shared<AnalysisT>(args...);
      XLS_RETURN_IF_ERROR(analysis->Attach(f).status());
      it = instance_analyses.emplace(std::move(key), std::move(analysis)).first;
    }
    auto* res = dynamic_cast<AnalysisT*>(it->second.get());
    XLS_RET_CHECK(res != nullptr) << "Dynamic cast failed";
    return res;
  }

  // Create or get a shared query engine constructed using the given args. All
  // args must live at least as long as the entire compilation (including
  // keeping pointers allocated).
  //
  // TODO(allight): We should refactor this to return status-or. The only reason
  // its not already is that its used in a ton of places.
  //
  // IMPORTANT: This must be used purely as a performance optimization. Any
  // user of SharedQueryEngine should be able to replace the shared analysis
  // with a fully local one at the call site without affecting the pass behavior
  // in any way other than performance. All analyses stored using this must be
  // fully recreatable using only the IR.
  template <typename QueryEngineT, typename... Args>
    requires(std::is_base_of_v<QueryEngine, QueryEngineT> &&
             (std::constructible_from<QueryEngineT, Args...> ||
              (sizeof...(Args) == 0 &&
               requires { QueryEngineT::MakeDefault(); })) &&
             std::copyable<std::tuple<Args...>>)
  QueryEngineT* SharedQueryEngine(FunctionBase* f, Args... args) {
    ConstructorArguments key(typeid(QueryEngineT), args...);
    absl::flat_hash_map<ConstructorArguments, SharableQueryEngine>&
        f_query_engines = shared_query_engines_[f];
    auto it = f_query_engines.find(key);
    if (it == f_query_engines.end()) {
      bool inserted = false;
      constexpr std::size_t kArgCount = sizeof...(Args);
      if constexpr (kArgCount == 0 &&
                    requires { QueryEngineT::MakeDefault(); }) {
        std::tie(it, inserted) = f_query_engines.emplace(
            std::move(key), SharableQueryEngine(std::shared_ptr<QueryEngineT>(
                                QueryEngineT::MakeDefault().release())));
      } else {
        std::tie(it, inserted) = f_query_engines.emplace(
            std::move(key),
            SharableQueryEngine(std::make_shared<QueryEngineT>(args...)));
      }
      CHECK(inserted);
      CHECK_OK(it->second.As<QueryEngineT>()->Populate(f).status());
    }
    return it->second.As<QueryEngineT>();
  }

  template <typename QueryEngineT>
    requires(std::is_base_of_v<QueryEngine, QueryEngineT>)
  MaybeOwnedForwardingQueryEngine<QueryEngineT> GetForwardingQueryEngine(
      FunctionBase* f) {
    return MaybeOwnedForwardingQueryEngine<QueryEngineT>(
        SharedQueryEngine<QueryEngineT>(f));
  }

  std::vector<QueryEngine*> ListQueryEngines() {
    std::vector<QueryEngine*> query_engines;
    for (auto& [f, f_query_engines] : shared_query_engines_) {
      query_engines.reserve(query_engines.size() + f_query_engines.size());
      for (auto& [type_index, query_engine] : f_query_engines) {
        query_engines.push_back(query_engine.As<QueryEngine>());
      }
    }
    return query_engines;
  }

  void Abandon(FunctionBase* f) {
    shared_query_engines_.erase(f);
    shared_lazy_node_data_.erase(f);
    reverse_topo_sort_.erase(f);
  }

  absl::StatusOr<std::vector<Node*>> ReverseTopoSort(FunctionBase* f);
  absl::StatusOr<std::vector<Node*>> TopoSort(FunctionBase* f);

 private:
  absl::StatusOr<const std::vector<Node*>&> ReverseTopoSortReference(
      FunctionBase* f);

  class InvalidatingVector : public ChangeListener {
   public:
    explicit InvalidatingVector(OptimizationContext* owner, FunctionBase* f,
                                std::vector<Node*> value = {})
        : f_(f), storage_(std::move(value)), owner_(owner) {
      f_->RegisterChangeListener(this);
    }
    ~InvalidatingVector() override {
      if (f_ != nullptr) {
        f_->UnregisterChangeListener(this);
      }
    }

    InvalidatingVector(const InvalidatingVector&) = delete;
    InvalidatingVector& operator=(const InvalidatingVector&) = delete;

    InvalidatingVector(InvalidatingVector&& other)
        : f_(other.f_),
          storage_(std::move(other.storage_)),
          owner_(other.owner_) {
      f_->RegisterChangeListener(this);
    }
    InvalidatingVector& operator=(InvalidatingVector&& other) {
      if (f_ != nullptr) {
        f_->UnregisterChangeListener(this);
      }
      f_ = other.f_;
      storage_ = std::move(other.storage_);
      owner_ = other.owner_;
      if (f_ != nullptr) {
        f_->RegisterChangeListener(this);
      }
      return *this;
    }

    std::vector<Node*>& operator*() { return storage_; }
    const std::vector<Node*>& operator*() const { return storage_; }

    std::vector<Node*>* operator->() { return &storage_; }
    const std::vector<Node*>* operator->() const { return &storage_; }

    void NodeAdded(Node*) override { storage_.clear(); }
    void NodeDeleted(Node*) override { storage_.clear(); }
    void OperandChanged(Node*, Node*, absl::Span<const int64_t>) override {
      storage_.clear();
    }
    void OperandRemoved(Node*, Node*) override { storage_.clear(); }
    void OperandAdded(Node*) override { storage_.clear(); }
    void ReturnValueChanged(Function*, Node*) override { storage_.clear(); }
    void NextStateElementChanged(Proc*, int64_t, Node*) override {
      storage_.clear();
    }
    void FunctionBaseDeleted(FunctionBase* f) override {
      CHECK_NE(f_, nullptr) << "FunctionBase already deleted!";
      CHECK_EQ(f, f_) << "Deleted function base doesn't match stored one!";
      // Avoid issues where we try to unregister a listener that's already gone
      // because the function is already deleted.
      //
      // NB We can't call RemoveChangeListener here because we're in the
      // destructor of the function base and doing so would invalidate its
      // iterators.
      storage_.clear();
      f_ = nullptr;
      owner_->HandleFunctionBaseDeleted(f);
    }

   private:
    FunctionBase* f_;
    std::vector<Node*> storage_;
    OptimizationContext* owner_;
  };

  // Remove the function from the topo sort map so we don't have issues if the
  // pointer is still around but invalid.
  //
  // NB The function is currently in its destructor.
  void HandleFunctionBaseDeleted(FunctionBase* f) {
    reverse_topo_sort_.erase(f);
  }
  absl::flat_hash_map<FunctionBase*, InvalidatingVector> reverse_topo_sort_;

  // Helper class to hide the actual constructor arguments needed to create an
  // analysis.
  class ConstructorArguments {
   public:
    template <typename... T>
    explicit ConstructorArguments(std::type_index target, T... ts)
        : target_(target),
          options_(
              std::make_unique<ArgsTupleImpl<T...>>(std::forward<T>(ts)...)) {}
    // Be sure to avoid allocating things when we don't actually have any
    // arguments to keep track of.
    template <>
    explicit ConstructorArguments(std::type_index target)
        : target_(target), options_(nullptr) {}

    bool operator==(const ConstructorArguments& other) const {
      if (target_ != other.target_) {
        return false;
      }
      if (options_ == nullptr || other.options_ == nullptr) {
        return options_ == nullptr && other.options_ == nullptr;
      }
      return *options_ == *other.options_;
    }
    bool operator!=(const ConstructorArguments& other) const {
      return !(*this == other);
    }
    template <typename H>
    friend H AbslHashValue(H h, const ConstructorArguments& value) {
      if (value.options_) {
        return H::combine(std::move(h), value.target_, *value.options_);
      }
      return H::combine(std::move(h), value.target_);
    }

   private:
    class ArgsTuple {
     public:
      explicit ArgsTuple(std::type_index idx) : idx_(idx) {}
      virtual ~ArgsTuple() = default;
      virtual void HashValue(absl::HashState state) const = 0;
      virtual bool operator==(const ArgsTuple& other) const = 0;
      bool operator!=(const ArgsTuple& other) const {
        return !(*this == other);
      }
      template <typename H>
      friend H AbslHashValue(H state, const ArgsTuple& value) {
        value.HashValue(absl::HashState::Create(&state));
        return std::move(state);
      }

      std::type_index type_index() const { return idx_; }

     protected:
      std::type_index idx_ = typeid(std::monostate);
    };

    template <typename... T>
    class ArgsTupleImpl : public ArgsTuple {
     public:
      explicit ArgsTupleImpl(T... ts)
          : ArgsTuple(std::type_index(typeid(ArgsTupleImpl<T...>))),
            inner_(std::forward<T>(ts)...) {
        CHECK(sizeof...(T) != 0) << "Zero-sized tuple allocated";
      }
      void HashValue(absl::HashState state) const override {
        absl::HashState::combine(std::move(state), idx_, inner_);
      }
      bool operator==(const ArgsTuple& other) const override {
        if (other.type_index() != idx_) {
          return false;
        }
        auto other_cast = dynamic_cast<const ArgsTupleImpl<T...>*>(&other);
        CHECK(other_cast != nullptr) << "Illegal cast!";
        return inner_ == other_cast->inner_;
      }

     private:
      std::tuple<T...> inner_;
    };

    std::type_index target_;
    // Shared to allow for movement of the key which is required by
    // flat_hash_map.
    std::shared_ptr<ArgsTuple> options_;
  };

  static_assert(std::copyable<ConstructorArguments>,
                "needed to allow for use as flat_hash_map key");

  class SharableQueryEngine {
   public:
    template <typename T>
      requires(std::is_base_of_v<internal::CacheableQueryEngine, T>)
    explicit SharableQueryEngine(std::shared_ptr<T> qe)
        : qe_(std::shared_ptr<internal::CacheableQueryEngine>(std::move(qe))) {}
    template <typename T>
      requires(std::is_base_of_v<QueryEngine, T> &&
               !std::is_base_of_v<internal::CacheableQueryEngine, T>)
    explicit SharableQueryEngine(std::shared_ptr<T> qe)
        : qe_(std::shared_ptr<QueryEngine>(std::move(qe))) {}

    absl::Status CollectGarbage() {
      return std::visit(
          Visitor{
              [](std::shared_ptr<QueryEngine>& qe) { return absl::OkStatus(); },
              [](std::shared_ptr<internal::CacheableQueryEngine>& qe) {
                return qe->MaybePerformGarbageCollection();
              },
          },
          qe_);
    }

    template <typename T>
    T* As() const {
      return dynamic_cast<T*>(std::visit(
          Visitor{
              [](const std::shared_ptr<QueryEngine>& qe) -> QueryEngine* {
                return qe.get();
              },
              [](const std::shared_ptr<internal::CacheableQueryEngine>& qe)
                  -> QueryEngine* { return qe.get(); },
          },
          qe_));
    }

   private:
    std::variant<std::shared_ptr<QueryEngine>,
                 std::shared_ptr<internal::CacheableQueryEngine>>
        qe_;
  };

  absl::flat_hash_map<FunctionBase*, absl::flat_hash_map<ConstructorArguments,
                                                         SharableQueryEngine>>
      shared_query_engines_;
  absl::flat_hash_map<FunctionBase*,
                      absl::flat_hash_map<ConstructorArguments,
                                          std::shared_ptr<ChangeListener>>>
      shared_lazy_node_data_;
};

// An object containing information about the invocation of a pass (single call
// to PassBase::Run).
// Defines the pass types for optimizations which operate strictly on XLS IR
// (i.e., xls::Package).
using OptimizationPass = PassBase<OptimizationPassOptions, OptimizationContext>;
using OptimizationCompoundPass =
    CompoundPassBase<OptimizationPassOptions, OptimizationContext>;
using OptimizationFixedPointCompoundPass =
    FixedPointCompoundPassBase<OptimizationPassOptions, OptimizationContext>;
using OptimizationInvariantChecker = OptimizationCompoundPass::InvariantChecker;
using OptimizationPipelineGenerator =
    PipelineGeneratorBase<OptimizationPassOptions, OptimizationContext>;
using OptimizationWrapperPass =
    WrapperPassBase<OptimizationPassOptions, OptimizationContext>;

using OptimizationPassRegistryBase =
    PassRegistry<OptimizationPassOptions, OptimizationContext>;
using OptimizationPassGenerator =
    PassGenerator<OptimizationPassOptions, OptimizationContext>;

namespace internal {

template <typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class FilterOptimizationPass : public OptimizationWrapperPass {
 public:
  template <typename... Args>
  explicit FilterOptimizationPass(Args... args)
      : OptimizationWrapperPass(
            std::make_unique<InnerPass>(std::forward<Args>(args)...)) {}

  InnerPass* inner_pass() const {
    return dynamic_cast<InnerPass*>(base_pass());
  }
};

// Wrapper that uses templates to force opt-level to a specific max value for
// either a specific pass or a compound pass contents.
template <typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class DynamicCapOptLevel : public FilterOptimizationPass<InnerPass> {
 public:
  template <typename... Args>
  explicit DynamicCapOptLevel(int64_t level, Args... args)
      : FilterOptimizationPass<InnerPass>(std::forward<Args>(args)...),
        level_(level) {}

  absl::StatusOr<PassPipelineProto::Element> ToProto() const override {
    XLS_ASSIGN_OR_RETURN(
        PassPipelineProto::Element res,
        internal::FilterOptimizationPass<InnerPass>::ToProto());
    res.mutable_options()->set_max_opt_level(level_);
    return res;
  }

  RedundancyGuard GetRedundancyGuard(
      const OptimizationPassOptions& options,
      OptimizationContext& context) const override {
    return this->inner_pass()->GetRedundancyGuard(
        options.WithOptLevel(std::min(level_, options.opt_level)), context);
  }

  // Override name functions for better logging to include the capped level
  std::string short_name() const override {
    return absl::StrCat(FilterOptimizationPass<InnerPass>::short_name(),
                        "(opt_level<=", level_, ")");
  }
  std::string long_name() const override {
    return absl::StrCat(FilterOptimizationPass<InnerPass>::long_name(),
                        " with opt level <= ", level_);
  }

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* ir, const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) const override {
    if (VLOG_IS_ON(4) && level_ < options.opt_level) {
      VLOG(4) << "Lowering opt-level of pass '" << this->long_name() << "' ("
              << this->short_name() << ") to " << level_;
    }
    return FilterOptimizationPass<InnerPass>::RunInternal(
        ir, options.WithOptLevel(std::min(level_, options.opt_level)), results,
        context);
  }

 private:
  int64_t level_;
};

// Wrapper that disables the pass unless the opt-level is at least kLevel.
template <typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class DynamicIfOptLevelAtLeast : public FilterOptimizationPass<InnerPass> {
 public:
  template <typename... Args>
  explicit DynamicIfOptLevelAtLeast(int64_t level, Args... args)
      : FilterOptimizationPass<InnerPass>(std::forward<Args>(args)...),
        level_(level) {
    this->short_name_ = absl::StrFormat(
        "%s(opt_level>=%d)", this->inner_pass()->short_name(), level);
    this->long_name_ = absl::StrFormat("%s when opt_level >= %d",
                                       this->inner_pass()->long_name(), level);
  }

  absl::StatusOr<PassPipelineProto::Element> ToProto() const override {
    XLS_ASSIGN_OR_RETURN(
        PassPipelineProto::Element res,
        internal::FilterOptimizationPass<InnerPass>::ToProto());
    res.mutable_options()->set_min_opt_level(level_);
    return res;
  }

  // Override name functions for better logging to include the minimum level.
  std::string short_name() const override {
    return absl::StrCat(FilterOptimizationPass<InnerPass>::short_name(),
                        "(opt_level>=", level_, ")");
  }
  std::string long_name() const override {
    return absl::StrCat(FilterOptimizationPass<InnerPass>::long_name(),
                        " when opt level >= ", level_);
  }

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* ir, const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) const override {
    if (options.opt_level < level_) {
      VLOG(4) << "Skipping pass '" << this->long_name() << "' ("
              << this->short_name()
              << ") because opt-level is lower than minimum level of "
              << level_;
      return false;
    }
    return FilterOptimizationPass<InnerPass>::RunInternal(ir, options, results,
                                                          context);
  }

 private:
  int64_t level_;
};

}  // namespace internal

// Wrapper that uses templates to force opt-level to a specific max value for
// either a specific pass or a compound pass contents.
template <int64_t kLevel, typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class CapOptLevel : public internal::DynamicCapOptLevel<InnerPass> {
 public:
  template <typename... Args>
  explicit CapOptLevel(Args... args)
      : internal::DynamicCapOptLevel<InnerPass>(kLevel,
                                                std::forward<Args>(args)...) {}
};

// Wrapper that disables the pass unless the opt-level is at least kLevel.
template <int64_t kLevel, typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class IfOptLevelAtLeast : public internal::DynamicIfOptLevelAtLeast<InnerPass> {
 public:
  template <typename... Args>
  explicit IfOptLevelAtLeast(Args... args)
      : internal::DynamicIfOptLevelAtLeast<InnerPass>(
            kLevel, std::forward<Args>(args)...) {}
};

// Wrapper that explicitly sets the opt level to a specific value.
template <int64_t kLevel, typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class WithOptLevel : public OptimizationWrapperPass {
 public:
  template <typename... Args>
  explicit WithOptLevel(Args... args)
      : OptimizationWrapperPass(std::make_unique<InnerPass>(args...)) {}

  absl::StatusOr<PassPipelineProto::Element> ToProto() const override {
    return absl::UnimplementedError("WithOptLevel not exportable to proto");
  }

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* ir, const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) const override {
    return WrapperPassBase::RunInternal(ir, options.WithOptLevel(kLevel),
                                        results, context);
  }
};

// Wrapper that disables the pass unless resource sharing is enabled.
template <typename InnerPass>
  requires(std::is_base_of_v<OptimizationPass, InnerPass>)
class IfResourceSharingEnabled
    : public internal::FilterOptimizationPass<InnerPass> {
 public:
  template <typename... Args>
  explicit IfResourceSharingEnabled(Args... args)
      : internal::FilterOptimizationPass<InnerPass>(
            std::forward<Args>(args)...) {
    this->short_name_ = absl::StrFormat("%s(enable_resource_sharing)",
                                        this->inner_pass()->short_name());
    this->long_name_ = absl::StrFormat("%s when resource sharing is enabled",
                                       this->inner_pass()->long_name());
  }

  absl::StatusOr<PassPipelineProto::Element> ToProto() const override {
    XLS_ASSIGN_OR_RETURN(
        PassPipelineProto::Element res,
        internal::FilterOptimizationPass<InnerPass>::ToProto());
    res.mutable_options()->set_requires_resource_sharing(true);
    return res;
  }

  // Override name functions for better logging to include the resource sharing
  // requirement.
  std::string short_name() const override {
    return absl::StrCat(
        internal::FilterOptimizationPass<InnerPass>::short_name(),
        "(enable_resource_sharing)");
  }
  std::string long_name() const override {
    return absl::StrCat(
        internal::FilterOptimizationPass<InnerPass>::long_name(),
        " when resource sharing is enabled");
  }

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* ir, const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) const override {
    if (!options.enable_resource_sharing) {
      VLOG(4) << "Skipping pass '" << this->long_name() << "' ("
              << this->short_name() << ") because resource sharing is disabled";
      return false;
    }
    return internal::FilterOptimizationPass<InnerPass>::RunInternal(
        ir, options, results, context);
  }
};

// Whether optimizations which split operations into multiple pieces should be
// performed at the given optimization level.
inline bool SplitsEnabled(int64_t opt_level) { return opt_level >= 3; }
inline bool NarrowingEnabled(int64_t opt_level) { return opt_level >= 2; }

inline bool OptimizationPassOptions::narrowing_enabled() const {
  return NarrowingEnabled(opt_level);
}

inline bool OptimizationPassOptions::splits_enabled() const {
  return SplitsEnabled(opt_level);
}

// Abstract base class for passes operate at function/proc scope. The
// derived class must define RunOnFunctionBaseInternal.
class OptimizationFunctionBasePass
    : public FunctionBasePass<OptimizationPassOptions, OptimizationContext> {
 public:
  using FunctionBasePass::FunctionBasePass;

 protected:
  // TransformNodesToFixedPoint returns true iff any invocations of simplify_f
  // returned true.
  absl::StatusOr<bool> TransformNodesToFixedPoint(
      FunctionBase* f,
      std::function<absl::StatusOr<bool>(Node*)> simplify_f) const;
};

// Abstract base class for passes operate on procs. The derived class must
// define RunOnProcInternal.
using OptimizationProcPass =
    ProcPass<OptimizationPassOptions, OptimizationContext>;

}  // namespace xls

#endif  // XLS_PASSES_OPTIMIZATION_PASS_H_
