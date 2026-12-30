// Copyright 2021 The XLS Authors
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

#ifndef XLS_DSLX_IMPORT_DATA_H_
#define XLS_DSLX_IMPORT_DATA_H_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/dslx/bytecode/bytecode_cache_interface.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_record.h"
#include "xls/dslx/interp_bindings.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/builtin_trait_deriver.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/inference_table_converter.h"
#include "xls/dslx/type_system_v2/trait_deriver.h"
#include "xls/dslx/virtualizable_file_system.h"
#include "xls/dslx/warning_collector.h"
#include "xls/dslx/warning_kind.h"

namespace xls::dslx {

struct ConfiguredValueGroup {
  std::string key;
  std::string value;
  // Empty means unscoped (applies only to entry module).
  // Non-empty means scoped to these module identifiers (from
  // key@mod_1+...+mod_n:value).
  std::vector<std::string> scope_modules;
  // Subset of `scope_modules` that have matched at least one loaded module.
  absl::flat_hash_set<std::string> loaded_scope_modules;
  bool used = false;
};

// An entry that goes into the ImportData.
class ModuleInfo {
 public:
  ModuleInfo(std::unique_ptr<Module> module, TypeInfo* type_info,
             std::filesystem::path path,
             std::unique_ptr<InferenceTableConverter>
                 inference_table_converter = nullptr,
             bool builtin_stubs = false)
      : module_(std::move(module)),
        type_info_(type_info),
        inference_table_converter_(std::move(inference_table_converter)),
        builtin_stubs_(builtin_stubs),
        path_(std::move(path)) {}

  const Module& module() const { return *module_; }
  Module& module() { return *module_; }
  const TypeInfo* type_info() const { return type_info_; }
  TypeInfo* type_info() { return type_info_; }
  const std::filesystem::path& path() const { return path_; }
  bool builtin_stubs() const { return builtin_stubs_; }

  // TODO: erinzmoore - Once typechecking is complete, bar use of the inference
  // objects.
  InferenceTableConverter* inference_table_converter() {
    return inference_table_converter_.get();
  }

 private:
  std::unique_ptr<Module> module_;
  TypeInfo* type_info_;
  std::unique_ptr<InferenceTableConverter> inference_table_converter_;
  bool builtin_stubs_;
  std::filesystem::path path_;
};

// Immutable "tuple" of tokens that name an absolute import location.
//
// e.g. ("std",) or ("xls", "examples", "foo")
//
// Hashable (usable in a flat hash map).
class ImportTokens {
 public:
  static ImportTokens FromSpan(absl::Span<const std::string> identifiers) {
    return ImportTokens(
        std::vector<std::string>(identifiers.begin(), identifiers.end()));
  }
  static absl::StatusOr<ImportTokens> FromString(std::string_view module_name);

  explicit ImportTokens(std::vector<std::string> pieces)
      : pieces_(std::move(pieces)) {}

  template <typename H>
  friend H AbslHashValue(H h, const ImportTokens& self) {
    for (const std::string& s : self.pieces_) {
      h = H::combine(std::move(h), s);
    }
    return h;
  }

  bool operator==(const ImportTokens& other) const {
    if (pieces_.size() != other.pieces_.size()) {
      return false;
    }
    for (int64_t i = 0; i < pieces_.size(); ++i) {
      if (pieces_[i] != other.pieces_[i]) {
        return false;
      }
    }
    return true;
  }

  // Returns the "dotted" version of the components that would appear in an
  // import statement; e.g. "xls.examples.foo"
  std::string ToString() const { return absl::StrJoin(pieces_, "."); }

  // The underlying components.
  const std::vector<std::string>& pieces() const { return pieces_; }

 private:
  std::vector<std::string> pieces_;
};

// The result of resolving a `use` leaf (see `DoImportViaUse`).
struct UseImportResult {
  // The `ModuleInfo`s that were imported as we traversed. Note that there can
  // be more than one if there is a chain of `pub use` statements.
  ModuleInfo* imported_module;

  // If the `use` statement was referring to an entity inside of the enclosing
  // module, it is given here.
  //
  // If this is nullptr, then it is implied that the module was the entity being
  // referred to.
  ModuleMember* imported_member;
};

// Wrapper around a `{subject: module_info}` mapping that modules can be
// imported into.
class ImportData {
 public:
  // Use the routines in `create_import_data.h` to instantiate an object.
  ImportData() = delete;

  bool Contains(const ImportTokens& target) const {
    return modules_.find(target) != modules_.end();
  }

  // When we're actively importing modules, this stack is populated to ensure we
  // don't have cycles between files.
  //
  // If we try to add a span to the importer stack where the file is already
  // active, we've detected a cycle, and so we return an error.
  absl::Status AddToImporterStack(const Span& importer_span,
                                  const std::filesystem::path& imported);

  // Registers a callback to be notified when we see that an importing span is
  // beginning to import a filesystem path. This is useful for tracking the DAG
  // of dependencies.
  //
  // Recursion checks are performed before this callback is invoked, so the
  // callback results should all be validated to be DAG compliant.
  void SetImporterStackObserver(
      std::function<void(const Span&, const std::filesystem::path&)> f) {
    importer_stack_observer_ = std::move(f);
  }

  // This pops the entry from the import stack and verifies it's the latest
  // entry, returning an error iff it is not.
  absl::Status PopFromImporterStack(const Span& import_span);

  absl::StatusOr<ModuleInfo*> Get(const ImportTokens& subject) const;

  absl::StatusOr<ModuleInfo*> Put(const ImportTokens& subject,
                                  std::unique_ptr<ModuleInfo> module_info);

  // Keeps the given module info alive for the duration of the import session,
  // preventing its AST nodes from being deleted.
  void KeepAlive(std::unique_ptr<ModuleInfo> module_info);

  // Records the resolution of a `use` leaf, so that later references to
  // the bound name can be resolved via lookup.
  void NoteUseImportResult(const UseTreeEntry* leaf, UseImportResult result) {
    use_import_results_[leaf] = result;
  }

  // Returns the previously-noted resolution of the given `use` leaf, if any.
  std::optional<UseImportResult> GetUseImportResult(
      const UseTreeEntry* leaf) const {
    auto it = use_import_results_.find(leaf);
    if (it == use_import_results_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  // If `node` is a `UseTreeEntry` that names a specific member,
  // returns that member. Otherwise returns `std::nullopt`.
  std::optional<const AstNode*> ResolveUseImportedTarget(
      const AstNode* node) const {
    if (node != nullptr && node->kind() == AstNodeKind::kUseTreeEntry) {
      const auto* use_tree_entry = absl::down_cast<const UseTreeEntry*>(node);
      if (std::optional<UseImportResult> result =
              GetUseImportResult(use_tree_entry);
          result.has_value() && result->imported_member != nullptr) {
        return ToAstNode(*result->imported_member);
      }
    }
    return std::nullopt;
  }

  // If `node` is a `UseTreeEntry` that names a module, return that module's
  // `ModuleInfo`. Otherwise returns `std::nullopt`.
  absl::optional_ref<ModuleInfo> GetUseImportedModuleInfo(
      const UseTreeEntry* use_tree_entry) const {
    if (std::optional<UseImportResult> result =
            GetUseImportResult(use_tree_entry);
        result.has_value() && result->imported_member == nullptr) {
      return result->imported_module;
    }
    return std::nullopt;
  }

  // Returns the `TraitDeriver` to use for traits that are declared in the
  // builtins module.
  TraitDeriver* GetBuiltinTraitDeriver() const {
    return builtin_trait_deriver_.get();
  }

  // Creates the `InferenceTable` for the corpus, if it does not already exist,
  // and returns it. This is a data structure only used by type inference v2.
  InferenceTable* GetOrCreateInferenceTable() {
    if (inference_table_ == nullptr) {
      inference_table_ = InferenceTable::Create();
    }
    return inference_table_.get();
  }

  // Returns whether an `InferenceTable` for the corpus has been created yet.
  bool HasInferenceTable() const { return inference_table_ != nullptr; }

  // Cached converters can specialize a function long after its module was
  // imported. Bind warnings for the duration of a typecheck, including any
  // recursive imports, and restore the enclosing collector on return.
  class [[nodiscard]] ScopedTypecheckWarnings {
   public:
    ScopedTypecheckWarnings(ImportData& import_data, WarningCollector& warnings)
        : import_data_(import_data),
          previous_(import_data.typecheck_warnings_) {
      import_data_.typecheck_warnings_ = &warnings;
    }
    ScopedTypecheckWarnings(const ScopedTypecheckWarnings&) = delete;
    ScopedTypecheckWarnings& operator=(const ScopedTypecheckWarnings&) = delete;
    ~ScopedTypecheckWarnings() { import_data_.typecheck_warnings_ = previous_; }

   private:
    ImportData& import_data_;
    WarningCollector* const previous_;
  };

  // Only valid inside ScopedTypecheckWarnings. Cached objects must look up
  // the current collector at the point of use.
  WarningCollector& typecheck_warnings() {
    CHECK(typecheck_warnings_ != nullptr);
    return *typecheck_warnings_;
  }

  // Sets the `InferenceTableConverter` for the given module. This is for use by
  // type inference v2 during the process of typechecking a corpus.
  void SetInferenceTableConverter(Module* module,
                                  InferenceTableConverter* converter) {
    module_to_inference_table_converter_[module] = converter;
  }

  // Returns the `InferenceTableConverter` that was previously set for this
  // module, or an error if one was not set. This is for use by type inference
  // v2 during the process of typechecking a corpus.
  absl::StatusOr<InferenceTableConverter*> GetInferenceTableConverter(
      Module* module);

  // Returns the `InferenceTableConverter` that was set for a previously
  // imported module with the given name, or an error if no such module has been
  // imported with type inference v2.
  absl::StatusOr<InferenceTableConverter*> GetInferenceTableConverter(
      std::string_view module_name);
  absl::StatusOr<Module*> GetBuiltinStubsModule() const;

  TypeInfoOwner& type_info_owner() { return type_info_owner_; }

  // Helper that gets the "root" type information for the module of the given
  // node. (Note that type information lives in a tree configuration where
  // parametric specializations live under the root, see TypeInfo.)
  absl::StatusOr<TypeInfo*> GetRootTypeInfoForNode(const AstNode* node);
  absl::StatusOr<const TypeInfo*> GetRootTypeInfoForNode(
      const AstNode* node) const;

  absl::StatusOr<TypeInfo*> GetRootTypeInfo();

  // The "top level bindings" for a given module are the values that get
  // resolved at module scope on import. Keeping these on the ImportData avoids
  // recomputing them.
  InterpBindings& GetOrCreateTopLevelBindings(Module* module);

  // Notes the top level bindings object for the given module.
  //
  // Precondition: bindings should not already be set for the given module, or
  // this will check-fail.
  void SetTopLevelBindings(Module* module, std::unique_ptr<InterpBindings> tlb);

  // Notes which node at the top level of the given module is currently
  // work-in-progress. "node" may be set as nullptr when done with the entire
  // module.
  void SetTypecheckWorkInProgress(Module* module, AstNode* node) {
    typecheck_wip_[module] = node;
  }

  // Retrieves which node was noted as currently work-in-progress, getter for
  // SetTypecheckWorkInProgress() above.
  AstNode* GetTypecheckWorkInProgress(Module* module) {
    return typecheck_wip_[module];
  }

  // Helpers for marking/querying whether the top-level scope for a given module
  // was completed being evaluated. That is, once the top-level bindings for a
  // module have been evaluated successfully once by the interpreter (without
  // hitting a work-in-progress indicator) those completed bindings can be
  // re-used after that without any need for re-evaluation.
  bool IsTopLevelBindingsDone(Module* module) const {
    return top_level_bindings_done_.contains(module);
  }
  void MarkTopLevelBindingsDone(Module* module) {
    top_level_bindings_done_.insert(module);
  }

  const std::filesystem::path& stdlib_path() const { return stdlib_path_; }
  absl::Span<const std::filesystem::path> additional_search_paths() {
    return additional_search_paths_;
  }

  void SetBytecodeCache(std::unique_ptr<BytecodeCacheInterface> bytecode_cache);
  BytecodeCacheInterface* bytecode_cache();

  // Helpers for finding nodes in the cluster of modules managed by this object.
  //
  // These return a NotFound error if _either_ the module (implicitly
  // identified by the filename in the span) is not found _or_ the AST node
  // identified by the given span is not found within that module.

  absl::StatusOr<const EnumDef*> FindEnumDef(const Span& span) const;
  absl::StatusOr<const StructDef*> FindStructDef(const Span& span) const;
  absl::StatusOr<const ProcDef*> FindProcDef(const Span& span) const;
  absl::StatusOr<const SumDef*> FindSumDef(const Span& span) const;
  absl::StatusOr<const AstNode*> FindNode(AstNodeKind kind,
                                          const Span& span) const;

  // Returns the set of warnings that are enabled for translation units imported
  // into this ImportData set.
  WarningKindSet enabled_warnings() const { return enabled_warnings_; }

  FileTable& file_table() { return file_table_; }
  const FileTable& file_table() const { return file_table_; }

  VirtualizableFilesystem& vfs() const { return *vfs_; }

  // Registers raw `--configured_values` entries (`key:value` or
  // `key@mod_1+...+mod_n:value`). Deduplicates identical entries and returns
  // InvalidArgumentError if conflicting values are specified for overlapping
  // scopes.
  absl::Status RegisterConfiguredValues(
      absl::Span<const std::string> configured_values);

  // Resolves the effective `key -> value` map for a given module, recording
  // that the module was loaded in this `ImportData`.
  // If `is_entry_module` is true, unscoped values apply and override `@`-scoped
  // values for the same key. If `is_entry_module` is false, ONLY `@`-scoped
  // values matching `module_name` or `module_path` apply.
  absl::flat_hash_map<std::string, std::string>
  ResolveConfiguredValuesForModule(std::string_view module_name,
                                   const std::filesystem::path& module_path,
                                   bool is_entry_module);

  // Marks `key` as used in the module identified by `module_name`.
  void NoteConfiguredValueUsed(std::string_view module_name,
                               std::string_view key);

  absl::Span<const ConfiguredValueGroup> configured_value_groups() const {
    return configured_value_groups_;
  }

  void SetDeferUnusedCheck(bool defer) { defer_unused_check_ = defer; }
  bool defer_unused_check() const { return defer_unused_check_; }

  // Returns true if `module_name` or `module_path` (normalized relative to
  // configured search paths) matches `scope_id`.
  bool ModuleMatchesScope(std::string_view scope_id,
                          std::string_view module_name,
                          const std::filesystem::path& module_path) const;

  // Merges loaded module records and used configured value group markers from
  // `other` into this `ImportData`.
  void MergeConfiguredValueUsageFrom(const ImportData& other);

 private:
  friend ImportData CreateImportData(const std::filesystem::path&,
                                     absl::Span<const std::filesystem::path>,
                                     WarningKindSet,
                                     std::unique_ptr<VirtualizableFilesystem>);

  friend std::unique_ptr<ImportData> CreateImportDataPtr(
      const std::filesystem::path&, absl::Span<const std::filesystem::path>,
      WarningKindSet);

  friend ImportData CreateImportDataForTest(
      std::unique_ptr<VirtualizableFilesystem> vfs, WarningKindSet warnings);
  friend std::unique_ptr<ImportData> CreateImportDataPtrForTest();

  ImportData(std::filesystem::path stdlib_path,
             absl::Span<const std::filesystem::path> additional_search_paths,
             WarningKindSet enabled_warnings,
             std::unique_ptr<VirtualizableFilesystem> vfs)
      : stdlib_path_(std::move(stdlib_path)),
        additional_search_paths_(std::vector<std::filesystem::path>(
            additional_search_paths.begin(), additional_search_paths.end())),
        enabled_warnings_(enabled_warnings),
        builtin_trait_deriver_(CreateBuiltinTraitDeriver()),
        vfs_(std::move(vfs)) {}

  // Attempts to find a module owned by this ImportData according to the
  // filename present in "span". Returns a NotFound error if a corresponding
  // module is not available.
  absl::StatusOr<const Module*> FindModule(const Span& span) const;

  FileTable file_table_;
  absl::flat_hash_map<ImportTokens, std::unique_ptr<ModuleInfo>> modules_;
  // Modules that were discarded after being imported. We keep them to
  // avoid use-after-free errors.
  std::vector<std::unique_ptr<ModuleInfo>> discarded_modules_;
  absl::flat_hash_map<const UseTreeEntry*, UseImportResult> use_import_results_;
  absl::flat_hash_map<std::string, ModuleInfo*> path_to_module_info_;
  absl::flat_hash_map<Module*, std::unique_ptr<InterpBindings>>
      top_level_bindings_;
  absl::flat_hash_set<Module*> top_level_bindings_done_;
  absl::flat_hash_map<Module*, AstNode*> typecheck_wip_;
  TypeInfoOwner type_info_owner_;
  const std::filesystem::path stdlib_path_;
  std::vector<std::filesystem::path> additional_search_paths_;
  WarningKindSet enabled_warnings_;
  std::unique_ptr<BytecodeCacheInterface> bytecode_cache_;

  std::function<void(const Span&, const std::filesystem::path&)>
      importer_stack_observer_;

  // See comment on AddToImporterStack() above.
  std::vector<ImportRecord> importer_stack_;

  // Cross-module state used by type inference v2.
  WarningCollector* typecheck_warnings_ = nullptr;
  std::unique_ptr<InferenceTable> inference_table_;
  absl::flat_hash_map<Module*, InferenceTableConverter*>
      module_to_inference_table_converter_;
  Module* builtin_stubs_module_ = nullptr;

  std::unique_ptr<TraitDeriver> builtin_trait_deriver_;

  std::unique_ptr<VirtualizableFilesystem> vfs_;

  std::vector<ConfiguredValueGroup> configured_value_groups_;
  absl::flat_hash_map<std::pair<std::string, std::string>, std::vector<size_t>>
      module_key_to_groups_;
  bool defer_unused_check_ = false;
};

}  // namespace xls::dslx

#endif  // XLS_DSLX_IMPORT_DATA_H_
