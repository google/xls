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
#ifndef XLS_DSLX_IR_CONVERT_CHANNEL_SCOPE_H_
#define XLS_DSLX_IR_CONVERT_CHANNEL_SCOPE_H_

#include <functional>
#include <list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/proc_id.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/ir_convert/conversion_info.h"
#include "xls/dslx/ir_convert/convert_options.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/name_uniquer.h"
#include "xls/ir/package.h"
#include "xls/ir/type.h"

namespace xls::dslx {

// Separates a channel array's name from an element's indices, as in `_x__0`.
inline constexpr std::string_view kNameAndDimsSeparator = "__";
// Separates the indices of an element of a multidimensional channel array, as
// in `_x__1_0`.
inline constexpr std::string_view kBetweenDimsSeparator = "_";

// Represents an array of channels that has been flattened by a `ChannelScope`
// so that each element has a synthetic, flattened name. The data in a
// `ChannelArray` is opaque to all but the internals of the `ChannelScope`.
class ChannelArray {
  friend class ChannelScope;

 public:
  // For logging purposes.
  std::string ToString() const { return base_channel_name_; }

  std::vector<ChannelRef> channels() const {
    std::vector<ChannelRef> channels;
    channels.reserve(flattened_names_in_order_.size());
    for (auto& name : flattened_names_in_order_) {
      std::optional<ChannelRef> channel = FindChannel(name);
      if (channel.has_value()) {
        channels.push_back(*channel);
      }
    }
    return channels;
  }

 private:
  explicit ChannelArray(std::string_view base_channel_name,
                        bool subarray = false)
      : base_channel_name_(base_channel_name), subarray_(subarray) {}

  std::string_view base_channel_name() const { return base_channel_name_; }
  bool is_subarray() const { return subarray_; }

  absl::Span<const std::string> flattened_names_in_order() const {
    return flattened_names_in_order_;
  }

  void AddChannel(std::string_view flattened_name, ChannelRef channel) {
    flattened_names_in_order_.push_back(std::string(flattened_name));
    flattened_name_to_channel_.emplace(flattened_name, channel);
  }

  std::optional<ChannelRef> FindChannel(std::string_view flattened_name) const {
    const auto it = flattened_name_to_channel_.find(flattened_name);
    if (it == flattened_name_to_channel_.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  // The base channel name is the DSLX package name plus the channel name string
  // in the DSLX source code.
  const std::string base_channel_name_;

  // Whether this array represents part of a larger N-D array, with up to N-1
  // dims fixed. In that case, it will contain some of the same channel pointers
  // that are in the `ChannelArray` object representing the overall array.
  // `ChannelArray` objects for subarrays are fabricated by a `ChannelScope` on
  // an as-needed basis, when references to them are encountered (in the form of
  // `Index` ops).
  const bool subarray_;

  // The flattened names in order of addition. The scope adds channels in
  // ascending index order, and in some situations wants to enumerate them in
  // that order.
  std::vector<std::string> flattened_names_in_order_;

  // Each element in this map represents one element of the array. The flattened
  // channel name for an element is `base_channel_name_` plus a suffix produced
  // by `ChannelScope::CreateAllArrayElementSuffixes()`, with the base name and
  // suffix separated by a double underscore.
  absl::flat_hash_map<std::string, ChannelRef> flattened_name_to_channel_;
};

using ChannelOrArray = std::variant<Channel*, ChannelArray*, ChannelInterface*>;

// An object that manages definition and access to channels used in a proc.
class ChannelScope {
 public:
  // A function optionally provided by the owner of a `ChannelScope` to look up
  // channel arrays associated with `Attr` nodes. For example, in `self.arr[0]`,
  // where `self` is an impl-style proc, there is no way for
  // `ChannelScope::GetChannelForArrayIndex` to internally know which array
  // `self.arr` refers to.
  using AttrResolver =
      std::function<absl::StatusOr<ChannelArray*>(const Attr*)>;

  static absl::StatusOr<ChannelArray*> DefaultAttrResolver(const Attr*) {
    return absl::UnimplementedError("Not implemented");
  }

  ChannelScope(PackageConversionData* conversion_info, ImportData* import_data,
               const ConvertOptions& options,
               AttrResolver attr_resolver = &DefaultAttrResolver);
  virtual ~ChannelScope() = default;

  // The owner (IR converter driving the overall procedure) should invoke this
  // with the `type_info` and `bindings` for the function, before converting
  // each function to IR. All other functions assume this has been done.
  void EnterFunctionContext(TypeInfo* type_info, ParametricEnv bindings) {
    function_context_.emplace(type_info, std::move(bindings));
  }

  // Creates the channel object, or array of channel objects, indicated by the
  // given `decl`, and returns it.
  absl::StatusOr<ChannelOrArray> DefineChannelOrArray(const ChannelDecl* decl);

  // Reserves `name` for a `set_name` call so unnamed channels never claim it,
  // and returns an error if `name` is already reserved in this scope.
  absl::Status ReserveSetName(std::string_view name, const Invocation* origin,
                              const ProcDef* proc_def);

  // Returns a unique base name for channels named after `short_name`. With
  // proc-scoped channels this is e.g. `_x`, or `_x__1` if `x` is taken. When
  // `is_reserved_name` is true, `short_name` must have been reserved via
  // `ReserveSetName`.
  absl::StatusOr<std::string> CreateUniqueBaseChannelName(
      std::string_view short_name, bool is_reserved_name = false);

  // Creates the channel named `channel_name` for a `bind`. The name is used as
  // is, so it should be made with `CreateUniqueBaseChannelName`. The payload
  // type is resolved in `member`'s own proc since the two ends may belong to
  // different procs.
  absl::StatusOr<Channel*> DefineImplicitChannel(std::string_view channel_name,
                                                 const StructMemberNode* member,
                                                 const TypeInfo* type_info);

  // Creates new IR channels and a `ChannelArray` for a bound `Source` or
  // `Sink` array `member` of the proc in the current function context.
  absl::StatusOr<ChannelArray*> DefineImplicitChannelArray(
      const StructMemberNode* member);

  // Wraps existing IR channels into a `ChannelArray` for a `Source` or `Sink`
  // array `member` without creating new ones (e.g. when bound to a member of
  // the same proc).
  absl::StatusOr<ChannelArray*> DefineChannelArray(
      const StructMemberNode* member, absl::Span<const ChannelRef> elements);

  // Creates the channel object, or array of channel objects, indicated by the
  // given parameter or proc member at the overall DSLX->IR conversion
  // boundary. Channels at the boundary have only a send or receive side. The
  // channel name comes from `name` if given (in which case it must have been
  // reserved via `ReserveSetName`), or else `param_or_member`. An array
  // element whose index suffix (e.g. `1_0`) is in `element_channel_names` gets
  // that exact channel name, but is still found by its index.
  absl::StatusOr<ChannelOrArray> DefineBoundaryChannelOrArray(
      std::variant<const Param*, const StructMemberNode*> param_or_member,
      TypeInfo* type_info,
      std::optional<ChannelConfig> channel_config = std::nullopt,
      std::optional<ChannelStrictness> strictness = std::nullopt,
      std::optional<FlowControl> flow_control = std::nullopt,
      std::optional<std::string_view> name = std::nullopt,
      const absl::flat_hash_map<std::string, std::string>&
          element_channel_names = {});

  // Associates `name_def` as an alias of the channel or array defined by the
  // given `decl` that was previously passed to `DefineChannelOrArray`. This
  // should be used, for example, when a channel is passed into `spawn` and the
  // receiving proc associates it with a local argument name.
  absl::StatusOr<ChannelOrArray> AssociateWithExistingChannelOrArray(
      const ProcId& proc_id, const NameDef* name_def, const ChannelDecl* decl);

  // Variant of `AssociateWithExistingChannelOrArray`, to be used when the
  // caller has the channel or array returned by `DefineChannelOrArray` on hand,
  // rather than the `decl` it was made from.
  absl::Status AssociateWithExistingChannelOrArray(
      const ProcId& proc_id, const NameDef* name_def,
      ChannelOrArray channel_or_array);

  // Retrieves the individual `Channel` that is referred to by the given `index`
  // operation. In order for this to succeed, `index` must meet the following
  // requirements:
  //   1. The array being indexed must have been previously defined via
  //      `DefineChannelOrArray`. Otherwise, a not-found error is returned.
  //   2. If the array being indexed is an alias, then that alias must have been
  //      associated with an existing array. Otherwise, a not-found error is
  //      returned. There is an exception for array references like
  //      `self.arr<dims>`; to resolve the `self.arr` reference to an array, the
  //      owner must have provided an `AttrResolver` to the `ChannelScope`
  //      constructor.
  //   3. The expression(s) in `index` indicating the element in the array must
  //      be constexpr evaluatable.
  // A not-found error is the guaranteed result in cases where `index` is not
  // a channel array index operation at all.
  absl::StatusOr<ChannelRef> GetChannelForArrayIndex(const ProcId& proc_id,
                                                     const Index* index);

  // Retrieves the subarray or individual `Channel` that is referred to by the
  // given `index operation. The `index` must conform to the criteria described
  // for `GetChannelForArrayIndex()`, but it may lead part way into a
  // multidimensional channel array.
  absl::StatusOr<ChannelOrArray> GetChannelOrArrayForArrayIndex(
      const ProcId& proc_id, const Index* index);

 protected:
  // TODO: davidplass - make this an abstract function in a new abstract
  // base class.
  virtual absl::StatusOr<ChannelRef> CreateChannel(
      std::string_view name, ChannelOps ops, xls::Type* type,
      std::optional<ChannelConfig> channel_config,
      bool interface_channel = false,
      std::optional<ChannelStrictness> strictness = std::nullopt,
      std::optional<FlowControl> flow_control = std::nullopt);

 private:
  // An array element whose index suffix is in `element_channel_names` gets that
  // exact channel name; the others are named after the array and the suffix.
  absl::StatusOr<ChannelOrArray> DefineChannelOrArrayInternal(
      std::string_view short_name, ChannelOps ops, xls::Type* type,
      std::optional<ChannelConfig> channel_config,
      const std::optional<std::vector<Expr*>>& dims,
      bool interface_channel = false,
      std::optional<ChannelStrictness> strictness = std::nullopt,
      std::optional<FlowControl> flow_control = std::nullopt,
      bool is_reserved_name = false,
      const absl::flat_hash_map<std::string, std::string>&
          element_channel_names = {});

  absl::Status DefineProtoChannelOrArray(
      ChannelOrArray array, dslx::ChannelTypeAnnotation* type_annot,
      xls::Type* ir_type, TypeInfo* type_info);

  // Resolves a channel annotation's payload type and converts it to IR.
  absl::StatusOr<xls::Type*> GetPayloadIrType(
      const ChannelTypeAnnotation* annot, const TypeInfo* type_info) const;

  std::string_view GetBaseNameForChannelOrArray(
      ChannelOrArray channel_or_array);

  absl::StatusOr<std::vector<std::string>> CreateAllArrayElementSuffixes(
      const std::vector<Expr*>& dims);

  absl::StatusOr<std::string> CreateBaseChannelName(
      std::string_view short_name);

  absl::StatusOr<xls::Type*> GetChannelType(const ChannelDecl* decl) const;

  absl::StatusOr<std::optional<ChannelConfig>> CreateChannelConfig(
      const ChannelDecl* decl) const;

  absl::StatusOr<ChannelOrArray> EvaluateIndex(const ProcId& proc_id,
                                               const Index* index,
                                               bool allow_subarray_reference);

  absl::StatusOr<ChannelOrArray> GetChannelArrayElement(
      const ProcId& proc_id, ChannelArray* array,
      std::string_view flattened_name_suffix, bool allow_subarray_reference);

  absl::StatusOr<ChannelArray*> GetOrDefineSubarray(
      ChannelArray* array, std::string_view subarray_name);

  absl::StatusOr<ChannelArray*> GetChannelArrayForNameRef(
      const ProcId& proc_id, const NameRef* name_ref);

  PackageConversionData* const conversion_info_;
  ImportData* const import_data_;
  const ConvertOptions& convert_options_;
  AttrResolver attr_resolver_;
  NameUniquer channel_name_uniquer_;

  // Set by the caller via `EnterContext()` before the conversion of each
  // function.
  struct FunctionContext {
    FunctionContext(TypeInfo* type_info_value, ParametricEnv bindings_value)
        : type_info(type_info_value), bindings(std::move(bindings_value)) {}

    TypeInfo* const type_info;
    ParametricEnv bindings;
  };
  std::optional<FunctionContext> function_context_;

  // Owns all arrays that are pointed to by ChannelOrArray objects dealt out by
  // this scope. A `list` is used for pointer stability.
  std::list<ChannelArray> arrays_;

  absl::flat_hash_map<const ChannelDecl*, ChannelOrArray>
      decl_to_channel_or_array_;
  absl::flat_hash_map<std::pair<ProcId, const NameDef*>, ChannelOrArray>
      name_def_to_channel_or_array_;
  absl::flat_hash_map<std::string, ChannelArray*> subarrays_;
  absl::flat_hash_map<std::string, std::pair<const Invocation*, const ProcDef*>>
      reserved_set_names_;
};

}  // namespace xls::dslx

#endif  // XLS_DSLX_IR_CONVERT_CHANNEL_SCOPE_H_
