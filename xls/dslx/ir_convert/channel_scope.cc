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

#include "xls/dslx/ir_convert/channel_scope.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/constexpr_evaluator.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/proc_id.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/interp_value_utils.h"
#include "xls/dslx/ir_convert/conversion_info.h"
#include "xls/dslx/ir_convert/convert_options.h"
#include "xls/dslx/ir_convert/ir_conversion_utils.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/package.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/xls_ir_interface.pb.h"

namespace xls::dslx {
namespace {

// Converts the annotation of a proc member declared as an io object, e.g.
// `Source<u32>` or `Sink<u32>[4]`, into an equivalent `ChannelTypeAnnotation`.
ChannelTypeAnnotation* IoObjectToChannelTypeAnnotation(TypeAnnotation* annot) {
  // Unlike `chan<T>[N]`, which keeps its dims inside the channel annotation,
  // an io object array is spelled as enclosing array annotations, which gives
  // the dims in indexing order.
  std::vector<Expr*> dims;
  TypeAnnotation* element = annot;
  while (auto* array_annot = dynamic_cast<ArrayTypeAnnotation*>(element)) {
    dims.push_back(array_annot->dim());
    element = array_annot->element_type();
  }
  std::reverse(dims.begin(), dims.end());

  auto* type_ref_annot = dynamic_cast<TypeRefTypeAnnotation*>(element);
  std::optional<ChannelDirection> direction;
  if (type_ref_annot != nullptr) {
    TypeDefinition def = type_ref_annot->type_ref()->type_definition();
    if (std::holds_alternative<StructDef*>(def)) {
      direction = GetBuiltinIoObjectDirection(std::get<StructDef*>(def));
    }
  }
  CHECK(direction.has_value())
      << "Type is not usable as a boundary channel: " << annot->ToString();
  return annot->owner()->Make<ChannelTypeAnnotation>(
      annot->span(), *direction,
      std::get<TypeAnnotation*>(type_ref_annot->parametrics()[0]),
      dims.empty() ? std::nullopt : std::make_optional(std::move(dims)));
}

absl::Status ChannelNameAlreadyUsedError(std::string_view name,
                                         const Invocation* origin,
                                         const ProcDef* proc_def,
                                         const FileTable& file_table) {
  return absl::InternalError(absl::StrFormat(
      "IrConversionError: %s Channel name `%s` is already used in proc `%s`.",
      origin->span().ToString(file_table), name, proc_def->identifier()));
}

}  // namespace

ChannelScope::ChannelScope(PackageConversionData* conversion_info,
                           ImportData* import_data,
                           const ConvertOptions& convert_options,
                           AttrResolver attr_resolver)
    : conversion_info_(conversion_info),
      import_data_(import_data),
      convert_options_(convert_options),
      attr_resolver_(std::move(attr_resolver)),
      channel_name_uniquer_(kNameAndDimsSeparator) {
  // Populate channel name uniquer with pre-existing channel names.
  for (Channel* channel : conversion_info_->package->channels()) {
    CHECK_OK(channel_name_uniquer_.ReserveIdentifier(channel->name()));
  }
}

absl::Status ChannelScope::ReserveSetName(std::string_view name,
                                          const Invocation* origin,
                                          const ProcDef* proc_def) {
  if (reserved_set_names_.contains(name) ||
      !channel_name_uniquer_.IsNameAvailable(name)) {
    return ChannelNameAlreadyUsedError(name, origin, proc_def,
                                       import_data_->file_table());
  }
  XLS_RETURN_IF_ERROR(channel_name_uniquer_.ReserveIdentifier(name));
  reserved_set_names_.emplace(std::string(name),
                              std::make_pair(origin, proc_def));
  return absl::OkStatus();
}

absl::StatusOr<ChannelOrArray> ChannelScope::DefineChannelOrArray(
    const ChannelDecl* decl) {
  VLOG(4) << "ChannelScope::DefineChannelOrArray: " << decl->ToString();
  XLS_RET_CHECK(function_context_.has_value());
  XLS_ASSIGN_OR_RETURN(
      InterpValue name_interp_value,
      ConstexprEvaluator::EvaluateToValue(
          import_data_, function_context_->type_info,
          /*warning_collector=*/nullptr, function_context_->bindings,
          &decl->channel_name_expr()));
  XLS_ASSIGN_OR_RETURN(std::string short_name,
                       InterpValueAsString(name_interp_value));
  if (auto it = reserved_set_names_.find(short_name);
      it != reserved_set_names_.end()) {
    const auto& [origin, proc_def] = it->second;
    return ChannelNameAlreadyUsedError(short_name, origin, proc_def,
                                       import_data_->file_table());
  }
  XLS_ASSIGN_OR_RETURN(xls::Type * type, GetChannelType(decl));
  XLS_ASSIGN_OR_RETURN(std::optional<ChannelConfig> channel_config,
                       CreateChannelConfig(decl));
  XLS_ASSIGN_OR_RETURN(
      ChannelOrArray channel_or_array,
      DefineChannelOrArrayInternal(short_name, ChannelOps::kSendReceive, type,
                                   channel_config, decl->dims(), false));
  decl_to_channel_or_array_[decl] = channel_or_array;
  return channel_or_array;
}

ChannelOrArray ToChannelOrArray(ChannelRef ref) {
  return absl::visit(
      Visitor{
          [](auto* c) -> ChannelOrArray { return c; },
      },
      ref);
}

absl::StatusOr<ChannelRef> ToChannelRef(ChannelOrArray ref) {
  return absl::visit(
      Visitor{
          [](Channel* c) -> absl::StatusOr<ChannelRef> { return c; },
          [](ChannelInterface* ci) -> absl::StatusOr<ChannelRef> { return ci; },
          [](ChannelArray* c) -> absl::StatusOr<ChannelRef> {
            return absl::InvalidArgumentError(
                "Cannot convert ChannelArray to ChannelRef");
          },
      },
      ref);
}

absl::StatusOr<std::string> ChannelScope::CreateUniqueBaseChannelName(
    std::string_view short_name, bool is_reserved_name) {
  if (convert_options_.lower_to_proc_scoped_channels) {
    // Proc-scoped channel names only need a leading underscore rather than
    // call-stack/module mangling. Reserved names skip the uniquer because
    // `ReserveSetName` already claimed them.
    if (is_reserved_name) {
      XLS_RET_CHECK(reserved_set_names_.contains(short_name));
      return absl::StrCat("_", short_name);
    }
    return absl::StrCat(
        "_", channel_name_uniquer_.GetSanitizedUniqueName(short_name));
  }
  return CreateBaseChannelName(short_name);
}

absl::StatusOr<ChannelOrArray> ChannelScope::DefineChannelOrArrayInternal(
    std::string_view short_name, ChannelOps ops, xls::Type* type,
    std::optional<ChannelConfig> channel_config,
    const std::optional<std::vector<Expr*>>& dims, bool interface_channel,
    std::optional<ChannelStrictness> strictness,
    std::optional<FlowControl> flow_control, bool is_reserved_name,
    const absl::flat_hash_map<std::string, std::string>&
        element_channel_names) {
  XLS_ASSIGN_OR_RETURN(
      std::string base_channel_name,
      CreateUniqueBaseChannelName(short_name, is_reserved_name));
  std::vector<std::string> channel_names;
  if (!dims.has_value()) {
    XLS_ASSIGN_OR_RETURN(
        ChannelRef channel_ref,
        CreateChannel(base_channel_name, ops, type, channel_config,
                      interface_channel, strictness, flow_control));
    return ToChannelOrArray(channel_ref);
  }
  ChannelArray* array = &arrays_.emplace_back(ChannelArray(base_channel_name));
  XLS_ASSIGN_OR_RETURN(std::vector<std::string> suffixes,
                       CreateAllArrayElementSuffixes(*dims));
  for (const std::string& suffix : suffixes) {
    std::string key =
        absl::StrCat(base_channel_name, kNameAndDimsSeparator, suffix);
    auto it = element_channel_names.find(suffix);
    XLS_ASSIGN_OR_RETURN(
        ChannelRef channel,
        CreateChannel(it != element_channel_names.end() ? it->second : key, ops,
                      type, channel_config, interface_channel, strictness,
                      flow_control));
    array->AddChannel(key, channel);
  }
  return array;
}

absl::StatusOr<Channel*> ChannelScope::DefineImplicitChannel(
    std::string_view channel_name, const StructMemberNode* member,
    const TypeInfo* type_info) {
  XLS_RET_CHECK(function_context_.has_value());
  VLOG(4) << "ChannelScope::DefineImplicitChannel: " << channel_name;
  XLS_ASSIGN_OR_RETURN(
      xls::Type * ir_type,
      GetPayloadIrType(IoObjectToChannelTypeAnnotation(member->type()),
                       type_info));
  XLS_ASSIGN_OR_RETURN(
      ChannelRef channel,
      CreateChannel(channel_name, ChannelOps::kSendReceive, ir_type,
                    /*channel_config=*/std::nullopt));
  XLS_RET_CHECK(std::holds_alternative<Channel*>(channel));
  return std::get<Channel*>(channel);
}

absl::StatusOr<ChannelArray*> ChannelScope::DefineImplicitChannelArray(
    const StructMemberNode* member) {
  XLS_RET_CHECK(function_context_.has_value());
  VLOG(4) << "ChannelScope::DefineImplicitChannelArray: " << member->name();
  ChannelTypeAnnotation* annot =
      IoObjectToChannelTypeAnnotation(member->type());
  XLS_RET_CHECK(annot->dims().has_value());
  XLS_ASSIGN_OR_RETURN(xls::Type * ir_type,
                       GetPayloadIrType(annot, function_context_->type_info));
  XLS_ASSIGN_OR_RETURN(ChannelOrArray array,
                       DefineChannelOrArrayInternal(
                           member->name(), ChannelOps::kSendReceive, ir_type,
                           /*channel_config=*/std::nullopt, annot->dims()));
  XLS_RET_CHECK(std::holds_alternative<ChannelArray*>(array));
  return std::get<ChannelArray*>(array);
}

absl::StatusOr<ChannelArray*> ChannelScope::DefineChannelArray(
    const StructMemberNode* member, absl::Span<const ChannelRef> elements) {
  XLS_RET_CHECK(function_context_.has_value());
  VLOG(4) << "ChannelScope::DefineChannelArray: " << member->name();
  ChannelTypeAnnotation* annot =
      IoObjectToChannelTypeAnnotation(member->type());
  XLS_RET_CHECK(annot->dims().has_value());
  XLS_ASSIGN_OR_RETURN(std::string base_channel_name,
                       CreateUniqueBaseChannelName(member->name()));
  ChannelArray* array = &arrays_.emplace_back(ChannelArray(base_channel_name));
  XLS_ASSIGN_OR_RETURN(std::vector<std::string> suffixes,
                       CreateAllArrayElementSuffixes(*annot->dims()));
  XLS_RET_CHECK_EQ(suffixes.size(), elements.size());
  for (size_t i = 0; i < suffixes.size(); ++i) {
    std::string channel_name =
        absl::StrCat(base_channel_name, kNameAndDimsSeparator, suffixes[i]);
    array->AddChannel(channel_name, elements[i]);
  }
  return array;
}

absl::StatusOr<ChannelOrArray> ChannelScope::DefineBoundaryChannelOrArray(
    std::variant<const Param*, const StructMemberNode*> param_or_member,
    TypeInfo* type_info, std::optional<ChannelConfig> channel_config,
    std::optional<ChannelStrictness> strictness,
    std::optional<FlowControl> flow_control,
    std::optional<std::string_view> name,
    const absl::flat_hash_map<std::string, std::string>&
        element_channel_names) {
  XLS_RET_CHECK(function_context_.has_value());
  std::string_view short_name;
  ChannelTypeAnnotation* type_annot = nullptr;
  if (std::holds_alternative<const Param*>(param_or_member)) {
    const Param* param = std::get<const Param*>(param_or_member);
    VLOG(4) << "ChannelScope::DefineBoundaryChannelOrArray: "
            << param->ToString();
    type_annot = dynamic_cast<ChannelTypeAnnotation*>(param->type_annotation());
    XLS_RET_CHECK(type_annot != nullptr);
    short_name = param->identifier();
  } else {
    const StructMemberNode* member =
        std::get<const StructMemberNode*>(param_or_member);
    VLOG(4) << "ChannelScope::DefineBoundaryChannelOrArray: "
            << member->ToString();
    short_name = member->name();
    type_annot = IoObjectToChannelTypeAnnotation(member->type());
  }
  if (name.has_value()) {
    short_name = *name;
  }
  XLS_ASSIGN_OR_RETURN(xls::Type * ir_type,
                       GetPayloadIrType(type_annot, type_info));
  ChannelOps op = type_annot->direction() == ChannelDirection::kIn
                      ? ChannelOps::kReceiveOnly
                      : ChannelOps::kSendOnly;
  XLS_ASSIGN_OR_RETURN(
      ChannelOrArray channel_or_array,
      DefineChannelOrArrayInternal(
          short_name, op, ir_type, channel_config, type_annot->dims(),
          /*interface_channel=*/true, strictness, flow_control,
          /*is_reserved_name=*/name.has_value(), element_channel_names));
  XLS_RETURN_IF_ERROR(DefineProtoChannelOrArray(channel_or_array, type_annot,
                                                ir_type, type_info));
  return channel_or_array;
}

absl::StatusOr<xls::Type*> ChannelScope::GetPayloadIrType(
    const ChannelTypeAnnotation* annot, const TypeInfo* type_info) const {
  std::optional<Type*> type = type_info->GetItem(annot->payload());
  XLS_RET_CHECK(type.has_value())
      << "No type for channel payload: " << annot->payload()->ToString();
  return TypeToIr(conversion_info_->package.get(), **type,
                  function_context_->bindings);
}

std::string_view GetChannelName(ChannelOrArray channel_or_array) {
  return absl::visit(
      Visitor{
          [](Channel* c) { return c->name(); },
          [](ChannelInterface* ci) { return ci->name(); },
          [](ChannelArray* ca) { return std::string_view("unknown"); },
      },
      channel_or_array);
}

absl::Status ChannelScope::DefineProtoChannelOrArray(
    ChannelOrArray channel_or_array, dslx::ChannelTypeAnnotation* type_annot,
    xls::Type* ir_type, TypeInfo* type_info) {
  if (std::holds_alternative<ChannelArray*>(channel_or_array)) {
    auto* array = std::get<ChannelArray*>(channel_or_array);
    for (const std::string& name : array->flattened_names_in_order()) {
      std::optional<ChannelRef> channel_ref = array->FindChannel(name);
      XLS_RET_CHECK(channel_ref.has_value());
      XLS_RETURN_IF_ERROR(DefineProtoChannelOrArray(
          ToChannelOrArray(*channel_ref), type_annot, ir_type, type_info));
    }
    return absl::OkStatus();
  }
  std::string_view channel_name = GetChannelName(channel_or_array);
  PackageInterfaceProto::Channel* proto_chan =
      conversion_info_->interface.add_channels();
  *proto_chan->mutable_name() = channel_name;
  *proto_chan->mutable_type() = ir_type->ToProto();
  // Channels at the boundary only have one direction, with the other direction
  // being used externally to the DSLX code.
  proto_chan->set_direction(type_annot->direction() == ChannelDirection::kIn
                                ? PackageInterfaceProto::Channel::IN
                                : PackageInterfaceProto::Channel::OUT);
  XLS_ASSIGN_OR_RETURN(std::optional<std::string> first_sv_type,
                       type_info->FindSvType(type_annot->payload()));
  if (first_sv_type) {
    *proto_chan->mutable_sv_type() = *first_sv_type;
  }
  return absl::OkStatus();
}

absl::StatusOr<ChannelOrArray>
ChannelScope::AssociateWithExistingChannelOrArray(const ProcId& proc_id,
                                                  const NameDef* name_def,
                                                  const ChannelDecl* decl) {
  VLOG(4) << "ChannelScope::AssociateWithExistingChannelOrArray : "
          << name_def->ToString() << " -> " << decl->ToString();
  if (!decl_to_channel_or_array_.contains(decl)) {
    return absl::NotFoundError(absl::StrCat(
        "Decl is not associated with a channel or array: ", decl->ToString()));
  }
  ChannelOrArray channel_or_array = decl_to_channel_or_array_.at(decl);
  XLS_RETURN_IF_ERROR(
      AssociateWithExistingChannelOrArray(proc_id, name_def, channel_or_array));
  return channel_or_array;
}

absl::Status ChannelScope::AssociateWithExistingChannelOrArray(
    const ProcId& proc_id, const NameDef* name_def,
    ChannelOrArray channel_or_array) {
  VLOG(4) << "ChannelScope::AssociateWithExistingChannelOrArray : "
          << name_def->ToString() << " -> "
          << GetBaseNameForChannelOrArray(channel_or_array) << " (array: "
          << std::holds_alternative<ChannelArray*>(channel_or_array) << ")";
  name_def_to_channel_or_array_[std::make_pair(proc_id, name_def)] =
      channel_or_array;
  return absl::OkStatus();
}

absl::StatusOr<ChannelRef> ChannelScope::GetChannelForArrayIndex(
    const ProcId& proc_id, const Index* index) {
  XLS_ASSIGN_OR_RETURN(
      ChannelOrArray result,
      EvaluateIndex(proc_id, index, /*allow_subarray_reference=*/false));
  // Only works for Channel or ChannelInterface
  return ToChannelRef(result);
}

absl::StatusOr<ChannelOrArray> ChannelScope::GetChannelOrArrayForArrayIndex(
    const ProcId& proc_id, const Index* index) {
  return EvaluateIndex(proc_id, index, /*allow_subarray_reference=*/true);
}

absl::StatusOr<ChannelOrArray> ChannelScope::EvaluateIndex(
    const ProcId& proc_id, const Index* index, bool allow_subarray_reference) {
  VLOG(4) << "ChannelScope::GetChannelForArrayIndex : " << index->ToString();
  XLS_RET_CHECK(function_context_.has_value());
  std::string suffix;
  for (;;) {
    if (!std::holds_alternative<Expr*>(index->rhs())) {
      return absl::UnimplementedError(
          "Channel array elements must be accessed with a constexpr index.");
    }
    XLS_ASSIGN_OR_RETURN(
        InterpValue dim_interp_value,
        ConstexprEvaluator::EvaluateToValue(
            import_data_, function_context_->type_info,
            /*warning_collector=*/nullptr, function_context_->bindings,
            std::get<Expr*>(index->rhs())));
    XLS_ASSIGN_OR_RETURN(int64_t dim_value,
                         dim_interp_value.GetBitValueUnsigned());
    suffix = suffix.empty()
                 ? absl::StrCat(dim_value)
                 : absl::StrCat(dim_value, kBetweenDimsSeparator, suffix);

    if (const NameRef* name_ref = dynamic_cast<NameRef*>(index->lhs());
        name_ref) {
      XLS_ASSIGN_OR_RETURN(ChannelArray * array,
                           GetChannelArrayForNameRef(proc_id, name_ref));
      return GetChannelArrayElement(proc_id, array, suffix,
                                    allow_subarray_reference);
    }

    if (const Attr* attr = dynamic_cast<Attr*>(index->lhs()); attr) {
      XLS_ASSIGN_OR_RETURN(ChannelArray * array, attr_resolver_(attr));
      return GetChannelArrayElement(proc_id, array, suffix,
                                    allow_subarray_reference);
    }

    Index* new_index = dynamic_cast<Index*>(index->lhs());
    if (!new_index) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected Index or NameRef as left-hand side of: ",
                       index->ToString()));
    }
    index = new_index;
  }
}

absl::StatusOr<ChannelArray*> ChannelScope::GetChannelArrayForNameRef(
    const ProcId& proc_id, const NameRef* name_ref) {
  const auto* name_def = std::get<const NameDef*>(name_ref->name_def());
  const auto it =
      name_def_to_channel_or_array_.find(std::make_pair(proc_id, name_def));
  if (it == name_def_to_channel_or_array_.end()) {
    return absl::NotFoundError(
        absl::StrCat("Not a channel or channel array: ", name_def->ToString()));
  }
  ChannelOrArray channel_or_array = it->second;
  if (!std::holds_alternative<ChannelArray*>(channel_or_array)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Attempted to index into an individual channel "
                     "instead of an array: ",
                     std::get<Channel*>(channel_or_array)->name()));
  }
  return std::get<ChannelArray*>(channel_or_array);
}

std::string_view ChannelScope::GetBaseNameForChannelOrArray(
    ChannelOrArray channel_or_array) {
  return absl::visit(
      Visitor{[](Channel* channel) { return channel->name(); },
              [](ChannelArray* array) -> std::string_view {
                return array->base_channel_name();
              },
              [](ChannelInterface* channel) { return channel->name(); }},
      channel_or_array);
}

absl::StatusOr<std::vector<std::string>>
ChannelScope::CreateAllArrayElementSuffixes(const std::vector<Expr*>& dims) {
  std::vector<std::string> strings;
  // Note: dims are in the opposite of indexing order, and here we want to use
  // them to produce index strings in indexing order, hence the backwards loop.
  for (int64_t i = dims.size() - 1; i >= 0; --i) {
    Expr* dim = dims[i];
    XLS_ASSIGN_OR_RETURN(
        InterpValue dim_interp_value,
        ConstexprEvaluator::EvaluateToValue(
            import_data_, function_context_->type_info,
            /*warning_collector=*/nullptr, function_context_->bindings, dim));
    XLS_ASSIGN_OR_RETURN(int64_t dim_value,
                         dim_interp_value.GetBitValueUnsigned());
    std::vector<std::string> new_strings;
    new_strings.reserve(dim_value * strings.size());
    for (int64_t element_index = 0; element_index < dim_value;
         element_index++) {
      if (strings.empty()) {
        new_strings.push_back(absl::StrCat(element_index));
        continue;
      }
      for (const std::string& next : strings) {
        new_strings.push_back(
            absl::StrCat(next, kBetweenDimsSeparator, element_index));
      }
    }
    strings = std::move(new_strings);
  }
  return strings;
}

absl::StatusOr<std::string> ChannelScope::CreateBaseChannelName(
    std::string_view short_name) {
  return channel_name_uniquer_.GetSanitizedUniqueName(absl::StrCat(
      conversion_info_->package->name(), kNameAndDimsSeparator, short_name));
}

absl::StatusOr<xls::Type*> ChannelScope::GetChannelType(
    const ChannelDecl* decl) const {
  std::optional<Type*> type =
      function_context_->type_info->GetItem(decl->type());
  XLS_RET_CHECK(type.has_value());
  return TypeToIr(conversion_info_->package.get(), **type,
                  function_context_->bindings);
}

absl::StatusOr<std::optional<ChannelConfig>> ChannelScope::CreateChannelConfig(
    const ChannelDecl* decl) const {
  if (decl->channel_config().has_value()) {
    XLS_RET_CHECK(!decl->fifo_depth().has_value())
        << "Cannot specify both fifo_depth and channel_config.";
    return decl->channel_config();
  }

  std::optional<int64_t> fifo_depth;
  if (decl->fifo_depth().has_value()) {
    // Note: warning collect is nullptr since all warnings should have been
    // flagged in typechecking.
    XLS_ASSIGN_OR_RETURN(
        InterpValue iv,
        ConstexprEvaluator::EvaluateToValue(
            import_data_, function_context_->type_info,
            /*warning_collector=*/nullptr, function_context_->bindings,
            decl->fifo_depth().value()));
    XLS_ASSIGN_OR_RETURN(Value fifo_depth_value, iv.ConvertToIr());
    if (!fifo_depth_value.IsBits()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Expected fifo depth to be bits type, got %s.",
                          fifo_depth_value.ToHumanString()));
    }
    XLS_ASSIGN_OR_RETURN(fifo_depth, fifo_depth_value.bits().ToInt64());
    // We choose bypass=true FIFOs by default and register push outputs (ready).
    // The idea is to avoid combo loops introduced by pop->push ready
    // combinational paths. For depth zero FIFOs, we do not register push
    // outputs as for now we think of these FIFOs as direct connections.
    // TODO: google/xls#1391 - we should have a better way to specify fifo
    // configuration.
    return ChannelConfig().WithFifoConfig(FifoConfig(
        /*depth=*/*fifo_depth,
        /*bypass=*/true,
        /*register_push_outputs=*/*fifo_depth != 0,
        /*register_pop_outputs=*/false));
  }

  return ChannelConfig().WithFifoConfig(convert_options_.default_fifo_config);
}

absl::StatusOr<ChannelRef> ChannelScope::CreateChannel(
    std::string_view name, ChannelOps ops, xls::Type* type,
    std::optional<ChannelConfig> channel_config, bool interface_channel,
    std::optional<ChannelStrictness> strictness,
    std::optional<FlowControl> flow_control) {
  if (channel_config.has_value()) {
    return conversion_info_->package->CreateStreamingChannel(
        name, ops, type,
        /*initial_values=*/{},
        /*channel_config=*/*channel_config);
  }
  return conversion_info_->package->CreateStreamingChannel(
      name, ops, type, /*initial_values=*/{},
      /*channel_config=*/ChannelConfig(),
      flow_control.has_value() ? *flow_control : kDefaultChannelFlowControl,
      strictness.has_value() ? *strictness : kDefaultChannelStrictness);
}

absl::StatusOr<ChannelOrArray> ChannelScope::GetChannelArrayElement(
    const ProcId& proc_id, ChannelArray* array,
    std::string_view flattened_name_suffix, bool allow_subarray_reference) {
  std::string flattened_channel_name = absl::StrCat(
      array->base_channel_name(),
      array->is_subarray() ? kBetweenDimsSeparator : kNameAndDimsSeparator,
      flattened_name_suffix);
  std::optional<ChannelRef> channel_ref =
      array->FindChannel(flattened_channel_name);
  if (channel_ref.has_value()) {
    VLOG(4) << "Found channel array element: " << ChannelRefName(*channel_ref);
    return ToChannelOrArray(*channel_ref);
  }
  if (allow_subarray_reference) {
    return GetOrDefineSubarray(array, flattened_channel_name);
  }
  return absl::NotFoundError(absl::StrCat(
      "No array element with flattened name: ", flattened_channel_name));
}

absl::StatusOr<ChannelArray*> ChannelScope::GetOrDefineSubarray(
    ChannelArray* array, std::string_view subarray_name) {
  const auto it = subarrays_.find(subarray_name);
  if (it != subarrays_.end()) {
    VLOG(5) << "Found subarray " << subarray_name;
    return it->second;
  }
  ChannelArray* subarray =
      &arrays_.emplace_back(ChannelArray(subarray_name, /*subarray=*/true));
  subarrays_.emplace_hint(it, subarray_name, subarray);
  std::string subarray_prefix =
      absl::StrCat(subarray_name, kBetweenDimsSeparator);
  VLOG(5) << "Searching for subarray elements with prefix " << subarray_prefix;
  for (const std::string& name : array->flattened_names_in_order()) {
    if (absl::StartsWith(name, subarray_prefix)) {
      // Elements are found by position, which can differ from the channel name
      // when the channel was named by `set_name`.
      subarray->AddChannel(name, *array->FindChannel(name));
    }
  }
  // If type checking has been done right etc., there should never be a request
  // for a subarray prefix that matches zero channels, even when compiling
  // erroneous DSLX code.
  XLS_RET_CHECK(!subarray->flattened_names_in_order().empty());
  VLOG(5) << "Defined subarray " << subarray_name << " with "
          << subarray->flattened_names_in_order().size() << " elements.";
  return subarray;
}

}  // namespace xls::dslx
