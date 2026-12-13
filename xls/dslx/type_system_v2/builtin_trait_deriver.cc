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

#include "xls/dslx/type_system_v2/builtin_trait_deriver.h"

#include <bit>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/type_to_type_annotation.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system_v2/trait_deriver_dispatcher.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"
#include "xls/ir/bits.h"

namespace xls::dslx {
namespace {

class SpawnDeriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(Module& module,
                                                     const Trait& trait,
                                                     const StructDefBase& def,
                                                     const StructTypeBase&,
                                                     const Function&) {
    if (def.kind() != AstNodeKind::kProcDef) {
      return TypeInferenceErrorStatus(
          def.span(), /*type=*/nullptr,
          absl::Substitute("Trait `$0` is only supported on procs, but struct "
                           "`$1` attempted to derive it.",
                           trait.identifier(), def.identifier()),
          *module.file_table());
    }

    return module.Make<StatementBlock>(Span::None(), std::vector<Statement*>{},
                                       /*trailing_semi=*/true);
  }
};

class ToBitsDeriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(
      Module& module, const Trait& trait, const StructDefBase& def,
      const StructTypeBase& concrete_type, const Function& function) final {
    if (def.kind() != AstNodeKind::kStructDef) {
      return TypeInferenceErrorStatus(
          def.span(), /*type=*/nullptr,
          absl::Substitute("Trait `$0` is only supported on structs, but proc "
                           "`$1` attempted to derive it.",
                           trait.identifier(), def.identifier()),
          *module.file_table());
    }

    XLS_RET_CHECK(!function.params().empty());
    Param* self_param = function.params()[0];
    std::vector<StructMemberNode*> members = def.members();

    std::vector<Expr*> member_exprs;
    member_exprs.reserve(members.size());
    for (StructMemberNode* member : members) {
      const std::string member_name = member->name();
      Expr* self = module.Make<NameRef>(Span::None(), self_param->identifier(),
                                        self_param->name_def());
      member_exprs.push_back(
          module.Make<Attr>(Span::None(), self, member_name));
    }
    XLS_ASSIGN_OR_RETURN(
        Expr * result,
        Concat(module, absl::MakeSpan(member_exprs), concrete_type.members(),
               /*invalid_element_handler=*/
               [&](const Expr* expr, const Type& type) -> absl::Status {
                 return TypeInferenceErrorStatus(
                     def.span(), /*type=*/nullptr,
                     absl::Substitute(
                         "Derivation of `$0` for `$1` encountered element "
                         "that cannot be converted to bits: `$2` of type `$3`.",
                         trait.identifier(), def.identifier(), expr->ToString(),
                         type.ToString()),
                     *module.file_table());
               }));

    Statement* statement = module.Make<Statement>(result);
    return module.Make<StatementBlock>(Span::None(),
                                       std::vector<Statement*>{statement},
                                       /*trailing_semi=*/false);
  }

 private:
  using InvalidElementHandler =
      absl::FunctionRef<absl::Status(const Expr*, const Type&)>;

  // Generates a concatenation of all the given exprs converted to bits. Note
  // that `types` may contain either 1 element or `exprs.size()` elements,
  // depending on whether the exprs are of heterogeneous types.
  absl::StatusOr<Expr*> Concat(Module& module, absl::Span<Expr*> exprs,
                               const std::vector<std::unique_ptr<Type>>& types,
                               InvalidElementHandler invalid_element_handler) {
    XLS_RET_CHECK(types.size() == 1 || types.size() == exprs.size());
    std::optional<Expr*> result;
    for (int i = 0; i < exprs.size(); i++) {
      const std::unique_ptr<Type>& type =
          types.size() == 1 ? types[0] : types[i];
      Expr* next = exprs[i];
      Expr* next_as_bits;
      if (const auto* bits_type = dynamic_cast<const BitsType*>(type.get())) {
        if (bits_type->is_signed()) {
          XLS_ASSIGN_OR_RETURN(int64_t bit_count,
                               bits_type->size().GetAsInt64());
          next_as_bits = module.Make<Cast>(
              Span::None(), next,
              CreateUnOrSnAnnotation(module, Span::None(), /*is_signed=*/false,
                                     bit_count));
        } else {
          next_as_bits = next;
        }
      } else if (type->IsStruct()) {
        next_as_bits = module.Make<Invocation>(
            Span::None(), module.Make<Attr>(Span::None(), next, "to_bits"),
            /*args=*/std::vector<Expr*>{});
      } else if (type->IsTuple()) {
        const std::vector<std::unique_ptr<Type>>& element_types =
            type->AsTuple().members();
        XLS_ASSIGN_OR_RETURN(
            next_as_bits, ArrayOrTupleToBits<TupleIndex>(
                              module, next, element_types.size(), element_types,
                              invalid_element_handler));
      } else if (type->IsArray()) {
        std::vector<std::unique_ptr<Type>> element_types;
        XLS_ASSIGN_OR_RETURN(int64_t element_count,
                             type->AsArray().size().GetAsInt64());
        element_types.push_back(type->AsArray().element_type().CloneToUnique());
        XLS_ASSIGN_OR_RETURN(
            next_as_bits,
            ArrayOrTupleToBits<Index>(module, next, element_count,
                                      element_types, invalid_element_handler));
      } else if (type->IsEnum()) {
        XLS_ASSIGN_OR_RETURN(int bit_count,
                             type->AsEnum().GetTotalBitCount()->GetAsInt64());
        next_as_bits = module.Make<Cast>(
            Span::None(), next,
            CreateUnOrSnAnnotation(module, Span::None(), /*is_signed=*/false,
                                   bit_count));
      } else {
        return invalid_element_handler(next, *type);
      }

      if (result.has_value()) {
        result = module.Make<Binop>(Span::None(), BinopKind::kConcat, *result,
                                    next_as_bits, Span::None(), false);
      } else {
        result = next_as_bits;
      }
    }
    if (!result.has_value()) {
      return module.Make<Number>(
          Span::None(), "0", NumberKind::kOther,
          CreateUnOrSnAnnotation(module, Span::None(), /*is_signed=*/false,
                                 static_cast<int64_t>(0)));
    }
    return *result;
  }

  // Generates an expression to convert an array or tuple to bits. Note that
  // `element_types` only contains one type for an array, but it contains
  // `element_count` types for a tuple.
  template <typename IndexNodeType>
  absl::StatusOr<Expr*> ArrayOrTupleToBits(
      Module& module, Expr* container, int element_count,
      const std::vector<std::unique_ptr<Type>>& element_types,
      InvalidElementHandler invalid_element_handler) {
    XLS_RET_CHECK(element_types.size() == 1 ||
                  element_types.size() == element_count);
    std::vector<Expr*> elements;
    elements.reserve(element_count);
    for (int i = 0; i < element_count; i++) {
      elements.push_back(module.Make<IndexNodeType>(
          Span::None(), container,
          module.Make<Number>(Span::None(), absl::StrCat(i), NumberKind::kOther,
                              /*type_annotation=*/nullptr)));
    }
    return Concat(module, absl::MakeSpan(elements), element_types,
                  invalid_element_handler);
  }
};

// Builds an enum cast using the original definition, including for imported
// enums.
Cast* MakeEnumCast(Module& module, Expr* bits, const EnumDef& def) {
  TypeRef* ref = module.Make<TypeRef>(Span::None(), const_cast<EnumDef*>(&def));
  return module.Make<Cast>(Span::None(), bits,
                           module.Make<TypeRefTypeAnnotation>(
                               Span::None(), ref, std::vector<ExprOrType>{}));
}

// Reconstructs a nested struct's concrete parametrics for an associated
// function call.
absl::StatusOr<TypeRefTypeAnnotation*> MakeNestedStructRef(
    Module& module, const StructDefBase& def, const StructMemberNode& member,
    const StructType& struct_type, std::string_view trait_name) {
  const StructDef& nested = struct_type.nominal_type();
  std::vector<ExprOrType> parametrics;
  for (const ParametricBinding* binding : nested.parametric_bindings()) {
    const auto it = struct_type.nominal_type_dims_by_identifier().find(
        binding->identifier());
    if (it == struct_type.nominal_type_dims_by_identifier().end()) {
      break;
    }
    const InterpValue& value = it->second.value();
    if (value.IsBits() || value.IsEnum()) {
      XLS_ASSIGN_OR_RETURN(Bits bits, value.GetBits());
      const int64_t bit_count = bits.bit_count();
      Expr* arg = module.Make<Number>(
          Span::None(),
          InterpValue::MakeBits(value.IsSigned(), std::move(bits))
              .ToString(/*humanize=*/true),
          NumberKind::kOther,
          CreateUnOrSnAnnotation(module, Span::None(), value.IsSigned(),
                                 bit_count));
      if (std::optional<InterpValue::EnumData> data = value.GetEnumData()) {
        arg = MakeEnumCast(module, arg, *data->def);
      }
      parametrics.push_back(arg);
    } else if (value.IsTypeReference()) {
      XLS_ASSIGN_OR_RETURN(const TypeAnnotation* type_annotation,
                           value.GetTypeReference());
      XLS_ASSIGN_OR_RETURN(
          AstNode * cloned,
          CloneAst(type_annotation, &PreserveTypeDefinitionsReplacer));
      parametrics.push_back(absl::down_cast<TypeAnnotation*>(cloned));
    } else {
      return TypeInferenceErrorStatus(
          member.span(), /*type=*/nullptr,
          absl::Substitute(
              "Cannot derive `$0` for `$1`: field `$2` has type `$3` "
              "with unsupported parametric `$4`.",
              trait_name, def.identifier(), member.name(),
              struct_type.ToInlayHintString(), binding->identifier()),
          *module.file_table());
    }
  }
  return module.Make<TypeRefTypeAnnotation>(
      Span::None(),
      module.Make<TypeRef>(Span::None(), const_cast<StructDef*>(&nested)),
      std::move(parametrics), std::nullopt);
}

// Builds a struct literal using `make_member` for each field.
absl::StatusOr<StatementBlock*> MakeStructBody(
    Module& module, const Trait& trait, const StructDefBase& def,
    const StructTypeBase& concrete_type,
    absl::FunctionRef<absl::StatusOr<Expr*>(const StructMemberNode&,
                                            const Type&)>
        make_member) {
  if (def.kind() == AstNodeKind::kProcDef) {
    return TypeInferenceErrorStatus(
        def.span(), /*type=*/nullptr,
        absl::Substitute("Trait `$0` is only supported on structs, but proc "
                         "`$1` attempted to derive it.",
                         trait.identifier(), def.identifier()),
        *module.file_table());
  }

  std::vector<std::pair<std::string, Expr*>> members;
  for (int64_t i = 0; i < concrete_type.size(); i++) {
    StructMemberNode* member = def.members()[i];
    XLS_ASSIGN_OR_RETURN(Expr * value,
                         make_member(*member, concrete_type.GetMemberType(i)));
    members.push_back({member->name(), value});
  }
  // No explicit parametrics; they are inferred from the `Self` return type.
  TypeAnnotation* struct_ref = module.Make<TypeRefTypeAnnotation>(
      Span::None(),
      module.Make<TypeRef>(Span::None(), const_cast<StructDefBase*>(&def)),
      std::vector<ExprOrType>(), std::nullopt);
  Statement* statement = module.Make<Statement>(
      module.Make<StructInstance>(Span::None(), struct_ref, members));
  return module.Make<StatementBlock>(Span::None(),
                                     std::vector<Statement*>{statement},
                                     /*trailing_semi=*/false);
}

// Checks the entire field type, even when a nested struct supplies its own
// decoder. No input bit pattern may produce an invalid enum value.
absl::Status ValidateFromBitsType(Module& module, const StructDefBase& def,
                                  const StructMemberNode& member,
                                  const Type& type) {
  if (IsBitsLike(type)) {
    return absl::OkStatus();
  }
  if (type.IsArray()) {
    return ValidateFromBitsType(module, def, member,
                                type.AsArray().element_type());
  }
  if (type.IsTuple() || type.IsStruct()) {
    const std::vector<std::unique_ptr<Type>>& elements =
        type.IsTuple() ? type.AsTuple().members() : type.AsStruct().members();
    for (const std::unique_ptr<Type>& element : elements) {
      XLS_RETURN_IF_ERROR(ValidateFromBitsType(module, def, member, *element));
    }
    return absl::OkStatus();
  }
  if (type.IsEnum()) {
    const EnumType& enum_type = type.AsEnum();
    XLS_ASSIGN_OR_RETURN(int64_t width, enum_type.size().GetAsInt64());
    absl::flat_hash_set<Bits> encodings;
    for (const InterpValue& value : enum_type.members()) {
      XLS_ASSIGN_OR_RETURN(Bits bits, value.GetBits());
      encodings.insert(std::move(bits));
    }
    // Compare against 2^width without shifting by a potentially huge width.
    if (std::has_single_bit(encodings.size()) &&
        std::countr_zero(encodings.size()) == width) {
      return absl::OkStatus();
    }
    return TypeInferenceErrorStatus(
        member.span(), /*type=*/nullptr,
        absl::Substitute(
            "Cannot derive `FromBits` for `$0`: enum `$1` in field `$2` "
            "does not cover all $3-bit patterns.",
            def.identifier(), enum_type.nominal_type().identifier(),
            member.name(), width),
        *module.file_table());
  }
  return TypeInferenceErrorStatus(
      member.span(), /*type=*/nullptr,
      absl::Substitute("Cannot derive `FromBits` for `$0`: field `$1` contains "
                       "unsupported type `$2`.",
                       def.identifier(), member.name(),
                       type.ToInlayHintString()),
      *module.file_table());
}

// Consumes bits from the most significant end of `input`, in the same order
// that ToBits concatenates fields, tuple members and array elements.
absl::StatusOr<Expr*> MakeFromBits(Module& module, const StructDefBase& def,
                                   const StructMemberNode& member,
                                   const Param& input, const Type& type,
                                   int64_t& remaining) {
  if (type.IsTuple() || (type.IsArray() && !IsBitsLike(type))) {
    const bool is_tuple = type.IsTuple();
    int64_t count;
    if (is_tuple) {
      count = type.AsTuple().size();
    } else {
      XLS_ASSIGN_OR_RETURN(count, type.AsArray().size().GetAsInt64());
    }
    std::vector<Expr*> elements;
    elements.reserve(count);
    for (int64_t i = 0; i < count; ++i) {
      const Type& element_type = is_tuple ? type.AsTuple().GetMemberType(i)
                                          : type.AsArray().element_type();
      XLS_ASSIGN_OR_RETURN(
          Expr * element,
          MakeFromBits(module, def, member, input, element_type, remaining));
      elements.push_back(element);
    }
    if (is_tuple) {
      return module.Make<XlsTuple>(Span::None(), elements,
                                   /*has_trailing_comma=*/false);
    }
    return module.Make<Array>(Span::None(), elements, /*has_ellipsis=*/false);
  }

  XLS_ASSIGN_OR_RETURN(TypeDim bit_count, type.GetTotalBitCount());
  XLS_ASSIGN_OR_RETURN(int64_t width, bit_count.GetAsInt64());
  remaining -= width;
  XLS_RET_CHECK_GE(remaining, 0);
  bool is_signed = false;
  if (IsBitsLike(type)) {
    XLS_ASSIGN_OR_RETURN(is_signed, IsSigned(type));
  }
  Expr* bits =
      module.Make<NameRef>(Span::None(), input.identifier(), input.name_def());
  Expr* start = module.Make<Number>(Span::None(), absl::StrCat(remaining),
                                    NumberKind::kOther,
                                    CreateU32Annotation(module, Span::None()));
  WidthSlice* slice = module.Make<WidthSlice>(
      Span::None(), start,
      CreateUnOrSnAnnotation(module, Span::None(), is_signed, width));
  Expr* value = module.Make<Index>(Span::None(), bits, slice);
  if (type.IsEnum()) {
    return MakeEnumCast(module, value, type.AsEnum().nominal_type());
  }
  if (type.IsStruct()) {
    XLS_ASSIGN_OR_RETURN(
        TypeRefTypeAnnotation * subject,
        MakeNestedStructRef(module, def, member, type.AsStruct(), "FromBits"));
    return module.Make<Invocation>(
        member.span(),
        module.Make<ColonRef>(member.span(), subject, "from_bits"),
        std::vector<Expr*>{value});
  }
  return value;
}

class FromBitsDeriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(
      Module& module, const Trait& trait, const StructDefBase& def,
      const StructTypeBase& concrete_type, const Function& function) final {
    XLS_RET_CHECK_EQ(function.params().size(), 1);
    XLS_ASSIGN_OR_RETURN(TypeDim bit_count, concrete_type.GetTotalBitCount());
    XLS_ASSIGN_OR_RETURN(int64_t remaining, bit_count.GetAsInt64());
    return MakeStructBody(
        module, trait, def, concrete_type,
        [&](const StructMemberNode& member,
            const Type& type) -> absl::StatusOr<Expr*> {
          XLS_RETURN_IF_ERROR(ValidateFromBitsType(module, def, member, type));
          return MakeFromBits(module, def, member, *function.params()[0], type,
                              remaining);
        });
  }
};

absl::Status MissingDefaultError(Module& module, const StructDefBase& def,
                                 const StructMemberNode& member,
                                 const Type& type) {
  return TypeInferenceErrorStatus(
      member.span(), /*type=*/nullptr,
      absl::Substitute("Cannot derive `Default` for `$0`: field `$1` has "
                       "type `$2`, which does not implement `Default`.",
                       def.identifier(), member.name(),
                       type.ToInlayHintString()),
      *module.file_table());
}

// Generates the default of `type`: `default()` for structs, zero for bit types.
absl::StatusOr<Expr*> MakeDefault(Module& module, const StructDefBase& def,
                                  const StructMemberNode& member,
                                  const Type& type) {
  if (!type.HasStruct()) {
    if (type.HasEnum()) {
      return MissingDefaultError(module, def, member, type);
    }
    XLS_ASSIGN_OR_RETURN(TypeAnnotation * zero_type,
                         CreateTypeAnnotation(module, type, Span::None()));
    return module.Make<ZeroMacro>(Span::None(), zero_type);
  }
  if (type.IsArray()) {
    XLS_ASSIGN_OR_RETURN(int64_t size, type.AsArray().size().GetAsInt64());
    if (size == 0) {
      return module.Make<Array>(Span::None(), std::vector<Expr*>{},
                                /*has_ellipsis=*/false);
    }
    XLS_ASSIGN_OR_RETURN(
        Expr * element,
        MakeDefault(module, def, member, type.AsArray().element_type()));
    return module.Make<Array>(Span::None(), std::vector<Expr*>{element},
                              /*has_ellipsis=*/size > 1);
  }
  if (type.IsTuple()) {
    std::vector<Expr*> elements;
    for (int64_t i = 0; i < type.AsTuple().size(); i++) {
      XLS_ASSIGN_OR_RETURN(
          Expr * element,
          MakeDefault(module, def, member, type.AsTuple().GetMemberType(i)));
      elements.push_back(element);
    }
    return module.Make<XlsTuple>(Span::None(), elements,
                                 /*has_trailing_comma=*/false);
  }

  XLS_ASSIGN_OR_RETURN(
      TypeRefTypeAnnotation * subject,
      MakeNestedStructRef(module, def, member, type.AsStruct(), "Default"));
  return module.Make<Invocation>(
      member.span(), module.Make<ColonRef>(member.span(), subject, "default"),
      std::vector<Expr*>());
}

class DefaultDeriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(
      Module& module, const Trait& trait, const StructDefBase& def,
      const StructTypeBase& concrete_type, const Function& function) final {
    return MakeStructBody(
        module, trait, def, concrete_type,
        [&](const StructMemberNode& member, const Type& type) {
          return MakeDefault(module, def, member, type);
        });
  }
};

}  // namespace

std::unique_ptr<TraitDeriver> CreateBuiltinTraitDeriver() {
  auto result = std::make_unique<TraitDeriverDispatcher>();
  result->SetHandler("Spawn", "spawn", std::make_unique<SpawnDeriver>());
  result->SetHandler("ToBits", "to_bits", std::make_unique<ToBitsDeriver>());
  result->SetHandler("FromBits", "from_bits",
                     std::make_unique<FromBitsDeriver>());
  result->SetHandler("Default", "default", std::make_unique<DefaultDeriver>());
  return result;
}

}  // namespace xls::dslx
