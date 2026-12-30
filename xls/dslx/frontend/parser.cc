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

#include "xls/dslx/frontend/parser.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/bind_front.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_builder.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/bindings.h"
#include "xls/dslx/frontend/builtins_metadata.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/proc.h"
#include "xls/dslx/frontend/scanner.h"
#include "xls/dslx/frontend/scanner_keywords.inc"
#include "xls/dslx/frontend/tabulate_utils.h"
#include "xls/dslx/frontend/token.h"
#include "xls/dslx/status_payload_utils.h"
#include "xls/ir/channel.h"
#include "xls/ir/code_template.h"
#include "xls/ir/foreign_function.h"
#include "xls/ir/foreign_function_data.pb.h"
#include "xls/ir/format_preference.h"
#include "xls/ir/format_strings.h"
#include "xls/ir/name_uniquer.h"

namespace xls::dslx {

namespace {

constexpr std::string_view kSelfOutsideImplError =
    "Type `Self` cannot be used outside of a `trait` or `impl`";
constexpr std::string_view kSelfMemberOutsideImplError =
    "Cannot reference a member of `Self` outside of a `struct`, `proc`, or "
    "`impl` context.";
constexpr std::string_view kConstAssertIdentifier = "const_assert!";
constexpr std::string_view kAssertFmtMacroIdentifier = "assert_fmt!";
constexpr std::string_view kSpawnIdentifier = "spawn";

bool IsLabeledAssertionBuiltin(std::string_view name) {
  return name == "assert!" || name == "fail!";
}

absl::StatusOr<std::vector<ExprOrType>> CloneParametrics(
    absl::Span<const ExprOrType> eots) {
  std::vector<ExprOrType> results;
  results.reserve(eots.size());
  for (const ExprOrType& eot : eots) {
    XLS_RETURN_IF_ERROR(
        absl::visit(Visitor{
                        [&](Expr* n) -> absl::Status {
                          XLS_ASSIGN_OR_RETURN(auto* cloned, CloneNode(n));
                          results.push_back(cloned);
                          return absl::OkStatus();
                        },
                        [&](TypeAnnotation* n) -> absl::Status {
                          XLS_ASSIGN_OR_RETURN(auto* cloned, CloneNode(n));
                          results.push_back(cloned);
                          return absl::OkStatus();
                        },
                    },
                    eot));
  }
  return results;
}

absl::Status MakeModuleTopCollisionError(const FileTable& file_table,
                                         std::string_view module_name,
                                         std::string_view member_name,
                                         const Span& existing_span,
                                         const AstNode* existing_node,
                                         const Span& new_span,
                                         const AstNode* new_node) {
  return ParseErrorStatus(
      new_span,
      absl::StrFormat("Module `%s` already contains a member named `%s` @ %s",
                      module_name, member_name,
                      existing_span.ToString(file_table)),
      file_table);
}

ColonRef::Subject CloneSubject(Module* module,
                               const ColonRef::Subject subject) {
  return absl::visit(
      Visitor{
          [&](NameRef* name_ref) -> ColonRef::Subject {
            return module->Make<NameRef>(
                name_ref->span(), name_ref->identifier(), name_ref->name_def());
          },
          [&](ColonRef* colon_ref) -> ColonRef::Subject {
            ColonRef::Subject clone_subject =
                CloneSubject(module, colon_ref->subject());
            return module->Make<ColonRef>(colon_ref->span(), clone_subject,
                                          colon_ref->attr());
          },
          [&](auto* type_annotation) -> ColonRef::Subject {
            return type_annotation;
          },
      },
      subject);
}

bool HasChannelElement(const TypeAnnotation* type) {
  if (const auto* array_type = dynamic_cast<const ArrayTypeAnnotation*>(type);
      array_type != nullptr) {
    return HasChannelElement(array_type->element_type());
  }
  if (const auto* channel_type =
          dynamic_cast<const ChannelTypeAnnotation*>(type);
      channel_type != nullptr) {
    return true;
  }
  if (const auto* tuple_type = dynamic_cast<const TupleTypeAnnotation*>(type);
      tuple_type != nullptr) {
    for (const auto* sub_type : tuple_type->members()) {
      if (HasChannelElement(sub_type)) {
        return true;
      }
    }
  }

  return false;
}

template <typename K, typename V>
std::vector<K> MapKeysSorted(const absl::flat_hash_map<K, V>& m) {
  std::vector<K> keys;
  keys.reserve(m.size());
  for (const auto& [k, v] : m) {
    keys.push_back(k);
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

absl::StatusOr<TypeDefinition> BoundNodeToTypeDefinition(BoundNode bn) {
  // clang-format off
  if (auto* e = TryGet<TypeAlias*>(bn)) { return TypeDefinition(e); }
  if (auto* e = TryGet<StructDef*>(bn)) { return TypeDefinition(e); }
  if (auto* e = TryGet<ProcDef*>(bn)) { return TypeDefinition(e); }
  if (auto* e = TryGet<EnumDef*>(bn)) { return TypeDefinition(e); }
  if (auto* e = TryGet<SumDef*>(bn)) { return TypeDefinition(e); }
  if (auto* e = TryGet<UseTreeEntry*>(bn)) { return TypeDefinition(e); }
  // clang-format on

  return absl::InvalidArgumentError("Could not convert to type definition: " +
                                    ToAstNode(bn)->ToString());
}

bool IsComparisonBinopKind(const Expr* e) {
  auto* binop = dynamic_cast<const Binop*>(e);
  if (binop == nullptr) {
    return false;
  }
  return GetBinopComparisonKinds().contains(binop->binop_kind());
}

ExprRestrictions MakeRestrictions(
    const std::vector<ExprRestriction>& restrictions) {
  uint64_t value = 0;
  for (ExprRestriction restriction : restrictions) {
    value |= static_cast<uint64_t>(restriction);
  }
  return ExprRestrictions(value);
}

bool IsExprRestrictionEnabled(ExprRestrictions restrictions,
                              ExprRestriction target) {
  uint64_t target_u64 = static_cast<uint64_t>(target);
  CHECK_NE(target_u64, 0);

  // All restriction values should be a pow2.
  CHECK_EQ(target_u64 & (target_u64 - 1), 0);

  return (static_cast<uint64_t>(restrictions) & target_u64) != 0;
}

bool AllowsBracedStructLiteral(ExprRestrictions restrictions) {
  return !IsExprRestrictionEnabled(restrictions,
                                   ExprRestriction::kNoStructLiteral) &&
         !IsExprRestrictionEnabled(restrictions,
                                   ExprRestriction::kMatchSubject);
}

std::string ExprRestrictionsToString(ExprRestrictions restrictions) {
  if (restrictions == kNoRestrictions) {
    return "none";
  }
  std::vector<std::string_view> names;
  if (IsExprRestrictionEnabled(restrictions,
                               ExprRestriction::kNoStructLiteral)) {
    names.push_back("no-struct-literal");
  }
  if (IsExprRestrictionEnabled(restrictions, ExprRestriction::kNoConst)) {
    names.push_back("no-const");
  }
  if (IsExprRestrictionEnabled(restrictions, ExprRestriction::kMatchSubject)) {
    names.push_back("match-subject");
  }
  return absl::StrCat("{", absl::StrJoin(names, ", "), "}");
}

absl::StatusOr<AttributeKind> ParseAttributeKind(Token token,
                                                 const FileTable& file_table) {
  static const auto* map = new absl::flat_hash_map<std::string, AttributeKind>{
      {"cfg", AttributeKind::kCfg},
      {"derive", AttributeKind::kDerive},
      {"dslx_format_disable", AttributeKind::kDslxFormatDisable},
      {"extern_verilog", AttributeKind::kExternVerilog},
      {"sv_type", AttributeKind::kSvType},
      {"test", AttributeKind::kTest},
      {"test_proc", AttributeKind::kTestProc},
      {"quickcheck", AttributeKind::kQuickcheck},
      {"fuzz_test", AttributeKind::kFuzzTest},
      {"fuzz_domain", AttributeKind::kFuzzDomain},
      {"channel_strictness", AttributeKind::kChannelStrictness},
      {"channel_flow_control", AttributeKind::kChannelFlowControl},
      {"tabulate", AttributeKind::kTabulate},
  };

  const auto it = map->find(token.GetStringValue());
  if (it == map->end()) {
    return ParseErrorStatus(
        token.span(),
        absl::Substitute("Unknown attribute: '$0'", token.GetStringValue()),
        file_table);
  }
  return it->second;
}

ColonRef::Subject ConvertToTvtaIfGeneric(ColonRef::Subject subject) {
  if (!std::holds_alternative<NameRef*>(subject)) {
    return subject;
  }
  auto* name_ref = std::get<NameRef*>(subject);
  if (!std::holds_alternative<const NameDef*>(name_ref->name_def())) {
    return subject;
  }
  const auto* name_def = std::get<const NameDef*>(name_ref->name_def());
  if (name_def->definer() == nullptr ||
      dynamic_cast<const GenericTypeAnnotation*>(name_def->definer()) ==
          nullptr) {
    return subject;
  }
  return name_ref->owner()->Make<TypeVariableTypeAnnotation>(
      name_ref, /*internal=*/false);
}

void LoadParametricBindings(const StructDefBase& struct_or_proc,
                            Bindings& bindings) {
  for (const ParametricBinding* binding :
       struct_or_proc.parametric_bindings()) {
    bindings.AddParametricBinding(binding->name_def());
  }
}

}  // namespace

absl::StatusOr<BuiltinType> Parser::TokenToBuiltinType(const Token& tok) {
  return BuiltinTypeFromString(*tok.GetValue());
}

absl::Status Parser::ParseErrorStatus(const Span& span,
                                      std::string_view message) const {
  return xls::dslx::ParseErrorStatus(span, message, file_table());
}

absl::StatusOr<Function*> Parser::ParseFunction(
    const Pos& start_pos, bool is_public, Bindings& bindings,
    absl::flat_hash_map<std::string, Function*>* name_to_fn) {
  XLS_ASSIGN_OR_RETURN(Function * f,
                       ParseFunctionInternal(start_pos, is_public, bindings));
  if (name_to_fn == nullptr) {
    return f;
  }
  auto [item, inserted] = name_to_fn->insert({f->identifier(), f});
  if (!inserted) {
    return ParseErrorStatus(
        f->name_def()->span(),
        absl::StrFormat("Function '%s' is defined in this module multiple "
                        "times; previously @ %s'",
                        f->identifier(),
                        item->second->span().ToString(file_table())));
  }
  XLS_RETURN_IF_ERROR(VerifyParentage(f));
  return f;
}

// Lambda syntax: | <PARAM>[: <TYPE>], ... | [-> <RETURN_TYPE>] { <BODY> }
absl::StatusOr<Lambda*> Parser::ParseLambda(Bindings& bindings) {
  Pos start_pos = GetPos();
  VLOG(5) << "ParseLambda @ " << start_pos;
  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  std::vector<ParametricBinding*> parametrics;
  const auto& missing_annotation_generator =
      [&](const Span& span) -> absl::StatusOr<TypeAnnotation*> {
    // For lambdas, we allow an implicit type annotation. Treat this as a new
    // generic type and create a name_def to use to reference it. This must be
    // added as a parametric binding to the function. For example:
    //
    //   | i | { 2 * i }
    //
    // results in a function like:
    //
    //   fn<T0: type, T1: type>(i: T0) -> T1 {
    //       2 * i
    //   }
    TypeAnnotation* gta = module_->Make<GenericTypeAnnotation>(span);
    NameDef* generic_name_def = module_->Make<NameDef>(
        span,
        absl::Substitute("lambda_param_type_$0_at_$1", parametrics.size(),
                         span.ToString(file_table())),
        /*definer=*/gta);
    parametrics.push_back(
        module_->Make<ParametricBinding>(generic_name_def, gta, std::nullopt));
    NameRef* generic_name_ref = module_->Make<NameRef>(
        span, generic_name_def->identifier(), generic_name_def);
    return module_->Make<TypeVariableTypeAnnotation>(generic_name_ref,
                                                     /*internal=*/true);
  };
  Bindings lambda_bindings(&bindings);
  lambda_bindings.NoteFunctionScoped();
  std::vector<Param*> params;
  if (peek->kind() == TokenKind::kBar) {
    XLS_ASSIGN_OR_RETURN(
        params,
        ParseParamsInternal(lambda_bindings, TokenKind::kBar, TokenKind::kBar,
                            missing_annotation_generator));
  } else {
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kDoubleBar));
  }

  XLS_ASSIGN_OR_RETURN(bool dropped_arrow, TryDropToken(TokenKind::kArrow));
  TypeAnnotation* return_type = nullptr;
  bool has_return_type = true;
  if (dropped_arrow) {
    XLS_ASSIGN_OR_RETURN(return_type, ParseTypeAnnotation(lambda_bindings));
  } else {
    has_return_type = false;
    XLS_ASSIGN_OR_RETURN(
        return_type, missing_annotation_generator(Span(start_pos, GetPos())));
  }

  XLS_ASSIGN_OR_RETURN(bool peek_is_brace, PeekTokenIs(TokenKind::kOBrace));
  if (!peek_is_brace && has_return_type) {
    return ParseErrorStatus(
        return_type->span(),
        "Lambda with explicit return type must use braces on block body.");
  }

  XLS_ASSIGN_OR_RETURN(StatementBlock * body,
                       ParseBlockExpression(lambda_bindings, peek_is_brace));
  Span sp = Span(start_pos, GetPos());
  NameDef* fn_name_def =
      module_->Make<NameDef>(sp, std::string(Lambda::kCallLambdaFn), nullptr);
  Function* fn =
      module_->Make<Function>(sp, fn_name_def, parametrics, params, return_type,
                              body, FunctionTag::kNormal,
                              /*is_public=*/false, /*is_stub=*/false);
  fn_name_def->set_definer(fn);

  return module_->Make<Lambda>(sp, fn);
}

absl::Status Parser::ParseModuleAttribute() {
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrack));
  Span attribute_span;
  XLS_ASSIGN_OR_RETURN(std::string attribute,
                       PopIdentifierOrError(&attribute_span));
  if (attribute == "feature") {
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOParen));
    XLS_ASSIGN_OR_RETURN(std::string feature, PopIdentifierOrError());
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCParen));
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack));
    if (feature == "use_syntax") {
      module_->AddAttribute(ModuleAttribute::kAllowUseSyntax, attribute_span);
    } else if (feature == "type_inference_v1") {
      module_->AddAttribute(ModuleAttribute::kTypeInferenceVersion1,
                            attribute_span);
    } else if (feature == "type_inference_v2") {
      module_->AddAttribute(ModuleAttribute::kTypeInferenceVersion2,
                            attribute_span);
    } else if (feature == "channel_attributes") {
      module_->AddAttribute(ModuleAttribute::kChannelAttributes,
                            attribute_span);
    } else if (feature == "explicit_state_access") {
      module_->AddAttribute(ModuleAttribute::kExplicitStateAccess,
                            attribute_span);
    } else if (feature == "generics") {
      module_->AddAttribute(ModuleAttribute::kGenerics, attribute_span);
    } else if (feature == "traits") {
      module_->AddAttribute(ModuleAttribute::kTraits, attribute_span);
    } else if (feature == "io_objects") {
      module_->AddAttribute(ModuleAttribute::kIoObjects, attribute_span);
    } else {
      return ParseErrorStatus(
          attribute_span,
          absl::StrFormat("Unsupported feature: `%s`", feature));
    }

    if (module_->attributes().contains(
            ModuleAttribute::kTypeInferenceVersion1) &&
        module_->attributes().contains(
            ModuleAttribute::kTypeInferenceVersion2)) {
      return ParseErrorStatus(attribute_span,
                              "Module cannot have both `type_inference_v1` and "
                              "`type_inference_v2` attributes.");
    }
    return absl::OkStatus();
  }
  if (attribute != "allow") {
    return ParseErrorStatus(
        attribute_span,
        absl::StrCat("Unsupported module-level attribute: ", attribute));
  }
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOParen));
  XLS_ASSIGN_OR_RETURN(std::string to_allow, PopIdentifierOrError());
  if (to_allow == "nonstandard_constant_naming") {
    module_->AddAttribute(ModuleAttribute::kAllowNonstandardConstantNaming);
  }
  if (to_allow == "nonstandard_member_naming") {
    module_->AddAttribute(ModuleAttribute::kAllowNonstandardMemberNaming);
  }
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCParen));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack));
  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<Module>> Parser::ParseModule(
    Bindings* bindings, const Module* builtin_stubs) {
  const Pos module_start_pos = GetPos();
  std::optional<Bindings> stack_bindings;
  if (bindings == nullptr) {
    stack_bindings.emplace();
    bindings = &*stack_bindings;
  }
  XLS_RET_CHECK(bindings != nullptr);

  if (parse_fn_stubs_) {
    bindings->SetBuiltinModule(true);
  }
  for (auto const& it : GetParametricBuiltins()) {
    std::string name(it.first);
    bindings->Add(name, module_->GetOrCreateBuiltinNameDef(name));
  }
  bool io_objects_bound = false;

#define ADD_SIZED_TYPE_KEYWORD(__enum, __caps, __str) \
  bindings->Add(__str, module_->GetOrCreateBuiltinNameDef(__str));
  XLS_DSLX_SIZED_TYPE_KEYWORDS(ADD_SIZED_TYPE_KEYWORD);
#undef ADD_SIZED_TYPE_KEYWORD

  absl::flat_hash_map<std::string, Function*> name_to_fn;

  auto make_collision_error =
      absl::bind_front(&MakeModuleTopCollisionError, file_table());

  bool is_public = false;
  std::vector<Attribute*> pending_attributes;

  auto verify_not_public = [&](Token construct_token) {
    if (is_public) {
      return ParseErrorStatus(construct_token.span(),
                              "Expect a function, proc, struct, enum, or type "
                              "after 'pub' keyword.");
    }
    return absl::OkStatus();
  };

  auto verify_no_attributes = [&]() {
    if (!pending_attributes.empty()) {
      return ParseErrorStatus(*pending_attributes[0]->GetSpan(),
                              "Attributes are only supported for a function, "
                              "proc, struct, enum, or type.");
    }
    return absl::OkStatus();
  };

  std::optional<Pos> module_member_start_pos;
  while (!AtEof()) {
    XLS_ASSIGN_OR_RETURN(bool peek_is_eof, PeekTokenIs(TokenKind::kEof));
    if (peek_is_eof) {
      VLOG(3) << "Parser saw EOF token for module " << module_->name()
              << ", stopping.";
      break;
    }

    XLS_ASSIGN_OR_RETURN(std::optional<Token> hash,
                         TryPopToken(TokenKind::kHash));

    if (hash.has_value()) {
      XLS_ASSIGN_OR_RETURN(bool dropped_bang, TryDropToken(TokenKind::kBang));
      if (dropped_bang) {
        XLS_RETURN_IF_ERROR(ParseModuleAttribute());
        if (!io_objects_bound && builtin_stubs != nullptr &&
            module_->attributes().contains(ModuleAttribute::kIoObjects)) {
          for (const std::string& name : GetIoObjectBuiltins()) {
            if (bindings->HasName(name)) {
              return ParseErrorStatus(
                  hash->span(),
                  absl::StrFormat("`#![feature(io_objects)]` conflicts with "
                                  "existing definition of `%s`",
                                  name));
            }
            if (std::optional<EnumDef*> enum_def =
                    builtin_stubs->GetMember<EnumDef>(name)) {
              bindings->Add(name, *enum_def);
              continue;
            }
            XLS_ASSIGN_OR_RETURN(
                StructDef * struct_def,
                builtin_stubs->GetMemberOrError<StructDef>(name));
            bindings->Add(name, struct_def);
          }
          io_objects_bound = true;
        }
        continue;
      }

      if (!module_member_start_pos.has_value()) {
        module_member_start_pos = hash->span().start();
      }
      XLS_ASSIGN_OR_RETURN(Attribute * attribute,
                           ParseAttribute(hash->span().start()));
      pending_attributes.push_back(attribute);
      continue;
    }

    if (!module_member_start_pos.has_value()) {
      module_member_start_pos = GetPos();
    }
    XLS_ASSIGN_OR_RETURN(is_public, TryDropKeyword(Keyword::kPub));
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());

    if (peek->IsIdentifier(kConstAssertIdentifier)) {
      XLS_RETURN_IF_ERROR(verify_no_attributes());
      XLS_RETURN_IF_ERROR(verify_not_public(*peek));
      XLS_ASSIGN_OR_RETURN(ConstAssert * const_assert,
                           ParseConstAssert(*bindings));
      // Note: const_assert! doesn't make a binding so we don't need to provide
      // the error lambda.
      XLS_RETURN_IF_ERROR(
          module_->AddTop(const_assert, /*make_collision_error=*/nullptr));
      module_member_start_pos = std::nullopt;
      continue;
    }

    auto top_level_error = [peek, this] {
      return ParseErrorStatus(
          peek->span(),
          absl::StrFormat("Expected start of top-level construct; got: '%s'",
                          peek->ToString()));
    };
    XLS_RET_CHECK(bindings != nullptr);
    XLS_RET_CHECK(module_member_start_pos.has_value());
    XLS_RETURN_IF_ERROR(CheckForDuplicateAttributes(pending_attributes));

    if (peek->kind() != TokenKind::kKeyword) {
      return top_level_error();
    }

    switch (peek->GetKeyword()) {
      case Keyword::kFn: {
        XLS_ASSIGN_OR_RETURN(Function * fn,
                             ParseFunction(*module_member_start_pos, is_public,
                                           *bindings, &name_to_fn));
        XLS_ASSIGN_OR_RETURN(
            ModuleMember fn_or_wrapper,
            ApplyFunctionAttributes(fn, pending_attributes, *bindings));
        XLS_RETURN_IF_ERROR(
            module_->AddTop(fn_or_wrapper, make_collision_error));
        break;
      }
      case Keyword::kProc: {
        XLS_ASSIGN_OR_RETURN(
            ModuleMember proc_or_proc_def,
            ParseProc(*module_member_start_pos, is_public, *bindings));

        // Note: the possibilities here are legacy `Proc`, impl-style `ProcDef`,
        // or legacy `ProcAlias`. For the latter there is nothing special to do.
        if (std::holds_alternative<Proc*>(proc_or_proc_def)) {
          XLS_ASSIGN_OR_RETURN(
              proc_or_proc_def,
              ApplyProcAttributes(std::get<Proc*>(proc_or_proc_def),
                                  pending_attributes));
        } else if (std::holds_alternative<ProcDef*>(proc_or_proc_def)) {
          XLS_RETURN_IF_ERROR(ApplyProcDefAttributes(
              std::get<ProcDef*>(proc_or_proc_def), pending_attributes));
        }

        XLS_RETURN_IF_ERROR(
            module_->AddTop(proc_or_proc_def, make_collision_error));
        break;
      }
      case Keyword::kImport: {
        if (module_->attributes().contains(ModuleAttribute::kAllowUseSyntax)) {
          return ParseErrorStatus(
              peek->span(),
              "`import` syntax is disabled for this module via "
              "`#![feature(use_syntax)]` at module scope; use `use` instead");
        }
        XLS_RETURN_IF_ERROR(verify_no_attributes());
        XLS_RETURN_IF_ERROR(verify_not_public(*peek));
        XLS_ASSIGN_OR_RETURN(Import * import, ParseImport(*bindings));
        XLS_RETURN_IF_ERROR(module_->AddTop(import, make_collision_error));
        break;
      }
      case Keyword::kUse: {
        if (!module_->attributes().contains(ModuleAttribute::kAllowUseSyntax)) {
          return ParseErrorStatus(
              peek->span(),
              "`use` syntax is not enabled for this module; enable with "
              "`#![feature(use_syntax)]` at module scope");
        }
        XLS_RETURN_IF_ERROR(verify_no_attributes());
        XLS_RETURN_IF_ERROR(verify_not_public(*peek));
        XLS_ASSIGN_OR_RETURN(Use * use, ParseUse(*bindings));
        XLS_RETURN_IF_ERROR(module_->AddTop(use, make_collision_error));
        break;
      }
      case Keyword::kType: {
        XLS_RET_CHECK(bindings != nullptr);
        XLS_ASSIGN_OR_RETURN(
            TypeAlias * type_alias,
            ParseTypeAlias(*module_member_start_pos, is_public, *bindings));
        XLS_RETURN_IF_ERROR(
            ApplyTypeAttributes(type_alias, pending_attributes, *bindings));
        XLS_RETURN_IF_ERROR(module_->AddTop(type_alias, make_collision_error));
        break;
      }
      case Keyword::kStruct: {
        XLS_ASSIGN_OR_RETURN(
            StructDef * struct_def,
            ParseStruct(*module_member_start_pos, is_public, *bindings));
        XLS_RETURN_IF_ERROR(
            ApplyTypeAttributes(struct_def, pending_attributes, *bindings));
        XLS_RETURN_IF_ERROR(module_->AddTop(struct_def, make_collision_error));
        break;
      }
      case Keyword::kEnum: {
        XLS_ASSIGN_OR_RETURN(
            auto enum_or_sum,
            ParseEnumDef(*module_member_start_pos, is_public, *bindings));
        XLS_RETURN_IF_ERROR(absl::visit(
            [&](auto* node) -> absl::Status {
              return ApplyTypeAttributes(node, pending_attributes, *bindings);
            },
            enum_or_sum));
        XLS_RETURN_IF_ERROR(module_->AddTop(
            absl::visit([](auto* node) -> ModuleMember { return node; },
                        enum_or_sum),
            make_collision_error));
        break;
      }
      case Keyword::kConst: {
        XLS_ASSIGN_OR_RETURN(
            ConstantDef * const_def,
            ParseConstantDef(*module_member_start_pos, is_public, *bindings));
        XLS_RETURN_IF_ERROR(verify_no_attributes());
        XLS_RETURN_IF_ERROR(module_->AddTop(const_def, make_collision_error));
        break;
      }
      case Keyword::kImpl: {
        XLS_ASSIGN_OR_RETURN(Impl * impl, ParseImpl(*module_member_start_pos,
                                                    is_public, *bindings));
        XLS_RETURN_IF_ERROR(verify_no_attributes());
        XLS_RETURN_IF_ERROR(module_->AddTop(impl, make_collision_error));
        break;
      }
      case Keyword::kTrait: {
        if (!parse_fn_stubs_ &&
            !module_->attributes().contains(ModuleAttribute::kTraits)) {
          return ParseErrorStatus(peek->span(),
                                  "Traits are not yet supported.");
        }
        XLS_ASSIGN_OR_RETURN(Trait * trait, ParseTrait(*module_member_start_pos,
                                                       is_public, *bindings));
        XLS_RETURN_IF_ERROR(verify_no_attributes());
        XLS_RETURN_IF_ERROR(module_->AddTop(trait, make_collision_error));
        break;
      }
      default:
        return top_level_error();
    }
    is_public = false;
    pending_attributes.clear();
    module_member_start_pos = std::nullopt;
  }

  // Ensure we've consumed all tokens when we're done parsing, as a
  // post-condition.
  XLS_RET_CHECK(AtEof());

  XLS_RETURN_IF_ERROR(VerifyParentage(module_));

  module_->set_span(Span(module_start_pos, GetPos()));

  return std::move(owned_module_);
}

absl::StatusOr<ChannelConfig> Parser::ParseExprAttribute(Bindings& bindings,
                                                         const Pos& hash_pos) {
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrack));
  XLS_ASSIGN_OR_RETURN(
      Token attribute_tok,
      PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                      "Expected attribute identifier"));
  const std::string& attribute_name = attribute_tok.GetStringValue();
  if (attribute_name == "channel_strictness" ||
      attribute_name == "channel_flow_control") {
    return ParseErrorStatus(attribute_tok.span(),
                            "#[channel_strictness(...)] and "
                            "#[channel_flow_control(...)] do not apply to "
                            "expressions; apply to the proc member instead");
  }
  if (attribute_name == "channel") {
    // TODO: google/xls#1023 - consider moving or allowing the channel attribute
    // to the outside of the let binding, e.g.
    // #[channel()] let _ = chan<...>("...");
    ChannelKind kind = ChannelKind::kStreaming;
    std::optional<int64_t> depth;
    std::optional<bool> bypass;
    std::optional<bool> register_push_outputs;
    std::optional<bool> register_pop_outputs;
    std::optional<FlopKind> input_flop_kind;
    std::optional<FlopKind> output_flop_kind;
    std::optional<std::string> fifo_wrapper;
    auto parse_kv_pair = [&]() -> absl::StatusOr<std::monostate> {
      XLS_ASSIGN_OR_RETURN(Token key_tok,
                           PopTokenOrError(TokenKind::kIdentifier));
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kEquals));
      std::string_view key = key_tok.GetStringValue();
      if (key == "kind") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kIdentifier));
        XLS_ASSIGN_OR_RETURN(kind,
                             StringToChannelKind(value_tok.GetStringValue()));
      } else if (key == "depth") {
        depth.emplace();
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kNumber));
        absl::StatusOr<int64_t> depth_val = value_tok.GetValueAsInt64();
        if (!depth_val.ok()) {
          return ParseErrorStatus(value_tok.span(),
                                  depth_val.status().message());
        }
        *depth = *depth_val;
      } else if (key == "register_push_outputs") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kKeyword));
        switch (value_tok.GetKeyword()) {
          case xls::dslx::Keyword::kTrue:
            register_push_outputs.emplace(true);
            break;
          case xls::dslx::Keyword::kFalse:
            register_push_outputs.emplace(false);
            break;
          default:
            return ParseErrorStatus(
                value_tok.span(),
                absl::StrFormat("Expected boolean for register_push_outputs, "
                                "got %s.",
                                value_tok.ToErrorString()));
        }
      } else if (key == "register_pop_outputs") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kKeyword));
        switch (value_tok.GetKeyword()) {
          case xls::dslx::Keyword::kTrue:
            register_pop_outputs.emplace(true);
            break;
          case xls::dslx::Keyword::kFalse:
            register_pop_outputs.emplace(false);
            break;
          default:
            return ParseErrorStatus(
                value_tok.span(),
                absl::StrFormat("Expected boolean for register_pop_outputs, "
                                "got %s.",
                                value_tok.ToErrorString()));
        }
      } else if (key == "bypass") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kKeyword));
        switch (value_tok.GetKeyword()) {
          case xls::dslx::Keyword::kTrue:
            bypass.emplace(true);
            break;
          case xls::dslx::Keyword::kFalse:
            bypass.emplace(false);
            break;
          default:
            return ParseErrorStatus(
                value_tok.span(),
                absl::StrFormat("Expected boolean for bypass, got %s.",
                                value_tok.ToErrorString()));
        }
      } else if (key == "input_flop_kind") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kIdentifier));
        std::string_view value = value_tok.GetStringValue();
        absl::StatusOr<FlopKind> flop_kind = StringToFlopKind(value);
        if (!flop_kind.ok()) {
          return ParseErrorStatus(
              value_tok.span(),
              absl::StrFormat("Expected flop kind for output_flop_kind, got "
                              "error %s for value %s.",
                              flop_kind.status().message(), value));
        }
        input_flop_kind.emplace(*flop_kind);
      } else if (key == "output_flop_kind") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kIdentifier));
        std::string_view value = value_tok.GetStringValue();
        absl::StatusOr<FlopKind> flop_kind = StringToFlopKind(value);
        if (!flop_kind.ok()) {
          return ParseErrorStatus(
              value_tok.span(),
              absl::StrFormat("Expected flop kind for output_flop_kind, got "
                              "error %s for value %s.",
                              flop_kind.status().message(), value));
        }
        output_flop_kind.emplace(*flop_kind);
      } else if (key == "fifo_wrapper") {
        XLS_ASSIGN_OR_RETURN(Token value_tok,
                             PopTokenOrError(TokenKind::kIdentifier));
        fifo_wrapper.emplace(value_tok.GetStringValue());
      } else if (key == "strictness") {
        return ParseErrorStatus(key_tok.span(),
                                "Channel strictness must be specified via "
                                "`#[channel_strictness(...)]` "
                                "attribute on the proc member");
      } else {
        return ParseErrorStatus(
            key_tok.span(),
            absl::StrFormat("Unknown key %s for channel attribute.", key));
      }
      return std::monostate();
    };
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOParen));
    XLS_RETURN_IF_ERROR(
        ParseCommaSeq<std::monostate>(parse_kv_pair, TokenKind::kCParen)
            .status());
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack));
    std::optional<FifoConfig> fifo_config;
    if (depth.has_value() || bypass.has_value() ||
        register_push_outputs.has_value() || register_pop_outputs.has_value() ||
        fifo_wrapper.has_value()) {
      depth = depth.value_or(1);
      bypass = bypass.value_or(*depth == 0 ? true : false);
      register_push_outputs = register_push_outputs.value_or(false);
      register_pop_outputs = register_pop_outputs.value_or(false);
      fifo_config.emplace(*depth, *bypass, *register_push_outputs,
                          *register_pop_outputs, fifo_wrapper);
    }
    ChannelConfig channel_config;
    if (fifo_config.has_value() || input_flop_kind.has_value() ||
        output_flop_kind.has_value()) {
      channel_config = channel_config.WithFifoConfig(fifo_config);
      channel_config = channel_config.WithInputFlopKind(input_flop_kind);
      channel_config = channel_config.WithOutputFlopKind(output_flop_kind);
    }
    return channel_config;
  }
  return ParseErrorStatus(
      attribute_tok.span(),
      absl::StrFormat("Unknown attribute: '%s'", attribute_name));
}

absl::StatusOr<std::vector<AttributeData::Argument>>
Parser::ParseAttributeArguments() {
  std::vector<AttributeData::Argument> result;
  for (;;) {
    XLS_ASSIGN_OR_RETURN(Token lhs, PopToken());
    if (lhs.kind() != TokenKind::kString &&
        lhs.kind() != TokenKind::kIdentifier) {
      return ParseErrorStatus(lhs.span(), "Expected attribute argument.");
    }
    XLS_ASSIGN_OR_RETURN(const Token* delim, PeekToken());
    if (delim->kind() == TokenKind::kEquals) {
      XLS_RETURN_IF_ERROR(DropToken());
      XLS_ASSIGN_OR_RETURN(Token rhs, PopToken());
      if (rhs.kind() == TokenKind::kString ||
          rhs.kind() == TokenKind::kBacktickString) {
        result.push_back(AttributeData::StringKeyValueArgument{
            .first = lhs.GetStringValue(),
            .second = rhs.GetStringValue(),
            .is_backticked = rhs.kind() == TokenKind::kBacktickString,
            .is_identifier = false});
      } else if (rhs.kind() == TokenKind::kIdentifier) {
        result.push_back(AttributeData::StringKeyValueArgument{
            .first = lhs.GetStringValue(),
            .second = rhs.GetStringValue(),
            .is_backticked = false,
            .is_identifier = true});
      } else if (rhs.kind() == TokenKind::kNumber) {
        absl::StatusOr<int64_t> int_value = rhs.GetValueAsInt64();
        if (!int_value.ok()) {
          return ParseErrorStatus(rhs.span(), int_value.status().message());
        }
        result.push_back(AttributeData::IntKeyValueArgument(
            lhs.GetStringValue(), *int_value));
      } else {
        return ParseErrorStatus(lhs.span(),
                                "Expected attribute argument value.");
      }
      XLS_ASSIGN_OR_RETURN(delim, PeekToken());
    } else if (lhs.kind() == TokenKind::kString) {
      result.push_back(
          AttributeData::StringLiteralArgument(lhs.GetStringValue()));
    } else {
      result.push_back(lhs.GetStringValue());
    }

    if (delim->kind() == TokenKind::kCParen) {
      break;
    } else if (delim->kind() == TokenKind::kComma) {
      XLS_RETURN_IF_ERROR(DropToken());
    } else {
      return ParseErrorStatus(
          delim->span(),
          "Expected comma-separated list of attribute arguments.");
    }
  }
  return result;
}

absl::StatusOr<Attribute*> Parser::ParseAttribute(const Pos& hash_pos) {
  // Ignore the Rust "bang" in Attribute declarations, i.e. we don't yet have
  // a use for inner vs. outer attributes, but that day will likely come.
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrack));
  XLS_ASSIGN_OR_RETURN(
      Token attribute_tok,
      PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                      "Expected attribute identifier"));
  XLS_ASSIGN_OR_RETURN(AttributeKind kind,
                       ParseAttributeKind(attribute_tok, file_table()));
  std::vector<AttributeData::Argument> args;
  std::optional<Span> arg_span;

  XLS_ASSIGN_OR_RETURN(bool has_args, TryDropToken(TokenKind::kOParen));
  if (has_args) {
    Pos arg_start = GetPos();
    XLS_ASSIGN_OR_RETURN(args, ParseAttributeArguments());
    arg_span = Span(arg_start, GetPos());
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCParen));
  }

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack));
  return module_->Make<Attribute>(Span(hash_pos, GetPos()), arg_span,
                                  AttributeData(kind, std::move(args)));
}

absl::StatusOr<QuickCheckTestCases> Parser::GetQuickCheckTestCases(
    const Attribute& attribute) {
  const std::vector<AttributeData::Argument>& args = attribute.args();
  if (args.empty()) {
    return QuickCheckTestCases::Counted(std::nullopt);
  }
  if (args.size() == 1) {
    AttributeData::Argument arg = args[0];
    if (auto value = std::get_if<std::string>(&arg);
        value && *value == "exhaustive") {
      return QuickCheckTestCases::Exhaustive();
    }

    if (auto value = std::get_if<AttributeData::IntKeyValueArgument>(&arg);
        value && value->first == "test_count") {
      return QuickCheckTestCases::Counted(value->second);
    }
  }
  return ParseErrorStatus(
      *attribute.GetSpan(),
      "Expected 'exhaustive' or 'test_count' in quickcheck attribute");
}

absl::Status Parser::ValidateOptionalDomainsAttribute(
    const Attribute& attribute) {
  if (attribute.args().empty()) {
    return absl::OkStatus();
  }
  bool seen_domains = false;
  for (const AttributeData::Argument& arg : attribute.args()) {
    if (auto* kv = std::get_if<AttributeData::StringKeyValueArgument>(&arg)) {
      if (kv->first == "domains" && kv->is_backticked) {
        if (seen_domains) {
          return ParseErrorStatus(
              *attribute.GetSpan(),
              absl::StrFormat(
                  "Duplicate 'domains' argument in '%s' attribute.",
                  AttributeKindToString(attribute.attribute_kind())));
        }
        seen_domains = true;
        continue;
      }
    }
    return ParseErrorStatus(
        *attribute.GetSpan(),
        absl::StrFormat(
            "The '%s' attribute only accepts an optional 'domains' argument "
            "that is a backtick-quoted DSLX string.",
            AttributeKindToString(attribute.attribute_kind())));
  }
  return absl::OkStatus();
}

absl::Status Parser::ValidateTabulateAttribute(const Attribute& attribute) {
  if (attribute.args().empty()) {
    return absl::OkStatus();
  }
  bool seen_domains = false;
  bool seen_row_md_fn = false;
  bool seen_headers = false;
  for (const AttributeData::Argument& arg : attribute.args()) {
    if (const auto* kv =
            std::get_if<AttributeData::StringKeyValueArgument>(&arg)) {
      if (kv->first == "domains" && kv->is_backticked) {
        if (seen_domains) {
          return ParseErrorStatus(
              *attribute.GetSpan(),
              "Duplicate 'domains' argument in 'tabulate' attribute.");
        }
        seen_domains = true;
        continue;
      }
      if (kv->first == "row_md_fn" && kv->is_identifier) {
        if (seen_row_md_fn) {
          return ParseErrorStatus(
              *attribute.GetSpan(),
              "Duplicate 'row_md_fn' argument in 'tabulate' attribute.");
        }
        seen_row_md_fn = true;
        continue;
      }
      if (kv->first == "headers" && !kv->is_backticked && !kv->is_identifier) {
        if (seen_headers) {
          return ParseErrorStatus(
              *attribute.GetSpan(),
              "Duplicate 'headers' argument in 'tabulate' attribute.");
        }
        seen_headers = true;
        continue;
      }
    }
    return ParseErrorStatus(
        *attribute.GetSpan(),
        "The 'tabulate' attribute only accepts optional 'domains' "
        "(backtick-quoted DSLX string), 'row_md_fn' (identifier), and "
        "'headers' (quoted string) arguments.");
  }
  return absl::OkStatus();
}

// Given a function "foo" that has an attribute like
// `#[tabulate(row_md_fn=row_md_for_foo)]`, this creates the empty stub of a
// "FooArgs" struct that will be the first parameter to "row_md_for_foo". This
// struct is intended to have a field per param of "foo". The adding of these
// members to the struct is deferred to a later phase; the struct just needs to
// nominally exist at parsing time, due to the way the parser performs
// on-the-spot name lookup.
absl::Status Parser::SynthesizeTabulateArgsStructStub(
    const Function& fn, const Attribute& tabulate_attribute,
    Bindings& bindings) {
  Span span = *tabulate_attribute.GetSpan();
  std::string args_struct_name = TabulateArgsStructName(fn.identifier());
  NameDef* args_name_def =
      module_->Make<NameDef>(span, args_struct_name, /*definer=*/nullptr);
  StructDef* args_struct = module_->Make<StructDef>(
      span, args_name_def, std::vector<ParametricBinding*>{},
      std::vector<StructMemberNode*>{}, fn.is_public());
  args_name_def->set_definer(args_struct);
  args_struct->set_is_synthetic(true);
  args_struct->SetParentage();
  bindings.Add(args_struct_name, args_struct);

  auto make_collision_error =
      absl::bind_front(&MakeModuleTopCollisionError, file_table());
  return module_->AddTop(args_struct, make_collision_error);
}

absl::Status Parser::UnsupportedAttributeError(const Attribute& attribute) {
  Span span = *attribute.GetSpan();
  switch (attribute.attribute_kind()) {
    case AttributeKind::kDerive:
    case AttributeKind::kFuzzDomain:
      return ParseErrorStatus(
          span,
          absl::StrCat(attribute.ToString(), " is only valid on a struct."));
    case AttributeKind::kDslxFormatDisable:
    case AttributeKind::kExternVerilog:
    case AttributeKind::kQuickcheck:
    case AttributeKind::kFuzzTest:
    case AttributeKind::kTabulate:
      return ParseErrorStatus(
          span,
          absl::StrCat(attribute.ToString(), " is only valid on a function."));
    case AttributeKind::kSvType:
      return ParseErrorStatus(span,
                              "#[sv_type(\"name\")] is only valid on "
                              "type-alias, struct or enum definitions");
    case AttributeKind::kTestProc:
      return ParseErrorStatus(span, "#[test_proc] is only valid on a proc.");
    case AttributeKind::kTest:
      return ParseErrorStatus(
          span, "#[test] is only valid on a function or impl-style proc.");
    default:
      return ParseErrorStatus(
          span, absl::StrCat("Unsupported attribute: ", attribute.ToString()));
  }
}

absl::Status Parser::CheckForDuplicateAttributes(
    const std::vector<Attribute*>& attributes) {
  absl::flat_hash_set<AttributeKind> kinds;
  for (const Attribute* next : attributes) {
    if (!kinds.insert(next->attribute_kind()).second) {
      return ParseErrorStatus(
          *next->GetSpan(),
          absl::StrCat("Duplicate attribute: ", next->ToString()));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> Parser::IsTestConfig(const Attribute& cfg) {
  if (cfg.args().size() != 1 ||
      !std::holds_alternative<std::string>(cfg.args()[0]) ||
      std::get<std::string>(cfg.args()[0]) != "test") {
    return ParseErrorStatus(
        *cfg.GetSpan(),
        absl::Substitute("Unknown argument name in attribute: '$0'",
                         cfg.ToString()));
  }
  return true;
}

absl::Status Parser::ApplyExternVerilogAttribute(Function* fn,
                                                 const Attribute& attr) {
  if (attr.args().size() != 1 ||
      !std::holds_alternative<AttributeData::StringLiteralArgument>(
          attr.args()[0])) {
    return ParseErrorStatus(*attr.GetSpan(),
                            "Expected extern_verilog template.");
  }
  std::string ffi_annotation =
      std::get<AttributeData::StringLiteralArgument>(attr.args()[0]).text;
  absl::StatusOr<ForeignFunctionData> parsed_ffi_annotation =
      ForeignFunctionDataCreateFromTemplate(ffi_annotation);
  if (!parsed_ffi_annotation.ok()) {
    Pos template_start = attr.GetArgSpan()->start();
    const int64_t error_at =
        CodeTemplate::ExtractErrorColumn(parsed_ffi_annotation.status());
    Pos error_pos{template_start.fileno(), template_start.lineno(),
                  template_start.colno() + error_at};
    dslx::Span error_span(error_pos, error_pos);
    return ParseErrorStatus(error_span,
                            parsed_ffi_annotation.status().message());
  }
  fn->set_extern_verilog_module(*parsed_ffi_annotation);
  return absl::OkStatus();
}

absl::StatusOr<ModuleMember> Parser::ApplyFunctionAttributes(
    Function* fn, std::vector<Attribute*> attributes, Bindings& bindings) {
  bool is_test = false;
  Attribute* fuzz_test_attribute = nullptr;
  Attribute* tabulate_attribute = nullptr;
  std::optional<QuickCheckTestCases> quickcheck_test_cases;
  std::vector<std::string> test_attributes;

  for (Attribute* next : attributes) {
    switch (next->attribute_kind()) {
      case AttributeKind::kDslxFormatDisable:
        fn->set_disable_format(true);
        break;

      case AttributeKind::kCfg: {
        XLS_ASSIGN_OR_RETURN(bool test_utility, IsTestConfig(*next));
        if (test_utility) {
          fn->set_test_utility(true);
        }
        break;
      }

      case AttributeKind::kExternVerilog:
        XLS_RETURN_IF_ERROR(ApplyExternVerilogAttribute(fn, *next));
        break;
      case AttributeKind::kTest:
        test_attributes.push_back(next->ToString());
        is_test = true;
        break;
      case AttributeKind::kFuzzTest:
        XLS_RETURN_IF_ERROR(ValidateOptionalDomainsAttribute(*next));
        fuzz_test_attribute = next;
        test_attributes.push_back(next->ToString());
        break;

      case AttributeKind::kQuickcheck: {
        test_attributes.push_back(next->ToString());
        XLS_ASSIGN_OR_RETURN(quickcheck_test_cases,
                             GetQuickCheckTestCases(*next));
        break;
      }

      case AttributeKind::kTabulate:
        XLS_RETURN_IF_ERROR(ValidateTabulateAttribute(*next));
        tabulate_attribute = next;
        break;

      default:
        return UnsupportedAttributeError(*next);
    }
  }

  if (test_attributes.size() > 1) {
    std::string names;
    if (test_attributes.size() == 2) {
      names = absl::StrCat(test_attributes[0], " and ", test_attributes[1]);
    } else {
      names = absl::StrCat(test_attributes[0], ", ", test_attributes[1],
                           ", and ", test_attributes[2]);
    }
    return ParseErrorStatus(
        *attributes[0]->GetSpan(),
        absl::StrFormat("%s cannot be combined on the same function.", names));
  }

  fn->SetAttributes(attributes);

  if (tabulate_attribute != nullptr) {
    XLS_ASSIGN_OR_RETURN(std::optional<XlsTuple*> domains,
                         ParseAttributeDomains(*tabulate_attribute, bindings));
    if (domains.has_value()) {
      fn->set_tabulate_domains(domains);
    }
    if (GetTabulateRowMdFn(*fn).has_value() && !fn->IsParametric() &&
        !fn->params().empty()) {
      XLS_RETURN_IF_ERROR(
          SynthesizeTabulateArgsStructStub(*fn, *tabulate_attribute, bindings));
    }
  }

  if (is_test) {
    Span tf_span(attributes[0]->GetSpan()->start(), fn->span().limit());
    TestFunction* tf = module_->Make<TestFunction>(tf_span, *fn);
    tf->SetParentage();  // Ensure the function has its parent marked.
    return tf;
  }
  if (fuzz_test_attribute != nullptr) {
    Span ft_span(fuzz_test_attribute->GetSpan()->start(), fn->span().limit());
    XLS_ASSIGN_OR_RETURN(std::optional<XlsTuple*> domains,
                         ParseAttributeDomains(*fuzz_test_attribute, bindings));
    FuzzTestFunction* ft =
        module_->Make<FuzzTestFunction>(ft_span, *fn, domains);
    ft->SetParentage();  // Ensure the function has its parent marked.
    return ft;
  }

  if (quickcheck_test_cases.has_value()) {
    const Span quickcheck_span(attributes[0]->GetSpan()->start(),
                               fn->span().limit());
    return module_->Make<QuickCheck>(quickcheck_span, fn,
                                     *quickcheck_test_cases);
  }

  return fn;
}

absl::StatusOr<std::optional<XlsTuple*>> Parser::ParseAttributeDomains(
    const Attribute& attribute, Bindings& bindings) {
  for (const AttributeData::Argument& arg : attribute.args()) {
    if (auto* kv = std::get_if<AttributeData::StringKeyValueArgument>(&arg)) {
      if (kv->first == "domains" && kv->is_backticked) {
        return ParseDomains(kv->second, bindings);
      }
    }
  }
  return std::nullopt;
}

absl::StatusOr<XlsTuple*> Parser::ParseDomains(std::string_view domains_str,
                                               Bindings& bindings) {
  // Force it to be a tuple via the trailing comma. Otherwise, if the user
  // writes `#[fuzz_test(domains="(u32:1, u32:2)")]` the parser will fail to
  // parse the domain as a 1-element tuple (containing a 2-element tuple).
  std::string wrapped = absl::StrCat("(", domains_str, ",)");
  Scanner domain_scanner(file_table(), scanner().fileno(), wrapped);
  Parser sub_parser(module_, &domain_scanner, parse_fn_stubs_);

  XLS_ASSIGN_OR_RETURN(Expr * parsed, sub_parser.ParseExpression(bindings));

  if (parsed->in_parens()) {
    // We don't need the parens anymore, because it's already parsed.
    parsed->set_in_parens(false);
  }
  // We know it must be a tuple because of the parens and trailing comma we
  // added.
  XLS_RET_CHECK_EQ(parsed->kind(), AstNodeKind::kXlsTuple);
  return dynamic_cast<XlsTuple*>(parsed);
}

template <typename T>
absl::Status Parser::ApplyTypeAttributes(T* node,
                                         std::vector<Attribute*> attributes,
                                         Bindings& bindings) {
  for (Attribute* next : attributes) {
    switch (next->attribute_kind()) {
      case AttributeKind::kDerive: {
        if (node->kind() != AstNodeKind::kStructDef) {
          return UnsupportedAttributeError(*next);
        }
        if (next->args().empty()) {
          return ParseErrorStatus(
              *next->GetSpan(), "derive attribute requires a list of traits.");
        }
        for (const AttributeData::Argument& arg : next->args()) {
          // Note that actual name resolution is deferred until type inference.
          if (!std::holds_alternative<std::string>(arg)) {
            return ParseErrorStatus(
                *next->GetSpan(),
                "derive attribute arguments must be trait names.");
          }
        }
        // No conversion of the `Attribute` to a legacy field is needed.
        break;
      }

      case AttributeKind::kSvType: {
        if (next->args().size() != 1 ||
            !std::holds_alternative<AttributeData::StringLiteralArgument>(
                next->args()[0])) {
          return ParseErrorStatus(
              *next->GetSpan(),
              "sv_type attribute requires a string argument.");
        }
        node->set_extern_type_name(
            std::get<AttributeData::StringLiteralArgument>(next->args()[0])
                .text);
        break;
      }

      case AttributeKind::kFuzzDomain: {
        if (node->kind() != AstNodeKind::kStructDef) {
          return UnsupportedAttributeError(*next);
        }
        if (next->args().size() != 1 ||
            !std::holds_alternative<AttributeData::StringLiteralArgument>(
                next->args()[0])) {
          return ParseErrorStatus(
              *next->GetSpan(),
              "fuzz_domain attribute requires a string argument.");
        }
        std::string domain_name =
            std::get<AttributeData::StringLiteralArgument>(next->args()[0])
                .text;

        StructDef* struct_def = dynamic_cast<StructDef*>(node);
        XLS_RET_CHECK(struct_def != nullptr);
        if (!struct_def->parametric_bindings().empty()) {
          return ParseErrorStatus(
              *next->GetSpan(),
              "fuzz_domain attribute is not supported on parametric structs.");
        }
        Span span = *next->GetSpan();
        NameDef* domain_name_def =
            module_->Make<NameDef>(span, domain_name, /*definer=*/nullptr);
        std::vector<ParametricBinding*> parametric_bindings;
        std::vector<StructMemberNode*> members;
        StructDef* domain_struct = module_->Make<StructDef>(
            span, domain_name_def, std::move(parametric_bindings),
            std::move(members), struct_def->is_public());
        domain_name_def->set_definer(struct_def);

        domain_struct->set_is_domain_struct(true);

        bindings.Add(domain_name, domain_struct);

        auto make_collision_error =
            absl::bind_front(&MakeModuleTopCollisionError, file_table());
        XLS_RETURN_IF_ERROR(
            module_->AddTop(domain_struct, make_collision_error));
        break;
      }

      default:
        return UnsupportedAttributeError(*next);
    }
  }

  node->SetAttributes(attributes);
  return absl::OkStatus();
}

template absl::Status Parser::ApplyTypeAttributes<EnumDef>(
    EnumDef* node, std::vector<Attribute*> attributes, Bindings& bindings);
template absl::Status Parser::ApplyTypeAttributes<SumDef>(
    SumDef* node, std::vector<Attribute*> attributes, Bindings& bindings);

absl::StatusOr<ModuleMember> Parser::ApplyProcAttributes(
    Proc* p, std::vector<Attribute*> attributes) {
  bool is_test = false;
  std::optional<std::string> expected_fail_label;

  for (Attribute* next : attributes) {
    switch (next->attribute_kind()) {
      case AttributeKind::kCfg: {
        XLS_ASSIGN_OR_RETURN(bool test_utility, IsTestConfig(*next));
        if (test_utility) {
          p->init().set_test_utility(true);
          p->config().set_test_utility(true);
          p->next().set_test_utility(true);
        }
        break;
      }

      case AttributeKind::kTestProc: {
        is_test = true;
        if (next->args().empty()) {
          break;
        }
        auto* arg = std::get_if<AttributeData::StringKeyValueArgument>(
            &next->args()[0]);
        if (!arg || next->args().size() > 1 ||
            arg->first != "expected_fail_label" || arg->is_identifier ||
            arg->is_backticked) {
          return ParseErrorStatus(*next->GetSpan(),
                                  "#[test_proc] attribute only supports "
                                  "expected_fail_label as an argument.");
        }
        expected_fail_label = arg->second;
        break;
      }

      default:
        return UnsupportedAttributeError(*next);
    }
  }

  p->SetAttributes(attributes);

  if (is_test) {
    TestProc* tp = module_->Make<TestProc>(p);
    tp->set_expected_fail_label(expected_fail_label);
    tp->SetParentage();
    return tp;
  }

  return p;
}

absl::Status Parser::ApplyProcDefAttributes(
    ProcDef* p, std::vector<Attribute*> attributes) {
  for (Attribute* next : attributes) {
    if (next->attribute_kind() == AttributeKind::kCfg) {
      XLS_ASSIGN_OR_RETURN(bool test_utility, IsTestConfig(*next));
      if (!test_utility) {
        return UnsupportedAttributeError(*next);
      }
      continue;
    }
    if (next->attribute_kind() != AttributeKind::kDerive &&
        next->attribute_kind() != AttributeKind::kTest) {
      return UnsupportedAttributeError(*next);
    }
  }

  p->SetAttributes(attributes);
  return absl::OkStatus();
}

absl::StatusOr<Expr*> Parser::ParseExpression(Bindings& bindings,
                                              ExprRestrictions restrictions) {
  XLS_ASSIGN_OR_RETURN(std::optional<Token> hash,
                       TryPopToken(TokenKind::kHash));
  std::optional<ChannelConfig> channel_config;
  if (hash.has_value()) {
    XLS_ASSIGN_OR_RETURN(channel_config,
                         ParseExprAttribute(bindings, hash->span().start()));
    if (channel_config.has_value() &&
        !module_->attributes().contains(ModuleAttribute::kChannelAttributes)) {
      return ParseErrorStatus(
          hash->span(),
          "#[channel()] syntax is not enabled for this module; enable with "
          "`#![feature(channel_attributes)]` at module scope");
    }
  }

  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  if (channel_config.has_value() && !peek->IsKeyword(Keyword::kChan)) {
    return ParseErrorStatus(
        peek->span(), absl::StrFormat("Channel config must be specified before "
                                      "a channel declaration (got %s).",
                                      peek->ToString()));
  }

  XLS_ASSIGN_OR_RETURN(ExpressionDepthGuard expr_depth, BumpExpressionDepth());

  VLOG(5) << "ParseExpression @ " << GetPos() << " peek: `" << peek->ToString()
          << "`";
  if (peek->IsKeyword(Keyword::kFor) || peek->IsKeyword(Keyword::kUnrollFor)) {
    return ParseFor(bindings);
  }
  if (peek->IsKeyword(Keyword::kChan)) {
    return ParseChannelDecl(bindings, channel_config);
  }
  if (peek->IsIdentifier(kSpawnIdentifier)) {
    return ParseSpawn(bindings);
  }
  if (peek->kind() == TokenKind::kOBrace) {
    return ParseBlockExpression(bindings);
  }
  if (peek->kind() == TokenKind::kBar ||
      peek->kind() == TokenKind::kDoubleBar) {
    return ParseLambda(bindings);
  }
  return ParseRangeExpression(bindings, restrictions);
}

absl::StatusOr<Expr*> Parser::ParseRangeExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  VLOG(5) << "ParseRangeExpression @ " << GetPos();
  XLS_ASSIGN_OR_RETURN(Expr * result,
                       ParseLogicalOrExpression(bindings, restrictions));
  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  if (peek->kind() == TokenKind::kDoubleDot ||
      peek->kind() == TokenKind::kDoubleDotEquals) {
    bool inclusive_end = peek->kind() == TokenKind::kDoubleDotEquals;
    DropTokenOrDie();
    XLS_ASSIGN_OR_RETURN(Expr * rhs,
                         ParseLogicalOrExpression(bindings, restrictions));
    result =
        module_->Make<Range>(Span(result->span().start(), rhs->span().limit()),
                             result, inclusive_end, rhs);
  }
  return result;
}

absl::StatusOr<Conditional*> Parser::ParseConditionalNode(
    Bindings& bindings, ExprRestrictions restrictions, bool is_const) {
  if (!IsExprRestrictionEnabled(restrictions, ExprRestriction::kNoConst)) {
    XLS_ASSIGN_OR_RETURN(is_const, TryDropKeyword(Keyword::kConst));
  }

  XLS_ASSIGN_OR_RETURN(Token if_kw, PopKeywordOrError(Keyword::kIf));
  XLS_ASSIGN_OR_RETURN(
      Expr * test,
      ParseExpression(bindings,
                      MakeRestrictions({ExprRestriction::kNoStructLiteral})));
  XLS_ASSIGN_OR_RETURN(StatementBlock * consequent,
                       ParseBlockExpression(bindings));

  XLS_ASSIGN_OR_RETURN(bool has_else, PeekTokenIs(Keyword::kElse));

  std::variant<StatementBlock*, Conditional*> alternate;
  if (has_else) {
    XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kElse));
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
    if (peek->IsKeyword(Keyword::kIf)) {  // else if
      XLS_ASSIGN_OR_RETURN(
          alternate,
          ParseConditionalNode(bindings,
                               MakeRestrictions({ExprRestriction::kNoConst}),
                               is_const));
    } else {  // normal else
      XLS_ASSIGN_OR_RETURN(alternate, ParseBlockExpression(bindings));
    }
  } else {  // if without else, add artificial empty block
    alternate = module_->Make<StatementBlock>(Span(GetPos(), GetPos()),
                                              std::vector<Statement*>(),
                                              /*trailing_semi=*/true);
  }

  auto* outer_conditional = module_->Make<Conditional>(
      Span(if_kw.span().start(), GetPos()), test, consequent, alternate,
      /*in_parens=*/false, has_else, is_const);
  for (StatementBlock* block : outer_conditional->GatherBlocks()) {
    block->SetEnclosing(outer_conditional);
  }
  outer_conditional->SetParentage();
  return outer_conditional;
}

absl::StatusOr<ConstAssert*> Parser::ParseConstAssert(
    Bindings& bindings, const Token* absl_nullable identifier) {
  Pos start;
  if (identifier == nullptr) {
    Span identifier_span;
    XLS_ASSIGN_OR_RETURN(std::string identifier_value,
                         PopIdentifierOrError(&identifier_span));
    start = identifier_span.start();
    XLS_RET_CHECK_EQ(identifier_value, "const_assert!");
  } else {
    start = identifier->span().start();
  }

  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kOParen, /*start=*/nullptr,
                       "Expected a '(' after const_assert! macro"));
  XLS_ASSIGN_OR_RETURN(Expr * arg, ParseExpression(bindings));
  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kCParen, /*start=*/nullptr,
                       "Expected a ')' after const_assert! argument"));
  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kSemi, /*start=*/nullptr,
                       "Expected a ';' after const_assert! statement"));
  Pos limit = GetPos();
  const Span span(start, limit);
  return module_->Make<ConstAssert>(span, arg);
}

absl::StatusOr<TypeAlias*> Parser::ParseTypeAlias(const Pos& start_pos,
                                                  bool is_public,
                                                  Bindings& bindings) {
  XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kType));
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDefNoBind());
  XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kEquals));
  XLS_ASSIGN_OR_RETURN(TypeAnnotation * type, ParseTypeAnnotation(bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kSemi));
  Span span(start_pos, GetPos());
  auto* type_alias =
      module_->Make<TypeAlias>(span, *name_def, *type, is_public);
  name_def->set_definer(type_alias);
  bindings.Add(name_def->identifier(), type_alias);
  return type_alias;
}

absl::StatusOr<Number*> Parser::TokenToNumber(const Token& tok) {
  NumberKind kind;
  switch (tok.kind()) {
    case TokenKind::kCharacter:
      kind = NumberKind::kCharacter;
      break;
    case TokenKind::kKeyword:
      kind = NumberKind::kBool;
      break;
    default:
      kind = NumberKind::kOther;
      break;
  }
  return module_->Make<Number>(tok.span(), *tok.GetValue(), kind,
                               /*type=*/nullptr);
}

absl::StatusOr<TypeRefOrAnnotation> Parser::ParseTypeRef(Bindings& bindings,
                                                         const Token& tok) {
  if (tok.kind() != TokenKind::kIdentifier) {
    return ParseErrorStatus(tok.span(), absl::StrFormat("Expected type; got %s",
                                                        tok.ToErrorString()));
  }
  VLOG(5) << "ParseTypeRef token " << tok.ToString();

  XLS_ASSIGN_OR_RETURN(bool peek_is_double_colon,
                       PeekTokenIs(TokenKind::kDoubleColon));
  if (peek_is_double_colon) {
    return ParseModTypeRef(bindings, tok);
  }
  XLS_ASSIGN_OR_RETURN(BoundNode type_def,
                       ResolveNodeWithIoObjectsCheck(bindings, tok));
  if (std::holds_alternative<NameDef*>(type_def)) {
    NameDef* name_def = std::get<NameDef*>(type_def);
    if (dynamic_cast<GenericTypeAnnotation*>(name_def->definer())) {
      VLOG(5) << "ParseTypeRef ResolveNode to GenericTypeAnnotation: "
              << name_def->definer()->ToString();

      return module_->Make<TypeVariableTypeAnnotation>(
          module_->Make<NameRef>(tok.span(), name_def->identifier(), name_def),
          /*internal=*/false);
    }
  }
  if (!IsOneOf<TypeAlias, EnumDef, SumDef, StructDef, ProcDef, UseTreeEntry>(
          ToAstNode(type_def))) {
    return ParseErrorStatus(
        tok.span(),
        absl::StrFormat(
            "Expected a type, but identifier '%s' doesn't resolve to "
            "a type, it resolved to a %s",
            *tok.GetValue(), BoundNodeGetTypeString(type_def)));
  }

  XLS_ASSIGN_OR_RETURN(TypeDefinition type_definition,
                       BoundNodeToTypeDefinition(type_def));
  return module_->Make<TypeRef>(tok.span(), type_definition);
}

absl::StatusOr<TypeAnnotation*> Parser::ParseTypeAnnotation(
    Bindings& bindings, std::optional<Token> first, bool allow_generic_type,
    bool impl_declaration_semantics) {
  XLS_ASSIGN_OR_RETURN(ExpressionDepthGuard expr_depth, BumpExpressionDepth());

  VLOG(5) << "ParseTypeAnnotation @ " << GetPos();
  if (!first.has_value()) {
    XLS_ASSIGN_OR_RETURN(first, PopToken());
  }
  const Token& tok = first.value();
  VLOG(5) << "ParseTypeAnnotation; popped: " << tok.ToString()
          << " is type keyword? " << tok.IsTypeKeyword();

  if (tok.IsKeyword(Keyword::kSelfType)) {
    if (!bindings.HasSelf()) {
      return ParseErrorStatus(tok.span(), kSelfOutsideImplError);
    }
    XLS_ASSIGN_OR_RETURN(bool peek_is_double_colon,
                         PeekTokenIs(TokenKind::kDoubleColon));
    if (peek_is_double_colon) {
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kDoubleColon));
      XLS_ASSIGN_OR_RETURN(
          Token type_name,
          PopTokenOrError(TokenKind::kIdentifier, &tok, "Self type-reference"));
      const Span span(tok.span().start(), type_name.span().limit());
      std::optional<TypeAnnotation*> self = bindings.GetImplSelf();
      if (!self.has_value()) {
        return ParseErrorStatus(tok.span(), kSelfMemberOutsideImplError);
      }
      auto* self_annot = module_->Make<SelfTypeAnnotation>(
          tok.span(), /*explicit_type=*/true, *self);
      auto* self_colon_ref =
          module_->Make<ColonRef>(span, self_annot, *type_name.GetValue());
      auto* type_ref = module_->Make<TypeRef>(span, self_colon_ref);
      return ParseTypeRefParametricsAndDims(bindings, span, type_ref,
                                            impl_declaration_semantics);
    }
    std::optional<TypeAnnotation*> self = bindings.GetImplSelf();
    return module_->Make<SelfTypeAnnotation>(
        tok.span(), /*explicit_type=*/true, self.has_value() ? *self : nullptr);
  }

  if (tok.IsTypeKeyword()) {  // Builtin types.
    Pos start_pos = tok.span().start();
    if (tok.GetKeyword() == Keyword::kType) {
      if (allow_generic_type) {
        return module_->Make<GenericTypeAnnotation>(tok.span());
      }
      return ParseErrorStatus(
          tok.span(),
          "Generic type keyword 'type' is not permitted in this context");
    }
    if (tok.GetKeyword() == Keyword::kChan) {
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOAngle));
      XLS_ASSIGN_OR_RETURN(TypeAnnotation * payload,
                           ParseTypeAnnotation(bindings));
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCAngle));

      XLS_ASSIGN_OR_RETURN(bool peek_is_obrack,
                           PeekTokenIs(TokenKind::kOBrack));
      std::optional<std::vector<Expr*>> dims;
      if (peek_is_obrack) {
        XLS_ASSIGN_OR_RETURN(dims, ParseDims(bindings));
      }

      XLS_ASSIGN_OR_RETURN(Token tok, PopToken());
      if (tok.kind() != TokenKind::kKeyword) {
        return ParseErrorStatus(
            tok.span(),
            absl::StrFormat(
                "Expected channel direction (\"in\" or \"out\"); got %s.",
                tok.ToString()));
      }
      if (tok.GetKeyword() != Keyword::kIn &&
          tok.GetKeyword() != Keyword::kOut) {
        return ParseErrorStatus(
            tok.span(),
            absl::StrFormat(
                "Expected channel direction (\"in\" or \"out\"); got %s.",
                tok.ToString()));
      }
      ChannelDirection direction = tok.GetKeyword() == Keyword::kIn
                                       ? ChannelDirection::kIn
                                       : ChannelDirection::kOut;

      Span span(start_pos, GetPos());
      return module_->Make<ChannelTypeAnnotation>(span, direction, payload,
                                                  dims);
    }

    Pos limit_pos = tok.span().limit();

    std::vector<Expr*> dims;
    XLS_ASSIGN_OR_RETURN(bool peek_is_obrack, PeekTokenIs(TokenKind::kOBrack));
    if (peek_is_obrack) {
      XLS_ASSIGN_OR_RETURN(dims, ParseDims(bindings, &limit_pos));
    }
    return MakeBuiltinTypeAnnotation(Span(start_pos, limit_pos), tok, dims);
  }

  if (tok.kind() == TokenKind::kOParen) {  // Tuple of types.
    auto parse_type_annotation = [this, &bindings] {
      return ParseTypeAnnotation(bindings);
    };
    XLS_ASSIGN_OR_RETURN(std::vector<TypeAnnotation*> types,
                         ParseCommaSeq<TypeAnnotation*>(parse_type_annotation,
                                                        TokenKind::kCParen));
    VLOG(5) << "ParseTypeAnnotation; got " << types.size() << " tuple members";

    Span span(tok.span().start(), GetPos());
    TypeAnnotation* type =
        module_->Make<TupleTypeAnnotation>(span, std::move(types));
    VLOG(5) << "ParseTypeAnnotation; result type: " << type->ToString();

    // Enable array of tuple type annotation.
    XLS_ASSIGN_OR_RETURN(bool peek_is_obrack, PeekTokenIs(TokenKind::kOBrack));
    if (peek_is_obrack) {
      XLS_ASSIGN_OR_RETURN(std::vector<Expr*> dims, ParseDims(bindings));
      for (Expr* dim : dims) {
        type = module_->Make<ArrayTypeAnnotation>(span, type, dim);
      }
    }
    return type;
  }

  // If the leader is not builtin and not a tuple, it's some form of type
  // reference.
  XLS_ASSIGN_OR_RETURN(TypeRefOrAnnotation type_ref,
                       ParseTypeRef(bindings, tok));
  return ParseTypeRefParametricsAndDims(bindings, tok.span(), type_ref,
                                        impl_declaration_semantics);
}

absl::StatusOr<TypeAnnotation*> Parser::ParseTypeRefParametricsAndDims(
    Bindings& bindings, const Span& span, TypeRefOrAnnotation type_ref,
    bool impl_declaration_semantics) {
  VLOG(5) << "ParseTypeRefParametricsAndDims @ " << GetPos();
  std::vector<ExprOrType> parametrics;
  XLS_ASSIGN_OR_RETURN(bool peek_is_oangle, PeekTokenIs(TokenKind::kOAngle));
  if (peek_is_oangle) {
    Bindings effective_bindings(&bindings);
    if (impl_declaration_semantics &&
        std::holds_alternative<TypeRef*>(type_ref)) {
      TypeDefinition def = std::get<TypeRef*>(type_ref)->type_definition();
      if (std::holds_alternative<StructDef*>(def) ||
          std::holds_alternative<ProcDef*>(def)) {
        StructDefBase* struct_or_proc =
            absl::down_cast<StructDefBase*>(ToAstNode(def));
        LoadParametricBindings(*struct_or_proc, effective_bindings);
      }
    }
    XLS_ASSIGN_OR_RETURN(parametrics, ParseParametrics(effective_bindings));
  }

  std::vector<Expr*> dims;
  XLS_ASSIGN_OR_RETURN(bool peek_is_obrack, PeekTokenIs(TokenKind::kOBrack));
  if (peek_is_obrack) {  // Array type annotation.
    XLS_ASSIGN_OR_RETURN(dims, ParseDims(bindings));
  }

  return MakeTypeRefTypeAnnotation(Span(span.start(), GetPos()), type_ref, dims,
                                   std::move(parametrics));
}

absl::StatusOr<NameRef*> Parser::ParseNameRef(Bindings& bindings,
                                              const Token* tok) {
  std::optional<Token> popped;
  if (tok == nullptr) {
    XLS_ASSIGN_OR_RETURN(
        popped, PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                                "Expected name reference identiifer"));
    tok = &popped.value();
  }

  XLS_RET_CHECK(tok->IsKindIn({TokenKind::kIdentifier, TokenKind::kKeyword}));

  if (tok->GetValue() == "_") {
    return ParseErrorStatus(
        tok->span(), "Wildcard pattern `_` cannot be used as a reference");
  }

  XLS_ASSIGN_OR_RETURN(BoundNode bn,
                       ResolveNodeWithIoObjectsCheck(bindings, *tok));
  AnyNameDef name_def = BoundNodeToAnyNameDef(bn);
  return module_->Make<NameRef>(tok->span(), *tok->GetValue(), name_def);
}

absl::StatusOr<BoundNode> Parser::ResolveNodeWithIoObjectsCheck(
    const Bindings& bindings, const Token& tok) {
  if (std::optional<BoundNode> bn = bindings.ResolveNode(*tok.GetValue());
      bn.has_value()) {
    return *bn;
  }
  if (!parse_fn_stubs_ &&
      !module_->attributes().contains(ModuleAttribute::kIoObjects) &&
      GetIoObjectBuiltins().contains(*tok.GetValue())) {
    return ParseErrorStatus(
        tok.span(), absl::StrFormat("`%s` requires #![feature(io_objects)]",
                                    *tok.GetValue()));
  }
  return bindings.ResolveNodeOrError(*tok.GetValue(), tok.span(), file_table());
}

absl::StatusOr<ColonRef*> Parser::ParseColonRef(Bindings& bindings,
                                                ColonRef::Subject subject,
                                                const Span& subject_span) {
  Pos start = subject_span.start();
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kDoubleColon));
  while (true) {
    XLS_ASSIGN_OR_RETURN(
        Token value_tok,
        PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                        "Expected colon-reference identifier"));
    Span span(start, GetPos());

    subject = ConvertToTvtaIfGeneric(subject);
    subject = module_->Make<ColonRef>(span, subject, *value_tok.GetValue());
    start = GetPos();
    XLS_ASSIGN_OR_RETURN(bool dropped_colon,
                         TryDropToken(TokenKind::kDoubleColon));
    if (dropped_colon) {
      continue;
    }
    return std::get<ColonRef*>(subject);
  }
}

absl::StatusOr<Expr*> Parser::ParseColonRefOrStructInstance(
    Bindings& bindings, ColonRef::Subject subject, const Span& subject_span,
    ExprRestrictions restrictions) {
  XLS_ASSIGN_OR_RETURN(ColonRef * colon_ref,
                       ParseColonRef(bindings, subject, subject_span));
  XLS_ASSIGN_OR_RETURN(bool peek_is_obrace, PeekTokenIs(TokenKind::kOBrace));
  if (peek_is_obrace && AllowsBracedStructLiteral(restrictions)) {
    auto* type_ref = module_->Make<TypeRef>(colon_ref->span(), colon_ref);
    XLS_ASSIGN_OR_RETURN(
        TypeAnnotation * type,
        MakeTypeRefTypeAnnotation(colon_ref->span(), type_ref,
                                  /*dims=*/{}, /*parametrics=*/{}));
    return ParseStructInstance(bindings, type);
  } else {
    return colon_ref;
  }
}

absl::StatusOr<Expr*> Parser::ParseCastOrEnumRefOrStructInstanceOrToken(
    Bindings& bindings, ExprRestrictions restrictions) {
  VLOG(5) << "ParseCastOrEnumRefOrStructInstanceOrToken @ " << GetPos()
          << " peek: " << PeekToken().value()->ToString();

  Token tok = PopTokenOrDie();
  XLS_ASSIGN_OR_RETURN(bool peek_is_double_colon,
                       PeekTokenIs(TokenKind::kDoubleColon));
  // Handle cases like `my_mod::some_val`, where the LHS is a module name.
  if (peek_is_double_colon && !tok.IsKeyword(Keyword::kSelfType)) {
    XLS_ASSIGN_OR_RETURN(NameRef * subject, ParseNameRef(bindings, &tok));
    return ParseColonRefOrStructInstance(bindings, subject, subject->span(),
                                         restrictions);
  }

  XLS_ASSIGN_OR_RETURN(TypeAnnotation * type,
                       ParseTypeAnnotation(bindings, tok));

  // After parsing the type, check again for `peek_is_double_colon` to catch
  // accessing impl members of parametric structs or sum constructors (e.g.,
  // `MyStruct<u32:5>::SOME_CONSTANT` or `MySum<u32:5>::Variant`).
  XLS_ASSIGN_OR_RETURN(peek_is_double_colon,
                       PeekTokenIs(TokenKind::kDoubleColon));
  // Note that `type_ref` may be a number of possibilities, one of which is
  // `Self::SOMETHING`. `self_ref` is purely `Self`.
  auto* type_ref = dynamic_cast<TypeRefTypeAnnotation*>(type);
  auto* self_ref = dynamic_cast<SelfTypeAnnotation*>(type);
  // Matches: `MyStruct::LIMIT` or `MyStruct<N>::LIMIT` (via type_ref),
  // or `Self::LIMIT` (via self_ref).
  if ((type_ref != nullptr || self_ref != nullptr) && peek_is_double_colon) {
    return type_ref != nullptr
               ? ParseColonRefOrStructInstance(bindings, type_ref, type->span(),
                                               restrictions)
               : ParseColonRefOrStructInstance(bindings, self_ref, type->span(),
                                               restrictions);
  }
  const bool is_match_subject =
      IsExprRestrictionEnabled(restrictions, ExprRestriction::kMatchSubject);
  // Handle cases like `Self::LIMIT` as a value expression (e.g. inside array
  // dimensions like `uN[Self::LIMIT]`). This initially parses as a
  // TypeRefTypeAnnotation wrapping a ColonRef, but is actually a value
  // reference and not a cast or struct instance.
  if (type_ref != nullptr) {
    TypeRefOrAnnotation type_def = type_ref->type_ref();
    if (std::holds_alternative<TypeRef*>(type_def)) {
      TypeRef* tr = std::get<TypeRef*>(type_def);
      TypeDefinition def = tr->type_definition();
      if (std::holds_alternative<ColonRef*>(def)) {
        XLS_ASSIGN_OR_RETURN(bool peek_is_colon,
                             PeekTokenIs(TokenKind::kColon));
        XLS_ASSIGN_OR_RETURN(bool peek_is_obrace,
                             PeekTokenIs(TokenKind::kOBrace));
        if (!peek_is_colon && (!peek_is_obrace || is_match_subject)) {
          return std::get<ColonRef*>(def);
        }
      }
    }
  }

  XLS_ASSIGN_OR_RETURN(bool peek_is_obrace, PeekTokenIs(TokenKind::kOBrace));
  if (peek_is_obrace) {
    if (AllowsBracedStructLiteral(restrictions)) {
      return ParseStructInstance(bindings, type);
    }

    if (is_match_subject) {
      return ParseErrorStatus(
          type->span(), "Parenthesize the struct literal in a match subject");
    }
    Transaction parse_struct_txn(this, &bindings);
    absl::Cleanup rollback_by_default([&parse_struct_txn] {
      if (!parse_struct_txn.completed()) {
        parse_struct_txn.Rollback();
      }
    });
    absl::StatusOr<Expr*> struct_instance =
        ParseStructInstance(*parse_struct_txn.bindings(), type);
    if (struct_instance.ok()) {
      XLS_ASSIGN_OR_RETURN(bool peek_is_dot, PeekTokenIs(TokenKind::kDot));
      if (peek_is_dot) {
        parse_struct_txn.Commit();
        return *struct_instance;
      }
    }
  }
  XLS_ASSIGN_OR_RETURN(bool peek_is_oparen, PeekTokenIs(TokenKind::kOParen));
  // Looks like a built-in function call with name overlapping with a type;
  // probably `token()`. Don't take this path if it would drop parametrics.
  if (peek_is_oparen &&
      (type_ref == nullptr || type_ref->parametrics().empty())) {
    return ParseNameRef(bindings, &tok);
  }
  return ParseCast(bindings, type);
}

absl::StatusOr<Expr*> Parser::ParseStructInstance(Bindings& bindings,
                                                  TypeAnnotation* type) {
  VLOG(5) << "ParseStructInstance @ " << GetPos();

  // Note: any explicit parametrics will be codified in the type we parse ahead
  // of the struct members.
  if (type == nullptr) {
    XLS_ASSIGN_OR_RETURN(type, ParseTypeAnnotation(bindings));
  }

  const Pos start_pos = GetPos();

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace, /*start=*/nullptr,
                                       "Opening brace for struct instance."));

  using StructInstanceMember = std::pair<std::string, Expr*>;
  auto parse_struct_member =
      [this, &bindings]() -> absl::StatusOr<StructInstanceMember> {
    XLS_ASSIGN_OR_RETURN(
        Token tok, PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                                   "Expected struct instance's member name"));
    XLS_ASSIGN_OR_RETURN(bool dropped_colon, TryDropToken(TokenKind::kColon));
    if (dropped_colon) {
      XLS_ASSIGN_OR_RETURN(Expr * e, ParseExpression(bindings));
      return std::make_pair(*tok.GetValue(), e);
    }

    XLS_ASSIGN_OR_RETURN(NameRef * name_ref, ParseNameRef(bindings, &tok));
    return std::make_pair(*tok.GetValue(), name_ref);
  };

  std::vector<StructInstanceMember> members;
  bool must_end = false;

  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_cbrace, TryDropToken(TokenKind::kCBrace));
    if (dropped_cbrace) {
      break;
    }
    if (must_end) {
      XLS_RETURN_IF_ERROR(
          DropTokenOrError(TokenKind::kCBrace, /*start=*/nullptr,
                           "Closing brace for struct instance."));
      break;
    }
    XLS_ASSIGN_OR_RETURN(bool dropped_double_dot,
                         TryDropToken(TokenKind::kDoubleDot));
    if (dropped_double_dot) {
      XLS_ASSIGN_OR_RETURN(Expr * splatted, ParseExpression(bindings));
      XLS_RETURN_IF_ERROR(DropTokenOrError(
          TokenKind::kCBrace, /*start=*/nullptr,
          "Closing brace after struct instance \"splat\" (..) expression."));
      Span span(start_pos, GetPos());
      return module_->Make<SplatStructInstance>(span, type, std::move(members),
                                                splatted);
    }

    XLS_ASSIGN_OR_RETURN(StructInstanceMember member, parse_struct_member());
    members.push_back(std::move(member));
    XLS_ASSIGN_OR_RETURN(bool dropped_comma, TryDropToken(TokenKind::kComma));
    must_end = !dropped_comma;
  }
  Span span(start_pos, GetPos());
  return module_->Make<StructInstance>(span, type, std::move(members));
}

absl::StatusOr<std::variant<NameRef*, ColonRef*>> Parser::ParseNameOrColonRef(
    Bindings& bindings, std::string_view context) {
  VLOG(5) << "ParseNameOrColonRef  @ " << GetPos() << " context: " << context;

  XLS_ASSIGN_OR_RETURN(Token tok, PopSelfOrIdentifier(context));
  XLS_ASSIGN_OR_RETURN(bool peek_is_double_colon,
                       PeekTokenIs(TokenKind::kDoubleColon));
  if (peek_is_double_colon) {
    XLS_ASSIGN_OR_RETURN(NameRef * subject, ParseNameRef(bindings, &tok));
    return ParseColonRef(bindings, subject, subject->span());
  }
  return ParseNameRef(bindings, &tok);
}

absl::StatusOr<Token> Parser::PopSelfOrIdentifier(std::string_view context) {
  XLS_ASSIGN_OR_RETURN(bool is_self, PeekTokenIs(Keyword::kSelf));
  if (is_self) {
    return PopTokenOrError(TokenKind::kKeyword,
                           /*start=*/nullptr, context);
  }
  if (parse_fn_stubs_) {
    // Allow "token" as an identifier, for parsing builtin stubs.
    XLS_ASSIGN_OR_RETURN(bool is_token, PeekTokenIs(Keyword::kToken));
    if (is_token) {
      return PopTokenOrError(TokenKind::kKeyword, /*start=*/nullptr, context);
    }
  }
  return PopTokenOrError(TokenKind::kIdentifier,
                         /*start=*/nullptr, context);
}

absl::StatusOr<NameDef*> Parser::ParseNameDefNoBind() {
  XLS_ASSIGN_OR_RETURN(Token tok,
                       PopSelfOrIdentifier("Expected name (definition)"));
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, TokenToNameDef(tok));
  return name_def;
}

absl::StatusOr<NameDef*> Parser::ParseNameDef(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDefNoBind());
  XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, bindings));
  bindings.Add(name_def->identifier(), name_def);
  return name_def;
}

absl::Status Parser::CheckForParametricShadowing(
    const NameDef* name_def, const Bindings& bindings) const {
  if (const NameDef* parametric =
          bindings.GetParametricBinding(name_def->identifier());
      parametric != nullptr) {
    return ParseErrorStatus(
        name_def->span(),
        absl::StrFormat("Cannot shadow parametric binding `%s` defined at %s",
                        name_def->identifier(),
                        parametric->span().ToString(file_table())));
  }
  return absl::OkStatus();
}

absl::StatusOr<PatternTree> Parser::ParseNameDefPattern(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(Token start, PopTokenOrError(TokenKind::kOParen));

  auto parse_binding_pattern_member = [&bindings,
                                       this]() -> absl::StatusOr<PatternTree> {
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
    if (peek->kind() == TokenKind::kOParen) {
      XLS_ASSIGN_OR_RETURN(ExpressionDepthGuard expr_depth,
                           BumpExpressionDepth());
      return ParseNameDefPattern(bindings);
    }
    XLS_ASSIGN_OR_RETURN(auto name_def, ParseNameDefOrWildcard(bindings));
    return WidenVariantTo<PatternTree>(name_def);
  };

  XLS_ASSIGN_OR_RETURN(std::vector<PatternTree> branches,
                       ParseCommaSeq<PatternTree>(parse_binding_pattern_member,
                                                  TokenKind::kCParen));
  PatternTree pattern = module_->Make<TuplePattern>(
      Span(start.span().start(), GetPos()), std::move(branches));

  XLS_RETURN_IF_ERROR(CheckPatternBindings(pattern));
  return pattern;
}

absl::StatusOr<StructPattern*> Parser::ParseStructLetPattern(
    Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(TypeAnnotation * type, ParseTypeAnnotation(bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace));
  std::vector<StructPattern::Field> fields;
  absl::flat_hash_map<std::string, Span> seen;
  std::optional<Span> rest_span;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool done, TryDropToken(TokenKind::kCBrace));
    if (done) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<Token> rest,
                         TryPopToken(TokenKind::kDoubleDot));
    if (rest.has_value()) {
      XLS_ASSIGN_OR_RETURN(bool last, TryDropToken(TokenKind::kCBrace));
      if (!last) {
        return ParseErrorStatus(
            rest->span(), "`..` must be the last item in a struct pattern.");
      }
      rest_span = rest->span();
      break;
    }
    XLS_ASSIGN_OR_RETURN(Token field, PopTokenOrError(TokenKind::kIdentifier));
    std::string name = *field.GetValue();
    auto [it, inserted] = seen.try_emplace(name, field.span());
    if (!inserted) {
      // Both spans go in the payload. ParseErrorStatus would also put the
      // primary span in the message, duplicating it in the rendered error.
      absl::Status status = absl::InvalidArgumentError(absl::StrFormat(
          "ParseError: Duplicate field `%s` in struct pattern; first specified "
          "at %s.",
          name, it->second.start().ToStringNoFile()));
      AddSpanToStatusPayload(status, field.span(), file_table());
      AddSpanToStatusPayload(status, it->second, file_table());
      return status;
    }
    XLS_ASSIGN_OR_RETURN(bool renamed, TryDropToken(TokenKind::kColon));
    Token binding = field;
    if (renamed) {
      XLS_ASSIGN_OR_RETURN(
          binding, PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                                   "Expected binding name"));
    }
    PatternTree pattern;
    if (binding.IsIdentifier("_")) {
      pattern = module_->Make<WildcardPattern>(binding.span());
    } else {
      XLS_ASSIGN_OR_RETURN(NameDef * def, TokenToNameDef(binding));
      XLS_RETURN_IF_ERROR(CheckForParametricShadowing(def, bindings));
      bindings.Add(def->identifier(), def);
      pattern = def;
    }
    fields.push_back(
        {name, pattern,
         renamed ? std::make_optional(field.span()) : std::nullopt});
    XLS_ASSIGN_OR_RETURN(bool comma, TryDropToken(TokenKind::kComma));
    if (!comma) {
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrace));
      break;
    }
  }
  auto* pattern = module_->Make<StructPattern>(
      Span(type->span().start(), GetPos()), std::move(fields), type, rest_span);
  XLS_RETURN_IF_ERROR(CheckPatternBindings(pattern));
  return pattern;
}

absl::Status Parser::CheckPatternBindings(const PatternTree& pattern) const {
  // Check that the name definitions are unique -- can't bind the same name
  // multiple times in one destructuring assignment.
  std::vector<NameDef*> name_defs = GetPatternNameDefs(pattern);
  absl::flat_hash_map<std::string_view, NameDef*> seen;
  for (NameDef* name_def : name_defs) {
    if (!seen.insert({name_def->identifier(), name_def}).second) {
      return ParseErrorStatus(
          name_def->span(),
          absl::StrFormat(
              "Name '%s' is defined twice in this pattern; previously @ %s",
              name_def->identifier(),
              seen[name_def->identifier()]->span().ToString(file_table())));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<Array*> Parser::ParseArray(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(Token start_tok, PopTokenOrError(TokenKind::kOBrack));

  struct EllipsisSentinel {
    Span span;
  };

  using ExprOrEllipsis = std::variant<Expr*, EllipsisSentinel>;
  auto parse_ellipsis_or_expression =
      [this, &bindings]() -> absl::StatusOr<ExprOrEllipsis> {
    XLS_ASSIGN_OR_RETURN(bool peek_is_ellipsis,
                         PeekTokenIs(TokenKind::kEllipsis));
    if (peek_is_ellipsis) {
      Token tok = PopTokenOrDie();
      return EllipsisSentinel{tok.span()};
    }
    return ParseExpression(bindings);
  };
  auto get_span = [](const ExprOrEllipsis& e) {
    if (std::holds_alternative<Expr*>(e)) {
      return std::get<Expr*>(e)->span();
    }
    return std::get<EllipsisSentinel>(e).span;
  };

  Pos cbrack_pos;
  XLS_ASSIGN_OR_RETURN(
      std::vector<ExprOrEllipsis> members,
      ParseCommaSeq<ExprOrEllipsis>(parse_ellipsis_or_expression,
                                    {TokenKind::kCBrack}, &cbrack_pos));
  std::vector<Expr*> exprs;
  bool has_trailing_ellipsis = false;
  for (int64_t i = 0; i < members.size(); ++i) {
    const ExprOrEllipsis& member = members[i];
    if (std::holds_alternative<EllipsisSentinel>(member)) {
      if (i + 1 == members.size()) {
        has_trailing_ellipsis = true;
        members.pop_back();
      } else {
        return ParseErrorStatus(get_span(member),
                                "Ellipsis may only be in trailing position.");
      }
    } else {
      exprs.push_back(std::get<Expr*>(member));
    }
  }

  Span span(start_tok.span().start(), cbrack_pos);
  return module_->Make<Array>(span, std::move(exprs), has_trailing_ellipsis);
}

absl::StatusOr<ExprOrType> Parser::MaybeParseCast(Bindings& bindings,
                                                  TypeAnnotation* type) {
  XLS_ASSIGN_OR_RETURN(const bool peek_is_colon,
                       PeekTokenIs(TokenKind::kColon));
  if (peek_is_colon) {
    return ParseCast(bindings, type);
  }
  return type;
}

absl::StatusOr<Expr*> Parser::ParseCast(Bindings& bindings,
                                        TypeAnnotation* type) {
  VLOG(5) << "ParseCast @ " << GetPos()
          << " type: " << (type == nullptr ? "<null>" : type->ToString());

  if (type == nullptr) {
    absl::StatusOr<TypeAnnotation*> type_status = ParseTypeAnnotation(bindings);
    if (type_status.status().ok()) {
      type = type_status.value();
    } else {
      PositionalErrorData data =
          GetPositionalErrorData(type_status.status(), std::nullopt,
                                 file_table())
              .value();
      return ParseErrorStatus(
          data.spans[0],
          absl::StrFormat("Expected a type as part of a cast expression: %s",
                          data.message));
    }
  }

  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kColon, /*start=*/nullptr,
                       "Expect colon after type annotation in cast"));
  XLS_ASSIGN_OR_RETURN(Expr * term, ParseTerm(bindings, kNoRestrictions));
  if (IsOneOf<Number, Array>(term)) {
    if (auto* n = dynamic_cast<Number*>(term)) {
      n->SetTypeAnnotation(type);
      // We just added a type annotation - a new child node - to `n`.
      n->SetParentage();
    } else {
      auto* a = dynamic_cast<Array*>(term);
      a->set_type_annotation(type);
      a->SetParentage();
    }
    return term;
  }

  // This handles the case where we're trying to make a tuple constant that has
  // an explicitly annotated type; e.g.
  //
  // ```dslx
  // const MY_TUPLE = (u32, u64):(u32:32, u64:64);
  // ```
  if (auto* tuple = dynamic_cast<XlsTuple*>(term);
      tuple != nullptr && std::all_of(tuple->members().begin(),
                                      tuple->members().end(), IsConstant)) {
    return term;
  }

  return ParseErrorStatus(
      type->span(),
      "Old-style cast only permitted for constant arrays/tuples "
      "and literal numbers.");
}

absl::StatusOr<Expr*> Parser::ParseBinopChain(
    const std::function<absl::StatusOr<Expr*>()>& sub_production,
    std::variant<absl::Span<TokenKind const>, absl::Span<Keyword const>>
        target_tokens) {
  XLS_ASSIGN_OR_RETURN(Expr * lhs, sub_production());
  while (true) {
    bool peek_in_targets;
    if (std::holds_alternative<absl::Span<TokenKind const>>(target_tokens)) {
      XLS_ASSIGN_OR_RETURN(
          peek_in_targets,
          PeekTokenIn(std::get<absl::Span<TokenKind const>>(target_tokens)));
    } else {
      XLS_ASSIGN_OR_RETURN(
          peek_in_targets,
          PeekKeywordIn(std::get<absl::Span<Keyword const>>(target_tokens)));
    }
    if (peek_in_targets) {
      Token op = PopTokenOrDie();
      XLS_ASSIGN_OR_RETURN(Expr * rhs, sub_production());
      XLS_ASSIGN_OR_RETURN(BinopKind kind,
                           BinopKindFromString(TokenKindToString(op.kind())));
      Span span(lhs->span().start(), rhs->span().limit());
      lhs = module_->Make<Binop>(span, kind, lhs, rhs, op.span());
    } else {
      break;
    }
  }
  return lhs;
}

absl::StatusOr<Expr*> Parser::ParseLogicalAndExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  VLOG(5) << "ParseLogicalAndExpression @ " << GetPos();
  std::initializer_list<TokenKind> kinds = {TokenKind::kDoubleAmpersand};
  return ParseBinopChain(
      [this, &bindings, restrictions] {
        return ParseComparisonExpression(bindings, restrictions);
      },
      kinds);
}

absl::StatusOr<Expr*> Parser::ParseLogicalOrExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  VLOG(5) << "ParseLogicalOrExpression @ " << GetPos();
  static const std::initializer_list<TokenKind> kinds = {TokenKind::kDoubleBar};
  return ParseBinopChain(
      [this, &bindings, restrictions] {
        return ParseLogicalAndExpression(bindings, restrictions);
      },
      kinds);
}

absl::StatusOr<Expr*> Parser::ParseStrongArithmeticExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  auto sub_production = [&]() -> absl::StatusOr<Expr*> {
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
    bool peek_is_if = peek->IsKeyword(Keyword::kIf);
    if (peek->IsKeyword(Keyword::kConst)) {
      XLS_ASSIGN_OR_RETURN(const Token* peek_1, PeekToken(1));
      peek_is_if = (peek_1->IsKeyword(Keyword::kIf));
    }
    XLS_ASSIGN_OR_RETURN(
        Expr * lhs, peek_is_if ? ParseConditionalNode(bindings, restrictions)
                               : ParseTerm(bindings, restrictions));
    return TryParseCastAsAndRhs(lhs, bindings, restrictions);
  };
  return ParseBinopChain(sub_production, kStrongArithmeticKinds);
}

absl::StatusOr<Expr*> Parser::ParseWeakArithmeticExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  auto sub_production = [&] {
    return ParseStrongArithmeticExpression(bindings, restrictions);
  };
  return ParseBinopChain(sub_production, kWeakArithmeticKinds);
}

absl::StatusOr<Expr*> Parser::ParseBitwiseExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  auto sub_production = [&] {
    return ParseWeakArithmeticExpression(bindings, restrictions);
  };
  return ParseBinopChain(sub_production, kBitwiseKinds);
}

absl::StatusOr<Expr*> Parser::ParseAndExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  static const std::initializer_list<TokenKind> amp = {TokenKind::kAmpersand};
  auto sub_production = [&] {
    return ParseBitwiseExpression(bindings, restrictions);
  };
  return ParseBinopChain(sub_production, amp);
}

absl::StatusOr<Expr*> Parser::ParseXorExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  static const std::initializer_list<TokenKind> hat = {TokenKind::kHat};
  return ParseBinopChain(
      [this, &bindings, restrictions] {
        return ParseAndExpression(bindings, restrictions);
      },
      hat);
}

absl::StatusOr<Expr*> Parser::ParseOrExpression(Bindings& bindings,
                                                ExprRestrictions restrictions) {
  std::initializer_list<TokenKind> bar = {TokenKind::kBar};
  return ParseBinopChain(
      [this, &bindings, restrictions] {
        return ParseXorExpression(bindings, restrictions);
      },
      bar);
}

absl::StatusOr<Expr*> Parser::ParseComparisonExpression(
    Bindings& bindings, ExprRestrictions restrictions) {
  VLOG(5) << "ParseComparisonExpression @ " << GetPos() << " peek: `"
          << PeekToken().value()->ToString()
          << "` restrictions: " << ExprRestrictionsToString(restrictions);
  XLS_ASSIGN_OR_RETURN(Expr * lhs, ParseOrExpression(bindings, restrictions));
  while (true) {
    VLOG(5) << "ParseComparisonExpression; lhs: `" << lhs->ToString()
            << "` peek: `" << PeekToken().value()->ToString() << "`";
    XLS_ASSIGN_OR_RETURN(bool peek_in_targets, PeekTokenIn(kComparisonKinds));
    if (!peek_in_targets) {
      VLOG(5) << "Peek is not in comparison kinds.";
      break;
    }

    Token op = PopTokenOrDie();
    XLS_ASSIGN_OR_RETURN(BinopKind kind,
                         BinopKindFromString(TokenKindToString(op.kind())));
    XLS_ASSIGN_OR_RETURN(Expr * rhs, ParseOrExpression(bindings, restrictions));
    if (!lhs->in_parens() && IsComparisonBinopKind(lhs) &&
        GetBinopComparisonKinds().contains(kind)) {
      return ParseErrorStatus(op.span(),
                              "comparison operators cannot be chained");
    }
    Span span(lhs->span().start(), rhs->span().limit());
    lhs = module_->Make<Binop>(span, kind, lhs, rhs, op.span());
  }
  VLOG(5) << "ParseComparisonExpression; result: `" << lhs->ToString() << "`";
  return lhs;
}

absl::StatusOr<PatternTree> Parser::ParsePattern(Bindings& bindings,
                                                 bool within_tuple_pattern) {
  XLS_ASSIGN_OR_RETURN(ExpressionDepthGuard depth_guard, BumpExpressionDepth());

  XLS_ASSIGN_OR_RETURN(std::optional<Token> oparen,
                       TryPopToken(TokenKind::kOParen));
  if (oparen.has_value()) {
    XLS_ASSIGN_OR_RETURN(TuplePattern * tuple,
                         ParseTuplePattern(oparen->span().start(), bindings));
    return tuple;
  }

  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  if (peek->kind() == TokenKind::kIdentifier) {
    XLS_ASSIGN_OR_RETURN(Token tok, PopTokenOrError(TokenKind::kIdentifier));
    if (*tok.GetValue() == "_") {
      return module_->Make<WildcardPattern>(tok.span());
    }
    // TODO: https://github.com/google/xls/issues/1459 - Handle rest-of-tuple.
    XLS_ASSIGN_OR_RETURN(bool peek_is_double_colon,
                         PeekTokenIs(TokenKind::kDoubleColon));
    auto make_constructor_pattern =
        [&](ColonRef* constructor_ref) -> absl::StatusOr<PatternTree> {
      XLS_ASSIGN_OR_RETURN(bool peek_is_oparen,
                           PeekTokenIs(TokenKind::kOParen));
      if (peek_is_oparen) {
        XLS_ASSIGN_OR_RETURN(
            SumVariantPayloadPattern * pattern,
            ParseTupleSumVariantPayloadPattern(bindings, constructor_ref));
        return pattern;
      }
      XLS_ASSIGN_OR_RETURN(bool peek_is_obrace,
                           PeekTokenIs(TokenKind::kOBrace));
      if (peek_is_obrace) {
        XLS_ASSIGN_OR_RETURN(
            SumVariantPayloadPattern * pattern,
            ParseStructSumVariantPayloadPattern(bindings, constructor_ref));
        return pattern;
      }
      return constructor_ref;
    };
    if (bindings.ResolveNodeIsTypeDefinition(*tok.GetValue()) &&
        !peek_is_double_colon) {
      XLS_ASSIGN_OR_RETURN(TypeAnnotation * type,
                           ParseTypeAnnotation(bindings, tok));
      auto* type_ref = dynamic_cast<TypeRefTypeAnnotation*>(type);
      XLS_ASSIGN_OR_RETURN(bool type_is_constructor_ref,
                           PeekTokenIs(TokenKind::kDoubleColon));
      if (type_ref != nullptr && type_is_constructor_ref) {
        XLS_ASSIGN_OR_RETURN(
            ColonRef * colon_ref,
            ParseColonRef(bindings, type_ref, type_ref->span()));
        return make_constructor_pattern(colon_ref);
      }
      return ParseErrorStatus(
          type->span(),
          absl::StrFormat("Expected constructor pattern after sum type; got %s",
                          type->ToString()));
    }
    if (peek_is_double_colon) {
      XLS_ASSIGN_OR_RETURN(NameRef * subject, ParseNameRef(bindings, &tok));
      XLS_ASSIGN_OR_RETURN(ColonRef * colon_ref,
                           ParseColonRef(bindings, subject, subject->span()));
      return make_constructor_pattern(colon_ref);
    }

    std::string identifier = tok.GetValue().value();
    if (std::optional<BoundNode> resolved = bindings.ResolveNode(identifier);
        resolved.has_value()) {
      AnyNameDef any_name_def =
          bindings.ResolveNameOrNullopt(identifier).value();
      NameRef* ref =
          module_->Make<NameRef>(tok.span(), identifier, any_name_def);
      return ref;
    }

    // If the name is not bound, this pattern is creating a binding.
    XLS_ASSIGN_OR_RETURN(NameDef * name_def, TokenToNameDef(tok));
    bindings.Add(name_def->identifier(), name_def);
    return name_def;
  }

  if (peek->kind() == TokenKind::kDoubleDot) {
    if (!within_tuple_pattern) {
      return ParseErrorStatus(
          peek->span(),
          "`..` patterns are not allowed outside of a tuple pattern");
    }
    XLS_ASSIGN_OR_RETURN(Token rest, PopTokenOrError(TokenKind::kDoubleDot));
    return module_->Make<RestOfTuple>(rest.span());
  }

  if (peek->IsKindIn({TokenKind::kNumber, TokenKind::kCharacter, Keyword::kTrue,
                      Keyword::kFalse}) ||
      (peek->IsTypeKeyword() && !peek->IsKeyword(Keyword::kType))) {
    XLS_ASSIGN_OR_RETURN(Number * number, ParseNumber(bindings));
    XLS_ASSIGN_OR_RETURN(bool peek_is_double_dot,
                         PeekTokenIs(TokenKind::kDoubleDot));
    XLS_ASSIGN_OR_RETURN(bool peek_is_double_dot_equals,
                         PeekTokenIs(TokenKind::kDoubleDotEquals));
    if (peek_is_double_dot || peek_is_double_dot_equals) {
      XLS_RETURN_IF_ERROR(DropToken());
      XLS_ASSIGN_OR_RETURN(Number * limit, ParseNumber(bindings));
      auto* range = module_->Make<Range>(
          Span(number->span().start(), limit->span().limit()), number,
          peek_is_double_dot_equals, limit, /*in_parens=*/false,
          /*pattern_semantics=*/true);
      return range;
    }
    return number;
  }

  return ParseErrorStatus(
      peek->span(),
      absl::StrFormat("Expected pattern; got %s", peek->ToErrorString()));
}

absl::StatusOr<Match*> Parser::ParseMatch(Bindings& bindings, bool is_const) {
  if (is_const) {
    XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kConst));
  }
  XLS_ASSIGN_OR_RETURN(Token match, PopKeywordOrError(Keyword::kMatch));
  // In `match E::Unit {}`, the braces belong to the arms. A constructor
  // with a braced payload can be written as `match (E::V { x: v }) { ... }`.
  XLS_ASSIGN_OR_RETURN(
      Expr * matched,
      ParseExpression(bindings,
                      MakeRestrictions({ExprRestriction::kMatchSubject})));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace));

  std::vector<MatchArm*> arms;
  bool must_end = false;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_cbrace, TryDropToken(TokenKind::kCBrace));
    if (dropped_cbrace) {
      break;
    }
    if (must_end) {
      XLS_RETURN_IF_ERROR(
          DropTokenOrError(TokenKind::kCBrace, /*start=*/nullptr,
                           "Expected '}' because no ',' was seen to indicate "
                           "an additional match case."));
      break;
    }
    auto reject_pattern_bindings =
        [this](const Span& pattern_span,
               const Bindings& pattern_bindings) -> absl::Status {
      std::vector<std::string> locals =
          MapKeysSorted(pattern_bindings.local_bindings());
      return ParseErrorStatus(
          pattern_span,
          absl::StrFormat("Cannot bind names in a match arm with multiple "
                          "patterns; bound: %s",
                          absl::StrJoin(locals, ", ")));
    };

    Bindings arm_bindings(&bindings);
    Bindings first_pattern_bindings(&arm_bindings);
    XLS_ASSIGN_OR_RETURN(
        PatternTree first_pattern,
        ParsePattern(first_pattern_bindings, /*within_tuple_pattern=*/false));
    const Span first_pattern_span(GetPatternSpan(first_pattern).start(),
                                  GetPos());
    std::vector<PatternTree> patterns = {first_pattern};
    bool has_multiple_patterns = false;
    while (true) {
      XLS_ASSIGN_OR_RETURN(bool dropped_bar, TryDropToken(TokenKind::kBar));
      if (!dropped_bar) {
        break;
      }
      has_multiple_patterns = true;
      if (first_pattern_bindings.HasLocalBindings()) {
        // TODO: Lift this Phase 1 restriction once OR-pattern arms have shared
        // binding semantics. A multi-pattern arm should be allowed when every
        // alternative binds the exact same set of names and those names have
        // the same inferred types in every alternative. Until then, reject
        // bindings in multi-pattern arms so an arm body cannot reference a name
        // that exists only for some alternatives.
        return reject_pattern_bindings(first_pattern_span,
                                       first_pattern_bindings);
      }
      Bindings pattern_bindings(&arm_bindings);
      XLS_ASSIGN_OR_RETURN(
          PatternTree pattern,
          ParsePattern(pattern_bindings, /*within_tuple_pattern=*/false));
      if (pattern_bindings.HasLocalBindings()) {
        return reject_pattern_bindings(GetPatternSpan(pattern),
                                       pattern_bindings);
      }
      patterns.push_back(pattern);
    }
    if (!has_multiple_patterns) {
      arm_bindings.ConsumeChild(&first_pattern_bindings);
    }
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kFatArrow));
    XLS_ASSIGN_OR_RETURN(Expr * rhs, ParseExpression(arm_bindings));

    // The span of the match arm is from the start of the pattern to the end of
    // the RHS expression.
    Span span(GetPatternSpan(patterns[0]).start(), rhs->span().limit());

    MatchArm* arm = module_->Make<MatchArm>(span, std::move(patterns), rhs);
    for (const PatternTree& pattern : arm->patterns()) {
      for (NameDef* name_def : GetPatternNameDefs(pattern)) {
        name_def->set_definer(arm);
      }
    }
    arms.push_back(arm);
    XLS_ASSIGN_OR_RETURN(bool dropped_comma, TryDropToken(TokenKind::kComma));
    must_end = !dropped_comma;
  }
  Span span(match.span().start(), GetPos());
  return module_->Make<Match>(span, matched, std::move(arms),
                              /*in_parens=*/false, is_const);
}

absl::StatusOr<UseTreeEntry*> Parser::ParseUseTreeEntry(Bindings& bindings) {
  // Get the identifier for this level of the tree.
  XLS_ASSIGN_OR_RETURN(Token tok, PopTokenOrError(TokenKind::kIdentifier));
  std::string identifier = *tok.GetValue();

  // The next level of the tree can be peer subtrees, or a single child.
  // If the next level is present it is indicated by a `::`.
  XLS_ASSIGN_OR_RETURN(bool saw_double_colon,
                       TryDropToken(TokenKind::kDoubleColon));
  if (!saw_double_colon) {
    // Must be a leaf, as we see no subsequent `::` to indicate there is a
    // subsequent level.
    XLS_ASSIGN_OR_RETURN(NameDef * name_def, TokenToNameDef(tok));
    auto* use_tree_entry = module_->Make<UseTreeEntry>(name_def, tok.span());
    XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, bindings));
    bindings.Add(name_def->identifier(), use_tree_entry);
    name_def->set_definer(use_tree_entry);
    return use_tree_entry;
  }

  // If we've gotten here we know there's a next level, we're just looking to
  // see if it's peer subtrees or a single subtree.
  XLS_ASSIGN_OR_RETURN(bool saw_obrace, TryDropToken(TokenKind::kOBrace));
  if (saw_obrace) {
    // Multiple peer subtrees -- present as children (subtrees) to make this
    // level.
    std::vector<UseTreeEntry*> children;
    while (true) {
      XLS_ASSIGN_OR_RETURN(UseTreeEntry * child, ParseUseTreeEntry(bindings));
      children.push_back(child);
      XLS_ASSIGN_OR_RETURN(bool saw_cbrace, TryDropToken(TokenKind::kCBrace));
      if (saw_cbrace) {
        break;
      }
      XLS_RETURN_IF_ERROR(DropTokenOrError(
          TokenKind::kComma, /*start=*/nullptr,
          "Expect a ',' to separate multiple entries in a `use` statement"));
    }
    return module_->Make<UseTreeEntry>(
        UseInteriorEntry{identifier, std::move(children)}, tok.span());
  }

  // Must be a single child in the subsequent level -- we recurse here to look
  // for additional levels after it.
  XLS_ASSIGN_OR_RETURN(UseTreeEntry * child, ParseUseTreeEntry(bindings));
  std::vector<UseTreeEntry*> children;
  children.reserve(1);
  children.push_back(std::move(child));
  return module_->Make<UseTreeEntry>(
      UseInteriorEntry{identifier, std::move(children)}, tok.span());
}

absl::StatusOr<Use*> Parser::ParseUse(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(Token kw, PopKeywordOrError(Keyword::kUse));

  XLS_ASSIGN_OR_RETURN(bool peek_is_obrace, PeekTokenIs(TokenKind::kOBrace));
  if (peek_is_obrace) {
    // `use { ... }`
    return ParseErrorStatus(
        Span(kw.span().start(), GetPos()),
        "Cannot `use` multiple modules in one statement; e.g. `use {foo, bar}` "
        "is not allowed -- please break into multiple statements");
  }

  XLS_ASSIGN_OR_RETURN(UseTreeEntry * root, ParseUseTreeEntry(bindings));
  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kSemi, /*start=*/&kw,
                       "Expect a ';' at end of `use` statement"));
  Span span(kw.span().start(), GetPos());
  return module_->Make<Use>(span, *root);
}

absl::StatusOr<Import*> Parser::ParseImport(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(Token kw, PopKeywordOrError(Keyword::kImport));
  XLS_ASSIGN_OR_RETURN(Token first_tok,
                       PopTokenOrError(TokenKind::kIdentifier));
  std::vector<Token> toks = {first_tok};
  std::vector<std::string> subject = {*first_tok.GetValue()};
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_dot, TryDropToken(TokenKind::kDot));
    if (!dropped_dot) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(Token tok, PopTokenOrError(TokenKind::kIdentifier));
    toks.push_back(tok);
    subject.push_back(*tok.GetValue());
  }

  XLS_ASSIGN_OR_RETURN(bool dropped_as, TryDropKeyword(Keyword::kAs));
  NameDef* name_def;
  std::optional<std::string> alias;
  if (dropped_as) {
    XLS_ASSIGN_OR_RETURN(name_def, ParseNameDef(bindings));
    alias = name_def->identifier();
  } else {
    XLS_ASSIGN_OR_RETURN(name_def, TokenToNameDef(toks.back()));
    XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, bindings));
  }

  if (std::optional<ModuleMember*> existing_member =
          module_->FindMemberWithName(name_def->identifier())) {
    const std::optional<Span> maybe_span =
        ToAstNode(*existing_member.value())->GetSpan();
    std::string span_str = maybe_span.has_value()
                               ? " at " + maybe_span->ToString(file_table())
                               : "";
    return ParseErrorStatus(
        name_def->span(),
        absl::StrFormat("Import of `%s` is shadowing an existing definition%s",
                        name_def->identifier(), span_str));
  }

  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kSemi, /*start=*/&kw,
                       /*context=*/"Expect an ';' at end of import statement"));
  Span span(kw.span().start(), GetPos());
  auto* import = module_->Make<Import>(span, subject, *name_def, alias);
  name_def->set_definer(import);
  bindings.Add(name_def->identifier(), import);
  return import;
}

absl::StatusOr<Function*> Parser::ParseFunctionInternal(
    const Pos& start_pos, bool is_public, Bindings& outer_bindings) {
  XLS_ASSIGN_OR_RETURN(Token fn_tok, PopKeywordOrError(Keyword::kFn));

  // Do not add the function name to bindings until after the signature is
  // parsed; this prevents self-references inside the signature (e.g., in
  // return type or parametric defaults).
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDefNoBind());
  XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, outer_bindings));

  Bindings bindings(&outer_bindings);
  bindings.NoteFunctionScoped();

  XLS_ASSIGN_OR_RETURN(bool dropped_oangle, TryDropToken(TokenKind::kOAngle));
  std::vector<ParametricBinding*> parametric_bindings;
  if (dropped_oangle) {  // Parametric.
    XLS_ASSIGN_OR_RETURN(parametric_bindings,
                         ParseParametricBindings(bindings));
  }

  XLS_ASSIGN_OR_RETURN(std::vector<Param*> params, ParseParams(bindings));

  XLS_ASSIGN_OR_RETURN(bool dropped_arrow, TryDropToken(TokenKind::kArrow));
  TypeAnnotation* return_type = nullptr;
  if (dropped_arrow) {
    XLS_ASSIGN_OR_RETURN(return_type, ParseTypeAnnotation(bindings));
  }

  StatementBlock* body = nullptr;

  // Make the function name visible only after we've finished parsing the
  // signature (parametrics, parameters, and optional return type). This
  // prevents referencing the function itself from within its own signature.
  outer_bindings.Add(name_def->identifier(), name_def);
  bindings.Add(name_def->identifier(), name_def);

  bool stub = false;
  if (bindings.IsInTrait() || parse_fn_stubs_) {
    // A trait function must be a stub.
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kSemi));
    stub = true;
    body = module_->Make<StatementBlock>(Span(start_pos, GetPos()),
                                         std::vector<Statement*>{},
                                         /*trailing_semi=*/true);
  } else {
    XLS_ASSIGN_OR_RETURN(body, ParseBlockExpression(bindings));
  }
  Function* f = module_->Make<Function>(
      Span(start_pos, GetPos()), name_def, std::move(parametric_bindings),
      params, return_type, body, FunctionTag::kNormal, is_public, stub);
  name_def->set_definer(f);
  return f;
}

absl::StatusOr<XlsTuple*> Parser::ParseTupleRemainder(const Pos& start_pos,
                                                      Expr* first,
                                                      Bindings& bindings) {
  VLOG(5) << "ParseTupleRemainder @ " << GetPos();
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kComma));
  auto parse_expression = [this, &bindings]() -> absl::StatusOr<Expr*> {
    return ParseExpression(bindings);
  };
  bool saw_trailing_comma = false;
  XLS_ASSIGN_OR_RETURN(
      std::vector<Expr*> es,
      ParseCommaSeq<Expr*>(parse_expression, TokenKind::kCParen, nullptr,
                           &saw_trailing_comma));
  if (es.empty()) {
    // If ParseCommaSeq ends up not parsing anything, we need to remember that
    // there was a comma before ParseCommaSeq was called.
    saw_trailing_comma = true;
  }
  es.insert(es.begin(), first);
  Span span(start_pos, GetPos());
  return module_->Make<XlsTuple>(span, std::move(es), saw_trailing_comma);
}

absl::StatusOr<Expr*> Parser::ParseTermLhsParenthesized(
    Bindings& outer_bindings, const Pos& start_pos) {
  Expr* lhs = nullptr;
  Token oparen = PopTokenOrDie();
  XLS_ASSIGN_OR_RETURN(bool next_is_cparen, PeekTokenIs(TokenKind::kCParen));
  if (next_is_cparen) {  // Empty tuple.
    XLS_ASSIGN_OR_RETURN(Token tok, PopToken());
    Span span(start_pos, GetPos());
    lhs = module_->Make<XlsTuple>(span, std::vector<Expr*>{},
                                  /*has_trailing_comma=*/false);
  } else {
    XLS_ASSIGN_OR_RETURN(lhs, ParseExpression(outer_bindings));
    XLS_ASSIGN_OR_RETURN(bool peek_is_comma, PeekTokenIs(TokenKind::kComma));
    if (peek_is_comma) {  // Singleton tuple.
      XLS_ASSIGN_OR_RETURN(
          lhs, ParseTupleRemainder(oparen.span().start(), lhs, outer_bindings));
    } else {
      XLS_RETURN_IF_ERROR(
          DropTokenOrError(TokenKind::kCParen, /*start=*/&oparen,
                           "Expected ')' at end of parenthesized expression"));
      // Make a note the expression was
      // wrapped in parens. This helps us disambiguate when people chain
      // comparison operators on purpose vs accidentally e.g.
      //    x == y == z    // error
      //    (x == y) == z  // ok
      lhs->set_in_parens(true);
    }
  }
  CHECK(lhs != nullptr);
  return lhs;
}

absl::StatusOr<Expr*> Parser::ParseTermLhs(Bindings& outer_bindings,
                                           ExprRestrictions restrictions) {
  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());

  XLS_ASSIGN_OR_RETURN(ExpressionDepthGuard expr_depth, BumpExpressionDepth());

  const Pos start_pos = peek->span().start();
  VLOG(5) << "ParseTerm @ " << start_pos << " peek: `" << peek->ToString()
          << "` restrictions: " << ExprRestrictionsToString(restrictions);

  bool peek_is_kw_in = peek->IsKeyword(Keyword::kIn);
  bool peek_is_kw_out = peek->IsKeyword(Keyword::kOut);
  bool peek_is_kw_self = peek->IsKeyword(Keyword::kSelf);

  // `mod::member` of a `use`-bound module parses like one of an import.
  bool peek_is_bare_use_bound_name = false;
  if (peek->kind() == TokenKind::kIdentifier &&
      outer_bindings.ResolveNodeIsUseBound(*peek->GetValue())) {
    XLS_ASSIGN_OR_RETURN(const Token* peek_1, PeekToken(1));
    peek_is_bare_use_bound_name = peek_1->kind() != TokenKind::kDoubleColon;
  }

  Expr* lhs = nullptr;
  if (peek->IsKindIn({TokenKind::kNumber, TokenKind::kCharacter}) ||
      peek->IsKeywordIn({Keyword::kTrue, Keyword::kFalse})) {
    XLS_ASSIGN_OR_RETURN(lhs, ParseNumber(outer_bindings));
  } else if (peek->kind() == TokenKind::kString) {
    Token tok = PopTokenOrDie();
    // TODO(https://github.com/google/xls/issues/1105): 2021-05-20 Add
    // zero-length string support akin to zero-length array support.
    if (tok.GetValue()->empty()) {
      return ParseErrorStatus(tok.span(),
                              "Zero-length strings are not supported.");
    }
    return module_->Make<String>(tok.span(), *tok.GetValue());
  } else if (peek->IsKindIn({TokenKind::kBang, TokenKind::kMinus})) {
    Token tok = PopTokenOrDie();
    XLS_ASSIGN_OR_RETURN(Expr * arg, ParseTerm(outer_bindings, restrictions));
    UnopKind unop_kind;
    switch (tok.kind()) {
        // clang-format off
      case TokenKind::kBang: unop_kind = UnopKind::kInvert; break;
      case TokenKind::kMinus: unop_kind = UnopKind::kNegate; break;
      // clang-format on
      default:
        LOG(FATAL) << "Inconsistent unary operation token kind.";
    }
    Span span(tok.span().start(), arg->span().limit());
    lhs = module_->Make<Unop>(span, unop_kind, arg, tok.span());
  } else if (peek->IsTypeKeyword() ||
             (peek->kind() == TokenKind::kIdentifier &&
              outer_bindings.ResolveNodeIsTypeDefinition(*peek->GetValue()))) {
    VLOG(5) << "ParseTerm, kind is identifier AND it it a known type";
    // The "local" struct case goes into here because it recognized the
    // my_struct as a type
    XLS_ASSIGN_OR_RETURN(lhs, ParseCastOrEnumRefOrStructInstanceOrToken(
                                  outer_bindings, restrictions));
  } else if (peek_is_bare_use_bound_name) {
    // A `use`-bound name may be a type or a value, which is not known until
    // the import resolves. Try parsing as type and fall back to parsing as
    // value.
    VLOG(5) << "ParseTerm, kind is identifier bound by `use`";
    Transaction use_type_txn(this, &outer_bindings);
    absl::StatusOr<Expr*> as_type = ParseCastOrEnumRefOrStructInstanceOrToken(
        *use_type_txn.bindings(), restrictions);
    if (as_type.ok()) {
      use_type_txn.Commit();
      lhs = *as_type;
    } else {
      use_type_txn.Rollback();
      XLS_ASSIGN_OR_RETURN(auto name_or_colon_ref,
                           ParseNameOrColonRef(outer_bindings));
      lhs = ToExprNode(name_or_colon_ref);
    }
  } else if (peek->kind() == TokenKind::kIdentifier || peek_is_kw_in ||
             peek_is_kw_out || peek_is_kw_self) {
    VLOG(5) << "ParseTerm, kind is identifier but not a known type";
    XLS_ASSIGN_OR_RETURN(auto name_or_colon_ref,
                         ParseNameOrColonRef(outer_bindings));
    if (std::holds_alternative<ColonRef*>(name_or_colon_ref)) {
      ColonRef* colon_ref = std::get<ColonRef*>(name_or_colon_ref);
      TypeAnnotation* type = nullptr;
      TypeRef* type_ref = nullptr;

      Transaction parse_oangle_txn(this, &outer_bindings);

      // If we do an assign-or-return (status error propagation) we need to
      // nullify the transaction.
      absl::Cleanup rollback_by_default([&parse_oangle_txn] {
        if (!parse_oangle_txn.completed()) {
          parse_oangle_txn.Rollback();
        }
      });

      XLS_ASSIGN_OR_RETURN(bool found_oangle, PeekTokenIs(TokenKind::kOAngle));
      if (found_oangle) {
        VLOG(5) << "ParseTerm, kind is ColonRef then oAngle; trying parametric";
        type_ref = module_->Make<TypeRef>(colon_ref->span(), colon_ref);

        // An imported parametric type may be followed by an aggregate payload,
        // a type-qualified member, or a cast. Otherwise roll back so
        // comparisons and parametric function references/calls can be parsed
        // normally.
        auto type_and_dims = ParseTypeRefParametricsAndDims(
            outer_bindings, colon_ref->span(), type_ref);
        if (!type_and_dims.ok()) {
          // Probably a comparison, so the oAngle wasn't part of a parametric
          // reference, and we won't be doing a struct instantiation.
          VLOG(5)
              << "ParseTerm, kind is ColonRef then oAngle, but not parametric";
          type = nullptr;
          type_ref = nullptr;
        } else {
          type = *type_and_dims;
          VLOG(5) << "ParseTerm, kind is ColonRef then oAngle, and parametric "
                     "type *and dims* "
                  << type->ToString();
        }
      }

      XLS_ASSIGN_OR_RETURN(bool found_obrace, PeekTokenIs(TokenKind::kOBrace));
      if (found_obrace && AllowsBracedStructLiteral(restrictions)) {
        VLOG(5) << "ParseTerm, kind is ColonRef then oBrace";
        parse_oangle_txn.Commit();

        if (!found_oangle) {
          type_ref = module_->Make<TypeRef>(colon_ref->span(), colon_ref);
          // Just a regular imported struct instantiation. Make the type
          // annotation now.
          XLS_ASSIGN_OR_RETURN(
              type, MakeTypeRefTypeAnnotation(colon_ref->span(), type_ref,
                                              /*dims=*/{}, /*parametrics=*/{}));
        }
        return ParseStructInstance(outer_bindings, type);
      }

      XLS_ASSIGN_OR_RETURN(bool found_colon, PeekTokenIs(TokenKind::kColon));
      XLS_ASSIGN_OR_RETURN(bool found_double_colon,
                           PeekTokenIs(TokenKind::kDoubleColon));
      auto* type_ref_annotation = dynamic_cast<TypeRefTypeAnnotation*>(type);
      if (type_ref_annotation != nullptr && found_double_colon) {
        parse_oangle_txn.Commit();
        return ParseColonRefOrStructInstance(
            outer_bindings, type_ref_annotation, type_ref_annotation->span(),
            restrictions);
      } else if (type != nullptr && found_colon) {
        VLOG(5) << "ParseTerm, kind is ColonRef then oColon";
        // Probably a literal array. Commit the parsing of the LHS so far, and
        // continue processing as if it's a cast.
        parse_oangle_txn.Commit();
        XLS_ASSIGN_OR_RETURN(lhs, ParseCast(outer_bindings, type));
      } else {
        VLOG(5)
            << "ParseTerm, kind is ColonRef, but not a struct instantiation ";

        // Roll back the transaction, so we can continue as if we
        // never processed the kOAngle.
        parse_oangle_txn.Rollback();
      }
    }
    if (lhs == nullptr) {
      lhs = ToExprNode(name_or_colon_ref);
    }
  } else if (peek->kind() == TokenKind::kOParen) {
    XLS_ASSIGN_OR_RETURN(lhs, ParseParentheticalOrCastLhs(
                                  outer_bindings, start_pos, restrictions));
  } else if (peek->IsKeyword(Keyword::kMatch)) {  // Match expression.
    XLS_ASSIGN_OR_RETURN(lhs, ParseMatch(outer_bindings, /*is_const=*/false));
  } else if (peek->kind() == TokenKind::kOBrack) {  // Array expression.
    XLS_ASSIGN_OR_RETURN(lhs, ParseArray(outer_bindings));
  } else if (peek->IsKeyword(Keyword::kFor) ||
             peek->IsKeyword(Keyword::kUnrollFor)) {  // For expression.
    XLS_ASSIGN_OR_RETURN(lhs, ParseFor(outer_bindings));
  } else if (peek->IsKeyword(Keyword::kIf) ||
             peek->IsKeyword(Keyword::kConst)) {
    if (peek->IsKeyword(Keyword::kConst)) {
      XLS_ASSIGN_OR_RETURN(const Token* peek_1, PeekToken(1));
      if (peek_1->IsKeyword(Keyword::kFor)) {
        return ParseFor(outer_bindings);
      }
      if (peek_1->IsKeyword(Keyword::kMatch)) {
        return ParseMatch(outer_bindings, /*is_const=*/true);
      }
      if (!peek_1->IsKeyword(Keyword::kIf)) {
        return ParseErrorStatus(
            peek_1->span(),
            absl::StrFormat("Expected start of an expression; got: %s",
                            peek_1->ToErrorString()));
      }
    }
    // This also parses operators following the conditional. In a match
    // subject, those operands must still leave the arm brace for ParseMatch.
    return ParseRangeExpression(
        outer_bindings,
        IsExprRestrictionEnabled(restrictions, ExprRestriction::kMatchSubject)
            ? restrictions
            : kNoRestrictions);
  } else {
    return ParseErrorStatus(
        peek->span(),
        absl::StrFormat("Expected start of an expression; got: %s",
                        peek->ToErrorString()));
  }
  CHECK(lhs != nullptr);
  return lhs;
}

absl::StatusOr<Expr*> Parser::ParseParentheticalOrCastLhs(
    Bindings& outer_bindings, const Pos& start_pos,
    ExprRestrictions restrictions) {
  // This is potentially a cast to tuple type, e.g. `(u8, u16):(u8:5, u16:1)`.
  // Try to parse as a parenthesized expression first and fall back to tuple
  // cast.  In the case that both fail, return the status for the parenthetical
  // since it's likely the more common usage.
  //
  // While it isn't explicitly enforced, we don't expect a case where both would
  // succeed.
  Transaction parse_txn(this, &outer_bindings);
  absl::StatusOr<Expr*> parenth =
      ParseTermLhsParenthesized(*parse_txn.bindings(), start_pos);
  if (parenth.ok()) {
    parse_txn.Commit();
    return parenth;
  }
  parse_txn.Rollback();
  absl::StatusOr<Expr*> cast =
      ParseCastOrEnumRefOrStructInstanceOrToken(outer_bindings, restrictions);
  if (cast.ok()) {
    return cast;
  }
  return parenth;
}

absl::StatusOr<Expr*> Parser::ParseTermRhs(Expr* lhs, Bindings& outer_bindings,
                                           ExprRestrictions restrictions) {
  const Pos new_pos = GetPos();
  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  switch (peek->kind()) {
    case TokenKind::kColon: {  // Possibly a Number of ColonRef type.
      // The only valid construct here would be declaring a number via
      // ColonRef-colon-Number, e.g., "module::type:7".
      if (dynamic_cast<ColonRef*>(lhs) == nullptr) {
        goto done;
      }

      Span span(new_pos, GetPos());
      auto* type_ref =
          module_->Make<TypeRef>(span, ToTypeDefinition(lhs).value());
      auto* type_annot = module_->Make<TypeRefTypeAnnotation>(
          span, type_ref, /*parametrics=*/std::vector<ExprOrType>{});
      XLS_ASSIGN_OR_RETURN(lhs, ParseCast(outer_bindings, type_annot));
      break;
    }
    case TokenKind::kOParen: {  // Invocation.
      DropTokenOrDie();
      XLS_ASSIGN_OR_RETURN(std::vector<Expr*> args,
                           ParseCommaSeq<Expr*>(
                               [&outer_bindings, this] {
                                 return ParseExpression(outer_bindings);
                               },
                               TokenKind::kCParen));
      XLS_ASSIGN_OR_RETURN(
          lhs, BuildMacroOrInvocation(Span(new_pos, GetPos()), outer_bindings,
                                      lhs, std::move(args)));
      break;
    }
    case TokenKind::kDot: {  // Attribute or tuple index access.
      DropTokenOrDie();
      XLS_ASSIGN_OR_RETURN(Token tok, PopToken());
      const Span span(new_pos, GetPos());
      if (tok.kind() == TokenKind::kIdentifier) {
        lhs = module_->Make<Attr>(span, lhs, *tok.GetValue());
      } else if (tok.kind() == TokenKind::kNumber) {
        XLS_ASSIGN_OR_RETURN(Number * number, TokenToNumber(tok));
        lhs = module_->Make<TupleIndex>(span, lhs, number);
      } else {
        return ParseErrorStatus(
            span,
            absl::StrFormat(
                "Unknown dot ('.') reference: expected number or identifier; "
                "got %s",
                tok.ToString()));
      }
      break;
    }
    case TokenKind::kOBrack: {  // Indexing.
      DropTokenOrDie();

      XLS_ASSIGN_OR_RETURN(bool dropped_colon, TryDropToken(TokenKind::kColon));
      if (dropped_colon) {  // Slice-from-beginning.
        XLS_ASSIGN_OR_RETURN(lhs, ParseBitSlice(new_pos, lhs, outer_bindings,
                                                /*start=*/nullptr));
        break;
      }

      // Index may be followed by a `:` for a slice, or a `+:` for a
      // type-sized slice.
      XLS_ASSIGN_OR_RETURN(Expr * index, ParseExpression(outer_bindings));
      XLS_ASSIGN_OR_RETURN(peek, PeekToken());
      switch (peek->kind()) {
        case TokenKind::kPlusColon: {  // Explicit width slice.
          DropTokenOrDie();
          Expr* start = index;
          XLS_ASSIGN_OR_RETURN(TypeAnnotation * width,
                               ParseTypeAnnotation(outer_bindings));
          Span span(new_pos, GetPos());
          auto* width_slice = module_->Make<WidthSlice>(span, start, width);
          lhs = module_->Make<Index>(span, lhs, width_slice);
          XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack));
          break;
        }
        case TokenKind::kColon: {  // Slice to end.
          DropTokenOrDie();
          XLS_ASSIGN_OR_RETURN(
              lhs, ParseBitSlice(new_pos, lhs, outer_bindings, index));
          break;
        }
        default: {
          XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack));

          // It's either an Index if the LHS is a NameRef or
          // ColonRef-to-ConstantDef, or an Array if lhs is a
          // ColonRef-to-type.
          const Span span(new_pos, GetPos());
          XLS_ASSIGN_OR_RETURN(peek, PeekToken());
          // Array type before literal, e.g. Foo[2]:[...]
          //                  this colon ----------^
          if (peek->kind() == TokenKind::kColon) {
            DropTokenOrDie();
            absl::StatusOr<TypeDefinition> type_definition =
                ToTypeDefinition(lhs);
            if (!type_definition.ok()) {
              const Span error_span(lhs->span().start(), index->span().limit());
              return ParseErrorStatus(
                  error_span,
                  absl::StrFormat(
                      "Type before ':' for presumed array literal was not a "
                      "type definition; got `%s` (kind: %v)",
                      lhs->ToString(), lhs->kind()));
            }
            // TODO(rspringer): We can't currently support parameterized
            // ColonRef-to-types with this function structure.
            auto* type_ref = module_->Make<TypeRef>(span, *type_definition);
            auto* type_ref_type = module_->Make<TypeRefTypeAnnotation>(
                span, type_ref, /*parametrics=*/std::vector<ExprOrType>());
            auto* array_type =
                module_->Make<ArrayTypeAnnotation>(span, type_ref_type, index);
            XLS_ASSIGN_OR_RETURN(Array * array, ParseArray(outer_bindings));
            array->set_type_annotation(array_type);
            lhs = array;
            lhs->SetParentage();
          } else {
            lhs = module_->Make<Index>(span, lhs, index);
          }
        }
      }
      break;
    }
    case TokenKind::kOAngle: {
      Pos parametric_start = GetPos();
      // Comparison op, parametric function invocation, or parametric function
      // reference (e.g. for a `map` call).
      Transaction sub_txn(this, &outer_bindings);
      absl::Cleanup sub_cleanup = [&sub_txn]() { sub_txn.Rollback(); };

      absl::StatusOr<std::vector<ExprOrType>> parametrics =
          ParseParametrics(*sub_txn.bindings());
      if (!parametrics.ok()) {
        VLOG(5) << "ParseParametrics gave error: " << parametrics.status();
        goto done;
      }

      XLS_ASSIGN_OR_RETURN(bool has_open_paren,
                           PeekTokenIs(TokenKind::kOParen));
      // Disallow explicit parametrics (even empty) for AST-node builtins that
      // do not accept parametrics per metadata. Expand the error span to cover
      // the full invocation (up to the closing ')') if present.
      if (auto* name_ref = dynamic_cast<NameRef*>(lhs)) {
        if (auto* builtin = TryGet<BuiltinNameDef*>(name_ref->name_def())) {
          std::string name = builtin->identifier();
          const auto& meta = GetParametricBuiltins();
          if (auto it = meta.find(name); it != meta.end()) {
            const BuiltinsData& data = it->second;
            if (data.is_ast_node && !data.allows_explicit_parametrics) {
              Pos end_pos = GetPos();
              if (has_open_paren) {
                CHECK_OK(PopToken().status());
                Bindings* b = sub_txn.bindings();
                XLS_ASSIGN_OR_RETURN(
                    std::vector<Expr*> ignored_args,
                    ParseCommaSeq<Expr*>(
                        [b, this] { return ParseExpression(*b); },
                        TokenKind::kCParen));
                end_pos = GetPos();
              }
              return ParseErrorStatus(
                  Span(new_pos, end_pos),
                  absl::Substitute(
                      "$0 macro does not expect parametric arguments.", name));
            }
          }
        }
      }

      if (!has_open_paren) {
        if (lhs->kind() == AstNodeKind::kNumber) {
          return ParseErrorStatus(Span(parametric_start, GetPos()),
                                  "Cannot specify parametrics for a number.");
        }
        sub_txn.CommitAndCancelCleanup(&sub_cleanup);
        return module_->Make<FunctionRef>(lhs->span(), lhs, *parametrics);
      }
      CHECK_OK(PopToken().status());
      Bindings* b = sub_txn.bindings();
      XLS_ASSIGN_OR_RETURN(
          std::vector<Expr*> args,
          ParseCommaSeq<Expr*>([b, this] { return ParseExpression(*b); },
                               TokenKind::kCParen));
      XLS_ASSIGN_OR_RETURN(
          lhs, BuildMacroOrInvocation(Span(new_pos, GetPos()),
                                      *sub_txn.bindings(), lhs, std::move(args),
                                      std::move(*parametrics)));
      sub_txn.CommitAndCancelCleanup(&sub_cleanup);
      break;
    }
    case TokenKind::kArrow:
      // If we're a term followed by an arrow...then we followed the wrong
      // production, as arrows are only allowed after fn decls. Rewind.
      // Should this be something else, like a "wrong production" error?
      return ParseErrorStatus(
          lhs->span(), "Parenthesized expression cannot precede an arrow.");
    default:
      goto done;
  }
done:
  return lhs;
}

ExpressionDepthGuard::~ExpressionDepthGuard() {
  if (parser_ != nullptr) {
    parser_->approximate_expression_depth_--;
    CHECK_GE(parser_->approximate_expression_depth_, 0);
    parser_ = nullptr;
  }
}

absl::StatusOr<ExpressionDepthGuard> Parser::BumpExpressionDepth() {
  if (++approximate_expression_depth_ >= kApproximateExpressionDepthLimit) {
    return ParseErrorStatus(Span(GetPos(), GetPos()),
                            "Extremely deep nesting detected -- please break "
                            "into multiple statements");
  }
  return ExpressionDepthGuard(this);
}

absl::StatusOr<std::optional<std::string>> Parser::ParseOptionalLabel() {
  if (!PeekTokenIs(TokenKind::kApostrophe).value_or(false)) {
    return std::nullopt;
  }
  XLS_ASSIGN_OR_RETURN(const Token* identifier, PeekToken(1));
  if (identifier->kind() != TokenKind::kIdentifier) {
    return ParseErrorStatus(
        Span(GetPos(), GetPos()),
        "Expected string identifier following \' for label definition");
  }
  XLS_ASSIGN_OR_RETURN(const Token* colon, PeekToken(2));
  if (colon->kind() != TokenKind::kColon) {
    return ParseErrorStatus(Span(GetPos(), GetPos()),
                            "Expected colon following identifier when using "
                            "\' for label definition");
  }

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kApostrophe));
  XLS_ASSIGN_OR_RETURN(Token label_tok, PopToken());
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kColon));
  return label_tok.GetStringValue();
}

absl::StatusOr<Expr*> Parser::ParseTerm(Bindings& outer_bindings,
                                        ExprRestrictions restrictions) {
  XLS_ASSIGN_OR_RETURN(ExpressionDepthGuard expr_depth, BumpExpressionDepth());
  XLS_ASSIGN_OR_RETURN(std::optional<std::string> label, ParseOptionalLabel());
  XLS_ASSIGN_OR_RETURN(Expr * lhs, ParseTermLhs(outer_bindings, restrictions));
  while (true) {
    XLS_ASSIGN_OR_RETURN(Expr * new_lhs,
                         ParseTermRhs(lhs, outer_bindings, restrictions));
    if (new_lhs == lhs) {
      if (label.has_value()) {
        lhs->set_label(*label);
        label = std::nullopt;
      }
      return lhs;
    }
    lhs = new_lhs;
  }
}

absl::StatusOr<Expr*> Parser::BuildFormatMacroWithVerbosityArgument(
    const Span& span, std::string_view name, std::vector<Expr*> args,
    const std::vector<ExprOrType>& parametrics) {
  if (args.size() < 2) {
    return ParseErrorStatus(
        span,
        absl::Substitute("$0 macro must have at least 2 arguments.", name));
  }
  // Extract the verbosity argument and pass on the remainder of the arguments.
  Expr* verbosity = args[0];
  args.erase(args.begin());
  return BuildFormatMacro(span, name, std::move(args), parametrics,
                          /*condition=*/std::nullopt, verbosity);
}

absl::StatusOr<Expr*> Parser::BuildFormatMacro(
    const Span& span, std::string_view name, std::vector<Expr*> args,
    const std::vector<ExprOrType>& parametrics, std::optional<Expr*> condition,
    std::optional<Expr*> verbosity) {
  if (!parametrics.empty()) {
    return ParseErrorStatus(
        span, absl::Substitute("$0 macro does not expect parametric arguments.",
                               name));
  }

  if (args.empty()) {
    return ParseErrorStatus(
        span,
        absl::Substitute("$0 macro must have at least 1 argument.", name));
  }

  Expr* format_arg = args[0];
  String* format_string = dynamic_cast<String*>(format_arg);
  if (!format_string) {
    return ParseErrorStatus(
        span, absl::Substitute("Expected a literal format string; got `$0`",
                               format_arg->ToString()));
  }

  const std::string& format_text = format_string->text();
  absl::StatusOr<std::vector<FormatStep>> format_result =
      ParseFormatString(format_text);
  if (!format_result.ok()) {
    return ParseErrorStatus(format_string->span(),
                            format_result.status().message());
  }

  // Remove the format string argument before building the macro call.
  args.erase(args.begin());
  return module_->Make<FormatMacro>(span, std::string(name), *format_result,
                                    args, condition, verbosity);
}

absl::StatusOr<Expr*> Parser::BuildAssertFmtMacro(
    const Span& span, std::string_view name, std::vector<Expr*> args,
    const std::vector<ExprOrType>& parametrics) {
  if (!parametrics.empty()) {
    return ParseErrorStatus(
        span, absl::Substitute("$0 macro does not expect parametric arguments.",
                               name));
  }

  if (args.size() < 2) {
    return ParseErrorStatus(
        span,
        absl::Substitute("$0 macro must have at least 2 arguments: condition "
                         "and format string.",
                         name));
  }

  Expr* condition = args[0];
  Expr* format_arg = args[1];
  String* format_string = dynamic_cast<String*>(format_arg);
  if (!format_string) {
    return ParseErrorStatus(
        span,
        absl::Substitute(
            "Expected a literal format string as second argument; got `$0`",
            format_arg->ToString()));
  }

  const std::string& format_text = format_string->text();
  absl::StatusOr<std::vector<FormatStep>> format_result =
      ParseFormatString(format_text);
  if (!format_result.ok()) {
    return ParseErrorStatus(format_string->span(),
                            format_result.status().message());
  }

  // Remove condition and format string arguments before building the macro
  // call.
  args.erase(args.begin(), args.begin() + 2);
  return module_->Make<FormatMacro>(span, std::string(name), *format_result,
                                    args, condition);
}

absl::StatusOr<Expr*> Parser::BuildEmitCellsMacro(
    const Span& span, std::string_view name, std::vector<Expr*> args,
    const std::vector<ExprOrType>& parametrics) {
  if (!parametrics.empty()) {
    return ParseErrorStatus(
        span, absl::Substitute("$0 macro does not expect parametric arguments.",
                               name));
  }
  if (args.empty()) {
    return ParseErrorStatus(
        span,
        absl::Substitute("$0 macro must have at least 1 argument.", name));
  }
  std::vector<FormatStep> steps;
  steps.reserve(args.size() * 2 - 1);
  for (size_t i = 0; i < args.size(); ++i) {
    if (i > 0) {
      steps.push_back(std::string("|"));
    }
    steps.push_back(FormatPreference::kDefault);
  }
  return module_->Make<FormatMacro>(span, std::string(name), std::move(steps),
                                    std::move(args));
}

absl::StatusOr<Expr*> Parser::BuildMacroOrInvocation(
    const Span& span, Bindings& bindings, Expr* callee, std::vector<Expr*> args,
    std::vector<ExprOrType> parametrics) {
  if (auto* name_ref = dynamic_cast<NameRef*>(callee)) {
    if (auto* builtin = TryGet<BuiltinNameDef*>(name_ref->name_def())) {
      std::string name = builtin->identifier();
      if (name == "trace_fmt!" || name == "emit_fmt!") {
        return BuildFormatMacro(span, name, args, parametrics);
      }
      if (name == "emit_cells!") {
        return BuildEmitCellsMacro(span, name, args, parametrics);
      }
      if (name == kAssertFmtMacroIdentifier) {
        return BuildAssertFmtMacro(span, name, args, parametrics);
      }

      if (name == "vtrace_fmt!") {
        return BuildFormatMacroWithVerbosityArgument(span, name, args,
                                                     parametrics);
      }

      if (name == "read" || name == "write") {
        if (!module_->attributes().contains(
                ModuleAttribute::kExplicitStateAccess)) {
          return ParseErrorStatus(
              span,
              absl::StrFormat(
                  "%s() requires #![feature(explicit_state_access)]", name));
        }
      }

      if (name == "zero!") {
        if (parametrics.size() != 1) {
          return ParseErrorStatus(
              span,
              absl::StrFormat("%s macro takes a single parametric argument "
                              "(the type to create a zero value for, e.g. "
                              "`zero!<T>()`; got %d parametric arguments",
                              name, parametrics.size()));
        }
        if (!args.empty()) {
          return ParseErrorStatus(
              span,
              absl::StrFormat("%s macro does not take any arguments", name));
        }

        return module_->Make<ZeroMacro>(span, parametrics.at(0));
      }

      if (name == "all_ones!") {
        if (parametrics.size() != 1) {
          return ParseErrorStatus(
              span,
              absl::StrFormat("%s macro takes a single parametric argument "
                              "(the type to create an all-ones value for, e.g. "
                              "`all_ones!<T>()`; got %d parametric arguments",
                              name, parametrics.size()));
        }
        if (!args.empty()) {
          return ParseErrorStatus(
              span,
              absl::StrFormat("%s macro does not take any arguments", name));
        }

        return module_->Make<AllOnesMacro>(span, parametrics.at(0));
      }

      if (IsLabeledAssertionBuiltin(name)) {
        bool is_fail = name == "fail!";
        if (args.size() != 2) {
          return ParseErrorStatus(
              span, absl::StrFormat("%s() requires two arguments: %s.", name,
                                    is_fail ? "a label and a fallback value"
                                            : "a predicate and a label"));
        }

        Expr* label_arg = args.at(is_fail ? 0 : 1);
        auto* label = dynamic_cast<String*>(label_arg);
        if (label == nullptr) {
          return ParseErrorStatus(
              label_arg->span(),
              absl::StrFormat("The %s argument to %s() must be a label string.",
                              is_fail ? "first" : "second", name));
        }

        if (!NameUniquer::IsValidIdentifier(label->text())) {
          return ParseErrorStatus(
              label->span(),
              absl::StrFormat("The label parameter to %s() must be a valid "
                              "Verilog identifier.",
                              name));
        }
        XLS_RETURN_IF_ERROR(bindings.AddAssertionLabel(
            name, label->text(), label->span(), file_table()));
      }
    }
  } else {
    // A parenthesized specialization such as (assert!<N>)(...) puts a
    // FunctionRef in the callee position, bypassing the direct builtin call.
    for (auto* ref = dynamic_cast<FunctionRef*>(callee); ref != nullptr;
         ref = dynamic_cast<FunctionRef*>(ref->callee())) {
      std::optional<std::string_view> name = GetBuiltinFnName(ref->callee());
      if (name.has_value() && IsLabeledAssertionBuiltin(*name)) {
        return ParseErrorStatus(
            ref->span(),
            absl::StrFormat("Invoke %s directly, with the argument list "
                            "immediately after its parametric arguments.",
                            *name));
      }
    }
  }
  return module_->Make<Invocation>(span, callee, std::move(args),
                                   std::move(parametrics));
}

absl::StatusOr<Spawn*> Parser::ParseSpawn(Bindings& bindings) {
  Span spawn_span;
  XLS_RETURN_IF_ERROR(PopIdentifierOrError(&spawn_span).status());
  XLS_ASSIGN_OR_RETURN(auto name_or_colon_ref, ParseNameOrColonRef(bindings));
  std::vector<ExprOrType> parametrics;
  XLS_ASSIGN_OR_RETURN(bool peek_is_oangle, PeekTokenIs(TokenKind::kOAngle));
  if (peek_is_oangle) {
    XLS_ASSIGN_OR_RETURN(parametrics, ParseParametrics(bindings));
  }

  Expr* spawnee;
  Expr* config_ref;
  Expr* next_ref;
  Expr* init_ref;
  if (std::holds_alternative<NameRef*>(name_or_colon_ref)) {
    NameRef* name_ref = std::get<NameRef*>(name_or_colon_ref);
    spawnee = name_ref;
    // We avoid name collisions b/w existing functions and Proc config/next fns
    // by using a "." as the separator, which is invalid for function
    // specifications.
    std::string config_name = absl::StrCat(name_ref->identifier(), ".config");
    std::string next_name = absl::StrCat(name_ref->identifier(), ".next");
    std::string init_name = absl::StrCat(name_ref->identifier(), ".init");
    XLS_ASSIGN_OR_RETURN(AnyNameDef config_def,
                         bindings.ResolveNameOrError(
                             config_name, spawnee->span(), file_table()));
    if (!std::holds_alternative<const NameDef*>(config_def)) {
      return absl::InternalError("Proc config should be named \".config\"");
    }
    config_ref =
        module_->Make<NameRef>(name_ref->span(), config_name, config_def);

    XLS_ASSIGN_OR_RETURN(
        AnyNameDef next_def,
        bindings.ResolveNameOrError(next_name, spawnee->span(), file_table()));
    if (!std::holds_alternative<const NameDef*>(next_def)) {
      return absl::InternalError("Proc next should be named \".next\"");
    }
    next_ref = module_->Make<NameRef>(name_ref->span(), next_name, next_def);

    XLS_ASSIGN_OR_RETURN(
        AnyNameDef init_def,
        bindings.ResolveNameOrError(init_name, spawnee->span(), file_table()));
    if (!std::holds_alternative<const NameDef*>(init_def)) {
      return absl::InternalError("Proc init should be named \".init\"");
    }
    init_ref = module_->Make<NameRef>(name_ref->span(), init_name, init_def);
  } else {
    ColonRef* colon_ref = std::get<ColonRef*>(name_or_colon_ref);
    spawnee = colon_ref;

    // Problem: If naively assigned, the colon_ref subject would end up being a
    // child of both `config_ref` and `next_ref`, which is forbidden. To avoid
    // this, just clone the subject (references are easily clonable).
    config_ref =
        module_->Make<ColonRef>(colon_ref->span(), colon_ref->subject(),
                                absl::StrCat(colon_ref->attr(), ".config"));

    ColonRef::Subject clone_subject =
        CloneSubject(module_, colon_ref->subject());
    next_ref =
        module_->Make<ColonRef>(colon_ref->span(), clone_subject,
                                absl::StrCat(colon_ref->attr(), ".next"));

    clone_subject = CloneSubject(module_, colon_ref->subject());
    init_ref =
        module_->Make<ColonRef>(colon_ref->span(), clone_subject,
                                absl::StrCat(colon_ref->attr(), ".init"));
  }

  auto parse_args = [this, &bindings] { return ParseExpression(bindings); };
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOParen));
  Pos config_start = GetPos();
  XLS_ASSIGN_OR_RETURN(std::vector<Expr*> config_args,
                       ParseCommaSeq<Expr*>(parse_args, TokenKind::kCParen));
  Pos config_limit = GetPos();

  // We don't have the Proc definition here - it could be a ColonRef, for
  // example - so we can't know for sure if the spawnee has a state param or
  // not. Thus, we unconditionally create an invocation of the `init` function
  // and set that as the state.
  Pos next_start = GetPos();
  XLS_ASSIGN_OR_RETURN(auto init_parametrics, CloneParametrics(parametrics));
  auto* init_invocation = module_->Make<Invocation>(
      init_ref->span(), init_ref, std::vector<Expr*>(),
      std::move(init_parametrics));
  Pos next_limit = GetPos();

  XLS_ASSIGN_OR_RETURN(auto config_parametrics, CloneParametrics(parametrics));
  auto* config_invoc =
      module_->Make<Invocation>(Span(config_start, config_limit), config_ref,
                                config_args, std::move(config_parametrics));

  XLS_ASSIGN_OR_RETURN(auto next_parametrics, CloneParametrics(parametrics));
  auto* next_invoc = module_->Make<Invocation>(
      Span(next_start, next_limit), next_ref,
      std::vector<Expr*>({init_invocation}), std::move(next_parametrics));

  return module_->Make<Spawn>(Span(spawn_span.start(), next_limit), spawnee,
                              config_invoc, next_invoc, std::move(parametrics));
}

absl::StatusOr<Index*> Parser::ParseBitSlice(const Pos& start_pos, Expr* lhs,
                                             Bindings& bindings, Expr* start) {
  Expr* limit_expr = nullptr;
  XLS_ASSIGN_OR_RETURN(bool peek_is_cbrack, PeekTokenIs(TokenKind::kCBrack));
  if (!peek_is_cbrack) {
    XLS_ASSIGN_OR_RETURN(limit_expr, ParseExpression(bindings));
  }

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack, /*start=*/nullptr,
                                       "at end of bit slice"));

  // Type deduction will verify that start & limit are constexpr.
  Slice* index =
      module_->Make<Slice>(Span(start_pos, GetPos()), start, limit_expr);
  return module_->Make<Index>(Span(start_pos, GetPos()), lhs, index);
}

absl::StatusOr<Expr*> Parser::TryParseCastAsAndRhs(
    Expr* lhs, Bindings& bindings, ExprRestrictions restrictions) {
  VLOG(5) << "TryParseCastAsAndRhs @ " << GetPos()
          << " restrictions: " << ExprRestrictionsToString(restrictions);
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_as, TryDropKeyword(Keyword::kAs));
    if (!dropped_as) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(TypeAnnotation * type, ParseTypeAnnotation(bindings));
    Span span(lhs->span().start(), type->span().limit());
    lhs = module_->Make<Cast>(span, lhs, type);
  }
  return lhs;
}

absl::StatusOr<ConstantDef*> Parser::ParseConstantDef(const Pos& start_pos,
                                                      bool is_public,
                                                      Bindings& bindings) {
  XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kConst));
  Bindings new_bindings(/*parent=*/&bindings);
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDef(new_bindings));
  if (bindings.HasName(name_def->identifier())) {
    Span span = BoundNodeGetSpan(
        bindings.ResolveNode(name_def->identifier()).value(), file_table());
    return ParseErrorStatus(
        name_def->span(),
        absl::StrFormat(
            "Constant definition is shadowing an existing definition from %s",
            span.ToString(file_table())));
  }

  XLS_ASSIGN_OR_RETURN(bool dropped_colon, TryDropToken(TokenKind::kColon));
  TypeAnnotation* annotated_type = nullptr;
  if (dropped_colon) {
    XLS_ASSIGN_OR_RETURN(annotated_type, ParseTypeAnnotation(bindings));
  }

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kEquals));
  XLS_ASSIGN_OR_RETURN(Expr * expr, ParseExpression(bindings));
  Pos limit_pos;
  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kSemi, /*start=*/nullptr,
                       absl::StrFormat("after constant definition of `%s`",
                                       name_def->identifier()),
                       &limit_pos));
  Span span(start_pos, limit_pos);
  auto* result = module_->Make<ConstantDef>(span, name_def, annotated_type,
                                            expr, is_public);
  name_def->set_definer(result);
  bindings.Add(name_def->identifier(), result);
  return result;
}

absl::StatusOr<Function*> Parser::ParseProcConfig(
    Bindings& outer_bindings,
    std::vector<ParametricBinding*> parametric_bindings,
    const std::vector<ProcMember*>& proc_members, std::string_view proc_name,
    bool is_public) {
  Bindings bindings(&outer_bindings);
  bindings.NoteFunctionScoped();
  XLS_ASSIGN_OR_RETURN(Token config_tok,
                       PopTokenOrError(TokenKind::kIdentifier));
  if (!config_tok.IsIdentifier("config")) {
    return ParseErrorStatus(
        config_tok.span(),
        absl::StrCat("Expected 'config', got ", config_tok.ToString()));
  }

  XLS_ASSIGN_OR_RETURN(std::vector<Param*> config_params,
                       ParseParams(bindings));

  XLS_ASSIGN_OR_RETURN(StatementBlock * block, ParseBlockExpression(bindings));

  if (block->empty() || block->trailing_semi()) {
    // Implicitly nil tuple as a result.
  } else {
    Expr* final_expr = std::get<Expr*>(block->statements().back()->wrapped());
    VLOG(5) << "ParseProcConfig; final expr: `" << final_expr->ToString()
            << "`";
  }

  NameDef* name_def = module_->Make<NameDef>(
      config_tok.span(), absl::StrCat(proc_name, ".config"), nullptr);

  std::vector<TypeAnnotation*> return_elements;
  return_elements.reserve(proc_members.size());
  for (const ProcMember* member : proc_members) {
    XLS_ASSIGN_OR_RETURN(
        TypeAnnotation * member_type_clone,
        CloneNode(member->type_annotation(), &PreserveTypeDefinitionsReplacer));
    return_elements.push_back(member_type_clone);
  }
  TypeAnnotation* return_type =
      module_->Make<TupleTypeAnnotation>(config_tok.span(), return_elements);
  Function* config = module_->Make<Function>(
      block->span(), name_def, std::move(parametric_bindings),
      std::move(config_params), return_type, block, FunctionTag::kProcConfig,
      is_public, /*is_stub=*/false);
  name_def->set_definer(config);

  return config;
}

absl::StatusOr<Function*> Parser::ParseProcNextExplicitStateAccess(
    std::vector<Param*> next_params, std::string_view proc_name,
    std::vector<ParametricBinding*> parametric_bindings, Token oparen,
    Bindings& inner_bindings, bool is_public) {
  for (Param* p : next_params) {
    if (HasChannelElement(p->type_annotation())) {
      return ParseErrorStatus(p->span(),
                              "Channels cannot be Proc next params.");
    }
  }
  TypeAnnotation* return_type = module_->Make<TupleTypeAnnotation>(
      Span(GetPos(), GetPos()), std::vector<TypeAnnotation*>{});
  XLS_ASSIGN_OR_RETURN(StatementBlock * body,
                       ParseBlockExpression(inner_bindings));
  Span span(oparen.span().start(), GetPos());
  NameDef* name_def =
      module_->Make<NameDef>(span, absl::StrCat(proc_name, ".next"), nullptr);
  Function* next = module_->Make<Function>(
      span, name_def, std::move(parametric_bindings), next_params, return_type,
      body, FunctionTag::kProcNext, is_public,
      /*is_stub=*/false);
  name_def->set_definer(next);
  return next;
}

absl::StatusOr<Function*> Parser::ParseProcNext(
    Bindings& bindings, std::vector<ParametricBinding*> parametric_bindings,
    std::string_view proc_name, bool is_public) {
  Bindings inner_bindings(&bindings);
  inner_bindings.NoteFunctionScoped();

  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  if (!peek->IsIdentifier("next")) {
    return ParseErrorStatus(
        peek->span(), absl::StrCat("Expected 'next', got ", peek->ToString()));
  }
  XLS_RETURN_IF_ERROR(DropToken());
  XLS_ASSIGN_OR_RETURN(Token oparen, PopTokenOrError(TokenKind::kOParen));

  auto parse_param = [this, &inner_bindings]() -> absl::StatusOr<Param*> {
    return ParseParam(inner_bindings);
  };

  XLS_ASSIGN_OR_RETURN(std::vector<Param*> next_params,
                       ParseCommaSeq<Param*>(parse_param, TokenKind::kCParen));
  if (module_->attributes().contains(ModuleAttribute::kExplicitStateAccess)) {
    return ParseProcNextExplicitStateAccess(next_params, proc_name,
                                            parametric_bindings, oparen,
                                            inner_bindings, is_public);
  }
  if (next_params.size() != 1) {
    std::string next_params_str =
        absl::StrJoin(next_params, ", ", [](std::string* out, const Param* p) {
          absl::StrAppend(out, p->identifier());
        });
    return ParseErrorStatus(
        Span(GetPos(), GetPos()),
        absl::StrFormat("A Proc next function takes one argument (a recurrent "
                        "state element); got %d parameters: [%s]",
                        next_params.size(), next_params_str));
  }

  Param* state_param = next_params.back();
  if (HasChannelElement(state_param->type_annotation())) {
    return ParseErrorStatus(state_param->span(),
                            "Channels cannot be Proc next params.");
  }

  XLS_ASSIGN_OR_RETURN(TypeAnnotation * return_type,
                       CloneNode(state_param->type_annotation(),
                                 &PreserveTypeDefinitionsReplacer));
  XLS_ASSIGN_OR_RETURN(StatementBlock * body,
                       ParseBlockExpression(inner_bindings));
  Span span(oparen.span().start(), GetPos());
  NameDef* name_def =
      module_->Make<NameDef>(span, absl::StrCat(proc_name, ".next"), nullptr);
  Function* next = module_->Make<Function>(
      span, name_def, std::move(parametric_bindings),
      std::vector<Param*>({state_param}), return_type, body,
      FunctionTag::kProcNext, is_public, /*is_stub=*/false);
  name_def->set_definer(next);

  return next;
}

// Implementation note: this is basically ParseFunction(), except with no return
// type.
absl::StatusOr<Function*> Parser::ParseProcInit(
    Bindings& bindings, std::vector<ParametricBinding*> parametric_bindings,
    std::string_view proc_name, bool is_public) {
  Bindings inner_bindings(&bindings);
  inner_bindings.NoteFunctionScoped();
  XLS_ASSIGN_OR_RETURN(Token init_identifier, PopToken());
  if (!init_identifier.IsIdentifier("init")) {
    return ParseErrorStatus(init_identifier.span(),
                            absl::StrCat("Expected \"init\", got ",
                                         init_identifier.ToString(), "\"."));
  }

  NameDef* name_def = module_->Make<NameDef>(
      init_identifier.span(), absl::StrCat(proc_name, ".init"), nullptr);

  XLS_ASSIGN_OR_RETURN(StatementBlock * body,
                       ParseBlockExpression(inner_bindings));
  Span span(init_identifier.span().start(), GetPos());
  Function* init = module_->Make<Function>(
      span, name_def, std::move(parametric_bindings), std::vector<Param*>(),
      /*return_type=*/nullptr, body, FunctionTag::kProcInit, is_public,
      /*is_stub=*/false);
  name_def->set_definer(init);
  return init;
}

std::vector<StructMemberNode*> ConvertProcMembersToStructMembers(
    Module* module, const std::vector<ProcMember*>& proc_members) {
  std::vector<StructMemberNode*> struct_members;
  struct_members.reserve(proc_members.size());
  for (ProcMember* proc_member : proc_members) {
    std::vector<Attribute*> attributes;
    if (proc_member->strictness().has_value()) {
      auto attr = module->Make<Attribute>(
          proc_member->span(), std::nullopt,
          AttributeData(
              AttributeKind::kChannelStrictness,
              {AttributeData::StringLiteralArgument(
                  ChannelStrictnessToString(*proc_member->strictness()))}));
      attributes.push_back(attr);
    }
    if (proc_member->flow_control().has_value()) {
      auto attr = module->Make<Attribute>(
          proc_member->span(), std::nullopt,
          AttributeData(
              AttributeKind::kChannelFlowControl,
              {AttributeData::StringLiteralArgument(
                  FlowControlToString(*proc_member->flow_control()))}));
      attributes.push_back(attr);
    }
    // Best estimate of the colon span is between the name and the type.
    Span colon_span(proc_member->name_def()->span().limit(),
                    proc_member->type_annotation()->span().start());
    auto* struct_member = module->Make<StructMemberNode>(
        proc_member->span(), proc_member->name_def(), colon_span,
        proc_member->type_annotation());
    struct_member->SetAttributes(attributes);
    struct_members.push_back(struct_member);
  }
  return struct_members;
}

template <typename T>
absl::StatusOr<ModuleMember> Parser::ParseProcLike(const Pos& start_pos,
                                                   bool is_public,
                                                   Bindings& outer_bindings,
                                                   Keyword keyword) {
  XLS_ASSIGN_OR_RETURN(Token leading_token, PopKeywordOrError(keyword));
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDef(outer_bindings));
  XLS_ASSIGN_OR_RETURN(bool is_alias, TryDropToken(TokenKind::kEquals));
  if (is_alias) {
    std::variant<NameRef*, ColonRef*> target;
    XLS_ASSIGN_OR_RETURN(target, ParseNameOrColonRef(outer_bindings));
    XLS_ASSIGN_OR_RETURN(bool has_parametrics, PeekTokenIs(TokenKind::kOAngle));
    std::vector<ExprOrType> parametrics;
    if (has_parametrics) {
      XLS_ASSIGN_OR_RETURN(parametrics, ParseParametrics(outer_bindings));
    }
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kSemi, &leading_token,
                                         "';' at end of proc alias"));
    Span span(start_pos, GetPos());
    return module_->Make<ProcAlias>(span, name_def, target, is_public,
                                    parametrics);
  }

  // Bindings for "within the proc" scope.
  //
  // These are filled with e.g. the proc's name, the parametric bindings for
  // this proc.
  Bindings proc_bindings(&outer_bindings);
  proc_bindings.Add(name_def->identifier(), name_def);

  // These are the proc bindings with the addition of proc members -- we want to
  // exclude members for the `config()` function evaluation.
  //
  // Note that anything we add to the `proc_bindings` shows up in the
  // `member_bindings`.
  Bindings member_bindings(&proc_bindings);

  // Parse any parametrics for the proc.
  XLS_ASSIGN_OR_RETURN(bool dropped_oangle, TryDropToken(TokenKind::kOAngle));
  std::vector<ParametricBinding*> parametric_bindings;
  if (dropped_oangle) {  // Parametric.
    XLS_ASSIGN_OR_RETURN(parametric_bindings,
                         ParseParametricBindings(proc_bindings));
  }

  Pos obrace_pos;
  XLS_RETURN_IF_ERROR(DropTokenOrError(
      TokenKind::kOBrace, nullptr, "'{' at start of proc-like", &obrace_pos));

  // Helper, if "f" is already non-null we give back an appropriate error
  // message given the "peek" token that names the function.
  auto check_not_yet_specified =
      [this, name_def](Function* f, const Token* peek) -> absl::Status {
    if (f != nullptr) {
      return ParseErrorStatus(
          peek->span(),
          absl::StrFormat("proc `%s` %s function was already specified @ %s",
                          name_def->identifier(), *peek->GetValue(),
                          peek->span().ToString(file_table())));
    }
    return absl::OkStatus();
  };

  auto make_collision_error =
      absl::bind_front(&MakeModuleTopCollisionError, file_table());

  // Pre-create a ProcDef node so that Self can refer to it in case this is an
  // impl-style proc.
  auto* proc_def = module_->Make<ProcDef>(
      Span(start_pos, start_pos), name_def, parametric_bindings,
      std::vector<StructMemberNode*>{}, is_public);

  TypeRef* type_ref = module_->Make<TypeRef>(name_def->span(), proc_def);
  TypeAnnotation* self_type = module_->Make<TypeRefTypeAnnotation>(
      name_def->span(), type_ref, std::vector<ExprOrType>{});
  proc_bindings.AddStructAsSelf(self_type);

  ProcLikeBody proc_like_body = {
      .config = nullptr,
      .next = nullptr,
      .init = nullptr,
  };
  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  std::optional<const Token*> first_semi_separator;
  std::optional<const Token*> first_comma_separator;
  while (peek->kind() != TokenKind::kCBrace) {
    std::optional<ChannelStrictness> strictness;
    std::optional<FlowControl> flow_control;
    while (peek->kind() == TokenKind::kHash) {
      Pos hash_pos = GetPos();
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kHash));
      XLS_ASSIGN_OR_RETURN(Attribute * attr, ParseAttribute(hash_pos));
      XLS_RETURN_IF_ERROR(ValidateChannelAttribute(attr, strictness.has_value(),
                                                   flow_control.has_value()));
      std::string attribute_string =
          std::get<AttributeData::StringLiteralArgument>(attr->args()[0]).text;
      if (attr->attribute_kind() == AttributeKind::kChannelStrictness) {
        XLS_ASSIGN_OR_RETURN(strictness,
                             ChannelStrictnessFromString(attribute_string));
      }
      if (attr->attribute_kind() == AttributeKind::kChannelFlowControl) {
        XLS_ASSIGN_OR_RETURN(flow_control,
                             StringToFlowControl(attribute_string));
      }
      XLS_ASSIGN_OR_RETURN(peek, PeekToken());
    }

    if (peek->IsKeyword(Keyword::kType)) {
      if (strictness.has_value() || flow_control.has_value()) {
        return ParseErrorStatus(peek->span(),
                                "Attribute not supported on type alias");
      }
      XLS_ASSIGN_OR_RETURN(
          TypeAlias * type_alias,
          ParseTypeAlias(GetPos(), /*is_public=*/false, proc_bindings));
      proc_like_body.stmts.push_back(type_alias);
    } else if (peek->IsKeyword(Keyword::kConst)) {
      if (strictness.has_value() || flow_control.has_value()) {
        return ParseErrorStatus(peek->span(),
                                "Attribute not supported on constant def");
      }
      XLS_ASSIGN_OR_RETURN(
          ConstantDef * constant,
          ParseConstantDef(GetPos(), /*is_public=*/false, proc_bindings));
      proc_like_body.stmts.push_back(constant);
    } else if (peek->IsIdentifier("config")) {
      if (strictness.has_value() || flow_control.has_value()) {
        return ParseErrorStatus(peek->span(),
                                "Attribute not supported on config function");
      }
      XLS_RETURN_IF_ERROR(check_not_yet_specified(proc_like_body.config, peek));

      // We make a more specific/helpful error message when you try to refer to
      // a name that the config function is supposed to define from within the
      // config function.
      auto specialize_config_name_error =
          [proc_like_body](const absl::Status& status) {
            absl::StatusBuilder builder(status);
            std::optional<std::string_view> bad_name =
                MaybeExtractParseNameError(status);
            if (bad_name.has_value() &&
                HasMemberNamed(proc_like_body, bad_name.value())) {
              builder << absl::StreamFormat(
                  "\"%s\" is a proc member, but those cannot be referenced "
                  "from within a proc config function.",
                  bad_name.value());
            }
            return builder;
          };

      // Note: the config function does not have access to the proc members,
      // because that's what it is defining. It does, however, have access to
      // type aliases and similar. As a result, we use `proc_bindings` instead
      // of `member_bindings` as the base bindings here.
      Bindings this_bindings(&proc_bindings);
      XLS_ASSIGN_OR_RETURN(Function * config,
                           ParseProcConfig(this_bindings, parametric_bindings,
                                           proc_like_body.members,
                                           name_def->identifier(), is_public),
                           _.With(specialize_config_name_error));

      proc_like_body.config = config;

      // TODO(https://github.com/google/xls/issues/1029): 2024-03-25 this is a
      // bit of a kluge -- we add a function identifier that uses a reserved
      // character to the outer (e.g. module-level) bindings to avoid
      // collisions.
      outer_bindings.Add(config->name_def()->identifier(), config->name_def());

      XLS_RETURN_IF_ERROR(module_->AddTop(config, make_collision_error));
      proc_like_body.stmts.push_back(config);
    } else if (peek->IsIdentifier("next")) {
      if (strictness.has_value() || flow_control.has_value()) {
        return ParseErrorStatus(peek->span(),
                                "Attribute not supported on next function");
      }
      XLS_RETURN_IF_ERROR(check_not_yet_specified(proc_like_body.next, peek));

      // Note: parsing of the `next()` function does have access to members,
      // unlike `config()`.
      XLS_ASSIGN_OR_RETURN(Function * next,
                           ParseProcNext(member_bindings, parametric_bindings,
                                         name_def->identifier(), is_public));
      proc_like_body.next = next;
      XLS_RETURN_IF_ERROR(module_->AddTop(next, make_collision_error));

      // TODO(https://github.com/google/xls/issues/1029): 2024-03-25 this is a
      // bit of a kluge -- we add a function identifier that uses a reserved
      // character to the outer (e.g. module-level) bindings to avoid
      // collisions.
      outer_bindings.Add(next->name_def()->identifier(), next->name_def());
      proc_like_body.stmts.push_back(next);
    } else if (peek->IsIdentifier("init")) {
      if (strictness.has_value() || flow_control.has_value()) {
        return ParseErrorStatus(peek->span(),
                                "Attribute not supported on init function");
      }
      XLS_RETURN_IF_ERROR(check_not_yet_specified(proc_like_body.init, peek));

      XLS_ASSIGN_OR_RETURN(Function * init,
                           ParseProcInit(member_bindings, parametric_bindings,
                                         name_def->identifier(), is_public));
      proc_like_body.init = init;
      XLS_RETURN_IF_ERROR(module_->AddTop(init, make_collision_error));

      // TODO(https://github.com/google/xls/issues/1029): 2024-03-25 this is a
      // bit of a kluge -- we add a function identifier that uses a reserved
      // character to the outer (e.g. module-level) bindings to avoid
      // collisions.
      outer_bindings.Add(init->name_def()->identifier(), init->name_def());
      proc_like_body.stmts.push_back(init);
    } else if (peek->kind() == TokenKind::kIdentifier) {
      XLS_ASSIGN_OR_RETURN(Token identifier_tok, PopToken());
      XLS_ASSIGN_OR_RETURN(bool peek_is_colon, PeekTokenIs(TokenKind::kColon));
      // If there's a colon after the identifier, we're parsing a proc member.
      if (peek_is_colon) {
        // Note: to parse a member, we use the memberless bindings (e.g. to
        // capture type aliases and similar) and them collapse the new member
        // binding into the proc-level bindings.
        XLS_ASSIGN_OR_RETURN(ProcMember * member,
                             ParseProcMember(member_bindings, identifier_tok,
                                             strictness, flow_control));
        XLS_ASSIGN_OR_RETURN(const Token* separator, PeekToken());
        if (!separator->IsKindIn(
                {TokenKind::kSemi, TokenKind::kComma, TokenKind::kCBrace})) {
          return ParseErrorStatus(
              separator->span(),
              absl::StrCat("Expected a ';' or ',' after proc member, got: ",
                           separator->ToString()));
        }
        if (!first_comma_separator.has_value() &&
            separator->kind() == TokenKind::kComma) {
          first_comma_separator = separator;
        }
        if (!first_semi_separator.has_value() &&
            separator->kind() == TokenKind::kSemi) {
          first_semi_separator = separator;
        }
        if (separator->kind() != TokenKind::kCBrace) {
          CHECK_OK(DropToken());
        }
        proc_like_body.members.push_back(member);
        proc_like_body.stmts.push_back(member);
      } else if (identifier_tok.IsIdentifier(kConstAssertIdentifier)) {
        XLS_ASSIGN_OR_RETURN(ConstAssert * const_assert,
                             ParseConstAssert(proc_bindings, &identifier_tok));
        proc_like_body.stmts.push_back(const_assert);
      } else {
        return ParseErrorStatus(
            peek->span(),
            absl::StrFormat(
                "Expected either a proc member, type alias, or `%s` at proc "
                "scope; got identifier: `%s`",
                kConstAssertIdentifier, *peek->GetValue()));
      }
    } else {
      return ParseErrorStatus(
          peek->span(),
          absl::StrFormat("Unexpected token in proc body: %s; want one of "
                          "'config', 'next', or 'init'",
                          peek->ToErrorString()));
    }

    XLS_ASSIGN_OR_RETURN(peek, PeekToken());
  }

  const bool has_any_functions = proc_like_body.config != nullptr ||
                                 proc_like_body.next != nullptr ||
                                 proc_like_body.init != nullptr;
  std::vector<std::string_view> missing_functions;
  if (proc_like_body.init == nullptr) {
    missing_functions.push_back("`init`");
  }
  if (proc_like_body.config == nullptr) {
    missing_functions.push_back("`config`");
  }
  if (proc_like_body.next == nullptr) {
    missing_functions.push_back("`next`");
  }
  if (has_any_functions && !missing_functions.empty()) {
    return ParseErrorStatus(
        Span(leading_token.span().start(), GetPos()),
        absl::StrFormat("Procs must define `init`, `config` and `next` "
                        "functions; missing: %s.",
                        absl::StrJoin(missing_functions, ", ")));
  }

  XLS_ASSIGN_OR_RETURN(Token cbrace, PopTokenOrError(TokenKind::kCBrace));
  const Span span(start_pos, cbrace.span().limit());
  const Span body_span(obrace_pos, cbrace.span().limit());

  if (!has_any_functions) {
    if (first_semi_separator.has_value()) {
      return ParseErrorStatus(
          (*first_semi_separator)->span(),
          "Impl-style procs must use commas to separate members.");
    }
    // Assume this is an impl-style proc and return a `ProcDef` for it.
    proc_def->set_span(span);
    std::vector<StructMemberNode*> struct_members =
        ConvertProcMembersToStructMembers(module_, proc_like_body.members);
    for (StructMemberNode* sm : struct_members) {
      proc_def->AddMember(sm);
    }
    proc_def->SetParentage();
    name_def->set_definer(proc_def);
    outer_bindings.Add(name_def->identifier(), proc_def);
    return proc_def;
  }

  if (first_comma_separator.has_value()) {
    return ParseErrorStatus(
        (*first_comma_separator)->span(),
        "Non-impl-style procs must use semicolons to separate members.");
  }

  // Just as with proc member decls, we need the init fn to have its own return
  // type, to avoid parent/child relationship violations.
  TypeAnnotation* type_to_clone;
  if (module_->attributes().contains(ModuleAttribute::kExplicitStateAccess)) {
    if (proc_like_body.next->params().empty()) {
      type_to_clone = proc_like_body.next->return_type();
    } else if (proc_like_body.next->params().size() == 1) {
      type_to_clone = proc_like_body.next->params()[0]->type_annotation();
    } else {
      std::vector<TypeAnnotation*> member_types;
      member_types.reserve(proc_like_body.next->params().size());
      for (Param* param : proc_like_body.next->params()) {
        XLS_ASSIGN_OR_RETURN(TypeAnnotation * cloned_type,
                             CloneNode(param->type_annotation(),
                                       &PreserveTypeDefinitionsReplacer));
        member_types.push_back(cloned_type);
      }
      Span span(proc_like_body.next->params().front()->span().start(),
                proc_like_body.next->params().back()->span().limit());
      type_to_clone = module_->Make<TupleTypeAnnotation>(span, member_types);
    }
  } else {
    type_to_clone = proc_like_body.next->return_type();
  }

  XLS_ASSIGN_OR_RETURN(
      TypeAnnotation * init_return_type,
      CloneNode(type_to_clone, &PreserveTypeDefinitionsReplacer));
  init_return_type->SetParentage();
  proc_like_body.init->set_return_type(init_return_type);
  proc_like_body.init->SetParentage();

  auto* proc_like = module_->Make<T>(span, body_span, name_def,
                                     std::move(parametric_bindings),
                                     proc_like_body, is_public);

  // Now that the proc is defined we can set a bunch of links to point at it.
  proc_like_body.config->set_proc(proc_like);
  proc_like_body.next->set_proc(proc_like);
  proc_like_body.init->set_proc(proc_like);
  name_def->set_definer(proc_like);

  XLS_RETURN_IF_ERROR(VerifyParentage(proc_like));
  return proc_like;
}

absl::Status Parser::ValidateChannelAttribute(Attribute* attr,
                                              bool strictness_has_value,
                                              bool flow_control_has_value) {
  if (attr->attribute_kind() != AttributeKind::kChannelStrictness &&
      attr->attribute_kind() != AttributeKind::kChannelFlowControl) {
    return ParseErrorStatus(
        *attr->GetSpan(),
        "Only `channel_strictness` or `channel_flow_control` attributes "
        "are supported on proc members");
  }
  if (!module_->attributes().contains(ModuleAttribute::kChannelAttributes)) {
    return ParseErrorStatus(
        *attr->GetSpan(),
        "#[channel_strictness(...)] syntax is not enabled for this module; "
        "enable with `#![feature(channel_attributes)]` at module scope");
  }
  if (attr->args().size() != 1 ||
      !std::holds_alternative<AttributeData::StringLiteralArgument>(
          attr->args()[0])) {
    return ParseErrorStatus(
        *attr->GetSpan(),
        "#[channel_strictness(...)] and #[channel_flow_control(...)] "
        "attributes each require a single string literal argument");
  }
  if (attr->attribute_kind() == AttributeKind::kChannelStrictness &&
      strictness_has_value) {
    return ParseErrorStatus(
        *attr->GetSpan(),
        "`channel_strictness` attribute defined multiple times");
  }
  if (attr->attribute_kind() == AttributeKind::kChannelFlowControl &&
      flow_control_has_value) {
    return ParseErrorStatus(
        *attr->GetSpan(),
        "`channel_flow_control` attribute defined multiple times");
  }
  return absl::OkStatus();
}

absl::StatusOr<ModuleMember> Parser::ParseProc(const Pos& start_pos,
                                               bool is_public,
                                               Bindings& outer_bindings) {
  return ParseProcLike<Proc>(start_pos, is_public, outer_bindings,
                             Keyword::kProc);
}

absl::StatusOr<ChannelDecl*> Parser::ParseChannelDecl(
    Bindings& bindings, const std::optional<ChannelConfig>& channel_config) {
  XLS_ASSIGN_OR_RETURN(Token channel, PopKeywordOrError(Keyword::kChan));

  std::optional<std::vector<Expr*>> dims = std::nullopt;
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOAngle));

  // For parametric instantiation we allow a form like:
  //
  //  chan<MyStruct<Y>>
  //
  // Which can require us to interpret the >> as two close-angle tokens instead
  // of a single '>>' token.
  Scanner::CAngleContextGuard guard = EnterSeparateCAngleContext();
  XLS_ASSIGN_OR_RETURN(auto* type, ParseTypeAnnotation(bindings));
  Pos limit_pos = type->span().limit();

  XLS_ASSIGN_OR_RETURN(bool dropped_comma, TryDropToken(TokenKind::kComma));
  std::optional<ExprOrType> fifo_depth_parametric;
  if (dropped_comma) {
    XLS_ASSIGN_OR_RETURN(fifo_depth_parametric, ParseParametricArg(bindings));
    limit_pos = ExprOrTypeSpan(fifo_depth_parametric.value()).limit();
  }
  XLS_ASSIGN_OR_RETURN(Token cangle_tok, PopTokenOrError(TokenKind::kCAngle));

  ChannelDeclMetadata channel_metadata = std::monostate{};
  if (channel_config.has_value()) {
    channel_metadata = *channel_config;
  }

  if (fifo_depth_parametric.has_value()) {
    if (module_->attributes().contains(ModuleAttribute::kChannelAttributes)) {
      return ParseErrorStatus(
          ExprOrTypeSpan(*fifo_depth_parametric),
          "Cannot specify fifo depth when new-style channel attributes are "
          "enabled, please use the new syntax.");
    }
    if (channel_config.has_value()) {
      // Should not happen because the previous check for
      // #[feature(channel_attributes)] should prevent this from happening, but
      // let's double check.
      return ParseErrorStatus(
          ExprOrTypeSpan(*fifo_depth_parametric),
          "Cannot specify both fifo depth and channel config.");
    }
    if (std::holds_alternative<Expr*>(*fifo_depth_parametric)) {
      channel_metadata = std::get<Expr*>(*fifo_depth_parametric);
    } else {
      return ParseErrorStatus(
          ExprOrTypeSpan(*fifo_depth_parametric),
          "Expected fifo depth to be expression, got type.");
    }
  }

  XLS_ASSIGN_OR_RETURN(bool peek_is_obrack, PeekTokenIs(TokenKind::kOBrack));
  if (peek_is_obrack) {
    XLS_ASSIGN_OR_RETURN(dims, ParseDims(bindings, &limit_pos));
  }

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOParen, nullptr,
                                       "expect '(' for channel declaration"));
  XLS_ASSIGN_OR_RETURN(Expr * channel_name_expr, ParseExpression(bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(
      TokenKind::kCParen, nullptr,
      "expect ')' at end of channel declaration (after name)"));

  XLS_RET_CHECK_NE(channel_name_expr, nullptr);
  return module_->Make<ChannelDecl>(Span(channel.span().start(), limit_pos),
                                    type, dims, channel_metadata,
                                    *channel_name_expr);
}

absl::StatusOr<std::vector<Expr*>> Parser::ParseDims(Bindings& bindings,
                                                     Pos* limit_pos) {
  XLS_ASSIGN_OR_RETURN(Token obrack, PopTokenOrError(TokenKind::kOBrack));

  XLS_ASSIGN_OR_RETURN(bool peek_is_cbrack, PeekTokenIs(TokenKind::kCBrack));
  if (peek_is_cbrack) {
    return ParseErrorStatus(
        obrack.span(),
        "Unsized arrays are not supported, a (constant) size is required.");
  }

  XLS_ASSIGN_OR_RETURN(Expr * first_dim,
                       ParseRangeExpression(bindings, kNoRestrictions));

  std::vector<Expr*> dims = {first_dim};
  const char* const kContext = "at end of type dimensions";
  XLS_RETURN_IF_ERROR(
      DropTokenOrError(TokenKind::kCBrack, &obrack, kContext, limit_pos));
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_obrack,
                         TryDropToken(TokenKind::kOBrack, limit_pos));
    if (!dropped_obrack) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(Expr * dim,
                         ParseRangeExpression(bindings, kNoRestrictions));
    dims.push_back(dim);
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrack, /*start=*/&obrack,
                                         /*context=*/kContext,
                                         /*limit_pos=*/limit_pos));
  }
  return dims;
}

absl::StatusOr<TypeRef*> Parser::ParseModTypeRef(Bindings& bindings,
                                                 const Token& start_tok) {
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kDoubleColon));
  XLS_ASSIGN_OR_RETURN(
      BoundNode bn, bindings.ResolveNodeOrError(
                        *start_tok.GetValue(), start_tok.span(), file_table()));
  if (!std::holds_alternative<Import*>(bn) &&
      !std::holds_alternative<UseTreeEntry*>(bn)) {
    return ParseErrorStatus(
        start_tok.span(),
        absl::StrFormat("Expected module for module-reference; got %s",
                        ToAstNode(bn)->ToString()));
  }
  XLS_ASSIGN_OR_RETURN(NameRef * subject, ParseNameRef(bindings, &start_tok));
  XLS_ASSIGN_OR_RETURN(Token type_name,
                       PopTokenOrError(TokenKind::kIdentifier, &start_tok,
                                       "module type-reference"));
  const Span span(start_tok.span().start(), type_name.span().limit());
  ColonRef* mod_ref =
      module_->Make<ColonRef>(span, subject, *type_name.GetValue());
  return module_->Make<TypeRef>(span, mod_ref);
}

absl::StatusOr<Let*> Parser::ParseLet(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(Token start_tok, PopToken());
  bool const_;
  if (start_tok.IsKeyword(Keyword::kLet)) {
    const_ = false;
  } else if (start_tok.IsKeyword(Keyword::kConst)) {
    const_ = true;
  } else {
    return ParseErrorStatus(
        start_tok.span(),
        absl::StrFormat("Expected 'let' or 'const'; got %s @ %s",
                        start_tok.ToErrorString(),
                        start_tok.span().ToString(file_table())));
  }

  XLS_ASSIGN_OR_RETURN(bool peek_is_mut, PeekTokenIs(Keyword::kMut));
  if (peek_is_mut) {
    return ParseErrorStatus(
        start_tok.span(),
        "`mut` and mutable bindings are not supported in DSLX");
  }

  Bindings new_bindings(&bindings);
  NameDef* name_def = nullptr;
  std::optional<PatternTree> pattern;
  XLS_ASSIGN_OR_RETURN(bool peek_is_oparen, PeekTokenIs(TokenKind::kOParen));
  XLS_ASSIGN_OR_RETURN(const Token* next, PeekToken(1));
  if (peek_is_oparen) {
    XLS_ASSIGN_OR_RETURN(pattern, ParseNameDefPattern(new_bindings));
  } else if (!const_ &&
             next->IsKindIn({TokenKind::kOBrace, TokenKind::kDoubleColon,
                             TokenKind::kOAngle})) {
    XLS_ASSIGN_OR_RETURN(pattern, ParseStructLetPattern(new_bindings));
  } else {
    XLS_ASSIGN_OR_RETURN(name_def, ParseNameDef(new_bindings));
    if (name_def->identifier() == "_") {
      pattern = module_->Make<WildcardPattern>(name_def->span());
    } else {
      pattern = name_def;
    }
  }

  if (const_) {
    // Constant definitions cannot use destructuring assignment.
    if (FlattenPattern(*pattern).size() != 1) {
      return ParseErrorStatus(
          GetPatternSpan(*pattern),
          absl::StrFormat(
              "Constant definitions can not use destructuring assignment: %s",
              PatternToString(*pattern)));
    }
    // Constant definitions cannot use wildcards.
    if (GetPatternNameDefs(*pattern).empty()) {
      return ParseErrorStatus(
          GetPatternSpan(*pattern),
          absl::StrFormat(
              "Constant definitions cannot use wildcard pattern: %s",
              PatternToString(*pattern)));
    }
  }

  XLS_ASSIGN_OR_RETURN(bool dropped_colon, TryDropToken(TokenKind::kColon));
  TypeAnnotation* annotated_type = nullptr;
  if (dropped_colon) {
    XLS_ASSIGN_OR_RETURN(annotated_type, ParseTypeAnnotation(bindings));
  }

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kEquals));
  XLS_ASSIGN_OR_RETURN(Expr * rhs, ParseExpression(bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kSemi));

  Span span(start_tok.span().start(), GetPos());
  Let* let = module_->Make<Let>(span, *pattern, annotated_type, rhs, const_);
  if (const_ && name_def != nullptr) {
    name_def->set_definer(let);
  } else if (name_def != nullptr) {
    name_def->set_definer(rhs);
  }

  // Now that we're dong parsing the RHS expression using the old bindings,
  // update the old bindings with the bindings made by this let statement.
  bindings.ConsumeChild(&new_bindings);
  return let;
}

absl::StatusOr<ForLoopBase*> Parser::ParseFor(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(Token for_kw, PopToken());
  bool is_const_for = for_kw.IsKeyword(Keyword::kConst);
  if (is_const_for) {
    XLS_ASSIGN_OR_RETURN(for_kw, PopToken());
  }
  bool is_unroll_for = for_kw.IsKeyword(Keyword::kUnrollFor);
  XLS_RET_CHECK(for_kw.IsKeyword(Keyword::kFor) || is_unroll_for);

  Bindings for_bindings(&bindings);
  XLS_ASSIGN_OR_RETURN(PatternTree pattern, ParseNameDefPattern(for_bindings));
  XLS_ASSIGN_OR_RETURN(bool peek_is_colon, PeekTokenIs(TokenKind::kColon));
  TypeAnnotation* type = nullptr;
  if (peek_is_colon) {
    XLS_RETURN_IF_ERROR(
        DropTokenOrError(TokenKind::kColon, /*start=*/nullptr,
                         "Expect type annotation on for-loop values."));
    XLS_ASSIGN_OR_RETURN(type, ParseTypeAnnotation(for_bindings));
  }
  XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kIn));
  XLS_ASSIGN_OR_RETURN(
      Expr * iterable,
      ParseExpression(bindings,
                      MakeRestrictions({ExprRestriction::kNoStructLiteral})));
  XLS_ASSIGN_OR_RETURN(StatementBlock * body,
                       ParseBlockExpression(for_bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(
      TokenKind::kOParen, &for_kw,
      "Need an initial accumulator value to start the for loop."));

  // We must be sure to use the outer bindings when parsing the init
  // expression, since the for loop bindings haven't happened yet (no loop
  // trips have iterated when the init value is evaluated).
  XLS_ASSIGN_OR_RETURN(Expr * init, ParseExpression(bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCParen));

  if (is_const_for || is_unroll_for) {
    return module_->Make<ConstFor>(Span(for_kw.span().start(), GetPos()),
                                   pattern, type, iterable, body, init,
                                   is_unroll_for);
  } else {
    return module_->Make<For>(Span(for_kw.span().start(), GetPos()), pattern,
                              type, iterable, body, init);
  }
}

absl::StatusOr<std::variant<EnumDef*, SumDef*>> Parser::ParseEnumDef(
    const Pos& start_pos, bool is_public, Bindings& bindings) {
  XLS_RETURN_IF_ERROR(PopKeywordOrError(Keyword::kEnum).status());

  // We don't bind the enum's name until the end to prevent recursive references
  // to itself in its body.
  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDefNoBind());
  XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, bindings));

  Bindings enum_bindings(&bindings);

  XLS_ASSIGN_OR_RETURN(bool dropped_oangle, TryDropToken(TokenKind::kOAngle));
  std::vector<ParametricBinding*> parametric_bindings;
  if (dropped_oangle) {
    XLS_ASSIGN_OR_RETURN(parametric_bindings,
                         ParseParametricBindings(enum_bindings));
  }

  XLS_ASSIGN_OR_RETURN(bool saw_colon, TryDropToken(TokenKind::kColon));
  TypeAnnotation* type_annotation = nullptr;
  if (saw_colon) {
    XLS_ASSIGN_OR_RETURN(type_annotation, ParseTypeAnnotation(enum_bindings));
  }
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace));

  struct ParsedEntry {
    Span span;
    NameDef* name_def;
    SumVariant::Payload payload;
    Expr* discriminant;
    std::optional<Span> payload_span;
    std::optional<Span> discriminant_equals_span;
  };

  auto parse_struct_member =
      [this, &enum_bindings]() -> absl::StatusOr<StructMemberNode*> {
    Pos node_start_pos = GetPos();
    XLS_ASSIGN_OR_RETURN(NameDef * member_name, ParseNameDefNoBind());
    XLS_ASSIGN_OR_RETURN(
        Token colon,
        PopTokenOrError(
            TokenKind::kColon, /*start=*/nullptr,
            "Expect type annotation on semantic-sum variant field"));
    XLS_ASSIGN_OR_RETURN(TypeAnnotation * type,
                         ParseTypeAnnotation(enum_bindings));
    return module_->Make<StructMemberNode>(Span(node_start_pos, GetPos()),
                                           member_name, colon.span(), type);
  };

  auto parse_entry = [this, &enum_bindings, &parse_struct_member,
                      &name_def]() -> absl::StatusOr<ParsedEntry> {
    Pos variant_start = GetPos();
    XLS_ASSIGN_OR_RETURN(NameDef * variant_name, ParseNameDefNoBind());

    XLS_ASSIGN_OR_RETURN(std::optional<Token> oparen,
                         TryPopToken(TokenKind::kOParen));
    if (oparen.has_value()) {
      auto parse_payload =
          [this, &enum_bindings]() -> absl::StatusOr<TypeAnnotation*> {
        return ParseTypeAnnotation(enum_bindings);
      };
      Pos payload_limit;
      XLS_ASSIGN_OR_RETURN(
          std::vector<TypeAnnotation*> tuple_members,
          ParseCommaSeq<TypeAnnotation*>(parse_payload, TokenKind::kCParen,
                                         &payload_limit));
      const Span payload_span(oparen->span().start(), payload_limit);
      XLS_ASSIGN_OR_RETURN(std::optional<Token> equals,
                           TryPopToken(TokenKind::kEquals));
      Expr* discriminant = nullptr;
      std::optional<Span> discriminant_equals_span;
      if (equals.has_value()) {
        discriminant_equals_span = equals->span();
        XLS_ASSIGN_OR_RETURN(discriminant, ParseExpression(enum_bindings));
      }
      return ParsedEntry{
          .span = Span(variant_start, GetPos()),
          .name_def = variant_name,
          .payload = module_->Make<TupleTypeAnnotation>(
              payload_span, std::move(tuple_members)),
          .discriminant = discriminant,
          .payload_span = payload_span,
          .discriminant_equals_span = discriminant_equals_span,
      };
    }

    XLS_ASSIGN_OR_RETURN(std::optional<Token> obrace,
                         TryPopToken(TokenKind::kOBrace));
    if (obrace.has_value()) {
      Pos payload_limit;
      XLS_ASSIGN_OR_RETURN(
          std::vector<StructMemberNode*> struct_members,
          ParseCommaSeq<StructMemberNode*>(parse_struct_member,
                                           TokenKind::kCBrace, &payload_limit));
      absl::flat_hash_set<std::string> seen_member_names;
      for (StructMemberNode* struct_member : struct_members) {
        if (!seen_member_names.insert(struct_member->name()).second) {
          return ParseErrorStatus(
              struct_member->name_def()->span(),
              absl::StrFormat("Sum variant `%s` field `%s` is defined more "
                              "than once in sum `%s`",
                              variant_name->identifier(), struct_member->name(),
                              name_def->identifier()));
        }
      }
      const Span payload_span(obrace->span().start(), payload_limit);
      XLS_ASSIGN_OR_RETURN(std::optional<Token> equals,
                           TryPopToken(TokenKind::kEquals));
      Expr* discriminant = nullptr;
      std::optional<Span> discriminant_equals_span;
      if (equals.has_value()) {
        discriminant_equals_span = equals->span();
        XLS_ASSIGN_OR_RETURN(discriminant, ParseExpression(enum_bindings));
      }
      return ParsedEntry{
          .span = Span(variant_start, GetPos()),
          .name_def = variant_name,
          .payload = NamedFields(std::move(struct_members)),
          .discriminant = discriminant,
          .payload_span = payload_span,
          .discriminant_equals_span = discriminant_equals_span,
      };
    }

    XLS_ASSIGN_OR_RETURN(std::optional<Token> equals,
                         TryPopToken(TokenKind::kEquals));
    Expr* discriminant = nullptr;
    std::optional<Span> discriminant_equals_span;
    if (equals.has_value()) {
      discriminant_equals_span = equals->span();
      XLS_ASSIGN_OR_RETURN(discriminant, ParseExpression(enum_bindings));
    }
    return ParsedEntry{
        .span = Span(variant_start, GetPos()),
        .name_def = variant_name,
        .payload = std::monostate{},
        .discriminant = discriminant,
        .payload_span = std::nullopt,
        .discriminant_equals_span = discriminant_equals_span,
    };
  };

  XLS_ASSIGN_OR_RETURN(
      std::vector<ParsedEntry> entries,
      ParseCommaSeq<ParsedEntry>(parse_entry, TokenKind::kCBrace));

  const bool has_payload_syntax =
      absl::c_any_of(entries, [](const ParsedEntry& entry) {
        return !std::holds_alternative<std::monostate>(entry.payload);
      });
  const bool is_semantic_sum =
      has_payload_syntax || (entries.empty() && type_annotation == nullptr);
  const bool has_discriminants = absl::c_any_of(
      entries,
      [](const ParsedEntry& entry) { return entry.discriminant != nullptr; });
  const bool all_have_discriminants = absl::c_all_of(
      entries,
      [](const ParsedEntry& entry) { return entry.discriminant != nullptr; });

  if (!is_semantic_sum) {
    if (!parametric_bindings.empty()) {
      return ParseErrorStatus(
          name_def->span(),
          "Parametric bindings are only supported on semantic sums.");
    }
    if (!all_have_discriminants) {
      return ParseErrorStatus(
          name_def->span(),
          absl::StrFormat(
              "Numeric enum `%s` requires a value for every member.",
              name_def->identifier()));
    }
    std::vector<EnumMember> enum_members;
    enum_members.reserve(entries.size());
    for (const ParsedEntry& entry : entries) {
      enum_members.push_back(EnumMember{
          .name_def = entry.name_def,
          .value = entry.discriminant,
      });
    }
    auto* enum_def = module_->Make<EnumDef>(Span(start_pos, GetPos()), name_def,
                                            type_annotation,
                                            std::move(enum_members), is_public);
    bindings.Add(name_def->identifier(), enum_def);
    name_def->set_definer(enum_def);
    return enum_def;
  }

  if (!entries.empty() && has_discriminants != all_have_discriminants) {
    return ParseErrorStatus(
        name_def->span(),
        absl::StrFormat(
            "Semantic sum `%s` must use either all implicit or all explicit "
            "discriminants.",
            name_def->identifier()));
  } else if (type_annotation != nullptr && !entries.empty() &&
             !all_have_discriminants) {
    return ParseErrorStatus(
        name_def->span(),
        absl::StrFormat(
            "Semantic sum `%s` with a tag type annotation requires explicit "
            "discriminants on every variant.",
            name_def->identifier()));
  }

  std::vector<SumVariant*> variants;
  variants.reserve(entries.size());
  for (ParsedEntry& entry : entries) {
    variants.push_back(module_->Make<SumVariant>(
        entry.span, entry.name_def, std::move(entry.payload),
        entry.discriminant == nullptr
            ? std::nullopt
            : std::optional<Expr*>(entry.discriminant),
        entry.payload_span, entry.discriminant_equals_span));
  }
  absl::flat_hash_set<std::string> seen_variant_names;
  for (SumVariant* variant : variants) {
    if (!seen_variant_names.insert(variant->identifier()).second) {
      return ParseErrorStatus(
          variant->name_def()->span(),
          absl::StrFormat(
              "Sum variant `%s` is defined more than once in sum `%s`",
              variant->identifier(), name_def->identifier()));
    }
  }

  auto* sum_def = module_->Make<SumDef>(
      Span(start_pos, GetPos()), name_def, std::move(parametric_bindings),
      std::move(variants), is_public, type_annotation);
  bindings.Add(name_def->identifier(), sum_def);
  name_def->set_definer(sum_def);
  return sum_def;
}

absl::StatusOr<TypeAnnotation*> Parser::MakeBuiltinTypeAnnotation(
    const Span& span, const Token& tok, absl::Span<Expr* const> dims) {
  XLS_ASSIGN_OR_RETURN(BuiltinType builtin_type, TokenToBuiltinType(tok));
  auto* builtin_name_def = module_->GetOrCreateBuiltinNameDef(*tok.GetValue());
  TypeAnnotation* elem_type = module_->Make<BuiltinTypeAnnotation>(
      tok.span(), builtin_type, builtin_name_def);
  for (Expr* dim : dims) {
    elem_type = module_->Make<ArrayTypeAnnotation>(span, elem_type, dim);
  }
  return elem_type;
}

absl::StatusOr<TypeAnnotation*> Parser::MakeTypeRefTypeAnnotation(
    const Span& span, TypeRefOrAnnotation type_ref,
    absl::Span<Expr* const> dims, std::vector<ExprOrType> parametrics) {
  TypeAnnotation* elem_type;
  if (std::holds_alternative<TypeAnnotation*>(type_ref)) {
    elem_type = std::get<TypeAnnotation*>(type_ref);
  } else {
    elem_type = module_->Make<TypeRefTypeAnnotation>(
        span, std::get<TypeRef*>(type_ref), std::move(parametrics));
  }
  for (Expr* dim : dims) {
    elem_type = module_->Make<ArrayTypeAnnotation>(span, elem_type, dim);
  }
  return elem_type;
}

absl::StatusOr<std::variant<NameDef*, WildcardPattern*, RestOfTuple*>>
Parser::ParseNameDefOrWildcard(Bindings& bindings) {
  XLS_ASSIGN_OR_RETURN(std::optional<Token> tok, TryPopIdentifierToken("_"));
  if (tok) {
    return module_->Make<WildcardPattern>(tok->span());
  }
  XLS_ASSIGN_OR_RETURN(std::optional<Token> rest,
                       TryPopToken(TokenKind::kDoubleDot));
  if (rest) {
    return module_->Make<RestOfTuple>(rest->span());
  }
  return ParseNameDef(bindings);
}

absl::StatusOr<Param*> Parser::ParseParam(
    Bindings& bindings,
    const AnnotationGeneratorFn& missing_annotation_generator) {
  TypeAnnotation* type;
  XLS_ASSIGN_OR_RETURN(NameDef * name, ParseNameDef(bindings));
  XLS_ASSIGN_OR_RETURN(bool peek_is_colon, PeekTokenIs(TokenKind::kColon));
  if (name->identifier() == KeywordToString(Keyword::kSelf)) {
    if (!bindings.HasSelf()) {
      return ParseErrorStatus(
          name->span(),
          "`self` parameter cannot be used outside of a `trait` or `impl`");
    }
    bool explicit_type = peek_is_colon;
    std::optional<TypeAnnotation*> self = bindings.GetImplSelf();
    type = module_->Make<SelfTypeAnnotation>(
        name->span(), explicit_type, self.has_value() ? *self : nullptr);
    if (peek_is_colon) {
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kColon));
      XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kSelfType));
    }
  } else {
    XLS_ASSIGN_OR_RETURN(bool peek_is_colon, PeekTokenIs(TokenKind::kColon));
    if (!peek_is_colon && missing_annotation_generator) {
      XLS_ASSIGN_OR_RETURN(type, missing_annotation_generator(name->span()));
    } else {
      XLS_RETURN_IF_ERROR(
          DropTokenOrError(TokenKind::kColon, /*start=*/nullptr,
                           "Expect type annotation on parameters"));

      XLS_ASSIGN_OR_RETURN(bool dropped_fn, TryDropKeyword(Keyword::kFn));
      if (dropped_fn) {
        // Currently, FunctionTypeAnnotations are only allowed in parameter
        // lists in DSLX, so detect and parse here instead of in
        // ParseTypeAnnotation.
        Pos type_start = GetPos();
        XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOParen));
        auto parse_param_list = [&]() -> absl::StatusOr<const TypeAnnotation*> {
          XLS_ASSIGN_OR_RETURN(const Token* peek_1, PeekToken(1));
          if (peek_1->kind() == TokenKind::kColon) {
            XLS_ASSIGN_OR_RETURN(const Token* peek_0, PeekToken());
            return ParseErrorStatus(
                peek_0->span(),
                "Param list in function parameters must only contain types");
          }
          XLS_ASSIGN_OR_RETURN(const TypeAnnotation* param_type,
                               ParseTypeAnnotation(bindings));
          return param_type;
        };
        XLS_ASSIGN_OR_RETURN(std::vector<const TypeAnnotation*> param_types,
                             ParseCommaSeq<const TypeAnnotation*>(
                                 parse_param_list, TokenKind::kCParen));
        XLS_ASSIGN_OR_RETURN(bool dropped_arrow,
                             TryDropToken(TokenKind::kArrow));
        TypeAnnotation* return_type = nullptr;
        if (dropped_arrow) {
          XLS_ASSIGN_OR_RETURN(return_type, ParseTypeAnnotation(bindings));
        }
        type = module_->Make<FunctionTypeAnnotation>(Span(type_start, GetPos()),
                                                     param_types, return_type);
      } else {
        XLS_ASSIGN_OR_RETURN(type, ParseTypeAnnotation(bindings));
      }
    }
  }
  if (dynamic_cast<SelfTypeAnnotation*>(type) &&
      name->identifier() != KeywordToString(Keyword::kSelf)) {
    return ParseErrorStatus(name->span(),
                            "Parameter with type `Self` must be named `self`");
  }
  auto* param = module_->Make<Param>(name, type);
  name->set_definer(param);
  return param;
}

absl::StatusOr<ProcMember*> Parser::ParseProcMember(
    Bindings& bindings, const Token& identifier_tok,
    std::optional<ChannelStrictness> strictness,
    std::optional<FlowControl> flow_control) {
  XLS_ASSIGN_OR_RETURN(NameDef * name, TokenToNameDef(identifier_tok));
  XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name, bindings));
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kColon, /*start=*/nullptr,
                                       "Expect type annotation on parameters"));
  XLS_ASSIGN_OR_RETURN(TypeAnnotation * type, ParseTypeAnnotation(bindings));
  auto* member =
      module_->Make<ProcMember>(name, type, strictness, flow_control);
  name->set_definer(member);
  bindings.Add(name->identifier(), name);
  return member;
}

absl::StatusOr<std::vector<Param*>> Parser::ParseParams(Bindings& bindings) {
  return ParseParamsInternal(bindings, TokenKind::kOParen, TokenKind::kCParen,
                             /*missing_annotation_generator=*/nullptr);
}

absl::StatusOr<std::vector<Param*>> Parser::ParseParamsInternal(
    Bindings& bindings, TokenKind open_token, TokenKind close_token,
    const AnnotationGeneratorFn& missing_annotation_generator) {
  XLS_RETURN_IF_ERROR(DropTokenOrError(open_token));
  auto sub_production = [&] {
    return ParseParam(bindings, missing_annotation_generator);
  };
  XLS_ASSIGN_OR_RETURN(std::vector<Param*> params,
                       ParseCommaSeq<Param*>(sub_production, close_token));
  for (int i = 1; i < params.size(); i++) {
    Param* p = params.at(i);
    if (dynamic_cast<SelfTypeAnnotation*>(p->type_annotation())) {
      return ParseErrorStatus(p->span(), "`self` must be the first parameter");
    }
  }
  // Ensure parameter identifiers are unique within the list.
  absl::flat_hash_set<std::string> seen_param_names;
  for (Param* p : params) {
    NameDef* name_def = p->name_def();
    const std::string& ident = name_def->identifier();
    if (!seen_param_names.insert(ident).second) {
      return ParseErrorStatus(
          name_def->span(),
          absl::StrFormat(
              "Name `%s` is defined more than once in parameter list", ident));
    }
  }
  return params;
}

absl::StatusOr<Number*> Parser::ParseNumber(Bindings& bindings) {
  // Token pointers are not guaranteed to persist through Peek/Pop calls, so we
  // need to make a copy for logging below.
  XLS_ASSIGN_OR_RETURN(const Token* peek_tmp, PeekToken());
  Token peek = *peek_tmp;

  if (peek.kind() == TokenKind::kNumber ||
      peek.kind() == TokenKind::kCharacter ||
      peek.IsKeywordIn({Keyword::kTrue, Keyword::kFalse})) {
    return TokenToNumber(PopTokenOrDie());
  }

  // Numbers can also be given as u32:4 -- last ditch effort to parse one of
  // those.
  absl::StatusOr<Expr*> cast = ParseCast(bindings);
  if (cast.ok() && dynamic_cast<Number*>(cast.value()) != nullptr) {
    return dynamic_cast<Number*>(cast.value());
  }

  return ParseErrorStatus(peek.span(),
                          absl::StrFormat("Expected number; got %s @ %s",
                                          TokenKindToString(peek.kind()),
                                          peek.span().ToString(file_table())));
}

absl::StatusOr<StructDef*> Parser::ParseStruct(const Pos& start_pos,
                                               bool is_public,
                                               Bindings& bindings) {
  VLOG(5) << "ParseStruct @ " << GetPos();
  XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kStruct));

  XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDef(bindings));

  XLS_ASSIGN_OR_RETURN(bool dropped_oangle, TryDropToken(TokenKind::kOAngle));
  Bindings struct_bindings(&bindings);

  std::vector<ParametricBinding*> parametric_bindings;
  if (dropped_oangle) {
    XLS_ASSIGN_OR_RETURN(parametric_bindings,
                         ParseParametricBindings(struct_bindings));
  }

  // Pre-create the StructDef node so that Self can refer to it.
  auto* struct_def = module_->Make<StructDef>(
      Span(start_pos, start_pos), name_def, parametric_bindings,
      std::vector<StructMemberNode*>{}, is_public);
  name_def->set_definer(struct_def);
  bindings.Add(name_def->identifier(), struct_def);

  TypeRef* type_ref = module_->Make<TypeRef>(name_def->span(), struct_def);
  TypeAnnotation* self_type = module_->Make<TypeRefTypeAnnotation>(
      name_def->span(), type_ref, std::vector<ExprOrType>{});
  struct_bindings.AddStructAsSelf(self_type);

  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace));

  auto parse_struct_member =
      [this, &struct_bindings]() -> absl::StatusOr<StructMemberNode*> {
    Pos node_start_pos = GetPos();
    XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDefNoBind());
    Pos colon_start_pos = GetPos();
    XLS_RETURN_IF_ERROR(
        DropTokenOrError(TokenKind::kColon, /*start=*/nullptr,
                         "Expect type annotation on struct field"));
    Pos colon_end_pos = GetPos();
    Span colon_span(colon_start_pos, colon_end_pos);
    XLS_ASSIGN_OR_RETURN(TypeAnnotation * type,
                         ParseTypeAnnotation(struct_bindings));
    Pos node_end_pos = GetPos();
    return module_->Make<StructMemberNode>(Span(node_start_pos, node_end_pos),
                                           name_def, colon_span, type);
  };

  XLS_ASSIGN_OR_RETURN(std::vector<StructMemberNode*> members,
                       ParseCommaSeq<StructMemberNode*>(parse_struct_member,
                                                        TokenKind::kCBrace));

  Span span(start_pos, GetPos());
  struct_def->set_span(span);
  for (StructMemberNode* member : members) {
    struct_def->AddMember(member);
  }
  struct_def->SetParentage();
  return struct_def;
}

absl::StatusOr<Impl*> Parser::ParseImpl(const Pos& start_pos, bool is_public,
                                        Bindings& bindings) {
  VLOG(5) << "ParseImpl @ " << GetPos();

  Bindings impl_bindings(&bindings);
  XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kImpl));
  XLS_ASSIGN_OR_RETURN(
      TypeAnnotation * type,
      ParseTypeAnnotation(impl_bindings, /*first=*/std::nullopt,
                          /*allow_generic_type=*/false,
                          /*impl_declaration_semantics=*/true));
  impl_bindings.AddStructAsSelf(type);

  absl::Status wrong_type_error = ParseErrorStatus(
      type->span(), "'impl' can only be defined for a 'struct'");

  TypeRefTypeAnnotation* type_ref = dynamic_cast<TypeRefTypeAnnotation*>(type);
  if (type_ref == nullptr) {
    return wrong_type_error;
  }
  std::optional<StructDefBase*> struct_def =
      TypeDefinitionToStructDefBase(type_ref->type_ref()->type_definition());
  if (!struct_def.has_value()) {
    return wrong_type_error;
  }
  if ((*struct_def)->impl().has_value()) {
    return ParseErrorStatus(
        type->span(), "'impl' can only be defined once for a given 'struct'");
  }

  LoadParametricBindings(**struct_def, impl_bindings);
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace, /*start=*/nullptr,
                                       "Opening brace for impl."));

  std::vector<ImplMember> members;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool found_cbrace, TryDropToken(TokenKind::kCBrace));
    if (found_cbrace) {
      break;
    }
    Pos member_start_pos = GetPos();
    XLS_ASSIGN_OR_RETURN(bool next_is_public, TryDropKeyword(Keyword::kPub));
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
    if (peek->IsKeyword(Keyword::kConst)) {
      XLS_ASSIGN_OR_RETURN(
          ConstantDef * constant,
          ParseConstantDef(member_start_pos, next_is_public, impl_bindings));
      members.push_back(constant);
    } else if (peek->IsKeyword(Keyword::kFn)) {
      XLS_ASSIGN_OR_RETURN(
          Function * function,
          ParseFunctionInternal(member_start_pos, next_is_public,
                                impl_bindings));
      members.push_back(function);
    } else if (peek->IsKeyword(Keyword::kType)) {
      XLS_ASSIGN_OR_RETURN(
          TypeAlias * type_alias,
          ParseTypeAlias(GetPos(), next_is_public, impl_bindings));
      members.push_back(type_alias);
    } else {
      return ParseErrorStatus(
          peek->span(), "Only constants or functions are supported in impl");
    }
  }
  Span span(start_pos, GetPos());
  auto* impl = module_->Make<Impl>(span, type, std::move(members), is_public);
  (*struct_def)->set_impl(impl);
  for (Function* f : impl->GetFunctions()) {
    f->set_impl(impl);
  }
  return impl;
}

absl::StatusOr<Trait*> Parser::ParseTrait(const Pos& start_pos, bool is_public,
                                          Bindings& bindings) {
  VLOG(5) << "ParseTrait @ " << GetPos();

  Bindings trait_bindings(&bindings);
  XLS_RETURN_IF_ERROR(DropKeywordOrError(Keyword::kTrait));
  XLS_ASSIGN_OR_RETURN(Token name_tok, PopTokenOrError(TokenKind::kIdentifier));
  NameDef* name_def = module_->Make<NameDef>(
      name_tok.span(), name_tok.GetStringValue(), nullptr);
  trait_bindings.AddTraitAsSelf(name_def);
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace, /*start=*/nullptr,
                                       "Opening brace for trait."));
  std::vector<Function*> members;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool found_cbrace, TryDropToken(TokenKind::kCBrace));
    if (found_cbrace) {
      break;
    }
    Pos member_start_pos = GetPos();
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
    if (peek->IsKeyword(Keyword::kFn)) {
      XLS_ASSIGN_OR_RETURN(
          Function * function,
          ParseFunctionInternal(member_start_pos, /*is_public=*/true,
                                trait_bindings));
      members.push_back(function);
    } else {
      return ParseErrorStatus(peek->span(),
                              "Only functions are supported in traits.");
    }
  }
  Span span(start_pos, GetPos());
  return module_->Make<Trait>(span, name_def, std::move(members), is_public);
}

absl::StatusOr<TuplePattern*> Parser::ParseTuplePattern(const Pos& start_pos,
                                                        Bindings& bindings) {
  std::vector<PatternTree> members;
  bool must_end = false;
  bool rest_of_tuple_seen = false;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_cparen, TryDropToken(TokenKind::kCParen));
    if (dropped_cparen) {
      break;
    }
    if (must_end) {
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCParen));
      break;
    }
    XLS_ASSIGN_OR_RETURN(PatternTree pattern,
                         ParsePattern(bindings, /*within_tuple_pattern=*/true));
    if (IsRestOfTupleLeaf(pattern)) {
      if (rest_of_tuple_seen) {
        return ParseErrorStatus(
            GetPatternSpan(pattern),
            "Rest-of-tuple (`..`) can only be used once per tuple pattern.");
      }
      rest_of_tuple_seen = true;
    }
    members.push_back(pattern);
    XLS_ASSIGN_OR_RETURN(bool dropped_comma, TryDropToken(TokenKind::kComma));
    must_end = !dropped_comma;
  }
  Span span(start_pos, GetPos());
  return module_->Make<TuplePattern>(span, std::move(members));
}

absl::StatusOr<SumVariantPayloadPattern*>
Parser::ParseTupleSumVariantPayloadPattern(Bindings& bindings,
                                           ColonRef* constructor_ref) {
  XLS_ASSIGN_OR_RETURN(Token opening, PopTokenOrError(TokenKind::kOParen));
  XLS_ASSIGN_OR_RETURN(TuplePattern * payload,
                       ParseTuplePattern(opening.span().start(), bindings));

  return module_->Make<SumVariantPayloadPattern>(
      Span(constructor_ref->span().start(), GetPos()), constructor_ref,
      PatternTree{payload});
}

absl::StatusOr<SumVariantPayloadPattern*>
Parser::ParseStructSumVariantPayloadPattern(Bindings& bindings,
                                            ColonRef* constructor_ref) {
  XLS_ASSIGN_OR_RETURN(Token opening, PopTokenOrError(TokenKind::kOBrace));

  auto make_identifier_pattern =
      [&](const Token& tok) -> absl::StatusOr<PatternTree> {
    std::string identifier = tok.GetValue().value();
    if (std::optional<BoundNode> resolved = bindings.ResolveNode(identifier);
        resolved.has_value()) {
      AnyNameDef any_name_def =
          bindings.ResolveNameOrNullopt(identifier).value();
      NameRef* ref =
          module_->Make<NameRef>(tok.span(), identifier, any_name_def);
      return ref;
    }

    XLS_ASSIGN_OR_RETURN(NameDef * name_def, TokenToNameDef(tok));
    bindings.Add(name_def->identifier(), name_def);
    return name_def;
  };

  std::vector<StructPattern::Field> fields;
  bool must_end = false;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_cbrace, TryDropToken(TokenKind::kCBrace));
    if (dropped_cbrace) {
      break;
    }
    if (must_end) {
      XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrace));
      break;
    }

    XLS_ASSIGN_OR_RETURN(
        Token member_tok,
        PopTokenOrError(TokenKind::kIdentifier, /*start=*/nullptr,
                        "Expected constructor-pattern field name"));
    XLS_ASSIGN_OR_RETURN(bool dropped_colon, TryDropToken(TokenKind::kColon));

    PatternTree member_pattern;
    if (dropped_colon) {
      XLS_ASSIGN_OR_RETURN(
          member_pattern,
          ParsePattern(bindings, /*within_tuple_pattern=*/false));
    } else {
      XLS_ASSIGN_OR_RETURN(member_pattern, make_identifier_pattern(member_tok));
    }
    fields.push_back(
        {*member_tok.GetValue(), member_pattern, member_tok.span()});

    XLS_ASSIGN_OR_RETURN(bool dropped_comma, TryDropToken(TokenKind::kComma));
    must_end = !dropped_comma;
  }

  StructPattern* payload = module_->Make<StructPattern>(
      Span(opening.span().start(), GetPos()), std::move(fields));
  return module_->Make<SumVariantPayloadPattern>(
      Span(constructor_ref->span().start(), GetPos()), constructor_ref,
      PatternTree{payload});
}

absl::StatusOr<StatementBlock*> Parser::ParseBlockExpression(Bindings& bindings,
                                                             bool has_braces) {
  Bindings block_bindings(&bindings);
  Pos start_pos = GetPos();
  if (has_braces) {
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace));
  }
  // For empty block we consider that it had a trailing semi and return unit
  // from it.
  bool last_expr_had_trailing_semi = true;
  std::vector<Statement*> stmts;
  while (true) {
    XLS_ASSIGN_OR_RETURN(bool dropped_cbrace, TryDropToken(TokenKind::kCBrace));
    if (dropped_cbrace) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
    if (peek->IsKeyword(Keyword::kType)) {
      XLS_ASSIGN_OR_RETURN(
          TypeAlias * alias,
          ParseTypeAlias(GetPos(), /*is_public=*/false, block_bindings));
      stmts.push_back(module_->Make<Statement>(alias));
      last_expr_had_trailing_semi = true;
    } else if (peek->IsKeyword(Keyword::kLet)) {
      XLS_ASSIGN_OR_RETURN(Let * let, ParseLet(block_bindings));
      stmts.push_back(module_->Make<Statement>(let));
      last_expr_had_trailing_semi = true;
    } else if (peek->IsIdentifier(kConstAssertIdentifier)) {
      XLS_ASSIGN_OR_RETURN(ConstAssert * const_assert,
                           ParseConstAssert(block_bindings));
      stmts.push_back(module_->Make<Statement>(const_assert));
      last_expr_had_trailing_semi = true;
    } else {
      // `const` can be a constant or a modifier.
      if (peek->IsKeyword(Keyword::kConst)) {
        XLS_ASSIGN_OR_RETURN(const Token* peek_1, PeekToken(1));
        // handle the case when const is a regular constant, otherwise
        // it is a modifier and should be handled as expression with bindings
        if (!peek_1->IsKeyword(Keyword::kIf) &&
            !peek_1->IsKeyword(Keyword::kFor) &&
            !peek_1->IsKeyword(Keyword::kMatch)) {
          XLS_ASSIGN_OR_RETURN(Let * let, ParseLet(block_bindings));
          stmts.push_back(module_->Make<Statement>(let));
          last_expr_had_trailing_semi = true;
          continue;
        }
      }

      VLOG(5) << "ParseBlockExpression; parsing expression with bindings: ["
              << absl::StrJoin(block_bindings.GetLocalBindings(), ", ") << "]";
      XLS_ASSIGN_OR_RETURN(Expr * e, ParseExpression(block_bindings));
      stmts.push_back(module_->Make<Statement>(e));

      XLS_ASSIGN_OR_RETURN(bool dropped_semi, TryDropToken(TokenKind::kSemi));
      last_expr_had_trailing_semi = dropped_semi;
      if (!dropped_semi) {
        if (has_braces) {
          XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrace));
        }
        break;
      }
    }
  }
  if (!has_braces && stmts.size() > 1) {
    return ParseErrorStatus(
        Span(start_pos, GetPos()),
        "Block expressions with multiple statements must have braces");
  }
  return module_->Make<StatementBlock>(Span(start_pos, GetPos()), stmts,
                                       last_expr_had_trailing_semi, has_braces);
}

absl::StatusOr<std::vector<ParametricBinding*>> Parser::ParseParametricBindings(
    Bindings& bindings) {
  absl::flat_hash_set<std::string> seen;
  auto parse_parametric_binding =
      [this, &bindings, &seen]() -> absl::StatusOr<ParametricBinding*> {
    XLS_ASSIGN_OR_RETURN(NameDef * name_def, ParseNameDefNoBind());
    if (name_def->identifier() == "_") {
      return ParseErrorStatus(name_def->span(),
                              "Parametric definitions cannot use wildcard `_`");
    }
    if (!seen.insert(name_def->identifier()).second) {
      return ParseErrorStatus(
          name_def->span(),
          absl::StrFormat("Duplicate parametric binding: `%s`",
                          name_def->identifier()));
    }
    XLS_RETURN_IF_ERROR(CheckForParametricShadowing(name_def, bindings));
    bindings.AddParametricBinding(name_def);
    XLS_RETURN_IF_ERROR(
        DropTokenOrError(TokenKind::kColon, /*start=*/nullptr,
                         "Expect type annotation on parametric"));
    XLS_ASSIGN_OR_RETURN(
        TypeAnnotation * type,
        ParseTypeAnnotation(
            bindings,
            /*first=*/std::nullopt,
            /*allow_generic_type=*/
            parse_fn_stubs_ ||
                module_->attributes().contains(ModuleAttribute::kGenerics)));
    if (GenericTypeAnnotation* gta =
            dynamic_cast<GenericTypeAnnotation*>(type)) {
      name_def->set_definer(gta);
    }
    XLS_ASSIGN_OR_RETURN(bool dropped_equals, TryDropToken(TokenKind::kEquals));
    std::optional<ExprOrType> default_expr_or_type;
    if (dropped_equals) {
      if (type->IsAnnotation<GenericTypeAnnotation>()) {
        XLS_ASSIGN_OR_RETURN(TypeAnnotation * default_type,
                             ParseTypeAnnotation(bindings));
        default_expr_or_type = default_type;
      } else {
        XLS_RETURN_IF_ERROR(
            DropTokenOrError(TokenKind::kOBrace, /*start=*/nullptr,
                             "expected '{' because parametric expressions must "
                             "be enclosed in braces"));
        XLS_ASSIGN_OR_RETURN(Expr * default_expr, ParseExpression(bindings));
        default_expr_or_type = default_expr;
        XLS_RETURN_IF_ERROR(
            DropTokenOrError(TokenKind::kCBrace, /*start=*/nullptr,
                             "expected '}' because parametric expressions must "
                             "be enclosed in braces"));
      }
    }
    return module_->Make<ParametricBinding>(name_def, type,
                                            default_expr_or_type);
  };
  return ParseCommaSeq<ParametricBinding*>(parse_parametric_binding,
                                           TokenKind::kCAngle);
}

absl::StatusOr<ExprOrType> Parser::ParseParametricArg(Bindings& bindings) {
  VLOG(5) << "ParseParametricArg @ " << GetPos();
  XLS_ASSIGN_OR_RETURN(const Token* peek, PeekToken());
  if (peek->kind() == TokenKind::kOBrace) {
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOBrace));
    // Conditional expressions are the first below the let/for/while set.
    XLS_ASSIGN_OR_RETURN(Expr * expr,
                         ParseRangeExpression(bindings, kNoRestrictions));
    XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kCBrace));

    return expr;
  }

  // We permit bare numbers as parametrics for convenience.
  if (peek->kind() == TokenKind::kNumber || peek->IsKeyword(Keyword::kTrue) ||
      peek->IsKeyword(Keyword::kFalse)) {
    return TokenToNumber(PopTokenOrDie());
  }

  if (peek->kind() == TokenKind::kIdentifier) {
    // In general, an identifier may refer to either a non-builtin type or
    // value. If it's a type, get on the track that `ParseTypeAnnotation` takes
    // with type refs.
    XLS_ASSIGN_OR_RETURN(auto nocr, ParseNameOrColonRef(bindings));
    absl::StatusOr<BoundNode> def = bindings.ResolveNodeOrError(
        ToAstNode(nocr)->ToString(), peek->span(), file_table());
    if (def.ok() &&
        IsOneOf<TypeAlias, EnumDef, SumDef, StructDef>(ToAstNode(*def))) {
      XLS_ASSIGN_OR_RETURN(TypeDefinition type_definition,
                           BoundNodeToTypeDefinition(*def));
      XLS_ASSIGN_OR_RETURN(
          TypeAnnotation * type_annotation,
          ParseTypeRefParametricsAndDims(
              bindings, peek->span(),
              module_->Make<TypeRef>(peek->span(), type_definition)));
      return MaybeParseCast(bindings, type_annotation);
    }
    if (std::holds_alternative<ColonRef*>(nocr)) {
      Span identifier_span = peek->span();
      XLS_ASSIGN_OR_RETURN(peek, PeekToken());
      // It may be an imported type followed by parametrics and dims, in which
      // case we preserve the ColonRef in the type definition without
      // resolution. Note: we may eventually need more elaborate deferral of the
      // type vs. value decision, if we want to support e.g. ColonRef + dims to
      // refer to a constant value here.
      if (peek->IsKindIn({TokenKind::kOAngle, TokenKind::kOBrack})) {
        XLS_ASSIGN_OR_RETURN(
            TypeAnnotation * type_annotation,
            ParseTypeRefParametricsAndDims(
                bindings, identifier_span,
                module_->Make<TypeRef>(identifier_span,
                                       std::get<ColonRef*>(nocr))));
        return MaybeParseCast(bindings, type_annotation);
      }
      // A ColonRef followed by a colon should be a cast. In all other cases, we
      // don't know if a ColonRef is a value or type, so we don't want to just
      // make a TypeAnnotation and do a MaybeCast here.
      XLS_ASSIGN_OR_RETURN(const bool peek_is_colon,
                           PeekTokenIs(TokenKind::kColon));
      if (peek_is_colon) {
        XLS_ASSIGN_OR_RETURN(
            TypeAnnotation * type_annotation,
            MakeTypeRefTypeAnnotation(
                identifier_span,
                module_->Make<TypeRef>(identifier_span,
                                       std::get<ColonRef*>(nocr)),
                /*dims=*/{}, /*parametrics=*/{}));
        return ParseCast(bindings, type_annotation);
      }
    }
    if (auto name_ref = std::get_if<NameRef*>(&nocr); name_ref) {
      // In a case like foo<T>(), the `nocr` for `T` is  a `NameRef` to the type
      // variable, and what we want to yield is a TVTA for that.
      AnyNameDef any_name_def = (*name_ref)->name_def();
      if (auto name_def = std::get_if<const NameDef*>(&any_name_def);
          name_def && (*name_def)->definer() &&
          (*name_def)->definer()->kind() == AstNodeKind::kTypeAnnotation) {
        return module_->Make<TypeVariableTypeAnnotation>(*name_ref,
                                                         /*internal=*/false);
      }
    }
    // Otherwise, it's a value or an unadorned imported type.
    return ToExprNode(nocr);
  }

  // If it's not an identifier, it must be a built-in type or cast to one.
  XLS_ASSIGN_OR_RETURN(TypeAnnotation * type_annotation,
                       ParseTypeAnnotation(bindings));
  return MaybeParseCast(bindings, type_annotation);
}

absl::StatusOr<std::vector<ExprOrType>> Parser::ParseParametrics(
    Bindings& bindings) {
  VLOG(5) << "ParseParametrics @ " << GetPos();
  XLS_RETURN_IF_ERROR(DropTokenOrError(TokenKind::kOAngle));

  // For parametric instantiation we allow a form like:
  //
  //  chan<MyStruct<Y>>
  //
  // Which can require us to interpret the >> as two close-angle tokens instead
  // of a single '>>' token.
  Scanner::CAngleContextGuard guard = EnterSeparateCAngleContext();
  return ParseCommaSeq<ExprOrType>(
      [this, &bindings]() { return ParseParametricArg(bindings); },
      TokenKind::kCAngle);
}

}  // namespace xls::dslx
