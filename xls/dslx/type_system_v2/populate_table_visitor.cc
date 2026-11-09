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

#include "xls/dslx/type_system_v2/populate_table_visitor.h"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/substitute.h"
#include "absl/types/optional_ref.h"
#include "absl/types/variant.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/aggregate_construction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/ast_node_visitor_with_default.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/bindings.h"
#include "xls/dslx/frontend/builtins_metadata.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/import_routines.h"
#include "xls/dslx/status_payload_utils.h"
#include "xls/dslx/type_system/deduce_utils.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/inference_table_utils.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"
#include "xls/ir/format_strings.h"

namespace xls::dslx {
namespace {

// A visitor that walks an AST and populates an `InferenceTable` with the
// encountered info.
class PopulateInferenceTableVisitor : public PopulateTableVisitor,
                                      AstNodeRecursiveVisitor {
 public:
  PopulateInferenceTableVisitor(Module& module, InferenceTable& table,
                                ImportData& import_data,
                                TypecheckModuleFn typecheck_imported_module)
      : AstNodeRecursiveVisitor(/*want_types=*/true),
        module_(module),
        table_(table),
        file_table_(import_data.file_table()),
        import_data_(import_data),
        typecheck_imported_module_(std::move(typecheck_imported_module)) {}

  absl::Status PopulateFromModule(const Module* module) override {
    return module->Accept(this);
  }

  absl::Status PopulateFromExpr(const Expr* expr) override {
    return expr->Accept(this);
  }

  absl::Status PopulateFromInvocation(const Invocation* invocation) override {
    return invocation->Accept(this);
  }

  absl::Status PopulateFromFunction(const Function* function) override {
    return function->Accept(this);
  }

  absl::Status PopulateFromTypeAnnotation(
      const TypeAnnotation* annotation) override {
    return annotation->Accept(this);
  }

  absl::Status PopulateFromUnrolledLoopBody(
      const StatementBlock* root) override {
    XLS_RET_CHECK(!handle_proc_functions_);

    std::optional<const Function*> containing_function =
        GetContainingFunction(root);
    if (containing_function.has_value() && (*containing_function)->IsInProc()) {
      handle_proc_functions_ = true;
    } else {
      XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> struct_or_proc,
                           GetContainingStructOrProcDef(root, import_data_));
      handle_proc_functions_ =
          struct_or_proc.has_value() &&
          (*struct_or_proc)->kind() == AstNodeKind::kProcDef;
    }

    absl::Status result = root->Accept(this);
    handle_proc_functions_ = false;
    return result;
  }

  absl::Status PopulateFromColonRef(const ColonRef* colon_ref) override {
    return colon_ref->Accept(this);
  }

  absl::Status HandleImport(const Import* node) override {
    VLOG(5) << "HandleImport: " << node->ToString();
    ImportTokens import_subject = ImportTokens(node->subject());
    if (import_data_.Contains(import_subject)) {
      return DefaultHandler(node);
    }
    XLS_RETURN_IF_ERROR(DoImport(typecheck_imported_module_, import_subject,
                                 &import_data_, node->span(),
                                 import_data_.vfs())
                            .status());
    return DefaultHandler(node);
  }

  absl::Status HandleUse(const Use* node) override {
    VLOG(5) << "HandleUse: " << node->ToString();
    for (UseSubject& subject : const_cast<Use*>(node)->LinearizeToSubjects()) {
      XLS_ASSIGN_OR_RETURN(
          UseImportResult result,
          DoImportViaUse(typecheck_imported_module_, subject, &import_data_,
                         subject.name_def().span(), import_data_.file_table(),
                         import_data_.vfs()));
      // `use foo;` refers to a module; a later `foo::bar` ColonRef
      // resolves separately, via `GetImportedModuleInfo()`.
      if (result.imported_member == nullptr) {
        continue;
      }
      for (NameDef* name_def :
           ModuleMemberGetNameDefs(*result.imported_member)) {
        std::optional<const NameRef*> type_var =
            table_.GetTypeVariable(name_def);
        std::optional<NameDef*> subject_name_def =
            subject.use_tree_entry().GetLeafNameDef();
        if (type_var.has_value() && subject_name_def.has_value()) {
          XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
              ToAstNode(*subject_name_def),
              module_.Make<TypeVariableTypeAnnotation>(*type_var)));
        }
      }
    }
    return DefaultHandler(node);
  }

  absl::Status HandleConstantDef(const ConstantDef* node) override {
    VLOG(5) << "HandleConstantDef: " << node->ToString();
    XLS_ASSIGN_OR_RETURN(const NameRef* variable,
                         DefineTypeVariableForVariableOrConstant(node));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->value(), variable));
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    return ValidateValueExpression(node->value());
  }

  absl::Status HandleChannelDecl(const ChannelDecl* node) override {
    VLOG(5) << "HandleChannelDecl: " << node->ToString()
            << " with type: " << node->type()->ToString();
    // If we're not in a proc or test, don't allow channel declarations.
    // Parametric functions that aren't tests are not lowered to
    // IR so we don't trip on them here.
    if (!handle_proc_functions_ && !in_test_fn_ && !in_parametric_fn_) {
      return TypeInferenceErrorStatus(
          node->span(), /*type=*/nullptr,
          "Channels can only be declared in a proc or test.", file_table_);
    }
    if (node->fifo_depth().has_value()) {
      Expr* fifo_depth = *node->fifo_depth();
      XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(fifo_depth, "fifo_depth"));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          fifo_depth, CreateU32Annotation(module_, fifo_depth->span())));
    }
    if (node->dims().has_value()) {
      for (Expr* dim : *node->dims()) {
        XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(dim, "channel_dim"));
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            dim, CreateU32Annotation(module_, dim->span())));
      }
    }
    CHECK_NE(node->type(), nullptr);
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, module_.Make<TupleTypeAnnotation>(
                  node->span(), std::vector<TypeAnnotation*>{
                                    module_.Make<ChannelTypeAnnotation>(
                                        node->span(), ChannelDirection::kOut,
                                        node->type(), node->dims()),
                                    module_.Make<ChannelTypeAnnotation>(
                                        node->span(), ChannelDirection::kIn,
                                        node->type(), node->dims())})));

    return DefaultHandler(node);
  }

  absl::Status HandleParam(const Param* node) override {
    VLOG(5) << "HandleParam: " << node->ToString();
    XLS_RETURN_IF_ERROR(DefineTypeVariableForVariableOrConstant(node).status());
    return DefaultHandler(node);
  }

  absl::Status HandleProc(const Proc* node) override {
    VLOG(5) << "HandleProc: " << node->ToString();
    handle_proc_functions_ = true;
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    handle_proc_functions_ = false;
    return absl::OkStatus();
  }

  absl::Status HandleProcMember(const ProcMember* node) override {
    VLOG(5) << "HandleProcMember: " << node->ToString();
    XLS_RETURN_IF_ERROR(DefineTypeVariableForVariableOrConstant(node).status());
    return DefaultHandler(node);
  }

  absl::Status HandleImpl(const Impl* node) override {
    XLS_RETURN_IF_ERROR(node->struct_ref()->Accept(this));
    XLS_ASSIGN_OR_RETURN(std::optional<const StructDefBase*> struct_def_base,
                         GetStructOrProcDef(node->struct_ref(), import_data_));
    if (struct_def_base.has_value() &&
        (*struct_def_base)->kind() == AstNodeKind::kProcDef) {
      handle_proc_functions_ = true;
    }
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    handle_proc_functions_ = false;
    return absl::OkStatus();
  }

  absl::Status HandleNameRef(const NameRef* node) override {
    VLOG(5) << "HandleNameRef: " << node->ToString();
    return PropagateDefToRef(node);
  }

  absl::Status HandleColonRef(const ColonRef* node) override {
    // Generally this handler sets both a type annotation and a colon ref target
    // for `node` (the target is a dedicated piece of data specific to
    // `ColonRef` nodes). If the `ColonRef` refers to a type, then these two
    // things are the same. If the `ColonRef` is to a constant or function, then
    // the target is e.g. a `ConstantDef` or `Function` and the type annotation
    // is its type.

    VLOG(5) << "HandleColonRef: " << node->ToString() << " of subject kind: "
            << AstNodeKindToString(ToAstNode(node->subject())->kind());

    // All single `ColonRef` cases are inside here.
    if (std::holds_alternative<NameRef*>(node->subject())) {
      // `SomeEnum::SOME_CONSTANT` case.
      std::variant<const NameDef*, BuiltinNameDef*> any_name_def =
          std::get<NameRef*>(node->subject())->name_def();
      const NameDef** name_def = std::get_if<const NameDef*>(&any_name_def);
      const AstNode* subject_definer =
          name_def != nullptr ? (*name_def)->definer() : nullptr;
      if (std::optional<const AstNode*> resolved =
              import_data_.ResolveUseImportedTarget(subject_definer)) {
        subject_definer = *resolved;
      }
      if (name_def != nullptr && subject_definer != nullptr &&
          subject_definer->kind() == AstNodeKind::kEnumDef) {
        const auto* enum_def = absl::down_cast<const EnumDef*>(subject_definer);
        const TypeAnnotation* type_ref_annotation =
            module_.Make<TypeRefTypeAnnotation>(
                (*name_def)->span(),
                module_.Make<TypeRef>(
                    enum_def->span(),
                    TypeDefinition(const_cast<EnumDef*>(enum_def))),
                std::vector<ExprOrType>(), std::nullopt);
        table_.SetColonRefTarget(node, *name_def);
        return table_.SetTypeAnnotation(node, type_ref_annotation);
      }

      XLS_ASSIGN_OR_RETURN(std::optional<SumRef> sum_type_ref,
                           GetSumRef(node, import_data_));
      if (sum_type_ref.has_value()) {
        XLS_ASSIGN_OR_RETURN(TypeAnnotation * type_ref_annotation,
                             CreateSumAnnotationFromRef(*sum_type_ref));
        table_.SetColonRefTarget(node, type_ref_annotation);
        return table_.SetTypeAnnotation(node, type_ref_annotation);
      }

      XLS_ASSIGN_OR_RETURN(std::optional<SumConstructorRef> sum_constructor_ref,
                           ResolveSumConstructor(node, import_data_));
      if (sum_constructor_ref.has_value()) {
        return PopulateSumConstructorReference(node, *sum_constructor_ref);
      }

      // `imported_module::SomeStruct` case.
      XLS_ASSIGN_OR_RETURN(std::optional<StructOrProcRef> struct_ref,
                           GetStructOrProcRef(node, import_data_));
      if (struct_ref.has_value()) {
        XLS_ASSIGN_OR_RETURN(
            TypeDefinition type_def,
            ToTypeDefinition(const_cast<StructDefBase*>(struct_ref->def)));
        const TypeAnnotation* type_ref_annotation =
            module_.Make<TypeRefTypeAnnotation>(
                node->span(), module_.Make<TypeRef>(node->span(), type_def),
                struct_ref->parametrics, std::nullopt);
        table_.SetColonRefTarget(node, type_ref_annotation);
        return table_.SetTypeAnnotation(node, type_ref_annotation);
      }

      // `SomeStruct::CONSTANT` or `SomeStruct::function` case.
      XLS_ASSIGN_OR_RETURN(struct_ref,
                           GetStructOrProcRefForSubject(node, import_data_));
      if (struct_ref.has_value()) {
        const TypeAnnotation* subject_annotation =
            struct_ref->type_ref_type_annotation.has_value()
                ? *struct_ref->type_ref_type_annotation
                : module_.Make<TypeRefTypeAnnotation>(
                      node->span(),
                      module_.Make<TypeRef>(
                          node->span(),
                          const_cast<StructDefBase*>(struct_ref->def)),
                      struct_ref->parametrics, std::nullopt);
        return table_.SetTypeAnnotation(
            node, module_.Make<MemberTypeAnnotation>(
                      AttrSpan(node), subject_annotation, node->attr(),
                      /*use_wrapped_type_if_proc_state=*/true,
                      /*is_colon_ref=*/true));
      }

      // Built-in member of a built-in type case, like `u32::ZERO`.
      AstNode* def = ToAstNode(std::get<NameRef*>(node->subject())->name_def());
      if (auto* builtin_name_def = dynamic_cast<BuiltinNameDef*>(def)) {
        XLS_ASSIGN_OR_RETURN(TypeAnnotation * builtin_type_annotation,
                             CreateBuiltinTypeAnnotation(
                                 module_, builtin_name_def, node->span()));
        return table_.SetTypeAnnotation(
            node, module_.Make<MemberTypeAnnotation>(
                      AttrSpan(node), builtin_type_annotation, node->attr(),
                      /*use_wrapped_type_if_proc_state=*/true,
                      /*is_colon_ref=*/true));
      }

      // Built-in member of a built-in type being accessed via a type alias.
      const AstNode* definer = dynamic_cast<const NameDef*>(def)->definer();
      if (std::optional<const AstNode*> resolved =
              import_data_.ResolveUseImportedTarget(definer)) {
        definer = *resolved;
      }
      if (const auto* alias = dynamic_cast<const TypeAlias*>(definer)) {
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            ToAstNode(node->subject()), &alias->type_annotation()));
        return table_.SetTypeAnnotation(
            node, module_.Make<MemberTypeAnnotation>(
                      AttrSpan(node), &alias->type_annotation(), node->attr(),
                      /*use_wrapped_type_if_proc_state=*/true,
                      /*is_colon_ref=*/true));
      }
    }

    // A double colon ref should resolve to a struct definition with an
    // associated impl or to an imported enum.
    if (std::holds_alternative<ColonRef*>(node->subject())) {
      auto* sub_col_ref = std::get<ColonRef*>(node->subject());
      XLS_ASSIGN_OR_RETURN(absl::optional_ref<ModuleInfo> import_module,
                           GetImportedModuleInfo(sub_col_ref, import_data_));
      if (!import_module.has_value()) {
        return UndefinedNameErrorStatus(sub_col_ref->span(),
                                        ToAstNode(sub_col_ref->subject()),
                                        sub_col_ref->attr(), file_table_);
      }
      XLS_ASSIGN_OR_RETURN(std::optional<StructOrProcRef> struct_ref,
                           GetStructOrProcRef(sub_col_ref, import_data_));
      if (struct_ref.has_value()) {
        const TypeAnnotation* subject_annotation =
            struct_ref->type_ref_type_annotation.has_value()
                ? *struct_ref->type_ref_type_annotation
                : module_.Make<TypeRefTypeAnnotation>(
                      node->span(),
                      module_.Make<TypeRef>(
                          node->span(),
                          const_cast<StructDefBase*>(struct_ref->def)),
                      struct_ref->parametrics, std::nullopt);
        return table_.SetTypeAnnotation(
            node, module_.Make<MemberTypeAnnotation>(
                      AttrSpan(node), subject_annotation, node->attr(),
                      /*use_wrapped_type_if_proc_state=*/true,
                      /*is_colon_ref=*/true));
      }
      XLS_ASSIGN_OR_RETURN(std::optional<SumConstructorRef> sum_constructor_ref,
                           ResolveSumConstructor(node, import_data_));
      if (sum_constructor_ref.has_value()) {
        return PopulateSumConstructorReference(node, *sum_constructor_ref);
      }
      XLS_ASSIGN_OR_RETURN(ModuleMember member,
                           GetPublicModuleMember(import_module->module(),
                                                 sub_col_ref, file_table_));
      return SetCrossModuleTypeAnnotation(node, ToAstNode(member));
    }

    // `S<parametrics>::CONSTANT` or `S<parametrics>::static_fn`. We produce a
    // `MemberTypeAnnotation` for deferred resolution.
    if (std::holds_alternative<TypeRefTypeAnnotation*>(node->subject())) {
      const auto* annotation =
          std::get<TypeRefTypeAnnotation*>(node->subject());
      XLS_ASSIGN_OR_RETURN(std::optional<SumConstructorRef> sum_constructor_ref,
                           ResolveSumConstructor(node, import_data_));
      if (sum_constructor_ref.has_value()) {
        return PopulateSumConstructorReference(node, *sum_constructor_ref);
      }
      XLS_RETURN_IF_ERROR(annotation->Accept(this));
      return table_.SetTypeAnnotation(
          node, module_.Make<MemberTypeAnnotation>(
                    AttrSpan(node), annotation, node->attr(),
                    /*use_wrapped_type_if_proc_state=*/true,
                    /*is_colon_ref=*/true));
    }

    if (std::holds_alternative<SelfTypeAnnotation*>(node->subject())) {
      const auto* annotation = std::get<SelfTypeAnnotation*>(node->subject());
      XLS_RETURN_IF_ERROR(annotation->Accept(this));
      return table_.SetTypeAnnotation(
          node, module_.Make<MemberTypeAnnotation>(
                    AttrSpan(node), annotation, node->attr(),
                    /*use_wrapped_type_if_proc_state=*/true,
                    /*is_colon_ref=*/true));
    }

    // `T::CONSTANT` or `T::static_fn` where `T` is a parametric. We call the
    // node its own target (because it's expected that we set some target) and
    // use a `MemberTypeAnnotation` for the member access.
    if (std::holds_alternative<TypeVariableTypeAnnotation*>(node->subject())) {
      const auto* annotation =
          std::get<TypeVariableTypeAnnotation*>(node->subject());
      XLS_RETURN_IF_ERROR(annotation->Accept(this));
      table_.SetColonRefTarget(node, node);
      XLS_ASSIGN_OR_RETURN(AstNode * cloned_annotation, CloneAst(annotation));
      return table_.SetTypeAnnotation(
          node,
          module_.Make<MemberTypeAnnotation>(
              AttrSpan(node),
              absl::down_cast<TypeVariableTypeAnnotation*>(cloned_annotation),
              node->attr(),
              /*use_wrapped_type_if_proc_state=*/true,
              /*is_colon_ref=*/true));
    }

    // Any imported_module::entity case not covered above.
    XLS_ASSIGN_OR_RETURN(absl::optional_ref<ModuleInfo> import_module,
                         GetImportedModuleInfo(node, import_data_));
    if (import_module.has_value()) {
      XLS_ASSIGN_OR_RETURN(
          ModuleMember member,
          GetPublicModuleMember(import_module->module(), node, file_table_));
      absl::StatusOr<TypeDefinition> type_def =
          ToTypeDefinition(ToAstNode(member));
      if (type_def.ok()) {
        const TypeAnnotation* type_ref_annotation =
            module_.Make<TypeRefTypeAnnotation>(
                node->span(), module_.Make<TypeRef>(node->span(), *type_def),
                std::vector<ExprOrType>(), std::nullopt);
        XLS_RETURN_IF_ERROR(
            table_.SetTypeAnnotation(node, type_ref_annotation));
      } else {
        XLS_RETURN_IF_ERROR(
            SetCrossModuleTypeAnnotation(node, ToAstNode(member)));
      }
      table_.SetColonRefTarget(node, ToAstNode(member));
      return absl::OkStatus();
    }

    return TypeInferenceErrorStatus(
        node->span(), /*type=*/nullptr,
        absl::Substitute("Invalid colon reference: `$0`", node->ToString()),
        file_table_);
  }

  absl::Status HandleNumber(const Number* node) override {
    VLOG(5) << "HandleNumber: " << node->ToString();
    TypeAnnotation* annotation = node->type_annotation();
    if (annotation == nullptr) {
      // Character is implied to be `u8`.
      if (node->number_kind() == NumberKind::kCharacter) {
        annotation = CreateU8Annotation(module_, node->span());
      } else {
        XLS_ASSIGN_OR_RETURN(annotation, CreateAnnotationSizedToFit(
                                             module_, *node, file_table_));
        // Treat `true` and `false` like they have intrinsic bool annotations.
        // Otherwise, consider an annotation we add to be an auto-annotation
        // that is "negotiable".
        if (node->number_kind() == NumberKind::kOther) {
          table_.SetAnnotationFlag(annotation, TypeInferenceFlag::kMinSize);
          if (node->HasPrefix()) {
            table_.SetAnnotationFlag(annotation, TypeInferenceFlag::kHasPrefix);
          }
        }
      }
    } else {
      XLS_RETURN_IF_ERROR(annotation->Accept(this));
    }
    return table_.SetTypeAnnotation(node, annotation);
  }

  absl::Status HandleBinop(const Binop* node) override {
    VLOG(5) << "HandleBinop: " << node->ToString();

    // Any `Binop` should be a descendant of some context-setting node and
    // should have a type that was set when its parent was visited.
    const NameRef* type_variable = *table_.GetTypeVariable(node);
    if (GetBinopSameTypeKinds().contains(node->binop_kind()) ||
        GetBinopLogicalKinds().contains(node->binop_kind())) {
      // In the example `const C = a + b;`, the `ConstantDef` establishes a type
      // variable that is just propagated down to `a` and `b` here, meaning that
      // `a`, `b`, and the result must ultimately be the same type.
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->lhs(), type_variable));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->rhs(), type_variable));
    } else if (GetBinopComparisonKinds().contains(node->binop_kind())) {
      // In a comparison example, like `const C = a > b;`, the `>` establishes a
      // new type variable for `a` and `b` (meaning the two of them must be the
      // same type), and attaches a bool annotation to the overall expression,
      // which will then be assumed by the type variable for the `ConstantDef`.
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, CreateBoolAnnotation(module_, node->span())));
      XLS_ASSIGN_OR_RETURN(const NameRef* operand_variable,
                           DefineTypeVariable(node, "expr"));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->lhs(), operand_variable));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->rhs(), operand_variable));
    } else if (GetBinopShifts().contains(node->binop_kind())) {
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->lhs(), type_variable));
      XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->rhs(), "rhs"));
    } else if (node->binop_kind() == BinopKind::kConcat) {
      // The type of a concat is
      //   ArrayType(ElementType(lhs),
      //             element_count<lhs_var>() + element_count<rhs_var>())
      //
      // which is bits-like if the element type amounts to a built-in bits type;
      // otherwise, it's a real array.
      //
      // There is a nontrivial set of rules for what input types are actually
      // allowed, and the application of those rules is deferred until
      // `ValidateConcreteType` at the end.
      XLS_ASSIGN_OR_RETURN(const NameRef* lhs_variable,
                           DefineTypeVariable(node->lhs(), "lhs"));
      XLS_ASSIGN_OR_RETURN(const NameRef* rhs_variable,
                           DefineTypeVariable(node->rhs(), "rhs"));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->lhs(), lhs_variable));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->rhs(), rhs_variable));
      auto* lhs_tvta = module_.Make<TypeVariableTypeAnnotation>(lhs_variable);
      auto* rhs_tvta = module_.Make<TypeVariableTypeAnnotation>(rhs_variable);

      // Create the synthetic AST node for the expression, and process it.
      Expr* sum = CreateElementCountSum(module_, lhs_tvta, rhs_tvta);
      XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(sum, "concat_result"));
      XLS_RETURN_IF_ERROR(sum->Accept(this));

      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, module_.Make<ArrayTypeAnnotation>(
                    node->span(),
                    module_.Make<ElementTypeAnnotation>(
                        lhs_tvta, /*tuple_index=*/std::nullopt,
                        /*allow_bit_vector_destructuring=*/true),
                    sum)));
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Type inference version 2 is a work in progress and "
                       "does not yet support the expression: ",
                       node->ToString()));
    }
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    XLS_RETURN_IF_ERROR(ValidateValueExpression(node->lhs()));
    return ValidateValueExpression(node->rhs());
  }

  absl::Status HandleUnop(const Unop* node) override {
    VLOG(5) << "HandleUnop: " << node->ToString();

    // Any `Unop` should be a descendant of some context-setting node and
    // should have a type that was set when its parent was visited.
    const NameRef* type_variable = *table_.GetTypeVariable(node);
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->operand(), type_variable));

    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    return ValidateValueExpression(node->operand());
  }

  absl::Status HandleCast(const Cast* node) override {
    VLOG(5) << "HandleCast: " << node->ToString();

    // Create a new type variable for the casted expression.
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->expr(), "cast_result"));

    // The cast node has the target type annotation (assuming it is valid, which
    // will be checked at conversion time).
    const TypeAnnotation* target_type = node->type_annotation();
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, target_type));
    return DefaultHandler(node);
  }

  absl::Status HandleConditional(const Conditional* node) override {
    VLOG(5) << "HandleConditional: " << node->ToString();
    const NameRef* type_variable = *table_.GetTypeVariable(node);
    if (node->IsConst()) {
      // For constexpr if we create separate variables for each if branch.
      // Later during the generation of TypeInfo, after resolving parametrics,
      // and evaluating the test condition, we force the type of the selected
      // if branch on the conditional node.
      XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> decl_annotation,
                           table_.GetDeclarationTypeAnnotation(type_variable));
      XLS_ASSIGN_OR_RETURN(const NameRef* consequent_type,
                           DefineTypeVariable(node->consequent(), "consequent",
                                              decl_annotation));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->consequent(), consequent_type));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node->consequent(),
          module_.Make<TypeVariableTypeAnnotation>(type_variable)));

      XLS_ASSIGN_OR_RETURN(const NameRef* alternate_type,
                           DefineTypeVariable(ToAstNode(node->alternate()),
                                              "alternate", decl_annotation));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(ToAstNode(node->alternate()), alternate_type));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          ToAstNode(node->alternate()),
          module_.Make<TypeVariableTypeAnnotation>(type_variable)));

      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, module_.Make<ConstConditionalTypeAnnotation>(
                    node->span(), node->test(),
                    module_.Make<TypeVariableTypeAnnotation>(consequent_type),
                    module_.Make<TypeVariableTypeAnnotation>(alternate_type))));
    } else {
      // In the example `const D = if (a) {b} else {c};`, the `ConstantDef`
      // establishes a type variable that is just propagated down to `b` and
      // `c` here, meaning that `b`, `c`, and the result must ultimately be
      // the same type as 'D'. The test 'a' must be a bool, so we annotate it as
      // such.
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->consequent(), type_variable));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(ToAstNode(node->alternate()), type_variable));
    }

    // Mark the test as bool.
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node->test(), CreateBoolAnnotation(module_, node->test()->span())));
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->test(), "test"));
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    return ValidateValueExpression(node->test());
  }

  absl::Status HandleMatch(const Match* node) override {
    VLOG(5) << "HandleMatch: " << node->ToString();
    // Any `match` should be a descendant of some context-setting node and
    // should have a type that was set when its parent was visited. Each
    // arm of the `match` must match the type of the `match` itself.
    const NameRef* arm_type = *table_.GetTypeVariable(node);

    XLS_ASSIGN_OR_RETURN(const NameRef* matched_var,
                         DefineTypeVariable(node->matched(), "matched"));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->matched(), matched_var));

    if (node->arms().empty()) {
      return TypeInferenceErrorStatus(node->span(), /*type=*/nullptr,
                                      "`match` expression has no arms.",
                                      file_table_);
    }

    auto duplicate_pattern_error = [this](const Span& original_span,
                                          const Span& duplicate_span,
                                          std::string_view pattern) {
      absl::Status status = TypeInferenceErrorStatus(
          duplicate_span, /*type=*/nullptr,
          absl::StrFormat(
              "Exact-duplicate pattern match detected `%s`; "
              "only the first could possibly match; previously @ %s",
              pattern, original_span.ToString(file_table_)),
          file_table_);
      AddSpanToStatusPayload(status, duplicate_span, import_data_.file_table());
      AddSpanToStatusPayload(status, original_span, import_data_.file_table());
      return status;
    };

    std::vector<TypeAnnotation*> type_annotation_members;
    absl::flat_hash_map<std::string, const MatchArm*> seen_arms;
    absl::flat_hash_map<std::string, Span> seen_patterns;
    for (MatchArm* arm : node->arms()) {
      // Identify syntactically identical match arms.
      std::string patterns_string = PatternsToString(arm);
      if (auto [it, inserted] = seen_arms.try_emplace(patterns_string, arm);
          !inserted) {
        return duplicate_pattern_error(it->second->GetPatternSpan(),
                                       arm->GetPatternSpan(), patterns_string);
      }

      if (node->IsConst()) {
        XLS_ASSIGN_OR_RETURN(
            std::optional<const TypeAnnotation*> decl_annotation,
            table_.GetDeclarationTypeAnnotation(arm_type));
        XLS_ASSIGN_OR_RETURN(const NameRef* arm_expr_type,
                             DefineTypeVariable(arm->expr(), "const_match_arm",
                                                decl_annotation));
        XLS_RETURN_IF_ERROR(table_.SetTypeVariable(arm->expr(), arm_expr_type));
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            arm->expr(), module_.Make<TypeVariableTypeAnnotation>(arm_type)));

        type_annotation_members.push_back(
            module_.Make<TypeVariableTypeAnnotation>(arm_expr_type));
      } else {
        XLS_RETURN_IF_ERROR(table_.SetTypeVariable(arm->expr(), arm_type));
      }

      for (const PatternTree& pattern : arm->patterns()) {
        if (auto [it, inserted] = seen_patterns.try_emplace(
                PatternToString(pattern), GetPatternSpan(pattern));
            !inserted) {
          return duplicate_pattern_error(it->second, GetPatternSpan(pattern),
                                         it->first);
        }

        XLS_RETURN_IF_ERROR(
            table_.SetTypeVariable(ToAstNode(pattern), matched_var));
      }
    }
    if (node->IsConst()) {
      type_annotation_members.push_back(
          module_.Make<TypeVariableTypeAnnotation>(matched_var));
      ConstMatchTypeAnnotation* type_annotation =
          module_.Make<ConstMatchTypeAnnotation>(
              node->span(), std::move(type_annotation_members));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, type_annotation));
    }
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    XLS_RETURN_IF_ERROR(ValidateValueExpression(node->matched()));
    for (const MatchArm* arm : node->arms()) {
      XLS_RETURN_IF_ERROR(ValidateValueExpression(arm->expr()));
    }
    return absl::OkStatus();
  }

  absl::Status HandleSumVariantPayloadPattern(
      const SumVariantPayloadPattern* node) override {
    return TypeInferenceErrorStatus(
        node->span(), nullptr,
        "Constructor patterns are not supported before semantic-sum "
        "pattern typechecking is enabled.",
        file_table_);
  }

  absl::Status HandleXlsTuple(const XlsTuple* node) override {
    VLOG(5) << "HandleXlsTuple: " << node->ToString();

    // When we come in here with an example like:
    //   const FOO: (u32, (s8, u32)) = (4, (-2, 5));
    //
    // the table will look like this before descent into this function:
    //   Node               Annotation          Variable
    //   -----------------------------------------------
    //   FOO                (u32, (s8, u32))    T0
    //   (4, (-2, 5))                           T0
    //
    // and this function will make it look like this:
    //   Node               Annotation          Variable
    //   -----------------------------------------------
    //   FOO                (u32, (s8, u32))    T0
    //   (4, (-2, 5))       (var:M0, var:M1)    T0
    //   4                  u32                 M0
    //   (-2, 5)            (s8, u32)           M1
    //
    // Recursive descent will ultimately put auto annotations for the literals
    // in the table. Upon conversion of the table to type info, unification of
    // the LHS annotation with the variable-based RHS annotation will be
    // attempted.

    XLS_ASSIGN_OR_RETURN(
        std::optional<const TypeAnnotation*> tuple_annotation,
        GetDeclarationTypeAnnotation<TupleTypeAnnotation>(node));

    std::vector<const TypeAnnotation*> member_annotations;
    member_annotations.reserve(node->members().size());
    for (int i = 0; i < node->members().size(); ++i) {
      const TypeAnnotation* element_annotation = nullptr;
      if (tuple_annotation.has_value()) {
        element_annotation = module_.Make<ElementTypeAnnotation>(
            *tuple_annotation,
            module_.Make<Number>((*tuple_annotation)->span(), absl::StrCat(i),
                                 NumberKind::kOther,
                                 /*type_annotation=*/nullptr));
      }
      member_annotations.push_back(element_annotation);
    }
    XLS_ASSIGN_OR_RETURN(
        std::vector<const NameRef*> member_variables,
        ConstrainPositionalMembers(node->members(), member_annotations, table_,
                                   file_table_, module_.name()));
    std::vector<TypeAnnotation*> member_types;
    member_types.reserve(member_variables.size());
    for (const NameRef* variable : member_variables) {
      member_types.push_back(
          module_.Make<TypeVariableTypeAnnotation>(variable));
    }
    // Annotate the whole tuple expression as (var:M0, var:M1, ...).
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, module_.Make<TupleTypeAnnotation>(node->span(), member_types)));
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    for (const Expr* member : node->members()) {
      XLS_RETURN_IF_ERROR(ValidateValueExpression(member));
    }
    return absl::OkStatus();
  }

  absl::Status HandleRestOfTuple(const RestOfTuple* node) override {
    VLOG(5) << "HandleRestOfTuple: " << node->ToString();
    TypeAnnotation* any_type =
        module_.Make<AnyTypeAnnotation>(/*multiple=*/true);
    return table_.SetTypeAnnotation(node, any_type);
  }

  // Preserve the shape of every tuple in the pattern. Irrefutable leaves get
  // their types from the matched value, `..` can match any number of elements,
  // and refutable leaves also contribute their own types via type variables.
  absl::StatusOr<TupleTypeAnnotation*> MakeTuplePatternAnnotation(
      const TuplePattern* node) {
    std::vector<TypeAnnotation*> member_types;
    member_types.reserve(node->members().size());
    for (const PatternTree& child : node->members()) {
      if (const auto* tuple = std::get_if<TuplePattern*>(&child)) {
        XLS_ASSIGN_OR_RETURN(TupleTypeAnnotation * subtuple,
                             MakeTuplePatternAnnotation(*tuple));
        member_types.push_back(subtuple);
      } else if (IsIrrefutablePattern(child)) {
        member_types.push_back(
            module_.Make<AnyTypeAnnotation>(IsRestOfTupleLeaf(child)));
      } else {
        const AstNode* actual_child = ToAstNode(child);
        XLS_ASSIGN_OR_RETURN(
            const NameRef* variable,
            DefineTypeVariable(actual_child, "pattern_child_expr"));
        XLS_RETURN_IF_ERROR(table_.SetTypeVariable(actual_child, variable));
        member_types.push_back(
            module_.Make<TypeVariableTypeAnnotation>(variable));
      }
    }
    return module_.Make<TupleTypeAnnotation>(node->span(),
                                             std::move(member_types));
  }

  absl::Status HandleTuplePattern(const TuplePattern* node) override {
    VLOG(5) << "HandleTuplePattern: " << node->ToString();
    const NameRef* variable = *table_.GetTypeVariable(node);
    XLS_ASSIGN_OR_RETURN(TupleTypeAnnotation * annotation,
                         MakeTuplePatternAnnotation(node));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, annotation));
    return HandleTuplePatternChildren(
        node, module_.Make<TypeVariableTypeAnnotation>(variable));
  }

  // Handles all the children of `subtree`, with `type` being the type of
  // `subtree` itself (a TVTA for unification of the whole tuple, or
  // user-specified type).
  absl::Status HandleTuplePatternChildren(const TuplePattern* subtree,
                                          const TypeAnnotation* type) {
    std::optional<int> rest_of_tuple_index;
    for (int i = 0; i < subtree->members().size(); i++) {
      if (IsRestOfTupleLeaf(subtree->members()[i])) {
        rest_of_tuple_index = i;
        break;
      }
      XLS_RETURN_IF_ERROR(HandleTuplePatternChild(subtree, type, i));
    }

    if (rest_of_tuple_index.has_value()) {
      for (int i = subtree->members().size() - 1; i > *rest_of_tuple_index;
           i--) {
        if (IsRestOfTupleLeaf(subtree->members()[i])) {
          return TypeInferenceErrorStatus(
              GetPatternSpan(subtree->members()[i]), /*type=*/nullptr,
              "`..` can only be used once per tuple pattern.", file_table_);
        }
        XLS_RETURN_IF_ERROR(HandleTuplePatternChild(
            subtree, type, i, /*use_right_based_index_in_type=*/true));
      }
    }
    return absl::OkStatus();
  }

  // Annotates child `i` of `tuple_pattern` to be
  // `ElementType(tuple_pattern_type, i)`, meaning it derives its type from the
  // unified type of its parent. The element type annotation will refer to it
  // using a right-based index if `use_right_based_index_in_type` is true,
  // which implies there is a rest-of-tuple node somewhere before child `i`.
  // This function also sets a type variable on the child so that its
  // parent-derived type will be unified with any other information that
  // traversing it picks up (e.g. if it is a literal).
  absl::Status HandleTuplePatternChild(
      const TuplePattern* tuple_pattern,
      const TypeAnnotation* tuple_pattern_type, int i,
      bool use_right_based_index_in_type = false) {
    const PatternTree& child = tuple_pattern->members()[i];
    const AstNode* actual_child = ToAstNode(child);
    const TypeAnnotation* element_type = nullptr;
    if (use_right_based_index_in_type) {
      // Index from the right uses element count - i.
      Expr* offset = CreateElementCountOffset(
          module_, const_cast<TypeAnnotation*>(tuple_pattern_type),
          tuple_pattern->members().size() - i);
      XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(offset, "offset"));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          offset, CreateU32Annotation(module_, GetPatternSpan(child))));
      XLS_RETURN_IF_ERROR(offset->Accept(this));
      element_type =
          module_.Make<ElementTypeAnnotation>(tuple_pattern_type, offset);
    } else {
      // Index from the left just uses a literal.
      XLS_ASSIGN_OR_RETURN(
          Number * index,
          MakeTypeCheckedNumber(
              module_, table_, GetPatternSpan(child), i,
              CreateU32Annotation(module_, GetPatternSpan(child))));
      element_type =
          module_.Make<ElementTypeAnnotation>(tuple_pattern_type, index);
    }

    if (std::holds_alternative<TuplePattern*>(child)) {
      XLS_RETURN_IF_ERROR(
          DefineAndSetTypeVariable(actual_child, "pattern_child"));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(actual_child, element_type));
      return HandleTuplePatternChildren(std::get<TuplePattern*>(child),
                                        element_type);
    }

    std::optional<const NameRef*> child_expr_var =
        table_.GetTypeVariable(actual_child);
    XLS_RETURN_IF_ERROR(actual_child->Accept(this));
    XLS_ASSIGN_OR_RETURN(const NameRef* pattern_child_var,
                         DefineTypeVariable(actual_child, "pattern_child"));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(actual_child, pattern_child_var));
    if (std::holds_alternative<Range*>(child)) {
      const auto* range = std::get<Range*>(child);
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(range->start(), pattern_child_var));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(range->end(), pattern_child_var));
    }
    if (child_expr_var.has_value()) {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          actual_child,
          module_.Make<TypeVariableTypeAnnotation>(*child_expr_var)));
    }
    return table_.SetTypeAnnotation(actual_child, element_type);
  }

  absl::Status HandleForLoopBase(const ForLoopBase* node) {
    // If a type annotation is explicitly specified, it overrides the default
    // type annotation for other components in the for loop.
    TypeAnnotation* iterator_accumulator_type_annotation =
        node->type_annotation();
    TypeAnnotation* iterator_type_annotation = nullptr;
    TypeAnnotation* accumulator_type_annotation = nullptr;
    ArrayTypeAnnotation* iterable_type_annotation = nullptr;
    if (iterator_accumulator_type_annotation) {
      XLS_RETURN_IF_ERROR(iterator_accumulator_type_annotation->Accept(this));

      TupleTypeAnnotation* tuple_type_annotation =
          dynamic_cast<TupleTypeAnnotation*>(
              iterator_accumulator_type_annotation);
      if (!tuple_type_annotation || tuple_type_annotation->size() != 2) {
        return TypeInferenceErrorStatusForAnnotation(
            iterator_accumulator_type_annotation->span(),
            iterator_accumulator_type_annotation,
            " For-loop annotated type should be a tuple containing a type for "
            "the iterable and a type for the accumulator.",
            file_table_);
      }
      iterator_type_annotation = tuple_type_annotation->members()[0];
      accumulator_type_annotation = tuple_type_annotation->members()[1];
      iterable_type_annotation = module_.Make<ArrayTypeAnnotation>(
          iterator_type_annotation->span(), iterator_type_annotation,
          module_.Make<Number>(
              iterator_type_annotation->span(), "0", NumberKind::kOther,
              CreateU32Annotation(module_, iterator_type_annotation->span())),
          /*dim_is_min=*/true);
    }

    // Handle iterable.
    XLS_ASSIGN_OR_RETURN(
        const NameRef* iterable_type_variable,
        DefineTypeVariable(node->iterable(), "iterable",
                           iterable_type_annotation
                               ? std::make_optional(iterable_type_annotation)
                               : std::nullopt));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(node->iterable(), iterable_type_variable));
    if (iterable_type_annotation) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node->iterable(), iterable_type_annotation));
    }

    // Validate the iterator/accumulator binding pattern.
    const auto* outer_tuple_pattern =
        std::holds_alternative<TuplePattern*>(node->pattern())
            ? std::get<TuplePattern*>(node->pattern())
            : nullptr;
    if (!IsIrrefutablePattern(node->pattern()) ||
        outer_tuple_pattern == nullptr ||
        outer_tuple_pattern->members().size() != 2 ||
        IsRestOfTupleLeaf(outer_tuple_pattern->members()[0]) ||
        IsRestOfTupleLeaf(outer_tuple_pattern->members()[1])) {
      return TypeInferenceErrorStatus(
          GetPatternSpan(node->pattern()),
          /*type=*/nullptr,
          absl::Substitute("For-loop iterator and accumulator pattern must be "
                           "an irrefutable 2-element tuple; got: `$0`",
                           PatternToString(node->pattern())),
          file_table_);
    }
    const TuplePattern* tuple_pattern = outer_tuple_pattern;
    const PatternTree& iterator_pattern = tuple_pattern->members()[0];
    AstNode* iterator = ToAstNode(iterator_pattern);
    XLS_ASSIGN_OR_RETURN(
        const NameRef* iterator_type_variable,
        DefineTypeVariable(
            iterator, "iterator",
            iterator_accumulator_type_annotation
                ? std::make_optional(iterator_accumulator_type_annotation)
                : std::nullopt));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(iterator, iterator_type_variable));
    // The type of iterator and accumulator should be covariant with iterable's
    // element type and For node type respectively.
    const NameRef* for_node_type_variable = *table_.GetTypeVariable(node);
    const PatternTree& accumulator_pattern = tuple_pattern->members()[1];
    AstNode* accumulator = ToAstNode(accumulator_pattern);

    if (node->body()->trailing_semi() && !IsWildcardLeaf(accumulator_pattern) &&
        !std::holds_alternative<TuplePattern*>(accumulator_pattern)) {
      return TypeInferenceErrorStatus(
          GetPatternSpan(accumulator_pattern), /*type=*/nullptr,
          "Loop has an accumulator but the body does not produce a value. The "
          "semicolon at the end of the last body statement may be unintended.",
          file_table_);
    }

    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(accumulator, for_node_type_variable));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        iterator,
        module_.Make<ElementTypeAnnotation>(
            module_.Make<TypeVariableTypeAnnotation>(iterable_type_variable))));

    // Handle explicit type annotation.
    if (iterator_accumulator_type_annotation) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(iterator, iterator_type_annotation));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(accumulator, accumulator_type_annotation));
    }

    // Both init expr and body statement block have the same type as For itself.
    if (accumulator_type_annotation) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node, accumulator_type_annotation));
    }
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(node->init(), for_node_type_variable));

    XLS_ASSIGN_OR_RETURN(const NameRef* body_type_variable,
                         DefineTypeVariable(node->body(), "loop_body"));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(node->body(), body_type_variable));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node->body(),
        module_.Make<TypeVariableTypeAnnotation>(for_node_type_variable)));

    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        ToAstNode(node->pattern()),
        module_.Make<TupleTypeAnnotation>(
            GetPatternSpan(node->pattern()),
            std::vector<TypeAnnotation*>{
                module_.Make<TypeVariableTypeAnnotation>(
                    iterator_type_variable),
                module_.Make<TypeVariableTypeAnnotation>(
                    for_node_type_variable)})));

    XLS_RETURN_IF_ERROR(node->iterable()->Accept(this));
    XLS_RETURN_IF_ERROR(node->init()->Accept(this));
    XLS_RETURN_IF_ERROR(ValidateValueExpression(node->init()));
    XLS_RETURN_IF_ERROR(iterator->Accept(this));
    XLS_RETURN_IF_ERROR(accumulator->Accept(this));
    XLS_RETURN_IF_ERROR(node->body()->Accept(this));
    return absl::OkStatus();
  }

  absl::Status HandleFor(const For* node) override {
    VLOG(5) << "HandleFor: " << node->ToString();
    return HandleForLoopBase(node);
  }

  absl::Status HandleConstFor(const ConstFor* node) override {
    VLOG(5) << "HandleConstFor: " << node->ToString();
    return HandleForLoopBase(node);
  }

  absl::Status HandleArrayTypeAnnotation(
      const ArrayTypeAnnotation* node) override {
    VLOG(5) << "HandleArrayTypeAnnotation: " << node->ToString();
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->dim(), "dim"));
    if (node->element_type()->IsAnnotation<BuiltinTypeAnnotation>() &&
        node->element_type()
                ->AsAnnotation<BuiltinTypeAnnotation>()
                ->builtin_type() == BuiltinType::kXN) {
      // For an `xN[S][N]`-style annotation, there is one ArrayTypeAnnotation
      // wrapping another, and so we get into this function twice. The "outer"
      // one has the dimension `N` and an ArrayTypeAnnotation for the element
      // type, and does not come into this if-statement. The "inner" one has the
      // dimension `S` and the `BuiltinType` `kXN` for the element type.
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node->dim(), CreateBoolAnnotation(module_, node->dim()->span())));
    } else {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node->dim(), CreateU32Annotation(module_, node->dim()->span())));
    }
    return DefaultHandler(node);
  }

  absl::Status HandleChannelTypeAnnotation(
      const ChannelTypeAnnotation* node) override {
    if (node->dims()) {
      for (Expr* dim : *node->dims()) {
        XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(dim, "dim"));
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            dim, CreateU32Annotation(module_, dim->span())));
      }
    }
    return DefaultHandler(node);
  }

  absl::Status HandleTypeRefTypeAnnotation(
      const TypeRefTypeAnnotation* node) override {
    VLOG(5) << "HandleTypeRefTypeAnnotation: " << node->ToString();

    XLS_ASSIGN_OR_RETURN(std::optional<StructOrProcRef> struct_or_proc_ref,
                         GetStructOrProcRef(node, import_data_));
    if (struct_or_proc_ref.has_value()) {
      XLS_RETURN_IF_ERROR(BindTypeParametricArguments(
          node->span(), struct_or_proc_ref->def->parametric_bindings(),
          struct_or_proc_ref->parametrics));
    } else {
      XLS_ASSIGN_OR_RETURN(std::optional<SumRef> sum_ref,
                           GetSumRef(node, import_data_));
      if (sum_ref.has_value()) {
        XLS_RETURN_IF_ERROR(BindTypeParametricArguments(
            node->span(), sum_ref->def->parametric_bindings(),
            sum_ref->parametrics));
      }
    }
    return DefaultHandler(node);
  }

  absl::Status HandleTypeRef(const TypeRef* node) override {
    // `TypeRef::GetChildren` does not yield the type definition it contains. We
    // want that to be processed here in case it's a `ColonRef`.
    return ToAstNode(node->type_definition())->Accept(this);
  }

  absl::Status HandleSelfTypeAnnotation(
      const SelfTypeAnnotation* node) override {
    VLOG(5) << "HandleSelfTypeAnnotation: " << node->ToString();
    XLS_ASSIGN_OR_RETURN(std::optional<StructOrProcRef> struct_or_proc_ref,
                         GetStructOrProcRef(node->struct_ref(), import_data_));
    // There are two paths for handling of `Self`.
    // - Within a parametric struct, it gets left alone here, and when the
    //   conversion step scrubs struct parametrics via
    //   GetParametricFreeStructMemberType, we finally turn it into
    //   `TheStruct<ActualParametricValues>`.
    // - Within a non-parametric struct, we just equate it to `TheStruct` now,
    //   because the conversion logic will not send it down the parametric
    //   scrubbing path.
    if (!struct_or_proc_ref->def->IsParametric()) {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, node->struct_ref()));
    }
    return DefaultHandler(node);
  }

  absl::Status HandleStructInstance(const StructInstance* node) override {
    VLOG(5) << "HandleStructInstance: " << node->ToString();
    XLS_ASSIGN_OR_RETURN(std::optional<SumConstructorRef> constructor,
                         ResolveSumConstructor(node, import_data_));
    if (constructor.has_value()) {
      return PopulateSumConstructor(node, *constructor);
    }
    return HandleStructInstanceInternal(node, /*source=*/std::nullopt);
  }

  absl::Status PopulateSumConstructorReference(
      const ColonRef* node, const SumConstructorRef& constructor) {
    if (constructor.variant->is_unit()) {
      return PopulateSumConstructor(node, constructor);
    }
    return SetSumConstructorType(node, constructor);
  }

  absl::Status PopulateSumConstructor(SumConstructorExpr expression,
                                      const SumConstructorRef& constructor) {
    const SumConstructorView view(expression);
    const Expr* node = view.expression();
    ++allow_non_unit_sum_constructor_depth_;
    // The reference denotes the variant; only the enclosing value expression
    // supplies inference evidence. In particular, a tuple constructor's callee
    // must not become a separate unit constructor origin.
    absl::Status constructor_status =
        SetSumConstructorType(view.constructor_ref(), constructor);
    --allow_non_unit_sum_constructor_depth_;
    XLS_RETURN_IF_ERROR(constructor_status);
    const SumVariant& variant = *constructor.variant;

    if ((view.payload_shape() == SumVariant::PayloadShape::kUnit &&
         !variant.is_unit()) ||
        (view.payload_shape() == SumVariant::PayloadShape::kTuple &&
         !variant.is_tuple()) ||
        (view.payload_shape() == SumVariant::PayloadShape::kStruct &&
         !variant.is_struct())) {
      return TypeInferenceErrorStatus(
          node->span(), nullptr,
          absl::Substitute("Constructor `$0` does not support this payload "
                           "shape.",
                           view.constructor_ref()->ToString()),
          file_table_);
    }

    XLS_ASSIGN_OR_RETURN(TypeAnnotation * sum_value_type,
                         CreateSumAnnotationFromRef(constructor.sum_ref));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, sum_value_type));

    if (view.payload_shape() == SumVariant::PayloadShape::kUnit) {
      table_.RegisterBoundConstruction(BoundConstruction(node, &variant));
      return absl::OkStatus();
    }
    if (view.payload_shape() == SumVariant::PayloadShape::kTuple) {
      if (view.tuple_args().size() != variant.tuple_members().size()) {
        return ArgCountMismatchErrorStatus(
            node->span(),
            absl::Substitute("Expected $0 argument(s) but got $1.",
                             variant.tuple_members().size(),
                             view.tuple_args().size()),
            file_table_);
      }
      table_.RegisterBoundConstruction(BoundConstruction(node, &variant));
      const TypeAnnotation* aggregate_type =
          module_.Make<TypeVariableTypeAnnotation>(
              *table_.GetTypeVariable(node));
      std::vector<const TypeAnnotation*> member_annotations;
      member_annotations.reserve(view.tuple_args().size());
      for (int64_t i = 0; i < view.tuple_args().size(); ++i) {
        const TypeAnnotation* member_annotation =
            module_.Make<DeclaredMemberTypeAnnotation>(
                view.tuple_args()[i]->span(), aggregate_type, &variant, i);
        table_.SetAnnotationFlag(member_annotation,
                                 TypeInferenceFlag::kFormalMemberType);
        member_annotations.push_back(member_annotation);
      }
      XLS_RETURN_IF_ERROR(
          ConstrainPositionalMembers(view.tuple_args(), member_annotations,
                                     table_, file_table_, module_.name())
              .status());
      for (const Expr* arg : view.tuple_args()) {
        XLS_RETURN_IF_ERROR(arg->Accept(this));
        XLS_RETURN_IF_ERROR(ValidateSumPayloadValue(arg));
      }
      return absl::OkStatus();
    }
    XLS_ASSIGN_OR_RETURN(
        const BoundConstruction* construction,
        BindNamedConstruction(node, &variant, variant.named_fields(),
                              view.struct_args(), variant.identifier(),
                              /*is_struct=*/false,
                              /*requires_all_members=*/true));
    return PopulateNamedMembers(*construction, variant.named_fields(),
                                view.struct_args());
  }

  absl::Status HandleSplatStructInstance(
      const SplatStructInstance* node) override {
    VLOG(5) << "HandleSplatStructInstance: " << node->ToString();
    XLS_RETURN_IF_ERROR(ResolveSumConstructor(node, import_data_).status());
    XLS_RETURN_IF_ERROR(HandleStructInstanceInternal(node, node->splatted()));
    XLS_RETURN_IF_ERROR(node->splatted()->Accept(this));
    return ValidateValueExpression(node->splatted());
  }

  absl::Status HandleAttr(const Attr* node) override {
    VLOG(5) << "HandleAttr " << node->ToString();

    // Establish a context for the unification of the struct type. If the
    // enclosing `HandleInvocation` already assigned a type variable for
    // `node->lhs()` (for a method call receiver), reuse it instead of
    // overwriting it with a fresh unrelated variable.
    const NameRef* struct_type_variable = nullptr;
    if (std::optional<const NameRef*> existing =
            table_.GetTypeVariable(node->lhs());
        existing.has_value()) {
      struct_type_variable = *existing;
    } else {
      XLS_ASSIGN_OR_RETURN(struct_type_variable,
                           DefineTypeVariable(node->lhs(), "struct_type"));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->lhs(), struct_type_variable));
    }

    // The type of the node itself is basically
    // decltype(struct_type_variable.member).
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node,
        module_.Make<MemberTypeAnnotation>(
            AttrSpan(node),
            module_.Make<TypeVariableTypeAnnotation>(struct_type_variable),
            node->attr())));
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    return ValidateValueExpression(node->lhs());
  }

  absl::Status HandleString(const String* node) override {
    VLOG(5) << "HandleString: " << node->ToString();
    // Strings are always constants, and we always know their size, so we can
    // just set their annotation to u8[N] (with a constant N)
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, module_.Make<ArrayTypeAnnotation>(
                  node->span(), CreateU8Annotation(module_, node->span()),
                  module_.Make<Number>(
                      node->span(), absl::StrCat(node->text().size()),
                      NumberKind::kOther,
                      CreateU32Annotation(module_, node->span())))));
    return DefaultHandler(node);
  }

  absl::Status HandleArray(const Array* node) override {
    VLOG(5) << "HandleArray: " << node->ToString();

    // When we come in here with an example like:
    //   const FOO = [u32:4, u32:5];
    //
    // the table will look like this before descent into this function:
    //   Node               Annotation          Variable
    //   -----------------------------------------------
    //   FOO                                    T0
    //   [u32:4, u32:5]                         T0
    //
    // and this function will make it look like this:
    //   Node               Annotation          Variable
    //   -----------------------------------------------
    //   FOO                                    T0
    //   [u32:4, u32:5]     var:T1[2]           T0
    //   u32:4                                  T1
    //   u32:5                                  T1
    //
    // Recursive descent will ultimately put annotations on the elements in the
    // table. Upon conversion of the table to type info, unification of any LHS
    // annotation with the variable-based RHS annotation will be attempted, and
    // this unification will fail if the array is inadequately annotated (e.g.
    // no explicit annotation on a zero-size or elliptical array).

    XLS_ASSIGN_OR_RETURN(
        std::optional<const TypeAnnotation*> array_annotation,
        GetDeclarationTypeAnnotation<ArrayTypeAnnotation>(node));

    // An empty array can't end with an ellipsis, even if unification is
    // possible.
    if (node->has_ellipsis() && node->members().empty()) {
      return TypeInferenceErrorStatus(
          node->span(), nullptr,
          "Array cannot have an ellipsis (`...`) without an element to repeat.",
          file_table_);
    }

    if (node->type_annotation() != nullptr) {
      array_annotation = node->type_annotation();
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node, node->type_annotation()));

      // If it's a zero-length array literal with a type annotation directly
      // attached, we can at least presume it's meant to be a zero-length array
      // of the element type in the annotation. Otherwise, we know nothing about
      // it, and the early return below will just let it be unified with any LHS
      // annotation later.
      if (node->members().empty()) {
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            node,
            module_.Make<ArrayTypeAnnotation>(
                node->span(),
                module_.Make<ElementTypeAnnotation>(node->type_annotation()),
                CreateUntypedZero(module_, node->span()))));
      }
    }

    if (node->members().empty()) {
      return absl::OkStatus();
    }

    // Create a variable for the element type, and assign it to all the
    // elements.
    std::optional<TypeAnnotation*> element_annotation;
    if (array_annotation.has_value()) {
      element_annotation =
          module_.Make<ElementTypeAnnotation>(*array_annotation);
    }
    XLS_ASSIGN_OR_RETURN(
        const NameRef* element_type_variable,
        DefineTypeVariable(node, "element", element_annotation));
    for (Expr* member : node->members()) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(member, element_type_variable));
      if (element_annotation.has_value()) {
        XLS_RETURN_IF_ERROR(
            table_.SetTypeAnnotation(member, *element_annotation));
      }
    }
    Expr* element_count = module_.Make<Number>(
        node->span(), absl::StrCat(node->members().size()), NumberKind::kOther,
        /*type_annotation=*/nullptr);
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node,
        module_.Make<ArrayTypeAnnotation>(
            node->span(),
            module_.Make<TypeVariableTypeAnnotation>(element_type_variable),
            element_count,
            /*dim_is_min=*/node->has_ellipsis())));
    XLS_RETURN_IF_ERROR(DefaultHandler(node));

    // Disallow `ColonRef` masquerading as a value expr.
    for (const Expr* expr : node->members()) {
      if (expr->kind() == AstNodeKind::kColonRef &&
          IsColonRefWithTypeTarget(table_, expr)) {
        return TypeInferenceErrorStatus(
            node->span(), nullptr, "Array element cannot be a type reference.",
            file_table_);
      }
    }
    return absl::OkStatus();
  }

  absl::Status HandleRange(const Range* node) override {
    VLOG(5) << "HandleRange: " << node->ToString();

    // In a match pattern, a range means "match against anything in this range"
    // as opposed to "fabricate an array with everything in this range," so the
    // type of the range expr is just the type of the range endpoints.
    if (node->has_pattern_semantics()) {
      const NameRef* type_variable = *table_.GetTypeVariable(node);
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->start(), type_variable));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->end(), type_variable));
      return DefaultHandler(node);
    }

    // The type of a range expression is inferenced as if it is an array of
    // enumerated values. For example
    //   const FOO = s32:1..s32:3;
    //
    // the table will look like this before descent into this function:
    //   Node               Annotation          Variable
    //   -----------------------------------------------
    //   FOO                                    T0
    //   s32:1..s32:3                           T0
    //
    // and this function will make it look like this:
    //   Node              Annotation                           Variable
    //   ---------------------------------------------------------------
    //   FOO                                                    T0
    //   s32:1..s32:3      var:T1[s32:3 as s32 - s32:1 as s32]  T0
    //   s32:1                                                  T1
    //   s32:3                                                  T1
    //   s32:1 as s32      s32                                  T2
    //   s32:3 as s32      s32                                  T2
    //   subtract expr                                          T2
    // Array size is determined by concretization as it can be a constexpr.

    Expr* element_count = CreateRangeElementCount(module_, node);

    // Create and assign a type variable for generated element count expr and
    // its sub expressions.
    XLS_RETURN_IF_ERROR(
        DefineAndSetTypeVariable(element_count, "element_count"));
    XLS_RETURN_IF_ERROR(element_count->Accept(this));

    // Create a variable for the element type, and assign it to start and end.
    XLS_ASSIGN_OR_RETURN(const NameRef* endpoint_type_variable,
                         DefineTypeVariable(node, "range_endpoint"));
    XLS_ASSIGN_OR_RETURN(
        std::optional<const TypeAnnotation*> range_annotation,
        GetDeclarationTypeAnnotation<ArrayTypeAnnotation>(node));
    for (Expr* endpoint : {node->start(), node->end()}) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(endpoint, endpoint_type_variable));
      // A function parameter or aggregate member projection can indirectly
      // reference this type variable, so applying it here would create a loop.
      if (range_annotation.has_value() &&
          !(*range_annotation)->IsAnnotation<ParamTypeAnnotation>() &&
          !(*range_annotation)->IsAnnotation<DeclaredMemberTypeAnnotation>()) {
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            endpoint, module_.Make<ElementTypeAnnotation>(*range_annotation)));
      }
    }

    ArrayTypeAnnotation* type_annotation = module_.Make<ArrayTypeAnnotation>(
        node->span(),
        module_.Make<TypeVariableTypeAnnotation>(endpoint_type_variable),
        element_count, /*dim_is_min=*/false);
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, type_annotation));
    return DefaultHandler(node);
  }

  absl::Status HandleIndex(const Index* node) override {
    // Whether it's a normal index op or a slice, the LHS, which is the original
    // array, always has its own unification context.
    XLS_ASSIGN_OR_RETURN(const NameRef* lhs_variable,
                         DefineTypeVariable(node->lhs(), "index_lhs"));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->lhs(), lhs_variable));
    auto* lhs_tvta = module_.Make<TypeVariableTypeAnnotation>(lhs_variable);

    XLS_RETURN_IF_ERROR(absl::visit(
        Visitor{[&](Slice* slice) -> absl::Status {
                  return table_.SetTypeAnnotation(
                      node, module_.Make<SliceTypeAnnotation>(node->span(),
                                                              lhs_tvta, slice));
                },
                [&](WidthSlice* width_slice) -> absl::Status {
                  table_.SetAnnotationFlag(lhs_tvta,
                                           TypeInferenceFlag::kBitsLikeType);
                  XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
                      node, module_.Make<SliceTypeAnnotation>(
                                node->span(), lhs_tvta, width_slice)));
                  return HandleWidthSliceInternal(lhs_tvta, width_slice);
                },
                [&](Expr* expr) -> absl::Status {
                  // A node like `array[i]` is basically a binary operator with
                  // independent contexts on the LHS and RHS. The RHS is
                  // constrained to u32, while the LHS must be some kind of
                  // array. The "some kind of array" part is not capturable in
                  // the table, but readily verifiable at the end of type
                  // inference, so we defer that.
                  XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(expr, "index"));
                  const TypeAnnotation* u32 =
                      CreateU32Annotation(module_, expr->span());
                  XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(expr, u32));
                  table_.SetAnnotationFlag(u32,
                                           TypeInferenceFlag::kStandardType);

                  // The type of the entire expr is then
                  // ElementType(lhs_variable).
                  XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
                      node, module_.Make<ElementTypeAnnotation>(lhs_tvta)));
                  return absl::OkStatus();
                }},
        node->rhs()));

    return DefaultHandler(node);
  }

  absl::Status HandleWidthSlice(const WidthSlice* node) override {
    // We handle this out-of-band via `HandleWidthSliceInternal` while looking
    // at the `Index` node that contains the slice, because the default type of
    // the slice index depends on the type of the container being sliced.
    return absl::OkStatus();
  }

  absl::Status HandleWidthSliceInternal(TypeVariableTypeAnnotation* lhs_tvta,
                                        const WidthSlice* node) {
    // A width slice uses an unsigned start index.
    Expr* start = node->start();
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(start, "width_slice_start"));

    Expr* lhs_element_count = CreateElementCountInvocation(module_, lhs_tvta);
    XLS_RETURN_IF_ERROR(
        DefineAndSetTypeVariable(lhs_element_count, "lhs_element_count"));
    XLS_RETURN_IF_ERROR(lhs_element_count->Accept(this));

    const TypeAnnotation* rhs_standard_type = CreateUnOrSnAnnotation(
        module_, lhs_tvta->span(), /*is_signed=*/false, lhs_element_count);
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(start, rhs_standard_type));
    TypeInferenceFlag flag = TypeInferenceFlag::kStandardType;
    flag.SetFlag(TypeInferenceFlag::kSliceContainerSize);
    table_.SetAnnotationFlag(rhs_standard_type, flag);
    return DefaultHandler(node);
  }

  absl::Status HandleSlice(const Slice* node) override {
    // A general slice uses a signed start and/or limit.

    const NameRef* bound_variable = nullptr;
    if (node->start() != nullptr || node->limit() != nullptr) {
      XLS_ASSIGN_OR_RETURN(bound_variable, DefineTypeVariable(node, "slice"));
    }

    if (node->start() != nullptr) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->start(), bound_variable));
      const TypeAnnotation* s32 =
          CreateS32Annotation(module_, node->start()->span());
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node->start(), s32));
      table_.SetAnnotationFlag(s32, TypeInferenceFlag::kStandardType);
    }

    if (node->limit() != nullptr) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(node->limit(), bound_variable));
      const TypeAnnotation* s32 =
          CreateS32Annotation(module_, node->limit()->span());
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node->limit(), s32));
      table_.SetAnnotationFlag(s32, TypeInferenceFlag::kStandardType);
    }

    return DefaultHandler(node);
  }

  // For non-parametric structs, the type of each member is already known at
  // the struct's definition, so we want to generate a simplified type
  // annotation for each member and cache it for use by type unification of
  // instances of this struct.
  absl::Status HandleStructDef(const StructDef* node) override {
    return HandleStructDefBaseInternal(node);
  }

  absl::Status HandleProcDef(const ProcDef* node) override {
    return HandleStructDefBaseInternal(node);
  }

  absl::Status HandleSumDef(const SumDef* node) override {
    if (!node->IsParametric()) {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, CreateSumAnnotation(module_, const_cast<SumDef*>(node),
                                    std::vector<ExprOrType>{})));
    }
    std::vector<Expr*> discriminants;
    for (const SumVariant* variant : node->variants()) {
      if (std::optional<Expr*> discriminant = variant->discriminant();
          discriminant.has_value()) {
        discriminants.push_back(*discriminant);
      }
    }
    if (!discriminants.empty()) {
      XLS_ASSIGN_OR_RETURN(
          const NameRef* discriminant_type_variable,
          DefineTypeVariable(discriminants.front(), "sum_discriminant"));
      for (Expr* discriminant : discriminants) {
        XLS_RETURN_IF_ERROR(
            table_.SetTypeVariable(discriminant, discriminant_type_variable));
      }
      if (node->tag_type_annotation() != nullptr) {
        table_.SetAnnotationFlag(node->tag_type_annotation(),
                                 TypeInferenceFlag::kFormalMemberType);
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            discriminants.front(), node->tag_type_annotation()));
      }
    }
    return DefaultHandler(node);
  }

  absl::Status HandleTupleIndex(const TupleIndex* node) override {
    VLOG(5) << "HandleTupleIndex: " << node->ToString();

    // Establish a context for the unification of the tuple type.
    XLS_ASSIGN_OR_RETURN(const NameRef* tuple_type_variable,
                         DefineTypeVariable(node->lhs(), "lhs"));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(node->lhs(), tuple_type_variable));

    // The index itself must be u32.
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->index(), "tuple_index"));
    const TypeAnnotation* u32 =
        CreateU32Annotation(module_, node->index()->span());
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node->index(), u32));
    table_.SetAnnotationFlag(u32, TypeInferenceFlag::kStandardType);

    // The type of the entire expr is then ElementType(tuple_type_variable,
    // index).
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, module_.Make<ElementTypeAnnotation>(
                  module_.Make<TypeVariableTypeAnnotation>(tuple_type_variable),
                  node->index())));
    return DefaultHandler(node);
  }

  absl::Status HandleTrait(const Trait*) override { return absl::OkStatus(); }

  absl::Status HandleTestFunction(const TestFunction* node) override {
    VLOG(5) << "HandleTestFunction: " << node->ToString();
    in_test_fn_ = true;
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    in_test_fn_ = false;
    return absl::OkStatus();
  }

  absl::Status HandleFunction(const Function* node) override {
    // Proc functions are reachable via both the `Module` and the `Proc`, as an
    // oddity of how procs are set up in the AST. We only want to handle them in
    // the context of the `Proc`, because at that point we will have processed
    // the members they may be using.
    if (node->IsInProc() && !handle_proc_functions_) {
      return absl::OkStatus();
    }
    in_parametric_fn_ = node->IsParametric();

    VLOG(5) << "HandleFunction: " << node->ToString()
            << ", parametric: " << node->IsParametric();
    for (const ParametricBinding* binding : node->parametric_bindings()) {
      XLS_RETURN_IF_ERROR(binding->Accept(this));
    }

    bool was_in_test_fn = in_test_fn_;
    // We use OR-assignment here because `in_test_fn_` might have already been
    // set to true by the parent `HandleTestFunction` visitor, and we want to
    // preserve that context even if the attribute is not directly on this node.
    in_test_fn_ |= GetAttribute(node, AttributeKind::kTest).has_value();

    const TypeAnnotation* return_type = GetReturnType(module_, *node);
    XLS_RETURN_IF_ERROR(return_type->Accept(this));
    for (const Param* param : node->params()) {
      XLS_RETURN_IF_ERROR(param->Accept(this));
    }

    const FunctionTypeAnnotation* function_type_annotation =
        CreateFunctionTypeAnnotation(module_, *node);

    // Create a variable for the function return type, and use it to unify the
    // formal return type and what is returned by the actual body.
    XLS_ASSIGN_OR_RETURN(
        const NameRef* return_type_variable,
        DefineTypeVariable(node, "ret_type",
                           function_type_annotation->return_type()));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(node->body(), return_type_variable));
    const TypeAnnotation* body_type = function_type_annotation->return_type();
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node->body(), body_type));
    table_.SetAnnotationFlag(body_type, TypeInferenceFlag::kFormalReturnType);

    // Only apply a type annotation to the function itself if it's
    // non-parametric. This is to avoid leaking types like `uN[N]` into type
    // variables that are outside the function.
    if (!node->IsParametric() && !node->IsFunctionOnParametricStruct()) {
      table_.SetAnnotationFlag(function_type_annotation,
                               TypeInferenceFlag::kFormalFunctionType);
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node, function_type_annotation));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node->name_def(), function_type_annotation));
    }

    // Descend into the function body.
    auto body_status = node->body()->Accept(this);
    in_test_fn_ = was_in_test_fn;
    in_parametric_fn_ = false;
    XLS_RETURN_IF_ERROR(body_status);

    if (node->tabulate_domains().has_value()) {
      in_domains_arg_ = true;
      absl::Status status = (*node->tabulate_domains())->Accept(this);
      in_domains_arg_ = false;
      XLS_RETURN_IF_ERROR(status);
    }
    return absl::OkStatus();
  }

  absl::Status HandleFuzzTestFunction(const FuzzTestFunction* node) override {
    VLOG(5) << "HandleFuzzTestFunction: " << node->ToString();
    XLS_RETURN_IF_ERROR(node->fn().Accept(this));

    if (node->domains().has_value()) {
      in_domains_arg_ = true;
      absl::Status status = (*node->domains())->Accept(this);
      in_domains_arg_ = false;
      XLS_RETURN_IF_ERROR(status);
    }
    return absl::OkStatus();
  }

  absl::Status HandleParametricBinding(const ParametricBinding* node) override {
    VLOG(5) << "HandleParametricBinding: " << node->ToString();
    XLS_RETURN_IF_ERROR(table_.DefineParametricVariable(*node).status());
    table_.SetAnnotationFlag(node->type_annotation(),
                             TypeInferenceFlag::kFormalParametricType);
    if (node->default_expr_or_type().has_value() &&
        std::holds_alternative<Expr*>(*node->default_expr_or_type())) {
      Expr* default_expr = std::get<Expr*>(*node->default_expr_or_type());
      // To handle the default expression correctly, we need to impose a type
      // variable pretending that there is something like a `let` or `const`
      // LHS, and the expression type will later have to be unified to that.
      XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(default_expr, "binding"));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(default_expr, node->type_annotation()));
    }
    return DefaultHandler(node);
  }

  absl::Status HandleStatement(const Statement* node) override {
    VLOG(5) << "HandleStatement: " << node->ToString();
    // If it's just an expr, assign it a type variable.
    if (std::holds_alternative<Expr*>(node->wrapped())) {
      Expr* expr = std::get<Expr*>(node->wrapped());
      std::optional<const NameRef*> type_variable =
          table_.GetTypeVariable(expr);
      if (!type_variable.has_value()) {
        XLS_ASSIGN_OR_RETURN(type_variable, DefineTypeVariable(node, "stmt"));
        XLS_RETURN_IF_ERROR(table_.SetTypeVariable(expr, *type_variable));
      }
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node, *type_variable));
    }
    return DefaultHandler(node);
  }

  absl::Status HandleStatementBlock(const StatementBlock* node) override {
    // A statement block may have a type variable imposed at a higher level of
    // the tree. For example, in
    //     `const X = { statement0; ...; statementN }`
    // or
    //     `fn foo() -> u32 { statement0; ...; statementN }`
    //
    // we will have imposed a type variable on the statement block upon hitting
    // the `ConstantDef` or `Function`. In such cases, we need to propagate the
    // statement block's type variable to `statementN`, if it is an `Expr`, in
    // order for unification to ensure that it's producing the expected type.
    std::optional<const NameRef*> variable = table_.GetTypeVariable(node);
    if (node->trailing_semi()) {
      // A statement block implicitly produces a unit tuple if the last
      // statement ends with a semicolon.
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, CreateUnitTupleAnnotation(module_, node->span())));
    } else if (!node->statements().empty() && variable.has_value()) {
      const Statement* last_statement =
          node->statements()[node->statements().size() - 1];
      if (std::holds_alternative<Expr*>(last_statement->wrapped())) {
        XLS_RETURN_IF_ERROR(table_.SetTypeVariable(
            std::get<Expr*>(last_statement->wrapped()), *variable));
      }
    }
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    if (!node->trailing_semi() && !node->statements().empty()) {
      const Statement* last_statement = node->statements().back();
      if (std::holds_alternative<Expr*>(last_statement->wrapped())) {
        XLS_RETURN_IF_ERROR(ValidateValueExpression(
            std::get<Expr*>(last_statement->wrapped())));
      }
    }
    return absl::OkStatus();
  }

  absl::Status HandleSpawn(const Spawn* node) override {
    VLOG(5) << "HandleSpawn: " << node->ToString();
    if (!handle_proc_functions_ && !in_test_fn_) {
      return TypeInferenceErrorStatus(
          *node->GetSpan(), nullptr,
          absl::Substitute("Cannot spawn outside a `proc` or proc test"),
          file_table_);
    }
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->config(), "config"));
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->next(), "next"));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, CreateUnitTupleAnnotation(module_, node->span())));
    return DefaultHandler(node);
  }

  // Returns true if the given callee can only be called within a proc.
  bool ProcOnlyFunction(const Expr* callee) {
    static const absl::flat_hash_set<std::string> kShouldBeInProc = {
        "join",
        "recv",
        "recv_if",
        "send",
        "send_if",
        "recv_non_blocking",
        "recv_if_non_blocking",
    };
    std::optional<std::string_view> builtin_name =
        GetBuiltinFnName(const_cast<Expr*>(callee));
    if (!builtin_name.has_value()) {
      return false;
    }

    return kShouldBeInProc.contains(*builtin_name);
  }

  absl::Status HandleInvocation(const Invocation* node) override {
    XLS_ASSIGN_OR_RETURN(std::optional<SumConstructorRef> constructor,
                         ResolveSumConstructor(node, import_data_));
    if (constructor.has_value()) {
      return PopulateSumConstructor(node, *constructor);
    }
    return HandleFunctionInvocation(node);
  }

  absl::Status HandleFunctionInvocation(const Invocation* node) {
    // When we come in here with an example like:
    //   let x: u32 = foo(a, b);
    //
    // the table will look like this before descent into this function:
    //   Node               Annotation             Variable
    //   --------------------------------------------------
    //   x                  u32                    T0
    //   foo(a, b)                                 T0
    //
    // and this function will make it look like this:
    //   Node               Annotation             Variable
    //   --------------------------------------------------
    //   x                  u32                    T0
    //   foo(a, b)          <unspecified>          T0
    //   a                  ParamType(T3, 0)       T1
    //   b                  ParamType(T3, 1)       T2
    //   foo                (T1, T2) -> T0         T3
    //
    // The core task here is to produce a `FunctionTypeAnnotation` for the
    // actual arguments/return type: the `(T1, T2) -> T0` annotation in the
    // example. At the time of conversion to type info, the target function will
    // be resolved, and a `FunctionTypeAnnotation` for the resolved target
    // `Function` object will be determined. Conversion will apply formal types
    // to the argument nodes and the invocation node just in time for
    // conversion.

    VLOG(5) << "HandleInvocation: " << node->ToString();

    // If we're outside a proc, we can't call proc-only builtins, except if
    // we're in a test function.
    if (!(handle_proc_functions_ || in_test_fn_) &&
        ProcOnlyFunction(node->callee())) {
      return TypeInferenceErrorStatus(
          *node->GetSpan(), nullptr,
          absl::Substitute("Cannot call `$0` outside a `proc` or proc test",
                           node->callee()->ToString()),
          file_table_);
    }

    for (ExprOrType parametric : node->explicit_parametrics()) {
      if (std::holds_alternative<Expr*>(parametric)) {
        const Expr* parametric_value_expr = std::get<Expr*>(parametric);
        XLS_RETURN_IF_ERROR(
            DefineAndSetTypeVariable(parametric_value_expr, "parametric_val"));
        XLS_RETURN_IF_ERROR(parametric_value_expr->Accept(this));
      } else {
        XLS_RETURN_IF_ERROR(
            std::get<TypeAnnotation*>(parametric)->Accept(this));
      }
    }

    XLS_ASSIGN_OR_RETURN(const NameRef* function_type_variable,
                         DefineTypeVariable(node->callee(), "callee"));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(node->callee(), function_type_variable));

    std::vector<const TypeAnnotation*> arg_types;
    arg_types.reserve(node->args().size());
    int self_arg_offset = 0;

    const Attr* attr = nullptr;
    if (node->callee()->kind() == AstNodeKind::kAttr) {
      attr = absl::down_cast<const Attr*>(node->callee());
    } else if (node->callee()->kind() == AstNodeKind::kFunctionRef) {
      const auto* fr = absl::down_cast<const FunctionRef*>(node->callee());
      if (fr->callee()->kind() == AstNodeKind::kAttr) {
        attr = absl::down_cast<const Attr*>(fr->callee());
      }
    }

    if (attr != nullptr) {
      // An invocation like foo.bar(args), which is targeting an instance
      // function of a struct, needs the actual object type added to the
      // signature in place of the formal `Self`. `attr->lhs()` is traversed
      // once below when `node->callee()->Accept(this)` visits `attr`.
      XLS_ASSIGN_OR_RETURN(const NameRef* obj_type_variable,
                           DefineTypeVariable(attr->lhs(), "target_obj"));
      XLS_RETURN_IF_ERROR(
          table_.SetTypeVariable(attr->lhs(), obj_type_variable));
      arg_types.push_back(
          module_.Make<TypeVariableTypeAnnotation>(obj_type_variable));
      self_arg_offset = 1;
    }
    for (int i = 0; i < node->args().size(); i++) {
      const Expr* arg = node->args()[i];
      VLOG(5) << "HandleInvocation arg [" << i << "]= " << arg->ToString();
      // In a case like `foo.fn(arg0, arg1)`, `foo` is the implicit first actual
      // argument, hence `arg0` and `arg1` are actually at index 1 and 2 among
      // the params in the `FunctionTypeAnnotation`.
      const int arg_index_including_implicit_self = i + self_arg_offset;
      TypeAnnotation* arg_annotation = module_.Make<ParamTypeAnnotation>(
          module_.Make<TypeVariableTypeAnnotation>(function_type_variable),
          arg_index_including_implicit_self);
      XLS_ASSIGN_OR_RETURN(
          const NameRef* arg_type_variable,
          DefineTypeVariable(arg, absl::StrCat("actual_arg_", i),
                             arg_annotation));
      arg_types.push_back(
          module_.Make<TypeVariableTypeAnnotation>(arg_type_variable));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(arg, arg_type_variable));

      XLS_RETURN_IF_ERROR(arg->Accept(this));
    }

    const NameRef* return_type_variable = *table_.GetTypeVariable(node);
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node->callee(),
        module_.Make<FunctionTypeAnnotation>(
            return_type_variable->span(), arg_types,
            module_.Make<TypeVariableTypeAnnotation>(return_type_variable))));
    return node->callee()->Accept(this);
  }

  absl::Status HandleFunctionRef(const FunctionRef* node) override {
    // If this is a reference to an AST-node builtin that allows explicit
    // parametrics (e.g., zero!, all_ones!) with exactly one explicit
    // parametric type, treat it as a function-valued expression with
    // signature `() -> T`, where T is that explicit parametric type.
    if (auto* name_ref = dynamic_cast<NameRef*>(node->callee())) {
      if (std::holds_alternative<BuiltinNameDef*>(name_ref->name_def())) {
        BuiltinNameDef* bnd = std::get<BuiltinNameDef*>(name_ref->name_def());
        const std::string& name = bnd->identifier();
        if (IsAstNodeBuiltinWithExplicitParametrics(name) &&
            node->explicit_parametrics().size() == 1 &&
            std::holds_alternative<TypeAnnotation*>(
                node->explicit_parametrics().front())) {
          auto* ret_type =
              std::get<TypeAnnotation*>(node->explicit_parametrics().front());
          auto* fn_type = module_.Make<FunctionTypeAnnotation>(
              ret_type->span(),
              /*param_types=*/std::vector<const TypeAnnotation*>{}, ret_type);
          table_.SetAnnotationFlag(fn_type,
                                   TypeInferenceFlag::kFormalFunctionType);
          XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, fn_type));
          return DefaultHandler(node);
        }
      }
    }
    XLS_ASSIGN_OR_RETURN(
        const NameRef* type_variable,
        DefineTypeVariable(
            node,
            absl::StrCat("function_ref_", node->span().ToString(file_table_))));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node, type_variable));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->callee(), type_variable));

    return DefaultHandler(node);
  }

  absl::Status HandleEnumDef(const EnumDef* node) override {
    // When we come in here with an example like:
    //   enum MyEnum : u8 {
    //     A = 1;
    //     B = 2;
    //   }
    //
    // and this function will make it look like this:
    //   Node               Annotation                    Variable
    //   ---------------------------------------------------------
    //   MyEnum             TypeRefTypeAnnotation(MyEnum) T0
    //   1                  u8                            T1
    //   2                  u8                            T1
    //
    // The EnumDef itself is annotated with a type ref to itself, while its
    // member values are annotated with EnumDef's annotation and any annotations
    // they have.
    VLOG(5) << "HandleEnumDef: " << node->ToString();

    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(
        node, "base_type",
        node->type_annotation() ? std::make_optional(node->type_annotation())
                                : std::nullopt));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, module_.Make<TypeRefTypeAnnotation>(
                  node->span(),
                  module_.Make<TypeRef>(
                      node->span(), TypeDefinition(const_cast<EnumDef*>(node))),
                  std::vector<ExprOrType>(), std::nullopt)));

    if (node->values().empty()) {
      if (!node->type_annotation()) {
        return TypeInferenceErrorStatus(
            *node->GetSpan(), nullptr,
            absl::Substitute("Enum `$0` has no type annotation and no value.",
                             node->ToString()),
            file_table_);
      }
    } else {
      // Enum values share a separate type variable for the underlying numeric
      // type.
      XLS_ASSIGN_OR_RETURN(
          const NameRef* value_type_variable,
          DefineTypeVariable(node->values()[0].value, "value"));
      absl::flat_hash_set<std::string> names;
      for (const EnumMember& value : node->values()) {
        // Check for duplicated value names.
        if (!names.emplace(value.name_def->identifier()).second) {
          return RedefinedNameErrorStatus(value.name_def->span(), node,
                                          value.name_def->identifier(),
                                          file_table_);
        }
        XLS_RETURN_IF_ERROR(
            table_.SetTypeVariable(value.value, value_type_variable));
      }
      if (node->type_annotation()) {
        table_.SetAnnotationFlag(node->type_annotation(),
                                 TypeInferenceFlag::kFormalMemberType);
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node->values()[0].value,
                                                     node->type_annotation()));
      }
    }

    return DefaultHandler(node);
  }

  absl::Status HandleFormatMacro(const FormatMacro* node) override {
    // The verbosity, if specified, has its own unification context.
    if (node->verbosity().has_value()) {
      XLS_RETURN_IF_ERROR(
          DefineAndSetTypeVariable(*node->verbosity(), "verbosity"));
    }

    // The number of actual args is determined by the format string.
    const int64_t arg_count = OperandsExpectedByFormat(node->format());
    if (arg_count != node->args().size()) {
      return ArgCountMismatchErrorStatus(
          node->span(),
          absl::StrFormat("%s macro expects %d argument(s) from format but has "
                          "%d argument(s)",
                          node->macro(), arg_count, node->args().size()),
          file_table_);
    }

    if (node->macro() == "assert_fmt!") {
      // Condition must be bool.
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node->condition().value(),
          CreateBoolAnnotation(module_, node->condition().value()->span())));
      XLS_RETURN_IF_ERROR(
          DefineAndSetTypeVariable(node->condition().value(), "assert_cond"));
    }

    // Each arg has an independent unification context.
    for (int i = 0; i < node->args().size(); i++) {
      XLS_RETURN_IF_ERROR(
          DefineAndSetTypeVariable(node->args()[i], absl::StrCat("arg", i)));
    }

    if (node->macro() == "assert_fmt!" || IsEmitMacro(*node)) {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, CreateUnitTupleAnnotation(module_, node->span())));
    } else {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, CreateTokenTypeAnnotation(module_, node->span())));
    }
    return DefaultHandler(node);
  }

  absl::Status HandleZeroOrOneMacro(const AstNode* node, ExprOrType type) {
    if (std::holds_alternative<Expr*>(type)) {
      Expr* expr = std::get<Expr*>(type);
      // The parser passes a `use`-bound type argument as a `NameRef`.
      if (expr->kind() == AstNodeKind::kNameRef) {
        const auto* name_ref = absl::down_cast<const NameRef*>(expr);
        if (std::holds_alternative<const NameDef*>(name_ref->name_def())) {
          AstNode* definer =
              std::get<const NameDef*>(name_ref->name_def())->definer();
          std::optional<const AstNode*> target =
              import_data_.ResolveUseImportedTarget(definer);
          if (target.has_value() &&
              IsOneOf<const TypeAlias, const EnumDef, const SumDef,
                      const StructDef>(*target)) {
            TypeAnnotation* annotation = module_.Make<TypeRefTypeAnnotation>(
                name_ref->span(),
                module_.Make<TypeRef>(
                    name_ref->span(),
                    TypeDefinition(absl::down_cast<UseTreeEntry*>(definer))),
                std::vector<ExprOrType>(), std::nullopt);
            XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, annotation));
            return annotation->Accept(this);
          }
        }
      }
      if (expr->kind() == AstNodeKind::kColonRef) {
        XLS_ASSIGN_OR_RETURN(const NameRef* expr_variable,
                             DefineTypeVariable(expr, "colon_ref_type_param"));
        XLS_RETURN_IF_ERROR(table_.SetTypeVariable(expr, expr_variable));
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
            node, module_.Make<TypeVariableTypeAnnotation>(expr_variable)));
        XLS_RETURN_IF_ERROR(expr->Accept(this));

        // The target must be a type or it's an invalid parametric to the macro.
        if (IsColonRefWithTypeTarget(table_, expr)) {
          XLS_ASSIGN_OR_RETURN(
              std::optional<SumRef> sum_ref,
              GetSumRef(absl::down_cast<const ColonRef*>(expr), import_data_));
          if (sum_ref.has_value() && node->kind() != AstNodeKind::kZeroMacro) {
            return TypeInferenceErrorStatus(
                *node->GetSpan(), nullptr,
                absl::Substitute("Cannot use `$0` with sum type `$1`.",
                                 node->ToString(), expr->ToString()),
                file_table_);
          }
          return absl::OkStatus();
        }
      }

      // An expr that isn't a type is not allowed.
      return TypeInferenceErrorStatus(
          *node->GetSpan(), nullptr,
          absl::Substitute("Expected a type argument in `$0`; saw `$1`, which "
                           "is not a type.",
                           node->ToString(), std::get<Expr*>(type)->ToString()),
          file_table_);
    }

    // If the "type" is not an expr, then it is the type annotation.
    const TypeAnnotation* annotation = std::get<TypeAnnotation*>(type);
    XLS_ASSIGN_OR_RETURN(std::optional<const SumDef*> sum_def,
                         GetSumDef(annotation, import_data_));
    if (sum_def.has_value() && node->kind() != AstNodeKind::kZeroMacro) {
      return TypeInferenceErrorStatusForAnnotation(
          annotation->span(), annotation,
          absl::Substitute("Cannot use `$0` with sum type `$1`.",
                           node->ToString(), annotation->ToString()),
          file_table_);
    }
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, annotation));
    return DefaultHandler(node);
  }

  absl::Status HandleZeroMacro(const ZeroMacro* node) override {
    VLOG(5) << "HandleZeroMacro: " << node->ToString();
    return HandleZeroOrOneMacro(node, node->type());
  }

  absl::Status HandleAllOnesMacro(const AllOnesMacro* node) override {
    VLOG(5) << "HandleAllOnesMacro: " << node->ToString();
    return HandleZeroOrOneMacro(node, node->type());
  }

  absl::Status HandleConstAssert(const ConstAssert* node) override {
    VLOG(5) << "HandleConstAssert: " << node->ToString();
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node->arg(), CreateBoolAnnotation(module_, node->span())));
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node->arg(), "assert_cond"));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, CreateUnitTupleAnnotation(module_, node->span())));
    return DefaultHandler(node);
  }

  absl::Status HandleLet(const Let* node) override {
    VLOG(5) << "HandleLet: " << node->ToString();
    XLS_ASSIGN_OR_RETURN(
        const NameRef* variable,
        DefineTypeVariable(node, "let",
                           node->type_annotation() == nullptr
                               ? std::nullopt
                               : std::make_optional(node->type_annotation())));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->rhs(), variable));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node, variable));
    XLS_RETURN_IF_ERROR(
        table_.SetTypeVariable(ToAstNode(node->pattern()), variable));
    if (node->type_annotation() != nullptr) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node, node->type_annotation()));
    }
    XLS_RETURN_IF_ERROR(DefaultHandler(node));
    return ValidateValueExpression(node->rhs());
  }

  absl::Status HandleTypeAlias(const TypeAlias* node) override {
    VLOG(5) << "HandleTypeAlias: " << node->ToString();

    if (node->parent() == nullptr ||
        node->parent()->kind() != AstNodeKind::kImpl ||
        !absl::down_cast<Impl*>(node->parent())->IsParametric()) {
      // For a "static" type alias, we don't need a type variable and can just
      // set the RHS annotation in the table.
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node, &node->type_annotation()));
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(&node->name_def(),
                                                   &node->type_annotation()));
    } else {
      // A type alias in a parametric impl may be "dynamic", with the RHS
      // depending on parametrics, so there needs to be a type variable that the
      // converter dynamically populates per parametric context.
      XLS_ASSIGN_OR_RETURN(const NameRef* variable,
                           DefineTypeVariable(node, "parametric_type_alias"));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(&node->name_def(), variable));
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node, variable));
    }

    return DefaultHandler(node);
  }

  absl::Status HandleQuickCheck(const QuickCheck* node) override {
    if (node->fn()->IsParametric()) {
      return TypeInferenceErrorStatus(
          node->fn()->span(), nullptr,
          "Quickchecking parametric functions is unsupported; see "
          "https://github.com/google/xls/issues/81",
          file_table_);
    }

    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node, CreateBoolAnnotation(module_, node->span())));
    XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(node, "quickcheck"));
    return DefaultHandler(node);
  }

 private:
  absl::Status HandleStructDefBaseInternal(const StructDefBase* node) {
    for (const StructMemberNode* member : node->members()) {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(member, member->type()));
    }
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
        node,
        CreateStructOrProcAnnotation(module_, const_cast<StructDefBase*>(node),
                                     {}, std::nullopt)));

    return DefaultHandler(node);
  }

  absl::StatusOr<TypeAnnotation*> CreateSumAnnotationFromRef(SumRef ref) {
    // A SumRef borrows its application arguments. A generated annotation
    // adopts its children, so copy those arguments and their inference data
    // without reparenting the original source nodes or copying declarations.
    for (ExprOrType& argument : ref.parametrics) {
      XLS_ASSIGN_OR_RETURN(
          AstNode * clone,
          table_.Clone(ToAstNode(argument), &PreserveTypeDefinitionsReplacer,
                       &module_));
      argument = ToExprOrType(clone);
    }
    return CreateSumAnnotation(module_, ref);
  }

  // Checks whether each supplied parametric argument is a type or a value
  // as required by its binding. Records the expected type of each value in
  // the inference table. Rejects extra arguments and leaves omitted ones for
  // instantiation. For `<N: u32, V: uN[N]>`, supplying 8 for `N` constrains the
  // argument for `V` to `u8`.
  absl::Status BindTypeParametricArguments(
      const Span& span, const std::vector<ParametricBinding*>& bindings,
      const std::vector<ExprOrType>& arguments) {
    if (arguments.size() > bindings.size()) {
      return ArgCountMismatchErrorStatus(
          span,
          absl::Substitute(
              "Too many parametric values supplied; limit: $0 given: $1",
              bindings.size(), arguments.size()),
          file_table_);
    }
    absl::flat_hash_map<const NameDef*, ExprOrType> prior_arguments;
    for (int64_t i = 0; i < arguments.size(); ++i) {
      if (std::holds_alternative<Expr*>(arguments[i])) {
        const Expr* actual_expr = std::get<Expr*>(arguments[i]);
        XLS_RETURN_IF_ERROR(
            DefineAndSetTypeVariable(actual_expr, "actual_expr"));
        // Imported types and enum/constant values have the same parsed
        // ColonRef shape. Populate their target before checking argument
        // kind.
        if (actual_expr->kind() == AstNodeKind::kColonRef) {
          XLS_RETURN_IF_ERROR(actual_expr->Accept(this));
        }
      }
      const ParametricBinding* binding = bindings[i];
      XLS_ASSIGN_OR_RETURN(ExprOrType argument,
                           ResolveParametricArgument(*binding, arguments[i],
                                                     table_, file_table_));
      if (std::holds_alternative<Expr*>(argument)) {
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* binding_type,
            SubstituteTypeParametrics(binding->type_annotation(),
                                      prior_arguments, table_,
                                      /*real_self_type=*/std::nullopt,
                                      /*clone_if_no_parametrics=*/false));
        XLS_RETURN_IF_ERROR(binding_type->Accept(this));
        XLS_RETURN_IF_ERROR(
            table_.SetTypeAnnotation(std::get<Expr*>(argument), binding_type));
      }
      prior_arguments.emplace(binding->name_def(), argument);
    }
    return absl::OkStatus();
  }

  absl::Status SetSumConstructorType(const ColonRef* node,
                                     const SumConstructorRef& ref) {
    XLS_RETURN_IF_ERROR(BindTypeParametricArguments(
        node->span(), ref.sum_ref.def->parametric_bindings(),
        ref.sum_ref.parametrics));
    for (ExprOrType argument : ref.sum_ref.parametrics) {
      XLS_RETURN_IF_ERROR(ToAstNode(argument)->Accept(this));
    }
    table_.SetColonRefTarget(node, ref.variant);
    if (!ref.variant->is_unit() &&
        !IsSupportedNonUnitSumConstructorContext(node)) {
      return TypeInferenceErrorStatus(
          node->span(), nullptr,
          absl::Substitute(
              "Non-unit constructor `$0` cannot be used as a value; invoke it "
              "instead.",
              node->ToString()),
          file_table_);
    }
    return absl::OkStatus();
  }

  // Returns whether `node`, a reference to a sum constructor requiring a
  // payload, occurs in a supported context: as a callee, in a named constructor
  // or payload pattern (possibly wrapped in type annotations), or during an
  // explicit visit to a constructor reference. Does not validate the payload.
  //
  // For example, given `enum MaybeU32 { None, Some(u32) }`,
  // `MaybeU32::Some(u32:7)` is valid, but `let make = MaybeU32::Some;` is not
  // because the constructor itself is not a first-class value.
  bool IsSupportedNonUnitSumConstructorContext(const ColonRef* node) const {
    if (allow_non_unit_sum_constructor_depth_ > 0) {
      return true;
    }
    for (const AstNode* current = node->parent(); current != nullptr;
         current = current->parent()) {
      switch (current->kind()) {
        case AstNodeKind::kInvocation:
          return absl::down_cast<const Invocation*>(current)->callee() == node;
        case AstNodeKind::kSumVariantPayloadPattern:
        case AstNodeKind::kStructInstance:
        case AstNodeKind::kSplatStructInstance:
          return true;
        case AstNodeKind::kTypeRef:
          continue;
        case AstNodeKind::kTypeAnnotation:
          if (absl::down_cast<const TypeAnnotation*>(current)
                  ->IsAnnotation<TypeRefTypeAnnotation>()) {
            continue;
          }
          return false;
        default:
          return false;
      }
    }
    return false;
  }

  // Check value operands after population resolves imported ColonRef targets,
  // before an enclosing expression can forward a type as a value.
  absl::Status ValidateValueExpression(const Expr* value) {
    if (IsColonRefWithTypeTarget(table_, value)) {
      return TypeInferenceErrorStatus(
          value->span(), nullptr, "Cannot use a type as a value.", file_table_);
    }
    return absl::OkStatus();
  }

  // Rejects a sum payload if the inference table identifies its qualified
  // name as a type. Requires a non-null `value` that the visitor has already
  // processed. Unresolved names pass this check. For an imported enum `Tag`
  // with member `A`, `m::Tag` fails this check and `m::Tag::A` passes.
  absl::Status ValidateSumPayloadValue(const Expr* value) {
    if (IsColonRefWithTypeTarget(table_, value)) {
      return TypeInferenceErrorStatus(
          value->span(), nullptr,
          "Cannot pass a type as a sum constructor payload.", file_table_);
    }
    return absl::OkStatus();
  }

  // Binds named initializers to declared fields and returns the binding. Reuses
  // a cached binding without revalidating it. Otherwise, rejects unknown or
  // duplicate names and missing required fields. For example, in
  // `E::V { y: b, x: a }`, `x` has source index 1 even if declared first.
  //
  // Args:
  //   expression: Non-null constructor expression.
  //   declaration: Struct, proc or sum variant that declares the fields.
  //   fields: Fields in declaration order.
  //   actual_members: Names and initializers in source order.
  //   aggregate_name: Name used in error messages.
  //   is_struct: Selects struct or constructor error messages.
  //   requires_all_members: Whether omitted fields are errors.
  //   allow_default_io_members: Whether built-in I/O objects and arrays of
  //     them are exempt from that requirement.
  absl::StatusOr<const BoundConstruction*> BindNamedConstruction(
      const Expr* expression, AggregateDeclaration declaration,
      const NamedFields& fields,
      absl::Span<const std::pair<std::string, Expr*>> actual_members,
      std::string_view aggregate_name, bool is_struct,
      bool requires_all_members, bool allow_default_io_members = false) {
    if (std::optional<const BoundConstruction*> existing =
            table_.GetBoundConstruction(expression);
        existing.has_value()) {
      return *existing;
    }
    XLS_ASSIGN_OR_RETURN(NamedFieldCorrespondence correspondence,
                         ValidateAndBindNamedMembers(
                             expression->span(), actual_members, fields,
                             aggregate_name, is_struct, requires_all_members,
                             file_table_, allow_default_io_members));
    return table_.RegisterBoundConstruction(
        BoundConstruction(expression, declaration, std::move(correspondence)));
  }

  // Constrains each named payload initializer to its declared field's type
  // in the inference table. Requires `construction` to bind `actual_members`
  // to `fields` and the table to have a type variable for the constructor
  // expression. Visits initializers in source order and rejects qualified
  // names the table identifies as types. For fields `x: u8, y: u16`,
  // `E::V { y: b, x: a }` constrains `b` to `u16` and `a` to `u8`.
  absl::Status PopulateNamedMembers(
      const BoundConstruction& construction, const NamedFields& fields,
      absl::Span<const std::pair<std::string, Expr*>> actual_members) {
    std::vector<const TypeAnnotation*> member_types(actual_members.size());
    const TypeAnnotation* aggregate_type =
        module_.Make<TypeVariableTypeAnnotation>(
            *table_.GetTypeVariable(construction.expression()));
    for (int64_t i = 0; i < fields.size(); ++i) {
      if (std::optional<int64_t> source_index = construction.GetSourceIndex(i);
          source_index.has_value()) {
        const TypeAnnotation* member_type =
            module_.Make<DeclaredMemberTypeAnnotation>(
                fields.members()[i]->name_def()->span(), aggregate_type,
                construction.declaration(), i);
        table_.SetAnnotationFlag(member_type,
                                 TypeInferenceFlag::kFormalMemberType);
        member_types[*source_index] = member_type;
      }
    }
    for (int64_t i = 0; i < actual_members.size(); ++i) {
      const Expr* member = actual_members[i].second;
      XLS_RETURN_IF_ERROR(PopulateMemberValue(member, member_types[i]));
      XLS_RETURN_IF_ERROR(ValidateSumPayloadValue(member));
    }
    return absl::OkStatus();
  }

  // Both struct fields and named sum payloads constrain the original value
  // expression before visiting it. Their declaration preparation and value
  // diagnostics remain with the respective callers.
  absl::Status PopulateMemberValue(const Expr* value,
                                   const TypeAnnotation* member_type) {
    XLS_RETURN_IF_ERROR(
        DefineAndSetTypeVariable(value, "actual_member", member_type));
    XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(value, member_type));
    return value->Accept(this);
  }

  // Helper that creates an internal type variable for a `ConstantDef`, `Param`,
  // or similar type of node that contains a `NameDef` and optional
  // `TypeAnnotation`.
  template <typename T>
  absl::StatusOr<const NameRef*> DefineTypeVariableForVariableOrConstant(
      const T* node) {
    XLS_ASSIGN_OR_RETURN(
        const NameRef* variable,
        DefineTypeVariable(node, "var",
                           node->type_annotation() == nullptr
                               ? std::nullopt
                               : std::make_optional(node->type_annotation())));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node, variable));
    XLS_RETURN_IF_ERROR(table_.SetTypeVariable(node->name_def(), variable));
    if (node->type_annotation() != nullptr) {
      XLS_RETURN_IF_ERROR(
          table_.SetTypeAnnotation(node->name_def(), node->type_annotation()));
    }
    return variable;
  }

  // Defines an inference variable of `kType` kind, with a name that includes
  // the given `name_piece` as well as boilerplate such as the span and module
  // name.
  absl::StatusOr<const NameRef*> DefineTypeVariable(
      const AstNode* definer, std::string_view name_piece,
      std::optional<const TypeAnnotation*> declaration_annotation =
          std::nullopt) {
    return DefineInternalTypeVariable(definer, name_piece,
                                      declaration_annotation, table_,
                                      file_table_, module_.name());
  }

  // Defines a type variable using `DefineTypeVariable` and also sets it in the
  // table as the variable for `definer`.
  absl::Status DefineAndSetTypeVariable(
      const AstNode* definer, std::string_view name_piece,
      std::optional<const TypeAnnotation*> declaration_annotation =
          std::nullopt) {
    XLS_ASSIGN_OR_RETURN(
        const NameRef* variable,
        DefineTypeVariable(definer, name_piece, declaration_annotation));
    return table_.SetTypeVariable(definer, variable);
  }

  absl::Status SetCrossModuleTypeAnnotation(const AstNode* node,
                                            const AstNode* external_reference) {
    std::optional<const NameRef*> type_var =
        table_.GetTypeVariable(external_reference);
    // In parametric cases, we may not have a type variable for the member.
    if (type_var.has_value()) {
      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, module_.Make<TypeVariableTypeAnnotation>(*type_var)));
    } else {
      std::optional<const TypeAnnotation*> annotation =
          table_.GetTypeAnnotation(external_reference);
      if (annotation.has_value()) {
        XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(node, *annotation));
      }
    }
    return absl::OkStatus();
  }

  // Propagates the type from the def for `ref`, to `ref` itself in the
  // inference table. This may result in a `TypeAnnotation` being added to the
  // table, but never a variable. If the type of the def is governed by a
  // variable, then `ref` will get a `TypeVariableTypeAnnotation`. This allows
  // the caller to assign a variable to `ref` which unifies it with its
  // context, while also carrying the type information over from its def.
  template <typename T>
  absl::Status PropagateDefToRef(const T* ref) {
    const AstNode* def;
    if constexpr (is_variant<decltype(ref->name_def())>::value) {
      def = ToAstNode(ref->name_def());
    } else {
      def = ref->name_def();
    }
    return PropagateDefToRef(def, ref);
  }

  absl::Status PropagateDefToRef(const AstNode* def, const AstNode* ref) {
    std::optional<const NameRef*> variable = table_.GetTypeVariable(def);
    if (variable.has_value()) {
      return table_.SetTypeAnnotation(
          ref, module_.Make<TypeVariableTypeAnnotation>(*variable));
    }
    std::optional<const TypeAnnotation*> annotation =
        table_.GetTypeAnnotation(def);
    if (annotation.has_value()) {
      return table_.SetTypeAnnotation(ref, *annotation);
    }
    return absl::OkStatus();
  }

  // Gets the explicit type annotation (expected to be of type `T` if it is
  // direct) for a node by querying the type variable that it shares with a
  // declaration, if any. This must be done before imposing any synthetic type
  // annotation on the value.
  template <typename T>
  absl::StatusOr<std::optional<const TypeAnnotation*>>
  GetDeclarationTypeAnnotation(const AstNode* node) {
    std::optional<const NameRef*> type_variable = table_.GetTypeVariable(node);
    if (!type_variable.has_value()) {
      return std::nullopt;
    }
    XLS_ASSIGN_OR_RETURN(std::optional<const TypeAnnotation*> annotation,
                         table_.GetDeclarationTypeAnnotation(*type_variable));
    // Constraining the annotation type here improves error messages in
    // situations where there is a type mismatch for an entire array/tuple.
    // We allow indirect member/element annotations through at this point,
    // because we can't yet prove whether they amount to something expected.
    if (annotation.has_value()) {
      if ((*annotation)->IsAnnotation<T>() ||
          (*annotation)->IsAnnotation<MemberTypeAnnotation>() ||
          (*annotation)->IsAnnotation<DeclaredMemberTypeAnnotation>() ||
          (*annotation)->IsAnnotation<ElementTypeAnnotation>() ||
          (*annotation)->IsAnnotation<ParamTypeAnnotation>()) {
        return annotation;
      }
      VLOG(5) << "Declaration type is unsupported kind: "
              << (*annotation)->ToString() << " for " << node->ToString();
    }
    return std::nullopt;
  }

  // Helper function that does all common logic for either a `StructInstance` or
  // `SplatStructInstance` node.
  absl::Status HandleStructInstanceInternal(const StructInstanceBase* node,
                                            std::optional<Expr*> source) {
    // Resolve the declaration before binding names. A generic type parameter
    // remains unresolved here and binds in its eventual invocation context.
    ++allow_non_unit_sum_constructor_depth_;
    absl::Status struct_ref_status = node->struct_ref()->Accept(this);
    --allow_non_unit_sum_constructor_depth_;
    XLS_RETURN_IF_ERROR(struct_ref_status);
    const NameRef* type_variable = *table_.GetTypeVariable(node);
    if (source.has_value()) {
      XLS_RETURN_IF_ERROR(table_.SetTypeVariable(*source, type_variable));
    }
    XLS_ASSIGN_OR_RETURN(
        std::optional<StructOrProcRef> struct_or_proc_ref,
        GetStructOrProcRef(node->struct_ref(), import_data_, true));
    if (!struct_or_proc_ref.has_value()) {
      return TypeInferenceErrorStatusForAnnotation(
          node->span(), node->struct_ref(),
          absl::Substitute(
              "Attempted to instantiate non-struct type `$0` as a struct.",
              node->struct_ref()->ToString()),
          file_table_);
    }

    absl::flat_hash_map<std::string, const StructMemberNode*> formal_member_map;
    bool is_generic = false;
    bool allow_missing_members = false;
    if (struct_or_proc_ref->is_generic) {
      // If the struct ref is a `GenericTypeAnnotation`, then we are
      // instantiating a struct that is typed as a generic parametric. In this
      // case, we don't try to resolve the struct def and we just create
      // annotations based on the instantiation members.
      is_generic = true;
    } else {
      const StructDefBase* struct_def = struct_or_proc_ref->def;

      XLS_RETURN_IF_ERROR(table_.SetTypeAnnotation(
          node, CreateStructOrProcAnnotation(
                    module_, const_cast<StructDefBase*>(struct_def),
                    struct_or_proc_ref->parametrics, node)));
      const StructDef* concrete_struct_def =
          dynamic_cast<const StructDef*>(struct_def);
      allow_missing_members =
          in_domains_arg_ || (concrete_struct_def != nullptr &&
                              concrete_struct_def->is_domain_struct());
      XLS_RETURN_IF_ERROR(
          ValidateAndBindNamedMembers(
              node->span(), node->members(), struct_def->named_fields(),
              struct_def->identifier(),
              /*is_struct=*/true,
              !allow_missing_members && node->requires_all_members(),
              file_table_, /*allow_default_io_members=*/struct_def->kind() ==
                               AstNodeKind::kProcDef)
              .status());
      formal_member_map.reserve(struct_def->members().size());
      for (const StructMemberNode* formal_member : struct_def->members()) {
        formal_member_map.emplace(formal_member->name(), formal_member);
      }
    }

    const TypeAnnotation* struct_variable_type =
        module_.Make<TypeVariableTypeAnnotation>(type_variable);
    for (const auto& [name, actual_member] : node->members()) {
      if (allow_missing_members) {
        // In a domains argument (or domain struct), the actual member
        // expression represents a domain (e.g. `u32:0..10` which has type
        // `u32[10]`) rather than a value of the member's type (`u32`). We
        // typecheck it without constraining it to the formal member type to
        // avoid type mismatch errors.
        XLS_RETURN_IF_ERROR(
            DefineAndSetTypeVariable(actual_member, "actual_member_domain"));
        XLS_RETURN_IF_ERROR(actual_member->Accept(this));
      } else {
        const TypeAnnotation* member_type = nullptr;
        if (is_generic) {
          // For generic types, construct the member type based on the actual
          // member.
          member_type = module_.Make<MemberTypeAnnotation>(
              actual_member->span(), struct_variable_type, name,
              /*use_wrapped_type_if_proc_state=*/false);
        } else {
          const StructMemberNode* formal_member = formal_member_map.at(name);
          // In the context of instance initialization only, we require the RHS
          // of proc state assignment to be T rather than State<T>.
          member_type = module_.Make<MemberTypeAnnotation>(
              formal_member->name_def()->span(), struct_variable_type,
              formal_member->name(),
              /*use_wrapped_type_if_proc_state=*/false);

          table_.SetAnnotationFlag(member_type,
                                   TypeInferenceFlag::kFormalMemberType);
        }
        XLS_RETURN_IF_ERROR(DefineAndSetTypeVariable(
            actual_member, "actual_member", member_type));
        XLS_RETURN_IF_ERROR(
            table_.SetTypeAnnotation(actual_member, member_type));
        XLS_RETURN_IF_ERROR(actual_member->Accept(this));
        XLS_RETURN_IF_ERROR(ValidateValueExpression(actual_member));
      }
    }
    return absl::OkStatus();
  }

  Module& module_;
  InferenceTable& table_;
  const FileTable& file_table_;
  ImportData& import_data_;
  TypecheckModuleFn typecheck_imported_module_;
  int allow_non_unit_sum_constructor_depth_ = 0;
  bool handle_proc_functions_ = false;
  bool in_domains_arg_ = false;
  bool in_test_fn_ = false;
  bool in_parametric_fn_ = false;
};

}  // namespace

std::unique_ptr<PopulateTableVisitor> CreatePopulateTableVisitor(
    Module* module, InferenceTable* table, ImportData* import_data,
    TypecheckModuleFn typecheck_imported_module) {
  return std::make_unique<PopulateInferenceTableVisitor>(
      *module, *table, *import_data, std::move(typecheck_imported_module));
}

}  // namespace xls::dslx
