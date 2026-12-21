// Copyright 2026 The XLS Authors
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

#include "xls/dslx/type_system_v2/parametric_clone_utils.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/substitute.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/type_system_v2/evaluator.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/inference_table_utils.h"
#include "xls/dslx/type_system_v2/parametric_type_annotation_utils.h"
#include "xls/dslx/type_system_v2/populate_table_visitor.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"

namespace xls::dslx {

absl::StatusOr<ExprOrType> CloneParametricExprOrType(
    ExprOrType original,
    std::optional<const ParametricContext*> parametric_context,
    const absl::flat_hash_map<const NameDef*, ExprOrType>& resolved_parametrics,
    Module& caller_module, InferenceTable& table, ImportData& import_data,
    const FileTable& file_table, Evaluator& evaluator) {
  CloneReplacer replace_names =
      NameRefMapper(table, resolved_parametrics, &caller_module,
                    /*add_parametric_binding_type_annotation=*/false);
  auto replace =
      [&](const AstNode* node, Module* target_module,
          const absl::flat_hash_map<const AstNode*, AstNode*>& old_to_new)
      -> absl::StatusOr<std::optional<AstNode*>> {
    std::optional<AstNode*> replacement;
    if (node->kind() == AstNodeKind::kColonRef) {
      const auto* colon_ref = absl::down_cast<const ColonRef*>(node);
      XLS_ASSIGN_OR_RETURN(
          std::optional<const TypeVariableTypeAnnotation*> subject,
          GetTypeVariableTypeAnnotationForSubject(colon_ref, import_data));
      if (subject.has_value()) {
        XLS_ASSIGN_OR_RETURN(
            const TypeAnnotation* concrete_subject,
            GetParametricFreeType(*subject, resolved_parametrics, table,
                                  import_data));
        absl::StatusOr<SignednessAndBitCountResult> bits =
            GetSignednessAndBitCount(concrete_subject);
        if (bits.ok()) {
          XLS_ASSIGN_OR_RETURN(bool is_signed,
                               evaluator.EvaluateBoolOrExpr(parametric_context,
                                                            bits->signedness));
          XLS_ASSIGN_OR_RETURN(
              uint32_t bit_count,
              evaluator.EvaluateU32OrExpr(parametric_context, bits->bit_count));
          XLS_ASSIGN_OR_RETURN(
              InterpValueWithTypeAnnotation member,
              GetBuiltinMember(*target_module, is_signed, bit_count,
                               colon_ref->attr(), colon_ref->span(),
                               concrete_subject->ToString(), file_table));
          // ColonRef cannot hold a builtin/array annotation as its subject.
          // Replace the whole member reference before cloning that subject.
          replacement = target_module->Make<Number>(
              colon_ref->span(), member.value.ToString(/*humanize=*/true),
              NumberKind::kOther,
              const_cast<TypeAnnotation*>(member.type_annotation));
        } else if (!concrete_subject->IsAnnotation<TypeRefTypeAnnotation>() &&
                   !concrete_subject
                        ->IsAnnotation<TypeVariableTypeAnnotation>() &&
                   !concrete_subject->IsAnnotation<SelfTypeAnnotation>()) {
          return TypeInferenceErrorStatusForAnnotation(
              colon_ref->span(), concrete_subject,
              absl::Substitute("Type `$0` has no member `$1`.",
                               concrete_subject->ToString(), colon_ref->attr()),
              file_table);
        }
      }
    } else if (node->kind() == AstNodeKind::kTypeAnnotation &&
               absl::down_cast<const TypeAnnotation*>(node)
                   ->IsAnnotation<TypeVariableTypeAnnotation>()) {
      const auto* type_variable =
          absl::down_cast<const TypeVariableTypeAnnotation*>(node);
      // TVTAs hide their NameRefs from ordinary child traversal. Replace the
      // whole annotation; all other annotations traverse the same replacer,
      // including any member references inside dimensions or parametrics.
      XLS_ASSIGN_OR_RETURN(
          const TypeAnnotation* concrete_type,
          GetParametricFreeType(type_variable, resolved_parametrics, table,
                                import_data));
      replacement = const_cast<TypeAnnotation*>(concrete_type);
    } else {
      XLS_ASSIGN_OR_RETURN(replacement,
                           replace_names(node, target_module, old_to_new));
    }
    if (replacement.has_value()) {
      // NameRefMapper can copy NodeData, and substituted annotations may
      // still belong to the declaration's module. A raw clone gives both
      // replacements fresh constraints in the current module.
      XLS_ASSIGN_OR_RETURN(
          (absl::flat_hash_map<const AstNode*, AstNode*> clones),
          CloneAstAndGetAllPairs(*replacement, target_module,
                                 &PreserveTypeDefinitionsReplacer));
      return clones.at(*replacement);
    }
    return PreserveTypeDefinitionsReplacer(node, target_module, old_to_new);
  };

  const AstNode* original_node = ToAstNode(original);
  XLS_ASSIGN_OR_RETURN((absl::flat_hash_map<const AstNode*, AstNode*> clones),
                       CloneAstAndGetAllPairs(original_node, &caller_module,
                                              std::move(replace)));
  AstNode* result = clones.at(original_node);
  // Retain the root's ancestry for evaluation warnings.
  result->SetParentNonLexical(original_node->parent());
  return ToExprOrType(result);
}

absl::StatusOr<std::vector<Expr*>> CloneAndPopulateParametricSumDiscriminants(
    const SumDef& sum_def,
    std::optional<const ParametricContext*> parametric_context,
    const absl::flat_hash_map<const NameDef*, ExprOrType>& resolved_parametrics,
    Module& caller_module, InferenceTable& table, ImportData& import_data,
    const FileTable& file_table, Evaluator& evaluator) {
  std::vector<Expr*> discriminants;
  discriminants.reserve(sum_def.variants().size());
  for (const SumVariant* variant : sum_def.variants()) {
    XLS_RET_CHECK(variant->discriminant().has_value());
    XLS_ASSIGN_OR_RETURN(
        ExprOrType cloned,
        CloneParametricExprOrType(*variant->discriminant(), parametric_context,
                                  resolved_parametrics, caller_module, table,
                                  import_data, file_table, evaluator));
    discriminants.push_back(std::get<Expr*>(cloned));
  }

  XLS_ASSIGN_OR_RETURN(const NameRef* discriminant_type_variable,
                       table.DefineInternalVariable(
                           InferenceVariableKind::kType, discriminants.front(),
                           "instantiated_sum_discriminant"));
  for (Expr* discriminant : discriminants) {
    XLS_RETURN_IF_ERROR(
        table.SetTypeVariable(discriminant, discriminant_type_variable));
  }
  std::unique_ptr<PopulateTableVisitor> visitor =
      CreatePopulateTableVisitor(&caller_module, &table, &import_data,
                                 /*typecheck_imported_module=*/nullptr);
  if (sum_def.tag_type_annotation() != nullptr) {
    XLS_ASSIGN_OR_RETURN(ExprOrType cloned,
                         CloneParametricExprOrType(
                             sum_def.tag_type_annotation(), parametric_context,
                             resolved_parametrics, caller_module, table,
                             import_data, file_table, evaluator));
    const auto* tag_type = std::get<TypeAnnotation*>(cloned);
    table.SetAnnotationFlag(tag_type, TypeInferenceFlag::kFormalMemberType);
    XLS_RETURN_IF_ERROR(
        table.SetTypeAnnotation(discriminants.front(), tag_type));
    XLS_RETURN_IF_ERROR(visitor->PopulateFromTypeAnnotation(tag_type));
  }
  // As in HandleSumDef, every discriminant contributes to one type variable.
  // Populate all of them before conversion can resolve that variable.
  for (Expr* discriminant : discriminants) {
    XLS_RETURN_IF_ERROR(visitor->PopulateFromExpr(discriminant));
  }
  return discriminants;
}

}  // namespace xls::dslx
