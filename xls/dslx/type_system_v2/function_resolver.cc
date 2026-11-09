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

// The result of resolving the target of a function call. If the `target_object`
// is specified, then it is an instance method being invoked on `target_object`.
// Otherwise, it is a static function which may or may not be a member.

#include "xls/dslx/type_system_v2/function_resolver.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/substitute.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/import_utils.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/inference_table_converter.h"
#include "xls/dslx/type_system_v2/inference_table_utils.h"
#include "xls/dslx/type_system_v2/parametric_struct_instantiator.h"
#include "xls/dslx/type_system_v2/populate_table_visitor.h"
#include "xls/dslx/type_system_v2/trait_deriver.h"
#include "xls/dslx/type_system_v2/type_annotation_resolver.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"

namespace xls::dslx {
namespace {

class FunctionResolverImpl : public FunctionResolver {
 public:
  FunctionResolverImpl(
      Module& module, ImportData& import_data, InferenceTable& table,
      InferenceTableConverter& converter,
      TypeAnnotationResolver& type_annotation_resolver,
      ParametricStructInstantiator& parametric_struct_instantiator)
      : module_(module),
        file_table_(*module.file_table()),
        import_data_(import_data),
        table_(table),
        converter_(converter),
        type_annotation_resolver_(type_annotation_resolver),
        parametric_struct_instantiator_(parametric_struct_instantiator) {}

  absl::StatusOr<const FunctionAndTargetObject> ResolveFunction(
      const Expr* callee, std::optional<const Function*> caller_function,
      std::optional<const ParametricContext*> caller_context) override {
    if (callee->kind() == AstNodeKind::kFunctionRef) {
      const auto* function_ref = absl::down_cast<const FunctionRef*>(callee);
      return ResolveFunction(function_ref->callee(), caller_function,
                             caller_context);
    }

    const AstNode* function_node = nullptr;
    std::optional<Expr*> target_object;
    std::optional<const TypeAnnotation*> target_object_type;
    std::optional<const ParametricContext*> target_struct_context =
        caller_context.has_value() && (*caller_context)->is_struct()
            ? caller_context
            : std::nullopt;

    if (callee->kind() == AstNodeKind::kColonRef) {
      const auto* colon_ref = absl::down_cast<const ColonRef*>(callee);
      std::optional<const AstNode*> target =
          table_.GetColonRefTarget(colon_ref);

      XLS_ASSIGN_OR_RETURN(
          std::optional<ColonRef*> direct_colon_ref,
          ConvertGenericColonRefToDirect(table_, import_data_, caller_context,
                                         colon_ref));
      if (direct_colon_ref.has_value()) {
        // It's a ColonRef to a generic type, like `T::some_static_method()`. We
        // need to resolve T in order to determine what the actual method is.
        const ColonRef::Subject subject = (*direct_colon_ref)->subject();
        if (const auto* type = std::get_if<TypeRefTypeAnnotation*>(&subject)) {
          XLS_ASSIGN_OR_RETURN(std::optional<SumRef> sum_ref,
                               GetSumRef(*type, import_data_));
          if (sum_ref.has_value() &&
              sum_ref->def->GetVariant(colon_ref->attr()).has_value()) {
            return UnsupportedGenericSumConstructorError(*colon_ref,
                                                         file_table_);
          }
        }
        colon_ref = *direct_colon_ref;
        auto populate_visitor = CreatePopulateTableVisitor(
            colon_ref->owner(), &table_, &import_data_,
            [](std::unique_ptr<Module>, std::filesystem::path)
                -> absl::StatusOr<std::unique_ptr<ModuleInfo>> {
              XLS_RET_CHECK_FAIL()
                  << "Typecheck for an import should not be triggered while "
                     "populating a replaced ColonRef.";
            });
        XLS_RETURN_IF_ERROR(populate_visitor->PopulateFromColonRef(colon_ref));
        target = table_.GetColonRefTarget(colon_ref);
      }
      if (!target.has_value()) {
        XLS_ASSIGN_OR_RETURN(target, converter_.ResolveColonRefTarget(
                                         colon_ref, caller_context));
      }

      XLS_ASSIGN_OR_RETURN(
          std::optional<StructOrProcRef> struct_or_proc_ref,
          GetStructOrProcRefForSubject(colon_ref, import_data_));
      if (struct_or_proc_ref.has_value() &&
          struct_or_proc_ref->def->IsParametric()) {
        XLS_ASSIGN_OR_RETURN(
            target_struct_context,
            parametric_struct_instantiator_.GetOrCreateParametricStructContext(
                caller_context, *struct_or_proc_ref, callee));
        target_object_type = (*target_struct_context)->self_type();
      }

      if (target.has_value()) {
        function_node = *target;
        // Derived functions are converted as parametric, so a static call on a
        // non-parametric struct, e.g. `Foo::default()`, needs `Self` here.
        if (struct_or_proc_ref.has_value() && !target_object_type.has_value() &&
            (*target)->kind() == AstNodeKind::kFunction &&
            absl::down_cast<const Function*>(*target)->IsCompilerDerived()) {
          target_object_type =
              CreateStructOrProcAnnotation(module_, *struct_or_proc_ref);
        }
      }
    } else if (callee->kind() == AstNodeKind::kNameRef) {
      // Either a local function or a built-in function call.
      const auto* name_ref = absl::down_cast<const NameRef*>(callee);
      if (std::holds_alternative<const NameDef*>(name_ref->name_def())) {
        const NameDef* def = std::get<const NameDef*>(name_ref->name_def());
        function_node = def->definer();
        if (std::optional<const AstNode*> resolved =
                import_data_.ResolveUseImportedTarget(function_node)) {
          function_node = *resolved;
        }
      } else if (std::holds_alternative<BuiltinNameDef*>(
                     name_ref->name_def())) {
        const Module* module = &module_;
        if (module->name() != kBuiltinStubsModuleName) {
          XLS_ASSIGN_OR_RETURN(module, import_data_.GetBuiltinStubsModule());
        }
        // Look it up in our module
        BuiltinNameDef* def = std::get<BuiltinNameDef*>(name_ref->name_def());
        auto fn_name = def->identifier();
        std::optional<Function*> builtin_fn = module->GetFunction(fn_name);
        if (builtin_fn.has_value()) {
          function_node = *builtin_fn;
        } else {
          return TypeInferenceErrorStatus(
              name_ref->span(), nullptr,
              absl::Substitute("Cannot find built-in method `$0`", fn_name),
              file_table_);
        }
      }
    } else if (callee->kind() == AstNodeKind::kAttr) {
      const auto* attr = absl::down_cast<const Attr*>(callee);

      // Disallow the form `module.fn()`. If they really want to do that, it
      // should be `module::fn()`.
      if (attr->lhs()->kind() == AstNodeKind::kNameRef &&
          IsImportedModuleReference(absl::down_cast<NameRef*>(attr->lhs()))) {
        return TypeInferenceErrorStatus(
            attr->span(), nullptr,
            "An invocation callee must be a function, with a possible scope.",
            file_table_);
      }

      XLS_RETURN_IF_ERROR(converter_.ConvertSubtree(
          attr->lhs(), caller_function, caller_context));
      target_object = attr->lhs();
      XLS_ASSIGN_OR_RETURN(
          target_object_type,
          type_annotation_resolver_.ResolveAndUnifyTypeAnnotationsForNode(
              caller_context, *target_object));
      XLS_ASSIGN_OR_RETURN(
          std::optional<StructOrProcRef> struct_or_proc_ref,
          GetStructOrProcRef(*target_object_type, import_data_));
      if (!struct_or_proc_ref.has_value()) {
        return TypeInferenceErrorStatus(
            attr->span(), nullptr,
            absl::Substitute(
                "Cannot invoke method `$0` on non-struct type `$1`",
                attr->attr(), (*target_object_type)->ToString()),
            file_table_);
      }
      if (struct_or_proc_ref->def->IsParametric()) {
        XLS_ASSIGN_OR_RETURN(
            target_struct_context,
            parametric_struct_instantiator_.GetOrCreateParametricStructContext(
                caller_context, *struct_or_proc_ref, callee));
      }

      // The function may be in a derived trait.
      std::string function_name(attr->attr());
      XLS_ASSIGN_OR_RETURN(TypeInfo * ti,
                           converter_.GetTypeInfo(caller_context));
      std::optional<Type*> struct_type = ti->GetItem(*target_object);
      XLS_RET_CHECK(struct_type.has_value());
      XLS_RET_CHECK((*struct_type)->IsStruct() || (*struct_type)->IsProc());
      StructDefBase* struct_or_proc_def =
          const_cast<StructDefBase*>(struct_or_proc_ref->def);

      XLS_ASSIGN_OR_RETURN(
          InferenceTableConverter * struct_def_owner_converter,
          import_data_.GetInferenceTableConverter(struct_or_proc_def->owner()));
      XLS_ASSIGN_OR_RETURN(std::optional<Function*> trait_function,
                           struct_def_owner_converter->GetTraitFunction(
                               *struct_or_proc_def,
                               *absl::down_cast<StructTypeBase*>(*struct_type),
                               target_struct_context, function_name));
      if (trait_function.has_value()) {
        function_node = *trait_function;
      }

      // Non-trait impl function case.
      if (function_node == nullptr) {
        std::optional<Impl*> impl = struct_or_proc_ref->def->impl();
        if (!impl.has_value()) {
          return TypeInferenceErrorStatus(
              callee->span(), /*type=*/nullptr,
              absl::Substitute("No function `$0` on object of type: `$1`.",
                               function_name,
                               (*target_object_type)->ToString()),
              file_table_);
        }
        std::optional<Function*> instance_method =
            (*impl)->GetFunction(attr->attr());
        if (instance_method.has_value()) {
          function_node = *instance_method;
        } else {
          return TypeInferenceErrorStatusForAnnotation(
              callee->span(), *target_object_type,
              absl::Substitute(
                  "Name '$0' is not defined by the impl for struct '$1'.",
                  attr->attr(), struct_or_proc_ref->def->identifier()),
              file_table_);
        }
      }
    }

    if (function_node != nullptr) {
      const auto* fn = dynamic_cast<const Function*>(function_node);
      if (fn == nullptr) {
        // In the case of an invocation that is a functional parameter, create a
        // dummy function stub for the purposes of type checking. Invocations of
        // the parent function will pass an actual function.
        if (function_node->kind() == AstNodeKind::kParam &&
            absl::down_cast<const Param*>(function_node)
                ->type_annotation()
                ->IsAnnotation<FunctionTypeAnnotation>()) {
          XLS_ASSIGN_OR_RETURN(
              fn, GetOrCreateFunctionalParamStub(
                      absl::down_cast<const Param*>(function_node)));
        } else {
          return TypeInferenceErrorStatus(
              callee->span(), nullptr,
              absl::Substitute("Invocation callee `$0` is not a function",
                               callee->ToString()),
              file_table_);
        }
      }
      if (!fn->IsCompilerDerived() &&
          (fn->parent() == nullptr || !fn->impl().has_value())) {
        // A call like `std::clog2(X)` that is a default expr for a struct
        // parametric does not count as being in that struct's context.
        target_struct_context = std::nullopt;
      }
      return FunctionAndTargetObject{fn, target_object, target_struct_context,
                                     target_object_type};
    }
    return TypeInferenceErrorStatus(
        callee->span(), nullptr,
        absl::Substitute(
            "An invocation callee must be a function, with a possible scope "
            "indicated using `::` or `.` Unexpected callee: `$0`.",
            callee->ToString()),
        file_table_);
  }

 private:
  // Returns a stub `Function` representing the function-typed `param`, creating
  // it on first use. The same stub must be returned on every resolution of the
  // param, because an invocation of it may be converted more than once (e.g.
  // when it is an argument to a parametric function), and `TypeInfo` requires
  // the recorded callee of an invocation to be stable.
  absl::StatusOr<const Function*> GetOrCreateFunctionalParamStub(
      const Param* param) {
    auto it = functional_param_stubs_.find(param);
    if (it != functional_param_stubs_.end()) {
      return it->second;
    }
    const auto* fn_type =
        param->type_annotation()->AsAnnotation<FunctionTypeAnnotation>();
    std::vector<Param*> params;
    params.reserve(fn_type->param_types().size());
    for (int i = 0; i < fn_type->param_types().size(); i++) {
      const TypeAnnotation* param_type = fn_type->param_types()[i];
      XLS_ASSIGN_OR_RETURN(TypeAnnotation * cloned_param_type,
                           CloneNode(const_cast<TypeAnnotation*>(param_type),
                                     &PreserveTypeDefinitionsReplacer));
      params.push_back(module_.Make<Param>(
          module_.Make<NameDef>(param_type->span(),
                                absl::Substitute("param_$0", i), nullptr),
          cloned_param_type));
    }
    TypeAnnotation* cloned_return_type = nullptr;
    if (fn_type->return_type() != nullptr) {
      XLS_ASSIGN_OR_RETURN(
          cloned_return_type,
          CloneNode(const_cast<TypeAnnotation*>(fn_type->return_type()),
                    &PreserveTypeDefinitionsReplacer));
    }
    NameDef* stub_name_def =
        module_.Make<NameDef>(param->span(), param->identifier(), nullptr);
    const Function* fn = module_.Make<Function>(
        param->span(), stub_name_def, std::vector<ParametricBinding*>{}, params,
        cloned_return_type,
        module_.Make<StatementBlock>(param->span(), std::vector<Statement*>{},
                                     /*trailing_semi=*/true),
        FunctionTag::kNormal, /*is_public=*/false, /*is_stub=*/true);
    functional_param_stubs_.emplace(param, fn);
    return fn;
  }

  absl::StatusOr<Trait*> ResolveTrait(const Span& span, std::string_view name) {
    std::optional<Trait*> local_trait = module_.GetMember<Trait>(name);
    if (local_trait.has_value()) {
      return *local_trait;
    }
    XLS_ASSIGN_OR_RETURN(Module * builtin_stubs,
                         import_data_.GetBuiltinStubsModule());
    std::optional<Trait*> builtin_trait = builtin_stubs->GetMember<Trait>(name);
    if (builtin_trait.has_value()) {
      return *builtin_trait;
    }
    return TypeInferenceErrorStatus(
        span, /*type=*/nullptr, absl::Substitute("Unknown trait: `$0`", name),
        file_table_);
  }

  Module& module_;
  const FileTable& file_table_;
  ImportData& import_data_;
  InferenceTable& table_;
  InferenceTableConverter& converter_;
  TypeAnnotationResolver& type_annotation_resolver_;
  ParametricStructInstantiator& parametric_struct_instantiator_;

  absl::flat_hash_map<
      const StructDef*,
      absl::flat_hash_set<std::optional<const ParametricContext*>>>
      parametric_contexts_with_completed_derivation_;

  // Stub functions created for invocations of function-typed params.
  absl::flat_hash_map<const Param*, const Function*> functional_param_stubs_;
};

}  // namespace

std::unique_ptr<FunctionResolver> CreateFunctionResolver(
    Module& module, ImportData& import_data, InferenceTable& table,
    InferenceTableConverter& converter,
    TypeAnnotationResolver& type_annotation_resolver,
    ParametricStructInstantiator& parametric_struct_instantiator) {
  return std::make_unique<FunctionResolverImpl>(
      module, import_data, table, converter, type_annotation_resolver,
      parametric_struct_instantiator);
}

}  // namespace xls::dslx
