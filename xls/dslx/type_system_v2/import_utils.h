// Copyright 2024 The XLS Authors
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

#ifndef XLS_DSLX_TYPE_SYSTEM_V2_IMPORT_UTILS_H_
#define XLS_DSLX_TYPE_SYSTEM_V2_IMPORT_UTILS_H_

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/import_routines.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/declaration_resolution_cache.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"

namespace xls::dslx {

// Resolves the definition and parametrics for the struct or proc type referred
// to by `annotation`.
// If `include_generic` is true, annotations that resolve to
// `GenericTypeAnnotation` will return a `StructOrProcRef`, but with
// `.def=nullptr` and `.is_generic=true`.
absl::StatusOr<std::optional<StructOrProcRef>> GetStructOrProcRef(
    const TypeAnnotation* annotation, const ImportData& import_data,
    bool include_generic = false);

// Variant that forces the type checking of an imported module, if encountered
// during the resolution.
absl::StatusOr<std::optional<StructOrProcRef>> GetStructOrProcRef(
    const TypeAnnotation* annotation, ImportData& import_data,
    const TypecheckModuleFn& typecheck_imported_module,
    bool include_generic = false);

// Variant that takes a `ColonRef`. This will only yield a struct ref if the
// `ColonRef` itself refers to an actual struct or alias of one. It will yield
// `nullopt` for a `ColonRef` to an impl member. This makes it easier for the
// caller to distinguish the two scenarios.
absl::StatusOr<std::optional<StructOrProcRef>> GetStructOrProcRef(
    const ColonRef* colon_ref, const ImportData& import_data);

// Variant that operates on the subject of a `ColonRef`, where the whole thing
// refers to a struct member.
absl::StatusOr<std::optional<StructOrProcRef>> GetStructOrProcRefForSubject(
    const ColonRef* colon_ref, const ImportData& import_data);

// Resolve the ColonRef subject to a TVTA, if possible. This will be happen if
// the subject is a generic type.
absl::StatusOr<std::optional<const TypeVariableTypeAnnotation*>>
GetTypeVariableTypeAnnotationForSubject(const ColonRef* ref,
                                        const ImportData& import_data);

// Resolves the definition and parametrics for the sum type referred to by
// `annotation`.
absl::StatusOr<std::optional<SumRef>> GetSumRef(
    const TypeAnnotation* annotation, const ImportData& import_data);

// Variant that takes a `ColonRef`. This will only yield a sum ref if the
// `ColonRef` itself refers to an actual sum or alias of one. It will yield
// `nullopt` for a `ColonRef` to a constructor of a sum.
absl::StatusOr<std::optional<SumRef>> GetSumRef(const ColonRef* colon_ref,
                                                const ImportData& import_data);

// Resolves a `ColonRef` that may refer to a sum constructor.
absl::StatusOr<std::optional<SumConstructorRef>> ResolveSumConstructor(
    const ColonRef* colon_ref, const ImportData& import_data);

// Resolves a type annotation that may refer to a sum constructor.
absl::StatusOr<std::optional<SumConstructorRef>> ResolveSumConstructor(
    const TypeAnnotation* annotation, const ImportData& import_data);

// Returns a type inference error at `ref` for an unsupported sum constructor,
// such as `T::Some` when `T` is a type parameter.
absl::Status UnsupportedGenericSumConstructorError(const ColonRef& ref,
                                                   const FileTable& file_table);

// Returns node if it is a StructInstance or SplatStructInstance. Returns
// nullptr otherwise.
const StructInstanceBase* CastToStructInstanceBase(const AstNode* node);

// A borrowed view of resolved constructor syntax. It derives the reference,
// spelling, and payloads from the original expression without copying them.
class SumConstructorView {
 public:
  explicit SumConstructorView(SumConstructorExpr expression)
      : expression_(expression) {}

  const Expr* expression() const;
  const ColonRef* constructor_ref() const;
  SumVariant::PayloadShape payload_shape() const;
  absl::Span<Expr* const> tuple_args() const;
  absl::Span<const std::pair<std::string, Expr*>> struct_args() const;

 private:
  SumConstructorExpr expression_;
};

// Returns the sum and tuple variant named by `invocation`, or `std::nullopt`
// for an ordinary call. Requires a non-null invocation and loaded imports.
// Leaves the tree unchanged and does not visit payloads. Reports unknown or
// non-tuple variants and misplaced parametrics as errors. For example,
// `E<T>::V(x)` places `T` on the sum, while `E::V<T>(x)` is an error.
absl::StatusOr<std::optional<SumConstructorRef>> ResolveSumConstructor(
    const Invocation* invocation, const ImportData& import_data);

// Validates only this brace-style construction, without visiting its children,
// and returns its resolved sum variant, if any. Imports must already be loaded.
absl::StatusOr<std::optional<SumConstructorRef>> ResolveSumConstructor(
    const StructInstanceBase* instance, const ImportData& import_data);

// Resolves the struct base definition for the struct or proc type referred to
// by `annotation`.
absl::StatusOr<std::optional<const StructDefBase*>> GetStructOrProcDef(
    const TypeAnnotation* annotation, const ImportData& import_data);

// Variant that forces the type checking of an imported module, if encountered
// during the resolution.
absl::StatusOr<std::optional<const StructDefBase*>> GetStructOrProcDef(
    const TypeAnnotation* annotation, ImportData& import_data,
    const TypecheckModuleFn& typecheck_imported_module);

// If `f` is in an impl, returns the struct or proc def that the impl belongs
// to; otherwise returns `nullopt`.
absl::StatusOr<std::optional<const StructDefBase*>> GetStructOrProcDef(
    const Function* f, const ImportData& import_data);

// Returns the definition of the struct or proc whose impl contains `node`, if
// any.
absl::StatusOr<std::optional<const StructDefBase*>>
GetContainingStructOrProcDef(const AstNode* node,
                             const ImportData& import_data);

// Finds and returns a public module member for the given `ColonRef`. Returns
// an error if it doesn't exist or isn't public.
absl::StatusOr<ModuleMember> GetPublicModuleMember(const Module& module,
                                                   const ColonRef* node,
                                                   const FileTable& file_table);

// Retrieves the `ModuleInfo` for the given `ColonRef`.
absl::StatusOr<absl::optional_ref<ModuleInfo>> GetImportedModuleInfo(
    const ColonRef* colon_ref, const ImportData& import_data);

// Variant that forces the type checking of the imported module.
absl::StatusOr<absl::optional_ref<ModuleInfo>> GetImportedModuleInfo(
    const ColonRef* colon_ref, ImportData& import_data,
    const TypecheckModuleFn& typecheck_imported_module);

// Gets the enum definition for the enum type referred to by `annotation`.
absl::StatusOr<std::optional<const EnumDef*>> GetEnumDef(
    const TypeAnnotation* annotation, const ImportData& import_data);

// Returns whether `f` is a `next` function in an impl-style proc.
absl::StatusOr<bool> IsProcDefNextFunction(const Function* f,
                                           const ImportData& import_data);

// Returns whether `f` is an auto-generated `spawn` function in an impl-style
// proc.
absl::StatusOr<bool> IsProcDefSpawnFunction(const Function* f);

// Gets the sum definition for the sum type referred to by `annotation`.
absl::StatusOr<std::optional<const SumDef*>> GetSumDef(
    const TypeAnnotation* annotation, const ImportData& import_data);

// Returns whether `colon_ref` is imported from a different module.
bool IsImport(const ColonRef* colon_ref);

// Returns whether the given `type` of a member of a `ProcDef` indicates that
// the member is a state element. All state members of a `ProcDef` have the
// inferred type `BuiltinProcState<T>` where `T` is the type written by the
// programmer, so this amounts to checking if `type` is a "State-wrapped" type.
bool IsProcDefStateType(const Type& type, const ImportData& import_data);

// Returns all the members of `proc_def` that are state elements.
absl::StatusOr<std::vector<StructMemberNode*>> GetProcDefStateMembers(
    const ProcDef* proc_def, const ImportData& import_data,
    const TypeInfo& type_info);

// Returns all functions in `proc` that are constructors by signature, i.e.
// static functions returning `Self`.
absl::StatusOr<std::optional<const ProcDef*>> GetProcConstructedByFunction(
    const Function* f, const TypeInfo* ti);

// Returns whether the given function is a constructor for the proc indicated by
// `proc_def`, assuming the function is a member of the proc.
bool IsProcConstructor(const Function* function, const ProcDef* proc_def,
                       const FunctionType& function_type);

// Returns the parametric bindings of the given function, as well as its
// enclosing struct, if any. The struct bindings are after the function bindings
// in the resulting vector.
absl::StatusOr<std::vector<ParametricBinding*>>
GetFunctionAndStructParametricBindings(const ImportData& import_data,
                                       const Function& f);

// If `annotation` refers to a struct, and either `annotation` or the struct has
// parametrics, then this errors if the parametric count doesn't match.
// Otherwise it does nothing.
absl::Status CheckFormalParametricConsistency(const ImportData& import_data,
                                              const TypeAnnotation* annotation);

}  // namespace xls::dslx

#endif  // XLS_DSLX_TYPE_SYSTEM_V2_IMPORT_UTILS_H_
