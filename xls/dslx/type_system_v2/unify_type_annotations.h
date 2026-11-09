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

#ifndef XLS_DSLX_TYPE_SYSTEM_V2_UNIFY_TYPE_ANNOTATIONS_H_
#define XLS_DSLX_TYPE_SYSTEM_V2_UNIFY_TYPE_ANNOTATIONS_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/type_system_v2/evaluator.h"
#include "xls/dslx/type_system_v2/inference_table.h"
#include "xls/dslx/type_system_v2/parametric_struct_instantiator.h"

namespace xls::dslx {

// An interface used to inject error status generation logic into unification.
class UnificationErrorGenerator {
 public:
  virtual ~UnificationErrorGenerator() = default;

  virtual absl::Status TypeMismatchError(
      std::optional<const ParametricContext*> parametric_context,
      const TypeAnnotation* a, const TypeAnnotation* b) = 0;

  virtual absl::Status BitCountMismatchError(
      std::optional<const ParametricContext*> parametric_context,
      const TypeAnnotation* a, const TypeAnnotation* b) = 0;

  virtual absl::Status SignednessMismatchError(
      std::optional<const ParametricContext*> parametric_context,
      const TypeAnnotation* a, const TypeAnnotation* b) = 0;
};

// A size and signedness with a flag for whether it is automatic. Automatic
// values have more flexible unification rules.
struct SignednessAndSize {
  TypeInferenceFlag flag;
  bool is_signed;
  int64_t size;
};

const TypeAnnotation* SignednessAndSizeToAnnotation(
    Module& module, const SignednessAndSize& signedness_and_size,
    const Span& span);

// Returns a type annotation that unifies `annotations`, or an error if they are
// incompatible. Evaluates expressions in `parametric_context`. Type arguments
// must already be resolved when compared.
//
// `resolve_type_annotation` resolves individual annotations for diagnostics.
// `resolve_group` resolves corresponding tuple members or array element types
// together. A constructor payload at a given position can supply missing
// parametric arguments at that position in other annotations.
absl::StatusOr<const TypeAnnotation*> UnifyTypeAnnotations(
    Module& module, InferenceTable& inference_table,
    const FileTable& file_table, UnificationErrorGenerator& error_generator,
    Evaluator& evaluator,
    ParametricStructInstantiator& parametric_struct_instantiator,
    std::optional<const ParametricContext*> parametric_context,
    std::vector<const TypeAnnotation*> annotations, const Span& span,
    ImportData& import_data,
    absl::FunctionRef<
        absl::StatusOr<const TypeAnnotation*>(const TypeAnnotation*)>
        resolve_type_annotation,
    absl::FunctionRef<absl::StatusOr<const TypeAnnotation*>(
        std::vector<const TypeAnnotation*>, const Span&)>
        resolve_group);

}  // namespace xls::dslx

#endif  // XLS_DSLX_TYPE_SYSTEM_V2_UNIFY_TYPE_ANNOTATIONS_H_
