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

#ifndef XLS_DSLX_TYPE_SYSTEM_V2_PARAMETRIC_TYPE_ANNOTATION_UTILS_H_
#define XLS_DSLX_TYPE_SYSTEM_V2_PARAMETRIC_TYPE_ANNOTATION_UTILS_H_

#include <optional>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "xls/dslx/frontend/ast.h"

namespace xls::dslx {

class ImportData;
class InferenceTable;

// Substitutes the type and value arguments in `actual_values` into `type`.
// This includes whole-type variables, aliases, and nested arguments. Replaces
// `Self` with `real_self_type` if supplied.
//
// Populates the result in `table` so later passes can resolve indirect
// annotations. If `clone_if_no_parametrics` is false and no substitution
// is needed, returns `type` without populating it again.
//
// Clones, including replacements for `Self`, belong to `type->owner()`.
// The result can reuse annotations from `actual_values`, even within a clone.
// Keep their modules and `type->owner()` alive while using the result.
absl::StatusOr<const TypeAnnotation*> GetParametricFreeType(
    const TypeAnnotation* type,
    const absl::flat_hash_map<const NameDef*, ExprOrType>& actual_values,
    InferenceTable& table, ImportData& import_data,
    std::optional<const TypeAnnotation*> real_self_type = std::nullopt,
    bool clone_if_no_parametrics = true);

}  // namespace xls::dslx

#endif  // XLS_DSLX_TYPE_SYSTEM_V2_PARAMETRIC_TYPE_ANNOTATION_UTILS_H_
