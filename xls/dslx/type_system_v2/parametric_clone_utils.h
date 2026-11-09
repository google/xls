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

#ifndef XLS_DSLX_TYPE_SYSTEM_V2_PARAMETRIC_CLONE_UTILS_H_
#define XLS_DSLX_TYPE_SYSTEM_V2_PARAMETRIC_CLONE_UTILS_H_

#include <optional>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "xls/dslx/frontend/ast.h"

namespace xls::dslx {

class Evaluator;
class FileTable;
class ImportData;
class InferenceTable;
class Module;
class ParametricContext;

// Substitutes the resolved parametrics in a fresh copy of `original` in
// `caller_module`, without copying constraints from the declaration. The
// caller must populate the copy in `table` before conversion.
absl::StatusOr<ExprOrType> CloneParametricExprOrType(
    ExprOrType original,
    std::optional<const ParametricContext*> parametric_context,
    const absl::flat_hash_map<const NameDef*, ExprOrType>& resolved_parametrics,
    Module& caller_module, InferenceTable& table, ImportData& import_data,
    const FileTable& file_table, Evaluator& evaluator);

// Copies the explicit discriminants of a nonempty sum into `caller_module`
// in variant order. Populates all copies in `table` with a shared type variable
// and the declared tag type, if any, before the caller converts them.
absl::StatusOr<std::vector<Expr*>> CloneAndPopulateParametricSumDiscriminants(
    const SumDef& sum_def,
    std::optional<const ParametricContext*> parametric_context,
    const absl::flat_hash_map<const NameDef*, ExprOrType>& resolved_parametrics,
    Module& caller_module, InferenceTable& table, ImportData& import_data,
    const FileTable& file_table, Evaluator& evaluator);

}  // namespace xls::dslx

#endif  // XLS_DSLX_TYPE_SYSTEM_V2_PARAMETRIC_CLONE_UTILS_H_
