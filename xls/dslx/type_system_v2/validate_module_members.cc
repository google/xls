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

#include "xls/dslx/type_system_v2/validate_module_members.h"

#include <variant>

#include "absl/status/status.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"

namespace xls::dslx {

absl::Status ValidateModuleMembers(const Module& module,
                                   const TypeInfo& type_info,
                                   const FileTable& file_table) {
  // Enforce `#[test]` function signature `() -> ()`.
  for (const ModuleMember& member : module.top()) {
    if (std::holds_alternative<TestFunction*>(member)) {
      TestFunction* tf = std::get<TestFunction*>(member);
      if (tf->fn().IsParametric()) {
        return TypeInferenceErrorStatus(tf->fn().span(), /*type=*/nullptr,
                                        "Test functions cannot be parametric.",
                                        file_table);
      }
      XLS_ASSIGN_OR_RETURN(FunctionType * fn_type,
                           type_info.GetItemAs<FunctionType>(&tf->fn()));
      if (!fn_type->params().empty() || !fn_type->return_type().IsUnit()) {
        return TypeInferenceErrorStatus(
            tf->fn().span(), fn_type,
            "Test functions must have function type `() -> ()`", file_table);
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace xls::dslx
