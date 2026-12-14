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

#ifndef XLS_DSLX_TYPE_SYSTEM_V2_VALIDATE_MODULE_MEMBERS_H_
#define XLS_DSLX_TYPE_SYSTEM_V2_VALIDATE_MODULE_MEMBERS_H_

#include "absl/status/status.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/type_system/type_info.h"

namespace xls::dslx {

// Validates top-level module members after type inference is complete. Used for
// checks that require full module-level type info or inspect members skipped
// during conversion (such as non-instantiated parametric functions).
absl::Status ValidateModuleMembers(const Module& module,
                                   const TypeInfo& type_info,
                                   const FileTable& file_table);

}  // namespace xls::dslx

#endif  // XLS_DSLX_TYPE_SYSTEM_V2_VALIDATE_MODULE_MEMBERS_H_
