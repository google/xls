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

#ifndef XLS_DEV_TOOLS_EXTRACT_INTERFACE_H_
#define XLS_DEV_TOOLS_EXTRACT_INTERFACE_H_

#include <optional>

#include "absl/status/statusor.h"
#include "xls/ir/package.h"
#include "xls/ir/xls_ir_interface.pb.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/pipeline_schedule.pb.h"

namespace xls {

PackageInterfaceProto::Function ExtractFunctionInterface(Function* func);
PackageInterfaceProto::Proc ExtractProcInterface(Proc* proc);
PackageInterfaceProto::Block ExtractBlockInterface(Block* block);

// Create a PackageInterfaceProto based on the given Package.
absl::StatusOr<PackageInterfaceProto> TryExtractPackageInterface(
    Package* package,
    std::optional<PackageScheduleProto> schedule = std::nullopt);
// Create a PackageInterfaceProto based on the given Package.
PackageInterfaceProto ExtractPackageInterface(
    Package* package,
    std::optional<PackageScheduleProto> schedule = std::nullopt);
}  // namespace xls

#endif  // XLS_DEV_TOOLS_EXTRACT_INTERFACE_H_
