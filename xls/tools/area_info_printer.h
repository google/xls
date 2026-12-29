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

#ifndef XLS_TOOLS_AREA_INFO_PRINTER_H_
#define XLS_TOOLS_AREA_INFO_PRINTER_H_

#include <memory>

#include "absl/status/status.h"
#include "xls/tools/area_info_flags.pb.h"

namespace xls::tools {

// Prints the area info of the IR package given at init time.
class AreaInfoPrinter {
 public:
  virtual ~AreaInfoPrinter() = default;

  // Initializes the printer from the command line flags.
  virtual absl::Status Init(AreaInfoFlagsProto flags) = 0;

  // Prints the area info to stdout, and writes it to --proto_out if given.
  virtual absl::Status GenerateApplicableInfo() = 0;
};

// Creates an `AreaInfoPrinter` implementation.
std::unique_ptr<AreaInfoPrinter> CreateAreaInfoPrinter();

}  // namespace xls::tools

#endif  // XLS_TOOLS_AREA_INFO_PRINTER_H_
