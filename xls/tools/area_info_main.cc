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

// Prints the area estimate of an IR function, proc or block.

#include <memory>
#include <string_view>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "xls/common/exit_status.h"
#include "xls/common/init_xls.h"
#include "xls/common/status/status_macros.h"
#include "xls/dev_tools/tool_timeout.h"
#include "xls/tools/area_info_flags.h"
#include "xls/tools/area_info_printer.h"

static constexpr std::string_view kUsage = R"(
Prints the XLS area model's estimate of an IR function, proc or block, analyzed
as the block that codegen_main generates from it with the same codegen and
scheduling flags; block IR is analyzed as is. Without --pipeline_stages or
--clock_period_ps, a function is generated combinationally and a proc in one
pipeline stage. --area_model defaults to asap7, and --delay_model to the delay
model with the same name as the area model, if there is one. Example
invocations:

Estimate the area of the combinational block of a function:
   area_info_main --area_model=asap7 --top=ENTRY IR_FILE

Estimate the area of a pipeline and list the largest nodes:
   area_info_main --area_model=asap7 --clock_period_ps=500 --per_node IR_FILE
)";

namespace xls::tools {
namespace {

absl::Status RealMain(std::string_view input_path) {
  auto timeout = StartTimeoutTimer();
  std::unique_ptr<AreaInfoPrinter> printer = CreateAreaInfoPrinter();
  XLS_RETURN_IF_ERROR(printer->Init(GetAreaInfoFlagsProto(input_path)));
  return printer->GenerateApplicableInfo();
}

}  // namespace
}  // namespace xls::tools

int main(int argc, char** argv) {
  std::vector<std::string_view> positional_arguments =
      xls::InitXls(kUsage, argc, argv);

  if (positional_arguments.size() != 1) {
    LOG(QFATAL) << absl::StreamFormat("Expected invocation: %s IR_FILE",
                                      argv[0]);
  }

  return xls::ExitStatus(xls::tools::RealMain(positional_arguments[0]));
}
