// Copyright 2020 The XLS Authors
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

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/codegen/vast/vast.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/file/get_runfile_path.h"
#include "xls/common/file/temp_directory.h"
#include "xls/common/file/temp_file.h"
#include "xls/common/module_initializer.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/subprocess.h"
#include "xls/simulation/verilog_include.h"
#include "xls/simulation/verilog_simulator.h"

namespace xls {
namespace verilog {
namespace {

static absl::Status SetUpIncludes(const std::filesystem::path& temp_dir,
                                  absl::Span<const VerilogInclude> includes) {
  for (const VerilogInclude& include : includes) {
    std::filesystem::path path = temp_dir / include.relative_path;
    XLS_RETURN_IF_ERROR(RecursivelyCreateDir(path.parent_path()));
    XLS_RETURN_IF_ERROR(SetFileContents(path, include.verilog_text));
  }
  return absl::OkStatus();
}

absl::StatusOr<std::pair<std::string, std::string>> InvokeIverilog(
    absl::Span<const std::string> args, const std::string& source_path) {
  std::vector<std::string> args_vec;
  XLS_ASSIGN_OR_RETURN(std::filesystem::path iverilog_path,
                       GetXlsRunfilePath("driver/iverilog", "iverilog"));
  XLS_ASSIGN_OR_RETURN(std::filesystem::path ivl_base,
                       GetXlsRunfilePath("ivl_base", "iverilog"));
  args_vec.push_back(iverilog_path.string());
  args_vec.insert(args_vec.end(), args.begin(), args.end());
  // POSIX option parsing stops at the first source file.
  args_vec.push_back(source_path);
  // The registry driver locates ivl before parsing command-line flags.
  return SubprocessResultToStrings(SubprocessErrorAsStatus(InvokeSubprocess(
      args_vec, std::nullopt, std::nullopt, {{"IVL_BASE", ivl_base.string()}})));
}

absl::StatusOr<std::pair<std::string, std::string>> InvokeVvp(
    absl::Span<const std::string> args) {
  std::vector<std::string> args_vec;
  XLS_ASSIGN_OR_RETURN(std::filesystem::path vvp_path,
                       GetXlsRunfilePath("vvp/vvp", "iverilog"));
  XLS_ASSIGN_OR_RETURN(std::filesystem::path ivl_base,
                       GetXlsRunfilePath("ivl_base", "iverilog"));
  args_vec.push_back(vvp_path.string());
  args_vec.push_back("-M");
  args_vec.push_back(ivl_base.string());
  args_vec.insert(args_vec.end(), args.begin(), args.end());
  return SubprocessResultToStrings(
      SubprocessErrorAsStatus(InvokeSubprocess(args_vec)));
}

void AppendMacroDefinitionsToArgs(
    absl::Span<const VerilogSimulator::MacroDefinition> macro_definitions,
    std::vector<std::string>& args) {
  args.push_back(
      absl::StrFormat("-D%s", VerilogSimulator::kSimulationMacroName));
  args.push_back(absl::StrFormat("-D%s", VerilogSimulator::kAssertOnMacroName));
  for (const VerilogSimulator::MacroDefinition& macro : macro_definitions) {
    if (macro.value.has_value()) {
      args.push_back(absl::StrFormat("-D%s=%s", macro.name, *macro.value));
    } else {
      args.push_back(absl::StrFormat("-D%s", macro.name));
    }
  }
}

class IcarusVerilogSimulator : public VerilogSimulator {
 public:
  absl::StatusOr<std::pair<std::string, std::string>> Run(
      std::string_view text, FileType file_type,
      absl::Span<const MacroDefinition> macro_definitions,
      absl::Span<const VerilogInclude> includes) const override {
    if (file_type == FileType::kSystemVerilog) {
      return absl::UnimplementedError(
          "iverilog does not support SystemVerilog");
    }
    XLS_ASSIGN_OR_RETURN(TempDirectory temp_top, TempDirectory::Create());
    XLS_RETURN_IF_ERROR(RecursivelyCreateDir(temp_top.path()));
    const std::filesystem::path& temp_dir = temp_top.path();

    std::string top_v_path = temp_dir / GetTopFileName(file_type);
    XLS_RETURN_IF_ERROR(SetFileContents(top_v_path, text));

    XLS_ASSIGN_OR_RETURN(TempFile temp_out, TempFile::Create(".out"));

    CHECK_OK(SetUpIncludes(temp_dir, includes));
    std::vector<std::string> args = {"-o", temp_out.path().string(), "-I",
                                     temp_dir.string()};
    AppendMacroDefinitionsToArgs(macro_definitions, args);
    XLS_RETURN_IF_ERROR(InvokeIverilog(args, top_v_path).status());

    return InvokeVvp({temp_out.path().string()});
  }

  absl::Status RunSyntaxChecking(
      std::string_view text, FileType file_type,
      absl::Span<const MacroDefinition> macro_definitions,
      absl::Span<const VerilogInclude> includes) const override {
    if (file_type == FileType::kSystemVerilog) {
      return absl::UnimplementedError(
          "iverilog does not support SystemVerilog");
    }
    XLS_ASSIGN_OR_RETURN(TempDirectory temp_top, TempDirectory::Create());
    XLS_RETURN_IF_ERROR(RecursivelyCreateDir(temp_top.path()));
    const std::filesystem::path& temp_dir = temp_top.path();

    std::string top_v_path = temp_dir / GetTopFileName(file_type);
    XLS_RETURN_IF_ERROR(SetFileContents(top_v_path, text));

    XLS_ASSIGN_OR_RETURN(TempFile temp_out, TempFile::Create(".out"));

    CHECK_OK(SetUpIncludes(temp_dir, includes));

    std::vector<std::string> args = {"-o", temp_out.path().string(), "-I",
                                     temp_dir.string()};
    AppendMacroDefinitionsToArgs(macro_definitions, args);
    XLS_RETURN_IF_ERROR(InvokeIverilog(args, top_v_path).status());

    return absl::OkStatus();
  }

  bool DoesSupportSystemVerilog() const override { return false; }
  bool DoesSupportAssertions() const override { return false; }
};

XLS_REGISTER_MODULE_INITIALIZER(iverilog_simulator, {
  CHECK_OK(GetVerilogSimulatorManagerSingleton().RegisterVerilogSimulator(
      "iverilog", []() -> absl::StatusOr<std::unique_ptr<VerilogSimulator>> {
        return std::make_unique<IcarusVerilogSimulator>();
      }));
});

}  // namespace
}  // namespace verilog
}  // namespace xls
