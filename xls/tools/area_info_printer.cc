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

#include "xls/tools/area_info_printer.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "absl/strings/strip.h"
#include "xls/codegen/codegen_result.h"
#include "xls/codegen/module_signature.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/area_model/area_estimator.h"
#include "xls/estimators/area_model/area_info.pb.h"
#include "xls/estimators/delay_model/delay_estimators.h"
#include "xls/ir/block.h"
#include "xls/ir/block_elaboration.h"
#include "xls/ir/function_base.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/tools/area_info_flags.pb.h"
#include "xls/tools/area_model_flags.h"
#include "xls/tools/codegen.h"
#include "xls/tools/codegen_flags.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/delay_model_flags.h"
#include "xls/tools/scheduling_options_flags.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls::tools {
namespace {

constexpr std::string_view kDefaultAreaModel = "asap7";
constexpr std::string_view kDefaultResetName = "rst";
constexpr int64_t kMaxSourceTextLength = 70;
constexpr std::string_view kNoSourceLocation = "<no source location>";
// One pipeline stage gives the same schedule with any delay model.
constexpr std::string_view kOneStageDelayModel = "unit";

// Reads each source file once, not once per node.
class SourceLines {
 public:
  // Returns "file:line  source text" for the 0-based `line`, printed 1-based.
  std::string Describe(const std::string& file, int64_t line) {
    return absl::StrFormat("%s:%d  %s", file, line + 1, Get(file, line));
  }

 private:
  // Returns "" for an unreadable file, e.g. of IR from another machine.
  std::string_view Get(const std::string& file, int64_t line) {
    auto [it, inserted] = files_.try_emplace(file);
    if (inserted) {
      absl::StatusOr<std::string> contents = GetFileContents(file);
      if (contents.ok()) {
        it->second = absl::StrSplit(*contents, '\n');
      }
    }
    if (line < 0 || line >= static_cast<int64_t>(it->second.size())) {
      return "";
    }
    std::string_view text = absl::StripLeadingAsciiWhitespace(it->second[line]);
    return text.substr(0, kMaxSourceTextLength);
  }

  absl::flat_hash_map<std::string, std::vector<std::string>> files_;
};

void PrintLargest(std::string_view title,
                  std::vector<std::pair<std::string, double>> rows,
                  double logic_area, int64_t top_n) {
  std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    return a.second > b.second;
  });
  std::cout << "\n" << title << "\n";
  for (int64_t i = 0; i < std::min<int64_t>(rows.size(), top_n); ++i) {
    double percent =
        logic_area > 0.0 ? 100.0 * rows[i].second / logic_area : 0.0;
    std::cout << absl::StrFormat("  %10.1f um2  %5.1f%%  %s\n", rows[i].second,
                                 percent, rows[i].first);
  }
}

// Returns the hierarchical instance name, as in AreaInfoNodeProto.instance.
std::string_view InstancePath(const BlockInstance& instance) {
  return absl::StripSuffix(instance.RegisterPrefix(), "::");
}

// Runs codegen as codegen_main does. By default a function is combinational
// and a proc has one pipeline stage.
absl::StatusOr<verilog::CodegenResult> RunCodegen(
    Package& package, FunctionBase* top, std::string_view default_delay_model) {
  XLS_ASSIGN_OR_RETURN(SchedulingOptionsFlagsProto scheduling,
                       GetSchedulingOptionsFlagsProto());
  XLS_ASSIGN_OR_RETURN(CodegenFlagsProto codegen, GetCodegenFlags());
  bool one_stage_by_default = false;
  if (scheduling.pipeline_stages() == 0 && scheduling.clock_period_ps() == 0) {
    if (top->IsFunction()) {
      codegen.set_generator(GENERATOR_KIND_COMBINATIONAL);
    } else {
      scheduling.set_pipeline_stages(1);
      one_stage_by_default = true;
    }
  }
  // The delay model defaults to the one named like the area model, if any. An
  // explicit --delay_model= disables delay estimation, as in codegen_main.
  if (scheduling.delay_model().empty() &&
      !IsDelayModelSpecifiedOnCommandLine() &&
      GetDelayEstimator(default_delay_model).ok()) {
    scheduling.set_delay_model(default_delay_model);
  }
  // Scheduling needs a delay model even for the single stage chosen above.
  if (scheduling.delay_model().empty() && one_stage_by_default) {
    scheduling.set_delay_model(kOneStageDelayModel);
  }
  // Codegen of proc state needs a reset; set one for every proc.
  if (top->IsProc() && codegen.reset().empty()) {
    codegen.set_reset(kDefaultResetName);
  }
  XLS_ASSIGN_OR_RETURN(bool with_delay_model,
                       IsDelayModelSpecifiedViaFlag(scheduling));
  XLS_ASSIGN_OR_RETURN(
      auto result,
      ScheduleAndCodegen(&package, scheduling, codegen, with_delay_model));
  return std::move(result.second);
}

class AreaInfoPrinterImpl : public AreaInfoPrinter {
 public:
  absl::Status Init(AreaInfoFlagsProto flags) final {
    if (flags.top_n() < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "--top_n must be non-negative, got %d.", flags.top_n()));
    }
    XLS_ASSIGN_OR_RETURN(package_, LoadPackage(flags));
    XLS_ASSIGN_OR_RETURN(area_estimator_,
                         GetRequiredAreaEstimatorFromFlags(kDefaultAreaModel));
    XLS_ASSIGN_OR_RETURN(top_, FindTop(package_.get(), flags.top()));
    flags_ = std::move(flags);
    return absl::OkStatus();
  }

  absl::Status GenerateApplicableInfo() final {
    XLS_ASSIGN_OR_RETURN(Block * top, GenerateBlock());

    AreaInfoProto proto;
    proto.set_top(top->name());
    proto.set_area_model(area_estimator_->name());
    SourceLines source_lines;
    std::map<std::string, double> logic_area_by_op, logic_area_by_line;
    std::vector<std::pair<std::string, double>> node_rows;
    bool has_source_location = false;
    double logic_area = 0.0;
    double register_area = 0.0;
    int64_t register_bits = 0;
    XLS_ASSIGN_OR_RETURN(BlockElaboration elaboration,
                         BlockElaboration::Elaborate(top));
    std::vector<BlockInstance*> unmodeled;
    for (BlockInstance* instance : elaboration.instances()) {
      // FIFO, delay-line and extern instantiations have no block.
      if (!instance->block().has_value()) {
        unmodeled.push_back(instance);
        continue;
      }
      Block* block = *instance->block();
      for (Node* node : block->nodes()) {
        // Ports are wires; the instantiated block is counted on its own.
        double area = 0.0;
        if (!node->Is<InstantiationInput>() &&
            !node->Is<InstantiationOutput>()) {
          XLS_ASSIGN_OR_RETURN(
              area, area_estimator_->GetOperationAreaInSquareMicrons(node));
        }
        logic_area += area;
        AreaInfoNodeProto* node_proto = proto.add_nodes();
        node_proto->set_op(ToOpProto(node->op()));
        node_proto->set_name(node->GetName());
        node_proto->set_instance(InstancePath(*instance));
        node_proto->set_bit_count(node->GetType()->GetFlatBitCount());
        node_proto->set_area_um2(area);
        const bool has_location = !node->loc().locations.empty();
        std::string location(kNoSourceLocation);
        if (has_location) {
          const SourceLocation& loc = node->loc().locations.front();
          std::string file = package_->GetFilename(loc.fileno())
                                 .value_or(absl::StrCat(loc.fileno().value()));
          node_proto->set_source_file(file);
          node_proto->set_source_line(loc.lineno().value());
          location = source_lines.Describe(file, loc.lineno().value());
        }
        if (area > 0.0) {
          logic_area_by_op[OpToString(node->op())] += area;
          logic_area_by_line[location] += area;
          if (has_location) {
            has_source_location = true;
          }
          if (flags_.per_node()) {
            std::string name =
                absl::StrCat(instance->RegisterPrefix(), node->GetName());
            node_rows.push_back(
                {absl::StrFormat(
                     "%-20s %6d bits  %s  %s", OpToString(node->op()),
                     node->GetType()->GetFlatBitCount(), name, location),
                 area});
          }
        }
      }
      for (Register* reg : block->GetRegisters()) {
        int64_t bits = reg->type()->GetFlatBitCount();
        XLS_ASSIGN_OR_RETURN(
            double area, area_estimator_->GetRegisterAreaInSquareMicrons(bits));
        register_bits += bits;
        register_area += area;
      }
    }

    double total_area = logic_area + register_area;
    proto.set_total_area_um2(total_area);
    proto.set_logic_area_um2(logic_area);
    proto.set_register_area_um2(register_area);
    proto.set_register_bits(register_bits);
    if (flags_.has_proto_out()) {
      XLS_RETURN_IF_ERROR(
          SetFileContents(flags_.proto_out(), proto.SerializeAsString()));
    }
    std::cout << absl::StrFormat(
        "%s: total %.1f um2 = logic %.1f + registers %.1f (%d bits)  "
        "[%s model]\n",
        top->name(), total_area, logic_area, register_area, register_bits,
        area_estimator_->name());
    for (BlockInstance* instance : unmodeled) {
      std::cout << absl::StrFormat(
          "Area of %v instantiation %s is not modeled.\n",
          (*instance->instantiation())->kind(), InstancePath(*instance));
    }
    PrintLargest(
        "Logic area by op:", {logic_area_by_op.begin(), logic_area_by_op.end()},
        logic_area, flags_.top_n());
    // Hand-written IR without locations would give a single row.
    if (has_source_location) {
      PrintLargest("Logic area by source line:",
                   {logic_area_by_line.begin(), logic_area_by_line.end()},
                   logic_area, flags_.top_n());
    }
    if (flags_.per_node()) {
      PrintLargest("Largest IR nodes:", std::move(node_rows), logic_area,
                   flags_.top_n());
    }
    return absl::OkStatus();
  }

 private:
  // Returns the top if it is a block, else the block codegen generates.
  absl::StatusOr<Block*> GenerateBlock() {
    if (top_->IsBlock()) {
      return top_->AsBlockOrDie();
    }
    XLS_ASSIGN_OR_RETURN(verilog::CodegenResult result,
                         RunCodegen(*package_, top_, area_estimator_->name()));
    return package_->GetBlock(result.signature.module_name());
  }

  absl::StatusOr<std::unique_ptr<Package>> LoadPackage(
      const AreaInfoFlagsProto& flags) {
    std::string input_path = flags.input_path();
    if (input_path == "-") {
      input_path = "/dev/stdin";
    }
    XLS_ASSIGN_OR_RETURN(std::string text, GetFileContents(input_path));
    return Parser::ParsePackage(text, input_path);
  }

  std::unique_ptr<Package> package_;
  FunctionBase* top_;
  AreaInfoFlagsProto flags_;
  AreaEstimator* area_estimator_;
};

}  // namespace

std::unique_ptr<AreaInfoPrinter> CreateAreaInfoPrinter() {
  return std::make_unique<AreaInfoPrinterImpl>();
}

}  // namespace xls::tools
