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

// Takes in an IR file and produces an IR file that has been run through the
// standard optimization pipeline.

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/log.h"
#include "absl/log/log_entry.h"
#include "absl/log/log_sink.h"
#include "absl/log/log_sink_registry.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/optional_ref.h"
#include "google/protobuf/text_format.h"
#include "xls/common/exit_status.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/init_xls.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dev_tools/dev_passes/pass_overrides.h"
#include "xls/dev_tools/tool_timeout.h"
#include "xls/ir/package.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/optimization_pass_pipeline.h"
#include "xls/passes/optimization_pass_pipeline.pb.h"
#include "xls/passes/optimization_pass_registry.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/pass_metrics.pb.h"
#include "xls/tools/opt.h"
#include "xls/tools/opt_flags.h"
#include "xls/tools/opt_flags.pb.h"
#include "xls/tools/pass_pipeline_config.h"
#include "xls/tools/scheduling_options_flags.h"
#include "xls/tools/scheduling_options_flags.pb.h"

static constexpr std::string_view kUsage = R"(
Takes in an IR file and produces an IR file that has been run through the
standard optimization pipeline.

Successfully optimized IR is printed to stdout.

Expected invocation:
  opt_main <IR file>
where:
  - <IR file> is the path to the input IR file. '-' denotes stdin as input.

Example invocation:
  opt_main path/to/file.ir
)";

ABSL_FLAG(std::string, output_path, "-",
          "Output path for the optimized IR file; '-' denotes stdout.");
ABSL_FLAG(std::optional<std::string>, alsologto, std::nullopt,
          "Path to write logs to, in addition to stderr.");

ABSL_FLAG(bool, list_passes, false,
          "If passed list the names of all passes and exit.");

// Flags for injecting additional passes into the pipeline for
// bisect/investigation.
ABSL_FLAG(std::optional<std::string>, bisect_inject_passes, std::nullopt,
          "If passed, inject these passes into the pipeline immediately before "
          "the --bisect_inject_passes_count pass runs. This flag takes options "
          "in the same format as the --passes flag. It can use compound passes "
          "defined in the --pipeline_proto flag.");
ABSL_FLAG(std::optional<int64_t>, bisect_inject_passes_count, std::nullopt,
          "If passed, inject passes from --bisect_inject_passes after this "
          "many passes have run.");

namespace xls::tools {
namespace {

class FileStderrLogSink final : public absl::LogSink {
 public:
  explicit FileStderrLogSink(std::filesystem::path path)
      : path_(std::move(path)) {
    CHECK_OK(SetFileContents(path_, ""));
  }

  ~FileStderrLogSink() override = default;

  void Send(const absl::LogEntry& entry) override {
    if (entry.log_severity() < absl::StderrThreshold()) {
      return;
    }

    if (!entry.stacktrace().empty()) {
      CHECK_OK(AppendStringToFile(path_, entry.stacktrace()));
    } else {
      CHECK_OK(AppendStringToFile(
          path_, entry.text_message_with_prefix_and_newline()));
    }
  }

 private:
  const std::filesystem::path path_;
};

template <typename T>
  requires(std::is_integral_v<T>)
std::optional<T> NegativeIsNullopt(std::optional<T> v) {
  if (v && *v < 0) {
    return std::nullopt;
  }
  return v;
}

class BisectInjectPasses : public OptimizationPassOverrides {
 public:
  explicit BisectInjectPasses(std::string_view passes, int64_t after)
      : passes_(passes), after_(after) {}

  class InjectPass : public OptimizationWrapperPass {
   public:
    explicit InjectPass(std::unique_ptr<OptimizationPass>&& base,
                        BisectInjectPasses* overrides,
                        const OptimizationPassRegistry& base_registry)
        : OptimizationWrapperPass(std::move(base)),
          overrides_(overrides),
          base_registry_(base_registry) {}

   protected:
    absl::StatusOr<bool> RunInternal(
        Package* ir, const OptimizationPassOptions& options,
        PassResults* results, OptimizationContext& context) const override {
      XLS_ASSIGN_OR_RETURN(
          bool force, overrides_->MaybeRunOverride(base_registry_, ir, options,
                                                   results, context));
      XLS_ASSIGN_OR_RETURN(bool normal, OptimizationWrapperPass::RunInternal(
                                            ir, options, results, context));
      return force || normal;
    }

   private:
    BisectInjectPasses* overrides_;
    const OptimizationPassRegistry& base_registry_;
  };

  absl::StatusOr<std::unique_ptr<OptimizationPass>> OverridePass(
      const OptimizationPassGenerator& generator,
      const OptimizationPassRegistry& base_registry) override {
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<OptimizationPass> real,
                         generator.Generate());
    return std::make_unique<InjectPass>(std::move(real), this, base_registry);
  }

  absl::StatusOr<bool> MaybeRunOverride(
      const OptimizationPassRegistry& base_registry, Package* ir,
      const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) {
    // NB We might miss the exact goal if we are in a fixedpoint and the bisect
    // point is at the end of the loop.
    if (done_ || results->current_invocation().pass_number() < after_) {
      return false;
    }
    // Only run once.
    done_ = true;
    XLS_ASSIGN_OR_RETURN(
        std::unique_ptr<OptimizationPass> injected,
        OptimizationPassPipelineGenerator(/*short_name=*/"bisect_inject_passes",
                                          /*long_name=*/"bisect_inject_passes",
                                          base_registry)
            .GeneratePipeline(passes_),
        _ << "Unable to generate injected pipeline of passes: " << passes_);
    XLS_ASSIGN_OR_RETURN(bool changed,
                         injected->Run(ir, options, results, context));
    return changed;
  }

 private:
  std::string passes_;
  int64_t after_;
  mutable bool done_ = false;
};

absl::Status RealMain(std::string_view input_path) {
  auto timeout = StartTimeoutTimer();
  if (input_path == "-") {
    input_path = "/dev/stdin";
  }

  std::string output_path = absl::GetFlag(FLAGS_output_path);

  std::optional<std::string> alsologto = absl::GetFlag(FLAGS_alsologto);
  std::unique_ptr<absl::LogSink> log_file_sink;
  if (alsologto.has_value()) {
    log_file_sink = std::make_unique<FileStderrLogSink>(*alsologto);
    absl::AddLogSink(log_file_sink.get());
  }
  absl::Cleanup log_file_sink_cleanup = [&log_file_sink] {
    if (log_file_sink) {
      absl::RemoveLogSink(log_file_sink.get());
    }
  };

  XLS_ASSIGN_OR_RETURN(OptFlagsProto opt_flags, GetOptFlags(input_path));
  XLS_ASSIGN_OR_RETURN(
      SchedulingOptionsFlagsProto scheduling_options,
      GetSchedulingOptionsFlagsProto({.allow_shared_flags_with_proto = true}));
  if (!opt_flags.has_delay_model() &&
      !scheduling_options.delay_model().empty()) {
    opt_flags.set_delay_model(scheduling_options.delay_model());
  }
  if (!opt_flags.has_opt_level() && scheduling_options.has_opt_level()) {
    opt_flags.set_opt_level(scheduling_options.opt_level());
  }
  XLS_RETURN_IF_ERROR(MaybeWriteOptOptionsUsedTextprotoFile(opt_flags));

  XLS_ASSIGN_OR_RETURN(std::string ir, GetFileContents(input_path));

  BisectInjectPasses bisect_inject_passes(
      absl::GetFlag(FLAGS_bisect_inject_passes).value_or(""),
      absl::GetFlag(FLAGS_bisect_inject_passes_count).value_or(-1));
  OptModifiers modifiers{
      .registry_decorator =
          absl::GetFlag(FLAGS_bisect_inject_passes).has_value()
              ? absl::optional_ref<PassRegistryDecorator>(
                    bisect_inject_passes.decorator())
              : std::nullopt,
  };

  OptMetadata metadata;
  XLS_ASSIGN_OR_RETURN(std::string optimized_ir,
                       OptimizeIrForTop(ir, opt_flags, scheduling_options,
                                        &metadata, modifiers));
  VLOG(2) << "Ran " << metadata.metrics.total_passes() << " passes";
  if (opt_flags.has_pass_metrics_path()) {
    std::string tf;
    XLS_RET_CHECK(google::protobuf::TextFormat::PrintToString(metadata.metrics, &tf));
    XLS_RETURN_IF_ERROR(SetFileContents(opt_flags.pass_metrics_path(), tf));
  }

  if (output_path == "-") {
    std::cout << optimized_ir;
  } else {
    XLS_RETURN_IF_ERROR(SetFileContents(output_path, optimized_ir));
  }
  if (opt_flags.has_passes_bisect_limit() &&
      metadata.metrics.has_total_passes()) {
    OptimizationPipelineConfig bisect_config{
        .passes_bisect_limit = opt_flags.passes_bisect_limit(),
        .passes_bisect_limit_is_error =
            opt_flags.passes_bisect_limit_is_error(),
    };
    XLS_RETURN_IF_ERROR(
        CheckPassesBisectLimit(bisect_config, metadata.metrics.total_passes()));
  }
  return absl::OkStatus();
}
}  // namespace
}  // namespace xls::tools

int main(int argc, char** argv) {
  std::vector<std::string_view> positional_arguments =
      xls::InitXls(kUsage, argc, argv);

  if (absl::GetFlag(FLAGS_list_passes)) {
    absl::StatusOr<xls::OptFlagsProto> opt_flags =
        xls::GetOptFlags(std::nullopt);
    if (!opt_flags.ok()) {
      return xls::ExitStatus(opt_flags.status());
    }
    const absl::optional_ref<const xls::OptimizationPipelineProto>
        custom_registry =
            opt_flags->has_custom_registry()
                ? absl::optional_ref<const xls::OptimizationPipelineProto>(
                      opt_flags->custom_registry())
                : std::nullopt;
    absl::StatusOr<std::string> available_passes =
        xls::GetAvailablePassesStr(custom_registry);
    if (!available_passes.ok()) {
      return xls::ExitStatus(available_passes.status());
    }
    std::cout << *available_passes;
    return 0;
  }
  if (absl::GetFlag(FLAGS_bisect_inject_passes).has_value() !=
      absl::GetFlag(FLAGS_bisect_inject_passes_count).has_value()) {
    LOG(QFATAL) << "Must set both --bisect_inject_passes and "
                   "--bisect_inject_passes_count or neither.";
  }
  if (positional_arguments.empty()) {
    LOG(QFATAL) << absl::StreamFormat("Expected invocation: %s <path>",
                                      argv[0]);
  }

  return xls::ExitStatus(xls::tools::RealMain(positional_arguments[0]));
}
