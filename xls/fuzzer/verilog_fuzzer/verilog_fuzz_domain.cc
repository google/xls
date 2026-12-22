// Copyright 2025 The XLS Authors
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

#include "xls/fuzzer/verilog_fuzzer/verilog_fuzz_domain.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "xls/common/fuzzing/fuzztest.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/logging/log_lines.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/ir/package.h"
#include "xls/passes/dfe_pass.h"
#include "xls/passes/inlining_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/public/runtime_codegen_actions.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls {

fuzztest::Domain<VerilogGenerator> VerilogGeneratorDomain(
    fuzztest::Domain<std::shared_ptr<Package>>&& package_domain,
    fuzztest::Domain<SchedulingOptionsFlagsProto>&& scheduling_options,
    fuzztest::Domain<CodegenFlagsProto>&& codegen_options) {
  return fuzztest::StructOf<VerilogGenerator>(std::move(package_domain),
                                              std::move(scheduling_options),
                                              std::move(codegen_options));
}

absl::Status VerilogGenerator::PrepareForCodegen() {
  XLS_RET_CHECK(package != nullptr);
  // IrFuzzDomain() sets the top to the generated function (any other functions
  // are its callees). Otherwise, make the first function the top-level module.
  if (!package->GetTop().has_value()) {
    XLS_RET_CHECK_GE(package->functions().size(), 1)
        << "We expect IrFuzzDomain() to return a package with at least one "
           "function.\n"
        << package->DumpIr();
    XLS_RETURN_IF_ERROR(package->SetTop(package->functions().front().get()))
        << "Failed to set top-level module in:\n"
        << package->DumpIr();
  }

  // Codegen requires non-FFI invokes to be inlined beforehand (as opt_main
  // does). ScheduleAndCodegenPackage skips scheduling-opt (and thus inlining)
  // for combinational codegen and when opt_level <= 0. Prune unreachable
  // functions before full inlining, then remove the inlined callees afterward.
  OptimizationCompoundPass inline_pass("inline_for_codegen",
                                       "Inline non-FFI invokes before codegen");
  inline_pass.Add<DeadFunctionEliminationPass>();
  inline_pass.Add<InliningPass>(InliningPass::InlineDepth::kFull);
  inline_pass.Add<DeadFunctionEliminationPass>();
  PassResults pass_results;
  OptimizationContext opt_context;
  return inline_pass.Run(package.get(), {}, &pass_results, opt_context)
      .status();
}

absl::StatusOr<ScheduleAndCodegenResult> VerilogGenerator::GenerateVerilog() {
  XLS_RETURN_IF_ERROR(PrepareForCodegen());

  XLS_ASSIGN_OR_RETURN(auto result,
                       ScheduleAndCodegenPackage(
                           package.get(), scheduling_options, codegen_options,
                           /*with_delay_model=*/true),
                       _ << " while scheduling and codegening package:\n"
                         << package->DumpIr());

  if (VLOG_IS_ON(2)) {
    XLS_LOG_LINES(INFO, package->DumpIr());
    XLS_LOG_LINES(INFO, result.codegen_result.verilog_text);
  }

  return std::move(result);
}

namespace internal {
std::string UnwrapStatusOrVerilog(
    const absl::StatusOr<ScheduleAndCodegenResult>& verilog) {
  CHECK_OK(verilog.status());
  return verilog->codegen_result.verilog_text;
}
absl::StatusOr<ScheduleAndCodegenResult> DoGenerateVerilog(
    VerilogGenerator verilog) {
  return verilog.GenerateVerilog();
}
}  // namespace internal

fuzztest::Domain<std::string> VerilogFuzzDomain(
    SchedulingOptionsFlagsProto scheduling_options,
    CodegenFlagsProto codegen_options) {
  return fuzztest::Map(
      &internal::UnwrapStatusOrVerilog,
      fuzztest::Filter(
          [](const absl::StatusOr<ScheduleAndCodegenResult>& verilog) {
            return verilog.ok();
          },
          fuzztest::Map(internal::DoGenerateVerilog,
                        VerilogGeneratorDomain(
                            IrFuzzDomain(), fuzztest::Just(scheduling_options),
                            fuzztest::Just(codegen_options)))));
}

fuzztest::Domain<CodegenFlagsProto> CodegenFlagsDomain() {
  return fuzztest::Arbitrary<CodegenFlagsProto>()
      .WithEnumFieldAlwaysSet(
          "codegen_version",
          fuzztest::ElementOf<int>(
              {CodegenVersionProto::CODEGEN_VERSION_ONE_DOT_ZERO,
               CodegenVersionProto::CODEGEN_VERSION_ONE_DOT_FIVE,
               CodegenVersionProto::CODEGEN_VERSION_TWO_DOT_ZERO}))
      .WithEnumFieldAlwaysSet(
          "generator", fuzztest::ElementOf<int>(
                           {GeneratorKind::GENERATOR_KIND_PIPELINE,
                            GeneratorKind::GENERATOR_KIND_COMBINATIONAL}))
      // We don't set this field because we set "top" via the IR domain.
      .WithFieldUnset("top")
      .WithFieldUnset("ir_dump_path");
}

fuzztest::Domain<SchedulingOptionsFlagsProto>
NoFdoSchedulingOptionsFlagsDomain() {
  return fuzztest::Arbitrary<SchedulingOptionsFlagsProto>()
      .WithInt64Field("pipeline_stages", fuzztest::InRange<int64_t>(0, 1000))
      .WithFieldUnset("use_fdo")
      .WithFieldUnset("fdo_iteration_number")
      .WithFieldUnset("fdo_delay_driven_path_number")
      .WithFieldUnset("fdo_fanout_driven_path_number")
      .WithFieldUnset("fdo_refinement_stochastic_ratio")
      .WithFieldUnset("fdo_path_evaluate_strategy")
      .WithFieldUnset("fdo_synthesizer_name")
      .WithFieldUnset("fdo_yosys_path")
      .WithFieldUnset("fdo_sta_path")
      .WithFieldUnset("fdo_synthesis_libraries")
      .WithFieldUnset("fdo_default_driver_cell")
      .WithFieldUnset("fdo_default_load")
      // Arbitrary solver limits (e.g., objective_limit=0, iteration_limit=1)
      // and negative solution tolerances intentionally return INTERNAL errors
      // from SDCScheduler.
      .WithFieldUnset("solve_parameters")
      .WithFieldUnset("sdc_solution_tolerance");
}

SchedulingOptionsFlagsProto DefaultSchedulingOptions() {
  SchedulingOptionsFlagsProto scheduling_options;
  scheduling_options.set_delay_model("sky130");
  scheduling_options.set_pipeline_stages(10);

  return scheduling_options;
}

CodegenFlagsProto DefaultCodegenOptions() {
  CodegenFlagsProto codegen_options = CodegenFlagsProto::default_instance();
  codegen_options.clear_top();
  codegen_options.set_generator(GENERATOR_KIND_PIPELINE);
  codegen_options.set_module_name(kTop);
  codegen_options.set_flop_inputs(false);
  codegen_options.set_flop_outputs(false);
  return codegen_options;
}

}  // namespace xls
