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

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/codegen_v_1_5/block_conversion_pass_pipeline.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/verilog_fuzzer/verilog_fuzz_domain.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/node.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AnyOf;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

MATCHER_P(HasVerilogText, text,
          absl::StrCat("Expected verilog text to match ",
                       testing::DescribeMatcher<std::string>(text))) {
  return testing::ExplainMatchResult(text, arg.codegen_result.verilog_text,
                                     result_listener);
}

void CodegenSucceedsForEveryFunctionWithNoPipelineLimit(
    VerilogGenerator verilog) {
  auto result = verilog.GenerateVerilog();
  EXPECT_THAT(result, IsOkAndHolds(HasVerilogText(Not(IsEmpty()))))
      << result.status();
}

FUZZ_TEST(CodegenFuzzTest, CodegenSucceedsForEveryFunctionWithNoPipelineLimit)
    .WithDomains(VerilogGeneratorDomain(
        IrFuzzDomain(), fuzztest::Just(DefaultSchedulingOptions()),
        fuzztest::Just(DefaultCodegenOptions())));

void CodegenSucceedsOrThrowsReasonableError(VerilogGenerator verilog) {
  // We check for success or expected errors here. The expected errors are:
  // - absl::NotFoundError("No delay estimator found named")- an
  //   incorrectly-named delay estimator in the scheduling options.
  // - absl::InternalError("Schedule does not meet timing")- the schedule does
  //   not meet the timing constraints.
  // - absl::ResourceExhaustedError("schedule")- one of a number of errors
  //   indicating that we couldn't produce a schedule.
  // - absl::InvalidArgumentError()- any of a number of invalid arguments
  //   (e.g. invalid IO constraints).
  // - absl::UnimplementedError()- when XLS is complete we'll remove this one :)
  // We don't expect:
  // - CHECK-fails, OOMs, etc.
  // - Random absl::InternalError(), or other "unexpected" errors.
  EXPECT_THAT(verilog.GenerateVerilog(),
              AnyOf(IsOkAndHolds(HasVerilogText(Not(IsEmpty()))),
                    StatusIs(absl::StatusCode::kNotFound,
                             HasSubstr("No delay estimator found named")),
                    StatusIs(absl::StatusCode::kInternal,
                             HasSubstr("Schedule does not meet timing")),
                    StatusIs(absl::StatusCode::kResourceExhausted,
                             HasSubstr("schedule")),
                    StatusIs(AnyOf(absl::StatusCode::kInvalidArgument,
                                   absl::StatusCode::kUnimplemented))));
}
FUZZ_TEST(CodegenFuzzTest, CodegenSucceedsOrThrowsReasonableError)
    .WithDomains(VerilogGeneratorDomain(IrFuzzDomain(),
                                        NoFdoSchedulingOptionsFlagsDomain(),
                                        CodegenFlagsDomain()));

TEST(CodegenFuzzTest, ValidSignalWithoutResetRegression) {
  auto package = Parser::ParsePackage(R"(package FuzzTest

top fn FuzzTest(p0: bits[64] id=1) -> bits[64] {
  ret identity.2: bits[64] = identity(p0, id=2)
}
)");
  ASSERT_TRUE(package.ok()) << package.status();

  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();
  codegen_options.set_input_valid_signal("in_valid");
  codegen_options.set_output_valid_signal("out_valid");
  codegen_options.clear_reset();

  VerilogGenerator verilog = VerilogGenerator{
      .package = *std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CodegenFuzzTest, InvalidOutputPortNameRegression) {
  auto package = Parser::ParsePackage(R"(package FuzzTest

top fn FuzzTest(p0: bits[64] id=1) -> bits[64] {
  ret identity.2: bits[64] = identity(p0, id=2)
}
)");
  ASSERT_TRUE(package.ok()) << package.status();

  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();
  codegen_options.set_codegen_version(
      CodegenVersionProto::CODEGEN_VERSION_ONE_DOT_ZERO);
  codegen_options.set_generator(GeneratorKind::GENERATOR_KIND_PIPELINE);
  codegen_options.set_output_port_name("1invalid_port_name");

  VerilogGenerator verilog = VerilogGenerator{
      .package = *std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CodegenFuzzTest, ZeroWidthReservedKeywordOutputPortNameRegression) {
  auto package = std::make_unique<Package>("FuzzTest");
  FunctionBuilder fb("FuzzTest", package.get());
  fb.Tuple({});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK(package->SetTop(f));

  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();
  codegen_options.set_codegen_version(
      CodegenVersionProto::CODEGEN_VERSION_ONE_DOT_FIVE);
  codegen_options.set_generator(GeneratorKind::GENERATOR_KIND_COMBINATIONAL);
  codegen_options.set_output_port_name("scheduled_fn");

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(), IsOk());
}

// Builds a package where the callee appears before the top function in
// package->functions(), matching GenIrNodesPass order.
absl::StatusOr<std::shared_ptr<Package>> MakeMultiFunctionPackageWithInvoke() {
  auto package = std::make_shared<Package>("FuzzTest");
  FunctionBuilder callee_fb("child_function_1", package.get());
  BValue a = callee_fb.Param("callee_in", package->GetBitsType(8));
  callee_fb.Add(a, callee_fb.Literal(UBits(1, 8)));
  XLS_ASSIGN_OR_RETURN(Function * callee, callee_fb.Build());

  FunctionBuilder top_fb("FuzzTest", package.get());
  BValue x = top_fb.Param("top_in", package->GetBitsType(8));
  top_fb.Invoke({x}, callee);
  XLS_ASSIGN_OR_RETURN(Function * top, top_fb.Build());
  XLS_RETURN_IF_ERROR(package->SetTop(top));
  return package;
}

TEST(CodegenFuzzTest, MultiFunctionPackageWithInvokeCombinational) {
  XLS_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Package> package,
                           MakeMultiFunctionPackageWithInvoke());
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();
  codegen_options.set_generator(GeneratorKind::GENERATOR_KIND_COMBINATIONAL);

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = DefaultSchedulingOptions(),
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(),
              IsOkAndHolds(HasVerilogText(HasSubstr("top_in"))));
}

TEST(CodegenFuzzTest, MultiFunctionPackageWithInvokeZeroOptLevel) {
  XLS_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Package> package,
                           MakeMultiFunctionPackageWithInvoke());
  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  scheduling_options.set_opt_level(0);
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();
  codegen_options.set_generator(GeneratorKind::GENERATOR_KIND_PIPELINE);

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(),
              IsOkAndHolds(HasVerilogText(HasSubstr("top_in"))));
}

TEST(CodegenFuzzTest, PrepareForCodegenInlinesAndPrunesDeadFunctions) {
  XLS_ASSERT_OK_AND_ASSIGN(std::shared_ptr<Package> package,
                           MakeMultiFunctionPackageWithInvoke());
  FunctionBuilder dead_fb("dead_helper", package.get());
  dead_fb.Literal(UBits(42, 8));
  XLS_ASSERT_OK(dead_fb.Build().status());

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = DefaultSchedulingOptions(),
      .codegen_options = DefaultCodegenOptions(),
  };
  XLS_ASSERT_OK(verilog.PrepareForCodegen());

  EXPECT_THAT(verilog.package->functions(), SizeIs(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top, verilog.package->GetTopAsFunction());
  EXPECT_EQ(top->name(), "FuzzTest");
  for (Node* node : top->nodes()) {
    EXPECT_NE(node->op(), Op::kInvoke);
  }
}

TEST(CodegenFuzzTest, LargeAdditionalInputDelayDoesNotOverflowRegression) {
  auto package = std::make_shared<Package>("FuzzTest");
  FunctionBuilder fb("FuzzTest", package.get());
  BValue p0 = fb.Param("p0", package->GetBitsType(64));
  fb.Negate(p0);
  XLS_ASSERT_OK(fb.Build().status());

  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  scheduling_options.set_additional_input_delay_ps(
      std::numeric_limits<int64_t>::max());
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CodegenFuzzTest, NegativeAdditionalInputDelayRejectedRegression) {
  auto package = std::make_shared<Package>("FuzzTest");
  FunctionBuilder fb("FuzzTest", package.get());
  BValue p0 = fb.Param("p0", package->GetBitsType(64));
  fb.Negate(p0);
  XLS_ASSERT_OK(fb.Build().status());

  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  scheduling_options.set_additional_input_delay_ps(-1);
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  EXPECT_THAT(verilog.GenerateVerilog(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(CodegenFuzzTest,
     LargeClockPeriodWithClockMarginDoesNotOverflowRegression) {
  auto package = std::make_shared<Package>("FuzzTest");
  FunctionBuilder fb("FuzzTest", package.get());
  BValue p0 = fb.Param("p0", package->GetBitsType(64));
  fb.Identity(p0);
  XLS_ASSERT_OK(fb.Build().status());

  SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
  scheduling_options.set_clock_period_ps(std::numeric_limits<int64_t>::max());
  scheduling_options.set_clock_margin_percent(1);
  CodegenFlagsProto codegen_options = DefaultCodegenOptions();

  VerilogGenerator verilog = VerilogGenerator{
      .package = std::move(package),
      .scheduling_options = scheduling_options,
      .codegen_options = codegen_options,
  };
  CodegenSucceedsOrThrowsReasonableError(verilog);
}

TEST(CodegenFuzzTest, ResetSameAsClockRegression) {
  for (CodegenVersionProto version :
       {CodegenVersionProto::CODEGEN_VERSION_ONE_DOT_ZERO,
        CodegenVersionProto::CODEGEN_VERSION_ONE_DOT_FIVE,
        CodegenVersionProto::CODEGEN_VERSION_TWO_DOT_ZERO}) {
    SCOPED_TRACE(CodegenVersionProto_Name(version));
    auto package = std::make_unique<Package>("FuzzTest");
    FunctionBuilder fb("FuzzTest", package.get());
    fb.Param("p0", package->GetBitsType(64));
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
    XLS_ASSERT_OK(package->SetTop(f));

    SchedulingOptionsFlagsProto scheduling_options = DefaultSchedulingOptions();
    scheduling_options.set_pipeline_stages(1);
    CodegenFlagsProto codegen_options = DefaultCodegenOptions();
    codegen_options.set_generator(GeneratorKind::GENERATOR_KIND_PIPELINE);
    codegen_options.set_reset("clk");
    codegen_options.set_codegen_version(version);

    VerilogGenerator verilog{
        .package = std::move(package),
        .scheduling_options = scheduling_options,
        .codegen_options = codegen_options,
    };
    EXPECT_THAT(verilog.GenerateVerilog(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("already contains a port named clk")));
  }
}

}  // namespace
}  // namespace xls
