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

#include "xls/tools/codegen.h"

#include <memory>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/codegen_result.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/block.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/scheduling/scheduling_result.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;

class CodegenTest : public IrTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<VerifiedPackage>> CreateAddXYPackage(
      std::string_view fn_name = "simple") {
    std::unique_ptr<VerifiedPackage> p = CreatePackage();
    FunctionBuilder fb(fn_name, p.get());
    fb.Add(fb.Param("x", p->GetBitsType(8)), fb.Param("y", p->GetBitsType(8)));
    XLS_ASSIGN_OR_RETURN(Function * f, fb.Build());
    XLS_RETURN_IF_ERROR(p->SetTop(f));
    return p;
  }
};

TEST_F(CodegenTest, PipelineFailsEarlyWithoutPipelineStagesOrClockPeriod) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedPackage> p,
                           CreateAddXYPackage());
  CodegenFlagsProto codegen_flags;
  codegen_flags.set_generator(GENERATOR_KIND_PIPELINE);
  // Leave delay_model unset too so this verifies timing options are validated
  // before delay model setup.
  SchedulingOptionsFlagsProto scheduling_flags;

  EXPECT_THAT(ScheduleAndCodegen(p.get(), scheduling_flags, codegen_flags,
                                 /*with_delay_model=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--pipeline_stages"),
                             HasSubstr("--clock_period_ps"))));
}

TEST_F(CodegenTest, PipelineRejectsNegativeTimingOptions) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedPackage> p,
                           CreateAddXYPackage());
  CodegenFlagsProto codegen_flags;
  codegen_flags.set_generator(GENERATOR_KIND_PIPELINE);

  SchedulingOptionsFlagsProto bad_stages;
  bad_stages.set_delay_model("unit");
  bad_stages.set_pipeline_stages(-1);
  EXPECT_THAT(ScheduleAndCodegen(p.get(), bad_stages, codegen_flags,
                                 /*with_delay_model=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--pipeline_stages must be positive")));

  SchedulingOptionsFlagsProto bad_clock;
  bad_clock.set_delay_model("unit");
  bad_clock.set_clock_period_ps(-100);
  EXPECT_THAT(ScheduleAndCodegen(p.get(), bad_clock, codegen_flags,
                                 /*with_delay_model=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--clock_period_ps must be positive")));
}

TEST_F(CodegenTest, CombinationalDoesNotRequireTimingOptions) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedPackage> p,
                           CreateAddXYPackage());
  CodegenFlagsProto codegen_flags;
  codegen_flags.set_generator(GENERATOR_KIND_COMBINATIONAL);
  SchedulingOptionsFlagsProto scheduling_flags;

  XLS_EXPECT_OK(ScheduleAndCodegen(p.get(), scheduling_flags, codegen_flags,
                                   /*with_delay_model=*/false));
}

TEST_F(CodegenTest, CodegenOptionsFromProtoPropagatesMaxTraceVerbosity) {
  CodegenFlagsProto proto;
  proto.set_max_trace_verbosity(3);

  XLS_ASSERT_OK_AND_ASSIGN(verilog::CodegenOptions options,
                           CodegenOptionsFromProto(proto));
  EXPECT_EQ(options.max_trace_verbosity(), 3);
}

TEST_F(CodegenTest, CodegenOptionsFromProtoPropagatesPreservePorts) {
  CodegenFlagsProto default_proto;
  XLS_ASSERT_OK_AND_ASSIGN(verilog::CodegenOptions default_options,
                           CodegenOptionsFromProto(default_proto));
  EXPECT_TRUE(default_options.preserve_ports());

  CodegenFlagsProto disabled_proto;
  disabled_proto.set_preserve_ports(false);
  XLS_ASSERT_OK_AND_ASSIGN(verilog::CodegenOptions disabled_options,
                           CodegenOptionsFromProto(disabled_proto));
  EXPECT_FALSE(disabled_options.preserve_ports());
}

TEST_F(CodegenTest, CodegenOptionsFromProtoAddInvariantAssertions) {
  for (GeneratorKind kind :
       {GENERATOR_KIND_COMBINATIONAL, GENERATOR_KIND_PIPELINE}) {
    CodegenFlagsProto default_proto;
    default_proto.set_generator(kind);
    XLS_ASSERT_OK_AND_ASSIGN(verilog::CodegenOptions default_options,
                             CodegenOptionsFromProto(default_proto));
    EXPECT_TRUE(default_options.add_invariant_assertions());

    CodegenFlagsProto disabled_proto;
    disabled_proto.set_generator(kind);
    disabled_proto.set_add_invariant_assertions(false);
    XLS_ASSERT_OK_AND_ASSIGN(verilog::CodegenOptions disabled_options,
                             CodegenOptionsFromProto(disabled_proto));
    EXPECT_FALSE(disabled_options.add_invariant_assertions());
  }
}

TEST_F(CodegenTest, RejectsInvalidModuleNameByDefault) {
  for (std::string_view bad_name : {"foo.bar", "42mod", "logic", "module"}) {
    CodegenFlagsProto proto;
    proto.set_generator(GENERATOR_KIND_COMBINATIONAL);
    proto.set_use_system_verilog(false);
    proto.set_module_name(bad_name);
    EXPECT_THAT(
        CodegenOptionsFromProto(proto),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("not a valid SystemVerilog identifier"),
                       HasSubstr("--allow_invalid_module_name"))));
  }
}

TEST_F(CodegenTest, ScheduleAndCodegenRejectsInvalidTopNameWithoutOverride) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedPackage> p,
                           CreateAddXYPackage(/*fn_name=*/"logic"));
  CodegenFlagsProto codegen_flags;
  codegen_flags.set_generator(GENERATOR_KIND_COMBINATIONAL);
  codegen_flags.set_use_system_verilog(false);
  SchedulingOptionsFlagsProto scheduling_flags;

  EXPECT_THAT(ScheduleAndCodegen(p.get(), scheduling_flags, codegen_flags,
                                 /*with_delay_model=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Module name `logic`")));

  // Overriding with a valid --module_name succeeds.
  codegen_flags.set_module_name("valid_top");
  XLS_ASSERT_OK_AND_ASSIGN(
      (std::pair<SchedulingResult, verilog::CodegenResult> result),
      ScheduleAndCodegen(p.get(), scheduling_flags, codegen_flags,
                         /*with_delay_model=*/false));
  EXPECT_EQ(result.second.signature.module_name(), "valid_top");
}

TEST_F(CodegenTest, AllowInvalidModuleNameSuppressesValidationError) {
  for (CodegenVersionProto version :
       {CODEGEN_VERSION_ONE_DOT_ZERO, CODEGEN_VERSION_ONE_DOT_FIVE,
        CODEGEN_VERSION_TWO_DOT_ZERO}) {
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedPackage> p,
                             CreateAddXYPackage());
    CodegenFlagsProto codegen_flags;
    codegen_flags.set_generator(GENERATOR_KIND_COMBINATIONAL);
    codegen_flags.set_codegen_version(version);
    codegen_flags.set_use_system_verilog(false);
    codegen_flags.set_module_name("logic");
    SchedulingOptionsFlagsProto scheduling_flags;

    EXPECT_THAT(ScheduleAndCodegen(p.get(), scheduling_flags, codegen_flags,
                                   /*with_delay_model=*/false),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Module name `logic`")));

    codegen_flags.set_allow_invalid_module_name(true);
    XLS_ASSERT_OK_AND_ASSIGN(
        (std::pair<SchedulingResult, verilog::CodegenResult> result),
        ScheduleAndCodegen(p.get(), scheduling_flags, codegen_flags,
                           /*with_delay_model=*/false));
    EXPECT_EQ(result.second.signature.module_name(), "logic_");
  }
}

TEST_F(CodegenTest, BlockToVerilogValidatesBlockName) {
  std::unique_ptr<VerifiedPackage> p = CreatePackage();
  BlockBuilder bb("logic", p.get());
  BValue x = bb.InputPort("x", p->GetBitsType(8));
  bb.OutputPort("out", x);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());
  XLS_ASSERT_OK(p->SetTop(block));

  CodegenFlagsProto codegen_flags;
  codegen_flags.set_use_system_verilog(false);
  EXPECT_THAT(
      BlockToVerilog(p.get(), codegen_flags),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("Module name `logic`"),
                     HasSubstr("Rename the top block to a valid identifier"),
                     Not(HasSubstr("--module_name")))));

  codegen_flags.set_allow_invalid_module_name(true);
  XLS_ASSERT_OK_AND_ASSIGN(verilog::CodegenResult result,
                           BlockToVerilog(p.get(), codegen_flags));
  EXPECT_THAT(result.verilog_text, HasSubstr("module logic_("));
}

}  // namespace
}  // namespace xls
