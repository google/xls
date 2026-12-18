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

#include "xls/tools/opt.h"

#include <memory>
#include <optional>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/package.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/optimization_pass_registry.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/io_constraint.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/tools/opt_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls::tools {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::VariantWith;

class CaptureSchedulingOptionsPass : public OptimizationPass {
 public:
  explicit CaptureSchedulingOptionsPass(
      std::optional<SchedulingOptions>* captured)
      : OptimizationPass("capture_sched", "Capture Scheduling Options"),
        captured_(captured) {}

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* ir, const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) const override {
    if (auto ext = options.GetExtension<SchedulingOptionsExtension>();
        ext.has_value()) {
      *captured_ = ext->options();
    }
    return false;
  }

 private:
  std::optional<SchedulingOptions>* const captured_;
};

class CaptureSchedulingOptionsDecorator : public PassRegistryDecorator {
 public:
  explicit CaptureSchedulingOptionsDecorator(
      std::optional<SchedulingOptions>* captured)
      : captured_(captured) {}

  absl::StatusOr<std::unique_ptr<OptimizationPassRegistry>> Decorate(
      const OptimizationPassRegistry& registry) override {
    auto decorated =
        std::make_unique<OptimizationPassRegistry>(registry.OverridableClone());
    XLS_RETURN_IF_ERROR(decorated->Register(
        "capture_sched",
        optimization_registry::internal::Pass<CaptureSchedulingOptionsPass>(
            *decorated, captured_)));
    return decorated;
  }

 private:
  std::optional<SchedulingOptions>* const captured_;
};

absl::StatusOr<std::unique_ptr<Package>> CreateTrivialPackage() {
  auto package = std::make_unique<Package>("test_package");
  FunctionBuilder fb("main", package.get());
  fb.Literal(UBits(42, 32));
  XLS_ASSIGN_OR_RETURN(Function * f, fb.Build());
  XLS_RETURN_IF_ERROR(package->SetTop(f));
  return package;
}

OptFlagsProto BaseOptFlags() {
  OptFlagsProto proto;
  proto.set_area_model("");
  proto.mutable_pipeline()->mutable_top()->set_pass_name("capture_sched");
  return proto;
}

TEST(OptTest, PopulatesValidSchedulingOptionsExtension) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto sched;
  sched.set_clock_period_ps(1250);
  sched.set_pipeline_stages(4);
  sched.add_io_constraints("in_ch:recv:out_ch:send:0:2");

  std::optional<SchedulingOptions> captured;
  CaptureSchedulingOptionsDecorator decorator(&captured);
  XLS_ASSERT_OK(
      OptimizeIrForTop(package.get(), proto, sched, /*metadata=*/nullptr,
                       OptModifiers{.registry_decorator = &decorator}));

  ASSERT_TRUE(captured.has_value());
  EXPECT_EQ(captured->clock_period_ps(), 1250);
  EXPECT_EQ(captured->pipeline_stages(), 4);
  EXPECT_THAT(captured->constraints(),
              Contains(VariantWith<IOConstraint>(
                  IOConstraint("in_ch", IODirection::kReceive, "out_ch",
                               IODirection::kSend, 0, 2))));
}

TEST(OptTest, IgnoresZeroClockPeriodAndPipelineStages) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto sched;
  sched.set_clock_period_ps(0);
  sched.set_pipeline_stages(0);

  std::optional<SchedulingOptions> captured;
  CaptureSchedulingOptionsDecorator decorator(&captured);
  XLS_ASSERT_OK(
      OptimizeIrForTop(package.get(), proto, sched, /*metadata=*/nullptr,
                       OptModifiers{.registry_decorator = &decorator}));

  ASSERT_TRUE(captured.has_value());
  EXPECT_EQ(captured->clock_period_ps(), std::nullopt);
  EXPECT_EQ(captured->pipeline_stages(), std::nullopt);
  EXPECT_THAT(captured->constraints(),
              Not(Contains(VariantWith<IOConstraint>(_))));
}

TEST(OptTest, RejectsNegativeClockPeriodPs) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto sched;
  sched.set_clock_period_ps(-100);

  std::optional<SchedulingOptions> captured;
  CaptureSchedulingOptionsDecorator decorator(&captured);
  EXPECT_THAT(OptimizeIrForTop(package.get(), proto, sched,
                               /*metadata=*/nullptr,
                               OptModifiers{.registry_decorator = &decorator}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid negative clock_period_ps")));
}

TEST(OptTest, RejectsNegativePipelineStages) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto sched;
  sched.set_pipeline_stages(-2);

  std::optional<SchedulingOptions> captured;
  CaptureSchedulingOptionsDecorator decorator(&captured);
  EXPECT_THAT(OptimizeIrForTop(package.get(), proto, sched,
                               /*metadata=*/nullptr,
                               OptModifiers{.registry_decorator = &decorator}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid negative pipeline_stages")));
}

TEST(OptTest, RejectsMalformedIOConstraint) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto sched;
  sched.add_io_constraints("not_a_constraint");

  std::optional<SchedulingOptions> captured;
  CaptureSchedulingOptionsDecorator decorator(&captured);
  EXPECT_THAT(OptimizeIrForTop(package.get(), proto, sched,
                               /*metadata=*/nullptr,
                               OptModifiers{.registry_decorator = &decorator}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xls::tools
