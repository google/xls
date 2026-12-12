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
#include <utility>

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
#include "xls/tools/opt_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls::tools {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

class CaptureTimingConstraintsPass : public OptimizationPass {
 public:
  explicit CaptureTimingConstraintsPass(
      OptimizationPassOptions::TimingConstraints* captured)
      : OptimizationPass("capture_timing", "Capture Timing Constraints"),
        captured_(captured) {}

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* ir, const OptimizationPassOptions& options, PassResults* results,
      OptimizationContext& context) const override {
    *captured_ = options.timing_constraints;
    return false;
  }

 private:
  OptimizationPassOptions::TimingConstraints* const captured_;
};

class CaptureTimingConstraintsDecorator : public PassRegistryDecorator {
 public:
  explicit CaptureTimingConstraintsDecorator(
      OptimizationPassOptions::TimingConstraints* captured)
      : captured_(captured) {}

  absl::StatusOr<std::unique_ptr<OptimizationPassRegistry>> Decorate(
      const OptimizationPassRegistry& registry) override {
    auto decorated =
        std::make_unique<OptimizationPassRegistry>(registry.OverridableClone());
    XLS_RETURN_IF_ERROR(decorated->Register(
        "capture_timing",
        optimization_registry::internal::Pass<CaptureTimingConstraintsPass>(
            *decorated, captured_)));
    return decorated;
  }

 private:
  OptimizationPassOptions::TimingConstraints* const captured_;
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
  proto.mutable_pipeline()->mutable_top()->set_pass_name("capture_timing");
  return proto;
}

TEST(OptTest, PopulatesValidTimingConstraintsFromSchedulingOptions) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto* sched = proto.mutable_scheduling_options();
  sched->set_clock_period_ps(1250);
  sched->set_pipeline_stages(4);
  sched->add_io_constraints("in_ch:recv:out_ch:send:0:2");

  OptimizationPassOptions::TimingConstraints captured;
  CaptureTimingConstraintsDecorator decorator(&captured);
  XLS_ASSERT_OK(
      OptimizeIrForTop(package.get(), proto, /*metadata=*/nullptr,
                       OptModifiers{.registry_decorator = &decorator}));

  EXPECT_EQ(captured.clock_period_ps, 1250);
  EXPECT_EQ(captured.pipeline_stages, 4);
  EXPECT_THAT(captured.io_constraints,
              ElementsAre(IOConstraint("in_ch", IODirection::kReceive, "out_ch",
                                       IODirection::kSend, 0, 2)));
}

TEST(OptTest, IgnoresZeroClockPeriodAndPipelineStages) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  SchedulingOptionsFlagsProto* sched = proto.mutable_scheduling_options();
  sched->set_clock_period_ps(0);
  sched->set_pipeline_stages(0);

  OptimizationPassOptions::TimingConstraints captured;
  CaptureTimingConstraintsDecorator decorator(&captured);
  XLS_ASSERT_OK(
      OptimizeIrForTop(package.get(), proto, /*metadata=*/nullptr,
                       OptModifiers{.registry_decorator = &decorator}));

  EXPECT_EQ(captured.clock_period_ps, std::nullopt);
  EXPECT_EQ(captured.pipeline_stages, std::nullopt);
  EXPECT_TRUE(captured.io_constraints.empty());
}

TEST(OptTest, RejectsNegativeClockPeriodPs) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  proto.mutable_scheduling_options()->set_clock_period_ps(-100);

  OptimizationPassOptions::TimingConstraints captured;
  CaptureTimingConstraintsDecorator decorator(&captured);
  EXPECT_THAT(OptimizeIrForTop(package.get(), proto, /*metadata=*/nullptr,
                               OptModifiers{.registry_decorator = &decorator}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid negative clock_period_ps")));
}

TEST(OptTest, RejectsNegativePipelineStages) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  proto.mutable_scheduling_options()->set_pipeline_stages(-2);

  OptimizationPassOptions::TimingConstraints captured;
  CaptureTimingConstraintsDecorator decorator(&captured);
  EXPECT_THAT(OptimizeIrForTop(package.get(), proto, /*metadata=*/nullptr,
                               OptModifiers{.registry_decorator = &decorator}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid negative pipeline_stages")));
}

TEST(OptTest, RejectsMalformedIOConstraint) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           CreateTrivialPackage());
  OptFlagsProto proto = BaseOptFlags();
  proto.mutable_scheduling_options()->add_io_constraints("not_a_constraint");

  OptimizationPassOptions::TimingConstraints captured;
  CaptureTimingConstraintsDecorator decorator(&captured);
  EXPECT_THAT(OptimizeIrForTop(package.get(), proto, /*metadata=*/nullptr,
                               OptModifiers{.registry_decorator = &decorator}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xls::tools
