// Copyright 2024 The XLS Authors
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

#include "xls/scheduling/scheduling_options.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/status/matchers.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/function_base.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/op.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/io_constraint.h"
#include "xls/scheduling/scheduling_pass.h"
#include "xls/scheduling/scheduling_pass_pipeline.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::FloatEq;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::testing::VariantWith;
using SchedulingOptionsTest = IrTestBase;

int64_t NumberOfOp(FunctionBase* f, Op op) {
  int64_t result = 0;
  for (Node* node : f->nodes()) {
    if (node->op() == op) {
      ++result;
    }
  }
  return result;
}

TEST_F(SchedulingOptionsTest, MergeOnMutualExclusion) {
  SchedulingOptionsFlagsProto proto;
  proto.set_merge_on_mutual_exclusion(true);
  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions options_true,
                           SetUpSchedulingOptions(proto, /*p=*/nullptr));
  EXPECT_TRUE(options_true.merge_on_mutual_exclusion());

  proto.set_merge_on_mutual_exclusion(false);
  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions options_false,
                           SetUpSchedulingOptions(proto, /*p=*/nullptr));
  EXPECT_FALSE(options_false.merge_on_mutual_exclusion());
}

class MergeOnMutualExclusionAffectsPipelineTest
    : public IrTestBase,
      public ::testing::WithParamInterface<bool> {};

TEST_P(MergeOnMutualExclusionAffectsPipelineTest,
       MergeOnMutualExclusionAffectsPipeline) {
  const bool merge_on_mutual_exclusion = GetParam();

  constexpr std::string_view kTwoSendsIr = R"(
package test_module
chan test_channel(bits[32], id=0, kind=streaming, ops=send_only, flow_control=ready_valid)
top proc main(__state: bits[1], init={0}) {
  not_st: bits[1] = not(__state)
  lit50: bits[32] = literal(value=50)
  lit60: bits[32] = literal(value=60)
  tok: token = literal(value=token)
  send0: token = send(tok, lit50, predicate=__state, channel=test_channel)
  send1: token = send(tok, lit60, predicate=not_st, channel=test_channel)
  after_all_0: token = after_all(send0, send1)
  next (not_st)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto p, ParsePackage(kTwoSendsIr));
  SchedulingOptionsFlagsProto proto;
  proto.set_delay_model("unit");
  proto.set_merge_on_mutual_exclusion(merge_on_mutual_exclusion);
  proto.set_pipeline_stages(1);
  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions options,
                           SetUpSchedulingOptions(proto, p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           SetUpDelayEstimator(proto));
  OptimizationContext opt_ctx;
  SchedulingPassOptions pass_options{.scheduling_options = options,
                                     .delay_estimator = estimator};
  SchedulingContext sched_ctx =
      SchedulingContext::CreateForWholePackage(p.get());
  PassResults results;
  XLS_ASSERT_OK(CreateSchedulingPassPipeline(opt_ctx, options)
                    ->Run(p.get(), pass_options, &results, sched_ctx));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), merge_on_mutual_exclusion ? 1 : 2);
}

INSTANTIATE_TEST_SUITE_P(
    MergeOnMutualExclusionAffectsPipelineTestInstance,
    MergeOnMutualExclusionAffectsPipelineTest, ::testing::Bool(),
    [](const ::testing::TestParamInfo<
        MergeOnMutualExclusionAffectsPipelineTest::ParamType>& info) {
      return info.param ? "Merge" : "NoMerge";
    });

TEST_F(SchedulingOptionsTest, SetUpSchedulingOptionsWithArcThroughput) {
  SchedulingOptionsFlagsProto proto;
  XLS_ASSERT_OK(
      ParseTextProto(R"pb(
                       default_arc_worst_case_throughput: 3
                       arc_worst_case_throughput {
                         key: "L_W1"
                         value { read_to_throughput { key: "L_R1" value: 1 } }
                       }
                       arc_worst_case_throughput {
                         key: "L_W2"
                         value { read_to_throughput { key: "L_R2" value: 2 } }
                       }
                     )pb",
                     "", &proto));

  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions options,
                           SetUpSchedulingOptions(proto, /*p=*/nullptr));
  EXPECT_EQ(options.default_arc_worst_case_throughput(), 3);
  EXPECT_THAT(options.arc_worst_case_throughput(),
              UnorderedElementsAre(Pair(Pair("L_W1", "L_R1"), 1),
                                   Pair(Pair("L_W2", "L_R2"), 2)));
}

TEST_F(SchedulingOptionsTest, ValidatePipelineScheduleOptions) {
  EXPECT_THAT(ValidatePipelineScheduleOptions(SchedulingOptions()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--pipeline_stages"),
                             HasSubstr("--clock_period_ps"))));

  EXPECT_THAT(
      ValidatePipelineScheduleOptions(SchedulingOptions().pipeline_stages(0)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages must be positive")));
  EXPECT_THAT(ValidatePipelineScheduleOptions(
                  SchedulingOptions().pipeline_stages(-1).clock_period_ps(100)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--pipeline_stages must be positive")));

  EXPECT_THAT(
      ValidatePipelineScheduleOptions(SchedulingOptions().clock_period_ps(0)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--clock_period_ps must be positive")));
  EXPECT_THAT(ValidatePipelineScheduleOptions(
                  SchedulingOptions().pipeline_stages(2).clock_period_ps(-1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--clock_period_ps must be positive")));

  XLS_EXPECT_OK(
      ValidatePipelineScheduleOptions(SchedulingOptions().pipeline_stages(1)));
  XLS_EXPECT_OK(ValidatePipelineScheduleOptions(
      SchedulingOptions().clock_period_ps(500)));
  XLS_EXPECT_OK(ValidatePipelineScheduleOptions(
      SchedulingOptions().pipeline_stages(2).clock_period_ps(500)));
}

TEST_F(SchedulingOptionsTest, FindBoundsStrategyDefaultsToAsap) {
  EXPECT_EQ(SchedulingOptions().find_bounds_strategy(),
            SchedulingStrategy::ASAP);
  EXPECT_EQ(SchedulingOptions(SchedulingStrategy::SDC).find_bounds_strategy(),
            SchedulingStrategy::ASAP);
  EXPECT_EQ(SchedulingOptions(SchedulingStrategy::SDC, SchedulingStrategy::SDC)
                .find_bounds_strategy(),
            SchedulingStrategy::SDC);

  SchedulingOptionsFlagsProto proto;
  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions options,
                           SetUpSchedulingOptions(proto, /*p=*/nullptr));
  EXPECT_EQ(options.strategy(), SchedulingStrategy::SDC);
  EXPECT_EQ(options.find_bounds_strategy(), SchedulingStrategy::ASAP);

  proto.set_find_bounds_strategy(ProtoSchedulingStrategy::SCHEDULER_TYPE_SDC);
  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions sdc_bounds_options,
                           SetUpSchedulingOptions(proto, /*p=*/nullptr));
  EXPECT_EQ(sdc_bounds_options.find_bounds_strategy(), SchedulingStrategy::SDC);
}

TEST_F(SchedulingOptionsTest, SetUpSchedulingOptionsWithIOConstraints) {
  SchedulingOptionsFlagsProto proto;
  proto.add_io_constraints("foo:send:bar:recv:1:5");
  proto.add_io_constraints("baz:recv:qux:send:none:2");
  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptions options,
                           SetUpSchedulingOptions(proto, /*p=*/nullptr));
  EXPECT_THAT(
      options.constraints(),
      AllOf(
          Contains(VariantWith<IOConstraint>(IOConstraint(
              "foo", IODirection::kSend, "bar", IODirection::kReceive, 1, 5))),
          Contains(VariantWith<IOConstraint>(IOConstraint(
              "baz", IODirection::kReceive, "qux", IODirection::kSend,
              std::numeric_limits<int64_t>::min(), 2)))));

  SchedulingOptionsFlagsProto invalid_proto;
  invalid_proto.add_io_constraints("not_a_constraint");
  EXPECT_THAT(SetUpSchedulingOptions(invalid_proto, /*p=*/nullptr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Could not parse IO constraint")));
}

MATCHER_P(HasSdcSolutionTolerance, value, "") {
  return ::testing::ExplainMatchResult(value, arg.sdc_solution_tolerance(),
                                       result_listener);
}

MATCHER_P(HasDynamicThroughputObjectiveWeight, value, "") {
  return ::testing::ExplainMatchResult(
      value, arg.dynamic_throughput_objective_weight(), result_listener);
}

MATCHER_P(HasFdoRefinementStochasticRatio, value, "") {
  return ::testing::ExplainMatchResult(
      value, arg.fdo_refinement_stochastic_ratio(), result_listener);
}

TEST_F(SchedulingOptionsTest, SdcSolutionToleranceValidation) {
  auto set_up = [](double tolerance) {
    SchedulingOptionsFlagsProto proto;
    proto.set_sdc_solution_tolerance(tolerance);
    return SetUpSchedulingOptions(proto, /*p=*/nullptr);
  };
  auto is_invalid = StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("sdc_solution_tolerance"));

  EXPECT_THAT(set_up(-1.0), is_invalid);
  EXPECT_THAT(set_up(-std::numeric_limits<double>::infinity()), is_invalid);
  EXPECT_THAT(set_up(std::numeric_limits<double>::infinity()), is_invalid);
  EXPECT_THAT(set_up(std::numeric_limits<double>::quiet_NaN()), is_invalid);

  EXPECT_THAT(set_up(0.0), IsOkAndHolds(HasSdcSolutionTolerance(0.0)));
  EXPECT_THAT(set_up(1e-4), IsOkAndHolds(HasSdcSolutionTolerance(1e-4)));
  EXPECT_THAT(set_up(0.25), IsOkAndHolds(HasSdcSolutionTolerance(0.25)));
}

TEST_F(SchedulingOptionsTest, DynamicThroughputObjectiveWeightValidation) {
  auto set_up = [](double weight) {
    SchedulingOptionsFlagsProto proto;
    proto.set_dynamic_throughput_objective_weight(weight);
    return SetUpSchedulingOptions(proto, /*p=*/nullptr);
  };
  auto is_invalid = StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("dynamic_throughput_objective_weight"));

  EXPECT_THAT(set_up(-1.0), is_invalid);
  EXPECT_THAT(set_up(-std::numeric_limits<double>::infinity()), is_invalid);
  EXPECT_THAT(set_up(std::numeric_limits<double>::infinity()), is_invalid);
  EXPECT_THAT(set_up(std::numeric_limits<double>::quiet_NaN()), is_invalid);

  EXPECT_THAT(set_up(0.0),
              IsOkAndHolds(HasDynamicThroughputObjectiveWeight(Optional(0.0))));
  EXPECT_THAT(set_up(1.0),
              IsOkAndHolds(HasDynamicThroughputObjectiveWeight(Optional(1.0))));
  EXPECT_THAT(
      set_up(1024.0),
      IsOkAndHolds(HasDynamicThroughputObjectiveWeight(Optional(1024.0))));
}

TEST_F(SchedulingOptionsTest, FdoRefinementStochasticRatioValidation) {
  auto set_up = [](float ratio) {
    SchedulingOptionsFlagsProto proto;
    proto.set_fdo_refinement_stochastic_ratio(ratio);
    return SetUpSchedulingOptions(proto, /*p=*/nullptr);
  };
  auto is_invalid = StatusIs(absl::StatusCode::kInvalidArgument,
                             HasSubstr("refinement_stochastic_ratio"));

  EXPECT_THAT(set_up(-0.5f), is_invalid);
  EXPECT_THAT(set_up(0.0f), is_invalid);
  EXPECT_THAT(set_up(1.5f), is_invalid);
  EXPECT_THAT(set_up(-std::numeric_limits<float>::infinity()), is_invalid);
  EXPECT_THAT(set_up(std::numeric_limits<float>::infinity()), is_invalid);
  EXPECT_THAT(set_up(std::numeric_limits<float>::quiet_NaN()), is_invalid);

  EXPECT_THAT(set_up(0.5f),
              IsOkAndHolds(HasFdoRefinementStochasticRatio(FloatEq(0.5f))));
  EXPECT_THAT(set_up(1.0f),
              IsOkAndHolds(HasFdoRefinementStochasticRatio(FloatEq(1.0f))));
}

TEST_F(SchedulingOptionsTest, SchedulingOptionsExtensionRoundTrip) {
  SchedulingOptions sched_options;
  sched_options.clock_period_ps(1250).pipeline_stages(4);

  OptimizationPassOptions opt_options;
  EXPECT_FALSE(
      opt_options.GetExtension<SchedulingOptionsExtension>().has_value());
  XLS_ASSERT_OK(opt_options.AddExtension(
      std::make_unique<SchedulingOptionsExtension>(sched_options)));
  auto ext = opt_options.GetExtension<SchedulingOptionsExtension>();
  ASSERT_TRUE(ext.has_value());
  EXPECT_EQ(ext->options().clock_period_ps(), 1250);
  EXPECT_EQ(ext->options().pipeline_stages(), 4);
}

TEST_F(SchedulingOptionsTest, RejectsNegativeSchedulingOptionFlags) {
  auto expect_invalid = [](const SchedulingOptionsFlagsProto& proto) {
    EXPECT_THAT(SetUpSchedulingOptions(proto, /*p=*/nullptr),
                StatusIs(absl::StatusCode::kInvalidArgument));
  };

  {
    SchedulingOptionsFlagsProto proto;
    proto.set_pipeline_stages(-1);
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    proto.set_clock_period_ps(-1);
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    proto.set_clock_margin_percent(-1);
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    proto.set_period_relaxation_percent(-1);
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    proto.set_additional_input_delay_ps(-1);
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    proto.set_additional_output_delay_ps(-1);
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    (*proto.mutable_additional_channel_delay_ps())["ch"] = -1;
    expect_invalid(proto);
  }
  {
    SchedulingOptionsFlagsProto proto;
    proto.set_ffi_fallback_delay_ps(-1);
    expect_invalid(proto);
  }
  {
    // Negative worst_case_throughput is explicitly supported.
    SchedulingOptionsFlagsProto proto;
    proto.set_worst_case_throughput(-1);
    XLS_EXPECT_OK(SetUpSchedulingOptions(proto, /*p=*/nullptr));
  }
}

}  // namespace
}  // namespace xls
