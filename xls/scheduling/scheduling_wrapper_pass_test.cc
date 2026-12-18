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

#include "xls/scheduling/scheduling_wrapper_pass.h"

#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/passes/arith_simplification_pass.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/dfe_pass.h"
#include "xls/passes/inlining_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/io_constraint.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/pipeline_scheduling_pass.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/scheduling_pass.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Key;
using ::testing::UnorderedElementsAre;
using ::testing::VariantWith;

using SchedulingWrapperPassTest = IrTestBase;

absl::StatusOr<bool> RunSchedulingPass(
    Package* package, std::unique_ptr<OptimizationPass> wrapped_pass,
    bool reschedule_new_nodes, SchedulingContext& context) {
  PassResults scheduling_results;
  TestDelayEstimator delay_estimator;
  SchedulingPassOptions options{
      .scheduling_options = SchedulingOptions().pipeline_stages(10),
      .delay_estimator = &delay_estimator};
  OptimizationContext optimization_context;
  return SchedulingWrapperPass(std::move(wrapped_pass), optimization_context,
                               /*opt_level=*/kMaxOptLevel,
                               /*eliminate_noop_next=*/false,
                               /*reschedule_new_nodes=*/reschedule_new_nodes)
      .Run(package, options, &scheduling_results, context);
}

absl::StatusOr<bool> RunSchedulingPass(Package* package,
                                       const SchedulingPass& pass,
                                       SchedulingContext& context) {
  PassResults scheduling_results;
  TestDelayEstimator delay_estimator;
  SchedulingPassOptions options{
      .scheduling_options = SchedulingOptions().pipeline_stages(10),
      .delay_estimator = &delay_estimator};
  return pass.Run(package, options, &scheduling_results, context);
}

absl::StatusOr<Function*> AddFunction(Package* p, std::string_view name) {
  FunctionBuilder fb(name, p);
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Add(x, y);
  return fb.Build();
}

absl::StatusOr<Function*> AddFunctionWithDeadNode(Package* p,
                                                  std::string_view name) {
  FunctionBuilder fb(name, p);
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Not(y, SourceInfo(), "dead_node");
  fb.Add(x, y);
  return fb.Build();
}

// Makes a function that adds parameters to itself. The fixed-point
// simplification pass will rewrite them as shift/concats.
absl::StatusOr<Function*> MulBy2Function(Package* p, std::string_view name) {
  FunctionBuilder fb(name, p);
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Add(fb.UMul(x, fb.Literal(UBits(2, 32))),
         fb.UMul(y, fb.Literal(UBits(2, 32))));
  return fb.Build();
}

// Makes a function that has an add between two dead ops. The arith
// simplification pass will add new nodes if run on this function. DCE will
// remove the common literals if run on this function.
absl::StatusOr<Function*> DeadMulBy2Function(Package* p,
                                             std::string_view name) {
  FunctionBuilder fb(name, p);
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue dead_node =
      fb.UMul(x, fb.Literal(UBits(2, 32)), SourceInfo(), "dead_node");
  fb.Identity(dead_node);
  fb.Identity(dead_node);
  fb.Add(x, y);
  return fb.Build();
}

// Makes a function that invokes an add() function.
absl::StatusOr<Function*> AddFunctionViaInvoke(Package* p,
                                               std::string_view name) {
  XLS_ASSIGN_OR_RETURN(Function * add_func,
                       AddFunction(p, absl::StrCat(name, "_sub")));
  FunctionBuilder fb(name, p);
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Invoke({x, y}, add_func);
  return fb.Build();
}

TEST_F(SchedulingWrapperPassTest, DCEDoesntChangeWhenRunOnSingleProc) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           AddFunction(p.get(), "add_func"));
  auto context = SchedulingContext::CreateForSingleFunction(add_func);
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::SingleStage(add_func));
  XLS_ASSERT_OK(
      context.package_schedule().AddSchedule(add_func, std::move(schedule)));

  EXPECT_THAT(
      RunSchedulingPass(p.get(), std::make_unique<DeadCodeEliminationPass>(),
                        /*reschedule_new_nodes=*/true, context),
      IsOkAndHolds(false));
}

TEST_F(SchedulingWrapperPassTest, DCEWorksOnUnscheduledFunction) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           AddFunction(p.get(), "add_func"));
  XLS_ASSERT_OK(
      AddFunctionWithDeadNode(p.get(), "add_func_with_dead_node").status());

  auto context = SchedulingContext::CreateForSingleFunction(add_func);
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::SingleStage(add_func));
  XLS_ASSERT_OK(
      context.package_schedule().AddSchedule(add_func, std::move(schedule)));

  EXPECT_THAT(
      RunSchedulingPass(p.get(), std::make_unique<DeadCodeEliminationPass>(),
                        /*reschedule_new_nodes=*/true, context),
      IsOkAndHolds(true));

  EXPECT_THAT(context.package_schedule().GetSchedules(),
              UnorderedElementsAre(Key(add_func)));
}

TEST_F(SchedulingWrapperPassTest, DCEWorksWhenDCEdProcIsUnscheduled) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           AddFunction(p.get(), "add_func"));
  XLS_ASSERT_OK(
      AddFunctionWithDeadNode(p.get(), "add_func_with_dead_node").status());

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::SingleStage(add_func));
  XLS_ASSERT_OK(
      context.package_schedule().AddSchedule(add_func, std::move(schedule)));

  EXPECT_THAT(
      RunSchedulingPass(p.get(), std::make_unique<DeadCodeEliminationPass>(),
                        /*reschedule_new_nodes=*/true, context),
      IsOkAndHolds(true));

  EXPECT_THAT(context.package_schedule().GetSchedules(),
              UnorderedElementsAre(Key(add_func)));
}

TEST_F(SchedulingWrapperPassTest, DCEFixesScheduleOfChangedProc) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           AddFunction(p.get(), "add_func"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * add_func_with_dead_node,
      AddFunctionWithDeadNode(p.get(), "add_func_with_dead_node"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * dead_node,
                           add_func_with_dead_node->GetNode("dead_node"));

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::SingleStage(add_func));
  XLS_ASSERT_OK(
      context.package_schedule().AddSchedule(add_func, std::move(schedule)));

  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, PipelineSchedule::SingleStage(add_func_with_dead_node));
  XLS_ASSERT_OK(context.package_schedule().AddSchedule(add_func_with_dead_node,
                                                       std::move(schedule)));

  EXPECT_THAT(
      RunSchedulingPass(p.get(), std::make_unique<DeadCodeEliminationPass>(),
                        /*reschedule_new_nodes=*/true, context),
      IsOkAndHolds(true));

  ASSERT_THAT(
      context.package_schedule().GetSchedules(),
      UnorderedElementsAre(Key(add_func), Key(add_func_with_dead_node)));

  EXPECT_FALSE(
      context.package_schedule().GetSchedule(add_func).IsScheduled(dead_node));
}

TEST_F(SchedulingWrapperPassTest,
       SimplificationReturnsErrorWhenReschedulingDisabled) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * lit_func,
                           MulBy2Function(p.get(), "lit_func"));

  auto context = SchedulingContext::CreateForWholePackage(p.get());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::SingleStage(lit_func));
  XLS_ASSERT_OK(
      context.package_schedule().AddSchedule(lit_func, std::move(schedule)));

  EXPECT_THAT(
      RunSchedulingPass(p.get(), std::make_unique<ArithSimplificationPass>(),
                        /*reschedule_new_nodes=*/false, context),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("can't create new nodes")));
}

TEST_F(SchedulingWrapperPassTest,
       SimplificationClearsScheduleWhenReschedulingEnabled) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           MulBy2Function(p.get(), "add_func"));

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::SingleStage(add_func));
  XLS_ASSERT_OK(
      context.package_schedule().AddSchedule(add_func, std::move(schedule)));

  EXPECT_THAT(context.package_schedule().GetSchedules(),
              Contains(Key(add_func)));

  EXPECT_THAT(
      RunSchedulingPass(p.get(), std::make_unique<ArithSimplificationPass>(),
                        /*reschedule_new_nodes=*/true, context),
      IsOkAndHolds(true));

  EXPECT_THAT(context.package_schedule().GetSchedules(), IsEmpty());
}

TEST_F(SchedulingWrapperPassTest, DCEMakesSimplificationANoop) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * dead_common_literal_func,
      DeadMulBy2Function(p.get(), "dead_common_literal_func"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * dead_node,
                           dead_common_literal_func->GetNode("dead_node"));

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      PipelineSchedule::SingleStage(dead_common_literal_func));
  XLS_ASSERT_OK(context.package_schedule().AddSchedule(dead_common_literal_func,
                                                       std::move(schedule)));
  SchedulingCompoundPass pass_pipeline("scheduling", "DCE + literal commoning");
  OptimizationContext opt_context;
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<DeadCodeEliminationPass>(), opt_context, kMaxOptLevel,
      /*eliminate_noop_next=*/false);
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<ArithSimplificationPass>(), opt_context, kMaxOptLevel,
      /*eliminate_noop_next=*/false);
  EXPECT_THAT(RunSchedulingPass(p.get(), pass_pipeline, context),
              IsOkAndHolds(true));

  ASSERT_THAT(context.package_schedule().GetSchedules(),
              UnorderedElementsAre(Key(dead_common_literal_func)));
  EXPECT_FALSE(context.package_schedule()
                   .GetSchedule(dead_common_literal_func)
                   .IsScheduled(dead_node));
}

TEST_F(SchedulingWrapperPassTest,
       SimplificationBeforeDCEClearsTheScheduleWhenReschedulingEnabled) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * dead_common_literal_func,
      DeadMulBy2Function(p.get(), "dead_common_literal_func"));

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      PipelineSchedule::SingleStage(dead_common_literal_func));
  XLS_ASSERT_OK(context.package_schedule().AddSchedule(dead_common_literal_func,
                                                       std::move(schedule)));
  SchedulingCompoundPass pass_pipeline("scheduling", "DCE + literal commoning");
  OptimizationContext opt_context;
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<ArithSimplificationPass>(), opt_context, kMaxOptLevel,
      /*eliminate_noop_next=*/false,
      /*reschedule_new_nodes=*/true);
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<DeadCodeEliminationPass>(), opt_context, kMaxOptLevel,
      /*eliminate_noop_next=*/false);
  EXPECT_THAT(RunSchedulingPass(p.get(), pass_pipeline, context),
              IsOkAndHolds(true));
  ASSERT_THAT(context.package_schedule().GetSchedules(), IsEmpty());
}

TEST_F(SchedulingWrapperPassTest,
       SimplificationBeforeDCEResultsInErrorWhenReschedulingDisabled) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * dead_common_literal_func,
      DeadMulBy2Function(p.get(), "dead_common_literal_func"));

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      PipelineSchedule::SingleStage(dead_common_literal_func));
  XLS_ASSERT_OK(context.package_schedule().AddSchedule(dead_common_literal_func,
                                                       std::move(schedule)));
  SchedulingCompoundPass pass_pipeline("scheduling", "DCE + literal commoning");
  OptimizationContext opt_context;
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<ArithSimplificationPass>(), opt_context, kMaxOptLevel,
      /*eliminate_noop_next=*/false,
      /*reschedule_new_nodes=*/false);
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<DeadCodeEliminationPass>(), opt_context, kMaxOptLevel,
      /*eliminate_noop_next=*/false);
  EXPECT_THAT(RunSchedulingPass(p.get(), pass_pipeline, context),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("can't create new nodes")));
}

TEST_F(SchedulingWrapperPassTest, FunctionInliningScheduleDFEWorks) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           AddFunctionViaInvoke(p.get(), "add"));
  // Need to set top for DFE to remove invoked function.
  XLS_ASSERT_OK(p->SetTop(add_func));

  auto context = SchedulingContext::CreateForWholePackage(p.get());
  SchedulingCompoundPass pass_pipeline("scheduling", "inline + schedule + dfe");
  OptimizationContext opt_context;
  // Inlining removes `invoke` ops but leaves the invoked function in.
  pass_pipeline.Add<SchedulingWrapperPass>(std::make_unique<InliningPass>(),
                                           opt_context, kMaxOptLevel,
                                           /*eliminate_noop_next=*/false,
                                           /*reschedule_new_nodes=*/true);
  // This should schedule both functions.
  pass_pipeline.Add<PipelineSchedulingPass>();
  // This should remove the invoked function.
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<DeadFunctionEliminationPass>(), opt_context,
      kMaxOptLevel,
      /*eliminate_noop_next=*/false);
  EXPECT_THAT(RunSchedulingPass(p.get(), pass_pipeline, context),
              IsOkAndHolds(true));
  ASSERT_THAT(context.package_schedule().GetSchedules(),
              UnorderedElementsAre(Key(add_func)));
}

TEST_F(SchedulingWrapperPassTest,
       FunctionInliningScheduleDFEThrowsErrorWhenContextRemoved) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_func,
                           AddFunctionViaInvoke(p.get(), "add"));
  // Need to set top for DFE to remove invoked function.
  XLS_ASSERT_OK(p->SetTop(add_func));

  // Schedule the function that will be removed by DFE.
  auto context = SchedulingContext::CreateForSingleFunction(
      p->GetFunction("add_sub").value());
  SchedulingCompoundPass pass_pipeline("scheduling", "inline + schedule + dfe");
  OptimizationContext opt_context;
  // Inlining removes `invoke` ops but leaves the invoked function in.
  pass_pipeline.Add<SchedulingWrapperPass>(std::make_unique<InliningPass>(),
                                           opt_context, kMaxOptLevel,
                                           /*eliminate_noop_next=*/false,
                                           /*reschedule_new_nodes=*/true);
  // This should schedule both functions.
  pass_pipeline.Add<PipelineSchedulingPass>();
  // This should remove the invoked function.
  pass_pipeline.Add<SchedulingWrapperPass>(
      std::make_unique<DeadFunctionEliminationPass>(), opt_context,
      kMaxOptLevel,
      /*eliminate_noop_next=*/false);
  EXPECT_THAT(RunSchedulingPass(p.get(), pass_pipeline, context),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("not found")));
}

TEST_F(SchedulingWrapperPassTest, ForwardsSchedulingOptionsToWrappedPass) {
  class CaptureSchedulingOptionsPass : public OptimizationPass {
   public:
    explicit CaptureSchedulingOptionsPass(
        std::optional<SchedulingOptions>* captured)
        : OptimizationPass("capture_sched", "Capture Scheduling Options"),
          captured_(captured) {}

   protected:
    absl::StatusOr<bool> RunInternal(
        Package* ir, const OptimizationPassOptions& options,
        PassResults* results, OptimizationContext& context) const override {
      if (auto ext = options.GetExtension<SchedulingOptionsExtension>();
          ext.has_value()) {
        *captured_ = ext->options();
      }
      return false;
    }

   private:
    std::optional<SchedulingOptions>* const captured_;
  };

  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, AddFunction(p.get(), "f"));
  auto context = SchedulingContext::CreateForSingleFunction(f);
  OptimizationContext opt_context;
  std::optional<SchedulingOptions> captured;
  SchedulingWrapperPass pass(
      std::make_unique<CaptureSchedulingOptionsPass>(&captured), opt_context,
      kMaxOptLevel, /*eliminate_noop_next=*/false);

  PassResults results;
  TestDelayEstimator delay_estimator;
  SchedulingPassOptions options{
      .scheduling_options =
          SchedulingOptions()
              .clock_period_ps(1250)
              .pipeline_stages(4)
              .add_constraint(IOConstraint("in_ch", IODirection::kReceive,
                                           "out_ch", IODirection::kSend, 0, 2)),
      .delay_estimator = &delay_estimator,
  };
  EXPECT_THAT(pass.Run(p.get(), options, &results, context),
              IsOkAndHolds(false));
  ASSERT_TRUE(captured.has_value());
  EXPECT_EQ(captured->clock_period_ps(), 1250);
  EXPECT_EQ(captured->pipeline_stages(), 4);
  EXPECT_THAT(captured->constraints(),
              Contains(VariantWith<IOConstraint>(
                  IOConstraint("in_ch", IODirection::kReceive, "out_ch",
                               IODirection::kSend, 0, 2))));
}

}  // namespace
}  // namespace xls
