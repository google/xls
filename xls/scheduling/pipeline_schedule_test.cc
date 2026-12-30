// Copyright 2022 The XLS Authors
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

#include "xls/scheduling/pipeline_schedule.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/estimators/delay_model/delay_estimators.h"
#include "xls/fdo/delay_manager.h"
#include "xls/fdo/synthesizer.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/scheduling/io_constraint.h"
#include "xls/scheduling/pipeline_schedule.pb.h"
#include "xls/scheduling/run_pipeline_schedule.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduling_options.h"

namespace m = ::xls::op_matchers;

// Matcher for use with UnorderedPointwise where you get a tuple<pair<key_t,
// value_v>, key_t>, useful for checking that an array's elements are the same
// as the keys of a map.
MATCHER(KeyEqElement, "") { return std::get<0>(arg).first == std::get<1>(arg); }

// Matcher to check that all nodes in FunctionBase `arg` are scheduled in the
// matcher param.
MATCHER_P(AllNodesScheduled, schedules, "") {
  const ::xls::PipelineSchedule& schedule = schedules.at(arg);
  for (::xls::Node* node : arg->nodes()) {
    if (!schedule.IsScheduled(node)) {
      *result_listener << absl::StreamFormat("%v  is not scheduled.", *node);
      return false;
    }
  }
  return true;
}

// Matcher to check that lhs and rhs PackageSchedule both have the same
// schedule.
MATCHER_P2(CyclesMatch, lhs, rhs, "") {
  const ::xls::PipelineSchedule& lhs_schedule = lhs.at(arg);
  const ::xls::PipelineSchedule& rhs_schedule = rhs.at(arg);
  for (::xls::Node* node : arg->nodes()) {
    if (lhs_schedule.cycle(node) != rhs_schedule.cycle(node)) {
      *result_listener << absl::StreamFormat(
          "%v (%d) is not scheduled in the same cycle as clone (%d).", *node,
          lhs_schedule.cycle(node), rhs_schedule.cycle(node));
      return false;
    }
  }
  return true;
}

MATCHER_P(OperationDelayInPs, matcher,
          absl::StrCat("operation delay ",
                       ::testing::DescribeMatcher<absl::StatusOr<int64_t>>(
                           matcher, negation))) {
  xls::TestDelayEstimator estimator;
  absl::StatusOr<int64_t> delay = estimator.GetOperationDelayInPs(arg);
  if (delay.ok()) {
    *result_listener << absl::StreamFormat("operation delay is %d", *delay);
  } else {
    *result_listener << "operation delay is not ok: " << delay.status();
  }
  return ::testing::ExplainMatchResult(matcher, delay, result_listener);
}

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsSupersetOf;
using ::testing::Key;
using ::testing::Not;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedPointwise;

struct Strategies {
  SchedulingStrategy primary;
  SchedulingStrategy bounds;
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const Strategies& s) {
    absl::Format(&sink, "primary_%v_bounds_%v", s.primary, s.bounds);
  }
};
class PipelineScheduleTestBase
    : public IrTestBase,
      public testing::WithParamInterface<Strategies> {
 public:
  PipelineScheduleTestBase() = default;
  PipelineScheduleTestBase(PipelineScheduleTestBase&& other) = delete;
  PipelineScheduleTestBase(const PipelineScheduleTestBase& other) = delete;
  PipelineScheduleTestBase& operator=(PipelineScheduleTestBase&& other) =
      delete;
  PipelineScheduleTestBase& operator=(const PipelineScheduleTestBase& other) =
      delete;
  SchedulingOptions options() const {
    return SchedulingOptions(GetParam().primary, GetParam().bounds);
  }
  bool is_sdc() const { return GetParam().primary == SchedulingStrategy::SDC; }
  bool is_asap() const {
    return GetParam().primary == SchedulingStrategy::ASAP;
  }
  bool is_random() const {
    return GetParam().primary == SchedulingStrategy::RANDOM;
  }
};

// ASAP, SDC, and Random primary, ASAP and SDC bounds in all combos
class PipelineScheduleTest : public PipelineScheduleTestBase {};

// Tests for error messages from scheduling. Currently does SDC ASAP in all
// combos since those 2 specifically have similar error formats.
//
// TODO(allight): Really the error messages should be created outside of the
// scheduler themselves so that we can have nice test error messages without
// having to depend on a particular implementation of scheduling.
class PipelineScheduleErrorTest : public PipelineScheduleTestBase {};
// Error message tests where only SDC can give all the information we are
// looking for. Most of these are checking for throughput change suggestions
// that SDC can extract from the model but ASAP cannot.
class SdcOnlyPipelineScheduleErrorTest : public PipelineScheduleTestBase {};
// Pure asap
class AsapPipelineScheduleTest : public PipelineScheduleTestBase {};
// Pure SDC
class SdcPipelineScheduleTest : public PipelineScheduleTestBase {};
class SdcPrimaryPipelineScheduleTest : public PipelineScheduleTestBase {};
// Random scheduler only.
class RandomPipelineScheduleTest : public PipelineScheduleTestBase {};

struct LabeledFeedbackArcProc {
  std::unique_ptr<Package> package;
  Proc* proc;
  BValue read;
  BValue next;
};

absl::StatusOr<LabeledFeedbackArcProc> BuildLabeledFeedbackArcProc(
    std::optional<std::string> write_label,
    std::optional<std::string> read_label) {
  auto package = std::make_unique<Package>("test_package");
  Type* u32 = package->GetBitsType(32);
  XLS_ASSIGN_OR_RETURN(auto out_ch, package->CreateStreamingChannel(
                                        "out_ch", ChannelOps::kSendOnly, u32));

  ProcBuilder pb("the_proc", package.get());
  BValue tkn = pb.Literal(Value::Token());
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue read = pb.StateRead(se, /*predicate=*/std::nullopt, read_label);
  BValue add_val = pb.Add(read, pb.Literal(UBits(1, 32)));
  pb.Send(out_ch, tkn, add_val);
  BValue next = pb.Next(se, add_val, /*pred=*/std::nullopt, write_label);
  XLS_RETURN_IF_ERROR(pb.GetError());
  XLS_ASSIGN_OR_RETURN(auto proc, pb.Build());

  return LabeledFeedbackArcProc{
      .package = std::move(package),
      .proc = proc,
      .read = read,
      .next = next,
  };
}

TEST_P(PipelineScheduleTest, SelectsEntry) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  SchedulingOptions options(SchedulingStrategy::ASAP);
  options.clock_period_ps(2);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(f, TestDelayEstimator(), options));
  EXPECT_EQ(schedule.length(), 1);
  EXPECT_THAT(schedule.nodes_in_cycle(0), UnorderedElementsAre(m::Param()));

  FunctionBuilder fb_2("other_fn", p.get());
  fb_2.Literal(Value(UBits(16, 16)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_2, fb_2.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(f_2, TestDelayEstimator(), options));
  EXPECT_EQ(schedule.length(), 1);
  EXPECT_THAT(schedule.nodes_in_cycle(0), UnorderedElementsAre(m::Literal()));
}

TEST_P(AsapPipelineScheduleTest, AsapScheduleTrivial) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(
          f, TestDelayEstimator(),
          SchedulingOptions(SchedulingStrategy::ASAP).clock_period_ps(2)));

  EXPECT_EQ(schedule.length(), 1);
  EXPECT_THAT(schedule.nodes_in_cycle(0), UnorderedElementsAre(m::Param()));
}

TEST_P(AsapPipelineScheduleTest,
       SingleStageUnspecifiedClockPeriodHasMinClockPeriod) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Not(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(f, TestDelayEstimator(),
                          SchedulingOptions().pipeline_stages(1)));

  EXPECT_EQ(schedule.length(), 1);
  EXPECT_TRUE(schedule.min_clock_period_ps().has_value());
  EXPECT_GT(*schedule.min_clock_period_ps(), 0);
}

TEST_P(PipelineScheduleErrorTest, OutrightInfeasibleSchedule) {
  // Create a schedule in which the critical path doesn't even fit in the
  // requested clock_period * stages.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Not(fb.Not(fb.Not(fb.Not(x))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(
      RunPipelineSchedule(f, TestDelayEstimator(),
                          options().clock_period_ps(1).pipeline_stages(2))
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=4")));
}

TEST_P(PipelineScheduleErrorTest, InfeasibleScheduleWithBinPacking) {
  // Create a schedule in which the critical path fits in the requested
  // clock_period * stages, but there is no way to bin pack the instructions
  // into the stages such that the schedule is met.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Not(fb.UDiv(fb.Not(x), fb.Not(x)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ASSERT_THAT(
      RunPipelineSchedule(f, TestDelayEstimator(),
                          options().clock_period_ps(2).pipeline_stages(2))
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=3")));
}

TEST_P(PipelineScheduleErrorTest, InfeasibleScheduleWithReturnValueUsers) {
  // Create function which has users of the return value node such that the
  // return value cannot be scheduled in the final cycle.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue ret_value = fb.Not(x, SourceInfo(), "ret_value");
  fb.Gate(fb.Literal(UBits(1, 1)), ret_value);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ret_value));

  ASSERT_THAT(
      RunPipelineSchedule(f, TestDelayEstimator(),
                          options().clock_period_ps(1).pipeline_stages(2))
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("cannot achieve the specified clock period. Try "
                         "`--clock_period_ps=2`")));
}

TEST_P(AsapPipelineScheduleTest, AsapScheduleNoParameters) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Negate(fb.Add(fb.Literal(UBits(42, 8)), fb.Literal(UBits(100, 8))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(f, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(m::Add(), m::Literal(42), m::Literal(100)));
  EXPECT_THAT(schedule.nodes_in_cycle(1), UnorderedElementsAre(m::Neg()));
}

TEST_P(AsapPipelineScheduleTest, AsapScheduleIncrementChain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  fb.Add(fb.Add(fb.Add(x, fb.Literal(UBits(1, 32))), fb.Literal(UBits(1, 32))),
         fb.Literal(UBits(1, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(f, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 3);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(m::Param("x"), m::Add(), m::Literal(1),
                                   m::Literal(1), m::Literal(1)));
  EXPECT_THAT(schedule.nodes_in_cycle(1), UnorderedElementsAre(m::Add()));
  EXPECT_THAT(schedule.nodes_in_cycle(2), UnorderedElementsAre(m::Add()));
}

TEST_P(SdcPrimaryPipelineScheduleTest, MinimizeRegisterBitslices) {
  // When minimizing registers, bit-slices should be hoisted in the schedule if
  // their operand is not otherwise live, and sunk in the schedule if their
  // operand *is* otherwise live.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto x_slice = fb.BitSlice(x, /*start=*/8, /*width=*/8);
  auto y_slice = fb.BitSlice(y, /*start=*/8, /*width=*/8);
  auto neg_neg_y = fb.Negate(fb.Negate(y));
  // 'x' is live throughout the function, 'y' is not.
  fb.Concat({x, x_slice, y_slice, neg_neg_y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(f, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(m::Param("x"), m::Param("y"),
                                   m::BitSlice(m::Param("y")), m::Neg()));
  EXPECT_THAT(
      schedule.nodes_in_cycle(1),
      UnorderedElementsAre(m::BitSlice(m::Param("x")), m::Neg(), m::Concat()));
}

TEST_P(AsapPipelineScheduleTest, AsapScheduleComplex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto y = fb.Param("y", u32);
  auto z = fb.Param("z", u32);
  fb.Negate(fb.Concat({(fb.Not(x | y) - z) * x, z + z}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(f, TestDelayEstimator(),
                                               options().clock_period_ps(2)));

  EXPECT_EQ(schedule.length(), 3);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(m::Param("x"), m::Param("y"), m::Param("z"),
                                   m::Or(), m::Not(), m::Add()));
  EXPECT_THAT(schedule.nodes_in_cycle(1),
              UnorderedElementsAre(m::Concat(), m::Sub(), m::UMul()));
  EXPECT_THAT(schedule.nodes_in_cycle(2), UnorderedElementsAre(m::Neg()));
}

TEST_P(PipelineScheduleTest, JustClockPeriodGiven) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto y = fb.Param("y", u32);
  auto z = fb.Param("z", u32);
  fb.Negate(fb.Concat({(fb.Not(x | y) - z) * x, z + z}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().clock_period_ps(2)));

  // Returns the unique scheduled Ops in the given cycle.
  auto scheduled_ops = [&](int64_t cycle) {
    absl::flat_hash_set<Op> ops;
    for (const auto& node : schedule.nodes_in_cycle(cycle)) {
      ops.insert(node->op());
    }
    return ops;
  };

  EXPECT_EQ(schedule.length(), 3);
  if (is_sdc()) {
    EXPECT_THAT(scheduled_ops(0),
                UnorderedElementsAre(Op::kParam, Op::kOr, Op::kNot));
    EXPECT_THAT(scheduled_ops(1), UnorderedElementsAre(Op::kAdd, Op::kConcat,
                                                       Op::kUMul, Op::kSub));
    EXPECT_THAT(scheduled_ops(2), UnorderedElementsAre(Op::kNeg));
    EXPECT_THAT(scheduled_ops(3), UnorderedElementsAre());
  } else if (is_asap()) {
    EXPECT_THAT(scheduled_ops(0),
                UnorderedElementsAre(Op::kParam, Op::kOr, Op::kNot, Op::kAdd));
    EXPECT_THAT(scheduled_ops(1),
                UnorderedElementsAre(Op::kConcat, Op::kUMul, Op::kSub));
    EXPECT_THAT(scheduled_ops(2), UnorderedElementsAre(Op::kNeg));
    EXPECT_THAT(scheduled_ops(3), IsEmpty());
  } else {
    EXPECT_TRUE(is_random());
  }
}

TEST_P(PipelineScheduleTest, TestVerifyTiming) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto y = fb.Param("y", u32);
  auto x_plus_y = fb.Add(x, y);
  fb.Subtract(x_plus_y, fb.Negate(x_plus_y));

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().clock_period_ps(5)));

  EXPECT_EQ(schedule.length(), 1);
  XLS_EXPECT_OK(
      schedule.VerifyTiming(/*clock_period_ps=*/5, TestDelayEstimator()));
  EXPECT_THAT(
      schedule.VerifyTiming(/*clock_period_ps=*/1, TestDelayEstimator()),
      absl_testing::StatusIs(
          absl::StatusCode::kInternal,
          ::testing::HasSubstr(
              "Schedule does not meet timing (1ps). Longest failing path "
              "(3ps): add.3 (1ps) -> neg.4 (1ps) -> sub.5 (1ps)")));

  XLS_ASSERT_OK_AND_ASSIGN(DelayManager delay_manager,
                           DelayManager::Create(func, TestDelayEstimator()));
  XLS_EXPECT_OK(schedule.VerifyTiming(/*clock_period_ps=*/5, delay_manager));
  EXPECT_THAT(
      schedule.VerifyTiming(/*clock_period_ps=*/1, delay_manager),
      absl_testing::StatusIs(
          absl::StatusCode::kInternal,
          ::testing::HasSubstr(
              "Schedule does not meet timing (1ps). Longest failing path "
              "(3ps): add.3 (1ps) -> neg.4 (1ps) -> sub.5 (1ps)")));
}

TEST_P(PipelineScheduleTest, ClockPeriodAndPipelineLengthGiven) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto y = fb.Param("y", u32);
  auto z = fb.Param("z", u32);
  fb.Negate(fb.Concat({(fb.Not(fb.Negate(x | y)) - z) * x, z + z}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(func, TestDelayEstimator(),
                          options().clock_period_ps(2).pipeline_stages(4)));

  // Returns the unique scheduled Ops in the given cycle.
  auto scheduled_ops = [&](int64_t cycle) {
    absl::flat_hash_set<Op> ops;
    for (const auto& node : schedule.nodes_in_cycle(cycle)) {
      ops.insert(node->op());
    }
    return ops;
  };

  EXPECT_EQ(schedule.length(), 4);
  if (is_sdc()) {
    EXPECT_THAT(scheduled_ops(0),
                UnorderedElementsAre(Op::kParam, Op::kOr, Op::kNeg));
    EXPECT_THAT(scheduled_ops(1),
                UnorderedElementsAre(Op::kAdd, Op::kNot, Op::kSub));
    EXPECT_THAT(scheduled_ops(2), UnorderedElementsAre(Op::kConcat, Op::kUMul));
    EXPECT_THAT(scheduled_ops(3), UnorderedElementsAre(Op::kNeg));
  } else if (is_asap()) {
    // Since ASAP doesn't minimize regs, intermediate ops stay as early as
    // possible while the return value (neg) is pinned to the final stage.
    EXPECT_THAT(scheduled_ops(0),
                UnorderedElementsAre(Op::kParam, Op::kOr, Op::kNeg, Op::kAdd));
    EXPECT_THAT(scheduled_ops(1), UnorderedElementsAre(Op::kNot, Op::kSub));
    EXPECT_THAT(scheduled_ops(2), UnorderedElementsAre(Op::kConcat, Op::kUMul));
    EXPECT_THAT(scheduled_ops(3), UnorderedElementsAre(Op::kNeg));
  } else {
    EXPECT_TRUE(is_random());
  }
}

TEST_P(PipelineScheduleTest, JustPipelineLengthGiven) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto y = fb.Param("y", u32);
  auto z = fb.Param("z", u32);
  fb.Negate(fb.Concat({(fb.Not(fb.Negate(x | y)) - z) * x, z + z}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().pipeline_stages(6)));

  // Returns the unique scheduled Ops in the given cycle.
  auto scheduled_ops = [&](int64_t cycle) {
    absl::flat_hash_set<Op> ops;
    for (const auto& node : schedule.nodes_in_cycle(cycle)) {
      ops.insert(node->op());
    }
    return ops;
  };

  EXPECT_EQ(schedule.length(), 6);

  // The maximum delay of any stage should be minimum feasible value. In this
  // case it is 1ps, which means there should be no dependent instructions in
  // single cycle.
  if (is_random()) {
    return;
  }
  EXPECT_TRUE(is_sdc() || is_asap());
  if (is_sdc()) {
    EXPECT_THAT(scheduled_ops(0), UnorderedElementsAre(Op::kParam, Op::kOr));
  } else {
    EXPECT_THAT(scheduled_ops(0),
                UnorderedElementsAre(Op::kParam, Op::kOr, Op::kAdd));
  }
  EXPECT_THAT(scheduled_ops(1), UnorderedElementsAre(Op::kNeg));
  EXPECT_THAT(scheduled_ops(2), UnorderedElementsAre(Op::kNot));
  if (is_sdc()) {
    EXPECT_THAT(scheduled_ops(3), UnorderedElementsAre(Op::kAdd, Op::kSub));
  } else {
    EXPECT_THAT(scheduled_ops(3), UnorderedElementsAre(Op::kSub));
  }
  EXPECT_THAT(scheduled_ops(4), UnorderedElementsAre(Op::kConcat, Op::kUMul));
  EXPECT_THAT(scheduled_ops(5), UnorderedElementsAre(Op::kNeg));
}

TEST_P(PipelineScheduleTest, LongPipelineLength) {
  // Generate an absurdly long pipeline schedule. Most stages are empty, but it
  // should not crash.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto bitslice = fb.BitSlice(x, /*start=*/7, /*width=*/20);
  auto zero_ext = fb.ZeroExtend(bitslice, /*new_bit_count=*/32);

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().pipeline_stages(100)));

  EXPECT_EQ(schedule.length(), 100);
  // Most stages should be empty.
  if (is_random()) {
    return;
  }
  EXPECT_TRUE(is_sdc() || is_asap());
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(x.node(), bitslice.node()));
  // The bitslice is the narrowest among the chain of operations so it should
  // precede the long chain of empty stages if we are SDC. ASAP also places
  // bitslice in cycle 0 and pins the return value (zero_ext) to the final stage
  // to match SDC's fixed pipeline_stages semantics.
  for (int64_t i = 1; i < 99; ++i) {
    EXPECT_THAT(schedule.nodes_in_cycle(i), UnorderedElementsAre());
  }
  EXPECT_THAT(schedule.nodes_in_cycle(99),
              UnorderedElementsAre(zero_ext.node()));
}

TEST_P(PipelineScheduleTest, ClockPeriodMargin) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  // Chain of six negates.
  fb.Negate(fb.Negate(fb.Negate(fb.Negate(fb.Negate(fb.Negate(x))))));

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().clock_period_ps(3)));
  EXPECT_EQ(schedule.length(), 2);

  {
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineSchedule(
            func, TestDelayEstimator(),
            options().clock_period_ps(3).clock_margin_percent(0)));
    EXPECT_EQ(schedule.length(), 2);
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineSchedule(
            func, TestDelayEstimator(),
            options().clock_period_ps(3).clock_margin_percent(33)));
    EXPECT_EQ(schedule.length(), 3);
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineSchedule(
            func, TestDelayEstimator(),
            options().clock_period_ps(3).clock_margin_percent(66)));
    EXPECT_EQ(schedule.length(), 6);
  }
  EXPECT_THAT(
      RunPipelineSchedule(
          func, TestDelayEstimator(),
          options().clock_period_ps(3).clock_margin_percent(200))
          .status(),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          ::testing::HasSubstr(
              "Clock period non-positive (-3ps) after adjusting for margin. "
              "Original clock period: 3ps, clock margin: 200%")));
}

TEST_P(PipelineScheduleTest, PeriodRelaxation) {
  if (is_random()) {
    GTEST_SKIP() << "Relaxation not guarneteed to improve schedule quality "
                    "with random scheduler.";
  }
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);

  // Fanout
  auto x1 = fb.Negate(x);
  auto x11 = fb.Negate(x1);
  auto x21 = fb.Negate(x1);
  auto x111 = fb.Negate(x11);
  auto x211 = fb.Negate(x11);
  auto x121 = fb.Negate(x21);
  auto x221 = fb.Negate(x21);

  // Fanin
  auto y11 = fb.Or(x111, x211);
  auto y21 = fb.Or(x121, x221);
  auto y1 = fb.Or(y11, y21);
  fb.Negate(y1);

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().pipeline_stages(2)));
  EXPECT_EQ(schedule.length(), 2);
  int64_t reg_count_default = schedule.CountFinalInteriorPipelineRegisters();

  for (int64_t relax_percent : std::vector{50, 100}) {
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineSchedule(
            func, TestDelayEstimator(),
            options().pipeline_stages(2).period_relaxation_percent(
                relax_percent)));
    EXPECT_EQ(schedule.length(), 2);
    int64_t reg_count_relaxed = schedule.CountFinalInteriorPipelineRegisters();
    EXPECT_LT(reg_count_relaxed, reg_count_default);
  }
}

TEST_P(PipelineScheduleTest, SerializeAndDeserialize) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  auto x = fb.Param("x", u32);
  auto y = fb.Param("y", u32);
  auto z = fb.Param("z", u32);
  fb.Negate(fb.Concat({(fb.Not(fb.Negate(x | y)) - z) * x, z + z}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().pipeline_stages(3)));

  ASSERT_TRUE(schedule.min_clock_period_ps().has_value());
  XLS_ASSERT_OK_AND_ASSIGN(PipelineScheduleProto proto,
                           schedule.ToProto(TestDelayEstimator()));
  PackageScheduleProto package_schedule_proto;
  package_schedule_proto.mutable_schedules()->emplace(func->name(),
                                                      std::move(proto));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule clone,
      PipelineSchedule::FromProto(func, package_schedule_proto));
  for (const Node* node : func->nodes()) {
    EXPECT_EQ(schedule.cycle(node), clone.cycle(node));
  }
  ASSERT_TRUE(clone.min_clock_period_ps().has_value());
  EXPECT_EQ(*clone.min_clock_period_ps(), *schedule.min_clock_period_ps());
  EXPECT_EQ(clone.length(), schedule.length());
}

TEST_P(PipelineScheduleTest, NodeDelayInScheduleProto) {
  // Tests that node and path delays are serialized in the schedule proto
  // using trivial pipeline: 3 stages of 2 x 1-bit inverters.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(1));
  fb.Not(fb.Not(fb.Not(fb.Not(fb.Not(fb.Not(x))))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(func, TestDelayEstimator(),
                                               options().pipeline_stages(3)));

  XLS_ASSERT_OK_AND_ASSIGN(PipelineScheduleProto proto,
                           schedule.ToProto(TestDelayEstimator()));
  for (const auto& stage : proto.stages()) {
    int64_t path_delay = 0;
    for (const TimedNodeProto& node : stage.timed_nodes()) {
      path_delay += node.node_delay_ps();
      EXPECT_EQ(node.path_delay_ps(), path_delay);
    }
  }
}

TEST_P(PipelineScheduleTest, ProcSchedule) {
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue st = pb.ReadStateElement("st", Value(UBits(42, 16)));
  BValue rcv = pb.Receive(in_ch);
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  BValue send = pb.Send(out_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({st}));

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 3);

  EXPECT_EQ(schedule.cycle(rcv.node()), 0);
  EXPECT_EQ(schedule.cycle(send.node()), 2);
}

TEST_P(PipelineScheduleTest, StatelessProcSchedule) {
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue rcv = pb.Receive(in_ch);
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  BValue send = pb.Send(out_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 3);

  EXPECT_EQ(schedule.cycle(rcv.node()), 0);
  EXPECT_EQ(schedule.cycle(send.node()), 2);
}

TEST_P(PipelineScheduleTest, MultistateProcSchedule) {
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue st0 = pb.ReadStateElement("st0", Value(UBits(0, 16)));
  BValue st1 = pb.ReadStateElement("st1", Value(UBits(0, 16)));
  BValue rcv = pb.Receive(in_ch);
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  BValue send = pb.Send(out_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           pb.Build({pb.Add(st0, rcv), pb.Subtract(st1, rcv)}));

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 3);

  if (is_random()) {
    return;
  }
  EXPECT_EQ(schedule.cycle(st0.node()), 0);
  EXPECT_EQ(schedule.cycle(st1.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv.node()), 0);
  EXPECT_EQ(schedule.cycle(send.node()), 2);
}

TEST_P(PipelineScheduleTest, ProcWithConditionalReceive) {
  // Test a proc with a conditional receive.
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue st = pb.ReadStateElement("st", Value(UBits(42, 16)));
  BValue cond = pb.Literal(UBits(0, 1));
  BValue rcv = pb.ReceiveIf(in_ch, cond);
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  BValue send = pb.Send(out_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({st}));

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 3);

  EXPECT_EQ(schedule.cycle(rcv.node()), 0);
  // Literals are "untimed" and not in the schedule for SDC.
  // TODO(allight): We might want to match this with ASAP and remove this check.
  if (is_sdc()) {
    EXPECT_FALSE(schedule.IsScheduled(cond.node()));
  }
  EXPECT_EQ(schedule.cycle(send.node()), 2);
}

TEST_P(PipelineScheduleTest, ProcWithConditionalReceiveLongCondition) {
  // Test a proc with a conditional receive. The receive condition takes too
  // long to compute in the same cycle as the receive so the receive is pushed
  // to stage 1.
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue st = pb.ReadStateElement("st", Value(UBits(42, 16)));
  BValue cond = pb.Not(pb.Not(pb.Literal(UBits(0, 1))));
  BValue rcv = pb.ReceiveIf(in_ch, cond, SourceInfo(), "rcv");
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  pb.Send(out_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({st}));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  EXPECT_EQ(schedule.length(), 5);

  EXPECT_EQ(schedule.cycle(cond.node()), 1);
  // NB ASAP location is cycle 1 but since the condition is 1 bit and the recv'd
  // value is 16 SDC pushes it back one cycle to save register bits.
  EXPECT_GE(schedule.cycle(rcv.node()), 1);
}

TEST_P(PipelineScheduleTest, ReceiveFollowedBySend) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue rcv = pb.Receive(ch_in, tkn);
  BValue send = pb.Send(ch_out, /*token=*/pb.TupleIndex(rcv, 0),
                        /*data=*/pb.TupleIndex(rcv, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, *delay_estimator,
                                               options().pipeline_stages(5)));
  EXPECT_EQ(schedule.length(), 5);
  EXPECT_GE(schedule.cycle(send.node()), schedule.cycle(rcv.node()));
}

TEST_P(PipelineScheduleErrorTest, SendFollowedByReceiveCannotBeInSameCycle) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue send = pb.Send(ch_out, tkn, pb.Literal(Bits(32)));
  BValue rcv = pb.Receive(ch_in, /*token=*/send);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  ASSERT_THAT(
      RunPipelineSchedule(proc, *delay_estimator, options().pipeline_stages(1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=2")));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options().clock_period_ps(10'000)));
  EXPECT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(send.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv.node()), 1);
}

TEST_P(PipelineScheduleErrorTest, SendFollowedByReceiveIfCannotBeInSameCycle) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue send = pb.Send(ch_out, tkn, pb.Literal(Bits(32)));
  BValue rcv_if = pb.ReceiveIf(ch_in, /*token=*/send, pb.Literal(UBits(0, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  ASSERT_THAT(
      RunPipelineSchedule(proc, *delay_estimator, options().pipeline_stages(1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=2")));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options().clock_period_ps(10'000)));
  EXPECT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(send.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv_if.node()), 1);
}

TEST_P(PipelineScheduleErrorTest,
       SendFollowedByNonblockingReceiveCannotBeInSameCycle) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue send = pb.Send(ch_out, tkn, pb.Literal(Bits(32)));
  BValue rcv = pb.ReceiveNonBlocking(ch_in, /*token=*/send);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  ASSERT_THAT(
      RunPipelineSchedule(proc, *delay_estimator, options().pipeline_stages(1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=2")));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options().clock_period_ps(10'000)));
  EXPECT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(send.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv.node()), 1);
}

TEST_P(PipelineScheduleErrorTest,
       SendFollowedByNonblockingReceiveIfCannotBeInSameCycle) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue send = pb.Send(ch_out, tkn, pb.Literal(Bits(32)));
  BValue rcv_if =
      pb.ReceiveIfNonBlocking(ch_in, /*token=*/send, pb.Literal(UBits(0, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  ASSERT_THAT(
      RunPipelineSchedule(proc, *delay_estimator, options().pipeline_stages(1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=2")));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options().clock_period_ps(10'000)));
  EXPECT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(send.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv_if.node()), 1);
}

TEST_P(PipelineScheduleErrorTest,
       SendFollowedIndirectlyByReceiveCannotBeInSameCycle) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue rcv0 = pb.Receive(ch_in, tkn);
  BValue rcv1 = pb.Receive(ch_in, tkn);
  BValue send = pb.Send(ch_out, pb.TupleIndex(rcv1, 0), pb.Literal(Bits(32)));
  BValue joined_token = pb.AfterAll({pb.TupleIndex(rcv0, 0), send});
  BValue rcv = pb.Receive(ch_in, joined_token);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  ASSERT_THAT(
      RunPipelineSchedule(proc, *delay_estimator, options().pipeline_stages(1)),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=2")));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options().clock_period_ps(10'000)));
  EXPECT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(send.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv.node()), 1);
}

TEST_P(PipelineScheduleTest, SendFollowedByDelayedReceive) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());

  BValue send = pb.Send(ch_out, tkn, pb.Literal(Bits(32)));
  BValue delay = pb.MinDelay(send, /*delay=*/3);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, *delay_estimator,
                                               options().pipeline_stages(5)));
  EXPECT_EQ(schedule.length(), 5);
  if (is_random()) {
    EXPECT_GE(schedule.cycle(rcv.node()) - schedule.cycle(send.node()), 3);
  } else {
    EXPECT_EQ(schedule.cycle(rcv.node()) - schedule.cycle(send.node()), 3);
  }
}

TEST_P(PipelineScheduleTest, SendFollowedByDelayedReceiveWithState) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));
  pb.proc()->SetInitiationInterval(2);

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/1);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, *delay_estimator,
                                               options().pipeline_stages(5)));
  EXPECT_EQ(schedule.length(), 5);
  EXPECT_EQ(schedule.cycle(send.node()) + 1, schedule.cycle(rcv.node()));
}

TEST_P(PipelineScheduleErrorTest, SuggestIncreasedPipelineLengthWhenNeeded) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(RunPipelineSchedule(
                  proc, *delay_estimator,
                  options().pipeline_stages(1).worst_case_throughput(3)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--pipeline_stages=3"),
                             Not(HasSubstr("--worst_case_throughput")))));
}

TEST_P(SdcOnlyPipelineScheduleErrorTest,
       SuggestReducedThroughputWhenFullThroughputFails) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(RunPipelineSchedule(
                  proc, *delay_estimator,
                  options().pipeline_stages(5).worst_case_throughput(1)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--worst_case_throughput=3"),
                             Not(HasSubstr("--pipeline_stages")))));
}

TEST_P(PipelineScheduleTest, UnboundedThroughputWorks) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(
          proc, *delay_estimator,
          options().pipeline_stages(5).worst_case_throughput(0)));
  EXPECT_EQ(schedule.length(), 5);
  if (is_random()) {
    EXPECT_GE(schedule.cycle(rcv.node()) - schedule.cycle(send.node()), 2);
  } else {
    EXPECT_EQ(schedule.cycle(rcv.node()) - schedule.cycle(send.node()), 2);
  }
}

TEST_P(PipelineScheduleTest, MinimizedThroughputWorksWithGivenPipelineLength) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options()
                              .pipeline_stages(5)
                              .worst_case_throughput(0)
                              .minimize_worst_case_throughput(true)));
  EXPECT_EQ(schedule.length(), 5);
  EXPECT_EQ(schedule.cycle(rcv.node()) - schedule.cycle(send.node()), 2);
  EXPECT_EQ(proc->GetInitiationInterval().value_or(1), 4);
}

TEST_P(PipelineScheduleTest, MinimizedThroughputWorksWithGivenClockPeriod) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *delay_estimator,
                          options()
                              .clock_period_ps(2)
                              .worst_case_throughput(0)
                              .minimize_worst_case_throughput(true)));
  EXPECT_EQ(schedule.length(), 3);
  EXPECT_EQ(schedule.cycle(send.node()), 0);
  EXPECT_EQ(schedule.cycle(rcv.node()), 2);
  EXPECT_EQ(proc->GetInitiationInterval().value_or(1), 3);
}

TEST_P(SdcOnlyPipelineScheduleErrorTest,
       SuggestReducedThroughputWhenFullThroughputFailsWithClockGiven) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(RunPipelineSchedule(proc, *delay_estimator,
                                  options()
                                      .clock_period_ps(1000)
                                      .worst_case_throughput(1)
                                      .minimize_clock_on_failure(false)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--worst_case_throughput=3"),
                             Not(HasSubstr("--pipeline_stages")))));
}

TEST_P(SdcOnlyPipelineScheduleErrorTest,
       SuggestReducedThroughputWhenPessimisticCheckExplainsInfeasibility) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(RunPipelineSchedule(
                  proc, *delay_estimator,
                  options()
                      .clock_period_ps(1)
                      .worst_case_throughput(1)
                      .minimize_clock_on_failure(false)
                      // Disable explanation on the initial SDC solve so
                      // it returns an unexplained ResourceExhaustedError
                      // and exercises HandleScheduleFailure's
                      // pessimistic-clock re-run (which forces
                      // explain_infeasibility = true).
                      .failure_behavior(SchedulingFailureBehavior{
                          .explain_infeasibility = false})),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--clock_period_ps"),
                             HasSubstr("--worst_case_throughput=3"))));
}

TEST_P(SdcOnlyPipelineScheduleErrorTest,
       SuggestIncreasedPipelineLengthAndReducedThroughputWhenNeeded) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({pb.TupleIndex(rcv, 1)}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(RunPipelineSchedule(proc, *delay_estimator,
                                  options()
                                      .pipeline_stages(1)
                                      .worst_case_throughput(1)
                                      .minimize_worst_case_throughput(true)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("--pipeline_stages=3"),
                             HasSubstr("--worst_case_throughput=3"))));
}

TEST_P(SdcOnlyPipelineScheduleErrorTest,
       SuggestIncreasedPipelineLengthAndIndividualSlack) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  pb.Next(state, pb.TupleIndex(rcv, 1), /*pred=*/std::nullopt,
          /*label=*/std::nullopt, SourceInfo(), "next_state");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  auto sched = RunPipelineSchedule(
      proc, *delay_estimator,
      options().pipeline_stages(1).failure_behavior(SchedulingFailureBehavior{
          .explain_infeasibility = true,
          .infeasible_per_state_backedge_slack_pool = 2.0}));
  if (is_sdc()) {
    EXPECT_THAT(
        sched,
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            AllOf(HasSubstr("--pipeline_stages=3"),
                  HasSubstr("looking at paths between state and next_state "
                            "(needs 2 additional slack)"))));
  } else {
    EXPECT_THAT(sched, StatusIs(absl::StatusCode::kInvalidArgument,
                                HasSubstr("--pipeline_stages=3")));
  }
  EXPECT_THAT(
      sched,
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("--pipeline_stages=3"),
                     HasSubstr("looking at paths between state and next_state "
                               "(needs 2 additional slack)"))));
}

TEST_P(
    SdcOnlyPipelineScheduleErrorTest,
    SuggestIncreasedPipelineLengthWorstCaseThroughtputAndIndividualSlackPool2) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out0,
      package.CreateStreamingChannel("out0", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out1,
      package.CreateStreamingChannel("out1", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state0 = pb.ReadStateElement("state0", Value(Bits(32)));
  BValue state1 = pb.ReadStateElement("state1", Value(Bits(32)));

  BValue send0 = pb.Send(ch_out0, tkn, state0);
  BValue send1 = pb.Send(ch_out1, tkn, state1);
  BValue delay0 = pb.MinDelay(send0, /*delay=*/2);
  BValue delay1 = pb.MinDelay(send1, /*delay=*/1);
  BValue rcv = pb.Receive(ch_in, /*token=*/pb.AfterAll({delay0, delay1}));
  BValue rcv_data = pb.TupleIndex(rcv, 1, SourceInfo(), "rcv_data");
  pb.Next(state0, rcv_data, /*pred=*/std::nullopt, /*label=*/std::nullopt,
          SourceInfo(), "next_state0");
  pb.Next(state1, pb.Add(rcv_data, state1), /*pred=*/std::nullopt,
          /*label=*/std::nullopt, SourceInfo(), "next_state1");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, *delay_estimator,
          options().pipeline_stages(1).failure_behavior(
              SchedulingFailureBehavior{
                  .explain_infeasibility = true,
                  .infeasible_per_state_backedge_slack_pool = 2.0})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("--pipeline_stages=3"),
                HasSubstr("--worst_case_throughput=2"),
                HasSubstr("looking at paths between state0 and next_state0 "
                          "(needs 1 additional slack)"))));
}

TEST_P(
    SdcOnlyPipelineScheduleErrorTest,
    SuggestIncreasedPipelineLengthWorstCaseThroughtputAndIndividualSlackPool3) {
  Package package = Package(TestName());

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out0,
      package.CreateStreamingChannel("out0", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out1,
      package.CreateStreamingChannel("out1", ChannelOps::kSendOnly, u32));

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out2,
      package.CreateStreamingChannel("out2", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state0 = pb.ReadStateElement("state0", Value(Bits(32)));
  BValue state1 = pb.ReadStateElement("state1", Value(Bits(32)));
  BValue state2 = pb.ReadStateElement("state2", Value(Bits(32)));

  BValue send0 = pb.Send(ch_out0, tkn, state0);
  BValue send1 = pb.Send(ch_out1, tkn, state1);
  BValue send2 = pb.Send(ch_out2, tkn, state2);
  BValue delay0 = pb.MinDelay(send0, /*delay=*/3);
  BValue delay1 = pb.MinDelay(send1, /*delay=*/2);
  BValue delay2 = pb.MinDelay(send2, /*delay=*/2);
  BValue rcv =
      pb.Receive(ch_in, /*token=*/pb.AfterAll({delay0, delay1, delay2}));
  BValue rcv_data = pb.TupleIndex(rcv, 1, SourceInfo(), "rcv_data");
  pb.Next(state0, rcv_data, /*pred=*/std::nullopt, /*label=*/std::nullopt,
          SourceInfo(), "next_state0");
  pb.Next(state1, pb.Add(rcv_data, state1), /*pred=*/std::nullopt,
          /*label=*/std::nullopt, SourceInfo(), "next_state1");
  pb.Next(state2, pb.Add(rcv_data, state2), /*pred=*/std::nullopt,
          /*label=*/std::nullopt, SourceInfo(), "next_state2");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, *delay_estimator,
          options().pipeline_stages(1).failure_behavior(
              SchedulingFailureBehavior{
                  .explain_infeasibility = true,
                  .infeasible_per_state_backedge_slack_pool =
                      // Add epsilon to confirm that small errors in the pool
                      // don't cause us to incorrectly prefer per-node slack
                      // over shared slack.
                  3.0 + std::numeric_limits<double>::epsilon()})),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("--pipeline_stages=4"),
                HasSubstr("--worst_case_throughput=3"),
                HasSubstr("looking at paths between state0 and next_state0 "
                          "(needs 1 additional slack)"))));
}

void SuggestIncreasedClockPeriodWhenNecessaryCommon(
    std::string test_name, const DelayEstimator& delay_estimator,
    SchedulingOptions options, std::string expected) {
  Package package = Package(test_name);

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(test_name, &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));

  pb.Send(ch_out, tkn, state);
  BValue add2 = pb.Add(state, pb.Literal(UBits(2, 32)));
  BValue mul3 = pb.UMul(add2, pb.Literal(UBits(3, 32)));
  BValue add1 = pb.Add(mul3, pb.Literal(UBits(1, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({add1}));

  // Each operation takes 500ps, so (with no pipeline depth restrictions), 500ps
  // is the fastest clock we can support.
  EXPECT_THAT(
      RunPipelineSchedule(proc, delay_estimator, options),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(expected)));
}
TEST_P(PipelineScheduleErrorTest, SuggestIncreasedClockPeriodWhenNecessary500) {
  // Each operation takes 500ps, so (with no pipeline depth restrictions), 500ps
  // is the fastest clock we can support.
  SuggestIncreasedClockPeriodWhenNecessaryCommon(
      TestName(), TestDelayEstimator(500),
      options().clock_period_ps(100).worst_case_throughput(0),
      "--clock_period_ps=500");
}
TEST_P(PipelineScheduleErrorTest,
       SuggestIncreasedClockPeriodWhenNecessary1000) {
  // Each operation takes 500ps, but we have a chain of three operations; in two
  // stages, the best we can do is a 1000ps clock.
  SuggestIncreasedClockPeriodWhenNecessaryCommon(
      TestName(), TestDelayEstimator(500),
      options().clock_period_ps(100).pipeline_stages(2).worst_case_throughput(
          0),
      "--clock_period_ps=1000");
}
TEST_P(PipelineScheduleErrorTest,
       SuggestIncreasedClockPeriodWhenNecessary3Stage) {
  // Each operation takes 500ps, and our schedule fits nicely into 3 stages; we
  // can get down to a 500ps clock at 3 or more pipeline stages.
  SuggestIncreasedClockPeriodWhenNecessaryCommon(
      TestName(), TestDelayEstimator(500),
      options().clock_period_ps(100).pipeline_stages(3).worst_case_throughput(
          0),
      "--clock_period_ps=500");
}
TEST_P(PipelineScheduleErrorTest,
       SuggestIncreasedClockPeriodWhenNecessary20Stage) {
  // Each operation takes 500ps, and our schedule fits nicely into 3 stages; we
  // can get down to a 500ps clock at 3 or more pipeline stages.
  SuggestIncreasedClockPeriodWhenNecessaryCommon(
      TestName(), TestDelayEstimator(500),
      options().clock_period_ps(100).pipeline_stages(20).worst_case_throughput(
          0),
      "--clock_period_ps=500");
}
TEST_P(PipelineScheduleErrorTest,
       SuggestIncreasedClockPeriodWhenNecessary4StageNoMinimize) {
  // But... if told not to search for the smallest possible clock period, the
  // best we can do is signal that a longer clock period might help.
  SuggestIncreasedClockPeriodWhenNecessaryCommon(
      TestName(), TestDelayEstimator(500),
      options()
          .clock_period_ps(100)
          .pipeline_stages(4)
          .minimize_clock_on_failure(false),
      "Try increasing `--clock_period_ps`");
}

TEST_P(SdcPrimaryPipelineScheduleTest, OptimizeForDynamicThroughput) {
  Package package = Package(TestName());
  Type* u1 = package.GetBitsType(1);
  Type* u2 = package.GetBitsType(2);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u2));

  ProcBuilder pb(TestName(), &package);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(1)));
  BValue recv = pb.Receive(ch_in, tkn);
  BValue recv_tkn = pb.TupleIndex(recv, 0);
  BValue change = pb.TupleIndex(recv, 1);
  BValue extended_value = pb.SignExtend(pb.Xor(state, change), 2);
  BValue next_state = pb.OrReduce(extended_value);
  pb.Next(state, next_state);
  pb.Send(ch_out, pb.MinDelay(recv_tkn, 1), extended_value);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));

  // If we don't optimize for dynamic throughput, we end up with throughput = 2,
  // since that lets the scheduler reduce the area very slightly.
  //
  // NOTE: This is a VERY contrived example, but there are real examples of this
  // happening in the wild.
  //
  // NB This is only true for SDC scheduling. ASAP will put it in stage 0
  // regardless of the penalty.
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(
          proc, *delay_estimator,
          options().clock_period_ps(10).worst_case_throughput(2)));
  EXPECT_EQ(schedule.cycle(next_state.node()) - schedule.cycle(state.node()),
            1);

  // On the other hand, if we do optimize for dynamic throughput, we end up with
  // full throughput.
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule2,
      RunPipelineSchedule(proc, *delay_estimator,
                          options()
                              .clock_period_ps(10)
                              .worst_case_throughput(2)
                              .dynamic_throughput_objective_weight(1024.0)));
  EXPECT_EQ(schedule2.cycle(next_state.node()) - schedule2.cycle(state.node()),
            0);
}

// Proc next state does not depend on param; next state can now be scheduled in
// an earlier stage than the param node's use, so (all else being equal), the
// scheduler prefers to schedule the param node ASAP, in the same stage as the
// next-state node. The schedule is forced to multiple stages by having two
// receive nodes where the second receive node depends on the first node, and
// the first receive node produces the next state node and the param is used by
// the second receive node.
TEST_P(PipelineScheduleTest, ProcParamScheduledEarlyWithNextState) {
  Package p("p");
  Type* u1 = p.GetBitsType(1);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in0,
      p.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in1,
      p.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u1));
  ProcBuilder pb(TestName(), &p);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(UBits(1, 1)));
  BValue nb_rcv = pb.ReceiveNonBlocking(in0, tkn);
  BValue nb_rcv_tkn = pb.TupleIndex(nb_rcv, 0);
  BValue nb_rcv_data = pb.TupleIndex(nb_rcv, 1);
  BValue nb_rcv_valid = pb.TupleIndex(nb_rcv, 2);
  BValue after_all = pb.AfterAll({tkn, nb_rcv_tkn});
  // The statement explicitly shows the use of the state node after the next
  // state node.
  BValue use_state = pb.And(nb_rcv_data, state);
  pb.ReceiveIf(in1, after_all, use_state);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({nb_rcv_valid}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, *delay_estimator,
                                               options().pipeline_stages(3)));
  EXPECT_EQ(schedule.length(), 3);
  if (!is_random()) {
    // The state's param node should be scheduled ASAP (i.e., the next-state
    // node's stage), while still leaving its user in the later stage.
    EXPECT_EQ(schedule.cycle(state.node()),
              schedule.cycle(nb_rcv_valid.node()));
    EXPECT_LT(schedule.cycle(state.node()), schedule.cycle(use_state.node()));
  }
}

// Proc next state does not depend on param. Force schedule of a param node's
// user in a later stage than the next state is computed. The schedule can be
// forced by having two receive nodes where the second receive node depends on
// the first node, and the first receive node produces the next state node and
// the param is used by the second receive node. We make the scheduler prefer to
// schedule the next-state computation earlier by making it narrower than the
// param value, then widening later.
//
// We also ask to minimize WCT to force the next state and state to be close
// even on schedulers incapable of minimizing cross cycle edges such as ASAP.
TEST_P(PipelineScheduleTest, ProcParamScheduledAfterNextState) {
  if (is_random()) {
    // TODO(allight): Fix this.
    GTEST_SKIP() << "Random scheduler can fail this for unclear reasons.";
  }
  Package p("p");
  Type* u1 = p.GetBitsType(1);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in0,
      p.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in1,
      p.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u1));
  ProcBuilder pb(TestName(), &p);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(UBits(1, 8)));
  BValue nb_rcv = pb.ReceiveNonBlocking(in0, tkn);
  BValue nb_rcv_tkn = pb.TupleIndex(nb_rcv, 0);
  BValue nb_rcv_data = pb.TupleIndex(nb_rcv, 1);
  BValue nb_rcv_valid = pb.TupleIndex(nb_rcv, 2);
  BValue after_all = pb.AfterAll({tkn, nb_rcv_tkn});
  // The statement explicitly shows the use of the state node after the next
  // state's information is available.
  BValue extended_nb_rcv_data = pb.ZeroExtend(nb_rcv_data, 8);
  BValue use_state = pb.UGe(extended_nb_rcv_data, state);
  pb.ReceiveIf(in1, after_all, use_state);
  BValue extended_nb_rcv_valid = pb.ZeroExtend(nb_rcv_valid, 8);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({extended_nb_rcv_valid}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(
          proc, *delay_estimator,
          options().pipeline_stages(3).minimize_worst_case_throughput(true)));
  EXPECT_EQ(schedule.length(), 3);
  EXPECT_GT(schedule.cycle(state.node()), schedule.cycle(nb_rcv_valid.node()));
}

// If two param nodes are mutually dependent, they (and their next state nodes)
// all need to be scheduled in the same stage.
//
// TODO(allight): This is only true for SDC I think.
TEST_P(PipelineScheduleTest, ProcParamsScheduledInSameStage) {
  Package p("p");
  Type* u1 = p.GetBitsType(1);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in0,
      p.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in1,
      p.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u1));
  ProcBuilder pb(TestName(), &p);
  BValue tkn = pb.Literal(Value::Token());
  BValue a = pb.ReadStateElement("a", Value(UBits(0, 1)));
  BValue b = pb.ReadStateElement("b", Value(UBits(1, 1)));
  BValue nb_rcv = pb.ReceiveNonBlocking(in0, tkn);
  BValue nb_rcv_tkn = pb.TupleIndex(nb_rcv, 0);
  BValue nb_rcv_data = pb.TupleIndex(nb_rcv, 1);
  BValue nb_rcv_valid = pb.TupleIndex(nb_rcv, 2);
  BValue after_all = pb.AfterAll({tkn, nb_rcv_tkn});
  BValue use_state = pb.And(nb_rcv_data, a);
  pb.ReceiveIf(in1, after_all, use_state);
  BValue next_a = pb.Xor(b, nb_rcv_valid);
  BValue next_b = pb.Xor(a, nb_rcv_valid);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({next_a, next_b}));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, *delay_estimator,
                                               options().pipeline_stages(3)));
  EXPECT_EQ(schedule.length(), 3);
  if (!is_random()) {
    EXPECT_EQ(schedule.cycle(a.node()), schedule.cycle(b.node()));
  }
  EXPECT_EQ(schedule.cycle(next_a.node()), schedule.cycle(next_a.node()));
}

TEST_P(PipelineScheduleTest, FunctionScheduleWithInputAndOutputDelay) {
  Package p("p");

  Type* u16 = p.GetBitsType(16);

  FunctionBuilder fb("f", &p);

  BValue x = fb.Param("x", u16);
  BValue y = fb.Param("y", u16);
  BValue prod = fb.UMul(x, y);
  BValue negate = fb.Negate(prod);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(negate));

  // No additional input/output delay, we get [{x, y, prod, negate}]
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(f, TestDelayEstimator(),
                                               options().clock_period_ps(2)));
  ASSERT_EQ(schedule.length(), 1);
  EXPECT_THAT(
      schedule.nodes_in_cycle(0),
      UnorderedElementsAre(x.node(), y.node(), prod.node(), negate.node()));

  // Additional input delay bumps prod to stage 2, we get
  // [{x,y}, {prod, negate}]
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(
                    f, TestDelayEstimator(),
                    options().clock_period_ps(2).additional_input_delay_ps(2)));
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(x.node(), y.node()));
  EXPECT_THAT(schedule.nodes_in_cycle(1),
              UnorderedElementsAre(prod.node(), negate.node()));

  // Additional output delay bumps negate to stage 3, we get
  // [{x,y}, {prod}, {negate}]
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(f, TestDelayEstimator(),
                                    options()
                                        .clock_period_ps(2)
                                        .additional_input_delay_ps(2)
                                        .additional_output_delay_ps(1)));
  ASSERT_EQ(schedule.length(), 3);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              UnorderedElementsAre(x.node(), y.node()));
  EXPECT_THAT(schedule.nodes_in_cycle(1), UnorderedElementsAre(prod.node()));
  EXPECT_THAT(schedule.nodes_in_cycle(2), UnorderedElementsAre(negate.node()));
}

TEST_P(PipelineScheduleTest, ProcScheduleWithInputDelay) {
  Package p("p");

  Type* u16 = p.GetBitsType(16);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);

  BValue rcv = pb.Receive(in_ch);
  BValue out = pb.Negate(pb.Not(pb.Negate(pb.Not(pb.Negate(rcv)))));
  BValue send = pb.Send(out_ch, out);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(4)));
  EXPECT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(rcv.node()), 0);
  EXPECT_EQ(schedule.cycle(send.node()), 1);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              Contains(OperationDelayInPs(IsOkAndHolds(Gt(0)))));

  // Input delay of 1 is not large enough to bump all non-zero-latency nodes to
  // later stages.
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(
                    proc, TestDelayEstimator(),
                    options().clock_period_ps(4).additional_input_delay_ps(1)));
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              Contains(OperationDelayInPs(IsOkAndHolds(Gt(0)))));

  // With a large enough input delay the only things that will
  // be scheduled in the first cycle is the receive, token, and state, as
  // well as potentially some zero-latency nodes.
  //
  // tkn: token = param(tkn, id=1)
  // receive.3: (token, bits[16]) = receive(tkn, channel_id=0, id=3)
  // st: () = param(st, id=2)
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(
                    proc, TestDelayEstimator(),
                    options().clock_period_ps(4).additional_input_delay_ps(4)));
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              Each(OperationDelayInPs(IsOkAndHolds(0))));
}

TEST_P(PipelineScheduleTest, ProcScheduleWithInputAndOutputDelay) {
  if (is_random()) {
    GTEST_SKIP() << "Skipping test for random scheduler due to being unable to "
                    "realistically check output.";
  }
  Package p("p");

  Type* u16 = p.GetBitsType(16);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);

  BValue rcv = pb.Receive(in_ch);
  BValue negate = pb.Negate(rcv);
  BValue send = pb.Send(out_ch, negate);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  // No input delay, we get [{rcv, negate, send}]
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(2)));
  ASSERT_EQ(schedule.length(), 1);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              IsSupersetOf({rcv.node(), negate.node(), send.node()}));

  // Input delay bumps send to stage 1, we get [{rcv, negate}, {send}]
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(
                    proc, TestDelayEstimator(),
                    options().clock_period_ps(2).additional_input_delay_ps(1)));
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              IsSupersetOf({rcv.node(), negate.node()}));
  EXPECT_THAT(schedule.nodes_in_cycle(1), IsSupersetOf({send.node()}));

  // Output delay also bumps send to stage 1, we get [{rcv, negate}, {send}]
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule,
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options().clock_period_ps(2).additional_output_delay_ps(1)));
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              IsSupersetOf({rcv.node(), negate.node()}));
  EXPECT_THAT(schedule.nodes_in_cycle(1), IsSupersetOf({send.node()}));

  // Specifying both input and output delay doesn't change anything.
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule, RunPipelineSchedule(proc, TestDelayEstimator(),
                                    options()
                                        .clock_period_ps(2)
                                        .additional_input_delay_ps(1)
                                        .additional_output_delay_ps(1)));
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              IsSupersetOf({rcv.node(), negate.node()}));
  EXPECT_THAT(schedule.nodes_in_cycle(1), IsSupersetOf({send.node()}));
}

TEST_P(PipelineScheduleTest, ProcScheduleWithChannelSpecificDelay) {
  if (is_random()) {
    GTEST_SKIP() << "Unable to verify output for random scheduler.";
  }
  Package p("p");

  Type* u16 = p.GetBitsType(16);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in1_ch,
      p.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in2_ch,
      p.CreateStreamingChannel("in2", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);

  BValue rcv1 = pb.Receive(in1_ch);
  BValue neg_rcv1 = pb.Negate(rcv1);
  BValue rcv2 = pb.Receive(in2_ch);
  BValue neg_rcv2 = pb.Negate(rcv2);
  BValue sum = pb.Add(neg_rcv1, neg_rcv2);
  BValue send = pb.Send(out_ch, sum);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  // No input delay, we get [{rcv1, neg_rcv1, rcv2, neg_rcv2, sum, send}]
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           RunPipelineSchedule(proc, TestDelayEstimator(),
                                               options().clock_period_ps(2)));
  ASSERT_EQ(schedule.length(), 1);
  EXPECT_THAT(
      schedule.nodes_in_cycle(0),
      IsSupersetOf({rcv1.node(), rcv2.node(), sum.node(), send.node()}));

  // Small ch2 delay bumps just the sum to stage 1, we get:
  // [{rcv1, neg_rcv1, rcv2, neg_rcv2}, {sum, send}]
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule,
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options().clock_period_ps(2).add_additional_channel_delay_ps("in2",
                                                                       1)));
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              IsSupersetOf({rcv1.node(), neg_rcv1.node(), rcv2.node(),
                            neg_rcv2.node()}));
  EXPECT_THAT(schedule.nodes_in_cycle(1),
              IsSupersetOf({sum.node(), send.node()}));

  // Larger ch2 delay bumps neg_rcv2 to stage 1, we get:
  // [{rcv1, neg_rcv1, rcv2}, {neg_rcv2, sum, send}]
  XLS_ASSERT_OK_AND_ASSIGN(
      schedule,
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options().clock_period_ps(2).add_additional_channel_delay_ps("in2",
                                                                       2)));
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_THAT(schedule.nodes_in_cycle(0),
              IsSupersetOf({rcv1.node(), neg_rcv1.node(), rcv2.node()}));
  EXPECT_THAT(schedule.nodes_in_cycle(1),
              IsSupersetOf({neg_rcv2.node(), sum.node(), send.node()}));
}

TEST_P(PipelineScheduleTest, ProcScheduleWithChannelDirectionSpecificDelay) {
  Package p("p");

  Type* u16 = p.GetBitsType(16);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch,
      p.CreateStreamingChannel("ch", ChannelOps::kSendReceive, u16));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);

  BValue rcv = pb.Receive(ch);
  BValue neg_rcv = pb.Negate(rcv);
  BValue send = pb.Send(ch, neg_rcv);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  // Set different delays for send and receive on channel "ch".
  SchedulingOptions options =
      this->options()
          .clock_period_ps(5)
          .add_additional_channel_delay_ps("ch:recv", 1)
          .add_additional_channel_delay_ps("ch:send", 5);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  // rcv: Delay 1. Fits in cycle 0.
  // neg_rcv: Starts no sooner than t=1, with delay 1. Fits in cycle 0.
  // send: Starts no sooner than t=2, with delay 5. Does not fit in cycle 0.
  ASSERT_EQ(schedule.length(), 2);
  EXPECT_EQ(schedule.cycle(rcv.node()), 0);
  EXPECT_EQ(schedule.cycle(neg_rcv.node()), 0);
  EXPECT_EQ(schedule.cycle(send.node()), 1);
}

TEST_P(PipelineScheduleTest, FunctionScheduleWithOverflowingIoDelay) {
  Package p("p");
  Type* u16 = p.GetBitsType(16);

  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", u16);
  BValue negate = fb.Negate(x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(negate));

  TestDelayEstimator base_estimator;
  DecoratingDelayEstimator positive_estimator(
      "positive", base_estimator, [](Node*, int64_t) { return 10; });
  DecoratingDelayEstimator negative_estimator(
      "negative", base_estimator, [](Node*, int64_t) { return -10; });

  EXPECT_THAT(RunPipelineSchedule(
                  f, positive_estimator,
                  options().clock_period_ps(100).additional_input_delay_ps(
                      std::numeric_limits<int64_t>::max())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(RunPipelineSchedule(
                  f, negative_estimator,
                  options().clock_period_ps(100).additional_input_delay_ps(
                      std::numeric_limits<int64_t>::min())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(RunPipelineSchedule(
                  f, TestDelayEstimator(),
                  options().clock_period_ps(100).additional_output_delay_ps(
                      std::numeric_limits<int64_t>::max())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(RunPipelineSchedule(
                  f, negative_estimator,
                  options().clock_period_ps(100).additional_output_delay_ps(
                      std::numeric_limits<int64_t>::min())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));

  // With both `clock_period_ps` and `pipeline_stages` specified, delay overflow
  // must still report `InvalidArgumentError` directly without suggesting
  // increasing `--clock_period_ps`.
  EXPECT_THAT(
      RunPipelineSchedule(
          f, positive_estimator,
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::max())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          f, negative_estimator,
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::min())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          f, TestDelayEstimator(),
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_output_delay_ps(std::numeric_limits<int64_t>::max())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          f, negative_estimator,
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_output_delay_ps(std::numeric_limits<int64_t>::min())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
}

TEST_P(PipelineScheduleTest, ProcScheduleWithOverflowingChannelAndIoDelay) {
  Package p("p");
  Type* u16 = p.GetBitsType(16);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ext_in_ch,
      p.CreateStreamingChannel("ext_in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * int_ch,
      p.CreateStreamingChannel("int_ch", ChannelOps::kSendReceive, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ext_out_ch,
      p.CreateStreamingChannel("ext_out", ChannelOps::kSendOnly, u16));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue rcv_ext = pb.Receive(ext_in_ch);
  pb.Send(int_ch, rcv_ext);
  BValue rcv_int = pb.Receive(int_ch);
  pb.Send(ext_out_ch, rcv_int);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  TestDelayEstimator base_estimator;
  DecoratingDelayEstimator positive_estimator(
      "positive", base_estimator, [](Node*, int64_t) { return 10; });
  DecoratingDelayEstimator negative_estimator(
      "negative", base_estimator, [](Node*, int64_t) { return -10; });

  // External channel: `base_delay + max_io_delay` overflows.
  EXPECT_THAT(RunPipelineSchedule(
                  proc, positive_estimator,
                  options().clock_period_ps(100).additional_input_delay_ps(
                      std::numeric_limits<int64_t>::max())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));

  // External channel: `(base_delay + max_io_delay) + channel_delay_ps`
  // overflows and underflows.
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options()
              .clock_period_ps(100)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::max())
              .add_additional_channel_delay_ps("ext_in", 1)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options()
              .clock_period_ps(100)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::min())
              .additional_output_delay_ps(std::numeric_limits<int64_t>::min())
              .add_additional_channel_delay_ps("ext_in", -1)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));

  // Internal channel: `base_delay + channel_delay_ps` overflows and underflows.
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, positive_estimator,
          options().clock_period_ps(100).add_additional_channel_delay_ps(
              "int_ch", std::numeric_limits<int64_t>::max())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, negative_estimator,
          options().clock_period_ps(100).add_additional_channel_delay_ps(
              "int_ch:send", std::numeric_limits<int64_t>::min())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));

  // With both `clock_period_ps` and `pipeline_stages` specified, delay overflow
  // must still report `InvalidArgumentError` directly without suggesting
  // increasing `--clock_period_ps`.
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, positive_estimator,
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::max())),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::max())
              .add_additional_channel_delay_ps("ext_in", 1)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, TestDelayEstimator(),
          options()
              .clock_period_ps(100)
              .pipeline_stages(2)
              .additional_input_delay_ps(std::numeric_limits<int64_t>::min())
              .additional_output_delay_ps(std::numeric_limits<int64_t>::min())
              .add_additional_channel_delay_ps("ext_in", -1)),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(HasSubstr("overflow"), Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(RunPipelineSchedule(
                  proc, positive_estimator,
                  options()
                      .clock_period_ps(100)
                      .pipeline_stages(2)
                      .add_additional_channel_delay_ps(
                          "int_ch", std::numeric_limits<int64_t>::max())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));
  EXPECT_THAT(RunPipelineSchedule(
                  proc, negative_estimator,
                  options()
                      .clock_period_ps(100)
                      .pipeline_stages(2)
                      .add_additional_channel_delay_ps(
                          "int_ch:send", std::numeric_limits<int64_t>::min())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("overflow"),
                             Not(HasSubstr("clock_period_ps")))));
}

TEST_P(PipelineScheduleTest, ProcScheduleWithConstraints) {
  if (is_random()) {
    GTEST_SKIP() << "Random scheduler does not fully respect this constraint "
                    "in all circumstances";
  }
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue st = pb.ReadStateElement("st", Value(UBits(42, 16)));
  BValue rcv = pb.Receive(in_ch);
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  BValue send = pb.Send(out_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({st}));

  for (int64_t i = 3; i <= 9; ++i) {
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineSchedule(proc, TestDelayEstimator(),
                            options().pipeline_stages(10).add_constraint(
                                IOConstraint("in", IODirection::kReceive, "out",
                                             IODirection::kSend, i, i))));

    EXPECT_EQ(schedule.length(), 10);
    EXPECT_EQ(schedule.cycle(send.node()) - schedule.cycle(rcv.node()), i);
  }
}

TEST_P(RandomPipelineScheduleTest, RandomScheduleRuns) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  for (int64_t i = 0; i < 20; ++i) {
    x = fb.Negate(x);
  }

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  for (int32_t i = 0; i < 100; ++i) {
    // Running the scheduler will call `VerifyTiming`.
    XLS_ASSERT_OK(RunPipelineSchedule(func, TestDelayEstimator(),
                                      options().seed(i).pipeline_stages(50))
                      .status());
  }
}

TEST_P(SdcPipelineScheduleTest, SingleStageSchedule) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  for (int64_t i = 0; i < 20; ++i) {
    x = fb.Negate(x);
  }

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  // This simply puts all of func's nodes into a single pipeline stage.
  XLS_ASSERT_OK_AND_ASSIGN(absl::StatusOr<PipelineSchedule> schedule,
                           PipelineSchedule::SingleStage(func));

  EXPECT_EQ(schedule.value().length(), 1);

  // 20 negates plus the input param
  EXPECT_EQ(schedule.value().nodes_in_cycle(0).size(), 21);
}

TEST_P(PipelineScheduleTest, LoopbackChannelWithConstraint) {
  if (is_random()) {
    GTEST_SKIP() << "Random scheduler does not fully respect this constraint "
                    "in all circumstances";
  }
  auto p = CreatePackage();
  Type* u16 = p->GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * loopback_ch,
      p->CreateStreamingChannel("loopback", ChannelOps::kSendReceive, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", p.get());
  BValue st = pb.ReadStateElement("st", Value(UBits(42, 16)));
  BValue rcv = pb.Receive(loopback_ch);
  BValue out = pb.Negate(pb.Not(pb.Negate(rcv)));
  pb.Send(out_ch, out);
  BValue loopback_send = pb.Send(loopback_ch, out);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({st}));

  for (int64_t i = 3; i <= 9; ++i) {
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineSchedule(
            proc, TestDelayEstimator(),
            options().pipeline_stages(10).add_constraint(
                IOConstraint("loopback", IODirection::kReceive, "loopback",
                             IODirection::kSend, i, i))));

    EXPECT_EQ(schedule.length(), 10);
    EXPECT_EQ(schedule.cycle(loopback_send.node()) - schedule.cycle(rcv.node()),
              i);
  }
}

TEST_P(PipelineScheduleTest, PackageScheduleProtoSerializeAndDeserialize) {
  auto p = CreatePackage();
  auto make_test_fn = [](Package* p, std::string_view name) {
    FunctionBuilder fb(name, p);
    Type* u32 = p->GetBitsType(32);
    auto x = fb.Param("x", u32);
    // Perform several additions to populate the schedule with some nodes.
    return fb.BuildWithReturnValue(x + x + x + x + x + x);
  };
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * func0, make_test_fn(p.get(), absl::StrCat(TestName(), "0")));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * func1, make_test_fn(p.get(), absl::StrCat(TestName(), "1")));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule0,
                           RunPipelineSchedule(func0, TestDelayEstimator(),
                                               options().pipeline_stages(3)));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule1,
                           RunPipelineSchedule(func1, TestDelayEstimator(),
                                               options().pipeline_stages(3)));

  PackageSchedule package_schedule(p.get(),
                                   {{func0, schedule0}, {func1, schedule1}});

  XLS_ASSERT_OK_AND_ASSIGN(PackageScheduleProto proto,
                           package_schedule.ToProto(TestDelayEstimator()));
  XLS_ASSERT_OK_AND_ASSIGN(PackageSchedule clone,
                           PackageSchedule::FromProto(p.get(), proto));
  ASSERT_THAT(package_schedule.GetSchedules(),
              UnorderedPointwise(KeyEqElement(), p->GetFunctionBases()));
  ASSERT_THAT(clone.GetSchedules(),
              UnorderedPointwise(KeyEqElement(), p->GetFunctionBases()));
  ASSERT_THAT(p->GetFunctionBases(),
              Each(AllNodesScheduled(package_schedule.GetSchedules())));
  ASSERT_THAT(p->GetFunctionBases(),
              Each(AllNodesScheduled(clone.GetSchedules())));
  EXPECT_THAT(
      p->GetFunctionBases(),
      Each(CyclesMatch(package_schedule.GetSchedules(), clone.GetSchedules())));
}

// TODO(allight): We should rewrite the tests to allow for running with ASAP
// scheduler too.
TEST_P(SdcPipelineScheduleTest,
       SerializeAndDeserializeWithSynchronousSchedule) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb1("proc1", "tkn", p.get());
  auto literal1 = pb1.Literal(UBits(1, 32));
  auto add1 = pb1.Add(literal1, literal1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc1, pb1.Build());

  TokenlessProcBuilder pb2("proc2", "tkn", p.get());
  auto literal2 = pb2.Literal(UBits(2, 32));
  auto add2 = pb2.Add(literal2, literal2);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc2, pb2.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule1,
                           RunPipelineSchedule(proc1, TestDelayEstimator(),
                                               options().clock_period_ps(1)));
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule2,
                           RunPipelineSchedule(proc2, TestDelayEstimator(),
                                               options().clock_period_ps(1)));

  absl::flat_hash_map<FunctionBase*, int64_t> synchronous_offsets(
      {{proc1, 0}, {proc2, 42}});
  PackageSchedule package_schedule(
      p.get(), {{proc1, schedule1}, {proc2, schedule2}}, synchronous_offsets);

  EXPECT_TRUE(package_schedule.IsSynchronousSchedule());
  EXPECT_THAT(package_schedule.GetSchedules().at(proc1).GetCycleMap(),
              Not(Contains(Key(literal1.node()))));
  EXPECT_THAT(package_schedule.GetSchedules().at(proc2).GetCycleMap(),
              Not(Contains(Key(literal2.node()))));
  EXPECT_EQ(package_schedule.GetSynchronousCycle(add1.node()), 0);
  EXPECT_EQ(package_schedule.GetSynchronousCycle(add2.node()), 42);

  XLS_ASSERT_OK_AND_ASSIGN(PackageScheduleProto proto,
                           package_schedule.ToProto(TestDelayEstimator()));
  XLS_ASSERT_OK_AND_ASSIGN(PackageSchedule clone,
                           PackageSchedule::FromProto(p.get(), proto));

  EXPECT_TRUE(clone.IsSynchronousSchedule());
  EXPECT_THAT(clone.GetSchedules().at(proc1).GetCycleMap(),
              Not(Contains(Key(literal1.node()))));
  EXPECT_THAT(clone.GetSchedules().at(proc2).GetCycleMap(),
              Not(Contains(Key(literal2.node()))));
  EXPECT_EQ(clone.GetSynchronousCycle(add1.node()), 0);
  EXPECT_EQ(clone.GetSynchronousCycle(add2.node()), 42);
}

TEST_P(PipelineScheduleTest, ProcWithExplicitStateAccess) {
  Package p(TestName());
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue current = pb.StateRead(se);
  BValue add_val = pb.Add(current, pb.Literal(UBits(1, 32)));

  pb.Send(out_ch, add_val);

  pb.Next(se, add_val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(2);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  EXPECT_EQ(schedule.length(), 1);
}

TEST_P(PipelineScheduleTest, ProcWithMultipleStateReads) {
  Package p(TestName());
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue read1 = pb.StateRead(se);

  // Create a second read with a predicate
  BValue cond = pb.Literal(UBits(1, 1));
  BValue read2 = pb.StateRead(se, cond);

  BValue add_val = pb.Add(read1, read2);
  pb.Send(out_ch, add_val);

  pb.Next(se, add_val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(2);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  EXPECT_EQ(schedule.length(), 1);
}

TEST_P(PipelineScheduleTest, ProcDecoupledFindMinimumCaseThroughput) {
  Package p(TestName());
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue current = pb.StateRead(se);
  BValue first_add = pb.Add(current, pb.Literal(UBits(1, 32)));
  BValue second_add = pb.Add(first_add, pb.Literal(UBits(2, 32)));
  BValue third_add = pb.Add(second_add, pb.Literal(UBits(3, 32)));

  pb.Send(out_ch, third_add);
  BValue next = pb.Next(se, third_add);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(1);
  options.minimize_worst_case_throughput(true);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));
  EXPECT_EQ(schedule.cycle(current.node()), 0);
  EXPECT_EQ(schedule.cycle(next.node()), 2);

  ASSERT_TRUE(proc->GetInitiationInterval().has_value());
  EXPECT_EQ(proc->GetInitiationInterval().value(), 3);

  EXPECT_LE(schedule.cycle(next.node()) - schedule.cycle(current.node()),
            *proc->GetInitiationInterval() - 1);
}

TEST_P(PipelineScheduleTest,
       ProcWithMultipleStateReadsFindMinimumWorstCaseThroughput) {
  Package p(TestName());
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BStateElement cond_elem =
      pb.StateElement("cond", Value(UBits(0, 1)), /*non_synthesizable=*/false);

  BValue cond = pb.StateRead(cond_elem);

  BValue read1 = pb.StateRead(se, cond);
  BValue first_add = pb.Add(read1, pb.Literal(UBits(1, 32)));
  BValue second_add = pb.Add(first_add, pb.Literal(UBits(2, 32)));

  BValue read2 = pb.StateRead(se, pb.Not(cond));
  BValue third_add = pb.Add(second_add, read2);

  pb.Send(out_ch, third_add);
  BValue next = pb.Next(se, third_add);
  pb.Next(cond_elem, pb.Not(cond));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(1);
  options.minimize_worst_case_throughput(true);
  options.add_constraint(NodeInCycleConstraint(read2.node(), 1));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));
  EXPECT_EQ(schedule.cycle(read1.node()), 0);
  EXPECT_EQ(schedule.cycle(read2.node()), 1);
  EXPECT_EQ(schedule.cycle(next.node()), 2);

  ASSERT_TRUE(proc->GetInitiationInterval().has_value());
  EXPECT_EQ(proc->GetInitiationInterval().value(), 3);
}

TEST_P(PipelineScheduleTest, DeadAfterSynthesisStateReadBeforeWrite) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tkn);
  BValue rcv_tkn = pb.TupleIndex(rcv, 0);
  BValue data = pb.TupleIndex(rcv, 1);
  BValue a = pb.Add(data, pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  BValue c = pb.Add(b, pb.Literal(UBits(3, 32)));
  pb.Send(ch_out, rcv_tkn, c);

  // Dead-after-synthesis state element whose read is predicated on a late live
  // node while its Next writes a cycle-0 literal.
  BValue delayed_pred = pb.BitSlice(c, /*start=*/0, /*width=*/1);
  BStateElement st = pb.StateElement("non_synth", Value(UBits(0, 8)),
                                     /*non_synthesizable=*/true);
  BValue sr = pb.StateRead(st, /*predicate=*/delayed_pred);
  BValue nxt = pb.Next(sr, pb.Literal(UBits(0, 8)));
  pb.Trace(rcv_tkn, pb.Literal(UBits(1, 1)), {sr}, "val={}");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(2);
  options.worst_case_throughput(1);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));
  EXPECT_GE(schedule.cycle(sr.node()), 1);
  EXPECT_EQ(schedule.cycle(nxt.node()), schedule.cycle(sr.node()));
}

TEST_P(PipelineScheduleErrorTest, ProcWithZeroReadsErrors) {
  Package p(TestName());
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);

  BValue add_val = pb.Literal(UBits(42, 32));
  pb.Next(se, add_val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(2);

  EXPECT_THAT(RunPipelineSchedule(proc, TestDelayEstimator(), options),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("has no reads")));
}

TEST_P(PipelineScheduleTest, ArcThroughputEnforcedWithoutDefaultConstraints) {
  Package p(TestName());
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in_ch", ChannelOps::kReceiveOnly, u32));

  // The receive depends on a send of the state, so with a SendThenRecv latency
  // of 1 the next value lands at least one cycle after the state read.
  ProcBuilder pb("the_proc", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)));
  BValue read = pb.StateRead(se, /*predicate=*/std::nullopt, "R");
  BValue send = pb.Send(out_ch, pb.Literal(Value::Token()), read);
  BValue recv = pb.Receive(in_ch, send);
  BValue next = pb.Next(se, pb.TupleIndex(recv, 1), /*pred=*/std::nullopt, "W");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options = this->options();
  options.clock_period_ps(1000)
      .pipeline_stages(3)
      .clear_constraints()
      .add_constraint(SendThenRecvConstraint(1))
      .worst_case_throughput(0)
      .arc_worst_case_throughput({{{"W", "R"}, 2}});
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));
  EXPECT_EQ(schedule.cycle(next.node()) - schedule.cycle(read.node()), 1);

  // An arc throughput of 1 requires the next value in the same cycle as the
  // state read, which conflicts with the SendThenRecv latency, even though
  // `options.constraints()` has no backedge-specific constraint.
  options.arc_worst_case_throughput({{{"W", "R"}, 1}});
  EXPECT_THAT(RunPipelineSchedule(proc, TestDelayEstimator(), options),
              absl_testing::StatusIs(testing::Not(absl::StatusCode::kOk)));
}

INSTANTIATE_TEST_SUITE_P(
    PipelineScheduleTest, PipelineScheduleTest,
    testing::Values(
        Strategies{SchedulingStrategy::ASAP, SchedulingStrategy::ASAP},
        Strategies{SchedulingStrategy::ASAP, SchedulingStrategy::SDC},
        Strategies{SchedulingStrategy::SDC, SchedulingStrategy::ASAP},
        Strategies{SchedulingStrategy::SDC, SchedulingStrategy::SDC},
        Strategies{SchedulingStrategy::RANDOM, SchedulingStrategy::ASAP},
        Strategies{SchedulingStrategy::RANDOM, SchedulingStrategy::SDC}),
    testing::PrintToStringParamName());
INSTANTIATE_TEST_SUITE_P(
    PipelineScheduleErrorTest, PipelineScheduleErrorTest,
    testing::Values(
        Strategies{SchedulingStrategy::ASAP, SchedulingStrategy::ASAP},
        Strategies{SchedulingStrategy::ASAP, SchedulingStrategy::SDC},
        Strategies{SchedulingStrategy::SDC, SchedulingStrategy::ASAP},
        Strategies{SchedulingStrategy::SDC, SchedulingStrategy::SDC}),
    testing::PrintToStringParamName());
// TODO(allight): Ideally this suite wouldn't need to exist and all error
// messages would be handled generically.
INSTANTIATE_TEST_SUITE_P(SdcOnlyPipelineScheduleErrorTest,
                         SdcOnlyPipelineScheduleErrorTest,
                         testing::Values(Strategies{SchedulingStrategy::SDC,
                                                    SchedulingStrategy::SDC},
                                         Strategies{SchedulingStrategy::SDC,
                                                    SchedulingStrategy::ASAP}),
                         testing::PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(AsapPipelineScheduleTest, AsapPipelineScheduleTest,
                         testing::Values(Strategies{SchedulingStrategy::ASAP,
                                                    SchedulingStrategy::ASAP}),
                         testing::PrintToStringParamName());

INSTANTIATE_TEST_SUITE_P(SdcPipelineScheduleTest, SdcPipelineScheduleTest,
                         testing::Values(Strategies{SchedulingStrategy::SDC,
                                                    SchedulingStrategy::SDC}),
                         testing::PrintToStringParamName());
INSTANTIATE_TEST_SUITE_P(RandomPipelineScheduleTest, RandomPipelineScheduleTest,
                         testing::Values(Strategies{SchedulingStrategy::RANDOM,
                                                    SchedulingStrategy::ASAP},
                                         Strategies{SchedulingStrategy::RANDOM,
                                                    SchedulingStrategy::SDC}),
                         testing::PrintToStringParamName());
INSTANTIATE_TEST_SUITE_P(SdcPrimaryPipelineScheduleTest,
                         SdcPrimaryPipelineScheduleTest,
                         testing::Values(Strategies{SchedulingStrategy::SDC,
                                                    SchedulingStrategy::SDC},
                                         Strategies{SchedulingStrategy::SDC,
                                                    SchedulingStrategy::ASAP}),
                         testing::PrintToStringParamName());

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputLabeledArcClampedByWorstCase) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  // Clamps to 2 (Next - Read <= 1)
  options.worst_case_throughput(2);
  options.arc_worst_case_throughput({{{"W1", "R1"}, 3}});

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputDefaultClampedByWorstCase) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  // Clamps to 2 (Next - Read <= 1)
  options.worst_case_throughput(2);
  options.default_arc_worst_case_throughput(4);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputUsesDefaultWhenNoWorstCaseSpecified) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.worst_case_throughput(0);
  // Fallback (Next - Read <= 1)
  options.default_arc_worst_case_throughput(2);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputUnlabeledWinsOverWildcardPattern) {
  XLS_ASSERT_OK_AND_ASSIGN(
      LabeledFeedbackArcProc setup,
      BuildLabeledFeedbackArcProc(std::nullopt, std::nullopt));
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.worst_case_throughput(0);
  // Unlabeled (2) wins over wildcard (5) due to specificity score
  options.arc_worst_case_throughput({{{"_", "_"}, 2}, {{"*", "*"}, 5}});

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputSpecificWinsOverWorstCase) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.worst_case_throughput(4);
  // Specific (2) wins over Worst Case (4)
  options.arc_worst_case_throughput({{{"W1", "R1"}, 2}});

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest, ProcFeedbackArcThroughputAmbiguousMatch) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("L_W", "L_R"));

  // Tie between (L_W, * = 4) and (*, L_R = 2). Both have score 2 but different
  // values. Should fail with ambiguous match error.
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput({{{"L_W", "*"}, 4}, {{"*", "L_R"}, 2}});

  EXPECT_THAT(RunPipelineSchedule(setup.proc, TestDelayEstimator(), options),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Ambiguous throughput configuration")));
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputAmbiguousMatchButSameValueSucceeds) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("L_W", "L_R"));
  // Overlap between ("L_W", "*") and ("*", "L_R"). Both have the same
  // specificity score (2) and the same throughput value (3).
  // This is a harmless tie and should succeed without errors.
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput({{{"L_W", "*"}, 3}, {{"*", "L_R"}, 3}});
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));
  // Throughput limit 3 allows backedge length <= 2.
  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 2);
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputAmbiguousMatchButSpecificityWins) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("L_W", "L_R"));

  // Rules ("L_W", "*") and ("*", "L_R") overlap at ("L_W", "L_R").
  // Because they have the same specificity score (2) but different values (4
  // vs 3), they would normally conflict. However, the more specific rule
  // ("L_W", "L_R") (score 4, value 2) successfully masks/resolves the tie.
  // SDC check must pass, and the solver clamps to 2 (Next - Read <= 1).
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput(
      {{{"L_W", "*"}, 4}, {{"*", "L_R"}, 3}, {{"L_W", "L_R"}, 2}});

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest,
       ProcFeedbackArcThroughputWorstCaseZeroNotEnforced) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("L_W", "L_R"));

  // worst_case = 0 (not enforced), specific = 2 (enforced).
  // Effective limit should be 2 (Next - Read <= 1).
  SchedulingOptions options;
  options.clock_period_ps(2);
  // Not enforced
  options.worst_case_throughput(0);
  options.arc_worst_case_throughput({{{"L_W", "L_R"}, 2}});

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  EXPECT_LE(
      schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()), 1);
}

TEST_F(PipelineScheduleTest, ProcFeedbackArcThroughputUnusedPattern) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  // Typo in pattern: "W2" doesn't exist
  options.arc_worst_case_throughput({{{"W2", "R1"}, 2}});

  EXPECT_THAT(RunPipelineSchedule(setup.proc, TestDelayEstimator(), options),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr(
                      "Throughput override pattern \"W2,R1\" did not match any "
                      "feedback arc in the package test_package")));
}

TEST_F(PipelineScheduleTest, VerifyConstraintsSucceedsWithUnlabeledArc) {
  XLS_ASSERT_OK_AND_ASSIGN(
      LabeledFeedbackArcProc setup,
      BuildLabeledFeedbackArcProc(std::nullopt, std::nullopt));
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput({{{"_", "_"}, 2}});
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));
  XLS_EXPECT_OK(schedule.VerifyConstraints(options.constraints(), options));
}

TEST_F(PipelineScheduleTest, VerifyConstraintsSucceedsWithCustomArcThroughput) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput({{{"W1", "R1"}, 2}, {{"*", "*"}, 5}});

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  XLS_EXPECT_OK(schedule.VerifyConstraints(options.constraints(), options));
}

TEST_F(PipelineScheduleTest, ProcFeedbackArcThroughputMultiProc) {
  auto package = CreatePackage();

  // Proc 1: has ("W1", "R1")
  ProcBuilder pb1("proc_1", package.get());
  BStateElement se1 = pb1.StateElement("st1", Value(UBits(0, 32)),
                                       /*non_synthesizable=*/false);
  BValue read1 = pb1.StateRead(se1, /*predicate=*/std::nullopt, "R1");
  BValue add1 = pb1.Add(read1, pb1.Literal(UBits(1, 32)));
  pb1.Next(se1, add1, /*pred=*/std::nullopt, "W1");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc1, pb1.Build());

  // Proc 2: has ("W2", "R2")
  ProcBuilder pb2("proc_2", package.get());
  BStateElement se2 = pb2.StateElement("st2", Value(UBits(0, 32)),
                                       /*non_synthesizable=*/false);
  BValue read2 = pb2.StateRead(se2, /*predicate=*/std::nullopt, "R2");
  BValue add2 = pb2.Add(read2, pb2.Literal(UBits(1, 32)));
  pb2.Next(se2, add2, /*pred=*/std::nullopt, "W2");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc2, pb2.Build());

  // Pattern ("W1", "*") matches in proc_1.
  // Pattern ("W2", "*") matches in proc_2.
  // Pattern ("*", "R1") matches in proc_1 (ambiguous pattern but throughput
  // is the same).
  // Pattern ("*", "*") matches in both procs but should be masked by more
  // specific rules
  // In package-wide checking, all of these are used across the package.
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput(
      {{{"W1", "*"}, 2}, {{"W2", "*"}, 2}, {{"*", "R1"}, 2}, {{"*", "*"}, 4}});

  // Scheduling both should succeed because package-wide validation passes
  XLS_EXPECT_OK(RunPipelineSchedule(proc1, TestDelayEstimator(), options));
  XLS_EXPECT_OK(RunPipelineSchedule(proc2, TestDelayEstimator(), options));
}

TEST_F(PipelineScheduleTest, VerifyConstraintsFailsWithViolatedArcThroughput) {
  XLS_ASSERT_OK_AND_ASSIGN(LabeledFeedbackArcProc setup,
                           BuildLabeledFeedbackArcProc("W1", "R1"));
  SchedulingOptions options;
  options.clock_period_ps(2);
  options.arc_worst_case_throughput({{{"W1", "R1"}, 2}});
  // Force read to cycle 0 and next to cycle 1 to ensure backedge length is
  // exactly 1.
  options.add_constraint(NodeInCycleConstraint(setup.read.node(), 0));
  options.add_constraint(NodeInCycleConstraint(setup.next.node(), 1));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(setup.proc, TestDelayEstimator(), options));

  // Create a tighter constraint manually that is violated by the schedule
  SchedulingOptions tighter_options;
  tighter_options.clock_period_ps(2);
  tighter_options.arc_worst_case_throughput({{{"W1", "R1"}, 1}});

  EXPECT_THAT(schedule.VerifyConstraints(tighter_options.constraints(),
                                         tighter_options),
              absl_testing::StatusIs(
                  absl::StatusCode::kResourceExhausted,
                  testing::HasSubstr("Scheduling constraint violated")));
}

TEST_F(PipelineScheduleTest, ProcStateReadBeforeWriteSucceeds) {
  Package p(TestName());
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));

  ProcBuilder pb("the_proc", &p);
  BValue tkn = pb.Literal(Value::Token());
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);

  // Read state value, add logic to force it late in the pipeline
  BValue read = pb.StateRead(se);
  BValue neg1 = pb.Negate(read);
  BValue neg2 = pb.Negate(neg1);
  BValue neg3 = pb.Negate(neg2);
  pb.Send(out_ch, tkn, neg3);

  // Next-state update is just a constant, completely independent!
  // This would normally be scheduled at cycle 0 if not constrained.
  BValue next = pb.Next(se, pb.Literal(UBits(42, 32)));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  // Configure SDC with NodeInCycleConstraint to push StateRead to stage 2.
  // SDC must be forced to schedule Next at stage >= 2 to satisfy
  // read-before-write constraint.
  SchedulingOptions options;
  options.clock_period_ps(1);
  options.pipeline_stages(5);
  options.add_constraint(NodeInCycleConstraint(read.node(), 2));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  EXPECT_GE(schedule.cycle(next.node()), schedule.cycle(read.node()));
}

TEST_F(PipelineScheduleTest,
       ProcStateReadBeforeWriteConstraintMutualExclusion) {
  Package p(TestName());
  Type* u1 = p.GetBitsType(1);
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p.CreateStreamingChannel("in_ch", ChannelOps::kReceiveOnly, u1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out_ch", ChannelOps::kSendOnly, u32));
  ProcBuilder pb("the_proc", &p);
  BValue tkn = pb.Literal(Value::Token());
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue rcv = pb.Receive(in_ch, tkn);
  BValue rcv_tkn = pb.TupleIndex(rcv, 0);
  BValue cond = pb.TupleIndex(rcv, 1);
  BValue cond_not = pb.Not(cond);
  // StateRead triggers only when cond is TRUE
  BValue read_mutually_exclusive = pb.StateRead(se, cond);
  pb.Send(out_ch, rcv_tkn, read_mutually_exclusive);

  // ADDED: StateRead triggers when cond is FALSE (cond_not is TRUE)
  // This satisfies the "read before write" check for the write path.
  BValue read_for_write = pb.StateRead(se, cond_not);
  // Next-state update triggers only when cond is FALSE (cond_not is TRUE)
  BValue next = pb.Next(se, pb.Literal(UBits(42, 32)), cond_not);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  // Constraints:
  // - Force the main read (when cond is TRUE) to stage 2.
  // - Force the dummy read (when cond is FALSE) to stage 0.
  // - Force the write (when cond is FALSE) to stage 1.
  SchedulingOptions options;
  options.clock_period_ps(1);
  options.pipeline_stages(5);
  options.worst_case_throughput(2);
  options.add_constraint(
      NodeInCycleConstraint(read_mutually_exclusive.node(), 2));
  options.add_constraint(NodeInCycleConstraint(read_for_write.node(), 0));
  options.add_constraint(NodeInCycleConstraint(next.node(), 1));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));
  // Verify schedule:
  // - next (1) is scheduled after read_for_write (0) -> OK (same activation)
  // - next (1) is scheduled before read (2) -> OK (mutually exclusive)
  EXPECT_EQ(schedule.cycle(read_for_write.node()), 0);
  EXPECT_EQ(schedule.cycle(next.node()), 1);
  EXPECT_EQ(schedule.cycle(read_mutually_exclusive.node()), 2);
}
TEST_F(PipelineScheduleTest, DecoupledNextIsOutOfCycle) {
  Package p(TestName());
  ProcBuilder pb("the_proc", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue read = pb.StateRead(se);
  BValue next = pb.Next(se, read);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  // Run scheduler to get a valid base schedule first.
  SchedulingOptions options;
  options.clock_period_ps(1);
  options.pipeline_stages(2);
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  ScheduleCycleMap cycle_map = schedule.GetCycleMap();
  cycle_map[read.node()] = 0;
  cycle_map[next.node()] = 1;
  XLS_ASSERT_OK_AND_ASSIGN(schedule, PipelineSchedule::Create(proc, cycle_map));
  EXPECT_EQ(schedule.cycle(read.node()), 0);
  EXPECT_EQ(schedule.cycle(next.node()), 1);
  // Read is consumed by Next in cycle 1, so read IS live out of cycle 0
  EXPECT_TRUE(schedule.IsLiveOutOfCycle(read.node(), 0));
  // By cycle 1 (where Next is), read no longer requires a pipeline register
  // and isn't live out of cycle 1.
  EXPECT_FALSE(schedule.IsLiveOutOfCycle(read.node(), 1));
}
TEST_F(PipelineScheduleTest, ProcWriteBeforeReadFailsVerification) {
  Package p(TestName());
  ProcBuilder pb("the_proc", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue read = pb.StateRead(se);
  BValue next = pb.Next(se, pb.Literal(UBits(42, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  // Run scheduler to get a valid base schedule first.
  SchedulingOptions options;
  options.clock_period_ps(1);
  options.pipeline_stages(3);
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule valid_schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  // Modify the valid cycle map to violate sequential safety.
  ScheduleCycleMap cycle_map = valid_schedule.GetCycleMap();
  cycle_map[read.node()] = 2;
  cycle_map[next.node()] = 0;

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::Create(proc, cycle_map));

  // Verification should fail because next (0) is scheduled before read (2).
  EXPECT_THAT(schedule.Verify(),
              StatusIs(absl::StatusCode::kInternal,
                       testing::HasSubstr("scheduled before state read")));
}

TEST_F(PipelineScheduleTest, ProcFeedbackArcTooLongFailsVerification) {
  Package p(TestName());
  ProcBuilder pb("the_proc", &p);
  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  pb.StateRead(se);
  BValue next = pb.Next(se, pb.Literal(UBits(42, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  // Run scheduler to get a valid base schedule first.
  SchedulingOptions options;
  options.clock_period_ps(1);
  options.pipeline_stages(3);
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule valid_schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(), options));

  // Set worst-case throughput to 2.
  // So we need: cycle(next) - cycle(read) < 2.
  proc->SetInitiationInterval(2);

  // Modify the valid cycle map.
  ScheduleCycleMap cycle_map = valid_schedule.GetCycleMap();
  cycle_map[next.node()] = 2;

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule schedule,
                           PipelineSchedule::Create(proc, cycle_map));

  // Verification should fail because next (2) - read (0) = 2
  EXPECT_THAT(schedule.Verify(),
              StatusIs(absl::StatusCode::kInternal,
                       testing::HasSubstr("scheduled too late after")));
}

class PerNodeDelayEstimator : public DelayEstimator {
 public:
  explicit PerNodeDelayEstimator(absl::flat_hash_map<Node*, int64_t> delays)
      : DelayEstimator("per_node"), delays_(std::move(delays)) {}

  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    if (auto it = delays_.find(node); it != delays_.end()) {
      return it->second;
    }
    return 0;
  }

 private:
  absl::flat_hash_map<Node*, int64_t> delays_;
};

// Certifies that ASAP and SDC agree on schedule feasibility (in particular,
// whenever SDC finds a feasible schedule, ASAP finds one as well) and, when
// minimizing clock period or worst-case throughput, `find_bounds_strategy=ASAP`
// yields the exact same result as `find_bounds_strategy=SDC`.
void VerifyAsapMatchesSdcFeasibility(FunctionBase* f,
                                     const DelayEstimator& delay_estimator,
                                     const SchedulingOptions& base_options) {
  std::optional<int64_t> saved_ii =
      f->IsProc() ? f->AsProcOrDie()->GetInitiationInterval() : std::nullopt;
  auto restore_ii = [&]() {
    if (!f->IsProc()) {
      return;
    }
    if (saved_ii.has_value()) {
      f->AsProcOrDie()->SetInitiationInterval(*saved_ii);
    } else {
      f->AsProcOrDie()->ClearInitiationInterval();
    }
  };
  auto run_with = [&](SchedulingStrategy primary, SchedulingStrategy bounds)
      -> std::pair<absl::StatusOr<PipelineSchedule>, std::optional<int64_t>> {
    restore_ii();
    SchedulingOptions opts = base_options;
    opts.strategy(primary)
        .find_bounds_strategy(bounds)
        .minimize_clock_on_failure(false)
        .failure_behavior(
            SchedulingFailureBehavior{.explain_infeasibility = false});
    absl::StatusOr<PipelineSchedule> schedule =
        RunPipelineSchedule(f, delay_estimator, opts);
    std::optional<int64_t> resulting_ii =
        f->IsProc() ? f->AsProcOrDie()->GetInitiationInterval() : std::nullopt;
    return {std::move(schedule), resulting_ii};
  };

  auto [sdc_schedule, sdc_ii] =
      run_with(SchedulingStrategy::SDC, SchedulingStrategy::SDC);
  auto [asap_schedule, asap_ii] =
      run_with(SchedulingStrategy::ASAP, SchedulingStrategy::ASAP);

  EXPECT_EQ(asap_schedule.ok(), sdc_schedule.ok())
      << "Feasibility mismatch for " << f->name()
      << "\nSDC status: " << sdc_schedule.status()
      << "\nASAP status: " << asap_schedule.status() << "\nIR:\n"
      << f->DumpIr();
  if (sdc_schedule.ok() && asap_schedule.ok()) {
    EXPECT_EQ(asap_schedule->length(), sdc_schedule->length());
    if (f->IsProc()) {
      EXPECT_EQ(asap_ii, sdc_ii);
    }
  }

  if (!base_options.clock_period_ps().has_value() ||
      base_options.minimize_worst_case_throughput()) {
    auto [sdc_asap_bounds, sdc_asap_ii] =
        run_with(SchedulingStrategy::SDC, SchedulingStrategy::ASAP);
    EXPECT_EQ(sdc_asap_bounds.ok(), sdc_schedule.ok())
        << "Bounds feasibility mismatch for " << f->name()
        << "\nSDC(SDC bounds) status: " << sdc_schedule.status()
        << "\nSDC(ASAP bounds) status: " << sdc_asap_bounds.status();
    if (sdc_schedule.ok() && sdc_asap_bounds.ok()) {
      if (!base_options.clock_period_ps().has_value()) {
        EXPECT_EQ(sdc_asap_bounds->min_clock_period_ps(),
                  sdc_schedule->min_clock_period_ps());
      }
      if (f->IsProc()) {
        EXPECT_EQ(sdc_asap_ii, sdc_ii);
      }
    }
  }
  restore_ii();
}

// Function with DifferenceConstraint (positive, zero, negative, chained),
// NodeInCycleConstraint, MinDelay, and additional I/O delays.
TEST_F(PipelineScheduleTest, AsapFeasibilityMatchesSdcForFunctionConstraints) {
  Package p("func_parity");
  Type* u32 = p.GetBitsType(32);
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u32);
  BValue tkn = fb.Param("tkn", p.GetTokenType());
  BValue a = fb.Add(x, y);
  BValue b = fb.Subtract(a, y);
  BValue d_tkn = fb.MinDelay(tkn, /*delay=*/2);
  BValue c = fb.Add(b, x);
  BValue e = fb.Negate(c);
  BValue ret = fb.Tuple({e, d_tkn});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ret));

  TestDelayEstimator delay_estimator;
  std::vector<SchedulingOptions> option_sets;
  option_sets.push_back(
      SchedulingOptions()
          .add_constraint(DifferenceConstraint(b.node(), a.node(), 1))
          .add_constraint(DifferenceConstraint(a.node(), b.node(), 0))
          .add_constraint(DifferenceConstraint(e.node(), c.node(), 2))
          .add_constraint(DifferenceConstraint(d_tkn.node(), e.node(), 1)));
  option_sets.push_back(
      SchedulingOptions()
          .add_constraint(NodeInCycleConstraint(b.node(), 1))
          .add_constraint(DifferenceConstraint(b.node(), c.node(), -2))
          .additional_input_delay_ps(1)
          .additional_output_delay_ps(1));
  option_sets.push_back(
      SchedulingOptions()
          .add_constraint(NodeInCycleConstraint(c.node(), 2))
          .add_constraint(DifferenceConstraint(e.node(), a.node(), 1)));

  for (const SchedulingOptions& base : option_sets) {
    for (int64_t clk : {1, 2, 3, 5}) {
      VerifyAsapMatchesSdcFeasibility(
          f, delay_estimator, SchedulingOptions(base).clock_period_ps(clk));
      for (int64_t stages : {1, 2, 3, 5}) {
        VerifyAsapMatchesSdcFeasibility(
            f, delay_estimator,
            SchedulingOptions(base).clock_period_ps(clk).pipeline_stages(
                stages));
      }
    }
    for (int64_t stages : {1, 2, 3, 5}) {
      VerifyAsapMatchesSdcFeasibility(
          f, delay_estimator, SchedulingOptions(base).pipeline_stages(stages));
    }
  }
}

// Proc exercising IOConstraint (forward, negative/reverse, mutual, unbounded,
// missing channel, unsatisfiable), RecvsFirstSendsLastConstraint,
// SendThenRecvConstraint, SameChannelConstraint, backedge throughput limits,
// arc_worst_case_throughput, dead-after-synthesis state, and syntactically
// negated state predicates.
TEST_F(PipelineScheduleTest, AsapFeasibilityMatchesSdcForProcConstraints) {
  Package p("proc_parity");
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in_a,
      p.CreateStreamingChannel("in_a", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in_b,
      p.CreateStreamingChannel("in_b", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_multi,
      p.CreateStreamingChannel("multi", ChannelOps::kSendOnly, u32,
                               /*initial_values=*/{}, ChannelConfig(),
                               FlowControl::kReadyValid,
                               ChannelStrictness::kArbitraryStaticOrder));

  ProcBuilder pb("test_proc", &p);
  BValue tkn = pb.Literal(Value::Token());
  BStateElement st_live = pb.StateElement("st_live", Value(UBits(0, 32)));
  BStateElement st_dead = pb.StateElement("st_dead", Value(UBits(0, 32)));
  BStateElement st_pred = pb.StateElement("st_pred", Value(UBits(0, 32)));

  BValue r_live = pb.StateRead(st_live, /*predicate=*/std::nullopt, "r0");
  BValue r_dead = pb.StateRead(st_dead);
  BValue rcv_a = pb.Receive(ch_in_a, tkn);
  BValue pred = pb.BitSlice(pb.TupleIndex(rcv_a, 1), 0, 1);
  BValue not_pred = pb.Not(pred);
  BValue r_pred = pb.StateRead(st_pred, /*predicate=*/pred);

  BValue s1 = pb.Add(r_live, pb.TupleIndex(rcv_a, 1));
  BValue s2 = pb.Add(s1, pb.Literal(UBits(1, 32)));
  BValue s3 = pb.Add(s2, pb.Literal(UBits(2, 32)));
  pb.Next(st_live, s3, /*pred=*/std::nullopt, "w0");
  // Dead-after-synthesis next (depends only on dead state read).
  pb.Next(st_dead, pb.Add(r_dead, pb.Literal(UBits(1, 32))));
  // Syntactically negated predicate on state read vs next.
  pb.Next(st_pred, pb.Literal(UBits(7, 32)), /*pred=*/not_pred);
  (void)r_pred;

  BValue send1 = pb.Send(ch_multi, pb.TupleIndex(rcv_a, 0), s2);
  BValue send1_delayed = pb.MinDelay(send1, /*delay=*/1);
  BValue rcv_b = pb.Receive(ch_in_b, send1_delayed);
  BValue send2 = pb.Send(ch_multi, pb.TupleIndex(rcv_b, 0),
                         pb.Add(s3, pb.TupleIndex(rcv_b, 1)));
  pb.Send(ch_out, send2, s3);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  std::vector<SchedulingOptions> option_sets;
  // Negative, mutual, unbounded, and missing-channel IO constraints +
  // SendThenRecv + SameChannel + arc worst-case throughput.
  option_sets.push_back(
      SchedulingOptions()
          .clear_constraints()
          .worst_case_throughput(0)
          .arc_worst_case_throughput({{{"w0", "r0"}, 3}})
          .add_constraint(IOConstraint("in_a", IODirection::kReceive, "out",
                                       IODirection::kSend,
                                       std::numeric_limits<int64_t>::min(),
                                       std::numeric_limits<int64_t>::max()))
          .add_constraint(IOConstraint("out", IODirection::kSend, "in_a",
                                       IODirection::kReceive, -6, -1))
          .add_constraint(IOConstraint("missing", IODirection::kReceive, "out",
                                       IODirection::kSend, 1, 2))
          .add_constraint(SendThenRecvConstraint(1))
          .add_constraint(SameChannelConstraint(1)));
  // Tight arc throughput (may become infeasible at tight clock periods).
  option_sets.push_back(SchedulingOptions()
                            .clear_constraints()
                            .worst_case_throughput(0)
                            .arc_worst_case_throughput({{{"w0", "r0"}, 2}})
                            .add_constraint(SendThenRecvConstraint(1)));
  // RecvsFirstSendsLastConstraint + global worst_case_throughput.
  option_sets.push_back(
      SchedulingOptions().worst_case_throughput(2).add_constraint(
          RecvsFirstSendsLastConstraint()));
  // Minimize worst-case throughput via bounds scheduler.
  option_sets.push_back(SchedulingOptions()
                            .worst_case_throughput(0)
                            .minimize_worst_case_throughput(true));
  // Unsatisfiable IO constraint (min > max).
  option_sets.push_back(SchedulingOptions().add_constraint(IOConstraint(
      "in_a", IODirection::kReceive, "out", IODirection::kSend, 4, 2)));

  for (const SchedulingOptions& base : option_sets) {
    for (int64_t clk : {1, 2, 4}) {
      VerifyAsapMatchesSdcFeasibility(
          proc, delay_estimator, SchedulingOptions(base).clock_period_ps(clk));
      for (int64_t stages : {1, 3, 5}) {
        VerifyAsapMatchesSdcFeasibility(
            proc, delay_estimator,
            SchedulingOptions(base).clock_period_ps(clk).pipeline_stages(
                stages));
      }
    }
    for (int64_t stages : {1, 3, 5}) {
      VerifyAsapMatchesSdcFeasibility(
          proc, delay_estimator,
          SchedulingOptions(base).pipeline_stages(stages));
    }
  }
}

// Regression for fixed pipeline_stages + LastStageConstraint: pinning the
// return value to `pipeline_stages - 1` forces `w` and `u` into cycle 1, so
// both ASAP and SDC must agree on min_clock_period_ps=4 (not 2).
TEST_F(PipelineScheduleTest,
       AsapFeasibilityMatchesSdcForFixedPipelineStagesLastStage) {
  Package p("fixed_last_stage_min_clock");
  Type* u32 = p.GetBitsType(32);
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", u32);
  BValue w = fb.Add(x, x);
  BValue u = fb.Add(w, w);
  BValue ret = fb.Tuple({u});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ret));

  PerNodeDelayEstimator delay_estimator({{w.node(), 2}, {u.node(), 2}});
  SchedulingOptions opts =
      SchedulingOptions()
          .pipeline_stages(3)
          .add_constraint(NodeInCycleConstraint(u.node(), 1))
          .add_constraint(DifferenceConstraint(ret.node(), w.node(), 1));
  VerifyAsapMatchesSdcFeasibility(f, delay_estimator, opts);
  for (int64_t clk : {2, 3, 4}) {
    VerifyAsapMatchesSdcFeasibility(
        f, delay_estimator, SchedulingOptions(opts).clock_period_ps(clk));
  }
}

// Regression for untimed Literal return values: ASAP must not pin an untimed
// Literal to `pipeline_stages - 1` or propagate its lower bound to users.
TEST_F(PipelineScheduleTest, AsapFeasibilityMatchesSdcForLiteralReturnValue) {
  Package p("literal_return_value");
  Type* u8 = p.GetBitsType(8);
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", u8);
  BValue lit = fb.Literal(UBits(42, 8));
  BValue u = fb.Add(x, lit);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(lit));

  TestDelayEstimator delay_estimator;
  SchedulingOptions opts =
      SchedulingOptions().pipeline_stages(3).add_constraint(
          NodeInCycleConstraint(u.node(), 0));
  VerifyAsapMatchesSdcFeasibility(f, delay_estimator, opts);
  VerifyAsapMatchesSdcFeasibility(f, delay_estimator,
                                  SchedulingOptions(opts).clock_period_ps(2));
}

// Regression for untimed Literal return values with additional_output_delay_ps:
// untimed nodes are outside the timing model, so I/O delay decoration,
// critical-path estimation, and VerifyTiming must all skip them consistently.
TEST_F(PipelineScheduleTest, LiteralReturnValueIgnoresAdditionalOutputDelay) {
  Package p("literal_return_output_delay");
  Type* u8 = p.GetBitsType(8);

  FunctionBuilder fb_with_param("f_with_param", &p);
  fb_with_param.Param("x", u8);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f_with_param,
      fb_with_param.BuildWithReturnValue(fb_with_param.Literal(UBits(42, 8))));

  FunctionBuilder fb_no_param("f_no_param", &p);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f_no_param,
      fb_no_param.BuildWithReturnValue(fb_no_param.Literal(UBits(7, 8))));

  TestDelayEstimator delay_estimator;
  for (Function* f : {f_with_param, f_no_param}) {
    PerNodeDelayEstimator literal_delay_estimator({{f->return_value(), 10}});
    for (SchedulingStrategy strategy :
         {SchedulingStrategy::SDC, SchedulingStrategy::ASAP,
          SchedulingStrategy::RANDOM}) {
      XLS_ASSERT_OK_AND_ASSIGN(
          PipelineSchedule single_stage_schedule,
          RunPipelineSchedule(f, delay_estimator,
                              SchedulingOptions()
                                  .strategy(strategy)
                                  .pipeline_stages(1)
                                  .additional_output_delay_ps(10)));
      EXPECT_EQ(single_stage_schedule.length(), 1);
      EXPECT_EQ(single_stage_schedule.min_clock_period_ps(), 1);

      XLS_ASSERT_OK_AND_ASSIGN(
          PipelineSchedule staged_schedule,
          RunPipelineSchedule(f, delay_estimator,
                              SchedulingOptions()
                                  .strategy(strategy)
                                  .pipeline_stages(2)
                                  .additional_output_delay_ps(10)));
      EXPECT_EQ(staged_schedule.length(), 2);
      EXPECT_EQ(staged_schedule.min_clock_period_ps(), 1);

      XLS_ASSERT_OK_AND_ASSIGN(
          PipelineSchedule clocked_schedule,
          RunPipelineSchedule(f, delay_estimator,
                              SchedulingOptions()
                                  .strategy(strategy)
                                  .clock_period_ps(5)
                                  .additional_output_delay_ps(10)));
      EXPECT_EQ(clocked_schedule.length(), 1);
      XLS_EXPECT_OK(clocked_schedule.VerifyTiming(/*clock_period_ps=*/5,
                                                  literal_delay_estimator));
    }
  }
}

// Regression for SDCSchedulingModel::ExtractError with
// `infeasible_per_state_backedge_slack_pool > 1.0` and unset `pipeline_stages`
// (where `problems` starts empty because `shared_backedge_slack` is 0).
TEST_F(PipelineScheduleTest,
       ExplainInfeasibilityBackedgeSlackPoolWithoutPipelineStages) {
  Package p("backedge_slack_pool_no_stages");
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb("test_proc", &p);
  BValue tkn = pb.Literal(Value::Token());
  BValue state = pb.ReadStateElement("state", Value(Bits(32)));
  BValue send = pb.Send(ch_out, tkn, state);
  BValue delay = pb.MinDelay(send, /*delay=*/2);
  BValue rcv = pb.Receive(ch_in, /*token=*/delay);
  pb.Next(state, pb.TupleIndex(rcv, 1), /*pred=*/std::nullopt,
          /*label=*/std::nullopt, SourceInfo(), "next_state");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  EXPECT_THAT(
      RunPipelineSchedule(
          proc, delay_estimator,
          SchedulingOptions()
              .strategy(SchedulingStrategy::SDC)
              .clock_period_ps(1)
              .minimize_clock_on_failure(false)
              .failure_behavior(SchedulingFailureBehavior{
                  .explain_infeasibility = false,
                  .infeasible_per_state_backedge_slack_pool = 2.0})),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("looking at paths between state and next_state "
                         "(needs 2 additional slack)")));
}

// Regression for HandleScheduleFailure when primary SDC fails with kInternal
// (not clock-period infeasibility) while bounds_scheduler (ASAP) succeeds at
// the requested clock period.
TEST_F(PipelineScheduleTest,
       HandleScheduleFailurePreservesSdcInternalErrorWhenClockPeriodFeasible) {
  Package p("sdc_internal_error_preserved");
  Type* u32 = p.GetBitsType(32);
  FunctionBuilder fb("f", &p);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u32);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Add(x, y)));

  TestDelayEstimator delay_estimator;
  for (bool minimize_clock_on_failure : {true, false}) {
    EXPECT_THAT(RunPipelineSchedule(
                    f, delay_estimator,
                    SchedulingOptions()
                        .strategy(SchedulingStrategy::SDC)
                        .clock_period_ps(10)
                        .minimize_clock_on_failure(minimize_clock_on_failure)
                        .sdc_solution_tolerance(-1.0)),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("expected to be integer")));
  }
}

// Regression for unused dead-after-synthesis MinDelay nodes: ASAP bounds search
// (including FindMinimumWorstCaseThroughput and explain_infeasibility=false
// clock search) must skip dead-after-synthesis MinDelay operands to match
// SDCSchedulingModel::AddAllDefUseConstraints.
TEST_F(PipelineScheduleTest, DeadAfterSynthesisMinDelayMatchesSdcBoundsAndWct) {
  Package p("dead_after_synthesis_min_delay");
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));
  ProcBuilder pb("test_proc", &p);
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue sr = pb.StateRead(st);
  BValue rcv = pb.Receive(ch_in, pb.Literal(Value::Token()));
  BValue sum1 = pb.Add(sr, pb.TupleIndex(rcv, 1));
  BValue sum2 = pb.Add(sum1, pb.Literal(UBits(1, 32)));
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), sum2);
  pb.Next(sr, sum2);
  // Dead-after-synthesis subgraph ending in an unused MinDelay whose delay
  // exceeds pipeline_stages.
  BValue dead_tkn = pb.AfterAll({pb.Literal(Value::Token())});
  pb.MinDelay(dead_tkn, /*delay=*/5);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule sdc_wct_sched,
      RunPipelineSchedule(proc, delay_estimator,
                          SchedulingOptions()
                              .strategy(SchedulingStrategy::SDC)
                              .find_bounds_strategy(SchedulingStrategy::SDC)
                              .pipeline_stages(2)
                              .clock_period_ps(1)
                              .worst_case_throughput(0)
                              .minimize_worst_case_throughput(true)));
  ASSERT_EQ(proc->GetInitiationInterval(), 2);

  proc->ClearInitiationInterval();
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule asap_wct_sched,
      RunPipelineSchedule(proc, delay_estimator,
                          SchedulingOptions()
                              .strategy(SchedulingStrategy::SDC)
                              .find_bounds_strategy(SchedulingStrategy::ASAP)
                              .pipeline_stages(2)
                              .clock_period_ps(1)
                              .worst_case_throughput(0)
                              .minimize_worst_case_throughput(true)));
  EXPECT_EQ(proc->GetInitiationInterval(), 2);
  EXPECT_EQ(asap_wct_sched.length(), sdc_wct_sched.length());

  // Also verify clock-period bounds search with explain_infeasibility=false.
  proc->ClearInitiationInterval();
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule asap_min_clk_sched,
      RunPipelineSchedule(proc, delay_estimator,
                          SchedulingOptions()
                              .strategy(SchedulingStrategy::SDC)
                              .find_bounds_strategy(SchedulingStrategy::ASAP)
                              .pipeline_stages(2)
                              .worst_case_throughput(2)
                              .failure_behavior(SchedulingFailureBehavior{
                                  .explain_infeasibility = false})));
  EXPECT_EQ(asap_min_clk_sched.min_clock_period_ps(), 1);
}

// Regression: dead-after-synthesis MinDelay nodes that DO have dead users
// (such as Assert) are still checked by PipelineSchedule::Verify(), so
// ScheduleBounds must keep their MinDelay constraint.
TEST_F(PipelineScheduleTest,
       DeadAfterSynthesisMinDelayWithDeadUserPassesVerify) {
  Package p("dead_min_delay_with_assert_user");
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));
  ProcBuilder pb("test_proc", &p);
  BValue rcv = pb.Receive(ch_in, pb.Literal(Value::Token()));
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), pb.TupleIndex(rcv, 1));
  BValue dead_tkn = pb.AfterAll({pb.Literal(Value::Token())});
  BValue md = pb.MinDelay(dead_tkn, /*delay=*/2);
  BValue assert_node =
      pb.Assert(md, pb.Literal(UBits(1, 1)), "dead_min_delay_assert");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, delay_estimator,
                          SchedulingOptions()
                              .strategy(SchedulingStrategy::ASAP)
                              .pipeline_stages(3)
                              .clock_period_ps(10)));
  EXPECT_GE(
      schedule.cycle(assert_node.node()) - schedule.cycle(dead_tkn.node()), 2);
}

// Regression for C++ callers calling clear_constraints() on stateful procs
// without an explicit clock_period_ps: ASAP bounds search must still enforce
// worst_case_throughput (default II=1), matching SDCScheduler.
TEST_F(PipelineScheduleTest,
       ClearConstraintsStillEnforcesWorstCaseThroughputForAsapBounds) {
  Package p("clear_constraints_stateful_proc");
  Type* u32 = p.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));
  ProcBuilder pb("test_proc", &p);
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st);
  BValue a = pb.Add(r, pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  pb.Send(ch_out, pb.Literal(Value::Token()), r);
  pb.Next(st, b);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  PerNodeDelayEstimator delay_estimator({{a.node(), 2}, {b.node(), 2}});
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(
          proc, delay_estimator,
          SchedulingOptions().clear_constraints().pipeline_stages(2)));
  EXPECT_EQ(schedule.min_clock_period_ps(), 4);
}

// Regression for arc_worst_case_throughput=0 paired with a positive global
// worst_case_throughput: global worst_case_throughput is a strict upper bound,
// so ASAP and SDC must clamp the arc to global WCT (matching Verify()).
TEST_F(PipelineScheduleTest,
       AsapFeasibilityMatchesSdcForArcWctZeroClampedByGlobalWct) {
  Package p("arc_wct_zero_global_wct");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));

  ProcBuilder pb("test_proc", &p);
  BValue tkn = pb.Literal(Value::Token());
  BStateElement st = pb.StateElement("st", Value(UBits(0, 16)));
  BValue r0 = pb.StateRead(st, /*predicate=*/std::nullopt, "r0");
  BValue rcv = pb.Receive(ch_in, tkn);
  BValue sum = pb.Add(r0, pb.TupleIndex(rcv, 1));
  BValue delayed = pb.MinDelay(pb.TupleIndex(rcv, 0), /*delay=*/2);
  pb.Send(ch_out, delayed, sum);
  pb.Next(st, sum, /*pred=*/std::nullopt, "w0");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  PerNodeDelayEstimator delay_estimator({{sum.node(), 2}});
  VerifyAsapMatchesSdcFeasibility(
      proc, delay_estimator,
      SchedulingOptions()
          .clock_period_ps(2)
          .worst_case_throughput(1)
          .arc_worst_case_throughput({{{"w0", "r0"}, 0}})
          .add_constraint(NodeInCycleConstraint(sum.node(), 2)));
}

class NoOpSynthesizer : public synthesis::Synthesizer {
 public:
  NoOpSynthesizer() : synthesis::Synthesizer("NoOpSynthesizer") {}

  absl::StatusOr<int64_t> SynthesizeVerilogAndGetDelay(
      std::string_view verilog_text,
      std::string_view top_module_name) const override {
    return absl::InternalError("Unexpected synthesis call");
  }
};

TEST_F(PipelineScheduleTest, FdoSchedulesProcWithDefaultThroughput) {
  XLS_ASSERT_OK_AND_ASSIGN(
      LabeledFeedbackArcProc setup,
      BuildLabeledFeedbackArcProc(std::nullopt, std::nullopt));
  SchedulingOptions options;
  options.clock_period_ps(10)
      .use_fdo(true)
      .fdo_iteration_number(2)
      .fdo_delay_driven_path_number(0);

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineScheduleWithFdo(setup.proc, TestDelayEstimator(), options,
                                 NoOpSynthesizer()));
  EXPECT_EQ(schedule.cycle(setup.next.node()),
            schedule.cycle(setup.read.node()));
}

TEST_F(PipelineScheduleTest, FdoEnforcesProcThroughput) {
  XLS_ASSERT_OK_AND_ASSIGN(
      LabeledFeedbackArcProc setup,
      BuildLabeledFeedbackArcProc(std::nullopt, std::nullopt));
  // Pin the state update two cycles after the read. Only an interval of at
  // least three cycles or unconstrained throughput can satisfy this schedule.
  SchedulingOptions options;
  options.pipeline_stages(3)
      .clock_period_ps(10)
      .use_fdo(true)
      .fdo_iteration_number(2)
      .fdo_delay_driven_path_number(0)
      .add_constraint(NodeInCycleConstraint(setup.read.node(), 0))
      .add_constraint(NodeInCycleConstraint(setup.next.node(), 2));

  options.worst_case_throughput(2);
  EXPECT_THAT(RunPipelineScheduleWithFdo(setup.proc, TestDelayEstimator(),
                                         options, NoOpSynthesizer()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--worst_case_throughput=3")));
  for (int64_t throughput : {0, 3}) {
    options.worst_case_throughput(throughput);
    XLS_ASSERT_OK_AND_ASSIGN(
        PipelineSchedule schedule,
        RunPipelineScheduleWithFdo(setup.proc, TestDelayEstimator(), options,
                                   NoOpSynthesizer()));
    EXPECT_EQ(
        schedule.cycle(setup.next.node()) - schedule.cycle(setup.read.node()),
        2);
  }
}

struct FuzzDiffSpec {
  size_t a_idx;
  size_t b_idx;
  int max_diff;
};

struct FuzzCycleSpec {
  size_t node_idx;
  int cycle;
};

auto FuzzDiffDomain() {
  return fuzztest::StructOf<FuzzDiffSpec>(fuzztest::Arbitrary<size_t>(),
                                          fuzztest::Arbitrary<size_t>(),
                                          fuzztest::InRange(-3, 4));
}

auto FuzzCycleDomain() {
  return fuzztest::StructOf<FuzzCycleSpec>(fuzztest::Arbitrary<size_t>(),
                                           fuzztest::InRange(0, 4));
}

void AsapFeasibilityMatchesSdcForFunctions(
    std::shared_ptr<Package> p, std::vector<int> node_delays,
    std::vector<FuzzDiffSpec> diffs, std::vector<FuzzCycleSpec> cycle_pins,
    std::optional<int> pipeline_stages, std::optional<int> clock_period_ps) {
  if (!pipeline_stages.has_value() && !clock_period_ps.has_value()) {
    clock_period_ps = 2;
  }
  ASSERT_TRUE(p->GetTop().has_value());
  Function* f = p->GetTop().value()->AsFunctionOrDie();

  absl::flat_hash_map<Node*, int64_t> delays;
  if (!node_delays.empty()) {
    size_t i = 0;
    for (Node* node : f->nodes()) {
      if (!IsUntimed(node)) {
        delays[node] = node_delays[i++ % node_delays.size()];
      }
    }
  }

  SchedulingOptions options;
  if (pipeline_stages.has_value()) {
    options.pipeline_stages(*pipeline_stages);
  }
  if (clock_period_ps.has_value()) {
    options.clock_period_ps(*clock_period_ps);
  }
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead_after_synthesis,
                           GetDeadAfterSynthesisNodes(f));
  std::vector<Node*> timed_nodes;
  for (Node* node : f->nodes()) {
    if (!IsUntimed(node) && !dead_after_synthesis.contains(node)) {
      timed_nodes.push_back(node);
    }
  }
  if (!timed_nodes.empty()) {
    size_t n = timed_nodes.size();
    absl::flat_hash_set<std::pair<Node*, Node*>> seen_diffs;
    for (const FuzzDiffSpec& d : diffs) {
      Node* a = timed_nodes[d.a_idx % n];
      Node* b = timed_nodes[d.b_idx % n];
      if (seen_diffs.insert({a, b}).second) {
        options.add_constraint(DifferenceConstraint(a, b, d.max_diff));
      }
    }
    absl::flat_hash_set<Node*> seen_cycles;
    for (const FuzzCycleSpec& c : cycle_pins) {
      Node* node = timed_nodes[c.node_idx % n];
      if (seen_cycles.insert(node).second) {
        options.add_constraint(NodeInCycleConstraint(node, c.cycle));
      }
    }
  }

  PerNodeDelayEstimator delay_estimator(std::move(delays));
  VerifyAsapMatchesSdcFeasibility(f, delay_estimator, options);
}

FUZZ_TEST(AsapSdcFeasibilityFuzzTest, AsapFeasibilityMatchesSdcForFunctions)
    .WithDomains(IrFuzzDomain(), fuzztest::VectorOf(fuzztest::InRange(0, 3)),
                 fuzztest::VectorOf(FuzzDiffDomain()).WithMaxSize(3),
                 fuzztest::VectorOf(FuzzCycleDomain()).WithMaxSize(2),
                 fuzztest::OptionalOf(fuzztest::InRange(1, 5)),
                 fuzztest::OptionalOf(fuzztest::InRange(1, 6)));

// TODO: Switch AsapFeasibilityMatchesSdcForProcs to IrFuzzDomain() once the IR
// fuzzer supports procs, channels, and state elements.
struct FuzzProcOpSpec {
  int op_kind;  // 0=Add, 1=Sub, 2=Neg, 3=Not, 4=MinDelay
  size_t lhs_idx;
  size_t rhs_idx;
  int delay_ps;
  int min_delay_cycles;
};

auto FuzzProcOpDomain() {
  return fuzztest::StructOf<FuzzProcOpSpec>(
      fuzztest::InRange(0, 4), fuzztest::Arbitrary<size_t>(),
      fuzztest::Arbitrary<size_t>(), fuzztest::InRange(0, 3),
      fuzztest::InRange(0, 2));
}

struct FuzzIoSpec {
  int src_ch;  // 0=in_a, 1=in_b, 2=out_a, 3=out_b
  int tgt_ch;
  int min_lat;
  int max_lat;
  bool unbounded_min;
  bool unbounded_max;
};

void AsapFeasibilityMatchesSdcForProcs(
    std::vector<FuzzProcOpSpec> ops, std::vector<FuzzDiffSpec> diffs,
    std::vector<FuzzIoSpec> io_specs, bool use_rfsl, int send_then_recv_lat,
    int same_channel_lat, bool arbitrary_static_order,
    int worst_case_throughput, bool minimize_wct, std::optional<int> arc_wct,
    bool negated_state_pred, std::optional<int> pipeline_stages,
    std::optional<int> clock_period_ps) {
  if (!pipeline_stages.has_value() && !clock_period_ps.has_value()) {
    clock_period_ps = 2;
  }
  Package p("fuzz_proc");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_a,
      p.CreateStreamingChannel("in_a", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_b,
      p.CreateStreamingChannel("in_b", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_a,
      p.CreateStreamingChannel(
          "out_a", ChannelOps::kSendOnly, u16, /*initial_values=*/{},
          ChannelConfig(), FlowControl::kReadyValid,
          arbitrary_static_order ? ChannelStrictness::kArbitraryStaticOrder
                                 : ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_b,
      p.CreateStreamingChannel("out_b", ChannelOps::kSendOnly, u16));

  ProcBuilder pb("test_proc", &p);
  BValue tkn = pb.Literal(Value::Token());
  BStateElement st0 = pb.StateElement("st0", Value(UBits(0, 16)));
  BStateElement st1 = pb.StateElement("st1", Value(UBits(0, 16)));
  BStateElement st_dead = pb.StateElement("st_dead", Value(UBits(0, 16)));
  BValue r0 = pb.StateRead(st0, /*predicate=*/std::nullopt, "r0");
  BValue r_dead = pb.StateRead(st_dead);
  BValue rcv_a = pb.Receive(in_a, tkn);
  BValue pred = pb.BitSlice(pb.TupleIndex(rcv_a, 1), 0, 1);
  BValue r1 = negated_state_pred ? pb.StateRead(st1, pred) : pb.StateRead(st1);

  std::vector<BValue> vals = {r0, r1, pb.TupleIndex(rcv_a, 1)};
  BValue cur_tkn = pb.TupleIndex(rcv_a, 0);
  std::vector<Node*> extra_timed_nodes;
  absl::flat_hash_map<Node*, int64_t> delays;
  for (const FuzzProcOpSpec& spec : ops) {
    size_t n = vals.size();
    BValue lhs = vals[spec.lhs_idx % n];
    BValue rhs = vals[spec.rhs_idx % n];
    switch (spec.op_kind % 5) {
      case 0: {
        BValue out = pb.Add(lhs, rhs);
        delays[out.node()] = spec.delay_ps;
        vals.push_back(out);
        break;
      }
      case 1: {
        BValue out = pb.Subtract(lhs, rhs);
        delays[out.node()] = spec.delay_ps;
        vals.push_back(out);
        break;
      }
      case 2: {
        BValue out = pb.Negate(lhs);
        delays[out.node()] = spec.delay_ps;
        vals.push_back(out);
        break;
      }
      case 3: {
        BValue out = pb.Not(lhs);
        delays[out.node()] = spec.delay_ps;
        vals.push_back(out);
        break;
      }
      default: {
        cur_tkn = pb.MinDelay(cur_tkn, spec.min_delay_cycles);
        delays[cur_tkn.node()] = 0;
        extra_timed_nodes.push_back(cur_tkn.node());
        break;
      }
    }
  }

  BValue send1_val = pb.Add(r0, vals.back());
  delays[send1_val.node()] = 0;
  BValue send1 = pb.Send(out_a, cur_tkn, send1_val);
  BValue rcv_b = pb.Receive(in_b, send1);
  BValue combined = pb.Add(vals.back(), pb.TupleIndex(rcv_b, 1));
  delays[combined.node()] = 1;
  BValue send2 = pb.Send(out_a, pb.TupleIndex(rcv_b, 0), combined);
  BValue send3 = pb.Send(out_b, send2, vals[vals.size() - 2]);

  pb.Next(st0, vals.back(), /*pred=*/std::nullopt, "w0");
  pb.Next(
      st1, combined,
      negated_state_pred ? std::optional<BValue>(pb.Not(pred)) : std::nullopt);
  pb.Next(st_dead, pb.Add(r_dead, pb.Literal(UBits(1, 16))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions options;
  options.clear_constraints();
  if (pipeline_stages.has_value()) {
    options.pipeline_stages(*pipeline_stages);
  }
  if (clock_period_ps.has_value()) {
    options.clock_period_ps(*clock_period_ps);
  }
  if (send_then_recv_lat >= 0) {
    options.add_constraint(SendThenRecvConstraint(send_then_recv_lat));
  }
  if (same_channel_lat >= 0) {
    options.add_constraint(SameChannelConstraint(same_channel_lat));
  }
  if (use_rfsl) {
    options.add_constraint(RecvsFirstSendsLastConstraint());
  }
  if (minimize_wct) {
    options.worst_case_throughput(0).minimize_worst_case_throughput(true);
  } else {
    options.worst_case_throughput(worst_case_throughput);
  }
  if (arc_wct.has_value()) {
    options.arc_worst_case_throughput({{{"w0", "r0"}, *arc_wct}});
  }

  constexpr std::pair<std::string_view, IODirection> kChannels[4] = {
      {"in_a", IODirection::kReceive},
      {"in_b", IODirection::kReceive},
      {"out_a", IODirection::kSend},
      {"out_b", IODirection::kSend},
  };
  absl::flat_hash_set<std::pair<int, int>> seen_io;
  for (const FuzzIoSpec& io : io_specs) {
    int src = io.src_ch % 4;
    int tgt = io.tgt_ch % 4;
    if (!seen_io.insert({src, tgt}).second) {
      continue;
    }
    const auto& [src_name, src_dir] = kChannels[src];
    const auto& [tgt_name, tgt_dir] = kChannels[tgt];
    int64_t min_lat =
        io.unbounded_min ? std::numeric_limits<int64_t>::min() : io.min_lat;
    int64_t max_lat =
        io.unbounded_max ? std::numeric_limits<int64_t>::max() : io.max_lat;
    options.add_constraint(
        IOConstraint(src_name, src_dir, tgt_name, tgt_dir, min_lat, max_lat));
  }

  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead_after_synthesis,
                           GetDeadAfterSynthesisNodes(proc));
  std::vector<Node*> timed_nodes = {rcv_a.node(), send1.node(), rcv_b.node(),
                                    send2.node(), send3.node()};
  for (const BValue& v : vals) {
    if (!dead_after_synthesis.contains(v.node())) {
      timed_nodes.push_back(v.node());
    }
  }
  for (Node* node : extra_timed_nodes) {
    if (!dead_after_synthesis.contains(node)) {
      timed_nodes.push_back(node);
    }
  }
  size_t n = timed_nodes.size();
  absl::flat_hash_set<std::pair<Node*, Node*>> seen_diffs;
  for (const FuzzDiffSpec& d : diffs) {
    Node* a = timed_nodes[d.a_idx % n];
    Node* b = timed_nodes[d.b_idx % n];
    if (seen_diffs.insert({a, b}).second) {
      options.add_constraint(DifferenceConstraint(a, b, d.max_diff));
    }
  }

  PerNodeDelayEstimator delay_estimator(std::move(delays));
  VerifyAsapMatchesSdcFeasibility(proc, delay_estimator, options);
}

auto FuzzIoDomain() {
  return fuzztest::StructOf<FuzzIoSpec>(
      fuzztest::InRange(0, 3), fuzztest::InRange(0, 3),
      fuzztest::InRange(-4, 4), fuzztest::InRange(-4, 4),
      fuzztest::Arbitrary<bool>(), fuzztest::Arbitrary<bool>());
}

FUZZ_TEST(AsapSdcFeasibilityFuzzTest, AsapFeasibilityMatchesSdcForProcs)
    .WithDomains(
        fuzztest::VectorOf(FuzzProcOpDomain()).WithMinSize(2).WithMaxSize(5),
        fuzztest::VectorOf(FuzzDiffDomain()).WithMaxSize(2),
        fuzztest::VectorOf(FuzzIoDomain()).WithMaxSize(2),
        fuzztest::Arbitrary<bool>(), fuzztest::InRange(-1, 2),
        fuzztest::InRange(-1, 2), fuzztest::Arbitrary<bool>(),
        fuzztest::InRange(0, 4), fuzztest::Arbitrary<bool>(),
        fuzztest::OptionalOf(fuzztest::InRange(0, 4)),
        fuzztest::Arbitrary<bool>(),
        fuzztest::OptionalOf(fuzztest::InRange(1, 5)),
        fuzztest::OptionalOf(fuzztest::InRange(1, 6)));
}  // namespace
}  // namespace xls
