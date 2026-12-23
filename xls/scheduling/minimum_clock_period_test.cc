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

#include "xls/scheduling/minimum_clock_period.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/op.h"
#include "xls/ir/proc_elaboration.h"
#include "xls/scheduling/asap_scheduler.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduler.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/sdc_scheduler.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::Ge;
using ::testing::HasSubstr;

// Delay estimator returning explicit per-node delays (defaulting to 0).
class MapDelayEstimator : public DelayEstimator {
 public:
  explicit MapDelayEstimator(absl::flat_hash_map<Node*, int64_t> delays)
      : DelayEstimator("map_delay"), delays_(std::move(delays)) {}

  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    if (auto it = delays_.find(node); it != delays_.end()) {
      return it->second;
    }
    return 0;
  }

 private:
  absl::flat_hash_map<Node*, int64_t> delays_;
};

// Scheduler wrapper that records every probed clock period.
class RecordingScheduler : public Scheduler {
 public:
  explicit RecordingScheduler(Scheduler& wrapped)
      : Scheduler("RecordingScheduler"), wrapped_(wrapped) {}

  absl::Status AddConstraints(
      absl::Span<const SchedulingConstraint> constraints) override {
    return wrapped_.AddConstraints(constraints);
  }

  absl::StatusOr<ScheduleCycleMap> Schedule(
      std::optional<int64_t> pipeline_stages, int64_t clock_period_ps,
      SchedulingFailureBehavior failure_behavior,
      std::optional<int64_t> worst_case_throughput = std::nullopt) override {
    probed_clock_periods_.push_back(clock_period_ps);
    return wrapped_.Schedule(pipeline_stages, clock_period_ps, failure_behavior,
                             worst_case_throughput);
  }

  absl::Span<const int64_t> probed_clock_periods() const {
    return probed_clock_periods_;
  }

 private:
  Scheduler& wrapped_;
  std::vector<int64_t> probed_clock_periods_;
};

class MinimumClockPeriodTest : public IrTestBase {};

TEST_F(MinimumClockPeriodTest, TighterLowerBoundAvoidsProbesBelowMaxNodeDelay) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue op1 = fb.Negate(x);
  BValue op2 = fb.Not(op1);
  BValue op3 = fb.Negate(op2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(op3));

  MapDelayEstimator delay_estimator({
      {op1.node(), 1000},
      {op2.node(), 1000},
      {op3.node(), 1000},
  });
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  // Unspecified pipeline_stages: minimum feasible clock period is the max
  // single-node delay (1000 ps). Tightening the lower bound to max_v delay(v)
  // avoids probing any period < 1000 and finishes in 2 probes (3000, 1000).
  {
    ASAPScheduler asap(graph, delay_estimator);
    RecordingScheduler recorder(asap);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/std::nullopt,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(1000));
    EXPECT_THAT(recorder.probed_clock_periods(), Each(Ge(1000)));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 2);
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);
    RecordingScheduler recorder(*sdc);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/std::nullopt,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(1000));
    EXPECT_THAT(recorder.probed_clock_periods(), Each(Ge(1000)));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 2);
  }
}

TEST_F(MinimumClockPeriodTest, InitialProbeSnappingShortCircuitsSearch) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue op1 = fb.Not(x);
  BValue op2 = fb.Negate(op1);
  BValue op3 = fb.Not(op2);
  BValue op4 = fb.Negate(op3);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(op4));

  // Critical path is 1900 ps, max single-node delay is 1000 ps. Pinning op3 to
  // stage 0 and op4 to stage 1 forces op1..op3 into stage 0 (900 ps) and op4
  // into stage 1 (1000 ps), so even the initial pessimistic probe achieves
  // 1000 ps == optimistic bound.
  MapDelayEstimator delay_estimator({
      {op1.node(), 300},
      {op2.node(), 300},
      {op3.node(), 300},
      {op4.node(), 1000},
  });
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));
  const std::vector<SchedulingConstraint> constraints = {
      NodeInCycleConstraint(op3.node(), 0),
      NodeInCycleConstraint(op4.node(), 1),
  };

  {
    ASAPScheduler asap(graph, delay_estimator);
    XLS_ASSERT_OK(asap.AddConstraints(constraints));
    RecordingScheduler recorder(asap);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(1000));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 1);
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);
    XLS_ASSERT_OK(sdc->AddConstraints(constraints));
    RecordingScheduler recorder(*sdc);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(1000));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 1);
  }
}

TEST_F(MinimumClockPeriodTest, MidSearchSnappingSkipsGapAboveAchievedDelay) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue op1 = fb.Not(x);
  BValue op2 = fb.Negate(op1);
  BValue op3 = fb.Not(op2);
  BValue op4 = fb.Negate(op3);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(op4));

  // Critical path = 320000 ps, pipeline_stages = 2 -> optimistic = 160000 ps.
  // Optimal 2-stage split is [op1, op2] (160001 ps) | [op3, op4] (159999 ps).
  // Initial probe at 320000 achieves 260001 ps, probe at 160000 fails, and
  // probe at 210000 achieves 160001 ps == highest_false + 1, terminating in
  // 3 total probes instead of ~19.
  MapDelayEstimator delay_estimator({
      {op1.node(), 100000},
      {op2.node(), 60001},
      {op3.node(), 100000},
      {op4.node(), 59999},
  });
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  {
    ASAPScheduler asap(graph, delay_estimator);
    RecordingScheduler recorder(asap);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(160001));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 3);
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);
    RecordingScheduler recorder(*sdc);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(160001));
    EXPECT_LE(recorder.probed_clock_periods().size(), 3);
  }
}

TEST_F(MinimumClockPeriodTest, IgnoresDeadAfterSynthesisAndUntimedNodes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue tkn = fb.Param("tkn", p->GetTokenType());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue lit = fb.Literal(UBits(1, 32));
  BValue live_add = fb.Add(x, lit);
  BValue dead_cond = fb.Eq(fb.Negate(x), lit);
  fb.Assert(tkn, dead_cond, "boom");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(live_add));

  // Give dead-after-synthesis nodes huge delays; live critical path is 25 ps.
  MapDelayEstimator delay_estimator({
      {live_add.node(), 25},
      {dead_cond.node(), 500000},
      {dead_cond.node()->operand(0), 500000},
  });
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  ASSERT_TRUE(dead.contains(dead_cond.node()));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  {
    ASAPScheduler asap(graph, delay_estimator);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, asap,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(25));
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, *sdc,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(25));
  }
}

TEST_F(MinimumClockPeriodTest, TargetClockPeriodFloorAndZeroDelayGraph) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue slice = fb.BitSlice(x, /*start=*/0, /*width=*/16);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(slice));

  MapDelayEstimator zero_delay({});
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  // Zero-delay graph returns minimum clock period 1 ps in 1 probe.
  {
    ASAPScheduler asap(graph, zero_delay);
    RecordingScheduler recorder(asap);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       zero_delay, recorder,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(1));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 1);
  }

  // Target clock period above achieved delay returns the target in 1 probe.
  {
    ASAPScheduler asap(graph, zero_delay);
    RecordingScheduler recorder(asap);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       zero_delay, recorder,
                                       SchedulingFailureBehavior(),
                                       /*target_clock_period_ps=*/50),
                IsOkAndHolds(50));
    EXPECT_EQ(recorder.probed_clock_periods().size(), 1);
  }
}

TEST_F(MinimumClockPeriodTest,
       SynchronousMultiProcGraphAccountsForCrossProcPredecessors) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);

  // Leaf proc receives from internal channel `mid` and sends on `out`.
  TokenlessProcBuilder leaf_pb(NewStyleProc(), "leaf", "tkn", p.get());
  BReceiveChannel mid_in = leaf_pb.AddInputChannel("mid", u32);
  BSendChannel out_ch = leaf_pb.AddOutputChannel("out", u32);
  BValue recv_mid = leaf_pb.Receive(mid_in);
  BValue leaf_op = leaf_pb.Negate(recv_mid);
  leaf_pb.Send(out_ch, leaf_op);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc, leaf_pb.Build());

  // Top proc receives on `in`, computes an op, sends on `mid`, and instantiates
  // `leaf`.
  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  BReceiveChannel in_ch = top_pb.AddInputChannel("in", u32);
  BSendChannel top_out = top_pb.AddOutputChannel("out", u32);
  BChannelWithInterfaces mid_ch = top_pb.AddChannel("mid", u32);
  BValue recv_in = top_pb.Receive(in_ch);
  BValue top_op = top_pb.Not(recv_in);
  top_pb.Send(mid_ch.send_interface, top_op);
  top_pb.InstantiateProc("leaf_inst", leaf_proc,
                         {mid_ch.receive_interface, top_out});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top_proc, top_pb.Build());
  XLS_ASSERT_OK(p->SetTop(top_proc));

  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab,
                           ProcElaboration::Elaborate(top_proc));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::CreateSynchronousGraph(p.get(), /*loopback_channels=*/{},
                                            elab, /*dead_after_synthesis=*/{}));

  // Cross-proc path top_op (100) -> send (0) -> recv_mid (0) -> leaf_op (150)
  // has total delay 250 ps across `sn.predecessors` (not `node->operands()`).
  // In a single stage, minimum clock period must be 250 ps; in 2 stages,
  // 150 ps (splitting across the cross-proc channel).
  MapDelayEstimator delay_estimator({
      {top_op.node(), 100},
      {leaf_op.node(), 150},
  });
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/1,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, *sdc,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(250));
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);
    EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/2,
                                       /*worst_case_throughput=*/std::nullopt,
                                       delay_estimator, *sdc,
                                       SchedulingFailureBehavior()),
                IsOkAndHolds(150));
  }
}

TEST_F(MinimumClockPeriodTest, InfeasibleSchedulePropagatesError) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue tkn = fb.Param("tkn", p->GetTokenType());
  BValue md = fb.MinDelay(tkn, /*delay=*/2);
  BValue out = fb.AfterAll({md});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(out));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  ASAPScheduler asap(graph, delay_estimator);
  EXPECT_THAT(FindMinimumClockPeriod(graph, /*pipeline_stages=*/1,
                                     /*worst_case_throughput=*/std::nullopt,
                                     delay_estimator, asap,
                                     SchedulingFailureBehavior()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Impossible to schedule")));
}

TEST_F(MinimumClockPeriodTest, ExactParityWithBruteForceMinimumPeriod) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue a = fb.Add(x, y);
  BValue b = fb.UMul(a, x);
  BValue c = fb.Subtract(b, y);
  BValue d = fb.Not(c);
  BValue e = fb.Add(d, a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(e));

  MapDelayEstimator delay_estimator({
      {a.node(), 7},
      {b.node(), 19},
      {c.node(), 11},
      {d.node(), 3},
      {e.node(), 13},
  });
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  for (std::optional<int64_t> stages :
       std::vector<std::optional<int64_t>>{std::nullopt, 1, 2, 3, 4}) {
    ASAPScheduler asap(graph, delay_estimator);
    XLS_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SDCScheduler> sdc,
        SDCScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    sdc->SetCheckFeasibility(true);

    XLS_ASSERT_OK_AND_ASSIGN(
        int64_t asap_min,
        FindMinimumClockPeriod(
            graph, stages, /*worst_case_throughput=*/std::nullopt,
            delay_estimator, asap, SchedulingFailureBehavior()));
    XLS_ASSERT_OK_AND_ASSIGN(
        int64_t sdc_min,
        FindMinimumClockPeriod(
            graph, stages, /*worst_case_throughput=*/std::nullopt,
            delay_estimator, *sdc, SchedulingFailureBehavior()));
    EXPECT_EQ(asap_min, sdc_min);

    // Verify exact optimality: asap_min is feasible and asap_min - 1 is not.
    XLS_EXPECT_OK(asap.Schedule(stages, asap_min, SchedulingFailureBehavior()));
    XLS_EXPECT_OK(sdc->Schedule(stages, sdc_min, SchedulingFailureBehavior()));
    if (asap_min > 1) {
      EXPECT_FALSE(
          asap.Schedule(stages, asap_min - 1, SchedulingFailureBehavior())
              .ok());
      EXPECT_FALSE(
          sdc->Schedule(stages, sdc_min - 1, SchedulingFailureBehavior()).ok());
    }
  }
}

TEST_F(MinimumClockPeriodTest,
       ComputeCriticalPathRejectsNegativeAndOverflowingDelays) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Not(x, SourceInfo(), "a");
  BValue b = fb.Negate(a, SourceInfo(), "b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(b));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));

  MapDelayEstimator negative_delay({{a.node(), -1}});
  EXPECT_THAT(ComputeCriticalPath(graph, negative_delay),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr int64_t kHalfMaxPlus = std::numeric_limits<int64_t>::max() / 2 + 10;
  MapDelayEstimator overflowing_delay(
      {{a.node(), kHalfMaxPlus}, {b.node(), kHalfMaxPlus}});
  EXPECT_THAT(ComputeCriticalPath(graph, overflowing_delay),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xls
