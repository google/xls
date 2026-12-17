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

#include "xls/scheduling/sdc_mcf_scheduler.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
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
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc_elaboration.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/sdc_scheduler.h"
#include "xls/scheduling/sdc_util.h"

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::DoubleNear;
using ::testing::HasSubstr;
using ::testing::Not;

class UnitDelayEstimator : public DelayEstimator {
 public:
  UnitDelayEstimator() : DelayEstimator("unit") {}
  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    if (node->Is<Param>() || node->Is<Literal>() || node->Is<StateRead>() ||
        node->Is<Next>() || node->Is<TupleIndex>() || node->Is<MinDelay>() ||
        node->Is<Receive>() || node->Is<Send>()) {
      return 0;
    }
    return 1;
  }
};

class ConstantOneDelayEstimator : public DelayEstimator {
 public:
  ConstantOneDelayEstimator() : DelayEstimator("const_one") {}
  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    return 1;
  }
};

// Evaluates the exact SDC objective value for a schedule on `graph` to verify
// exact optimality parity between `SdcMcfScheduler` and `SDCScheduler`.
double ComputeSdcObjective(const ScheduleGraph& graph,
                           const ScheduleCycleMap& cycle_map,
                           std::optional<double> throughput_weight) {
  int64_t sink_cycle = 0;
  bool has_live_out = false;
  for (const ScheduleNode& sn : graph.nodes()) {
    if (!IsUntimed(sn.node) && !sn.is_dead_after_synthesis && sn.is_live_out) {
      sink_cycle = std::max(sink_cycle, cycle_map.at(sn.node));
      has_live_out = true;
    }
  }
  double obj = 0.0;
  for (const ScheduleNode& sn : graph.nodes()) {
    Node* node = sn.node;
    if (IsUntimed(node) || sn.is_dead_after_synthesis) {
      continue;
    }
    int64_t c_u = cycle_map.at(node);
    obj += static_cast<double>(c_u);
    int64_t max_user = c_u;
    for (Node* succ : sn.successors) {
      if (!IsUntimed(succ) &&
          !graph.GetScheduleNode(succ).is_dead_after_synthesis) {
        max_user = std::max(max_user, cycle_map.at(succ));
      }
    }
    if (sn.is_live_out && has_live_out) {
      max_user = std::max(max_user, sink_cycle);
    }
    int64_t lifetime = std::max<int64_t>(0, max_user - c_u);
    obj += static_cast<double>(kSdcObjectiveScaling) *
           static_cast<double>(node->GetType()->GetFlatBitCount()) *
           static_cast<double>(lifetime);
  }
  if (throughput_weight.value_or(0.0) > 0.0) {
    absl::flat_hash_map<Next*, int64_t> max_inv_tp;
    for (const auto& [read, next] : CollectStateReadBeforeWritePairs(graph)) {
      int64_t diff = cycle_map.at(next) - cycle_map.at(read);
      auto [it, inserted] =
          max_inv_tp.try_emplace(next, std::max<int64_t>(0, diff));
      if (!inserted) {
        it->second = std::max(it->second, diff);
      }
    }
    for (const auto& [next, inv_tp] : max_inv_tp) {
      int64_t num_paths =
          next->function_base()->next_values(next->state_element()).size();
      obj += (static_cast<double>(kSdcObjectiveScaling) * *throughput_weight /
              static_cast<double>(num_paths)) *
             static_cast<double>(inv_tp);
    }
  }
  return obj;
}

class SdcMcfSchedulerTest : public IrTestBase {};

TEST_F(SdcMcfSchedulerTest, SimpleFunctionAndEmptyFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue add = fb.Add(x, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto scheduler, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler->Schedule(/*pipeline_stages=*/std::nullopt,
                          /*clock_period_ps=*/2, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(x.node()), 0);
  EXPECT_EQ(cycle_map.at(y.node()), 0);
  EXPECT_EQ(cycle_map.at(add.node()), 0);

  // Literal-only function (0 active timed nodes) schedules cleanly.
  FunctionBuilder lit_fb("lit_only", p.get());
  lit_fb.Literal(UBits(42, 32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * lit_f, lit_fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph lit_graph,
                           ScheduleGraph::Create(lit_f, {}));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto lit_sched,
      SdcMcfScheduler::Create(lit_graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap lit_map,
      lit_sched->Schedule(/*pipeline_stages=*/3, /*clock_period_ps=*/1,
                          SchedulingFailureBehavior{}));
  EXPECT_TRUE(lit_map.empty());
}

TEST_F(SdcMcfSchedulerTest, PassThroughParamUsesSinkNode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(x));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto scheduler, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler->Schedule(/*pipeline_stages=*/5, /*clock_period_ps=*/1,
                          SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(x.node()), 0);
  // The node-less sink vertex must not leak into the cycle map.
  EXPECT_FALSE(cycle_map.contains(nullptr));
  EXPECT_EQ(cycle_map.size(), 1);
}

TEST_F(SdcMcfSchedulerTest, ExactObjectiveParityWithSdcOnMultiFanoutFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue x = fb.Param("x", u32);
  BValue y = fb.Param("y", u32);
  BValue z = fb.Param("z", u32);
  BValue narrow = fb.BitSlice(x | y, /*start=*/0, /*width=*/8);
  BValue wide = fb.Concat({x, y, z});
  BValue branch_a = fb.ZeroExtend(fb.Not(fb.Negate(narrow)), 32);
  BValue branch_b = fb.BitSlice(fb.Not(fb.Negate(wide)), /*start=*/0,
                                /*width=*/32);
  BValue out = fb.Negate(fb.Add(fb.UMul(branch_a, z), branch_b));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(out));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto sdc, SDCScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  for (std::optional<int64_t> stages :
       {std::optional<int64_t>(std::nullopt), std::optional<int64_t>(6)}) {
    XLS_ASSERT_OK_AND_ASSIGN(ScheduleCycleMap sdc_map,
                             sdc->Schedule(stages, /*clock_period_ps=*/2,
                                           SchedulingFailureBehavior{}));
    XLS_ASSERT_OK_AND_ASSIGN(ScheduleCycleMap mcf_map,
                             mcf->Schedule(stages, /*clock_period_ps=*/2,
                                           SchedulingFailureBehavior{}));
    EXPECT_THAT(
        ComputeSdcObjective(graph, mcf_map, std::nullopt),
        DoubleNear(ComputeSdcObjective(graph, sdc_map, std::nullopt), 1e-6));
  }
}

TEST_F(SdcMcfSchedulerTest,
       ExactObjectiveParityWithDynamicThroughputMultiReadAndNegatedPred) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue pred = pb.TupleIndex(rcv, 1);
  BValue not_pred = pb.Not(pred);

  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue r1 = pb.StateRead(st);
  BValue r2 = pb.StateRead(st, pred);
  BValue slow = pb.Add(pb.Add(pb.Add(r1, r2), pb.Literal(UBits(1, 32))),
                       pb.Literal(UBits(2, 32)));
  // 3 Next nodes for the same state element -> fractional 1024 * weight / 3.
  pb.Next(st, slow, pred);
  pb.Next(st, r1, not_pred);
  pb.Next(st, pb.Add(r1, pb.Literal(UBits(3, 32))));
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), slow);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto sdc, SDCScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  sdc->SetDynamicThroughputObjectiveWeight(1024.0);
  mcf->SetDynamicThroughputObjectiveWeight(1024.0);

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap sdc_map,
      sdc->Schedule(/*pipeline_stages=*/8, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/4));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap mcf_map,
      mcf->Schedule(/*pipeline_stages=*/8, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/4));
  EXPECT_THAT(ComputeSdcObjective(graph, mcf_map, 1024.0),
              DoubleNear(ComputeSdcObjective(graph, sdc_map, 1024.0), 1e-6));
}

TEST_F(SdcMcfSchedulerTest,
       DynamicThroughputLcmScalingAvoidsFractionalRoundingMismatch) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetTupleType({})));

  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue pred = pb.TupleIndex(rcv, 1);
  BValue not_pred = pb.Not(pred);

  // Use a 0-bit state so lifetime terms vanish and only ASAP tie-breaker (+3
  // across {r1, id, send}) competes against the dynamic throughput term.
  // 5 Next nodes (`num_paths = 5`, all pinned at cycle 1): 4 share `pred` with
  // `r1` and 1 uses `not_pred`. At `tp_weight = 3/1024`, moving `r1` from cycle
  // 0 to 1 saves `4 * (3/5) = 2.4` (< 3), so exact LCM scaling (`scale = 5`)
  // keeps `r1` at cycle 0, whereas unscaled rounding (`round(0.6) = 1`) would
  // erroneously move `r1` to cycle 1 (`+3 - 4 = -1`).
  BStateElement st = pb.StateElement("st", Value::Tuple({}));
  BValue r1 = pb.StateRead(st, pred);
  BValue id = pb.Identity(r1);
  pb.Send(ch_out, tok, id);

  BValue empty = pb.Literal(Value::Tuple({}));
  BValue next1 = pb.Next(st, empty, pred);
  BValue next2 = pb.Next(st, empty, pred);
  BValue next3 = pb.Next(st, empty, pred);
  BValue next4 = pb.Next(st, empty, pred);
  BValue next5 = pb.Next(st, empty, not_pred);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto sdc, SDCScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  constexpr double kTpWeight = 3.0 / static_cast<double>(kSdcObjectiveScaling);
  sdc->SetDynamicThroughputObjectiveWeight(kTpWeight);
  mcf->SetDynamicThroughputObjectiveWeight(kTpWeight);
  std::vector<SchedulingConstraint> pin_nodes = {
      NodeInCycleConstraint(pred.node(), 0),
      NodeInCycleConstraint(next1.node(), 1),
      NodeInCycleConstraint(next2.node(), 1),
      NodeInCycleConstraint(next3.node(), 1),
      NodeInCycleConstraint(next4.node(), 1),
      NodeInCycleConstraint(next5.node(), 1),
  };
  XLS_ASSERT_OK(sdc->AddConstraints(pin_nodes));
  XLS_ASSERT_OK(mcf->AddConstraints(pin_nodes));

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap sdc_map,
      sdc->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap mcf_map,
      mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{}));
  EXPECT_EQ(sdc_map.at(r1.node()), 0);
  EXPECT_EQ(mcf_map.at(r1.node()), 0);
  EXPECT_THAT(ComputeSdcObjective(graph, mcf_map, kTpWeight),
              DoubleNear(ComputeSdcObjective(graph, sdc_map, kTpWeight), 1e-6));
}

TEST_F(SdcMcfSchedulerTest,
       DynamicThroughputScaleClampsWhenLcmExceedsMaxScale) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetTupleType({})));

  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue pred = pb.TupleIndex(rcv, 1);
  BValue not_pred = pb.Not(pred);
  BValue empty = pb.Literal(Value::Tuple({}));

  // Same near-tie as `DynamicThroughputLcmScalingAvoidsFractionalRounding-
  // Mismatch`, but `st` has 37 `Next` nodes and the pinned `pad` state has 29,
  // so the LCM (1073) exceeds `kMaxLcmScale`. At `tp_weight = 22.2/1024`, each
  // `st` path weighs 0.6: moving `r1` to cycle 1 saves `4 * 0.6 = 2.4` (< 3).
  // Unscaled rounding (`round(0.6) = 1`) would move `r1`; clamping the scale to
  // `kMaxLcmScale` keeps the rounding error small enough to leave it at 0.
  BStateElement st = pb.StateElement("st", Value::Tuple({}));
  BValue r1 = pb.StateRead(st, pred);
  BValue id = pb.Identity(r1);
  pb.Send(ch_out, tok, id);
  BStateElement pad = pb.StateElement("pad", Value::Tuple({}));
  BValue r_pad = pb.StateRead(pad, pred);

  std::vector<SchedulingConstraint> pin_nodes = {
      NodeInCycleConstraint(pred.node(), 0),
      NodeInCycleConstraint(r_pad.node(), 0),
  };
  for (int64_t i = 0; i < 37; ++i) {
    BValue n = pb.Next(st, empty, i < 4 ? pred : not_pred);
    pin_nodes.push_back(NodeInCycleConstraint(n.node(), 1));
  }
  for (int64_t i = 0; i < 29; ++i) {
    BValue n = pb.Next(pad, empty, pred);
    pin_nodes.push_back(NodeInCycleConstraint(n.node(), 1));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto sdc, SDCScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  constexpr double kTpWeight = 22.2 / static_cast<double>(kSdcObjectiveScaling);
  sdc->SetDynamicThroughputObjectiveWeight(kTpWeight);
  mcf->SetDynamicThroughputObjectiveWeight(kTpWeight);
  XLS_ASSERT_OK(sdc->AddConstraints(pin_nodes));
  XLS_ASSERT_OK(mcf->AddConstraints(pin_nodes));

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap sdc_map,
      sdc->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap mcf_map,
      mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{}));
  EXPECT_EQ(sdc_map.at(r1.node()), 0);
  EXPECT_EQ(mcf_map.at(r1.node()), 0);
  EXPECT_THAT(ComputeSdcObjective(graph, mcf_map, kTpWeight),
              DoubleNear(ComputeSdcObjective(graph, sdc_map, kTpWeight), 1e-6));
}

TEST_F(SdcMcfSchedulerTest, HandlesAllConstraintTypesAndUnboundedIO) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a, p->CreateStreamingChannel("a", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch_b,
                           p->CreateStreamingChannel("b", ChannelOps::kSendOnly,
                                                     p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue r1 = pb.Receive(ch_a, tok);
  BValue s1 = pb.Send(ch_b, pb.TupleIndex(r1, 0), pb.TupleIndex(r1, 1));
  BValue delayed = pb.MinDelay(s1, /*delay=*/2);
  BValue r2 = pb.Receive(ch_a, delayed);
  BValue add = pb.Add(pb.TupleIndex(r2, 1), pb.Literal(UBits(1, 32)));
  BValue s2 = pb.Send(ch_b, pb.TupleIndex(r2, 0), add);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  std::vector<SchedulingConstraint> constraints = {
      SendThenRecvConstraint(/*minimum_latency=*/1),
      SameChannelConstraint(/*minimum_latency=*/1),
      // Unbounded ("none") IOConstraint sentinels must not overflow.
      IOConstraint("a", IODirection::kReceive, "b", IODirection::kSend,
                   std::numeric_limits<int64_t>::min(),
                   std::numeric_limits<int64_t>::max()),
      IOConstraint("a", IODirection::kReceive, "b", IODirection::kSend, -5, 5),
      DifferenceConstraint(r1.node(), r1.node(), /*max_difference=*/0),
      DifferenceConstraint(s2.node(), r1.node(), /*max_difference=*/4),
      NodeInCycleConstraint(r1.node(), 0),
  };
  XLS_ASSERT_OK(mcf->AddConstraints(constraints));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(r1.node()), 0);
  EXPECT_GE(cycle_map.at(r2.node()) - cycle_map.at(s1.node()), 2);
  EXPECT_GE(cycle_map.at(s2.node()) - cycle_map.at(s1.node()), 1);
  EXPECT_LE(cycle_map.at(s2.node()) - cycle_map.at(r1.node()), 4);
}

TEST_F(SdcMcfSchedulerTest, RecvsFirstSendsLastConstraintPinsIO) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue a = pb.Add(pb.TupleIndex(rcv, 1), pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  BValue send = pb.Send(ch_out, pb.TupleIndex(rcv, 0), b);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK(mcf->AddConstraints({RecvsFirstSendsLastConstraint()}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/4, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(rcv.node()), 0);
  EXPECT_EQ(cycle_map.at(send.node()), 3);
}

TEST_F(SdcMcfSchedulerTest, IOConstraintMaximumLatencyIsTight) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue a = pb.Add(pb.TupleIndex(rcv, 1), pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  BValue send = pb.Send(ch_out, pb.TupleIndex(rcv, 0), b);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  auto schedule_with_max_latency =
      [&](int64_t max_latency) -> absl::StatusOr<ScheduleCycleMap> {
    XLS_ASSIGN_OR_RETURN(
        auto mcf,
        SdcMcfScheduler::Create(graph, delay_estimator, SchedulingOptions()));
    XLS_RETURN_IF_ERROR(mcf->AddConstraints(
        {IOConstraint("in", IODirection::kReceive, "out", IODirection::kSend,
                      /*minimum_latency=*/0, max_latency)}));
    return mcf->Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/1, SchedulingFailureBehavior{});
  };

  // The two chained adds cannot share a 1ps stage, so `send` must be at least
  // one cycle after `rcv`.
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleCycleMap cycle_map,
                           schedule_with_max_latency(/*max_latency=*/1));
  EXPECT_EQ(cycle_map.at(send.node()) - cycle_map.at(rcv.node()), 1);
  EXPECT_FALSE(schedule_with_max_latency(/*max_latency=*/0).ok());
}

TEST_F(SdcMcfSchedulerTest, PerArcBackedgeLimitIsTightWithoutGlobalThroughput) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st, std::nullopt, "r_lbl");
  BValue a1 = pb.Add(r, pb.Literal(UBits(1, 32)));
  BValue a2 = pb.Add(a1, pb.Literal(UBits(1, 32)));
  BValue n = pb.Next(st, a2, std::nullopt, "w_lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  auto schedule_with_arc_limit =
      [&](int64_t limit) -> absl::StatusOr<ScheduleCycleMap> {
    SchedulingOptions options;
    options.arc_worst_case_throughput({{{"w_lbl", "r_lbl"}, limit}});
    XLS_ASSIGN_OR_RETURN(
        auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
    return mcf->Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/1, SchedulingFailureBehavior{},
                         /*worst_case_throughput=*/std::nullopt);
  };

  // The two chained adds cannot share a 1ps stage, so the backedge must span
  // one cycle (`x[next] - x[read] <= limit - 1`).
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleCycleMap cycle_map,
                           schedule_with_arc_limit(/*limit=*/2));
  EXPECT_EQ(cycle_map.at(n.node()) - cycle_map.at(r.node()), 1);
  EXPECT_FALSE(schedule_with_arc_limit(/*limit=*/1).ok());
}

TEST_F(SdcMcfSchedulerTest, SkipsBackedgeWithOnlyDeadStateRead) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st);
  BValue v = pb.Add(pb.Literal(UBits(1, 32)), pb.Literal(UBits(2, 32)));
  BValue n = pb.Next(st, v);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  // Only the `StateRead` is dead after synthesis; the backedge must be skipped
  // rather than looking up a vertex for the dead endpoint.
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {r.node()}));
  ConstantOneDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf,
      SdcMcfScheduler::Create(graph, delay_estimator, SchedulingOptions()));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/1));
  EXPECT_TRUE(cycle_map.contains(n.node()));
}

TEST_F(SdcMcfSchedulerTest, DeadAfterSynthesisAndPerArcBackedges) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BStateElement live_st = pb.StateElement("live", Value(UBits(0, 32)));
  BValue r = pb.StateRead(live_st, std::nullopt, "r_lbl");
  BValue a1 = pb.Add(r, pb.Literal(UBits(1, 32)));
  BValue a2 = pb.Add(a1, pb.Literal(UBits(1, 32)));
  BValue n = pb.Next(live_st, a2, std::nullopt, "w_lbl");
  pb.Send(ch_out, tok, a2);

  BStateElement dead_st = pb.StateElement("dead", Value(UBits(0, 32)));
  BValue dr = pb.StateRead(dead_st);
  BValue dn = pb.Next(dead_st, pb.Add(dr, a2));
  pb.Assert(tok, pb.Eq(dr, pb.Literal(UBits(0, 32))), "msg", "lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(proc));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, dead));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;
  options.arc_worst_case_throughput({{{"w_lbl", "r_lbl"}, 3}});

  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/4));
  EXPECT_LE(cycle_map.at(n.node()) - cycle_map.at(r.node()), 2);
  EXPECT_TRUE(cycle_map.contains(dr.node()));
  EXPECT_TRUE(cycle_map.contains(dn.node()));
  EXPECT_LE(cycle_map.at(dn.node()) - cycle_map.at(dr.node()), 3);

  // Incremental scheduling passes (e.g. PipelineSchedulingPass) may pass
  // NodeInCycleConstraint or DifferenceConstraint involving
  // dead-after-synthesis nodes.
  XLS_ASSERT_OK(mcf->AddConstraints(
      {NodeInCycleConstraint(dr.node(), cycle_map.at(dr.node())),
       DifferenceConstraint(dn.node(), dr.node(), /*max_difference=*/4)}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap re_scheduled,
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/4));
  EXPECT_EQ(re_scheduled.at(dr.node()), cycle_map.at(dr.node()));

  // A DifferenceConstraint with only one dead-after-synthesis endpoint (in
  // either position) is also accepted and ignored.
  XLS_ASSERT_OK(mcf->AddConstraints(
      {DifferenceConstraint(dr.node(), r.node(), /*max_difference=*/0),
       DifferenceConstraint(r.node(), dn.node(), /*max_difference=*/0)}));

  // Conflicting or negative NodeInCycleConstraint on dead-after-synthesis nodes
  // makes the constraint system infeasible on Schedule().
  XLS_ASSERT_OK(mcf->AddConstraints(
      {NodeInCycleConstraint(dr.node(), cycle_map.at(dr.node()) + 1)}));
  EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/std::nullopt,
                            /*clock_period_ps=*/2, SchedulingFailureBehavior{},
                            /*worst_case_throughput=*/4),
              StatusIs(absl::StatusCode::kInternal));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf_neg, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK(
      mcf_neg->AddConstraints({NodeInCycleConstraint(dr.node(), -1)}));
  EXPECT_THAT(
      mcf_neg->Schedule(/*pipeline_stages=*/std::nullopt,
                        /*clock_period_ps=*/2, SchedulingFailureBehavior{}),
      StatusIs(absl::StatusCode::kInternal));
}

TEST_F(SdcMcfSchedulerTest,
       AllDeadAfterSynthesisGraphWithConstraintsUsesZeroSupplyPath) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BStateElement dead_st = pb.StateElement("dead", Value(UBits(0, 32)));
  BValue dr = pb.StateRead(dead_st);
  BValue dn = pb.Next(dead_st, pb.Add(dr, pb.Literal(UBits(1, 32))));
  pb.Assert(tok, pb.Eq(dr, pb.Literal(UBits(0, 32))), "msg", "lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(proc));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, dead));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK(mcf->AddConstraints(
      {NodeInCycleConstraint(dr.node(), 0),
       DifferenceConstraint(dn.node(), dr.node(), /*max_difference=*/2)}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/2));
  EXPECT_TRUE(cycle_map.contains(dr.node()));
  EXPECT_TRUE(cycle_map.contains(dn.node()));
  EXPECT_LE(cycle_map.at(dn.node()) - cycle_map.at(dr.node()), 1);

  // Conflicting dead-node cycle constraint yields infeasibility.
  XLS_ASSERT_OK(mcf->AddConstraints({NodeInCycleConstraint(dr.node(), 1)}));
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/2),
      StatusIs(absl::StatusCode::kInternal));

  // Dead-node cycle constraint beyond fixed pipeline_stages yields
  // infeasibility.
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf_short, SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK(
      mcf_short->AddConstraints({NodeInCycleConstraint(dr.node(), 2)}));
  EXPECT_THAT(mcf_short->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/2,
                                  SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--pipeline_stages=3")));
}

TEST_F(SdcMcfSchedulerTest, SynchronousMultiProcScheduleGraphParity) {
  auto p = CreatePackage();
  TokenlessProcBuilder child_pb(NewStyleProc(), "child", "tkn", p.get());
  auto child_in = child_pb.AddInputChannel("in", p->GetBitsType(32));
  auto child_out = child_pb.AddOutputChannel("out", p->GetBitsType(32));
  BValue c_rcv = child_pb.Receive(child_in);
  BValue c_add = child_pb.Add(c_rcv, child_pb.Literal(UBits(1, 32)));
  BValue c_neg = child_pb.Negate(c_add);
  child_pb.Send(child_out, c_neg);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * child_proc, child_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  auto top_in = top_pb.AddInputChannel("in", p->GetBitsType(32));
  auto top_out = top_pb.AddOutputChannel("out", p->GetBitsType(32));
  auto mid_a = top_pb.AddChannel("mid_a", p->GetBitsType(32));
  auto mid_b = top_pb.AddChannel("mid_b", p->GetBitsType(32));
  top_pb.InstantiateProc("child_inst", child_proc,
                         {mid_a.receive_interface, mid_b.send_interface});
  top_pb.Send(mid_a.send_interface, top_pb.Receive(top_in));
  top_pb.Send(top_out, top_pb.Receive(mid_b.receive_interface));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top_proc, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top_proc));

  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab,
                           ProcElaboration::Elaborate(top_proc));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::CreateSynchronousGraph(p.get(), /*loopback_channels=*/{},
                                            elab, /*dead_after_synthesis=*/{}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto sdc, SDCScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleCycleMap sdc_map,
                           sdc->Schedule(std::nullopt, /*clock_period_ps=*/2,
                                         SchedulingFailureBehavior{}));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleCycleMap mcf_map,
                           mcf->Schedule(std::nullopt, /*clock_period_ps=*/2,
                                         SchedulingFailureBehavior{}));
  EXPECT_THAT(
      ComputeSdcObjective(graph, mcf_map, std::nullopt),
      DoubleNear(ComputeSdcObjective(graph, sdc_map, std::nullopt), 1e-6));
}

TEST_F(SdcMcfSchedulerTest, CheckFeasibilityAndReuseAcrossInfeasibleCalls) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Negate(x);
  BValue b = fb.Not(a);
  BValue c = fb.Negate(b);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(c));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // Infeasible: 4 nodes of delay 1ps cannot fit in 1 stage at 2ps clock.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("--pipeline_stages=2")));

  // With explain_infeasibility=false, returns InternalError.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{.explain_infeasibility = false}),
      StatusIs(absl::StatusCode::kInternal));

  // Non-positive pipeline_stages is infeasible.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/0, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{.explain_infeasibility = false}),
      StatusIs(absl::StatusCode::kInternal));

  // Same scheduler instance remains reusable after failed solves!
  mcf->SetCheckFeasibility(true);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap feas_map,
      mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}));
  EXPECT_LE(feas_map.at(c.node()), 1);

  mcf->SetCheckFeasibility(false);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap opt_map,
      mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}));
  EXPECT_LE(opt_map.at(c.node()), 1);
}

TEST_F(SdcMcfSchedulerTest,
       ShortestPathFeasibilityDetectsTightThroughputAndClockCycles) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement st = pb.StateElement("x", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st);
  BValue a1 = pb.Add(r, pb.Literal(UBits(1, 32)));
  BValue a2 = pb.Add(a1, pb.Literal(UBits(1, 32)));
  BValue a3 = pb.Add(a2, pb.Literal(UBits(1, 32)));
  pb.Next(st, a3);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // Tight WCT = 1 with clock = 1ps (5 nodes along backedge) is infeasible.
  EXPECT_THAT(
      mcf->Schedule(std::nullopt, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{.explain_infeasibility = false},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInternal));

  // With explain_infeasibility=true, suggests exact WCT=5 without mutating
  // model.
  EXPECT_THAT(
      mcf->Schedule(std::nullopt, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{.explain_infeasibility = true},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("--worst_case_throughput=5"),
                     Not(HasSubstr("--pipeline_stages")))));

  // Clock period 0ps with 1ps node delay creates a negative self-loop inside
  // the hard core, returning InternalError with the cycle details so
  // clock-minimization recovery can run.
  EXPECT_THAT(
      mcf->Schedule(std::nullopt, /*clock_period_ps=*/0,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("infeasible constraint cycle")));

  // Relaxing WCT = 4 and clock = 2ps succeeds on the same instance.
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(std::nullopt, /*clock_period_ps=*/2,
                    SchedulingFailureBehavior{}, /*worst_case_throughput=*/4));
  EXPECT_EQ(cycle_map.at(*proc->next_values().begin()) - cycle_map.at(r.node()),
            2);
}

TEST_F(SdcMcfSchedulerTest, RangeChecksRejectInvalidWeightsAndCostOverflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue lit = fb.Literal(UBits(1, 32));
  BValue y = fb.Add(x, lit);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(y));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // Negative clock_period_ps and worst_case_throughput on a function are
  // rejected cleanly.
  EXPECT_THAT(
      mcf->Schedule(2, /*clock_period_ps=*/-1, SchedulingFailureBehavior{}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      mcf->Schedule(2, /*clock_period_ps=*/1, SchedulingFailureBehavior{},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kUnimplemented));

  // Untimed nodes and INT64_MIN weights/cycles are rejected cleanly.
  EXPECT_THAT(
      mcf->AddConstraints({DifferenceConstraint(lit.node(), x.node(), 1)}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(mcf->AddConstraints({DifferenceConstraint(
                  y.node(), x.node(), std::numeric_limits<int64_t>::min())}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(mcf->AddConstraints({NodeInCycleConstraint(
                  y.node(), std::numeric_limits<int64_t>::min())}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Negative and NaN dynamic throughput weights are rejected cleanly.
  mcf->SetDynamicThroughputObjectiveWeight(-1.0);
  EXPECT_THAT(mcf->Schedule(2, 1, SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  mcf->SetDynamicThroughputObjectiveWeight(
      std::numeric_limits<double>::quiet_NaN());
  EXPECT_THAT(mcf->Schedule(2, 1, SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  mcf->SetDynamicThroughputObjectiveWeight(std::nullopt);

  // Huge constraint weight that overflows OR-Tools scaled costs `2*(N+3)*|c|`
  // returns ResourceExhaustedError cleanly instead of overflowing.
  XLS_ASSERT_OK(mcf->AddConstraints({DifferenceConstraint(
      y.node(), x.node(), std::numeric_limits<int64_t>::max() / 2)}));
  EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/1,
                            SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST_F(SdcMcfSchedulerTest,
       CostRangeCheckMatchesSimpleMinCostFlowAugmentedThreshold) {
  struct TestGraph {
    std::unique_ptr<Package> package;
    ScheduleGraph graph;
    Node* x;
    Node* y;
  };
  auto make_graph = [&]() -> absl::StatusOr<TestGraph> {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    BValue x = fb.Param("x", p->GetBitsType(32));
    BValue lit = fb.Literal(UBits(1, 32));
    BValue y = fb.Add(x, lit);
    XLS_ASSIGN_OR_RETURN(Function * f, fb.BuildWithReturnValue(y));
    XLS_ASSIGN_OR_RETURN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
    return TestGraph{.package = std::move(p),
                     .graph = std::move(graph),
                     .x = x.node(),
                     .y = y.node()};
  };
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  // Base vertices are {anchor, last_stage, x, y, sink} (5) with no auxiliary
  // lifetime vertices (x and y each have 1 target). SimpleMinCostFlow adds 2
  // augmented nodes (source, sink) and rejects |cost| > INT64_MAX / (2*(N+3)).
  constexpr int64_t kNumMcfNodes = 5;
  constexpr int64_t kThreshold =
      std::numeric_limits<int64_t>::max() / (2 * (kNumMcfNodes + 3));

  {
    XLS_ASSERT_OK_AND_ASSIGN(TestGraph tg, make_graph());
    XLS_ASSERT_OK_AND_ASSIGN(
        auto mcf, SdcMcfScheduler::Create(tg.graph, delay_estimator, options));
    XLS_ASSERT_OK(
        mcf->AddConstraints({DifferenceConstraint(tg.y, tg.x, kThreshold)}));
    XLS_ASSERT_OK(mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/1,
                                SchedulingFailureBehavior{}));
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(TestGraph tg, make_graph());
    XLS_ASSERT_OK_AND_ASSIGN(
        auto mcf, SdcMcfScheduler::Create(tg.graph, delay_estimator, options));
    // kThreshold + 1 fits in INT64_MAX / (N + 1) but exceeds the augmented
    // SimpleMinCostFlow threshold, so the pre-check must reject it cleanly.
    XLS_ASSERT_OK(mcf->AddConstraints(
        {DifferenceConstraint(tg.y, tg.x, kThreshold + 1)}));
    EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/1,
                              SchedulingFailureBehavior{}),
                StatusIs(absl::StatusCode::kResourceExhausted,
                         HasSubstr("scaled cost range")));
  }
}

TEST_F(SdcMcfSchedulerTest,
       CapacityAndTotalSupplyGuardsRetryScaledAndRejectUnscaledOverflow) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue pred = pb.TupleIndex(rcv, 1);
  BValue not_pred = pb.Not(pred);
  BStateElement st = pb.StateElement("s", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st, pred);
  // Give `r` 8 direct fanout users (+ `n1` read-before-write = 9 outgoing arcs)
  // while keeping anchor/last-stage degrees small.
  std::vector<BValue> users;
  users.reserve(8);
  for (int i = 0; i < 8; ++i) {
    users.push_back(pb.Identity(r));
  }
  BValue combined = users[0];
  for (int i = 1; i < 8; ++i) {
    combined = pb.Xor(combined, users[i]);
  }
  // Two Next nodes give `num_paths == 2` (`preferred_scale == 2`).
  pb.Next(st, combined, pred);
  pb.Next(st, pb.Literal(UBits(0, 32)), not_pred);
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), combined);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // At scale 2: raw_w = 1024 * 1.5e15 = 1.536e18 (< INT64_MAX / 4), so
  // AddDynamicThroughputObjective accepts it, and total_pos_supply < INT64_MAX,
  // but `r`'s 9 outgoing arcs of cap `inf_cap` exceed INT64_MAX (~1.38e19).
  // Retrying at scale 1 drops raw_w to 7.68e17 (~6.91e18 <= INT64_MAX).
  mcf->SetDynamicThroughputObjectiveWeight(1.5e15);
  XLS_ASSERT_OK(mcf->Schedule(/*pipeline_stages=*/4, /*clock_period_ps=*/100,
                              SchedulingFailureBehavior{}));

  // At scale 1: raw_w = 1024 * 3.0e15 / 2 = 1.536e18 (< INT64_MAX / 4), so
  // even after unscaled retry the capacity-range guard rejects it cleanly.
  mcf->SetDynamicThroughputObjectiveWeight(3.0e15);
  EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/4, /*clock_period_ps=*/100,
                            SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("capacity range")));

  // 5 independent 1-path state elements with w_tp ~ 2.0e18 (< INT64_MAX / 4)
  // each overflow `total_pos_supply` (~1.0e19 > INT64_MAX) cleanly.
  auto p2 = CreatePackage();
  ProcBuilder pb2("total_supply_overflow", p2.get());
  for (int i = 0; i < 5; ++i) {
    BStateElement s =
        pb2.StateElement("s" + std::to_string(i), Value(UBits(0, 1)));
    BValue sr = pb2.StateRead(s);
    pb2.Next(s, sr);
  }
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc2, pb2.Build());
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph2,
                           ScheduleGraph::Create(proc2, {}));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf2, SdcMcfScheduler::Create(graph2, delay_estimator, options));
  mcf2->SetDynamicThroughputObjectiveWeight(2.0e15);
  EXPECT_THAT(mcf2->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                             SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kResourceExhausted,
                       HasSubstr("total supply")));
}

TEST_F(SdcMcfSchedulerTest, RejectsConstraintsDrivingDistanceToInt64Min) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));
  BValue y = fb.Add(x, z);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(y));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // `x == INT64_MAX` and `x - z <= -1` relax `z` to exactly INT64_MIN. The
  // `z -> last_stage -> anchor` path then re-relaxes the anchor, so the run
  // must end in a clean ResourceExhaustedError rather than a negated distance.
  XLS_ASSERT_OK(mcf->AddConstraints(
      {NodeInCycleConstraint(x.node(), std::numeric_limits<int64_t>::max()),
       DifferenceConstraint(x.node(), z.node(), -1)}));
  EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/std::nullopt,
                            /*clock_period_ps=*/1, SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST_F(SdcMcfSchedulerTest, DynamicThroughputScaleOverflowRetriesWithScaleOne) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out, p->CreateStreamingChannel("out", ChannelOps::kSendOnly,
                                                  p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  BValue pred = pb.TupleIndex(rcv, 1);
  BValue not_pred = pb.Not(pred);
  BStateElement st = pb.StateElement("s", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st, pred);
  BValue add = pb.Add(r, pb.Literal(UBits(1, 32)));
  // Two Next nodes give `num_paths == 2` (`preferred_scale == 2`), while only
  // one pair is non-negated so a single scaled weight exercises the retry.
  pb.Next(st, add, pred);
  pb.Next(st, pb.Literal(UBits(0, 32)), not_pred);
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), add);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  // With preferred_scale == 2 and num_paths == 2, `2 * 1024 * 2.5e15 / 2`
  // exceeds `INT64_MAX / 4`, triggering automatic fallback to `obj_scale = 1`
  // (`1 * 1024 * 2.5e15 / 2 = 1.28e18`), which fits safely in `int64_t`.
  mcf->SetDynamicThroughputObjectiveWeight(2.5e15);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/3, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{}));
  EXPECT_GE(cycle_map.at(add.node()), cycle_map.at(r.node()));
}

TEST_F(SdcMcfSchedulerTest,
       LargeWeightNegativeCycleDetectedBeforeInt64Overflow) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement s0 = pb.StateElement("s0", Value(UBits(0, 32)));
  BStateElement s1 = pb.StateElement("s1", Value(UBits(0, 32)));
  BValue r0 = pb.StateRead(s0);
  BValue r1 = pb.StateRead(s1);
  BValue n0 = pb.Next(s0, r0);
  BValue n1 = pb.Next(s1, r1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // With 6 base vertices (anchor, last_stage, r0, r1, n0, n1), the 4-cycle
  // r0 -> n1 -> r1 -> n0 -> r0 of edge length -1.6e18 reaches
  // `path_edges == num_vertices` (6) while every vertex still has
  // `relax_count <= 3` (before `relax_count == 4` triggers parent-cycle
  // scanning), and overflows `int64_t` on the very next hop if
  // `path_edges >= num_vertices` does not terminate SPFA immediately.
  constexpr int64_t kLargeWeight = 1'600'000'000'000'000'000LL;
  XLS_ASSERT_OK(mcf->AddConstraints({
      DifferenceConstraint(r0.node(), n1.node(), -kLargeWeight),
      DifferenceConstraint(n1.node(), r1.node(), -kLargeWeight),
      DifferenceConstraint(r1.node(), n0.node(), -kLargeWeight),
      DifferenceConstraint(n0.node(), r0.node(), -kLargeWeight),
  }));
  EXPECT_THAT(mcf->Schedule(std::nullopt, /*clock_period_ps=*/10,
                            SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(SdcMcfSchedulerTest,
       ShortestPathAcyclicOverflowReturnsResourceExhausted) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a1 = fb.Add(x, fb.Literal(UBits(1, 32)));
  BValue a2 = fb.Add(a1, fb.Literal(UBits(2, 32)));
  BValue a3 = fb.Add(a2, fb.Literal(UBits(3, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(a3));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  constexpr int64_t kHalfMax = std::numeric_limits<int64_t>::max() / 2;
  XLS_ASSERT_OK(mcf->AddConstraints({
      DifferenceConstraint(x.node(), a1.node(), -kHalfMax),
      DifferenceConstraint(a1.node(), a2.node(), -kHalfMax),
      DifferenceConstraint(a2.node(), a3.node(), -kHalfMax),
  }));
  EXPECT_THAT(mcf->Schedule(std::nullopt, /*clock_period_ps=*/10,
                            SchedulingFailureBehavior{}),
              StatusIs(absl::StatusCode::kResourceExhausted));
}

TEST_F(SdcMcfSchedulerTest,
       UntimedLiveOutReturnValueSchedulesWithoutDisconnectedSink) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue lit = fb.Literal(UBits(42, 32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(lit));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{}));
  EXPECT_THAT(cycle_map, testing::IsEmpty());
}

TEST_F(SdcMcfSchedulerTest,
       RunShortestPathsFifoFallbackAvoidsSlfExponentialBlowup) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  // Build `k = 32` chained 4-node MinDelay diamond gadgets that trigger
  // `2^k` exponential relaxations and `int32_t` counter overflow under pure
  // Small-Label-First (SLF) SPFA.
  constexpr int kNumGadgets = 32;
  BValue v = fb.Param("tok", p->GetTokenType());
  for (int i = 0; i < kNumGadgets; ++i) {
    BValue a = fb.MinDelay(v, /*delay=*/1);
    BValue b =
        fb.MinDelay(a, /*delay=*/1 + (int64_t{1} << (kNumGadgets - 1 - i)));
    BValue d = fb.MinDelay(v, /*delay=*/2);
    v = fb.AfterAll({b, d});
  }
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(v));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // Total critical MinDelay path length is `2 * k + (2^k - 1)`.
  constexpr int64_t kExpectedLastStage =
      2 * kNumGadgets + ((int64_t{1} << kNumGadgets) - 1);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      mcf->Schedule(/*pipeline_stages=*/kExpectedLastStage + 1,
                    /*clock_period_ps=*/1000, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(v.node()), kExpectedLastStage);
}

TEST_F(SdcMcfSchedulerTest,
       ScheduleRejectsNegativeWorstCaseThroughputAndNegativeNodeDelay) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue r = pb.StateRead(st);
  pb.Next(st, pb.Add(r, pb.Literal(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                            SchedulingFailureBehavior{},
                            /*worst_case_throughput=*/-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                            SchedulingFailureBehavior{},
                            /*worst_case_throughput=*/
                            std::numeric_limits<int64_t>::min()),
              StatusIs(absl::StatusCode::kInvalidArgument));

  class NegativeDelayEstimator : public DelayEstimator {
   public:
    NegativeDelayEstimator() : DelayEstimator("negative") {}
    absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
      return -1;
    }
  };
  NegativeDelayEstimator negative_delay;
  // Multiple timed nodes have negative delay; the error deterministically names
  // the first one in `graph.nodes()` order (`r`).
  EXPECT_THAT(SdcMcfScheduler::Create(graph, negative_delay, options),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::HasSubstr("Node " + r.node()->GetName() +
                                          " has negative")));
}

TEST_F(SdcMcfSchedulerTest, ExplainInfeasibilityPerStateBackedgeSlackPool) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out0,
      p->CreateStreamingChannel("out0", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out1,
      p->CreateStreamingChannel("out1", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out2,
      p->CreateStreamingChannel("out2", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), p.get());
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
  pb.Next(state0, rcv_data, std::nullopt, std::nullopt, SourceInfo(),
          "next_state0");
  pb.Next(state1, pb.Add(rcv_data, state1), std::nullopt, std::nullopt,
          SourceInfo(), "next_state1");
  pb.Next(state2, pb.Add(rcv_data, state2), std::nullopt, std::nullopt,
          SourceInfo(), "next_state2");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  // Invalid non-positive pool returns InvalidArgumentError.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{
                        .explain_infeasibility = true,
                        .infeasible_per_state_backedge_slack_pool = 0.0},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must be positive")));

  // A positive pool so small that the per-edge weight `1 / pool` overflows
  // `double` is rejected rather than producing NaN scores.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{
                        .explain_infeasibility = true,
                        .infeasible_per_state_backedge_slack_pool = 1e-310},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("too small")));

  // Without pool: suggests --pipeline_stages=4 and --worst_case_throughput=4.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/1, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("--pipeline_stages=4"),
                     HasSubstr("--worst_case_throughput=4"))));

  // With pool = 3.0 + eps: suggests global WCT=3 plus 1 additional slack on
  // state0 -> next_state0.
  EXPECT_THAT(
      mcf->Schedule(
          /*pipeline_stages=*/1, /*clock_period_ps=*/10,
          SchedulingFailureBehavior{
              .explain_infeasibility = true,
              .infeasible_per_state_backedge_slack_pool =
                  3.0 + std::numeric_limits<double>::epsilon()},
          /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("--pipeline_stages=4"),
                     HasSubstr("--worst_case_throughput=3"),
                     HasSubstr("looking at paths between state0 and "
                               "next_state0 (needs 1 additional slack)"))));

  // With pool = 3.0 + eps and worst_case_throughput = 2: suggests
  // --worst_case_throughput=3 plus 1 additional slack on state0 -> next_state0,
  // referring to "the specified throughput" (not "full throughput").
  EXPECT_THAT(
      mcf->Schedule(
          /*pipeline_stages=*/1, /*clock_period_ps=*/10,
          SchedulingFailureBehavior{
              .explain_infeasibility = true,
              .infeasible_per_state_backedge_slack_pool =
                  3.0 + std::numeric_limits<double>::epsilon()},
          /*worst_case_throughput=*/2),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("the specified throughput"),
                     Not(HasSubstr("full throughput")),
                     HasSubstr("--pipeline_stages=4"),
                     HasSubstr("--worst_case_throughput=3"),
                     HasSubstr("looking at paths between state0 and "
                               "next_state0 (needs 1 additional slack)"))));

  // With no pipeline_stages specified and large pool (so only per-edge slack
  // is needed, `problems` starts empty): safely reports per-edge slacks without
  // mutating the base scheduler.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{
                        .explain_infeasibility = true,
                        .infeasible_per_state_backedge_slack_pool = 100.0},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("looking at paths between state0 and "
                               "next_state0 (needs 3 additional slack)"),
                     Not(HasSubstr("--pipeline_stages")))));

  // When a feasible large `pipeline_stages` overflows the per-edge MCF cost
  // range, backedge relaxation falls back to the already-computed global slack
  // instead of failing with `ResourceExhaustedError`.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/int64_t{600'000'000'000'000'000},
                    /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{
                        .explain_infeasibility = true,
                        .infeasible_per_state_backedge_slack_pool = 100.0},
                    /*worst_case_throughput=*/1),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("--worst_case_throughput=4"),
                     Not(HasSubstr("additional slack")))));

  // Base model was not mutated: a feasible solve on the same instance succeeds.
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap feasible_map,
      mcf->Schedule(/*pipeline_stages=*/4, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true},
                    /*worst_case_throughput=*/4));
  EXPECT_EQ(feasible_map.at(state0.node()), 0);
}

TEST_F(SdcMcfSchedulerTest, ExplainInfeasibilityIOConstraintsAndCombined) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tkn);
  BValue delay = pb.MinDelay(pb.TupleIndex(rcv, 0), /*delay=*/3);
  BValue send = pb.Send(ch_out, delay, pb.TupleIndex(rcv, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  // Require send - rcv <= 1 even though MinDelay forces send - rcv >= 3.
  XLS_ASSERT_OK(mcf->AddConstraints(
      {IOConstraint("in", IODirection::kReceive, "out", IODirection::kSend,
                    /*minimum_latency=*/0, /*maximum_latency=*/1)}));

  // Unconstrained pipeline_stages -> pure I/O constraint explanation.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("cannot satisfy the given I/O constraints"),
                     HasSubstr("{in→out with maximum latency ≥ 3}"))));

  // Constrained pipeline_stages=2 ALSO fails -> reports both pipeline_stages=4
  // AND the I/O relaxation without silently suppressing I/O diagnostics.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/2, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("--pipeline_stages=4"),
                     HasSubstr("{in→out with maximum latency ≥ 3}"))));

  // A scheduler with a satisfiable IOConstraint remains reusable after a
  // stage-limited infeasible explanation.
  XLS_ASSERT_OK_AND_ASSIGN(
      auto reusable_mcf,
      SdcMcfScheduler::Create(graph, delay_estimator, options));
  XLS_ASSERT_OK(reusable_mcf->AddConstraints(
      {IOConstraint("in", IODirection::kReceive, "out", IODirection::kSend,
                    /*minimum_latency=*/0, /*maximum_latency=*/3)}));
  EXPECT_THAT(reusable_mcf->Schedule(
                  /*pipeline_stages=*/2, /*clock_period_ps=*/10,
                  SchedulingFailureBehavior{.explain_infeasibility = true}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("--pipeline_stages=4")));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap feasible_map,
      reusable_mcf->Schedule(
          /*pipeline_stages=*/4, /*clock_period_ps=*/10,
          SchedulingFailureBehavior{.explain_infeasibility = true}));
  EXPECT_EQ(feasible_map.at(send.node()) - feasible_map.at(rcv.node()), 3);
}

TEST_F(SdcMcfSchedulerTest, ExplainInfeasibilityIOMinimumLatencyMultiPair) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue r1 = pb.Receive(ch_in, tkn);
  BValue s1 = pb.Send(ch_out, pb.TupleIndex(r1, 0), pb.TupleIndex(r1, 1));
  BValue r2 = pb.Receive(ch_in, s1);
  pb.Send(ch_out, pb.TupleIndex(r2, 0), pb.TupleIndex(r2, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  // `s1` precedes `r2`, so `s1 - r2 <= 0`; requiring minimum latency 2 across
  // all (in -> out) pairs (4 pairs, exercising multi-pair LCM scaling and
  // `min_slack > 0` relaxation) forces relaxing minimum latency to <= 0.
  XLS_ASSERT_OK(mcf->AddConstraints(
      {IOConstraint("in", IODirection::kReceive, "out", IODirection::kSend,
                    /*minimum_latency=*/2, /*maximum_latency=*/10)}));
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("cannot satisfy the given I/O constraints"),
                     HasSubstr("{in→out with minimum latency ≤ 0}"))));
}

TEST_F(SdcMcfSchedulerTest,
       ExplainInfeasibilityIORelaxationCostRangeFallsBackToCycle) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue r1 = pb.Receive(ch_in, tkn);
  BValue s1 = pb.Send(ch_out, pb.TupleIndex(r1, 0), pb.TupleIndex(r1, 1));
  BValue r2 = pb.Receive(ch_in, s1);
  pb.Send(ch_out, pb.TupleIndex(r2, 0), pb.TupleIndex(r2, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  // A minimum latency this large passes the `(num_vertices + 1)` cost check
  // but exceeds OR-Tools' `INT64_MAX / (2 * (num_nodes + 3))` scaled cost
  // range, so the relaxation must fall back to reporting the I/O cycle rather
  // than failing with an internal OR-Tools status.
  XLS_ASSERT_OK(mcf->AddConstraints(
      {IOConstraint("in", IODirection::kReceive, "out", IODirection::kSend,
                    /*minimum_latency=*/int64_t{600'000'000'000'000'000},
                    /*maximum_latency=*/std::numeric_limits<int64_t>::max())}));
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("infeasible I/O constraint cycle")));
}

TEST_F(SdcMcfSchedulerTest, ExplainInfeasibilityReportsMultiNodeHardCoreCycle) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Negate(x, SourceInfo(), "a");
  BValue b = fb.Not(a, SourceInfo(), "b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(b));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  // Hard-core conflict across multiple vertices: `a -> b` requires `b >= a`,
  // while `NodeInCycleConstraint` pins `a == 2` and `b == 0`.
  XLS_ASSERT_OK(mcf->AddConstraints({NodeInCycleConstraint(a.node(), 2),
                                     NodeInCycleConstraint(b.node(), 0)}));
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("infeasible constraint cycle"),
                     HasSubstr("a -> b"), HasSubstr("anchor"))));
}

TEST_F(SdcMcfSchedulerTest,
       ExplainInfeasibilityFixedPipelineStagesConflictsWithMaxIoLatency) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));
  ProcBuilder pb(TestName(), p.get());
  BValue tok = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tok);
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), pb.TupleIndex(rcv, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  UnitDelayEstimator delay_estimator;
  SchedulingOptions options;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));
  // With RecvsFirstSendsLast and pipeline_stages == 5, `x[send] - x[recv] >= 4`
  // conflicts with the I/O maximum latency of 1. The explainer must keep the
  // `last_stage >= pipeline_stages - 1` lower bound hard and explain the I/O
  // conflict instead of falling through to UnknownError.
  XLS_ASSERT_OK(mcf->AddConstraints({
      RecvsFirstSendsLastConstraint(),
      IOConstraint("in", IODirection::kReceive, "out", IODirection::kSend,
                   /*minimum_latency=*/0, /*maximum_latency=*/1),
  }));
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/5, /*clock_period_ps=*/10,
                    SchedulingFailureBehavior{.explain_infeasibility = true}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("cannot satisfy the given I/O constraints"),
                     HasSubstr("maximum latency"))));
}

TEST_F(SdcMcfSchedulerTest,
       ExplainInfeasibilityHandlesInt64MaxThroughputLimitWithoutOverflow) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement s_tight = pb.StateElement("s_tight", Value(UBits(0, 32)));
  BStateElement s_huge = pb.StateElement("s_huge", Value(UBits(0, 32)));
  BValue r_tight = pb.StateRead(s_tight, /*predicate=*/std::nullopt,
                                /*label=*/"r_tight");
  BValue a1 = pb.Add(r_tight, pb.Literal(UBits(1, 32)));
  BValue a2 = pb.Add(a1, pb.Literal(UBits(2, 32)));
  pb.Next(s_tight, a2, /*predicate=*/std::nullopt, /*label=*/"n_tight");
  BValue r_huge = pb.StateRead(s_huge);
  pb.Next(s_huge, r_huge);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));
  ConstantOneDelayEstimator delay_estimator;
  SchedulingOptions options;
  options.arc_worst_case_throughput({{{"n_tight", "r_tight"}, 1}});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto mcf, SdcMcfScheduler::Create(graph, delay_estimator, options));

  constexpr int64_t kMaxWct = std::numeric_limits<int64_t>::max();
  // Both shared-slack and per-state slack-pool modes must handle `INT64_MAX`
  // throughput bounds without signed overflow or failing `final_res.feasible`.
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{.explain_infeasibility = true},
                    /*worst_case_throughput=*/kMaxWct),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("cannot achieve the specified throughput")));
  EXPECT_THAT(
      mcf->Schedule(/*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/1,
                    SchedulingFailureBehavior{
                        .explain_infeasibility = true,
                        .infeasible_per_state_backedge_slack_pool = 1.0,
                    },
                    /*worst_case_throughput=*/kMaxWct),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("cannot achieve the specified throughput")));
}

}  // namespace
}  // namespace xls
