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

#include "xls/scheduling/asap_scheduler.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/proc_elaboration.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {
namespace {

class ASAPSchedulerTest : public IrTestBase {};

TEST_F(ASAPSchedulerTest, SimpleFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto add = fb.Add(x, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/2, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(x.node()), 0);
  EXPECT_EQ(cycle_map.at(y.node()), 0);
  EXPECT_EQ(cycle_map.at(add.node()), 0);
}

TEST_F(ASAPSchedulerTest, SimpleProc) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  pb.ReadStateElement("x", Value(UBits(0, 32)));
  pb.Next(pb.GetStateParam(0),
          pb.Add(pb.GetStateParam(0), pb.Literal(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/2, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(pb.GetStateParam(0).node()), 0);
}

TEST_F(ASAPSchedulerTest, WithConstraint) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto add = fb.Add(x, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  TestDelayEstimator delay_estimator;
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK(
      scheduler.AddConstraints({NodeInCycleConstraint(add.node(), 2)}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/2, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(x.node()), 0);
  EXPECT_EQ(cycle_map.at(y.node()), 0);
  EXPECT_EQ(cycle_map.at(add.node()), 2);
}

TEST_F(ASAPSchedulerTest, WithIOConstraint) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a, p->CreateStreamingChannel("a", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch_b,
                           p->CreateStreamingChannel("b", ChannelOps::kSendOnly,
                                                     p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_a, tkn);
  BValue send = pb.Send(ch_b, pb.TupleIndex(rcv, 0), pb.TupleIndex(rcv, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK(scheduler.AddConstraints({IOConstraint(
      "a", IODirection::kReceive, "b", IODirection::kSend, 1, 1)}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/2, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(rcv.node()), 0);
  EXPECT_EQ(cycle_map.at(send.node()), 1);
}

TEST_F(ASAPSchedulerTest, WithDifferenceConstraint) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto a = fb.Add(x, fb.Literal(UBits(1, 32)));
  auto b = fb.Add(x, fb.Literal(UBits(2, 32)));
  fb.Tuple({a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  // a in cycle 4 and a - b <= 1 forces b >= 3.
  XLS_ASSERT_OK(
      scheduler.AddConstraints({NodeInCycleConstraint(a.node(), 4),
                                DifferenceConstraint(a.node(), b.node(), 1)}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/10, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(a.node()), 4);
  EXPECT_EQ(cycle_map.at(b.node()), 3);
}

TEST_F(ASAPSchedulerTest, WithNegativeAndMutualIOConstraints) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a, p->CreateStreamingChannel("a", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b, p->CreateStreamingChannel("b", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv_a = pb.Receive(ch_a, tkn);
  BValue rcv_b = pb.Receive(ch_b, tkn);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK(scheduler.AddConstraints({
      NodeInCycleConstraint(rcv_a.node(), 3),
      IOConstraint("a", IODirection::kReceive, "b", IODirection::kReceive, -1,
                   1),
      IOConstraint("b", IODirection::kReceive, "a", IODirection::kReceive, -1,
                   1),
  }));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/10, SchedulingFailureBehavior{}));
  EXPECT_EQ(cycle_map.at(rcv_a.node()), 3);
  EXPECT_EQ(cycle_map.at(rcv_b.node()), 2);
}

TEST_F(ASAPSchedulerTest, SynchronousPackageGraph) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);

  Proc* producer;
  BValue send_a;
  {
    TokenlessProcBuilder pb(NewStyleProc(), "producer", "tkn", p.get());
    BReceiveChannel in = pb.AddInputChannel("in", u32);
    BSendChannel out = pb.AddOutputChannel("out", u32);
    BValue v = pb.Receive(in);
    send_a = pb.Send(out, pb.Add(v, pb.Literal(UBits(1, 32))));
    XLS_ASSERT_OK_AND_ASSIGN(producer, pb.Build());
  }

  Proc* consumer;
  BValue recv_b_data;
  BValue send_b;
  {
    TokenlessProcBuilder pb(NewStyleProc(), "consumer", "tkn", p.get());
    BReceiveChannel in = pb.AddInputChannel("in", u32);
    BSendChannel out = pb.AddOutputChannel("out", u32);
    recv_b_data = pb.Receive(in);
    send_b = pb.Send(out, pb.Add(recv_b_data, pb.Literal(UBits(2, 32))));
    XLS_ASSERT_OK_AND_ASSIGN(consumer, pb.Build());
  }

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  BReceiveChannel top_in = top_pb.AddInputChannel("top_in", u32);
  BSendChannel top_out = top_pb.AddOutputChannel("top_out", u32);
  BChannelWithInterfaces mid_ch = top_pb.AddChannel("mid_ch", u32);
  top_pb.InstantiateProc("p", producer, {top_in, mid_ch.send_interface});
  top_pb.InstantiateProc("c", consumer, {mid_ch.receive_interface, top_out});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK_AND_ASSIGN(ProcElaboration elab,
                           ProcElaboration::Elaborate(top));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::CreateSynchronousGraph(p.get(), /*loopback_channels=*/{},
                                            elab, /*dead_after_synthesis=*/{}));

  TestDelayEstimator delay_estimator;
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                         /*clock_period_ps=*/2, SchedulingFailureBehavior{}));
  Node* recv_b_node = recv_b_data.node()->operand(0);
  EXPECT_GE(cycle_map.at(recv_b_node), cycle_map.at(send_a.node()));
  EXPECT_GE(cycle_map.at(send_b.node()), cycle_map.at(recv_b_node));
}

TEST_F(ASAPSchedulerTest, WithArcWorstCaseThroughput) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue sr = pb.StateRead(st, /*predicate=*/std::nullopt, /*label=*/"r0");
  BValue a = pb.Add(sr, pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  BValue c = pb.Add(b, pb.Literal(UBits(3, 32)));
  BValue nxt = pb.Next(sr, c, /*pred=*/std::nullopt, /*label=*/"w0");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));

  // With 3 chained adds (delay 1 each) and clock_period_ps=2, `nxt` must be at
  // least 1 cycle after `sr`. An arc worst-case throughput of 2 allows
  // `cycle(nxt) - cycle(sr) <= 1`.
  {
    absl::flat_hash_map<std::pair<std::string, std::string>, int64_t> arc_wct =
        {{{"w0", "r0"}, 2}};
    ASAPScheduler scheduler(graph, delay_estimator, arc_wct,
                            /*default_arc_worst_case_throughput=*/std::nullopt);
    XLS_ASSERT_OK(scheduler.AddConstraints({BackedgeConstraint()}));
    XLS_ASSERT_OK_AND_ASSIGN(
        ScheduleCycleMap cycle_map,
        scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                           /*clock_period_ps=*/2, SchedulingFailureBehavior{},
                           /*worst_case_throughput=*/std::nullopt));
    EXPECT_EQ(cycle_map.at(nxt.node()) - cycle_map.at(sr.node()), 1);
  }

  // An arc worst-case throughput of 1 forces `cycle(nxt) <= cycle(sr)`, which
  // is infeasible under clock_period_ps=2.
  {
    absl::flat_hash_map<std::pair<std::string, std::string>, int64_t> arc_wct =
        {{{"w0", "r0"}, 1}};
    ASAPScheduler scheduler(graph, delay_estimator, arc_wct,
                            /*default_arc_worst_case_throughput=*/std::nullopt);
    XLS_ASSERT_OK(scheduler.AddConstraints({BackedgeConstraint()}));
    EXPECT_THAT(
        scheduler.Schedule(/*pipeline_stages=*/std::nullopt,
                           /*clock_period_ps=*/2, SchedulingFailureBehavior{},
                           /*worst_case_throughput=*/std::nullopt),
        absl_testing::StatusIs(absl::StatusCode::kResourceExhausted));
  }
}

// Bounds-search probes run with `explain_infeasibility = false`, so ASAP must
// skip the extra unconstrained `ComputeBounds` pass that only serves to suggest
// a minimum `--pipeline_stages`.
TEST_F(ASAPSchedulerTest, ExplainInfeasibilityControlsPipelineStagesHint) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Add(x, x);
  fb.Add(a, a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  EXPECT_THAT(
      scheduler.Schedule(
          /*pipeline_stages=*/1, /*clock_period_ps=*/1,
          SchedulingFailureBehavior{.explain_infeasibility = true}),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr("Computed minimum is --pipeline_stages=2")));
  EXPECT_THAT(scheduler.Schedule(
                  /*pipeline_stages=*/1, /*clock_period_ps=*/1,
                  SchedulingFailureBehavior{.explain_infeasibility = false}),
              absl_testing::StatusIs(
                  absl::StatusCode::kResourceExhausted,
                  testing::Not(testing::HasSubstr("Computed minimum"))));
}

TEST_F(ASAPSchedulerTest,
       CachedBaseConstraintsRespectWorstCaseThroughputAndAddConstraints) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tok0 = pb.Literal(Value::Token());
  BValue r0 = pb.Receive(in_ch, tok0);
  BValue r1 = pb.Receive(in_ch, pb.TupleIndex(r0, 0));
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue sr = pb.StateRead(st);
  BValue a1 = pb.Add(sr, pb.TupleIndex(r0, 1));
  BValue a2 = pb.Add(a1, pb.TupleIndex(r1, 1));
  BValue nxt = pb.Next(sr, a2);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  ASAPScheduler scheduler(graph, delay_estimator);
  XLS_ASSERT_OK(scheduler.AddConstraints(
      {SameChannelConstraint(1), BackedgeConstraint()}));

  // First probe populates cached base constraints and enforces ii=1 (infeasible
  // because r0 -> r1 requires >= 1 cycle and a1 -> a2 spans 2 stages at 1ps).
  EXPECT_THAT(scheduler.Schedule(
                  /*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/1,
                  SchedulingFailureBehavior{.explain_infeasibility = false},
                  /*worst_case_throughput=*/1),
              absl_testing::StatusIs(absl::StatusCode::kResourceExhausted));

  // Second probe reuses cached base constraints with a looser ii=3.
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap cycle_map,
      scheduler.Schedule(
          /*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/1,
          SchedulingFailureBehavior{.explain_infeasibility = false},
          /*worst_case_throughput=*/3));
  EXPECT_GE(cycle_map.at(r1.node()) - cycle_map.at(r0.node()), 1);
  EXPECT_LE(cycle_map.at(nxt.node()) - cycle_map.at(sr.node()), 2);

  // Adding a new constraint invalidates the cached base constraints.
  XLS_ASSERT_OK(
      scheduler.AddConstraints({NodeInCycleConstraint(r0.node(), 4)}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleCycleMap updated_cycle_map,
      scheduler.Schedule(
          /*pipeline_stages=*/std::nullopt, /*clock_period_ps=*/1,
          SchedulingFailureBehavior{.explain_infeasibility = false},
          /*worst_case_throughput=*/3));
  EXPECT_EQ(updated_cycle_map.at(r0.node()), 4);
  EXPECT_GE(updated_cycle_map.at(r1.node()), 5);
}

}  // namespace
}  // namespace xls
