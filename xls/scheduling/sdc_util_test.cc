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

#include "xls/scheduling/sdc_util.h"

#include <cstdint>
#include <limits>
#include <optional>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/value.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/schedule_util.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;

// Assigns a uniform delay even to `Op::kParam` (unlike `TestDelayEstimator`,
// which returns 0 for params) so tests can verify live params keep their
// estimator delay while dead-after-synthesis nodes are zeroed.
class ConstantDelayEstimator : public DelayEstimator {
 public:
  explicit ConstantDelayEstimator(int64_t delay_ps)
      : DelayEstimator("constant"), delay_ps_(delay_ps) {}
  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    return delay_ps_;
  }

 private:
  int64_t delay_ps_;
};

class SdcUtilTest : public IrTestBase {};

TEST_F(SdcUtilTest, ComputeNodeDelaysZeroesDeadAfterSynthesisNodes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue lit = fb.Literal(UBits(1, 32));
  BValue add = fb.Add(x, lit);
  BValue tok = fb.Literal(Value::Token());
  BValue cond = fb.Eq(add, fb.Literal(UBits(0, 32)));
  fb.Assert(tok, cond, "msg", "label");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(add));

  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));
  ConstantDelayEstimator estimator(10);
  absl::flat_hash_map<Node*, int64_t> delays;
  XLS_ASSERT_OK_AND_ASSIGN(delays, ComputeNodeDelays(graph, estimator));

  EXPECT_EQ(delays.at(x.node()), 10);
  EXPECT_EQ(delays.at(lit.node()), 0);
  EXPECT_EQ(delays.at(add.node()), 10);
  EXPECT_EQ(delays.at(cond.node()), 0);
}

TEST_F(SdcUtilTest, CollectStateReadBeforeWritePairsSkipsNegatedAndDead) {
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

  BStateElement live_st = pb.StateElement("live", Value(UBits(0, 32)));
  BValue live_read = pb.StateRead(live_st, pred);
  BValue live_next_same = pb.Next(live_st, live_read, pred);
  BValue live_next_dead = pb.Next(live_st, live_read, pred);
  pb.Next(live_st, pb.Literal(UBits(1, 32)), not_pred);
  pb.Send(ch_out, pb.TupleIndex(rcv, 0), live_read);

  BStateElement dead_st = pb.StateElement("dead", Value(UBits(0, 32)));
  BValue dead_read = pb.StateRead(dead_st);
  pb.Next(dead_st, dead_read);
  pb.Assert(tok, pb.Eq(dead_read, pb.Literal(UBits(0, 32))), "dead", "lbl");

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(proc));
  dead.insert(live_next_dead.node());
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, dead));

  EXPECT_THAT(CollectStateReadBeforeWritePairs(graph),
              ElementsAre(Pair(live_read.node()->As<StateRead>(),
                               live_next_same.node()->As<Next>())));
}

TEST_F(SdcUtilTest, CollectIOConstraintPairsMatchesDirectionAndSkipsSelf) {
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
  BValue r2 = pb.Receive(ch_a, pb.TupleIndex(r1, 0));
  BValue s1 = pb.Send(ch_b, pb.TupleIndex(r2, 0), pb.TupleIndex(r1, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, {}));

  IOConstraint a_to_b("a", IODirection::kReceive, "b", IODirection::kSend, 1,
                      2);
  EXPECT_THAT(
      CollectIOConstraintPairs(graph, a_to_b),
      ElementsAre(Pair(r1.node(), s1.node()), Pair(r2.node(), s1.node())));

  IOConstraint a_to_a("a", IODirection::kReceive, "a", IODirection::kReceive, 0,
                      1);
  EXPECT_THAT(
      CollectIOConstraintPairs(graph, a_to_a),
      ElementsAre(Pair(r1.node(), r2.node()), Pair(r2.node(), r1.node())));

  // Non-matching direction yields empty pairs.
  IOConstraint wrong_dir("a", IODirection::kSend, "b", IODirection::kSend, 0,
                         1);
  EXPECT_THAT(CollectIOConstraintPairs(graph, wrong_dir), IsEmpty());
}

TEST_F(SdcUtilTest, ScheduleDeadAfterSynthesisNodesRespectsIIForDeadState) {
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
  BValue rcv_tok = pb.TupleIndex(rcv, 0);
  BValue x = pb.TupleIndex(rcv, 1);
  BValue send = pb.Send(ch_out, rcv_tok, x);

  // Dead-after-synthesis state depends on `x` (placed at cycle 3).
  BStateElement dead_st = pb.StateElement("dead_st", Value(UBits(0, 32)));
  BValue dead_read = pb.StateRead(dead_st);
  BValue dead_add = pb.Add(dead_read, x);
  BValue dead_next = pb.Next(dead_st, dead_add);
  BValue assert_node =
      pb.Assert(tok, pb.Eq(dead_read, pb.Literal(UBits(0, 32))), "msg", "lbl");

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(proc));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph,
                           ScheduleGraph::Create(proc, dead));

  ScheduleCycleMap cycle_map;
  cycle_map[rcv.node()] = 0;
  cycle_map[rcv_tok.node()] = 0;
  cycle_map[x.node()] = 3;
  cycle_map[send.node()] = 3;

  // With II = 1, dead_next must be in the same cycle as dead_read, so
  // dead_read is pushed forward to cycle 3 alongside x and dead_next.
  XLS_ASSERT_OK(ScheduleDeadAfterSynthesisNodes(
      graph, /*initiation_interval=*/1, cycle_map));
  EXPECT_EQ(cycle_map.at(dead_read.node()), 3);
  EXPECT_EQ(cycle_map.at(dead_add.node()), 3);
  EXPECT_EQ(cycle_map.at(dead_next.node()), 3);
  EXPECT_EQ(cycle_map.at(assert_node.node()), 3);

  // Without II, dead_read has no operands so it is placed at cycle 0.
  ScheduleCycleMap no_ii_map;
  no_ii_map[rcv.node()] = 0;
  no_ii_map[rcv_tok.node()] = 0;
  no_ii_map[x.node()] = 3;
  no_ii_map[send.node()] = 3;
  XLS_ASSERT_OK(ScheduleDeadAfterSynthesisNodes(
      graph, /*initiation_interval=*/std::nullopt, no_ii_map));
  EXPECT_EQ(no_ii_map.at(dead_read.node()), 0);
  EXPECT_EQ(no_ii_map.at(dead_add.node()), 3);
  EXPECT_EQ(no_ii_map.at(dead_next.node()), 3);
  EXPECT_EQ(no_ii_map.at(assert_node.node()), 0);

  // Non-positive II values (including INT64_MIN) are treated as unconstrained
  // without signed overflow.
  for (int64_t non_pos_ii :
       {int64_t{0}, int64_t{-1}, std::numeric_limits<int64_t>::min()}) {
    ScheduleCycleMap unconstrained_map;
    unconstrained_map[rcv.node()] = 0;
    unconstrained_map[rcv_tok.node()] = 0;
    unconstrained_map[x.node()] = 3;
    unconstrained_map[send.node()] = 3;
    XLS_ASSERT_OK(ScheduleDeadAfterSynthesisNodes(
        graph, /*initiation_interval=*/non_pos_ii, unconstrained_map));
    EXPECT_EQ(unconstrained_map.at(dead_read.node()), 0) << "ii=" << non_pos_ii;
    EXPECT_EQ(unconstrained_map.at(dead_next.node()), 3) << "ii=" << non_pos_ii;
  }
}

}  // namespace
}  // namespace xls
