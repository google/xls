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
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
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
#include "xls/ir/source_location.h"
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

TEST_F(SdcUtilTest,
       ComputeMinimalCombinationalDelayConstraintsPrunesBothSides) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue lit = fb.Literal(UBits(1, 32), SourceInfo(), "lit");
  BValue a = fb.Add(x, lit, SourceInfo(), "a");
  BValue b = fb.Not(a, SourceInfo(), "b");
  BValue c = fb.Negate(b, SourceInfo(), "c");
  BValue d = fb.Add(b, c, SourceInfo(), "d");
  BValue tok = fb.Literal(Value::Token());
  BValue dead_cond = fb.Eq(d, lit, SourceInfo(), "dead_cond");
  BValue assert_node = fb.Assert(tok, dead_cond, "msg", "lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(d));
  XLS_ASSERT_OK_AND_ASSIGN(absl::flat_hash_set<Node*> dead,
                           GetDeadAfterSynthesisNodes(f));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, dead));

  // Delays: x=0, a=1, b=1, c=1, d=1; clock_period_ps = 2.
  // Untimed (`lit`, `tok`) and dead-after-synthesis (`dead_cond`,
  // `assert_node`) nodes are skipped even if assigned large delays in `delays`.
  // Minimal pairs with L(u, v) > 2:
  //   - (a, c): L=3, L-d(a)=2 <= 2 (left & right minimal)
  //   - (b, d): L=3 (via b->c->d), L-d(b)=2 <= 2 (left & right minimal)
  // Non-minimal pairs pruned:
  //   - (x, c): zero-delay x is not left-minimal (L-d(x)=3 > 2)
  //   - (a, d): not right-minimal because L(a, c)=3 > 2 and c->d.
  absl::flat_hash_map<Node*, int64_t> delays = {
      {x.node(), 0},    {lit.node(), 10},       {a.node(), 1},
      {b.node(), 1},    {c.node(), 1},          {d.node(), 1},
      {tok.node(), 10}, {dead_cond.node(), 10}, {assert_node.node(), 10},
  };
  absl::flat_hash_map<Node*, std::vector<Node*>> constraints =
      ComputeMinimalCombinationalDelayConstraints(graph, /*clock_period_ps=*/2,
                                                  delays);
  EXPECT_THAT(constraints.at(x.node()), IsEmpty());
  EXPECT_THAT(constraints.at(lit.node()), IsEmpty());
  EXPECT_THAT(constraints.at(dead_cond.node()), IsEmpty());
  EXPECT_THAT(constraints.at(a.node()), ElementsAre(c.node()));
  EXPECT_THAT(constraints.at(b.node()), ElementsAre(d.node()));
  EXPECT_THAT(constraints.at(c.node()), IsEmpty());
  EXPECT_THAT(constraints.at(d.node()), IsEmpty());

  // Single node exceeding clock period emits a self-constraint (node, node).
  delays[b.node()] = 5;
  absl::flat_hash_map<Node*, std::vector<Node*>> self_constraints =
      ComputeMinimalCombinationalDelayConstraints(graph, /*clock_period_ps=*/2,
                                                  delays);
  EXPECT_THAT(self_constraints.at(b.node()), ElementsAre(b.node()));
}

TEST_F(SdcUtilTest,
       ComputeMinimalCombinationalDelayConstraintsDeduplicatesPredecessors) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Not(x, SourceInfo(), "a");
  // `b` and `c` each use their operand twice, so their `ScheduleNode`
  // predecessor lists contain duplicate entries.
  BValue b = fb.Add(a, a, SourceInfo(), "b");
  BValue c = fb.UMul(b, b, SourceInfo(), "c");
  BValue d = fb.Not(c, SourceInfo(), "d");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(d));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));
  ASSERT_THAT(graph.GetScheduleNode(b.node()).predecessors,
              ElementsAre(a.node(), a.node()));
  ASSERT_THAT(graph.GetScheduleNode(c.node()).predecessors,
              ElementsAre(b.node(), b.node()));

  // Delays: x=0, a=1, b=1, c=1, d=1; clock_period_ps = 2. Each minimal pair
  // is emitted exactly once despite the duplicate predecessors:
  //   - (a, c): L=3, L-d(a)=2 <= 2
  //   - (b, d): L=3, L-d(b)=2 <= 2
  absl::flat_hash_map<Node*, int64_t> delays = {
      {x.node(), 0}, {a.node(), 1}, {b.node(), 1}, {c.node(), 1}, {d.node(), 1},
  };
  absl::flat_hash_map<Node*, std::vector<Node*>> constraints =
      ComputeMinimalCombinationalDelayConstraints(graph, /*clock_period_ps=*/2,
                                                  delays);
  EXPECT_THAT(constraints.at(x.node()), IsEmpty());
  EXPECT_THAT(constraints.at(a.node()), ElementsAre(c.node()));
  EXPECT_THAT(constraints.at(b.node()), ElementsAre(d.node()));
  EXPECT_THAT(constraints.at(c.node()), IsEmpty());
  EXPECT_THAT(constraints.at(d.node()), IsEmpty());
}

TEST_F(SdcUtilTest,
       ComputeMinimalCombinationalDelayConstraintsAvoidsInt64Overflow) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue ret = fb.Identity(x, SourceInfo(), "ret");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ret));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph, ScheduleGraph::Create(f, {}));

  // `5e18 + 5e18 = 10e18` exceeds `INT64_MAX` (`~9.22e18`), so unchecked
  // `int64_t` addition would wrap negative (`<= 6e18`) and drop the `x -> ret`
  // timing constraint. Exact left-minimality (`10e18 - 5e18 = 5e18 <= 6e18`)
  // requires emitting `(x, ret)`.
  constexpr int64_t kClock = 6'000'000'000'000'000'000LL;
  constexpr int64_t kDelay = 5'000'000'000'000'000'000LL;
  absl::flat_hash_map<Node*, int64_t> delays = {
      {x.node(), kDelay},
      {ret.node(), kDelay},
  };
  absl::flat_hash_map<Node*, std::vector<Node*>> constraints =
      ComputeMinimalCombinationalDelayConstraints(graph, kClock, delays);
  EXPECT_THAT(constraints.at(x.node()), ElementsAre(ret.node()));
  EXPECT_THAT(constraints.at(ret.node()), IsEmpty());

  // 3-node chain `a (4e18) -> m (2e18) -> q (4.5e18)` with `T = 6e18`:
  // `L(a, q) = 10.5e18 > INT64_MAX`, while `L(a, q) - d(a) = 6.5e18 > 6e18`,
  // so `(a, q)` is NOT left-minimal and only `(m, q)` must be emitted.
  FunctionBuilder fb3("chain3", p.get());
  BValue a = fb3.Param("a", p->GetBitsType(32));
  BValue m = fb3.Identity(a, SourceInfo(), "m");
  BValue q = fb3.Identity(m, SourceInfo(), "q");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f3, fb3.BuildWithReturnValue(q));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleGraph graph3, ScheduleGraph::Create(f3, {}));
  absl::flat_hash_map<Node*, int64_t> delays3 = {
      {a.node(), 4'000'000'000'000'000'000LL},
      {m.node(), 2'000'000'000'000'000'000LL},
      {q.node(), 4'500'000'000'000'000'000LL},
  };
  absl::flat_hash_map<Node*, std::vector<Node*>> constraints3 =
      ComputeMinimalCombinationalDelayConstraints(graph3, kClock, delays3);
  EXPECT_THAT(constraints3.at(a.node()), IsEmpty());
  EXPECT_THAT(constraints3.at(m.node()), ElementsAre(q.node()));
  EXPECT_THAT(constraints3.at(q.node()), IsEmpty());
}

TEST_F(SdcUtilTest, FormatInfeasibleScheduleErrorFormatsAllCombinations) {
  IOConstraint io("in", IODirection::kReceive, "out", IODirection::kSend, 2, 4);
  EXPECT_EQ(FormatInfeasibleIOEntry(io, std::nullopt, std::nullopt),
            std::nullopt);
  EXPECT_EQ(FormatInfeasibleIOEntry(io, 1, 5),
            "in→out with minimum latency ≤ 1, maximum latency ≥ 5");

  EXPECT_THAT(
      FormatInfeasibleScheduleError("p", {"a", "b", "c"}, {"x", "y", "z"}, {}),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             "p: cannot achieve a, b or c. Try x, y and z"));
  EXPECT_THAT(
      FormatInfeasibleScheduleError("p", {}, {}, {"in→out with max ≥ 3"}),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          "p: cannot satisfy the given I/O constraints. Would succeed with: "
          "{in→out with max ≥ 3}"));
  EXPECT_THAT(
      FormatInfeasibleScheduleError("p", {"the specified pipeline length"},
                                    {"`--pipeline_stages=4`"},
                                    {"in→out with max ≥ 3"}),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          "p: cannot satisfy the given I/O constraints or the specified "
          "pipeline length. Try `--pipeline_stages=4` and relaxing I/O "
          "constraints to: {in→out with max ≥ 3}"));
  EXPECT_THAT(FormatInfeasibleScheduleError("p", {}, {}, {}),
              absl_testing::StatusIs(absl::StatusCode::kUnknown,
                                     "reason unknown for p."));
}

}  // namespace
}  // namespace xls
