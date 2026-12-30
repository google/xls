// Copyright 2020 The XLS Authors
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

#include "xls/scheduling/schedule_bounds.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_annotator.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/proc_elaboration.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/scheduling/io_constraint.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduling_options.h"

namespace m = xls::op_matchers;
namespace xls {
namespace sched {
namespace {

using absl_testing::StatusIs;
using testing::ContainsRegex;
using ::testing::Pair;

using NodeDifferenceConstraint =
    ScheduleBounds::NodeSchedulingConstraint::NodeDifferenceConstraint;
using LastStageConstraint =
    ScheduleBounds::NodeSchedulingConstraint::LastStageConstraint;

class TestDelayEstimator : public DelayEstimator {
 public:
  TestDelayEstimator() : DelayEstimator("test") {}

  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    switch (node->op()) {
      case Op::kParam:
      case Op::kStateRead:
      case Op::kLiteral:
      case Op::kBitSlice:
      case Op::kConcat:
      case Op::kMinDelay:
        return 0;
      default:
        return 1;
    }
  }
};

class ControllableDelayEstimator : public DelayEstimator {
 public:
  ControllableDelayEstimator() : DelayEstimator("test") {}

  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    if (delays_.contains(node)) {
      return delays_.at(node);
    }
    testing::StringMatchResultListener listener;
    for (const auto& [matcher, delay] : match_delay_) {
      if (matcher.MatchAndExplain(node, &listener)) {
        return delay;
      }
      *listener.stream() << "\n\n";
    }
    return absl::InvalidArgumentError(
        absl::StrFormat("No delay set for node: %s. Could not use any of: %s",
                        node->GetName(), listener.str()));
  }

  void ClearMatchers() { match_delay_.clear(); }
  // Set delay for this exact node to the given value. These are checked before
  // any matchers are checked.
  ControllableDelayEstimator& SetDelay(Node* node, int64_t delay) {
    delays_[node] = delay;
    return *this;
  }
  // Set delay for this exact node to the given value. These are checked before
  // any matchers are checked.
  ControllableDelayEstimator& SetDelay(const BValue& val, int64_t delay) {
    delays_[val.node()] = delay;
    return *this;
  }
  // Set delay to 'delay' for any node which matches. The matchers are checked
  // in the order they're added. These are checked only if there isn't an exact
  // node match.
  ControllableDelayEstimator& SetDelay(testing::Matcher<const Node*> matcher,
                                       int64_t delay) {
    match_delay_.push_back({matcher, delay});
    return *this;
  }

  // Set delay to 'delay' for any node which matches the given operation. The
  // matchers are checked in the order they're added. These are checked only if
  // there isn't an exact node match.
  ControllableDelayEstimator& SetDelay(Op op, int64_t delay) {
    return SetDelay(testing::Property("op", &Node::op, testing::Eq(op)), delay);
  }

 private:
  absl::flat_hash_map<Node*, int64_t> delays_;
  std::vector<std::pair<testing::Matcher<const Node*>, int64_t>> match_delay_;
};

class ScheduleBoundsTest : public IrTestBase {
 protected:
  TestDelayEstimator unit_delay_estimator_;

  absl::StatusOr<ScheduleBounds> CreateBasic(
      Function* f, int64_t clock_period_ps,
      const DelayEstimator& delay_estimator) {
    XLS_ASSIGN_OR_RETURN(ScheduleGraph schedule_graph,
                         ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
    XLS_ASSIGN_OR_RETURN(ScheduleBounds bounds,
                         ScheduleBounds::Create(schedule_graph, clock_period_ps,
                                                delay_estimator));
    return bounds;
  }

  absl::StatusOr<ScheduleBounds> ComputeAsapAndAlapBoundsDirect(
      FunctionBase* f, int64_t clock_period_ps, const DelayEstimator& delay,
      absl::Span<
          ScheduleBounds::NodeSchedulingConstraint::InnerConstraints const>
          constraints) {
    std::vector<ScheduleBounds::NodeSchedulingConstraint> node_constraints;
    for (const auto& constraint : constraints) {
      node_constraints.emplace_back(constraint);
    }
    return ScheduleBounds::ComputeAsapAndAlapBounds(f, clock_period_ps, delay,
                                                    node_constraints);
  }
};

// Helper that matches any generally free operation.
auto FreeOperations() {
  return testing::AnyOf(m::Param(), m::Literal(), m::Send(), m::Receive(),
                        m::Literal(), m::Next(), m::ZeroExt(), m::SignExt(),
                        m::StateRead(), m::BitSlice(), m::TupleIndex(),
                        m::Tuple(), m::Array(), m::Concat());
}

MATCHER_P2(Bounds, lb, ub,
           absl::StrFormat("Lower bound is %s %s upper bound is %s",
                           testing::DescribeMatcher<int64_t>(lb, negation),
                           negation ? "or" : "and",
                           testing::DescribeMatcher<int64_t>(ub, negation))) {
  const auto& [low, high] = arg;
  return testing::ExplainMatchResult(lb, low, result_listener) &&
         testing::ExplainMatchResult(ub, high, result_listener);
}

TEST_F(ScheduleBoundsTest, AsapBasic) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Literal(UBits(12, 32), SourceInfo(), "d");
  auto e = fb.Add(a, b, SourceInfo(), "e");
  auto g = fb.UMul(c, d, SourceInfo(), "g");
  auto h = fb.Add(e, g, SourceInfo(), "h");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 1);
  delay.SetDelay(m::UMul(), 3);
  delay.SetDelay(FreeOperations(), 0);

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds sched,
      ScheduleBounds::ComputeAsapAndAlapBounds(f,
                                               /*clock_period_ps=*/3, delay));
  XLS_ASSERT_OK_AND_ASSIGN(auto delay_anno, DelayAnnotator::Create(f, delay));
  RecordProperty("ir",
                 f->DumpIr(IrAnnotatorJoiner(std::move(delay_anno),
                                             ScheduleBoundsAnnotator(sched))));
  EXPECT_THAT(sched.bounds(a.node()), Bounds(0, 1));
  EXPECT_THAT(sched.bounds(b.node()), Bounds(0, 1));
  EXPECT_THAT(sched.bounds(c.node()), Bounds(0, 0));
  EXPECT_THAT(sched.bounds(d.node()), Bounds(0, 0));
  EXPECT_THAT(sched.bounds(e.node()), Bounds(0, 1));
  EXPECT_THAT(sched.bounds(g.node()), Bounds(0, 0));
  EXPECT_THAT(sched.bounds(h.node()), Bounds(1, 1));
}

TEST_F(ScheduleBoundsTest, AsapInCycleConstraints) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Literal(UBits(12, 32), SourceInfo(), "d");
  auto e = fb.Add(a, b, SourceInfo(), "e");
  auto g = fb.UMul(c, d, SourceInfo(), "g");
  auto h = fb.Add(e, g, SourceInfo(), "h");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 1);
  delay.SetDelay(h, 2);
  delay.SetDelay(m::UMul(), 3);
  delay.SetDelay(FreeOperations(), 0);

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds sched,
      ScheduleBounds::ComputeAsapAndAlapBounds(
          f,
          /*clock_period_ps=*/3, delay, /*ii=*/1, /*constraints=*/
          {NodeInCycleConstraint(e.node(), 2),
           NodeInCycleConstraint(g.node(), 3)}));
  XLS_ASSERT_OK_AND_ASSIGN(auto delay_anno, DelayAnnotator::Create(f, delay));
  RecordProperty("ir",
                 f->DumpIr(IrAnnotatorJoiner(std::move(delay_anno),
                                             ScheduleBoundsAnnotator(sched))));
  EXPECT_THAT(sched.bounds(a.node()), Bounds(0, 2));
  EXPECT_THAT(sched.bounds(b.node()), Bounds(0, 2));
  EXPECT_THAT(sched.bounds(c.node()), Bounds(0, 3));
  EXPECT_THAT(sched.bounds(d.node()), Bounds(0, 3));
  EXPECT_THAT(sched.bounds(e.node()), Bounds(2, 2));
  EXPECT_THAT(sched.bounds(g.node()), Bounds(3, 3));
  EXPECT_THAT(sched.bounds(h.node()), Bounds(4, 4));
}

TEST_F(ScheduleBoundsTest, BinPacking) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto not_a = fb.Not(a, SourceInfo(), "not_a");
  auto mul = fb.UMul(not_a, not_a, SourceInfo(), "mul_nd");
  auto res = fb.Not(mul, SourceInfo(), "res");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ControllableDelayEstimator delay;
  delay.SetDelay(m::UMul(), 2);
  delay.SetDelay(m::Not(), 1);
  delay.SetDelay(FreeOperations(), 0);
  XLS_ASSERT_OK_AND_ASSIGN(auto bounds,
                           ComputeAsapAndAlapBoundsDirect(
                               f,
                               /*clock_period_ps=*/2, delay, /*constraints=*/
                               {LastStageConstraint(res.node())}));
  XLS_ASSERT_OK_AND_ASSIGN(auto delay_anno, DelayAnnotator::Create(f, delay));
  RecordProperty("ir",
                 f->DumpIr(IrAnnotatorJoiner(std::move(delay_anno),
                                             ScheduleBoundsAnnotator(bounds))));
  EXPECT_THAT(bounds.bounds(a.node()), Bounds(0, 0));
  EXPECT_THAT(bounds.bounds(not_a.node()), Bounds(0, 0));
  EXPECT_THAT(bounds.bounds(mul.node()), Bounds(1, 1));
  EXPECT_THAT(bounds.bounds(res.node()), Bounds(2, 2));
}

// 2 nodes dependent must both be in same cycle but too long.
TEST_F(ScheduleBoundsTest, FailToScheduleLastCycleConstraint) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Add(a, b, SourceInfo(), "d");
  fb.Add(d, c, SourceInfo(), "e");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 1);
  delay.SetDelay(FreeOperations(), 0);
  EXPECT_THAT(
      ComputeAsapAndAlapBoundsDirect(f,
                                     /*clock_period_ps=*/1,
                                     delay, /*constraints=*/
                                     {LastStageConstraint(d.node())}),
      StatusIs(absl::StatusCode::kInternal,
               ContainsRegex(".*Lower bound \\([0-9]+\\) of .* incompatible "
                             "with constraint .*:last_stage due to being "
                             "greater than max lower bound of [0-9]+.*")));
}

// 2 nodes dependent must both be in same cycle but too long.
TEST_F(ScheduleBoundsTest, FailToScheduleInCycleConstraints) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Add(a, b, SourceInfo(), "d");
  auto e = fb.Add(d, c, SourceInfo(), "e");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 2);
  delay.SetDelay(FreeOperations(), 0);
  EXPECT_THAT(ComputeAsapAndAlapBoundsDirect(
                  f,
                  /*clock_period_ps=*/3, delay, /*constraints=*/
                  {NodeInCycleConstraint(d.node(), 2),
                   NodeInCycleConstraint(e.node(), 2)}),
              StatusIs(absl::StatusCode::kInternal,
                       ContainsRegex(
                           ".*Constraint [de]@2 is not compatible with .* "
                           "due to delay requiring a later cycle \\(3\\).*")));
}

// 2 nodes dependent must both be in same cycle but too long.
TEST_F(ScheduleBoundsTest, FailToScheduleConstraintLoop) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Param("d", p->GetBitsType(32));
  auto e = fb.Add(a, b, SourceInfo(), "e");
  auto g = fb.Add(c, d, SourceInfo(), "g");
  auto h = fb.Add(e, g, SourceInfo(), "h");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 2);
  delay.SetDelay(FreeOperations(), 0);
  EXPECT_THAT(ComputeAsapAndAlapBoundsDirect(
                  f,
                  /*clock_period_ps=*/3, delay, /*constraints=*/
                  {
                      NodeDifferenceConstraint{.anchor = g.node(),
                                               .subject = h.node(),
                                               .min_after = 1,
                                               .max_after = 1},
                      NodeDifferenceConstraint{.anchor = e.node(),
                                               .subject = g.node(),
                                               .min_after = 1,
                                               .max_after = 1},
                      NodeDifferenceConstraint{.anchor = e.node(),
                                               .subject = h.node(),
                                               .min_after = 1,
                                               .max_after = 1},
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       ContainsRegex(".*failed to converge.*potentially "
                                     "incompatible with constraint.* ")));
}

TEST_F(ScheduleBoundsTest, FailToSchedulePastMaxDifference) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a0 = fb.Param("a0", p->GetBitsType(32));
  auto a1 = fb.Not(a0, SourceInfo(), "a1");
  auto a2 = fb.Not(a1, SourceInfo(), "a2");
  auto a3 = fb.Not(a2, SourceInfo(), "a3");
  auto a4 = fb.Not(a3, SourceInfo(), "a4");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ControllableDelayEstimator delay;
  delay.SetDelay(m::Not(), 1);
  delay.SetDelay(FreeOperations(), 0);
  EXPECT_THAT(ComputeAsapAndAlapBoundsDirect(
                  f,
                  /*clock_period_ps=*/1, delay, /*constraints=*/
                  {NodeDifferenceConstraint{.anchor = a1.node(),
                                            .subject = a4.node(),
                                            .min_after = 0,
                                            .max_after = 2}}),
              StatusIs(absl::StatusCode::kInternal,
                       ContainsRegex(".*failed to converge.*")));
}

// node is max 2 cycles after another node and forced to be in exactly stage 4.
TEST_F(ScheduleBoundsTest, PullNodeLater) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Add(a, b, SourceInfo(), "d");
  auto e = fb.Add(d, c, SourceInfo(), "e");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 2);
  delay.SetDelay(FreeOperations(), 0);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds sched,
                           ComputeAsapAndAlapBoundsDirect(
                               f,
                               /*clock_period_ps=*/3, delay, /*constraints=*/
                               {NodeDifferenceConstraint{.anchor = d.node(),
                                                         .subject = e.node(),
                                                         .min_after = 0,
                                                         .max_after = 2},
                                NodeInCycleConstraint(e.node(), 4)}));
  XLS_ASSERT_OK_AND_ASSIGN(auto delay_anno, DelayAnnotator::Create(f, delay));
  RecordProperty("ir",
                 f->DumpIr(IrAnnotatorJoiner(std::move(delay_anno),
                                             ScheduleBoundsAnnotator(sched))));
  EXPECT_THAT(sched.bounds(a.node()), Bounds(0, 3));
  EXPECT_THAT(sched.bounds(b.node()), Bounds(0, 3));
  EXPECT_THAT(sched.bounds(c.node()), Bounds(0, 4));
  EXPECT_THAT(sched.bounds(d.node()), Bounds(2, 3));
  EXPECT_THAT(sched.bounds(e.node()), Bounds(4, 4));
}

TEST_F(ScheduleBoundsTest, PullNodeLaterChain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Param("d", p->GetBitsType(32));
  auto e = fb.Add(a, b, SourceInfo(), "e");
  auto g = fb.Add(e, c, SourceInfo(), "g");
  auto h = fb.Add(g, d, SourceInfo(), "h");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 2);
  delay.SetDelay(FreeOperations(), 0);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds sched,
                           ComputeAsapAndAlapBoundsDirect(
                               f,
                               /*clock_period_ps=*/3, delay, /*constraints=*/
                               {NodeDifferenceConstraint{.anchor = e.node(),
                                                         .subject = g.node(),
                                                         .min_after = 2,
                                                         .max_after = 2},
                                NodeDifferenceConstraint{.anchor = g.node(),
                                                         .subject = h.node(),
                                                         .min_after = 2,
                                                         .max_after = 2},
                                NodeInCycleConstraint(h.node(), 8)}));
  XLS_ASSERT_OK_AND_ASSIGN(auto delay_anno, DelayAnnotator::Create(f, delay));
  RecordProperty("ir",
                 f->DumpIr(IrAnnotatorJoiner(std::move(delay_anno),
                                             ScheduleBoundsAnnotator(sched))));
  EXPECT_THAT(sched.bounds(a.node()), Bounds(0, 4));
  EXPECT_THAT(sched.bounds(b.node()), Bounds(0, 4));
  EXPECT_THAT(sched.bounds(c.node()), Bounds(0, 6));
  EXPECT_THAT(sched.bounds(d.node()), Bounds(0, 8));
  EXPECT_THAT(sched.bounds(e.node()), Bounds(4, 4));
  EXPECT_THAT(sched.bounds(g.node()), Bounds(6, 6));
  EXPECT_THAT(sched.bounds(h.node()), Bounds(8, 8));
}
TEST_F(ScheduleBoundsTest, PushNodeLaterChain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto c = fb.Param("c", p->GetBitsType(32));
  auto d = fb.Param("d", p->GetBitsType(32));
  auto e = fb.Add(a, b, SourceInfo(), "e");
  auto g = fb.Add(e, c, SourceInfo(), "g");
  auto h = fb.Add(g, d, SourceInfo(), "h");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 2);
  delay.SetDelay(FreeOperations(), 0);
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds sched,
                           ComputeAsapAndAlapBoundsDirect(
                               f,
                               /*clock_period_ps=*/3, delay, /*constraints=*/
                               {NodeDifferenceConstraint{.anchor = e.node(),
                                                         .subject = g.node(),
                                                         .min_after = 2,
                                                         .max_after = 2},
                                NodeDifferenceConstraint{.anchor = g.node(),
                                                         .subject = h.node(),
                                                         .min_after = 2,
                                                         .max_after = 2},
                                NodeInCycleConstraint(b.node(), 3)}));
  XLS_ASSERT_OK_AND_ASSIGN(auto delay_anno, DelayAnnotator::Create(f, delay));
  RecordProperty("ir",
                 f->DumpIr(IrAnnotatorJoiner(std::move(delay_anno),
                                             ScheduleBoundsAnnotator(sched))));
  EXPECT_THAT(sched.bounds(a.node()), Bounds(0, 3));
  EXPECT_THAT(sched.bounds(b.node()), Bounds(3, 3));
  EXPECT_THAT(sched.bounds(c.node()), Bounds(0, 5));
  EXPECT_THAT(sched.bounds(d.node()), Bounds(0, 7));
  EXPECT_THAT(sched.bounds(e.node()), Bounds(3, 3));
  EXPECT_THAT(sched.bounds(g.node()), Bounds(5, 5));
  EXPECT_THAT(sched.bounds(h.node()), Bounds(7, 7));
}

TEST_F(ScheduleBoundsTest, MinDelayBasic) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  fb.Add(a, b);
  auto tkn = fb.Literal(Value::Token());
  auto min_delay = fb.MinDelay(tkn, /*delay=*/3);
  auto assert = fb.Assert(min_delay, fb.Literal(UBits(1, 1)), "msg");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 1);
  delay.SetDelay(Op::kMinDelay, 0);
  delay.SetDelay(Op::kAssert, 0);
  delay.SetDelay(FreeOperations(), 0);

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds sched,
      ScheduleBounds::ComputeAsapAndAlapBounds(f,
                                               /*clock_period_ps=*/3, delay));
  EXPECT_THAT(sched.bounds(min_delay.node()), Bounds(3, 3));
  EXPECT_THAT(sched.bounds(assert.node()), Bounds(3, 3));
}

TEST_F(ScheduleBoundsTest, MinDelayChain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto tkn = fb.Literal(Value::Token());
  auto md1 = fb.MinDelay(tkn, /*delay=*/2);
  auto md2 = fb.MinDelay(md1, /*delay=*/3);
  fb.Assert(md2, fb.Literal(UBits(1, 1)), "msg");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(Op::kMinDelay, 0);
  delay.SetDelay(Op::kAssert, 0);
  delay.SetDelay(FreeOperations(), 0);

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds sched,
      ScheduleBounds::ComputeAsapAndAlapBounds(f,
                                               /*clock_period_ps=*/3, delay));
  EXPECT_THAT(sched.bounds(md1.node()), Bounds(2, 2));
  EXPECT_THAT(sched.bounds(md2.node()), Bounds(5, 5));
}

TEST_F(ScheduleBoundsTest, MinDelayAndIIInteraction) {
  auto p = CreatePackage();
  ProcBuilder pb(NewStyleProc(), TestName(), p.get());
  BReceiveChannel ch_in = pb.AddInputChannel("in", p->GetBitsType(32));
  BSendChannel ch_out = pb.AddOutputChannel("out", p->GetBitsType(32));

  BValue state = pb.ReadStateElement("st", Value(UBits(0, 32)));
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tkn);
  BValue rcv_tkn = pb.TupleIndex(rcv, 0);
  BValue rcv_data = pb.TupleIndex(rcv, 1);
  BValue md = pb.MinDelay(rcv_tkn, /*delay=*/3);
  BValue send = pb.Send(ch_out, md, rcv_data);
  // Make the next state depend on send token so backedge constraint covers the
  // whole chain.
  BValue next_state = pb.Add(state, pb.TupleIndex(pb.Receive(ch_in, send), 1));
  pb.Next(state, next_state);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(m::Add(), 1);
  delay.SetDelay(Op::kMinDelay, 0);
  delay.SetDelay(FreeOperations(), 0);

  // Set II = 4.
  // Backedge constraint: Next - state <= II - 1 = 3.
  // MinDelay constraint: send >= md >= rcv_tkn + 3.
  // Since rcv_tkn is derived from tkn (state read), this forces send to be
  // scheduled at least 3 cycles after the receive.
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds sched,
      ScheduleBounds::ComputeAsapAndAlapBounds(proc,
                                               /*clock_period_ps=*/3, delay,
                                               /*ii=*/4, /*constraints=*/{}));
  EXPECT_THAT(sched.bounds(md.node()), Bounds(3, 3));
  EXPECT_THAT(sched.bounds(send.node()), Bounds(3, 3));
}

TEST_F(ScheduleBoundsTest, MinDelayAndIOConstraintConflict) {
  auto p = CreatePackage();
  ProcBuilder pb(NewStyleProc(), TestName(), p.get());
  BReceiveChannel ch_a = pb.AddInputChannel("a", p->GetBitsType(32));
  BSendChannel ch_b = pb.AddOutputChannel("b", p->GetBitsType(32));
  BSendChannel ch_c = pb.AddOutputChannel("c", p->GetBitsType(32));

  BValue tkn = pb.Literal(Value::Token());
  BValue rcv_a = pb.Receive(ch_a, tkn);
  BValue rcv_a_tkn = pb.TupleIndex(rcv_a, 0);
  BValue rcv_a_data = pb.TupleIndex(rcv_a, 1);

  BValue md1 = pb.MinDelay(rcv_a_tkn, /*delay=*/2);
  BValue send_b = pb.Send(ch_b, md1, rcv_a_data);

  BValue md2 = pb.MinDelay(send_b, /*delay=*/2);
  pb.Send(ch_c, md2, rcv_a_data);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(Op::kMinDelay, 0);
  delay.SetDelay(FreeOperations(), 0);

  // IO constraint says send_c (Channel "c") must be at most 3 cycles after
  // rcv_a (Channel "a"). MinDelay requires:
  //   send_b >= rcv_a + 2
  //   send_c >= send_b + 2
  // So send_c >= rcv_a + 4.
  // This conflicts with maximum_latency = 3.
  IOConstraint io_const("a", IODirection::kReceive, "c", IODirection::kSend,
                        /*minimum_latency=*/0, /*maximum_latency=*/3);

  EXPECT_THAT(
      ScheduleBounds::ComputeAsapAndAlapBounds(proc,
                                               /*clock_period_ps=*/3, delay,
                                               /*ii=*/std::nullopt, {io_const}),
      StatusIs(absl::StatusCode::kInternal,
               ContainsRegex(".*failed to converge.*|.*potentially "
                             "incompatible with constraint.*")));
}

TEST_F(ScheduleBoundsTest, StringifyConstraints) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  XLS_ASSERT_OK(fb.Build().status());

  using LSC = ScheduleBounds::NodeSchedulingConstraint::LastStageConstraint;
  using NDC =
      ScheduleBounds::NodeSchedulingConstraint::NodeDifferenceConstraint;
  using NSC = ScheduleBounds::NodeSchedulingConstraint;

  LSC lsc{.node = a.node()};
  EXPECT_EQ(absl::StrFormat("%v", lsc), "a:last_stage");

  NDC ndc{
      .anchor = a.node(), .subject = b.node(), .min_after = 2, .max_after = 5};
  EXPECT_EQ(absl::StrFormat("%v", ndc), "b - a ∈ [2, 5]");

  NodeInCycleConstraint nicc(a.node(), 42);
  EXPECT_EQ(absl::StrFormat("%v", nicc), "a@42");

  EXPECT_EQ(absl::StrFormat("%v", NSC(lsc)), "a:last_stage");
  EXPECT_EQ(absl::StrFormat("%v", NSC(ndc)), "b - a ∈ [2, 5]");
  EXPECT_EQ(absl::StrFormat("%v", NSC(nicc)), "a@42");
}

TEST_F(ScheduleBoundsTest, ParameterOnlyFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ScheduleBounds::ComputeAsapAndAlapBounds(
                               f,
                               /*clock_period_ps=*/1, unit_delay_estimator_));
  EXPECT_EQ(bounds.lb(x.node()), 0);
  EXPECT_EQ(bounds.ub(x.node()), 0);
  EXPECT_EQ(bounds.lb(y.node()), 0);
  EXPECT_EQ(bounds.ub(y.node()), 0);
}

TEST_F(ScheduleBoundsTest, SimpleExpressionAsapAndAlap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto not_x = fb.Not(x);
  auto x_plus_y = fb.Add(x, y);
  auto not_x_plus_y = fb.Not(x_plus_y);
  auto result = fb.Add(not_x, not_x_plus_y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ScheduleBounds::ComputeAsapAndAlapBounds(
                               f,
                               /*clock_period_ps=*/1, unit_delay_estimator_));
  EXPECT_THAT(bounds.bounds(x.node()), Pair(0, 0));
  EXPECT_THAT(bounds.bounds(y.node()), Pair(0, 0));
  EXPECT_THAT(bounds.bounds(not_x.node()), Pair(0, 1));
  EXPECT_THAT(bounds.bounds(x_plus_y.node()), Pair(0, 0));
  EXPECT_THAT(bounds.bounds(not_x_plus_y.node()), Pair(1, 1));
  EXPECT_THAT(bounds.bounds(result.node()), Pair(2, 2));
}

TEST_F(ScheduleBoundsTest, SimpleExpressionAndAssertAsapAndAlap) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto not_x = fb.Not(x);
  auto x_plus_y = fb.Add(x, y);
  auto not_x_plus_y = fb.Not(x_plus_y);
  auto result = fb.Add(not_x, not_x_plus_y);
  auto assert = fb.Assert(fb.Literal(Value::Token()), fb.UGe(result, y),
                          "expensive assert");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ScheduleBounds::ComputeAsapAndAlapBounds(
                               f,
                               /*clock_period_ps=*/1, unit_delay_estimator_));
  EXPECT_THAT(bounds.bounds(x.node()), Pair(0, 0));
  EXPECT_THAT(bounds.bounds(y.node()), Pair(0, 0));
  EXPECT_THAT(bounds.bounds(not_x.node()), Pair(0, 1));
  EXPECT_THAT(bounds.bounds(x_plus_y.node()), Pair(0, 0));
  EXPECT_THAT(bounds.bounds(not_x_plus_y.node()), Pair(1, 1));
  EXPECT_THAT(bounds.bounds(result.node()), Pair(2, 2));
  EXPECT_THAT(bounds.bounds(assert.node()), Pair(2, 2));
}

TEST_F(ScheduleBoundsTest, SimpleExpressionTightenBounds) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto not_x = fb.Not(x);
  auto x_plus_y = fb.Add(x, y);
  auto not_x_plus_y = fb.Not(x_plus_y);
  auto result = fb.Add(not_x, not_x_plus_y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      CreateBasic(f, /*clock_period_ps=*/1, unit_delay_estimator_));
  EXPECT_EQ(bounds.lb(x.node()), 0);
  EXPECT_EQ(bounds.lb(y.node()), 0);
  EXPECT_EQ(bounds.lb(not_x.node()), 0);
  EXPECT_EQ(bounds.lb(x_plus_y.node()), 0);
  EXPECT_EQ(bounds.lb(not_x_plus_y.node()), 0);
  EXPECT_EQ(bounds.lb(result.node()), 0);

  const int64_t kMax = ScheduleBounds::kDefaultMaxUpperBound;
  EXPECT_EQ(bounds.ub(x.node()), kMax);
  EXPECT_EQ(bounds.ub(y.node()), kMax);
  EXPECT_EQ(bounds.ub(not_x.node()), kMax);
  EXPECT_EQ(bounds.ub(x_plus_y.node()), kMax);
  EXPECT_EQ(bounds.ub(not_x_plus_y.node()), kMax);
  EXPECT_EQ(bounds.ub(result.node()), kMax);

  XLS_ASSERT_OK(bounds.PropagateBounds());

  // The initial call to PropagateLowerBounds should make all the lower bounds
  // satisfy dependency and clock period constraints.
  EXPECT_EQ(bounds.lb(x.node()), 0);
  EXPECT_EQ(bounds.lb(y.node()), 0);
  EXPECT_EQ(bounds.lb(not_x.node()), 0);
  EXPECT_EQ(bounds.lb(x_plus_y.node()), 0);
  EXPECT_EQ(bounds.lb(not_x_plus_y.node()), 1);
  EXPECT_EQ(bounds.lb(result.node()), 2);

  // Upper bounds should be updated too.
  EXPECT_EQ(bounds.ub(x.node()), kMax - 2);
  EXPECT_EQ(bounds.ub(y.node()), kMax - 2);
  EXPECT_EQ(bounds.ub(not_x.node()), kMax - 1);
  EXPECT_EQ(bounds.ub(x_plus_y.node()), kMax - 2);
  EXPECT_EQ(bounds.ub(not_x_plus_y.node()), kMax - 1);
  EXPECT_EQ(bounds.ub(result.node()), kMax);

  // Tightening the ub of one node in the graph and propagating should tighten
  // the upper bounds of the predecessors of that node.
  XLS_ASSERT_OK(bounds.TightenNodeUb(not_x_plus_y.node(), 42));
  XLS_ASSERT_OK(bounds.PropagateBounds());

  EXPECT_EQ(bounds.ub(not_x.node()), kMax - 1);
  EXPECT_EQ(bounds.ub(x_plus_y.node()), 41);
  EXPECT_EQ(bounds.ub(not_x_plus_y.node()), 42);
  EXPECT_EQ(bounds.ub(result.node()), kMax);

  // Tightening the ub of the root node should give every node a non-INT_MAX
  // upper bound.
  XLS_ASSERT_OK(bounds.TightenNodeUb(result.node(), 100));
  XLS_ASSERT_OK(bounds.PropagateBounds());

  EXPECT_EQ(bounds.ub(not_x.node()), 99);
  EXPECT_EQ(bounds.ub(x_plus_y.node()), 41);
  EXPECT_EQ(bounds.ub(not_x_plus_y.node()), 42);
  EXPECT_EQ(bounds.ub(result.node()), 100);

  // Setting one node's lb and propagating should result in further tightening.
  XLS_ASSERT_OK(bounds.TightenNodeLb(not_x.node(), 22));
  XLS_ASSERT_OK(bounds.PropagateBounds());

  EXPECT_EQ(bounds.lb(x.node()), 0);
  EXPECT_EQ(bounds.lb(y.node()), 0);
  EXPECT_EQ(bounds.lb(not_x.node()), 22);
  EXPECT_EQ(bounds.lb(x_plus_y.node()), 0);
  EXPECT_EQ(bounds.lb(not_x_plus_y.node()), 1);
  EXPECT_EQ(bounds.lb(result.node()), 23);
}

TEST_F(ScheduleBoundsTest, ConvertNodeInCycleConstraint) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  auto add = fb.Add(a, b);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {NodeInCycleConstraint(add.node(), 5)}, /*ii=*/std::nullopt,
          /*max_upper_bound=*/100));

  ASSERT_EQ(converted.size(), 1);
  EXPECT_TRUE(converted[0].Is<NodeInCycleConstraint>());
  EXPECT_EQ(converted[0].As<NodeInCycleConstraint>().GetNode(), add.node());
  EXPECT_EQ(converted[0].As<NodeInCycleConstraint>().GetCycle(), 5);
}

TEST_F(ScheduleBoundsTest, ConvertIOConstraint) {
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

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  IOConstraint io_const("a", IODirection::kReceive, "b", IODirection::kSend,
                        /*minimum_latency=*/2, /*maximum_latency=*/4);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {io_const}, /*ii=*/std::nullopt, /*max_upper_bound=*/100));

  ASSERT_EQ(converted.size(), 1);
  EXPECT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  auto ndc = converted[0].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc.anchor, rcv.node());
  EXPECT_EQ(ndc.subject, send.node());
  EXPECT_EQ(ndc.min_after, 2);
  EXPECT_EQ(ndc.max_after, 4);
}

TEST_F(ScheduleBoundsTest, ConvertRecvsFirstSendsLastConstraint) {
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

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {RecvsFirstSendsLastConstraint()}, /*ii=*/std::nullopt,
          /*max_upper_bound=*/100));

  // Should result in NodeInCycleConstraint(rcv, 0) and
  // LastStageConstraint(send).
  ASSERT_EQ(converted.size(), 2);
  bool found_rcv = false;
  bool found_send = false;
  for (const auto& c : converted) {
    if (c.Is<NodeInCycleConstraint>()) {
      auto nicc = c.As<NodeInCycleConstraint>();
      if (nicc.GetNode() == rcv.node()) {
        EXPECT_EQ(nicc.GetCycle(), 0);
        found_rcv = true;
      }
    } else if (c.Is<LastStageConstraint>()) {
      auto lsc = c.As<LastStageConstraint>();
      if (lsc.node == send.node()) {
        found_send = true;
      }
    }
  }
  EXPECT_TRUE(found_rcv);
  EXPECT_TRUE(found_send);
}

TEST_F(ScheduleBoundsTest, ConvertSendThenRecvConstraint) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch_a,
                           p->CreateStreamingChannel("a", ChannelOps::kSendOnly,
                                                     p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b, p->CreateStreamingChannel("b", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue send = pb.Send(ch_a, tkn, pb.Literal(UBits(42, 32)));
  BValue rcv = pb.Receive(ch_b, send);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {SendThenRecvConstraint(/*latency=*/3)}, /*ii=*/std::nullopt,
          /*max_upper_bound=*/100));

  ASSERT_EQ(converted.size(), 1);
  EXPECT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  auto ndc = converted[0].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc.anchor, send.node());
  EXPECT_EQ(ndc.subject, rcv.node());
  EXPECT_EQ(ndc.min_after, 3);
  EXPECT_EQ(ndc.max_after, 100);
}

TEST_F(ScheduleBoundsTest, ConvertSameChannelConstraint) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a,
      p->CreateStreamingChannel(
          "a", ChannelOps::kSendOnly, p->GetBitsType(32),
          /*initial_values=*/{}, /*fifo_config=*/std::nullopt,
          FlowControl::kReadyValid, ChannelStrictness::kArbitraryStaticOrder));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue send0 = pb.Send(ch_a, tkn, pb.Literal(UBits(1, 32)));
  BValue send1 = pb.Send(ch_a, send0, pb.Literal(UBits(2, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {SameChannelConstraint(/*latency=*/2)}, /*ii=*/std::nullopt,
          /*max_upper_bound=*/100));

  ASSERT_EQ(converted.size(), 1);
  EXPECT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  auto ndc = converted[0].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc.anchor, send0.node());
  EXPECT_EQ(ndc.subject, send1.node());
  EXPECT_EQ(ndc.min_after, 2);
  EXPECT_EQ(ndc.max_after, 100);
}

TEST_F(ScheduleBoundsTest, ConvertEnforcesIIOnBackedges) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BValue st = pb.ReadStateElement("st", Value(UBits(0, 32)));
  BValue next_val = pb.Add(st, pb.Literal(UBits(1, 32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({next_val}));

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(graph, /*constraints=*/{},
                                                   /*ii=*/5,
                                                   /*max_upper_bound=*/100));

  // The ii results in a NodeDifferenceConstraint between state_read
  // and next_value.
  ASSERT_EQ(converted.size(), 1);
  EXPECT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  auto ndc = converted[0].As<NodeDifferenceConstraint>();
  // Find the StateRead and Next nodes.
  Node* state_read = nullptr;
  Node* next_node = nullptr;
  for (Node* node : proc->nodes()) {
    if (node->Is<StateRead>()) {
      state_read = node;
    }
    if (node->Is<Next>()) {
      next_node = node;
    }
  }
  EXPECT_EQ(ndc.anchor, state_read);
  EXPECT_EQ(ndc.subject, next_node);
  EXPECT_EQ(ndc.min_after, 0);
  EXPECT_EQ(ndc.max_after, 4);  // ii - 1
}

TEST_F(ScheduleBoundsTest, ConvertDifferenceConstraint) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto a = fb.Param("a", p->GetBitsType(32));
  auto b = fb.Param("b", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph,
          {DifferenceConstraint(a.node(), b.node(), 5),
           DifferenceConstraint(b.node(), a.node(), -2)},
          /*ii=*/std::nullopt, /*max_upper_bound=*/100));
  ASSERT_EQ(converted.size(), 2);
  ASSERT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  auto ndc0 = converted[0].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc0.anchor, b.node());
  EXPECT_EQ(ndc0.subject, a.node());
  EXPECT_EQ(ndc0.min_after, -100);
  EXPECT_EQ(ndc0.max_after, 5);

  ASSERT_TRUE(converted[1].Is<NodeDifferenceConstraint>());
  auto ndc1 = converted[1].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc1.anchor, a.node());
  EXPECT_EQ(ndc1.subject, b.node());
  EXPECT_EQ(ndc1.min_after, -100);
  EXPECT_EQ(ndc1.max_after, -2);
}

TEST_F(ScheduleBoundsTest, DifferenceConstraintPropagation) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto y = fb.Param("y", p->GetBitsType(32));
  auto a = fb.Add(x, fb.Literal(UBits(1, 32)));
  auto b = fb.Add(y, fb.Literal(UBits(2, 32)));
  fb.Tuple({a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Fix a at cycle 5; constrain a - b <= 2 (so b >= 3) and b - a <= -1 (so
  // b <= 4).
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ScheduleBounds::ComputeAsapAndAlapBounds(
                               f, /*clock_period_ps=*/10, TestDelayEstimator(),
                               /*ii=*/std::nullopt,
                               {NodeInCycleConstraint(a.node(), 5),
                                DifferenceConstraint(a.node(), b.node(), 2),
                                DifferenceConstraint(b.node(), a.node(), -1)}));
  EXPECT_THAT(bounds.bounds(a.node()), Pair(5, 5));
  EXPECT_THAT(bounds.bounds(b.node()), Pair(3, 4));
}

TEST_F(ScheduleBoundsTest, MultipleNodeDifferenceConstraintsOnSameSubject) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto a = fb.Add(x, fb.Literal(UBits(1, 32)));
  auto b = fb.Add(x, fb.Literal(UBits(2, 32)));
  auto c = fb.Add(x, fb.Literal(UBits(3, 32)));
  fb.Tuple({a, b, c});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Order the tighter constraint before the looser constraint on the same
  // subject `c`. Stale cycle capture would overwrite lb(c) from 6 down to 2.
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::ComputeAsapAndAlapBounds(
          f, /*clock_period_ps=*/10, TestDelayEstimator(),
          {
              ScheduleBounds::NodeSchedulingConstraint(
                  NodeInCycleConstraint(a.node(), 4)),
              ScheduleBounds::NodeSchedulingConstraint(
                  NodeInCycleConstraint(b.node(), 1)),
              ScheduleBounds::NodeSchedulingConstraint(
                  NodeDifferenceConstraint{.anchor = a.node(),
                                           .subject = c.node(),
                                           .min_after = 2,
                                           .max_after = 100}),
              ScheduleBounds::NodeSchedulingConstraint(
                  NodeDifferenceConstraint{.anchor = b.node(),
                                           .subject = c.node(),
                                           .min_after = 1,
                                           .max_after = 100}),
          }));
  EXPECT_EQ(bounds.lb(c.node()), 6);
  EXPECT_EQ(bounds.max_lower_bound(), 6);
}

TEST_F(ScheduleBoundsTest, LongReverseTopoConstraintChainConverges) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  constexpr int kChainLen = 10;
  std::vector<BValue> nodes;
  nodes.reserve(kChainLen);
  for (int i = 0; i < kChainLen; ++i) {
    nodes.push_back(fb.Add(x, fb.Literal(UBits(i, 32))));
  }
  fb.Tuple(nodes);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // Chain in reverse topological order (n[i] >= n[i+1] + 1), requiring more
  // than 6 propagation passes to converge.
  std::vector<ScheduleBounds::NodeSchedulingConstraint> constraints;
  for (int i = 0; i + 1 < kChainLen; ++i) {
    constraints.push_back(ScheduleBounds::NodeSchedulingConstraint(
        NodeDifferenceConstraint{.anchor = nodes[i + 1].node(),
                                 .subject = nodes[i].node(),
                                 .min_after = 1,
                                 .max_after = 100}));
  }
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::ComputeAsapAndAlapBounds(
          f, /*clock_period_ps=*/10, TestDelayEstimator(), constraints));
  for (int i = 0; i < kChainLen; ++i) {
    EXPECT_EQ(bounds.lb(nodes[i].node()), kChainLen - 1 - i);
  }
  EXPECT_EQ(bounds.max_lower_bound(), kChainLen - 1);
}

TEST_F(ScheduleBoundsTest, IOConstraintNegativeReverseMutualAndUnbounded) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a, p->CreateStreamingChannel("a", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b, p->CreateStreamingChannel("b", ChannelOps::kReceiveOnly,
                                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch_c,
                           p->CreateStreamingChannel("c", ChannelOps::kSendOnly,
                                                     p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv_a = pb.Receive(ch_a, tkn);
  BValue rcv_b = pb.Receive(ch_b, tkn);
  BValue send_c = pb.Send(
      ch_c, pb.AfterAll({pb.TupleIndex(rcv_a, 0), pb.TupleIndex(rcv_b, 0)}),
      pb.Add(pb.TupleIndex(rcv_a, 1), pb.TupleIndex(rcv_b, 1)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  // Negative IO constraint (b in [a - 2, a - 1]), unbounded ("none") latency,
  // mutual constraint, and missing channel (ignored).
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::ComputeAsapAndAlapBounds(
          proc, /*clock_period_ps=*/10, TestDelayEstimator(),
          /*ii=*/std::nullopt,
          {
              NodeInCycleConstraint(rcv_a.node(), 4),
              IOConstraint("a", IODirection::kReceive, "b",
                           IODirection::kReceive, -2, -1),
              IOConstraint("b", IODirection::kReceive, "a",
                           IODirection::kReceive, 1,
                           std::numeric_limits<int64_t>::max()),
              IOConstraint("a", IODirection::kReceive, "c", IODirection::kSend,
                           std::numeric_limits<int64_t>::min(),
                           std::numeric_limits<int64_t>::max()),
              IOConstraint("missing", IODirection::kReceive, "a",
                           IODirection::kReceive, 1, 2),
          }));
  EXPECT_THAT(bounds.bounds(rcv_a.node()), Pair(4, 4));
  EXPECT_THAT(bounds.bounds(rcv_b.node()), Pair(2, 3));
  EXPECT_GE(bounds.lb(send_c.node()), 4);

  // Unsatisfiable IO constraint (min > max) must fail cleanly.
  EXPECT_THAT(ScheduleBounds::ComputeAsapAndAlapBounds(
                  proc, /*clock_period_ps=*/10, TestDelayEstimator(),
                  /*ii=*/std::nullopt,
                  {IOConstraint("a", IODirection::kReceive, "b",
                                IODirection::kReceive, 5, 2)}),
              testing::Not(absl_testing::IsOk()));

  // Extreme infeasible latencies must fail cleanly without int64_t overflow.
  EXPECT_THAT(
      ScheduleBounds::ComputeAsapAndAlapBounds(
          proc, /*clock_period_ps=*/10, TestDelayEstimator(),
          /*ii=*/std::nullopt,
          {IOConstraint("a", IODirection::kReceive, "b", IODirection::kReceive,
                        std::numeric_limits<int64_t>::max(),
                        std::numeric_limits<int64_t>::max())}),
      testing::Not(absl_testing::IsOk()));
  EXPECT_THAT(
      ScheduleBounds::ComputeAsapAndAlapBounds(
          proc, /*clock_period_ps=*/10, TestDelayEstimator(),
          /*ii=*/std::nullopt,
          {IOConstraint("a", IODirection::kReceive, "b", IODirection::kReceive,
                        std::numeric_limits<int64_t>::min(),
                        std::numeric_limits<int64_t>::min())}),
      testing::Not(absl_testing::IsOk()));
}

TEST_F(ScheduleBoundsTest, ResetAndBoundBookkeeping) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto a = fb.Add(x, fb.Literal(UBits(1, 32)));
  auto b = fb.Add(x, fb.Literal(UBits(2, 32)));
  fb.Tuple({a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  // b is in cycle 5, and b - a <= -2 forces anchor a >= 7, raising
  // max_lower_bound() via PropagateGenericConstraints.
  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::Create(
          graph, /*clock_period_ps=*/10, delay_estimator,
          {
              ScheduleBounds::NodeSchedulingConstraint(
                  NodeInCycleConstraint(b.node(), 5)),
              ScheduleBounds::NodeSchedulingConstraint(
                  NodeDifferenceConstraint{.anchor = a.node(),
                                           .subject = b.node(),
                                           .min_after = -100,
                                           .max_after = -2}),
          },
          /*max_upper_bound=*/100));
  EXPECT_EQ(bounds.min_upper_bound(), 100);
  EXPECT_EQ(bounds.max_lower_bound(), 0);

  XLS_ASSERT_OK(bounds.TightenNodeUb(a.node(), 20));
  EXPECT_EQ(bounds.min_upper_bound(), 20);

  XLS_ASSERT_OK(bounds.PropagateBounds());
  EXPECT_EQ(bounds.lb(a.node()), 7);
  EXPECT_EQ(bounds.max_lower_bound(), 7);

  bounds.Reset();
  EXPECT_EQ(bounds.min_upper_bound(), 100);
  EXPECT_EQ(bounds.max_lower_bound(), 0);
}

TEST_F(ScheduleBoundsTest, UnconditionalStateReadBeforeWriteAndNegatedPreds) {
  {
    // Without ii, Next must still be scheduled at or
    // after StateRead when predicates are not mutually exclusive.
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Channel * ch_out, p->CreateStreamingChannel(
                                                   "out", ChannelOps::kSendOnly,
                                                   p->GetBitsType(32)));
    ProcBuilder pb(TestName(), p.get());
    BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
    BValue sr = pb.StateRead(st);
    pb.Send(ch_out, pb.Literal(Value::Token()), sr);
    BValue next = pb.Next(st, pb.Literal(UBits(1, 32)));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

    XLS_ASSERT_OK_AND_ASSIGN(
        ScheduleBounds bounds,
        ScheduleBounds::ComputeAsapAndAlapBounds(
            proc, /*clock_period_ps=*/10, TestDelayEstimator(),
            /*ii=*/std::nullopt, {NodeInCycleConstraint(sr.node(), 3)}));
    EXPECT_EQ(bounds.lb(sr.node()), 3);
    EXPECT_EQ(bounds.lb(next.node()), 3);
  }
  {
    // Syntactically negated predicates skip the read-before-write constraint.
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Channel * ch_out, p->CreateStreamingChannel(
                                                   "out", ChannelOps::kSendOnly,
                                                   p->GetBitsType(32)));
    ProcBuilder pb(TestName(), p.get());
    BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
    BValue cond = pb.Literal(UBits(1, 1));
    BValue not_cond = pb.Not(cond);
    BValue sr = pb.StateRead(st, cond);
    pb.Send(ch_out, pb.Literal(Value::Token()), sr);
    BValue next = pb.Next(st, pb.Literal(UBits(1, 32)), not_cond);
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

    XLS_ASSERT_OK_AND_ASSIGN(
        ScheduleGraph graph,
        ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
    XLS_ASSERT_OK_AND_ASSIGN(
        std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
        ScheduleBounds::ConvertSchedulingConstraints(graph, /*constraints=*/{},
                                                     /*ii=*/std::nullopt,
                                                     /*max_upper_bound=*/100));
    EXPECT_TRUE(converted.empty());

    XLS_ASSERT_OK_AND_ASSIGN(
        ScheduleBounds bounds,
        ScheduleBounds::ComputeAsapAndAlapBounds(
            proc, /*clock_period_ps=*/10, TestDelayEstimator(),
            /*ii=*/std::nullopt, {NodeInCycleConstraint(sr.node(), 3)}));
    EXPECT_EQ(bounds.lb(sr.node()), 3);
    EXPECT_EQ(bounds.lb(next.node()), 0);
  }
}

TEST_F(ScheduleBoundsTest, SynchronousPackageScheduleGraphBounds) {
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);

  Proc* producer;
  BValue send_a;
  {
    TokenlessProcBuilder pb(NewStyleProc(), "producer", "tkn", p.get());
    BReceiveChannel in = pb.AddInputChannel("in", u32);
    BSendChannel out = pb.AddOutputChannel("out", u32);
    BValue v = pb.Receive(in);
    BValue v1 = pb.Add(v, pb.Literal(UBits(1, 32)));
    BValue v2 = pb.Add(v1, pb.Literal(UBits(2, 32)));
    send_a = pb.Send(out, v2);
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
    BValue v = pb.Add(recv_b_data, pb.Literal(UBits(3, 32)));
    send_b = pb.Send(out, v);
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
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::Create(graph, /*clock_period_ps=*/2, delay_estimator));
  XLS_ASSERT_OK(bounds.PropagateBounds());

  Node* recv_b_node = recv_b_data.node()->operand(0);
  EXPECT_GE(bounds.lb(recv_b_node), bounds.lb(send_a.node()));
  EXPECT_GT(bounds.lb(send_b.node()), bounds.lb(send_a.node()));
  EXPECT_FALSE(bounds.ToString().empty());
}

TEST_F(ScheduleBoundsTest, ArcWorstCaseThroughputAndDefaultOverride) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue sr = pb.StateRead(st, /*predicate=*/std::nullopt, /*label=*/"r0");
  BValue next_val = pb.Add(sr, pb.Literal(UBits(1, 32)));
  BValue nxt = pb.Next(sr, next_val, /*pred=*/std::nullopt, /*label=*/"w0");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  constexpr int64_t kMaxUb = 100;

  // Explicit (write, read) arc override applies when ii is unset.
  {
    absl::flat_hash_map<std::pair<std::string, std::string>, int64_t> arc_wct =
        {{{"w0", "r0"}, 3}};
    XLS_ASSERT_OK_AND_ASSIGN(
        std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
        ScheduleBounds::ConvertSchedulingConstraints(
            graph, /*constraints=*/{}, /*ii=*/std::nullopt, kMaxUb, arc_wct,
            /*default_arc_worst_case_throughput=*/std::nullopt));
    ASSERT_EQ(converted.size(), 1);
    ASSERT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
    auto ndc = converted[0].As<NodeDifferenceConstraint>();
    EXPECT_EQ(ndc.anchor, sr.node());
    EXPECT_EQ(ndc.subject, nxt.node());
    EXPECT_EQ(ndc.min_after, 0);
    EXPECT_EQ(ndc.max_after, 2);
  }

  // Global ii clamps a looser per-arc override.
  {
    absl::flat_hash_map<std::pair<std::string, std::string>, int64_t> arc_wct =
        {{{"w0", "r0"}, 3}};
    XLS_ASSERT_OK_AND_ASSIGN(
        std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
        ScheduleBounds::ConvertSchedulingConstraints(
            graph, /*constraints=*/{}, /*ii=*/1, kMaxUb, arc_wct,
            /*default_arc_worst_case_throughput=*/std::nullopt));
    ASSERT_EQ(converted.size(), 1);
    ASSERT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
    auto ndc = converted[0].As<NodeDifferenceConstraint>();
    EXPECT_EQ(ndc.anchor, sr.node());
    EXPECT_EQ(ndc.subject, nxt.node());
    EXPECT_EQ(ndc.min_after, 0);
    EXPECT_EQ(ndc.max_after, 0);
  }

  // Default arc worst-case throughput applies when no explicit arc matches.
  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
        ScheduleBounds::ConvertSchedulingConstraints(
            graph, /*constraints=*/{}, /*ii=*/std::nullopt, kMaxUb,
            /*arc_worst_case_throughput=*/{},
            /*default_arc_worst_case_throughput=*/4));
    ASSERT_EQ(converted.size(), 1);
    ASSERT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
    auto ndc = converted[0].As<NodeDifferenceConstraint>();
    EXPECT_EQ(ndc.anchor, sr.node());
    EXPECT_EQ(ndc.subject, nxt.node());
    EXPECT_EQ(ndc.min_after, 0);
    EXPECT_EQ(ndc.max_after, 3);
  }

  // Ambiguous equal-specificity overrides return InvalidArgumentError.
  {
    absl::flat_hash_map<std::pair<std::string, std::string>, int64_t>
        ambiguous = {{{"w0", "*"}, 2}, {{"*", "r0"}, 3}};
    EXPECT_THAT(ScheduleBounds::ConvertSchedulingConstraints(
                    graph, /*constraints=*/{}, /*ii=*/1, kMaxUb, ambiguous,
                    /*default_arc_worst_case_throughput=*/std::nullopt),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(ScheduleBoundsTest, SendThenRecvConstraintStopsAtIntermediateIO) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_s1, p->CreateStreamingChannel("s1", ChannelOps::kSendOnly,
                                                 p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_s2, p->CreateStreamingChannel("s2", ChannelOps::kSendOnly,
                                                 p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_r1, p->CreateStreamingChannel("r1", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_r2, p->CreateStreamingChannel("r2", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue data = pb.Literal(UBits(0, 32));
  BValue s1 = pb.Send(ch_s1, tkn, data);
  BValue s2 = pb.Send(ch_s2, s1, data);
  BValue r1 = pb.Receive(ch_r1, s2);
  BValue r2 = pb.Receive(ch_r2, pb.TupleIndex(r1, 0));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  constexpr int64_t kMaxUb = 100;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {SendThenRecvConstraint(2)}, /*ii=*/std::nullopt, kMaxUb));

  // Tracing backwards from r1 stops at s2 (skipping s1); tracing backwards
  // from r2 stops at r1 (skipping s2 and s1).
  ASSERT_EQ(converted.size(), 1);
  ASSERT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  auto ndc = converted[0].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc.anchor, s2.node());
  EXPECT_EQ(ndc.subject, r1.node());
  EXPECT_EQ(ndc.min_after, 2);
  EXPECT_EQ(ndc.max_after, kMaxUb);
  EXPECT_NE(r2.node(), nullptr);
}

TEST_F(ScheduleBoundsTest, SameChannelConstraintDominatorReduction) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch,
      p->CreateStreamingChannel("ch", ChannelOps::kSendOnly, p->GetBitsType(32),
                                /*initial_values=*/{}, ChannelConfig(),
                                FlowControl::kReadyValid,
                                ChannelStrictness::kProvenMutuallyExclusive));

  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue data = pb.Literal(UBits(0, 32));
  BValue s0 = pb.Send(ch, tkn, data);
  BValue s1 = pb.Send(ch, s0, data);
  BValue s2 = pb.Send(ch, s1, data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  constexpr int64_t kMaxUb = 100;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(
          graph, {SameChannelConstraint(1)}, /*ii=*/std::nullopt, kMaxUb));

  // Only immediate predecessors (s0 -> s1, s1 -> s2) should be constrained,
  // not the transitive pair s0 -> s2.
  ASSERT_EQ(converted.size(), 2);
  std::vector<std::pair<Node*, Node*>> pairs;
  for (const auto& c : converted) {
    ASSERT_TRUE(c.Is<NodeDifferenceConstraint>());
    auto ndc = c.As<NodeDifferenceConstraint>();
    EXPECT_EQ(ndc.min_after, 1);
    EXPECT_EQ(ndc.max_after, kMaxUb);
    pairs.emplace_back(ndc.anchor, ndc.subject);
  }
  EXPECT_THAT(pairs, testing::UnorderedElementsAre(Pair(s0.node(), s1.node()),
                                                   Pair(s1.node(), s2.node())));
}

TEST_F(ScheduleBoundsTest, DeadAfterSynthesisStateReadBeforeWrite) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in, p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly,
                                                 p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue tkn = pb.Literal(Value::Token());
  BValue rcv = pb.Receive(ch_in, tkn);
  BValue data = pb.TupleIndex(rcv, 1);
  // Build a multi-cycle live chain so the dead-after-synthesis StateRead's
  // predicate is forced past cycle 0 while its Next takes a cycle-0 literal.
  BValue a = pb.Add(data, pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  BValue c = pb.Add(b, pb.Literal(UBits(3, 32)));
  BValue delayed_pred = pb.BitSlice(c, /*start=*/0, /*width=*/1);

  BStateElement st = pb.StateElement("non_synth", Value(UBits(0, 8)));
  BValue sr = pb.StateRead(st, /*predicate=*/delayed_pred);
  BValue nxt = pb.Next(sr, pb.Literal(UBits(0, 8)));
  pb.Trace(pb.TupleIndex(rcv, 0), pb.Literal(UBits(1, 1)), {sr}, "val={}");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc,
                            /*dead_after_synthesis=*/{sr.node(), nxt.node()}));
  constexpr int64_t kMaxUb = 100;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ScheduleBounds::NodeSchedulingConstraint> converted,
      ScheduleBounds::ConvertSchedulingConstraints(graph, /*constraints=*/{},
                                                   /*ii=*/1, kMaxUb));
  ASSERT_EQ(converted.size(), 1);
  ASSERT_TRUE(converted[0].Is<NodeDifferenceConstraint>());
  NodeDifferenceConstraint ndc = converted[0].As<NodeDifferenceConstraint>();
  EXPECT_EQ(ndc.anchor, sr.node());
  EXPECT_EQ(ndc.subject, nxt.node());
  EXPECT_EQ(ndc.min_after, 0);
  EXPECT_EQ(ndc.max_after, 0);

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ScheduleBounds::Create(graph, /*clock_period_ps=*/2,
                                                  delay_estimator, converted));
  XLS_ASSERT_OK(bounds.PropagateBounds());
  EXPECT_GE(bounds.lb(sr.node()), 1);
  EXPECT_EQ(bounds.lb(nxt.node()), bounds.lb(sr.node()));
}

TEST_F(ScheduleBoundsTest, PositiveCycleDetectedEarlyDespiteManyConstraints) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  // Add many independent constrained state elements so the Bellman-Ford bound
  // is large (>200), plus one infeasible state backedge cycle.
  for (int i = 0; i < 100; ++i) {
    BStateElement st =
        pb.StateElement(absl::StrFormat("ok_%d", i), Value(UBits(0, 8)));
    BValue sr = pb.StateRead(st);
    pb.Next(sr, sr);
  }
  BStateElement bad_st = pb.StateElement("bad", Value(UBits(0, 32)));
  BValue bad_sr = pb.StateRead(bad_st);
  BValue a = pb.Add(bad_sr, pb.Literal(UBits(1, 32)));
  BValue b = pb.Add(a, pb.Literal(UBits(2, 32)));
  BValue c = pb.Add(b, pb.Literal(UBits(3, 32)));
  pb.Next(bad_sr, c);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(proc, /*dead_after_synthesis=*/{}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::Create(graph, /*clock_period_ps=*/2, delay_estimator,
                             /*ii=*/1, /*constraints=*/{}));
  EXPECT_THAT(
      bounds.PropagateBounds(),
      StatusIs(absl::StatusCode::kInternal,
               ContainsRegex("failed to converge after [12] iterations")));
}

TEST_F(ScheduleBoundsTest,
       PositiveCycleThroughMultiplyConstrainedNodeDetected) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto x = fb.Param("x", p->GetBitsType(32));
  auto a = fb.Add(x, fb.Literal(UBits(1, 32)));
  auto b = fb.Add(x, fb.Literal(UBits(2, 32)));
  auto c = fb.Add(x, fb.Literal(UBits(3, 32)));
  fb.Tuple({a, b, c});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  // `c` is the subject of two constraints, so its recorded justification is
  // overwritten as each one tightens it, while `a` and `b` are in turn pushed
  // by `c`, forming positive cycles a -> c -> a and b -> c -> b. The cycle must
  // still be detected right away rather than after the Bellman-Ford bound.
  EXPECT_THAT(ComputeAsapAndAlapBoundsDirect(
                  f, /*clock_period_ps=*/10, TestDelayEstimator(),
                  {
                      NodeDifferenceConstraint{.anchor = a.node(),
                                               .subject = c.node(),
                                               .min_after = 1,
                                               .max_after = 100},
                      NodeDifferenceConstraint{.anchor = b.node(),
                                               .subject = c.node(),
                                               .min_after = 2,
                                               .max_after = 100},
                      NodeDifferenceConstraint{.anchor = c.node(),
                                               .subject = a.node(),
                                               .min_after = 0,
                                               .max_after = 100},
                      NodeDifferenceConstraint{.anchor = c.node(),
                                               .subject = b.node(),
                                               .min_after = 0,
                                               .max_after = 100},
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       ContainsRegex("failed to converge after 1 iterations")));
}

TEST_F(ScheduleBoundsTest, FeasiblePullBreakingCombinationalChain) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param("in", p->GetBitsType(32));
  // p(4ps) -> x0(1ps) -> x1(2ps) overflows clock_period_ps=5 in cycle 0,
  // pushing x1 to cycle 1. Pulling x0 into cycle 1 via x1 - x0 <= 0 breaks the
  // combinational path from p so x0 and x1 both fit in cycle 1 (1+2=3 <= 5).
  BValue p_node = fb.Not(in, SourceInfo(), "p_node");
  BValue x0 = fb.Add(p_node, fb.Literal(UBits(1, 32)), SourceInfo(), "x0");
  BValue x1 = fb.Subtract(x0, fb.Literal(UBits(1, 32)), SourceInfo(), "x1");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ControllableDelayEstimator delay;
  delay.SetDelay(Op::kNot, 4);
  delay.SetDelay(Op::kAdd, 1);
  delay.SetDelay(Op::kSub, 2);
  delay.SetDelay(FreeOperations(), 0);

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ComputeAsapAndAlapBoundsDirect(
                               f, /*clock_period_ps=*/5, delay,
                               {NodeDifferenceConstraint{.anchor = x0.node(),
                                                         .subject = x1.node(),
                                                         .min_after = 0,
                                                         .max_after = 0}}));
  EXPECT_EQ(bounds.lb(p_node.node()), 0);
  EXPECT_EQ(bounds.lb(x0.node()), 1);
  EXPECT_EQ(bounds.lb(x1.node()), 1);
}

TEST_F(ScheduleBoundsTest, TightenLastStageDeterministicErrorOrder) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Add(x, fb.Literal(UBits(1, 32)), SourceInfo(), "a");
  BValue b = fb.Add(a, fb.Literal(UBits(2, 32)), SourceInfo(), "b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(b));

  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleGraph graph,
      ScheduleGraph::Create(f, /*dead_after_synthesis=*/{}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ScheduleBounds bounds,
      ScheduleBounds::Create(
          graph, /*clock_period_ps=*/10, unit_delay_estimator_,
          std::vector<ScheduleBounds::NodeSchedulingConstraint>{
              ScheduleBounds::NodeSchedulingConstraint(
                  LastStageConstraint(a.node())),
              ScheduleBounds::NodeSchedulingConstraint(
                  LastStageConstraint(b.node()))}));
  XLS_ASSERT_OK(bounds.TightenNodeUb(a.node(), 1));
  XLS_ASSERT_OK(bounds.TightenNodeUb(b.node(), 1));
  EXPECT_THAT(
      bounds.TightenLastStage(2),
      StatusIs(absl::StatusCode::kResourceExhausted, testing::HasSubstr("a")));
}

TEST_F(ScheduleBoundsTest, InCycleDelayOverflowAdvancesToNextCycle) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue a = fb.Not(x, SourceInfo(), "a");
  BValue b = fb.Negate(a, SourceInfo(), "b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(b));

  constexpr int64_t kHalfMaxPlus = std::numeric_limits<int64_t>::max() / 2 + 10;
  ControllableDelayEstimator delay;
  delay.SetDelay(Op::kParam, 0);
  delay.SetDelay(Op::kNot, kHalfMaxPlus);
  delay.SetDelay(Op::kNeg, kHalfMaxPlus);

  XLS_ASSERT_OK_AND_ASSIGN(ScheduleBounds bounds,
                           ScheduleBounds::ComputeAsapAndAlapBounds(
                               f, /*clock_period_ps=*/kHalfMaxPlus, delay));
  EXPECT_EQ(bounds.lb(a.node()), 0);
  EXPECT_EQ(bounds.lb(b.node()), 1);
}

}  // namespace
}  // namespace sched
}  // namespace xls
