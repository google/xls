// Copyright 2025 The XLS Authors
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
#include "xls/passes/resource_sharing_pass.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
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
#include "absl/algorithm/container.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/area_model/area_estimator.h"
#include "xls/estimators/area_model/area_estimators.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/estimators/delay_model/delay_estimators.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/events.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/passes/bdd_query_engine.h"
#include "xls/passes/bit_provenance_analysis.h"
#include "xls/passes/critical_path_delay_analysis.h"
#include "xls/passes/folding_graph.h"
#include "xls/passes/node_dependency_analysis.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/resource_sharing_equivalence.h"
#include "xls/passes/resource_sharing_pass_test_base.h"
#include "xls/passes/visibility_analysis.h"
#include "xls/passes/visibility_expr_builder.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace xls {

namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::DoubleEq;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsNull;
using ::testing::Not;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using ::xls::solvers::ScopedVerifyEquivalence;

using NodeVisibility = NaryFoldingAction::NodeVisibility;

struct ResourceSharingPassRunner {
  static absl::StatusOr<bool> RunPass(Function* f) {
    PassResults results;
    OptimizationContext context;

    OptimizationPassOptions opts{};
    opts.enable_resource_sharing = true;
    opts.force_resource_sharing = true;
    XLS_ASSIGN_OR_RETURN(opts.area_estimator, GetAreaEstimator("asap7"));
    XLS_ASSIGN_OR_RETURN(opts.delay_estimator, GetDelayEstimator("asap7"));

    return ResourceSharingPass().RunOnFunctionBase(f, opts, &results, context);
  }
};

int64_t CountNodesWithWidth(FunctionBase* f, Op op, int64_t bit_count) {
  return absl::c_count_if(f->nodes(), [op, bit_count](Node* n) {
    return n->op() == op && n->BitCountOrDie() == bit_count;
  });
}

INSTANTIATE_TYPED_TEST_SUITE_P(Baseline, ResourceSharingPassTestBase,
                               ::testing::Types<ResourceSharingPassRunner>);

class ResourceSharingPassTest : public IrTestBase {
 protected:
  absl::StatusOr<VisibilityBuilder*> CreateVisibilityBuilder(FunctionBase* f) {
    XLS_RETURN_IF_ERROR(bdd_engine_.Populate(f).status());
    XLS_RETURN_IF_ERROR(nda_.Attach(f).status());
    XLS_RETURN_IF_ERROR(bpa_.Populate(f));
    visibility_builder_.emplace(&bdd_engine_, nda_, bpa_);
    return &*visibility_builder_;
  }

  BddQueryEngine bdd_engine_;
  NodeForwardDependencyAnalysis nda_;
  BitProvenanceAnalysis bpa_;
  std::optional<VisibilityBuilder> visibility_builder_;
};

using VisibilityEdges =
    absl::flat_hash_set<OperandVisibilityAnalysis::OperandNode>;

TEST_F(ResourceSharingPassTest, CatchesCyclesBeforeTransforming) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  BValue i = fb.Param("i", u8);
  BValue X = fb.UMul(i, i, 8, SourceInfo(), "X");
  BValue Y = fb.UMul(X, i, 8, SourceInfo(), "D");
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue sel =
      fb.Select(cond, {X, Y, fb.Literal(UBits(0, 8)), fb.Literal(UBits(0, 8))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  XLS_ASSERT_OK_AND_ASSIGN(VisibilityBuilder * visibility_builder,
                           CreateVisibilityBuilder(f));

  // Exercise producing a cycle by requesting to fold X into Y; yes, they are
  // not mutually exclusive, but the transformation doesn't have a feasible way
  // to check whether analyses were correct; however, it should detect the cycle
  // that would result from this transformation.
  VisibilityEdges edges = {
      OperandVisibilityAnalysis::OperandNode(X.node(), sel.node()),
      OperandVisibilityAnalysis::OperandNode(Y.node(), sel.node())};
  std::vector<NodeVisibility> from_X = {
      {.node = X.node(), .edges = edges, .sinks = {sel.node()}}};
  auto fold_X_into_Y = std::make_unique<NaryFoldingAction>(
      std::move(from_X), Y.node(), edges, /*area_saved=*/0.0);
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;
  folding_actions_to_perform.push_back(std::move(fold_X_into_Y));

  NodeBackwardDependencyAnalysis nda_backwards;
  XLS_ASSERT_OK(nda_backwards.Attach(f));
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(
          f, visibility_builder, nda_backwards, folding_actions_to_perform),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("would create a cycle")));
}

TEST_F(ResourceSharingPassTest,
       PrecomputedVisibilityAvoidsStaleAllOnesOnSequentialFoldings) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue A0 = fb.Add(x, y, SourceInfo(), "a0");
  BValue B0 = fb.Add(A0, x, SourceInfo(), "b0");
  BValue A1 = fb.Add(y, x, SourceInfo(), "a1");
  BValue B1 = fb.Add(A1, y, SourceInfo(), "b1");
  BValue A2 = fb.Add(x, x, SourceInfo(), "t");
  BValue sel = fb.Select(cond, {B0, B1, A2, fb.Literal(UBits(0, 8))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  XLS_ASSERT_OK_AND_ASSIGN(VisibilityBuilder * visibility_builder,
                           CreateVisibilityBuilder(f));

  // Action 1: Fold A1 into A0.
  VisibilityEdges edges_A1 = {
      OperandVisibilityAnalysis::OperandNode(B1.node(), sel.node())};
  VisibilityEdges edges_A0 = {
      OperandVisibilityAnalysis::OperandNode(B0.node(), sel.node())};
  std::vector<NodeVisibility> from_1 = {
      {.node = A1.node(), .edges = edges_A1, .sinks = {sel.node()}}};
  auto fold_1 = std::make_unique<NaryFoldingAction>(
      std::move(from_1), A0.node(), edges_A0, /*area_saved=*/1.0);

  // Action 2: Fold A0 into A2.
  // Without precomputing visibility expressions, the visibility of A0, now
  // replaced by a folded selection between A0 and A1, would be corrupted by
  // the previous folding action.
  VisibilityEdges edges_A2 = {
      OperandVisibilityAnalysis::OperandNode(A2.node(), sel.node())};
  std::vector<NodeVisibility> from_2 = {
      {.node = A0.node(), .edges = edges_A0, .sinks = {sel.node()}}};
  auto fold_2 = std::make_unique<NaryFoldingAction>(
      std::move(from_2), A2.node(), edges_A2, /*area_saved=*/1.0);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(1));
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;
  folding_actions_to_perform.push_back(std::move(fold_1));
  folding_actions_to_perform.push_back(std::move(fold_2));
  NodeBackwardDependencyAnalysis nda_backwards;
  XLS_ASSERT_OK(nda_backwards.Attach(f));
  XLS_EXPECT_OK(ResourceSharingPass::PerformFoldingActions(
      f, visibility_builder, nda_backwards, folding_actions_to_perform));
}

TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsSkipsFoldingIntoAlreadyFoldedNode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue A0 = fb.Add(x, y, SourceInfo(), "a0");
  BValue B0 = fb.Add(A0, x, SourceInfo(), "b0");
  BValue A1 = fb.Add(y, x, SourceInfo(), "a1");
  BValue B1 = fb.Add(A1, y, SourceInfo(), "b1");
  BValue A2 = fb.Add(x, x, SourceInfo(), "t");
  BValue sel = fb.Select(cond, {B0, B1, A2, fb.Literal(UBits(0, 8))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  XLS_ASSERT_OK_AND_ASSIGN(VisibilityBuilder * visibility_builder,
                           CreateVisibilityBuilder(f));

  // Action 1: Fold A1 into A0.
  VisibilityEdges edges_A1{
      OperandVisibilityAnalysis::OperandNode(B1.node(), sel.node())};
  VisibilityEdges edges_A0 = {
      OperandVisibilityAnalysis::OperandNode(B0.node(), sel.node())};
  std::vector<NodeVisibility> from_1 = {
      {.node = A1.node(), .edges = edges_A1, .sinks = {sel.node()}}};
  auto fold_1 = std::make_unique<NaryFoldingAction>(
      std::move(from_1), A0.node(), edges_A0, /*area_saved=*/1.0);

  // Action 2: Fold A2 into A1, which action 1 has already folded into A0, so
  // action 2 is skipped.
  VisibilityEdges edges_A2 = {
      OperandVisibilityAnalysis::OperandNode(A2.node(), sel.node())};
  std::vector<NodeVisibility> from_2 = {
      {.node = A2.node(), .edges = edges_A2, .sinks = {sel.node()}}};
  auto fold_2 = std::make_unique<NaryFoldingAction>(
      std::move(from_2), A1.node(), edges_A1, /*area_saved=*/1.0);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(1));
  const NaryFoldingAction* performed_folding = fold_1.get();
  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions_to_perform;
  folding_actions_to_perform.push_back(std::move(fold_1));
  folding_actions_to_perform.push_back(std::move(fold_2));
  NodeBackwardDependencyAnalysis nda_backwards;
  XLS_ASSERT_OK(nda_backwards.Attach(f));
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(
          f, visibility_builder, nda_backwards, folding_actions_to_perform),
      IsOkAndHolds(ElementsAre(performed_folding)));
}

TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsHandlesFoldedVisibilityNode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u1 = p->GetBitsType(1);
  BValue outer_sel = fb.Param("outer_sel", u1);
  BValue sel_hi = fb.Param("sel_hi", u1);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);

  // `cmp_lo` is returned directly as a visibility expression via `Concat`.
  // Action 1 folds `x0 -> x1`, accumulating `cmp_lo` onto `x1`.
  // Action 2 folds `cmp_lo -> cmp_other`.
  // Action 3 folds `y0 -> y1`, consuming `cmp_lo` from precomputed vis.
  // Action 4 folds `x1 -> x2`, consuming `cmp_lo` from accumulated vis.
  BValue cmp_lo = fb.Eq(a, b, SourceInfo(), "cmp_lo");
  BValue cmp_other = fb.Eq(a, sel_hi, SourceInfo(), "cmp_other");
  BValue y0 = fb.Xor(a, b, SourceInfo(), "y0");
  BValue y1 = fb.Xor(b, sel_hi, SourceInfo(), "y1");
  BValue x0 = fb.Add(y0, a, SourceInfo(), "x0");
  BValue x1 = fb.Add(y1, b, SourceInfo(), "x1");
  BValue x2 = fb.Add(a, b, SourceInfo(), "x2");
  BValue inner = fb.PrioritySelect(fb.Concat({sel_hi, cmp_lo}), {x0, x1}, x2);
  BValue out = fb.PrioritySelect(outer_sel, {cmp_other}, inner);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(out));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityBuilder * visibility_builder,
                           CreateVisibilityBuilder(f));

  std::vector<std::unique_ptr<NaryFoldingAction>> actions;
  std::vector<const NaryFoldingAction*> expected;
  auto add_fold = [&](Node* from, Node* from_arm, Node* to, Node* to_arm,
                      Node* sink) {
    actions.push_back(std::make_unique<NaryFoldingAction>(
        std::vector<NodeVisibility>{
            {.node = from, .edges = {{from_arm, sink}}, .sinks = {sink}}},
        to, VisibilityEdges{{to_arm, sink}}, /*area_saved=*/1.0));
    expected.push_back(actions.back().get());
  };
  add_fold(x0.node(), x0.node(), x1.node(), x1.node(), inner.node());
  add_fold(cmp_lo.node(), inner.node(), cmp_other.node(), cmp_other.node(),
           out.node());
  add_fold(y0.node(), x0.node(), y1.node(), x1.node(), inner.node());
  add_fold(x1.node(), x1.node(), x2.node(), x2.node(), inner.node());

  NodeBackwardDependencyAnalysis nda_backwards;
  XLS_ASSERT_OK(nda_backwards.Attach(f));
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(1));
  EXPECT_THAT(ResourceSharingPass::PerformFoldingActions(
                  f, visibility_builder, nda_backwards, actions),
              IsOkAndHolds(ElementsAreArray(expected)));
  EXPECT_THAT(f->nodes(), Each(Property(&Node::IsDead, false)));
}

TEST_F(ResourceSharingPassTest, ReplaceOperandsIfChanged_Tests) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue c = fb.Param("c", p->GetBitsType(8));
  BValue add_node = fb.Add(a, b, SourceInfo(), "to_add");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(add_node));
  (void)f;

  EXPECT_EQ(add_node.node()->operand(0), a.node());
  EXPECT_EQ(add_node.node()->operand(1), b.node());

  // Replace operand 1 with `c`, keeping operand 0 as `a`.
  std::vector<Node*> new_operands = {a.node(), c.node()};
  XLS_ASSERT_OK(ReplaceOperandsIfChanged(add_node.node(), new_operands));

  EXPECT_EQ(add_node.node()->operand(0), a.node());
  EXPECT_EQ(add_node.node()->operand(1), c.node());
}

std::unique_ptr<NaryFoldingAction> MakeFoldingAction(
    Node* target_node, absl::Span<Node* const> source_nodes = {}) {
  std::vector<NodeVisibility> sources;
  absl::c_transform(
      source_nodes, std::back_inserter(sources),
      [](Node* source) { return NodeVisibility{.node = source}; });
  return std::make_unique<NaryFoldingAction>(
      std::move(sources), target_node, VisibilityEdges{}, /*area_saved=*/0.0);
}

template <typename T, typename... Args>
std::vector<std::unique_ptr<T>> make_unique_vector(Args&&... args) {
  std::vector<std::unique_ptr<T>> vec;
  vec.reserve(sizeof...(Args));
  (vec.emplace_back(std::forward<Args>(args)), ...);
  return vec;
}

TEST_F(
    ResourceSharingPassTest,
    SortFoldingActionsInDescendingOrderOfTheirAreaSavings_SpecialNodePriority) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  // Construct two Add nodes (special in comparator) and two Sub nodes (normal).
  // ID order: id(add_low) < id(sub_mid) < id(add_high) < id(sub_highest).
  BValue add_low = fb.Add(x, y, SourceInfo(), "add_low");
  BValue sub_mid = fb.Subtract(x, y, SourceInfo(), "sub_mid");
  BValue add_high = fb.Add(x, y, SourceInfo(), "add_high");
  BValue sub_highest = fb.Subtract(x, y, SourceInfo(), "sub_highest");

  // Create helper nodes for intermediate and high delays.
  BValue from_mid = fb.Add(add_low, x, SourceInfo(), "from_mid");
  BValue mul1 = fb.UMul(x, y);
  BValue mul2 = fb.UMul(mul1, y);
  BValue from_high = fb.Add(mul2, x, SourceInfo(), "from_high");

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Tuple(
          {add_low, sub_mid, add_high, sub_highest, from_mid, from_high})));

  // The comparator doesn't care that we specify no source nodes, and this
  // allows us to conveniently express a folding of no delay spread / increase.
  auto make_add_low = [&] { return MakeFoldingAction(add_low.node()); };
  auto make_sub_mid = [&] {
    return MakeFoldingAction(sub_mid.node(), {from_mid.node()});
  };
  auto make_add_high = [&] {
    return MakeFoldingAction(add_high.node(), {from_mid.node()});
  };
  auto make_sub_highest = [&] {
    return MakeFoldingAction(sub_highest.node(), {from_mid.node()});
  };

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  CriticalPathDelayAnalysis delay_analysis(delay_estimator);
  XLS_ASSERT_OK(delay_analysis.Attach(f));

  auto sort_actions = [&]<typename... Folds>(Folds&&... folds) {
    std::vector<std::unique_ptr<NaryFoldingAction>> actions =
        make_unique_vector<NaryFoldingAction>(std::forward<Folds>(folds)...);
    TimingAnalysis ta(actions, delay_analysis);
    SortFoldingActionsInDescendingOrderOfTheirAreaSavings(actions, ta);
    return actions;
  };

  // In the sorting comparator:
  // 1. Special nodes (Add, DynamicBitSlice) are prioritized over normal nodes
  //    when area savings are equal. So both add_low and add_high come before
  //    both sub_mid and sub_highest.
  // 2. For special nodes, delay information is ignored, and we tie-break by
  //    larger node ID, so add_high > add_low despite the add_high fold having
  //    worse delay characteristics.
  // 3. For normal nodes, we tie-break by smaller delay total and smaller ID.
  //    Since both sub_mid and sub_highest have the same delay characteristics,
  //    smaller ID wins, so sub_mid > sub_highest.
  auto expected_targets = ElementsAre(
      Pointee(Property(&NaryFoldingAction::GetTo, Eq(add_high.node()))),
      Pointee(Property(&NaryFoldingAction::GetTo, Eq(add_low.node()))),
      Pointee(Property(&NaryFoldingAction::GetTo, Eq(sub_mid.node()))),
      Pointee(Property(&NaryFoldingAction::GetTo, Eq(sub_highest.node()))));

  // Verify a few input permutations to expose weak comparator hardening bugs.
  EXPECT_THAT(sort_actions(make_add_low(), make_sub_mid(), make_add_high(),
                           make_sub_highest()),
              expected_targets);
  EXPECT_THAT(sort_actions(make_add_low(), make_add_high(), make_sub_mid(),
                           make_sub_highest()),
              expected_targets);
  EXPECT_THAT(sort_actions(make_sub_mid(), make_add_high(), make_add_low(),
                           make_sub_highest()),
              expected_targets);
  EXPECT_THAT(sort_actions(make_sub_highest(), make_sub_mid(), make_add_high(),
                           make_add_low()),
              expected_targets);
}

TEST_F(ResourceSharingPassTest, SortFoldingActionsTieBreaksOnSourceIds) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue s0 = fb.Subtract(x, y, SourceInfo(), "s0");
  BValue s1 = fb.Subtract(x, y, SourceInfo(), "s1");
  BValue s2 = fb.Subtract(x, y, SourceInfo(), "s2");
  BValue to = fb.Subtract(x, y, SourceInfo(), "to");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({s0, s1, s2, to})));

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  CriticalPathDelayAnalysis delay_analysis(delay_estimator);
  XLS_ASSERT_OK(delay_analysis.Attach(f));

  auto sort_actions = [&]<typename... Folds>(Folds&&... folds) {
    std::vector<std::unique_ptr<NaryFoldingAction>> actions =
        make_unique_vector<NaryFoldingAction>(std::forward<Folds>(folds)...);
    TimingAnalysis ta(actions, delay_analysis);
    SortFoldingActionsInDescendingOrderOfTheirAreaSavings(actions, ta);
    return actions;
  };

  auto froms_are = [](auto... nodes) {
    return ElementsAre(Field(&NodeVisibility::node, Eq(nodes))...);
  };
  auto expected = ElementsAre(
      Pointee(Property(&NaryFoldingAction::GetFrom, froms_are(s0.node()))),
      Pointee(Property(&NaryFoldingAction::GetFrom,
                       froms_are(s0.node(), s2.node()))),
      Pointee(Property(&NaryFoldingAction::GetFrom, froms_are(s1.node()))));
  EXPECT_THAT(sort_actions(MakeFoldingAction(to.node(), {s1.node()}),
                           MakeFoldingAction(to.node(), {s0.node(), s2.node()}),
                           MakeFoldingAction(to.node(), {s0.node()})),
              expected);
  EXPECT_THAT(sort_actions(MakeFoldingAction(to.node(), {s0.node(), s2.node()}),
                           MakeFoldingAction(to.node(), {s1.node()}),
                           MakeFoldingAction(to.node(), {s0.node()})),
              expected);
}

TEST_F(ResourceSharingPassTest,
       SelectFoldingActionsAvoidsGroupingIncompatibleEquivalenceMapping) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  BValue x = fb.Param("x", u8);
  BValue y = fb.Param("y", u8);
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue a = fb.Add(x, y, SourceInfo(), "a");
  BValue b = fb.Add(x, y, SourceInfo(), "b");
  BValue c = fb.Add(x, y, SourceInfo(), "c");
  BValue d = fb.Add(x, y, SourceInfo(), "d");
  BValue sel = fb.Select(cond, {a, b, c, d});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibilities,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));

  // All pairs of a, b, c, and d are mutually exclusive.
  absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity = {
      {a.node(), b.node()}, {a.node(), c.node()}, {a.node(), d.node()},
      {b.node(), c.node()}, {b.node(), d.node()}, {c.node(), d.node()}};

  // Folding graph contains all edges to d.
  auto make_folding_graph = [&]() {
    auto make_binary_fold = [&](Node* from, Node* to) {
      absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>> mappings;
      mappings[from] = std::make_unique<IdentityEquivalenceMapping>(from, to);
      return std::make_unique<BinaryFoldingAction>(
          from, to, /*from_edges=*/FoldingAction::VisibilityEdges(),
          /*to_edges=*/FoldingAction::VisibilityEdges(), /*area_saved=*/10.0,
          std::move(mappings));
    };
    std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions;
    foldable_actions.push_back(make_binary_fold(a.node(), d.node()));
    foldable_actions.push_back(make_binary_fold(b.node(), d.node()));
    foldable_actions.push_back(make_binary_fold(c.node(), d.node()));
    return FoldingGraph(f, std::move(foldable_actions));
  };

  OptimizationPassOptions opts{};
  opts.enable_resource_sharing = true;
  opts.force_resource_sharing = true;
  XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));
  OptimizationContext context;

  // Equivalence mapper that only supports mapping up to 2 sources to a dest.
  // An artificial way to test whether invalid nary foldings are avoided.
  NodeEquivalenceMapper mapper;
  mapper.Register([](absl::Span<Node* const> sources, Node* dst)
                      -> absl::StatusOr<std::optional<absl::flat_hash_map<
                          Node*, std::unique_ptr<EquivalenceMapping>>>> {
    if (sources.size() > 2) {
      return std::nullopt;
    }
    return ComputeMappingsSourcesToDest<IdentityEquivalenceMapping>(sources,
                                                                    dst);
  });

  // Confirm with the above restrictive eq mapping, only ab -> d is chosen.
  ResourceSharingPass pass;
  FoldingGraph graph1 = make_folding_graph();
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions1,
      pass.SelectFoldingActionsForGraph(f, &graph1, mutual_exclusivity,
                                        visibilities, mapper, opts, context));
  ASSERT_EQ(actions1.size(), 1);
  EXPECT_EQ(actions1[0]->GetTo(), d.node());
  EXPECT_EQ(actions1[0]->GetNumberOfFroms(), 2);
  EXPECT_THAT(actions1[0]->GetFrom(),
              UnorderedElementsAre(Field(&NodeVisibility::node, a.node()),
                                   Field(&NodeVisibility::node, b.node())));

  // Add the identity equivalence mapping so the full nary folding is allowed.
  mapper.Register<IdentityEquivalenceMapping>();

  // Confirm with the above flexible eq mapping, abc -> d is chosen.
  FoldingGraph graph2 = make_folding_graph();
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions2,
      pass.SelectFoldingActionsForGraph(f, &graph2, mutual_exclusivity,
                                        visibilities, mapper, opts, context));
  ASSERT_EQ(actions2.size(), 1);
  EXPECT_EQ(actions2[0]->GetTo(), d.node());
  EXPECT_EQ(actions2[0]->GetNumberOfFroms(), 3);
  EXPECT_THAT(actions2[0]->GetFrom(),
              UnorderedElementsAre(Field(&NodeVisibility::node, a.node()),
                                   Field(&NodeVisibility::node, b.node()),
                                   Field(&NodeVisibility::node, c.node())));
}

class BitWidthMockAreaEstimator : public AreaEstimator {
 public:
  BitWidthMockAreaEstimator() : AreaEstimator("bit_width_mock") {}

  absl::StatusOr<double> GetOperationAreaInSquareMicrons(
      Node* node) const override {
    return static_cast<double>(node->GetType()->GetFlatBitCount());
  }

  absl::StatusOr<double> GetOneBitRegisterAreaInSquareMicrons() const override {
    return 1.0;
  }
};

TEST_F(ResourceSharingPassTest, SelectSubsetOfFoldsEachInputMuxEstimated) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u64 = p->GetBitsType(64);
  Type* u6 = p->GetBitsType(6);
  BValue x = fb.Param("x", u64);
  BValue sa0 = fb.Param("sa0", u6);
  BValue sa1 = fb.Param("sa1", u6);
  BValue shift0 = fb.Shll(x, sa0, SourceInfo(), "shift0");
  BValue shift1 = fb.Shll(x, sa1, SourceInfo(), "shift1");
  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue sel = fb.Select(cond, {shift0, shift1});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  BitWidthMockAreaEstimator area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * delay_estimator,
                           GetDelayEstimator("unit"));

  // Estimate area for selecting operand 0 (shifted value, 64 bits) vs
  // operand 1 (shift amount, 6 bits).
  XLS_ASSERT_OK_AND_ASSIGN(
      double area_select_value,
      EstimateAreaForSelectingASingleInput(shift1.node(), 0, area_estimator));
  XLS_ASSERT_OK_AND_ASSIGN(
      double area_select_amount,
      EstimateAreaForSelectingASingleInput(shift1.node(), 1, area_estimator));
  EXPECT_DOUBLE_EQ(area_select_value, 64.0);
  EXPECT_DOUBLE_EQ(area_select_amount, 6.0);

  CriticalPathDelayAnalysis critical_path_delay(delay_estimator);
  XLS_ASSERT_OK(critical_path_delay.Attach(f));
  BddQueryEngine bdd_engine;
  XLS_ASSERT_OK(bdd_engine.Populate(f));
  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  BitProvenanceAnalysis bpa;
  XLS_ASSERT_OK(bpa.Populate(f));
  VisibilityEstimator visibility_estimator(&bdd_engine, nda, bpa,
                                           &area_estimator, delay_estimator);

  // The shifted value is the same, so only the 6-bit shift amount needs muxing.
  absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>> mappings;
  mappings[shift0.node()] = std::make_unique<IdentityEquivalenceMapping>(
      shift0.node(), shift1.node());
  BinaryFoldingAction fold(shift0.node(), shift1.node(),
                           /*from_edges=*/FoldingAction::VisibilityEdges(),
                           /*to_edges=*/FoldingAction::VisibilityEdges(),
                           /*area_saved=*/0.0, std::move(mappings));
  std::vector<BinaryFoldingAction*> folds = {&fold};

  XLS_ASSERT_OK_AND_ASSIGN(
      VisibilityEstimator::AreaDelay selector_cost,
      visibility_estimator.GetAreaAndDelayOfVisibilityExpr(
          fold.GetFrom(), fold.GetFromVisibilityEdges(), fold.GetSinks()));
  XLS_ASSERT_OK_AND_ASSIGN(
      double area_shift0,
      area_estimator.GetOperationAreaInSquareMicrons(shift0.node()));
  double expected_area_saved =
      area_shift0 - (area_select_amount + selector_cost.area);

  // When min_area is less or equal to expected area saved, the folding is kept.
  XLS_ASSERT_OK_AND_ASSIGN(
      NaryFoldEstimate estimate_accepted,
      SelectSubsetOfFolds(
          folds, area_estimator, critical_path_delay, &visibility_estimator,
          /*min_area=*/expected_area_saved,
          /*max_delay_spread=*/std::numeric_limits<int64_t>::max(),
          /*max_delay_increase=*/std::numeric_limits<uint64_t>::max(),
          ResourceSharingPass::kDefaultConfig));
  EXPECT_EQ(estimate_accepted.folds.size(), 1);
  EXPECT_DOUBLE_EQ(estimate_accepted.area_saved, expected_area_saved);

  // When min_area exceeds the expected area saved, the folding is filtered out.
  XLS_ASSERT_OK_AND_ASSIGN(
      NaryFoldEstimate estimate_rejected,
      SelectSubsetOfFolds(
          folds, area_estimator, critical_path_delay, &visibility_estimator,
          /*min_area=*/expected_area_saved + 1.0,
          /*max_delay_spread=*/std::numeric_limits<int64_t>::max(),
          /*max_delay_increase=*/std::numeric_limits<uint64_t>::max(),
          ResourceSharingPass::kDefaultConfig));
  EXPECT_TRUE(estimate_rejected.folds.empty());
  EXPECT_DOUBLE_EQ(estimate_rejected.area_saved, 0.0);
}

TEST_F(ResourceSharingPassTest,
       IgnoresComplexIrrelevantConditionsForMutualExclusivity) {
  // Create two shifts to share.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue opcode = fb.Param("opcode", p->GetBitsType(6));
  BValue mode_1 = fb.Param("mode_1", p->GetBitsType(4));
  BValue mode_2 = fb.Param("mode_2", p->GetBitsType(4));
  BValue mode_3 = fb.Param("mode_3", p->GetBitsType(4));
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue shll_1 = fb.Shll(a, b);
  BValue shll_2 = fb.Shll(b, a);

  // Gate usage of the shifts by high BDD complexity xor operations and only one
  // operation on a shared variable `opcode` to exercise pairwise visibility's
  // strength. Then verify only pairwise visibility proves mutual exclusivity.
  BValue sh1_gated =
      fb.Gate(fb.XorReduce(mode_3), fb.Gate(fb.XorReduce(mode_1), shll_1));
  BValue sh2_gated = fb.Gate(fb.XorReduce(mode_2), shll_2);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(
          fb.Select(fb.XorReduce(opcode), /*cases=*/{sh2_gated, sh1_gated})));

  // Verify PairwiseVisibilityAnalysis enables folding the shifts.
  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibilities,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  EXPECT_TRUE(
      visibilities.pairwise.IsMutuallyExclusive(shll_1.node(), shll_2.node()));
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));
  EXPECT_EQ(CountNodesWithWidth(f, Op::kShll, 8), 1);
}

// Verify that sink nodes from one source's folding action are not applied when
// evaluating visibility for another source. Here, mul_c has a second use in
// aux_out, so prematurely stopping visibility traversal at main_out's select
// would corrupt mul_c's visibility and cause a miscompile.
TEST_F(ResourceSharingPassTest, NaryFoldDoesNotApplyOtherSourcesSinks) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(3));
  BValue a = fb.Param("a", p->GetBitsType(2));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue zero = fb.Literal(UBits(0, 2));
  BValue mul_a = fb.UMul(a, a, /*result_width=*/2);
  BValue mul_b = fb.UMul(b, b, /*result_width=*/2);
  BValue mul_c = fb.UMul(c, c, /*result_width=*/2);
  BValue main_out = fb.PrioritySelect(s, {mul_a, mul_b, mul_c}, zero);
  BValue aux_out = fb.PrioritySelect(s, {zero, zero, zero}, mul_c);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Tuple({main_out, aux_out})));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
}

// Verify that when an n-ary fold falls back from single-select binary edges to
// general visibility edges, binary sinks are dropped. Otherwise, traversal
// stops at s1 and misses downstream conditions (e.g. the and-gate selector),
// under-constraining visibility and causing a miscompile.
TEST_F(ResourceSharingPassTest,
       NaryFoldDoesNotPreserveBinarySinksWhenFallingBackToGeneralEdges) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(3));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(3));
  BValue mul_a = fb.UMul(a, a, /*result_width=*/2);
  BValue mul_b = fb.UMul(b, b, /*result_width=*/2);
  BValue mul_c = fb.UMul(c, c, /*result_width=*/2);
  BValue nx = fb.Not(x);
  BValue nx_ext = fb.SignExtend(nx, /*new_bit_count=*/2);
  BValue x_ext = fb.SignExtend(x, /*new_bit_count=*/2);
  BValue s1 = fb.PrioritySelect(s, {mul_a}, mul_c);
  BValue r1 = fb.And(s1, x_ext);
  BValue r2 = fb.And(mul_b, nx_ext);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({r1, r2})));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
}

// Verify that the reverse action constructed in ComputeFoldableActions uses its
// own source's select node as its sink rather than copying the forward
// action's sink.
TEST_F(ResourceSharingPassTest,
       ReverseBinaryFoldingActionUsesItsOwnSourceSelectAsSink) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(2));
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue zero = fb.Literal(UBits(0, 4));
  BValue mul_a = fb.UMul(a, a, /*result_width=*/4);
  BValue mul_b = fb.UMul(b, b, /*result_width=*/4);
  BValue out_1 = fb.PrioritySelect(s, {zero, mul_a}, zero);
  BValue out_2 = fb.PrioritySelect(s, {mul_b, zero}, zero);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({out_1, out_2})));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
}

TEST_F(ResourceSharingPassTest,
       ComputeFoldingGraphIsDeterministicAcrossIrRoundTrip) {
  std::unique_ptr<VerifiedPackage> package = CreatePackage();
  FunctionBuilder fb(TestName(), package.get());
  Type* u1 = package->GetBitsType(1);
  Type* u32 = package->GetBitsType(32);

  static constexpr std::array<std::string_view, 5> kXNames = {"x0", "x1", "x2",
                                                              "x3", "x4"};
  static constexpr std::array<std::string_view, 5> kYNames = {"y0", "y1", "y2",
                                                              "y3", "y4"};
  std::vector<BValue> x;
  std::vector<BValue> y;
  std::vector<BValue> interleaved_terms;
  x.reserve(kXNames.size());
  y.reserve(kYNames.size());
  interleaved_terms.reserve(kXNames.size());
  for (size_t i = 0; i < kXNames.size(); ++i) {
    x.push_back(fb.Param(kXNames[i], u1));
    y.push_back(fb.Param(kYNames[i], u1));
    interleaved_terms.push_back(fb.And(x.back(), y.back()));
  }
  BValue a = fb.Param("a", u32);
  BValue b = fb.Param("b", u32);

  // Build mul_interleaved_* before mul_split_* so they get lower node IDs,
  // while placing sel_split first in the return tuple so IR dumping places
  // mul_split_* earlier in topological order after round-tripping.
  // With 5 pairs of (x_i, y_i), `cond = Or_i(x_i & y_i)` stays within the
  // OperandVisibilityAnalysis edge complexity limit under interleaved BDD
  // variable order (x0, y0, ..., x4, y4) and exceeds it under split order
  // (x0..x4, y0..y4) triggered when `split_cond = Xor(And(x), Or(y))` is
  // evaluated first.
  BValue cond = fb.Or(interleaved_terms);
  BValue mul_interleaved_0 = fb.UMul(a, b, SourceInfo(), "mul_interleaved_0");
  BValue mul_interleaved_1 = fb.UMul(b, a, SourceInfo(), "mul_interleaved_1");
  BValue sel_interleaved =
      fb.Select(cond, {mul_interleaved_1, mul_interleaved_0});

  BValue split_cond = fb.Xor(fb.And(x), fb.Or(y));
  BValue mul_split_0 = fb.UMul(a, a, SourceInfo(), "mul_split_0");
  BValue mul_split_1 = fb.UMul(b, b, SourceInfo(), "mul_split_1");
  BValue sel_split = fb.Select(split_cond, {mul_split_1, mul_split_0});

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Tuple({sel_split, sel_interleaved})));

  using EdgeIdPair = std::pair<int64_t, int64_t>;
  auto get_edge_id_pairs =
      [](FunctionBase* fn) -> absl::StatusOr<std::vector<EdgeIdPair>> {
    OptimizationContext context;
    XLS_ASSIGN_OR_RETURN(
        ResourceSharingPass::FunctionFoldingGraph folding_graph,
        ResourceSharingPass::ComputeFoldingGraph(
            fn, context, [](Node* n) { return n->op() == Op::kUMul; }));
    std::vector<EdgeIdPair> edge_ids;
    for (BinaryFoldingAction* edge : folding_graph.graph->GetEdges()) {
      edge_ids.emplace_back(edge->GetFrom()->id(), edge->GetTo()->id());
    }
    return edge_ids;
  };

  XLS_ASSERT_OK_AND_ASSIGN(std::vector<EdgeIdPair> in_memory_edges,
                           get_edge_id_pairs(f));
  EXPECT_EQ(in_memory_edges.size(), 4);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedPackage> round_tripped_pkg,
                           ParsePackage(package->DumpIr()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * round_tripped_f,
                           round_tripped_pkg->GetFunction(TestName()));
  EXPECT_THAT(get_edge_id_pairs(round_tripped_f),
              IsOkAndHolds(in_memory_edges));
}

TEST_F(ResourceSharingPassTest,
       RejectsFoldingWhenFoldedNodeDependsOnVisibilityEdgeNode) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue zero = fb.Literal(UBits(0, 4));
  BValue mul_a = fb.UMul(a, a, /*result_width=*/4, SourceInfo(), "mul_a");
  BValue sel_a = fb.PrioritySelect(s, {mul_a}, zero);
  // mul_b depends on sel_a (mul_a's visibility edge node), even though mul_a
  // and mul_b are only visible under mutually exclusive values of `s`.
  BValue mul_b = fb.UMul(sel_a, b, /*result_width=*/4, SourceInfo(), "mul_b");
  BValue sel_b = fb.PrioritySelect(s, {zero}, mul_b);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({sel_a, sel_b})));

  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibilities,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  ASSERT_TRUE(visibilities.single_select.IsMutuallyExclusive(mul_a.node(),
                                                             mul_b.node()));

  // Check both directions to exercise dependency analysis.
  EXPECT_THAT(ResourceSharingPass::GetFoldableActionForMutuallyExclusiveNodes(
                  mul_a.node(), mul_b.node(), visibilities,
                  ResourceSharingPass::kDefaultConfig.max_edges_to_handle),
              IsOkAndHolds(IsNull()));
  EXPECT_THAT(ResourceSharingPass::GetFoldableActionForMutuallyExclusiveNodes(
                  mul_b.node(), mul_a.node(), visibilities,
                  ResourceSharingPass::kDefaultConfig.max_edges_to_handle),
              IsOkAndHolds(IsNull()));
  absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity = {
      {mul_a.node(), mul_b.node()}};
  EXPECT_THAT(
      ResourceSharingPass::ComputeFoldableActions(
          f, mutual_exclusivity, visibilities, [](Node*) { return true; },
          ResourceSharingPass::kDefaultConfig),
      IsOkAndHolds(IsEmpty()));
}

absl::StatusOr<CompositionPart> DecomposeFirstPart(Node* node, Op op,
                                                   int64_t composition_id = 0) {
  XLS_ASSIGN_OR_RETURN(std::vector<CompositionPart> parts,
                       DecomposeParts(node, op, composition_id));
  XLS_RET_CHECK(!parts.empty());
  return std::move(parts.front());
}

absl::StatusOr<ResourceSharingPass::NodeToMappings> MakeMappings(
    absl::Span<const NodeVisibility> froms, const NodeVisibility& to) {
  std::vector<Node*> srcs;
  srcs.reserve(froms.size());
  for (const NodeVisibility& from : froms) {
    srcs.push_back(from.GetNodeOrPart());
  }
  XLS_ASSIGN_OR_RETURN(
      std::optional<ResourceSharingPass::NodeToMappings> mappings,
      GetNodeEquivalenceMapper().ComputeMappings(srcs, to.GetNodeOrPart()));
  if (!mappings.has_value()) {
    return absl::InvalidArgumentError("No equivalence mapping for fold");
  }
  return std::move(*mappings);
}

absl::StatusOr<std::unique_ptr<BinaryFoldingAction>> MakeBinaryFold(
    const NodeVisibility& from, const NodeVisibility& to) {
  XLS_ASSIGN_OR_RETURN(ResourceSharingPass::NodeToMappings mappings,
                       MakeMappings({from}, to));
  XLS_RET_CHECK(from.sinks == to.sinks);
  return std::make_unique<BinaryFoldingAction>(
      from.node, to.node, from.edges, to.edges,
      /*area_saved=*/0.0, std::move(mappings), std::move(to.sinks),
      from.composition, to.composition);
}

struct NaryFoldSpec {
  std::vector<NodeVisibility> froms;
  NodeVisibility to;
  double area_saved = 0.0;
};

absl::StatusOr<std::unique_ptr<NaryFoldingAction>> MakeNaryFold(
    const NaryFoldSpec& spec) {
  XLS_ASSIGN_OR_RETURN(ResourceSharingPass::NodeToMappings mappings,
                       MakeMappings(spec.froms, spec.to));
  std::vector<NodeVisibility> froms = spec.froms;
  return std::make_unique<NaryFoldingAction>(
      std::move(froms), spec.to.node, spec.to.edges, spec.area_saved,
      std::move(mappings), spec.to.composition);
}

absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>> MakeNaryFolds(
    absl::Span<const NaryFoldSpec> specs) {
  std::vector<std::unique_ptr<NaryFoldingAction>> actions;
  actions.reserve(specs.size());
  for (const NaryFoldSpec& spec : specs) {
    XLS_ASSIGN_OR_RETURN(actions.emplace_back(), MakeNaryFold(spec));
  }
  return actions;
}

testing::Matcher<const std::unique_ptr<NaryFoldingAction>&> FoldMatches(
    const NaryFoldSpec& spec) {
  std::vector<testing::Matcher<NodeVisibility>> from_matchers;
  from_matchers.reserve(spec.froms.size());
  for (const NodeVisibility& from : spec.froms) {
    from_matchers.push_back(
        AllOf(Field(&NodeVisibility::node, Eq(from.node)),
              Field(&NodeVisibility::composition, Eq(from.composition))));
  }
  return Pointee(AllOf(
      Property(&NaryFoldingAction::GetFrom, ElementsAreArray(from_matchers)),
      Property(&NaryFoldingAction::GetTo, Eq(spec.to.node)),
      Property(&NaryFoldingAction::to_composition, Eq(spec.to.composition))));
}

testing::Matcher<const std::vector<std::unique_ptr<NaryFoldingAction>>&>
FoldsMatch(absl::Span<const NaryFoldSpec> specs) {
  std::vector<testing::Matcher<const std::unique_ptr<NaryFoldingAction>&>>
      matchers;
  matchers.reserve(specs.size());
  for (const NaryFoldSpec& spec : specs) {
    matchers.push_back(FoldMatches(spec));
  }
  return ElementsAreArray(matchers);
}

absl::StatusOr<std::pair<std::vector<std::unique_ptr<NaryFoldingAction>>, bool>>
LegalizeFolds(absl::Span<const NaryFoldSpec> specs,
              const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
                  mutual_exclusivity,
              const NodeBackwardDependencyAnalysis& nda_backwards,
              const ResourceSharingPass::VisibilityAnalyses& visibility,
              const AreaEstimator* area_estimator = nullptr) {
  XLS_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<NaryFoldingAction>> actions,
                       MakeNaryFolds(specs));
  if (area_estimator != nullptr) {
    return ResourceSharingPass::LegalizeSequenceOfFolding(
        actions, mutual_exclusivity, nda_backwards, *area_estimator,
        ResourceSharingPass::kDefaultConfig, visibility);
  }
  return ResourceSharingPass::LegalizeSequenceOfFolding(
      actions, mutual_exclusivity, nda_backwards, std::nullopt,
      ResourceSharingPass::kDefaultConfig, visibility);
}

// Scales `UMul`/`SMul` area by `4 * lhs_width * rhs_width` (matching
// `width * width` for full-width products) so a 4-way decomposition preserves
// multiplier area while exposing adder-tree overhead and operand widening.
class MulWeightedMockAreaEstimator : public AreaEstimator {
 public:
  MulWeightedMockAreaEstimator() : AreaEstimator("mul_weighted_mock") {}

  absl::StatusOr<double> GetOperationAreaInSquareMicrons(
      Node* node) const override {
    if (node->OpIn({Op::kParam, Op::kLiteral, Op::kBitSlice, Op::kConcat,
                    Op::kZeroExt, Op::kSignExt})) {
      return 0.0;
    }
    if (node->OpIn({Op::kUMul, Op::kSMul})) {
      int64_t lhs_width = node->operand(0)->GetType()->GetFlatBitCount();
      int64_t rhs_width = node->operand(1)->GetType()->GetFlatBitCount();
      return static_cast<double>(4 * lhs_width * rhs_width);
    }
    return static_cast<double>(node->GetType()->GetFlatBitCount());
  }

  absl::StatusOr<double> GetOneBitRegisterAreaInSquareMicrons() const override {
    return 1.0;
  }
};

// Builds a `FoldingGraph` from `{from, to}` pairs and runs
// `SelectFoldingActionsForGraph` using `area_estimator`.
absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>>
SelectGraphFolds(
    FunctionBase* f,
    absl::Span<const std::pair<NodeVisibility, NodeVisibility>> edges,
    const absl::btree_set<ResourceSharingPass::MutuallyExclPair>&
        mutual_exclusivity,
    const ResourceSharingPass::VisibilityAnalyses& visibility,
    const AreaEstimator& area_estimator,
    const ResourceSharingPass& pass = ResourceSharingPass()) {
  std::vector<std::unique_ptr<BinaryFoldingAction>> folds;
  folds.reserve(edges.size());
  for (const auto& [from, to] : edges) {
    XLS_ASSIGN_OR_RETURN(folds.emplace_back(), MakeBinaryFold(from, to));
  }
  FoldingGraph graph(f, std::move(folds));

  XLS_ASSIGN_OR_RETURN(const DelayEstimator* delay_estimator,
                       GetDelayEstimator("unit"));
  OptimizationPassOptions opts;
  opts.enable_resource_sharing = true;
  opts.area_estimator = &area_estimator;
  opts.delay_estimator = delay_estimator;
  OptimizationContext context;
  return pass.SelectFoldingActionsForGraph(
      f, &graph, mutual_exclusivity, visibility, GetNodeEquivalenceMapper(),
      opts, context);
}

TEST_F(ResourceSharingPassTest,
       SelectAllFoldingActionsBatchesAndRanksCompetingCandidates) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue x = fb.Param("x", u8);
  BValue y = fb.Param("y", u8);
  BValue a = fb.Param("a", u8);
  BValue b = fb.Param("b", u8);

  // `s0` has lowest ID and conflicts with `s1` and `s2`. This creates competing
  // batches `{s0}` and `{s1, s2}` targeting `dst`.
  BValue s0 = fb.UMul(x, y, /*result_width=*/16, SourceInfo(), "s0");
  BValue s1 = fb.UMul(a, b, /*result_width=*/16, SourceInfo(), "s1");
  BValue s2 = fb.UMul(a, b, /*result_width=*/16, SourceInfo(), "s2");
  BValue dst = fb.UMul(x, y, /*result_width=*/16, SourceInfo(), "dst");
  BValue arm1 = fb.Add(s0, s1);
  BValue arm2 = fb.Add(s0, s2);
  BValue sel = fb.Select(cond, {dst, arm1, arm2, fb.Literal(UBits(0, 16))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibility,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));

  auto vis = [&](Node* node, VisibilityEdges edges) {
    return NodeVisibility{
        .node = node, .edges = std::move(edges), .sinks = {sel.node()}};
  };
  NodeVisibility s0_vis =
      vis(s0.node(), {{arm1.node(), sel.node()}, {arm2.node(), sel.node()}});
  NodeVisibility s1_vis = vis(s1.node(), {{arm1.node(), sel.node()}});
  NodeVisibility s2_vis = vis(s2.node(), {{arm2.node(), sel.node()}});
  NodeVisibility dst_vis = vis(dst.node(), {{dst.node(), sel.node()}});
  absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity = {
      {s0.node(), dst.node()},
      {s1.node(), dst.node()},
      {s2.node(), dst.node()},
      {s1.node(), s2.node()},
  };
  std::vector<std::pair<NodeVisibility, NodeVisibility>> edges = {
      {s0_vis, dst_vis}, {s1_vis, dst_vis}, {s2_vis, dst_vis}};
  ResourceSharingPass always_pass(
      ResourceSharingPass::ProfitabilityGuard::kAlways);

  // Positive savings: batch 1 (`{s1, s2}`) beats greedy batch 0 (`{s0}`).
  MulWeightedMockAreaEstimator mul_weighted_area;
  EXPECT_THAT(SelectGraphFolds(f, edges, mutual_exclusivity, visibility,
                               mul_weighted_area, always_pass),
              IsOkAndHolds(FoldsMatch({{{s1_vis, s2_vis}, dst_vis}})));

  // Negative savings: still folds despite negative area estimates, preferring
  // the smaller area regression `{s0}` over `{s1, s2}`.
  XLS_ASSERT_OK_AND_ASSIGN(const AreaEstimator* unit_area,
                           GetAreaEstimator("unit"));
  EXPECT_THAT(SelectGraphFolds(f, edges, mutual_exclusivity, visibility,
                               *unit_area, always_pass),
              IsOkAndHolds(FoldsMatch({{{s0_vis}, dst_vis}})));
}

// 4-way `select` setup with three large multiplies and `num_small` small
// multiplies (with one input not-ed to cause `delay_increase = 1` on unit delay
// estimation if folding with a large multiply):
// Bill of materials:
//   big_a, big_b = umul(a_i: u4, b_i: u4) -> u8
//   big_c        = mul(a2: u4, b2: u4) -> u8 (configurable as an umul OR smul)
//   small[0..n-1] = umul(not(x_i: u2), y_i: u2) -> u4
//   ret = sel(cond: u2, {big_a, big_b, zext(sum(small), 8), big_c})
//   a_parts, b_parts, c_parts are 4-way decompositions of big_a, big_b, big_c.
//   alt_a_part is a part from a distinct decomposition instance of big_a.
struct DecomposedMulSetup {
  // Default minimum area savings to consider a fold when not using the "always
  // fold" prof guard heuristic.
  static constexpr double kMinAreaSavings = 1.0;

  Function* f = nullptr;
  ResourceSharingPass::VisibilityAnalyses visibility;
  absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity;
  NodeVisibility big_a;
  NodeVisibility big_b;
  NodeVisibility big_c;
  std::vector<NodeVisibility> a_parts;
  // Part from an independent ComputeDecompositions(big_a) call in a distinct
  // decomposition FunctionBase. Helps check if we identify conflicting decomps.
  NodeVisibility alt_a_part;
  std::vector<NodeVisibility> b_parts;
  std::vector<NodeVisibility> c_parts;
  std::vector<NodeVisibility> small;

  absl::StatusOr<
      std::pair<std::vector<std::unique_ptr<NaryFoldingAction>>, bool>>
  Legalize(absl::Span<const NaryFoldSpec> specs,
           const AreaEstimator* area_estimator = nullptr) const {
    return LegalizeFolds(specs, mutual_exclusivity, *visibility.nda_backwards,
                         visibility, area_estimator);
  }

  absl::StatusOr<
      std::pair<std::vector<std::unique_ptr<NaryFoldingAction>>, bool>>
  LegalizeBinary(
      absl::Span<const std::pair<NodeVisibility, NodeVisibility>> edge_specs,
      const AreaEstimator& area_estimator) const {
    std::vector<std::unique_ptr<BinaryFoldingAction>> owned_edges;
    std::vector<BinaryFoldingAction*> edges;
    owned_edges.reserve(edge_specs.size());
    edges.reserve(edge_specs.size());
    for (const auto& [from, to] : edge_specs) {
      XLS_ASSIGN_OR_RETURN(owned_edges.emplace_back(),
                           MakeBinaryFold(from, to));
      edges.push_back(owned_edges.back().get());
    }
    return ResourceSharingPass::LegalizeBinaryFoldingActions(
        f, edges, mutual_exclusivity, visibility, GetNodeEquivalenceMapper(),
        area_estimator);
  }

  absl::StatusOr<std::vector<std::unique_ptr<NaryFoldingAction>>> SelectFolds(
      absl::Span<const std::pair<NodeVisibility, NodeVisibility>> edges,
      const ResourceSharingPass& pass = ResourceSharingPass(
          ResourceSharingPass::ProfitabilityGuard::kInDegree,
          kMinAreaSavings)) const {
    MulWeightedMockAreaEstimator area_estimator;
    return SelectGraphFolds(f, edges, mutual_exclusivity, visibility,
                            area_estimator, pass);
  }

  static absl::StatusOr<DecomposedMulSetup> Create(Package* p,
                                                   std::string_view fn_name,
                                                   int num_small = 5,
                                                   Op big_c_op = Op::kUMul) {
    if (num_small <= 0) {
      return absl::InvalidArgumentError("num_small must be positive");
    }
    XLS_RET_CHECK(big_c_op == Op::kUMul || big_c_op == Op::kSMul);
    FunctionBuilder fb(fn_name, p);
    Type* u2 = p->GetBitsType(2);
    Type* u4 = p->GetBitsType(4);
    BValue cond = fb.Param("cond", u2);
    BValue big_a = fb.UMul(fb.Param("a0", u4), fb.Param("b0", u4),
                           /*result_width=*/8, SourceInfo(), "big_a");
    BValue big_b = fb.UMul(fb.Param("a1", u4), fb.Param("b1", u4),
                           /*result_width=*/8, SourceInfo(), "big_b");

    // Invert one operand on each small multiply so unit delay is 2 (vs. 1 for
    // large multiplies), producing `delay_increase = 1` per fold.
    std::vector<Node*> small_nodes;
    small_nodes.reserve(num_small);
    BValue sum_small;
    for (int i = 0; i < num_small; ++i) {
      BValue m =
          fb.UMul(fb.Not(fb.Param("x" + std::to_string(i), u2)),
                  fb.Param("y" + std::to_string(i), u2),
                  /*result_width=*/4, SourceInfo(), "sm" + std::to_string(i));
      small_nodes.push_back(m.node());
      sum_small = i == 0 ? m : fb.Add(sum_small, m);
    }
    BValue sum_ext = fb.ZeroExtend(sum_small, /*new_bit_count=*/8);

    // Built after `small` so `c_parts` sort after `small` by node ID.
    BValue big_c = big_c_op == Op::kSMul
                       ? fb.SMul(fb.Param("a2", u4), fb.Param("b2", u4),
                                 /*result_width=*/8, SourceInfo(), "big_c")
                       : fb.UMul(fb.Param("a2", u4), fb.Param("b2", u4),
                                 /*result_width=*/8, SourceInfo(), "big_c");
    BValue sel = fb.Select(cond, {big_a, big_b, sum_ext, big_c});
    XLS_ASSIGN_OR_RETURN(Function * f, fb.BuildWithReturnValue(sel));
    XLS_ASSIGN_OR_RETURN(ResourceSharingPass::VisibilityAnalyses visibility,
                         ResourceSharingPass::VisibilityAnalyses::Create(
                             f, ResourceSharingPass::kDefaultConfig));

    auto vis = [&](Node* node, Node* arm,
                   std::optional<CompositionPart> comp = std::nullopt) {
      return NodeVisibility{.node = node,
                            .edges = {{arm, sel.node()}},
                            .sinks = {sel.node()},
                            .composition = std::move(comp)};
    };
    auto build_parts =
        [&](Node* big,
            Op op = Op::kUMul) -> absl::StatusOr<std::vector<NodeVisibility>> {
      XLS_ASSIGN_OR_RETURN(std::vector<CompositionPart> raw_parts,
                           DecomposeParts(big, op));
      if (raw_parts.size() != 4) {
        return absl::FailedPreconditionError(
            "Expected 4 multiply decomposition parts");
      }
      std::vector<NodeVisibility> parts;
      parts.reserve(raw_parts.size());
      for (CompositionPart& part : raw_parts) {
        parts.push_back(vis(big, big, std::move(part)));
      }
      return parts;
    };
    XLS_ASSIGN_OR_RETURN(std::vector<NodeVisibility> a_parts,
                         build_parts(big_a.node()));
    XLS_ASSIGN_OR_RETURN(
        CompositionPart alt_comp,
        DecomposeFirstPart(big_a.node(), Op::kUMul, /*composition_id=*/1));
    if (a_parts[0].composition->part->function_base() ==
        alt_comp.part->function_base()) {
      return absl::InternalError(
          "Expected distinct decomposition FunctionBase across calls");
    }
    XLS_ASSIGN_OR_RETURN(std::vector<NodeVisibility> b_parts,
                         build_parts(big_b.node()));
    XLS_ASSIGN_OR_RETURN(std::vector<NodeVisibility> c_parts,
                         build_parts(big_c.node(), big_c_op));

    absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity =
        {
            {big_a.node(), big_b.node()},
            {big_a.node(), big_c.node()},
            {big_b.node(), big_c.node()},
    };
    std::vector<NodeVisibility> small;
    small.reserve(small_nodes.size());
    for (Node* m : small_nodes) {
      small.push_back(vis(m, sum_ext.node()));
      mutual_exclusivity.insert({m, big_a.node()});
      mutual_exclusivity.insert({m, big_b.node()});
      mutual_exclusivity.insert({m, big_c.node()});
    }
    return DecomposedMulSetup{
        .f = f,
        .visibility = std::move(visibility),
        .mutual_exclusivity = std::move(mutual_exclusivity),
        .big_a = vis(big_a.node(), big_a.node()),
        .big_b = vis(big_b.node(), big_b.node()),
        .big_c = vis(big_c.node(), big_c.node()),
        .a_parts = std::move(a_parts),
        .alt_a_part = vis(big_a.node(), big_a.node(), std::move(alt_comp)),
        .b_parts = std::move(b_parts),
        .c_parts = std::move(c_parts),
        .small = std::move(small),
    };
  }
};

// Skipping conflicting actions (targeting an already decomposed destination or
// decomposing an already folded source) neither decomposes the skipped source,
// leaks precomputed visibility nodes, nor pollutes accumulated visibility.
TEST_F(
    ResourceSharingPassTest,
    PerformFoldingActionsSkipsConflictingActionsWithoutCorruptingVisibility) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2));
  XLS_ASSERT_OK_AND_ASSIGN(CompositionPart sm0_comp,
                           DecomposeFirstPart(tc.small[0].node, Op::kUMul));
  NodeVisibility sm0_part = tc.small[0];
  sm0_part.composition = std::move(sm0_comp);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions,
      MakeNaryFolds({
          // Runs: decomposes `big_a` and folds `small[0]` into `a_parts[0]`.
          {{tc.small[0]}, tc.a_parts[0]},
          // Skipped: `big_a` was already decomposed. Uses arm `big_b` solely
          // here so skipped visibility expressions must be cleaned up.
          {{tc.big_b}, tc.big_a},
          // Skipped: `small[0]` was already folded; must neither decompose
          // `small[0]` nor pollute `c_parts[0]`'s visibility for the next
          // action.
          {{sm0_part}, tc.c_parts[0]},
          // Runs: decomposes `big_c` and folds `c_parts[0]` into `small[1]`
          // (same arm as `small[0]`) with uncorrupted visibility.
          {{tc.c_parts[0]}, tc.small[1]},
      }));

  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility, actions),
      IsOkAndHolds(ElementsAre(actions[0].get(), actions[3].get())));
  // 9 muls: `big_b` (u8), 4 decomposed `big_a` parts (u4), 3 unshared `big_c`
  // parts (u4), shared `small[1]` (u4).
  EXPECT_EQ(NumberOfMultiplications(tc.f), 9);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 8), 1);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 4), 8);
  EXPECT_THAT(tc.f->nodes(), Each(Property(&Node::IsDead, false)));
}

TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsDecomposesPreviouslyFoldedDestination) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions,
      MakeNaryFolds({
          {{tc.big_b}, tc.big_a},
          {{tc.small[0]}, tc.a_parts[0]},
      }));

  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility, actions),
      IsOkAndHolds(ElementsAre(actions[0].get(), actions[1].get())));
  // big_b folds into big_a, then big_a decomposes into 4 quarter umuls sharing
  // one slot with small[0], leaving 4 + small[1] + big_c = 6 muls.
  EXPECT_EQ(NumberOfMultiplications(tc.f), 6);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 8), 1);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 4), 5);
  EXPECT_THAT(tc.f->nodes(), Each(Property(&Node::IsDead, false)));
}

TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsDecomposesPreviouslyFoldedDestinationAsSource) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/1,
                                 Op::kSMul));
  // Promote `big_a` to smul so the follow-up source decomposition also covers
  // replacement resolution and visibility transfer across a promoted target.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NaryFoldingAction> promote_action,
                           MakeNaryFold({{tc.big_c}, tc.big_a}));
  Node* promoted_dst = promote_action->mappings().at(tc.big_a.node)->dst();
  ASSERT_NE(promoted_dst, tc.big_a.node);

  XLS_ASSERT_OK_AND_ASSIGN(CompositionPart promoted_part_comp,
                           DecomposeFirstPart(promoted_dst, Op::kUMul));
  NodeVisibility promoted_part = tc.big_a;
  promoted_part.composition = std::move(promoted_part_comp);
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NaryFoldingAction> decomp_action,
                           MakeNaryFold({{promoted_part}, tc.big_b}));

  std::vector<std::unique_ptr<NaryFoldingAction>> actions =
      make_unique_vector<NaryFoldingAction>(std::move(promote_action),
                                            std::move(decomp_action));

  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility, actions),
      IsOkAndHolds(ElementsAre(actions[0].get(), actions[1].get())));
  // `big_b` (u8, shared with the u6 part), 3 remaining parts, and `small[0]`.
  EXPECT_EQ(NumberOfMultiplications(tc.f), 5);
  EXPECT_EQ(NumberOfNodes(tc.f, {Op::kSMul}), 0);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 8), 1);
  EXPECT_THAT(tc.f->nodes(), Each(Property(&Node::IsDead, false)));
}

TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsRejectsIncompatibleDecompositionAfterPromotion) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2,
                                 Op::kSMul));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions,
      MakeNaryFolds({
          {{tc.big_c}, tc.big_a},
          // After folding big_a, it is promoted to smul, so we cannot decompose
          // it to satisfy this next fold:
          {{tc.small[0]}, tc.a_parts[0]},
      }));
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility, actions),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("does not match")));
}

// PerformFoldingActions returns an error if separate actions attempt different
// decompositions of the same node (either on the destination or source side).
TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsErrorsOnConflictingDecompositionsAcrossActions) {
  for (bool conflict_on_dest : {true, false}) {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                             DecomposedMulSetup::Create(p.get(), TestName()));
    NaryFoldSpec conflicting = conflict_on_dest
                                   ? NaryFoldSpec{{tc.small[1]}, tc.alt_a_part}
                                   : NaryFoldSpec{{tc.alt_a_part}, tc.small[1]};
    XLS_ASSERT_OK_AND_ASSIGN(
        std::vector<std::unique_ptr<NaryFoldingAction>> actions,
        MakeNaryFolds(
            {{{tc.small[0]}, tc.a_parts[0]}, std::move(conflicting)}));

    EXPECT_THAT(
        ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility,
                                                   actions),
        StatusIs(absl::StatusCode::kInternal, HasSubstr("already decomposed")));
  }
}

// Transformation supports mixed `from`-side and `to`-side decompositions
// without mutating the input NaryFoldingAction.
TEST_F(ResourceSharingPassTest,
       PerformFoldingActionsRealizesFromAndToDecompositionsWithoutMutating) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(2));
  BValue a = fb.Param("a", p->GetBitsType(2));
  BValue b = fb.Param("b", p->GetBitsType(2));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue from_mul4 = fb.UMul(a, b, /*result_width=*/4);
  BValue from_smul2 = fb.SMul(c, c, /*result_width=*/2);
  BValue to_mul4 = fb.UMul(b, a, /*result_width=*/4);
  BValue case1 = fb.ZeroExtend(from_smul2, 4);
  BValue out = fb.PrioritySelect(sel, {from_mul4, case1}, to_mul4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(out));
  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibility,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));

  XLS_ASSERT_OK_AND_ASSIGN(CompositionPart from_comp,
                           DecomposeFirstPart(from_mul4.node(), Op::kUMul));
  XLS_ASSERT_OK_AND_ASSIGN(CompositionPart to_comp,
                           DecomposeFirstPart(to_mul4.node(), Op::kUMul));

  Node* orig_from_mul = from_mul4.node();
  Node* orig_from_smul = from_smul2.node();
  Node* orig_to_mul = to_mul4.node();
  NaryFoldSpec spec{
      .froms = {{.node = orig_from_mul,
                 .edges = {{orig_from_mul, out.node()}},
                 .sinks = {out.node()},
                 .composition = from_comp},
                {.node = orig_from_smul,
                 .edges = {{case1.node(), out.node()}},
                 .sinks = {out.node()}}},
      .to = {.node = orig_to_mul,
             .edges = {{orig_to_mul, out.node()}},
             .sinks = {out.node()},
             .composition = to_comp},
      .area_saved = 10.0,
  };
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions,
      MakeNaryFolds({spec}));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(
      ResourceSharingPass::PerformFoldingActions(f, visibility, actions),
      IsOkAndHolds(ElementsAre(actions[0].get())));
  // 7 muls: 6 unshared u2 parts (3 from each decomposition) + 1 shared s2 smul.
  EXPECT_EQ(NumberOfMultiplications(f), 7);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 2), 6);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kSMul, 2), 1);
  EXPECT_THAT(f->nodes(), Each(Property(&Node::IsDead, false)));

  // Expect that the nary fold points to original nodes.
  EXPECT_THAT(actions, FoldsMatch({spec}));
  EXPECT_THAT(
      actions[0]->mappings(),
      UnorderedElementsAre(Pair(from_comp.part, _), Pair(orig_from_smul, _),
                           Pair(to_comp.part, _)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeAllowsMultiplePartFoldingsBetweenSameDecomposedNodes) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));

  // Creates entry for folding with adders in adder tree of decomposed muls:
  auto set_part = [](const NodeVisibility& base, Node* part) {
    NodeVisibility nv = base;
    nv.composition->part = part;
    return nv;
  };
  Node* a_final_add = tc.a_parts[0].composition->mapping->dst();
  Node* b_final_add = tc.b_parts[0].composition->mapping->dst();
  ASSERT_EQ(a_final_add->op(), Op::kAdd);
  ASSERT_EQ(a_final_add->operand(0)->op(), Op::kAdd);
  NodeVisibility a_add0 = set_part(tc.a_parts[0], a_final_add->operand(0));
  NodeVisibility a_add1 = set_part(tc.a_parts[0], a_final_add);
  NodeVisibility b_add0 = set_part(tc.b_parts[0], b_final_add->operand(0));
  NodeVisibility b_add1 = set_part(tc.b_parts[0], b_final_add);

  // Dependent intra decomposition parts form a cycle; one fold must be dropped.
  EXPECT_THAT(tc.Legalize({{{a_add0}, b_add1}, {{b_add0}, a_add1}}),
              IsOkAndHolds(Pair(FoldsMatch({{{a_add0}, b_add1}}), true)));

  // Distinct, parallel parts from the same decomposed nodes can all fold,
  // including later adders (add1) folded before earlier adders (add0).
  std::vector<NaryFoldSpec> valid_folds = {
      {{tc.a_parts[0]}, tc.b_parts[0]},
      {{tc.a_parts[1], tc.b_parts[1]}, tc.small[0]},
      {{a_add1}, b_add1},
      {{a_add0}, b_add0},
  };
  XLS_ASSERT_OK_AND_ASSIGN((auto [legalized, modified]),
                           tc.Legalize(valid_folds));
  EXPECT_FALSE(modified);
  EXPECT_THAT(legalized, FoldsMatch(valid_folds));
  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility,
                                                         legalized),
              IsOkAndHolds(SizeIs(4)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeRemovesFoldingsTargetingSameDecomposedPart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));
  EXPECT_THAT(
      tc.Legalize({{{tc.small[0]}, tc.a_parts[0]},
                   {{tc.small[1]}, tc.a_parts[0]},
                   {{tc.small[2]}, tc.a_parts[0]}}),
      IsOkAndHolds(Pair(FoldsMatch({{{tc.small[0]}, tc.a_parts[0]}}), true)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeDropsDuplicateDecomposedSourcePartAndDeductsPartArea) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2,
                                 Op::kSMul));

  // Dropping only the conflicting source part from an n-ary fold keeps
  // `c_parts[0]` and deducts the part width (4.0), not `big_a`'s width (8.0).
  BitWidthMockAreaEstimator area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN((auto [legalized, modified]),
                           tc.Legalize(
                               {
                                   {{tc.a_parts[0]}, tc.small[0]},
                                   {{tc.a_parts[0], tc.c_parts[0]},
                                    tc.b_parts[0],
                                    /*area_saved=*/20.0},
                               },
                               &area_estimator));
  EXPECT_TRUE(modified);
  EXPECT_THAT(
      legalized,
      ElementsAre(
          FoldMatches({{tc.a_parts[0]}, tc.small[0]}),
          AllOf(
              FoldMatches({{tc.c_parts[0]}, tc.b_parts[0]}),
              Pointee(Property(&NaryFoldingAction::area_saved, DoubleEq(16.0))),
              Pointee(Property(&NaryFoldingAction::mappings,
                               UnorderedElementsAre(
                                   Pair(tc.c_parts[0].GetNodeOrPart(), _),
                                   Pair(tc.b_parts[0].GetNodeOrPart(), _)))))));
  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility,
                                                         legalized),
              IsOkAndHolds(SizeIs(2)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeDropsFoldWithIncompatibleCompositionOnSameNode) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2,
                                 Op::kSMul));

  // Folding into `a_parts[0]` rejects undecomposed/alternate destinations and
  // an undecomposed source on `big_a`.
  EXPECT_THAT(
      tc.Legalize({
          {{tc.small[0]}, tc.a_parts[0]},
          {{tc.small[1]}, tc.big_a},
          {{tc.c_parts[0]}, tc.alt_a_part},
          {{tc.big_a}, tc.big_b},
      }),
      IsOkAndHolds(Pair(FoldsMatch({{{tc.small[0]}, tc.a_parts[0]}}), true)));

  // Folding from `a_parts[0]` rejects undecomposed/alternate sources and an
  // undecomposed destination on `big_a`.
  EXPECT_THAT(
      tc.Legalize({
          {{tc.a_parts[0]}, tc.small[0]},
          {{tc.big_a}, tc.big_b},
          {{tc.alt_a_part}, tc.small[1]},
          {{tc.c_parts[0]}, tc.big_a},
      }),
      IsOkAndHolds(Pair(FoldsMatch({{{tc.a_parts[0]}, tc.small[0]}}), true)));

  // Folding undecomposed `big_a` into `big_b` rejects decomposing `big_a` or
  // decomposing `big_b` on the source side (even after a destination-side
  // decomposition), while allowing destination-side decomposition of `big_b`.
  EXPECT_THAT(tc.Legalize({
                  {{tc.big_a}, tc.big_b},
                  {{tc.a_parts[0]}, tc.small[0]},
                  {{tc.b_parts[0]}, tc.small[0]},
                  {{tc.small[0]}, tc.b_parts[0]},
                  {{tc.b_parts[1]}, tc.small[1]},
              }),
              IsOkAndHolds(Pair(FoldsMatch({{{tc.big_a}, tc.big_b},
                                            {{tc.small[0]}, tc.b_parts[0]}}),
                                true)));

  // Decomposing a destination after it is folded away as a source is rejected.
  EXPECT_THAT(
      tc.Legalize({
          {{tc.big_a}, tc.big_b},
          {{tc.big_b}, tc.big_c},
          {{tc.small[0]}, tc.b_parts[0]},
      }),
      IsOkAndHolds(Pair(
          FoldsMatch({{{tc.big_a}, tc.big_b}, {{tc.big_b}, tc.big_c}}), true)));

  // Folding a decomposed part (`b_parts[0]`) into `big_a` should not prevent
  // decomposing `big_a` for the subsequent fold.
  EXPECT_THAT(tc.Legalize({{{tc.b_parts[0]}, tc.big_a},
                           {{tc.small[0]}, tc.a_parts[0]}}),
              IsOkAndHolds(Pair(FoldsMatch({{{tc.b_parts[0]}, tc.big_a},
                                            {{tc.small[0]}, tc.a_parts[0]}}),
                                false)));

  // Reject a decomposition whose `mapping->src()` does not match the
  // destination's type because of promotion from umul to smul.
  EXPECT_THAT(tc.Legalize({
                  {{tc.big_c}, tc.big_a},
                  {{tc.small[0]}, tc.a_parts[0]},
              }),
              IsOkAndHolds(Pair(FoldsMatch({{{tc.big_c}, tc.big_a}}), true)));
  NodeVisibility mismatched_part{.node = tc.big_a.node,
                                 .composition = tc.c_parts[0].composition};
  EXPECT_THAT(tc.Legalize({{{tc.small[0]}, mismatched_part}}),
              IsOkAndHolds(Pair(IsEmpty(), true)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeDropsConflictingChainedFoldOnDecomposedNode) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));

  // Distinct parts of `big_a` are used simultaneously; they cannot be shared
  // directly (`a_parts[1] -> a_parts[2]`), transitively through `small[0]`, or
  // by cycling back onto `a_parts[0]`. A mutually exclusive chain
  // (`c_parts[0] -> a_parts[0]`) still succeeds after rejecting conflicts.
  EXPECT_THAT(tc.Legalize({
                  {{tc.a_parts[0]}, tc.small[0]},
                  {{tc.small[1]}, tc.a_parts[0]},
                  {{tc.small[0]}, tc.a_parts[1]},
                  {{tc.small[0]}, tc.a_parts[0]},
                  {{tc.a_parts[1]}, tc.a_parts[2]},
                  {{tc.c_parts[0]}, tc.a_parts[0]},
              }),
              IsOkAndHolds(Pair(FoldsMatch({{{tc.a_parts[0]}, tc.small[0]},
                                            {{tc.c_parts[0]}, tc.a_parts[0]}}),
                                true)));
  EXPECT_THAT(tc.Legalize({
                  {{tc.small[0]}, tc.a_parts[0]},
                  {{tc.a_parts[0]}, tc.small[1]},
                  {{tc.a_parts[0]}, tc.c_parts[0]},
              }),
              IsOkAndHolds(Pair(FoldsMatch({{{tc.small[0]}, tc.a_parts[0]},
                                            {{tc.a_parts[0]}, tc.c_parts[0]}}),
                                true)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeDropsChainedSourceConflictingWithSiblingSource) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));

  // Folding `b_parts[0]` and `c_parts[0]` into `a_parts[0]` would connect
  // foldings on `small[0]` and `small[1]`, which are not mutually exclusive,
  // and so a source must be dropped and its area deducted.
  MulWeightedMockAreaEstimator area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(auto chain_res,
                           tc.Legalize(
                               {
                                   {{tc.small[0]}, tc.b_parts[0]},
                                   {{tc.small[1]}, tc.c_parts[0]},
                                   {{tc.b_parts[0], tc.c_parts[0]},
                                    tc.a_parts[0],
                                    /*area_saved=*/100.0},
                               },
                               &area_estimator));
  EXPECT_TRUE(chain_res.second);
  EXPECT_THAT(chain_res.first, FoldsMatch({
                                   {{tc.small[0]}, tc.b_parts[0]},
                                   {{tc.small[1]}, tc.c_parts[0]},
                                   {{tc.b_parts[0]}, tc.a_parts[0]},
                               }));
  EXPECT_DOUBLE_EQ(chain_res.first[2]->area_saved(), 84.0);

  // Distinct parts of a decomposed node cannot share into the same destination.
  EXPECT_THAT(
      tc.Legalize({{{tc.a_parts[0], tc.a_parts[1]}, tc.small[0]}}),
      IsOkAndHolds(Pair(FoldsMatch({{{tc.a_parts[0]}, tc.small[0]}}), true)));
}

TEST_F(ResourceSharingPassTest, LegalizeDropsChainedDecompositionConflict) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));

  // Bridging `small[0] -> b_parts[0]` and `c_parts[0] -> small[1]` via
  // `b_parts[0] -> c_parts[0]` must drop the bridge fold to avoid connecting
  // `small[0]` and `small[1]`.
  EXPECT_THAT(tc.Legalize({
                  {{tc.small[0]}, tc.b_parts[0]},
                  {{tc.c_parts[0]}, tc.small[1]},
                  {{tc.b_parts[0]}, tc.c_parts[0]},
              }),
              IsOkAndHolds(Pair(FoldsMatch({
                                    {{tc.small[0]}, tc.b_parts[0]},
                                    {{tc.c_parts[0]}, tc.small[1]},
                                }),
                                true)));

  // Bridging two valid groups (`{small[0], b_parts[0]}` and
  // `{c_parts[0], a_parts[0]}`) succeeds, then drops the last fold because
  // `small[0]` and `small[1]` are not mutually exclusive.
  EXPECT_THAT(tc.Legalize({
                  {{tc.small[0]}, tc.b_parts[0]},
                  {{tc.c_parts[0]}, tc.a_parts[0]},
                  {{tc.b_parts[0]}, tc.c_parts[0]},
                  {{tc.a_parts[0]}, tc.small[1]},
              }),
              IsOkAndHolds(Pair(FoldsMatch({
                                    {{tc.small[0]}, tc.b_parts[0]},
                                    {{tc.c_parts[0]}, tc.a_parts[0]},
                                    {{tc.b_parts[0]}, tc.c_parts[0]},
                                }),
                                true)));
}

TEST_F(ResourceSharingPassTest, LegalizePreventsCyclesWithDecomposedNodes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u2 = p->GetBitsType(2);
  BValue x = fb.Param("x", u2);
  BValue a0 = fb.Param("a0", p->GetBitsType(4));
  BValue mul_x_val = fb.UMul(x, x, /*result_width=*/4);
  BValue big_a = fb.UMul(mul_x_val, a0, /*result_width=*/8);
  BValue b_val = fb.UMul(fb.BitSlice(big_a, 0, 2), x, /*result_width=*/4);
  BValue c_val = fb.UMul(x, x, /*result_width=*/4);
  BValue c_add_val = fb.Add(fb.ZeroExtend(c_val, 8), fb.ZeroExtend(x, 8));
  BValue d_val = fb.UMul(fb.BitSlice(c_add_val, 0, 2), x, /*result_width=*/4);
  BValue big_b = fb.UMul(a0, a0, /*result_width=*/8);
  BValue e_val = fb.UMul(x, x, /*result_width=*/4);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Select(
                        fb.Param("cond", u2),
                        {b_val, d_val, fb.BitSlice(big_b, 0, 4)}, e_val)));

  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibility,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<CompositionPart> a_parts,
                           DecomposeParts(big_a.node(), Op::kUMul));
  XLS_ASSERT_OK_AND_ASSIGN(CompositionPart b_part0_comp,
                           DecomposeFirstPart(big_b.node(), Op::kUMul));
  ASSERT_GE(a_parts.size(), 2);
  CompositionPart a_add_comp = a_parts[0];
  a_add_comp.part = a_parts[0].mapping->dst();
  ASSERT_EQ(a_add_comp.part->op(), Op::kAdd);

  NodeVisibility mul_x{.node = mul_x_val.node()};
  NodeVisibility big_a_vis{.node = big_a.node()};
  NodeVisibility big_b_vis{.node = big_b.node()};
  NodeVisibility a_part0{.node = big_a.node(), .composition = a_parts[0]};
  NodeVisibility a_part1{.node = big_a.node(), .composition = a_parts[1]};
  NodeVisibility b_part0{.node = big_b.node(), .composition = b_part0_comp};
  NodeVisibility a_add{.node = big_a.node(),
                       .composition = std::move(a_add_comp)};
  NodeVisibility b{.node = b_val.node()};
  NodeVisibility c{.node = c_val.node()};
  NodeVisibility c_add{.node = c_add_val.node()};
  NodeVisibility d{.node = d_val.node()};
  NodeVisibility e{.node = e_val.node()};
  absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity = {
      {mul_x.node, c.node},
      {mul_x.node, d.node},
      {mul_x.node, e.node},
      {a_part0.node, c.node},
      {a_part0.node, c_add.node},
      {a_part0.node, d.node},
      {a_part0.node, e.node},
      {b.node, c.node},
      {b.node, d.node},
      {b.node, e.node},
      {c.node, e.node},
      {d.node, e.node},
      {big_a.node(), big_b.node()},
      {b.node, big_b.node()},
      {c.node, big_b.node()},
  };
  auto legalize = [&](absl::Span<const NaryFoldSpec> specs) {
    return LegalizeFolds(specs, mutual_exclusivity, *visibility.nda_backwards,
                         visibility);
  };

  // `a_part0 -> d` makes `b` depend on `c`, so folding sibling `b` alongside
  // `c` into `e` creates a cycle and drops `b`.
  EXPECT_THAT(legalize({{{a_part0}, d}, {{c, b}, e}}),
              IsOkAndHolds(Pair(FoldsMatch({{{a_part0}, d}, {{c}, e}}), true)));

  // A chain into a decomposed node via `mul_x -> big_a` with multiple folded
  // parts; folding `a_part1 -> c` makes `d` depend on `mul_x`, rejecting
  // `d -> mul_x`.
  EXPECT_THAT(
      legalize({{{a_part0}, e}, {{a_part1}, c}, {{d}, mul_x}}),
      IsOkAndHolds(Pair(FoldsMatch({{{a_part0}, e}, {{a_part1}, c}}), true)));

  // Parallel independent parts of `big_a` can fold into dependent `c -> d`.
  EXPECT_THAT(
      legalize({{{a_part0}, d}, {{a_part1}, c}}),
      IsOkAndHolds(Pair(FoldsMatch({{{a_part0}, d}, {{a_part1}, c}}), false)));

  // Cycle across intra-decomposition parts and original IR in either order.
  EXPECT_THAT(legalize({{{a_add}, c_add}, {{d}, a_part0}}),
              IsOkAndHolds(Pair(FoldsMatch({{{a_add}, c_add}}), true)));
  EXPECT_THAT(legalize({{{d}, a_part0}, {{a_add}, c_add}}),
              IsOkAndHolds(Pair(FoldsMatch({{{d}, a_part0}}), true)));

  // Multi hop cycle when trying to fold `e` and `d`
  EXPECT_THAT(legalize({{{a_part0}, e}, {{b}, c}, {{e}, d}}),
              IsOkAndHolds(Pair(FoldsMatch({{{a_part0}, e}, {{b}, c}}), true)));

  // Multi hop cycle when trying to fold `e` and `a_part`
  EXPECT_THAT(legalize({{{b}, c}, {{d}, e}, {{e}, a_part0}}),
              IsOkAndHolds(Pair(FoldsMatch({{{b}, c}, {{d}, e}}), true)));

  // Cycle through a prior undecomposed source (`big_a -> big_b`, where `b`
  // depends on `big_a`, followed by `b -> b_part0`).
  EXPECT_THAT(legalize({{{b}, b_part0}}),
              IsOkAndHolds(Pair(FoldsMatch({{{b}, b_part0}}), false)));
  EXPECT_THAT(legalize({{{big_a_vis}, big_b_vis}, {{b}, b_part0}}),
              IsOkAndHolds(Pair(FoldsMatch({{{big_a_vis}, big_b_vis}}), true)));

  // Multi-hop cycle through a prior undecomposed source and decomposed part:
  // `mul_x -> big_a (= big_b -> b_part0 = c) -> c_add -> d (= mul_x)`.
  EXPECT_THAT(
      legalize({{{big_a_vis}, big_b_vis}, {{c}, b_part0}, {{d}, mul_x}}),
      IsOkAndHolds(
          Pair(FoldsMatch({{{big_a_vis}, big_b_vis}, {{c}, b_part0}}), true)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeBinaryFoldingActionsGroupsByDecomposedPartAndSortsByPartArea) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/3,
                                 Op::kSMul));

  // For the bit width mock area estimator:
  //   {b_parts[1], a_parts[3]} -> small[1]  has part area: 4+4+4 = 12
  //   {small[0], c_parts[0]} -> a_parts[2]  has part area: 4+4+4 = 12
  //   {small[2]} -> a_parts[0]              has part area: 4+4   = 8
  //   {b_parts[2]} -> a_parts[1]            has part area: 4+4   = 8
  BitWidthMockAreaEstimator area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN((auto [legalized, modified]),
                           tc.LegalizeBinary(
                               {
                                   {tc.b_parts[2], tc.a_parts[1]},
                                   {tc.small[2], tc.a_parts[0]},
                                   {tc.b_parts[1], tc.small[1]},
                                   {tc.a_parts[3], tc.small[1]},
                                   {tc.small[0], tc.a_parts[2]},
                                   {tc.c_parts[0], tc.a_parts[2]},
                               },
                               area_estimator));
  EXPECT_FALSE(modified);
  EXPECT_THAT(legalized, FoldsMatch({
                             {{tc.b_parts[1], tc.a_parts[3]}, tc.small[1]},
                             {{tc.small[0], tc.c_parts[0]}, tc.a_parts[2]},
                             {{tc.small[2]}, tc.a_parts[0]},
                             {{tc.b_parts[2]}, tc.a_parts[1]},
                         }));

  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(ResourceSharingPass::PerformFoldingActions(tc.f, tc.visibility,
                                                         legalized),
              IsOkAndHolds(SizeIs(4)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeBinaryFoldingActionsDeterministicAcrossDistinctDecompositions) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));

  // Confirm `a_parts[0]` (composition_id=0) and `alt_a_part` (composition_id=1)
  // come from distinct decompositions of `big_a` with identical part IDs.
  // Legalization must keep them separate and break ties by composition_id even
  // when the higher composition_id appears first.
  ASSERT_EQ(tc.a_parts[0].composition->part->id(),
            tc.alt_a_part.composition->part->id());

  BitWidthMockAreaEstimator area_estimator;
  EXPECT_THAT(
      tc.LegalizeBinary(
          {
              {tc.small[1], tc.alt_a_part},
              {tc.small[0], tc.a_parts[0]},
          },
          area_estimator),
      IsOkAndHolds(Pair(FoldsMatch({{{tc.small[0]}, tc.a_parts[0]}}), true)));
}

TEST_F(ResourceSharingPassTest,
       LegalizeBinaryAndSelectFoldingActionsRejectInvalidCompositionIds) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2));
  BitWidthMockAreaEstimator area_estimator;

  NodeVisibility unassigned_part = tc.a_parts[0];
  unassigned_part.composition->composition_id =
      CompositionPart::kUnassignedCompositionId;
  const std::vector<std::pair<NodeVisibility, NodeVisibility>> unassigned = {
      {tc.small[0], unassigned_part}};
  EXPECT_THAT(
      tc.LegalizeBinary(unassigned, area_estimator),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("unassigned")));
  EXPECT_THAT(
      tc.SelectFolds(unassigned),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("unassigned")));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardPrunesCoupledGroupBelowMinAreaWithPositiveMargins) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/4));
  // Each fold saves 11.0 and each decomposition has 24.0 overhead: both
  // decompositions have 3 incident folds (margin +9.0 >= 0), but the shared
  // bridge fold gives combined net savings 55.0 - 48.0 = 7.0 < 8.0.
  ResourceSharingPass pass(ResourceSharingPass::ProfitabilityGuard::kInDegree,
                           /*min_area_savings=*/8.0);
  EXPECT_THAT(tc.SelectFolds(
                  {
                      {tc.small[0], tc.a_parts[0]},
                      {tc.small[1], tc.a_parts[1]},
                      {tc.b_parts[0], tc.a_parts[2]},
                      {tc.small[2], tc.b_parts[1]},
                      {tc.small[3], tc.b_parts[2]},
                  },
                  pass),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardAccountsForSharedDecomposedOverhead) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/4));

  // One or two `small[i] -> a_parts[i]` folds don't cover `big_a` decomposition
  // overhead, so direct `small[0] -> big_a` wins instead.
  EXPECT_THAT(tc.SelectFolds({{tc.small[0], tc.a_parts[0]}}),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(tc.SelectFolds({
                  {tc.small[0], tc.a_parts[0]},
                  {tc.small[1], tc.a_parts[1]},
                  {tc.small[0], tc.big_a},
              }),
              IsOkAndHolds(FoldsMatch({{{tc.small[0]}, tc.big_a}})));

  // Distinct parts of `big_a` targeting `small[0]` cannot fold simultaneously,
  // nor does any one on its own cover the decomposition overhead.
  EXPECT_THAT(tc.SelectFolds({
                  {tc.a_parts[0], tc.small[0]},
                  {tc.a_parts[1], tc.small[0]},
                  {tc.a_parts[2], tc.small[0]},
              }),
              IsOkAndHolds(IsEmpty()));

  // Four decomposed source folds share `big_a`'s overhead symmetrically.
  EXPECT_THAT(tc.SelectFolds({
                  {tc.a_parts[0], tc.small[0]},
                  {tc.a_parts[1], tc.small[1]},
                  {tc.a_parts[2], tc.small[2]},
                  {tc.a_parts[3], tc.small[3]},
              }),
              IsOkAndHolds(FoldsMatch({
                  {{tc.a_parts[0]}, tc.small[0]},
                  {{tc.a_parts[1]}, tc.small[1]},
                  {{tc.a_parts[2]}, tc.small[2]},
                  {{tc.a_parts[3]}, tc.small[3]},
              })));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardRanksDecomposedGroupsAndUnblocksConflictingFolds) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/7));
  // `big_b` (4 legal folds) outranks `big_a` (5 raw edges, 3 legal folds) and
  // takes `small[0..3]`. `big_a`'s remaining `small[4] -> a_parts[2]` would
  // block `small[4]` from folding into `big_c`, leaving `big_c` with 2 folds
  // which doesn't cover decomp overhead. Pruning `big_a` first should prevent
  // this suboptimal decision, unblocking `big_c` folds.
  EXPECT_THAT(tc.SelectFolds({
                  {tc.small[0], tc.a_parts[0]},
                  // illegal, overlapping destination tc.a_parts[0] with above:
                  {tc.small[2], tc.a_parts[0]},
                  {tc.small[1], tc.a_parts[1]},
                  {tc.small[4], tc.a_parts[2]},
                  // illegal, overlapping source tc.small[0] with above:
                  {tc.small[0], tc.a_parts[3]},
                  {tc.small[0], tc.b_parts[0]},
                  {tc.small[1], tc.b_parts[1]},
                  {tc.small[2], tc.b_parts[2]},
                  {tc.small[3], tc.b_parts[3]},
                  {tc.small[4], tc.c_parts[0]},
                  {tc.small[5], tc.c_parts[1]},
                  {tc.small[6], tc.c_parts[2]},
              }),
              IsOkAndHolds(FoldsMatch({
                  {{tc.small[0]}, tc.b_parts[0]},
                  {{tc.small[1]}, tc.b_parts[1]},
                  {{tc.small[2]}, tc.b_parts[2]},
                  {{tc.small[3]}, tc.b_parts[3]},
                  {{tc.small[4]}, tc.c_parts[0]},
                  {{tc.small[5]}, tc.c_parts[1]},
                  {{tc.small[6]}, tc.c_parts[2]},
              })));

  // Ranking uses net savings (`area_saved - overhead`), not raw fold savings:
  // `big_c`, 3 folds and one decomp, outranks group `{big_a, big_b}`, 5 folds
  // and 2 decomps, despite lower raw savings if you ignored overhead.
  EXPECT_THAT(tc.SelectFolds({
                  {tc.small[0], tc.a_parts[0]},
                  {tc.small[1], tc.a_parts[1]},
                  {tc.b_parts[0], tc.a_parts[2]},
                  {tc.small[2], tc.b_parts[1]},
                  {tc.small[3], tc.b_parts[2]},
                  {tc.small[0], tc.c_parts[0]},
                  {tc.small[1], tc.c_parts[1]},
                  {tc.small[2], tc.c_parts[2]},
              }),
              IsOkAndHolds(FoldsMatch({
                  {{tc.small[0]}, tc.c_parts[0]},
                  {{tc.small[1]}, tc.c_parts[1]},
                  {{tc.small[2]}, tc.c_parts[2]},
              })));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardRefundsDroppedDecompBudgetAndKeepsProfitableSubset) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));
  auto pass_with_budget = [](uint64_t budget) {
    return ResourceSharingPass(
        ResourceSharingPass::ProfitabilityGuard::kInDegree,
        DecomposedMulSetup::kMinAreaSavings,
        ResourceSharingPass::kDefaultMaxDelaySpreadSquared,
        /*max_delay_increase=*/budget);
  };

  // Budget of 1 fits only 1 of `big_a`'s 4 folds (`delay_increase = 1` each),
  // failing overhead; dropping `big_a` should allow for `small[0] -> big_b`.
  EXPECT_THAT(tc.SelectFolds(
                  {
                      {tc.small[0], tc.a_parts[0]},
                      {tc.small[1], tc.a_parts[1]},
                      {tc.small[2], tc.a_parts[2]},
                      {tc.small[3], tc.a_parts[3]},
                      {tc.small[0], tc.big_b},
                  },
                  pass_with_budget(/*budget=*/1)),
              IsOkAndHolds(FoldsMatch({{{tc.small[0]}, tc.big_b}})));

  // Budget of 3 fits 3 of 4 `big_a` folds, which covers overhead, and exhausts
  // the budget, leaving none for `small[4] -> big_b`.
  EXPECT_THAT(tc.SelectFolds(
                  {
                      {tc.small[0], tc.a_parts[0]},
                      {tc.small[1], tc.a_parts[1]},
                      {tc.small[2], tc.a_parts[2]},
                      {tc.small[3], tc.a_parts[3]},
                      {tc.small[4], tc.big_b},
                  },
                  pass_with_budget(/*budget=*/3)),
              IsOkAndHolds(FoldsMatch({
                  {{tc.small[0]}, tc.a_parts[0]},
                  {{tc.small[1]}, tc.a_parts[1]},
                  {{tc.small[2]}, tc.a_parts[2]},
              })));

  // Budget of 4 cuts `small[4] -> b_parts[2]` from group `{big_a, big_b}`
  // (`b_parts[0] -> a_parts[3]` has delay 0), leaving `big_b` below overhead.
  // Only `big_b` is pruned, keeping `big_a`, budget 3, and unblocking
  // `small[3] -> big_c` in the remaining budget of 1.
  EXPECT_THAT(tc.SelectFolds(
                  {
                      {tc.small[0], tc.a_parts[0]},
                      {tc.small[1], tc.a_parts[1]},
                      {tc.small[2], tc.a_parts[2]},
                      {tc.b_parts[0], tc.a_parts[3]},
                      {tc.small[3], tc.b_parts[1]},
                      {tc.small[4], tc.b_parts[2]},
                      {tc.small[3], tc.big_c},
                  },
                  pass_with_budget(/*budget=*/4)),
              IsOkAndHolds(FoldsMatch({
                  {{tc.small[0]}, tc.a_parts[0]},
                  {{tc.small[1]}, tc.a_parts[1]},
                  {{tc.small[2]}, tc.a_parts[2]},
                  {{tc.small[3]}, tc.big_c},
              })));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardPrunesAndResplitsCoupledDecompositions) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/6));

  // `big_b`'s two bridge folds don't cover overhead and are pruned, splitting
  // the remaining 6 folds into two components on `big_a` and `big_c`.
  const std::vector<std::pair<NodeVisibility, NodeVisibility>> edges = {
      {tc.small[0], tc.a_parts[0]},   {tc.small[1], tc.a_parts[1]},
      {tc.small[2], tc.a_parts[2]},   {tc.b_parts[0], tc.a_parts[3]},
      {tc.b_parts[1], tc.c_parts[3]}, {tc.small[3], tc.c_parts[0]},
      {tc.small[4], tc.c_parts[1]},   {tc.small[5], tc.c_parts[2]},
  };
  EXPECT_THAT(tc.SelectFolds(edges), IsOkAndHolds(FoldsMatch({
                                         {{tc.small[0]}, tc.a_parts[0]},
                                         {{tc.small[1]}, tc.a_parts[1]},
                                         {{tc.small[2]}, tc.a_parts[2]},
                                         {{tc.small[3]}, tc.c_parts[0]},
                                         {{tc.small[4]}, tc.c_parts[1]},
                                         {{tc.small[5]}, tc.c_parts[2]},
                                     })));

  // Each split component must meet `min_area_savings` independently, which if
  // they do not results in no foldings.
  EXPECT_THAT(tc.SelectFolds(
                  edges, ResourceSharingPass(
                             ResourceSharingPass::ProfitabilityGuard::kInDegree,
                             /*min_area_savings=*/10.0)),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardBatchesDecomposedPartsSeparately) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/16));

  // More mutually incompatible `small[0..10] -> a_parts[0]` edges than the
  // max batches limit should not disqualify subsequent `small[11..]` parts
  // targeting `a_parts` and `c_parts` from being selected.
  std::vector<std::pair<NodeVisibility, NodeVisibility>> edges;
  for (int i = 0; i < 11; ++i) {
    edges.emplace_back(tc.small[i], tc.a_parts[0]);
  }
  edges.emplace_back(tc.small[11], tc.a_parts[1]);
  edges.emplace_back(tc.small[12], tc.a_parts[2]);
  edges.emplace_back(tc.small[13], tc.a_parts[3]);
  edges.emplace_back(tc.c_parts[0], tc.a_parts[0]);
  edges.emplace_back(tc.small[14], tc.c_parts[1]);
  edges.emplace_back(tc.small[15], tc.c_parts[2]);

  EXPECT_THAT(tc.SelectFolds(edges),
              IsOkAndHolds(FoldsMatch({
                  {{tc.small[0], tc.c_parts[0]}, tc.a_parts[0]},
                  {{tc.small[11]}, tc.a_parts[1]},
                  {{tc.small[12]}, tc.a_parts[2]},
                  {{tc.small[13]}, tc.a_parts[3]},
                  {{tc.small[14]}, tc.c_parts[1]},
                  {{tc.small[15]}, tc.c_parts[2]},
              })));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardAlwaysModeBatchesCompetingDecomposedFoldsSeparately) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/2));
  ResourceSharingPass always_pass(
      ResourceSharingPass::ProfitabilityGuard::kAlways);

  // Competing folds across decomposed parts and undecomposed `big_a` are
  // batched per target so `{small[0], c_parts[0]} -> a_parts[1]` wins over
  // `{small[0]} -> a_parts[0]` and `{small[0], small[1]} -> big_a`, leaving
  // `a_parts[0]` for `{small[1]} -> a_parts[0]`.
  EXPECT_THAT(tc.SelectFolds(
                  {
                      {tc.small[0], tc.a_parts[0]},
                      {tc.small[0], tc.a_parts[1]},
                      {tc.small[0], tc.big_a},
                      {tc.c_parts[0], tc.a_parts[1]},
                      {tc.small[1], tc.a_parts[0]},
                      {tc.small[1], tc.big_a},
                  },
                  always_pass),
              IsOkAndHolds(FoldsMatch({
                  {{tc.small[0], tc.c_parts[0]}, tc.a_parts[1]},
                  {{tc.small[1]}, tc.a_parts[0]},
              })));
}

TEST_F(ResourceSharingPassTest,
       ProfitabilityGuardCliquesAndRandomModesGroupByDecomposedTargetPart) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));

  // kCliques chooses a fold in one direction for each distinct part of `big_a`.
  ResourceSharingPass cliques_pass(
      ResourceSharingPass::ProfitabilityGuard::kCliques);
  EXPECT_THAT(tc.SelectFolds(
                  {
                      {tc.small[0], tc.a_parts[0]},
                      {tc.a_parts[0], tc.small[0]},
                      {tc.small[1], tc.a_parts[1]},
                      {tc.a_parts[1], tc.small[1]},
                  },
                  cliques_pass),
              IsOkAndHolds(UnorderedElementsAre(
                  AnyOf(FoldMatches({{tc.small[0]}, tc.a_parts[0]}),
                        FoldMatches({{tc.a_parts[0]}, tc.small[0]})),
                  AnyOf(FoldMatches({{tc.small[1]}, tc.a_parts[1]}),
                        FoldMatches({{tc.a_parts[1]}, tc.small[1]})))));

  // kRandom selects at least one fold targeting `big_a`.
  std::vector<std::pair<NodeVisibility, NodeVisibility>> edges;
  for (const NodeVisibility& s : tc.small) {
    for (const NodeVisibility& part : tc.a_parts) {
      edges.emplace_back(s, part);
    }
  }
  ResourceSharingPass random_pass(
      ResourceSharingPass::ProfitabilityGuard::kRandom);
  EXPECT_THAT(
      tc.SelectFolds(edges, random_pass),
      IsOkAndHolds(AllOf(
          Not(IsEmpty()),
          Each(Pointee(AllOf(
              Property(&NaryFoldingAction::GetTo, Eq(tc.big_a.node)),
              Property(&NaryFoldingAction::to_composition, Optional(_))))))));
}

TEST_F(ResourceSharingPassTest,
       SortFoldingActionsTieBreaksOnDecomposedPartIds) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(DecomposedMulSetup tc,
                           DecomposedMulSetup::Create(p.get(), TestName()));
  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* delay_estimator,
                           GetDelayEstimator("unit"));
  CriticalPathDelayAnalysis delay_analysis(delay_estimator);
  XLS_ASSERT_OK(delay_analysis.Attach(tc.f));

  // Folds with equal area and delay tie break by (composition_id, part_id).
  // Since `alt_a_part` has a smaller `part_id` than `a_parts[1]` but a higher
  // `composition_id`, it should come last.
  auto mk_fold = [](const NodeVisibility& src, const NodeVisibility& dst) {
    return std::make_unique<NaryFoldingAction>(
        std::vector<NodeVisibility>{src}, dst.node, dst.edges,
        /*area_saved=*/10.0, ResourceSharingPass::NodeToMappings{},
        dst.composition);
  };
  auto dst_actions = make_unique_vector<NaryFoldingAction>(
      mk_fold(tc.small[0], tc.alt_a_part), mk_fold(tc.small[0], tc.a_parts[1]),
      mk_fold(tc.small[0], tc.big_a), mk_fold(tc.small[0], tc.a_parts[0]));
  TimingAnalysis ta_dst(dst_actions, delay_analysis);
  SortFoldingActionsInDescendingOrderOfTheirAreaSavings(dst_actions, ta_dst);
  EXPECT_THAT(dst_actions, FoldsMatch({
                               {{tc.small[0]}, tc.big_a},
                               {{tc.small[0]}, tc.a_parts[0]},
                               {{tc.small[0]}, tc.a_parts[1]},
                               {{tc.small[0]}, tc.alt_a_part},
                           }));

  auto src_actions = make_unique_vector<NaryFoldingAction>(
      mk_fold(tc.alt_a_part, tc.small[0]), mk_fold(tc.a_parts[1], tc.small[0]),
      mk_fold(tc.big_a, tc.small[0]), mk_fold(tc.a_parts[0], tc.small[0]));
  TimingAnalysis ta_src(src_actions, delay_analysis);
  SortFoldingActionsInDescendingOrderOfTheirAreaSavings(src_actions, ta_src);
  EXPECT_THAT(src_actions, FoldsMatch({
                               {{tc.big_a}, tc.small[0]},
                               {{tc.a_parts[0]}, tc.small[0]},
                               {{tc.a_parts[1]}, tc.small[0]},
                               {{tc.alt_a_part}, tc.small[0]},
                           }));
}

TEST_F(ResourceSharingPassTest, MergeLargeUMulWithFourSmallerUMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(16));
  BValue b = fb.Param("b", p->GetBitsType(16));
  BValue mul32 = fb.UMul(a, b, /*result_width=*/32);
  Type* u8 = p->GetBitsType(8);
  BValue dot0 =
      fb.UMul(fb.Param("x0", u8), fb.Param("y0", u8), /*result_width=*/16);
  BValue dot1 =
      fb.UMul(fb.Param("x1", u8), fb.Param("y1", u8), /*result_width=*/16);
  BValue dot2 =
      fb.UMul(fb.Param("x2", u8), fb.Param("y2", u8), /*result_width=*/16);
  BValue dot3 =
      fb.UMul(fb.Param("x3", u8), fb.Param("y3", u8), /*result_width=*/16);
  BValue dots_sum = fb.ZeroExtend(
      fb.Add(fb.ZeroExtend(
                 fb.Add(fb.ZeroExtend(dot0, 17), fb.ZeroExtend(dot1, 17)), 18),
             fb.ZeroExtend(
                 fb.Add(fb.ZeroExtend(dot2, 17), fb.ZeroExtend(dot3, 17)), 18)),
      /*new_bit_count=*/32);

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Select(sel, /*cases=*/{mul32, dots_sum})));

  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));

  EXPECT_EQ(NumberOfMultiplications(f), 4);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 16), 4);

  // Verify 16x16 multiplication path (sel = 0): 0x1234 * 0x5678 = 0x06260060.
  InterpretAndCheck(f, {0, 0x1234, 0x5678, 2, 3, 4, 5, 6, 7, 8, 9},
                    {1, 16, 16, 8, 8, 8, 8, 8, 8, 8, 8},
                    /*input_signs=*/std::vector<bool>(11, false), 0x06260060,
                    32);
  // Verify 4x 8x8 dot-product path (sel = 1): 2*3 + 4*5 + 6*7 + 8*9 = 140.
  InterpretAndCheck(f, {1, 0x1234, 0x5678, 2, 3, 4, 5, 6, 7, 8, 9},
                    {1, 16, 16, 8, 8, 8, 8, 8, 8, 8, 8},
                    /*input_signs=*/std::vector<bool>(11, false), 140, 32);
}

TEST_F(ResourceSharingPassTest, MergeSmallUMulWithFourSmallerUMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue mul8 = fb.UMul(a, b, /*result_width=*/8);
  Type* u2 = p->GetBitsType(2);
  BValue dot0 =
      fb.UMul(fb.Param("x0", u2), fb.Param("y0", u2), /*result_width=*/4);
  BValue dot1 =
      fb.UMul(fb.Param("x1", u2), fb.Param("y1", u2), /*result_width=*/4);
  BValue dot2 =
      fb.UMul(fb.Param("x2", u2), fb.Param("y2", u2), /*result_width=*/4);
  BValue dot3 =
      fb.UMul(fb.Param("x3", u2), fb.Param("y3", u2), /*result_width=*/4);
  BValue dots_sum = fb.ZeroExtend(
      fb.Add(fb.Add(dot0, dot1), fb.Add(dot2, dot3)), /*new_bit_count=*/8);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Select(
                                             sel, /*cases=*/{mul8, dots_sum})));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));

  EXPECT_EQ(NumberOfMultiplications(f), 4);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 4), 4);
}

TEST_F(ResourceSharingPassTest, MergePaddedSMulWithFourSmallerUMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(14));
  BValue b = fb.Param("b", p->GetBitsType(14));
  // Non-multiple-of-4 width smul decomposes into unsigned 7x7 parts to share
  // with the four smaller unsigned multiplies.
  BValue smul26 = fb.SMul(a, b, /*result_width=*/26);
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue y = fb.Param("y", p->GetBitsType(6));
  BValue z = fb.Param("z", p->GetBitsType(6));
  BValue w = fb.Param("w", p->GetBitsType(6));
  BValue small0 = fb.UMul(x, y, /*result_width=*/12);
  BValue small1 = fb.UMul(x, z, /*result_width=*/12);
  BValue small2 = fb.UMul(x, w, /*result_width=*/12);
  BValue small3 = fb.UMul(y, z, /*result_width=*/12);
  BValue dots_sum =
      fb.ZeroExtend(fb.Add(fb.Add(small0, small1), fb.Add(small2, small3)),
                    /*new_bit_count=*/26);

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Select(sel, /*cases=*/{smul26, dots_sum})));

  PassResults results;
  OptimizationContext context;
  OptimizationPassOptions opts;
  opts.enable_resource_sharing = true;
  XLS_ASSERT_OK_AND_ASSIGN(opts.area_estimator, GetAreaEstimator("asap7"));
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));
  EXPECT_THAT(
      ResourceSharingPass().RunOnFunctionBase(f, opts, &results, context),
      IsOkAndHolds(true));

  EXPECT_EQ(NumberOfMultiplications(f), 4);
  EXPECT_EQ(NumberOfNodes(f, {Op::kUMul}), 4);
  EXPECT_EQ(NumberOfNodes(f, {Op::kSMul}), 0);

  auto eval = [&](uint64_t sel_val, int64_t a_val,
                  int64_t b_val) -> absl::StatusOr<Value> {
    XLS_ASSIGN_OR_RETURN(
        InterpreterResult<Value> res,
        InterpretFunction(
            f, {Value(UBits(sel_val, 1)), Value(SBits(a_val, 14)),
                Value(SBits(b_val, 14)), Value(UBits(2, 6)), Value(UBits(3, 6)),
                Value(UBits(4, 6)), Value(UBits(5, 6))}));
    return res.value;
  };
  EXPECT_THAT(eval(0, -100, 500), IsOkAndHolds(Value(SBits(-50000, 26))));
  EXPECT_THAT(eval(0, -300, -400), IsOkAndHolds(Value(SBits(120000, 26))));
  EXPECT_THAT(eval(1, -100, 500), IsOkAndHolds(Value(UBits(36, 26))));
}

// Smaller variant of MergePaddedSMulWithFourSmallerUMul to allow for logical
// equivalence checking.
TEST_F(ResourceSharingPassTest, MergeSmallPaddedSMulWithFourSmallerUMul) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(5));
  BValue b = fb.Param("b", p->GetBitsType(5));
  BValue smul9 = fb.SMul(a, b, /*result_width=*/9);
  BValue x = fb.Param("x", p->GetBitsType(3));
  BValue y = fb.Param("y", p->GetBitsType(3));
  BValue z = fb.Param("z", p->GetBitsType(3));
  BValue w = fb.Param("w", p->GetBitsType(3));
  BValue small0 = fb.UMul(x, y, /*result_width=*/6);
  BValue small1 = fb.UMul(x, z, /*result_width=*/6);
  BValue small2 = fb.UMul(x, w, /*result_width=*/6);
  BValue small3 = fb.UMul(y, z, /*result_width=*/3);
  BValue dots_sum = fb.ZeroExtend(
      fb.Add(fb.Add(small0, small1), fb.Add(small2, fb.ZeroExtend(small3, 6))),
      /*new_bit_count=*/9);

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Select(sel, /*cases=*/{smul9, dots_sum})));

  // Uses kInDegree so decomposition overhead prefers the unsigned-part split.
  MulWeightedMockAreaEstimator area_estimator;
  PassResults results;
  OptimizationContext context;
  OptimizationPassOptions opts;
  opts.enable_resource_sharing = true;
  opts.area_estimator = &area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(
      ResourceSharingPass(ResourceSharingPass::ProfitabilityGuard::kInDegree,
                          /*min_area_savings=*/1.0)
          .RunOnFunctionBase(f, opts, &results, context),
      IsOkAndHolds(true));

  EXPECT_EQ(NumberOfMultiplications(f), 4);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 6), 3);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 3), 1);
}

TEST_F(ResourceSharingPassTest, MergeSMulWithSmallerUMulSMulAndAdds) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(2));
  BValue p0 = fb.Param("p0", p->GetBitsType(36));
  BValue p1 = fb.Param("p1", p->GetBitsType(36));
  BValue p2 = fb.Param("p2", p->GetBitsType(36));
  BValue p3 = fb.Param("p3", p->GetBitsType(36));
  BValue smul36 = fb.SMul(fb.BitSlice(p0, 0, 18), fb.BitSlice(p1, 0, 18),
                          /*result_width=*/36);
  BValue umul18 = fb.UMul(fb.BitSlice(p2, 0, 9), fb.BitSlice(p3, 0, 9),
                          /*result_width=*/18);
  BValue smul18 = fb.SMul(fb.BitSlice(p1, 0, 9), fb.BitSlice(p3, 0, 9),
                          /*result_width=*/18);
  BValue add0 = fb.Add(p0, p1);
  BValue add2 = fb.Add(fb.BitSlice(p0, 0, 19), fb.BitSlice(p3, 0, 19));
  BValue add1 = fb.Add(fb.BitSlice(p1, 0, 27), fb.SignExtend(add2, 27));
  BValue add3 = fb.Add(fb.BitSlice(p0, 0, 18), fb.BitSlice(p2, 0, 18));
  BValue case1 = fb.Xor({fb.ZeroExtend(umul18, 36), fb.SignExtend(smul18, 36),
                         add0, fb.SignExtend(add1, 36), fb.SignExtend(add2, 36),
                         fb.SignExtend(add3, 36)});

  // case2 adds compete to fold both with case1 adds and smul36 decomposed adds.
  BValue add5 = fb.Add(fb.BitSlice(p2, 0, 19), fb.BitSlice(p3, 0, 19));
  BValue add4 = fb.Add(fb.BitSlice(p1, 0, 27), fb.SignExtend(add5, 27));
  BValue add6 = fb.Add(fb.BitSlice(p0, 0, 18), fb.BitSlice(p1, 0, 18));
  BValue case2 = fb.Xor({fb.SignExtend(add4, 36), fb.SignExtend(add5, 36),
                         fb.SignExtend(add6, 36)});
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(
                        fb.Select(sel, /*cases=*/{smul36, case1, case2},
                                  /*default_value=*/fb.Literal(UBits(0, 36)))));

  EXPECT_THAT(ResourceSharingPassRunner::RunPass(f), IsOkAndHolds(true));

  // With part aware delay estimation, an unsigned decomposition of smul36 wins
  // over a signed one: its four smaller umuls share the umul18 and smul18, and
  // its decomposed adders share the case1 and case2 adds.
  EXPECT_EQ(NumberOfMultiplications(f), 4);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kSMul, 18), 1);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 18), 3);
  EXPECT_EQ(NumberOfAdders(f), 5);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kAdd, 36), 1);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kAdd, 27), 1);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kAdd, 19), 1);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kAdd, 18), 1);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kSub, 18), 1);

  auto eval = [&](uint64_t sel_val) -> absl::StatusOr<Value> {
    XLS_ASSIGN_OR_RETURN(
        InterpreterResult<Value> res,
        InterpretFunction(f, {Value(UBits(sel_val, 2)), Value(SBits(-4, 36)),
                              Value(SBits(-3, 36)), Value(UBits(128, 36)),
                              Value(UBits(2, 36))}));
    return res.value;
  };
  // sel = 0: (-4) * (-3) = 12.
  EXPECT_THAT(eval(0), IsOkAndHolds(Value(SBits(12, 36))));
  // sel = 1: (128*2) ^ (-3*2) ^ (-7) ^ (-5) ^ (-2) ^ 124 = 378.
  EXPECT_THAT(eval(1), IsOkAndHolds(Value(SBits(378, 36))));
  // sel = 2: 127 ^ 130 ^ (-7) = -252.
  EXPECT_THAT(eval(2), IsOkAndHolds(Value(SBits(-252, 36))));
}

TEST_F(ResourceSharingPassTest, DecomposedPartUsesPartDelayNotParentDelay) {
  auto build = [&](Package* p) -> absl::StatusOr<Function*> {
    FunctionBuilder fb(TestName(), p);
    BValue sel = fb.Param("sel", p->GetBitsType(1));
    BValue a = fb.Param("a", p->GetBitsType(4));
    BValue b = fb.Param("b", p->GetBitsType(4));
    // Give all multiplies a non-zero arrival time to exercise matching delays
    // between existing nodes and decomposed parts.
    BValue a_plus_b = fb.Add(a, b);
    BValue mul8 = fb.UMul(a_plus_b, b, /*result_width=*/8);
    BValue ab_lo = fb.BitSlice(a_plus_b, 0, 2);
    BValue ab_hi = fb.BitSlice(a_plus_b, 2, 2);
    BValue b_lo = fb.BitSlice(b, 0, 2);
    // `small0` / `small1` match a `mul8` decomposed 2x2->4 part's arrival time;
    // `small2` is delayed further by an extra add.
    BValue small0 = fb.UMul(ab_lo, b_lo, /*result_width=*/4);
    BValue small1 = fb.UMul(ab_hi, b_lo, /*result_width=*/4);
    BValue small2 = fb.UMul(fb.Add(ab_lo, b_lo), b_lo, /*result_width=*/4);
    BValue small_sum = fb.ZeroExtend(fb.Add(fb.Add(small0, small1), small2), 8);
    return fb.BuildWithReturnValue(
        fb.PrioritySelect(sel, /*cases=*/{small_sum}, /*default_value=*/mul8));
  };

  MulWeightedMockAreaEstimator area_estimator;
  OptimizationPassOptions opts;
  opts.enable_resource_sharing = true;
  opts.area_estimator = &area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("asap7"));

  // Zero delay budget folds only `small0` and `small1` into decomposed 2x2->4
  // parts, leaving `small2`.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, build(p.get()));
    ScopedVerifyEquivalence sve(f);
    PassResults results;
    OptimizationContext context;
    ResourceSharingPass pass(
        ResourceSharingPass::ProfitabilityGuard::kInDegree,
        /*min_area_savings=*/0.0, /*max_delay_spread_squared=*/0.0,
        /*max_delay_increase=*/0, /*max_delay_increase_per_fold=*/0);
    EXPECT_THAT(pass.RunOnFunctionBase(f, opts, &results, context),
                IsOkAndHolds(true));
    EXPECT_EQ(NumberOfMultiplications(f), 5);
    EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 4), 5);
  }

  // A generous delay budget folds all three small multiplies.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, build(p.get()));
    ScopedVerifyEquivalence sve(f);
    PassResults results;
    OptimizationContext context;
    ResourceSharingPass pass(ResourceSharingPass::ProfitabilityGuard::kInDegree,
                             /*min_area_savings=*/0.0);
    EXPECT_THAT(pass.RunOnFunctionBase(f, opts, &results, context),
                IsOkAndHolds(true));
    EXPECT_EQ(NumberOfMultiplications(f), 4);
    EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 4), 4);
  }
}

TEST_F(ResourceSharingPassTest,
       DecomposedNonLeafPartDelayOnSourceAndDestination) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue mul8 = fb.UMul(a, a, /*result_width=*/8);
  XLS_ASSERT_OK_AND_ASSIGN(
      auto decomps,
      GetNodeEquivalenceMapper().ComputeDecompositions(mul8.node()));
  ASSERT_FALSE(decomps.empty());
  CompositionPart add_part{
      .mapping = decomps[0], .part = decomps[0]->dst(), .composition_id = 0};
  ASSERT_EQ(add_part.part->op(), Op::kAdd);

  XLS_ASSERT_OK_AND_ASSIGN(const DelayEstimator* unit_delay,
                           GetDelayEstimator("unit"));
  CriticalPathDelayAnalysis local_delay(unit_delay);
  XLS_ASSERT_OK(local_delay.Attach(add_part.part->function_base()).status());
  int64_t part_delay = *local_delay.GetInfo(add_part.part);
  ASSERT_GT(part_delay, 1);

  BValue x = fb.Param("x", p->GetBitsType(8));
  // `add_shallow` matches `mul8`'s parent delay (1); `add_match_leaf_delay`
  // matches the decomposed root adder's internal delay (`part_delay`).
  BValue add_shallow = fb.Add(x, x);
  BValue delayed_x = x;
  for (int64_t i = 1; i < part_delay; ++i) {
    delayed_x = fb.Not(delayed_x);
  }
  BValue add_match_leaf_delay = fb.Add(delayed_x, x);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Select(
                        fb.Param("sel", p->GetBitsType(2)), {mul8, add_shallow},
                        /*default_value=*/add_match_leaf_delay)));

  XLS_ASSERT_OK_AND_ASSIGN(auto visibility,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  NodeVisibility part_vis{.node = mul8.node(), .composition = add_part};
  NodeVisibility shallow_vis{.node = add_shallow.node()};
  NodeVisibility matching_vis{.node = add_match_leaf_delay.node()};
  absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity = {
      {mul8.node(), add_shallow.node()},
      {mul8.node(), add_match_leaf_delay.node()},
  };
  MulWeightedMockAreaEstimator area_estimator;
  ResourceSharingPass pass(
      ResourceSharingPass::ProfitabilityGuard::kAlways,
      /*min_area_savings=*/0.0, /*max_delay_spread_squared=*/0.0,
      /*max_delay_increase=*/0, /*max_delay_increase_per_fold=*/0);
  // With zero delay budget, only folds with matching delays are allowed.
  EXPECT_THAT(SelectGraphFolds(f, {{shallow_vis, part_vis}}, mutual_exclusivity,
                               visibility, area_estimator, pass),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(SelectGraphFolds(f, {{part_vis, shallow_vis}}, mutual_exclusivity,
                               visibility, area_estimator, pass),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(
      SelectGraphFolds(f, {{matching_vis, part_vis}}, mutual_exclusivity,
                       visibility, area_estimator, pass),
      IsOkAndHolds(FoldsMatch({{{matching_vis}, part_vis}})));
  EXPECT_THAT(
      SelectGraphFolds(f, {{part_vis, matching_vis}}, mutual_exclusivity,
                       visibility, area_estimator, pass),
      IsOkAndHolds(FoldsMatch({{{part_vis}, matching_vis}})));
}

// Runs `ResourceSharingPass` on `f` using `ProfitabilityGuard::kInDegree`,
// `DecomposedMulSetup::kMinAreaSavings` (1.0), `MulWeightedMockAreaEstimator`,
// and the `unit` delay estimator.
absl::StatusOr<bool> RunWithMockAreaAndUnitDelay(
    FunctionBase* f,
    uint64_t max_delay_increase = ResourceSharingPass::kDefaultMaxDelayIncrease,
    double min_area_savings = DecomposedMulSetup::kMinAreaSavings) {
  MulWeightedMockAreaEstimator area_estimator;
  OptimizationPassOptions opts;
  opts.enable_resource_sharing = true;
  opts.area_estimator = &area_estimator;
  XLS_ASSIGN_OR_RETURN(opts.delay_estimator, GetDelayEstimator("unit"));
  PassResults results;
  OptimizationContext context;
  ResourceSharingPass pass(
      ResourceSharingPass::ProfitabilityGuard::kInDegree, min_area_savings,
      ResourceSharingPass::kDefaultMaxDelaySpreadSquared, max_delay_increase);
  return pass.RunOnFunctionBase(f, opts, &results, context);
}

// 3-way `select` with cross-sign wide multiplies (`wide_s -> wide_u` promotes
// `wide_u` to `smul(6, 6) -> u10`, decomposing into three 3x3 -> u6 and one
// 3x3 -> u4 unsigned multiplies) and three concurrent 3x3 -> u6 `mid`
// multiplies on the default arm.
absl::StatusOr<Function*> BuildCrossSignMulFunction(Package* p,
                                                    std::string_view fn_name,
                                                    bool delay_wide_s = false) {
  FunctionBuilder fb(fn_name, p);
  Type* u3 = p->GetBitsType(3);
  Type* u4 = p->GetBitsType(4);
  Type* u5 = p->GetBitsType(5);
  BValue wide_u = fb.UMul(fb.Param("ua", u5), fb.Param("ub", u5),
                          /*result_width=*/10);
  BValue sa = fb.Param("sa", u4);
  BValue wide_s = fb.SMul(delay_wide_s ? fb.Not(sa) : sa, fb.Param("sb", u4),
                          /*result_width=*/8);
  BValue mid_sum;
  for (int i = 0; i < 3; ++i) {
    BValue m = fb.UMul(fb.Param("ma" + std::to_string(i), u3),
                       fb.Param("mb" + std::to_string(i), u3),
                       /*result_width=*/6);
    mid_sum = i == 0 ? m : fb.Add(mid_sum, m);
  }
  return fb.BuildWithReturnValue(fb.Select(
      fb.Param("sel", p->GetBitsType(2)), {wide_u, fb.SignExtend(wide_s, 10)},
      /*default_value=*/fb.ZeroExtend(mid_sum, 10)));
}

TEST_F(ResourceSharingPassTest,
       FoldWideSourcesBeforeDecomposingDestinationForNarrowSources) {
  // Same-op wide sources (`big_b`, `big_c`) fold into `big_a` first, then
  // `big_a` decomposes to absorb 4 concurrent narrow sources in a single pass.
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        DecomposedMulSetup tc,
        DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/4));
    ScopedVerifyEquivalence sve(tc.f);
    EXPECT_THAT(RunWithMockAreaAndUnitDelay(tc.f), IsOkAndHolds(true));
    EXPECT_EQ(NumberOfMultiplications(tc.f), 4);
    EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 4), 4);
  }

  // Cross-sign wide source (`smul`) folds into `umul` destination (promoting
  // it to `smul(6,6)->10`), then decomposes into 4 unsigned quarter
  // multipliers absorbing all 3 `mid` sources in a single pass. With 3 `mid`
  // multiplies, decomposition beats undecomposed `{wide_s, mid0} -> wide_u`
  // only when `ComputeDecompOverheads` evaluates `comp->mapping->src()` (area
  // 144) rather than `wide_u` (area 100).
  {
    auto p = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             BuildCrossSignMulFunction(p.get(), TestName()));
    ScopedVerifyEquivalence sve(f);
    EXPECT_THAT(RunWithMockAreaAndUnitDelay(f), IsOkAndHolds(true));
    EXPECT_EQ(NumberOfMultiplications(f), 4);
    EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 6), 3);
    EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 4), 1);
    EXPECT_EQ(NumberOfNodes(f, {Op::kSMul}), 0);
  }
}

TEST_F(ResourceSharingPassTest,
       DecomposedDestinationExcludesSourcesConflictingWithPriorSources) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u2 = p->GetBitsType(2);
  Type* u4 = p->GetBitsType(4);
  auto umul = [&](std::string_view name, Type* t, int w) {
    return fb.UMul(fb.Param(std::string(name) + "a", t),
                   fb.Param(std::string(name) + "b", t), w);
  };
  BValue big_a = umul("a", u4, 8);
  BValue big_b = umul("b", u4, 8);
  // `sb` is active alongside `big_b`, so it is mutually exclusive with `big_a`
  // and `s0..s3` but NOT with `big_b`.
  BValue b_branch = fb.Add(big_b, fb.ZeroExtend(umul("sb", u2, 4), 8));
  BValue small_sum = umul("s0", u2, 4);
  for (int i = 1; i < 4; ++i) {
    small_sum = fb.Add(small_sum, umul("s" + std::to_string(i), u2, 4));
  }
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Select(
          fb.Param("sel", u2), {big_a, b_branch, fb.ZeroExtend(small_sum, 8),
                                fb.Literal(UBits(0, 8))})));

  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(RunWithMockAreaAndUnitDelay(f), IsOkAndHolds(true));
  // `big_b` merges into `big_a`, which decomposes into 4 parts absorbing
  // `s0..s3`, while `sb` stays separate (5 quarter muls total).
  EXPECT_EQ(NumberOfMultiplications(f), 5);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 4), 5);
}

TEST_F(ResourceSharingPassTest,
       DestinationDecompositionNotSubsidizedByPriorUndecomposedFold) {
  // With only one narrow source, decomposing the destination after its
  // undecomposed fold has negative margin and must not be subsidized by it.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/1));
  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(RunWithMockAreaAndUnitDelay(tc.f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(tc.f), 1);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 8), 1);
}

TEST_F(ResourceSharingPassTest,
       DestinationDecompositionPrunedByDelayBudgetFallsBackToUndecomposed) {
  // Each `small` multiply in `DecomposedMulSetup` has `delay_increase = 1`
  // relative to `big_a`. With budget 1, at most one `small` fold fits, failing
  // decomposition overhead and falling back to undecomposed folding.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      DecomposedMulSetup tc,
      DecomposedMulSetup::Create(p.get(), TestName(), /*num_small=*/4));
  ScopedVerifyEquivalence sve(tc.f);
  EXPECT_THAT(RunWithMockAreaAndUnitDelay(tc.f, /*max_delay_increase=*/1),
              IsOkAndHolds(true));
  // `big_a` is not decomposed; `big_b`, `big_c`, and one `small` fold into
  // `big_a`, leaving 1 wide umul and 3 narrow umuls.
  EXPECT_EQ(NumberOfMultiplications(tc.f), 4);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 8), 1);
  EXPECT_EQ(CountNodesWithWidth(tc.f, Op::kUMul, 4), 3);

  // When a prerequisite promoting fold (`wide_s -> wide_u`, delayed by `Not`)
  // exceeds `max_delay_increase = 0`, its follow-up promoted decomposition
  // (which has 0 delay increase on `mid`) must also be pruned rather than
  // failing in `PerformFoldingActions` with a type mismatch.
  {
    auto p2 = CreatePackage();
    XLS_ASSERT_OK_AND_ASSIGN(
        Function * f,
        BuildCrossSignMulFunction(p2.get(), TestName() + "_promoted",
                                  /*delay_wide_s=*/true));
    ScopedVerifyEquivalence cross_sve(f);
    XLS_ASSERT_OK(
        RunWithMockAreaAndUnitDelay(f, /*max_delay_increase=*/0).status());
    EXPECT_EQ(CountNodesWithWidth(f, Op::kSMul, 8), 1);
    EXPECT_EQ(CountNodesWithWidth(f, Op::kSMul, 10), 0);
  }
}

TEST_F(ResourceSharingPassTest,
       ComputeFoldingGraphDecomposesAndDeduplicatesPromotedDestinations) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue ua = fb.Param("ua", p->GetBitsType(5));
  BValue sa = fb.Param("sa", p->GetBitsType(4));
  BValue ma = fb.Param("ma", p->GetBitsType(3));
  BValue wide_u = fb.UMul(ua, ua, /*result_width=*/10);
  // Both `wide_s0 -> wide_u` and `wide_s1 -> wide_u` synthesize an equivalent
  // promoted `smul(6, 6) -> u10`.
  BValue wide_s0 = fb.SMul(sa, sa, /*result_width=*/8);
  BValue wide_s1 = fb.SMul(sa, sa, /*result_width=*/8);
  BValue mid0 = fb.UMul(ma, ma, /*result_width=*/6);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(
          fb.Select(fb.Param("sel", p->GetBitsType(2)),
                    {wide_u, fb.SignExtend(wide_s0, 10),
                     fb.SignExtend(wide_s1, 10), fb.ZeroExtend(mid0, 10)})));

  // Equivalent promoted destinations are deduplicated, and the resulting edges
  // survive LegalizeBinaryFoldingActions, NaryFoldingAction::Clone (even after
  // FoldingGraph destruction), and PerformFoldingActions.
  std::vector<std::unique_ptr<NaryFoldingAction>> legalized;
  {
    OptimizationContext context;
    XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::FunctionFoldingGraph fg,
                             ResourceSharingPass::ComputeFoldingGraph(
                                 f, context, [](Node*) { return true; }));
    absl::flat_hash_set<Node*> promoted_srcs;
    absl::flat_hash_set<FunctionBase*> promoted_decomp_fns;
    BinaryFoldingAction* wide_edge = nullptr;
    BinaryFoldingAction* mid_edge = nullptr;
    for (BinaryFoldingAction* edge : fg.graph->GetEdges()) {
      if (edge->GetTo() != wide_u.node()) {
        continue;
      }
      if (!edge->to_composition().has_value() &&
          edge->GetFrom() == wide_s0.node()) {
        wide_edge = edge;
      } else if (edge->to_composition().has_value() &&
                 !edge->to_composition()->mapping->src()->IsDefinitelyEqualTo(
                     wide_u.node())) {
        promoted_srcs.insert(edge->to_composition()->mapping->src());
        promoted_decomp_fns.insert(
            edge->to_composition()->part->function_base());
        if (mid_edge == nullptr && edge->GetFrom() == mid0.node() &&
            edge->to_composition()->part->op() == Op::kUMul) {
          mid_edge = edge;
        }
      }
    }
    EXPECT_EQ(promoted_srcs.size(), 1);
    EXPECT_EQ(promoted_decomp_fns.size(), 2);
    ASSERT_NE(wide_edge, nullptr);
    ASSERT_NE(mid_edge, nullptr);

    BitWidthMockAreaEstimator area_estimator;
    bool modified = false;
    XLS_ASSERT_OK_AND_ASSIGN(
        std::tie(legalized, modified),
        ResourceSharingPass::LegalizeBinaryFoldingActions(
            f, {wide_edge, mid_edge}, fg.mutual_exclusivity, fg.visibility,
            GetNodeEquivalenceMapper(), area_estimator));
    EXPECT_FALSE(modified);
    ASSERT_EQ(legalized.size(), 2);
  }

  // `fg` is now destroyed; cloning and transforming must still succeed because
  // `EquivalenceMapping` keeps the temporary promoted destination alive.
  absl::flat_hash_map<Node*, Node*> identity_map;
  for (Node* n : f->nodes()) {
    identity_map[n] = n;
  }
  std::vector<std::unique_ptr<NaryFoldingAction>> cloned;
  for (const std::unique_ptr<NaryFoldingAction>& action : legalized) {
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<NaryFoldingAction> c,
                             NaryFoldingAction::Clone(*action, identity_map));
    cloned.push_back(std::move(c));
  }
  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses vis,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(ResourceSharingPass::PerformFoldingActions(f, vis, cloned),
              IsOkAndHolds(SizeIs(2)));
  // Decomposed smul(6,6)->10 yields 3x u6 + 1x u4 umuls (absorbing mid0), plus
  // untouched wide_s1 (1x smul(8)) = 5 total.
  EXPECT_EQ(NumberOfMultiplications(f), 5);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 6), 3);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kUMul, 4), 1);
  EXPECT_EQ(CountNodesWithWidth(f, Op::kSMul, 8), 1);
}

TEST_F(ResourceSharingPassTest,
       DecomposedDestinationVisibilityAgainstPriorSources) {
  // `small_ok` is provably exclusive to `{big_a, big_b}` via 1 edge in the DAG,
  // while `small0` needs 2 edges, one for each of `big_a` and `big_b`. We use
  // this to force dropping `small0` from one chain of folds.
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel0 = fb.Param("sel0", p->GetBitsType(2));
  BValue sel1 = fb.Param("sel1", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue big_a = fb.UMul(y, y, /*result_width=*/8);
  BValue big_b = fb.UMul(y, y, /*result_width=*/8);
  BValue small0 = fb.UMul(x, x, /*result_width=*/4);
  BValue small_ok = fb.UMul(x, x, /*result_width=*/4);
  BValue small_dst = fb.UMul(x, x, /*result_width=*/4);
  BValue inner = fb.PrioritySelect(sel1, {big_b},
                                   /*default_value=*/fb.ZeroExtend(small0, 8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Select(
                               sel0, {big_a, inner, fb.ZeroExtend(small_ok, 8),
                                      fb.ZeroExtend(small_dst, 8)})));

  const ResourceSharingPass::Config& defaults =
      ResourceSharingPass::kDefaultConfig;
  ResourceSharingPass::Config config{
      .min_area_savings = defaults.min_area_savings,
      .max_delay_spread_squared = defaults.max_delay_spread_squared,
      .max_delay_increase = defaults.max_delay_increase,
      .max_delay_increase_per_fold = defaults.max_delay_increase_per_fold,
      .max_edges_to_handle = 1,
      .max_complexity_for_edge_in_general_visibility_analysis =
          defaults.max_complexity_for_edge_in_general_visibility_analysis,
      .max_complexity_for_bdd_engine = defaults.max_complexity_for_bdd_engine,
  };
  OptimizationContext context;
  XLS_ASSERT_OK_AND_ASSIGN(
      ResourceSharingPass::VisibilityAnalyses visibility,
      ResourceSharingPass::VisibilityAnalyses::Create(f, config));
  XLS_ASSERT_OK_AND_ASSIGN(
      absl::btree_set<ResourceSharingPass::MutuallyExclPair> mutual_exclusivity,
      ResourceSharingPass::ComputeMutualExclusionAnalysis(
          f, context, [](Node*) { return true; }, visibility));
  XLS_ASSERT_OK_AND_ASSIGN(CompositionPart a_part0,
                           DecomposeFirstPart(big_a.node(), Op::kUMul));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<NaryFoldingAction>> actions,
      MakeNaryFolds({
          {{NodeVisibility{.node = big_b.node()}},
           NodeVisibility{.node = big_a.node()}},
          {{NodeVisibility{.node = small0.node()},
            NodeVisibility{.node = small_ok.node()}},
           NodeVisibility{.node = big_a.node(), .composition = a_part0},
           /*area_saved=*/100.0},
          {{NodeVisibility{.node = small0.node()}},
           NodeVisibility{.node = small_dst.node()}},
      }));
  // With `max_edges_to_handle = 1`, inline visibility recomputation drops
  // `small0` (needs 2 edges) while keeping `small_ok` (1 edge), deducts
  // `small0`'s area, and leaves `small0` uncommitted for `small0 -> small_dst`.
  MulWeightedMockAreaEstimator area_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto res, ResourceSharingPass::LegalizeSequenceOfFolding(
                    actions, mutual_exclusivity, *visibility.nda_backwards,
                    area_estimator, config, visibility));
  EXPECT_TRUE(res.second);
  EXPECT_THAT(
      res.first,
      FoldsMatch({
          {{NodeVisibility{.node = big_b.node()}},
           NodeVisibility{.node = big_a.node()}},
          {{NodeVisibility{.node = small_ok.node()}},
           NodeVisibility{.node = big_a.node(), .composition = a_part0}},
          {{NodeVisibility{.node = small0.node()}},
           NodeVisibility{.node = small_dst.node()}},
      }));
  EXPECT_DOUBLE_EQ(res.first[1]->area_saved(), 84.0);
}

void IrFuzzResourceSharing(FuzzPackageWithArgs fuzz_package_with_args) {
  ResourceSharingPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzResourceSharing)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace

}  // namespace xls
