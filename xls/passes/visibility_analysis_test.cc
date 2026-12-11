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

#include "xls/passes/visibility_analysis.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/binary_decision_diagram.h"
#include "xls/ir/bits.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/passes/bdd_evaluator.h"
#include "xls/passes/bdd_query_engine.h"
#include "xls/passes/node_dependency_analysis.h"
#include "xls/passes/post_dominator_analysis.h"
#include "xls/passes/query_engine.h"

namespace xls {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

using OperandNode = OperandVisibilityAnalysis::OperandNode;

class VisibilityAnalysisTest : public IrTestBase {
 protected:
  absl::StatusOr<BddNodeIndex> GetNodeBit(Node* node, uint32_t bit_index,
                                          BddQueryEngine& bdd_query_engine) {
    std::optional<BddNodeIndex> bit =
        bdd_query_engine.GetBddNodeOrVariable(TreeBitLocation(node, bit_index));
    if (!bit.has_value()) {
      return absl::InternalError(
          absl::StrCat("Bit not found: ", node->GetName(), bit_index));
    }
    return *bit;
  }

  absl::StatusOr<std::vector<BddNodeIndex>> GetNodeBits(
      Node* node, BddQueryEngine& bdd_query_engine) {
    std::vector<BddNodeIndex> bits;
    bits.reserve(node->BitCountOrDie());
    for (int i = 0; i < node->BitCountOrDie(); ++i) {
      XLS_ASSIGN_OR_RETURN(BddNodeIndex bit,
                           GetNodeBit(node, i, bdd_query_engine));
      bits.push_back(bit);
    }
    return bits;
  }

  absl::StatusOr<std::vector<SaturatingBddNodeIndex>> GetSaturatingNodeBits(
      Node* node, BddQueryEngine& bdd_query_engine) {
    std::vector<SaturatingBddNodeIndex> bits;
    bits.reserve(node->BitCountOrDie());
    for (int i = 0; i < node->BitCountOrDie(); ++i) {
      XLS_ASSIGN_OR_RETURN(BddNodeIndex bit,
                           GetNodeBit(node, i, bdd_query_engine));
      bits.push_back(bit);
    }
    return bits;
  }

  absl::StatusOr<BddNodeIndex> AllZeros(Node* node,
                                        BddQueryEngine& bdd_query_engine) {
    BddNodeIndex not_node = bdd_query_engine.bdd().one();
    for (int i = 0; i < node->BitCountOrDie(); ++i) {
      XLS_ASSIGN_OR_RETURN(BddNodeIndex bit,
                           GetNodeBit(node, i, bdd_query_engine));
      not_node =
          bdd_query_engine.bdd().And(not_node, bdd_query_engine.bdd().Not(bit));
    }
    return not_node;
  }

  absl::StatusOr<BddNodeIndex> AllOnes(Node* node,
                                       BddQueryEngine& bdd_query_engine) {
    BddNodeIndex all_ones = bdd_query_engine.bdd().one();
    for (int i = 0; i < node->BitCountOrDie(); ++i) {
      XLS_ASSIGN_OR_RETURN(BddNodeIndex bit,
                           GetNodeBit(node, i, bdd_query_engine));
      all_ones = bdd_query_engine.bdd().And(all_ones, bit);
    }
    return all_ones;
  }

  struct VisibilityAnalyses {
    std::unique_ptr<NodeForwardDependencyAnalysis> nda;
    std::unique_ptr<LazyPostDominatorAnalysis> post_dom;
    std::unique_ptr<BddQueryEngine> bdd_engine;
    std::unique_ptr<OperandVisibilityAnalysis> operand_visibility;
    std::unique_ptr<VisibilityAnalysis> visibility;
  };

  absl::StatusOr<VisibilityAnalyses> CreateVisibilityAnalyses(FunctionBase* f) {
    VisibilityAnalyses analyses;
    analyses.nda = std::make_unique<NodeForwardDependencyAnalysis>();
    XLS_RETURN_IF_ERROR(analyses.nda->Attach(f).status());
    analyses.post_dom = std::make_unique<LazyPostDominatorAnalysis>();
    XLS_RETURN_IF_ERROR(analyses.post_dom->Attach(f).status());
    analyses.bdd_engine = BddQueryEngine::MakeDefault();
    XLS_RETURN_IF_ERROR(analyses.bdd_engine->Populate(f).status());
    XLS_ASSIGN_OR_RETURN(OperandVisibilityAnalysis op_vis,
                         OperandVisibilityAnalysis::Create(
                             analyses.nda.get(), analyses.bdd_engine.get()));
    analyses.operand_visibility =
        std::make_unique<OperandVisibilityAnalysis>(std::move(op_vis));
    XLS_ASSIGN_OR_RETURN(
        analyses.visibility,
        VisibilityAnalysis::Create(analyses.operand_visibility.get(),
                                   analyses.bdd_engine.get(),
                                   analyses.post_dom.get()));
    return analyses;
  }

  struct SingleSelectVisibilityAnalyses {
    std::unique_ptr<NodeForwardDependencyAnalysis> nda;
    std::unique_ptr<BddQueryEngine> bdd_engine;
    std::unique_ptr<OperandVisibilityAnalysis> operand_visibility;
    std::unique_ptr<SingleSelectVisibilityAnalysis> visibility;
  };

  absl::StatusOr<SingleSelectVisibilityAnalyses>
  CreateSingleSelectVisibilityAnalyses(FunctionBase* f) {
    SingleSelectVisibilityAnalyses analyses;
    analyses.nda = std::make_unique<NodeForwardDependencyAnalysis>();
    XLS_RETURN_IF_ERROR(analyses.nda->Attach(f).status());
    analyses.bdd_engine = BddQueryEngine::MakeDefault();
    XLS_RETURN_IF_ERROR(analyses.bdd_engine->Populate(f).status());
    XLS_ASSIGN_OR_RETURN(OperandVisibilityAnalysis op_vis,
                         OperandVisibilityAnalysis::Create(
                             analyses.nda.get(), analyses.bdd_engine.get()));
    analyses.operand_visibility =
        std::make_unique<OperandVisibilityAnalysis>(std::move(op_vis));
    XLS_ASSIGN_OR_RETURN(analyses.visibility,
                         SingleSelectVisibilityAnalysis::Create(
                             analyses.operand_visibility.get(),
                             analyses.nda.get(), analyses.bdd_engine.get()));
    return analyses;
  }
};

class OperandVisibilityAnalysisTallyComputations
    : public OperandVisibilityAnalysis {
 public:
  OperandVisibilityAnalysisTallyComputations(
      const NodeForwardDependencyAnalysis* nda,
      const BddQueryEngine* bdd_query_engine)
      : OperandVisibilityAnalysis(
            nda, bdd_query_engine,
            OperandVisibilityAnalysis::kDefaultTermLimitForNodeToUserEdge) {}

  mutable int64_t computations_ = 0;

 protected:
  BddNodeIndex OperandVisibilityThroughNode(OperandNode& pair) const override {
    if (!pair_to_op_vis_.contains(pair)) {
      computations_++;
    }
    return OperandVisibilityAnalysis::OperandVisibilityThroughNode(pair);
  }
};

class VisibilityAnalysisTallyComputations : public VisibilityAnalysis {
 public:
  VisibilityAnalysisTallyComputations(
      const OperandVisibilityAnalysis* operand_vis,
      const BddQueryEngine* bdd_query_engine,
      const LazyPostDominatorAnalysis* post_dom_analysis)
      : VisibilityAnalysis(operand_vis, bdd_query_engine, post_dom_analysis) {}

  mutable int64_t computations_ = 0;

 protected:
  NodeVisibility ComputeInfo(
      Node* node,
      absl::Span<const NodeVisibility* const> user_infos) const override {
    computations_++;
    return VisibilityAnalysis::ComputeInfo(node, user_infos);
  }
};

TEST_F(VisibilityAnalysisTest, VisibilityCaches) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue d = fb.Param("d", p->GetBitsType(1));
  BValue ab = fb.And(a, b);
  BValue abc = fb.And(ab, c);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(abc));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));
  std::unique_ptr<BddQueryEngine> bdd_engine = BddQueryEngine::MakeDefault();
  XLS_ASSERT_OK(bdd_engine->Populate(f));
  BinaryDecisionDiagram& bdd = bdd_engine->bdd();
  OperandVisibilityAnalysisTallyComputations op_vis(&nda, bdd_engine.get());
  XLS_ASSERT_OK(op_vis.Attach(f));
  std::unique_ptr<VisibilityAnalysisTallyComputations> visibility =
      std::make_unique<VisibilityAnalysisTallyComputations>(
          &op_vis, bdd_engine.get(), &post_dom);
  XLS_ASSERT_OK(visibility->Attach(f));

  XLS_ASSERT_OK_AND_ASSIGN(auto b_bit, GetNodeBit(b.node(), 0, *bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(auto c_bit, GetNodeBit(c.node(), 0, *bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(auto d_bit, GetNodeBit(d.node(), 0, *bdd_engine));

  BddNodeIndex abc_visible = visibility->GetInfo(abc.node())->visibility;
  EXPECT_EQ(abc_visible, bdd.one());
  EXPECT_EQ(op_vis.computations_, 0);
  EXPECT_EQ(visibility->computations_, 1);
  BddNodeIndex ab_visible = visibility->GetInfo(ab.node())->visibility;
  EXPECT_EQ(ab_visible, c_bit);
  EXPECT_EQ(op_vis.computations_, 1);
  EXPECT_EQ(visibility->computations_, 2);
  BddNodeIndex a_visible = visibility->GetInfo(a.node())->visibility;
  EXPECT_EQ(a_visible, bdd.And(b_bit, c_bit));
  EXPECT_EQ(op_vis.computations_, 2);
  EXPECT_EQ(visibility->computations_, 3);

  XLS_ASSERT_OK_AND_ASSIGN(
      Node * abcd,
      f->MakeNode<NaryOp>(SourceInfo(),
                          std::vector<Node*>{abc.node(), d.node()}, Op::kAnd));
  XLS_ASSERT_OK(f->set_return_value(abcd));

  abc_visible = visibility->GetInfo(abc.node())->visibility;
  EXPECT_EQ(abc_visible, d_bit);
  EXPECT_EQ(op_vis.computations_, 3);
  // Recomputing visibility on 'abcd' and then 'abc' costs two computations:
  EXPECT_EQ(visibility->computations_, 5);
  BddNodeIndex abcd_visible = visibility->GetInfo(abcd)->visibility;
  EXPECT_EQ(abcd_visible, bdd.one());
  // op visibility is already cached for all 3 non-terminal nodes:
  EXPECT_EQ(op_vis.computations_, 3);
  EXPECT_EQ(visibility->computations_, 5);
  a_visible = visibility->GetInfo(a.node())->visibility;
  EXPECT_EQ(a_visible, bdd.And(bdd.And(b_bit, c_bit), d_bit));
  EXPECT_EQ(op_vis.computations_, 3);
  // Recomputing visibility on 'ab' and then 'a' costs two computations:
  EXPECT_EQ(visibility->computations_, 7);
}

TEST_F(VisibilityAnalysisTest, VisibilityInvalidates) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue d = fb.Param("d", p->GetBitsType(1));
  BValue e = fb.Param("e", p->GetBitsType(1));
  BValue ab = fb.And(a, b);
  BValue abc = fb.And(ab, c);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(abc));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex b_bit,
                           GetNodeBit(b.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex c_bit,
                           GetNodeBit(c.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex d_bit,
                           GetNodeBit(d.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex e_bit,
                           GetNodeBit(e.node(), 0, *analyses.bdd_engine));

  VLOG(3) << "b_bit: " << bdd.ToStringDnf(b_bit);
  VLOG(3) << "c_bit: " << bdd.ToStringDnf(c_bit);
  VLOG(3) << "d_bit: " << bdd.ToStringDnf(d_bit);
  VLOG(3) << "e_bit: " << bdd.ToStringDnf(e_bit);

  BddNodeIndex a_visible = analyses.visibility->GetInfo(a.node())->visibility;
  VLOG(3) << "a_visible 0: " << bdd.ToStringDnf(a_visible);
  EXPECT_EQ(a_visible, bdd.And(b_bit, c_bit));
  ab.node()->ReplaceOperand(b.node(), d.node());
  a_visible = analyses.visibility->GetInfo(a.node())->visibility;
  VLOG(3) << "a_visible 1: " << bdd.ToStringDnf(a_visible);
  EXPECT_EQ(a_visible, bdd.And(d_bit, c_bit));
  abc.node()->ReplaceOperand(c.node(), e.node());
  a_visible = analyses.visibility->GetInfo(a.node())->visibility;
  VLOG(3) << "a_visible 2: " << bdd.ToStringDnf(a_visible);
  EXPECT_EQ(a_visible, bdd.And(d_bit, e_bit));
}

TEST_F(VisibilityAnalysisTest, NodeImpactOnVisibilityViaBooleanGuards) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue op = fb.Param("op", p->GetBitsType(4));
  BValue and_guard = fb.And({x, op});
  BValue or_guard = fb.Or({x, fb.SignExtend(fb.BitSlice(op, 0, 1), 4)});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(fb.Tuple({and_guard, or_guard})));

  NodeImpactOnVisibilityAnalysis nia;
  XLS_ASSERT_OK(nia.Attach(f));
  EXPECT_EQ(nia.NodeImpactOnVisibility(x.node()), 2);
  EXPECT_EQ(nia.NodeImpactOnVisibility(op.node()), 2);
  EXPECT_EQ(nia.NodeImpactOnVisibility(and_guard.node()), 0);
  EXPECT_EQ(nia.NodeImpactOnVisibility(or_guard.node()), 0);
}

TEST_F(VisibilityAnalysisTest, NodeImpactOnVisibilityViaSelects) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue op = fb.Param("op", p->GetBitsType(4));
  BValue select_guard =
      fb.Select(fb.ZeroExtend(op, 10), std::vector<BValue>{x, x, x, x}, x);
  BValue prio_guard = fb.PrioritySelect(
      fb.Concat({fb.Eq(fb.BitSlice(op, 0, 1), fb.Literal(UBits(1, 1))),
                 fb.Ne(fb.BitSlice(op, 1, 1), fb.Literal(UBits(0, 1)))}),
      {x, x}, x);
  BValue one_hot_guard =
      fb.OneHotSelect(fb.BitSlice(op, 0, 3), std::vector<BValue>{x, x, x});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(
                  fb.Tuple({select_guard, prio_guard, one_hot_guard})));

  NodeImpactOnVisibilityAnalysis nia;
  XLS_ASSERT_OK(nia.Attach(f));
  EXPECT_EQ(nia.NodeImpactOnVisibility(x.node()), 0);
  // impact = num_cases + default, if any
  int64_t impact_via_select = 4 + 1;
  // impact = paths_to_selector * (num_cases + default)
  int64_t impact_via_priority_select = 2 * (2 + 1);
  // impact = num_cases (no default on OneHotSelect)
  int64_t impact_via_one_hot_select = 3;
  EXPECT_EQ(nia.NodeImpactOnVisibility(op.node()),
            impact_via_select + impact_via_priority_select +
                impact_via_one_hot_select);
  EXPECT_EQ(nia.NodeImpactOnVisibility(select_guard.node()), 0);
  EXPECT_EQ(nia.NodeImpactOnVisibility(prio_guard.node()), 0);
  EXPECT_EQ(nia.NodeImpactOnVisibility(one_hot_guard.node()), 0);
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughPrioritySelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("y", p->GetBitsType(2));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.PrioritySelect(selector, {x, add}, x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  BddNodeIndex and_visible =
      analyses.visibility->GetInfo(add.node())->visibility;

  // the selector bit determines the visibility of add
  XLS_ASSERT_OK_AND_ASSIGN(
      BddNodeIndex prev_case_bit,
      GetNodeBit(selector.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      BddNodeIndex selector_bit,
      GetNodeBit(selector.node(), 1, *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(prev_case_bit, bdd.Not(and_visible)), bdd.one());
  EXPECT_EQ(bdd.Implies(bdd.Not(selector_bit), bdd.Not(and_visible)),
            bdd.one());
  EXPECT_EQ(
      bdd.Implies(bdd.And(bdd.Not(prev_case_bit), selector_bit), and_visible),
      bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("y", p->GetBitsType(2));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue sub = fb.Subtract(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.Select(selector, {add, sub}, x);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  BddNodeIndex add_visible =
      analyses.visibility->GetInfo(add.node())->visibility;
  BddNodeIndex sub_visible =
      analyses.visibility->GetInfo(sub.node())->visibility;

  XLS_ASSERT_OK_AND_ASSIGN(std::vector<BddNodeIndex> selector_bits,
                           GetNodeBits(selector.node(), *analyses.bdd_engine));
  EXPECT_EQ(
      bdd.Implies(bdd.And(bdd.Not(selector_bits[0]), bdd.Not(selector_bits[1])),
                  bdd.And(add_visible, bdd.Not(sub_visible))),
      bdd.one());
  EXPECT_EQ(bdd.Implies(bdd.And(selector_bits[0], bdd.Not(selector_bits[1])),
                        bdd.And(sub_visible, bdd.Not(add_visible))),
            bdd.one());
  EXPECT_EQ(
      bdd.Implies(selector_bits[1], bdd.Not(bdd.Or(add_visible, sub_visible))),
      bdd.one());
}

TEST_F(VisibilityAnalysisTest,
       VisibilityThroughSelectWithEmptyCases64BitSelector) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("selector", p->GetBitsType(64));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.Select(selector, absl::Span<const BValue>{}, add);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                add.node(), select.node()),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(add.node())->visibility, bdd.one());
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                selector.node(), select.node()),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest,
       VisibilityThroughSelectWithEmptyCases65BitSelector) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("selector", p->GetBitsType(65));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.Select(selector, absl::Span<const BValue>{}, add);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                add.node(), select.node()),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(add.node())->visibility, bdd.one());
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                selector.node(), select.node()),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest,
       VisibilityThroughSelectWithEmptyCasesZeroBitSelector) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("selector", p->GetBitsType(0));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.Select(selector, absl::Span<const BValue>{}, add);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                add.node(), select.node()),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(add.node())->visibility, bdd.one());
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                selector.node(), select.node()),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest,
       VisibilityThroughSelectWithEmptyCasesTwoBitSelector) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("selector", p->GetBitsType(2));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.Select(selector, absl::Span<const BValue>{}, add);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                add.node(), select.node()),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(add.node())->visibility, bdd.one());
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                selector.node(), select.node()),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughPrioritySelectWithEmptyCases) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue selector = fb.Param("selector", p->GetBitsType(0));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue select = fb.PrioritySelect(selector, /*cases=*/{}, add);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                add.node(), select.node()),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(add.node())->visibility, bdd.one());
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                selector.node(), select.node()),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughAnd) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue y = fb.Param("y", p->GetBitsType(2));
  BValue z = fb.Param("z", p->GetBitsType(2));
  BValue and_xy = fb.And(x, y);
  BValue and_xyz = fb.And(and_xy, z);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(and_xyz));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  BddNodeIndex z_visible = analyses.visibility->GetInfo(z.node())->visibility;

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex not_y,
                           AllZeros(y.node(), *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(not_y, bdd.Not(z_visible)), bdd.one());
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex not_x,
                           AllZeros(y.node(), *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(not_x, bdd.Not(z_visible)), bdd.one());

  // if x and y are both not all zeros, z is visible
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex x_bit_0,
                           GetNodeBit(x.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex y_bit_0,
                           GetNodeBit(y.node(), 0, *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(bdd.And(x_bit_0, y_bit_0), z_visible), bdd.one());
  EXPECT_NE(bdd.Implies(x_bit_0, z_visible), bdd.one());
  EXPECT_NE(bdd.Implies(x_bit_0, bdd.Not(z_visible)), bdd.one());
  EXPECT_NE(bdd.Implies(y_bit_0, z_visible), bdd.one());
  EXPECT_NE(bdd.Implies(y_bit_0, bdd.Not(z_visible)), bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughAndStableSortTieBreaker) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue and_xab = fb.And({x, a, b});
  BValue and_xba = fb.And({x, b, a});
  BValue out = fb.Concat({and_xab, and_xba});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(out));
  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  std::unique_ptr<BddQueryEngine> bdd_engine = BddQueryEngine::MakeDefault();
  XLS_ASSERT_OK(bdd_engine->Populate(f));
  // Both params a and b have complexity 2, and a & b has complexity 3.
  // With edge_term_limit = 2, only the first sorted operand fits.
  XLS_ASSERT_OK_AND_ASSIGN(OperandVisibilityAnalysis operand_visibility,
                           OperandVisibilityAnalysis::Create(
                               /*edge_term_limit=*/2, &nda, bdd_engine.get()));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex a_bit,
                           GetNodeBit(a.node(), 0, *bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex b_bit,
                           GetNodeBit(b.node(), 0, *bdd_engine));
  // For and(x, a, b): 'a' is first, fits the limit, and 'b' is dropped.
  EXPECT_EQ(
      operand_visibility.OperandVisibilityThroughNode(x.node(), and_xab.node()),
      a_bit);
  // For and(x, b, a): 'b' is first, fits the limit, and 'a' is dropped.
  EXPECT_EQ(
      operand_visibility.OperandVisibilityThroughNode(x.node(), and_xba.node()),
      b_bit);
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughPredicate) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(4));
  BReceiveChannel b_in = pb.AddInputChannel("b_in", p->GetBitsType(4));
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(4));
  auto a_in_val = pb.Receive(a_in, SourceInfo(), "a_in_val");
  auto add = pb.Add(a_in_val, pb.Literal(UBits(1, 4)));
  // The predicate depends on b_in_val
  auto b_in_val = pb.Receive(b_in, SourceInfo(), "b_in_val");
  auto le_3 = pb.ULe(b_in_val, pb.Literal(UBits(3, 4)));
  // The add is visible if le_3. The `b_in_val` is always visible because it is
  // used by the predicate.
  pb.SendIf(out, le_3, add);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex le_3_bit_0,
                           GetNodeBit(le_3.node(), 0, *analyses.bdd_engine));
  // if `le_3` is true, the add is visible.
  EXPECT_EQ(bdd.Implies(le_3_bit_0,
                        analyses.visibility->GetInfo(add.node())->visibility),
            bdd.one());
  // `b_in_val` used by the send_if predicate is always visible
  EXPECT_EQ(analyses.visibility->GetInfo(b_in_val.node())->visibility,
            bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughOneHotSelect) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue selector = fb.Param("selector", p->GetBitsType(3));
  BValue add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue sub = fb.Subtract(y, fb.Literal(UBits(1, 4)));
  BValue sel_dep = fb.ZeroExtend(selector, 4);
  BValue select = fb.OneHotSelect(selector, {add, sub, add});
  BValue select_dep = fb.OneHotSelect(selector, {sel_dep, sub, sub});
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Tuple({select, select_dep})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();

  BddNodeIndex add_visible =
      analyses.visibility->GetInfo(add.node())->visibility;
  XLS_ASSERT_OK_AND_ASSIGN(
      BddNodeIndex sel_bit_0,
      GetNodeBit(selector.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      BddNodeIndex sel_bit_1,
      GetNodeBit(selector.node(), 1, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      BddNodeIndex sel_bit_2,
      GetNodeBit(selector.node(), 2, *analyses.bdd_engine));
  EXPECT_EQ(add_visible, bdd.Or(sel_bit_0, sel_bit_2));
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                sub.node(), select.node()),
            sel_bit_1);
  // Since `selector` is also the selector of `select_dep`, it is conservatively
  // treated as always used through `select_dep`.
  EXPECT_EQ(analyses.operand_visibility->OperandVisibilityThroughNode(
                selector.node(), select_dep.node()),
            bdd.one());

  std::vector<Node*> sources = {x.node()};
  EXPECT_THAT(IsVisibilityIndependentOf(*analyses.nda, add.node(),
                                        select.node(), sources),
              IsOkAndHolds(true));

  sources = {selector.node()};
  EXPECT_THAT(IsVisibilityIndependentOf(*analyses.nda, add.node(),
                                        select.node(), sources),
              IsOkAndHolds(false));

  EXPECT_THAT(analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                  add.node(), {sub.node()}, -1),
              IsOk());
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughReceiveIf) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(4));
  BReceiveChannel b_in = pb.AddInputChannel("b_in", p->GetBitsType(4));
  BReceiveChannel c_in = pb.AddInputChannel("c_in", p->GetBitsType(4));
  auto b_in_val = pb.Receive(b_in, SourceInfo(), "b_in_val");
  auto c_in_val = pb.Receive(c_in, SourceInfo(), "c_in_val");
  auto le_3 = pb.ULe(b_in_val, pb.Literal(UBits(3, 4)));
  auto rcv_if = pb.ReceiveIf(a_in, le_3, SourceInfo(), "rcv_if");
  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();

  Node* rcv_node = rcv_if.node()->operand(0);
  ASSERT_TRUE(rcv_node->Is<Receive>());

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex le_3_bit_0,
                           GetNodeBit(le_3.node(), 0, *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(le_3_bit_0,
                        analyses.visibility->GetInfo(rcv_node)->visibility),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(b_in_val.node())->visibility,
            bdd.one());

  std::vector<Node*> sources = {c_in_val.node()};
  EXPECT_THAT(
      IsVisibilityIndependentOf(*analyses.nda, le_3.node(), rcv_node, sources),
      IsOkAndHolds(true));

  sources = {b_in_val.node()};
  EXPECT_THAT(
      IsVisibilityIndependentOf(*analyses.nda, le_3.node(), rcv_node, sources),
      IsOkAndHolds(false));
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughNext) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BStateElement state =
      pb.StateElement("state", Value(UBits(0, 4)), /*non_synthesizable=*/false);
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(4));
  BReceiveChannel b_in = pb.AddInputChannel("b_in", p->GetBitsType(4));
  BReceiveChannel c_in = pb.AddInputChannel("c_in", p->GetBitsType(4));
  auto a_in_val = pb.Receive(a_in, SourceInfo(), "a_in_val");
  auto b_in_val = pb.Receive(b_in, SourceInfo(), "b_in_val");
  auto c_in_val = pb.Receive(c_in, SourceInfo(), "c_in_val");
  auto le_3 = pb.ULe(b_in_val, pb.Literal(UBits(3, 4)));
  auto next = pb.Next(state, a_in_val, le_3);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex le_3_bit_0,
                           GetNodeBit(le_3.node(), 0, *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(le_3_bit_0,
                        analyses.visibility->GetInfo(next.node())->visibility),
            bdd.one());
  EXPECT_EQ(analyses.visibility->GetInfo(b_in_val.node())->visibility,
            bdd.one());

  std::vector<Node*> sources = {c_in_val.node()};
  EXPECT_THAT(IsVisibilityIndependentOf(*analyses.nda, le_3.node(), next.node(),
                                        sources),
              IsOkAndHolds(true));

  sources = {b_in_val.node()};
  EXPECT_THAT(IsVisibilityIndependentOf(*analyses.nda, le_3.node(), next.node(),
                                        sources),
              IsOkAndHolds(false));
}

TEST_F(VisibilityAnalysisTest, VisibilityHandlesIrrelevantUnknown) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue y = fb.Param("y", p->GetBitsType(2));
  BValue z = fb.Param("z", p->GetBitsType(2));
  BValue other = fb.Param("other", p->GetBitsType(2));
  BValue mul_y_other = fb.UMul(y, other);
  BValue or_xy = fb.Or(x, mul_y_other);
  BValue or_xyz = fb.Or({y, or_xy, z});
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(or_xyz));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  BddNodeIndex z_visible = analyses.visibility->GetInfo(z.node())->visibility;

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex all_x,
                           AllOnes(x.node(), *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(all_x, bdd.Not(z_visible)), bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityTreatExpensiveConditionAsVariable) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue add = fb.Add(x, y);
  BValue select = fb.PrioritySelect(op, {add}, x);
  BValue expensive_condition =
      fb.Or({fb.And({fb.UGe(x, fb.Literal(UBits(8, 4))),
                     fb.UGe(y, fb.Literal(UBits(8, 4)))}),
             fb.And({fb.ULt(x, fb.Literal(UBits(7, 4))),
                     fb.ULt(y, fb.Literal(UBits(7, 4)))})});
  BValue expensive_select = fb.Select(expensive_condition, select, x);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(expensive_select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();
  BddNodeIndex add_visible =
      analyses.visibility->GetInfo(add.node())->visibility;

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex op_bit,
                           GetNodeBit(op.node(), 0, *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      BddNodeIndex expensive_condition_bit,
      GetNodeBit(expensive_condition.node(), 0, *analyses.bdd_engine));
  EXPECT_EQ(bdd.Implies(bdd.Not(op_bit), bdd.Not(add_visible)), bdd.one());
  EXPECT_EQ(bdd.Implies(bdd.And(op_bit, expensive_condition_bit), add_visible),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityAvoidsSaturatingOnOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue add = fb.Add(x, y);
  BValue unknown = fb.UMul(x, y);
  BValue lots_of_terms = fb.SignExtend(fb.ULe(x, fb.Literal(UBits(10, 4))), 4);
  BValue fewer_terms =
      fb.SignExtend(fb.ULe(fb.BitSlice(x, 0, 2), fb.Literal(UBits(2, 2))), 4);
  BValue simple = fb.SignExtend(op, 4);
  BValue use_add = fb.Or({add, unknown, lots_of_terms, simple, fewer_terms});
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(use_add));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));
  std::unique_ptr<BddQueryEngine> bdd_engine = BddQueryEngine::MakeDefault();
  XLS_ASSERT_OK(bdd_engine->Populate(f));
  BinaryDecisionDiagram& bdd = bdd_engine->bdd();

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex simple_bit,
                           GetNodeBit(simple.node(), 0, *bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex lots_of_terms_bit,
                           GetNodeBit(lots_of_terms.node(), 0, *bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex fewer_terms_bit,
                           GetNodeBit(fewer_terms.node(), 0, *bdd_engine));

  // Enough terms to not saturate if visibility is a function of 'simple' and
  // 'fewer_terms'. Too few terms that will saturate if 'lots_of_terms' is
  // included. 'Unknown' is always ignored because it is fully unknown.
  int64_t term_limit = 4;
  ASSERT_TRUE(term_limit > bdd_engine->bdd().complexity(simple_bit));
  ASSERT_TRUE(bdd_engine->bdd().complexity(simple_bit) <
              bdd_engine->bdd().complexity(fewer_terms_bit));
  ASSERT_TRUE(bdd_engine->bdd().complexity(fewer_terms_bit) <
              bdd_engine->bdd().complexity(lots_of_terms_bit));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto operand_visibility,
      OperandVisibilityAnalysis::Create(term_limit, &nda, bdd_engine.get()));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto visibility, VisibilityAnalysis::Create(&operand_visibility,
                                                  bdd_engine.get(), &post_dom));
  BddNodeIndex add_visible = visibility->GetInfo(add.node())->visibility;
  VLOG(3) << "add_visible: " << bdd.ToStringDnf(add_visible);
  VLOG(3) << "lots_of_terms: " << bdd.ToStringDnf(lots_of_terms_bit);
  VLOG(3) << "fewer_terms: " << bdd.ToStringDnf(fewer_terms_bit);
  VLOG(3) << "simple: " << bdd.ToStringDnf(simple_bit);

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex op_bit,
                           GetNodeBit(op.node(), 0, *bdd_engine));

  EXPECT_EQ(bdd.Implies(op_bit, bdd.Not(add_visible)), bdd.one());
  EXPECT_EQ(bdd.Implies(fewer_terms_bit, bdd.Not(add_visible)), bdd.one());
  EXPECT_NE(bdd.Implies(bdd.Not(op_bit), add_visible), bdd.one());
  EXPECT_NE(bdd.Implies(bdd.Not(fewer_terms_bit), add_visible), bdd.one());
  EXPECT_EQ(bdd.Implies(bdd.And(bdd.Not(fewer_terms_bit), bdd.Not(op_bit)),
                        add_visible),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityFallbackToPruningExpensiveEdges) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue selector = fb.Param("selector", p->GetBitsType(17));
  BValue x = fb.Param("x", p->GetBitsType(1));
  std::vector<BValue> x_selects;
  for (int i = 0; i < 16; ++i) {
    x_selects.push_back(
        fb.Select(fb.BitSlice(selector, i, 1), {fb.Literal(UBits(0, 1)), x}));
  }
  BValue complex = fb.And(x_selects);
  BValue simple = fb.And(complex, fb.BitSlice(selector, 16, 1));
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(simple));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));
  // Enough to saturate the many selects on x, but not 'simple'
  int64_t complexity_limit = 4;
  std::unique_ptr<BddQueryEngine> bdd_engine =
      std::make_unique<BddQueryEngine>(complexity_limit);
  XLS_ASSERT_OK(bdd_engine->Populate(f));
  BinaryDecisionDiagram& bdd = bdd_engine->bdd();

  XLS_ASSERT_OK_AND_ASSIGN(
      auto operand_visibility,
      OperandVisibilityAnalysis::Create(&nda, bdd_engine.get()));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto visibility, VisibilityAnalysis::Create(&operand_visibility,
                                                  bdd_engine.get(), &post_dom));
  BddNodeIndex x_visible = visibility->GetInfo(x.node())->visibility;
  BddNodeIndex complex_visible =
      visibility->GetInfo(complex.node())->visibility;
  EXPECT_EQ(x_visible, complex_visible);
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex last_selector_bit,
                           GetNodeBit(selector.node(), 16, *bdd_engine));
  EXPECT_EQ(bdd.Implies(bdd.Not(last_selector_bit), bdd.Not(x_visible)),
            bdd.one());
}

TEST_F(VisibilityAnalysisTest, VisibilityFallbackToPostDominatorIfManyEdges) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // The necessary complexity on the BDD to ensure edge pruning succeeds at
  // producing a conservative visibility expression more expressive than just
  // the post dominator's own visibility.
  int64_t num_selects = 10;
  int64_t max_edge_pruning = 5;
  int64_t bdd_can_fit_remaining_edges = 150;
  int64_t bdd_cannot_fit_remaining_edges = 100;

  BValue ops1 = fb.Param("op1", p->GetBitsType(num_selects));
  BValue ops2 = fb.Param("op2", p->GetBitsType(num_selects));
  BValue op_final = fb.Param("op_final", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(16));
  BValue y = fb.Param("y", p->GetBitsType(16));
  std::vector<BValue> selects;
  BValue reduced = y;
  // Add 'num_selects' edges from 'x', one edge between each select and the
  // reduction, and an edge between the last reduced value and function return.
  for (int i = 0; i < num_selects; ++i) {
    BValue select = fb.Select(fb.BitSlice(ops1, i, 1), {x}, y);
    selects.push_back(select);
    reduced = fb.Add(
        reduced, fb.And(select, fb.SignExtend(fb.BitSlice(ops2, i, 1), 16)));
  }
  BValue last_guard = fb.And(reduced, fb.SignExtend(op_final, 16));
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(last_guard));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));

  std::unique_ptr<BddQueryEngine> bdd_engine_large =
      std::make_unique<BddQueryEngine>(bdd_can_fit_remaining_edges);
  XLS_ASSERT_OK(bdd_engine_large->Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto operand_visibility_large,
      OperandVisibilityAnalysis::Create(&nda, bdd_engine_large.get()));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto visibility_large,
      VisibilityAnalysis::Create(&operand_visibility_large,
                                 bdd_engine_large.get(), &post_dom,
                                 max_edge_pruning));
  EXPECT_NE(visibility_large->GetInfo(x.node())->visibility,
            visibility_large->GetInfo(reduced.node())->visibility);
  EXPECT_EQ(bdd_engine_large->bdd().Implies(
                visibility_large->GetInfo(x.node())->visibility,
                visibility_large->GetInfo(reduced.node())->visibility),
            bdd_engine_large->bdd().one());
  EXPECT_NE(bdd_engine_large->bdd().Implies(
                visibility_large->GetInfo(reduced.node())->visibility,
                visibility_large->GetInfo(x.node())->visibility),
            bdd_engine_large->bdd().one());

  std::unique_ptr<BddQueryEngine> bdd_engine_small =
      std::make_unique<BddQueryEngine>(bdd_cannot_fit_remaining_edges);
  XLS_ASSERT_OK(bdd_engine_small->Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto operand_visibility_small,
      OperandVisibilityAnalysis::Create(&nda, bdd_engine_small.get()));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto visibility_small,
      VisibilityAnalysis::Create(&operand_visibility_small,
                                 bdd_engine_small.get(), &post_dom,
                                 max_edge_pruning));
  // Fell back to the post dominator's visibility:
  EXPECT_EQ(visibility_small->GetInfo(x.node())->visibility,
            visibility_small->GetInfo(reduced.node())->visibility);
}

TEST_F(VisibilityAnalysisTest, StateElementsCanBeMutualExclusive) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  auto a = pb.ReadStateElement("a", UBits(0, 4));
  auto b = pb.ReadStateElement("b", UBits(0, 4));
  auto c = pb.ReadStateElement("c", UBits(0, 4));
  BReceiveChannel input = pb.AddInputChannel("op", p->GetBitsType(1));
  BReceiveChannel a_in = pb.AddInputChannel("a_in", p->GetBitsType(4));
  BReceiveChannel b_in = pb.AddInputChannel("b_in", p->GetBitsType(4));
  BReceiveChannel c_in = pb.AddInputChannel("c_in", p->GetBitsType(4));
  auto op = pb.Receive(input);
  auto add = pb.Add(a, b);
  auto sub = pb.Subtract(b, c);
  BSendChannel out = pb.AddOutputChannel("out", p->GetBitsType(4));
  pb.Send(out, pb.Select(op, add, sub));
  pb.ResetToken();
  pb.Next(a, pb.Receive(a_in));
  pb.Next(b, pb.Receive(b_in));
  pb.Next(c, pb.Receive(c_in));

  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());
  ScopedRecordIr sri(p.get());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(add.node(), sub.node()));
  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(a.node(), c.node()));
}

TEST_F(VisibilityAnalysisTest, MutuallyExclusivePrioritySelectCases) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue add = fb.Add(x, y);
  BValue sub = fb.Subtract(x, y);
  BValue select = fb.PrioritySelect(op, {add}, sub);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  RecordProperty("ir", f->DumpIr(analyses.visibility->annotator()));

  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(add.node(), sub.node()));
}

TEST_F(VisibilityAnalysisTest, MutuallyExclusiveOneHotSelectCases) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(2));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue add = fb.Add(x, y);
  BValue sub = fb.Subtract(x, y);
  BValue selector = fb.Concat(
      {fb.Eq(op, fb.Literal(UBits(1, 2))), fb.Eq(op, fb.Literal(UBits(0, 2)))});
  BValue select = fb.OneHotSelect(selector, {add, sub});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  RecordProperty("ir", f->DumpIr(analyses.visibility->annotator()));

  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(add.node(), sub.node()));
  EXPECT_THAT(analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                  add.node(), {sub.node()}, -1),
              IsOkAndHolds(UnorderedElementsAre(
                  OperandNode(add.node(), select.node()))));
}

TEST_F(VisibilityAnalysisTest, StateUsedInValueIsVisible) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  auto a = pb.ReadStateElement("a", UBits(0, 4));
  auto b = pb.ReadStateElement("b", UBits(0, 4));
  pb.Next(b, b);
  BReceiveChannel chan = pb.AddInputChannel("input", p->GetBitsType(4));
  auto input = pb.Receive(chan);
  pb.Next(a, pb.Add(input, a));
  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  EXPECT_EQ(analyses.visibility->GetInfo(a.node())->visibility,
            analyses.bdd_engine->bdd().one());
  EXPECT_EQ(analyses.visibility->GetInfo(b.node())->visibility,
            analyses.bdd_engine->bdd().one());
}

TEST_F(VisibilityAnalysisTest, StateUsedInPredicateIsVisible) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  auto a = pb.ReadStateElement("a", UBits(0, 4));
  auto b = pb.ReadStateElement("b", UBits(0, 4));
  pb.Next(b, b);
  BReceiveChannel chan = pb.AddInputChannel("input", p->GetBitsType(4));
  auto input = pb.Receive(chan);
  auto pred = pb.Ne(a, pb.Literal(UBits(5, 4)));
  pb.Next(a, input, pred);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  RecordProperty("ir", f->DumpIr(analyses.visibility->annotator()));
  std::optional<BddNodeIndex> pred_bdd_node =
      analyses.bdd_engine->GetBddNode(TreeBitLocation(pred.node(), 0));
  ASSERT_TRUE(pred_bdd_node.has_value());
  EXPECT_EQ(analyses.visibility->GetInfo(input.node())->visibility,
            pred_bdd_node.value())
      << "input: " << input.node()->ToString()
      << " pred: " << pred.node()->ToString();
}

TEST_F(VisibilityAnalysisTest, DecoupledNextNodeVisibility) {
  auto p = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, TestName(), p.get());
  BStateElement a_elem = pb.StateElement("a", Value(UBits(0, 4)),
                                         /*non_synthesizable=*/false);
  BValue a = pb.StateRead(a_elem);
  BStateElement tok_elem = pb.StateElement("tkn", Value::Token(),
                                           /*non_synthesizable=*/false);
  BValue tok = pb.StateRead(tok_elem);
  BReceiveChannel chan = pb.AddInputChannel("input", p->GetBitsType(4));
  auto input = pb.Receive(chan, tok);
  auto input_data = pb.TupleIndex(input, 1);
  auto input_tok = pb.TupleIndex(input, 0);
  auto pred = pb.Ne(a, pb.Literal(UBits(5, 4)));
  pb.Next(a_elem, input_data, pred);
  pb.Next(tok_elem, input_tok);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  std::optional<BddNodeIndex> pred_bdd_node =
      analyses.bdd_engine->GetBddNode(TreeBitLocation(pred.node(), 0));
  ASSERT_TRUE(pred_bdd_node.has_value());
  EXPECT_EQ(analyses.visibility->GetInfo(input_data.node())->visibility,
            pred_bdd_node.value())
      << "input: " << input.node()->ToString()
      << " pred: " << pred.node()->ToString();
}

TEST_F(VisibilityAnalysisTest, MutuallyExclusiveMultipleSelects) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue add = fb.Add(x, y);
  BValue sub = fb.Subtract(x, y);
  BValue select = fb.PrioritySelect(op, {add}, sub);
  BValue select2 = fb.Select(op, std::vector<BValue>{sub}, add);
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(fb.Tuple({select, select2})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(add.node(), sub.node()));
}

TEST_F(VisibilityAnalysisTest, VisibilityThroughManyAndsSelects) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(16));
  BValue x = fb.Param("x", p->GetBitsType(16));
  BValue y = fb.Param("y", p->GetBitsType(16));
  BValue mul = fb.UMul(x, y);
  // visibility barrier: y must be non-negative
  BValue non_neg_y =
      fb.And(mul, fb.SignExtend(fb.Ne(y, fb.Literal(SBits(-1, 16))), 16));
  BValue rest = fb.BitSlice(non_neg_y, 0, 15);
  BValue last = fb.BitSlice(non_neg_y, 15, 1);
  BValue padded = fb.Concat({rest, fb.Literal(UBits(0, 1))});
  // visibility barrier: x[0:15] must not be 0
  BValue x_or_padded =
      fb.Select(fb.Eq(rest, fb.Literal(UBits(0, 15))), {x, padded});
  // noise, not a visibility barrier, just a jumbling of what is used
  BValue some_part =
      fb.Select(fb.Eq(last, fb.Literal(UBits(1, 1))), {non_neg_y, padded});
  // visibility barrier: upper and lower bounds
  BValue too_large = fb.SGe(some_part, fb.Literal(UBits(10000, 16)));
  BValue too_small = fb.SLe(some_part, fb.Literal(UBits(10, 16)));
  BValue bounded = fb.And(
      x_or_padded, fb.SignExtend(fb.Not(fb.Or(too_large, too_small)), 16));
  // visibility barrier: sign bit must be 0
  BValue sign_zero = fb.Select(fb.Eq(fb.Concat({fb.Literal(UBits(0, 9)), last}),
                                     fb.Literal(UBits(0, 10))),
                               {bounded, fb.Literal(UBits(10001, 16))});
  BValue mul_survived = fb.Concat({non_neg_y, sign_zero});

  // obfuscating later selections on the op by computing a different op
  BValue other_op_msb = fb.Or({fb.Eq(op, fb.Literal(UBits(100, 16))),
                               fb.Eq(op, fb.Literal(UBits(101, 16))),
                               fb.Eq(op, fb.Literal(UBits(102, 16)))});
  BValue other_op_lsbs =
      fb.PrioritySelect(fb.Concat({fb.Eq(op, fb.Literal(UBits(103, 16))),
                                   fb.Eq(op, fb.Literal(UBits(100, 16))),
                                   fb.Eq(op, fb.Literal(UBits(101, 16))),
                                   fb.Eq(op, fb.Literal(UBits(104, 16))),
                                   fb.Eq(op, fb.Literal(UBits(105, 16))),
                                   fb.Eq(op, fb.Literal(UBits(102, 16)))}),
                        {fb.Literal(UBits(0, 3)), fb.Literal(UBits(1, 3)),
                         fb.Literal(UBits(2, 3)), fb.Literal(UBits(3, 3)),
                         fb.Literal(UBits(0, 3)), fb.Literal(UBits(1, 3))},
                        fb.Literal(UBits(0, 3)));
  BValue other_op =
      fb.And(fb.Concat({other_op_msb, other_op_lsbs}),
             fb.SignExtend(fb.Ne(op, fb.Literal(UBits(106, 16))), 4));

  // visibility barrier: 'op' must be 103
  BValue lit0_32 = fb.Literal(UBits(0, 32));
  BValue lit1_4 = fb.Literal(UBits(1, 4));
  BValue lit103_16 = fb.Literal(UBits(103, 16));
  BValue prio_sel = fb.PrioritySelect(
      fb.Concat({fb.Eq(op, fb.Literal(UBits(104, 16))), fb.Eq(op, lit103_16),
                 fb.Eq(op, fb.Literal(UBits(102, 16)))}),
      {fb.Concat({x, y}), mul_survived, fb.Concat({y, x})}, lit0_32);
  // visibility barrier: 'other_op' must NOT be 0; if 'op' is 103, 'other_op'
  // is 0b0001 which suffices.
  BValue other_op_filtered =
      fb.Select(fb.Eq(other_op, fb.Literal(UBits(0, 4))), {prio_sel, lit0_32});
  // noise by using arrays and tuples
  BValue array = fb.Array({other_op_filtered, lit0_32}, p->GetBitsType(32));
  BValue use_mul =
      fb.And({mul_survived,
              fb.SignExtend(fb.Eq(other_op, fb.Literal(UBits(1, 4))), 32)});
  BValue mul2 = fb.UMul(x, fb.Add(y, fb.Literal(UBits(1234, 16))));
  BValue use_mul2 = fb.And(
      {mul2, fb.SignExtend(fb.Ne(other_op, fb.Literal(UBits(1, 4))), 16)});
  BValue tuple = fb.Tuple({fb.Literal(UBits(1, 1)), use_mul, use_mul2});
  BValue result = fb.Concat(
      {fb.ArrayIndex(array, {lit0_32}, true), fb.TupleIndex(tuple, 1)});

  BValue lit105_16 = fb.Literal(UBits(105, 16));
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(result));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  BinaryDecisionDiagram& bdd = analyses.bdd_engine->bdd();

  // assert visibility on later mul expression on 'op' value
  BddNodeIndex mul_survived_visible =
      analyses.visibility->GetInfo(mul_survived.node())->visibility;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<SaturatingBddNodeIndex> op_bits,
      GetSaturatingNodeBits(op.node(), *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<SaturatingBddNodeIndex> other_op_bits,
      GetSaturatingNodeBits(other_op.node(), *analyses.bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<SaturatingBddNodeIndex> lit103_16_bits,
      GetSaturatingNodeBits(lit103_16.node(), *analyses.bdd_engine));
  SaturatingBddNodeIndex op_is_103 =
      analyses.bdd_engine->evaluator().Equals(op_bits, lit103_16_bits);
  ASSERT_FALSE(IsBddSaturated(op_is_103));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<SaturatingBddNodeIndex> lit1_4_bits,
      GetSaturatingNodeBits(lit1_4.node(), *analyses.bdd_engine));
  SaturatingBddNodeIndex other_op_is_1 =
      analyses.bdd_engine->evaluator().Equals(other_op_bits, lit1_4_bits);
  ASSERT_FALSE(IsBddSaturated(other_op_is_1));
  EXPECT_EQ(bdd.Implies(ToBddNode(op_is_103), ToBddNode(other_op_is_1)),
            bdd.one());

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<SaturatingBddNodeIndex> lit105_16_bits,
      GetSaturatingNodeBits(lit105_16.node(), *analyses.bdd_engine));
  SaturatingBddNodeIndex op_is_105 =
      analyses.bdd_engine->evaluator().Equals(op_bits, lit105_16_bits);
  ASSERT_FALSE(IsBddSaturated(op_is_105));
  EXPECT_EQ(bdd.Implies(bdd.And(bdd.Not(ToBddNode(op_is_103)),
                                bdd.Not(ToBddNode(op_is_105))),
                        bdd.Not(ToBddNode(other_op_is_1))),
            bdd.one());

  EXPECT_EQ(bdd.Implies(bdd.And(bdd.Not(ToBddNode(op_is_103)),
                                bdd.Not(ToBddNode(op_is_105))),
                        bdd.Not(mul_survived_visible)),
            bdd.one());

  EXPECT_TRUE(
      analyses.visibility->IsMutuallyExclusive(mul.node(), mul2.node()));
}

TEST_F(VisibilityAnalysisTest, EdgesForVisibilityImpactingMutualExclusivity) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue z = fb.Param("z", p->GetBitsType(4));
  BValue add = fb.Add(x, y);
  BValue or_to_ignore = fb.Or({add, z});
  BValue sub = fb.Subtract(x, y);
  BValue select = fb.PrioritySelect(op, {or_to_ignore}, sub);
  BValue select2 = fb.Select(op, std::vector<BValue>{sub}, or_to_ignore);
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(fb.Tuple({select, select2})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  absl::flat_hash_set<OperandNode> edges;
  XLS_ASSERT_OK_AND_ASSIGN(
      edges, analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                 add.node(), {sub.node()}, -1));
  EXPECT_THAT(edges, UnorderedElementsAre(
                         OperandNode(or_to_ignore.node(), select.node()),
                         OperandNode(or_to_ignore.node(), select2.node())));
}

TEST_F(VisibilityAnalysisTest, EdgesForVisibilityPrunesLargerEdgesFirst) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(4));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  // Only the visibility condition from x_and_small is needed to prove mutual
  // exclusivity between x and y; it is in the middle to better test that edges
  // are sorted by complexity so that the larger edges are pruned first.
  BValue x_and_medium =
      fb.And(x, fb.SignExtend(fb.And({fb.UGe(op, fb.Literal(UBits(3, 4))),
                                      fb.ULe(op, fb.Literal(UBits(9, 4)))}),
                              4));
  BValue x_and_small = fb.And(
      x_and_medium, fb.SignExtend(fb.UGe(op, fb.Literal(UBits(3, 4))), 4));
  BValue x_and_large = fb.And(
      x_and_small, fb.SignExtend(fb.And({fb.UGe(op, fb.Literal(UBits(3, 4))),
                                         fb.ULe(op, fb.Literal(UBits(9, 4))),
                                         fb.Ne(op, fb.Literal(UBits(6, 4)))}),
                                 4));
  BValue y_and =
      fb.And(y, fb.SignExtend(fb.ULe(op, fb.Literal(UBits(2, 4))), 4));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(fb.Tuple({x_and_large, y_and})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  absl::flat_hash_set<OperandNode> edges;
  XLS_ASSERT_OK_AND_ASSIGN(
      edges, analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                 x.node(), {y.node()}, -1));
  EXPECT_THAT(edges, UnorderedElementsAre(
                         OperandNode(x_and_medium.node(), x_and_small.node())));
}

TEST_F(VisibilityAnalysisTest,
       EdgesForVisibilityDropsMostExpensiveEdgesWhenExceedingMaxEdges) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(4));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));

  // X is visible when op is in [2, 8].
  // Y is visible when op is 1 or 9.
  // c3 is more expensive than c1 and c2 and unnecessary to prove exclusivity.
  BValue c1 = fb.UGe(op, fb.Literal(UBits(2, 4)));
  BValue c2 = fb.ULe(op, fb.Literal(UBits(8, 4)));
  BValue c3 = fb.And(
      {fb.UGe(op, fb.Literal(UBits(2, 4))), fb.ULe(op, fb.Literal(UBits(8, 4))),
       fb.Ne(op, fb.Literal(UBits(4, 4))), fb.Ne(op, fb.Literal(UBits(5, 4)))});
  BValue x_and_c1 = fb.And(x, fb.SignExtend(c1, 4));
  BValue x_and_c2 = fb.And(x_and_c1, fb.SignExtend(c2, 4));
  BValue x_and_c3 = fb.And(x_and_c2, fb.SignExtend(c3, 4));

  BValue y_cond = fb.Or(fb.Eq(op, fb.Literal(UBits(1, 4))),
                        fb.Eq(op, fb.Literal(UBits(9, 4))));
  BValue y_and = fb.And(y, fb.SignExtend(y_cond, 4));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(fb.Tuple({x_and_c3, y_and})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  OperandNode edge1(x.node(), x_and_c1.node());
  OperandNode edge2(x_and_c1.node(), x_and_c2.node());

  // Without edge threshold (-1), the most expensive edge (c3) is pruned, and
  // both required edges (edge1 and edge2) are returned.
  EXPECT_THAT(analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                  x.node(), {y.node()}, /*max_edges_to_handle=*/-1),
              IsOkAndHolds(UnorderedElementsAre(edge1, edge2)));

  // When max_edges_to_handle is 2 (< 3 total edges), the most expensive edge
  // (x_and_c2 -> x_and_c3) is dropped upfront. Subsequent pruning does nothing.
  EXPECT_THAT(analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                  x.node(), {y.node()}, /*max_edges_to_handle=*/2),
              IsOkAndHolds(UnorderedElementsAre(edge1, edge2)));

  // When max_edges_to_handle is 1, two edges must be dropped. Because both
  // c1 and c2 are required to prove mutual exclusivity with y, dropping the
  // edges that express these two conditions returns in no valid solution.
  EXPECT_THAT(analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                  x.node(), {y.node()}, /*max_edges_to_handle=*/1),
              IsOkAndHolds(IsEmpty()));

  // And with explicit exclusion:
  OperandNode edge3(x_and_c2.node(), x_and_c3.node());
  EXPECT_THAT(analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
                  x.node(), {y.node()}, /*max_edges_to_handle=*/-1,
                  analyses.visibility->GetInfo(x.node())->visibility,
                  {analyses.visibility->GetInfo(y.node())->visibility},
                  /*exclusions=*/{edge3}),
              IsOkAndHolds(UnorderedElementsAre(edge1, edge2)));
}

TEST_F(VisibilityAnalysisTest, PrunesLessImpactfulOrUnconstrainedEdgesFirst) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue other = fb.Param("other", p->GetBitsType(4));
  BValue zero = fb.Literal(UBits(0, 4));

  // Non param nodes modeled as unconstrained BDD variables:
  BValue u_low = fb.UMul(a, b);
  BValue u_high = fb.UMul(b, c);
  // Give `u_high` higher NodeImpactOnVisibility than `u_low`:
  BValue extra_guard = fb.And(other, fb.SignExtend(u_high, 4));

  BValue sel_on_low = fb.PrioritySelect(u_low, {x}, zero);
  BValue sel_on_high = fb.PrioritySelect(u_high, {sel_on_low}, zero);
  BValue sel_on_a = fb.PrioritySelect(a, {sel_on_high}, zero);
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f, fb.BuildWithReturnValue(fb.Tuple({sel_on_a, extra_guard})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));
  const NodeVisibility* x_info = analyses.visibility->GetInfo(x.node());
  analyses.visibility->PopulateContractedVisibility(x.node(), *x_info);

  // Unconstrained edges are sorted first to be pruned, and among unconstrained
  // edges, the less impactful edge, `u_low`, comes first.
  EXPECT_THAT(x_info->edges,
              ElementsAre(OperandNode(x.node(), sel_on_low.node()),
                          OperandNode(sel_on_low.node(), sel_on_high.node()),
                          OperandNode(sel_on_high.node(), sel_on_a.node())));
}

TEST_F(VisibilityAnalysisTest, ContractedDagSaturation) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(4));
  BValue x = fb.Param("x", p->GetBitsType(1));

  // Unconditional intermediate nodes are `joined` users of `x`.
  BValue b1 = fb.Not(x);
  BValue b2 = fb.Identity(x);

  // Each branch fits within `complexity_limit = 6`, while OR-ing `b1` and `b2`
  // saturates. Once `cond1` is pruned, `s2 | cond2` fits in the BDD.
  int64_t complexity_limit = 6;
  BValue cond1 = fb.Or(fb.BitSlice(sel, 0, 1), fb.BitSlice(sel, 1, 1));
  BValue s2 = fb.BitSlice(sel, 2, 1);
  BValue cond2 = fb.BitSlice(sel, 3, 1);
  BValue h1 = fb.And(b1, cond1);
  BValue g1 = fb.And(h1, s2);
  BValue g2 = fb.And(b2, cond2);
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(fb.Tuple({g1, g2})));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));
  auto bdd_engine = std::make_unique<BddQueryEngine>(complexity_limit);
  XLS_ASSERT_OK(bdd_engine->Populate(f));
  BinaryDecisionDiagram& bdd = bdd_engine->bdd();
  XLS_ASSERT_OK_AND_ASSIGN(
      auto operand_visibility,
      OperandVisibilityAnalysis::Create(&nda, bdd_engine.get()));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto visibility, VisibilityAnalysis::Create(&operand_visibility,
                                                  bdd_engine.get(), &post_dom));

  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex s2_bit,
                           GetNodeBit(sel.node(), 2, *bdd_engine));
  XLS_ASSERT_OK_AND_ASSIGN(BddNodeIndex cond2_bit,
                           GetNodeBit(sel.node(), 3, *bdd_engine));
  EXPECT_EQ(visibility->GetInfo(x.node())->visibility,
            bdd.Or(s2_bit, cond2_bit));
}

TEST_F(VisibilityAnalysisTest, SingleSelectVisibilityNotPostDominating) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(4));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue z = fb.Param("z", p->GetBitsType(4));
  BValue x_not = fb.Not(x);
  BValue select =
      fb.PrioritySelect(fb.Concat({fb.Eq(op, fb.Literal(UBits(2, 4))),
                                   fb.Eq(op, fb.Literal(UBits(1, 4))),
                                   fb.Eq(op, fb.Literal(UBits(0, 4)))}),
                        {y, z, y}, x_not);
  BValue x_and_guard =
      fb.And({x, fb.SignExtend(fb.Eq(op, fb.Literal(UBits(3, 4))), 4)});
  BValue y_and_guard =
      fb.And({y, fb.SignExtend(fb.Eq(op, fb.Literal(UBits(2, 4))), 4)});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto f,
      fb.BuildWithReturnValue(fb.Tuple({select, x_and_guard, y_and_guard})));

  XLS_ASSERT_OK_AND_ASSIGN(SingleSelectVisibilityAnalyses analyses,
                           CreateSingleSelectVisibilityAnalyses(f));

  SingleSelectVisibility x_vis = *analyses.visibility->GetInfo(x.node());
  EXPECT_EQ(x_vis.select, select.node());
  SingleSelectVisibility y_vis = *analyses.visibility->GetInfo(y.node());
  EXPECT_EQ(y_vis.select, select.node());
  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(x.node(), y.node()));
  EXPECT_THAT(analyses.visibility->GetEdgesForVisibilityExpr(x.node()),
              IsOkAndHolds(UnorderedElementsAre(
                  OperandNode(x_not.node(), select.node()))));
  EXPECT_THAT(
      analyses.visibility->GetEdgesForVisibilityExpr(y.node()),
      IsOkAndHolds(UnorderedElementsAre(OperandNode(y.node(), select.node()))));
}

TEST_F(VisibilityAnalysisTest,
       SingleSelectVisibilityOneHotSelectNotPostDominating) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(4));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue z = fb.Param("z", p->GetBitsType(4));
  BValue x_not = fb.Not(x);
  // Case 1 (z, op < 3) intentionally overlaps with cases 0 (op == 0) and 2
  // (op == 2) so that treating OneHotSelect like PrioritySelect would mask out
  // case 2 and fail to recognize y's visibility when op == 2.
  BValue select =
      fb.OneHotSelect(fb.Concat({fb.Eq(op, fb.Literal(UBits(3, 4))),
                                 fb.Eq(op, fb.Literal(UBits(2, 4))),
                                 fb.ULt(op, fb.Literal(UBits(3, 4))),
                                 fb.Eq(op, fb.Literal(UBits(0, 4)))}),
                      {y, z, y, x_not});
  BValue x_and_guard =
      fb.And({x, fb.SignExtend(fb.Eq(op, fb.Literal(UBits(3, 4))), 4)});
  BValue y_and_guard =
      fb.And({y, fb.SignExtend(fb.Eq(op, fb.Literal(UBits(2, 4))), 4)});
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f,
      fb.BuildWithReturnValue(fb.Tuple({select, x_and_guard, y_and_guard})));

  XLS_ASSERT_OK_AND_ASSIGN(SingleSelectVisibilityAnalyses analyses,
                           CreateSingleSelectVisibilityAnalyses(f));

  SingleSelectVisibility x_vis = *analyses.visibility->GetInfo(x.node());
  EXPECT_EQ(x_vis.select, select.node());
  SingleSelectVisibility y_vis = *analyses.visibility->GetInfo(y.node());
  EXPECT_EQ(y_vis.select, select.node());
  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(x.node(), y.node()));
  EXPECT_THAT(analyses.visibility->GetEdgesForVisibilityExpr(x.node()),
              IsOkAndHolds(UnorderedElementsAre(
                  OperandNode(x_not.node(), select.node()))));
}

TEST_F(VisibilityAnalysisTest, EdgesForVisibilityExcludeDependencies) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(2));
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue one_add = fb.Add(x, fb.Literal(UBits(1, 4)));
  BValue other_add = fb.Add(x, fb.Literal(UBits(2, 4)));
  // This is designed to include two mutually exclusive values 'one_add' and
  // 'other_add' (it is never visible because op cannot both be 0 and 2). The
  // edge between `one_add` and this node should be excluded when collecting
  // edges for `one_add` because this node's visibility depends on `other_add`.
  BValue one_and_other_if_op_0 =
      fb.And({one_add, other_add,
              fb.SignExtend(fb.Eq(op, fb.Literal(UBits(0, 2))), 4)});
  BValue select = fb.Select(op, {one_add, other_add, one_and_other_if_op_0},
                            fb.Literal(UBits(0, 4)));
  XLS_ASSERT_OK_AND_ASSIGN(auto f, fb.BuildWithReturnValue(select));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses analyses,
                           CreateVisibilityAnalyses(f));

  // Confirm one_add and other_add are mutually exclusive
  EXPECT_TRUE(analyses.visibility->IsMutuallyExclusive(one_add.node(),
                                                       other_add.node()));

  // Confirm the edge `one_add -> one_and_other_if_op_0` is not included.
  absl::flat_hash_set<OperandNode> edges_one;
  XLS_ASSERT_OK_AND_ASSIGN(
      edges_one,
      analyses.visibility->GetEdgesForMutuallyExclusiveVisibilityExpr(
          one_add.node(), {other_add.node()}, -1));
  EXPECT_THAT(edges_one,
              UnorderedElementsAre(
                  OperandNode(one_add.node(), select.node()),
                  OperandNode(one_and_other_if_op_0.node(), select.node())));
}

TEST_F(VisibilityAnalysisTest, UnboundedBddQueryEngineDoesNotFalselySaturate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(9));
  BValue y = fb.Param("y", p->GetBitsType(9));
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue zero = fb.Literal(UBits(0, 8));
  BValue add1 = fb.Add(a, b);
  BValue add2 = fb.Add(a, fb.Literal(UBits(1, 8)));

  // Non-interleaved 9-bit carry-out (`x + y >= 512`) and its commuted
  // complement (`!(y + x >= 512)`) exceed the default bounded BDD limit while
  // remaining exact in an unbounded engine.
  BValue carry_xy =
      fb.BitSlice(fb.Add(fb.ZeroExtend(x, 10), fb.ZeroExtend(y, 10)), 9, 1);
  BValue no_carry_yx = fb.Not(
      fb.BitSlice(fb.Add(fb.ZeroExtend(y, 10), fb.ZeroExtend(x, 10)), 9, 1));
  BValue gated1 = fb.PrioritySelect(carry_xy, {add1}, zero);
  BValue gated2 = fb.PrioritySelect(no_carry_yx, {add2}, zero);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({gated1, gated2})));

  XLS_ASSERT_OK_AND_ASSIGN(VisibilityAnalyses bounded_analyses,
                           CreateVisibilityAnalyses(f));
  EXPECT_FALSE(bounded_analyses.visibility->IsMutuallyExclusive(add1.node(),
                                                                add2.node()));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));
  BddQueryEngine unbounded_engine(/*complexity_limit=*/0);
  XLS_ASSERT_OK(unbounded_engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto operand_vis,
      OperandVisibilityAnalysis::Create(unbounded_engine.complexity_limit(),
                                        &nda, &unbounded_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto visibility,
      VisibilityAnalysis::Create(&operand_vis, &unbounded_engine, &post_dom));

  EXPECT_TRUE(visibility->IsMutuallyExclusive(add1.node(), add2.node()));
}

TEST_F(VisibilityAnalysisTest, TracksSaturationAndPropagatesToOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue zero = fb.Literal(UBits(0, 8));
  BValue inner = fb.Add(a, b);
  BValue outer = fb.Add(inner, fb.Literal(UBits(1, 8)));

  // Fan out `outer` through several independent priority selects so combining
  // its user visibility conditions exceeds a tight BDD complexity limit.
  std::vector<BValue> outputs;
  for (int i = 0; i < 6; ++i) {
    BValue sel = fb.Param(absl::StrCat("s", i), p->GetBitsType(1));
    outputs.push_back(fb.PrioritySelect(sel, {outer}, zero));
  }
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple(outputs)));

  NodeForwardDependencyAnalysis nda;
  XLS_ASSERT_OK(nda.Attach(f));
  LazyPostDominatorAnalysis post_dom;
  XLS_ASSERT_OK(post_dom.Attach(f));

  // With a tight BDD limit, `outer` saturates and propagates `saturated` to its
  // operand `inner`.
  BddQueryEngine tight_engine(/*complexity_limit=*/4);
  XLS_ASSERT_OK(tight_engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto tight_operand_vis,
      OperandVisibilityAnalysis::Create(tight_engine.complexity_limit(), &nda,
                                        &tight_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto tight_vis,
      VisibilityAnalysis::Create(&tight_operand_vis, &tight_engine, &post_dom));
  EXPECT_TRUE(tight_vis->GetInfo(outer.node())->saturated);
  EXPECT_TRUE(tight_vis->GetInfo(inner.node())->saturated);

  // With an unbounded BDD engine, neither node saturates.
  BddQueryEngine unbounded_engine(/*complexity_limit=*/0);
  XLS_ASSERT_OK(unbounded_engine.Populate(f));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto unbounded_operand_vis,
      OperandVisibilityAnalysis::Create(unbounded_engine.complexity_limit(),
                                        &nda, &unbounded_engine));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto unbounded_vis,
      VisibilityAnalysis::Create(&unbounded_operand_vis, &unbounded_engine,
                                 &post_dom));
  EXPECT_FALSE(unbounded_vis->GetInfo(outer.node())->saturated);
  EXPECT_FALSE(unbounded_vis->GetInfo(inner.node())->saturated);
}

}  // namespace
}  // namespace xls
