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

#include "xls/ir/function.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/dfs_visitor.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/scheduled_builder.h"
#include "xls/ir/source_location.h"
#include "xls/ir/topo_sort.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

class FunctionTest : public IrTestBase {};

TEST_F(FunctionTest, BasicPropertiesTest) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, ParseFunction(R"(
fn foo(x: bits[32], y: bits[32]) -> bits[32] {
ret add.3: bits[32] = add(x, y)
}
)",
                                                          p.get()));
  EXPECT_EQ(func->name(), "foo");
  EXPECT_EQ(func->qualified_name(), "BasicPropertiesTest::foo");
  EXPECT_TRUE(func->IsFunction());
  EXPECT_FALSE(func->IsProc());

  func->SetName("bar");
  EXPECT_EQ(func->name(), "bar");
  EXPECT_EQ(func->qualified_name(), "BasicPropertiesTest::bar");
}

TEST_F(FunctionTest, CloneSimpleFunction) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, ParseFunction(R"(
fn add(x: bits[32], y: bits[32]) -> bits[32] {
ret add.3: bits[32] = add(x, y)
}
)",
                                                          p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func_clone, func->Clone("foobar"));
  EXPECT_EQ(func_clone->name(), "foobar");
  EXPECT_EQ(func_clone->node_count(), 3);
  EXPECT_EQ(func_clone->return_value()->op(), Op::kAdd);
}

TEST_F(FunctionTest, CloneSimpleFunctionToDifferentPackage) {
  auto p = CreatePackage();
  FunctionBuilder b("f", p.get());
  auto x = b.Param("x", p->GetBitsType(32));
  auto y = b.Param("y", p->GetBitsType(32));
  auto arr = b.Array({x, y}, x.GetType());
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.BuildWithReturnValue(arr));

  auto new_package = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * func_clone,
                           func->Clone("newbar", new_package.get()));
  EXPECT_EQ(func_clone->name(), "newbar");
  EXPECT_EQ(func_clone->node_count(), 3);
  EXPECT_EQ(func_clone->return_value()->op(), Op::kArray);
  EXPECT_EQ(func_clone->package(), new_package.get());
}

TEST_F(FunctionTest, DumpIrWhenParamIsRetval) {
  auto p = CreatePackage();
  FunctionBuilder b("f", p.get());
  auto x = b.Param("x", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.BuildWithReturnValue(x));
  EXPECT_EQ(f->DumpIr(), R"(fn f(x: bits[32] id=1) -> bits[32] {
  ret x: bits[32] = param(name=x, id=1)
}
)");
}

TEST_F(FunctionTest, CloneFunctionWithDeadNodes) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, ParseFunction(R"(
fn add(x: bits[32], y: bits[32]) -> bits[32] {
  add.1: bits[32] = add(x, y)
  sub.2: bits[32] = sub(x, y)
  literal.3: bits[32] = literal(value=42)
  umul.4: bits[32] = umul(add.1, literal.3)
  ret neg.5: bits[32] = neg(sub.2)
}
)",
                                                          p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func_clone, func->Clone("foobar"));

  EXPECT_EQ(func->node_count(), 7);
  EXPECT_EQ(func_clone->node_count(), 7);
}

TEST_F(FunctionTest, IsDefinitelyEqualTo) {
  XLS_ASSERT_OK_AND_ASSIGN(auto p, ParsePackage(R"(
package function_is_equal

fn f1(x: bits[32], y: bits[32]) -> bits[32] {
  add.1: bits[32] = add(x, y)
  sub.2: bits[32] = sub(x, y)
  literal.3: bits[32] = literal(value=42)
  ret umul.4: bits[32] = umul(add.1, literal.3)
}

fn same_as_f1(x: bits[32], y: bits[32]) -> bits[32] {
  add.5: bits[32] = add(x, y)
  sub.6: bits[32] = sub(x, y)
  literal.7: bits[32] = literal(value=42)
  ret umul.8: bits[32] = umul(add.5, literal.7)
}

fn same_as_f1_different_order(x: bits[32], y: bits[32]) -> bits[32] {
  literal.37: bits[32] = literal(value=42)
  sub.36: bits[32] = sub(x, y)
  add.35: bits[32] = add(x, y)
  ret umul.38: bits[32] = umul(add.35, literal.37)
}

fn extra_parameter(x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
  add.9: bits[32] = add(x, y)
  sub.10: bits[32] = sub(x, y)
  literal.11: bits[32] = literal(value=42)
  ret umul.12: bits[32] = umul(add.9, literal.11)
}

fn different_types(x: bits[16], y: bits[16]) -> bits[16] {
  add.21: bits[16] = add(x, y)
  sub.22: bits[16] = sub(x, y)
  literal.23: bits[16] = literal(value=42)
  ret umul.24: bits[16] = umul(add.21, literal.23)
}
)"));

  auto functions_equal = [&](std::string_view a, std::string_view b) {
    return FindFunction(a, p.get())
        ->IsDefinitelyEqualTo(FindFunction(b, p.get()));
  };

  EXPECT_TRUE(functions_equal("f1", "f1"));
  EXPECT_TRUE(functions_equal("f1", "same_as_f1"));
  EXPECT_TRUE(functions_equal("f1", "same_as_f1_different_order"));
  EXPECT_FALSE(functions_equal("f1", "extra_parameter"));
  EXPECT_FALSE(functions_equal("f1", "different_types"));
}

TEST_F(FunctionTest, RemoveParam) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, ParseFunction(R"(
fn id(x: bits[32], y: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
)",
                                                          p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Param * y, func->GetParamByName("y"));
  Type* u32 = p->GetBitsType(32);
  FunctionType* orig = p->GetFunctionType({u32, u32}, u32);
  FunctionType* updated = p->GetFunctionType({u32}, u32);
  EXPECT_NE(orig, updated);
  EXPECT_EQ(func->GetType(), orig);
  EXPECT_THAT(func->params(),
              ElementsAre(FindNode("x", func), FindNode("y", func)));
  XLS_EXPECT_OK(func->RemoveNode(y));
  EXPECT_THAT(func->params(), ElementsAre(FindNode("x", func)));
  EXPECT_EQ(func->GetType(), updated);
}

TEST_F(FunctionTest, MoveParams) {
  auto p = CreatePackage();
  FunctionBuilder b("f", p.get());
  auto x = b.Param("x", p->GetBitsType(32));
  auto y = b.Param("y", p->GetBitsType(32));
  auto z = b.Param("z", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.BuildWithReturnValue(z));

  EXPECT_EQ(func->params()[0]->GetName(), "x");
  EXPECT_EQ(func->params()[1]->GetName(), "y");
  EXPECT_EQ(func->params()[2]->GetName(), "z");

  // Nop move.
  XLS_ASSERT_OK(func->MoveParamToIndex(x.node()->As<Param>(), 0));

  EXPECT_EQ(func->params()[0]->GetName(), "x");
  EXPECT_EQ(func->params()[1]->GetName(), "y");
  EXPECT_EQ(func->params()[2]->GetName(), "z");

  XLS_ASSERT_OK(func->MoveParamToIndex(x.node()->As<Param>(), 1));

  EXPECT_EQ(func->params()[0]->GetName(), "y");
  EXPECT_EQ(func->params()[1]->GetName(), "x");
  EXPECT_EQ(func->params()[2]->GetName(), "z");

  XLS_ASSERT_OK(func->MoveParamToIndex(z.node()->As<Param>(), 0));

  EXPECT_EQ(func->params()[0]->GetName(), "z");
  EXPECT_EQ(func->params()[1]->GetName(), "y");
  EXPECT_EQ(func->params()[2]->GetName(), "x");

  XLS_ASSERT_OK(func->MoveParamToIndex(y.node()->As<Param>(), 2));

  EXPECT_EQ(func->params()[0]->GetName(), "z");
  EXPECT_EQ(func->params()[1]->GetName(), "x");
  EXPECT_EQ(func->params()[2]->GetName(), "y");
}

TEST_F(FunctionTest, MakeInvalidNode) {
  Package p(TestName());
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, ParseFunction(R"(
fn id(x: bits[16], y: bits[32]) -> bits[16] {
  ret x: bits[16] = param(name=x)
}
)",
                                                          &p));

  EXPECT_THAT(
      func->MakeNodeWithName<NaryOp>(
          FindNode("x", &p)->loc(),
          std::vector<Node*>{FindNode("x", &p), FindNode("y", &p)}, Op::kXor,
          "foo"),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected operand 1 of foo to have type bits[16], "
                         "has type bits[32]")));
}

TEST_F(FunctionTest, IsLiteralMask) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto seven_3b = fb.Literal(UBits(0b111, 3));
  auto two_3b = fb.Literal(UBits(0b011, 3));
  auto one_1b = fb.Literal(UBits(0b1, 1));
  auto zero_1b = fb.Literal(UBits(0b0, 1));
  auto zero_0b = fb.Literal(UBits(0b0, 0));

  int64_t leading_zeros, trailing_ones;
  EXPECT_TRUE(IsLiteralMask(seven_3b.node(), &leading_zeros, &trailing_ones));
  EXPECT_EQ(0, leading_zeros);
  EXPECT_EQ(3, trailing_ones);

  EXPECT_TRUE(IsLiteralMask(two_3b.node(), &leading_zeros, &trailing_ones));
  EXPECT_EQ(1, leading_zeros);
  EXPECT_EQ(2, trailing_ones);

  EXPECT_TRUE(IsLiteralMask(one_1b.node(), &leading_zeros, &trailing_ones));
  EXPECT_EQ(0, leading_zeros);
  EXPECT_EQ(1, trailing_ones);

  EXPECT_FALSE(IsLiteralMask(zero_1b.node(), &leading_zeros, &trailing_ones));
  EXPECT_FALSE(IsLiteralMask(zero_0b.node(), &leading_zeros, &trailing_ones));
}

TEST_F(FunctionTest, CloneCountedForRemap) {
  auto p = CreatePackage();
  FunctionBuilder fb_body("body_a", p.get());
  fb_body.Param("index", p->GetBitsType(2));
  fb_body.Param("acc", p->GetBitsType(2));
  fb_body.Literal(UBits(0b11, 2));
  XLS_ASSERT_OK_AND_ASSIGN(Function * body_a, fb_body.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Function * body_b, body_a->Clone("body_b"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * body_c, body_a->Clone("body_c"));

  FunctionBuilder fb_main("main", p.get());
  auto init = fb_main.Param("init_acc", p->GetBitsType(2));
  fb_main.CountedFor(init, /*trip_count=*/4, /*stride=*/1, body_a,
                     /*invariant_args=*/{}, SourceInfo(), "counted_a");
  fb_main.CountedFor(init, /*trip_count=*/4, /*stride=*/1, body_b,
                     /*invariant_args=*/{}, SourceInfo(), "counted_b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * main, fb_main.Build());

  absl::flat_hash_map<const Function*, Function*> remap;
  remap[body_a] = body_c;

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * main_clone,
      main->Clone("main_clone", /*target_package=*/p.get(), remap));
  XLS_ASSERT_OK_AND_ASSIGN(Node * node_a_clone,
                           main_clone->GetNode("counted_a"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * node_b_clone,
                           main_clone->GetNode("counted_b"));
  CountedFor* counted_a_clone = node_a_clone->As<CountedFor>();
  CountedFor* counted_b_clone = node_b_clone->As<CountedFor>();
  EXPECT_EQ(counted_a_clone->body(), body_c);
  EXPECT_EQ(counted_b_clone->body(), body_b);
}

TEST_F(FunctionTest, CloneMapRemap) {
  auto p = CreatePackage();
  FunctionBuilder fb_body("apply_a", p.get());
  fb_body.Param("in", p->GetBitsType(2));
  fb_body.Literal(UBits(0b11, 2));
  XLS_ASSERT_OK_AND_ASSIGN(Function * apply_a, fb_body.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Function * apply_b, apply_a->Clone("apply_b"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * apply_c, apply_a->Clone("apply_c"));

  FunctionBuilder fb_main("main", p.get());
  auto input = fb_main.Param("input", p->GetArrayType(2, p->GetBitsType(2)));
  fb_main.Map(input, apply_a, SourceInfo(), "map_a");
  fb_main.Map(input, apply_b, SourceInfo(), "map_b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * main, fb_main.Build());

  absl::flat_hash_map<const Function*, Function*> remap;
  remap[apply_a] = apply_c;

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * main_clone,
      main->Clone("main_clone", /*target_package=*/p.get(), remap));
  XLS_ASSERT_OK_AND_ASSIGN(Node * node_a_clone, main_clone->GetNode("map_a"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * node_b_clone, main_clone->GetNode("map_b"));
  Map* map_a_clone = node_a_clone->As<Map>();
  Map* map_b_clone = node_b_clone->As<Map>();
  EXPECT_EQ(map_a_clone->to_apply(), apply_c);
  EXPECT_EQ(map_b_clone->to_apply(), apply_b);
}

TEST_F(FunctionTest, CloneInvokeForRemap) {
  auto p = CreatePackage();
  FunctionBuilder fb_body("body_a", p.get());
  fb_body.Literal(UBits(0b11, 2));
  XLS_ASSERT_OK_AND_ASSIGN(Function * apply_a, fb_body.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Function * apply_b, apply_a->Clone("apply_b"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * apply_c, apply_a->Clone("apply_c"));

  FunctionBuilder fb_main("main", p.get());
  // TODO finish
  fb_main.Invoke(/*args=*/{}, apply_a, SourceInfo(), "invoke_a");
  fb_main.Invoke(/*args=*/{}, apply_b, SourceInfo(), "invoke_b");
  XLS_ASSERT_OK_AND_ASSIGN(Function * main, fb_main.Build());

  absl::flat_hash_map<const Function*, Function*> remap;
  remap[apply_a] = apply_c;

  XLS_ASSERT_OK_AND_ASSIGN(
      Function * main_clone,
      main->Clone("main_clone", /*target_package=*/p.get(), remap));
  XLS_ASSERT_OK_AND_ASSIGN(Node * node_a_clone,
                           main_clone->GetNode("invoke_a"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * node_b_clone,
                           main_clone->GetNode("invoke_b"));
  Invoke* invoke_a_clone = node_a_clone->As<Invoke>();
  Invoke* invoke_b_clone = node_b_clone->As<Invoke>();
  EXPECT_EQ(invoke_a_clone->to_apply(), apply_c);
  EXPECT_EQ(invoke_b_clone->to_apply(), apply_b);
}

TEST_F(FunctionTest, IrReservedWordIdentifiers) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto token = fb.Param("token", p->GetBitsType(32));
  auto reg = fb.Param("reg", p->GetBitsType(32));
  auto rreg = fb.Param("rreg", p->GetBitsType(32));
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_EQ(token.GetName(), "_token");
  EXPECT_EQ(reg.GetName(), "_reg");
  EXPECT_EQ(rreg.GetName(), "rreg");

  // Serialize to text and verify text is parsable.
  std::string ir_text = p->DumpIr();
  XLS_ASSERT_OK(ParsePackage(ir_text).status());
}

class TestVisitor : public DfsVisitorWithDefault {
 public:
  absl::Status DefaultHandler(Node* node) override { return absl::OkStatus(); }
};

TEST_F(FunctionTest, GraphWithCycle) {
  std::string input = R"(
fn graph(p: bits[42], q: bits[42]) -> bits[42] {
  a: bits[42] = and(p, q)
  b: bits[42] = add(a, q)
  d: bits[42] = add(b, q)
  ret c: bits[42] = sub(a, b)
}
)";
  {
    auto p = std::make_unique<Package>(TestName());
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(input, p.get()));

    // Introduce a cycle in the graph through two nodes.
    ASSERT_TRUE(
        FindNode("a", f)->ReplaceOperand(FindNode("p", f), FindNode("b", f)));
    TestVisitor v;
    EXPECT_THAT(std::string(f->Accept(&v).message()),
                HasSubstr(std::string(
                    "Cycle detected in function `graph`: [b -> a -> b]")));
    EXPECT_THAT(TopoSort(f).status().message(),
                HasSubstr("Cycle detected in function `graph`: [b -> a -> b]"));
  }
  {
    auto p = std::make_unique<Package>(TestName());
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(input, p.get()));

    // Introduce a cycle in the graph through three nodes.
    ASSERT_TRUE(
        FindNode("a", f)->ReplaceOperand(FindNode("p", f), FindNode("d", f)));
    TestVisitor v;
    EXPECT_THAT(std::string(f->Accept(&v).message()),
                HasSubstr(std::string(
                    "Cycle detected in function `graph`: [a -> b -> d -> a]")));
    EXPECT_THAT(
        TopoSort(f).status().message(),
        HasSubstr("Cycle detected in function `graph`: [a -> b -> d -> a]"));
  }

  {
    auto p = std::make_unique<Package>(TestName());
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(input, p.get()));

    // Introduce a cycle in the graph through one node.
    XLS_ASSERT_OK(FindNode("a", f)->ReplaceOperandNumber(0, FindNode("a", f)));
    TestVisitor v;
    EXPECT_THAT(
        std::string(f->Accept(&v).message()),
        HasSubstr(std::string("Cycle detected in function `graph`: [a -> a]")));
    EXPECT_THAT(TopoSort(f).status().message(),
                HasSubstr("Cycle detected in function `graph`: [a -> a]"));
  }

  {
    auto p = std::make_unique<Package>(TestName());
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(input, p.get()));

    // Introduce a cycle such that no nodes in the graph are userless.
    XLS_ASSERT_OK(FindNode("a", f)->ReplaceOperandNumber(1, FindNode("c", f)));
    TestVisitor v;
    EXPECT_THAT(std::string(f->Accept(&v).message()),
                HasSubstr(std::string(
                    "Cycle detected in function `graph`: [a -> c -> a]")));
    EXPECT_THAT(TopoSort(f).status().message(),
                HasSubstr("Cycle detected in function `graph`: [a -> c -> a]"));
  }
}

class ScheduledFunctionTest : public IrTestBase {
 protected:
  absl::StatusOr<ScheduledFunction*> CreateScheduledFunction(Package* p) {
    ScheduledFunctionBuilder fb("f", p);
    BValue x = fb.Param("x", p->GetBitsType(32));
    BValue y = fb.Param("y", p->GetBitsType(32));
    BValue add = fb.Add(x, y);
    return fb.BuildWithReturnValue(add);
  }
};

TEST_F(ScheduledFunctionTest, StageAddAndClear) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  EXPECT_EQ(func->stages().size(), 1);

  Stage stage1;
  func->AddStage(stage1);
  EXPECT_EQ(func->stages().size(), 2);

  Stage stage2;
  func->AddStage(stage2);
  EXPECT_EQ(func->stages().size(), 3);

  func->ClearStages();
  EXPECT_TRUE(func->stages().empty());

  // Re-stage all nodes to satisfy the verifier.
  func->AddEmptyStages(1);
  for (Node* node : func->nodes()) {
    XLS_ASSERT_OK(func->AddNodeToStage(0, node));
  }
}

TEST_F(ScheduledFunctionTest, AddEmptyStages) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  EXPECT_EQ(func->stages().size(), 1);

  func->AddEmptyStages(3);
  EXPECT_EQ(func->stages().size(), 4);
  for (int i = 1; i < func->stages().size(); ++i) {
    EXPECT_TRUE(func->stages()[i].active_inputs().empty());
    EXPECT_TRUE(func->stages()[i].logic().empty());
    EXPECT_TRUE(func->stages()[i].active_outputs().empty());
  }

  func->AddEmptyStages(0);
  EXPECT_EQ(func->stages().size(), 4);
}

TEST_F(ScheduledFunctionTest, GetStageIndex) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  func->AddEmptyStages(2);

  XLS_ASSERT_OK_AND_ASSIGN(
      Node * lit1,
      func->MakeNodeInStage<Literal>(1, SourceInfo(), Value(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * lit2,
      func->MakeNodeInStage<Literal>(2, SourceInfo(), Value(UBits(2, 32))));

  EXPECT_THAT(func->GetStageIndex(lit1), IsOkAndHolds(1));
  EXPECT_THAT(func->GetStageIndex(lit2), IsOkAndHolds(2));
  EXPECT_THAT(func->GetStageIndex(FindNode("x", func)), IsOkAndHolds(0));
  EXPECT_THAT(func->GetStageIndex(FindNode("add.3", func)), IsOkAndHolds(0));
}

TEST_F(ScheduledFunctionTest, AddNodeToStage) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  func->AddEmptyStages(1);

  XLS_ASSERT_OK_AND_ASSIGN(
      Node * lit, func->MakeNode<Literal>(SourceInfo(), Value(UBits(10, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(bool added, func->AddNodeToStage(1, lit));
  EXPECT_TRUE(added);
  EXPECT_THAT(func->GetStageIndex(lit), IsOkAndHolds(1));

  // Adding an existing node should return false.
  EXPECT_THAT(func->AddNodeToStage(1, lit), IsOkAndHolds(false));
}

TEST_F(ScheduledFunctionTest, MakeNodeInStage) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  func->AddEmptyStages(1);

  XLS_ASSERT_OK_AND_ASSIGN(
      Literal * literal,
      func->MakeNodeInStage<Literal>(1, SourceInfo(), Value(UBits(42, 32))));
  EXPECT_THAT(func->GetStageIndex(literal), IsOkAndHolds(1));
}

TEST_F(ScheduledFunctionTest, MakeNodeWithNameInStage) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  func->AddEmptyStages(1);

  XLS_ASSERT_OK_AND_ASSIGN(
      Literal * literal, func->MakeNodeWithNameInStage<Literal>(
                             1, SourceInfo(), Value(UBits(42, 32)), "my_lit"));
  EXPECT_THAT(func->GetStageIndex(literal), IsOkAndHolds(1));
  EXPECT_EQ(literal->GetName(), "my_lit");
}

TEST_F(ScheduledFunctionTest, CloneScheduledFunction) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * func,
                           CreateScheduledFunction(p.get()));
  func->AddEmptyStages(2);

  XLS_ASSERT_OK(func->MakeNodeWithNameInStage<Literal>(
      0, SourceInfo(), Value(UBits(1, 32)), "my_x"));
  XLS_ASSERT_OK(func->MakeNodeWithNameInStage<Literal>(
      0, SourceInfo(), Value(UBits(2, 32)), "my_y"));
  XLS_ASSERT_OK(func->MakeNodeWithNameInStage<Literal>(
      1, SourceInfo(), Value(UBits(3, 32)), "my_z"));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * cloned_func,
                           func->Clone("cloned", p.get()));

  EXPECT_EQ(cloned_func->stages().size(), 3);
  EXPECT_TRUE(cloned_func->IsScheduled());

  Node* cloned_x = FindNode("my_x", cloned_func);
  Node* cloned_y = FindNode("my_y", cloned_func);
  Node* cloned_z = FindNode("my_z", cloned_func);

  EXPECT_THAT(cloned_func->GetStageIndex(cloned_x), IsOkAndHolds(0));
  EXPECT_THAT(cloned_func->GetStageIndex(cloned_y), IsOkAndHolds(0));
  EXPECT_THAT(cloned_func->GetStageIndex(cloned_z), IsOkAndHolds(1));

  // Verify Stage contents
  EXPECT_TRUE(cloned_func->stages()[0].contains(cloned_x));
  EXPECT_TRUE(cloned_func->stages()[0].contains(cloned_y));
  EXPECT_FALSE(cloned_func->stages()[0].contains(cloned_z));
  EXPECT_FALSE(cloned_func->stages()[1].contains(cloned_x));
  EXPECT_FALSE(cloned_func->stages()[1].contains(cloned_y));
  EXPECT_TRUE(cloned_func->stages()[1].contains(cloned_z));
}

TEST_F(FunctionTest, AttributeDataTest) {
  auto p = CreatePackage();
  FunctionBuilder b("f", p.get());
  b.Param("x", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.BuildWithReturnValue(b.Tuple({})));

  f->AddAttribute(AttributeData(AttributeKind::kFuzzTest, {}));

  EXPECT_TRUE(f->HasAttribute(AttributeKind::kFuzzTest));
  EXPECT_FALSE(f->HasAttribute(AttributeKind::kTest));
  EXPECT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0].kind(), AttributeKind::kFuzzTest);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f_clone, f->Clone("f_clone"));
  EXPECT_TRUE(f_clone->HasAttribute(AttributeKind::kFuzzTest));
  EXPECT_EQ(f_clone->attributes().size(), 1);

  EXPECT_THAT(f->DumpIr(), HasSubstr("#[fuzz_test]"));

  f->set_non_synth(true);
  EXPECT_THAT(f->DumpIr(), HasSubstr("#[non_synth]"));
  EXPECT_THAT(f->DumpIr(), HasSubstr("#[fuzz_test]"));
}

TEST_F(FunctionTest, AttributeSerializationWithArgumentsTest) {
  auto p = CreatePackage();
  FunctionBuilder b("f", p.get());
  b.Param("x", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.BuildWithReturnValue(b.Tuple({})));

  std::vector<AttributeData::Argument> args;
  args.push_back("ident");
  args.push_back(AttributeData::StringLiteralArgument{.text = "literal"});
  args.push_back(AttributeData::StringKeyValueArgument{
      .first = "key", .second = "backticked", .is_backticked = true});
  args.push_back(AttributeData::IntKeyValueArgument{"int_key", 42});

  f->AddAttribute(AttributeData(AttributeKind::kFuzzTest, args));

  EXPECT_THAT(
      f->DumpIr(),
      HasSubstr(
          "#[fuzz_test(ident, \"literal\", key=`backticked`, int_key=42)]"));
}

TEST_F(FunctionTest, MoveFromClearsSourceFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb("src", p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue sum = fb.Add(x, fb.Literal(UBits(1, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * src, fb.BuildWithReturnValue(sum));

  Function* dst = p->AddFunction(std::make_unique<Function>("dst", p.get()));
  dst->MoveFrom(*src);

  EXPECT_EQ(src->node_count(), 0);
  EXPECT_TRUE(src->params().empty());
  EXPECT_EQ(src->return_value(), nullptr);
  EXPECT_THAT(TopoSort(src), IsOkAndHolds(testing::IsEmpty()));
  EXPECT_FALSE(src->DumpIr().empty());

  EXPECT_EQ(dst->node_count(), 3);
  EXPECT_EQ(dst->params().size(), 1);
  EXPECT_EQ(dst->return_value(), sum.node());
  EXPECT_THAT(TopoSort(dst), IsOkAndHolds(testing::SizeIs(dst->node_count())));
  XLS_ASSERT_OK(p->RemoveFunction(src));
}

TEST_F(FunctionTest, MoveParamsAndLogicFromClearsSourceFunction) {
  auto p = CreatePackage();
  ScheduledFunctionBuilder fb("src", p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue sum = fb.Add(x, fb.Literal(UBits(1, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(ScheduledFunction * src,
                           fb.BuildWithReturnValue(sum));

  Function* param_dst =
      p->AddFunction(std::make_unique<Function>("param_dst", p.get()));
  Function* logic_dst =
      p->AddFunction(std::make_unique<Function>("logic_dst", p.get()));
  param_dst->MoveParamsFrom(*src);
  logic_dst->MoveLogicFrom(*src);

  EXPECT_EQ(src->node_count(), 0);
  EXPECT_TRUE(src->params().empty());
  EXPECT_EQ(src->return_value(), nullptr);
  for (const Stage& stage : src->stages()) {
    EXPECT_TRUE(stage.empty());
  }
  EXPECT_THAT(TopoSort(src), IsOkAndHolds(testing::IsEmpty()));
  EXPECT_FALSE(src->DumpIr().empty());

  XLS_ASSERT_OK(p->RemoveFunction(src));
  XLS_ASSERT_OK(p->RemoveFunction(param_dst));
  XLS_ASSERT_OK(p->RemoveFunction(logic_dst));
}

TEST_F(FunctionTest, MoveLogicFromClearsControlledStagePointers) {
  auto p = CreatePackage();
  auto src_owned = std::make_unique<ScheduledBlock>("src", p.get());
  ScheduledBlock* src = src_owned.get();
  p->AddBlock(std::move(src_owned));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * iv, src->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * or_node, src->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * aiv, src->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * aor, src->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * ov, src->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * done, src->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 1))));
  Stage stage(iv, or_node, aiv, aor, ov);
  stage.AddNode(aiv);
  stage.AddNode(aor);
  stage.AddNode(ov);
  stage.set_stage_done(done);
  src->AddStage(std::move(stage));

  Block* dst = p->AddBlock(std::make_unique<Block>("dst", p.get()));
  dst->MoveLogicFrom(*src);

  EXPECT_EQ(src->node_count(), 0);
  ASSERT_EQ(src->stages().size(), 1);
  const Stage& remaining = src->stages()[0];
  EXPECT_TRUE(remaining.empty());
  EXPECT_EQ(remaining.inputs_valid(), nullptr);
  EXPECT_EQ(remaining.outputs_ready(), nullptr);
  EXPECT_EQ(remaining.active_inputs_valid(), nullptr);
  EXPECT_EQ(remaining.active_outputs_ready(), nullptr);
  EXPECT_EQ(remaining.outputs_valid(), nullptr);
  EXPECT_EQ(remaining.stage_done(), nullptr);
  EXPECT_FALSE(src->DumpIr().empty());

  XLS_ASSERT_OK(p->RemoveBlock(src));
  XLS_ASSERT_OK(p->RemoveBlock(dst));
}

}  // namespace
}  // namespace xls
