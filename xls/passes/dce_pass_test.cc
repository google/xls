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

#include "xls/passes/dce_pass.h"

#include <cstdint>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/value.h"
#include "xls/passes/bdd_query_engine.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/passes/query_engine.h"

namespace xls {
namespace {

namespace m = xls::op_matchers;
using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Not;

class DeadCodeEliminationPassTest : public IrTestBase {
 protected:
  DeadCodeEliminationPassTest() = default;

  absl::StatusOr<bool> Run(FunctionBase* f) {
    PassResults results;
    OptimizationContext context;
    return DeadCodeEliminationPass().RunOnFunctionBase(
        f, OptimizationPassOptions(), &results, context);
  }
};

TEST_F(DeadCodeEliminationPassTest, NoDeadCode) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(x: bits[42], y: bits[42]) -> bits[42] {
       ret neg.1: bits[42] = neg(x)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->node_count(), 3);
  EXPECT_THAT(Run(f), IsOkAndHolds(false));
  EXPECT_EQ(f->node_count(), 3);
}

TEST_F(DeadCodeEliminationPassTest, SomeDeadCode) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(x: bits[42], y: bits[42]) -> bits[42] {
       neg.1: bits[42] = neg(x)
       add.2: bits[42] = add(x, y)
       neg.3: bits[42] = neg(add.2)
       ret sub.4: bits[42] = sub(neg.1, y)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->node_count(), 6);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(f->node_count(), 4);
}

TEST_F(DeadCodeEliminationPassTest, RepeatedOperand) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
     fn func(x: bits[42], y: bits[42]) -> bits[42] {
       neg.1: bits[42] = neg(x)
       add.2: bits[42] = add(neg.1, neg.1)
       ret sub.3: bits[42] = sub(x, y)
     }
  )",
                                                       p.get()));
  EXPECT_EQ(f->node_count(), 5);
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_EQ(f->node_count(), 3);
}

// Verifies that the DCE pass doesn't remove side-effecting ops.
TEST_F(DeadCodeEliminationPassTest, AvoidsSideEffecting) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, ParseFunction(R"(
    fn has_token(x: bits[32], y: bits[32]) -> bits[32] {
      add_1: bits[32] = add(x, y)
      literal_2: bits[1] = literal(value=1)
      my_cover: () = cover(literal_2, label="my_coverpoint")
      tuple_4: ((), bits[32]) = tuple(my_cover, add_1)
      tuple_index_5: () = tuple_index(tuple_4, index=0)
      tuple_index_6: bits[32] = tuple_index(tuple_4, index=1)
      dead_afterall: token = after_all()
      dead_sub: bits[32] = sub(x, y)
      ret sub_9: bits[32] = sub(tuple_index_6, y)
    }
  )",
                                                       p.get()));

  EXPECT_EQ(f->node_count(), 11);
  XLS_EXPECT_OK(f->GetNode("my_cover").status());
  XLS_EXPECT_OK(f->GetNode("tuple_index_5").status());
  XLS_EXPECT_OK(f->GetNode("dead_afterall").status());
  XLS_EXPECT_OK(f->GetNode("dead_sub").status());

  EXPECT_THAT(Run(f), IsOkAndHolds(true));

  EXPECT_EQ(f->node_count(), 8);
  XLS_EXPECT_OK(f->GetNode("my_cover").status());
  EXPECT_THAT(f->GetNode("tuple_index_5"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(f->GetNode("dead_afterall"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(f->GetNode("dead_sub"), StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(DeadCodeEliminationPassTest, Block) {
  auto p = CreatePackage();
  BlockBuilder b(TestName(), p.get());
  BValue x = b.InputPort("x", p->GetBitsType(32));
  BValue y = b.InputPort("y", p->GetBitsType(32));
  b.OutputPort("out", b.Add(x, y));

  // Create a dead literal.
  b.Literal(Value(UBits(123, 32)));

  // Create a dead input port (should not be removed).
  b.InputPort("z", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  EXPECT_EQ(block->node_count(), 6);
  EXPECT_THAT(Run(block), IsOkAndHolds(true));
  EXPECT_EQ(block->node_count(), 5);
}

TEST_F(DeadCodeEliminationPassTest, GateRemoved) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue one_bit = fb.Param("one_bit", p->GetBitsType(1));
  BValue eight_bit = fb.Param("eight_bit", p->GetBitsType(8));
  // Dead value, presumably strength reduction or something got rid of the need
  // for it, possibly something proved that one_bit is always true.
  BValue dead = fb.Gate(one_bit, eight_bit);
  constexpr std::string_view kDeadNodeName = "DeadGate";
  dead.SetName(kDeadNodeName);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(eight_bit));
  EXPECT_THAT(f->GetNode(kDeadNodeName), IsOkAndHolds(m::Gate()));
  EXPECT_THAT(Run(f), IsOkAndHolds(true));
  EXPECT_THAT(f->GetNode(kDeadNodeName), Not(IsOk()));
}

TEST_F(DeadCodeEliminationPassTest, SideEffectingInvokeNotRemoved) {
  auto p = CreatePackage();
  Function* side_effecting;
  {
    FunctionBuilder fb("side_effecting", p.get());
    BValue x = fb.Param("x", p->GetBitsType(32));
    fb.Trace(fb.Literal(Value::Token()), fb.Literal(Value(UBits(1, 1))), {x},
             "x = {}");
    XLS_ASSERT_OK_AND_ASSIGN(
        side_effecting, fb.BuildWithReturnValue(fb.Literal(Value::Tuple({}))));
  }

  FunctionBuilder fb("invoker", p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  fb.Param("y", p->GetBitsType(32));
  fb.Invoke({x}, side_effecting);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(p->GetFunctionBases(),
              UnorderedElementsAre(m::Function("side_effecting"),
                                   m::Function("invoker")));

  EXPECT_THAT(Run(f), IsOkAndHolds(false));

  EXPECT_THAT(p->GetFunctionBases(),
              UnorderedElementsAre(m::Function("side_effecting"),
                                   m::Function("invoker")));
}

class CountingBddQueryEngine : public BddQueryEngine {
 public:
  using BddQueryEngine::BddQueryEngine;

  int64_t gc_count() const { return gc_count_; }

 protected:
  absl::Status PerformGarbageCollection() override {
    ++gc_count_;
    return BddQueryEngine::PerformGarbageCollection();
  }

 private:
  int64_t gc_count_ = 0;
};

TEST_F(DeadCodeEliminationPassTest, OnlyCollectsGarbageForMutatedFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb1("f1", p.get());
  BValue x = fb1.Param("x", p->GetBitsType(4));
  fb1.Add(x, x);  // Dead node to trigger DCE.
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.BuildWithReturnValue(x));

  FunctionBuilder fb2("f2", p.get());
  BValue y = fb2.Param("y", p->GetBitsType(4));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.BuildWithReturnValue(y));

  OptimizationContext context;
  auto* qe1 = context.SharedQueryEngine<CountingBddQueryEngine>(
      f1, BddQueryEngine::kDefaultComplexityLimit);
  auto* qe2 = context.SharedQueryEngine<CountingBddQueryEngine>(
      f2, BddQueryEngine::kDefaultComplexityLimit);
  // Query both engines so both have needs_gc_ set.
  ASSERT_TRUE(qe1->GetBddNode(TreeBitLocation(x.node(), 0)).has_value());
  ASSERT_TRUE(qe2->GetBddNode(TreeBitLocation(y.node(), 0)).has_value());

  PassResults results;
  EXPECT_THAT(DeadCodeEliminationPass().RunOnFunctionBase(
                  f1, OptimizationPassOptions(), &results, context),
              IsOkAndHolds(true));
  EXPECT_EQ(qe1->gc_count(), 1);
  EXPECT_EQ(qe2->gc_count(), 0);
}

void IrFuzzDeadCodeElimination(FuzzPackageWithArgs fuzz_package_with_args) {
  DeadCodeEliminationPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzDeadCodeElimination)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
