// Copyright 2024 The XLS Authors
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

#include "xls/passes/select_lifting_pass.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/estimators/delay_model/delay_estimators.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

class FakeDelayEstimator : public DelayEstimator {
 public:
  FakeDelayEstimator(std::string name, int64_t const_shift_delay,
                     int64_t var_shift_delay)
      : DelayEstimator(std::move(name)),
        const_shift_delay_(const_shift_delay),
        var_shift_delay_(var_shift_delay) {}
  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    switch (node->op()) {
      case Op::kParam:
      case Op::kLiteral:
        return 0;
      case Op::kShll:
      case Op::kShrl:
      case Op::kShra:
        if (node->operand(1)->Is<Literal>()) {
          return const_shift_delay_;
        }
        return var_shift_delay_;
      case Op::kSel:
        return 30;
      default:
        return 10;
    }
  }

 private:
  int64_t const_shift_delay_;
  int64_t var_shift_delay_;
};

class SelectLiftingPassTest : public IrTestBase {
 protected:
  SelectLiftingPassTest() = default;

  static void SetUpTestSuite() {
    XLS_ASSERT_OK(GetDelayEstimatorManagerSingleton().RegisterDelayEstimator(
        std::make_unique<FakeDelayEstimator>("cheap_var_shift",
                                             /*const_shift_delay=*/10,
                                             /*var_shift_delay=*/10),
        DelayEstimatorPrecedence::kLow));
    XLS_ASSERT_OK(GetDelayEstimatorManagerSingleton().RegisterDelayEstimator(
        std::make_unique<FakeDelayEstimator>("expensive_var_shift",
                                             /*const_shift_delay=*/10,
                                             /*var_shift_delay=*/20),
        DelayEstimatorPrecedence::kLow));
  }

  absl::StatusOr<bool> Run(Function* f,
                           const OptimizationPassOptions& options) {
    PassResults results;
    OptimizationContext context;

    // Run the select lifting pass.
    XLS_ASSIGN_OR_RETURN(bool changed, SelectLiftingPass().RunOnFunctionBase(
                                           f, options, &results, context));

    // Run dce to clean things up.
    XLS_RETURN_IF_ERROR(DeadCodeEliminationPass()
                            .RunOnFunctionBase(f, options, &results, context)
                            .status());

    // Return whether select lifting changed anything.
    return changed;
  }

  absl::StatusOr<bool> Run(Function* f) {
    return Run(f, OptimizationPassOptions());
  }
};

TEST_F(SelectLiftingPassTest, LiftSingleSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue a = fb.Param("array", p->GetArrayType(16, u32_type));
  BValue c = fb.Param("condition", u32_type);
  BValue i = fb.Param("first_index", u32_type);
  BValue j = fb.Param("second_index", u32_type);

  // Create the body of the IR function
  BValue condition_constant = fb.Literal(UBits(10, 32));
  BValue selector = fb.AddCompareOp(Op::kUGt, c, condition_constant);
  BValue array_index_i = fb.ArrayIndex(a, {i});
  BValue array_index_j = fb.ArrayIndex(a, {j});
  BValue select_node = fb.Select(selector, array_index_i, array_index_j);

  // Build the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  // Set the expected outputs
  VLOG(3) << "Before the transformations: " << f->DumpIr();
  EXPECT_EQ(f->node_count(), 9);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After the transformations:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 8);
  VLOG(3) << f->DumpIr();
}

TEST_F(SelectLiftingPassTest, LiftSingleSelectNotModifiedDueToDifferentInputs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue a = fb.Param("array", p->GetArrayType(16, u32_type));
  BValue c = fb.Param("condition", u32_type);
  BValue i = fb.Param("first_index", u32_type);
  BValue j = fb.Param("second_index", u32_type);

  // Create the body of the IR function
  BValue condition_constant = fb.Literal(UBits(10, 32));
  BValue selector = fb.AddCompareOp(Op::kUGt, c, condition_constant);
  BValue array_index_i = fb.ArrayIndex(a, {i});
  BValue select_node = fb.Select(selector, array_index_i, j);

  // Build the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  // Set the expected outputs
  VLOG(3) << "Before the transformations: " << f->DumpIr();
  EXPECT_EQ(f->node_count(), 8);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After the transformations: " << f->DumpIr();
  EXPECT_EQ(f->node_count(), 8);
}

TEST_F(SelectLiftingPassTest,
       LiftSingleSelectNotModifiedDueToDifferentInputTypes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);
  Type* u16_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue a = fb.Param("array", p->GetArrayType(16, u32_type));
  BValue b = fb.Param("array2", p->GetArrayType(16, u16_type));
  BValue c = fb.Param("condition", u32_type);
  BValue i = fb.Param("first_index", u32_type);
  BValue j = fb.Param("second_index", u32_type);

  // Create the body of the IR function
  BValue condition_constant = fb.Literal(UBits(10, 32));
  BValue selector = fb.AddCompareOp(Op::kUGt, c, condition_constant);
  BValue array_index_i = fb.ArrayIndex(a, {i});
  BValue array_index_j = fb.ArrayIndex(b, {j});
  BValue select_node = fb.Select(selector, array_index_i, array_index_j);

  // Build the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  // Set the expected outputs
  VLOG(3) << "Before the transformations: " << f->DumpIr();
  EXPECT_EQ(f->node_count(), 10);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After the transformations: " << f->DumpIr();
  EXPECT_EQ(f->node_count(), 10);
}

TEST_F(SelectLiftingPassTest, LiftSingleSelectWithMultiIndicesArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue a =
      fb.Param("array", p->GetArrayType(16, p->GetArrayType(8, u32_type)));
  BValue c = fb.Param("condition", u32_type);
  BValue i = fb.Param("first_index", u32_type);
  BValue j = fb.Param("second_index", u32_type);

  // Create the body of the IR function
  BValue condition_constant = fb.Literal(UBits(10, 32));
  BValue selector = fb.AddCompareOp(Op::kUGt, c, condition_constant);
  BValue array_index_i = fb.ArrayIndex(a, {i, j});
  BValue array_index_j = fb.ArrayIndex(a, {i, j});
  BValue select_node = fb.Select(selector, array_index_i, array_index_j);

  // Build the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  // Set the expected outputs
  EXPECT_EQ(f->node_count(), 9);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  EXPECT_EQ(f->node_count(), 9);
}

TEST_F(SelectLiftingPassTest, LiftSingleSelectWithIndicesOfDifferentBitwidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);
  Type* u16_type = p->GetBitsType(16);

  // Create the parameters of the IR function
  BValue a = fb.Param("array", p->GetArrayType(16, u32_type));
  BValue c = fb.Param("condition", u32_type);
  BValue i = fb.Param("first_index", u32_type);
  BValue j = fb.Param("second_index", u16_type);

  // Create the body of the IR function
  BValue condition_constant = fb.Literal(UBits(10, 32));
  BValue selector = fb.AddCompareOp(Op::kUGt, c, condition_constant);
  BValue array_index_i = fb.ArrayIndex(a, {i});
  BValue array_index_j = fb.ArrayIndex(a, {j});
  BValue select_node = fb.Select(selector, array_index_i, array_index_j);

  // Build the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  // Set the expected outputs
  EXPECT_EQ(f->node_count(), 9);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  EXPECT_EQ(f->node_count(), 9);
}

TEST_F(SelectLiftingPassTest, LiftSingleSelectWithNoCases) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue a = fb.Param("array", p->GetArrayType(16, u32_type));
  BValue c = fb.Param("condition", u32_type);
  BValue i = fb.Param("first_index", u32_type);

  // Create the body of the IR function
  BValue condition_constant = fb.Literal(UBits(10, 32));
  BValue selector = fb.AddCompareOp(Op::kUGt, c, condition_constant);
  BValue array_index_i = fb.ArrayIndex(a, {i});
  std::vector<BValue> cases;
  BValue select_node = fb.Select(selector, cases, array_index_i);

  // Build the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  // Set the expected outputs
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, LiftBinaryOperationSharedLHS) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue selector = fb.Param("selector", p->GetBitsType(1));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));
  BValue add_a = fb.Add(shared, case_a);
  BValue add_b = fb.Add(shared, case_b);
  BValue select_node = fb.Select(selector, {add_a, add_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue final_selector = fb_expect.Param("selector", p_expect->GetBitsType(1));
  BValue final_shared = fb_expect.Param("shared", p_expect->GetBitsType(32));
  BValue final_case_a = fb_expect.Param("case_a", p_expect->GetBitsType(32));
  BValue final_case_b = fb_expect.Param("case_b", p_expect->GetBitsType(32));
  BValue final_select =
      fb_expect.Select(final_selector, {final_case_a, final_case_b});
  BValue final_add = fb_expect.Add(final_shared, final_select);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_add));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After the transformations:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 6);
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, LiftBinaryOperationSharedRHSWithDefault) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(2));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));
  BValue default_case = fb.Param("default_case", p->GetBitsType(32));

  BValue smul_a = fb.SMul(case_a, shared);
  BValue smul_b = fb.SMul(case_b, shared);
  BValue smul_default = fb.SMul(default_case, shared);
  BValue select_node = fb.Select(selector, {smul_a, smul_b}, smul_default);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue final_selector = fb_expect.Param("selector", p_expect->GetBitsType(2));
  BValue final_shared = fb_expect.Param("shared", p_expect->GetBitsType(32));
  BValue final_case_a = fb_expect.Param("case_a", p_expect->GetBitsType(32));
  BValue final_case_b = fb_expect.Param("case_b", p_expect->GetBitsType(32));
  BValue final_default =
      fb_expect.Param("default_case", p_expect->GetBitsType(32));
  BValue final_select = fb_expect.Select(
      final_selector, {final_case_a, final_case_b}, final_default);
  BValue final_smul = fb_expect.SMul(final_shared, final_select);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_smul));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After the transformations:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 7);
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, DontLiftNonCommutativeInconsistentSide) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(1));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));

  BValue sub_a = fb.Subtract(shared, case_a);
  BValue sub_b = fb.Subtract(case_b, shared);  // Inconsistent side
  BValue select_node = fb.Select(selector, {sub_a, sub_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After no transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 7);
}

TEST_F(SelectLiftingPassTest, DontLiftBinaryOpsUsingDifferentOperationTypes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(1));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));

  BValue add_a = fb.Add(shared, case_a);
  BValue sub_b = fb.Subtract(shared, case_b);
  BValue select_node = fb.Select(selector, {add_a, sub_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After no transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 7);
}

TEST_F(SelectLiftingPassTest, DontLiftBinaryOpsUsingDifferentBitWidths) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(1));
  BValue shared = fb.Param("shared", p->GetBitsType(22));
  BValue case_a = fb.Param("case_a", p->GetBitsType(24));
  BValue case_b = fb.Param("case_b", p->GetBitsType(26));
  BValue shll_a = fb.Shll(shared, case_a);
  BValue shll_b = fb.Shll(shared, case_b);
  BValue select_differ_bitwidth = fb.Select(selector, {shll_a, shll_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(select_differ_bitwidth));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After no transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 7);

  p = CreatePackage();
  FunctionBuilder fb2(TestName(), p.get());

  selector = fb2.Param("selector", p->GetBitsType(1));
  shared = fb2.Param("shared", p->GetBitsType(22));
  case_a = fb2.Param("case_a", p->GetBitsType(24));
  case_b = fb2.Param("case_b", p->GetBitsType(24));
  shll_a = fb2.Shll(shared, case_a);
  shll_b = fb2.Shll(shared, case_b);
  BValue select_same_bitwidth = fb2.Select(selector, {shll_a, shll_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2,
                           fb2.BuildWithReturnValue(select_same_bitwidth));

  EXPECT_THAT(Run(f2), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After the transformation:" << f2->DumpIr();
  EXPECT_EQ(f2->node_count(), 6);
}

TEST_F(SelectLiftingPassTest, DontLiftNonBinaryOperation) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(1));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));
  BValue case_c = fb.Param("case_c", p->GetBitsType(32));
  BValue and_a = fb.And(shared, case_a);
  BValue and_b = fb.And({shared, case_b, case_c});
  BValue select_node = fb.Select(selector, {and_a, and_b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select_node));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After no transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 8);
}

TEST_F(SelectLiftingPassTest, LiftBinaryOpIfDecreasesOutputBitwidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(2));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));
  BValue case_c = fb.Param("case_c", p->GetBitsType(32));

  BValue add_a = fb.Add(shared, case_a);
  BValue add_b = fb.Add(shared, case_b);
  BValue add_c = fb.Add(shared, case_c);
  BValue select = fb.Select(selector, {add_a, add_b, add_c, add_c});
  BValue final_add = fb.Add(add_a, select);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(final_add));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After the transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 9);
}

TEST_F(SelectLiftingPassTest, DontLiftBinaryOpIfIncreasesOutputBitwidth) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue selector = fb.Param("selector", p->GetBitsType(1));
  BValue shared = fb.Param("shared", p->GetBitsType(32));
  BValue case_a = fb.Param("case_a", p->GetBitsType(32));
  BValue case_b = fb.Param("case_b", p->GetBitsType(32));

  BValue add_a = fb.Add(shared, case_a);
  BValue add_b = fb.Add(shared, case_b);
  BValue select = fb.Select(selector, {add_a, add_b});
  BValue later_add = fb.Add(add_a, add_b);
  BValue final_add = fb.Add(later_add, select);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(final_add));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
  VLOG(3) << "After no transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 9);
}

TEST_F(SelectLiftingPassTest, LiftUnaryAndInDefaultCase) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue input = fb.Param("input", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));

  BValue and_a = fb.And({input});
  BValue and_b = fb.And({and_a, and_a});
  BValue select = fb.PrioritySelect(s, {and_b}, and_a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 6);
}

TEST_F(SelectLiftingPassTest, LiftUnaryXorInDefaultCase) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  BValue input = fb.Param("input", p->GetBitsType(1));
  BValue s = fb.Param("s", p->GetBitsType(1));

  BValue xor_a = fb.Xor({input});
  BValue xor_b = fb.Xor({xor_a, xor_a});
  BValue select = fb.PrioritySelect(s, {xor_b}, xor_a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  solvers::ScopedVerifyEquivalence stays_equivalent(f);
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
  VLOG(3) << "After transformation:" << f->DumpIr();
  EXPECT_EQ(f->node_count(), 6);
}

// Tests for lifting binary operations with identity cases.

TEST_F(SelectLiftingPassTest, LiftAddWithIdentity) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(2));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));

  BValue x_plus_y = fb.Add(x, y);
  BValue x_plus_z = fb.Add(x, z);

  // sel(s, [x, x + y, x, x + z])
  BValue sel = fb.Select(s, {x, x_plus_y, x, x_plus_z});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: x + sel(s, [0, y, 0, z])
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(2));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue z_exp = fb_expect.Param("z", p_expect->GetBitsType(32));
  BValue zero = fb_expect.Literal(UBits(0, 32));
  BValue inner_sel = fb_expect.Select(s_exp, {zero, y_exp, zero, z_exp});
  BValue final_add = fb_expect.Add(x_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_add));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, LiftSubWithIdentityRhs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue y_minus_x = fb.Subtract(y, x);

  // sel(s, [y - x, y])
  BValue sel = fb.Select(s, {y_minus_x, y});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: y - sel(s, [x, 0])
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue zero = fb_expect.Literal(UBits(0, 32));
  BValue inner_sel = fb_expect.Select(s_exp, {x_exp, zero});
  BValue final_sub = fb_expect.Subtract(y_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_sub));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, LiftAndWithIdentityDefault) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue x_and_y = fb.And(x, y);

  // sel(s, [x & y], default: x)
  BValue sel = fb.Select(s, {x_and_y}, x);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: x & sel(s, [y], default: -1)
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue all_ones = fb_expect.Literal(Bits::AllOnes(32));
  BValue inner_sel = fb_expect.Select(s_exp, {y_exp}, all_ones);
  BValue final_and = fb_expect.And(x_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_and));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, LiftOrWithIdentity) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue x_or_y = fb.Or(x, y);

  // sel(s, [x, x | y])
  BValue sel = fb.Select(s, {x, x_or_y});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: x | sel(s, [0, y])
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue zero = fb_expect.Literal(UBits(0, 32));
  BValue inner_sel = fb_expect.Select(s_exp, {zero, y_exp});
  BValue final_or = fb_expect.Or(x_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_or));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, DontLiftMulWithIdentityFallback) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue x_mul_y = fb.UMul(x, y);

  // sel(s, [x * y, x])
  BValue sel = fb.Select(s, {x_mul_y, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // Fallback heuristic should prevent lifting multiplication with identity.
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, DontLiftConstantShiftsToVariableShift) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Literal(UBits(1, 32));
  BValue z = fb.Literal(UBits(2, 32));

  BValue x_shl_y = fb.Shll(x, y);
  BValue x_shl_z = fb.Shll(x, z);

  // sel(s, [x << 1, x << 2])
  BValue sel = fb.Select(s, {x_shl_y, x_shl_z});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // We do NOT want to lift this to x << sel(s, 1, 2), as variable shifts
  // are more expensive than constant shifts.
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest,
       LiftConstantShiftsToVariableShiftIfProfitableByDelayModel) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Literal(UBits(1, 32));
  BValue z = fb.Literal(UBits(2, 32));

  BValue x_shl_y = fb.Shll(x, y);
  BValue x_shl_z = fb.Shll(x, z);

  // sel(s, [x << 1, x << 2])
  BValue sel = fb.Select(s, {x_shl_y, x_shl_z});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // With 'cheap_var_shift' delay model, const shift delay is 10, var shift
  // delay is 10, sel delay is 30. Latency before = max(0, 10, 10) + 30 = 40.
  // Latency after = max(0, max(0,0,0)+30) + 10 = 40.
  // Since 40 <= 40, lifting should be permitted.
  OptimizationPassOptions opts;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator,
                           GetDelayEstimator("cheap_var_shift"));
  EXPECT_THAT(Run(f, opts), absl_testing::IsOkAndHolds(true));
}

TEST_F(SelectLiftingPassTest,
       DontLiftConstantShiftsToVariableShiftIfUnprofitableByDelayModel) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Literal(UBits(1, 32));
  BValue z = fb.Literal(UBits(2, 32));

  BValue x_shl_y = fb.Shll(x, y);
  BValue x_shl_z = fb.Shll(x, z);

  // sel(s, [x << 1, x << 2])
  BValue sel = fb.Select(s, {x_shl_y, x_shl_z});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // With 'expensive_var_shift' delay model, const shift delay is 10, var shift
  // delay is 20, sel delay is 30.
  // Latency before = max(0, 10, 10) + 30 = 40.
  // Latency after = max(0, max(0,0,0)+30) + 20 = 50.
  // Since 50 > 40, lifting should be inhibited.
  OptimizationPassOptions opts;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator,
                           GetDelayEstimator("expensive_var_shift"));
  EXPECT_THAT(Run(f, opts), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, LiftAddWithDifferentLhs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));

  BValue x_plus_y = fb.Add(x, y);
  BValue z_plus_y = fb.Add(z, y);

  // sel(s, [x + y, z + y]) // Lifts y
  BValue sel = fb.Select(s, {x_plus_y, z_plus_y});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: sel(s, [x, z]) + y
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue z_exp = fb_expect.Param("z", p_expect->GetBitsType(32));
  BValue inner_sel = fb_expect.Select(s_exp, {x_exp, z_exp});
  BValue final_add = fb_expect.Add(y_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_add));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, LiftCommutativeInconsistentSide) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));

  BValue x_plus_y = fb.Add(x, y);
  BValue z_plus_x = fb.Add(z, x);  // x is on the other side

  // sel(s, [x + y, z + x])
  BValue sel = fb.Select(s, {x_plus_y, z_plus_x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: x + sel(s, [y, z])
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue z_exp = fb_expect.Param("z", p_expect->GetBitsType(32));
  BValue inner_sel = fb_expect.Select(s_exp, {y_exp, z_exp});
  BValue final_add = fb_expect.Add(x_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_add));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, LiftSubSharedRHSNoIdentity) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));

  BValue y_minus_x = fb.Subtract(y, x);
  BValue z_minus_x = fb.Subtract(z, x);

  // sel(s, [y - x, z - x])  -- Should lift x
  BValue sel = fb.Select(s, {y_minus_x, z_minus_x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  // Expected: sel(s, [y, z]) - x
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue z_exp = fb_expect.Param("z", p_expect->GetBitsType(32));
  BValue inner_sel = fb_expect.Select(s_exp, {y_exp, z_exp});
  BValue final_sub = fb_expect.Subtract(inner_sel, x_exp);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_sub));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, DontLiftSubSharedRHSWithIdentity) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue y_minus_x = fb.Subtract(y, x);

  // sel(s, [y - x, x])  -- Should NOT lift x
  BValue sel = fb.Select(s, {y_minus_x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, LiftWideSelectDueToProfitability) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(8));  // Wide selector
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));

  BValue x_plus_y = fb.Add(x, y);

  std::vector<BValue> cases;
  for (int i = 0; i < (1 << 8); ++i) {
    if (i % 2 == 0) {
      cases.push_back(x);
    } else {
      cases.push_back(x_plus_y);
    }
  }

  BValue sel = fb.Select(s, cases);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // This IS profitable as 128 ADDs are replaced by 1 ADD.
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));
}

void IrFuzzSelectLifting(FuzzPackageWithArgs fuzz_package_with_args) {
  SelectLiftingPass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}

TEST_F(SelectLiftingPassTest, LiftMulWithIdentityWithDelayModel) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue x_mul_y = fb.UMul(x, y);

  // sel(s, [x * y, x])
  BValue sel = fb.Select(s, {x_mul_y, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // With unit delay model, latency of sel(s, x*y, x) is 2, and latency of
  // x*sel(s, y, 1) is 2, so lifting is permitted.
  OptimizationPassOptions opts;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));
  EXPECT_THAT(Run(f, opts), absl_testing::IsOkAndHolds(true));

  // Expected: x * sel(s, [y, 1])
  auto p_expect = CreatePackage();
  FunctionBuilder fb_expect(TestName(), p_expect.get());
  BValue s_exp = fb_expect.Param("s", p_expect->GetBitsType(1));
  BValue x_exp = fb_expect.Param("x", p_expect->GetBitsType(32));
  BValue y_exp = fb_expect.Param("y", p_expect->GetBitsType(32));
  BValue one = fb_expect.Literal(UBits(1, 32));
  BValue inner_sel = fb_expect.Select(s_exp, {y_exp, one});
  BValue final_mul = fb_expect.UMul(x_exp, inner_sel);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f_expect,
                           fb_expect.BuildWithReturnValue(final_mul));
  EXPECT_TRUE(f->IsDefinitelyEqualTo(f_expect));
}

TEST_F(SelectLiftingPassTest, DontLiftMulWithIdentityIfLatencyIncreases) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue c_val = fb.Param("c_val", p->GetBitsType(32));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue lit = fb.Literal(UBits(0, 32));
  BValue cond = fb.AddCompareOp(Op::kSGe, c_val, lit);
  BValue x_mul_y = fb.UMul(x, y);

  // sel(cond, x*y, x)
  BValue sel = fb.Select(cond, {x_mul_y, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // With unit delay model, cond arrives at time 1.
  // Latency of sel(cond, x*y, x) is max(1, 1, 0) + 1 = 2.
  // Latency of x*sel(cond, y, 1) is max(0, max(1,0,0)+1) + 1 = 3.
  // Since 3 > 2, lifting should be inhibited.
  OptimizationPassOptions opts;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));
  EXPECT_THAT(Run(f, opts), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, LiftCompareIfLatencyPermits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue s = fb.Param("s", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  BValue x_ne_y = fb.Ne(x, y);
  BValue zero = fb.Literal(UBits(0, 32));
  BValue x_ne_zero = fb.Ne(x, zero);

  // sel(s, [x != y, x != 0]) -> should lift to Ne(x, sel(s, [y, 0]))
  BValue sel = fb.Select(s, {x_ne_y, x_ne_zero});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  // Force latency check by providing a delay estimator
  OptimizationPassOptions opts;
  XLS_ASSERT_OK_AND_ASSIGN(opts.delay_estimator, GetDelayEstimator("unit"));

  // This should fail/crash initially with the production error!
  EXPECT_THAT(Run(f, opts), absl_testing::IsOkAndHolds(true));
}

TEST_F(SelectLiftingPassTest, LiftThroughOneHotSelectWithOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue x = fb.Param("x", u32_type);
  BValue y = fb.Param("y", u32_type);
  BValue selector = fb.Param("selector", p->GetBitsType(2));

  BValue oh_selector = fb.OneHot(selector, LsbOrMsb::kLsb);

  BValue zero = fb.Literal(UBits(0, 32));
  BValue x_add_zero = fb.Add(x, zero);
  BValue x_add_y = fb.Add(x, y);

  BValue ohs = fb.OneHotSelect(oh_selector, {x_add_zero, x_add_y, x_add_zero});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Add(m::Param("x"),
             m::OneHotSelect(m::OneHot(m::Param("selector"), LsbOrMsb::kLsb),
                             {m::Literal(0), m::Param("y"), m::Literal(0)})));
}

TEST_F(SelectLiftingPassTest, NoLiftThroughOneHotSelectWithoutOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue x = fb.Param("x", u32_type);
  BValue y = fb.Param("y", u32_type);
  BValue selector = fb.Param("selector", p->GetBitsType(3));

  BValue zero = fb.Literal(UBits(0, 32));
  BValue x_add_zero = fb.Add(x, zero);
  BValue x_add_y = fb.Add(x, y);

  BValue ohs = fb.OneHotSelect(selector, {x_add_zero, x_add_y, x_add_zero});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, LiftAndThroughOneHotSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue x = fb.Param("x", u32_type);
  BValue y = fb.Param("y", u32_type);
  BValue z = fb.Param("z", u32_type);
  BValue selector = fb.Param("selector", p->GetBitsType(2));

  BValue x_and_y = fb.And(x, y);
  BValue x_and_z = fb.And(x, z);

  BValue ohs = fb.OneHotSelect(selector, {x_and_y, x_and_z});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::And(m::Param("x"), m::OneHotSelect(m::Param("selector"),
                                            {m::Param("y"), m::Param("z")})));
}

TEST_F(SelectLiftingPassTest, LiftSubThroughOneHotSelectWithOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue val = fb.Param("val", u32_type);
  BValue x = fb.Param("x", u32_type);
  BValue y = fb.Param("y", u32_type);
  BValue selector = fb.Param("selector", p->GetBitsType(1));

  BValue oh_selector = fb.OneHot(selector, LsbOrMsb::kLsb);

  BValue sub_x = fb.Subtract(val, x);
  BValue sub_y = fb.Subtract(val, y);

  BValue ohs = fb.OneHotSelect(oh_selector, {sub_x, sub_y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Sub(m::Param("val"),
             m::OneHotSelect(m::OneHot(m::Param("selector"), LsbOrMsb::kLsb),
                             {m::Param("x"), m::Param("y")})));
}

TEST_F(SelectLiftingPassTest,
       LiftMulThroughOneHotSelectWithAtMostOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue val = fb.Param("val", u32_type);
  BValue x = fb.Param("x", u32_type);
  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);

  BValue eq_1 = fb.Eq(x, fb.Literal(UBits(1, 32)));
  BValue eq_2 = fb.Eq(x, fb.Literal(UBits(2, 32)));
  BValue selector = fb.Concat({eq_2, eq_1});

  BValue mul_a = fb.UMul(val, a);
  BValue mul_b = fb.UMul(val, b);

  BValue ohs = fb.OneHotSelect(selector, {mul_a, mul_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::UMul(m::Param("val"),
              m::OneHotSelect(m::Concat(m::Eq(m::Param("x"), m::Literal(2)),
                                        m::Eq(m::Param("x"), m::Literal(1))),
                              {m::Param("a"), m::Param("b")})));
}

TEST_F(SelectLiftingPassTest,
       NoLiftMulThroughOneHotSelectWithNonOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue val = fb.Param("val", u32_type);
  BValue selector = fb.Param("selector", p->GetBitsType(2));
  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);

  BValue mul_a = fb.UMul(val, a);
  BValue mul_b = fb.UMul(val, b);

  BValue ohs = fb.OneHotSelect(selector, {mul_a, mul_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, LiftOrThroughOneHotSelectWithNonzeroSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);
  BValue param_p = fb.Param("p", p->GetBitsType(2));

  BValue selector = fb.Or(param_p, fb.Literal(UBits(1, 2)));

  BValue constant = fb.Literal(UBits(42, 32));
  BValue or_a = fb.Or(a, constant);
  BValue or_b = fb.Or(b, constant);

  BValue ohs = fb.OneHotSelect(selector, {or_a, or_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  // This should fail initially (RED state)
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Or(m::Literal(42), m::OneHotSelect(m::Or(m::Param("p"), m::Literal(1)),
                                            {m::Param("a"), m::Param("b")})));
}

TEST_F(SelectLiftingPassTest,
       NoLiftOrThroughOneHotSelectWithMaybeZeroSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);
  BValue selector = fb.Param("selector", p->GetBitsType(2));

  BValue constant = fb.Literal(UBits(42, 32));
  BValue or_a = fb.Or(a, constant);
  BValue or_b = fb.Or(b, constant);

  BValue ohs = fb.OneHotSelect(selector, {or_a, or_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest,
       LiftArrayIndexThroughOneHotSelectWithAtMostOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue zero = fb.Literal(UBits(0, 32));
  BValue val1 = fb.Param("val1", u32_type);
  BValue val2 = fb.Param("val2", u32_type);
  BValue array = fb.Array({zero, val1, val2}, u32_type);

  BValue x = fb.Param("x", u32_type);
  BValue eq_1 = fb.Eq(x, fb.Literal(UBits(1, 32)));
  BValue eq_2 = fb.Eq(x, fb.Literal(UBits(2, 32)));
  BValue selector = fb.Concat({eq_2, eq_1});

  BValue idx0 = fb.Param("idx0", u32_type);
  BValue idx1 = fb.Param("idx1", u32_type);
  BValue access0 = fb.ArrayIndex(array, {idx0});
  BValue access1 = fb.ArrayIndex(array, {idx1});
  BValue ohs = fb.OneHotSelect(selector, {access0, access1});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  // This should fail initially (RED state)
  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::ArrayIndex(
          m::Array(m::Literal(0), m::Param("val1"), m::Param("val2")),
          {m::OneHotSelect(m::Concat(m::Eq(m::Param("x"), m::Literal(2)),
                                     m::Eq(m::Param("x"), m::Literal(1))),
                           {m::Param("idx0"), m::Param("idx1")})}));
}

TEST_F(SelectLiftingPassTest,
       NoLiftArrayIndexThroughOneHotSelectWithAtMostOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue non_zero = fb.Literal(UBits(42, 32));
  BValue val1 = fb.Param("val1", u32_type);
  BValue val2 = fb.Param("val2", u32_type);
  BValue array = fb.Array({non_zero, val1, val2}, u32_type);

  BValue x = fb.Param("x", u32_type);
  BValue eq_1 = fb.Eq(x, fb.Literal(UBits(1, 32)));
  BValue eq_2 = fb.Eq(x, fb.Literal(UBits(2, 32)));
  BValue selector = fb.Concat({eq_2, eq_1});

  BValue idx0 = fb.Param("idx0", u32_type);
  BValue idx1 = fb.Param("idx1", u32_type);
  BValue access0 = fb.ArrayIndex(array, {idx0});
  BValue access1 = fb.ArrayIndex(array, {idx1});
  BValue ohs = fb.OneHotSelect(selector, {access0, access1});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest,
       LiftShllValueThroughOneHotSelectWithAtMostOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);
  BValue shift_amount = fb.Param("shift_amount", u32_type);

  BValue shll_a = fb.Shll(a, shift_amount);
  BValue shll_b = fb.Shll(b, shift_amount);

  BValue x = fb.Param("x", u32_type);
  BValue eq_1 = fb.Eq(x, fb.Literal(UBits(1, 32)));
  BValue eq_2 = fb.Eq(x, fb.Literal(UBits(2, 32)));
  BValue selector = fb.Concat({eq_2, eq_1});

  BValue ohs = fb.OneHotSelect(selector, {shll_a, shll_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Shll(m::OneHotSelect(m::Concat(m::Eq(m::Param("x"), m::Literal(2)),
                                        m::Eq(m::Param("x"), m::Literal(1))),
                              {m::Param("a"), m::Param("b")}),
              m::Param("shift_amount")));
}

TEST_F(SelectLiftingPassTest,
       LiftEqThroughOneHotSelectWithAtMostOneHotSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);
  BValue const_42 = fb.Literal(UBits(42, 32));

  BValue eq_a = fb.Eq(const_42, a);
  BValue eq_b = fb.Eq(const_42, b);

  BValue x = fb.Param("x", u32_type);
  BValue eq_1 = fb.Eq(x, fb.Literal(UBits(1, 32)));
  BValue eq_2 = fb.Eq(x, fb.Literal(UBits(2, 32)));
  BValue selector = fb.Concat({eq_2, eq_1});

  BValue ohs = fb.OneHotSelect(selector, {eq_a, eq_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Eq(m::Literal(42),
            m::OneHotSelect(m::Concat(m::Eq(m::Param("x"), m::Literal(2)),
                                      m::Eq(m::Param("x"), m::Literal(1))),
                            {m::Param("a"), m::Param("b")})));
}

TEST_F(SelectLiftingPassTest,
       NoLiftEqThroughOneHotSelectWithAtMostOneHotSelectorAndUnknownShared) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);

  BValue a = fb.Param("a", u32_type);
  BValue b = fb.Param("b", u32_type);
  BValue unknown_val = fb.Param("unknown_val", u32_type);

  BValue eq_a = fb.Eq(unknown_val, a);
  BValue eq_b = fb.Eq(unknown_val, b);

  BValue x = fb.Param("x", u32_type);
  BValue eq_1 = fb.Eq(x, fb.Literal(UBits(1, 32)));
  BValue eq_2 = fb.Eq(x, fb.Literal(UBits(2, 32)));
  BValue selector = fb.Concat({eq_2, eq_1});

  BValue ohs = fb.OneHotSelect(selector, {eq_a, eq_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));

  EXPECT_THAT(Run(f), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, NoLiftSMulWithOneBitOperandAndIdentityCase) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(1));
  BValue prod = fb.SMul(x, y, /*bit_count=*/8);
  BValue res = fb.Select(sel, {x, prod});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(res));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * delay_estimator,
                           GetDelayEstimator("unit"));
  OptimizationPassOptions options;
  options.delay_estimator = delay_estimator;

  solvers::ScopedVerifyEquivalence sve(f);
  EXPECT_THAT(Run(f, options), absl_testing::IsOkAndHolds(false));
}

TEST_F(SelectLiftingPassTest, NoLiftMulWithZeroBitOperandAndIdentityCase) {
  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * delay_estimator,
                           GetDelayEstimator("unit"));
  OptimizationPassOptions options;
  options.delay_estimator = delay_estimator;

  for (Op op : {Op::kUMul, Op::kSMul}) {
    auto p = CreatePackage();
    FunctionBuilder fb(TestName(), p.get());
    BValue sel = fb.Param("sel", p->GetBitsType(1));
    BValue x = fb.Param("x", p->GetBitsType(8));
    BValue y = fb.Param("y", p->GetBitsType(0));
    BValue prod = op == Op::kUMul ? fb.UMul(x, y, /*bit_count=*/8)
                                  : fb.SMul(x, y, /*bit_count=*/8);
    BValue res = fb.Select(sel, {x, prod});
    XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(res));

    solvers::ScopedVerifyEquivalence sve(f);
    EXPECT_THAT(Run(f, options), absl_testing::IsOkAndHolds(false));
  }
}

FUZZ_TEST(IrFuzzTest, IrFuzzSelectLifting)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace

}  // namespace xls
