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

#ifndef XLS_PASSES_RESOURCE_SHARING_PASS_TEST_BASE_H_
#define XLS_PASSES_RESOURCE_SHARING_PASS_TEST_BASE_H_

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/btree_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "cppitertools/zip.hpp"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/events.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/passes/bit_provenance_analysis.h"
#include "xls/passes/folding_graph.h"
#include "xls/passes/node_dependency_analysis.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/resource_sharing_equivalence.h"
#include "xls/passes/resource_sharing_pass.h"
#include "xls/passes/visibility_expr_builder.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace xls {

using ::absl_testing::IsOkAndHolds;
using ::xls::solvers::ScopedVerifyEquivalence;

namespace m = ::xls::op_matchers;

inline uint64_t NumberOfNodes(Function* f, absl::Span<const Op> node_types) {
  uint64_t c = 0;
  for (Node* node : f->nodes()) {
    if (node->OpIn(node_types)) {
      c++;
    }
  }

  return c;
}

inline uint64_t NumberOfAdders(Function* f) {
  return NumberOfNodes(f, {Op::kAdd, Op::kSub});
}

inline uint64_t NumberOfSelects(Function* f) {
  return NumberOfNodes(f, {Op::kPrioritySel, Op::kOneHotSel, Op::kSel});
}

inline uint64_t NumberOfMultiplications(Function* f) {
  return NumberOfNodes(f, {Op::kSMul, Op::kUMul});
}

inline uint64_t NumberOfShifts(Function* f) {
  return NumberOfNodes(f, {Op::kShll, Op::kShra, Op::kShrl});
}

inline void InterpretAndCheck(Function* f, const std::vector<int32_t>& inputs,
                              const std::vector<uint32_t>& input_bitwidths,
                              const std::vector<bool>& input_signs,
                              int32_t expected_output,
                              int32_t expected_output_bitwidth) {
  // Translate the inputs to IR values
  std::vector<Value> IR_inputs;
  for (auto [input, input_bitwidth, input_sign] :
       iter::zip(inputs, input_bitwidths, input_signs)) {
    if (input_sign) {
      IR_inputs.push_back(Value(SBits(input, input_bitwidth)));
    } else {
      IR_inputs.push_back(Value(UBits(input, input_bitwidth)));
    }
  }

  // Interpret the function with the specified inputs
  XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> r,
                           InterpretFunction(f, IR_inputs));

  // Check the output
  EXPECT_EQ(r.value, Value(UBits(expected_output, expected_output_bitwidth)));
}

inline void InterpretAndCheck(Function* f, const std::vector<int32_t>& inputs,
                              const std::vector<uint32_t>& input_bitwidths,
                              int32_t expected_output,
                              int32_t expected_output_bitwidth) {
  // Prepare the list of default signs, one per input
  std::vector<bool> signs(inputs.size(), true);

  // Run() the IR and check the result
  InterpretAndCheck(f, inputs, input_bitwidths, signs, expected_output,
                    expected_output_bitwidth);
}

inline void InterpretAndCheck(Function* f, const std::vector<int32_t>& inputs,
                              int32_t expected_output) {
  // Prepare the list of default bitwidths, one per input
  std::vector<uint32_t> bitwidths(inputs.size(), 32);

  // Run() the IR and check the result
  InterpretAndCheck(f, inputs, bitwidths, expected_output, 32);
}

template <typename PassRunner>
class ResourceSharingPassTestBase : public IrTestBase {
 protected:
  absl::StatusOr<bool> Run(Function* f) { return PassRunner::RunPass(f); }
};

TYPED_TEST_SUITE_P(ResourceSharingPassTestBase);

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSingleUnsignedMultiplication) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  BValue mulIJ = fb.UMul(i, j);
  BValue mulKZ = fb.UMul(k, z);
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));
  BValue add = fb.Add(mulKZ, kNeg1);
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {mulIJ, add}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {1, 0, 0, 2, 3}, 5);
  InterpretAndCheck(f, {0, 2, 3, 0, 0}, 6);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSingleUnsignedMultiplication2) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);
  BValue o = fb.Param("o", u32_type);
  BValue l = fb.Param("l", u32_type);

  // Create the IR body
  BValue mulIJ = fb.UMul(i, j);
  BValue mulKZ = fb.UMul(k, z);
  BValue mulOL = fb.UMul(o, l);
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));
  BValue add = fb.Add(mulKZ, kNeg1);
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue k2 = fb.Literal(UBits(2, 32));
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue isOp2 = fb.Eq(op, k2);
  BValue sub_selector = fb.Concat({isOp1, isOp0});
  BValue selector = fb.Concat({isOp2, sub_selector});
  BValue select = fb.PrioritySelect(selector, {mulIJ, add, mulOL}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {1, 0, 0, 2, 3, 0, 0}, 5);
  InterpretAndCheck(f, {0, 2, 3, 0, 0, 0, 0}, 6);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSingleSignedMultiplication) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  BValue mulIJ = fb.SMul(i, j);
  BValue mulKZ = fb.SMul(k, z);
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));
  BValue add = fb.Add(mulKZ, kNeg1);
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {mulIJ, add}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {1, 0, 0, 2, 3}, 5);
  InterpretAndCheck(f, {0, 2, 3, 0, 0}, 6);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeMultipleUnsignedMultiplications) {
  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u32_type = package->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);
  BValue w = fb.Param("w", u32_type);
  BValue p = fb.Param("p", u32_type);
  BValue o = fb.Param("o", u32_type);
  BValue y = fb.Param("y", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue k1_31bits = fb.Literal(UBits(1, 31));
  BValue k2 = fb.Literal(UBits(2, 32));
  BValue k3 = fb.Literal(UBits(3, 32));
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));

  // Step 1: results
  BValue result0 = fb.UMul(i, j);

  BValue mulKZ = fb.UMul(k, z);
  BValue result1 = fb.Add(mulKZ, kNeg1);

  BValue mulWP = fb.UMul(w, p);
  BValue result2 = fb.Add(mulWP, k1);

  BValue mulOY = fb.UMul(o, y);
  BValue mulOY_0_1 = fb.BitSlice(mulOY, 0, 1);
  BValue mulOY_1_32 = fb.BitSlice(mulOY, 1, 31);

  BValue add0 = fb.Add(mulOY_1_32, k1_31bits);
  BValue result3 = fb.Concat({add0, mulOY_0_1});

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue isOp2 = fb.Eq(op, k2);
  BValue isOp3 = fb.Eq(op, k3);
  BValue selector = fb.Concat({isOp3, isOp2, isOp1, isOp0});
  BValue select =
      fb.PrioritySelect(selector, {result0, result1, result2, result3}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {3, 0, 0, 0, 0, 0, 0, 2, 3}, 8);
  InterpretAndCheck(f, {2, 0, 0, 0, 0, 2, 3, 0, 0}, 7);
  InterpretAndCheck(f, {1, 0, 0, 2, 3, 0, 0, 0, 0}, 5);
  InterpretAndCheck(f, {0, 2, 3, 0, 0, 0, 0, 0, 0}, 6);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeMultipleSignedMultiplications) {
  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u32_type = package->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);
  BValue w = fb.Param("w", u32_type);
  BValue p = fb.Param("p", u32_type);
  BValue o = fb.Param("o", u32_type);
  BValue y = fb.Param("y", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue k1_31bits = fb.Literal(UBits(1, 31));
  BValue k2 = fb.Literal(UBits(2, 32));
  BValue k3 = fb.Literal(UBits(3, 32));
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));

  // Step 1: results
  BValue result0 = fb.SMul(i, j);

  BValue mulKZ = fb.SMul(k, z);
  BValue result1 = fb.Add(mulKZ, kNeg1);

  BValue mulWP = fb.SMul(w, p);
  BValue result2 = fb.Add(mulWP, k1);

  BValue mulOY = fb.SMul(o, y);
  BValue mulOY_0_1 = fb.BitSlice(mulOY, 0, 1);
  BValue mulOY_1_32 = fb.BitSlice(mulOY, 1, 31);

  BValue add0 = fb.Add(mulOY_1_32, k1_31bits);
  BValue result3 = fb.Concat({add0, mulOY_0_1});

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue isOp2 = fb.Eq(op, k2);
  BValue isOp3 = fb.Eq(op, k3);
  BValue selector = fb.Concat({isOp3, isOp2, isOp1, isOp0});
  BValue select =
      fb.PrioritySelect(selector, {result0, result1, result2, result3}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {3, 0, 0, 0, 0, 0, 0, 2, 3}, 8);
  InterpretAndCheck(f, {2, 0, 0, 0, 0, 2, 3, 0, 0}, 7);
  InterpretAndCheck(f, {1, 0, 0, 2, 3, 0, 0, 0, 0}, 5);
  InterpretAndCheck(f, {0, 2, 3, 0, 0, 0, 0, 0, 0}, 6);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeMutuallyExclusiveAnds) {
  // Define the IR code
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  Type* u8_type = p->GetBitsType(8);
  Type* u1_type = p->GetBitsType(1);

  BValue cond = fb.Param("cond", u1_type);
  BValue a1 = fb.Param("a1", u8_type);
  BValue b1 = fb.Param("b1", u8_type);
  BValue c1 = fb.Param("c1", u8_type);
  BValue a2 = fb.Param("a2", u8_type);
  BValue b2 = fb.Param("b2", u8_type);
  BValue c2 = fb.Param("c2", u8_type);

  BValue and1 = fb.And({a1, b1, c1});
  BValue and2 = fb.And({a2, b2, c2});

  BValue select = fb.PrioritySelect(cond, {and1}, and2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // Run() the transformation and check that it succeeded.
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(100));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  uint64_t number_of_ands = NumberOfNodes(f, {Op::kAnd});
  EXPECT_EQ(number_of_ands, 1);

  InterpretAndCheck(f, {1, 7, 3, 15, 0, 0, 0}, {1, 8, 8, 8, 8, 8, 8},
                    {false, false, false, false, false, false, false}, 3, 8);
  InterpretAndCheck(f, {0, 0, 0, 0, 7, 3, 15}, {1, 8, 8, 8, 8, 8, 8},
                    {false, false, false, false, false, false, false}, 3, 8);
}

TYPED_TEST_P(ResourceSharingPassTestBase, NoFoldAndsDifferentOperandCount) {
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u32_type = p->GetBitsType(32);
  Type* u1_type = p->GetBitsType(1);
  BValue cond = fb.Param("cond", u1_type);
  BValue a1 = fb.Param("a1", u32_type);
  BValue b1 = fb.Param("b1", u32_type);
  BValue a2 = fb.Param("a2", u32_type);
  BValue b2 = fb.Param("b2", u32_type);
  BValue c2 = fb.Param("c2", u32_type);

  BValue and1 = fb.And({a1, b1});
  BValue and2 = fb.And({a2, b2, c2});
  BValue select = fb.PrioritySelect(cond, {and1}, and2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(false));
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeAndsDifferentWidth) {
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u16_type = p->GetBitsType(16);
  Type* u32_type = p->GetBitsType(32);
  Type* u1_type = p->GetBitsType(1);
  BValue cond = fb.Param("cond", u1_type);
  BValue a1 = fb.Param("a1", u16_type);
  BValue b1 = fb.Param("b1", u16_type);
  BValue a2 = fb.Param("a2", u32_type);
  BValue b2 = fb.Param("b2", u32_type);

  BValue and1 = fb.And({a1, b1});
  BValue and1_ext = fb.ZeroExtend(and1, 32);
  BValue and2 = fb.And({a2, b2});
  BValue select = fb.PrioritySelect(cond, {and1_ext}, and2);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(100));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfNodes(f, {Op::kAnd}), 1);
}

TYPED_TEST_P(ResourceSharingPassTestBase, NotPossibleFolding0) {
  // The next IR has been generated from the following DSLX code:
  /*
  pub fn my_main_function (op: u32, i: u32, j: u32, k: u32, z: u32) -> u32{
    let v0 = i * j;
    let v1 = (k * z) - u32:1;
    let v = match op {
      u32:0 => v0,
      u32:1 => v1,
      _ => fail!("unsupported_operation", zero!<u32>()),
    };
    v + v0 + v1
  }
  */

  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u32_type = package->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));

  // Step 1: results
  BValue result0 = fb.UMul(i, j);
  BValue mulKZ = fb.UMul(k, z);
  BValue result1 = fb.Add(mulKZ, kNeg1);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {result0, result1}, k0);

  // Step 3: post-select computation
  BValue post_select_add0 = fb.Add(select, result0);
  BValue post_select_add1 = fb.Add(post_select_add0, result1);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(post_select_add1));

  // We expect the transformation to be not applicable
  EXPECT_THAT(this->Run(f), IsOkAndHolds(false));
}

TYPED_TEST_P(ResourceSharingPassTestBase, NotPossibleFolding1) {
  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u32_type = package->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue o = fb.Param("o", u32_type);
  BValue y = fb.Param("y", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1_31bits = fb.Literal(UBits(1, 31));

  // Step 1: results
  BValue mulIJ = fb.UMul(i, j);

  BValue mulOY = fb.UMul(o, y);
  BValue mulOY_0_1 = fb.BitSlice(mulOY, 0, 1);
  BValue mulOY_1_32 = fb.BitSlice(mulOY, 1, 31);

  BValue add0 = fb.Add(mulOY_1_32, k1_31bits);
  BValue concat = fb.Concat({add0, mulOY_0_1});

  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp0_32bits = fb.SignExtend(isOp0, 32);
  BValue and0 = fb.And(mulIJ, isOp0_32bits);

  BValue add1 = fb.Add(and0, concat);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(add1));

  // We expect the transformation to be not applicable
  EXPECT_THAT(this->Run(f), IsOkAndHolds(false));
}

TYPED_TEST_P(ResourceSharingPassTestBase, NotPossibleFolding2) {
  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u46_type = package->GetBitsType(46);

  // Create the parameters of the IR function
  BValue x0 = fb.Param("x0", u46_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 46));
  BValue k42 = fb.Literal(UBits(42, 46));

  // Step 1: results
  BValue mul_x0_k42 = fb.UMul(x0, k42, 92);
  BValue mul_x0_x0 = fb.UMul(x0, x0);
  BValue mul_x0_k42_91_1 = fb.BitSlice(mul_x0_k42, 91, 1);
  BValue mul_x0_x0_41_2 = fb.BitSlice(mul_x0_x0, 41, 2);
  BValue x3 = fb.ZeroExtend(mul_x0_k42_91_1, 46);

  // Step 2: select the result to return
  BValue select = fb.PrioritySelect(mul_x0_x0_41_2, {mul_x0_x0, x3}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation to be not applicable
  EXPECT_THAT(this->Run(f), IsOkAndHolds(false));
}

TYPED_TEST_P(ResourceSharingPassTestBase, NotPossibleFolding3) {
  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u32_type = package->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));

  // Step 1: results
  BValue result0 = fb.SMul(i, j);
  BValue mulKZ = fb.UMul(k, z);
  BValue result1 = fb.Add(mulKZ, kNeg1);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {result0, result1}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // Cross-sign 32x32->32 smul and umul share a single multiplier via
  // MulEquivalenceMapping.
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
}

TYPED_TEST_P(ResourceSharingPassTestBase, NotPossibleFolding4) {
  // Create the function builder
  auto package = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), package.get());

  // Fetch the types
  Type* u2_type = package->GetBitsType(2);
  Type* u32_type = package->GetBitsType(32);

  // Create the parameters of the IR function
  BValue x = fb.Param("x", u2_type);
  BValue y = fb.Param("y", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k4 = fb.Literal(UBits(4, 16));
  BValue k8 = fb.Literal(UBits(8, 32));

  // Step 1: results
  BValue y_0_15 = fb.BitSlice(y, 0, 16);
  BValue y_16_31 = fb.BitSlice(y, 16, 16);
  BValue mul0 = fb.UMul(y_16_31, k4);
  BValue mul1 = fb.UMul(y_0_15, k8, 16);
  BValue muls = fb.Concat({mul0, mul1});
  BValue mul2 = fb.UMul(y, k8);

  // Step 2: select the result to return
  BValue select = fb.PrioritySelect(x, {muls, mul2}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation to be applicable
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {2, 3}, {2, 32}, {false, false}, 24, 32);
  InterpretAndCheck(f,
                    {
                        1,      // bits = 01
                        131074  // "10" for the most significant 16 bits,
                                // and "10" for the least significant 16 bits
                    },
                    {2, 32},
                    524288     // 2 times 4 stored in the top 16 bits
                        + 16,  // 2 times 8
                    32);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             SkipMultiplicationsThatAreNotPostDominatedBySelectAndNotErased) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));

  // Step 1: results
  BValue mulIJ = fb.UMul(i, j);
  BValue mulKZ = fb.UMul(k, z);
  BValue add = fb.Add(mulKZ, kNeg1);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {mulIJ, add}, k0);

  // Step 3: post-select computation
  BValue post_select_and = fb.And(add, fb.SignExtend(fb.Not(isOp1), 32));
  BValue post_select_add = fb.Add(select, post_select_and);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(post_select_add));

  // We expect the transformation does not apply (both multiplies are used)
  EXPECT_THAT(this->Run(f), IsOkAndHolds(false));

  // We expect the result function has both multiplications still in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 2);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {0, 2, 3, 0, 0}, 6 - 1);
  InterpretAndCheck(f, {1, 0, 0, 2, 3}, 5 + 0);
  InterpretAndCheck(f, {2, 999, 999, 2, 3}, 0 + 5);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeMultiplicationsThatAreNotPostDominatedBySelectButAreErased) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));

  // Step 1: results
  BValue mulIJ = fb.UMul(i, j);
  BValue mulKZ = fb.UMul(k, z);
  BValue add = fb.Add(mulKZ, kNeg1);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {mulIJ, add}, k0);

  // Step 3: post-select computation
  BValue is1Extended = fb.SignExtend(isOp1, 32);
  BValue post_select_and = fb.And(add, is1Extended);
  BValue post_select_add = fb.Add(select, post_select_and);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(post_select_add));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {0, 2, 3, 0, 0}, 6);
  InterpretAndCheck(f, {1, 0, 0, 2, 3}, 10);
  InterpretAndCheck(f, {2, 999, 999, 2, 3}, 0);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeSingleUnsignedMultiplicationDifferentBitwidths) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u16_type = p->GetBitsType(16);
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u16_type);
  BValue z = fb.Param("z", u16_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue k42 = fb.Literal(UBits(42, 16));

  // Step 1: results
  BValue mulIJ = fb.UMul(i, j, 32);
  BValue mulKZ = fb.UMul(k, z, 16);
  BValue add = fb.Add(mulKZ, k42);
  BValue addExtended = fb.ZeroExtend(add, 32);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {mulIJ, addExtended}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  // Unfortunately, ScopedVerifyEquivalence timed out and therefore we did not
  // rely on it.
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {1, 0, 0, 2, 3}, {32, 32, 32, 16, 16}, 48, 32);
  InterpretAndCheck(f, {0, 2, 3, 0, 0}, {32, 32, 32, 16, 16}, 6, 32);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeSingleUnsignedMultiplicationDifferentBitwidths2) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u16_type = p->GetBitsType(16);
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u16_type);
  BValue z = fb.Param("z", u16_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue k42 = fb.Literal(UBits(42, 16));

  // Step 1: results
  BValue mulIJ = fb.SMul(i, j, 32);
  BValue mulKZ = fb.SMul(k, z, 16);
  BValue add = fb.Add(mulKZ, k42);
  BValue addExtended = fb.ZeroExtend(add, 32);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {mulIJ, addExtended}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_muls = NumberOfMultiplications(f);
  EXPECT_EQ(number_of_muls, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {1, 0, 0, 2, -3}, {32, 32, 32, 16, 16}, 36, 32);
  InterpretAndCheck(f, {0, 2, 3, 0, 0}, {32, 32, 32, 16, 16}, 6, 32);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeAdds) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  uint32_t uint_bitwidth = 32;
  Type* uint_type = p->GetBitsType(uint_bitwidth);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", uint_type);
  BValue i = fb.Param("i", uint_type);
  BValue j = fb.Param("j", uint_type);
  BValue k = fb.Param("k", uint_type);
  BValue z = fb.Param("z", uint_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, uint_bitwidth));
  BValue k1 = fb.Literal(UBits(1, uint_bitwidth));
  BValue k2 = fb.Literal(UBits(2, uint_bitwidth));

  // Step 1: results
  BValue addIJ = fb.Add(i, j);
  BValue addKZ = fb.Add(k, z);
  BValue mulKZ = fb.UMul(addKZ, k2);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {addIJ, mulKZ}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_adders = NumberOfAdders(f);
  EXPECT_EQ(number_of_adders, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {0, 3, 4, 2, 124},
                    {uint_bitwidth, uint_bitwidth, uint_bitwidth, uint_bitwidth,
                     uint_bitwidth},
                    7, uint_bitwidth);
  InterpretAndCheck(f, {1, 3, 4, 2, 124},
                    {uint_bitwidth, uint_bitwidth, uint_bitwidth, uint_bitwidth,
                     uint_bitwidth},
                    252, uint_bitwidth);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeAddsWithDifferentBitwidths) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  uint32_t uint_small_bitwidth = 31;
  uint32_t uint_large_bitwidth = 32;
  Type* uint_small_type = p->GetBitsType(uint_small_bitwidth);
  Type* uint_large_type = p->GetBitsType(uint_large_bitwidth);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", uint_large_type);
  BValue i = fb.Param("i", uint_large_type);
  BValue j = fb.Param("j", uint_large_type);
  BValue k = fb.Param("k", uint_small_type);
  BValue z = fb.Param("z", uint_small_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, uint_large_bitwidth));
  BValue k1 = fb.Literal(UBits(1, uint_large_bitwidth));
  BValue k2 = fb.Literal(UBits(2, uint_small_bitwidth));

  // Step 1: results
  BValue addIJ = fb.Add(i, j);
  BValue addKZ = fb.Add(k, z);
  BValue mulKZ_30bits = fb.UMul(addKZ, k2, uint_small_bitwidth);
  BValue mulKZ = fb.ZeroExtend(mulKZ_30bits, uint_large_bitwidth);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {addIJ, mulKZ}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_adders = NumberOfAdders(f);
  EXPECT_EQ(number_of_adders, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(
      f, {0, 3, 4, 2, 124},
      {uint_large_bitwidth, uint_large_bitwidth, uint_large_bitwidth,
       uint_small_bitwidth, uint_small_bitwidth},
      7, uint_large_bitwidth);
  InterpretAndCheck(
      f, {1, 3, 4, 2, 124},
      {uint_large_bitwidth, uint_large_bitwidth, uint_large_bitwidth,
       uint_small_bitwidth, uint_small_bitwidth},
      252, uint_large_bitwidth);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSubs) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  uint32_t int_bitwidth = 36;
  Type* uint_type = p->GetBitsType(int_bitwidth);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", uint_type);
  BValue i = fb.Param("i", uint_type);
  BValue j = fb.Param("j", uint_type);
  BValue k = fb.Param("k", uint_type);
  BValue z = fb.Param("z", uint_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, int_bitwidth));
  BValue k1 = fb.Literal(UBits(1, int_bitwidth));
  BValue k2 = fb.Literal(UBits(2, int_bitwidth));

  // Step 1: results
  BValue addIJ = fb.Subtract(i, j);
  BValue addKZ = fb.Subtract(k, z);
  BValue mulKZ = fb.UMul(addKZ, k2);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {addIJ, mulKZ}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one subtraction in its body
  uint64_t number_of_adders = NumberOfAdders(f);
  EXPECT_EQ(number_of_adders, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(
      f, {0, 5, 2, 2, 124},
      {int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth}, 3,
      int_bitwidth);
  InterpretAndCheck(
      f, {1, 4, 1, 124, 120},
      {int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth}, 8,
      int_bitwidth);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSubs2) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  uint32_t int_bitwidth = 36;
  Type* uint_type = p->GetBitsType(int_bitwidth);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", uint_type);
  BValue i = fb.Param("i", uint_type);
  BValue j = fb.Param("j", uint_type);
  BValue k = fb.Param("k", uint_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, int_bitwidth));
  BValue k1 = fb.Literal(UBits(1, int_bitwidth));

  // Step 1: results
  BValue addIJ = fb.Subtract(i, j);
  BValue addIK = fb.Subtract(i, k);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {addIJ, addIK}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one subtraction in its body
  uint64_t number_of_adders = NumberOfAdders(f);
  EXPECT_EQ(number_of_adders, 1);

  // We expect the result function to have only two priority selects, one for
  // the selection of the operation, and one for the second input (the first
  // input is in common between the two subtractions so we don't need a select
  // for it).
  uint64_t number_of_selects = NumberOfSelects(f);
  EXPECT_EQ(number_of_selects, 2);

  // We expect the result function to include a single concat node and no
  // bitslice nodes.
  uint64_t number_of_concats = NumberOfNodes(f, {Op::kConcat});
  EXPECT_EQ(number_of_concats, 1);
  uint64_t number_of_bitslices = NumberOfNodes(f, {Op::kBitSlice});
  EXPECT_EQ(number_of_bitslices, 0);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(
      f, {0, 5, 2, 3},
      {int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth}, 3,
      int_bitwidth);
  InterpretAndCheck(
      f, {1, 5, 2, 3},
      {int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth, int_bitwidth}, 2,
      int_bitwidth);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSubsWithDifferentBitwidths) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  uint32_t uint_small_bitwidth = 33;
  uint32_t uint_large_bitwidth = 36;
  Type* uint_small_type = p->GetBitsType(uint_small_bitwidth);
  Type* uint_large_type = p->GetBitsType(uint_large_bitwidth);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", uint_large_type);
  BValue i = fb.Param("i", uint_large_type);
  BValue j = fb.Param("j", uint_large_type);
  BValue k = fb.Param("k", uint_small_type);
  BValue z = fb.Param("z", uint_small_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, uint_large_bitwidth));
  BValue k1 = fb.Literal(UBits(1, uint_large_bitwidth));
  BValue k2 = fb.Literal(UBits(2, uint_small_bitwidth));

  // Step 1: results
  BValue addIJ = fb.Subtract(i, j);
  BValue addKZ = fb.Subtract(k, z);
  BValue mulKZ_small_bitwidths = fb.UMul(addKZ, k2, uint_small_bitwidth);
  BValue mulKZ = fb.ZeroExtend(mulKZ_small_bitwidths, uint_large_bitwidth);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {addIJ, mulKZ}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_adders = NumberOfAdders(f);
  EXPECT_EQ(number_of_adders, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(
      f, {0, 5, 2, 2, 124},
      {uint_large_bitwidth, uint_large_bitwidth, uint_large_bitwidth,
       uint_small_bitwidth, uint_small_bitwidth},
      3, uint_large_bitwidth);
  InterpretAndCheck(
      f, {1, 4, 1, 124, 120},
      {uint_large_bitwidth, uint_large_bitwidth, uint_large_bitwidth,
       uint_small_bitwidth, uint_small_bitwidth},
      8, uint_large_bitwidth);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeAddsAndSubs) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  uint32_t uint_bitwidth = 33;
  Type* uint_type = p->GetBitsType(uint_bitwidth);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", uint_type);
  BValue i = fb.Param("i", uint_type);
  BValue j = fb.Param("j", uint_type);
  BValue k = fb.Param("k", uint_type);
  BValue z = fb.Param("z", uint_type);

  // Create the IR body
  //
  // Step 0: constants
  BValue k0 = fb.Literal(UBits(0, uint_bitwidth));
  BValue k1 = fb.Literal(UBits(1, uint_bitwidth));
  BValue k2 = fb.Literal(UBits(2, uint_bitwidth));

  // Step 1: results
  BValue addIJ = fb.Add(i, j);
  BValue negZ = fb.Negate(z);
  BValue addKZ = fb.Subtract(k, negZ);
  BValue mulKZ = fb.UMul(addKZ, k2);

  // Step 2: select the result to return
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {addIJ, mulKZ}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_adders = NumberOfAdders(f);
  EXPECT_EQ(number_of_adders, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {0, 5, 2, 2, -124},
                    {uint_bitwidth, uint_bitwidth, uint_bitwidth, uint_bitwidth,
                     uint_bitwidth},
                    7, uint_bitwidth);
  InterpretAndCheck(f, {1, 4, 1, 124, -120},
                    {uint_bitwidth, uint_bitwidth, uint_bitwidth, uint_bitwidth,
                     uint_bitwidth},
                    8, uint_bitwidth);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeShift) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());

  // Fetch the types
  Type* u32_type = p->GetBitsType(32);

  // Create the parameters of the IR function
  BValue op = fb.Param("op", u32_type);
  BValue i = fb.Param("i", u32_type);
  BValue j = fb.Param("j", u32_type);
  BValue k = fb.Param("k", u32_type);
  BValue z = fb.Param("z", u32_type);

  // Create the IR body
  BValue shiftIJ = fb.Shll(i, j);
  BValue shiftKZ = fb.Shll(k, z);
  BValue kNeg1 = fb.Literal(UBits(4294967295, 32));
  BValue add = fb.Add(shiftKZ, kNeg1);
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue isOp0 = fb.Eq(op, k0);
  BValue isOp1 = fb.Eq(op, k1);
  BValue selector = fb.Concat({isOp1, isOp0});
  BValue select = fb.PrioritySelect(selector, {shiftIJ, add}, k0);

  // Create the function
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));

  // We expect the transformation successfully completed and it returned true
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(100));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));

  // We expect the result function has only one multiplication in its body
  uint64_t number_of_shifts = NumberOfShifts(f);
  EXPECT_EQ(number_of_shifts, 1);

  // We expect the resource sharing optimization to have preserved the
  // inputs/outputs pairs we know to be valid.
  InterpretAndCheck(f, {1, 0, 0, 4, 1}, 7);
  InterpretAndCheck(f, {0, 8, 1, 0, 0}, 16);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeMultipliesAndAddsUsedByTwoSelects) {
  // Create the function builder
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  BValue op = fb.Param("op", p->GetBitsType(32));
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue z = fb.Param("z", p->GetBitsType(32));
  BValue mul1 = fb.UMul(x, y);
  BValue mul2 = fb.UMul(x, z);
  BValue mul3 = fb.UMul(y, z);
  BValue k0 = fb.Literal(UBits(0, 32));
  BValue k1 = fb.Literal(UBits(1, 32));
  BValue k2 = fb.Literal(UBits(2, 32));
  BValue k3 = fb.Literal(UBits(3, 32));
  BValue mul1_inc = fb.Add(mul1, k1);
  BValue mul2_dec = fb.Subtract(mul2, k1);
  BValue mul3_inc = fb.Add(mul3, k1);
  // Intent: mul1 and mul2 are mutually exclusive, but neither are with mul3.
  // mul1 is used if: (op == k0 || op == k1)
  // mul2 is used if: (op != k0 && op != k1 && op != k3)
  // mul3 is used if: (op != k1 && op != k2)
  // muls 1 and 3 are used if op == k0 ; muls 2 and 3 are used if op > k3
  // This test intentionally uses 2 priority selects and default values.
  BValue selector1 = fb.Concat({fb.Eq(op, k2), fb.Eq(op, k1)});
  BValue select1 = fb.PrioritySelect(selector1, {mul1_inc, mul2_dec}, mul3_inc);
  BValue selector2 = fb.Concat({fb.Eq(op, k3), fb.Eq(op, k1), fb.Eq(op, k0)});
  BValue select2 = fb.PrioritySelect(selector2, {mul1, mul1, mul3}, mul2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Add(select1, select2)));

  // TODO: Look into getting ScopedVerifyEquivalence to converge more quickly by
  // overriding ShouldTarget to fold smaller bit-width multiplies and adds.
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 2);
  // Note: this counts both the 2 remaining adders and the subtract:
  EXPECT_EQ(NumberOfAdders(f), 3);
  InterpretAndCheck(f, {0, 2, 3, 5}, 16 + 6);
  InterpretAndCheck(f, {1, 2, 3, 5}, 7 + 6);
  InterpretAndCheck(f, {2, 2, 3, 5}, 9 + 10);
  InterpretAndCheck(f, {3, 2, 3, 5}, 16 + 15);
  InterpretAndCheck(f, {4, 2, 3, 5}, 16 + 10);
}

TYPED_TEST_P(ResourceSharingPassTestBase, PreventCyclesInFoldingChains) {
  // Construct two def-use chains: B <- A <- X and D <- C <- Y. Folding X => D
  // makes B depend on Y; folding Y => B would then cause a cycle.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u32 = p->GetBitsType(8);
  BValue i = fb.Param("i", u32);
  BValue X = fb.UMul(i, i, 8, SourceInfo(), "X");
  BValue A = fb.Shll(X, fb.Literal(UBits(1, 8)), SourceInfo(), "A");
  BValue B = fb.Add(A, i, SourceInfo(), "B");
  BValue Y = fb.Add(i, i, SourceInfo(), "Y");
  BValue C = fb.Shll(Y, fb.Literal(UBits(1, 8)), SourceInfo(), "C");
  BValue D = fb.UMul(C, i, 8, SourceInfo(), "D");

  // Make the following pairs mutually exclusive: (X, D) and (Y, B)
  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue sel1 = fb.Select(cond, {X, D});
  BValue sel2 = fb.Select(cond, {B, Y});
  BValue result = fb.Tuple({sel1, sel2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  // Initially, there are 2 multipliers, X and D, and two adders B and Y
  // Only one fold should occur, not both
  EXPECT_EQ(NumberOfMultiplications(f), 2);
  EXPECT_EQ(NumberOfAdders(f), 2);
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
  EXPECT_EQ(NumberOfAdders(f), 2);
}

TYPED_TEST_P(ResourceSharingPassTestBase, PreventCyclesInFoldingChainsNary) {
  // Construct def-use chains: D <- A1, E <- A2, F <- A3, B <- C. Folding all As
  // => B makes it so that folding C with any of D, E, ... causes a cycle since
  // the def-use chains are now D / E / ... <- A1_A2_A3_B, A1_A2_A3_B <- C.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u32 = p->GetBitsType(32);
  BValue i = fb.Param("i", u32);
  BValue A1 = fb.Add(i, i, SourceInfo(), "A1");
  BValue A2 = fb.Add(i, i, SourceInfo(), "A2");
  BValue A3 = fb.Add(i, i, SourceInfo(), "A3");
  BValue C = fb.Shll(i, fb.Literal(UBits(1, 32)), SourceInfo(), "C");
  BValue B = fb.Add(C, i, SourceInfo(), "B");
  BValue D = fb.Shll(A1, fb.Literal(UBits(1, 32)), SourceInfo(), "D");
  BValue E = fb.Shll(A2, fb.Literal(UBits(1, 32)), SourceInfo(), "E");
  BValue F = fb.Shll(A3, fb.Literal(UBits(1, 32)), SourceInfo(), "F");

  // Make the following pairs mutually exclusive: (X, D) and (Y, B)
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue sel1 = fb.Select(cond, {A1, A2, A3, B});
  BValue sel2 = fb.Select(cond, {D, E, F, C});
  BValue result = fb.Tuple({sel1, sel2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  // Initially, there are 4 adders and 4 shifters.
  // All the adders and all but one of the shifters should fold.
  EXPECT_EQ(NumberOfAdders(f), 4);
  EXPECT_EQ(NumberOfShifts(f), 4);
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfAdders(f), 1);
  EXPECT_EQ(NumberOfShifts(f), 2);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             PreventCyclesInFoldingChainsIndirect) {
  // Construct three def-use chains: B <- X, D <- Y, and F <- Z.
  // Folding X => D and Y => F then means folding Z => B would cause a cycle.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  BValue i = fb.Param("i", u8);
  BValue X = fb.UMul(i, i, 8, SourceInfo(), "X");
  BValue B = fb.Shll(X, fb.Literal(UBits(1, 8)), SourceInfo(), "B");
  BValue Y = fb.Xor(i, fb.Literal(UBits(1, 8)), SourceInfo(), "Y");
  BValue D = fb.UMul(Y, i, 8, SourceInfo(), "D");
  BValue Z = fb.Shll(i, fb.Literal(UBits(1, 8)), SourceInfo(), "Z");
  BValue F = fb.Xor(Z, i, SourceInfo(), "F");

  // Exclusivity for multiplies (X, D), xors (Y, F), and shifts (B, Z).
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue sel1 = fb.Select(cond, {X, Y, Z, fb.Literal(UBits(0, 8))});
  BValue sel2 = fb.Select(cond, {B, D, F, fb.Literal(UBits(0, 8))});
  BValue result = fb.Tuple({sel1, sel2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(result));

  // Initially, there are 2 multiplies, 2 xors, and 2 shifters.
  // Two of the three pairs can fold; the third must be rejected to avoid
  // creating an indirect cycle across the three chains.
  EXPECT_EQ(NumberOfMultiplications(f), 2);
  EXPECT_EQ(NumberOfNodes(f, {Op::kXor}), 2);
  EXPECT_EQ(NumberOfShifts(f), 2);
  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kXor}) + NumberOfShifts(f), 3);
}

// Wraps mutual exclusion analysis and binary folding creation
inline absl::StatusOr<std::vector<std::unique_ptr<BinaryFoldingAction>>>
GetBinaryFoldings(Function* f,
                  const ResourceSharingPass::VisibilityAnalyses& visibilities) {
  OptimizationContext context;
  XLS_ASSIGN_OR_RETURN(
      const absl::btree_set<ResourceSharingPass::MutuallyExclPair>
          mutual_exclusivity,
      ResourceSharingPass::ComputeMutualExclusionAnalysis(
          f, context, [](Node* n) { return true; }, visibilities));
  return ResourceSharingPass::ComputeFoldableActions(
      f, mutual_exclusivity, visibilities, ResourceSharingPass::kDefaultConfig);
}

// Wraps nary folding creation, analysis construction, and folding application
// Allows tests to intercept exact binary foldings they want to apply.
inline absl::StatusOr<bool> ApplyBinaryFoldings(
    std::vector<BinaryFoldingAction*> selected_folds, Function* f,
    const ResourceSharingPass::VisibilityAnalyses& visibilities) {
  XLS_RET_CHECK(!selected_folds.empty());
  std::vector<Node*> sources;
  sources.reserve(selected_folds.size());
  for (const auto& fold : selected_folds) {
    sources.push_back(fold->GetFrom());
  }
  XLS_ASSIGN_OR_RETURN(auto mappings,
                       GetNodeEquivalenceMapper().ComputeMappings(
                           sources, selected_folds[0]->GetTo()));
  XLS_RET_CHECK(mappings.has_value());

  XLS_ASSIGN_OR_RETURN(
      std::unique_ptr<NaryFoldingAction> nary_action,
      ResourceSharingPass::MakeNaryFoldingAction(
          selected_folds, /*area_saved=*/1.0, visibilities,
          std::move(*mappings), ResourceSharingPass::kDefaultConfig));

  int64_t next_node_id = f->node_count() + 1;
  BitProvenanceAnalysis bpa;
  XLS_RETURN_IF_ERROR(bpa.Populate(f));
  VisibilityBuilder visibility_builder(
      next_node_id, visibilities.bdd_engine.get(), *visibilities.nda, bpa);
  NodeBackwardDependencyAnalysis nda_backwards;
  XLS_RETURN_IF_ERROR(nda_backwards.Attach(f).status());

  std::vector<std::unique_ptr<NaryFoldingAction>> folding_actions;
  folding_actions.push_back(std::move(nary_action));

  XLS_ASSIGN_OR_RETURN(
      std::vector<const NaryFoldingAction*> performed_folding_actions,
      ResourceSharingPass::PerformFoldingActions(
          f, next_node_id, &visibility_builder, nda_backwards,
          folding_actions));
  return !performed_folding_actions.empty();
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeShiftLeftAndRight) {
  auto fold_shift = [&](Op to_op)
      -> absl::StatusOr<std::pair<std::unique_ptr<Package>, Function*>> {
    auto p = this->CreatePackage();
    FunctionBuilder fb(this->TestName(), p.get());
    Type* u16 = p->GetBitsType(16);
    BValue x = fb.Param("x", u16);
    BValue y = fb.Param("y", u16);
    BValue s = fb.Param("s", u16);
    BValue cond = fb.Param("cond", p->GetBitsType(1));
    BValue shll = fb.Shll(x, s);
    BValue shrl = fb.Shrl(y, s);
    BValue sel = fb.Select(cond, {shll, shrl});

    XLS_ASSIGN_OR_RETURN(Function * f, fb.BuildWithReturnValue(sel));
    EXPECT_EQ(NumberOfShifts(f), 2);

    XLS_ASSIGN_OR_RETURN(ResourceSharingPass::VisibilityAnalyses visibilities,
                         ResourceSharingPass::VisibilityAnalyses::Create(
                             f, ResourceSharingPass::kDefaultConfig));
    XLS_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions,
        GetBinaryFoldings(f, visibilities));
    std::vector<BinaryFoldingAction*> selected_folds;
    for (const auto& action : foldable_actions) {
      if (action->GetTo()->op() == to_op) {
        selected_folds.push_back(action.get());
      }
    }
    XLS_RET_CHECK_EQ(selected_folds.size(), 1);

    ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
    XLS_RETURN_IF_ERROR(
        ApplyBinaryFoldings(selected_folds, f, visibilities).status());
    EXPECT_EQ(NumberOfShifts(f), 1);
    return std::make_pair(std::move(p), f);
  };

  {
    // Shrl -> Shll
    XLS_ASSERT_OK_AND_ASSIGN((auto [package, f]), fold_shift(Op::kShll));
    XLS_ASSERT_OK_AND_ASSIGN(Node * cond, f->GetParamByName("cond"));
    auto shift =
        m::Shll(m::PrioritySelect(m::Eq(cond, m::Literal(1)),
                                  /*cases=*/{m::Reverse(m::Param("y"))},
                                  /*default=*/m::Param("x")),
                m::Param("s"));
    auto matcher1 = m::Select(cond, {shift, m::Reverse(shift)});
    EXPECT_THAT(f->return_value(), matcher1);
  }

  {
    // Shll -> Shrl
    XLS_ASSERT_OK_AND_ASSIGN((auto [package, f]), fold_shift(Op::kShrl));
    XLS_ASSERT_OK_AND_ASSIGN(Node * cond, f->GetParamByName("cond"));
    auto shift =
        m::Shrl(m::PrioritySelect(m::Eq(cond, m::Literal(0)),
                                  /*cases=*/{m::Reverse(m::Param("x"))},
                                  /*default=*/m::Param("y")),
                m::Param("s"));
    auto matcher2 = m::Select(cond, {m::Reverse(shift), shift});
    EXPECT_THAT(f->return_value(), matcher2);
  }
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeShiftLogicalAndArithmetic) {
  auto fold_shift = [&](Op to_op)
      -> absl::StatusOr<std::pair<std::unique_ptr<Package>, Function*>> {
    auto p = this->CreatePackage();
    FunctionBuilder fb(this->TestName(), p.get());
    Type* u16 = p->GetBitsType(16);
    BValue x = fb.Param("x", u16);
    BValue y = fb.Param("y", u16);
    BValue s = fb.Param("s", u16);
    BValue cond = fb.Param("cond", p->GetBitsType(1));

    BValue shrl = fb.Shrl(x, s);
    BValue shra = fb.Shra(y, s);
    BValue sel = fb.Select(cond, {shrl, shra});

    XLS_ASSIGN_OR_RETURN(Function * f, fb.BuildWithReturnValue(sel));
    EXPECT_EQ(NumberOfShifts(f), 2);

    XLS_ASSIGN_OR_RETURN(ResourceSharingPass::VisibilityAnalyses visibilities,
                         ResourceSharingPass::VisibilityAnalyses::Create(
                             f, ResourceSharingPass::kDefaultConfig));
    XLS_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions,
        GetBinaryFoldings(f, visibilities));
    std::vector<BinaryFoldingAction*> selected_folds;
    for (const auto& action : foldable_actions) {
      if (action->GetTo()->op() == to_op) {
        selected_folds.push_back(action.get());
      }
    }
    XLS_RET_CHECK_EQ(selected_folds.size(), 1);

    ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
    XLS_RETURN_IF_ERROR(
        ApplyBinaryFoldings(selected_folds, f, visibilities).status());

    EXPECT_EQ(NumberOfShifts(f), 1);
    return std::make_pair(std::move(p), f);
  };

  {
    // Shrl -> Shra (widening shra to 17 bits).
    XLS_ASSERT_OK_AND_ASSIGN((auto [package, f]), fold_shift(Op::kShra));
    XLS_ASSERT_OK_AND_ASSIGN(Node * cond, f->GetParamByName("cond"));
    auto shift = m::BitSlice(
        m::Shra(m::PrioritySelect(m::Eq(cond, m::Literal(0)),
                                  /*cases=*/{m::ZeroExt(m::Param("x"))},
                                  /*default=*/m::SignExt(m::Param("y"))),
                m::Param("s")),
        /*start=*/0, /*width=*/16);
    auto matcher = m::Select(cond, /*cases=*/{shift, shift});
    EXPECT_THAT(f->return_value(), matcher);
  }

  {
    // Shra -> Shrl (masking shrl with XOR masks).
    XLS_ASSERT_OK_AND_ASSIGN((auto [package, f]), fold_shift(Op::kShrl));
    XLS_ASSERT_OK_AND_ASSIGN(Node * cond, f->GetParamByName("cond"));
    auto msb_mask =
        m::SignExt(m::BitSlice(m::Param("y"), /*start=*/15, /*width=*/1));
    auto shift =
        m::Shrl(m::PrioritySelect(m::Eq(cond, m::Literal(1)),
                                  /*cases=*/{m::Xor(m::Param("y"), msb_mask)},
                                  /*default=*/m::Param("x")),
                m::Param("s"));
    auto matcher = m::Select(cond, /*cases=*/{shift, m::Xor(shift, msb_mask)});
    EXPECT_THAT(f->return_value(), matcher);
  }
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeAllShiftsTogether) {
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u16 = p->GetBitsType(16);
  BValue x = fb.Param("x", u16);
  BValue y = fb.Param("y", u16);
  BValue z = fb.Param("z", u16);
  BValue s = fb.Param("s", u16);
  BValue cond = fb.Param("cond", p->GetBitsType(2));

  BValue shll = fb.Shll(x, s);
  BValue shrl = fb.Shrl(y, s);
  BValue shra = fb.Shra(z, s);
  BValue sel = fb.Select(cond, {shll, shrl, shra}, fb.Literal(UBits(0, 16)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfShifts(f), 3);

  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibilities,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions,
      GetBinaryFoldings(f, visibilities));
  // Select all folds into the left shift.
  std::vector<BinaryFoldingAction*> selected_folds;
  for (const auto& action : foldable_actions) {
    if (action->GetTo()->op() == Op::kShll) {
      selected_folds.push_back(action.get());
    }
  }
  ASSERT_EQ(selected_folds.size(), 2);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  XLS_ASSERT_OK(ApplyBinaryFoldings(selected_folds, f, visibilities).status());
  EXPECT_EQ(NumberOfShifts(f), 1);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeMixedSameAndCrossOpShiftsWithWiderShiftAmounts) {
  // Mutually exclusive shifts spanning shll, shrl, and two shra ops with 3-bit,
  // 5-bit, and 8-bit shift amounts fold into a single barrel shifter.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u8 = p->GetBitsType(8);
  Type* u5 = p->GetBitsType(5);
  Type* u3 = p->GetBitsType(3);
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue x0 = fb.Param("x0", u8);
  BValue x1 = fb.Param("x1", u8);
  BValue x2 = fb.Param("x2", u8);
  BValue x3 = fb.Param("x3", u8);
  BValue s3 = fb.Param("s3", u3);
  BValue s5 = fb.Param("s5", u5);
  BValue s8 = fb.Param("s8", u8);

  BValue shll_s3 = fb.Shll(x0, s3);
  BValue shrl_s8 = fb.Shrl(x1, s8);
  BValue shra_s3 = fb.Shra(x2, s3);
  BValue shra_s5 = fb.Shra(x3, s5);
  BValue sel = fb.Select(cond, {shll_s3, shrl_s8, shra_s3, shra_s5});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfShifts(f), 4);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfShifts(f), 1);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeComparisonAndSubtract) {
  std::unique_ptr<Package> p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u16 = p->GetBitsType(16);
  Type* u8 = p->GetBitsType(8);
  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue sub = fb.Subtract(fb.Param("a", u16), fb.Param("b", u16));
  BValue ult = fb.ULt(fb.Param("x", u8), fb.Param("y", u8));
  BValue sel = fb.Select(cond, {sub, fb.ZeroExtend(ult, 16)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibilities,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions,
      GetBinaryFoldings(f, visibilities));
  std::vector<BinaryFoldingAction*> selected_folds;
  for (const auto& action : foldable_actions) {
    if (action->GetTo()->op() == Op::kSub) {
      selected_folds.push_back(action.get());
    }
  }
  ASSERT_EQ(selected_folds.size(), 1);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  XLS_ASSERT_OK(ApplyBinaryFoldings(selected_folds, f, visibilities).status());

  EXPECT_EQ(NumberOfNodes(f, {Op::kSub}), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kULt}), 0);
  auto sub_folded =
      m::Sub(m::PrioritySelect(m::Eq(cond.node(), m::Literal(1)),
                               /*cases=*/{m::ZeroExt(m::Param("x"))},
                               /*default_value=*/m::Param("a")),
             m::PrioritySelect(m::Eq(cond.node(), m::Literal(1)),
                               /*cases=*/{m::ZeroExt(m::Param("y"))},
                               /*default_value=*/m::Param("b")));
  auto msb = m::ZeroExt(m::BitSlice(sub_folded, /*start=*/15, /*width=*/1));
  EXPECT_THAT(f->return_value(),
              m::Select(cond.node(), /*cases=*/{sub_folded, msb}));
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeMultiArithAndCompareIntoSub) {
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u33 = p->GetBitsType(33);
  BValue cond = fb.Param("cond", p->GetBitsType(3));
  BValue a = fb.Param("a", u33);
  BValue b = fb.Param("b", u33);

  BValue sub0 = fb.Subtract(a, b);
  BValue add0 = fb.Add(a, b);
  BValue sub1 = fb.Subtract(b, a);
  BValue ult0 = fb.ULt(a, b);
  BValue sel =
      fb.PrioritySelect(cond, {add0, sub1, fb.ZeroExtend(ult0, 33)}, sub0);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfAdders(f), 3);
  EXPECT_EQ(NumberOfNodes(f, {Op::kULt}), 1);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(100));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfAdders(f), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kULt}), 0);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeMultiArithAndCompareIntoAdd) {
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u12 = p->GetBitsType(12);
  BValue cond = fb.Param("cond", p->GetBitsType(6));
  BValue a12 = fb.Param("a", u12);
  BValue b12 = fb.Param("b", u12);
  BValue a8 = fb.BitSlice(a12, /*start=*/0, /*width=*/8);
  BValue b8 = fb.BitSlice(b12, /*start=*/0, /*width=*/8);

  BValue add0 = fb.Add(a8, b8);
  BValue eq8 = fb.Eq(b8, a8);
  BValue sub0 = fb.Subtract(a8, b8);
  BValue slt12 = fb.SLt(a12, b12);
  BValue ult8 = fb.ULt(a8, b8);
  BValue sge8 = fb.SGe(a8, b8);
  BValue ne8 = fb.Ne(a8, b8);
  BValue eq8_ext = fb.ZeroExtend(eq8, 8);
  BValue sel = fb.PrioritySelect(
      cond,
      {eq8_ext, sub0, fb.ZeroExtend(slt12, 8), fb.ZeroExtend(ult8, 8),
       fb.ZeroExtend(sge8, 8), fb.ZeroExtend(ne8, 8)},
      add0);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfAdders(f), 2);
  EXPECT_EQ(NumberOfNodes(f, {Op::kEq, Op::kSLt, Op::kULt, Op::kSGe, Op::kNe}),
            5);

  XLS_ASSERT_OK_AND_ASSIGN(ResourceSharingPass::VisibilityAnalyses visibilities,
                           ResourceSharingPass::VisibilityAnalyses::Create(
                               f, ResourceSharingPass::kDefaultConfig));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<std::unique_ptr<BinaryFoldingAction>> foldable_actions,
      GetBinaryFoldings(f, visibilities));
  std::vector<BinaryFoldingAction*> selected_folds;
  for (const auto& action : foldable_actions) {
    if (action->GetTo() == add0.node()) {
      selected_folds.push_back(action.get());
    }
  }
  ASSERT_EQ(selected_folds.size(), 6);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(10));
  XLS_ASSERT_OK(ApplyBinaryFoldings(selected_folds, f, visibilities).status());
  EXPECT_EQ(NumberOfAdders(f), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kSLt, Op::kULt, Op::kSGe, Op::kNe}), 0);
  EXPECT_NE(eq8_ext.node()->operand(0)->op(), Op::kEq);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeCrossSignMultiplications) {
  // Full-precision cross-sign 16x16->32 umul + smul folds into a synthesized
  // 17x17->32 smul.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u16 = p->GetBitsType(16);
  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue a = fb.Param("a", u16);
  BValue b = fb.Param("b", u16);
  BValue c = fb.Param("c", u16);
  BValue d = fb.Param("d", u16);
  BValue umul = fb.UMul(a, b, 32);
  BValue smul = fb.SMul(c, d, 32);
  BValue sel = fb.Select(cond, {umul, smul});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfMultiplications(f), 2);

  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kSMul}), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kUMul}), 0);

  // Exercise MSB-set inputs (0xFFFF, 0x8000) where signed and unsigned
  // products diverge in the upper 16 bits.
  InterpretAndCheck(f, {0, 0xFFFF, 0x8000, 0, 0}, {1, 16, 16, 16, 16},
                    {false, false, false, false, false}, 0x7FFF8000, 32);
  InterpretAndCheck(f, {1, 0, 0, 0xFFFF, 0x8000}, {1, 16, 16, 16, 16},
                    {false, false, false, false, false}, 0x00008000, 32);
}

TYPED_TEST_P(ResourceSharingPassTestBase, MergeSwappedOperandMultiplications) {
  // Asymmetric swapped-operand 16x8->24 smul + 8x16->24 smul folds into a
  // single 16x8->24 smul without widening to 16x16.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u16 = p->GetBitsType(16);
  Type* u8 = p->GetBitsType(8);
  BValue cond = fb.Param("cond", p->GetBitsType(1));
  BValue a16 = fb.Param("a16", u16);
  BValue b8 = fb.Param("b8", u8);
  BValue c8 = fb.Param("c8", u8);
  BValue d16 = fb.Param("d16", u16);
  BValue smul_16_8 = fb.SMul(a16, b8, 24);
  BValue smul_8_16 = fb.SMul(c8, d16, 24);
  BValue sel = fb.Select(cond, {smul_16_8, smul_8_16});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfMultiplications(f), 2);

  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);

  // 0x0100 * 0xFF (-1 in s8) = -0x0100 = 0xFFFF00 in 24-bit two's complement.
  // 0xFE (-2 in s8) * 0x0100 = -0x0200 = 0xFFFE00 in 24-bit two's complement.
  InterpretAndCheck(f, {0, 0x0100, 0xFF, 0, 0}, {1, 16, 8, 8, 16},
                    {false, false, false, false, false}, 0xFFFF00, 24);
  InterpretAndCheck(f, {1, 0, 0, 0xFE, 0x0100}, {1, 16, 8, 8, 16},
                    {false, false, false, false, false}, 0xFFFE00, 24);
}

TYPED_TEST_P(ResourceSharingPassTestBase,
             MergeCrossSignAndSwappedMultiplications) {
  // Small cross-sign and swapped-operand multiplies verified with Z3
  // ScopedVerifyEquivalence.
  auto p = this->CreatePackage();
  FunctionBuilder fb(this->TestName(), p.get());
  Type* u5 = p->GetBitsType(5);
  Type* u4 = p->GetBitsType(4);
  BValue cond = fb.Param("cond", p->GetBitsType(2));
  BValue a5 = fb.Param("a5", u5);
  BValue b5 = fb.Param("b5", u5);
  BValue c5 = fb.Param("c5", u5);
  BValue d4 = fb.Param("d4", u4);
  BValue e4 = fb.Param("e4", u4);
  BValue f5 = fb.Param("f5", u5);
  BValue umul_5_5 = fb.UMul(a5, b5, 10);
  BValue smul_5_4 = fb.SMul(c5, d4, 10);
  BValue smul_4_5 = fb.SMul(e4, f5, 10);
  BValue sel =
      fb.Select(cond, {umul_5_5, smul_5_4, smul_4_5}, fb.Literal(UBits(0, 10)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));
  EXPECT_EQ(NumberOfMultiplications(f), 3);

  ScopedVerifyEquivalence check_equivalent(f, absl::Seconds(20));
  EXPECT_THAT(this->Run(f), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfMultiplications(f), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kSMul}), 1);
  EXPECT_EQ(NumberOfNodes(f, {Op::kUMul}), 0);
}

REGISTER_TYPED_TEST_SUITE_P(
    ResourceSharingPassTestBase, MergeSingleUnsignedMultiplication,
    MergeSingleUnsignedMultiplication2, MergeSingleSignedMultiplication,
    MergeMultipleUnsignedMultiplications, MergeMultipleSignedMultiplications,
    MergeMutuallyExclusiveAnds, NoFoldAndsDifferentOperandCount,
    MergeAndsDifferentWidth, NotPossibleFolding0, NotPossibleFolding1,
    NotPossibleFolding2, NotPossibleFolding3, NotPossibleFolding4,
    SkipMultiplicationsThatAreNotPostDominatedBySelectAndNotErased,
    MergeMultiplicationsThatAreNotPostDominatedBySelectButAreErased,
    MergeSingleUnsignedMultiplicationDifferentBitwidths,
    MergeSingleUnsignedMultiplicationDifferentBitwidths2, MergeAdds,
    MergeAddsWithDifferentBitwidths, MergeSubs, MergeSubs2,
    MergeSubsWithDifferentBitwidths, MergeAddsAndSubs, MergeShift,
    MergeShiftLeftAndRight, MergeShiftLogicalAndArithmetic,
    MergeAllShiftsTogether, MergeMixedSameAndCrossOpShiftsWithWiderShiftAmounts,
    MergeComparisonAndSubtract, MergeMultiArithAndCompareIntoSub,
    MergeMultiArithAndCompareIntoAdd, MergeCrossSignMultiplications,
    MergeSwappedOperandMultiplications, MergeCrossSignAndSwappedMultiplications,
    MergeMultipliesAndAddsUsedByTwoSelects, PreventCyclesInFoldingChains,
    PreventCyclesInFoldingChainsNary, PreventCyclesInFoldingChainsIndirect);

}  // namespace xls

#endif  // XLS_PASSES_RESOURCE_SHARING_PASS_TEST_BASE_H_
