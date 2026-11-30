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

#include <cstdint>
#include <tuple>

#include "absl/status/status.h"
#include "gtest/gtest.h"
#include "llvm/include/llvm/Support/CodeGen.h"
#include "llvm/include/llvm/Target/TargetMachine.h"
#include "xls/common/status/matchers.h"
#include "xls/jit/aot_compiler.h"
#include "xls/jit/jit_evaluator_options.h"
#include "xls/jit/orc_jit.h"

namespace xls {
namespace {

class LlvmCompilerTest : public testing::TestWithParam<int64_t> {};

TEST_P(LlvmCompilerTest, OptimizationLevelControlsBothStages) {
  const int64_t level = GetParam();
  const auto codegen_level = static_cast<llvm::CodeGenOptLevel>(level);
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, OrcJit::Create(level));
  XLS_ASSERT_OK_AND_ASSIGN(auto jit_target, jit->CreateTargetMachine());
  EXPECT_EQ(jit->opt_level(), level);
  EXPECT_EQ(jit_target->getOptLevel(), codegen_level);

  XLS_ASSERT_OK_AND_ASSIGN(
      auto aot,
      AotCompiler::Create(JitEvaluatorOptions().set_opt_level(level)));
  XLS_ASSERT_OK_AND_ASSIGN(auto aot_target, aot->CreateTargetMachine());
  EXPECT_EQ(aot->opt_level(), level);
  EXPECT_EQ(aot_target->getOptLevel(), codegen_level);
}

INSTANTIATE_TEST_SUITE_P(AllLevels, LlvmCompilerTest,
                         testing::Values(0, 1, 2, 3));

class LlvmCodegenOptLevelTest
    : public testing::TestWithParam<std::tuple<int64_t, int64_t>> {};

TEST_P(LlvmCodegenOptLevelTest,
       CodegenOptimizationLevelCanOverrideCommonLevel) {
  const auto [ir_level, codegen_level] = GetParam();
  const auto llvm_codegen_level =
      static_cast<llvm::CodeGenOptLevel>(codegen_level);
  XLS_ASSERT_OK_AND_ASSIGN(
      auto jit, OrcJit::Create(ir_level, false, nullptr, codegen_level));
  XLS_ASSERT_OK_AND_ASSIGN(auto jit_target, jit->CreateTargetMachine());
  EXPECT_EQ(jit->opt_level(), ir_level);
  EXPECT_EQ(jit_target->getOptLevel(), llvm_codegen_level);

  XLS_ASSERT_OK_AND_ASSIGN(
      auto aot,
      AotCompiler::Create(
          JitEvaluatorOptions().set_opt_level(ir_level).set_codegen_opt_level(
              codegen_level)));
  XLS_ASSERT_OK_AND_ASSIGN(auto aot_target, aot->CreateTargetMachine());
  EXPECT_EQ(aot->opt_level(), ir_level);
  EXPECT_EQ(aot_target->getOptLevel(), llvm_codegen_level);
}

INSTANTIATE_TEST_SUITE_P(LevelPairs, LlvmCodegenOptLevelTest,
                         testing::Combine(testing::Values(0, 3),
                                          testing::Values(0, 1, 2, 3)));

class InvalidLlvmOptLevelTest : public testing::TestWithParam<int64_t> {};

TEST_P(InvalidLlvmOptLevelTest, RejectsInvalidOptimizationLevel) {
  const int64_t level = GetParam();
  EXPECT_EQ(OrcJit::Create(level).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(AotCompiler::Create(JitEvaluatorOptions().set_opt_level(level))
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST_P(InvalidLlvmOptLevelTest, RejectsInvalidCodegenOptimizationLevel) {
  const int64_t level = GetParam();
  EXPECT_EQ(OrcJit::Create(3, false, nullptr, level).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      AotCompiler::Create(JitEvaluatorOptions().set_codegen_opt_level(level))
          .status()
          .code(),
      absl::StatusCode::kInvalidArgument);
}

INSTANTIATE_TEST_SUITE_P(OutOfRange, InvalidLlvmOptLevelTest,
                         testing::Values(-1, 4));

}  // namespace
}  // namespace xls
