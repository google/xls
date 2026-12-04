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

#include "xls/jit/llvm_compiler.h"

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/include/llvm/Support/CodeGen.h"
#include "llvm/include/llvm/Target/TargetMachine.h"
#include "xls/common/status/matchers.h"
#include "xls/jit/aot_compiler.h"
#include "xls/jit/jit_evaluator_options.h"
#include "xls/jit/orc_jit.h"

namespace xls {
namespace {

TEST(LlvmCompilerTest, IndependentCodegenOptimizationLevel) {
  for (int64_t ir_level : {0, 3}) {
    for (int64_t codegen_level : {0, 1, 2, 3}) {
      SCOPED_TRACE(ir_level);
      SCOPED_TRACE(codegen_level);
      XLS_ASSERT_OK_AND_ASSIGN(
          auto jit, OrcJit::Create(ir_level, false, nullptr, codegen_level));
      XLS_ASSERT_OK_AND_ASSIGN(auto jit_target, jit->CreateTargetMachine());
      EXPECT_EQ(jit_target->getOptLevel(),
                static_cast<llvm::CodeGenOptLevel>(codegen_level));
      EXPECT_EQ(jit->opt_level(), ir_level);

      XLS_ASSERT_OK_AND_ASSIGN(
          auto aot,
          AotCompiler::Create(JitEvaluatorOptions()
                                  .set_opt_level(ir_level)
                                  .set_codegen_opt_level(codegen_level)));
      XLS_ASSERT_OK_AND_ASSIGN(auto aot_target, aot->CreateTargetMachine());
      EXPECT_EQ(aot_target->getOptLevel(),
                static_cast<llvm::CodeGenOptLevel>(codegen_level));
      EXPECT_EQ(aot->opt_level(), ir_level);
    }
  }
}

TEST(LlvmCompilerTest, RejectInvalidCodegenOptimizationLevel) {
  const int64_t invalid_levels[] = {-1, 4, std::numeric_limits<int64_t>::max()};
  for (int64_t level : invalid_levels) {
    EXPECT_THAT(OrcJit::Create(3, false, nullptr, level),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(
        AotCompiler::Create(JitEvaluatorOptions().set_codegen_opt_level(level)),
        absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(LlvmCompilerTest, PreserveDefaultCodegenOptimizationLevel) {
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, OrcJit::Create());
  XLS_ASSERT_OK_AND_ASSIGN(auto target, jit->CreateTargetMachine());
  EXPECT_EQ(target->getOptLevel(), llvm::CodeGenOptLevel::Default);
}

}  // namespace
}  // namespace xls
