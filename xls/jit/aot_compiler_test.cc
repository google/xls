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

#include "xls/jit/aot_compiler.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/flags/reflection.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "llvm/include/llvm/ADT/StringExtras.h"
#include "llvm/include/llvm/IR/BasicBlock.h"
#include "llvm/include/llvm/IR/Constants.h"
#include "llvm/include/llvm/IR/DerivedTypes.h"
#include "llvm/include/llvm/IR/Function.h"
#include "llvm/include/llvm/IR/IRBuilder.h"
#include "llvm/include/llvm/IR/Module.h"
#include "llvm/include/llvm/IR/Type.h"
#include "llvm/include/llvm/Object/ObjectFile.h"
#include "llvm/include/llvm/Support/Error.h"
#include "llvm/include/llvm/Support/MemoryBufferRef.h"
#include "llvm/include/llvm/Target/TargetMachine.h"
#include "llvm/include/llvm/TargetParser/Triple.h"
#include "xls/common/status/matchers.h"
#include "xls/jit/jit_evaluator_options.h"

ABSL_DECLARE_FLAG(std::string, aot_target);

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(AotCompilerTest, Riscv64RejectsMemorySanitizer) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "riscv64");

  JitEvaluatorOptions options;
  options.set_include_msan(true);
  EXPECT_THAT(
      AotCompiler::Create(options),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("MemorySanitizer")));
}

TEST(AotCompilerTest, Riscv64Target) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_aot_target, "riscv64");

  XLS_ASSERT_OK_AND_ASSIGN(auto compiler,
                           AotCompiler::Create(JitEvaluatorOptions()));
  XLS_ASSERT_OK_AND_ASSIGN(auto target_machine,
                           compiler->CreateTargetMachine());
  EXPECT_EQ(target_machine->getTargetTriple().getArch(), llvm::Triple::riscv64);
  EXPECT_EQ(target_machine->getTargetCPU(), "generic-rv64");
  EXPECT_THAT(target_machine->getTargetFeatureString().str(), HasSubstr("+m"));
  EXPECT_THAT(target_machine->getTargetFeatureString().str(), HasSubstr("+a"));
  EXPECT_THAT(target_machine->getTargetFeatureString().str(), HasSubstr("+f"));
  EXPECT_THAT(target_machine->getTargetFeatureString().str(), HasSubstr("+d"));
  EXPECT_THAT(target_machine->getTargetFeatureString().str(), HasSubstr("+c"));
  EXPECT_EQ(target_machine->Options.MCOptions.ABIName, "lp64d");

  std::unique_ptr<llvm::Module> module =
      compiler->NewModule("riscv64_aot_test");
  llvm::FunctionType* fn_type = llvm::FunctionType::get(
      llvm::Type::getInt32Ty(*compiler->GetContext()), /*isVarArg=*/false);
  llvm::Function* fn = llvm::Function::Create(
      fn_type, llvm::Function::ExternalLinkage, "noop", module.get());
  llvm::BasicBlock* entry =
      llvm::BasicBlock::Create(*compiler->GetContext(), "entry", fn);
  llvm::IRBuilder<> builder(entry);
  builder.CreateRet(llvm::ConstantInt::get(
      llvm::Type::getInt32Ty(*compiler->GetContext()), 0));

  XLS_ASSERT_OK(compiler->CompileModule(std::move(module)));
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<uint8_t> object_code,
                           compiler->GetObjectCode());
  llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> object =
      llvm::object::ObjectFile::createObjectFile(
          llvm::MemoryBufferRef(llvm::toStringRef(object_code), "riscv64.o"));
  if (!object) {
    FAIL() << llvm::toString(object.takeError());
  }
  EXPECT_TRUE((*object)->isELF());
  EXPECT_EQ((*object)->getArch(), llvm::Triple::riscv64);
}

}  // namespace
}  // namespace xls
