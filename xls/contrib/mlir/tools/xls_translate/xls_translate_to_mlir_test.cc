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

#include "xls/contrib/mlir/tools/xls_translate/xls_translate_to_mlir.h"

#include <memory>
#include <optional>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/include/llvm/ADT/SmallVector.h"
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/include/mlir/IR/Diagnostics.h"
#include "mlir/include/mlir/IR/MLIRContext.h"
#include "mlir/include/mlir/IR/Operation.h"
#include "mlir/include/mlir/IR/OwningOpRef.h"
#include "mlir/include/mlir/IR/Verifier.h"
#include "mlir/include/mlir/Support/LLVM.h"
#include "xls/common/status/matchers.h"
#include "xls/contrib/mlir/IR/xls_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/nodes.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"

namespace {

// Not in `mlir::xls` so that `xls::` in XLS status macros resolves to `::xls`.
using ::mlir::Diagnostic;
using ::mlir::MLIRContext;
using ::mlir::Operation;
using ::mlir::OwningOpRef;
using ::mlir::ScopedDiagnosticHandler;
using ::mlir::xls::AssertOp;
using ::mlir::xls::XlsDialect;
using ::mlir::xls::XlsToMlirXlsTranslate;
using ::testing::HasSubstr;

class XlsToMlirXlsTranslateTest : public ::testing::Test {
 protected:
  XlsToMlirXlsTranslateTest() {
    ctx_.loadDialect<XlsDialect, mlir::func::FuncDialect>();
  }

  MLIRContext ctx_;
};

// Empty labels are rejected by the XLS IR builder and verifier, so the nodes
// below are added directly to emulate unverified or older XLS IR.

TEST_F(XlsToMlirXlsTranslateTest, EmptyAssertLabelIsDropped) {
  ::xls::Package package("test_package");
  ::xls::FunctionBuilder fb("f", &package);
  ::xls::BValue tkn = fb.Param("tkn", package.GetTokenType());
  ::xls::BValue cond = fb.Param("cond", package.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(::xls::Function * fn, fb.BuildWithReturnValue(tkn));
  ::xls::Assert* assert_node = fn->AddNode(std::make_unique<::xls::Assert>(
      ::xls::SourceInfo(), tkn.node(), cond.node(), "msg", /*label=*/"",
      /*original_label=*/std::nullopt, /*name=*/"assert", fn));
  XLS_ASSERT_OK(fn->set_return_value(assert_node));

  OwningOpRef<Operation*> module = XlsToMlirXlsTranslate(package, &ctx_);
  ASSERT_TRUE(module);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));

  llvm::SmallVector<AssertOp> asserts;
  module->walk([&](AssertOp op) { asserts.push_back(op); });
  ASSERT_EQ(asserts.size(), 1);
  EXPECT_EQ(asserts.front().getMessage(), "msg");
  EXPECT_FALSE(asserts.front().getLabel().has_value());
}

TEST_F(XlsToMlirXlsTranslateTest, EmptyCoverLabelIsRejected) {
  ::xls::Package package("test_package");
  ::xls::FunctionBuilder fb("f", &package);
  ::xls::BValue cond = fb.Param("cond", package.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(::xls::Function * fn, fb.BuildWithReturnValue(cond));
  fn->AddNode(std::make_unique<::xls::Cover>(
      ::xls::SourceInfo(), cond.node(), /*label=*/"",
      /*original_label=*/std::nullopt, /*name=*/"cover", fn));

  std::string error;
  ScopedDiagnosticHandler handler(&ctx_, [&](Diagnostic& diag) {
    error = diag.str();
    return mlir::success();
  });
  EXPECT_FALSE(XlsToMlirXlsTranslate(package, &ctx_));
  EXPECT_THAT(error, HasSubstr("cover node 'cover' has an empty label"));
}

}  // namespace
