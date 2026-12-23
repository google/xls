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

#include "xls/codegen_v_1_5/convert_to_block.h"

#include <memory>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/codegen.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/file/temp_directory.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/value.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/scheduling_options.h"

namespace xls::codegen {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using verilog::CodegenOptions;

class ConvertToBlockTest : public IrTestBase {
 protected:
  CodegenOptions codegen_options() {
    return CodegenOptions().module_name(TestName());
  }

  SchedulingOptions scheduling_options() {
    return SchedulingOptions{}.pipeline_stages(2);
  }

  TestDelayEstimator delay_estimator_;
};

TEST_F(ConvertToBlockTest, SimpleFunction) {
  auto p = CreatePackage();

  // TODO: https://github.com/google/xls/issues/3356 - Remove this when the
  // pipeline lowers source entity nodes that cannot exist in a final block.
  p->AcceptInvalid();

  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top,
                           fb.BuildWithReturnValue(fb.Add(x, y)));
  XLS_ASSERT_OK(p->SetTop(top));
  TestDelayEstimator delay_estimator;

  BlockConversionContext context;
  PassResults pass_results;
  XLS_ASSERT_OK(ConvertToBlock(p.get(), codegen_options().clock_name("clk"),
                               scheduling_options(), &delay_estimator_, context,
                               &pass_results));

  // TODO: https://github.com/google/xls/issues/3356 - assert stuff.
}

TEST_F(ConvertToBlockTest, IrDumpPathIsPropagatedToBlockConversionPasses) {
  auto p = CreatePackage();
  // TODO: https://github.com/google/xls/issues/3356 - Remove this when the
  // pipeline lowers source entity nodes that cannot exist in a final block.
  p->AcceptInvalid();

  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top,
                           fb.BuildWithReturnValue(fb.Add(x, y)));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK_AND_ASSIGN(TempDirectory dump_dir, TempDirectory::Create());
  CodegenOptions options = codegen_options().clock_name("clk");
  options.set_ir_dump_path(dump_dir.path().string());

  BlockConversionContext context;
  PassResults pass_results;
  XLS_ASSERT_OK(ConvertToBlock(p.get(), options, scheduling_options(),
                               &delay_estimator_, context, &pass_results));

  XLS_ASSERT_OK_AND_ASSIGN(auto dump_files,
                           GetDirectoryEntries(dump_dir.path()));
  EXPECT_FALSE(dump_files.empty());
}

TEST_F(ConvertToBlockTest, IrDumpPathIsPropagatedToPostBlockConversionPasses) {
  auto p = CreatePackage();
  // TODO: https://github.com/google/xls/issues/3356 - Remove this when the
  // pipeline lowers source entity nodes that cannot exist in a final block.
  p->AcceptInvalid();

  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top,
                           fb.BuildWithReturnValue(fb.Add(x, y)));
  XLS_ASSERT_OK(p->SetTop(top));

  CodegenOptions options = codegen_options().clock_name("clk");

  // Produce block IR without requesting dumps. This test is intended to
  // exercise only the post-block-conversion pipeline.
  BlockConversionContext context;
  PassResults block_conversion_results;
  XLS_ASSERT_OK(ConvertToBlock(p.get(), options, scheduling_options(),
                               &delay_estimator_, context,
                               &block_conversion_results));

  XLS_ASSERT_OK_AND_ASSIGN(TempDirectory dump_dir, TempDirectory::Create());
  options.set_ir_dump_path(dump_dir.path().string());

  PassResults post_block_results;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      ConvertBlockToVerilog(p.get(), options, &delay_estimator_,
                            &context.opt_context, &post_block_results));
  EXPECT_FALSE(result.verilog_text.empty());

  XLS_ASSERT_OK_AND_ASSIGN(auto dump_files,
                           GetDirectoryEntries(dump_dir.path()));
  EXPECT_FALSE(dump_files.empty());
}

TEST_F(ConvertToBlockTest, ProcWithExplicitStateAccessNextValueStateElement) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc(), TestName(), "tkn", p.get());
  BSendChannel out_ch_interface =
      pb.AddOutputChannel("out_ch", p->GetBitsType(32));

  BStateElement se = pb.StateElement("state", Value(UBits(0, 32)),
                                     /*non_synthesizable=*/false);
  BValue state_read = pb.StateRead(se);
  BValue current = pb.Identity(state_read);
  BValue add_val = pb.Add(current, pb.Literal(UBits(1, 32)));

  pb.Send(out_ch_interface, add_val);

  pb.Next(se, add_val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build());
  XLS_ASSERT_OK(p->SetTop(top));

  BlockConversionContext context;
  PassResults pass_results;
  XLS_ASSERT_OK(ConvertToBlock(
      p.get(),
      codegen_options().clock_name("clk").reset("rst", false, false, false),
      scheduling_options().opt_level(3), &delay_estimator_, context,
      &pass_results));
}

TEST_F(ConvertToBlockTest,
       PipelinedCodegenWithUnscheduledHelperFunctionAndOptLevelZero) {
  auto p = CreatePackage();

  FunctionBuilder helper_fb("unused_helper", p.get());
  BValue h_x = helper_fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK(helper_fb
                    .BuildWithReturnValue(
                        helper_fb.Add(h_x, helper_fb.Literal(UBits(1, 8))))
                    .status());

  FunctionBuilder top_fb(TestName(), p.get());
  BValue a = top_fb.Param("a", p->GetBitsType(8));
  BValue b = top_fb.Param("b", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top,
                           top_fb.BuildWithReturnValue(top_fb.Add(a, b)));
  XLS_ASSERT_OK(p->SetTop(top));

  BlockConversionContext context;
  PassResults pass_results;
  absl::Status status =
      ConvertToBlock(p.get(), codegen_options().clock_name("clk"),
                     scheduling_options().opt_level(0), &delay_estimator_,
                     context, &pass_results);
  EXPECT_FALSE(p->DumpIr().empty());
  XLS_ASSERT_OK(status);
}

TEST_F(ConvertToBlockTest, CombinationalCodegenRejectsNonFfiInvoke) {
  auto p = CreatePackage();

  FunctionBuilder helper_fb("helper", p.get());
  BValue h_x = helper_fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           helper_fb.BuildWithReturnValue(helper_fb.Add(
                               h_x, helper_fb.Literal(UBits(1, 8)))));

  FunctionBuilder top_fb(TestName(), p.get());
  BValue a = top_fb.Param("a", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * top, top_fb.BuildWithReturnValue(top_fb.Invoke({a}, helper)));
  XLS_ASSERT_OK(p->SetTop(top));

  BlockConversionContext context;
  PassResults pass_results;
  absl::Status status = ConvertToBlock(
      p.get(), codegen_options().generate_combinational(true),
      scheduling_options(), &delay_estimator_, context, &pass_results);
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInternal,
                               HasSubstr("non-FFI function `helper`")));
  EXPECT_FALSE(p->DumpIr().empty());
}

}  // namespace
}  // namespace xls::codegen
