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
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/codegen.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/file/temp_directory.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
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

TEST_F(ConvertToBlockTest, MultiProcCombinationalCycleFailsVerification) {
  auto p = CreatePackage();
  p->AcceptInvalid();

  TokenlessProcBuilder child_pb(NewStyleProc(), "child_b", "tkn", p.get());
  BReceiveChannel child_in =
      child_pb.AddInputChannel("a_to_b", p->GetBitsType(8));
  BSendChannel child_out =
      child_pb.AddOutputChannel("b_to_a", p->GetBitsType(8));
  child_pb.Send(child_out, child_pb.Receive(child_in));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * child_proc, child_pb.Build());

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_a", "tkn", p.get());
  ChannelConfig bypass_fifo = ChannelConfig().WithFifoConfig(FifoConfig(
      /*depth=*/1, /*bypass=*/true, /*register_push_outputs=*/true,
      /*register_pop_outputs=*/false));
  BChannelWithInterfaces a_to_b =
      top_pb.AddChannel("a_to_b", p->GetBitsType(8), ChannelKind::kStreaming,
                        /*initial_values=*/{}, bypass_fifo);
  BChannelWithInterfaces b_to_a =
      top_pb.AddChannel("b_to_a", p->GetBitsType(8), ChannelKind::kStreaming,
                        /*initial_values=*/{}, bypass_fifo);
  top_pb.InstantiateProc("child_inst", child_proc,
                         {a_to_b.receive_interface, b_to_a.send_interface});
  top_pb.Send(a_to_b.send_interface, top_pb.Receive(b_to_a.receive_interface));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top_proc, top_pb.Build());
  XLS_ASSERT_OK(p->SetTop(top_proc));

  EXPECT_THAT(
      Codegen(p.get(),
              codegen_options()
                  .clock_name("clk")
                  .reset("rst", false, false, false)
                  .set_fifo_module(""),
              SchedulingOptions{}.pipeline_stages(1).schedule_all_procs(true),
              &delay_estimator_),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Cycle detected")));
}

}  // namespace
}  // namespace xls::codegen
