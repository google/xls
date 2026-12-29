// Copyright 2021 The XLS Authors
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

#include "xls/codegen/verilog_conversion.h"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "xls/codegen/block_conversion.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/codegen_pass.h"
#include "xls/codegen/codegen_pass_pipeline.h"
#include "xls/codegen/codegen_result.h"
#include "xls/codegen/module_signature.h"
#include "xls/codegen/op_override.h"
#include "xls/codegen/signature_generator.h"
#include "xls/codegen/test_fifos.h"
#include "xls/common/logging/log_lines.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/estimators/delay_model/delay_estimators.h"
#include "xls/ir/bit_push_buffer.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/run_pipeline_schedule.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/scheduling_result.h"
#include "xls/simulation/module_simulator.h"
#include "xls/simulation/module_testbench.h"
#include "xls/simulation/module_testbench_thread.h"
#include "xls/simulation/testbench_signal_capture.h"
#include "xls/simulation/verilog_include.h"
#include "xls/simulation/verilog_test_base.h"
#include "xls/tools/codegen.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace xls {
namespace verilog {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;

constexpr char kTestName[] = "verilog_conversion_test";
constexpr char kTestdataPath[] = "xls/codegen/testdata";

class VerilogConversionTest : public VerilogTestBase {
 protected:
  CodegenOptions codegen_options(
      std::optional<std::string> clock_name = std::nullopt) {
    CodegenOptions options;
    options.use_system_verilog(UseSystemVerilog());
    options.set_fifo_module("xls_fifo_wrapper");
    options.set_nodata_fifo_module("xls_nodata_fifo_wrapper");
    if (clock_name.has_value()) {
      options.clock_name(clock_name.value());
    }
    return options;
  }

  // Make and return a block which adds two u32 numbers.
  absl::StatusOr<Block*> MakeSubtractBlock(std::string_view name,
                                           Package* package) {
    Type* u32 = package->GetBitsType(32);
    BlockBuilder bb(name, package);
    BValue a = bb.InputPort("a", u32);
    BValue b = bb.InputPort("b", u32);
    bb.OutputPort("result", bb.Subtract(a, b));
    return bb.Build();
  }

  // Make and return a register block.
  absl::StatusOr<Block*> MakeRegisterBlock(std::string_view name,
                                           std::string_view clock_name,
                                           Package* package) {
    Type* u32 = package->GetBitsType(32);
    BlockBuilder bb(name, package);
    BValue a = bb.InputPort("a", u32);
    BValue reg_a = bb.InsertRegister(name, a);
    bb.OutputPort("result", reg_a);
    XLS_RETURN_IF_ERROR(bb.block()->AddClockPort(clock_name));
    return bb.Build();
  }

  // Make and return a block which instantiates the given block. Given block
  // should take two u32s (`a` and `b`) and return a u32 (`result`).
  absl::StatusOr<Block*> MakeDelegatingBlock(std::string_view name,
                                             Block* sub_block,
                                             Package* package) {
    Type* u32 = package->GetBitsType(32);
    BlockBuilder bb(name, package);
    BValue x = bb.InputPort("x", u32);
    BValue y = bb.InputPort("y", u32);
    XLS_ASSIGN_OR_RETURN(
        xls::Instantiation * instantiation,
        bb.block()->AddBlockInstantiation(
            absl::StrFormat("%s_instantiation", sub_block->name()), sub_block));
    bb.InstantiationInput(instantiation, "a", x);
    bb.InstantiationInput(instantiation, "b", y);
    BValue result = bb.InstantiationOutput(instantiation, "result");
    bb.OutputPort("z", result);
    return bb.Build();
  }

  absl::StatusOr<Block*> MakeArrayShiftBy1Block(std::string_view name,
                                                int64_t array_size,
                                                Package* package) {
    Type* array_type =
        package->GetArrayType(array_size, package->GetBitsType(32));
    BlockBuilder bb(name, package);
    BValue array = bb.InputPort("array", array_type);
    std::vector<BValue> shifted_elements;
    shifted_elements.reserve(array_size);
    for (int64_t i = 1; i < array_size; ++i) {
      shifted_elements.push_back(
          bb.ArrayIndex(array, {bb.Literal(UBits(i, 32))}));
    }
    shifted_elements.push_back(
        bb.ArrayIndex(array, {bb.Literal(UBits(0, 32))}));
    BValue shifted = bb.Array(shifted_elements, package->GetBitsType(32));
    bb.OutputPort("shifted", shifted);
    return bb.Build();
  }

  // Make and return a block which ANDs two u32 numbers with source location
  absl::StatusOr<Block*> MakeAnnotationTestBlock(std::string_view name,
                                                 Package* package) {
    package->SetFileno(Fileno(0), "test.x");
    Type* u32 = package->GetBitsType(32);
    BlockBuilder bb(name, package);
    BValue a = bb.InputPort("a", u32);
    BValue b = bb.InputPort("b", u32);
    SourceInfo multi(std::vector<SourceLocation>{
        SourceLocation(Fileno(0), Lineno(1), Colno(1)),
        SourceLocation(Fileno(0), Lineno(2), Colno(3))});
    bb.OutputPort("sum", bb.And(a, b, multi));
    return bb.Build();
  }

  absl::StatusOr<CodegenResult> MakeMultiProc(FifoConfig fifo_config,
                                              uint64_t data_width) {
    Package package(TestName());
    Type* uN = package.GetBitsType(data_width);
    XLS_ASSIGN_OR_RETURN(
        Channel * in,
        package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, uN, {},
                                       std::nullopt, FlowControl::kReadyValid));
    XLS_ASSIGN_OR_RETURN(
        Channel * internal,
        package.CreateStreamingChannel(
            "internal", ChannelOps::kSendReceive, uN, {},
            /*fifo_config=*/fifo_config, FlowControl::kReadyValid));
    XLS_ASSIGN_OR_RETURN(
        Channel * out,
        package.CreateStreamingChannel("out", ChannelOps::kSendOnly, uN, {},
                                       std::nullopt, FlowControl::kReadyValid));
    TokenlessProcBuilder in_pb("proc_in", "tkn", &package);
    {
      BValue in_value = in_pb.Receive(in);
      in_pb.Send(internal, in_value);
    }

    TokenlessProcBuilder out_pb("proc_out", "tkn", &package);
    {
      BValue in_value = out_pb.Receive(internal);
      out_pb.Send(out, in_value);
    }

    XLS_RET_CHECK_OK(in_pb.Build({}).status());
    XLS_RET_CHECK_OK(out_pb.Build({}).status());

    SchedulingOptionsFlagsProto scheduling_options_flags_proto;
    scheduling_options_flags_proto.set_delay_model("unit");
    scheduling_options_flags_proto.set_pipeline_stages(2);
    scheduling_options_flags_proto.set_multi_proc(true);
    CodegenFlagsProto codegen_flags_proto;
    codegen_flags_proto.set_top("proc_in");
    codegen_flags_proto.set_generator(
        ::xls::GeneratorKind::GENERATOR_KIND_PIPELINE);
    codegen_flags_proto.set_reset("rst");
    codegen_flags_proto.set_reset_active_low(false);
    codegen_flags_proto.set_reset_data_path(true);
    codegen_flags_proto.set_flop_inputs(true);
    codegen_flags_proto.set_flop_outputs(true);
    codegen_flags_proto.set_module_name("pipelined_proc");
    codegen_flags_proto.set_use_system_verilog(UseSystemVerilog());
    codegen_flags_proto.set_streaming_channel_valid_suffix("_vld");
    codegen_flags_proto.set_streaming_channel_ready_suffix("_rdy");
    codegen_flags_proto.set_fifo_module("xls_fifo_wrapper");
    codegen_flags_proto.set_nodata_fifo_module("xls_nodata_fifo_wrapper");

    std::pair<SchedulingResult, verilog::CodegenResult> result;
    XLS_ASSIGN_OR_RETURN(
        result,
        ScheduleAndCodegen(&package, scheduling_options_flags_proto,
                           codegen_flags_proto, /*with_delay_model=*/true));
    return result.second;
  }
};

TEST_P(VerilogConversionTest, AandB) {
  Package package(TestBaseName());

  Type* u32 = package.GetBitsType(32);
  BlockBuilder bb(TestBaseName(), &package);
  BValue a = bb.InputPort("a", u32);
  BValue b = bb.InputPort("b", u32);
  bb.OutputPort("sum", bb.And(a, b));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(codegen_options(), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("sum");
  // The combinational module doesn't have a connected clock, but the clock can
  // still be used to sequence events in time.
  seq.Set("a", 0).Set("b", 0);
  seq.AtEndOfCycle().ExpectEq("sum", 0);
  seq.Set("a", 0x11ff).Set("b", 0x77bb);
  seq.AtEndOfCycle().ExpectEq("sum", 0x11bb);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, PipelinedAandB) {
  Package package(TestBaseName());

  Type* u32 = package.GetBitsType(32);
  BlockBuilder bb(TestBaseName(), &package);
  BValue a = bb.InputPort("a", u32);
  BValue b = bb.InputPort("b", u32);
  BValue rst = bb.ResetPort(
      "the_reset", ResetBehavior{.asynchronous = false, .active_low = false});

  // Pipeline register 0.
  BValue p0_a = bb.InsertRegister("p0_a", a, rst, Value(UBits(0, 32)));
  BValue p0_b = bb.InsertRegister("p0_b", b, rst, Value(UBits(0, 32)));

  // Pipeline register 1.
  BValue p1_sum =
      bb.InsertRegister("p1_sum", bb.And(p0_a, p0_b), rst, Value(UBits(0, 32)));

  bb.OutputPort("sum", p1_sum);
  XLS_ASSERT_OK(bb.block()->AddClockPort("the_clock"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  CodegenOptions options =
      codegen_options("the_clock")
          .emit_as_pipeline(true)
          .reset("the_reset", /*asynchronous=*/false, /*active_low=*/false,
                 /*reset_data_path=*/false);

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ModuleTestbench> tb,
      NewModuleTestbench(verilog, sig, /*reset_dut=*/false));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("sum");
  seq.Set("a", 0).Set("b", 0);
  seq.AdvanceNCycles(2);
  seq.AtEndOfCycle().ExpectEq("sum", 0);

  seq.Set("a", 0x11ff).Set("b", 0x77bb);
  seq.AdvanceNCycles(2);
  seq.AtEndOfCycle().ExpectEq("sum", 0x11bb);

  seq.Set("the_reset", 1);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("sum", 0);

  seq.Set("the_reset", 0);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("sum", 0);
  seq.AtEndOfCycle().ExpectEq("sum", 0x11bb);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, PipelinedAandBNoReset) {
  Package package(TestBaseName());

  Type* u32 = package.GetBitsType(32);
  BlockBuilder bb(TestBaseName(), &package);
  BValue a = bb.InputPort("a", u32);
  BValue b = bb.InputPort("b", u32);

  // Pipeline register 0.
  BValue p0_a = bb.InsertRegister("p0_a", a);
  BValue p0_b = bb.InsertRegister("p0_b", b);

  // Pipeline register 1.
  BValue p1_sum = bb.InsertRegister("p1_sum", bb.And(p0_a, p0_b));

  bb.OutputPort("sum", p1_sum);
  XLS_ASSERT_OK(bb.block()->AddClockPort("the_clock"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleSignature sig,
      GenerateSignature(codegen_options("the_clock"), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("sum");
  seq.Set("a", 0).Set("b", 0);
  seq.AtEndOfCycle().ExpectX("sum");
  seq.AtEndOfCycle().ExpectX("sum");
  seq.AtEndOfCycle().ExpectEq("sum", 0);

  seq.Set("a", 0x11ff).Set("b", 0x77bb);
  seq.AdvanceNCycles(2);
  seq.AtEndOfCycle().ExpectEq("sum", 0x11bb);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, Accumulator) {
  Package package(TestBaseName());

  Type* u32 = package.GetBitsType(32);
  BlockBuilder bb(TestBaseName(), &package);
  BValue in = bb.InputPort("in", u32);
  BValue rst_n = bb.ResetPort(
      "rst_n", ResetBehavior{.asynchronous = false, .active_low = true});

  XLS_ASSERT_OK_AND_ASSIGN(
      Register * accum_reg,
      bb.block()->AddRegister("accum", u32, Value(UBits(10, 32))));
  BValue accum = bb.RegisterRead(accum_reg);
  bb.RegisterWrite(accum_reg, bb.Add(in, accum), /*load_enable=*/std::nullopt,
                   rst_n);
  bb.OutputPort("out", accum);
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  CodegenOptions options =
      codegen_options("clk").reset("rst_n", /*asynchronous=*/false,
                                   /*active_low=*/true,
                                   /*reset_data_path=*/false);
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ModuleTestbench> tb,
      NewModuleTestbench(verilog, sig, /*reset_dut=*/false));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.Set("in", 0).Set("rst_n", 0);
  seq.NextCycle();
  seq.Set("rst_n", 1);
  seq.NextCycle();

  seq.Set("in", 42);
  seq.AtEndOfCycle().ExpectEq("out", 10);
  seq.Set("in", 100);
  seq.AtEndOfCycle().ExpectEq("out", 52);
  seq.Set("in", 0);
  seq.AtEndOfCycle().ExpectEq("out", 152);

  seq.Set("in", 0).Set("rst_n", 0);
  seq.NextCycle();
  seq.Set("rst_n", 1);
  seq.AtEndOfCycle().ExpectEq("out", 10);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, RegisterWithoutClockPort) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  BlockBuilder bb(TestBaseName(), &package);
  BValue a = bb.InputPort("a", u32);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(Register * reg,
                           block->AddRegister("reg", a.node()->GetType()));
  XLS_ASSERT_OK(block
                    ->MakeNode<RegisterWrite>(SourceInfo(), a.node(),
                                              /*load_enable=*/std::nullopt,
                                              /*reset=*/std::nullopt, reg)
                    .status());
  XLS_ASSERT_OK(block->MakeNode<RegisterRead>(SourceInfo(), reg).status());

  EXPECT_THAT(GenerateVerilog(block, codegen_options()).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Block has registers but no clock port")));
}

TEST_P(VerilogConversionTest, BlockWithAssertNoLabel) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue rst = b.ResetPort(
      "my_rst", ResetBehavior{.asynchronous = false, .active_low = false});
  BValue a = b.InputPort("a", package.GetBitsType(32));
  BValue a_d = b.InsertRegister("a_d", a, rst, Value(UBits(123, 32)));
  b.Assert(b.AfterAll({}), b.ULt(a_d, b.Literal(UBits(42, 32))),
           "a is not greater than 42");
  XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
  auto base_options = [this]() {
    return codegen_options("my_clk").reset("my_rst", /*asynchronous=*/false,
                                           /*active_low=*/false,
                                           /*reset_data_path=*/false);
  };
  {
    // No format string.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, base_options()));
    if (UseSystemVerilog()) {
      EXPECT_THAT(
          verilog,
          HasSubstr(
              R"(assert property (@(posedge my_clk) disable iff ($sampled(my_rst !== 1'h0 || $isunknown(ult_7))) ult_7) else $fatal(0, "a is not greater than 42");)"));
    } else {
      EXPECT_THAT(verilog, Not(HasSubstr("assert")));
    }
  }

  {
    // With format string, no label.
    XLS_ASSERT_OK_AND_ASSIGN(
        std::string verilog,
        GenerateVerilog(
            block,
            base_options().SetOpOverride(
                Op::kAssert,
                OpOverrideAssertion(
                    R"(`MY_ASSERT({condition}, "{message}", {clk}, {rst}))"))));
    if (UseSystemVerilog()) {
      EXPECT_THAT(
          verilog,
          HasSubstr(
              R"(`MY_ASSERT(ult_7, "a is not greater than 42", my_clk, my_rst))"));
    } else {
      EXPECT_THAT(verilog, Not(HasSubstr("assert")));
    }
  }

  // Format string with label but assert doesn't have label.
  EXPECT_THAT(
      GenerateVerilog(
          block, base_options().SetOpOverride(
                     Op::kAssert, OpOverrideAssertion(R"({label} foobar)"))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Assert format string has {label} placeholder, "
                         "but assert operation has no label")));

  // Format string with invalid placeholder.
  EXPECT_THAT(
      GenerateVerilog(block, base_options().SetOpOverride(
                                 Op::kAssert, OpOverrideAssertion(
                                                  R"({foobar} blargfoobar)"))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Invalid placeholder {foobar} in format string. "
                         "Valid placeholders: {clk}, {condition}, {label}, "
                         "{message}, {rst}")));
}

TEST(VerilogConversionAssertTest, BlockWithAssertAsyncResetActiveHigh) {
  Package package("BlockWithAssertAsyncResetActiveHigh");
  BlockBuilder b("BlockWithAssertAsyncResetActiveHigh", &package);
  BValue rst = b.ResetPort(
      "my_rst", ResetBehavior{.asynchronous = true, .active_low = false});
  BValue a = b.InputPort("a", package.GetBitsType(32));
  BValue a_d = b.InsertRegister("a_d", a, rst, Value(UBits(123, 32)));
  b.Assert(b.AfterAll({}), b.ULt(a_d, b.Literal(UBits(42, 32))),
           "a is not greater than 42");
  XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options;
  options.use_system_verilog(true).clock_name("my_clk").reset(
      "my_rst", /*asynchronous=*/true, /*active_low=*/false,
      /*reset_data_path=*/false);
  EXPECT_THAT(
      GenerateVerilog(block, options),
      IsOkAndHolds(HasSubstr(
          R"(assert property (@(posedge my_clk) disable iff (my_rst !== 1'h0 || $sampled($isunknown(ult_7))) ult_7) else $fatal(0, "a is not greater than 42");)")));
}

TEST(VerilogConversionAssertTest, BlockWithAssertAsyncResetActiveLow) {
  Package package("BlockWithAssertAsyncResetActiveLow");
  BlockBuilder b("BlockWithAssertAsyncResetActiveLow", &package);
  BValue rst = b.ResetPort(
      "my_rst", ResetBehavior{.asynchronous = true, .active_low = true});
  BValue a = b.InputPort("a", package.GetBitsType(32));
  BValue a_d = b.InsertRegister("a_d", a, rst, Value(UBits(123, 32)));
  b.Assert(b.AfterAll({}), b.ULt(a_d, b.Literal(UBits(42, 32))),
           "a is not greater than 42");
  XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options;
  options.use_system_verilog(true).clock_name("my_clk").reset(
      "my_rst", /*asynchronous=*/true, /*active_low=*/true,
      /*reset_data_path=*/false);
  EXPECT_THAT(
      GenerateVerilog(block, options),
      IsOkAndHolds(HasSubstr(
          R"(assert property (@(posedge my_clk) disable iff (my_rst !== 1'h1 || $sampled($isunknown(ult_7))) ult_7) else $fatal(0, "a is not greater than 42");)")));
}

TEST(VerilogConversionAssertTest, BlockWithAssertAsyncResetOmittedInVerilog) {
  Package package("BlockWithAssertAsyncResetOmittedInVerilog");
  BlockBuilder b("BlockWithAssertAsyncResetOmittedInVerilog", &package);
  BValue rst = b.ResetPort(
      "my_rst", ResetBehavior{.asynchronous = true, .active_low = false});
  BValue a = b.InputPort("a", package.GetBitsType(32));
  BValue a_d = b.InsertRegister("a_d", a, rst, Value(UBits(123, 32)));
  b.Assert(b.AfterAll({}), b.ULt(a_d, b.Literal(UBits(42, 32))),
           "a is not greater than 42");
  XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options;
  options.use_system_verilog(false).clock_name("my_clk").reset(
      "my_rst", /*asynchronous=*/true, /*active_low=*/false,
      /*reset_data_path=*/false);
  EXPECT_THAT(GenerateVerilog(block, options),
              IsOkAndHolds(Not(HasSubstr("assert"))));
}

TEST_P(VerilogConversionTest, BlockWithAssertWithLabel) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))),
           "a is not greater than 42", "the_label");
  XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  {
    // No format string.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options("my_clk")));
    if (UseSystemVerilog()) {
      EXPECT_THAT(
          verilog,
          HasSubstr(
              R"(assert property (@(posedge my_clk) disable iff ($sampled($isunknown(ult_4))) ult_4) else $fatal(0, "a is not greater than 42");)"));
    } else {
      EXPECT_THAT(verilog, Not(HasSubstr("assert")));
    }
  }

  {
    // With format string.
    XLS_ASSERT_OK_AND_ASSIGN(
        std::string verilog,
        GenerateVerilog(
            block,
            codegen_options("my_clk").SetOpOverride(
                Op::kAssert,
                OpOverrideAssertion(
                    R"({label}: `MY_ASSERT({condition}, "{message}") // {label})"))));
    if (UseSystemVerilog()) {
      EXPECT_THAT(
          verilog,
          HasSubstr(
              R"(the_label: `MY_ASSERT(ult_4, "a is not greater than 42") // the_label)"));
    } else {
      EXPECT_THAT(verilog, Not(HasSubstr("assert")));
    }
  }

  // Format string with reset but block doesn't have reset.
  EXPECT_THAT(
      GenerateVerilog(block,
                      codegen_options("my_clk").SetOpOverride(
                          Op::kAssert, OpOverrideAssertion(R"({rst} foobar)"))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Assert format string has {rst} placeholder, "
                         "but block has no reset signal")));
}

TEST_P(VerilogConversionTest, BlockWithAssertWithInvalidSVLabel) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))),
           "a is not greater than 42", "a bad label");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options = codegen_options();
  options.use_system_verilog(true);
  EXPECT_THAT(
      GenerateVerilog(block, options),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Assert label must be a valid SystemVerilog identifier.")));
}

TEST_P(VerilogConversionTest, BlockWithAssertNumericUnderscoreLabels) {
  if (!UseSystemVerilog()) {
    return;
  }

  // Both clocked (`assert property`) and combinational (`assert final`) asserts
  // preserve underscore/numeric labels verbatim without mangling to `name__1`.
  for (bool clocked : {false, true}) {
    SCOPED_TRACE(clocked);
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
    for (std::string_view label : {"_", "__1", "__0", "__01", "___1"}) {
      b.Assert(b.AfterAll({}), cond, "fail", std::string(label));
    }
    CodegenOptions options = codegen_options();
    if (clocked) {
      XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
      options = codegen_options("my_clk");
    }
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, options));
    std::string_view kind = clocked ? "assert property" : "assert final";
    for (std::string_view label : {"_", "__1", "__0", "__01", "___1"}) {
      EXPECT_THAT(verilog, HasSubstr(absl::StrCat("  ", label, ": ", kind)));
    }
    EXPECT_THAT(verilog, Not(HasSubstr("name__1")));
  }

  // Assert labeled "__1" alongside a node named "name__1".
  {
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue sum =
        b.Add(a, b.Literal(UBits(1, 32)), SourceInfo(), /*name=*/"name__1");
    b.OutputPort("out", sum);
    b.Assert(b.AfterAll({}), b.ULt(sum, b.Literal(UBits(42, 32))), "fail_1",
             "__1");
    XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options("my_clk")));
    EXPECT_THAT(verilog, HasSubstr("wire [31:0] name__1;"));
    EXPECT_THAT(verilog, HasSubstr("  __1: assert property"));
    EXPECT_THAT(verilog, Not(HasSubstr("name__1: assert")));
  }
}

TEST_P(VerilogConversionTest, BlockWithAssertInvalidAndKeywordLabels) {
  if (!UseSystemVerilog()) {
    return;
  }

  // Keyword and trailing-whitespace labels are rejected as invalid identifiers
  // (not collisions), even when "foo__1" already exists.
  for (std::string_view bad_label : {"assert", "module", "foo__1 "}) {
    SCOPED_TRACE(bad_label);
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("foo__1", package.GetBitsType(32));
    b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), "fail",
             std::string(bad_label));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    EXPECT_THAT(
        GenerateVerilog(block, codegen_options()),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            AllOf(HasSubstr(
                      "Assert label must be a valid SystemVerilog identifier."),
                  Not(HasSubstr("collides")))));
  }
}

TEST_P(VerilogConversionTest, BlockWithAssertLabelCollisions) {
  if (!UseSystemVerilog()) {
    return;
  }

  auto collision =
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("collides with another identifier"),
                     Not(HasSubstr("valid SystemVerilog identifier"))));

  // Duplicate assert labels ("dup" and "__1").
  for (std::string_view dup_label : {"dup", "__1"}) {
    SCOPED_TRACE(dup_label);
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
    b.Assert(b.AfterAll({}), cond, "first", std::string(dup_label));
    b.Assert(b.AfterAll({}), cond, "second", std::string(dup_label));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
    EXPECT_THAT(GenerateVerilog(block, codegen_options()), collision);
  }

  // Assert label colliding with input port, clock port, or module name.
  for (std::string_view label : {"a", "my_clk", "my_mod"}) {
    SCOPED_TRACE(label);
    Package package(TestBaseName());
    BlockBuilder b("my_mod", &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), "fail",
             std::string(label));
    XLS_ASSERT_OK(b.block()->AddClockPort("my_clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
    EXPECT_THAT(GenerateVerilog(block, codegen_options("my_clk")), collision);
  }
}

// Emission orders exercised by tests which check that fixed names do not
// depend on the order in which the block's nodes are emitted.
std::vector<std::vector<int32_t>> RandomizeOrderSeeds() {
  return {{}, {1}, {2}, {3}, {42}, {0, 1, 2}};
}

TEST_P(VerilogConversionTest, BlockWithAssertLabelMatchingItsConditionWire) {
  if (!UseSystemVerilog()) {
    return;
  }
  for (bool emit_as_pipeline : {false, true}) {
    // Pipeline emission decorates combinational wire names with the stage.
    std::string label = emit_as_pipeline ? "p0_read_ok_comb" : "read_ok";
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue read_ok =
        b.ULt(a, b.Literal(UBits(42, 32)), SourceInfo(), /*name=*/"read_ok");
    b.Assert(b.AfterAll({}), read_ok, "read failed", label);
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    for (const std::vector<int32_t>& seed : RandomizeOrderSeeds()) {
      SCOPED_TRACE(absl::StrCat("emit_as_pipeline: ", emit_as_pipeline,
                                ", seed: {", absl::StrJoin(seed, ", "), "}"));
      CodegenOptions options = codegen_options();
      options.emit_as_pipeline(emit_as_pipeline).randomize_order_seed(seed);
      XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                               GenerateVerilog(block, options));
      EXPECT_THAT(verilog,
                  HasSubstr(absl::StrCat("  ", label, ": assert final")));
      EXPECT_THAT(verilog, HasSubstr(absl::StrCat("wire ", label, "__1;")));
    }
  }
}

TEST_P(VerilogConversionTest,
       BlockWithAssertLabelsMatchingUnrelatedWireAndReg) {
  if (!UseSystemVerilog()) {
    return;
  }
  for (bool emit_as_pipeline : {false, true}) {
    std::string wire_label = emit_as_pipeline ? "p0_bar_comb" : "bar";
    Package package(TestBaseName());
    Type* u32 = package.GetBitsType(32);
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", u32);
    BValue bar =
        b.Add(a, b.Literal(UBits(1, 32)), SourceInfo(), /*name=*/"bar");
    BValue foo = b.InsertRegister("foo", bar);
    b.OutputPort("out", foo);
    b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), "a is big",
             wire_label);
    b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(7, 32))), "a is small",
             "foo");
    XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    for (const std::vector<int32_t>& seed : RandomizeOrderSeeds()) {
      SCOPED_TRACE(absl::StrCat("emit_as_pipeline: ", emit_as_pipeline,
                                ", seed: {", absl::StrJoin(seed, ", "), "}"));
      CodegenOptions options = codegen_options("clk");
      options.emit_as_pipeline(emit_as_pipeline).randomize_order_seed(seed);
      XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                               GenerateVerilog(block, options));
      EXPECT_THAT(verilog, HasSubstr(absl::StrCat("  ", wire_label,
                                                  ": assert property")));
      EXPECT_THAT(verilog, HasSubstr("  foo: assert property"));
      EXPECT_THAT(verilog,
                  HasSubstr(absl::StrCat("wire [31:0] ", wire_label, "__1;")));
      EXPECT_THAT(verilog, HasSubstr("reg [31:0] foo__1;"));
    }
  }
}

TEST_P(VerilogConversionTest, BlockWithAssertLabelMatchingOutputPort) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.OutputPort("out", b.Add(a, b.Literal(UBits(1, 32))));
  b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), "fail", "out");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  if (UseSystemVerilog()) {
    // The assert label, not the output port, is blamed for the collision.
    EXPECT_THAT(
        GenerateVerilog(block, codegen_options()),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("Unable to name assert label `out` on module"),
                       HasSubstr("collides with another identifier"),
                       Not(HasSubstr("output port")))));
  } else {
    // Without SystemVerilog the assertion is not emitted and has no identifier.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options()));
    EXPECT_THAT(verilog, HasSubstr("output wire [31:0] out"));
  }
}

TEST_P(VerilogConversionTest, BlockWithAssertLabelMatchingTokenOutputPort) {
  if (!UseSystemVerilog()) {
    return;
  }
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue tkn_in = b.InputPort("tkn_in", package.GetTokenType());
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue assert_tkn = b.Assert(tkn_in, cond, "fail", "tkn_out");
  b.OutputPort("tkn_out", assert_tkn);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  // Zero-width output ports are not emitted, so they do not reserve names.
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog, HasSubstr("  tkn_out: assert final"));
  EXPECT_THAT(verilog, Not(HasSubstr("output wire tkn_out")));
}

TEST_P(VerilogConversionTest, BlockWithFixedNamesMatchingInputHelperWires) {
  for (bool use_sv_type : {false, true}) {
    if (use_sv_type && !UseSystemVerilog()) {
      continue;
    }
    SCOPED_TRACE(absl::StrCat("use_sv_type: ", use_sv_type));
    std::string_view suffix = use_sv_type ? "_flattened" : "_unflattened";
    std::string out_name = absl::StrCat("a", suffix);
    std::string assert_label = absl::StrCat("b", suffix);

    Package package(TestBaseName());
    Type* u8 = package.GetBitsType(8);
    Type* input_type = use_sv_type ? u8 : package.GetArrayType(2, u8);
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", input_type);
    BValue b_in = b.InputPort("b", input_type);
    BValue c_in = b.InputPort("c", input_type);
    if (use_sv_type) {
      a.node()->As<InputPort>()->set_system_verilog_type("my_struct_t");
      b_in.node()->As<InputPort>()->set_system_verilog_type("my_struct_t");
      c_in.node()->As<InputPort>()->set_system_verilog_type("my_struct_t");
    }
    // Later input port matching an earlier input's helper wire name.
    BValue c_collision = b.InputPort(absl::StrCat("c", suffix), u8);
    BValue a_val = use_sv_type ? a : b.ArrayIndex(a, {b.Literal(UBits(0, 1))});
    BValue b_val =
        use_sv_type ? b_in : b.ArrayIndex(b_in, {b.Literal(UBits(0, 1))});
    b.OutputPort(out_name, b.Add(a_val, c_collision));
    if (UseSystemVerilog()) {
      b.Assert(b.AfterAll({}), b.ULt(b_val, b.Literal(UBits(42, 8))), "fail",
               assert_label);
    }
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    CodegenOptions options = codegen_options();
    options.emit_sv_types(use_sv_type);
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, options));
    EXPECT_THAT(verilog,
                HasSubstr(absl::StrCat("output wire [7:0] ", out_name)));
    EXPECT_THAT(verilog, HasSubstr(absl::StrCat(out_name, "__1")));
    EXPECT_THAT(verilog, HasSubstr(absl::StrCat("input wire [7:0] c", suffix)));
    EXPECT_THAT(verilog, HasSubstr(absl::StrCat("c", suffix, "__1")));
    if (UseSystemVerilog()) {
      EXPECT_THAT(verilog, HasSubstr(absl::StrCat("  ", assert_label,
                                                  ": assert final")));
      EXPECT_THAT(verilog, HasSubstr(absl::StrCat(assert_label, "__1")));
    }
  }
}

TEST_P(VerilogConversionTest, OverriddenAssertLabelsAreNotReserved) {
  if (!UseSystemVerilog()) {
    return;
  }
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.OutputPort("out", b.Add(a, b.Literal(UBits(1, 32))));
  BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
  b.Assert(b.AfterAll({}), cond, "port label", "out");
  b.Assert(b.AfterAll({}), cond, "non-identifier label", "not an identifier");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  // Labels of overridden asserts are only substituted into the format string,
  // so they are not required to be unique identifiers.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string verilog,
      GenerateVerilog(
          block, codegen_options().SetOpOverride(
                     Op::kAssert, OpOverrideAssertion(
                                      R"({label}: `MY_ASSERT({condition}))"))));
  EXPECT_THAT(verilog, HasSubstr("out: `MY_ASSERT("));
  EXPECT_THAT(verilog, HasSubstr("not an identifier: `MY_ASSERT("));
  EXPECT_THAT(verilog, HasSubstr("output wire [31:0] out"));
}

TEST_P(VerilogConversionTest, BlockWithCoverValidAndInvalidLabels) {
  if (!UseSystemVerilog()) {
    return;
  }
  // Valid numeric-underscore and non-leading-$ cover labels emit verbatim.
  {
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
    b.Cover(cond, "__1");
    b.Cover(cond, "foo$bar");
    XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options("clk")));
    EXPECT_THAT(verilog, HasSubstr("  __1: cover property"));
    EXPECT_THAT(verilog, HasSubstr("  foo$bar: cover property"));
    EXPECT_THAT(verilog, Not(HasSubstr("name__1")));
  }

  // Invalid and keyword cover labels are rejected.
  for (std::string_view label : {"bad label", "cover"}) {
    SCOPED_TRACE(label);
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
    b.Cover(cond, label);
    XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
    EXPECT_THAT(
        GenerateVerilog(block, codegen_options("clk")),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr(absl::StrCat("Unable to name cover label `",
                                              label, "` on module")),
                       HasSubstr("not a valid SystemVerilog identifier"),
                       Not(HasSubstr("collides")))));
  }
}

TEST_P(VerilogConversionTest, BlockWithCoverLabelCollisions) {
  if (!UseSystemVerilog()) {
    return;
  }
  auto cover_collision = [](std::string_view label) {
    return StatusIs(
        absl::StatusCode::kInvalidArgument,
        AllOf(HasSubstr(absl::StrCat("Unable to name cover label `", label,
                                     "` on module")),
              HasSubstr("collides with another identifier"),
              Not(HasSubstr("output port")), Not(HasSubstr("assert label"))));
  };

  // Duplicate cover label and collisions with input/output ports blame the
  // cover label.
  for (const std::vector<std::string_view>& labels :
       std::vector<std::vector<std::string_view>>{
           {"dup", "dup"}, {"a"}, {"out"}}) {
    std::string_view label = labels.back();
    SCOPED_TRACE(label);
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    b.OutputPort("out", b.Add(a, b.Literal(UBits(1, 32))));
    BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
    for (std::string_view l : labels) {
      b.Cover(cond, l);
    }
    XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
    EXPECT_THAT(GenerateVerilog(block, codegen_options("clk")),
                cover_collision(label));
  }

  // Cover-vs-assert collision deterministically blames the cover label
  // regardless of IR node order or randomized emission seed.
  for (bool cover_first : {false, true}) {
    Package package(TestBaseName());
    BlockBuilder b(TestBaseName(), &package);
    BValue a = b.InputPort("a", package.GetBitsType(32));
    BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
    if (cover_first) {
      b.Cover(cond, "lbl");
    }
    b.Assert(b.AfterAll({}), cond, "fail", "lbl");
    if (!cover_first) {
      b.Cover(cond, "lbl");
    }
    XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

    for (const std::vector<int32_t>& seed : RandomizeOrderSeeds()) {
      SCOPED_TRACE(absl::StrCat("cover_first: ", cover_first, ", seed: {",
                                absl::StrJoin(seed, ", "), "}"));
      CodegenOptions options = codegen_options("clk");
      options.randomize_order_seed(seed);
      EXPECT_THAT(GenerateVerilog(block, options), cover_collision("lbl"));
    }
  }
}

TEST_P(VerilogConversionTest, BlockWithCoverLabelMatchingConditionWireAndReg) {
  if (!UseSystemVerilog()) {
    return;
  }
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", u32);
  BValue cond = b.ULt(a, b.Literal(UBits(42, 32)), SourceInfo(),
                      /*name=*/"exactly_wrapping_cb");
  BValue bar = b.Add(a, b.Literal(UBits(1, 32)), SourceInfo(), /*name=*/"bar");
  BValue foo = b.InsertRegister("foo", bar);
  b.OutputPort("out", foo);
  // Occupy both non-pipelined and pipelined stage wire spellings as well as
  // the register name.
  for (std::string_view label :
       {"exactly_wrapping_cb", "p0_exactly_wrapping_cb_comb", "bar",
        "p0_bar_comb", "foo"}) {
    b.Cover(cond, label);
  }
  XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  for (bool emit_as_pipeline : {false, true}) {
    for (const std::vector<int32_t>& seed : RandomizeOrderSeeds()) {
      SCOPED_TRACE(absl::StrCat("emit_as_pipeline: ", emit_as_pipeline,
                                ", seed: {", absl::StrJoin(seed, ", "), "}"));
      CodegenOptions options = codegen_options("clk");
      options.emit_as_pipeline(emit_as_pipeline).randomize_order_seed(seed);
      XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                               GenerateVerilog(block, options));
      std::string_view cond_wire = emit_as_pipeline
                                       ? "p0_exactly_wrapping_cb_comb__1"
                                       : "exactly_wrapping_cb__1";
      EXPECT_THAT(verilog, HasSubstr(absl::StrCat("wire ", cond_wire, ";")));
      EXPECT_THAT(verilog,
                  HasSubstr(absl::StrCat(
                      "  exactly_wrapping_cb: cover property (@(posedge clk) ",
                      cond_wire, ");")));
      EXPECT_THAT(verilog,
                  HasSubstr(emit_as_pipeline ? "wire [31:0] p0_bar_comb__1;"
                                             : "wire [31:0] bar__1;"));
      EXPECT_THAT(verilog, HasSubstr("  bar: cover property"));
      EXPECT_THAT(verilog, HasSubstr("  foo: cover property"));
      EXPECT_THAT(verilog, HasSubstr("reg [31:0] foo__1;"));
    }
  }
}

TEST_P(VerilogConversionTest, CoverWithoutSystemVerilogOrClockIgnoresLabels) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.OutputPort("out", b.Add(a, b.Literal(UBits(1, 32))));
  BValue cond = b.ULt(a, b.Literal(UBits(42, 32)));
  for (std::string_view label : {"bad label", "out", "dup", "dup"}) {
    b.Cover(cond, label);
  }
  if (!UseSystemVerilog()) {
    // Plain Verilog skips cover reservation and emission even with a clock.
    XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
    XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options("clk")));
    EXPECT_THAT(verilog, HasSubstr("output wire [31:0] out"));
    EXPECT_THAT(verilog, Not(HasSubstr("cover property")));
    return;
  }

  // Without a clock, `ReserveFixedNames` skips cover labels so `EmitCover`
  // reports the missing clock rather than a label error.
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());
  EXPECT_THAT(
      GenerateVerilog(block, codegen_options()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               AllOf(HasSubstr("Coverpoints require a clock to be present "
                               "in the module."),
                     Not(HasSubstr("cover label")))));
}

TEST_P(VerilogConversionTest, AssertCombinationalOrMissingClock) {
  if (!UseSystemVerilog()) {
    return;
  }
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Assert(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))),
           "a is not greater than 42", "the_label");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  {
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options()));
    EXPECT_THAT(verilog,
                HasSubstr(R"(assert final ($isunknown(ult_4) || ult_4))"));
  }

  {
    XLS_ASSERT_OK_AND_ASSIGN(
        std::string verilog,
        GenerateVerilog(
            block, codegen_options().SetOpOverride(
                       Op::kAssert,
                       OpOverrideAssertion(
                           R"(ASSERT({label}, {condition}, "{message}"))"))));
    EXPECT_THAT(
        verilog,
        HasSubstr(R"(ASSERT(the_label, ult_4, "a is not greater than 42"))"));
  }

  EXPECT_THAT(
      GenerateVerilog(block,
                      codegen_options().SetOpOverride(
                          Op::kAssert, OpOverrideAssertion(R"({clk} foobar)"))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Assert format string has {clk} placeholder, "
                         "but block has no clock signal")));
}

TEST_P(VerilogConversionTest, AssertFmtOnlyConsumerOfReset) {
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  BValue x = fb.Param("x", package.GetBitsType(32));
  fb.Assert(fb.AfterAll({}), fb.ULt(x, fb.Literal(UBits(42, 32))),
            "x is not greater than 42");

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Add(x, x)));
  auto options = codegen_options("clk").reset("rst", /*asynchronous=*/false,
                                              /*active_low=*/false,
                                              /*reset_data_path=*/false);
  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(f, *estimator,
                          SchedulingOptions().pipeline_stages(1)));
  XLS_ASSERT_OK_AND_ASSIGN(CodegenContext context,
                           FunctionBaseToPipelinedBlock(schedule, options, f));
  // With format string, no label.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string verilog,
      GenerateVerilog(
          context.top_block(),
          options.SetOpOverride(
              Op::kAssert,
              OpOverrideAssertion(
                  R"(`MY_ASSERT({condition}, "{message}", {clk}, {rst}))"))));
  if (UseSystemVerilog()) {
    EXPECT_THAT(verilog,
                testing::ContainsRegex(
                    R"(`MY_ASSERT.*, "x is not greater than 42", clk, rst)"));
  } else {
    EXPECT_THAT(verilog, Not(HasSubstr("assert")));
  }
}

TEST_P(VerilogConversionTest, BlockWithTokenPortsAndAssert) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue tkn_in = b.InputPort("tkn_in", package.GetTokenType());
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue assert_tkn = b.Assert(tkn_in, cond, "fail");
  b.OutputPort("tkn_out", assert_tkn);
  XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options = codegen_options("clk");
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, block));
  if (UseSystemVerilog()) {
    EXPECT_THAT(verilog, HasSubstr("module BlockWithTokenPortsAndAssert"));
    EXPECT_THAT(verilog, HasSubstr("input wire cond"));
    EXPECT_THAT(verilog, Not(HasSubstr("tkn_in")));
    EXPECT_THAT(verilog, Not(HasSubstr("tkn_out")));
    EXPECT_THAT(verilog,
                HasSubstr("assert property (@(posedge clk) disable iff"));
    EXPECT_THAT(verilog, HasSubstr("fail"));
  } else {
    EXPECT_THAT(verilog, HasSubstr("module BlockWithTokenPortsAndAssert"));
    EXPECT_THAT(verilog, HasSubstr("input wire cond"));
    EXPECT_THAT(verilog, Not(HasSubstr("tkn_in")));
    EXPECT_THAT(verilog, Not(HasSubstr("tkn_out")));
    EXPECT_THAT(verilog, Not(HasSubstr("assert")));
  }
}

TEST_P(VerilogConversionTest, BlockWithTokenPortsAndTrace) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue tkn_in = b.InputPort("tkn_in", package.GetTokenType());
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue trace_tkn = b.Trace(tkn_in, cond, {}, "tracing");
  b.OutputPort("tkn_out", trace_tkn);
  XLS_ASSERT_OK(b.block()->AddClockPort("clk"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options = codegen_options("clk");
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, block));

  EXPECT_THAT(verilog, HasSubstr("module BlockWithTokenPortsAndTrace"));
  EXPECT_THAT(verilog, HasSubstr("input wire cond"));
  EXPECT_THAT(verilog, Not(HasSubstr("tkn_in")));
  EXPECT_THAT(verilog, Not(HasSubstr("tkn_out")));
  EXPECT_THAT(verilog, HasSubstr("$display(\"tracing\")"));
}

TEST_P(VerilogConversionTest, FloppedAssert) {
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  BValue tok = fb.Param("tok", package.GetTokenType());
  BValue x = fb.Param("x", package.GetBitsType(32));
  fb.Assert(tok, fb.ULt(x, fb.Literal(UBits(42, 32))),
            "x is not greater than 42");

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Add(x, x)));
  auto options = codegen_options("clk")
                     .reset("rst", /*asynchronous=*/false,
                            /*active_low=*/false,
                            /*reset_data_path=*/false)
                     .flop_inputs(true)
                     .flop_outputs(true);
  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(f, *estimator,
                          SchedulingOptions().pipeline_stages(1)));
  XLS_ASSERT_OK_AND_ASSIGN(CodegenContext context,
                           FunctionBaseToPipelinedBlock(schedule, options, f));
  // With format string, no label.
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));
  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, BlockWithTrace) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Trace(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), {a},
          "a ({}) is not greater than 42");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  {
    // No format string.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options()));
    EXPECT_THAT(verilog,
                HasSubstr(R"($display("a (%d) is not greater than 42", a)"));
  }
}

TEST_P(VerilogConversionTest, BlockWithTraceZeroPaddedBinary) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Trace(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), {a},
          "a ({:0b}) is not greater than 42");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog,
              HasSubstr(R"($display("a (%b) is not greater than 42", a)"));
}

TEST_P(VerilogConversionTest, BlockWithTraceBinary) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Trace(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), {a},
          "a ({:b}) is not greater than 42");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog,
              HasSubstr(R"($display("a (%0b) is not greater than 42", a)"));
}

TEST_P(VerilogConversionTest, BlockWithTraceZeroPaddedHex) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Trace(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), {a},
          "a ({:0x}) is not greater than 42");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog,
              HasSubstr(R"($display("a (%h) is not greater than 42", a)"));
}

TEST_P(VerilogConversionTest, BlockWithTraceBinaryHex) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Trace(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), {a},
          "a ({:x}) is not greater than 42");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog,
              HasSubstr(R"($display("a (%0h) is not greater than 42", a)"));
}

TEST_P(VerilogConversionTest, BlockWithExtraBracesTrace) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(32));
  b.Trace(b.AfterAll({}), b.ULt(a, b.Literal(UBits(42, 32))), {a},
          "{{st0{{a: {}}}}} is not greater than 42");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  {
    // No format string.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options()));
    EXPECT_THAT(
        verilog,
        HasSubstr(R"($display("{st0{a: %d}} is not greater than 42", a)"));
  }
}

TEST_P(VerilogConversionTest, PortOrderTest) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  BlockBuilder bb(TestBaseName(), &package);
  BValue a = bb.InputPort("a", u32);
  bb.OutputPort("b", a);
  BValue c = bb.InputPort("c", u32);
  bb.OutputPort("d", c);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog,
              HasSubstr("input wire [31:0] a,\n  input wire [31:0] c,\n  "
                        "output wire [31:0] b,\n  output wire [31:0] d"));
}

TEST_P(VerilogConversionTest, LoadEnables) {
  // Construct a block with two parallel data paths: "a" and "b". Each consists
  // of a single register with a load enable. Verify that the two load enables
  // work as expected.
  Package package(TestBaseName());

  Type* u1 = package.GetBitsType(1);
  Type* u32 = package.GetBitsType(32);
  BlockBuilder bb(TestBaseName(), &package);
  BValue a = bb.InputPort("a", u32);
  BValue a_le = bb.InputPort("a_le", u1);
  BValue b = bb.InputPort("b", u32);
  BValue b_le = bb.InputPort("b_le", u1);
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue rst = bb.ResetPort(
      "rst", ResetBehavior{.asynchronous = false, .active_low = false});

  BValue a_reg = bb.InsertRegister("a_reg", a, rst, Value(UBits(42, 32)), a_le);
  BValue b_reg = bb.InsertRegister("b_reg", b, rst, Value(UBits(43, 32)), b_le);

  bb.OutputPort("a_out", a_reg);
  bb.OutputPort("b_out", b_reg);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  CodegenOptions options = codegen_options("clk").reset(
      "rst", /*asynchronous=*/false, /*active_low=*/false,
      /*reset_data_path=*/false);
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, block));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ModuleTestbench> tb,
      NewModuleTestbench(verilog, sig, /*reset_dut=*/false));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  // Set inputs to zero and disable load-enables.
  seq.Set("a", 100).Set("b", 200).Set("a_le", 0).Set("b_le", 0).Set("rst", 1);
  seq.NextCycle();
  seq.Set("rst", 0);

  // Outputs should be at the reset value.
  seq.AtEndOfCycle().ExpectEq("a_out", 42).ExpectEq("b_out", 43);

  // Outputs should remain at reset values after clocking because load enables
  // are unasserted.
  seq.AtEndOfCycle().ExpectEq("a_out", 42).ExpectEq("b_out", 43);

  // Assert load enable of 'a'. Load enable of 'b' remains unasserted.
  seq.Set("a_le", 1);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("a_out", 100).ExpectEq("b_out", 43);

  // Assert load enable of 'b'. Deassert load enable of 'a' and change a's
  // input. New input of 'a' should not propagate.
  seq.Set("a", 101).Set("a_le", 0).Set("b_le", 1);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("a_out", 100).ExpectEq("b_out", 200);

  // Assert both load enables.
  seq.Set("b", 201).Set("a_le", 1).Set("b_le", 1);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("a_out", 101).ExpectEq("b_out", 201);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, GatedBitsType) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue x = b.InputPort("x", package.GetBitsType(32));
  BValue y = b.InputPort("y", package.GetBitsType(32));
  b.Add(b.Gate(cond, x, SourceInfo(), "gated_x"), y);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  {
    // No format string.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options()));
    EXPECT_THAT(verilog, HasSubstr(R"(wire [31:0] gated_x;)"));
    EXPECT_THAT(verilog, HasSubstr(R"(assign gated_x = {32{cond}} & x;)"));
  }

  {
    // With format string.
    XLS_ASSERT_OK_AND_ASSIGN(
        std::string verilog,
        GenerateVerilog(
            block,
            codegen_options().SetOpOverride(
                Op::kGate,
                OpOverrideGateAssignment(
                    R"(my_and {output} [{width}-1:0] = my_and({condition}, {input}))"))));
    EXPECT_THAT(verilog, Not(HasSubstr(R"(wire gated_x [31:0];)")));
    EXPECT_THAT(verilog,
                HasSubstr(R"(my_and gated_x [32-1:0] = my_and(cond, x);)"));
  }
}

TEST_P(VerilogConversionTest, SmulpWithFormat) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  BValue x = b.InputPort("x", u32);
  BValue y = b.InputPort("y", u32);
  BValue x_smulp_y = b.SMulp(x, y, SourceInfo(), "x_smulp_y");
  BValue z = b.InputPort("z", u32);
  BValue z_smulp_z = b.SMulp(z, z, SourceInfo(), "z_smulp_z");
  b.OutputPort("out", b.Tuple({x_smulp_y, z_smulp_z}));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  CodegenOptions options =
      codegen_options().SetOpOverride(Op::kSMulp, OpOverrideInstantiation(
                                                      R"(HardMultp #(
  .lhs_width({input0_width}),
  .rhs_width({input1_width}),
  .output_width({output_width})
) {output}_inst (
  .lhs({input0}),
  .rhs({input1}),
  .do_signed(1'b1),
  .output0({output}[({output_width}>>1)-1:0]),
  .output1({output}[({output_width}>>1)*2-1:({output_width}>>1)])
);)"));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));
  verilog = absl::StrCat("`include \"hardmultp.v\"\n\n", verilog);

  VerilogInclude hardmultp_definition;
  hardmultp_definition.relative_path = "hardmultp.v";
  hardmultp_definition.verilog_text =
      R"(module HardMultp (lhs, rhs, do_signed, output0, output1);
  parameter lhs_width = 32,
    rhs_width = 32,
    output_width = 32;
  input wire [lhs_width-1:0] lhs;
  input wire [rhs_width-1:0] rhs;
  input wire do_signed;
  output wire [output_width-1:0] output0;
  output wire [output_width-1:0] output1;

  assign output0 = 1'b0;
  assign output1 = lhs * rhs;
endmodule
)";

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog, /*macro_definitions=*/{},
                                 {hardmultp_definition});
}

TEST_P(VerilogConversionTest, GatedSingleBitType) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue x = b.InputPort("x", package.GetBitsType(1));
  b.Gate(cond, x, SourceInfo(), "gated_x");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog, HasSubstr(R"(assign gated_x = cond & x;)"));
}

TEST_P(VerilogConversionTest, GatedTupleType) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue x = b.InputPort("x", package.GetTupleType({package.GetBitsType(32),
                                                    package.GetBitsType(8)}));
  b.Gate(cond, x, SourceInfo(), "gated_x");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog, HasSubstr(R"(wire [39:0] gated_x;)"));
  EXPECT_THAT(verilog, HasSubstr(R"(assign gated_x = {40{cond}} & x;)"));
}

TEST_P(VerilogConversionTest, GatedArrayType) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue x = b.InputPort("x", package.GetArrayType(7, package.GetBitsType(32)));
  BValue gated_x = b.Gate(cond, x, SourceInfo(), "gated_x");
  b.OutputPort("out", gated_x);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  {
    // No format string.
    XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                             GenerateVerilog(block, codegen_options()));
    XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                             GenerateSignature(codegen_options(), block));
    if (UseSystemVerilog()) {
      EXPECT_THAT(verilog, HasSubstr("wire [31:0] gated_x[7];"));
    } else {
      EXPECT_THAT(verilog, HasSubstr("wire [31:0] gated_x[0:6];"));
    }
    for (int64_t i = 0; i < 7; ++i) {
      EXPECT_THAT(
          verilog,
          HasSubstr(absl::StrFormat(
              "assign gated_x[%d] = {32{cond}} & x_unflattened[%d];", i, i)));
    }

    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                             NewModuleTestbench(verilog, sig));
    XLS_ASSERT_OK_AND_ASSIGN(
        ModuleTestbenchThread * tbt,
        tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
    SequentialBlock& seq = tbt->MainBlock();
    Bits pattern = Bits::AllOnes(224);
    seq.Set("cond", 1).Set("x", pattern);
    seq.AtEndOfCycle().ExpectEq("out", pattern);
    seq.Set("cond", 0).Set("x", pattern);
    seq.AtEndOfCycle().ExpectEq("out", UBits(0, 224));
    XLS_ASSERT_OK(tb->Run());
  }

  {
    // With format string.
    EXPECT_THAT(
        GenerateVerilog(
            block,
            codegen_options().SetOpOverride(
                Op::kGate,
                OpOverrideGateAssignment(
                    R"(my_and {output} [{width}-1:0] = my_and({condition}, {input}))"))),
        StatusIs(
            absl::StatusCode::kUnimplemented,
            HasSubstr("Gate format override is not supported for array types, "
                      "has type: bits[32][7]")));
  }
}

TEST_P(VerilogConversionTest, GatedMultidimensionalAndNestedArrayTypes) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue cond = b.InputPort("cond", package.GetBitsType(1));
  BValue bits_2d = b.InputPort(
      "bits_2d",
      package.GetArrayType(2, package.GetArrayType(3, package.GetBitsType(1))));
  BValue tuple_arr = b.InputPort(
      "tuple_arr",
      package.GetArrayType(2, package.GetTupleType({package.GetBitsType(8),
                                                    package.GetBitsType(4)})));
  BValue arr_in_tuple = b.InputPort(
      "arr_in_tuple",
      package.GetTupleType({package.GetArrayType(2, package.GetBitsType(8)),
                            package.GetBitsType(4)}));
  BValue obs_arr =
      b.InputPort("obs_arr", package.GetArrayType(2, package.GetBitsType(16)));
  BValue empty_arr = b.InputPort(
      "empty_arr", package.GetArrayType(0, package.GetBitsType(32)));
  BValue zero_elem_arr = b.InputPort(
      "zero_elem_arr", package.GetArrayType(3, package.GetBitsType(0)));

  b.Gate(cond, bits_2d, SourceInfo(), "gated_bits_2d");
  b.Gate(cond, tuple_arr, SourceInfo(), "gated_tuple_arr");
  b.Gate(cond, arr_in_tuple, SourceInfo(), "gated_arr_in_tuple");
  b.Gate(cond, obs_arr, GateType::kObservableGate, SourceInfo(),
         "obs_gated_arr");
  b.Gate(cond, empty_arr, SourceInfo(), "gated_empty_arr");
  b.Gate(cond, zero_elem_arr, SourceInfo(), "gated_zero_elem_arr");
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  if (UseSystemVerilog()) {
    EXPECT_THAT(verilog, HasSubstr("wire gated_bits_2d[2][3];"));
    EXPECT_THAT(verilog, HasSubstr("wire [11:0] gated_tuple_arr[2];"));
    EXPECT_THAT(verilog,
                HasSubstr("assign obs_gated_arr = obs_arr_unflattened;"));
  } else {
    EXPECT_THAT(verilog, HasSubstr("wire gated_bits_2d[0:1][0:2];"));
    EXPECT_THAT(verilog, HasSubstr("wire [11:0] gated_tuple_arr[0:1];"));
    EXPECT_THAT(verilog,
                HasSubstr("assign obs_gated_arr[0] = obs_arr_unflattened[0];"));
    EXPECT_THAT(verilog,
                HasSubstr("assign obs_gated_arr[1] = obs_arr_unflattened[1];"));
  }
  EXPECT_THAT(
      verilog,
      HasSubstr(
          "assign gated_bits_2d[0][0] = cond & bits_2d_unflattened[0][0];"));
  EXPECT_THAT(
      verilog,
      HasSubstr(
          "assign gated_bits_2d[1][2] = cond & bits_2d_unflattened[1][2];"));
  EXPECT_THAT(verilog, HasSubstr("assign gated_tuple_arr[0] = {12{cond}} & "
                                 "tuple_arr_unflattened[0];"));
  EXPECT_THAT(verilog, HasSubstr("assign gated_tuple_arr[1] = {12{cond}} & "
                                 "tuple_arr_unflattened[1];"));
  EXPECT_THAT(verilog, HasSubstr("wire [19:0] gated_arr_in_tuple;"));
  EXPECT_THAT(
      verilog,
      HasSubstr("assign gated_arr_in_tuple = {20{cond}} & arr_in_tuple;"));
  EXPECT_THAT(verilog, Not(HasSubstr("gated_empty_arr")));
  EXPECT_THAT(verilog, Not(HasSubstr("gated_zero_elem_arr")));
}

TEST_P(VerilogConversionTest, GatedArrayWithNonTrivialCondition) {
  Package package(TestBaseName());
  BlockBuilder b(TestBaseName(), &package);
  BValue a = b.InputPort("a", package.GetBitsType(1));
  BValue c = b.InputPort("c", package.GetBitsType(1));
  BValue cond = b.And(a, c);
  BValue x = b.InputPort("x", package.GetArrayType(3, package.GetBitsType(8)));
  BValue gated_x = b.Gate(cond, x, SourceInfo(), "gated_x");
  b.OutputPort("out", gated_x);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  EXPECT_THAT(verilog, HasSubstr("assign and_3 = a & c;"));
  for (int64_t i = 0; i < 3; ++i) {
    EXPECT_THAT(
        verilog,
        HasSubstr(absl::StrFormat(
            "assign gated_x[%d] = {8{and_3}} & x_unflattened[%d];", i, i)));
  }
}

TEST_P(VerilogConversionTest, InstantiatedBlock) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Block * sub_block,
                           MakeSubtractBlock("subtractor", &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(xls::Instantiation * subtractor,
                           bb.block()->AddBlockInstantiation("sub", sub_block));
  BValue x = bb.InputPort("x", u32);
  BValue y = bb.InputPort("y", u32);
  BValue one = bb.Literal(UBits(1, 32));
  bb.InstantiationInput(subtractor, "a", bb.Add(x, one));
  bb.InstantiationInput(subtractor, "b", bb.Subtract(y, one));
  BValue sum = bb.InstantiationOutput(subtractor, "result");
  bb.OutputPort("out", bb.Shll(sum, one));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(codegen_options(), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("out");
  // The module doesn't have a connected clock, but the clock can still
  // be used to sequence events in time.
  // `out` should be: ((x + 1) - (y - 1)) << 1
  seq.Set("x", 0).Set("y", 0);
  seq.AtEndOfCycle().ExpectEq("out", 4);
  seq.Set("x", 100).Set("y", 42);
  seq.AtEndOfCycle().ExpectEq("out", 120);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, InstantiatedBlockWithClockButNoClock) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Block * sub_block,
                           MakeRegisterBlock("my_register", "clk", &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * my_reg,
      bb.block()->AddBlockInstantiation("my_reg", sub_block));
  BValue x = bb.InputPort("x", u32);
  bb.InstantiationInput(my_reg, "a", x);
  BValue result = bb.InstantiationOutput(my_reg, "result");
  bb.OutputPort("out", result);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  EXPECT_THAT(GenerateVerilog(block, codegen_options()).status(),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("The instantiated block requires a clock but "
                                 "the instantiating block has no clock.")));
}

TEST_P(VerilogConversionTest, InstantiatedBlockWithClock) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Block * sub_block,
                           MakeRegisterBlock("my_register", "clk", &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * my_reg,
      bb.block()->AddBlockInstantiation("my_reg", sub_block));
  BValue x = bb.InputPort("x", u32);
  bb.InstantiationInput(my_reg, "a", x);
  BValue result = bb.InstantiationOutput(my_reg, "result");
  bb.OutputPort("out", result);
  XLS_ASSERT_OK(bb.block()->AddClockPort("the_clock"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleSignature sig,
      GenerateSignature(codegen_options("the_clock"), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("out");
  seq.Set("x", 100);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("out", 100);
  seq.Set("x", 101);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("out", 101);
  seq.Set("x", 102);
  seq.NextCycle();
  seq.AtEndOfCycle().ExpectEq("out", 102);
  seq.Set("x", 0);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, MultiplyInstantiatedBlock) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Block * sub_block,
                           MakeSubtractBlock("subtractor", &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * subtractor0,
      bb.block()->AddBlockInstantiation("sub0", sub_block));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * subtractor1,
      bb.block()->AddBlockInstantiation("sub1", sub_block));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * subtractor2,
      bb.block()->AddBlockInstantiation("sub2", sub_block));
  BValue x = bb.InputPort("x", u32);
  BValue y = bb.InputPort("y", u32);

  bb.InstantiationInput(subtractor0, "a", x);
  bb.InstantiationInput(subtractor0, "b", y);
  BValue x_minus_y = bb.InstantiationOutput(subtractor0, "result");

  bb.InstantiationInput(subtractor1, "a", y);
  bb.InstantiationInput(subtractor1, "b", x);
  BValue y_minus_x = bb.InstantiationOutput(subtractor1, "result");

  bb.InstantiationInput(subtractor2, "a", x);
  bb.InstantiationInput(subtractor2, "b", x);
  BValue x_minus_x = bb.InstantiationOutput(subtractor2, "result");

  bb.OutputPort("x_minus_y", x_minus_y);
  bb.OutputPort("y_minus_x", y_minus_x);
  bb.OutputPort("x_minus_x", x_minus_x);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(codegen_options(), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle()
      .ExpectX("x_minus_y")
      .ExpectX("y_minus_x")
      .ExpectX("x_minus_x");

  // The module doesn't have a connected clock, but the clock can still
  // be used to sequence events in time.
  seq.NextCycle();
  seq.Set("x", 0).Set("y", 0);
  seq.AtEndOfCycle()
      .ExpectEq("x_minus_y", 0)
      .ExpectEq("y_minus_x", 0)
      .ExpectEq("x_minus_x", 0);

  seq.NextCycle();
  seq.Set("x", 0xabcd).Set("y", 0x4242);
  seq.AtEndOfCycle()
      .ExpectEq("x_minus_y", 0x698b)
      .ExpectEq("y_minus_x", 0xffff9675)
      .ExpectEq("x_minus_x", 0);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, InstantiatedBlockWithArrayPorts) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Block * shifter5_block,
                           MakeArrayShiftBy1Block("shifter5", 5, &package));
  XLS_ASSERT_OK_AND_ASSIGN(Block * shifter10_block,
                           MakeArrayShiftBy1Block("shifter10", 10, &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * shifter5_inst0,
      bb.block()->AddBlockInstantiation("shifter5_inst0", shifter5_block));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * shifter5_inst1,
      bb.block()->AddBlockInstantiation("shifter5_inst1", shifter5_block));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * shifter10_inst,
      bb.block()->AddBlockInstantiation("sub", shifter10_block));
  BValue x = bb.InputPort("x", u32);
  BValue y = bb.InputPort("y", u32);
  BValue z = bb.InputPort("z", u32);

  std::vector<BValue> x_inputs;
  std::vector<BValue> y_inputs;
  x_inputs.reserve(5);
  y_inputs.reserve(5);
  for (int64_t i = 0; i < 5; ++i) {
    // The length-5 shifters get [x+i/y+i for i in range(5)] as their inputs.
    x_inputs.push_back(bb.Add(x, bb.Literal(UBits(i, 32))));
    y_inputs.push_back(bb.Add(y, bb.Literal(UBits(i, 32))));
  }
  bb.InstantiationInput(shifter5_inst0, "array", bb.Array(x_inputs, u32));
  bb.InstantiationInput(shifter5_inst1, "array", bb.Array(y_inputs, u32));
  // Concat the outputs of the two length-5 shifters to get the inputs to the
  // length-10 shifter.
  BValue x_concat_y =
      bb.ArrayConcat({bb.InstantiationOutput(shifter5_inst0, "shifted"),
                      bb.InstantiationOutput(shifter5_inst1, "shifted")});
  bb.InstantiationInput(shifter10_inst, "array", x_concat_y);
  BValue big_shifted = bb.InstantiationOutput(shifter10_inst, "shifted");
  // Select the z'th output of the big shifter as the output of the block.
  bb.OutputPort("out", bb.ArrayIndex(big_shifted, {z}));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(codegen_options(), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("out");
  // The module doesn't have a connected clock, but the clock can still be used
  // to sequence events in time.
  // shift(shift([0, 1, 2, 3, 4]) ++ shift([0, 1, 2, 3, 4]))
  // = shift([1, 2, 3, 4, 0] ++ [1, 2, 3, 4, 0])
  // = [2, 3, 4, 0, 1, 2, 3, 4, 0, 1]
  // For z=0 `out` should be: 2
  seq.Set("x", 0).Set("y", 0).Set("z", 0);
  seq.AtEndOfCycle().ExpectEq("out", 2);
  // For z=5 `out` should be: 2+5=7
  seq.Set("x", 0).Set("y", 5).Set("z", 5);
  seq.AtEndOfCycle().ExpectEq("out", 7);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, InstantiatedBlockWithExternStructPorts) {
  if (!GetParam().use_system_verilog) {
    GTEST_SKIP() << "Typedefs and packages are SystemVerilog only.";
  }
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);
  Type* u32_5 = package.GetArrayType(5, u32);
  Type* u32_5_tuple = package.GetTupleType({u32_5});

  XLS_ASSERT_OK_AND_ASSIGN(Block * shifter5_block,
                           MakeArrayShiftBy1Block("shifter5", 5, &package));
  XLS_ASSERT_OK_AND_ASSIGN(Block * shifter10_block,
                           MakeArrayShiftBy1Block("shifter10", 10, &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * shifter5_inst0,
      bb.block()->AddBlockInstantiation("shifter5_inst0", shifter5_block));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * shifter5_inst1,
      bb.block()->AddBlockInstantiation("shifter5_inst1", shifter5_block));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * shifter10_inst,
      bb.block()->AddBlockInstantiation("sub", shifter10_block));
  BValue x = bb.TupleIndex(bb.InputPort("x", u32_5_tuple), 0);
  BValue y = bb.TupleIndex(bb.InputPort("y", u32_5_tuple), 0);

  bb.InstantiationInput(shifter5_inst0, "array", x);
  bb.InstantiationInput(shifter5_inst1, "array", y);
  // Concat the outputs of the two length-5 shifters to get the inputs to the
  // length-10 shifter.
  BValue x_concat_y =
      bb.ArrayConcat({bb.InstantiationOutput(shifter5_inst0, "shifted"),
                      bb.InstantiationOutput(shifter5_inst1, "shifted")});
  bb.InstantiationInput(shifter10_inst, "array", x_concat_y);
  BValue big_shifted =
      bb.Tuple({bb.InstantiationOutput(shifter10_inst, "shifted")});
  bb.OutputPort("out", big_shifted);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(InputPort * x_port, block->GetInputPort("x"));
  XLS_ASSERT_OK_AND_ASSIGN(InputPort * y_port, block->GetInputPort("y"));
  x_port->set_system_verilog_type("pkg::small_arr_t");
  y_port->set_system_verilog_type("pkg::small_arr_t");
  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * out_port, block->GetOutputPort("out"));
  out_port->set_system_verilog_type("pkg::big_arr_t");

  XLS_ASSERT_OK_AND_ASSIGN(
      std::string verilog,
      GenerateVerilog(block, codegen_options(), /*verilog_line_map=*/nullptr));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(codegen_options(), block));

  // Append the needed typedefs to the beginning.
  constexpr std::string_view typedefs = R"(package pkg;
  typedef struct packed {
    logic [31:0][5] data;
  } small_arr_t;
  typedef struct packed {
    logic [31:0][10] data;
  } big_arr_t;
endpackage : pkg

)";
  verilog = absl::StrCat(typedefs, verilog);

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("out");
  // The module doesn't have a connected clock, but the clock can still be used
  // to sequence events in time.
  // shift(shift([0, 1, 2, 3, 4]) ++ shift([5, 6, 7, 8, 9]))
  // = shift([1, 2, 3, 4, 0] ++ [6, 7, 8, 9, 5])
  // = [2, 3, 4, 0, 6, 7, 8, 9, 5, 1]
  Bits x_bits;
  {
    XLS_ASSERT_OK_AND_ASSIGN(auto x_value, Value::Array({
                                               Value(UBits(0, 32)),
                                               Value(UBits(1, 32)),
                                               Value(UBits(2, 32)),
                                               Value(UBits(3, 32)),
                                               Value(UBits(4, 32)),
                                           }));
    BitPushBuffer buffer;
    x_value.FlattenTo(&buffer);
    x_bits = Bits::FromBytes(buffer.GetUint8DataWithMsbPadding(),
                             buffer.size_in_bits());
  }
  Bits y_bits;
  {
    XLS_ASSERT_OK_AND_ASSIGN(auto y_value, Value::Array({
                                               Value(UBits(5, 32)),
                                               Value(UBits(6, 32)),
                                               Value(UBits(7, 32)),
                                               Value(UBits(8, 32)),
                                               Value(UBits(9, 32)),
                                           }));
    BitPushBuffer buffer;
    y_value.FlattenTo(&buffer);
    y_bits = Bits::FromBytes(buffer.GetUint8DataWithMsbPadding(),
                             buffer.size_in_bits());
  }
  Bits out_bits;
  {
    XLS_ASSERT_OK_AND_ASSIGN(auto out_value, Value::Array({
                                                 Value(UBits(2, 32)),
                                                 Value(UBits(3, 32)),
                                                 Value(UBits(4, 32)),
                                                 Value(UBits(0, 32)),
                                                 Value(UBits(6, 32)),
                                                 Value(UBits(7, 32)),
                                                 Value(UBits(8, 32)),
                                                 Value(UBits(9, 32)),
                                                 Value(UBits(5, 32)),
                                                 Value(UBits(1, 32)),
                                             }));
    BitPushBuffer buffer;
    out_value.FlattenTo(&buffer);
    out_bits = Bits::FromBytes(buffer.GetUint8DataWithMsbPadding(),
                               buffer.size_in_bits());
  }

  seq.Set("x", x_bits).Set("y", y_bits);
  seq.AtEndOfCycle().ExpectEq("out", out_bits);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, DiamondDependencyInstantiations) {
  Package package(TestBaseName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Block * sub_block,
                           MakeSubtractBlock("subtractor", &package));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * delegator0,
      MakeDelegatingBlock("delegator0", sub_block, &package));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * delegator1,
      MakeDelegatingBlock("delegator1", sub_block, &package));

  BlockBuilder bb("my_block", &package);
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * instantiation0,
      bb.block()->AddBlockInstantiation("deleg0", delegator0));
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Instantiation * instantiation1,
      bb.block()->AddBlockInstantiation("deleg1", delegator1));

  BValue j = bb.InputPort("j", u32);
  BValue k = bb.InputPort("k", u32);

  bb.InstantiationInput(instantiation0, "x", j);
  bb.InstantiationInput(instantiation0, "y", k);
  BValue j_minus_k = bb.InstantiationOutput(instantiation0, "z");

  bb.InstantiationInput(instantiation1, "x", k);
  bb.InstantiationInput(instantiation1, "y", j);
  BValue k_minus_j = bb.InstantiationOutput(instantiation1, "z");

  bb.OutputPort("j_minus_k", j_minus_k);
  bb.OutputPort("k_minus_j", k_minus_j);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, codegen_options()));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(codegen_options(), block));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ModuleTestbench> tb,
                           NewModuleTestbench(verilog, sig));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * tbt,
      tb->CreateThreadDrivingAllInputs("main", ZeroOrX::kX));
  SequentialBlock& seq = tbt->MainBlock();

  seq.AtEndOfCycle().ExpectX("j_minus_k").ExpectX("k_minus_j");

  // The module doesn't have a connected clock, but the clock can still
  // be used to sequence events in time.
  seq.NextCycle();
  seq.Set("j", 0).Set("k", 0);
  seq.AtEndOfCycle().ExpectEq("j_minus_k", 0).ExpectEq("k_minus_j", 0);

  seq.NextCycle();
  seq.Set("j", 0xabcd).Set("k", 0x4242);
  seq.AtEndOfCycle()
      .ExpectEq("j_minus_k", 0x698b)
      .ExpectEq("k_minus_j", 0xffff9675);

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, LoopbackFifoInstantiation) {
  constexpr std::string_view ir_text = R"(package test

chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)
chan loopback(bits[32], id=2, kind=streaming, ops=send_receive, flow_control=ready_valid, fifo_depth=1, bypass=false, register_push_outputs=true)

proc running_sum(first_cycle: bits[1], init={1}) {
  tkn: token = literal(value=token, id=1000)
  in_recv: (token, bits[32]) = receive(tkn, channel=in)
  in_tkn: token = tuple_index(in_recv, index=0)
  in_data: bits[32] = tuple_index(in_recv, index=1)
  lit1: bits[32] = literal(value=1)
  not_first_cycle: bits[1] = not(first_cycle)
  loopback_recv: (token, bits[32]) = receive(tkn, predicate=not_first_cycle, channel=loopback)
  loopback_tkn: token = tuple_index(loopback_recv, index=0)
  loopback_data: bits[32] = tuple_index(loopback_recv, index=1)
  sum: bits[32] = add(loopback_data, in_data)
  all_recv_tkn: token = after_all(in_tkn, loopback_tkn)
  out_send: token = send(all_recv_tkn, sum, channel=out)
  loopback_send: token = send(out_send, sum, channel=loopback)
  lit0: bits[1] = literal(value=0)
  next_first_cycle: () = next_value(state_element=first_cycle, value=lit0)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("running_sum"));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(
          proc, *estimator,
          SchedulingOptions().pipeline_stages(3).add_constraint(IOConstraint(
              "loopback", IODirection::kReceive, "loopback", IODirection::kSend,
              /*minimum_latency=*/1, /*maximum_latency=*/1))));

  CodegenOptions options = codegen_options();
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("running_sum");

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  verilog = absl::StrCat("`include \"fifo.v\"\n\n", verilog);

  VerilogInclude fifo_definition{.relative_path = "fifo.v",
                                 .verilog_text = kDepth1Fifo.rtl};

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog, /*macro_definitions=*/{},
                                 {fifo_definition});

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<ModuleTestbench> tb,
      NewModuleTestbench(verilog, sig, /*reset_dut=*/true, {fifo_definition}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * push_tbt,
      tb->CreateThread(
          "push",
          {DutInput{.port_name = "in_valid", .initial_value = UBits(0, 1)},
           DutInput{.port_name = "in_data", .initial_value = IsX()}}));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleTestbenchThread * pop_tbt,
      tb->CreateThread("pop", {DutInput{.port_name = "out_ready",
                                        .initial_value = UBits(0, 1)}}));
  SequentialBlock& push_block = push_tbt->MainBlock();
  SequentialBlock& pop_block = pop_tbt->MainBlock();

  auto push = [&push_block](int64_t data) {
    push_block.Set("in_valid", 1).Set("in_data", data);
    push_block.WaitForCycleAfter("in_ready");
    push_block.Set("in_valid", 0);
    push_block.NextCycle();
  };
  auto pop = [&pop_block](int64_t expected) {
    pop_block.Set("out_ready", 1)
        .AtEndOfCycleWhen("out_valid")
        .ExpectEq("out_valid", 1)
        .ExpectEq("out_data", expected);
    pop_block.Set("out_ready", 0);
    pop_block.NextCycle();
  };

  for (int64_t i = 0; i < 25; ++i) {
    push(i);
    pop((i * (i + 1)) / 2);  // output is the next triangular number.
  }

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(VerilogConversionTest, RecvDataFeedingSendPredicate) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out0,
      package.CreateStreamingChannel("out0", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out1,
      package.CreateStreamingChannel("out1", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));

  TokenlessProcBuilder pb(TestName(), "tkn", &package);
  BValue recv = pb.Receive(in);

  BValue two_five = pb.Literal(UBits(25, 32));
  BValue one_five = pb.Literal(UBits(15, 32));

  BValue lt_two_five = pb.ULt(recv, two_five);
  BValue gt_one_five = pb.UGt(recv, one_five);

  pb.SendIf(out0, lt_two_five, recv);
  pb.SendIf(out1, gt_one_five, recv);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions().pipeline_stages(1)));
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  VLOG(3) << "Verilog:";
  XLS_VLOG_LINES(3, verilog);

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ModuleSimulator simulator = NewModuleSimulator(verilog, sig);

  // Setup input
  absl::flat_hash_map<std::string, std::vector<Bits>> input_values;
  input_values["in"] = {UBits(0, 32), UBits(20, 32), UBits(30, 32)};

  std::vector<ValidHoldoff> valid_holdoffs = {
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
  };

  auto ready_valid_holdoffs =
      ReadyValidHoldoffs{.valid_holdoffs = {{"in", valid_holdoffs}}};

  // Expected output values
  absl::flat_hash_map<std::string, int64_t> output_channel_counts;
  output_channel_counts["out0"] = 2;
  output_channel_counts["out1"] = 2;

  absl::flat_hash_map<std::string, std::vector<Bits>> expected_output_values;
  expected_output_values["out0"] = {UBits(0, 32), UBits(20, 32)};
  expected_output_values["out1"] = {UBits(20, 32), UBits(30, 32)};

  EXPECT_THAT(simulator.RunInputSeriesProc(input_values, output_channel_counts,
                                           ready_valid_holdoffs),
              absl_testing::IsOkAndHolds(expected_output_values));
}

TEST_P(VerilogConversionTest, DynamicStateFeedbackWithNonUpdateCase) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc slow_counter(counter: bits[32], odd_iteration: bits[1], init={0, 0}) {
  tkn: token = literal(value=token, id=1000)
  lit1: bits[32] = literal(value=1)
  incremented_counter: bits[32] = add(counter, lit1)
  even_iteration: bits[1] = not(odd_iteration)
  send.1: token = send(tkn, counter, channel=out, id=1)
  next_counter_odd: () = next_value(state_element=counter, value=counter, predicate=odd_iteration)
  next_counter_even: () = next_value(state_element=counter, value=incremented_counter, predicate=even_iteration)
  next_value.2: () = next_value(state_element=odd_iteration, value=even_iteration, id=2)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("slow_counter"));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions()
                              .pipeline_stages(2)
                              .worst_case_throughput(2)
                              .add_constraint(NodeInCycleConstraint(
                                  *proc->GetNode("next_counter_odd"), 0))
                              .add_constraint(NodeInCycleConstraint(
                                  *proc->GetNode("next_counter_even"), 1))));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, DynamicStateFeedbackWithOnlyUpdateCases) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc bad_alternator(counter: bits[32], odd_iteration: bits[1], init={0, 0}) {
  tkn: token = literal(value=token, id=1000)
  lit1: bits[32] = literal(value=1)
  incremented_counter: bits[32] = add(counter, lit1)
  even_iteration: bits[1] = not(odd_iteration)
  send.1: token = send(tkn, counter, channel=out, id=1)
  next_counter_odd: () = next_value(state_element=counter, value=lit1, predicate=odd_iteration)
  next_counter_even: () = next_value(state_element=counter, value=incremented_counter, predicate=even_iteration)
  next_value.2: () = next_value(state_element=odd_iteration, value=even_iteration, id=2)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("bad_alternator"));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions()
                              .pipeline_stages(2)
                              .worst_case_throughput(2)
                              .add_constraint(NodeInCycleConstraint(
                                  *proc->GetNode("next_counter_odd"), 0))
                              .add_constraint(NodeInCycleConstraint(
                                  *proc->GetNode("next_counter_even"), 1))));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, TruncatedArrayIndices) {
  const std::string ir_text = R"(package test
chan out(bits[7], id=10, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

proc lookup_proc(x: bits[1], z: bits[1], init={0, 0}) {
  tkn: token = literal(value=token, id=1000)
  literal.1: bits[33] = literal(value=1, id=1)
  literal.2: bits[33] = literal(value=2, id=2)
  sel.3: bits[33] = sel(x, cases=[literal.1], default=literal.2, id=3)
  literal.4: bits[4] = literal(value=4, id=4)
  literal.5: bits[4] = literal(value=5, id=5)
  sel.6: bits[4] = sel(z, cases=[literal.4], default=literal.5, id=6)
  lookup_table: bits[7][4][1] = literal(value=[[0, 0, 0, 0]], id=7)
  entry: bits[7] = array_index(lookup_table, indices=[sel.3, sel.6], id=8)
  send.9: token = send(tkn, entry, channel=out, id=9)
  next_value.10: () = next_value(state_element=x, value=x, id=10)
  next_value.11: () = next_value(state_element=z, value=z, id=11)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("lookup_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions().pipeline_stages(1)));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, MultiProcWithInternalFifo) {
  XLS_ASSERT_OK_AND_ASSIGN(CodegenResult result,
                           MakeMultiProc(kDepth1Fifo.config,
                                         /*data_width=*/32));
  VerilogInclude fifo_definition{.relative_path = "fifo.v",
                                 .verilog_text = kDepth1Fifo.rtl};
  std::initializer_list<VerilogInclude> include_definitions = {fifo_definition};

  result.verilog_text =
      absl::StrCat("`include \"fifo.v\"\n\n", result.verilog_text);
  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text,
                                 /*macro_definitions=*/{}, include_definitions);

  ModuleSimulator simulator = NewModuleSimulator(
      result.verilog_text, result.signature, include_definitions);

  absl::flat_hash_map<std::string, std::vector<Bits>> input_values;
  input_values["in"] = {UBits(0, 32), UBits(20, 32), UBits(30, 32)};
  std::vector<ValidHoldoff> valid_holdoffs = {
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
  };
  auto ready_valid_holdoffs =
      ReadyValidHoldoffs{.valid_holdoffs = {{"in", valid_holdoffs}}};

  absl::flat_hash_map<std::string, std::vector<Bits>> output_values{
      {"out", {UBits(0, 32), UBits(20, 32), UBits(30, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(input_values, {{"out", 3}},
                                           ready_valid_holdoffs),
              absl_testing::IsOkAndHolds(output_values));
}

TEST_P(VerilogConversionTest, MultiProcWithInternalNoDataFifo) {
  XLS_ASSERT_OK_AND_ASSIGN(CodegenResult result,
                           MakeMultiProc(kDepth1NoDataFifo.config,
                                         /*data_width=*/0));

  VerilogInclude fifo_definition{.relative_path = "fifo.v",
                                 .verilog_text = kDepth1NoDataFifo.rtl};
  std::initializer_list<VerilogInclude> include_definitions = {fifo_definition};

  result.verilog_text =
      absl::StrCat("`include \"fifo.v\"\n\n", result.verilog_text);
  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text,
                                 /*macro_definitions=*/{}, include_definitions);

  ModuleSimulator simulator = NewModuleSimulator(
      result.verilog_text, result.signature, include_definitions);

  absl::flat_hash_map<std::string, std::vector<Bits>> input_values;
  input_values["in"] = {UBits(0, 0), UBits(0, 0), UBits(0, 0)};
  std::vector<ValidHoldoff> valid_holdoffs = {
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
  };
  auto ready_valid_holdoffs =
      ReadyValidHoldoffs{.valid_holdoffs = {{"in", valid_holdoffs}}};

  absl::flat_hash_map<std::string, std::vector<Bits>> output_values{
      {"out", {UBits(0, 0), UBits(0, 0), UBits(0, 0)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(input_values, {{"out", 3}},
                                           ready_valid_holdoffs),
              absl_testing::IsOkAndHolds(output_values));
}

TEST_P(VerilogConversionTest, MultiProcWithCustomFifoWrapper) {
  FifoConfig fifo_config(/*depth=*/1, /*bypass=*/false,
                         /*register_push_outputs=*/false,
                         /*register_pop_outputs=*/false,
                         /*fifo_wrapper=*/"my_custom_fifo");
  XLS_ASSERT_OK_AND_ASSIGN(CodegenResult result,
                           MakeMultiProc(fifo_config,
                                         /*data_width=*/32));

  EXPECT_THAT(result.verilog_text, ::testing::HasSubstr("my_custom_fifo"));
}

TEST_P(VerilogConversionTest, MultiProcDirectConnect) {
  XLS_ASSERT_OK_AND_ASSIGN(CodegenResult result,
                           MakeMultiProc(kDepth0Fifo.config,
                                         /*data_width=*/32));
  VerilogInclude fifo_definition{.relative_path = "fifo.v",
                                 .verilog_text = kDepth0Fifo.rtl};
  std::initializer_list<VerilogInclude> include_definitions = {fifo_definition};

  result.verilog_text =
      absl::StrCat("`include \"fifo.v\"\n\n", result.verilog_text);

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text,
                                 /*macro_definitions=*/{}, include_definitions);

  ModuleSimulator simulator = NewModuleSimulator(
      result.verilog_text, result.signature, include_definitions);

  absl::flat_hash_map<std::string, std::vector<Bits>> input_values;
  input_values["in"] = {UBits(0, 32), UBits(20, 32), UBits(30, 32)};
  std::vector<ValidHoldoff> valid_holdoffs = {
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
  };
  auto ready_valid_holdoffs =
      ReadyValidHoldoffs{.valid_holdoffs = {{"in", valid_holdoffs}}};

  absl::flat_hash_map<std::string, std::vector<Bits>> output_values{
      {"out", {UBits(0, 32), UBits(20, 32), UBits(30, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(input_values, {{"out", 3}},
                                           ready_valid_holdoffs),
              absl_testing::IsOkAndHolds(output_values));
}

TEST_P(VerilogConversionTest, MultiProcNoDataDirectConnect) {
  XLS_ASSERT_OK_AND_ASSIGN(CodegenResult result,
                           MakeMultiProc(kDepth0NoDataFifo.config,
                                         /*data_width=*/0));
  VerilogInclude fifo_definition{.relative_path = "fifo.v",
                                 .verilog_text = kDepth0NoDataFifo.rtl};
  std::initializer_list<VerilogInclude> include_definitions = {fifo_definition};

  result.verilog_text =
      absl::StrCat("`include \"fifo.v\"\n\n", result.verilog_text);

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text,
                                 /*macro_definitions=*/{}, include_definitions);

  ModuleSimulator simulator = NewModuleSimulator(
      result.verilog_text, result.signature, include_definitions);

  absl::flat_hash_map<std::string, std::vector<Bits>> input_values;
  input_values["in"] = {UBits(0, 0), UBits(0, 0), UBits(0, 0)};
  std::vector<ValidHoldoff> valid_holdoffs = {
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
      ValidHoldoff{.cycles = 2, .driven_values = {IsX(), IsX()}},
  };
  auto ready_valid_holdoffs =
      ReadyValidHoldoffs{.valid_holdoffs = {{"in", valid_holdoffs}}};

  absl::flat_hash_map<std::string, std::vector<Bits>> output_values{
      {"out", {UBits(0, 0), UBits(0, 0), UBits(0, 0)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(input_values, {{"out", 3}},
                                           ready_valid_holdoffs),
              absl_testing::IsOkAndHolds(output_values));
}

TEST_P(VerilogConversionTest, SelectWithTokens) {
  const std::string ir_text = R"(package test
chan ctrl(bits[1], id=100, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan in0(bits[7], id=101, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan in1(bits[7], id=102, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan out(bits[7], id=103, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

proc mux_proc(tkn: token, init={token}) {
  receive.1: (token, bits[1]) = receive(tkn, channel=ctrl, id=1)
  ctrl_tkn: token = tuple_index(receive.1, index=0, id=2)
  ctrl_1: bits[1] = tuple_index(receive.1, index=1, id=3)
  ctrl_0: bits[1] = not(ctrl_1, id=4)
  recv_0: (token, bits[7]) = receive(ctrl_tkn, predicate=ctrl_0, channel=in0, id=5)
  recv_1: (token, bits[7]) = receive(ctrl_tkn, predicate=ctrl_1, channel=in1, id=6)
  received: (token, bits[7]) = sel(ctrl_1, cases=[recv_0, recv_1], id=7)
  new_tkn: token = tuple_index(received, index=0, id=8)
  data: bits[7] = tuple_index(received, index=1, id=9)
  send.10: token = send(new_tkn, data, channel=out, id=10)
  next_value.11: () = next_value(state_element=tkn, value=send.10, id=11)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("mux_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions().pipeline_stages(1)));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, DeeplyNestedExpressions) {
  const std::string ir_text = R"(package test

fn deep_nesting(x: bits[10]) -> bits[10] {
  literal.1: bits[2] = literal(value=2, id=1)
  literal.2: bits[10] = literal(value=0, id=2)
  literal.3: bits[10] = literal(value=1, id=3)
  literal.4: bits[10] = literal(value=2, id=4)
  literal.5: bits[10] = literal(value=3, id=5)
  literal.6: bits[10] = literal(value=4, id=6)
  literal.7: bits[10] = literal(value=5, id=7)
  literal.8: bits[10] = literal(value=6, id=8)
  literal.9: bits[10] = literal(value=7, id=9)
  literal.10: bits[10] = literal(value=8, id=10)
  literal.11: bits[10] = literal(value=9, id=11)
  bit_slice_update.20: bits[10] = bit_slice_update(x, literal.2, literal.1, id=20)
  bit_slice_update.21: bits[10] = bit_slice_update(bit_slice_update.20, literal.3, literal.1, id=21)
  bit_slice_update.22: bits[10] = bit_slice_update(bit_slice_update.21, literal.4, literal.1, id=22)
  bit_slice_update.23: bits[10] = bit_slice_update(bit_slice_update.22, literal.5, literal.1, id=23)
  bit_slice_update.24: bits[10] = bit_slice_update(bit_slice_update.23, literal.6, literal.1, id=24)
  bit_slice_update.25: bits[10] = bit_slice_update(bit_slice_update.24, literal.7, literal.1, id=25)
  bit_slice_update.26: bits[10] = bit_slice_update(bit_slice_update.25, literal.8, literal.1, id=26)
  bit_slice_update.27: bits[10] = bit_slice_update(bit_slice_update.26, literal.9, literal.1, id=27)
  bit_slice_update.28: bits[10] = bit_slice_update(bit_slice_update.27, literal.10, literal.1, id=28)
  ret bit_slice_update.29: bits[10] = bit_slice_update(bit_slice_update.28, literal.11, literal.1, id=29)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, package->GetFunction("deep_nesting"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  options.max_inline_depth(10);

  XLS_ASSERT_OK_AND_ASSIGN(CodegenContext context,
                           FunctionToCombinationalBlock(f, options));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, ArrayIndexBounds) {
  auto p = std::make_unique<VerifiedPackage>(TestName());
  FunctionBuilder fb(TestName(), p.get());
  // Do a basic array-read that doesn't need bounds checks.
  BValue param = fb.Param("idx", p->GetBitsType(5));
  // Definitely less than 16
  BValue idx = fb.Select(fb.ULt(param, fb.Literal(UBits(16, 5))),
                         {fb.Shrl(param, fb.Literal(UBits(1, 5)))}, param);
  fb.ArrayIndex(fb.Param("arr", p->GetArrayType(16, p->GetBitsType(32))), {idx},
                /*assumed_in_bounds=*/true);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("array_idx_in_bounds");
  options.use_system_verilog(UseSystemVerilog());

  options.max_inline_depth(10);

  XLS_ASSERT_OK_AND_ASSIGN(CodegenContext context,
                           FunctionToCombinationalBlock(f, options));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, DeeplyNestedExpressionsWithDefaultLimit) {
  const std::string ir_text = R"(package test

fn deep_nesting(x: bits[10]) -> bits[10] {
  literal.1: bits[2] = literal(value=2, id=1)
  literal.2: bits[10] = literal(value=0, id=2)
  literal.3: bits[10] = literal(value=1, id=3)
  literal.4: bits[10] = literal(value=2, id=4)
  literal.5: bits[10] = literal(value=3, id=5)
  literal.6: bits[10] = literal(value=4, id=6)
  literal.7: bits[10] = literal(value=5, id=7)
  literal.8: bits[10] = literal(value=6, id=8)
  literal.9: bits[10] = literal(value=7, id=9)
  literal.10: bits[10] = literal(value=8, id=10)
  literal.11: bits[10] = literal(value=9, id=11)
  bit_slice_update.20: bits[10] = bit_slice_update(x, literal.2, literal.1, id=20)
  bit_slice_update.21: bits[10] = bit_slice_update(bit_slice_update.20, literal.3, literal.1, id=21)
  bit_slice_update.22: bits[10] = bit_slice_update(bit_slice_update.21, literal.4, literal.1, id=22)
  bit_slice_update.23: bits[10] = bit_slice_update(bit_slice_update.22, literal.5, literal.1, id=23)
  bit_slice_update.24: bits[10] = bit_slice_update(bit_slice_update.23, literal.6, literal.1, id=24)
  bit_slice_update.25: bits[10] = bit_slice_update(bit_slice_update.24, literal.7, literal.1, id=25)
  bit_slice_update.26: bits[10] = bit_slice_update(bit_slice_update.25, literal.8, literal.1, id=26)
  bit_slice_update.27: bits[10] = bit_slice_update(bit_slice_update.26, literal.9, literal.1, id=27)
  bit_slice_update.28: bits[10] = bit_slice_update(bit_slice_update.27, literal.10, literal.1, id=28)
  ret bit_slice_update.29: bits[10] = bit_slice_update(bit_slice_update.28, literal.11, literal.1, id=29)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, package->GetFunction("deep_nesting"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  XLS_ASSERT_OK_AND_ASSIGN(CodegenContext context,
                           FunctionToCombinationalBlock(f, options));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(VerilogConversionTest, DeeplyNestedExpressionsWithShallowLimit) {
  const std::string ir_text = R"(package test

fn deep_nesting(x: bits[10]) -> bits[10] {
  literal.1: bits[2] = literal(value=2, id=1)
  literal.2: bits[10] = literal(value=0, id=2)
  literal.3: bits[10] = literal(value=1, id=3)
  literal.4: bits[10] = literal(value=2, id=4)
  literal.5: bits[10] = literal(value=3, id=5)
  literal.6: bits[10] = literal(value=4, id=6)
  literal.7: bits[10] = literal(value=5, id=7)
  literal.8: bits[10] = literal(value=6, id=8)
  literal.9: bits[10] = literal(value=7, id=9)
  literal.10: bits[10] = literal(value=8, id=10)
  literal.11: bits[10] = literal(value=9, id=11)
  bit_slice_update.20: bits[10] = bit_slice_update(x, literal.2, literal.1, id=20)
  bit_slice_update.21: bits[10] = bit_slice_update(bit_slice_update.20, literal.3, literal.1, id=21)
  bit_slice_update.22: bits[10] = bit_slice_update(bit_slice_update.21, literal.4, literal.1, id=22)
  bit_slice_update.23: bits[10] = bit_slice_update(bit_slice_update.22, literal.5, literal.1, id=23)
  bit_slice_update.24: bits[10] = bit_slice_update(bit_slice_update.23, literal.6, literal.1, id=24)
  bit_slice_update.25: bits[10] = bit_slice_update(bit_slice_update.24, literal.7, literal.1, id=25)
  bit_slice_update.26: bits[10] = bit_slice_update(bit_slice_update.25, literal.8, literal.1, id=26)
  bit_slice_update.27: bits[10] = bit_slice_update(bit_slice_update.26, literal.9, literal.1, id=27)
  bit_slice_update.28: bits[10] = bit_slice_update(bit_slice_update.27, literal.10, literal.1, id=28)
  ret bit_slice_update.29: bits[10] = bit_slice_update(bit_slice_update.28, literal.11, literal.1, id=29)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, package->GetFunction("deep_nesting"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(true).clock_name("clk");
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");
  options.use_system_verilog(UseSystemVerilog());

  options.max_inline_depth(2);

  XLS_ASSERT_OK_AND_ASSIGN(CodegenContext context,
                           FunctionToCombinationalBlock(f, options));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  XLS_ASSERT_OK_AND_ASSIGN(ModuleSignature sig,
                           GenerateSignature(options, context.top_block()));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

INSTANTIATE_TEST_SUITE_P(VerilogConversionTestInstantiation,
                         VerilogConversionTest,
                         testing::ValuesIn(kDefaultSimulationTargets),
                         ParameterizedTestName<VerilogConversionTest>);

std::string_view ParameterizedFloppingName(
    std::tuple<bool, CodegenOptions::IOKind> param) {
  if (std::get<0>(param)) {
    return CodegenOptions::IOKindToString(std::get<1>(param));
  }
  return "NoFlop";
}

template <typename TestT>
std::string ParameterizedTestNameWithFlopping(
    const testing::TestParamInfo<typename TestT::ParamType>& info) {
  // Underscores and dashes not allowed in test names. Strip them out and
  // replace string with camel case. For example, "fancy-sim" becomes
  // "FancySim".
  std::vector<std::string> parts =
      absl::StrSplit(std::get<0>(info.param).simulator, absl::ByAnyChar("-_"));
  for (std::string& part : parts) {
    part[0] = absl::ascii_toupper(part[0]);
  }
  parts.push_back(std::get<0>(info.param).use_system_verilog ? "SystemVerilog"
                                                             : "Verilog");
  parts.push_back(absl::StrCat("Input", ParameterizedFloppingName(std::get<0>(
                                            std::get<1>(info.param)))));
  parts.push_back(absl::StrCat("Output", ParameterizedFloppingName(std::get<1>(
                                             std::get<1>(info.param)))));

  return absl::StrJoin(parts, "");
}

class ZeroWidthVerilogConversionTest
    : public VerilogTestBaseWithParam<std::tuple<
          SimulationTarget, std::tuple<
                                // (flop_inputs, flop_inputs_kind)
                                std::tuple<bool, CodegenOptions::IOKind>,
                                // (flop_outputs, flop_outputs_kind)
                                std::tuple<bool, CodegenOptions::IOKind>>>> {
 public:
  SimulationTarget GetSimulationTarget() const final {
    return std::get<0>(GetParam());
  }
  CodegenOptions codegen_options() const {
    CodegenOptions options;
    options.clock_name("clk");
    options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                  /*reset_data_path=*/true);
    options.streaming_channel_data_suffix("_data");
    options.streaming_channel_valid_suffix("_valid");
    options.streaming_channel_ready_suffix("_ready");
    options.module_name("pipelined_proc");
    options.use_system_verilog(UseSystemVerilog());
    options.flop_inputs(std::get<0>(std::get<0>(std::get<1>(GetParam()))));
    options.flop_inputs_kind(std::get<1>(std::get<0>(std::get<1>(GetParam()))));
    options.flop_outputs(std::get<0>(std::get<1>(std::get<1>(GetParam()))));
    options.flop_outputs_kind(
        std::get<1>(std::get<1>(std::get<1>(GetParam()))));
    options.set_fifo_module("xls_fifo_wrapper");
    options.set_nodata_fifo_module("xls_nodata_fifo_wrapper");
    return options;
  }
  std::filesystem::path GoldenFilePath(
      std::string_view test_file_name,
      const std::filesystem::path& testdata_dir,
      std::optional<std::string_view> forced_test_base_name =
          std::nullopt) override {
    // We suffix the golden reference files with "txt" on top of the extension
    // just to indicate they're compiler byproduct comparison points and not
    // Verilog files that have been written by hand.
    std::string filename = absl::StrCat(
        test_file_name, "_", forced_test_base_name.value_or(TestBaseName()),
        "Input",
        ParameterizedFloppingName(std::get<0>(std::get<1>(GetParam()))),
        "Output",
        ParameterizedFloppingName(std::get<1>(std::get<1>(GetParam()))), ".",
        UseSystemVerilog() ? "svtxt" : "vtxt");
    return testdata_dir / filename;
  }
};

TEST_P(ZeroWidthVerilogConversionTest, ZeroWidthRecvChannel) {
  Package package(TestName());
  Type* u0 = package.GetBitsType(0);
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u0, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  TokenlessProcBuilder pb(TestName(), "tkn", &package);
  pb.Receive(in);

  BValue two_five = pb.Literal(UBits(25, 32));

  pb.Send(out, two_five);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions().pipeline_stages(1)));
  CodegenOptions options =
      codegen_options().reset("rst", /*asynchronous=*/false,
                              /*active_low=*/false, /*reset_data_path=*/true);

  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));
  OptimizationContext opt_context;
  std::unique_ptr<CodegenPass> passes = CreateCodegenPassPipeline(opt_context);
  PassResults results;
  const CodegenPassOptions codegen_pass_options{.codegen_options = options,
                                                .schedule = schedule,
                                                .delay_estimator = estimator};
  XLS_ASSERT_OK(passes->Run(&package, codegen_pass_options, &results, context));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

TEST_P(ZeroWidthVerilogConversionTest, ZeroWidthSendChannel) {
  Package package(TestName());
  Type* u0 = package.GetBitsType(0);
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u0, {},
                                     std::nullopt, FlowControl::kReadyValid));
  TokenlessProcBuilder pb(TestName(), "tkn", &package);
  pb.Receive(in);
  pb.Send(out, pb.Literal(UBits(0, 0)));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(DelayEstimator * estimator,
                           GetDelayEstimator("unit"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, *estimator,
                          SchedulingOptions().pipeline_stages(1)));
  CodegenOptions options = codegen_options();
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));

  OptimizationContext opt_context;
  std::unique_ptr<CodegenPass> passes = CreateCodegenPassPipeline(opt_context);
  PassResults results;
  const CodegenPassOptions codegen_pass_options = {
      .codegen_options = options,
      .schedule = schedule,
      .delay_estimator = estimator};
  XLS_ASSERT_OK(passes->Run(&package, codegen_pass_options, &results, context));

  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(context.top_block(), options));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog);
}

constexpr std::initializer_list<std::tuple<bool, CodegenOptions::IOKind>>
    kFloppingParams = {{false, CodegenOptions::IOKind::kFlop},
                       {true, CodegenOptions::IOKind::kFlop},
                       {true, CodegenOptions::IOKind::kSkidBuffer},
                       {true, CodegenOptions::IOKind::kZeroLatencyBuffer}};

INSTANTIATE_TEST_SUITE_P(
    ZeroWidthVerilogConversionTestInstantiation, ZeroWidthVerilogConversionTest,
    testing::Combine(testing::ValuesIn(kDefaultSimulationTargets),
                     testing::Combine(
                         // input flopping
                         testing::ValuesIn(kFloppingParams),
                         // output flopping
                         testing::ValuesIn(kFloppingParams))),
    ParameterizedTestNameWithFlopping<ZeroWidthVerilogConversionTest>);

TEST_P(VerilogConversionTest, StrategyNoneEmitsNoAnnotations) {
  Package package(TestBaseName());
  XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                           MakeAnnotationTestBlock(TestBaseName(), &package));

  CodegenOptions options = codegen_options();
  options.source_annotation_strategy(
      CodegenOptions::SourceAnnotationStrategy::kNone);
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));

  EXPECT_THAT(verilog, testing::Not(testing::HasSubstr("test.x")));
}

TEST_P(VerilogConversionTest, StrategyCommentEmitsLocationComments) {
  Package package(TestBaseName());
  XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                           MakeAnnotationTestBlock(TestBaseName(), &package));

  CodegenOptions options = codegen_options();
  options.source_annotation_strategy(
      CodegenOptions::SourceAnnotationStrategy::kComment);
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));

  EXPECT_THAT(verilog, testing::HasSubstr("// test.x:1:1 test.x:2:3"));
}

TEST_P(VerilogConversionTest, StrategyLineDirectiveEmitsLineDirectives) {
  Package package(TestBaseName());
  XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                           MakeAnnotationTestBlock(TestBaseName(), &package));

  CodegenOptions options = codegen_options();
  options.source_annotation_strategy(
      CodegenOptions::SourceAnnotationStrategy::kLineDirective);
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));

  if (UseSystemVerilog()) {
    EXPECT_THAT(verilog, testing::HasSubstr("`line 1 \"test.x\" 0"));
  } else {
    EXPECT_THAT(verilog, testing::Not(testing::HasSubstr("test.x")));
  }
}

TEST_P(VerilogConversionTest,
       StrategyAttributeEmitsSrcAttributesOnWiresAndRegisters) {
  Package package(TestBaseName());
  package.SetFileno(Fileno(0), "test.x");
  Type* u32 = package.GetBitsType(32);
  BlockBuilder bb(TestBaseName(), &package);
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue rst = bb.ResetPort(
      "rst", ResetBehavior{.asynchronous = false, .active_low = false});
  BValue a = bb.InputPort("a", u32);
  BValue b = bb.InputPort("b", u32);
  SourceInfo add_loc(SourceLocation(Fileno(0), Lineno(1), Colno(1)));
  SourceInfo reg_loc(SourceLocation(Fileno(0), Lineno(2), Colno(3)));
  BValue sum = bb.Add(a, b, add_loc, "sum");
  BValue reg_sum = bb.InsertRegister("reg_sum", sum, rst, Value(UBits(0, 32)),
                                     /*load_enable=*/std::nullopt, reg_loc);
  bb.OutputPort("out", reg_sum);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, bb.Build());

  CodegenOptions options = codegen_options("clk");
  options.reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                /*reset_data_path=*/true);
  options.separate_lines(true);
  options.source_annotation_strategy(
      CodegenOptions::SourceAnnotationStrategy::kSrcAttribute);
  XLS_ASSERT_OK_AND_ASSIGN(std::string verilog,
                           GenerateVerilog(block, options));

  EXPECT_THAT(verilog,
              testing::HasSubstr(
                  "  (* src = \"test.x:1.1-1.1\" *)\n  wire [31:0] sum;"));
  EXPECT_THAT(verilog,
              testing::HasSubstr(
                  "  (* src = \"test.x:2.3-2.3\" *)\n  reg [31:0] reg_sum;"));
  EXPECT_THAT(verilog,
              testing::HasSubstr("      (* src = \"test.x:2.3-2.3\" *)\n      "
                                 "reg_sum <= 32'h0000_0000;"));
  EXPECT_THAT(
      verilog,
      testing::HasSubstr(
          "      (* src = \"test.x:2.3-2.3\" *)\n      reg_sum <= sum;"));
}

}  // namespace
}  // namespace verilog
}  // namespace xls
