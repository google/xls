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

#include <algorithm>
#include <cstdint>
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
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/codegen_result.h"
#include "xls/codegen/module_signature.pb.h"
#include "xls/codegen/test_fifos.h"
#include "xls/codegen_v_1_5/codegen.h"
#include "xls/common/golden_files.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/delay_model/delay_estimator.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/topo_sort.h"
#include "xls/ir/value.h"
#include "xls/ir/value_flattening.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/pipeline_schedule.pb.h"
#include "xls/scheduling/schedule_graph.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/simulation/module_simulator.h"
#include "xls/simulation/module_testbench.h"
#include "xls/simulation/module_testbench_thread.h"
#include "xls/simulation/verilog_include.h"
#include "xls/simulation/verilog_test_base.h"

namespace xls::codegen {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::HasSubstr;
using ::testing::Not;

constexpr char kTestName[] = "codegen_proc_test";
constexpr char kTestdataPath[] = "xls/codegen_v_1_5/testdata";

class TestDelayEstimator : public DelayEstimator {
 public:
  TestDelayEstimator() : DelayEstimator("test") {}

  absl::StatusOr<int64_t> GetOperationDelayInPs(Node* node) const override {
    switch (node->op()) {
      case Op::kParam:
      case Op::kStateRead:
      case Op::kLiteral:
      case Op::kBitSlice:
      case Op::kConcat:
        return 0;
      default:
        return 1;
    }
  }
};

class CodegenProcTest : public verilog::VerilogTestBase {};

class CodegenProcResetDataPathTest
    : public verilog::VerilogTestBaseWithParam<
          std::tuple<verilog::SimulationTarget, bool>> {
 protected:
  verilog::SimulationTarget GetSimulationTarget() const final {
    return std::get<0>(GetParam());
  }

  bool ResetDataPath() const { return std::get<1>(GetParam()); }
};

std::string ParameterizedResetDataPathTestName(
    const testing::TestParamInfo<CodegenProcResetDataPathTest::ParamType>&
        info) {
  testing::TestParamInfo<verilog::SimulationTarget> sim_info(
      std::get<0>(info.param), info.index);
  return absl::StrCat(
      verilog::ParameterizedTestName<verilog::VerilogTestBase>(sim_info),
      std::get<1>(info.param) ? "ResetDataPath" : "NoResetDataPath");
}

TEST_P(CodegenProcTest, IIGreaterThanOne) {
  const std::string ir_text = absl::Substitute(R"(package $0
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)
chan in_out(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid)

#[initiation_interval(2)]
proc ii_greater_than_one(st: bits[32], init={0}) {
  tkn: token = literal(value=token, id=1000)
  send.1: token = send(tkn, st, channel=out, id=1)
  min_delay.2: token = min_delay(send.1, delay=1, id=2)
  receive.3: (token, bits[32]) = receive(min_delay.2, channel=in, id=3)
  tuple_index.4: token = tuple_index(receive.3, index=0, id=4)
  tuple_index.5: bits[32] = tuple_index(receive.3, index=1, id=5)
  send.6: token = send(tuple_index.4, tuple_index.5, channel=in_out, id=6)
  next_st: () = next_value(state_element=st, value=tuple_index.5)
}
)",
                                               TestBaseName());

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           xls::Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           package->GetProc("ii_greater_than_one"));
  XLS_ASSERT_OK(package->SetTop(proc));

  verilog::ResetProto reset_proto;
  reset_proto.set_name("rst");
  reset_proto.set_asynchronous(false);
  reset_proto.set_active_low(false);

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          package.get(),
          verilog::CodegenOptions()
              .flop_inputs(true)
              .flop_outputs(true)
              .clock_name("clk")
              .emit_as_pipeline(true)
              .reset(reset_proto.name(), reset_proto.asynchronous(),
                     reset_proto.active_low(), reset_proto.reset_data_path())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().clock_period_ps(50).pipeline_stages(2),
          &delay_estimator));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);
}

TEST_P(CodegenProcTest, SingleProcWithProcScopedChannels) {
  Package package(TestBaseName());

  TokenlessProcBuilder pb(NewStyleProc(), "myleaf", "tkn", &package);
  BReceiveChannel in = pb.AddInputChannel("in", package.GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", package.GetBitsType(32));

  pb.Send(out, pb.Add(pb.Receive(in), pb.Literal(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));

  verilog::ResetProto reset_proto;
  reset_proto.set_name("rst");
  reset_proto.set_asynchronous(false);
  reset_proto.set_active_low(false);

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .flop_inputs(true)
              .flop_outputs(true)
              .clock_name("clk")
              .emit_as_pipeline(true)
              .reset(reset_proto.name(), reset_proto.asynchronous(),
                     reset_proto.active_low(), reset_proto.reset_data_path())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().clock_period_ps(50).pipeline_stages(2),
          &delay_estimator));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);
}

TEST_P(CodegenProcTest, ProcScopedChannelsWithLoopbackChannel) {
  Package package(TestBaseName());

  TokenlessProcBuilder pb(NewStyleProc(), "myproc", "tkn", &package);
  BChannelWithInterfaces loopback =
      pb.AddChannel("loopback", package.GetBitsType(32));
  dynamic_cast<StreamingChannel*>(loopback.channel.channel())
      ->SetChannelConfig(
          ChannelConfig(FifoConfig(/*depth=*/2, /*bypass=*/false,
                                   /*register_push_outputs=*/true,
                                   /*register_pop_outputs=*/false)));
  BSendChannel out = pb.AddOutputChannel("out", package.GetBitsType(32));

  BValue myvalue =
      pb.Add(pb.Receive(loopback.receive_interface), pb.Literal(UBits(1, 32)));
  pb.Send(loopback.send_interface, myvalue);
  pb.Send(out, myvalue);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));

  verilog::ResetProto reset_proto;
  reset_proto.set_name("rst");
  reset_proto.set_asynchronous(false);
  reset_proto.set_active_low(false);

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .flop_inputs(true)
              .flop_outputs(true)
              .clock_name("clk")
              .emit_as_pipeline(true)
              .reset(reset_proto.name(), reset_proto.asynchronous(),
                     reset_proto.active_low(), reset_proto.reset_data_path())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().pipeline_stages(3).add_constraint(IOConstraint(
              "loopback", IODirection::kReceive, "loopback", IODirection::kSend,
              /*minimum_latency=*/1, /*maximum_latency=*/1)),
          &delay_estimator));

  // Don't use the verilog variant of ExpectEqual... because that parses the
  // verilog but there is no fifo implementation.
  ExpectEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                          result.verilog_text);
}

absl::StatusOr<Proc*> CreateNewStyleAccumProc(std::string_view proc_name,
                                              Package* package) {
  TokenlessProcBuilder pb(NewStyleProc(), proc_name, "tkn", package);
  BValue accum = pb.ReadStateElement("accum", Value(UBits(0, 32)));
  BReceiveChannel in_channel =
      pb.AddInputChannel("accum_in", package->GetBitsType(32));
  BValue input = pb.Receive(in_channel);
  BValue next_accum = pb.Add(accum, input);
  BSendChannel out_channel =
      pb.AddOutputChannel("accum_out", package->GetBitsType(32));
  pb.Send(out_channel, next_accum);
  return pb.Build({next_accum});
}

TEST_P(CodegenProcTest, TrivialProcHierarchyWithProcScopedChannels) {
  // Construct a proc which instantiates two accumulator procs tied in series.
  Package p(TestBaseName());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc,
                           CreateNewStyleAccumProc("leaf_proc", &p));

  TokenlessProcBuilder pb(NewStyleProc(), "a_top_proc", "tkn", &p);
  BReceiveChannel in_channel = pb.AddInputChannel("in_ch", p.GetBitsType(32));
  BSendChannel out_channel = pb.AddOutputChannel("out_ch", p.GetBitsType(32));

  pb.InstantiateProc("inst", leaf_proc, {in_channel, out_channel});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p.SetTop(top));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(&p,
              verilog::CodegenOptions()
                  .flop_inputs(true)
                  .flop_outputs(true)
                  .clock_name("clk")
                  .emit_as_pipeline(true)
                  .reset("rst", false, false, false)
                  .use_system_verilog(UseSystemVerilog()),
              SchedulingOptions().pipeline_stages(2).schedule_all_procs(true),
              &delay_estimator));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);

  verilog::ModuleSimulator simulator =
      NewModuleSimulator(result.verilog_text, result.signature);
  absl::flat_hash_map<std::string, std::vector<Bits>> inputs = {
      {"in_ch", {UBits(0, 32), UBits(10, 32), UBits(42, 32)}}};
  absl::flat_hash_map<std::string, std::vector<Bits>> outputs = {
      {"out_ch", {UBits(0, 32), UBits(10, 32), UBits(52, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(inputs, {{"out_ch", 3}}),
              IsOkAndHolds(outputs));
}

TEST_P(CodegenProcTest,
       CombinationalLeafInProcHierarchyWithProcScopedChannels) {
  // A proc hierarchy where the leaf proc's logic is purely combinational
  // (stateless +1 lowered into a single stage with no I/O flops). The leaf
  // block should not have clock/reset ports; the top block keeps its
  // interface. See https://github.com/google/xls/issues/4635.
  Package p(TestBaseName());

  TokenlessProcBuilder lb(NewStyleProc(), "plus_one_proc", "tkn", &p);
  BReceiveChannel leaf_in = lb.AddInputChannel("ns", p.GetBitsType(32));
  BSendChannel leaf_out = lb.AddOutputChannel("plusones", p.GetBitsType(32));
  lb.Send(leaf_out, lb.Add(lb.Receive(leaf_in), lb.Literal(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc, lb.Build());

  TokenlessProcBuilder pb(NewStyleProc(), "a_top_proc", "tkn", &p);
  BReceiveChannel in_channel = pb.AddInputChannel("in_ch", p.GetBitsType(32));
  BSendChannel out_channel = pb.AddOutputChannel("out_ch", p.GetBitsType(32));

  pb.InstantiateProc("inst", leaf_proc, {in_channel, out_channel});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p.SetTop(top));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(&p,
              verilog::CodegenOptions()
                  .flop_inputs(false)
                  .flop_outputs(false)
                  .clock_name("clk")
                  .emit_as_pipeline(true)
                  .reset("rst", false, false, false)
                  .use_system_verilog(UseSystemVerilog()),
              SchedulingOptions().pipeline_stages(1).schedule_all_procs(true),
              &delay_estimator));

  // The combinational leaf module has no clock or reset ports.
  auto module_text = [&](std::string_view module_name) -> std::string {
    std::string::size_type start =
        result.verilog_text.find(absl::StrCat("module ", module_name, "("));
    if (start == std::string::npos) {
      ADD_FAILURE() << "Module `" << module_name
                    << "` not found in:\n" << result.verilog_text;
      return "";
    }
    std::string::size_type end = result.verilog_text.find("endmodule", start);
    if (end == std::string::npos) {
      ADD_FAILURE() << "No endmodule found for `" << module_name << "`";
      return "";
    }
    return result.verilog_text.substr(start, end - start);
  };
  std::string leaf_text = module_text("plus_one_proc");
  EXPECT_THAT(leaf_text, Not(HasSubstr("clk")));
  EXPECT_THAT(leaf_text, Not(HasSubstr("rst")));
  // The top block keeps its interface, but does not connect clock or reset to
  // the instantiated leaf.
  std::string top_text = module_text("a_top_proc");
  EXPECT_THAT(top_text, HasSubstr("input wire clk"));
  EXPECT_THAT(top_text, HasSubstr("input wire rst"));
  EXPECT_THAT(top_text, Not(HasSubstr(".clk(")));
  EXPECT_THAT(top_text, Not(HasSubstr(".rst(")));

  verilog::ModuleSimulator simulator =
      NewModuleSimulator(result.verilog_text, result.signature);
  absl::flat_hash_map<std::string, std::vector<Bits>> inputs = {
      {"in_ch", {UBits(0, 32), UBits(10, 32), UBits(42, 32)}}};
  absl::flat_hash_map<std::string, std::vector<Bits>> outputs = {
      {"out_ch", {UBits(1, 32), UBits(11, 32), UBits(43, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(inputs, {{"out_ch", 3}}),
              IsOkAndHolds(outputs));
}

TEST_P(CodegenProcTest, MultiplyInstantiatedProc) {
  // Construct a proc which instantiates a proc twice which accumulates its
  // inputs.
  Package p(TestBaseName());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc,
                           CreateNewStyleAccumProc("leaf_proc", &p));

  TokenlessProcBuilder pb(NewStyleProc(), "a_top_proc", "tkn", &p);
  BReceiveChannel in0_channel = pb.AddInputChannel("in0_ch", p.GetBitsType(32));
  BReceiveChannel in1_channel = pb.AddInputChannel("in1_ch", p.GetBitsType(32));
  BSendChannel out0_channel = pb.AddOutputChannel("out0_ch", p.GetBitsType(32));
  BSendChannel out1_channel = pb.AddOutputChannel("out1_ch", p.GetBitsType(32));

  pb.InstantiateProc("inst0", leaf_proc, {in0_channel, out0_channel});
  pb.InstantiateProc("inst1", leaf_proc, {in1_channel, out1_channel});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p.SetTop(top));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(&p,
              verilog::CodegenOptions()
                  .flop_inputs(true)
                  .flop_outputs(true)
                  .clock_name("clk")
                  .emit_as_pipeline(true)
                  .reset("rst", false, false, false)
                  .use_system_verilog(UseSystemVerilog()),
              SchedulingOptions().pipeline_stages(2).schedule_all_procs(true),
              &delay_estimator));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);

  verilog::ModuleSimulator simulator =
      NewModuleSimulator(result.verilog_text, result.signature);
  absl::flat_hash_map<std::string, std::vector<Bits>> inputs = {
      {"in0_ch", {UBits(0, 32), UBits(10, 32), UBits(42, 32)}},
      {"in1_ch", {UBits(1, 32), UBits(2, 32), UBits(5, 32)}}};
  absl::flat_hash_map<std::string, std::vector<Bits>> outputs = {
      {"out0_ch", {UBits(0, 32), UBits(10, 32), UBits(52, 32)}},
      {"out1_ch", {UBits(1, 32), UBits(3, 32), UBits(8, 32)}}};
  EXPECT_THAT(
      simulator.RunInputSeriesProc(inputs, {{"out0_ch", 3}, {"out1_ch", 3}}),
      IsOkAndHolds(outputs));
}

TEST_P(CodegenProcTest, DeclaredChannelInProc) {
  Package p(TestBaseName());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc,
                           CreateNewStyleAccumProc("leaf_proc", &p));

  TokenlessProcBuilder pb(NewStyleProc(), "a_top_proc", "tkn", &p);
  BReceiveChannel in_channel = pb.AddInputChannel("in_ch", p.GetBitsType(32));
  BSendChannel out_channel = pb.AddOutputChannel("out_ch", p.GetBitsType(32));

  BChannelWithInterfaces middle_channel =
      pb.AddChannel("middle_ch", p.GetBitsType(32));

  pb.InstantiateProc("inst0", leaf_proc,
                     {in_channel, middle_channel.send_interface});
  pb.InstantiateProc("inst1", leaf_proc,
                     {middle_channel.receive_interface, out_channel});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p.SetTop(top));

  dynamic_cast<StreamingChannel*>(middle_channel.channel.channel())
      ->SetChannelConfig(ChannelConfig(verilog::kDepth1Fifo.config));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(&p,
              verilog::CodegenOptions()
                  .flop_inputs(true)
                  .flop_outputs(true)
                  .clock_name("clk")
                  .emit_as_pipeline(true)
                  .reset("rst", false, false, false)
                  .use_system_verilog(UseSystemVerilog()),
              SchedulingOptions().pipeline_stages(2).schedule_all_procs(true),
              &delay_estimator));

  verilog::VerilogInclude fifo_definition{
      .relative_path = "fifo.v", .verilog_text = verilog::kDepth1Fifo.rtl};
  std::vector<verilog::VerilogInclude> include_definitions = {fifo_definition};
  std::string verilog =
      absl::StrCat("`include \"fifo.v\"\n\n", result.verilog_text);

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 verilog, /*macro_definitions=*/{},
                                 include_definitions);

  verilog::ModuleSimulator simulator =
      NewModuleSimulator(verilog, result.signature, include_definitions);
  absl::flat_hash_map<std::string, std::vector<Bits>> inputs = {
      {"in_ch", {UBits(3, 32), UBits(10, 32), UBits(42, 32)}}};
  absl::flat_hash_map<std::string, std::vector<Bits>> outputs = {
      {"out_ch", {UBits(3, 32), UBits(16, 32), UBits(71, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(inputs, {{"out_ch", 3}}),
              IsOkAndHolds(outputs));
}

TEST_P(CodegenProcTest, CombinationalSingleProcWithProcScopedChannels) {
  Package package(TestBaseName());

  TokenlessProcBuilder pb(NewStyleProc(), "myleaf", "tkn", &package);
  BReceiveChannel in = pb.AddInputChannel("in", package.GetBitsType(32));
  BSendChannel out = pb.AddOutputChannel("out", package.GetBitsType(32));

  pb.Send(out, pb.Add(pb.Receive(in), pb.Literal(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto result,
      Codegen(&package, codegen_options().generate_combinational(true),
              SchedulingOptions(),
              /*delay_estimator=*/nullptr));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);
}

TEST_P(CodegenProcTest, MergeValidDataOutputChannels) {
  Package package(TestBaseName());

  TokenlessProcBuilder pb(NewStyleProc(), "merge_outputs_proc", "tkn",
                          &package);
  BReceiveChannel in = pb.AddInputChannel("in", package.GetBitsType(32));
  BSendChannel out0 = pb.AddOutputChannel(
      "out0", package.GetBitsType(32), ChannelKind::kStreaming,
      /*strictness=*/std::nullopt, FlowControl::kValidData);
  out0.channel_interface()->SetFlopKind(FlopKind::kNone);
  BSendChannel out1 = pb.AddOutputChannel(
      "out1", package.GetBitsType(32), ChannelKind::kStreaming,
      /*strictness=*/std::nullopt, FlowControl::kValidData);
  out1.channel_interface()->SetFlopKind(FlopKind::kNone);

  BValue val = pb.Receive(in);
  pb.Send(out0, val);
  pb.Send(out1, val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));

  verilog::ResetProto reset_proto;
  reset_proto.set_name("rst");
  reset_proto.set_asynchronous(false);
  reset_proto.set_active_low(false);

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .clock_name("clk")
              .emit_as_pipeline(true)
              .register_merge_strategy(
                  verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly)
              .preserve_ports(false)
              .reset(reset_proto.name(), reset_proto.asynchronous(),
                     reset_proto.active_low(), reset_proto.reset_data_path())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().clock_period_ps(50).pipeline_stages(2),
          &delay_estimator));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);
  ExpectSignatureEqualToGoldenFile(
      SignatureGoldenFilePath(kTestName, kTestdataPath), result.signature);

  verilog::ModuleSimulator simulator =
      NewModuleSimulator(result.verilog_text, result.signature);
  absl::flat_hash_map<std::string, std::vector<Bits>> inputs = {
      {"in", {UBits(10, 32), UBits(42, 32)}}};
  absl::flat_hash_map<std::string, std::vector<Bits>> outputs = {
      {"out0", {UBits(10, 32), UBits(42, 32)}},
      {"out1", {UBits(10, 32), UBits(42, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(inputs, {{"out0", 2}, {"out1", 2}}),
              IsOkAndHolds(outputs));
}

TEST_P(CodegenProcTest, MergeReadyValidOutputChannels) {
  Package package(TestBaseName());

  TokenlessProcBuilder pb(NewStyleProc(), "merge_outputs_proc", "tkn",
                          &package);
  BReceiveChannel in = pb.AddInputChannel("in", package.GetBitsType(32));
  BSendChannel out0 = pb.AddOutputChannel(
      "out0", package.GetBitsType(32), ChannelKind::kStreaming,
      /*strictness=*/std::nullopt, FlowControl::kReadyValid);
  out0.channel_interface()->SetFlopKind(FlopKind::kNone);
  BSendChannel out1 = pb.AddOutputChannel(
      "out1", package.GetBitsType(32), ChannelKind::kStreaming,
      /*strictness=*/std::nullopt, FlowControl::kReadyValid);
  out1.channel_interface()->SetFlopKind(FlopKind::kNone);

  BValue val = pb.Receive(in);
  pb.Send(out0, val);
  pb.Send(out1, val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));

  verilog::ResetProto reset_proto;
  reset_proto.set_name("rst");
  reset_proto.set_asynchronous(false);
  reset_proto.set_active_low(false);

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .clock_name("clk")
              .emit_as_pipeline(true)
              .register_merge_strategy(
                  verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly)
              .preserve_ports(false)
              .reset(reset_proto.name(), reset_proto.asynchronous(),
                     reset_proto.active_low(), reset_proto.reset_data_path())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().clock_period_ps(50).pipeline_stages(2),
          &delay_estimator));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 result.verilog_text);
  ExpectSignatureEqualToGoldenFile(
      SignatureGoldenFilePath(kTestName, kTestdataPath), result.signature);

  verilog::ModuleSimulator simulator =
      NewModuleSimulator(result.verilog_text, result.signature);
  absl::flat_hash_map<std::string, std::vector<Bits>> inputs = {
      {"in", {UBits(10, 32), UBits(42, 32)}}};
  absl::flat_hash_map<std::string, std::vector<Bits>> outputs = {
      {"out0", {UBits(10, 32), UBits(42, 32)}},
      {"out1", {UBits(10, 32), UBits(42, 32)}}};
  EXPECT_THAT(simulator.RunInputSeriesProc(inputs, {{"out0", 2}, {"out1", 2}}),
              IsOkAndHolds(outputs));
}

absl::StatusOr<PackageScheduleProto> BuildPackageScheduleProto(
    Proc* proc, int64_t stages,
    const absl::flat_hash_map<Node*, int64_t>& pinned_stages,
    const DelayEstimator& delay_estimator) {
  ScheduleCycleMap cycle_map;
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_nodes, TopoSort(proc));
  for (Node* node : topo_nodes) {
    if (IsUntimed(node)) {
      continue;
    }
    if (auto it = pinned_stages.find(node); it != pinned_stages.end()) {
      cycle_map[node] = it->second;
      continue;
    }
    int64_t stage = 0;
    for (Node* operand : node->operands()) {
      if (!IsUntimed(operand)) {
        stage = std::max(stage, cycle_map.at(operand));
      }
    }
    cycle_map[node] = stage;
  }
  XLS_ASSIGN_OR_RETURN(
      PipelineSchedule proc_schedule,
      PipelineSchedule::Create(proc, std::move(cycle_map), {.length = stages}));
  PackageSchedule package_schedule(proc->package(),
                                   {{proc, std::move(proc_schedule)}});
  return package_schedule.ToProto(delay_estimator);
}

template <typename OpEnum>
BValue EqOp(TokenlessProcBuilder& pb, BValue op, OpEnum code) {
  return pb.Eq(
      op, pb.Literal(UBits(static_cast<uint64_t>(code), op.BitCountOrDie())));
}

struct StreamingCycleStep {
  // Input data to drive when valid; `std::nullopt` deasserts `<in>_vld` and
  // drives `'x` on `<in>`.
  std::optional<Bits> in;
  std::optional<bool> in_rdy;
  bool out_vld = false;
  std::optional<uint64_t> out;
};

void ExpectStreamingCycles(verilog::SequentialBlock& seq,
                           std::string_view in_name, std::string_view out_name,
                           absl::Span<const StreamingCycleStep> steps) {
  std::string in_vld = absl::StrCat(in_name, "_vld");
  std::string in_rdy = absl::StrCat(in_name, "_rdy");
  std::string out_vld = absl::StrCat(out_name, "_vld");
  for (const StreamingCycleStep& step : steps) {
    if (step.in.has_value()) {
      seq.Set(in_name, *step.in).Set(in_vld, 1);
    } else {
      seq.SetX(in_name).Set(in_vld, 0);
    }
    verilog::EndOfCycleEvent& eoc = seq.AtEndOfCycle();
    if (step.in_rdy.has_value()) {
      eoc.ExpectEq(in_rdy, *step.in_rdy ? 1 : 0);
    }
    eoc.ExpectEq(out_vld, step.out_vld ? 1 : 0);
    if (step.out.has_value()) {
      eoc.ExpectEq(out_name, *step.out);
    }
  }
}

TEST_P(CodegenProcResetDataPathTest,
       DecoupledStateHazardsThreeStageAccumulator) {
  enum class AccumOp : uint64_t {
    kMac = 0,
    kInitMul = 1,
    kSetImm = 2,
    kPeek = 3,
  };
  auto make_cmd = [](bool echo_peek, AccumOp op, uint16_t a, uint16_t b) {
    return FlattenValueToBits(Value::Tuple(
        {Value(UBits(echo_peek, 1)), Value(UBits(static_cast<uint64_t>(op), 2)),
         Value(UBits(a, 16)), Value(UBits(b, 16))}));
  };

  Package package(TestBaseName());
  TokenlessProcBuilder pb(NewStyleProc(), "accum_proc", "tkn", &package);
  BReceiveChannel cmd_ch = pb.AddInputChannel(
      "cmd",
      package.GetTupleType({package.GetBitsType(1), package.GetBitsType(2),
                            package.GetBitsType(16), package.GetBitsType(16)}));
  BSendChannel out_ch = pb.AddOutputChannel("out", package.GetBitsType(32));
  BStateElement acc = pb.StateElement("acc", Value(UBits(0, 32)),
                                      /*non_synthesizable=*/false);

  BValue cmd = pb.Receive(cmd_ch);
  BValue echo_peek = pb.TupleIndex(cmd, 0);
  BValue op = pb.TupleIndex(cmd, 1);
  BValue a32 = pb.ZeroExtend(pb.TupleIndex(cmd, 2), 32);
  BValue b32 = pb.ZeroExtend(pb.TupleIndex(cmd, 3), 32);

  BValue is_mac = EqOp(pb, op, AccumOp::kMac);
  BValue is_init_mul = EqOp(pb, op, AccumOp::kInitMul);
  BValue is_set_imm = EqOp(pb, op, AccumOp::kSetImm);
  BValue is_peek = pb.Or(EqOp(pb, op, AccumOp::kPeek),
                         pb.And(is_mac, echo_peek), SourceInfo(), "is_peek");

  BValue r_mac = pb.StateRead(acc, /*predicate=*/is_mac);
  BValue mul_ab = pb.UMul(a32, b32);
  BValue mac_val = pb.Add(r_mac, mul_ab);

  BValue w_set_imm = pb.Next(acc, a32, /*pred=*/is_set_imm);
  BValue w_mac = pb.Next(acc, mac_val, /*pred=*/is_mac);
  BValue w_init_mul = pb.Next(acc, mul_ab, /*pred=*/is_init_mul);
  BValue r_peek = pb.StateRead(acc, /*predicate=*/is_peek);
  BValue send_if = pb.SendIf(out_ch, is_peek, r_peek);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));
  // `TokenlessProcBuilder::Receive` returns `TupleIndex(receive, 1)`.
  Node* recv_node = cmd.node()->operand(0);
  ASSERT_TRUE(recv_node->Is<Receive>());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(PackageScheduleProto schedule_proto,
                           BuildPackageScheduleProto(proc, /*stages=*/3,
                                                     {{recv_node, 0},
                                                      {r_mac.node(), 0},
                                                      {w_set_imm.node(), 1},
                                                      {w_mac.node(), 2},
                                                      {w_init_mul.node(), 2},
                                                      {r_peek.node(), 2},
                                                      {send_if.node(), 2}},
                                                     delay_estimator));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .flop_inputs(false)
              .flop_outputs(false)
              .clock_name("clk")
              .emit_as_pipeline(true)
              .register_merge_strategy(
                  verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly)
              .reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                     ResetDataPath())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().pipeline_stages(3).worst_case_throughput(0),
          &delay_estimator, schedule_proto));

  if (ResetDataPath()) {
    // `p1_is_peek` shares its exact input (`p0_is_peek`) and load enable with
    // unstaged `p1_acc_pending_read`, so MergeRegistersPass merges them
    // (keeping the unstaged scoreboard register as authoritative).
    EXPECT_THAT(result.verilog_text,
                testing::Not(testing::HasSubstr("p1_is_peek")));
  }

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<verilog::ModuleTestbench> tb,
      NewModuleTestbench(result.verilog_text, result.signature));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::ModuleTestbenchThread * thread,
      tb->CreateThreadDrivingAllInputs(
          "main",
          verilog::InitialValues{
              .values = {{"cmd_vld", UBits(0, 1)}, {"out_rdy", UBits(1, 1)}},
              .default_value = verilog::ZeroOrX::kX}));

  const Bits t0_init_mul =
      make_cmd(/*echo_peek=*/false, AccumOp::kInitMul, 3, 4);
  const Bits t1_init_mul =
      make_cmd(/*echo_peek=*/false, AccumOp::kInitMul, 5, 6);
  const Bits t2_mac_peek = make_cmd(/*echo_peek=*/true, AccumOp::kMac, 2, 5);
  const Bits t3_set_99 = make_cmd(/*echo_peek=*/false, AccumOp::kSetImm, 99, 0);
  const Bits t4_peek = make_cmd(/*echo_peek=*/false, AccumOp::kPeek, 0, 0);
  const Bits t5_set_7 = make_cmd(/*echo_peek=*/false, AccumOp::kSetImm, 7, 0);
  const Bits t6_peek = make_cmd(/*echo_peek=*/false, AccumOp::kPeek, 0, 0);

  ExpectStreamingCycles(
      thread->MainBlock(), "cmd", "out",
      {
          // C0: T0 = InitMul(3, 4) enters S0 -> S1 immediately.
          {.in = t0_init_mul, .in_rdy = true, .out_vld = false},
          // C1: T1 = InitMul(5, 6) advances without RAW stall behind T0;
          // T0 -> S2.
          {.in = t1_init_mul, .in_rdy = true, .out_vld = false},
          // C2..C3: T2 = Mac(2, 5) + Peek reads acc in S0 and stalls 2 cycles
          // on RAW behind T0 (S2) and T1 (S1 -> S2).
          {.in = t2_mac_peek, .in_rdy = false, .out_vld = false},
          {.in = t2_mac_peek, .in_rdy = false, .out_vld = false},
          // C4: T1 committed acc = 30; T2 unblocks, reads 30, and S0 -> S1.
          {.in = t2_mac_peek, .in_rdy = true, .out_vld = false},
          // C5: T3 = SetImm(99) advances S0 -> S1 while T2 -> S2.
          {.in = t3_set_99, .in_rdy = true, .out_vld = false},
          // C6: T3 stalls 1 cycle in S1 on WAW+WAR behind T2 in S2,
          // backpressuring T4 in S0; T2 peeks 30 and writes acc = 40.
          {.in = t4_peek, .in_rdy = false, .out_vld = true, .out = 30},
          // C7: S2 drained; T3 writes acc = 99 in S1 and T4 advances S0 -> S1.
          {.in = t4_peek, .in_rdy = true, .out_vld = false},
          // C8: T5 = SetImm(7) advances S0 -> S1 while T4 -> S2 and T3 retires.
          {.in = t5_set_7, .in_rdy = true, .out_vld = false},
          // C9: T5 stalls 1 cycle in S1 on WAR behind T4 (Peek) in S2,
          // backpressuring T6 in S0; T4 outputs 99.
          {.in = t6_peek, .in_rdy = false, .out_vld = true, .out = 99},
          // C10: T5 unblocks, writes acc = 7 in S1, and T6 advances S0 -> S1.
          {.in = t6_peek, .in_rdy = true, .out_vld = false},
          // C11..C12: T6 drains S1 -> S2 and outputs 7.
          {.in = std::nullopt, .out_vld = false},
          {.in = std::nullopt, .out_vld = true, .out = 7},
      });

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(CodegenProcResetDataPathTest,
       LateWritePredicateConservativelyStallsUntilResolved) {
  auto make_input = [](uint32_t val, bool check_only) {
    return FlattenValueToBits(
        Value::Tuple({Value(UBits(val, 32)), Value(UBits(check_only, 1))}));
  };

  Package package(TestBaseName());
  TokenlessProcBuilder pb(NewStyleProc(), "late_pred_proc", "tkn", &package);
  BReceiveChannel cmd_ch = pb.AddInputChannel(
      "cmd",
      package.GetTupleType({package.GetBitsType(32), package.GetBitsType(1)}));
  BSendChannel out_ch = pb.AddOutputChannel("out", package.GetBitsType(32));
  BStateElement acc = pb.StateElement("acc", Value(UBits(0, 32)),
                                      /*non_synthesizable=*/false);

  BValue cmd = pb.Receive(cmd_ch);
  BValue val = pb.TupleIndex(cmd, 0, SourceInfo(), "val_s0");
  BValue check_only = pb.TupleIndex(cmd, 1);
  BValue r_acc = pb.StateRead(acc);

  // Compute `w_pred` in Stage 2 (`s(w_pred) = 2 > first_obs = 0`), with the
  // write itself in Stage 3. Stages [0, 1, 2] are mutually exclusive until
  // `w_pred` resolves, while Stage 3 is not.
  BValue gt10 = pb.UGt(val, pb.Literal(UBits(10, 32)));
  BValue w_pred = pb.And(pb.Not(check_only), gt10, SourceInfo(), "w_pred");
  BValue next_val = pb.Add(r_acc, val);
  BValue w_next = pb.Next(acc, next_val, /*pred=*/w_pred);
  BValue send = pb.Send(out_ch, r_acc);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));
  Node* recv_node = cmd.node()->operand(0);
  ASSERT_TRUE(recv_node->Is<Receive>());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(PackageScheduleProto schedule_proto,
                           BuildPackageScheduleProto(proc, /*stages=*/4,
                                                     {{recv_node, 0},
                                                      {r_acc.node(), 0},
                                                      {gt10.node(), 2},
                                                      {w_pred.node(), 2},
                                                      {next_val.node(), 3},
                                                      {w_next.node(), 3},
                                                      {send.node(), 3}},
                                                     delay_estimator));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .flop_inputs(false)
              .flop_outputs(false)
              .clock_name("clk")
              .emit_as_pipeline(true)
              .register_merge_strategy(
                  verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly)
              .reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                     ResetDataPath())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().pipeline_stages(4).worst_case_throughput(0),
          &delay_estimator, schedule_proto));

  EXPECT_THAT(result.verilog_text,
              testing::Not(testing::HasSubstr("p1_val_s0")));
  EXPECT_THAT(result.verilog_text, testing::HasSubstr("p2_val_s0"));
  if (ResetDataPath()) {
    // Stages 0->1 and 1->2 constant-fold `ub_w = 1` (`inputs_valid`), and
    // Stage 2->3 merges `p2_w_pred` into unstaged `p2_acc_pending_write`.
    EXPECT_THAT(result.verilog_text,
                testing::Not(testing::HasSubstr("p2_w_pred")));
  }

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<verilog::ModuleTestbench> tb,
      NewModuleTestbench(result.verilog_text, result.signature));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::ModuleTestbenchThread * thread,
      tb->CreateThreadDrivingAllInputs(
          "main",
          verilog::InitialValues{
              .values = {{"cmd_vld", UBits(0, 1)}, {"out_rdy", UBits(1, 1)}},
              .default_value = verilog::ZeroOrX::kX}));

  const Bits t0 = make_input(20, /*check_only=*/false);
  const Bits t1 = make_input(5, /*check_only=*/false);
  const Bits t2 = make_input(30, /*check_only=*/true);
  const Bits t3 = make_input(15, /*check_only=*/false);
  const Bits t4 = make_input(1, /*check_only=*/true);

  ExpectStreamingCycles(
      thread->MainBlock(), "cmd", "out",
      {
          // C0: T0 = (20, false) reads acc = 0 and advances S0 -> S1.
          {.in = t0, .in_rdy = true, .out_vld = false},
          // C1..C3: T1 = (5, false) stalls 3 cycles while T0 (`w_pred == 1`)
          // traverses S1..S3; T0 outputs 0 and writes 20 at C3.
          {.in = t1, .in_rdy = false, .out_vld = false},
          {.in = t1, .in_rdy = false, .out_vld = false},
          {.in = t1, .in_rdy = false, .out_vld = true, .out = 0},
          // C4: T0 drained; T1 reads acc = 20 and advances S0 -> S1.
          {.in = t1, .in_rdy = true, .out_vld = false},
          // C5..C6: T2 = (30, true) stalls conservatively 2 cycles while T1 is
          // in S1 and S2.
          {.in = t2, .in_rdy = false, .out_vld = false},
          {.in = t2, .in_rdy = false, .out_vld = false},
          // C7: T1 enters S3 with `p2_acc_pending_write == 0`, releasing T2 on
          // the exact cycle T1 outputs 20.
          {.in = t2, .in_rdy = true, .out_vld = true, .out = 20},
          // C8..C9: T3 = (15, false) stalls conservatively 2 cycles while T2 is
          // in S1 and S2.
          {.in = t3, .in_rdy = false, .out_vld = false},
          {.in = t3, .in_rdy = false, .out_vld = false},
          // C10: T2 enters S3 with `p2_acc_pending_write == 0`, releasing T3
          // while T2 outputs 20.
          {.in = t3, .in_rdy = true, .out_vld = true, .out = 20},
          // C11..C13: T4 = (1, true) stalls all 3 cycles while T3
          // (`w_pred == 1`) traverses S1..S3; T3 outputs 20 and writes 35.
          {.in = t4, .in_rdy = false, .out_vld = false},
          {.in = t4, .in_rdy = false, .out_vld = false},
          {.in = t4, .in_rdy = false, .out_vld = true, .out = 20},
          // C14: T3 drained; T4 reads acc = 35 and advances S0 -> S1.
          {.in = t4, .in_rdy = true, .out_vld = false},
          // C15..C17: T4 drains S1 -> S2 -> S3 (`out == 35`).
          {.in = std::nullopt, .out_vld = false},
          {.in = std::nullopt, .out_vld = false},
          {.in = std::nullopt, .out_vld = true, .out = 35},
      });

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(CodegenProcTest, WriteOnlyZeroReadStateElementSimulates) {
  Package package(TestBaseName());
  TokenlessProcBuilder pb(NewStyleProc(), "write_only_proc", "tkn", &package);
  BReceiveChannel in_ch = pb.AddInputChannel("in", package.GetBitsType(32));
  BSendChannel out_ch = pb.AddOutputChannel("out", package.GetBitsType(32));
  BStateElement blind_se = pb.StateElement("blind_log", Value(UBits(0, 32)),
                                           /*non_synthesizable=*/false);
  Value init_arr = Value::ArrayOrDie(
      {Value::Tuple({Value(UBits(0, 8)), Value(UBits(0, 8))})});
  BStateElement blind_arr_se = pb.StateElement("blind_arr", init_arr,
                                               /*non_synthesizable=*/false);

  BValue x = pb.Receive(in_ch);
  BValue is_even = pb.Eq(pb.BitSlice(x, 0, 1), pb.Literal(UBits(0, 1)));
  pb.Next(blind_se, x, /*pred=*/is_even);
  BValue inc = pb.Add(x, pb.Literal(UBits(1, 32)));
  pb.Next(blind_se, inc, /*pred=*/pb.Not(is_even));
  BValue tup = pb.Tuple({pb.BitSlice(x, 0, 8), pb.BitSlice(inc, 0, 8)});
  pb.Next(blind_arr_se, pb.Array({tup}, tup.node()->GetType()));
  pb.Send(out_ch, inc);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      PackageScheduleProto schedule_proto,
      BuildPackageScheduleProto(proc, /*stages=*/2, {{inc.node(), 1}},
                                delay_estimator));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(&package,
              verilog::CodegenOptions()
                  .flop_inputs(false)
                  .flop_outputs(false)
                  .clock_name("clk")
                  .emit_as_pipeline(true)
                  .reset("rst", /*asynchronous=*/false, /*active_low=*/false,
                         /*reset_data_path=*/false)
                  .use_system_verilog(UseSystemVerilog()),
              SchedulingOptions().pipeline_stages(2).worst_case_throughput(0),
              &delay_estimator, schedule_proto));

  EXPECT_THAT(result.verilog_text,
              testing::Not(testing::HasSubstr("reg [31:0] __blind_log")));
  EXPECT_THAT(result.verilog_text,
              testing::Not(testing::HasSubstr("__blind_arr")));
  EXPECT_THAT(result.verilog_text,
              testing::Not(testing::HasSubstr("pending_write")));

  // Verify zero phantom WAW stalls: all three inputs stream at II=1.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<verilog::ModuleTestbench> tb,
      NewModuleTestbench(result.verilog_text, result.signature));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::ModuleTestbenchThread * thread,
      tb->CreateThreadDrivingAllInputs(
          "main",
          verilog::InitialValues{
              .values = {{"in_vld", UBits(0, 1)}, {"out_rdy", UBits(1, 1)}},
              .default_value = verilog::ZeroOrX::kX}));

  ExpectStreamingCycles(
      thread->MainBlock(), "in", "out",
      {
          {.in = UBits(2, 32), .in_rdy = true, .out_vld = false},
          {.in = UBits(3, 32), .in_rdy = true, .out_vld = true, .out = 3},
          {.in = UBits(4, 32), .in_rdy = true, .out_vld = true, .out = 4},
          {.in = std::nullopt, .out_vld = true, .out = 5},
      });

  XLS_ASSERT_OK(tb->Run());
}

TEST_P(CodegenProcResetDataPathTest,
       MultiStageStateReadUsedAsDownstreamWritePredicate) {
  auto make_cmd = [](bool p0, bool write_flag, bool next_flag, uint32_t val) {
    return FlattenValueToBits(
        Value::Tuple({Value(UBits(p0, 1)), Value(UBits(write_flag, 1)),
                      Value(UBits(next_flag, 1)), Value(UBits(val, 32))}));
  };

  Package package(TestBaseName());
  TokenlessProcBuilder pb(NewStyleProc(), "multi_stage_flag_proc", "tkn",
                          &package);
  BReceiveChannel cmd_ch = pb.AddInputChannel(
      "cmd",
      package.GetTupleType({package.GetBitsType(1), package.GetBitsType(1),
                            package.GetBitsType(1), package.GetBitsType(32)}));
  BSendChannel out_ch = pb.AddOutputChannel("out", package.GetBitsType(32));
  // Declare `flag` BEFORE `acc` so `LowerStateElement` lowers `flag` first.
  BStateElement flag = pb.StateElement("flag", Value(UBits(0, 1)),
                                       /*non_synthesizable=*/false);
  BStateElement acc = pb.StateElement("acc", Value(UBits(0, 32)),
                                      /*non_synthesizable=*/false);

  BValue cmd = pb.Receive(cmd_ch);
  BValue p0 = pb.TupleIndex(cmd, 0);
  BValue write_flag = pb.TupleIndex(cmd, 1);
  BValue next_flag = pb.TupleIndex(cmd, 2);
  BValue val = pb.TupleIndex(cmd, 3);

  BValue sr0 = pb.StateRead(flag, /*predicate=*/p0);
  BValue r_acc = pb.StateRead(acc);
  BValue sr2 = pb.StateRead(flag);
  BValue w_flag = pb.Next(flag, next_flag, /*pred=*/write_flag);
  BValue w_acc = pb.Next(acc, val, /*pred=*/sr2);
  BValue gated_sr0 = pb.And(p0, sr0);
  BValue out_val = pb.Add(r_acc, pb.ZeroExtend(gated_sr0, 32));
  BValue send = pb.Send(out_ch, out_val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(package.SetTop(proc));
  Node* recv_node = cmd.node()->operand(0);
  ASSERT_TRUE(recv_node->Is<Receive>());

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(PackageScheduleProto schedule_proto,
                           BuildPackageScheduleProto(proc, /*stages=*/3,
                                                     {{recv_node, 0},
                                                      {sr0.node(), 0},
                                                      {r_acc.node(), 1},
                                                      {sr2.node(), 2},
                                                      {w_flag.node(), 2},
                                                      {w_acc.node(), 2},
                                                      {send.node(), 2}},
                                                     delay_estimator));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::CodegenResult result,
      Codegen(
          &package,
          verilog::CodegenOptions()
              .flop_inputs(false)
              .flop_outputs(false)
              .clock_name("clk")
              .emit_as_pipeline(true)
              .register_merge_strategy(
                  verilog::CodegenOptions::RegisterMergeStrategy::kIdentityOnly)
              .reset("rst", /*asynchronous=*/false, /*active_low=*/true,
                     ResetDataPath())
              .use_system_verilog(UseSystemVerilog()),
          SchedulingOptions().pipeline_stages(3).worst_case_throughput(0),
          &delay_estimator, schedule_proto));

  // `sr2` is only resolved in Stage 2, so `acc`'s in-flight write scoreboard
  // at Stage 1->2 must conservatively fold to `stage_inputs_valid_2` rather
  // than latching `__flag` prematurely at Stage 0.
  EXPECT_THAT(result.verilog_text,
              testing::Not(testing::HasSubstr("acc_pending_write")));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<verilog::ModuleTestbench> tb,
      NewModuleTestbench(result.verilog_text, result.signature));
  XLS_ASSERT_OK_AND_ASSIGN(
      verilog::ModuleTestbenchThread * thread,
      tb->CreateThreadDrivingAllInputs(
          "main",
          verilog::InitialValues{
              .values = {{"cmd_vld", UBits(0, 1)}, {"out_rdy", UBits(1, 1)}},
              .default_value = verilog::ZeroOrX::kX}));

  const Bits t0 =
      make_cmd(/*p0=*/false, /*write_flag=*/true, /*next_flag=*/true, 10);
  const Bits t1 =
      make_cmd(/*p0=*/false, /*write_flag=*/true, /*next_flag=*/false, 99);
  const Bits t2 =
      make_cmd(/*p0=*/false, /*write_flag=*/false, /*next_flag=*/false, 0);

  ExpectStreamingCycles(
      thread->MainBlock(), "cmd", "out",
      {
          // C0: T0 (sets flag:=1 in S2; sr2 reads 0 -> acc stays 0) enters S0
          // -> S1 immediately.
          {.in = t0, .in_rdy = true, .out_vld = false},
          // C1: T1 (writes flag:=0, acc:=99 via sr2=1 in S2) advances S0 -> S1
          // without stalling on `flag` RAW behind T0 in S1.
          {.in = t1, .in_rdy = true, .out_vld = false},
          // C2: T1 stalls in S1 behind T0 in S2 (folded `acc` scoreboard),
          // backpressuring T2 in S0; T0 writes flag:=1 and outputs 0.
          {.in = t2, .in_rdy = false, .out_vld = true, .out = 0},
          // C3: S2 drained; T1 advances S1 -> S2 and T2 advances S0 -> S1.
          {.in = t2, .in_rdy = true, .out_vld = false},
          // C4: T2 stalls in S1 behind T1 in S2; T1 reads sr2 == 1, outputs 0,
          // writes acc := 99, and clears flag := 0.
          {.in = std::nullopt, .out_vld = true, .out = 0},
          // C5: T2 unblocks, reads acc == 99 in S1, and advances S1 -> S2.
          {.in = std::nullopt, .out_vld = false},
          // C6: T2 reaches S2 and outputs 99.
          {.in = std::nullopt, .out_vld = true, .out = 99},
      });

  XLS_ASSERT_OK(tb->Run());
}

INSTANTIATE_TEST_SUITE_P(CodegenProcTestInstantiation, CodegenProcTest,
                         testing::ValuesIn(verilog::kDefaultSimulationTargets),
                         verilog::ParameterizedTestName<CodegenProcTest>);

INSTANTIATE_TEST_SUITE_P(
    CodegenProcResetDataPathTestInstantiation, CodegenProcResetDataPathTest,
    testing::Combine(testing::ValuesIn(verilog::kDefaultSimulationTargets),
                     testing::Bool()),
    ParameterizedResetDataPathTestName);

}  // namespace
}  // namespace xls::codegen
