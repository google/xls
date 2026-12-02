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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/bit_gen_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/codegen/block_conversion.h"
#include "xls/codegen/block_conversion_test_fixture.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/codegen_pass.h"
#include "xls/codegen/ram_configuration.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/codegen_pass_pipeline.pb.h"
#include "xls/codegen_v_1_5/codegen_pass_registry.h"
#include "xls/codegen_v_1_5/convert_to_block.h"
#include "xls/common/logging/log_lines.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/interpreter/block_evaluator.h"
#include "xls/interpreter/block_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/clone_package.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/proc.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/pipeline_schedule.h"
#include "xls/scheduling/run_pipeline_schedule.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/tools/codegen.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/scheduling_options_flags.pb.h"

namespace m = xls::op_matchers;

namespace xls {
namespace verilog {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Ge;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::SafeMatcherCast;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

MATCHER_P2(First, n, matcher,
           absl::StrFormat("(looking at just the first %d elements) %s", n,
                           testing::DescribeMatcher<arg_type>(matcher,
                                                              negation))) {
  if (!testing::Matches(SizeIs(Ge(n)))(arg)) {
    return testing::ExplainMatchResult(SizeIs(Ge(n)), arg, result_listener);
  }
  return testing::ExplainMatchResult(matcher, absl::MakeSpan(arg).first(n),
                                     result_listener);
}
MATCHER_P2(Skipping, n, matcher,
           absl::StrFormat("(skipping the first %d elements) %s", n,
                           testing::DescribeMatcher<arg_type>(matcher,
                                                              negation))) {
  if (!testing::Matches(SizeIs(Ge(n)))(arg)) {
    return testing::ExplainMatchResult(SizeIs(Ge(n)), arg, result_listener);
  }
  return testing::ExplainMatchResult(matcher, absl::MakeSpan(arg).subspan(n),
                                     result_listener);
}

// Specialization of BlockConversionTestFixture for testing of simple blocks.
class BlockConversionTest : public BlockConversionTestFixture {
 protected:
  // Returns the unique output port of the block (send over a port
  // channel). Check fails if no such unique send exists.
  OutputPort* GetOutputPort(Block* block) {
    OutputPort* output_port = nullptr;
    for (Node* node : block->nodes()) {
      if (node->Is<OutputPort>()) {
        output_port = node->As<OutputPort>();
      }
    }
    CHECK(output_port != nullptr);
    return output_port;
  }

  CodegenOptions codegen_options() {
    return CodegenOptions().module_name(TestName()).clock_name("clk");
  }

  absl::StatusOr<Block*> ConvertToBlock(
      FunctionBase* fb, CodegenOptions codegen_options,
      SchedulingOptions scheduling_options = SchedulingOptions(),
      std::optional<PackageScheduleProto> schedule_proto = std::nullopt) {
    XLS_RETURN_IF_ERROR(fb->package()->SetTop(fb));
    TestDelayEstimator delay_estimator;
    Package* p = fb->package();
    codegen::BlockConversionContext context;
    PassResults results;
    XLS_RETURN_IF_ERROR(::xls::codegen::ConvertToBlock(
        fb->package(), codegen_options, scheduling_options, &delay_estimator,
        context, &results, schedule_proto));
    return p->GetTopAsBlock();
  }

  absl::StatusOr<Block*> ConvertToBlock(
      Package* p, CodegenOptions codegen_options,
      SchedulingOptions scheduling_options = SchedulingOptions(),
      std::optional<PackageScheduleProto> schedule_proto = std::nullopt) {
    TestDelayEstimator delay_estimator;
    codegen::BlockConversionContext context;
    PassResults results;
    XLS_RETURN_IF_ERROR(::xls::codegen::ConvertToBlock(
        p, codegen_options, scheduling_options, &delay_estimator, context,
        &results, schedule_proto));
    return p->GetTopAsBlock();
  }
};

template <typename T>
class IsPrefixOf : public ::testing::MatcherInterface<std::vector<T>> {
 public:
  using is_gtest_matcher = void;
  explicit IsPrefixOf(const std::vector<T>& needed) : needed_(needed) {}

  bool MatchAndExplain(
      std::vector<T> array,
      ::testing::MatchResultListener* listener) const override {
    if (array.size() > needed_.size()) {
      return false;
    }
    for (int64_t i = 0; i < array.size(); ++i) {
      if (array.at(i) != needed_.at(i)) {
        return false;
      }
    }
    return true;
  }

  void DescribeTo(::std::ostream* os) const override {
    *os << "is a prefix of ";
    std::vector<std::string> strings;
    for (const T& element : needed_) {
      std::stringstream ss;
      ss << element;
      strings.push_back(ss.str());
    }
    *os << "[" << absl::StrJoin(strings, ", ") << "]";
  }

 private:
  std::vector<T> needed_;
};

// Convenience functions for sensitizing and analyzing procs used to
// test pipelined proc to block conversion
class ProcConversionTestFixture : public BlockConversionTest {
 protected:
  // Creates a simple pipelined block named "the_proc" within a package.
  //
  // Returns the newly created package.
  virtual absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) {
    return absl::UnimplementedError("BuildBlockInPackage() unimplemented");
  }

  absl::StatusOr<std::unique_ptr<Package>> CreateMultiProcPackage(
      bool with_functions = false) {
    auto p = CreatePackage();
    Type* u32 = p->GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in,
        p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_internal,
        p->CreateStreamingChannel("internal", ChannelOps::kSendReceive, u32,
                                  /*initial_values=*/{}, /*fifo_config=*/
                                  FifoConfig(/*depth=*/0, /*bypass=*/true,
                                             /*register_push_outputs=*/false,
                                             /*register_pop_outputs=*/false)));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out,
        p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));
    ProcBuilder pb0("proc0", p.get());
    BValue rcv0 = pb0.Receive(ch_in, pb0.Literal(Value::Token()));
    pb0.Send(ch_internal, pb0.TupleIndex(rcv0, 0), pb0.TupleIndex(rcv0, 1));
    XLS_ASSIGN_OR_RETURN(Proc * proc0, pb0.Build());
    XLS_RETURN_IF_ERROR(p->SetTop(proc0));

    ProcBuilder pb1("proc1", p.get());
    BValue rcv1 = pb1.Receive(ch_internal, pb1.Literal(Value::Token()));
    pb1.Send(ch_out, pb1.TupleIndex(rcv1, 0), pb1.TupleIndex(rcv1, 1));
    XLS_RET_CHECK_OK(pb1.Build().status());

    if (with_functions) {
      FunctionBuilder fb0("f0", p.get());
      BValue x0 = fb0.Param("x", p->GetBitsType(32));
      BValue y0 = fb0.Param("y", p->GetBitsType(32));
      XLS_RET_CHECK_OK(fb0.BuildWithReturnValue(fb0.Add(x0, y0)).status());

      FunctionBuilder fb1("f1", p.get());
      BValue x1 = fb1.Param("x", p->GetBitsType(32));
      BValue y1 = fb1.Param("y", p->GetBitsType(32));
      XLS_RET_CHECK_OK(fb1.BuildWithReturnValue(fb1.Subtract(x1, y1)).status());
    }

    return p;
  }

  // Name of the block created by BuildBlockInPackage().
  const std::string_view kBlockName = "the_proc";
};

TEST(CodegenPassRegistryTest, DefaultPipelineLoads) {
  XLS_ASSERT_OK_AND_ASSIGN(
      auto generator,
      ::xls::codegen::GetCodegenPassRegistry().Generator("default_pipeline"));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<::xls::codegen::BlockConversionPass> pipeline,
      generator->Generate());

  EXPECT_EQ(pipeline->short_name(), "default_pipeline");
}

TEST_F(BlockConversionTest, SimpleFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Add(x, y)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(f,
                     codegen_options().generate_combinational(true).module_name(
                         "SimpleFunctionBlock")));

  EXPECT_EQ(block->name(), "SimpleFunctionBlock");
  EXPECT_EQ(block->GetPorts().size(), 3);

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort("out", m::Add(m::InputPort("x"), m::InputPort("y"))));
}

TEST_F(BlockConversionTest, SimpleFunctionWithNamedOutput) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Add(x, y)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(f, codegen_options()
                                           .generate_combinational(true)
                                           .module_name("SimpleFunctionBlock")
                                           .output_port_name("simple_output")));

  EXPECT_EQ(block->name(), "SimpleFunctionBlock");
  EXPECT_EQ(block->GetPorts().size(), 3);

  EXPECT_THAT(GetOutputPort(block),
              m::OutputPort("simple_output",
                            m::Add(m::InputPort("x"), m::InputPort("y"))));
}

TEST_F(BlockConversionTest, ZeroInputs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Literal(UBits(42, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(f, codegen_options().generate_combinational(true)));

  EXPECT_EQ(block->GetPorts().size(), 1);

  EXPECT_THAT(GetOutputPort(block), m::OutputPort("out", m::Literal(42)));
}

TEST_F(BlockConversionTest, ZeroWidthInputsAndOutput) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetTupleType({}));
  BValue y = fb.Param("y", p->GetBitsType(0));
  fb.Param("z", p->GetBitsType(1234));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({x, y})));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(f, codegen_options().generate_combinational(true)));

  EXPECT_EQ(block->GetPorts().size(), 4);
}

TEST_F(BlockConversionTest, SimplePipelinedFunction) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Negate(fb.Not(fb.Add(x, y)))));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(false).flop_outputs(false).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(GetOutputPort(block),
              m::OutputPort(m::Neg(m::Register(m::Not(m::Register(
                  m::Add(m::InputPort("x"), m::InputPort("y"))))))));
}

TEST_F(BlockConversionTest, TrivialPipelinedFunctionNoFlopping) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Negate(fb.Not(fb.Add(x, y)))));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(false).flop_outputs(false).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(GetOutputPort(block),
              m::OutputPort(m::Neg(m::Register(m::Not(m::Register(
                  m::Add(m::InputPort("x"), m::InputPort("y"))))))));
}

TEST_F(BlockConversionTest, TrivialPipelinedFunctionFloppedInputs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Negate(fb.Not(fb.Add(x, y)))));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(true).flop_outputs(false).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort(m::Neg(m::Register(m::Not(m::Register(m::Add(
          m::Register(m::InputPort("x")), m::Register(m::InputPort("y")))))))));
}

TEST_F(BlockConversionTest, TrivialPipelinedFunctionFloppedOutputs) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Negate(fb.Not(fb.Add(x, y)))));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(false).flop_outputs(true).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(GetOutputPort(block),
              m::OutputPort(m::Register(m::Neg(m::Register(m::Not(m::Register(
                  m::Add(m::InputPort("x"), m::InputPort("y")))))))));
}

TEST_F(BlockConversionTest, TrivialPipelinedFunctionFloppedIo) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.Negate(fb.Not(fb.Add(x, y)))));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(true).flop_outputs(true).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(GetOutputPort(block),
              m::OutputPort(m::Register(m::Neg(m::Register(m::Not(
                  m::Register(m::Add(m::Register(m::InputPort("x")),
                                     m::Register(m::InputPort("y"))))))))));
}

TEST_F(BlockConversionTest, PipelinedFunctionConcatOfSelectsInEarlierStage) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  BValue c = fb.Param("c", p->GetBitsType(8));
  BValue d = fb.Param("d", p->GetBitsType(8));
  BValue sel_hi = fb.PrioritySelect(sel, {a}, b);
  BValue sel_lo = fb.PrioritySelect(sel, {c}, d);
  BValue ret = fb.Concat({sel_hi, sel_lo});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ret));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      PipelineSchedule::Create(f,
                               ScheduleCycleMap({{sel.node(), 0},
                                                 {a.node(), 0},
                                                 {b.node(), 0},
                                                 {c.node(), 0},
                                                 {d.node(), 0},
                                                 {sel_hi.node(), 0},
                                                 {sel_lo.node(), 0},
                                                 {ret.node(), 1}}),
                               {.length = 2}));
  PackageScheduleProto schedule_proto;
  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(PipelineScheduleProto pipeline_schedule_proto,
                           schedule.ToProto(delay_estimator));
  schedule_proto.mutable_schedules()->emplace(f->name(),
                                              pipeline_schedule_proto);

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(false).flop_outputs(false).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(2), schedule_proto));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort(m::Register(m::PrioritySelect(
          m::InputPort("sel"),
          /*cases=*/{m::Concat(m::InputPort("a"), m::InputPort("c"))},
          /*default_value=*/m::Concat(m::InputPort("b"), m::InputPort("d"))))));
}

TEST_F(BlockConversionTest, ZeroWidthPipeline) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetTupleType({}));
  BValue y = fb.Param("y", p->GetBitsType(0));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({x, y})));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          f,
          CodegenOptions().flop_inputs(false).flop_outputs(false).clock_name(
              "clk"),
          SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(block->GetRegisters(), IsEmpty());
}

TEST_F(BlockConversionTest, ZeroWidthPipelineWithValidControl) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetTupleType({}));
  BValue y = fb.Param("y", p->GetBitsType(0));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({x, y})));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(f,
                     CodegenOptions()
                         .flop_inputs(false)
                         .flop_outputs(false)
                         .clock_name("clk")
                         .valid_control("inputs_valid", "output_valid")
                         .reset("rst", false, false, false),
                     SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(block->GetRegisters(), SizeIs(2));
}

// Verifies that an implicit token, as generated by the DSLX IR converter, is
// appropriately plumbed into the wrapping block during conversion.
TEST_F(BlockConversionTest, DISABLED_ImplicitToken) {
  const std::string kIrText = R"(
package implicit_token

fn __itok__implicit_token__main(__token: token, __activated: bits[1]) ->
(token, ()) {
  after_all.7: token = after_all(__token, id=7)
  tuple.6: () = tuple(id=6)
  ret tuple.8: (token, ()) = tuple(after_all.7, tuple.6, id=8)
}

fn __implicit_token__main() -> () {
  after_all.9: token = after_all(id=9)
  literal.10: bits[1] = literal(value=1, id=10)
  invoke.11: (token, ()) = invoke(after_all.9, literal.10, to_apply=__itok__implicit_token__main, id=11)
  tuple_index.12: token = tuple_index(invoke.11, index=0, id=12)
  invoke.13: (token, ()) = invoke(tuple_index.12, literal.10, to_apply=__itok__implicit_token__main, id=13)
  ret tuple_index.14: () = tuple_index(invoke.13, index=1, id=14)
}
  )";
  XLS_ASSERT_OK_AND_ASSIGN(auto p, Parser::ParsePackage(kIrText));
  XLS_ASSERT_OK_AND_ASSIGN(auto f, p->GetFunction("__implicit_token__main"));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(f, codegen_options().generate_combinational(true)));
  XLS_ASSERT_OK(VerifyBlock(block));
}

TEST_F(BlockConversionTest, SimpleProc) {
  const std::string ir_text = R"(package test

chan in(bits[32], id=0, kind=single_value, ops=receive_only)
chan out(bits[32], id=1, kind=single_value, ops=send_only)

proc my_proc(my_state: (), init={()}) {
  my_token: token = literal(value=token, id=1)
  rcv: (token, bits[32]) = receive(my_token, channel=in)
  data: bits[32] = tuple_index(rcv, index=1)
  negate: bits[32] = neg(data)
  rcv_token: token = tuple_index(rcv, index=0)
  send: token = send(rcv_token, negate, channel=out)
  next_my_state: () = next_value(state_element=my_state, value=my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));
  EXPECT_THAT(FindNode("out", block),
              m::OutputPort("out", m::Neg(m::InputPort("in"))));
}

TEST_F(BlockConversionTest, SimpleProcWithSystemVerilogTypes) {
  const std::string ir_text = R"(package test

chan in(bits[32], id=0, kind=single_value, ops=receive_only)
chan out(bits[32], id=1, kind=single_value, ops=send_only)

proc my_proc(my_state: (), init={()}) {
  my_token: token = literal(value=token, id=1)
  rcv: (token, bits[32]) = receive(my_token, channel=in)
  data: bits[32] = tuple_index(rcv, index=1)
  negate: bits[32] = neg(data)
  rcv_token: token = tuple_index(rcv, index=0)
  send: token = send(rcv_token, negate, channel=out)
  next_my_state: () = next_value(param=my_state, value=my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  const std::string ir_interface_text = R"(name: "test"
files: "test.x"
channels {
  name: "in"
  type {
    type_enum: TUPLE
    tuple_elements {
      type_enum: BITS
      bit_count: 32
    }
  }
  direction: IN
  sv_type: "Request"
}
channels {
  name: "out"
  type {
    type_enum: TUPLE
    tuple_elements {
      type_enum: BITS
      bit_count: 32
    }
  }
  direction: OUT
  sv_type: "Data"
}
procs {
  base {
    top: true
    name: "my_proc"
  }
  state {
    name: "my_state"
    type {
      type_enum: TUPLE
    }
  }
}
)";

  PackageInterfaceProto proto;
  google::protobuf::TextFormat::ParseFromString(ir_interface_text, &proto);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().package_interface(proto),
                     SchedulingOptions().pipeline_stages(1)));

  XLS_ASSERT_OK_AND_ASSIGN(InputPort * req, block->GetInputPort("in"));
  EXPECT_EQ(req->system_verilog_type(), "Request");
  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * resp, block->GetOutputPort("out"));
  EXPECT_EQ(resp->system_verilog_type(), "Data");
}

TEST_F(BlockConversionTest, StreamingChannelMetadataForSimpleProc) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue a = pb.Receive(ch_in);
  pb.Send(ch_out, a);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK(
      ConvertToBlock(proc, codegen_options().generate_combinational(true))
          .status());
  Block* block = FindBlock(TestName(), &package);

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata in_metadata,
      block->GetChannelPortMetadata("in", ChannelDirection::kReceive));
  EXPECT_EQ(in_metadata.channel_name, "in");
  EXPECT_EQ(in_metadata.direction, ChannelDirection::kReceive);
  EXPECT_THAT(in_metadata.data_port, Optional(std::string{"in"}));
  EXPECT_THAT(in_metadata.valid_port, Optional(std::string{"in_vld"}));
  EXPECT_THAT(in_metadata.ready_port, Optional(std::string{"in_rdy"}));

  EXPECT_THAT(block->GetDataPortForChannel("in", ChannelDirection::kReceive),
              IsOkAndHolds(Optional(m::InputPort("in"))));
  EXPECT_THAT(block->GetValidPortForChannel("in", ChannelDirection::kReceive),
              IsOkAndHolds(Optional(m::InputPort("in_vld"))));
  EXPECT_THAT(block->GetReadyPortForChannel("in", ChannelDirection::kReceive),
              IsOkAndHolds(Optional(m::OutputPort("in_rdy"))));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata out_metadata,
      block->GetChannelPortMetadata("out", ChannelDirection::kSend));
  EXPECT_EQ(out_metadata.channel_name, "out");
  EXPECT_EQ(out_metadata.direction, ChannelDirection::kSend);
  EXPECT_THAT(out_metadata.data_port, Optional(std::string{"out"}));
  EXPECT_THAT(out_metadata.valid_port, Optional(std::string{"out_vld"}));
  EXPECT_THAT(out_metadata.ready_port, Optional(std::string{"out_rdy"}));

  EXPECT_THAT(block->GetDataPortForChannel("out", ChannelDirection::kSend),
              IsOkAndHolds(Optional(m::OutputPort("out"))));
  EXPECT_THAT(block->GetValidPortForChannel("out", ChannelDirection::kSend),
              IsOkAndHolds(Optional(m::OutputPort("out_vld"))));
  EXPECT_THAT(block->GetReadyPortForChannel("out", ChannelDirection::kSend),
              IsOkAndHolds(Optional(m::InputPort("out_rdy"))));
}

TEST_F(BlockConversionTest, SingleValueChannelMetadataForSimpleProc) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateSingleValueChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateSingleValueChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue a = pb.Receive(ch_in);
  pb.Send(ch_out, a);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK(
      ConvertToBlock(proc, codegen_options().generate_combinational(true))
          .status());
  Block* block = FindBlock(TestName(), &package);

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata in_metadata,
      block->GetChannelPortMetadata("in", ChannelDirection::kReceive));
  EXPECT_EQ(in_metadata.channel_name, "in");
  EXPECT_EQ(in_metadata.direction, ChannelDirection::kReceive);
  EXPECT_THAT(in_metadata.data_port, Optional(std::string{"in"}));
  EXPECT_THAT(in_metadata.valid_port, Eq(std::nullopt));
  EXPECT_THAT(in_metadata.ready_port, Eq(std::nullopt));

  EXPECT_THAT(block->GetDataPortForChannel("in", ChannelDirection::kReceive),
              IsOkAndHolds(Optional(m::InputPort("in"))));
  EXPECT_THAT(block->GetValidPortForChannel("in", ChannelDirection::kReceive),
              IsOkAndHolds(std::nullopt));
  EXPECT_THAT(block->GetReadyPortForChannel("in", ChannelDirection::kReceive),
              IsOkAndHolds(std::nullopt));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata out_metadata,
      block->GetChannelPortMetadata("out", ChannelDirection::kSend));
  EXPECT_EQ(out_metadata.channel_name, "out");
  EXPECT_EQ(out_metadata.direction, ChannelDirection::kSend);
  EXPECT_THAT(out_metadata.data_port, Optional(std::string{"out"}));
  EXPECT_THAT(out_metadata.valid_port, Eq(std::nullopt));
  EXPECT_THAT(out_metadata.ready_port, Eq(std::nullopt));

  EXPECT_THAT(block->GetDataPortForChannel("out", ChannelDirection::kSend),
              IsOkAndHolds(Optional(m::OutputPort("out"))));
  EXPECT_THAT(block->GetValidPortForChannel("out", ChannelDirection::kSend),
              IsOkAndHolds(std::nullopt));
  EXPECT_THAT(block->GetReadyPortForChannel("out", ChannelDirection::kSend),
              IsOkAndHolds(std::nullopt));
}

TEST_F(BlockConversionTest, ProcWithVariousNextStateNodes) {
  // A block with corner-case next state nodes (e.g., not dependent on state
  // param, same as state param, and shared next state nodes).
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      p->CreateStreamingChannel("input", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * x_out,
      p->CreateStreamingChannel("x_out", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * y_out,
      p->CreateStreamingChannel("y_out", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * z_out,
      p->CreateStreamingChannel("z_out", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * q_out,
      p->CreateStreamingChannel("q_out", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_out,
      p->CreateStreamingChannel("in_out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder b(TestName(), "tkn", p.get());
  BValue x = b.ReadStateElement("x", Value(UBits(0, 32)));
  BValue y = b.ReadStateElement("y", Value(UBits(0, 32)));
  BValue z = b.ReadStateElement("z", Value(UBits(0, 32)));
  BValue q = b.ReadStateElement("q", Value(UBits(0, 32)));
  BValue literal_one = b.Literal(UBits(1, 32));
  BValue x_plus_one = b.Add(x, literal_one);

  b.Send(in_out, b.Identity(b.Receive(in)));
  b.Send(x_out, x);
  b.Send(y_out, y);
  b.Send(z_out, z);
  b.Send(q_out, q);

  // `x_plus_one` is the next state value for both `x` and `y` state elements.
  b.Next(/*state_read=*/x, /*value=*/x_plus_one);
  b.Next(/*state_read=*/y, /*value=*/x_plus_one);
  b.Next(/*state_read=*/z, /*value=*/z);
  b.Next(/*state_read=*/q, /*value=*/literal_one);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build());

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.reset("rst", false, false, false);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  std::vector<ChannelSource> sources{
      ChannelSource("input_data", "input_valid", "input_ready", 1.0, block),
  };
  XLS_ASSERT_OK(sources.front().SetDataSequence({10, 20, 30}));
  std::vector<ChannelSink> sinks{
      ChannelSink("x_out_data", "x_out_valid", "x_out_ready", 1.0, block),
      ChannelSink("y_out_data", "y_out_valid", "y_out_ready", 1.0, block),
      ChannelSink("z_out_data", "z_out_valid", "z_out_ready", 1.0, block),
      ChannelSink("q_out_data", "q_out_valid", "q_out_ready", 1.0, block),
      ChannelSink("in_out_data", "in_out_valid", "in_out_ready", 1.0, block),
  };
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(10,
                                                                 {{"rst", 0}});
  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks), inputs));

  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 1, 2)));
  EXPECT_THAT(sinks.at(1).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 1, 2)));
  EXPECT_THAT(sinks.at(2).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 0, 0)));
  EXPECT_THAT(sinks.at(3).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 1, 1)));
  EXPECT_THAT(sinks.at(4).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(10, 20, 30)));
}

TEST_F(BlockConversionTest, ProcWithNextStateNodeBeforeParam) {
  // A block with the next-state node scheduled before the param.
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      p->CreateStreamingChannel("input", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * q_out,
      p->CreateStreamingChannel("q_out", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_out,
      p->CreateStreamingChannel("in_out", ChannelOps::kSendOnly, u32));

  ProcBuilder b(TestName(), p.get());
  BValue tkn = b.Literal(Value::Token());
  BValue q = b.ReadStateElement("q", Value(UBits(0, 32)));

  BValue received_pair = b.Receive(in, tkn);
  BValue received_token = b.TupleIndex(received_pair, 0);
  BValue received_data = b.TupleIndex(received_pair, 1);
  BValue send_received = b.Send(in_out, received_token, received_data);
  BValue min_delay = b.MinDelay(send_received, 1);
  BValue send_q = b.Send(q_out, min_delay, q);

  BValue next_q = b.Next(/*state_read=*/q, /*value=*/received_data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      PipelineSchedule::Create(proc,
                               ScheduleCycleMap({{tkn.node(), 0},
                                                 {received_pair.node(), 0},
                                                 {received_token.node(), 0},
                                                 {received_data.node(), 0},
                                                 {send_received.node(), 0},
                                                 {q.node(), 1},
                                                 {min_delay.node(), 1},
                                                 {send_q.node(), 1},
                                                 {next_q.node(), 1}}),
                               {.length = 3}));

  PackageScheduleProto schedule_proto;
  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(PipelineScheduleProto pipeline_schedule_proto,
                           schedule.ToProto(delay_estimator));
  schedule_proto.mutable_schedules()->emplace(TestName(),
                                              pipeline_schedule_proto);

  // Verify that we really did schedule the param after the next-state node.
  ASSERT_GT(schedule.cycle(q.node()), schedule.cycle(received_data.node()));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.reset("rst", false, false, false);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(2),
                     schedule_proto));

  std::vector<ChannelSource> sources{
      ChannelSource("input_data", "input_valid", "input_ready", 1.0, block),
  };
  XLS_ASSERT_OK(sources.front().SetDataSequence({10, 20, 30}));
  std::vector<ChannelSink> sinks{
      ChannelSink("q_out_data", "q_out_valid", "q_out_ready", 1.0, block),
      ChannelSink("in_out_data", "in_out_valid", "in_out_ready", 1.0, block),
  };
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(10,
                                                                 {{"rst", 0}});
  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks), inputs));

  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 10, 20)));
  EXPECT_THAT(sinks.at(1).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(10, 20, 30)));
}

TEST_F(BlockConversionTest, SendBeforeStalledReceiveIsNotRepeated) {
  // Each activation sends its index, then receives an input in the next stage.
  // While that receive is stalled, the next activation's send can complete,
  // but its stage can't advance; the send must not fire again.
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      p->CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder b(TestName(), p.get());
  BValue index = b.ReadStateElement("index", Value(UBits(0, 32)));
  BValue send = b.Send(out, b.Literal(Value::Token()), index);
  b.Receive(in, b.MinDelay(send, /*delay=*/1));
  b.Next(index, b.Add(index, b.Literal(UBits(1, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build());

  CodegenOptions options = codegen_options();
  options.flop_inputs(false).flop_outputs(false);
  options.reset("rst", false, false, false);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(2)));

  constexpr int64_t kInputCount = 100;
  std::vector<ChannelSource> sources{
      ChannelSource("in_data", "in_valid", "in_ready", 0.5, block),
  };
  XLS_ASSERT_OK(
      sources.front().SetDataSequence(std::vector<uint64_t>(kInputCount, 0)));
  std::vector<ChannelSink> sinks{
      ChannelSink("out_data", "out_valid", "out_ready", 0.5, block),
  };
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(1000,
                                                                 {{"rst", 0}});
  XLS_ASSERT_OK(
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks), inputs)
          .status());

  // Sends can run ahead of the receives, so the exact number of outputs depends
  // on timing; but each activation must send its index exactly once.
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<uint64_t> outputs,
                           sinks.front().GetOutputSequenceAsUint64());
  ASSERT_GE(outputs.size(), kInputCount);
  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs[i], i) << "at index " << i;
  }
}

TEST_F(BlockConversionTest, SendBeforeStateStallIsNotRepeated) {
  // Each activation sends its index in stage 0. A state element read in stage 1
  // & written in stage 2 makes stage 1 wait for the previous activation's
  // write; while it waits, the next activation's send can complete, but its
  // stage can't advance, so the send must not fire again.
  auto p = CreatePackage();
  Type* u32 = p->GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out,
      p->CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder b(TestName(), p.get());
  BValue tkn = b.Literal(Value::Token());
  BValue index = b.ReadStateElement("index", Value(UBits(0, 32)));
  BValue send = b.Send(out, tkn, index);
  BValue index_increment = b.Literal(UBits(1, 32));
  BValue next_index_value = b.Add(index, index_increment);
  BValue next_index = b.Next(index, next_index_value);
  BValue count = b.ReadStateElement("count", Value(UBits(0, 32)));
  BValue count_increment = b.Literal(UBits(1, 32));
  BValue next_count_value = b.Add(count, count_increment);
  BValue next_count = b.Next(count, next_count_value);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      PipelineSchedule::Create(proc,
                               ScheduleCycleMap({{tkn.node(), 0},
                                                 {index.node(), 0},
                                                 {send.node(), 0},
                                                 {index_increment.node(), 0},
                                                 {next_index_value.node(), 0},
                                                 {next_index.node(), 0},
                                                 {count.node(), 1},
                                                 {count_increment.node(), 1},
                                                 {next_count_value.node(), 1},
                                                 {next_count.node(), 2}}),
                               {.length = 3}));
  PackageScheduleProto schedule_proto;
  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(PipelineScheduleProto pipeline_schedule_proto,
                           schedule.ToProto(delay_estimator));
  schedule_proto.mutable_schedules()->emplace(TestName(),
                                              pipeline_schedule_proto);

  CodegenOptions options = codegen_options();
  options.flop_inputs(false).flop_outputs(false);
  options.reset("rst", false, false, false);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3),
                     schedule_proto));

  std::vector<ChannelSource> sources;
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 0.5, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kIgnoreValid),
  };
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(1000,
                                                                 {{"rst", 0}});
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{"rst", 1}}, inputs));
  XLS_ASSERT_OK(InterpretChannelizedSequentialBlockWithUint64(
                    block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
                    inputs, options.reset())
                    .status());

  XLS_ASSERT_OK_AND_ASSIGN(std::vector<uint64_t> outputs,
                           sinks.front().GetOutputSequenceAsUint64());
  ASSERT_GE(outputs.size(), 100);
  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs[i], i) << "at index " << i;
  }
}

TEST_F(BlockConversionTest, ChannelDefaultSuffixName) {
  const std::string ir_text = R"(package test

chan in(bits[32], id=0, kind=streaming, ops=receive_only,
        flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only,
        flow_control=ready_valid)
chan in2(bits[32], id=2, kind=single_value, ops=receive_only)
chan out2(bits[32], id=3, kind=single_value, ops=send_only)

proc my_proc(my_state: (), init={()}) {
  my_token: token = literal(value=token)
  rcv: (token, bits[32]) = receive(my_token, channel=in)
  rcv2: (token, bits[32]) = receive(my_token, channel=in2)

  data: bits[32] = tuple_index(rcv, index=1)
  rcv_token: token = tuple_index(rcv, index=0)
  negate: bits[32] = neg(data)

  data2: bits[32] = tuple_index(rcv2, index=1)
  rcv2_token: token = tuple_index(rcv2, index=0)
  negate2: bits[32] = neg(data2)

  send: token = send(rcv_token, negate, channel=out)
  send2: token = send(rcv2_token, negate2, channel=out2)
  fin: token = after_all(send, send2)
  next_my_state: () = next_value(state_element=my_state, value=my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block_default_suffix,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  EXPECT_TRUE(HasNode("in", block_default_suffix));
  EXPECT_TRUE(HasNode("in_rdy", block_default_suffix));
  EXPECT_TRUE(HasNode("in_vld", block_default_suffix));

  EXPECT_TRUE(HasNode("out", block_default_suffix));
  EXPECT_TRUE(HasNode("out_rdy", block_default_suffix));
  EXPECT_TRUE(HasNode("out_vld", block_default_suffix));

  EXPECT_TRUE(HasNode("in2", block_default_suffix));
  EXPECT_FALSE(HasNode("in2_rdy", block_default_suffix));
  EXPECT_FALSE(HasNode("in2_vld", block_default_suffix));

  EXPECT_TRUE(HasNode("out2", block_default_suffix));
  EXPECT_FALSE(HasNode("out2_rdy", block_default_suffix));
  EXPECT_FALSE(HasNode("out2_vld", block_default_suffix));
}

TEST_F(BlockConversionTest, ChannelNonDefaultSuffixName) {
  const std::string ir_text = R"(package test

chan in(bits[32], id=0, kind=streaming, ops=receive_only,
        flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only,
        flow_control=ready_valid)
chan in2(bits[32], id=2, kind=single_value, ops=receive_only)
chan out2(bits[32], id=3, kind=single_value, ops=send_only)

proc my_proc(my_state: (), init={()}) {
  my_token: token = literal(value=token)
  rcv: (token, bits[32]) = receive(my_token, channel=in)
  rcv2: (token, bits[32]) = receive(my_token, channel=in2)

  data: bits[32] = tuple_index(rcv, index=1)
  rcv_token: token = tuple_index(rcv, index=0)
  negate: bits[32] = neg(data)

  data2: bits[32] = tuple_index(rcv2, index=1)
  rcv2_token: token = tuple_index(rcv2, index=0)
  negate2: bits[32] = neg(data2)

  send: token = send(rcv_token, negate, channel=out)
  send2: token = send(rcv2_token, negate2, channel=out2)
  fin: token = after_all(send, send2)
  next_my_state: () = next_value(state_element=my_state, value=my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));

  CodegenOptions options = codegen_options()
                               .module_name("with_explicit_suffixs")
                               .streaming_channel_data_suffix("_data")
                               .streaming_channel_ready_suffix("_ready")
                               .streaming_channel_valid_suffix("_valid")
                               .generate_combinational(true);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block_nondefault_suffix,
                           ConvertToBlock(proc, options));

  XLS_VLOG_LINES(3, block_nondefault_suffix->DumpIr());

  EXPECT_TRUE(HasNode("in_data", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("in_ready", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("in_valid", block_nondefault_suffix));

  EXPECT_TRUE(HasNode("out_data", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("out_ready", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("out_valid", block_nondefault_suffix));

  // Non-streaming / ready-valid channels are not impacted by suffix.
  EXPECT_TRUE(HasNode("in2", block_nondefault_suffix));
  EXPECT_FALSE(HasNode("in2_data", block_nondefault_suffix));
  EXPECT_FALSE(HasNode("in2_ready", block_nondefault_suffix));
  EXPECT_FALSE(HasNode("in2_valid", block_nondefault_suffix));

  EXPECT_TRUE(HasNode("out2", block_nondefault_suffix));
  EXPECT_FALSE(HasNode("out2_data", block_nondefault_suffix));
  EXPECT_FALSE(HasNode("out2_ready", block_nondefault_suffix));
  EXPECT_FALSE(HasNode("out2_valid", block_nondefault_suffix));
}

TEST_F(BlockConversionTest, ProcWithMultipleInputChannels) {
  const std::string ir_text = R"(package test

chan in0(bits[32], id=0, kind=single_value, ops=receive_only)
chan in1(bits[32], id=1, kind=single_value, ops=receive_only)
chan in2(bits[32], id=2, kind=single_value, ops=receive_only)
chan out(bits[32], id=3, kind=single_value, ops=send_only)

proc my_proc(my_state: (), init={()}) {
  my_token: token = literal(value=token, id=1)
  rcv0: (token, bits[32]) = receive(my_token, channel=in0)
  rcv0_token: token = tuple_index(rcv0, index=0)
  rcv1: (token, bits[32]) = receive(rcv0_token, channel=in1)
  rcv1_token: token = tuple_index(rcv1, index=0)
  rcv2: (token, bits[32]) = receive(rcv1_token, channel=in2)
  rcv2_token: token = tuple_index(rcv2, index=0)
  data0: bits[32] = tuple_index(rcv0, index=1)
  data1: bits[32] = tuple_index(rcv1, index=1)
  data2: bits[32] = tuple_index(rcv2, index=1)
  neg_data1: bits[32] = neg(data1)
  two: bits[32] = literal(value=2)
  data2_times_two: bits[32] = umul(data2, two)
  tmp: bits[32] = add(neg_data1, data2_times_two)
  sum: bits[32] = add(tmp, data0)
  send: token = send(rcv2_token, sum, channel=out)
  next_my_state: () = next_value(state_element=my_state, value=my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      FindNode("out", block),
      m::OutputPort("out",
                    m::Add(m::Add(m::Neg(m::InputPort("in1")),
                                  m::UMul(m::InputPort("in2"), m::Literal(2))),
                           m::InputPort("in0"))));
}

TEST_F(BlockConversionTest, OnlyFIFOOutProc) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=single_value, ops=receive_only)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc my_proc(st: (), init={()}) {
  tkn: token = literal(value=token, id=1)
  receive.13: (token, bits[32]) = receive(tkn, channel=in, id=13)
  tuple_index.14: token = tuple_index(receive.13, index=0, id=14)
  literal.21: bits[1] = literal(value=1, id=21, pos=[(1,8,3)])
  tuple_index.15: bits[32] = tuple_index(receive.13, index=1, id=15)
  send.20: token = send(tuple_index.14, tuple_index.15, predicate=literal.21, channel=out, id=20, pos=[(1,5,1)])
  next_st: () = next_value(state_element=st, value=st)
}

)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));
  EXPECT_THAT(FindNode("out", block), m::OutputPort("out", m::InputPort("in")));
  EXPECT_THAT(FindNode("out_vld", block),
              m::OutputPort("out_vld", m::And(m::Literal(1), m::Literal(1),
                                              m::Literal(1))));
}

TEST_F(BlockConversionTest, NoRegsIfChannelsHaveNoFlopsSet) {
  constexpr std::string_view kIrText = R"(
package my_package

chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive, input_flop_kind=none, output_flop_kind=none)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive, input_flop_kind=none, output_flop_kind=none)

top proc my_proc() {
  literal.16: token = literal(value=token, id=16)
  Test__in_recv: (token, bits[32]) = receive(literal.16, channel=in, id=99)
  Test__in_recv_value: bits[32] = tuple_index(Test__in_recv, index=1, id=36)
  bit_slice.110: bits[30] = bit_slice(Test__in_recv_value, start=2, width=30, id=110)
  bit_slice.97: bits[30] = bit_slice(Test__in_recv_value, start=0, width=30, id=97)
  add.112: bits[30] = add(bit_slice.110, bit_slice.97, id=112)
  bit_slice.113: bits[2] = bit_slice(Test__in_recv_value, start=0, width=2, id=113)
  tuple_index.101: token = tuple_index(Test__in_recv, index=0, id=101)
  Test__out_send_value: bits[32] = concat(add.112, bit_slice.113, id=114)
  Test__out_send: token = send(tuple_index.101, Test__out_send_value, channel=out, id=100)
}
  )";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(kIrText));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(proc, codegen_options()
                                              .flop_inputs(true)
                                              .flop_outputs(true)
                                              .generate_combinational(true)));
  RecordProperty("res", block->DumpIr());
  EXPECT_THAT(block->GetRegisters(), testing::IsEmpty());
}

TEST_F(BlockConversionTest, OnlyFIFOInProcGateRecvsTrue) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=single_value, ops=send_only)

proc my_proc(st: (), init={()}) {
  tkn: token = literal(value=token, id=1)
  literal.21: bits[1] = literal(value=1, id=21, pos=[(1,8,3)])
  receive.13: (token, bits[32]) = receive(tkn, predicate=literal.21, channel=in, id=13)
  tuple_index.14: token = tuple_index(receive.13, index=0, id=14)
  tuple_index.15: bits[32] = tuple_index(receive.13, index=1, id=15)
  send.20: token = send(tuple_index.14, tuple_index.15,
                        channel=out, id=20, pos=[(1,5,1)])
  next_st: () = next_value(state_element=st, value=st)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // A select node is inferred by the `receive.13` node.
  EXPECT_THAT(
      FindNode("out", block),
      m::OutputPort("out", m::Select(m::Literal(1),
                                     {m::Literal(0), m::InputPort("in")})));
  EXPECT_THAT(FindNode("in", block), m::InputPort("in"));
  EXPECT_THAT(FindNode("in_vld", block), m::InputPort("in_vld"));
  EXPECT_THAT(
      FindNode("in_rdy", block),
      m::OutputPort("in_rdy", m::And(m::Name("p0_stage_done"), m::Literal(1))));
}

TEST_F(BlockConversionTest, OnlyFIFOInProcGateRecvsFalse) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=single_value, ops=send_only)

proc my_proc(st: (), init={()}) {
  tkn: token = literal(value=token, id=1)
  literal.21: bits[1] = literal(value=1, id=21, pos=[(1,8,3)])
  receive.13: (token, bits[32]) = receive(tkn, predicate=literal.21, channel=in, id=13)
  tuple_index.14: token = tuple_index(receive.13, index=0, id=14)
  tuple_index.15: bits[32] = tuple_index(receive.13, index=1, id=15)
  send.20: token = send(tuple_index.14, tuple_index.15,
                        channel=out, id=20, pos=[(1,5,1)])
  next_st: () = next_value(state_element=st, value=st)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  CodegenOptions options = codegen_options();
  options.gate_recvs(false);
  options.generate_combinational(true);
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, ConvertToBlock(proc, options));

  EXPECT_THAT(FindNode("out", block), m::OutputPort("out", m::InputPort("in")));
  EXPECT_THAT(FindNode("in", block), m::InputPort("in"));
  EXPECT_THAT(FindNode("in_vld", block), m::InputPort("in_vld"));
  EXPECT_THAT(
      FindNode("in_rdy", block),
      m::OutputPort("in_rdy", m::And(m::Name("p0_stage_done"), m::Literal(1))));
}

TEST_F(BlockConversionTest, UnconditionalSendRdyVldProc) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=single_value, ops=receive_only)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc my_proc(st: (), init={()}) {
  tkn: token = literal(value=token, id=1)
  receive.13: (token, bits[32]) = receive(tkn, channel=in, id=13)
  tuple_index.14: token = tuple_index(receive.13, index=0, id=14)
  tuple_index.15: bits[32] = tuple_index(receive.13, index=1, id=15)
  send.20: token = send(tuple_index.14, tuple_index.15, channel=out, id=20)
  next_st: () = next_value(state_element=st, value=st)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  EXPECT_THAT(FindNode("out", block), m::OutputPort("out", m::InputPort("in")));
  EXPECT_THAT(FindNode("out_vld", block),
              m::OutputPort("out_vld", m::And(m::Literal(1), m::Literal(1))));
  EXPECT_THAT(FindNode("out_rdy", block), m::InputPort("out_rdy"));
}

// Ensure that the output of the receive is zero when the predicate is false.
TEST_F(BlockConversionTest, ReceiveIfIsZeroWhenPredicateIsFalse) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_pred,
      package.CreateSingleValueChannel("pred", ChannelOps::kReceiveOnly,
                                       package.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue ch_pred_value = pb.Receive(ch_pred);
  BValue a = pb.ReceiveIf(ch_in, ch_pred_value);
  pb.Send(ch_out, a);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // Assert the predicate to false. Note out contains the value of 0 although
  // the value of in is 42.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 0}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 0), Pair("out_vld", 1),
                                        Pair("out", 0))));

  // Assert the predicate to true. Note out contains the value of in (42).
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 1}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 1), Pair("out_vld", 1),
                                        Pair("out", 42))));
}

// Ensure that the output of the receive is passthrough when the predicate is
// false.
TEST_F(BlockConversionTest, ReceiveIfIsPassthroughWhenPredicateIsFalse) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_pred,
      package.CreateSingleValueChannel("pred", ChannelOps::kReceiveOnly,
                                       package.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue ch_pred_value = pb.Receive(ch_pred);
  BValue a = pb.ReceiveIf(ch_in, ch_pred_value);
  pb.Send(ch_out, a);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          proc,
          codegen_options().gate_recvs(false).generate_combinational(true)));

  // Assert the predicate to false. Note out contains the value of in (42).
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 0}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 0), Pair("out_vld", 1),
                                        Pair("out", 42))));

  // Assert the predicate to true. Note out contains the value of in (42).
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 1}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 1), Pair("out_vld", 1),
                                        Pair("out", 42))));
}

// Ensure that the output of the receive is zero when the data is not valid.
TEST_F(BlockConversionTest, NonblockingReceiveIsZeroWhenDataInvalid) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue in = pb.ReceiveNonBlocking(ch_in, pb.Literal(Value::Token()));
  BValue in_tkn = pb.TupleIndex(in, 0);
  BValue in_data = pb.TupleIndex(in, 1);
  pb.Send(ch_out, in_tkn, in_data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // `in`'s valid signal is deasserted. Note `out` contains the value of 0
  // although the value of `in` is 42.
  EXPECT_THAT(InterpretCombinationalBlock(
                  block, {{"in", 42}, {"in_vld", 0}, {"out_rdy", 1}}),
              IsOkAndHolds(UnorderedElementsAre(
                  Pair("in_rdy", 1), Pair("out_vld", 1), Pair("out", 0))));

  // `in`'s valid signal is asserted. Note `out` contains the value of `in`
  // which is 42.
  EXPECT_THAT(InterpretCombinationalBlock(
                  block, {{"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
              IsOkAndHolds(UnorderedElementsAre(
                  Pair("in_rdy", 1), Pair("out_vld", 1), Pair("out", 42))));
}

// Ensure that the output of the receive is passthrough when the data is not
// valid.
TEST_F(BlockConversionTest, NonblockingReceiveIsPassthroughWhenDataInvalid) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue in = pb.ReceiveNonBlocking(ch_in, pb.Literal(Value::Token()));
  BValue in_tkn = pb.TupleIndex(in, 0);
  BValue in_data = pb.TupleIndex(in, 1);
  pb.Send(ch_out, in_tkn, in_data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          proc,
          codegen_options().gate_recvs(false).generate_combinational(true)));

  // `in`'s valid signal is deasserted. Note `out` contains the value of `in`
  // which is 42.
  EXPECT_THAT(InterpretCombinationalBlock(
                  block, {{"in", 42}, {"in_vld", 0}, {"out_rdy", 1}}),
              IsOkAndHolds(UnorderedElementsAre(
                  Pair("in_rdy", 1), Pair("out_vld", 1), Pair("out", 42))));

  // `in`'s valid signal is asserted. Note `out` contains the value of `in`
  // which is 42.
  EXPECT_THAT(InterpretCombinationalBlock(
                  block, {{"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
              IsOkAndHolds(UnorderedElementsAre(
                  Pair("in_rdy", 1), Pair("out_vld", 1), Pair("out", 42))));
}

// Ensure that the output of the receive is zero when the predicate is false.
TEST_F(BlockConversionTest, NonblockingReceiveIsZeroWhenPredicateIsFalse) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_pred,
      package.CreateSingleValueChannel("pred", ChannelOps::kReceiveOnly,
                                       package.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue ch_pred_response = pb.Receive(ch_pred, pb.Literal(Value::Token()));
  BValue ch_pred_tkn = pb.TupleIndex(ch_pred_response, 0);
  BValue ch_pred_value = pb.TupleIndex(ch_pred_response, 1);
  BValue in_response =
      pb.ReceiveIfNonBlocking(ch_in, ch_pred_tkn, ch_pred_value);
  BValue in_tkn = pb.TupleIndex(in_response, 0);
  BValue in_data = pb.TupleIndex(in_response, 1);
  pb.Send(ch_out, in_tkn, in_data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // Assert the predicate to false. Note `out` contains the value of 0 although
  // the value of `in` is 42.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 0}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 0), Pair("out_vld", 1),
                                        Pair("out", 0))));

  // Assert the predicate to true. Note `out` contains the value of `in` (42).
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 1}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 1), Pair("out_vld", 1),
                                        Pair("out", 42))));
}

// Ensure that the output of the receive is passthrough when the predicate is
// false.
TEST_F(BlockConversionTest,
       NonblockingReceiveIsPassthroughWhenPredicateIsFalse) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_pred,
      package.CreateSingleValueChannel("pred", ChannelOps::kReceiveOnly,
                                       package.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb(TestName(), &package);
  BValue ch_pred_response = pb.Receive(ch_pred, pb.Literal(Value::Token()));
  BValue ch_pred_tkn = pb.TupleIndex(ch_pred_response, 0);
  BValue ch_pred_value = pb.TupleIndex(ch_pred_response, 1);
  BValue in_response =
      pb.ReceiveIfNonBlocking(ch_in, ch_pred_tkn, ch_pred_value);
  BValue in_tkn = pb.TupleIndex(in_response, 0);
  BValue in_data = pb.TupleIndex(in_response, 1);
  pb.Send(ch_out, in_tkn, in_data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          proc,
          codegen_options().gate_recvs(false).generate_combinational(true)));

  // Assert the predicate to false. Note out contains the value of in (42).
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 0}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 0), Pair("out_vld", 1),
                                        Pair("out", 42))));

  // Assert the predicate to true. Note `out` contains the value of `in` (42).
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block, {{"pred", 1}, {"in", 42}, {"in_vld", 1}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("in_rdy", 1), Pair("out_vld", 1),
                                        Pair("out", 42))));
}

TEST_F(BlockConversionTest, TwoToOneProc) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_dir,
      package.CreateSingleValueChannel("dir", ChannelOps::kReceiveOnly,
                                       package.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a,
      package.CreateStreamingChannel("a", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b,
      package.CreateStreamingChannel("b", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue dir = pb.Receive(ch_dir);
  BValue a = pb.ReceiveIf(ch_a, dir);
  BValue b = pb.ReceiveIf(ch_b, pb.Not(dir));
  pb.Send(ch_out, pb.Select(dir, {b, a}));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // Input B selected, input valid and output ready asserted.
  EXPECT_THAT(
      InterpretCombinationalBlock(block, {{"dir", 0},
                                          {"a", 123},
                                          {"b", 42},
                                          {"a_vld", 1},
                                          {"b_vld", 1},
                                          {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("out_vld", 1), Pair("b_rdy", 1),
                                        Pair("out", 42), Pair("a_rdy", 0))));

  // Input A selected, input valid and output ready asserted.
  EXPECT_THAT(
      InterpretCombinationalBlock(block, {{"dir", 1},
                                          {"a", 123},
                                          {"b", 42},
                                          {"a_vld", 1},
                                          {"b_vld", 0},
                                          {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("out_vld", 1), Pair("b_rdy", 0),
                                        Pair("out", 123), Pair("a_rdy", 1))));

  // Input A selected, input valid asserted, and output ready *not*
  // asserted. Input ready should be zero.
  EXPECT_THAT(
      InterpretCombinationalBlock(block, {{"dir", 1},
                                          {"a", 123},
                                          {"b", 42},
                                          {"a_vld", 1},
                                          {"b_vld", 1},
                                          {"out_rdy", 0}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("out_vld", 1), Pair("b_rdy", 0),
                                        Pair("out", 123), Pair("a_rdy", 0))));

  // Input A selected, input valid *not* asserted, and output ready
  // asserted. Output valid should be zero.
  EXPECT_THAT(
      InterpretCombinationalBlock(block, {{"dir", 1},
                                          {"a", 123},
                                          {"b", 42},
                                          {"a_vld", 0},
                                          {"b_vld", 1},
                                          {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("out_vld", 0), Pair("b_rdy", 0),
                                        Pair("out", 123), Pair("a_rdy", 0))));
}

TEST_F(BlockConversionTest, JoinProc) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a,
      package.CreateStreamingChannel("a", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b,
      package.CreateStreamingChannel("b", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue a = pb.Receive(ch_a);
  BValue b = pb.Receive(ch_b);
  pb.Send(ch_out, pb.Add(a, b));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // A is valid, C is ready, B is not yet valid.
  // a_rdy must be 0 to avoid accidentally consuming from A and losing data.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block,
          {{"a", 10}, {"a_vld", 1}, {"b", 20}, {"b_vld", 0}, {"out_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("out_vld", 0), Pair("a_rdy", 0),
                                        Pair("b_rdy", 0), Pair("out", 30))));
}

TEST_F(BlockConversionTest, OneToTwoProc) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_dir,
      package.CreateSingleValueChannel("dir", ChannelOps::kReceiveOnly,
                                       package.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_a,
      package.CreateStreamingChannel("a", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_b,
      package.CreateStreamingChannel("b", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  BValue dir = pb.Receive(ch_dir);
  BValue in = pb.Receive(ch_in);
  pb.SendIf(ch_a, dir, in);
  pb.SendIf(ch_b, pb.Not(dir), in);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options().generate_combinational(true)));

  // Output B selected. Input valid and output readies asserted.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block,
          {{"dir", 0}, {"in", 123}, {"in_vld", 1}, {"a_rdy", 1}, {"b_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("a", 123), Pair("b_vld", 1),
                                        Pair("in_rdy", 1), Pair("a_vld", 0),
                                        Pair("b", 123))));

  // Output A selected. Input valid and output readies asserted.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block,
          {{"dir", 1}, {"in", 123}, {"in_vld", 1}, {"a_rdy", 1}, {"b_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("a", 123), Pair("b_vld", 0),
                                        Pair("in_rdy", 1), Pair("a_vld", 1),
                                        Pair("b", 123))));

  // Output A selected. Input *not* valid and output readies asserted.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block,
          {{"dir", 1}, {"in", 123}, {"in_vld", 0}, {"a_rdy", 1}, {"b_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("a", 123), Pair("b_vld", 0),
                                        Pair("in_rdy", 0), Pair("a_vld", 0),
                                        Pair("b", 123))));

  // Output A selected. Input valid and output ready *not* asserted.
  EXPECT_THAT(
      InterpretCombinationalBlock(
          block,
          {{"dir", 1}, {"in", 123}, {"in_vld", 1}, {"a_rdy", 0}, {"b_rdy", 1}}),
      IsOkAndHolds(UnorderedElementsAre(Pair("a", 123), Pair("b_vld", 0),
                                        Pair("in_rdy", 0), Pair("a_vld", 1),
                                        Pair("b", 123))));
}

TEST_F(BlockConversionTest, RamChannelsAreNotFlopped) {
  // Test that RAM channels are not flopped even when flop_inputs/outputs is set
  auto package = CreatePackage();
  Type* u32 = package->GetBitsType(32);
  Type* u1 = package->GetBitsType(1);
  Type* empty_tuple_type = package->GetTupleType({});
  XLS_ASSERT_OK_AND_ASSIGN(
      StreamingChannel * ram_req_ch,
      package->CreateStreamingChannel(
          "ram_req", ChannelOps::kSendOnly,
          package->GetTupleType(
              {u32, u32, empty_tuple_type, empty_tuple_type, u1, u1})));
  XLS_ASSERT_OK_AND_ASSIGN(
      StreamingChannel * ram_resp_ch,
      package->CreateStreamingChannel("ram_resp", ChannelOps::kReceiveOnly,
                                      package->GetTupleType({u32})));
  XLS_ASSERT_OK_AND_ASSIGN(
      StreamingChannel * ram_wr_comp_ch,
      package->CreateStreamingChannel("ram_wr_comp", ChannelOps::kReceiveOnly,
                                      empty_tuple_type));
  XLS_ASSERT_OK_AND_ASSIGN(StreamingChannel * other_in_ch,
                           package->CreateStreamingChannel(
                               "other_in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      StreamingChannel * other_out_ch,
      package->CreateStreamingChannel("other_out", ChannelOps::kSendOnly, u32));

  ProcBuilder pb("my_proc", package.get());
  BValue st = pb.ReadStateElement("st", Value::Tuple({}));

  // RAM ops
  BValue lit10 = pb.Literal(UBits(10, 32));
  BValue lit11 = pb.Literal(UBits(11, 32));
  BValue empty_tuple_val = pb.Literal(Value::Tuple({}));
  BValue lit1_u1 = pb.Literal(UBits(1, 1));
  BValue req_tuple = pb.Tuple(
      {lit10, lit11, empty_tuple_val, empty_tuple_val, lit1_u1, lit1_u1});
  BValue send_req_tok = pb.Send(ram_req_ch, pb.AfterAll({}), req_tuple);

  pb.Receive(ram_resp_ch, send_req_tok);
  pb.Receive(ram_wr_comp_ch, send_req_tok);

  // Other ops
  BValue rcv_other_pair = pb.Receive(other_in_ch, pb.AfterAll({}));
  BValue rcv_other_tok = pb.TupleIndex(rcv_other_pair, 0);
  BValue rcv_other_data = pb.TupleIndex(rcv_other_pair, 1);
  pb.Send(other_out_ch, rcv_other_tok, rcv_other_data);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({/*next_st=*/st}));

  CodegenOptions options = codegen_options();
  options.flop_inputs(true).flop_outputs(true).clock_name("clk").reset(
      "rst", false, false, false);
  options.module_name("with_ram");
  XLS_ASSERT_OK_AND_ASSIGN(
      RamConfiguration ram_config,
      ParseRamConfiguration("ram:1RW:ram_req:ram_resp:ram_wr_comp"));
  options.ram_configurations({ram_config});
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  // We check for a flop register with the given substring, excluding the
  // "has_been_sent" registers which are created by the one-shot logic for
  // non-mutually exclusive sends.
  auto has_reg_with_substr = [](Block* b, std::string_view s) {
    for (Register* reg : b->GetRegisters()) {
      // The one-shot logic for non-mutually exclusive sends also creates
      // registers containing the channel name. Exclude these as they are not
      // flopping-related.
      if (absl::StrContains(reg->name(), s) &&
          !absl::StrContains(reg->name(), "already_done")) {
        return true;
      }
    }
    return false;
  };

  EXPECT_TRUE(has_reg_with_substr(block, "other_in"));
  EXPECT_TRUE(has_reg_with_substr(block, "other_out"));

  // No flop registers should be created for RAM channels.
  EXPECT_FALSE(has_reg_with_substr(block, "ram_req"));
  EXPECT_FALSE(has_reg_with_substr(block, "ram_resp"));
  EXPECT_FALSE(has_reg_with_substr(block, "ram_wr_comp"));
}

TEST_F(BlockConversionTest, FlopSingleValueChannelProc) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=single_value, ops=receive_only)
chan out(bits[32], id=1, kind=single_value, ops=send_only)

proc my_proc(tkn: token, st: (), init={token, ()}) {
  receive.13: (token, bits[32]) = receive(tkn, channel=in, id=13)
  tuple_index.14: token = tuple_index(receive.13, index=0, id=14)
  tuple_index.15: bits[32] = tuple_index(receive.13, index=1, id=15)
  send.20: token = send(tuple_index.14, tuple_index.15, channel=out, id=20)
  next_st: () = next_value(state_element=st, value=st)
  next_tkn: () = next_value(state_element=tkn, value=send.20)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(),
                          SchedulingOptions().pipeline_stages(3)));

  CodegenOptions options;
  options.module_name("my_proc");
  options.flop_inputs(true).flop_outputs(true).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst_n", false, /*active_low=*/true, false);

  {
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(package.get()));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc("my_proc"));

    options.flop_single_value_channels(true).module_name(
        "with_single_value_channel");

    XLS_ASSERT_OK_AND_ASSIGN(
        Block * block,
        ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

    XLS_VLOG_LINES(2, block->DumpIr());

    EXPECT_TRUE(HasNode("__out_reg", block));
    EXPECT_TRUE(HasNode("__in_reg", block));
    EXPECT_THAT(FindNode("out", block),
                m::OutputPort("out", m::RegisterRead("__out_reg")));
    EXPECT_THAT(FindNode("__in_reg", block), m::RegisterRead("__in_reg"));
  }

  {
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(package.get()));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc("my_proc"));

    options.flop_single_value_channels(false).module_name(
        "no_single_value_channel");

    XLS_ASSERT_OK_AND_ASSIGN(
        Block * block,
        ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

    XLS_VLOG_LINES(2, block->DumpIr());

    EXPECT_FALSE(HasNode("__out_reg", block));
    EXPECT_FALSE(HasNode("__in_reg", block));
  }
}

// Fixture used to test pipelined BlockConversion on a simple
// identity block.
class SimplePipelinedProcTest : public ProcConversionTestFixture {
 protected:
  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) override {
    return BuildBlockInPackageWithFlowControl(stage_count, options,
                                              FlowControl::kReadyValid,
                                              FlowControl::kReadyValid);
  }

  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackageWithFlowControl(
      int64_t stage_count, const CodegenOptions& options,
      FlowControl in_flow_control, FlowControl out_flow_control) {
    // Simple streaming one input and one output pipeline.
    auto package_ptr = std::make_unique<Package>(TestName());
    Package& package = *package_ptr;

    Type* u32 = package.GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in,
        package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32,
                                       absl::Span<const Value>{},
                                       ChannelConfig(), in_flow_control));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out,
        package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32,
                                       absl::Span<const Value>{},
                                       ChannelConfig(), out_flow_control));

    TokenlessProcBuilder pb(TestName(),
                            /*token_name=*/"tkn", &package);

    BValue in_val = pb.Receive(ch_in);

    BValue buffered_in_val = pb.Not(pb.Not(in_val));
    pb.Send(ch_out, buffered_in_val);
    XLS_ASSIGN_OR_RETURN(Proc * proc, pb.Build({}));

    VLOG(2) << "Simple streaming proc";
    XLS_VLOG_LINES(2, proc->DumpIr());

    CodegenOptions codegen_options = options;
    codegen_options.module_name(kBlockName);

    XLS_RET_CHECK_OK(
        ConvertToBlock(proc, codegen_options,
                       SchedulingOptions()
                           .pipeline_stages(stage_count)
                           .add_constraint(RecvsFirstSendsLastConstraint())));

    return package_ptr;
  }
};

TEST_F(SimplePipelinedProcTest, ChannelDefaultSuffixName) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, false);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package_default_suffix,
                           BuildBlockInPackage(/*stage_count=*/4, options));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block_default_suffix,
                           package_default_suffix->GetBlock(kBlockName));

  EXPECT_TRUE(HasNode("in", block_default_suffix));
  EXPECT_TRUE(HasNode("in_rdy", block_default_suffix));
  EXPECT_TRUE(HasNode("in_vld", block_default_suffix));

  EXPECT_TRUE(HasNode("out", block_default_suffix));
  EXPECT_TRUE(HasNode("out_rdy", block_default_suffix));
  EXPECT_TRUE(HasNode("out_vld", block_default_suffix));
}

TEST_F(SimplePipelinedProcTest, ChannelNonDefaultSuffixName) {
  CodegenOptions options;
  options.flop_inputs(false)
      .flop_outputs(false)
      .clock_name("clk")
      .valid_control("input_valid", "output_valid")
      .reset("rst", false, false, false)
      .streaming_channel_data_suffix("_data")
      .streaming_channel_ready_suffix("_ready")
      .streaming_channel_valid_suffix("_valid");

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package_nondefault_suffix,
                           BuildBlockInPackage(/*stage_count=*/4, options));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block_nondefault_suffix,
                           package_nondefault_suffix->GetBlock(kBlockName));

  EXPECT_TRUE(HasNode("in_data", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("in_ready", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("in_valid", block_nondefault_suffix));

  EXPECT_TRUE(HasNode("out_data", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("out_ready", block_nondefault_suffix));
  EXPECT_TRUE(HasNode("out_valid", block_nondefault_suffix));
}

TEST_F(SimplePipelinedProcTest, BasicDatapathResetAndInputFlop) {
  CodegenOptions options;
  options.flop_inputs(true).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, /*reset_data_path=*/true);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackage(/*stage_count=*/4, options));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  uint64_t running_in_val = 1;
  uint64_t running_out_val = 0;

  // During reset, the output will be 0 due to reset also resetting the
  // datapath
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_vld", 1}, {"out_rdy", 1}}, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"in_rdy", 1}, {"out_vld", 0}, {"out", 0}}, expected_outputs));

  // Once reset is deasserted, then the pipeline is closed, no further changes
  // in the output is expected if the input is not valid.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(10, 19, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"rst", 0}, {"in_vld", 0}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"in_rdy", 1}, {"out_vld", 0}, {"out", 0}}, expected_outputs));

  // Returning input_valid, output will reflect valid input upon pipeline delay.
  uint64_t prior_running_out_val = running_out_val;
  running_out_val = running_in_val;
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(20, 29, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 29, {{"rst", 0}, {"in_vld", 1}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 22, {{"in_rdy", 1}, {"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      23, 23, {{"in_rdy", 1}, {"out_vld", 0}, {"out", 0}}, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(24, 29, {{"in_rdy", 1}, {"out_vld", 1}},
                                     expected_outputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           24, 29, "out", running_out_val, expected_outputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));
  ASSERT_EQ(inputs.size(), expected_outputs.size());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  ASSERT_EQ(outputs.size(), expected_outputs.size());

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in", SignalType::kInput},
                              {"in_vld", SignalType::kInput},
                              {"in_rdy", SignalType::kExpectedOutput},
                              {"in_rdy", SignalType::kOutput},
                              {"out", SignalType::kExpectedOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kExpectedOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs, expected_outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs.at(i), expected_outputs.at(i))
        << "Mismatch at cycle " << i;
  }
}

TEST_F(SimplePipelinedProcTest, BasicPipelineWithReadyValid) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackage(/*stage_count=*/4, options));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  uint64_t running_in_val = 1;
  uint64_t running_out_val = 1;

  // Phase 1, Cycles 0-9: Input increments and is valid, but out_rdy is off.
  // Expect output to initially increment, but hold until out_rdy is on.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{"in_vld", 1}, {"out_rdy", 0}}, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 2, {{"in_rdy", 1}, {"out_vld", 0}, {"out", 0}}, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      3, 9, {{"in_rdy", 0}, {"out_vld", 1}, {"out", 1}}, expected_outputs));

  // Phase 2, Cycles 10-19: out_rdy is on, but in_vld flips off. Output
  // increments until stages fill and in_vld is read.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(10, 19, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(10, 19, {{"in_vld", 0}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           10, 12, "out", running_out_val, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, 12, {{"in_rdy", 0}, {"out_vld", 1}},
                                     expected_outputs));
  running_out_val -= 1;
  XLS_ASSERT_OK(SetSignalsOverCycles(
      13, 19, {{"in_rdy", 0}, {"out_vld", 0}, {"out", running_out_val}},
      expected_outputs));

  // Phase 3, Cycles 20-29: both out_rdy and out_vld are on, continue to
  // increment once in_vld signal propagates through pipeline.
  uint64_t prior_running_out_val = running_out_val;
  running_out_val = running_in_val;
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(20, 29, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(20, 29, {{"in_vld", 1}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 22, {{"in_rdy", 1}, {"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(23, 29, "out", running_out_val,
                                                expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(23, 29, {{"in_rdy", 1}, {"out_vld", 1}},
                                     expected_outputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));
  ASSERT_EQ(inputs.size(), expected_outputs.size());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  ASSERT_EQ(outputs.size(), expected_outputs.size());

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"in", SignalType::kInput},
                              {"in_vld", SignalType::kInput},
                              {"in_rdy", SignalType::kExpectedOutput},
                              {"in_rdy", SignalType::kOutput},
                              {"out", SignalType::kExpectedOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kExpectedOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs, expected_outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs.at(i), expected_outputs.at(i))
        << "Mismatch at cycle " << i;
  }
}

TEST_F(SimplePipelinedProcTest, BasicPipelineWithValidDataInAssertOnLoss) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.assert_on_valid_data_not_ready(true);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackageWithFlowControl(
                               /*stage_count=*/4, options,
                               /*in_flow_control=*/FlowControl::kValidData,
                               /*out_flow_control=*/FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;

  uint64_t running_in_val = 1;

  // Phase 1, Cycles 0-9: Input increments and is valid, but out_rdy is off.
  // Expect output to initially increment, but hold until out_rdy is on.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{"in_vld", 1}, {"out_rdy", 0}}, inputs));

  // Phase 2, Cycles 10-19: out_rdy is on, but in_vld flips off. Output
  // increments until stages fill and in_vld is read.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(10, 19, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(10, 19, {{"in_vld", 0}, {"out_rdy", 1}}, inputs));

  // Phase 3, Cycles 20-29: both out_rdy and out_vld are on, continue to
  // increment once in_vld signal propagates through pipeline.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(20, 29, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(20, 29, {{"in_vld", 1}, {"out_rdy", 1}}, inputs));

  std::vector<std::string> asserts;
  XLS_ASSERT_OK_AND_ASSIGN(asserts, AssertsFromSequentialBlock(block, inputs));

  // Expect asserts due to data loss when we would otherwise report in_rdy=0.
  // Total number of asserts = 7:
  // * Cycles 0-9: 7 (10-3) asserts. Once stages are full, begin asserting due
  //   to out_rdy = 0
  // * Cycles 10-19: 0 asserts. Stages are already full but in_vld = 0.
  // * Cycles 20-29: 0 asserts. in_vld = 1 and out_rdy = 1, so pipeline can
  //   operate on incoming data.
  ASSERT_EQ(asserts.size(), 7);
  EXPECT_THAT(asserts[0], HasSubstr("due to not ready"));
}

TEST_F(SimplePipelinedProcTest,
       BasicPipelineWithValidDataInNoAssertWithDefaultOptions) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  // Do not add assert on valid data not ready to options.

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackageWithFlowControl(
                               /*stage_count=*/4, options,
                               /*in_flow_control=*/FlowControl::kValidData,
                               /*out_flow_control=*/FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;

  uint64_t running_in_val = 1;

  // Phase 1, Cycles 0-9: Input increments and is valid, but out_rdy is off.
  // Expect output to initially increment, but hold until out_rdy is on. Data
  // loss will occur due to valid-data channel stages filling.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{"in_vld", 1}, {"out_rdy", 0}}, inputs));

  std::vector<std::string> asserts;
  XLS_ASSERT_OK_AND_ASSIGN(asserts, AssertsFromSequentialBlock(block, inputs));

  // Confirm that no asserts are generated even though data has been lost due to
  // valid-data channel. By default, codegen options do not generate the assert.
  ASSERT_TRUE(asserts.empty());
}

TEST_F(SimplePipelinedProcTest, BasicPipelineWithValidDataIn) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackageWithFlowControl(
                               /*stage_count=*/4, options,
                               /*in_flow_control=*/FlowControl::kValidData,
                               /*out_flow_control=*/FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  uint64_t running_in_val = 1;
  uint64_t running_out_val = 1;

  // Phase 1, Cycles 0-9: Input increments and is valid, but out_rdy is off.
  // Expect output to initially increment, but hold until out_rdy is on.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{"in_vld", 1}, {"out_rdy", 0}}, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(0, 2, {{"out_vld", 0}, {"out", 0}},
                                     expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(3, 9, {{"out_vld", 1}, {"out", 1}},
                                     expected_outputs));

  // Phase 2, Cycles 10-19: out_rdy is on, but in_vld flips off. Output
  // increments until stages fill and in_vld is read.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(10, 19, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(10, 19, {{"in_vld", 0}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           10, 12, "out", running_out_val, expected_outputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(10, 12, {{"out_vld", 1}}, expected_outputs));
  running_out_val -= 1;
  XLS_ASSERT_OK(SetSignalsOverCycles(
      13, 19, {{"out_vld", 0}, {"out", running_out_val}}, expected_outputs));

  // Phase 3, Cycles 20-29: both out_rdy and out_vld are on, continue to
  // increment once in_vld signal propagates through pipeline.
  uint64_t prior_running_out_val = running_out_val;
  running_out_val = running_in_val;
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(20, 29, "in", running_in_val, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(20, 29, {{"in_vld", 1}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 22, {{"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(23, 29, "out", running_out_val,
                                                expected_outputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(23, 29, {{"out_vld", 1}}, expected_outputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));
  ASSERT_EQ(inputs.size(), expected_outputs.size());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  ASSERT_EQ(outputs.size(), expected_outputs.size());

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"in", SignalType::kInput},
                              {"in_vld", SignalType::kInput},
                              {"out", SignalType::kExpectedOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kExpectedOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs, expected_outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs.at(i), expected_outputs.at(i))
        << "Mismatch at cycle " << i;
  }
}

TEST_F(SimplePipelinedProcTest, BasicPipelineWithValidDataOut) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackageWithFlowControl(
                               /*stage_count=*/4, options,
                               /*in_flow_control=*/FlowControl::kReadyValid,
                               /*out_flow_control=*/FlowControl::kValidData));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  uint64_t running_in_val = 1;
  uint64_t running_out_val = 1;

  // Phase 1, Cycles 0-9: Input increments and is valid. No out_rdy port since
  // output is valid-data.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{"in_vld", 1}}, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 2, {{"in_rdy", 1}, {"out_vld", 0}, {"out", 0}}, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(3, 9, {{"in_rdy", 1}, {"out_vld", 1}},
                                     expected_outputs));
  XLS_ASSERT_OK_AND_ASSIGN(running_out_val,
                           SetIncrementingSignalOverCycles(
                               3, 9, "out", running_out_val, expected_outputs));

  // Phase 2, Cycles 10-19: in_vld flips off. Output increments until stages
  // fill and in_vld is read.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(10, 19, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, 19, {{"in_vld", 0}}, inputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           10, 12, "out", running_out_val, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, 12, {{"in_rdy", 0}, {"out_vld", 1}},
                                     expected_outputs));
  running_out_val -= 1;
  XLS_ASSERT_OK(SetSignalsOverCycles(
      13, 19, {{"in_rdy", 0}, {"out_vld", 0}, {"out", running_out_val}},
      expected_outputs));

  // Phase 3, Cycles 20-29: out_vld flips back on, continue to increment once
  // in_vld signal propagates through pipeline.
  uint64_t prior_running_out_val = running_out_val;
  running_out_val = running_in_val;
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(20, 29, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(20, 29, {{"in_vld", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 22, {{"in_rdy", 1}, {"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(23, 29, "out", running_out_val,
                                                expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(23, 29, {{"in_rdy", 1}, {"out_vld", 1}},
                                     expected_outputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));
  ASSERT_EQ(inputs.size(), expected_outputs.size());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  ASSERT_EQ(outputs.size(), expected_outputs.size());

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"in", SignalType::kInput},
                              {"in_vld", SignalType::kInput},
                              {"in_rdy", SignalType::kExpectedOutput},
                              {"in_rdy", SignalType::kOutput},
                              {"out", SignalType::kExpectedOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kExpectedOutput},
                              {"out_vld", SignalType::kOutput}},
      /*column_width=*/10, inputs, outputs, expected_outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs.at(i), expected_outputs.at(i))
        << "Mismatch at cycle " << i;
  }
}

TEST_F(SimplePipelinedProcTest, BasicResetAndStall) {
  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, false);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           BuildBlockInPackage(/*stage_count=*/4, options));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  uint64_t running_in_val = 1;
  uint64_t running_out_val = 1;

  // During reset, the output will be invalid, but the pipeline
  // is open and the in data will flow through to the output.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(0, 9, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_vld", 1}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 2, {{"in_rdy", 1}, {"out_vld", 0}, {"out", 0}}, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(1, 2, {{"out", 0}}, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(3, 9, {{"in_rdy", 1}, {"out_vld", 0}},
                                     expected_outputs));
  XLS_ASSERT_OK_AND_ASSIGN(running_out_val,
                           SetIncrementingSignalOverCycles(
                               3, 9, "out", running_out_val, expected_outputs));

  // Once reset is deasserted, then the pipeline is closed, no further changes
  // in the output is expected if the input is not valid.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(10, 19, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"rst", 0}, {"in_vld", 0}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"in_rdy", 0}, {"out_vld", 0}, {"out", running_out_val}},
      expected_outputs));

  // Returning input_valid, output will reflect valid input upon pipeline delay.
  uint64_t prior_running_out_val = running_out_val;
  running_out_val = running_in_val;
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(20, 29, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 29, {{"rst", 0}, {"in_vld", 1}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 22, {{"in_rdy", 1}, {"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(23, 29, {{"in_rdy", 1}, {"out_vld", 1}},
                                     expected_outputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           23, 29, "out", running_out_val, expected_outputs));

  // Output can stall the pipeline. and in_vld will reflect that as the pipe
  // is currently full, out_rdy will continue to assert ready data.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(30, 35, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      30, 35, {{"rst", 0}, {"in_vld", 1}, {"out_rdy", 0}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      30, 35, {{"in_rdy", 0}, {"out_vld", 1}, {"out", running_out_val}},
      expected_outputs));

  // output_rdy becoming true will allow pipeline to drain even if input_vld
  // becomes false.  Once the pipe is drained, out_vld is deasserted.
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(36, 39, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      36, 39, {{"rst", 0}, {"in_vld", 0}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(36, 38, {{"in_rdy", 0}, {"out_vld", 1}},
                                     expected_outputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           36, 38, "out", running_out_val, expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      39, 39, {{"in_rdy", 0}, {"out_vld", 0}, {"out", running_out_val - 1}},
      expected_outputs));

  // Input rdy becoming true will allow the pipeline to fill.
  // Create a single bubble and allow pipeline to fill it
  //  Cycle    S0 | S1 | S2 | S3
  //   40      41 | [] | [] | [] -- in_vld = 1 , in_rdy = 1,  out_rdy = 1
  //   41      42 | 41 | [] | []
  //   42      [] | 42 | 41 | [] -- in_vld = 0, in_rdy = 0
  //   43      44 | [] | 42 | 41 -- in_vld = 1, in_rdy = 1, out_rdy = 0
  //   44      45 | 44 | 42 | 41 -- in_vld = 1, in_rdy = 0
  //   45      46 | 44 | 42 | 41
  //   46      47 | 44 | 42 | 41 -- in_vld = 1, in_rdy =  1, out_rdy = 1
  //   47      48 | 47 | 44 | 42
  //   48      49 | 48 | 47 | 44
  //   49      50 | 49 | 48 | 47
  prior_running_out_val = running_out_val - 1;
  running_out_val = running_in_val;
  XLS_ASSERT_OK_AND_ASSIGN(
      running_in_val,
      SetIncrementingSignalOverCycles(40, 59, "in", running_in_val, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(40, 59, {{"rst", 0}}, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(40, 41, {{"in_vld", 1}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(42, 42, {{"in_vld", 0}, {"out_rdy", 1}}, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(43, 45, {{"in_vld", 1}, {"out_rdy", 0}}, inputs));
  XLS_ASSERT_OK(
      SetSignalsOverCycles(46, 59, {{"in_vld", 1}, {"out_rdy", 1}}, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      40, 41, {{"in_rdy", 1}, {"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      42, 42, {{"in_rdy", 0}, {"out_vld", 0}, {"out", prior_running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      43, 43, {{"in_rdy", 1}, {"out_vld", 1}, {"out", running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      44, 45, {{"in_rdy", 0}, {"out_vld", 1}, {"out", running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      46, 46, {{"in_rdy", 1}, {"out_vld", 1}, {"out", running_out_val}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      47, 47, {{"in_rdy", 1}, {"out_vld", 1}, {"out", running_out_val + 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      48, 48, {{"in_rdy", 1}, {"out_vld", 1}, {"out", running_out_val + 3}},
      expected_outputs));
  running_out_val = running_out_val + 6;
  XLS_ASSERT_OK(SetSignalsOverCycles(49, 59, {{"in_rdy", 1}, {"out_vld", 1}},
                                     expected_outputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      running_out_val, SetIncrementingSignalOverCycles(
                           49, 59, "out", running_out_val, expected_outputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));
  ASSERT_EQ(inputs.size(), expected_outputs.size());

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  ASSERT_EQ(outputs.size(), expected_outputs.size());

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in", SignalType::kInput},
                              {"in_vld", SignalType::kInput},
                              {"in_rdy", SignalType::kExpectedOutput},
                              {"in_rdy", SignalType::kOutput},
                              {"out", SignalType::kExpectedOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kExpectedOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs, expected_outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    EXPECT_EQ(outputs.at(i), expected_outputs.at(i));
  }
}

// Fixture to sweep SimplePipelinedProcTest
class SimplePipelinedProcTestSweepFixture
    : public SimplePipelinedProcTest,
      public testing::WithParamInterface<
          std::tuple<int64_t, bool, bool, CodegenOptions::IOKind,
                     CodegenOptions::IOKind>> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = std::get<0>(info.param);
    bool flop_inputs = std::get<1>(info.param);
    bool flop_outputs = std::get<2>(info.param);
    CodegenOptions::IOKind flop_inputs_kind = std::get<3>(info.param);
    CodegenOptions::IOKind flop_outputs_kind = std::get<4>(info.param);

    return absl::StrFormat(
        "stage_count_%d_flop_inputs_%d_flop_outputs_%d_"
        "flop_inputs_kind_%s_flop_outputs_kind_%s",
        stage_count, flop_inputs, flop_outputs,
        CodegenOptions::IOKindToString(flop_inputs_kind),
        CodegenOptions::IOKindToString(flop_outputs_kind));
  }
};

TEST_P(SimplePipelinedProcTestSweepFixture, RandomStalling) {
  int64_t stage_count = std::get<0>(GetParam());
  bool flop_inputs = std::get<1>(GetParam());
  bool flop_outputs = std::get<2>(GetParam());
  CodegenOptions::IOKind flop_inputs_kind = std::get<3>(GetParam());
  CodegenOptions::IOKind flop_outputs_kind = std::get<4>(GetParam());

  CodegenOptions options;
  options.flop_inputs(flop_inputs).flop_outputs(flop_outputs).clock_name("clk");
  options.flop_inputs_kind(flop_inputs_kind);
  options.flop_outputs_kind(flop_outputs_kind);
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, false);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple streaming pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  1. 10 cycles of reset
  //  2. Randomly varying in_vld and out_rdy.
  //  3. in_vld = 0 and out_rdy = 1 for 10 cycles to drain the pipeline
  int64_t simulation_cycle_count = 10000;
  int64_t max_random_cycle = simulation_cycle_count - 10 - 1;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{"rst", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, simulation_cycle_count - 1,
                                     {{"rst", 0}}, inputs));

  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in", 1, inputs));

  std::minstd_rand rng_engine;
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "out_rdy", 0, 1,
                                          rng_engine, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(max_random_cycle + 1,
                                     simulation_cycle_count - 1,
                                     {{"in_vld", 0}, {"out_rdy", 1}}, inputs));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in", SignalType::kInput},
                              {"in_vld", SignalType::kInput},
                              {"in_rdy", SignalType::kOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check the following property
  // 1. The sequence of inputs where (in_vld && in_rdy && !rst) is true
  //    is strictly monotone increasing with no duplicates.
  // 2. The sequence of outputs where out_vld && out_rdy is true
  //    is strictly monotone increasing with no duplicates.
  // 3. Both sequences in #1 and #2 are identical.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input_sequence,
      GetChannelSequenceFromIO({"in", SignalType::kInput},
                               {"in_vld", SignalType::kInput},
                               {"in_rdy", SignalType::kOutput},
                               {"rst", SignalType::kInput}, inputs, outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output_sequence,
      GetChannelSequenceFromIO({"out", SignalType::kOutput},
                               {"out_vld", SignalType::kOutput},
                               {"out_rdy", SignalType::kInput},
                               {"rst", SignalType::kInput}, inputs, outputs));

  std::vector<uint64_t> input_value_sequence;
  std::vector<uint64_t> output_value_sequence;

  for (int64_t i = 0; i < input_sequence.size(); ++i) {
    uint64_t curr_value = input_sequence[i].value;

    if (i >= 1) {
      int64_t curr_cycle = input_sequence[i].cycle;
      uint64_t prior_value = input_sequence[i - 1].value;

      EXPECT_LT(prior_value, curr_value) << absl::StreamFormat(
          "Input not strictly monotone cycle %d "
          "got %d prior %d",
          curr_cycle, curr_value, prior_value);
    }

    input_value_sequence.push_back(curr_value);
  }

  for (int64_t i = 0; i < output_sequence.size(); ++i) {
    uint64_t curr_value = output_sequence[i].value;
    if (i >= 1) {
      int64_t curr_cycle = output_sequence[i].cycle;
      uint64_t prior_value = output_sequence[i - 1].value;

      EXPECT_LT(prior_value, curr_value) << absl::StreamFormat(
          "Output not strictly monotone cycle %d "
          "got %d prior %d",
          curr_cycle, curr_value, prior_value);
    }

    output_value_sequence.push_back(curr_value);
  }

  EXPECT_EQ(input_value_sequence, output_value_sequence);
}

INSTANTIATE_TEST_SUITE_P(
    SimplePipelinedProcTestSweep, SimplePipelinedProcTestSweepFixture,
    testing::Combine(
        testing::Values(1, 2, 3, 4), testing::Values(false, true),
        testing::Values(false, true),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer)),
    SimplePipelinedProcTestSweepFixture::PrintToStringParamName);

// Fixture used to test pipelined BlockConversion on a simple
// block with a running counter
class SimpleRunningCounterProcTestSweepFixture
    : public ProcConversionTestFixture,
      public testing::WithParamInterface<
          std::tuple<int64_t, bool, bool, bool, CodegenOptions::IOKind,
                     CodegenOptions::IOKind>> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = std::get<0>(info.param);
    bool active_low_reset = std::get<1>(info.param);
    bool flop_inputs = std::get<2>(info.param);
    bool flop_outputs = std::get<3>(info.param);
    CodegenOptions::IOKind flop_inputs_kind = std::get<4>(info.param);
    CodegenOptions::IOKind flop_outputs_kind = std::get<5>(info.param);

    return absl::StrFormat(
        "stage_count_%d_active_low_reset_%d_"
        "flop_inputs_%d_flop_outputs_%d_"
        "flop_inputs_kind_%s_flop_outputs_kind_%s",
        stage_count, active_low_reset, flop_inputs, flop_outputs,
        CodegenOptions::IOKindToString(flop_inputs_kind),
        CodegenOptions::IOKindToString(flop_outputs_kind));
  }

 protected:
  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) override {
    // Simple streaming one input and one output pipeline.
    auto package_ptr = std::make_unique<Package>(TestName());
    Package& package = *package_ptr;

    Type* u32 = package.GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in,
        package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out,
        package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

    TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
    BValue state = pb.ReadStateElement("st", Value(UBits(0, 32)));
    BValue in_val = pb.Receive(ch_in);

    BValue next_state = pb.Add(in_val, state, SourceInfo(), "increment");

    BValue buffered_state = pb.Not(pb.Not(pb.Not(pb.Not(next_state))));
    pb.Send(ch_out, buffered_state);
    pb.Next(/*state_read=*/state, /*value=*/next_state);
    XLS_ASSIGN_OR_RETURN(Proc * proc, pb.Build());

    VLOG(2) << "Simple counting proc";
    XLS_VLOG_LINES(2, proc->DumpIr());

    CodegenOptions codegen_options = options;
    codegen_options.module_name(kBlockName);

    XLS_RET_CHECK_OK(ConvertToBlock(
        proc, codegen_options,
        SchedulingOptions().pipeline_stages(stage_count).clock_period_ps(10)));

    return package_ptr;
  }
};

TEST_P(SimpleRunningCounterProcTestSweepFixture, RandomStalling) {
  int64_t stage_count = std::get<0>(GetParam());
  bool active_low_reset = std::get<1>(GetParam());
  bool flop_inputs = std::get<2>(GetParam());
  bool flop_outputs = std::get<3>(GetParam());
  CodegenOptions::IOKind flop_inputs_kind = std::get<4>(GetParam());
  CodegenOptions::IOKind flop_outputs_kind = std::get<5>(GetParam());

  CodegenOptions options;
  options.flop_inputs(flop_inputs).flop_outputs(flop_outputs).clock_name("clk");
  options.flop_inputs_kind(flop_inputs_kind);
  options.flop_outputs_kind(flop_outputs_kind);
  options.valid_control("input_valid", "output_valid");
  options.reset(active_low_reset ? "rst_n" : "rst", false,
                /*active_low=*/active_low_reset, false);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Simple counting pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  1. 10 cycles of reset
  //  2. Randomly varying in_vld and out_rdy.
  //  3. in_vld = 0 and out_rdy = 1 for 10 cycles to drain the pipeline

  const char* reset_signal = active_low_reset ? "rst_n" : "rst";
  int64_t reset_active = active_low_reset ? 0 : 1;
  int64_t reset_inactive = active_low_reset ? 1 : 0;

  int64_t simulation_cycle_count = 10000;
  int64_t max_random_cycle = simulation_cycle_count - 10 - 1;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_signal, reset_active}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, simulation_cycle_count - 1,
                                     {{reset_signal, reset_inactive}}, inputs));

  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in", 1, inputs));

  std::minstd_rand rng_engine;
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "out_rdy", 0, 1,
                                          rng_engine, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(max_random_cycle + 1,
                                     simulation_cycle_count - 1,
                                     {{"in_vld", 0}, {"out_rdy", 1}}, inputs));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{
          {"cycle", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset},
          {"in", SignalType::kInput},
          {"in_vld", SignalType::kInput},
          {"in_rdy", SignalType::kOutput},
          {"out", SignalType::kOutput},
          {"out_vld", SignalType::kOutput},
          {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check the following property
  // 1. The sequence of inputs where (in_vld && in_rdy && !rst) is true
  //    is strictly monotone increasing with no duplicates.
  // 2. The sequence of outputs where out_vld && out_rdy is true
  //    is strictly monotone increasing with no duplicates.
  // 3. The sum of input_sequence is the last element of the output_sequence.
  // 4. The first value of the input and output sequences are the same.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input_sequence,
      GetChannelSequenceFromIO(
          {"in", SignalType::kInput}, {"in_vld", SignalType::kInput},
          {"in_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output_sequence,
      GetChannelSequenceFromIO(
          {"out", SignalType::kOutput}, {"out_vld", SignalType::kOutput},
          {"out_rdy", SignalType::kInput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  for (int64_t i = 0; i < input_sequence.size(); ++i) {
    uint64_t curr_value = input_sequence[i].value;

    if (i >= 1) {
      int64_t curr_cycle = input_sequence[i].cycle;
      uint64_t prior_value = input_sequence[i - 1].value;

      EXPECT_LT(prior_value, curr_value) << absl::StreamFormat(
          "Input not strictly monotone cycle %d "
          "got %d prior %d",
          curr_cycle, curr_value, prior_value);
    }
  }

  for (int64_t i = 0; i < output_sequence.size(); ++i) {
    uint64_t curr_value = output_sequence[i].value;
    if (i >= 1) {
      int64_t curr_cycle = output_sequence[i].cycle;
      uint64_t prior_value = output_sequence[i - 1].value;

      EXPECT_LT(prior_value, curr_value) << absl::StreamFormat(
          "Output not strictly monotone cycle %d "
          "got %d prior %d",
          curr_cycle, curr_value, prior_value);
    }
  }

  int64_t in_sum = 0;
  for (CycleAndValue cv : input_sequence) {
    in_sum += cv.value;
  }

  EXPECT_EQ(input_sequence.front().value, output_sequence.front().value);
  EXPECT_EQ(in_sum, output_sequence.back().value);
}

INSTANTIATE_TEST_SUITE_P(
    SimpleRunningCounterProcTestSweep, SimpleRunningCounterProcTestSweepFixture,
    testing::Combine(
        testing::Values(1, 2, 3), testing::Values(false, true),
        testing::Values(false, true), testing::Values(false, true),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer)),
    SimpleRunningCounterProcTestSweepFixture::PrintToStringParamName);

// Fixture used to test pipelined BlockConversion on a multi-input block.
class MultiInputPipelinedProcTest : public ProcConversionTestFixture {
 protected:
  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) override {
    // Simple streaming one input and one output pipeline.
    auto package_ptr = std::make_unique<Package>(TestName());
    Package& package = *package_ptr;

    Type* u32 = package.GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in0,
        package.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in1,
        package.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out,
        package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

    TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);

    BValue in0_val = pb.Receive(ch_in0);
    BValue in1_val = pb.Receive(ch_in1);

    BValue sum_val = pb.Add(in0_val, in1_val);
    pb.Send(ch_out, sum_val);
    XLS_ASSIGN_OR_RETURN(Proc * proc, pb.Build({}));

    VLOG(2) << "Multi input streaming proc";
    XLS_VLOG_LINES(2, proc->DumpIr());

    CodegenOptions codegen_options = options;
    codegen_options.module_name(kBlockName);

    XLS_RET_CHECK_OK(
        ConvertToBlock(proc, codegen_options,
                       SchedulingOptions()
                           .pipeline_stages(stage_count)
                           .add_constraint(RecvsFirstSendsLastConstraint())));

    return package_ptr;
  }
};

// Fixture to sweep MultiInputProcPipelinedTest
class MultiInputPipelinedProcTestSweepFixture
    : public MultiInputPipelinedProcTest,
      public testing::WithParamInterface<
          std::tuple<int64_t, bool, bool, CodegenOptions::IOKind,
                     CodegenOptions::IOKind>> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = std::get<0>(info.param);
    bool flop_inputs = std::get<1>(info.param);
    bool flop_outputs = std::get<2>(info.param);
    CodegenOptions::IOKind flop_inputs_kind = std::get<3>(info.param);
    CodegenOptions::IOKind flop_outputs_kind = std::get<4>(info.param);

    return absl::StrFormat(
        "stage_count_%d_flop_inputs_%d_flop_outputs_%d_"
        "flop_inputs_kind_%s_flop_outputs_kind_%s",
        stage_count, flop_inputs, flop_outputs,
        CodegenOptions::IOKindToString(flop_inputs_kind),
        CodegenOptions::IOKindToString(flop_outputs_kind));
  }
};

TEST_P(MultiInputPipelinedProcTestSweepFixture, RandomStalling) {
  int64_t stage_count = std::get<0>(GetParam());
  bool flop_inputs = std::get<1>(GetParam());
  bool flop_outputs = std::get<2>(GetParam());
  CodegenOptions::IOKind flop_inputs_kind = std::get<3>(GetParam());
  CodegenOptions::IOKind flop_outputs_kind = std::get<4>(GetParam());
  bool active_low_reset = true;

  CodegenOptions options;
  options.flop_inputs(flop_inputs).flop_outputs(flop_outputs).clock_name("clk");
  options.flop_inputs_kind(flop_inputs_kind);
  options.flop_outputs_kind(flop_outputs_kind);
  options.valid_control("input_valid", "output_valid");
  options.reset("rst_n", false, /*active_low=*/active_low_reset, false);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Multi input counting pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  1. 10 cycles of reset
  //  2. Randomly varying in_vld and out_rdy.
  //  3. in_vld = 0 and out_rdy = 1 for 10 cycles to drain the pipeline

  const char* reset_signal = "rst_n";
  int64_t reset_active = 0;
  int64_t reset_inactive = 1;

  int64_t simulation_cycle_count = 10000;
  int64_t max_random_cycle = simulation_cycle_count - 10 - 1;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_signal, reset_active}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, simulation_cycle_count - 1,
                                     {{reset_signal, reset_inactive}}, inputs));

  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in0", 1, inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in1", 1, inputs));

  std::minstd_rand rng_engine;
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in0_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in1_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "out_rdy", 0, 1,
                                          rng_engine, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      max_random_cycle + 1, simulation_cycle_count - 1,
      {{"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}}, inputs));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{
          {"cycle", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset},
          {"in0", SignalType::kInput},
          {"in0_vld", SignalType::kInput},
          {"in0_rdy", SignalType::kOutput},
          {"in1", SignalType::kInput},
          {"in1_vld", SignalType::kInput},
          {"in1_rdy", SignalType::kOutput},
          {"out", SignalType::kOutput},
          {"out_vld", SignalType::kOutput},
          {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check the following property
  // 1. The number of outputs is the same as the number of inputs within
  //    at most one additional input.
  //    is strictly monotone increasing with no duplicates.
  // 2. The sequence of outputs is implied by the sum of the
  //    sequennce of inputs.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input0_sequence,
      GetChannelSequenceFromIO(
          {"in0", SignalType::kInput}, {"in0_vld", SignalType::kInput},
          {"in0_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input1_sequence,
      GetChannelSequenceFromIO(
          {"in1", SignalType::kInput}, {"in1_vld", SignalType::kInput},
          {"in1_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output_sequence,
      GetChannelSequenceFromIO(
          {"out", SignalType::kOutput}, {"out_vld", SignalType::kOutput},
          {"out_rdy", SignalType::kInput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  EXPECT_LE(output_sequence.size(), input0_sequence.size());
  EXPECT_GE(output_sequence.size() + 1, input1_sequence.size());

  EXPECT_LE(output_sequence.size(), input1_sequence.size());
  EXPECT_GE(output_sequence.size() + 1, input0_sequence.size());

  for (int64_t i = 0; i < output_sequence.size(); ++i) {
    int64_t in0_val = input0_sequence.at(i).value;
    int64_t in1_val = input1_sequence.at(i).value;
    int64_t out_val = output_sequence.at(i).value;

    int64_t expected_sum = in0_val + in1_val;

    EXPECT_EQ(out_val, expected_sum) << absl::StreamFormat(
        "Expected output index %d val %d == %d + %d, got %d, expected %d", i,
        out_val, in0_val, in1_val, out_val, expected_sum);
  }
}

INSTANTIATE_TEST_SUITE_P(
    MultiInputPipelinedProcTestSweep, MultiInputPipelinedProcTestSweepFixture,
    testing::Combine(
        testing::Values(1, 2, 3), testing::Values(false, true),
        testing::Values(false, true),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer)),
    MultiInputPipelinedProcTestSweepFixture::PrintToStringParamName);

class SpecificIoKindsTest : public ProcConversionTestFixture,
                            public testing::WithParamInterface<FlopKind> {};
TEST_P(SpecificIoKindsTest, InputChannelSpecificFlopKindsRespected) {
  // Compile once with a specific override for the channel and once with the
  // default set and compare outputs.
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan, p->CreateStreamingChannel(
                     "input_chan", ChannelOps::kReceiveOnly, p->GetBitsType(32),
                     /*initial_values=*/{},
                     ChannelConfig(/*fifo_config=*/std::nullopt,
                                   /*input_flop_kind=*/GetParam(),
                                   /*output_flop_kind=*/std::nullopt)));
  BValue recv =
      pb.Receive(chan, pb.Literal(Value::Token()), SourceInfo(), "recv");
  pb.Trace(pb.TupleIndex(recv, 0), pb.Literal(UBits(1, 1)),
           {pb.TupleIndex(recv, 1)}, "val {}");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  // Make a copy without any channel config.
  XLS_ASSERT_OK_AND_ASSIGN(auto p2, ClonePackage(p.get()));
  absl::down_cast<StreamingChannel*>(p2->channels().front())
      ->SetChannelConfig(ChannelConfig());

  CodegenOptions test_options;
  test_options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  test_options.valid_control("input_valid", "output_valid");
  test_options.reset("rst_n", false, /*active_low=*/false, false);
  test_options.module_name(absl::StrCat(TestName(), "_block"));

  CodegenOptions oracle_options;
  oracle_options.flop_outputs(false).clock_name("clk");
  oracle_options.valid_control("input_valid", "output_valid");
  oracle_options.reset("rst_n", false, /*active_low=*/false, false);
  switch (GetParam()) {
    case FlopKind::kNone:
      oracle_options.flop_inputs(false);
      break;
    case FlopKind::kFlop:
      oracle_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kFlop);
      break;
    case FlopKind::kSkid:
      oracle_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kSkidBuffer);
      break;
    case FlopKind::kZeroLatency:
      oracle_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kZeroLatencyBuffer);
      break;
  }
  oracle_options.module_name(absl::StrCat(TestName(), "_block"));

  XLS_ASSERT_OK(
      ConvertToBlock(proc, test_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  Proc* oracle_proc = p2->procs().front().get();
  XLS_ASSERT_OK(
      ConvertToBlock(oracle_proc, oracle_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  EXPECT_EQ(p->blocks().front()->DumpIr(), p2->blocks().front()->DumpIr());
}

TEST_P(SpecificIoKindsTest, InputChannelDefaultFlopKindsChange) {
  // Compile once with a specific override for the channel and once with the
  // default set and compare outputs.
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan, p->CreateStreamingChannel(
                     "input_chan", ChannelOps::kReceiveOnly, p->GetBitsType(32),
                     /*initial_values=*/{},
                     ChannelConfig(/*fifo_config=*/std::nullopt,
                                   /*input_flop_kind=*/GetParam(),
                                   /*output_flop_kind=*/std::nullopt)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan2,
      p->CreateStreamingChannel(
          "input_chan2", ChannelOps::kReceiveOnly, p->GetBitsType(32),
          /*initial_values=*/{},
          ChannelConfig(/*fifo_config=*/std::nullopt,
                        /*input_flop_kind=*/std::nullopt,
                        /*output_flop_kind=*/std::nullopt)));
  BValue recv =
      pb.Receive(chan, pb.Literal(Value::Token()), SourceInfo(), "recv");
  BValue recv2 =
      pb.Receive(chan2, pb.Literal(Value::Token()), SourceInfo(), "recv2");
  pb.Trace(pb.TupleIndex(recv, 0), pb.Literal(UBits(1, 1)),
           {pb.TupleIndex(recv, 1)}, "val {}");
  pb.Trace(pb.TupleIndex(recv2, 0), pb.Literal(UBits(1, 1)),
           {pb.TupleIndex(recv2, 1)}, "val2 {}");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  // Make a copy without any channel config.
  XLS_ASSERT_OK_AND_ASSIGN(auto p2, ClonePackage(p.get()));
  absl::down_cast<StreamingChannel*>(p2->channels().front())
      ->SetChannelConfig(ChannelConfig());

  CodegenOptions test_options;
  test_options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  test_options.valid_control("input_valid", "output_valid");
  test_options.reset("rst_n", false, /*active_low=*/false, false);
  test_options.module_name(absl::StrCat(TestName(), "_block"));

  CodegenOptions oracle_options;
  oracle_options.flop_outputs(false).clock_name("clk");
  oracle_options.valid_control("input_valid", "output_valid");
  oracle_options.reset("rst_n", false, /*active_low=*/false, false);
  switch (GetParam()) {
    case FlopKind::kNone:
      oracle_options.flop_inputs(false);
      test_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kSkidBuffer);
      break;
    case FlopKind::kFlop:
      oracle_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kFlop);
      break;
    case FlopKind::kSkid:
      oracle_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kSkidBuffer);
      break;
    case FlopKind::kZeroLatency:
      oracle_options.flop_inputs(true).flop_inputs_kind(
          CodegenOptions::IOKind::kZeroLatencyBuffer);
      break;
  }
  oracle_options.module_name(absl::StrCat(TestName(), "_block"));

  XLS_ASSERT_OK(
      ConvertToBlock(proc, test_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  Proc* oracle_proc = p2->procs().front().get();

  XLS_ASSERT_OK(
      ConvertToBlock(oracle_proc, oracle_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  // Make sure that only the single block is changed.
  EXPECT_NE(p->blocks().front()->DumpIr(), p2->blocks().front()->DumpIr());
}

TEST_P(SpecificIoKindsTest, OutputChannelSpecificFlopKindsRespected) {
  // Compile once with a specific override for the channel and once with the
  // default set and compare outputs.
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto in_chan,
      p->CreateStreamingChannel("input_chan", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan, p->CreateStreamingChannel(
                     "output_chan", ChannelOps::kSendOnly, p->GetBitsType(32),
                     /*initial_values=*/{},
                     ChannelConfig(/*fifo_config=*/std::nullopt,
                                   /*input_flop_kind=*/std::nullopt,
                                   /*output_flop_kind=*/GetParam())));
  BValue recv =
      pb.Receive(in_chan, pb.Literal(Value::Token()), SourceInfo(), "recv");
  pb.Send(chan, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1), SourceInfo(),
          "snd");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  // Make a copy without any channel config.
  XLS_ASSERT_OK_AND_ASSIGN(auto p2, ClonePackage(p.get()));
  for (auto* chan : p2->channels()) {
    absl::down_cast<StreamingChannel*>(chan)->SetChannelConfig(ChannelConfig());
  }

  CodegenOptions test_options;
  test_options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  test_options.valid_control("input_valid", "output_valid");
  test_options.reset("rst_n", false, /*active_low=*/false, false);
  test_options.module_name(absl::StrCat(TestName(), "_block"));

  CodegenOptions oracle_options;
  oracle_options.flop_inputs(false).clock_name("clk");
  oracle_options.valid_control("input_valid", "output_valid");
  oracle_options.reset("rst_n", false, /*active_low=*/false, false);
  switch (GetParam()) {
    case FlopKind::kNone:
      oracle_options.flop_outputs(false);
      break;
    case FlopKind::kFlop:
      oracle_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kFlop);
      break;
    case FlopKind::kSkid:
      oracle_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kSkidBuffer);
      break;
    case FlopKind::kZeroLatency:
      oracle_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kZeroLatencyBuffer);
      break;
  }
  oracle_options.module_name(absl::StrCat(TestName(), "_block"));

  XLS_ASSERT_OK(
      ConvertToBlock(proc, test_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  Proc* oracle_proc = p2->procs().front().get();

  XLS_ASSERT_OK(
      ConvertToBlock(oracle_proc, oracle_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  EXPECT_EQ(p->blocks().front()->DumpIr(), p2->blocks().front()->DumpIr());
}

TEST_P(SpecificIoKindsTest, OutputChannelDefaultFlopKindsChange) {
  // Compile once with a specific override for the channel and once with the
  // default set and compare outputs.
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto in_chan,
      p->CreateStreamingChannel("input_chan", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan, p->CreateStreamingChannel(
                     "output_chan", ChannelOps::kSendOnly, p->GetBitsType(32),
                     /*initial_values=*/{},
                     ChannelConfig(/*fifo_config=*/std::nullopt,
                                   /*input_flop_kind=*/std::nullopt,
                                   /*output_flop_kind=*/GetParam())));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan2, p->CreateStreamingChannel(
                      "output_chan2", ChannelOps::kSendOnly, p->GetBitsType(32),
                      /*initial_values=*/{},
                      ChannelConfig(/*fifo_config=*/std::nullopt,
                                    /*input_flop_kind=*/std::nullopt,
                                    /*output_flop_kind=*/std::nullopt)));
  BValue recv =
      pb.Receive(in_chan, pb.Literal(Value::Token()), SourceInfo(), "recv");
  pb.Send(chan, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1), SourceInfo(),
          "snd");
  pb.Send(chan2, pb.TupleIndex(recv, 0), pb.TupleIndex(recv, 1), SourceInfo(),
          "snd2");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  // Make a copy without any channel config.
  XLS_ASSERT_OK_AND_ASSIGN(auto p2, ClonePackage(p.get()));
  for (auto* chan : p2->channels()) {
    absl::down_cast<StreamingChannel*>(chan)->SetChannelConfig(ChannelConfig());
  }

  CodegenOptions test_options;
  test_options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  test_options.valid_control("input_valid", "output_valid");
  test_options.reset("rst_n", false, /*active_low=*/false, false);
  test_options.module_name(absl::StrCat(TestName(), "_block"));

  CodegenOptions oracle_options;
  oracle_options.flop_inputs(false).clock_name("clk");
  oracle_options.valid_control("input_valid", "output_valid");
  oracle_options.reset("rst_n", false, /*active_low=*/false, false);
  switch (GetParam()) {
    case FlopKind::kNone:
      oracle_options.flop_outputs(false);
      test_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kFlop);
      break;
    case FlopKind::kFlop:
      oracle_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kFlop);
      break;
    case FlopKind::kSkid:
      oracle_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kSkidBuffer);
      break;
    case FlopKind::kZeroLatency:
      oracle_options.flop_outputs(true).flop_outputs_kind(
          CodegenOptions::IOKind::kZeroLatencyBuffer);
      break;
  }
  oracle_options.module_name(absl::StrCat(TestName(), "_block"));

  XLS_ASSERT_OK(
      ConvertToBlock(proc, test_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  Proc* oracle_proc = p2->procs().front().get();

  XLS_ASSERT_OK(
      ConvertToBlock(oracle_proc, oracle_options,
                     SchedulingOptions().pipeline_stages(1).add_constraint(
                         RecvsFirstSendsLastConstraint())));

  EXPECT_NE(p->blocks().front()->DumpIr(), p2->blocks().front()->DumpIr());
}

INSTANTIATE_TEST_SUITE_P(SpecificIoKindsTest, SpecificIoKindsTest,
                         testing::Values(FlopKind::kFlop, FlopKind::kSkid,
                                         FlopKind::kZeroLatency,
                                         FlopKind::kNone),
                         testing::PrintToStringParamName());

TEST_F(MultiInputPipelinedProcTest, IdleSignalNoFlops) {
  int64_t stage_count = 4;
  bool active_low_reset = true;

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst_n", false, /*active_low=*/active_low_reset, false);
  options.add_idle_output(true);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Multi input counting pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  8. 10 cycles of idle
  //  9. 10 cycles of data on in0 and in1
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  // During reset, the output will be invalid, but the pipeline
  // is open and the in data will flow through to the output.

  //  1. 10 cycles of reset - idle will be 1
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst_n", 0}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  2. 10 cycles of idle - idle remains 1
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  3. 20 cycles of data on in0 - idle remains 1 since the pipeline is still
  //                                waiting on in1.
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 29, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 29, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  4. 1 cycle of data on in1 - allows 4-stage pipeline to drain
  //  5. After 4 more cycles (on 34th cycle), pipeline drains and block becomes
  //     idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      30, 30, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      30, 30, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      31, 39, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      31, 32, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      33, 33, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      34, 39, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  6. 30 cycles of data on in1 - idle remains 1 since the pipeline is
  //                                still waiting on in0.
  XLS_ASSERT_OK(SetSignalsOverCycles(
      40, 69, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      40, 69, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  7. 1 cycle of data on in0 - allows 4-stage pipeline to drain
  //  8. After 4 more cycles (on 74th cycle), pipeline drains and block becomes
  //     idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      70, 70, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      70, 70, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      71, 79, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      71, 72, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      73, 73, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      74, 79, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  // 9. Skipping two cycles of valid input data, then drain the pipeline
  //    input on cycle 80 appears on the output on cycle 83
  //    input on cycle 83 appears on the output on cycle 86
  //    idle aserts on cycle 87
  XLS_ASSERT_OK(SetSignalsOverCycles(
      80, 80, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      80, 80, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      81, 82, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      81, 82, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      83, 83, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      83, 83, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      84, 89, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      84, 85, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      86, 86, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      87, 89, {{"in0_rdy", 0}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  // 12. Continuous data for 10 cycles means that idle becomes 0 again.
  //     input on cycle 90 appears on the output on cycle 93
  XLS_ASSERT_OK(SetSignalsOverCycles(
      90, 99, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      90, 92, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      93, 99, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));

  // Fill in the input data
  uint64_t running_in_val = 0;
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, inputs.size() - 1, "in0",
                                                running_in_val, inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, inputs.size() - 1, "in1",
                                                running_in_val, inputs));

  // Run interpreter
  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst_n", SignalType::kInput, true},
                              {"in0", SignalType::kInput},
                              {"in0_vld", SignalType::kInput},
                              {"in0_rdy", SignalType::kOutput},
                              {"in1", SignalType::kInput},
                              {"in1_vld", SignalType::kInput},
                              {"in1_rdy", SignalType::kOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput},
                              {"idle", SignalType::kOutput}},
      /*column_width=*/10, inputs, outputs));

  ASSERT_EQ(inputs.size(), expected_outputs.size());
  ASSERT_EQ(outputs.size(), expected_outputs.size());

  for (int64_t i = 0; i < outputs.size(); ++i) {
    // ignore the actual value of the output
    outputs[i].erase("out");

    EXPECT_EQ(outputs.at(i), expected_outputs.at(i));
  }
}

TEST_F(MultiInputPipelinedProcTest, IdleSignalInputOutputFlops) {
  int64_t stage_count = 4;
  bool active_low_reset = true;

  CodegenOptions options;
  options.flop_inputs(true).flop_outputs(true).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst_n", false, /*active_low=*/active_low_reset, false);
  options.add_idle_output(true);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Multi input counting pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  8. 10 cycles of idle
  //  9. 10 cycles of data on in0 and in1
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  // During reset, the output will be invalid, but the pipeline
  // is open and the in data will flow through to the output.

  //  1. 10 cycles of reset - idle will be 1
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst_n", 0}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  2. 10 cycles of idle - idle remains 1
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 19, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  3. 1 cycle of data on in0 - we receive from in0 into the input flop &
  //                              briefly see idle go to 0.
  //  4. 19 cycles of idle - idle goes back to 1 while we wait for in1.
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 39, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 39, {{"in0_rdy", 0}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  5. 1 cycle of data on in1 - allows 4-stage pipeline to drain, idle
  //                              goes low immediately
  //  6. After 5 more cycles (on 36th cycle), pipeline drains and block becomes
  //     idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      40, 40, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      40, 40, {{"in0_rdy", 0}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      41, 49, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      41, 44, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      45, 45, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      46, 49, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  7. 1 cycle of data on in1 - we receive from in1 into the input flop &
  //                              briefly see idle go to 0.
  //  8. 19 cycles of idle - idle goes back to 1 while we wait for in0.
  XLS_ASSERT_OK(SetSignalsOverCycles(
      50, 50, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      50, 50, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      51, 69, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      51, 69, {{"in0_rdy", 1}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  //  9. 1 cycle of data on in0 - allows 4-stage pipeline to drain, idle
  //                              immediately becomes 0.
  // 10. After 5 more cycles (on 76th cycle), pipeline drains and block becomes
  //     idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      70, 70, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      70, 70, {{"in0_rdy", 1}, {"in1_rdy", 0}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      71, 79, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      71, 74, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      75, 75, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      76, 79, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  // 11. Skipping cycle of valid input data, then drain the pipeline
  //   input on cycle 80 appears on the output on cycle 85
  //   input on cycle 83 appears on the output on cycle 88
  //   idle aserts on cycle 89
  XLS_ASSERT_OK(SetSignalsOverCycles(
      80, 80, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      80, 80, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      81, 82, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      81, 82, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      83, 83, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      83, 83, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      84, 84, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      84, 89, {{"rst_n", 1}, {"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      85, 85, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      86, 87, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      88, 88, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      89, 89, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 1}},
      expected_outputs));

  // 12. Continuous data for 10 cycles means that idle becomes 0 again.
  //     input on cycle 90 appears on the output on cycle 94
  XLS_ASSERT_OK(SetSignalsOverCycles(
      90, 99, {{"rst_n", 1}, {"in0_vld", 1}, {"in1_vld", 1}, {"out_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      90, 94, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 0}, {"idle", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      95, 99, {{"in0_rdy", 1}, {"in1_rdy", 1}, {"out_vld", 1}, {"idle", 0}},
      expected_outputs));

  // Fill in the input data
  uint64_t running_in_val = 0;
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, inputs.size() - 1, "in0",
                                                running_in_val, inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, inputs.size() - 1, "in1",
                                                running_in_val, inputs));

  // Run interpreter
  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst_n", SignalType::kInput, true},
                              {"in0", SignalType::kInput},
                              {"in0_vld", SignalType::kInput},
                              {"in0_rdy", SignalType::kOutput},
                              {"in1", SignalType::kInput},
                              {"in1_vld", SignalType::kInput},
                              {"in1_rdy", SignalType::kOutput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput},
                              {"idle", SignalType::kOutput}},
      /*column_width=*/10, inputs, outputs));

  ASSERT_EQ(inputs.size(), expected_outputs.size());
  ASSERT_EQ(outputs.size(), expected_outputs.size());

  for (int64_t i = 0; i < outputs.size(); ++i) {
    // ignore the actual value of the output
    outputs[i].erase("out");

    EXPECT_EQ(outputs.at(i), expected_outputs.at(i));
  }
}

// Fixture used to test pipelined BlockConversion on a multi input block,
// that has multiple state elements.
class MultiInputWithStatePipelinedProcTest : public ProcConversionTestFixture {
 protected:
  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) override {
    // Simple streaming one input and one output pipeline.
    auto package_ptr = std::make_unique<Package>(TestName());
    Package& package = *package_ptr;

    Type* u32 = package.GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in0,
        package.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in1,
        package.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out,
        package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

    Value initial_state = Value(UBits(0, 32));
    TokenlessProcBuilder pb(TestName(),
                            /*token_name=*/"tkn", &package);

    BValue accum0 = pb.ReadStateElement("accum0", Value(UBits(0, 32)));
    BValue accum1 = pb.ReadStateElement("accum1", Value(UBits(0, 32)));

    BValue in0_val = pb.Receive(ch_in0);
    BValue in1_val = pb.Receive(ch_in1);

    BValue next_accum0 = pb.Add(accum0, in0_val);
    BValue next_accum1 = pb.Add(accum1, in1_val);
    BValue sum = pb.Add(next_accum0, next_accum1);

    pb.Send(ch_out, sum);
    pb.Next(/*state_read=*/accum0, /*value=*/next_accum0);
    pb.Next(/*state_read=*/accum1, /*value=*/next_accum1);
    XLS_ASSIGN_OR_RETURN(Proc * proc, pb.Build());

    VLOG(2) << "Multi input streaming proc";
    XLS_VLOG_LINES(2, proc->DumpIr());

    CodegenOptions codegen_options = options;
    codegen_options.module_name(kBlockName);

    XLS_RET_CHECK_OK(
        ConvertToBlock(proc, codegen_options,
                       SchedulingOptions().pipeline_stages(stage_count)));

    return package_ptr;
  }
};

// Fixture to sweep MultiInputWithStatePipelinedProcTest
class MultiInputWithStatePipelinedProcTestSweepFixture
    : public MultiInputWithStatePipelinedProcTest,
      public testing::WithParamInterface<
          std::tuple<int64_t, bool, bool, CodegenOptions::IOKind,
                     CodegenOptions::IOKind>> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = std::get<0>(info.param);
    bool flop_inputs = std::get<1>(info.param);
    bool flop_outputs = std::get<2>(info.param);
    CodegenOptions::IOKind flop_inputs_kind = std::get<3>(info.param);
    CodegenOptions::IOKind flop_outputs_kind = std::get<4>(info.param);

    return absl::StrFormat(
        "stage_count_%d_flop_inputs_%d_flop_outputs_%d_"
        "flop_inputs_kind_%s_flop_outputs_kind_%s",
        stage_count, flop_inputs, flop_outputs,
        CodegenOptions::IOKindToString(flop_inputs_kind),
        CodegenOptions::IOKindToString(flop_outputs_kind));
  }
};

TEST_P(MultiInputWithStatePipelinedProcTestSweepFixture, RandomStalling) {
  int64_t stage_count = std::get<0>(GetParam());
  bool flop_inputs = std::get<1>(GetParam());
  bool flop_outputs = std::get<2>(GetParam());
  CodegenOptions::IOKind flop_inputs_kind = std::get<3>(GetParam());
  CodegenOptions::IOKind flop_outputs_kind = std::get<4>(GetParam());
  bool add_idle_output = true;
  bool active_low_reset = true;

  CodegenOptions options;
  options.flop_inputs(flop_inputs).flop_outputs(flop_outputs).clock_name("clk");
  options.flop_inputs_kind(flop_inputs_kind);
  options.flop_outputs_kind(flop_outputs_kind);
  options.add_idle_output(add_idle_output);
  // This block has no single_value_channels so this is simply testing a NOP.
  options.flop_single_value_channels(false);
  options.valid_control("input_valid", "output_valid");
  options.reset("rst_n", false, /*active_low=*/active_low_reset, false);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Multi input counting pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  1. 10 cycles of reset
  //  2. Randomly varying in_vld and out_rdy.
  //  3. in_vld = 0 and out_rdy = 1 for 10 cycles to drain the pipeline

  const char* reset_signal = "rst_n";
  int64_t reset_active = 0;
  int64_t reset_inactive = 1;

  int64_t simulation_cycle_count = 10000;
  int64_t max_random_cycle = simulation_cycle_count - 10 - 1;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_signal, reset_active}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, simulation_cycle_count - 1,
                                     {{reset_signal, reset_inactive}}, inputs));

  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in0", 1, inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in1", 1, inputs));

  std::minstd_rand rng_engine;
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in0_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in1_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "out_rdy", 0, 1,
                                          rng_engine, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      max_random_cycle + 1, simulation_cycle_count - 1,
      {{"in0_vld", 0}, {"in1_vld", 0}, {"out_rdy", 1}}, inputs));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{
          {"cycle", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset},
          {"in0", SignalType::kInput},
          {"in0_vld", SignalType::kInput},
          {"in0_rdy", SignalType::kOutput},
          {"in1", SignalType::kInput},
          {"in1_vld", SignalType::kInput},
          {"in1_rdy", SignalType::kOutput},
          {"out", SignalType::kOutput},
          {"out_vld", SignalType::kOutput},
          {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check the following property
  // 1. The sequence of outputs is implied by the running
  //    sum of the sequennce of inputs.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input0_sequence,
      GetChannelSequenceFromIO(
          {"in0", SignalType::kInput}, {"in0_vld", SignalType::kInput},
          {"in0_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input1_sequence,
      GetChannelSequenceFromIO(
          {"in1", SignalType::kInput}, {"in1_vld", SignalType::kInput},
          {"in1_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output_sequence,
      GetChannelSequenceFromIO(
          {"out", SignalType::kOutput}, {"out_vld", SignalType::kOutput},
          {"out_rdy", SignalType::kInput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  int64_t prior_sum = 0;

  for (int64_t i = 0; i < output_sequence.size(); ++i) {
    int64_t in0_val = input0_sequence.at(i).value;
    int64_t in1_val = input1_sequence.at(i).value;
    int64_t out_val = output_sequence.at(i).value;

    int64_t expected_sum = in0_val + in1_val + prior_sum;

    EXPECT_EQ(out_val, expected_sum) << absl::StreamFormat(
        "Expected output index %d val %d == %d + %d + %d, got %d, expected %d",
        i, out_val, in0_val, prior_sum, in1_val, out_val, expected_sum);

    prior_sum = expected_sum;
  }
}

INSTANTIATE_TEST_SUITE_P(
    MultiInputWithStatePipelinedProcTestSweep,
    MultiInputWithStatePipelinedProcTestSweepFixture,
    testing::Combine(
        testing::Values(1, 2, 3), testing::Values(false, true),
        testing::Values(false, true),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer),
        testing::Values(CodegenOptions::IOKind::kFlop,
                        CodegenOptions::IOKind::kSkidBuffer,
                        CodegenOptions::IOKind::kZeroLatencyBuffer)),
    MultiInputWithStatePipelinedProcTestSweepFixture::PrintToStringParamName);

TEST_F(BlockConversionTest, BlockWithNonMutuallyExclusiveSends) {
  auto package_ptr = std::make_unique<Package>(TestName());
  Package& package = *package_ptr;

  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out0,
      package.CreateStreamingChannel("out0", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out1,
      package.CreateStreamingChannel("out1", ChannelOps::kSendOnly, u32));

  Value initial_state = Value(UBits(0, 32));
  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);

  BValue in_val = pb.Receive(in);

  BValue two = pb.Literal(UBits(2, 32));
  BValue three = pb.Literal(UBits(3, 32));

  pb.SendIf(out0, pb.ULt(in_val, two), in_val);
  pb.SendIf(out1, pb.ULt(in_val, three), in_val);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_VLOG_LINES(2, proc->DumpIr());

  // Pipelined test
  {
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(package_ptr.get()));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc(TestName()));

    CodegenOptions options;
    options.module_name(TestName());
    options.flop_inputs(true).flop_outputs(true).clock_name("clk");
    options.valid_control("input_valid", "output_valid");
    options.reset("rst_n", false, /*active_low=*/true, false);

    XLS_ASSERT_OK(
        ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(2))
            .status());
  }

  // Combinational test
  {
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(package_ptr.get()));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc(TestName()));

    CodegenOptions options = codegen_options();
    options.module_name(TestName());
    options.valid_control("input_valid", "output_valid");
    options.generate_combinational(true);

    EXPECT_THAT(
        ConvertToBlock(proc, options).status(),
        StatusIs(absl::StatusCode::kUnimplemented,
                 testing::HasSubstr("not proven to be mutually exclusive")));
  }
}

// Fixture used to test pipelined BlockConversion on a multi input and
// output block, that has state.
class MultiIOWithStatePipelinedProcTest : public ProcConversionTestFixture {
 protected:
  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) override {
    auto package_ptr = std::make_unique<Package>(TestName());
    Package& package = *package_ptr;

    Type* u32 = package.GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in0,
        package.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_in1,
        package.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out0,
        package.CreateStreamingChannel("out0", ChannelOps::kSendOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * ch_out1,
        package.CreateStreamingChannel("out1", ChannelOps::kSendOnly, u32));

    TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
    BValue state = pb.ReadStateElement("st", Value(UBits(0, 32)));

    BValue in0_val = pb.Receive(ch_in0);
    BValue in1_val = pb.Receive(ch_in1);

    BValue increment = pb.Add(in0_val, in1_val);
    BValue next_state = pb.Add(state, increment);

    pb.Send(ch_out0, next_state);

    BValue state_plus_in1 = pb.Add(state, in1_val);
    pb.Send(ch_out1, state_plus_in1);

    pb.Next(/*state_read=*/state, /*value=*/next_state);
    XLS_ASSIGN_OR_RETURN(Proc * proc, pb.Build());

    VLOG(2) << "Multi io streaming proc";
    XLS_VLOG_LINES(2, proc->DumpIr());

    CodegenOptions codegen_options = options;
    codegen_options.module_name(kBlockName);

    XLS_RET_CHECK_OK(
        ConvertToBlock(proc, codegen_options,
                       SchedulingOptions().pipeline_stages(stage_count)));

    return package_ptr;
  }
};

// Fixture to sweep MultiIOWithStatePipelinedProcTest
//
// Sweep parameters are (stage_count, flop_inputs, flop_outputs,
// flop_output_kind).
class MultiIOWithStatePipelinedProcTestSweepFixture
    : public MultiIOWithStatePipelinedProcTest,
      public testing::WithParamInterface<
          std::tuple<int64_t, bool, bool, CodegenOptions::IOKind,
                     CodegenOptions::IOKind>> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = std::get<0>(info.param);
    bool flop_inputs = std::get<1>(info.param);
    bool flop_outputs = std::get<2>(info.param);
    CodegenOptions::IOKind flop_inputs_kind = std::get<3>(info.param);
    CodegenOptions::IOKind flop_outputs_kind = std::get<4>(info.param);

    return absl::StrFormat(
        "stage_count_%d_flop_inputs_%v_flop_outputs_%v_"
        "flop_inputs_kind_%s_flop_outputs_kind_%s",
        stage_count, flop_inputs, flop_outputs,
        CodegenOptions::IOKindToString(flop_inputs_kind),
        CodegenOptions::IOKindToString(flop_outputs_kind));
  }
};

TEST_P(MultiIOWithStatePipelinedProcTestSweepFixture, RandomStalling) {
  int64_t stage_count = std::get<0>(GetParam());
  bool flop_inputs = std::get<1>(GetParam());
  bool flop_outputs = std::get<2>(GetParam());
  CodegenOptions::IOKind flop_inputs_kind = std::get<3>(GetParam());
  CodegenOptions::IOKind flop_outputs_kind = std::get<4>(GetParam());
  bool add_idle_output = true;
  bool active_low_reset = true;

  CodegenOptions options;
  options.flop_inputs(flop_inputs).flop_outputs(flop_outputs).clock_name("clk");
  options.flop_inputs_kind(flop_inputs_kind);
  options.flop_outputs_kind(flop_outputs_kind);
  options.add_idle_output(add_idle_output);
  options.valid_control("input_valid", "output_valid");
  options.reset("rst_n", false, /*active_low=*/active_low_reset, false);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Multi io counting pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  1. 10 cycles of reset
  //  2. Randomly varying in_vld and out_rdy.
  //  3. in_vld = 0 and out_rdy = 1 for 10 cycles to drain the pipeline

  const char* reset_signal = "rst_n";
  int64_t reset_active = 0;
  int64_t reset_inactive = 1;

  int64_t simulation_cycle_count = 10000;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> non_streaming_inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{reset_signal, reset_active}},
                                     non_streaming_inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, simulation_cycle_count - 1,
                                     {{reset_signal, reset_inactive}},
                                     non_streaming_inputs));

  std::vector<uint64_t> in_values(simulation_cycle_count);
  std::iota(in_values.begin(), in_values.end(), 0);

  std::vector<ChannelSource> sources{
      ChannelSource("in0", "in0_vld", "in0_rdy", 0.5, block),
      ChannelSource("in1", "in1_vld", "in1_rdy", 0.5, block),
  };
  XLS_ASSERT_OK(sources.at(0).SetDataSequence(in_values));
  XLS_ASSERT_OK(sources.at(1).SetDataSequence(in_values));

  std::vector<ChannelSink> sinks{
      ChannelSink("out0", "out0_vld", "out0_rdy", 0.5, block),
      ChannelSink("out1", "out1_vld", "out1_rdy", 0.5, block),
  };

  BlockIOResultsAsUint64 io_results;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
      io_results.inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
      io_results.outputs;

  XLS_ASSERT_OK_AND_ASSIGN(
      io_results, InterpretChannelizedSequentialBlockWithUint64(
                      block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
                      non_streaming_inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{
          {"cycle", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset},
          {"in0", SignalType::kInput},
          {"in0_vld", SignalType::kInput},
          {"in0_rdy", SignalType::kOutput},
          {"in1", SignalType::kInput},
          {"in1_vld", SignalType::kInput},
          {"in1_rdy", SignalType::kOutput},
          {"out0", SignalType::kOutput},
          {"out0_vld", SignalType::kOutput},
          {"out0_rdy", SignalType::kInput},
          {"out1", SignalType::kOutput},
          {"out1_vld", SignalType::kOutput},
          {"out1_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check the following property
  // 1. The sequence of outputs is implied by the running
  //    sum of the sequennce of inputs.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input0_sequence,
      GetChannelSequenceFromIO(
          {"in0", SignalType::kInput}, {"in0_vld", SignalType::kInput},
          {"in0_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input1_sequence,
      GetChannelSequenceFromIO(
          {"in1", SignalType::kInput}, {"in1_vld", SignalType::kInput},
          {"in1_rdy", SignalType::kOutput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output0_sequence,
      GetChannelSequenceFromIO(
          {"out0", SignalType::kOutput}, {"out0_vld", SignalType::kOutput},
          {"out0_rdy", SignalType::kInput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output1_sequence,
      GetChannelSequenceFromIO(
          {"out1", SignalType::kOutput}, {"out1_vld", SignalType::kOutput},
          {"out1_rdy", SignalType::kInput},
          {reset_signal, SignalType::kInput, active_low_reset}, inputs,
          outputs));

  EXPECT_GT(output0_sequence.size(), 1000);
  EXPECT_GT(output1_sequence.size(), 1000);

  size_t min_input_count =
      std::min(input0_sequence.size(), input1_sequence.size());
  size_t min_output_count =
      std::min(output0_sequence.size(), output1_sequence.size());

  ASSERT_GE(min_input_count, min_output_count);
  size_t min_sequence_length = std::min(min_input_count, min_output_count);

  int64_t prior_sum = 0;
  std::vector<uint64_t> actual_output0(min_sequence_length);
  std::vector<uint64_t> actual_output1(min_sequence_length);
  std::vector<uint64_t> expected_output0(min_sequence_length);
  std::vector<uint64_t> expected_output1(min_sequence_length);
  for (int64_t i = 0; i < min_sequence_length; ++i) {
    actual_output0[i] = output0_sequence.at(i).value;
    actual_output1[i] = output1_sequence.at(i).value;

    const CycleAndValue& in0 = input0_sequence.at(i);
    const CycleAndValue& in1 = input1_sequence.at(i);
    expected_output0[i] = in0.value + in1.value + prior_sum;
    expected_output1[i] = prior_sum + in1.value;
    prior_sum = expected_output0[i];
  }

  EXPECT_EQ(actual_output0, expected_output0);
  EXPECT_EQ(actual_output1, expected_output1);
}

std::tuple<bool, CodegenOptions::IOKind> GetIOKind(FlopKind flop_kind) {
  switch (flop_kind) {
    case FlopKind::kNone:
      return std::make_tuple(false, CodegenOptions::IOKind::kFlop);
    case FlopKind::kFlop:
      return std::make_tuple(true, CodegenOptions::IOKind::kFlop);
    case FlopKind::kSkid:
      return std::make_tuple(true, CodegenOptions::IOKind::kSkidBuffer);
    case FlopKind::kZeroLatency:
      return std::make_tuple(true, CodegenOptions::IOKind::kZeroLatencyBuffer);
  }
}

INSTANTIATE_TEST_SUITE_P(
    MultiIOWithStatePipelinedProcTestSweep,
    MultiIOWithStatePipelinedProcTestSweepFixture,
    testing::ConvertGenerator(
        testing::Combine(
            testing::Values(1, 2, 3, 4),
            testing::Values(FlopKind::kNone, FlopKind::kFlop, FlopKind::kSkid,
                            FlopKind::kZeroLatency),
            testing::Values(FlopKind::kNone, FlopKind::kFlop, FlopKind::kSkid,
                            FlopKind::kZeroLatency)),
        [](const std::tuple<int, FlopKind, FlopKind>& raw_params)
            -> std::tuple<int, bool, bool, CodegenOptions::IOKind,
                          CodegenOptions::IOKind> {
          // We map from FlopKind to [bool, IOKind] to reduce the number of test
          // cases we need (from 4*2*2*3*3 = 144 to 4*4*4 = 64), since the bool
          // controls whether to flop while IOKind controls the specific kind of
          // flopping to use.
          auto [stage_count, fk_inputs, fk_outputs] = raw_params;
          auto [flop_inputs, flop_inputs_kind] = GetIOKind(fk_inputs);
          auto [flop_outputs, flop_outputs_kind] = GetIOKind(fk_outputs);
          return std::make_tuple(stage_count, flop_inputs, flop_outputs,
                                 flop_inputs_kind, flop_outputs_kind);
        }),
    MultiIOWithStatePipelinedProcTestSweepFixture::PrintToStringParamName);

TEST_F(BlockConversionTest, IOSignatureFunctionBaseToPipelinedBlock) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Channel * in_single_val,
                           package.CreateSingleValueChannel(
                               "in_single_val", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_streaming_rv,
      package.CreateStreamingChannel(
          "in_streaming", ChannelOps::kReceiveOnly, u32,
          /*initial_values=*/{}, /*fifo_config=*/std::nullopt,
          FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(Channel * out_single_val,
                           package.CreateSingleValueChannel(
                               "out_single_val", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_streaming_rv,
      package.CreateStreamingChannel(
          "out_streaming", ChannelOps::kSendOnly, u32,
          /*initial_values=*/{}, /*fifo_config=*/std::nullopt,
          FlowControl::kReadyValid));

  TokenlessProcBuilder pb(TestName(),
                          /*token_name=*/"tkn", &package);
  BValue in0 = pb.Receive(in_single_val);
  BValue in1 = pb.Receive(in_streaming_rv);
  pb.Send(out_single_val, in0);
  pb.Send(out_streaming_rv, in1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, false);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(1)));
  XLS_VLOG_LINES(2, block->DumpIr());
}

TEST_F(BlockConversionTest, IOSignatureProcToCombBlock) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);

  XLS_ASSERT_OK_AND_ASSIGN(Channel * in_single_val,
                           package.CreateSingleValueChannel(
                               "in_single_val", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_streaming_rv,
      package.CreateStreamingChannel(
          "in_streaming", ChannelOps::kReceiveOnly, u32,
          /*initial_values=*/{}, /*fifo_config=*/std::nullopt,
          FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(Channel * out_single_val,
                           package.CreateSingleValueChannel(
                               "out_single_val", ChannelOps::kSendOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_streaming_rv,
      package.CreateStreamingChannel(
          "out_streaming", ChannelOps::kSendOnly, u32,
          /*initial_values=*/{}, /*fifo_config=*/std::nullopt,
          FlowControl::kReadyValid));

  TokenlessProcBuilder pb(TestName(),
                          /*token_name=*/"tkn", &package);
  BValue in0 = pb.Receive(in_single_val);
  BValue in1 = pb.Receive(in_streaming_rv);
  pb.Send(out_single_val, in0);
  pb.Send(out_streaming_rv, in1);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc,
                     codegen_options().generate_combinational(true).module_name(
                         "the_proc")));
  XLS_VLOG_LINES(2, block->DumpIr());
}

TEST_F(ProcConversionTestFixture, ProcSendDuringReset) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc pipelined_proc(tkn: token, st: bits[32], init={token, 1}) {
  send.1: token = send(tkn, st, channel=out, id=1)
  next_st: () = next_value(state_element=st, value=st)
  next_tkn: () = next_value(state_element=tkn, value=send.1)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("pipelined_proc"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  std::vector<ChannelSource> sources{};
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kAttendValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(
      25, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_name, reset_active}}, inputs));

  std::vector<testing::Matcher<uint64_t>> expected_output(25, 1);
  // Ignore the first cycle.
  expected_output[0] = _;

  XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 results,
                           InterpretChannelizedSequentialBlockWithUint64(
                               block, absl::MakeSpan(sources),
                               absl::MakeSpan(sinks), inputs, options.reset()));
  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(testing::ElementsAreArray(expected_output)));
}

TEST_F(ProcConversionTestFixture, SimpleProcIIGreaterThanOne) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

#[initiation_interval(2)]
proc pipelined_proc(tkn: token, st: bits[32], init={token, 0}) {
  send.1: token = send(tkn, st, channel=out, id=1)
  min_delay.2: token = min_delay(send.1, delay=1, id=2)
  receive.3: (token, bits[32]) = receive(min_delay.2, channel=in, id=3)
  tuple_index.4: token = tuple_index(receive.3, index=0, id=4)
  tuple_index.5: bits[32] = tuple_index(receive.3, index=1, id=5)
  next_st: () = next_value(state_element=st, value=tuple_index.5)
  next_tkn: () = next_value(state_element=tkn, value=tuple_index.4)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("pipelined_proc"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  std::vector<ChannelSource> sources{
      ChannelSource("in_data", "in_valid", "in_ready", 1.0, block),
  };
  XLS_ASSERT_OK(sources.front().SetDataSequence({10, 20, 30}));
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kIgnoreValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(
      20, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_name, reset_active}}, inputs));
  XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 results,
                           InterpretChannelizedSequentialBlockWithUint64(
                               block, absl::MakeSpan(sources),
                               absl::MakeSpan(sinks), inputs, options.reset()));
  EXPECT_THAT(
      sinks.at(0).GetOutputCycleSequenceAsUint64(),
      IsOkAndHolds(Skipping(
          10, ElementsAre(0, std::nullopt, 10, std::nullopt, 20, std::nullopt,
                          30, std::nullopt, std::nullopt, std::nullopt))));
  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 10, 20, 30)));
}

TEST_F(ProcConversionTestFixture, ProcIIGreaterThanOne) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)
chan in_out(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid)

#[initiation_interval(2)]
proc pipelined_proc(tkn: token, st: bits[32], init={token, 0}) {
  send.1: token = send(tkn, st, channel=out, id=1)
  min_delay.2: token = min_delay(send.1, delay=1, id=2)
  receive.3: (token, bits[32]) = receive(min_delay.2, channel=in, id=3)
  tuple_index.4: token = tuple_index(receive.3, index=0, id=4)
  tuple_index.5: bits[32] = tuple_index(receive.3, index=1, id=5)
  send.6: token = send(tuple_index.4, tuple_index.5, channel=in_out, id=6)
  next_st: () = next_value(state_element=st, value=tuple_index.5)
  next_tkn: () = next_value(state_element=tkn, value=send.6)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("pipelined_proc"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  std::vector<ChannelSource> sources{
      ChannelSource("in_data", "in_valid", "in_ready", 1.0, block),
  };
  XLS_ASSERT_OK(sources.front().SetDataSequence({10, 20, 30}));
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kIgnoreValid),
      ChannelSink(
          "in_out_data", "in_out_valid", "in_out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kIgnoreValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(
      20, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_name, reset_active}}, inputs));
  XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 results,
                           InterpretChannelizedSequentialBlockWithUint64(
                               block, absl::MakeSpan(sources),
                               absl::MakeSpan(sinks), inputs, options.reset()));
  EXPECT_THAT(
      sinks.at(0).GetOutputCycleSequenceAsUint64(),
      IsOkAndHolds(Skipping(
          10, ElementsAre(0, std::nullopt, 10, std::nullopt, 20, std::nullopt,
                          30, std::nullopt, std::nullopt, std::nullopt))));
  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 10, 20, 30)));
}

TEST_F(ProcConversionTestFixture, ProcIIGreaterThanOneRandomStalls) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)
chan in_out(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid)

#[initiation_interval(2)]
proc pipelined_proc(tkn: token, st: bits[32], init={token, 0}) {
  send.1: token = send(tkn, st, channel=out, id=1)
  min_delay.2: token = min_delay(send.1, delay=1, id=2)
  receive.3: (token, bits[32]) = receive(min_delay.2, channel=in, id=3)
  tuple_index.4: token = tuple_index(receive.3, index=0, id=4)
  tuple_index.5: bits[32] = tuple_index(receive.3, index=1, id=5)
  send.6: token = send(tuple_index.4, tuple_index.5, channel=in_out, id=6)
  next_st: () = next_value(state_element=st, value=tuple_index.5)
  next_tkn: () = next_value(state_element=tkn, value=send.6)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("pipelined_proc"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("pipelined_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));
  VLOG(2) << "Block IR:\n" << block->DumpIr();

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs(
      50, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(
      SetSignalsOverCycles(0, 9, {{reset_name, reset_active}}, inputs));

  for (int32_t i = 0; i < 100; ++i) {
    int32_t seed = 100000 + 5000 * i;

    std::vector<ChannelSource> sources{
        ChannelSource("in_data", "in_valid", "in_ready",
                      /*lambda=*/0.5, block),
    };
    XLS_ASSERT_OK(sources.front().SetDataSequence({10, 20, 30}));
    std::vector<ChannelSink> sinks{
        ChannelSink(
            "out_data", "out_valid", "out_ready", /*lambda=*/0.5, block,
            /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kIgnoreValid),
        ChannelSink(
            "in_out_data", "in_out_valid", "in_out_ready", 1.0, block,
            /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kIgnoreValid),
    };

    XLS_ASSERT_OK_AND_ASSIGN(
        BlockIOResultsAsUint64 results,
        InterpretChannelizedSequentialBlockWithUint64(
            block, absl::MakeSpan(sources), absl::MakeSpan(sinks), inputs,
            options.reset(), seed));
    EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
                IsOkAndHolds(ElementsAre(0, 10, 20, 30)));
    EXPECT_THAT(sinks.at(1).GetOutputSequenceAsUint64(),
                IsOkAndHolds(ElementsAre(10, 20, 30)));
  }
}

TEST_F(ProcConversionTestFixture, SimpleProcRandomScheduler) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in,
      package.CreateStreamingChannel("in", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));

  TokenlessProcBuilder pb(TestName(), "tkn", &package);
  BValue recv = pb.Receive(in);
  pb.Send(out, pb.Not(pb.Not(pb.Not(pb.Not(recv)))));
  XLS_ASSERT_OK(pb.Build({}).status());

  for (int32_t i = 0; i < 100; ++i) {
    int32_t seed = 100000 + 5000 * i;

    CodegenOptions options;
    options.flop_inputs(false).flop_outputs(false).clock_name("clk");
    options.valid_control("input_valid", "output_valid");
    options.reset("rst", false, false, true);
    options.streaming_channel_data_suffix("_data");
    options.streaming_channel_valid_suffix("_valid");
    options.streaming_channel_ready_suffix("_ready");
    options.module_name(absl::StrFormat("pipelined_proc-%d", i));

    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(&package));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc(TestName()));

    XLS_ASSERT_OK_AND_ASSIGN(
        Block * block,
        ConvertToBlock(proc, options,
                       SchedulingOptions(SchedulingStrategy::RANDOM)
                           .pipeline_stages(20)
                           .seed(seed)));
    XLS_VLOG_LINES(2, block->DumpIr());

    int64_t input_count = 40;
    int64_t simulation_cycle_count = 200;

    std::vector<absl::flat_hash_map<std::string, uint64_t>>
        non_streaming_inputs(simulation_cycle_count, {{"rst", 0}});

    std::vector<uint64_t> in_values(input_count);
    std::iota(in_values.begin(), in_values.end(), 0);

    std::vector<ChannelSource> sources{
        ChannelSource("in_data", "in_valid", "in_ready", 0.5, block),
    };
    XLS_ASSERT_OK(sources.at(0).SetDataSequence(in_values));

    std::vector<ChannelSink> sinks{
        ChannelSink("out_data", "out_valid", "out_ready", 0.5, block),
    };

    XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 io_results,
                             InterpretChannelizedSequentialBlockWithUint64(
                                 block, absl::MakeSpan(sources),
                                 absl::MakeSpan(sinks), non_streaming_inputs));

    std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
        io_results.inputs;
    std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
        io_results.outputs;

    // Add a cycle count for easier comparison with simulation results.
    XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1,
                                                  "cycle", 0, outputs));

    XLS_ASSERT_OK(VLogTestPipelinedIO(
        std::vector<SignalSpec>{
            {"cycle", SignalType::kOutput},
            {"rst", SignalType::kInput, /*active_low_reset=*/false},
            {"in_data", SignalType::kInput},
            {"in_valid", SignalType::kInput},
            {"in_ready", SignalType::kOutput},
            {"out_data", SignalType::kOutput},
            {"out_valid", SignalType::kOutput},
            {"out_ready", SignalType::kInput}},
        /*column_width=*/10, inputs, outputs));

    EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
                IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                         22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                         32, 33, 34, 35, 36, 37, 38, 39)));
  }
}

TEST_F(ProcConversionTestFixture, AddRandomScheduler) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_a,
      package.CreateStreamingChannel("in_a", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_b,
      package.CreateStreamingChannel("in_b", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out,
      package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));

  TokenlessProcBuilder pb(TestName(), "tkn", &package);
  BValue a = pb.Receive(in_a);
  BValue b = pb.Receive(in_b);
  pb.Send(out, pb.Not(pb.Not(pb.Not(pb.Not(pb.Add(a, b))))));
  XLS_ASSERT_OK(pb.Build({}).status());

  for (int32_t i = 0; i < 100; ++i) {
    int32_t seed = 100000 + 5000 * i;

    CodegenOptions options;
    options.flop_inputs(false).flop_outputs(false).clock_name("clk");
    options.valid_control("input_valid", "output_valid");
    options.reset("rst", false, false, true);
    options.streaming_channel_data_suffix("_data");
    options.streaming_channel_valid_suffix("_valid");
    options.streaming_channel_ready_suffix("_ready");
    options.module_name(absl::StrFormat("pipelined_proc-%d", i));

    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(&package));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc(TestName()));

    XLS_ASSERT_OK_AND_ASSIGN(
        Block * block,
        ConvertToBlock(proc, options,
                       SchedulingOptions(SchedulingStrategy::RANDOM)
                           .pipeline_stages(20)
                           .seed(seed)));
    XLS_VLOG_LINES(2, block->DumpIr());

    int64_t input_count = 40;
    int64_t simulation_cycle_count = 200;

    std::vector<absl::flat_hash_map<std::string, uint64_t>>
        non_streaming_inputs(simulation_cycle_count, {{"rst", 0}});

    std::vector<uint64_t> in_values(input_count);
    std::iota(in_values.begin(), in_values.end(), 0);

    std::vector<ChannelSource> sources{
        ChannelSource("in_a_data", "in_a_valid", "in_a_ready", 0.5, block),
        ChannelSource("in_b_data", "in_b_valid", "in_b_ready", 0.5, block),
    };
    XLS_ASSERT_OK(sources.at(0).SetDataSequence(in_values));
    XLS_ASSERT_OK(sources.at(1).SetDataSequence(in_values));

    std::vector<ChannelSink> sinks{
        ChannelSink("out_data", "out_valid", "out_ready", 0.5, block),
    };

    XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 io_results,
                             InterpretChannelizedSequentialBlockWithUint64(
                                 block, absl::MakeSpan(sources),
                                 absl::MakeSpan(sinks), non_streaming_inputs));

    std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
        io_results.inputs;
    std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
        io_results.outputs;

    // Add a cycle count for easier comparison with simulation results.
    XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1,
                                                  "cycle", 0, outputs));

    XLS_ASSERT_OK(VLogTestPipelinedIO(
        std::vector<SignalSpec>{
            {"cycle", SignalType::kOutput},
            {"rst", SignalType::kInput, /*active_low_reset=*/false},
            {"in_a_data", SignalType::kInput},
            {"in_a_valid", SignalType::kInput},
            {"in_a_ready", SignalType::kOutput},
            {"in_b_data", SignalType::kInput},
            {"in_b_valid", SignalType::kInput},
            {"in_b_ready", SignalType::kOutput},
            {"out_data", SignalType::kOutput},
            {"out_valid", SignalType::kOutput},
            {"out_ready", SignalType::kInput}},
        /*column_width=*/10, inputs, outputs));

    EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
                IsOkAndHolds(ElementsAre(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20,
                                         22, 24, 26, 28, 30, 32, 34, 36, 38, 40,
                                         42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
                                         62, 64, 66, 68, 70, 72, 74, 76, 78)));
  }
}

TEST_F(ProcConversionTestFixture, TwoReceivesTwoSendsRandomScheduler) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_a,
      package.CreateStreamingChannel("in_a", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_b,
      package.CreateStreamingChannel("in_b", ChannelOps::kReceiveOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_a,
      package.CreateStreamingChannel("out_a", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_b,
      package.CreateStreamingChannel("out_b", ChannelOps::kSendOnly, u32, {},
                                     std::nullopt, FlowControl::kReadyValid));

  TokenlessProcBuilder pb(TestName(), "tkn", &package);
  pb.Send(out_a, pb.Not(pb.Not(pb.Not(pb.Not(pb.Receive(in_a))))));
  pb.Send(out_b, pb.Not(pb.Not(pb.Not(pb.Not(pb.Receive(in_b))))));
  XLS_ASSERT_OK(pb.Build({}).status());

  for (int32_t i = 0; i < 100; ++i) {
    int32_t seed = 100000 + 5000 * i;

    CodegenOptions options;
    options.flop_inputs(false).flop_outputs(false).clock_name("clk");
    options.valid_control("input_valid", "output_valid");
    options.reset("rst", false, false, true);
    options.streaming_channel_data_suffix("_data");
    options.streaming_channel_valid_suffix("_valid");
    options.streaming_channel_ready_suffix("_ready");
    options.module_name(absl::StrFormat("pipelined_proc-%d", i));

    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(&package));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc(TestName()));

    XLS_ASSERT_OK_AND_ASSIGN(
        Block * block,
        ConvertToBlock(proc, options,
                       SchedulingOptions(SchedulingStrategy::RANDOM)
                           .pipeline_stages(20)
                           .seed(seed)
                           // The random scheduler doesn't support constraints.
                           .clear_constraints()));
    XLS_VLOG_LINES(2, block->DumpIr());

    int64_t input_count = 40;
    int64_t simulation_cycle_count = 200;

    std::vector<absl::flat_hash_map<std::string, uint64_t>>
        non_streaming_inputs(simulation_cycle_count, {{"rst", 0}});

    std::vector<uint64_t> in_values(input_count);
    std::iota(in_values.begin(), in_values.end(), 0);

    std::vector<ChannelSource> sources{
        ChannelSource("in_a_data", "in_a_valid", "in_a_ready", 0.5, block),
        ChannelSource("in_b_data", "in_b_valid", "in_b_ready", 0.5, block),
    };
    XLS_ASSERT_OK(sources.at(0).SetDataSequence(in_values));
    XLS_ASSERT_OK(sources.at(1).SetDataSequence(in_values));

    std::vector<ChannelSink> sinks{
        ChannelSink("out_a_data", "out_a_valid", "out_a_ready", 0.5, block),
        ChannelSink("out_b_data", "out_b_valid", "out_b_ready", 0.5, block),
    };

    XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 io_results,
                             InterpretChannelizedSequentialBlockWithUint64(
                                 block, absl::MakeSpan(sources),
                                 absl::MakeSpan(sinks), non_streaming_inputs));

    std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
        io_results.inputs;
    std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
        io_results.outputs;

    // Add a cycle count for easier comparison with simulation results.
    XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1,
                                                  "cycle", 0, outputs));

    XLS_ASSERT_OK(VLogTestPipelinedIO(
        std::vector<SignalSpec>{
            {"cycle", SignalType::kOutput},
            {"rst", SignalType::kInput, /*active_low_reset=*/false},
            {"in_a_data", SignalType::kInput},
            {"in_a_valid", SignalType::kInput},
            {"in_a_ready", SignalType::kOutput},
            {"in_b_data", SignalType::kInput},
            {"in_b_valid", SignalType::kInput},
            {"in_b_ready", SignalType::kOutput},
            {"out_a_data", SignalType::kOutput},
            {"out_a_valid", SignalType::kOutput},
            {"out_a_ready", SignalType::kInput},
            {"out_b_data", SignalType::kOutput},
            {"out_b_valid", SignalType::kOutput},
            {"out_b_ready", SignalType::kInput}},
        /*column_width=*/10, inputs, outputs));

    EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
                IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                         22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                         32, 33, 34, 35, 36, 37, 38, 39)));
    EXPECT_THAT(sinks.at(1).GetOutputSequenceAsUint64(),
                IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                         12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                         22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                         32, 33, 34, 35, 36, 37, 38, 39)));
  }
}

// Fixture used to test non-blocking receives.
class NonblockingReceivesProcTest : public ProcConversionTestFixture {
 protected:
  absl::StatusOr<std::unique_ptr<Package>> BuildBlockInPackage(
      int64_t stage_count, const CodegenOptions& options) override {
    auto package_ptr = std::make_unique<Package>(TestName());
    Package& package = *package_ptr;

    Type* u32 = package.GetBitsType(32);
    XLS_ASSIGN_OR_RETURN(
        Channel * in0,
        package.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * in1,
        package.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * in2,
        package.CreateSingleValueChannel("in2", ChannelOps::kReceiveOnly, u32));
    XLS_ASSIGN_OR_RETURN(
        Channel * out0,
        package.CreateStreamingChannel("out", ChannelOps::kSendOnly, u32));

    ProcBuilder pb(TestName(), &package);
    BValue tok = pb.Literal(Value::Token());

    BValue in0_data_and_valid = pb.ReceiveNonBlocking(in0, tok);
    BValue in1_data_and_valid = pb.ReceiveNonBlocking(in1, tok);
    BValue in2_data_and_valid = pb.ReceiveNonBlocking(in2, tok);

    BValue sum = pb.Literal(UBits(0, 32));

    BValue in0_tok = pb.TupleIndex(in0_data_and_valid, 0);
    BValue in0_data = pb.TupleIndex(in0_data_and_valid, 1);
    BValue in0_valid = pb.TupleIndex(in0_data_and_valid, 2);
    BValue add_sum_in0 = pb.Add(sum, in0_data);
    BValue sum0 = pb.Select(in0_valid, {sum, add_sum_in0});

    BValue in1_tok = pb.TupleIndex(in1_data_and_valid, 0);
    BValue in1_data = pb.TupleIndex(in1_data_and_valid, 1);
    BValue in1_valid = pb.TupleIndex(in1_data_and_valid, 2);
    BValue add_sum0_in1 = pb.Add(sum0, in1_data);
    BValue sum1 = pb.Select(in1_valid, {sum0, add_sum0_in1});

    BValue in2_tok = pb.TupleIndex(in2_data_and_valid, 0);
    BValue in2_data = pb.TupleIndex(in2_data_and_valid, 1);
    BValue in2_valid = pb.TupleIndex(in2_data_and_valid, 2);
    BValue add_sum1_in2 = pb.Add(sum1, in2_data);
    BValue sum2 = pb.Select(in2_valid, {sum1, add_sum1_in2});

    BValue after_in_tok = pb.AfterAll({in0_tok, in1_tok, in2_tok});
    pb.Send(out0, after_in_tok, sum2);

    XLS_ASSIGN_OR_RETURN(Proc * proc, pb.Build());

    VLOG(2) << "Non-blocking proc";
    XLS_VLOG_LINES(2, proc->DumpIr());

    CodegenOptions codegen_options = options;
    codegen_options.module_name(kBlockName);

    XLS_RET_CHECK_OK(
        ConvertToBlock(proc, codegen_options,
                       SchedulingOptions()
                           .pipeline_stages(stage_count)
                           .add_constraint(RecvsFirstSendsLastConstraint())));

    return package_ptr;
  }
};

// Fixture to sweep NonblockingReceivesProcTest
//
// Sweep parameters are (stage_count, flop_inputs, flop_outputs,
// flop_output_kind).
class NonblockingReceivesProcTestSweepFixture
    : public NonblockingReceivesProcTest,
      public testing::WithParamInterface<
          std::tuple<int64_t, bool, bool, CodegenOptions::IOKind,
                     CodegenOptions::IOKind>> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = std::get<0>(info.param);
    bool flop_inputs = std::get<1>(info.param);
    bool flop_outputs = std::get<2>(info.param);
    CodegenOptions::IOKind flop_inputs_kind = std::get<3>(info.param);
    CodegenOptions::IOKind flop_outputs_kind = std::get<4>(info.param);

    return absl::StrFormat(
        "stage_count_%d_flop_inputs_%d_flop_outputs_%d_"
        "flop_inputs_kind_%s_flop_outputs_kind_%s",
        stage_count, flop_inputs, flop_outputs,
        CodegenOptions::IOKindToString(flop_inputs_kind),
        CodegenOptions::IOKindToString(flop_outputs_kind));
  }
};

TEST_P(NonblockingReceivesProcTestSweepFixture, RandomInput) {
  int64_t stage_count = std::get<0>(GetParam());
  bool flop_inputs = std::get<1>(GetParam());
  bool flop_outputs = std::get<2>(GetParam());
  CodegenOptions::IOKind flop_inputs_kind = std::get<3>(GetParam());
  CodegenOptions::IOKind flop_outputs_kind = std::get<4>(GetParam());
  bool add_idle_output = true;
  bool active_low_reset = false;

  CodegenOptions options;
  options.flop_inputs(flop_inputs).flop_outputs(flop_outputs).clock_name("clk");
  options.flop_inputs_kind(flop_inputs_kind);
  options.flop_outputs_kind(flop_outputs_kind);
  options.add_idle_output(add_idle_output);
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, /*active_low=*/active_low_reset, false);

  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Package> package,
      BuildBlockInPackage(/*stage_count=*/stage_count, options));

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, package->GetBlock(kBlockName));

  VLOG(2) << "Nonblocking receives pipelined block";
  XLS_VLOG_LINES(2, block->DumpIr());

  // The input stimulus to this test are
  //  1. 10 cycles of reset
  //  2a. Randomly varying in0_vld, in1_vld
  //  2b. Constant out_rdy
  //  2c. Constant in2 data
  //  3. in_vld = 0 and out_rdy = 1 for 10 cycles to drain the pipeline
  int64_t simulation_cycle_count = 10000;
  int64_t max_random_cycle = simulation_cycle_count - 10 - 1;
  uint64_t in2_val = 77;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{"rst", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(10, simulation_cycle_count - 1,
                                     {{"rst", 0}}, inputs));

  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in0", 1, inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, simulation_cycle_count - 1,
                                                "in1", 1, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, simulation_cycle_count - 1,
                                     {{"in2", in2_val}}, inputs));

  std::minstd_rand rng_engine;
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in0_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetRandomSignalOverCycles(0, max_random_cycle, "in1_vld", 0, 1,
                                          rng_engine, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(max_random_cycle + 1,
                                     simulation_cycle_count - 1,
                                     {{"in0_vld", 0}, {"in1_vld", 0}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, simulation_cycle_count - 1,
                                     {{"out_rdy", 1}}, inputs));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;
  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in0", SignalType::kInput},
                              {"in0_vld", SignalType::kInput},
                              {"in0_rdy", SignalType::kOutput},
                              {"in1", SignalType::kInput},
                              {"in1_vld", SignalType::kInput},
                              {"in1_rdy", SignalType::kOutput},
                              {"in2", SignalType::kInput},
                              {"out", SignalType::kOutput},
                              {"out_vld", SignalType::kOutput},
                              {"out_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check the following property
  // 1. The sequence of inputs where (in_vld && in_rdy && !rst) is true
  //    is strictly monotone increasing with no duplicates.
  // 2. The sequence of outputs where out_vld && out_rdy is true
  //    is strictly monotone increasing with no duplicates.
  // 3. Both sequences in #1 and #2 are identical.
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input0_sequence,
      GetChannelSequenceFromIO({"in0", SignalType::kInput},
                               {"in0_vld", SignalType::kInput},
                               {"in0_rdy", SignalType::kOutput},
                               {"rst", SignalType::kInput}, inputs, outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> input1_sequence,
      GetChannelSequenceFromIO({"in1", SignalType::kInput},
                               {"in1_vld", SignalType::kInput},
                               {"in1_rdy", SignalType::kOutput},
                               {"rst", SignalType::kInput}, inputs, outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<CycleAndValue> output_sequence,
      GetChannelSequenceFromIO({"out", SignalType::kOutput},
                               {"out_vld", SignalType::kOutput},
                               {"out_rdy", SignalType::kInput},
                               {"rst", SignalType::kInput}, inputs, outputs));

  // Because things are non-blocking there should be an output value every cycle
  // except for the reset time and pipeline fill time.
  int64_t pipe_latency = stage_count - 1;

  // If we are flopping the input (with either flop or skid buffer), then the
  // input has a once cycle delay before arriving at the pipeline.  This results
  // in an extra output. So flopping input does not increase the time it takes
  // for a valid output to appear.
  if (flop_outputs) {
    ++pipe_latency;
  }
  EXPECT_EQ(output_sequence.size(), simulation_cycle_count - pipe_latency - 10);

  int64_t input0_index = 0;
  int64_t input1_index = 0;
  int64_t output_index = 0;

  if (flop_inputs) {
    EXPECT_EQ(output_sequence.at(0).value, in2_val);
    ++output_index;
  }

  for (int64_t cycle = 10; cycle < simulation_cycle_count; ++cycle) {
    uint64_t in0_val = 0;
    uint64_t in1_val = 0;

    if (input0_index < input0_sequence.size() &&
        input0_sequence[input0_index].cycle == cycle) {
      in0_val = input0_sequence[input0_index].value;
      ++input0_index;
    }

    if (input1_index < input1_sequence.size() &&
        input1_sequence[input1_index].cycle == cycle) {
      in1_val = input1_sequence[input1_index].value;
      ++input1_index;
    }

    uint64_t expected_out_val = in0_val + in1_val + in2_val;
    if (output_index < output_sequence.size()) {
      uint64_t out_val = output_sequence[output_index].value;

      EXPECT_EQ(expected_out_val, out_val) << absl::StreamFormat(
          "Output cycle %d from input cycle %d expected %d+%d+%d=%d, got %d",
          output_sequence[output_index].cycle, cycle, in0_val, in1_val, in2_val,
          out_val, expected_out_val);
      ++output_index;
    }
  }
}

class ProcWithStateTest : public BlockConversionTest {
 public:
  void TestBlockWithSchedule(const xls::SchedulingOptions& scheduling_options) {
    const std::string ir_text = R"(package my_package

  chan a_in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
  chan a_out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)
  chan b_in(bits[32], id=2, kind=streaming, ops=receive_only, flow_control=ready_valid)
  chan b_out(bits[32], id=3, kind=streaming, ops=send_only, flow_control=ready_valid)
  chan c_in(bits[32], id=4, kind=streaming, ops=receive_only, flow_control=ready_valid)
  chan c_out(bits[32], id=5, kind=streaming, ops=send_only, flow_control=ready_valid)

  top proc test_proc(st_0: bits[32], st_1: bits[32], st_2: bits[32], init={3, 5, 9}) {
    tkn: token = literal(value=token)
    receive.107: (token, bits[32]) = receive(tkn, channel=a_in, id=107)
    receive.108: (token, bits[32]) = receive(tkn, channel=b_in, id=108)
    receive.109: (token, bits[32]) = receive(tkn, channel=c_in, id=109)
    tuple_index.34: token = tuple_index(receive.107, index=0, id=34)
    send.110: token = send(tkn, st_0, channel=a_out, id=110)
    tuple_index.43: token = tuple_index(receive.108, index=0, id=43)
    send.111: token = send(tkn, st_1, channel=b_out, id=111)
    tuple_index.52: token = tuple_index(receive.109, index=0, id=52)
    send.112: token = send(tkn, st_2, channel=c_out, id=112)
    tuple_index.35: bits[32] = tuple_index(receive.107, index=1, id=35)
    tuple_index.44: bits[32] = tuple_index(receive.108, index=1, id=44)
    tuple_index.53: bits[32] = tuple_index(receive.109, index=1, id=53)
    after_all.59: token = after_all(tuple_index.34, send.110, tuple_index.43, send.111, tuple_index.52, send.112, id=59)
    add.100: bits[32] = add(st_0, tuple_index.35, id=100)
    add.101: bits[32] = add(st_1, tuple_index.44, id=101)
    add.102: bits[32] = add(st_2, tuple_index.53, id=102)
    next_st_0: () = next_value(state_element=st_0, value=add.100)
    next_st_1: () = next_value(state_element=st_1, value=add.101)
    next_st_2: () = next_value(state_element=st_2, value=add.102)
  }
  )";
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                             Parser::ParsePackage(ir_text));

    XLS_ASSERT_OK_AND_ASSIGN(xls::Proc * proc, package->GetProc("test_proc"));

    CodegenOptions options;
    options.module_name(TestName());
    options.flop_inputs(true).flop_outputs(true).clock_name("clk");
    options.valid_control("input_valid", "output_valid");
    options.reset("rst", false, false, false);

    XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                             ConvertToBlock(proc, options, scheduling_options));

    const double io_probability = 0.5;
    const uint64_t run_cycles = 128;

    std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs = {
        {{"rst", 1}}};
    for (uint64_t c = 0; c < run_cycles; ++c) {
      inputs.push_back({{"rst", 0}});
    }

    std::vector<ChannelSource> sources{
        ChannelSource("a_in", "a_in_vld", "a_in_rdy", io_probability, block),
        ChannelSource("b_in", "b_in_vld", "b_in_rdy", io_probability, block),
        ChannelSource("c_in", "c_in_vld", "c_in_rdy", io_probability, block),
    };

    XLS_ASSERT_OK(sources.at(0).SetDataSequence(
        {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120}));
    XLS_ASSERT_OK(sources.at(1).SetDataSequence(
        {11, 21, 31, 41, 51, 61, 71, 81, 91, 101, 111, 121}));
    XLS_ASSERT_OK(sources.at(2).SetDataSequence(
        {50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300, 325}));

    std::vector<ChannelSink> sinks{
        ChannelSink("a_out", "a_out_vld", "a_out_rdy", io_probability, block),
        ChannelSink("b_out", "b_out_vld", "b_out_rdy", io_probability, block),
        ChannelSink("c_out", "c_out_vld", "c_out_rdy", io_probability, block),
    };

    XLS_ASSERT_OK_AND_ASSIGN(
        BlockIOResultsAsUint64 results,
        InterpretChannelizedSequentialBlockWithUint64(
            block, absl::MakeSpan(sources), absl::MakeSpan(sinks), inputs,
            options.reset()));
    EXPECT_THAT(
        sinks.at(0).GetOutputSequenceAsUint64(),
        IsOkAndHolds(IsPrefixOf<uint64_t>(std::vector<uint64_t>{
            3, 13, 33, 63, 103, 153, 213, 283, 363, 453, 553, 663, 783})));
    EXPECT_THAT(
        sinks.at(1).GetOutputSequenceAsUint64(),
        IsOkAndHolds(IsPrefixOf<uint64_t>(std::vector<uint64_t>{
            5, 16, 37, 68, 109, 160, 221, 292, 373, 464, 565, 676, 797})));
    EXPECT_THAT(sinks.at(2).GetOutputSequenceAsUint64(),
                IsOkAndHolds(IsPrefixOf<uint64_t>(
                    std::vector<uint64_t>{9, 59, 134, 234, 359, 509, 684, 884,
                                          1109, 1359, 1634, 1934, 2259})));
  }
};

TEST_F(ProcWithStateTest, ProcWithStateSingleCycle) {
  xls::SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(1);

  TestBlockWithSchedule(scheduling_options);
}

TEST_F(ProcWithStateTest, ProcWithStateBackedgesIn2Stages) {
  xls::SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(2);

  scheduling_options.add_constraint(xls::IOConstraint(
      "a_in", xls::IODirection::kReceive, "b_in", xls::IODirection::kReceive,
      /*minimum_latency=*/1, /* maximum_latency=*/1));

  TestBlockWithSchedule(scheduling_options);
}

TEST_F(ProcWithStateTest, ProcWithStateBackedgesIn3Stages) {
  xls::SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(3);

  scheduling_options.add_constraint(xls::IOConstraint(
      "a_in", xls::IODirection::kReceive, "b_in", xls::IODirection::kReceive,
      /*minimum_latency=*/1, /* maximum_latency=*/1));
  scheduling_options.add_constraint(xls::IOConstraint(
      "b_in", xls::IODirection::kReceive, "c_in", xls::IODirection::kReceive,
      /*minimum_latency=*/1, /* maximum_latency=*/1));

  TestBlockWithSchedule(scheduling_options);
}

TEST_F(ProcWithStateTest, ProcWithStateBackedgesIn3StagesWithExtra) {
  xls::SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(4);

  scheduling_options.add_constraint(xls::IOConstraint(
      "a_in", xls::IODirection::kReceive, "b_in", xls::IODirection::kReceive,
      /*minimum_latency=*/1, /* maximum_latency=*/1));
  scheduling_options.add_constraint(xls::IOConstraint(
      "b_in", xls::IODirection::kReceive, "c_in", xls::IODirection::kReceive,
      /*minimum_latency=*/1, /* maximum_latency=*/1));

  TestBlockWithSchedule(scheduling_options);
}

INSTANTIATE_TEST_SUITE_P(
    NonblockingReceivesProcTestSweep, NonblockingReceivesProcTestSweepFixture,
    testing::Combine(testing::Values(1, 2, 3), testing::Values(false, true),
                     testing::Values(false, true),
                     testing::Values(CodegenOptions::IOKind::kFlop,
                                     CodegenOptions::IOKind::kSkidBuffer),
                     testing::Values(CodegenOptions::IOKind::kFlop,
                                     CodegenOptions::IOKind::kSkidBuffer)),
    NonblockingReceivesProcTestSweepFixture::PrintToStringParamName);

TEST_F(ProcConversionTestFixture, RecvDataFeedingSendPredicate) {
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

  XLS_ASSERT_OK(pb.Build({}).status());

  for (int32_t i = 0; i < 100; ++i) {
    int32_t seed = 100000 + 5000 * i;

    CodegenOptions options;
    options.flop_inputs(false).flop_outputs(false).clock_name("clk");
    options.valid_control("input_valid", "output_valid");
    options.reset("rst", false, false, true);
    options.streaming_channel_data_suffix("_data");
    options.streaming_channel_valid_suffix("_valid");
    options.streaming_channel_ready_suffix("_ready");
    options.module_name(absl::StrFormat("pipelined_proc-%d", i));

    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                             ClonePackage(&package));
    XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetProc(TestName()));

    XLS_ASSERT_OK_AND_ASSIGN(
        Block * block,
        ConvertToBlock(proc, options,
                       SchedulingOptions().pipeline_stages(1).seed(seed)));
    XLS_VLOG_LINES(2, block->DumpIr());

    int64_t input_count = 80;
    int64_t simulation_cycle_count = 500;

    std::vector<absl::flat_hash_map<std::string, uint64_t>>
        non_streaming_inputs(simulation_cycle_count, {{"rst", 0}});

    std::vector<uint64_t> in_values(input_count);
    std::vector<uint64_t> sequence_values(input_count / 2);

    std::iota(sequence_values.begin(), sequence_values.end(), 0);
    std::copy(sequence_values.begin(), sequence_values.end(),
              in_values.begin());
    std::reverse_copy(sequence_values.begin(), sequence_values.end(),
                      in_values.begin() + sequence_values.size());

    std::vector<ChannelSource> sources{
        ChannelSource("in_data", "in_valid", "in_ready", 0.25, block),
    };
    XLS_ASSERT_OK(sources.at(0).SetDataSequence(in_values));

    std::vector<ChannelSink> sinks{
        ChannelSink("out0_data", "out0_valid", "out0_ready", 1, block),
        ChannelSink("out1_data", "out1_valid", "out1_ready", 0.5, block),
    };

    XLS_ASSERT_OK_AND_ASSIGN(
        BlockIOResultsAsUint64 io_results,
        InterpretChannelizedSequentialBlockWithUint64(
            block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
            non_streaming_inputs, std::nullopt, seed));

    std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
        io_results.inputs;
    std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
        io_results.outputs;

    // Add a cycle count for easier comparison with simulation results.
    XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1,
                                                  "cycle", 0, outputs));

    XLS_ASSERT_OK(VLogTestPipelinedIO(
        std::vector<SignalSpec>{
            {"cycle", SignalType::kOutput},
            {"rst", SignalType::kInput, /*active_low_reset=*/false},
            {"in_data", SignalType::kInput},
            {"in_valid", SignalType::kInput},
            {"in_ready", SignalType::kOutput},
            {"out0_data", SignalType::kOutput},
            {"out0_valid", SignalType::kOutput},
            {"out0_ready", SignalType::kInput},
            {"out1_data", SignalType::kOutput},
            {"out1_valid", SignalType::kOutput},
            {"out1_ready", SignalType::kInput}},
        /*column_width=*/10, inputs, outputs));

    EXPECT_THAT(
        sinks.at(0).GetOutputSequenceAsUint64(),
        IsOkAndHolds(ElementsAre(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                                 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 24,
                                 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12,
                                 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)));
    EXPECT_THAT(
        sinks.at(1).GetOutputSequenceAsUint64(),
        IsOkAndHolds(ElementsAre(
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
            33, 34, 35, 36, 37, 38, 39, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30,
            29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16)));
  }
}

TEST_F(ProcConversionTestFixture, SingleLoopbackChannel) {
  constexpr std::string_view ir_text = R"(package test
chan loopback(bits[32], id=0, kind=streaming, ops=send_receive, flow_control=ready_valid, fifo_depth=1, register_pop_outputs=true, register_push_outputs=true)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc loopback_proc(tkn: token, st: bits[32], init={token, 1}) {
  lit1: bits[32] = literal(value=1)
  not_first_cycle: bits[1] = ne(st, lit1)
  loopback_recv: (token, bits[32]) = receive(tkn, predicate=not_first_cycle, channel=loopback)
  loopback_tkn: token = tuple_index(loopback_recv, index=0)
  loopback_data: bits[32] = tuple_index(loopback_recv, index=1)
  sum: bits[32] = add(loopback_data, st)
  out_send: token = send(loopback_tkn, sum, channel=out)
  loopback_send: token = send(out_send, sum, channel=loopback)
  next_st: () = next_value(state_element=st, value=sum)
  next_tkn: () = next_value(state_element=tkn, value=loopback_send)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("loopback_proc"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("loopback_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(block->GetInstantiations(),
              UnorderedElementsAre(m::Instantiation(HasSubstr("loopback"),
                                                    InstantiationKind::kFifo)));
  // TODO(google/xls#1158): add functional test when we have a block IR FIFO
  // model to evaluate the block with.
}

TEST_F(ProcConversionTestFixture, MultipleLoopbackChannel) {
  constexpr std::string_view ir_text = R"(package test
chan loopback0(bits[32], id=0, kind=streaming, ops=send_receive, flow_control=ready_valid, fifo_depth=1, register_push_outputs=true, register_pop_outputs=true)
chan loopback1(bits[32], id=1, kind=streaming, ops=send_receive, flow_control=ready_valid, fifo_depth=1, register_push_outputs=true, register_pop_outputs=true)
chan out(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid)

proc loopback_proc(tkn: token, st: bits[32], init={token, 1}) {
  lit1: bits[32] = literal(value=1)
  not_first_cycle: bits[1] = ne(st, lit1)
  loopback0_recv: (token, bits[32]) = receive(tkn, predicate=not_first_cycle, channel=loopback0)
  loopback0_tkn: token = tuple_index(loopback0_recv, index=0)
  loopback0_data: bits[32] = tuple_index(loopback0_recv, index=1)
  loopback1_recv: (token, bits[32]) = receive(tkn, predicate=not_first_cycle, channel=loopback1)
  loopback1_tkn: token = tuple_index(loopback1_recv, index=0)
  loopback1_data: bits[32] = tuple_index(loopback1_recv, index=1)
  sum: bits[32] = add(loopback0_data, loopback1_data)
  loopback_tkn: token = after_all(loopback0_tkn, loopback1_tkn)
  out_send: token = send(loopback_tkn, sum, channel=out)
  loopback0_send: token = send(out_send, sum, channel=loopback0)
  loopback1_send: token = send(out_send, sum, channel=loopback1)
  loopback_send: token = after_all(loopback0_send, loopback1_send)
  next_st: () = next_value(state_element=st, value=sum)
  next_tkn: () = next_value(state_element=tkn, value=loopback_send)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("loopback_proc"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("loopback_proc");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(3)));

  EXPECT_THAT(
      block->GetInstantiations(),
      UnorderedElementsAre(
          m::Instantiation(HasSubstr("loopback0"), InstantiationKind::kFifo),
          m::Instantiation(HasSubstr("loopback1"), InstantiationKind::kFifo)));
  // TODO(google/xls#1158): add functional test when we have a block IR FIFO
  // model to evaluate the block with.
}

TEST_F(ProcConversionTestFixture, ProcIdleWithoutInputChannels) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc proc_ut(tkn: token, st: bits[32], init={token, 0}) {
  lit1: bits[32] = literal(value=1)
  next_state: bits[32] = add(st, lit1)
  send.1: token = send(tkn, st, channel=out, id=1)
  next_st: () = next_value(state_element=st, value=next_state)
  next_tkn: () = next_value(state_element=tkn, value=send.1)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("proc_ut"));

  Node* next_state_node = FindNode("next_state", proc);
  Node* send_node = FindNode("send.1", proc);

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.add_idle_output(true);
  options.module_name("proc_ut");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          proc, options,
          SchedulingOptions()
              .pipeline_stages(2)
              .add_constraint(NodeInCycleConstraint(next_state_node, 0))
              .add_constraint(NodeInCycleConstraint(send_node, 1))));

  std::vector<ChannelSource> sources{};
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kAttendValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> non_streaming_inputs(
      25, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{reset_name, reset_active}},
                                     non_streaming_inputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
          non_streaming_inputs, options.reset()));

  std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
      results.inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
      results.outputs;

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"idle", SignalType::kOutput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  // Check that idle is false, even during reset.
  for (int64_t i = 0; i < outputs.size(); ++i) {
    if (i < 10) {
      EXPECT_EQ(inputs[i]["rst"], 1)
          << absl::StrFormat("Cycle %d, expected rst==1", i);
    } else {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
    }

    EXPECT_EQ(outputs[i]["idle"], 0)
        << absl::StrFormat("Cycle %d, expected idle==0", i);
  }
}

TEST_F(ProcConversionTestFixture, ProcIdleWithStageZeroRecvIfs) {
  const std::string ir_text = R"(package test
chan in(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc proc_ut(st: bits[32], init={0}) {
  tkn: token = literal(value=token)
  lit1: bits[32] = literal(value=1)
  lit5: bits[32] = literal(value=5)
  lit10: bits[32] = literal(value=10)

  st_gt_5: bits[1] = ult(lit5, st)
  st_lt_10: bits[1] = ult(st, lit10)
  recv_pred: bits[1] = and(st_gt_5, st_lt_10)

  recv_plus_token: (token, bits[32]) = receive(tkn, predicate=recv_pred, channel=in)
  recv_token : token = tuple_index(recv_plus_token, index=0)
  in_data : bits[32] = tuple_index(recv_plus_token, index=1)

  recv_plus_one: bits[32] = add(in_data, lit1)
  next_state: bits[32] = add(st, recv_plus_one)

  send_token: token = send(tkn, st, channel=out, id=1)

  next_st: () = next_value(state_element=st, value=next_state)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("proc_ut"));

  Node* next_state_node = FindNode("next_state", proc);
  Node* send_node = FindNode("send_token", proc);

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.add_idle_output(true);
  options.module_name("proc_ut");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(
          proc, options,
          SchedulingOptions()
              .pipeline_stages(2)
              .add_constraint(NodeInCycleConstraint(next_state_node, 0))
              .add_constraint(NodeInCycleConstraint(send_node, 1))));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;

  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 15, {{"rst", 0}, {"in_valid", 0}, {"in_data", 1}, {"out_ready", 1}},
      inputs));

  // Cycle 16: Blocked on input, stage 1 has valid so stil not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      16, 16, {{"rst", 0}, {"in_valid", 0}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 17-18: Blocked on input, stage 1 no longer has valid so idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      17, 18, {{"rst", 0}, {"in_valid", 0}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 19: No longer blocked, so not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      19, 19, {{"rst", 0}, {"in_valid", 1}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 20: Blocked on input, again, but not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"rst", 0}, {"in_valid", 0}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 21, {{"rst", 0}, {"in_valid", 1}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      22, 22, {{"rst", 0}, {"in_valid", 1}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      23, 23, {{"rst", 0}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      24, 24, {{"rst", 0}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));

  XLS_ASSERT_OK_AND_ASSIGN(outputs, InterpretSequentialBlock(block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"idle", SignalType::kOutput},
                              {"in_data", SignalType::kInput},
                              {"in_valid", SignalType::kInput},
                              {"in_ready", SignalType::kOutput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    if (i < 10) {
      EXPECT_EQ(inputs[i]["rst"], 1)
          << absl::StrFormat("Cycle %d, expected rst==1", i);
      EXPECT_EQ(outputs[i]["idle"], 0)
          << absl::StrFormat("Cycle %d, expected idle==1", i);
    } else if (i == 17 || i == 18) {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
      EXPECT_EQ(outputs[i]["idle"], 1)
          << absl::StrFormat("Cycle %d, expected idle==1", i);
    } else {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
      EXPECT_EQ(outputs[i]["idle"], 0)
          << absl::StrFormat("Cycle %d, expected idle==0", i);
    }
  }
}

TEST_F(ProcConversionTestFixture, b315378547) {
  const std::string ir_text = R"(package test

chan out(bits[8], id=0, kind=single_value, ops=send_only)

top proc proc_ut(_ZZN4Test4mainEvE1i__1: bits[8], init={4}) {
  tkn: token = literal(value=token)
  literal.35: bits[8] = literal(value=1, id=35, pos=[(1,2,1)])
  add.37: bits[8] = add(_ZZN4Test4mainEvE1i__1, literal.35, id=37, pos=[(1,10,3)])
  send.41: token = send(tkn, _ZZN4Test4mainEvE1i__1, channel=out, id=41, pos=[(1,9,6)])
  next_st: () = next_value(state_element=_ZZN4Test4mainEvE1i__1, value=add.37)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("proc_ut"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.add_idle_output(true);
  options.module_name("proc_ut");

  XLS_ASSERT_OK(
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(1)));
}

MATCHER_P(RegFoundInBlock, block, "") {
  absl::flat_hash_set<Node*> nodes(block->nodes().begin(),
                                   block->nodes().end());
  absl::Span<Register* const> registers = block->GetRegisters();
  if (absl::c_find(registers, arg.reg) == registers.end()) {
    *result_listener << absl::StreamFormat("reg not in %s", block->name());
    return false;
  }
  if (absl::c_find(nodes, arg.reg_read) == nodes.end()) {
    *result_listener << absl::StreamFormat("reg_read for %s not in %s",
                                           arg.reg->name(), block->name());
    return false;
  }
  if (absl::c_find(nodes, arg.reg_write) == nodes.end()) {
    *result_listener << absl::StreamFormat("reg_write for %s not in %s",
                                           arg.reg->name(), block->name());
    return false;
  }
  return true;
}

MATCHER_P(StateRegFoundInBlock, block, "") {
  absl::flat_hash_set<Node*> nodes(block->nodes().begin(),
                                   block->nodes().end());
  absl::Span<Register* const> registers = block->GetRegisters();
  bool has_reg = (arg.reg != nullptr || arg.reg_read != nullptr ||
                  arg.reg_write != nullptr);
  bool has_reg_full =
      (arg.reg_full != nullptr || arg.reg_full_read != nullptr ||
       arg.reg_full_write != nullptr);
  if (has_reg) {
    if (absl::c_find(registers, arg.reg) == registers.end()) {
      *result_listener << absl::StreamFormat("reg for %s not in %s", arg.name,
                                             block->name());
      return false;
    }
    if (absl::c_find(nodes, arg.reg_read) == nodes.end()) {
      *result_listener << absl::StreamFormat("reg_read for %s not in %s",
                                             arg.name, block->name());
      return false;
    }
    if (absl::c_find(nodes, arg.reg_write) == nodes.end()) {
      *result_listener << absl::StreamFormat("reg_write for %s not in %s",
                                             arg.name, block->name());
      return false;
    }
  }
  if (has_reg_full) {
    if (absl::c_find(registers, arg.reg_full) == registers.end()) {
      *result_listener << absl::StreamFormat("reg_full for %s not in %s",
                                             arg.name, block->name());
      return false;
    }
    if (absl::c_find(nodes, arg.reg_full_read) == nodes.end()) {
      *result_listener << absl::StreamFormat("reg_full_read for %s not in %s",
                                             arg.name, block->name());
      return false;
    }
    if (absl::c_find(nodes, arg.reg_full_write) == nodes.end()) {
      *result_listener << absl::StreamFormat("reg_full_write for %s not in %s",
                                             arg.name, block->name());
      return false;
    }
  }
  return true;
}

TEST_F(BlockConversionTest, NoDanglingPipelinePointers) {
  constexpr std::string_view kIrText = R"(
package subrosa

chan chan_0(bits[3], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

top proc proc_0(param: token, param__1: bits[18], param__2: bits[3], init={token, 0, 0}) {
  literal.4: bits[18] = literal(value=0, id=4)
  eq.5: bits[1] = eq(param__1, literal.4, id=5)
  receive.6: (token, bits[3]) = receive(param, predicate=eq.5, channel=chan_0, id=6)
  tuple_index.9: bits[3] = tuple_index(receive.6, index=1, id=9)
  tuple_index.10: token = tuple_index(receive.6, index=0, id=10)
  sel.11: bits[3] = sel(eq.5, cases=[param__2, tuple_index.9], id=11)
  next_value.12: () = next_value(state_element=param__1, value=literal.4, id=12)
  next_value.13: () = next_value(state_element=param__2, value=sel.11, id=13)
  next_value.14: () = next_value(state_element=param, value=tuple_index.10, id=14)
})";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           xls::Parser::ParsePackage(kIrText));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("proc_0"));

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule schedule,
      RunPipelineSchedule(proc, TestDelayEstimator(),
                          SchedulingOptions().pipeline_stages(2)));

  CodegenOptions options;
  options.reset("rst", false, false, false);

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(schedule, options, proc));
  Block* block = context.top_block();

  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.pipeline_registers,
              Each(Each(RegFoundInBlock(block))));
  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.state_registers,
              Each(Optional(StateRegFoundInBlock(block))));
}

TEST_F(ProcConversionTestFixture, ProcWithConditionalNextValues) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc slow_counter(tkn: token, counter: bits[32], odd_iteration: bits[1], init={token, 0, 0}) {
  lit1: bits[32] = literal(value=1)
  incremented_counter: bits[32] = add(counter, lit1)
  even_iteration: bits[1] = not(odd_iteration)
  send.1: token = send(tkn, counter, channel=out, id=1)
  next_counter_odd: () = next_value(state_element=counter, value=counter, predicate=odd_iteration)
  next_counter_even: () = next_value(state_element=counter, value=incremented_counter, predicate=even_iteration)
  next_value.2: () = next_value(state_element=odd_iteration, value=even_iteration, id=2)
  next_value.3: () = next_value(state_element=tkn, value=send.1, id=3)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("slow_counter"));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("slow_counter");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options, SchedulingOptions().pipeline_stages(1)));

  std::vector<ChannelSource> sources{};
  std::vector<ChannelSink> sinks{
      ChannelSink("out_data", "out_valid", "out_ready", 1.0, block,
                  /*reset_behavior=*/
                  ChannelSink::BehaviorDuringReset::kAttendValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> non_streaming_inputs(
      25, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{reset_name, reset_active}},
                                     non_streaming_inputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
          non_streaming_inputs, options.reset()));

  std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
      results.inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
      results.outputs;

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  EXPECT_THAT(sinks.at(0).GetOutputCycleSequenceAsUint64(),
              IsOkAndHolds(Skipping(10, ElementsAre(0, 1, 1, 2, 2, 3, 3, 4, 4,
                                                    5, 5, 6, 6, 7, 7))));
}

TEST_F(ProcConversionTestFixture, ProcWithDynamicStateFeedback) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc slow_counter(counter: bits[32], odd_iteration: bits[1], init={0, 0}) {
  tkn: token = literal(value=token)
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

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("slow_counter");

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, options,
                     SchedulingOptions()
                         .pipeline_stages(2)
                         .worst_case_throughput(2)
                         .add_constraint(NodeInCycleConstraint(
                             *proc->GetNode("next_counter_odd"), 0))
                         .add_constraint(NodeInCycleConstraint(
                             *proc->GetNode("next_counter_even"), 1))));

  std::vector<ChannelSource> sources{};
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kAttendValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> non_streaming_inputs(
      32, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{reset_name, reset_active}},
                                     non_streaming_inputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
          non_streaming_inputs, options.reset()));

  std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
      results.inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
      results.outputs;

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  EXPECT_THAT(
      sinks.at(0).GetOutputCycleSequenceAsUint64(),
      IsOkAndHolds(Skipping(
          10, ElementsAre(0, std::nullopt, 1, 1, std::nullopt, 2, 2,
                          std::nullopt, 3, 3, std::nullopt, 4, 4, std::nullopt,
                          5, 5, std::nullopt, 6, 6, std::nullopt, 7, 7))));
}

class AddPredicate : public Proc::StateElementTransformer {
 public:
  explicit AddPredicate(Node* predicate) : predicate_(predicate) {}
  ~AddPredicate() override = default;

  absl::StatusOr<std::optional<Node*>> TransformReadPredicate(
      Proc* proc, StateRead* old_state_read) override {
    return predicate_;
  }

 private:
  Node* predicate_;
};

TEST_F(ProcConversionTestFixture, ProcWithDynamicStateReads) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc alternating_counter(counter0: bits[32], counter1: bits[32], index: bits[1], init={0, 5, 0}) {
  tkn: token = literal(value=token)
  lit1: bits[32] = literal(value=1)
  selected_counter: bits[32] = sel(index, cases=[counter0, counter1])
  send.1: token = send(tkn, selected_counter, channel=out)
  incremented_counter: bits[32] = add(selected_counter, lit1)
  index_is_0: bits[1] = not(index)
  index_is_1: bits[1] = identity(index)
  increment_counter0: () = next_value(state_element=counter0, value=incremented_counter, predicate=index_is_0)
  increment_counter1: () = next_value(state_element=counter1, value=incremented_counter, predicate=index_is_1)
  next_index: () = next_value(state_element=index, value=index_is_0)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           package->GetProc("alternating_counter"));
  AddPredicate only_on_0(*proc->GetNode("index_is_0"));
  AddPredicate only_on_1(*proc->GetNode("index_is_1"));
  XLS_ASSERT_OK(
      proc->TransformStateElement(*proc->GetStateElementByName("counter0"),
                                  Value(UBits(0, 32)), only_on_0)
          .status());
  XLS_ASSERT_OK(
      proc->TransformStateElement(*proc->GetStateElementByName("counter1"),
                                  Value(UBits(5, 32)), only_on_1)
          .status());

  ASSERT_THAT(proc->next_values(*proc->GetStateElementByName("counter0")),
              SizeIs(1));
  ASSERT_THAT(proc->next_values(*proc->GetStateElementByName("counter1")),
              SizeIs(1));
  SchedulingOptions scheduling_options =
      SchedulingOptions()
          .pipeline_stages(3)
          .worst_case_throughput(2)
          .add_constraint(
              NodeInCycleConstraint(*proc->GetNode("selected_counter"), 0))
          .add_constraint(NodeInCycleConstraint(
              *proc->next_values(*proc->GetStateElementByName("counter0"))
                   .begin(),
              1))
          .add_constraint(NodeInCycleConstraint(
              *proc->next_values(*proc->GetStateElementByName("counter1"))
                   .begin(),
              1));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("alternating_counter");

  XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                           ConvertToBlock(proc, options, scheduling_options));

  std::vector<ChannelSource> sources{};
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kAttendValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> non_streaming_inputs(
      32, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{reset_name, reset_active}},
                                     non_streaming_inputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
          non_streaming_inputs, options.reset()));

  std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
      results.inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
      results.outputs;

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  EXPECT_THAT(sinks.at(0).GetOutputCycleSequenceAsUint64(),
              IsOkAndHolds(Skipping(
                  10, ElementsAre(0, 5, 1, 6, 2, 7, 3, 8, 4, 9, 5, 10, 6, 11, 7,
                                  12, 8, 13, 9, 14, 10, 15))));
}

TEST_F(ProcConversionTestFixture, ProcWithComplexDynamicStateFeedback) {
  const std::string ir_text = R"(package test
chan out(bits[32], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)

proc alternating_counter(counter0: bits[32], counter1: bits[32], index: bits[1], init={0, 5, 0}) {
  tkn: token = literal(value=token)
  lit1: bits[32] = literal(value=1)
  selected_counter: bits[32] = sel(index, cases=[counter0, counter1])
  send.1: token = send(tkn, selected_counter, channel=out)
  incremented_counter: bits[32] = add(selected_counter, lit1)
  index_is_0: bits[1] = not(index)
  index_is_1: bits[1] = identity(index)
  increment_counter0: () = next_value(state_element=counter0, value=incremented_counter, predicate=index_is_0)
  increment_counter1: () = next_value(state_element=counter1, value=incremented_counter, predicate=index_is_1)
  next_index: () = next_value(state_element=index, value=index_is_0)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(ir_text));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           package->GetProc("alternating_counter"));
  AddPredicate only_on_0(*proc->GetNode("index_is_0"));
  AddPredicate only_on_1(*proc->GetNode("index_is_1"));
  XLS_ASSERT_OK(
      proc->TransformStateElement(*proc->GetStateElementByName("counter0"),
                                  Value(UBits(0, 32)), only_on_0)
          .status());
  XLS_ASSERT_OK(
      proc->TransformStateElement(*proc->GetStateElementByName("counter1"),
                                  Value(UBits(5, 32)), only_on_1)
          .status());

  SchedulingOptions scheduling_options =
      SchedulingOptions()
          .pipeline_stages(3)
          .worst_case_throughput(3)
          .add_constraint(
              NodeInCycleConstraint(*proc->GetNode("selected_counter"), 0))
          .add_constraint(NodeInCycleConstraint(
              *proc->next_values(*proc->GetStateElementByName("counter0"))
                   .begin(),
              2))
          .add_constraint(NodeInCycleConstraint(
              *proc->next_values(*proc->GetStateElementByName("counter1"))
                   .begin(),
              1));

  CodegenOptions options;
  options.flop_inputs(false).flop_outputs(false).clock_name("clk");
  options.valid_control("input_valid", "output_valid");
  options.reset("rst", false, false, true);
  options.streaming_channel_data_suffix("_data");
  options.streaming_channel_valid_suffix("_valid");
  options.streaming_channel_ready_suffix("_ready");
  options.module_name("alternating_counter");

  XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                           ConvertToBlock(proc, options, scheduling_options));

  std::vector<ChannelSource> sources{};
  std::vector<ChannelSink> sinks{
      ChannelSink(
          "out_data", "out_valid", "out_ready", 1.0, block,
          /*reset_behavior=*/ChannelSink::BehaviorDuringReset::kAttendValid),
  };

  std::string reset_name = options.reset()->name();
  uint64_t reset_active = options.reset()->active_low() ? 0 : 1;
  uint64_t reset_inactive = options.reset()->active_low() ? 1 : 0;

  std::vector<absl::flat_hash_map<std::string, uint64_t>> non_streaming_inputs(
      32, {{reset_name, reset_inactive}});
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 9, {{reset_name, reset_active}},
                                     non_streaming_inputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(sources), absl::MakeSpan(sinks),
          non_streaming_inputs, options.reset()));

  std::vector<absl::flat_hash_map<std::string, uint64_t>>& inputs =
      results.inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>>& outputs =
      results.outputs;

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  EXPECT_THAT(
      sinks.at(0).GetOutputCycleSequenceAsUint64(),
      IsOkAndHolds(Skipping(
          10, ElementsAre(0, 5, std::nullopt, 1, 6, std::nullopt, 2, 7,
                          std::nullopt, 3, 8, std::nullopt, 4, 9, std::nullopt,
                          5, 10, std::nullopt, 6, 11, std::nullopt, 7))));
}

TEST_F(BlockConversionTest, SimpleMutualExclusiveRegions) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan_out,
      p->CreateStreamingChannel("chan", ChannelOps::kSendOnly,
                                p->GetBitsType(1)));
  auto tok = pb.Literal(Value::Token());
  auto a = pb.ReadStateElement("a", UBits(0, 1));
  auto b = pb.ReadStateElement("b", UBits(0, 1));
  auto c = pb.ReadStateElement("c", UBits(0, 1));
  auto sv = pb.Or({a, b, c});
  auto send = pb.Send(chan_out, tok, sv);
  auto na = pb.Not(a);
  auto nb = pb.Not(b);
  auto nc = pb.Not(c);
  auto nxt_a = pb.Next(a, na);
  auto nxt_b = pb.Next(b, nb);
  auto nxt_c = pb.Next(c, nc);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule ps,
                           PipelineSchedule::Create(proc,
                                                    {{tok.node(), 0},
                                                     {a.node(), 0},
                                                     {b.node(), 0},
                                                     {c.node(), 0},
                                                     {sv.node(), 1},
                                                     {send.node(), 1},
                                                     {na.node(), 2},
                                                     {nb.node(), 2},
                                                     {nc.node(), 2},
                                                     {nxt_a.node(), 2},
                                                     {nxt_b.node(), 2},
                                                     {nxt_c.node(), 2}},
                                                    {.length = 3}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));

  Block* block = context.top_block();
  ASSERT_TRUE(context.GetMetadataForBlock(block).concurrent_stages.has_value());
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 1));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          1, 2));
}

TEST_F(BlockConversionTest, NodeToStageMapSimple) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(TestName(), "tok", p.get());
  auto a = pb.ReadStateElement("a", UBits(0, 2));
  auto na = pb.Not(a, SourceInfo(), "not_a");
  auto nxt_a = pb.Next(a, na);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule ps,
      PipelineSchedule::Create(
          proc,
          {{pb.InitialToken().node(), 0},
           {a.node(), 0},
           {na.node(), 1},
           {nxt_a.node(), 1}},  // stage 0 can activate again
          {.length = 2}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();
  auto has_mapping = [](auto k, auto v) {
    return testing::Contains(testing::Pair(k, v));
  };
  RecordProperty("map", testing::PrintToString(
                            context.GetMetadataForBlock(block)
                                .streaming_io_and_pipeline.node_to_stage_map));
  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.node_to_stage_map,
              has_mapping(m::RegisterRead("__a"), 0));
  // TODO: It would be nice to identify the state register writes in the
  // node-to-stage-map somehow. This is not really too important but having
  // stage information scattered around in a bunch of places is annoying.
  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.node_to_stage_map,
              has_mapping(m::Not(), 1));
  RecordProperty("block", p->DumpIr());
}

TEST_F(BlockConversionTest, NodeToStageMapMulti) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan_out,
      p->CreateStreamingChannel("chan", ChannelOps::kSendOnly,
                                p->GetBitsType(2)));
  auto tok = pb.Literal(Value::Token());
  auto a = pb.ReadStateElement("a", UBits(0, 2));
  auto b = pb.ReadStateElement("b", UBits(0, 2));
  auto c = pb.ReadStateElement("c", UBits(0, 2));
  auto na = pb.Not(a, SourceInfo(), "not_a");
  auto nb = pb.Not(b, SourceInfo(), "not_b");
  auto nc = pb.Not(c, SourceInfo(), "not_c");
  auto sv = pb.Or({a, b, c}, SourceInfo(), "send_val");
  auto nxt_a = pb.Next(a, na);
  auto nxt_b = pb.Next(b, nb);
  auto nxt_c = pb.Next(c, nc);
  auto send = pb.Send(chan_out, tok, sv, SourceInfo(), "send_inst");
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule ps,
      PipelineSchedule::Create(
          proc,
          {{tok.node(), 0},
           {a.node(), 0},
           {na.node(), 1},
           {nxt_a.node(), 1},  // stage 0 can activate again
           {b.node(), 1},
           {nb.node(), 2},
           {nxt_b.node(), 2},  // stage 1 can activate again
           {c.node(), 2},
           {nc.node(), 3},
           {nxt_c.node(), 3},  // stage 2 can activate again
           {sv.node(), 4},
           {send.node(), 4}},
          {.length = 5}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();

  auto has_mapping = [](auto k, auto v) {
    return testing::Contains(testing::Pair(k, v));
  };
  // TODO: It would be nice to identify the state registers in the
  // node-to-stage-map somehow. This is not really too important but having
  // stage information scattered around in a bunch of places is annoying.
  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.node_to_stage_map,
              has_mapping(m::RegisterRead("__a"), 0));
  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.node_to_stage_map,
              has_mapping(m::RegisterRead("__b"), 1));
  EXPECT_THAT(context.GetMetadataForBlock(block)
                  .streaming_io_and_pipeline.node_to_stage_map,
              has_mapping(m::RegisterRead("__c"), 2));
  RecordProperty("block", p->DumpIr());
  RecordProperty("map", testing::PrintToString(
                            context.GetMetadataForBlock(block)
                                .streaming_io_and_pipeline.node_to_stage_map));
}

TEST_F(BlockConversionTest, SimpleMutualExclusiveAndConcurrentRegions) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan_out,
      p->CreateStreamingChannel("chan", ChannelOps::kSendOnly,
                                p->GetBitsType(1)));
  auto tok = pb.Literal(Value::Token());
  auto a = pb.ReadStateElement("a", UBits(0, 1));
  auto b = pb.ReadStateElement("b", UBits(0, 1));
  auto c = pb.ReadStateElement("c", UBits(0, 1));
  auto sv = pb.Or({a, b, c});
  auto send = pb.Send(chan_out, tok, sv);
  auto na = pb.Not(a);
  auto nb = pb.Not(b);
  auto nc = pb.Not(c);
  auto nxt_a = pb.Next(a, na);
  auto nxt_b = pb.Next(b, nb);
  auto nxt_c = pb.Next(c, nc);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule ps,
                           PipelineSchedule::Create(proc,
                                                    {{tok.node(), 0},
                                                     {a.node(), 0},
                                                     {b.node(), 0},
                                                     {c.node(), 0},
                                                     {na.node(), 1},
                                                     {nb.node(), 1},
                                                     {nc.node(), 1},
                                                     {nxt_a.node(), 1},
                                                     {nxt_b.node(), 1},
                                                     {nxt_c.node(), 1},
                                                     {sv.node(), 2},
                                                     {send.node(), 2}},
                                                    {.length = 3}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();

  ASSERT_TRUE(context.GetMetadataForBlock(block).concurrent_stages);
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 1));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(1, 2));
}

TEST_F(BlockConversionTest, SimpleConcurrentRegions) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan_out,
      p->CreateStreamingChannel("chan", ChannelOps::kSendOnly,
                                p->GetBitsType(1)));
  auto tok = pb.Literal(Value::Token());
  auto a = pb.ReadStateElement("a", UBits(0, 1));
  auto b = pb.ReadStateElement("b", UBits(0, 1));
  auto c = pb.ReadStateElement("c", UBits(0, 1));
  auto sv = pb.Or({a, b, c});
  auto send = pb.Send(chan_out, tok, sv);
  auto na = pb.Not(a);
  auto nb = pb.Not(b);
  auto nc = pb.Not(c);
  auto nxt_a = pb.Next(a, na);
  auto nxt_b = pb.Next(b, nb);
  auto nxt_c = pb.Next(c, nc);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule ps,
                           PipelineSchedule::Create(proc,
                                                    {{tok.node(), 0},
                                                     {a.node(), 0},
                                                     {b.node(), 0},
                                                     {c.node(), 0},
                                                     {na.node(), 0},
                                                     {nb.node(), 0},
                                                     {nc.node(), 0},
                                                     {nxt_a.node(), 0},
                                                     {nxt_b.node(), 0},
                                                     {nxt_c.node(), 0},
                                                     {sv.node(), 1},
                                                     {send.node(), 2}},
                                                    {.length = 3}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();

  ASSERT_TRUE(context.GetMetadataForBlock(block).concurrent_stages);
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 1));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(1, 2));
}

TEST_F(BlockConversionTest, MultipleConcurrentRegions) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan_out,
      p->CreateStreamingChannel("chan", ChannelOps::kSendOnly,
                                p->GetBitsType(2)));
  auto tok = pb.Literal(Value::Token());
  auto a = pb.ReadStateElement("a", UBits(0, 2));
  auto b = pb.ReadStateElement("b", UBits(0, 2));
  auto c = pb.ReadStateElement("c", UBits(0, 2));
  auto na = pb.Not(a, SourceInfo(), "not_a");
  auto nb = pb.Not(b, SourceInfo(), "not_b");
  auto nc = pb.Not(c, SourceInfo(), "not_c");
  auto sv = pb.Or({a, b, c}, SourceInfo(), "send_val");
  auto send = pb.Send(chan_out, tok, sv, SourceInfo(), "send_inst");
  auto nxt_a = pb.Next(a, na);
  auto nxt_b = pb.Next(b, nb);
  auto nxt_c = pb.Next(c, nc);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule ps,
      PipelineSchedule::Create(
          proc,
          {{tok.node(), 0},
           {a.node(), 0},
           {na.node(), 1},
           {nxt_a.node(), 1},  // stage 0 can activate again
           {b.node(), 1},
           {nb.node(), 2},
           {nxt_b.node(), 2},  // stage 1 can activate again
           {c.node(), 2},
           {nc.node(), 3},
           {nxt_c.node(), 3},  // stage 2 can activate again
           {sv.node(), 4},
           {send.node(), 4}},
          {.length = 5}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();

  ASSERT_TRUE(context.GetMetadataForBlock(block).concurrent_stages);
  RecordProperty(
      "concurrency",
      context.GetMetadataForBlock(block).concurrent_stages->ToString());

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 1));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 3));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 4));

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          1, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(1, 3));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(1, 4));

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          2, 3));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(2, 4));

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(3, 4));
}

TEST_F(BlockConversionTest, CoveringRegions) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan_out,
      p->CreateStreamingChannel("chan", ChannelOps::kSendOnly,
                                p->GetBitsType(2)));
  auto tok = pb.Literal(Value::Token());
  auto a = pb.ReadStateElement("a", UBits(0, 2));
  auto b = pb.ReadStateElement("b", UBits(0, 2));
  auto c = pb.ReadStateElement("c", UBits(0, 2));
  auto na = pb.Not(a, SourceInfo(), "not_a");
  auto nb = pb.Not(b, SourceInfo(), "not_b");
  auto nc = pb.Not(c, SourceInfo(), "not_c");
  auto sv = pb.Or({a, b, c}, SourceInfo(), "send_val");
  auto send = pb.Send(chan_out, tok, sv, SourceInfo(), "send_inst");
  auto nxt_a = pb.Next(a, na);
  auto nxt_b = pb.Next(b, nb);
  auto nxt_c = pb.Next(c, nc);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());

  // One region entirely covers the others.
  // A is live [0, 3]
  // B is live [2, 3]
  // C is live [1, 2]
  XLS_ASSERT_OK_AND_ASSIGN(PipelineSchedule ps,
                           PipelineSchedule::Create(proc,
                                                    {{tok.node(), 0},
                                                     {a.node(), 0},
                                                     {na.node(), 3},
                                                     {nxt_a.node(), 3},
                                                     {b.node(), 2},
                                                     {nb.node(), 3},
                                                     {nxt_b.node(), 3},
                                                     {c.node(), 1},
                                                     {nc.node(), 2},
                                                     {nxt_c.node(), 2},
                                                     {sv.node(), 4},
                                                     {send.node(), 4}},
                                                    {.length = 5}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();

  ASSERT_TRUE(context.GetMetadataForBlock(block).concurrent_stages);
  RecordProperty(
      "concurrency",
      context.GetMetadataForBlock(block).concurrent_stages->ToString());

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 1));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          0, 3));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(0, 4));

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          1, 2));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          1, 3));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(1, 4));

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsMutuallyExclusive(
          2, 3));
  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(2, 4));

  EXPECT_TRUE(
      context.GetMetadataForBlock(block).concurrent_stages->IsConcurrent(3, 4));
}

TEST_F(BlockConversionTest, PipelineRegisterStagesKnown) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * x_out, p->CreateStreamingChannel("x_out", ChannelOps::kSendOnly,
                                                 p->GetBitsType(2)));
  TokenlessProcBuilder pb(TestName(), "tok", p.get());
  auto a = pb.ReadStateElement("a_val", UBits(0, 2));
  auto na = pb.Not(a, SourceInfo(), "not_a");
  auto lit_one = pb.Literal(UBits(1, 2));
  auto na_plus_one = pb.Add(na, lit_one, SourceInfo(), "na_plus_one");
  auto send = pb.Send(x_out, na_plus_one);
  auto next = pb.Next(a, na);
  XLS_ASSERT_OK_AND_ASSIGN(auto proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      PipelineSchedule ps,
      PipelineSchedule::Create(proc,
                               {{pb.InitialToken().node(), 0},
                                {a.node(), 0},
                                {na.node(), 1},
                                {lit_one.node(), 2},
                                {na_plus_one.node(), 2},
                                {next.node(), 5},
                                {send.node(), 6}},
                               {.length = 7}));

  // TODO: https://github.com/google/xls/issues/3572 - retarget to v1.5.
  XLS_ASSERT_OK_AND_ASSIGN(
      CodegenContext context,
      FunctionBaseToPipelinedBlock(
          ps, CodegenOptions().reset("foo", false, false, false), proc));
  Block* block = context.top_block();
  RecordProperty("blk", block->DumpIr());
  RecordProperty("map", testing::PrintToString(
                            context.GetMetadataForBlock(block)
                                .streaming_io_and_pipeline.node_to_stage_map));
  auto read_at = [](BValue inst, int64_t stage) -> auto {
    return testing::Contains(testing::Pair(
        m::RegisterRead(testing::ContainsRegex(inst.GetName())), stage));
  };
  auto write_at = [](BValue inst, int64_t stage) -> auto {
    return testing::Contains(testing::Pair(
        m::RegisterWrite(testing::ContainsRegex(inst.GetName())), stage));
  };
  EXPECT_THAT(
      context.GetMetadataForBlock(block)
          .streaming_io_and_pipeline.node_to_stage_map,
      testing::AllOf(read_at(na_plus_one, 3), read_at(na_plus_one, 4),
                     read_at(na_plus_one, 5), read_at(na_plus_one, 6),
                     read_at(a, 1), read_at(na, 2), read_at(na, 3),
                     read_at(na, 4), read_at(na, 5), write_at(na_plus_one, 2),
                     write_at(na_plus_one, 3), write_at(na_plus_one, 4),
                     write_at(na_plus_one, 5), write_at(a, 0), write_at(na, 1),
                     write_at(na, 2), write_at(na, 3), write_at(na, 4)));
}

TEST_F(BlockConversionTest, NonTopBlockNamedModuleName) {
  // Block conversion creates a top block with `module_name` as the name.
  // This tests that we get good behavior when a non-top block has the same name
  // as `module_name`.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * x_out, p->CreateStreamingChannel("x_out", ChannelOps::kSendOnly,
                                                 p->GetBitsType(64)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * y_out, p->CreateStreamingChannel("y_out", ChannelOps::kSendOnly,
                                                 p->GetBitsType(64)));

  auto make_constant_send = [&](std::string_view name, Channel* chan,
                                int64_t value) {
    TokenlessProcBuilder pb(name, "tok", p.get());
    pb.Send(chan, pb.Literal(UBits(value, 64)));
    return pb.Build();
  };
  XLS_ASSERT_OK_AND_ASSIGN(auto proc0,
                           make_constant_send("A", x_out, /*value=*/24));
  XLS_ASSERT_OK(make_constant_send("B", y_out, /*value=*/48).status());

  // We set A to top, but will set module name to B.
  XLS_ASSERT_OK(p->SetTop(proc0));

  XLS_ASSERT_OK(
      ConvertToBlock(
          p.get(),
          CodegenOptions()
              .reset("foo", false, false, false)
              .clock_name("clk")
              .module_name("B"),
          SchedulingOptions().pipeline_stages(2).schedule_all_procs(true))
          .status());

  EXPECT_THAT(p->blocks(), UnorderedElementsAre(m::Block("B"), m::Block("B__1"),
                                                m::Block("B__2")));

  // Note that legacy stitching gives us block "B__2" for the proc "B", taking
  // over the name "B" for the container.
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, p->GetBlock("B__2"));
  EXPECT_THAT(block, m::Block("B__2"));
  EXPECT_THAT(block->nodes(), Contains(m::Literal(24)));
  EXPECT_THAT(block->nodes(), Not(Contains(m::Literal(48))));

  XLS_ASSERT_OK(p->GetBlock("B__1").status());
  EXPECT_THAT(p->GetBlock("B__1").value()->nodes(), Contains(m::Literal(48)));
}

TEST_F(BlockConversionTest, EmitsCoverpoints) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  auto x = fb.Param("x", package.GetBitsType(8));
  auto y = fb.Param("y", package.GetBitsType(8));
  auto sum = fb.Add(x, y);
  auto val_128 = fb.Literal(UBits(128, 8));
  auto gt_128 = fb.UGt(sum, val_128);
  fb.Cover(gt_128, "my_coverpoint");
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.BuildWithReturnValue(sum));

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(block->nodes(),
              testing::Contains(m::Cover(
                  m::UGt(m::Add(), m::Literal(Value(UBits(128, 8)))))));
}

TEST_F(BlockConversionTest, PassThroughArray) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  fb.Param("x", package.GetArrayType(3, package.GetBitsType(8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_EQ(block->GetPorts().size(), 2);
  EXPECT_THAT(GetOutputPort(block), m::OutputPort("out", m::InputPort("x")));
}

TEST_F(BlockConversionTest, TupleOfArrays) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  BValue x = fb.Param(
      "x",
      package.GetTupleType({package.GetArrayType(3, package.GetBitsType(8)),
                            package.GetArrayType(2, package.GetBitsType(16))}));
  fb.Tuple({fb.TupleIndex(x, 1), fb.TupleIndex(x, 0)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort("out", m::Tuple(m::TupleIndex(m::InputPort("x"), 1),
                                    m::TupleIndex(m::InputPort("x"), 0))));
}

TEST_F(BlockConversionTest, MultidimensionalArray) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  BValue a = fb.Param(
      "a",
      package.GetArrayType(2, package.GetArrayType(3, package.GetBitsType(8))));
  BValue index = fb.Param("index", package.GetBitsType(16));
  fb.ArrayIndex(a, {index});
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(GetOutputPort(block),
              m::OutputPort("out", m::ArrayIndex(m::InputPort("a"),
                                                 {m::InputPort("index")})));
}

TEST_F(BlockConversionTest, ReturnTupleLiteral) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  fb.Literal(Value::Tuple({Value(UBits(0, 1)), Value(UBits(123, 32))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort("out", m::Literal(Value::Tuple(
                               {Value(UBits(0, 1)), Value(UBits(123, 32))}))));
}

TEST_F(BlockConversionTest, ReturnArrayLiteral) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  fb.Literal(Value::ArrayOrDie({Value(UBits(0, 1)), Value(UBits(1, 1))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort("out", m::Literal(Value::ArrayOrDie(
                               {Value(UBits(0, 1)), Value(UBits(1, 1))}))));
}

TEST_F(BlockConversionTest, ValidSignalWithoutReset) {
  Package package(TestName());
  FunctionBuilder fb(TestName(), &package);
  fb.Param("x", package.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  EXPECT_THAT(ConvertToBlock(func,
                             CodegenOptions()
                                 .valid_control("in_valid", "out_valid")
                                 .clock_name("clk"),
                             SchedulingOptions().pipeline_stages(2)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has valid signal output but no reset")));
}

TEST_F(BlockConversionTest, ReturnEmptyTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Literal(Value::Tuple({}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      block->GetPorts(),
      ElementsAre(VariantWith<OutputPort*>(SafeMatcherCast<OutputPort* const&>(
          m::OutputPort("out", m::Literal(Value::Tuple({})))))));
}

TEST_F(BlockConversionTest, NestedEmptyTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Tuple({fb.Literal(Value::Tuple({}))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      block->GetPorts(),
      ElementsAre(VariantWith<OutputPort*>(SafeMatcherCast<OutputPort* const&>(
          m::OutputPort("out", m::Tuple(m::Literal(Value::Tuple({}))))))));
}

TEST_F(BlockConversionTest, ValidSignalWithoutResetAndWithoutOutputValid) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto s = fb.Param("s", p->GetBitsType(2));
  auto x = fb.Param("x", p->GetBitsType(8));
  auto y = fb.Param("y", p->GetBitsType(8));
  auto z = fb.Param("z", p->GetBitsType(8));
  auto a = fb.Param("a", p->GetBitsType(8));
  fb.Select(s, {x, y, z, a}, /*default_value=*/std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(func,
                                    CodegenOptions()
                                        .valid_control("in_valid", std::nullopt)
                                        .clock_name("clk"),
                                    SchedulingOptions().pipeline_stages(3)));

  EXPECT_TRUE(HasNode("in_valid", block));
  EXPECT_FALSE(HasNode("out_valid", block));
  EXPECT_FALSE(HasNode("rst", block));
}

TEST_F(BlockConversionTest, TwoBitSelector) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto s = fb.Param("s", p->GetBitsType(2));
  auto x = fb.Param("x", p->GetBitsType(8));
  auto y = fb.Param("y", p->GetBitsType(8));
  auto z = fb.Param("z", p->GetBitsType(8));
  fb.Select(s, {x, y}, z);
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort("out", m::Select(m::InputPort("s"),
                                     {m::InputPort("x"), m::InputPort("y")},
                                     m::InputPort("z"))));
}

TEST_F(BlockConversionTest, TwoBitSelectorAllCasesPopulated) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto s = fb.Param("s", p->GetBitsType(2));
  auto x = fb.Param("x", p->GetBitsType(8));
  auto y = fb.Param("y", p->GetBitsType(8));
  auto z = fb.Param("z", p->GetBitsType(8));
  auto a = fb.Param("a", p->GetBitsType(8));
  fb.Select(s, {x, y, z, a}, /*default_value=*/std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, fb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(func, codegen_options().generate_combinational(true)));

  EXPECT_THAT(
      GetOutputPort(block),
      m::OutputPort("out", m::Select(m::InputPort("s"),
                                     {m::InputPort("x"), m::InputPort("y"),
                                      m::InputPort("z"), m::InputPort("a")})));
}

TEST_F(BlockConversionTest, PeekSingleValue) {
  Package package(TestName());
  Type* u32 = package.GetBitsType(32);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_in,
      package.CreateSingleValueChannel("in", ChannelOps::kReceiveOnly, u32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch_out,
      package.CreateSingleValueChannel("out", ChannelOps::kSendOnly, u32));

  TokenlessProcBuilder pb(TestName(), /*token_name=*/"tkn", &package);
  auto [data, valid] = pb.Peek(ch_in);
  pb.SendIf(ch_out, valid, data);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));

  CodegenOptions codegen_options = CodegenOptions();
  codegen_options.module_name("Peek");
  codegen_options.clock_name("clk");
  codegen_options.generate_combinational(true);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block,
                           ConvertToBlock(proc, codegen_options));

  EXPECT_THAT(InterpretCombinationalBlock(block, {{"in", 42}}),
              IsOkAndHolds(UnorderedElementsAre(Pair("out", 42))));
}

TEST_F(ProcConversionTestFixture, SimpleMultiProcConversion) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                           CreateMultiProcPackage());
  SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(2);
  scheduling_options.delay_model("unit");
  scheduling_options.schedule_all_procs(true);

  CodegenOptions codegen_options;
  codegen_options.clock_name("clk");
  codegen_options.flop_inputs(false);
  codegen_options.flop_outputs(false);
  codegen_options.reset("rst", false, false, false);
  codegen_options.streaming_channel_data_suffix("_data");
  codegen_options.streaming_channel_valid_suffix("_valid");
  codegen_options.streaming_channel_ready_suffix("_ready");
  codegen_options.module_name("p");
  codegen_options.generate_combinational(false);

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * top_block,
      ConvertToBlock(p.get(), codegen_options, scheduling_options));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;

  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 15, {{"rst", 0}, {"in_valid", 0}, {"in_data", 1}, {"out_ready", 1}},
      inputs));

  // Cycle 16: Blocked on input, stage 1 has valid so still not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      16, 16, {{"rst", 0}, {"in_valid", 0}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 17-18: Blocked on input, stage 1 no longer has valid so idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      17, 18, {{"rst", 0}, {"in_valid", 0}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 19: No longer blocked, so not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      19, 19, {{"rst", 0}, {"in_valid", 1}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 20: Blocked on input, again, but not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"rst", 0}, {"in_valid", 0}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 21, {{"rst", 0}, {"in_valid", 1}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      22, 22, {{"rst", 0}, {"in_valid", 1}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      23, 23, {{"rst", 0}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      24, 24, {{"rst", 0}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));

  XLS_ASSERT_OK_AND_ASSIGN(outputs,
                           InterpretSequentialBlock(top_block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in_data", SignalType::kInput},
                              {"in_valid", SignalType::kInput},
                              {"in_ready", SignalType::kOutput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    if (i < 10) {
      EXPECT_EQ(inputs[i]["rst"], 1)
          << absl::StrFormat("Cycle %d, expected rst==1", i);
    } else if (i == 17 || i == 18) {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
    } else {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
    }
  }
}

TEST_F(ProcConversionTestFixture,
       SimpleMultiProcConversionWithFunctionsPresent) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                           CreateMultiProcPackage(/*with_functions=*/true));
  SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(2);
  scheduling_options.delay_model("unit");
  scheduling_options.schedule_all_procs(true);

  CodegenOptions codegen_options;
  codegen_options.clock_name("clk");
  codegen_options.flop_inputs(false);
  codegen_options.flop_outputs(false);
  codegen_options.reset("rst", false, false, false);
  codegen_options.streaming_channel_data_suffix("_data");
  codegen_options.streaming_channel_valid_suffix("_valid");
  codegen_options.streaming_channel_ready_suffix("_ready");
  codegen_options.module_name("p");
  codegen_options.generate_combinational(false);

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * top_block,
      ConvertToBlock(p.get(), codegen_options, scheduling_options));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs;

  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 15, {{"rst", 0}, {"in_valid", 0}, {"in_data", 1}, {"out_ready", 1}},
      inputs));

  // Cycle 16: Blocked on input, stage 1 has valid so still not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      16, 16, {{"rst", 0}, {"in_valid", 0}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 17-18: Blocked on input, stage 1 no longer has valid so idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      17, 18, {{"rst", 0}, {"in_valid", 0}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 19: No longer blocked, so not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      19, 19, {{"rst", 0}, {"in_valid", 1}, {"in_data", 2}, {"out_ready", 1}},
      inputs));
  // Cycle 20: Blocked on input, again, but not idle
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"rst", 0}, {"in_valid", 0}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 21, {{"rst", 0}, {"in_valid", 1}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      22, 22, {{"rst", 0}, {"in_valid", 1}, {"in_data", 3}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      23, 23, {{"rst", 0}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      24, 24, {{"rst", 0}, {"in_valid", 0}, {"in_data", 0}, {"out_ready", 1}},
      inputs));

  XLS_ASSERT_OK_AND_ASSIGN(outputs,
                           InterpretSequentialBlock(top_block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in_data", SignalType::kInput},
                              {"in_valid", SignalType::kInput},
                              {"in_ready", SignalType::kOutput},
                              {"out_data", SignalType::kOutput},
                              {"out_valid", SignalType::kOutput},
                              {"out_ready", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  for (int64_t i = 0; i < outputs.size(); ++i) {
    if (i < 10) {
      EXPECT_EQ(inputs[i]["rst"], 1)
          << absl::StrFormat("Cycle %d, expected rst==1", i);
    } else if (i == 17 || i == 18) {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
    } else {
      EXPECT_EQ(inputs[i]["rst"], 0)
          << absl::StrFormat("Cycle %d, expected rst==0", i);
    }
  }
}

TEST_F(ProcConversionTestFixture, SimpleFunctionWithProcsPresent) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                           CreateMultiProcPackage(/*with_functions=*/true));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f0, p->GetFunction("f0"));
  XLS_ASSERT_OK(p->SetTop(f0));

  SchedulingOptions scheduling_options;
  scheduling_options.pipeline_stages(1);
  scheduling_options.delay_model("unit");
  scheduling_options.schedule_all_procs(true);

  CodegenOptions codegen_options;
  codegen_options.clock_name("clk");
  codegen_options.flop_inputs(false);
  codegen_options.flop_outputs(false);
  codegen_options.reset("rst", false, false, false);
  codegen_options.streaming_channel_data_suffix("_data");
  codegen_options.streaming_channel_valid_suffix("_valid");
  codegen_options.streaming_channel_ready_suffix("_ready");
  codegen_options.module_name("p");
  codegen_options.generate_combinational(false);

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * top_block,
      ConvertToBlock(p.get(), codegen_options, scheduling_options));

  EXPECT_EQ(top_block->name(), "p");
  EXPECT_EQ(top_block->GetPorts().size(), 5);

  EXPECT_THAT(
      GetOutputPort(top_block),
      m::OutputPort("out", m::Add(m::InputPort("x"), m::InputPort("y"))));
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
  XLS_RETURN_IF_ERROR(pb.GetError());
  return pb.Build({next_accum});
}

absl::StatusOr<Proc*> CreateLegacyAccumProc(std::string_view proc_name,
                                            Package* package,
                                            Channel* in_channel,
                                            Channel* out_channel) {
  TokenlessProcBuilder pb(proc_name, "tkn", package);
  BValue accum = pb.ReadStateElement("accum", Value(UBits(0, 32)));
  BValue input = pb.Receive(in_channel);
  BValue next_accum = pb.Add(accum, input);
  pb.Send(out_channel, next_accum);
  return pb.Build({next_accum});
}

TEST_F(ProcConversionTestFixture, TrivialProcHierarchyWithProcScopedChannels) {
  // Construct a proc which instantiates one proc which accumulates its inputs.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc,
                           CreateNewStyleAccumProc("leaf_proc", p.get()));

  TokenlessProcBuilder pb(NewStyleProc(), "a_top_proc", "tkn", p.get());
  BReceiveChannel in_channel = pb.AddInputChannel("in_ch", p->GetBitsType(32));
  BSendChannel out_channel = pb.AddOutputChannel("out_ch", p->GetBitsType(32));

  pb.InstantiateProc("inst", leaf_proc, {in_channel, out_channel});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK(ConvertToBlock(
      p.get(),
      CodegenOptions().reset("rst", false, false, false).clock_name("clk"),
      SchedulingOptions()
          .pipeline_stages(2)
          .schedule_all_procs(true)
          .add_constraint(RecvsFirstSendsLastConstraint())));

  EXPECT_EQ(p->blocks().size(), 2);

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p->GetBlock("a_top_proc"));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  // 10 cycles of reset
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_ch_vld", 0}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"in_ch_rdy", 0}, {"out_ch", 0}, {"out_ch_vld", 0}},
      expected_outputs));

  // 11 cycles of incrementing input (starting at 1)
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 20, {{"rst", 0}, {"in_ch_vld", 1}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(10, 20, "in_ch", 1, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 10, {{"in_ch_rdy", 1}, {"out_ch", 0}, {"out_ch_vld", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      11, 11, {{"in_ch_rdy", 1}, {"out_ch", 1}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      12, 12, {{"in_ch_rdy", 1}, {"out_ch", 3}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      13, 13, {{"in_ch_rdy", 1}, {"out_ch", 6}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      14, 14, {{"in_ch_rdy", 1}, {"out_ch", 10}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      15, 15, {{"in_ch_rdy", 1}, {"out_ch", 15}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      16, 16, {{"in_ch_rdy", 1}, {"out_ch", 21}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      17, 17, {{"in_ch_rdy", 1}, {"out_ch", 28}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      18, 18, {{"in_ch_rdy", 1}, {"out_ch", 36}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      19, 19, {{"in_ch_rdy", 1}, {"out_ch", 45}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"in_ch_rdy", 1}, {"out_ch", 55}, {"out_ch_vld", 1}},
      expected_outputs));

  // 2 cycles to drain the pipeline
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 22, {{"rst", 0}, {"in_ch_vld", 0}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 21, {{"in_ch_rdy", 0}, {"out_ch", 66}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      22, 22, {{"in_ch_rdy", 0}, {"out_ch", 0}, {"out_ch_vld", 0}},
      expected_outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      (std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs),
      InterpretSequentialBlock(top_block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));

  // Accept any output data that is signaled invalid.
  for (int64_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i]["out_ch_vld"] == 0) {
      expected_outputs[i]["out_ch"] = outputs[i]["out_ch"];
    }
  }

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in_ch", SignalType::kInput},
                              {"in_ch_vld", SignalType::kInput},
                              {"in_ch_rdy", SignalType::kOutput},
                              {"out_ch", SignalType::kOutput},
                              {"out_ch_vld", SignalType::kOutput},
                              {"out_ch_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  EXPECT_EQ(outputs.size(), expected_outputs.size());
  for (int64_t i = 0; i < std::min(outputs.size(), expected_outputs.size());
       ++i) {
    EXPECT_EQ(outputs[i], expected_outputs[i]);
  }
}

TEST_F(ProcConversionTestFixture, TrivialProcHierarchyWithGlobalChannels) {
  // Construct a proc which instantiates one proc which accumulates its inputs.
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in_ch,
      p->CreateStreamingChannel("in_ch", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p->CreateStreamingChannel("out_ch", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));

  XLS_ASSERT_OK(
      CreateLegacyAccumProc("leaf_proc", p.get(), in_ch, out_ch).status());

  TokenlessProcBuilder pb("a_top_proc", "tkn", p.get());

  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK(ConvertToBlock(
      p.get(),
      CodegenOptions().reset("rst", false, false, false).clock_name("clk"),
      SchedulingOptions()
          .pipeline_stages(2)
          .schedule_all_procs(true)
          .add_constraint(RecvsFirstSendsLastConstraint())));

  EXPECT_EQ(p->blocks().size(), 3);

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p->GetBlock("a_top_proc"));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  // 10 cycles of reset
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"rst", 1}, {"in_ch_vld", 0}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 9, {{"in_ch_rdy", 0}, {"out_ch", 0}, {"out_ch_vld", 0}},
      expected_outputs));

  // 11 cycles of incrementing input (starting at 1)
  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 20, {{"rst", 0}, {"in_ch_vld", 1}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(10, 20, "in_ch", 1, inputs));

  XLS_ASSERT_OK(SetSignalsOverCycles(
      10, 10, {{"in_ch_rdy", 1}, {"out_ch", 0}, {"out_ch_vld", 0}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      11, 11, {{"in_ch_rdy", 1}, {"out_ch", 1}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      12, 12, {{"in_ch_rdy", 1}, {"out_ch", 3}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      13, 13, {{"in_ch_rdy", 1}, {"out_ch", 6}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      14, 14, {{"in_ch_rdy", 1}, {"out_ch", 10}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      15, 15, {{"in_ch_rdy", 1}, {"out_ch", 15}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      16, 16, {{"in_ch_rdy", 1}, {"out_ch", 21}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      17, 17, {{"in_ch_rdy", 1}, {"out_ch", 28}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      18, 18, {{"in_ch_rdy", 1}, {"out_ch", 36}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      19, 19, {{"in_ch_rdy", 1}, {"out_ch", 45}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      20, 20, {{"in_ch_rdy", 1}, {"out_ch", 55}, {"out_ch_vld", 1}},
      expected_outputs));

  // 2 cycles to drain the pipeline
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 22, {{"rst", 0}, {"in_ch_vld", 0}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      21, 21, {{"in_ch_rdy", 0}, {"out_ch", 66}, {"out_ch_vld", 1}},
      expected_outputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(
      22, 22, {{"in_ch_rdy", 0}, {"out_ch", 0}, {"out_ch_vld", 0}},
      expected_outputs));

  XLS_ASSERT_OK_AND_ASSIGN(
      (std::vector<absl::flat_hash_map<std::string, uint64_t>> outputs),
      InterpretSequentialBlock(top_block, inputs));

  // Add a cycle count for easier comparison with simulation results.
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, outputs.size() - 1, "cycle",
                                                0, outputs));
  XLS_ASSERT_OK(SetIncrementingSignalOverCycles(0, expected_outputs.size() - 1,
                                                "cycle", 0, expected_outputs));

  // Accept any output data that is signaled invalid.
  for (int64_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i]["out_ch_vld"] == 0) {
      expected_outputs[i]["out_ch"] = outputs[i]["out_ch"];
    }
  }

  VLOG(1) << "Signal Trace";
  XLS_ASSERT_OK(VLogTestPipelinedIO(
      std::vector<SignalSpec>{{"cycle", SignalType::kOutput},
                              {"rst", SignalType::kInput},
                              {"in_ch", SignalType::kInput},
                              {"in_ch_vld", SignalType::kInput},
                              {"in_ch_rdy", SignalType::kOutput},
                              {"out_ch", SignalType::kOutput},
                              {"out_ch_vld", SignalType::kOutput},
                              {"out_ch_rdy", SignalType::kInput}},
      /*column_width=*/10, inputs, outputs));

  EXPECT_EQ(outputs.size(), expected_outputs.size());
  for (int64_t i = 0; i < std::min(outputs.size(), expected_outputs.size());
       ++i) {
    EXPECT_EQ(outputs[i], expected_outputs[i]);
  }
}

TEST_F(ProcConversionTestFixture, MultiplyInstantiatedProc) {
  Package p(TestName());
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

  CodegenOptions options =
      CodegenOptions().reset("rst", false, false, false).clock_name("clk");
  XLS_ASSERT_OK(
      ConvertToBlock(&p, options,
                     SchedulingOptions()
                         .pipeline_stages(2)
                         .schedule_all_procs(true)
                         .add_constraint(RecvsFirstSendsLastConstraint())));

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p.GetBlock("a_top_proc"));
  EXPECT_THAT(top_block->GetInstantiations(), SizeIs(2));

  // Verify behavior with simulation
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  std::vector<absl::flat_hash_map<std::string, uint64_t>> expected_outputs;

  // 5 cycles of reset
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 4,
                                     {{"rst", 1},
                                      {"in0_ch_vld", 0},
                                      {"in0_ch", 0},
                                      {"in1_ch_vld", 0},
                                      {"in1_ch", 0},
                                      {"out0_ch_rdy", 1},
                                      {"out1_ch_rdy", 1}},
                                     inputs));

  // 3 cycles of data
  // in0: 0, 10, 42
  // in1: 1, 2, 5
  XLS_ASSERT_OK(SetSignalsOverCycles(5, 7,
                                     {{"rst", 0},
                                      {"in0_ch_vld", 1},
                                      {"in1_ch_vld", 1},
                                      {"out0_ch_rdy", 1},
                                      {"out1_ch_rdy", 1}},
                                     inputs));

  // 10 cycles of drain
  XLS_ASSERT_OK(SetSignalsOverCycles(8, 17,
                                     {{"rst", 0},
                                      {"in0_ch_vld", 0},
                                      {"in1_ch_vld", 0},
                                      {"out0_ch_rdy", 1},
                                      {"out1_ch_rdy", 1}},
                                     inputs));

  std::vector<ChannelSource> sources{
      ChannelSource("in0_ch", "in0_ch_vld", "in0_ch_rdy", 1.0, top_block),
      ChannelSource("in1_ch", "in1_ch_vld", "in1_ch_rdy", 1.0, top_block),
  };
  XLS_ASSERT_OK(sources.at(0).SetDataSequence({0, 10, 42}));
  XLS_ASSERT_OK(sources.at(1).SetDataSequence({1, 2, 5}));

  std::vector<ChannelSink> sinks{
      ChannelSink("out0_ch", "out0_ch_vld", "out0_ch_rdy", 1.0, top_block),
      ChannelSink("out1_ch", "out1_ch_vld", "out1_ch_rdy", 1.0, top_block),
  };

  XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 results,
                           InterpretChannelizedSequentialBlockWithUint64(
                               top_block, absl::MakeSpan(sources),
                               absl::MakeSpan(sinks), inputs, options.reset()));

  // out0 expected: 0, 0+10=10, 10+42=52
  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(0, 10, 52)));
  // out1 expected: 1, 1+2=3, 3+5=8
  EXPECT_THAT(sinks.at(1).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(1, 3, 8)));
}

TEST_F(ProcConversionTestFixture, DeclaredChannelInProc) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf_proc,
                           CreateNewStyleAccumProc("leaf_proc", p.get()));

  TokenlessProcBuilder pb(NewStyleProc(), "a_top_proc", "tkn", p.get());
  BReceiveChannel in_channel = pb.AddInputChannel("in_ch", p->GetBitsType(32));
  BSendChannel out_channel = pb.AddOutputChannel("out_ch", p->GetBitsType(32));

  BChannelWithInterfaces middle_channel =
      pb.AddChannel("middle_ch", p->GetBitsType(32));

  pb.InstantiateProc("inst0", leaf_proc,
                     {in_channel, middle_channel.send_interface});
  pb.InstantiateProc("inst1", leaf_proc,
                     {middle_channel.receive_interface, out_channel});
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  dynamic_cast<StreamingChannel*>(middle_channel.channel.channel())
      ->SetChannelConfig(ChannelConfig(FifoConfig(
          /*depth=*/1, /*bypass=*/false,
          /*register_push_outputs=*/false,
          /*register_pop_outputs=*/false)));

  CodegenOptions options =
      CodegenOptions().reset("rst", false, false, false).clock_name("clk");

  XLS_ASSERT_OK(
      ConvertToBlock(p.get(), options,
                     SchedulingOptions()
                         .pipeline_stages(2)
                         .schedule_all_procs(true)
                         .add_constraint(RecvsFirstSendsLastConstraint())));

  XLS_ASSERT_OK_AND_ASSIGN(Block * top_block, p->GetBlock("a_top_proc"));
  EXPECT_THAT(top_block->GetInstantiations(),
              Contains(m::Instantiation(HasSubstr("middle_ch"),
                                        InstantiationKind::kFifo)));

  // Verify behavior with simulation
  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;

  // 5 cycles of reset
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 4, {{"rst", 1}, {"in_ch_vld", 0}, {"in_ch", 0}, {"out_ch_rdy", 1}},
      inputs));

  // 3 cycles of data: 1, 2, 3
  XLS_ASSERT_OK(SetSignalsOverCycles(
      5, 7, {{"rst", 0}, {"in_ch_vld", 1}, {"out_ch_rdy", 1}}, inputs));

  // 20 cycles of drain
  XLS_ASSERT_OK(SetSignalsOverCycles(
      8, 27, {{"rst", 0}, {"in_ch_vld", 0}, {"out_ch_rdy", 1}}, inputs));

  std::vector<ChannelSource> sources{
      ChannelSource("in_ch", "in_ch_vld", "in_ch_rdy", 1.0, top_block),
  };
  XLS_ASSERT_OK(sources.at(0).SetDataSequence({10, 20, 30}));

  std::vector<ChannelSink> sinks{
      ChannelSink("out_ch", "out_ch_vld", "out_ch_rdy", 1.0, top_block),
  };

  // inst0 accumulates input:
  // 0 -> 10
  // 10 -> 30
  // 30 -> 60
  //
  // inst1 accumulates middle (fifo):
  // 0 -> 10
  // 10 -> 40
  // 40 -> 100
  XLS_ASSERT_OK_AND_ASSIGN(BlockIOResultsAsUint64 results,
                           InterpretChannelizedSequentialBlockWithUint64(
                               top_block, absl::MakeSpan(sources),
                               absl::MakeSpan(sinks), inputs, options.reset()));

  EXPECT_THAT(sinks.at(0).GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(10, 40, 100)));
}

class PeekOperationTestFixture : public BlockConversionTest,
                                 public testing::WithParamInterface<int64_t> {
 public:
  static std::string PrintToStringParamName(
      const testing::TestParamInfo<ParamType>& info) {
    int64_t stage_count = info.param;
    return absl::StrFormat("stage_count_%d", stage_count);
  }

  static SchedulingOptions GetSchedulingOptions() {
    int64_t stage_count = GetParam();

    SchedulingOptions scheduling_options;
    scheduling_options.pipeline_stages(stage_count);
    scheduling_options.delay_model("unit");
    scheduling_options.schedule_all_procs(true);
    return scheduling_options;
  }

  // Simulates the proc while inputs 1..8 and the output
  // stall at random, and returns the sent values.
  absl::StatusOr<std::vector<uint64_t>> SimulatePeekWithStalls(
      Proc* proc, const SchedulingOptions& scheduling_options) {
    CodegenOptions codegen_options = GetCodegenOptions();
    XLS_ASSIGN_OR_RETURN(Block * block, ConvertToBlock(proc, codegen_options,
                                                       scheduling_options));

    std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
    XLS_RETURN_IF_ERROR(SetSignalsOverCycles(0, 100, {{"rst", 0}}, inputs));
    XLS_RETURN_IF_ERROR(SetSignalsOverCycles(0, 0, {{"rst", 1}}, inputs));
    ChannelSource source("_req_r", "_req_r_vld", "_req_r_rdy",
                         /*io_probability=*/0.5, block);
    XLS_RETURN_IF_ERROR(source.SetDataSequence({1, 2, 3, 4, 5, 6, 7, 8}));
    ChannelSink sink("_resp_s", "_resp_s_vld", "_resp_s_rdy",
                     /*io_probability=*/0.5, block);
    XLS_RETURN_IF_ERROR(InterpretChannelizedSequentialBlockWithUint64(
                            block, absl::MakeSpan(&source, 1),
                            absl::MakeSpan(&sink, 1), inputs,
                            codegen_options.reset())
                            .status());
    XLS_RET_CHECK(source.AllDataSent());
    return sink.GetOutputSequenceAsUint64();
  }

  static CodegenOptions GetCodegenOptions() {
    CodegenOptions codegen_options;
    codegen_options.module_name("Peek");
    codegen_options.clock_name("clk");
    codegen_options.reset("rst", /*asynchronous=*/false,
                          /*active_low=*/false, /*reset_data_path=*/false);
    codegen_options.flop_inputs(true).flop_outputs(true);
    codegen_options.flop_single_value_channels(true);
    return codegen_options;
  }
};

TEST_P(PeekOperationTestFixture, Peek) {
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  BSendChannel output = pb.AddOutputChannel(
      "_resp_s", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  output.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue token = pb.AfterAll({});
  BValue peek = pb.Peek(input, token);
  BValue valid = pb.TupleIndex(peek, 2);
  BValue should_receive =
      pb.And(valid, pb.UGt(pb.TupleIndex(peek, 1), pb.Literal(UBits(4, 32))));
  BValue received = pb.ReceiveIf(input, pb.TupleIndex(peek, 0), should_receive);
  pb.SendIf(output, pb.TupleIndex(received, 0), valid,
            pb.TupleIndex(received, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions scheduling_options = GetSchedulingOptions();
  CodegenOptions codegen_options = GetCodegenOptions();

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(proc, codegen_options, scheduling_options));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 5, {{"rst", 0}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 0, {{"rst", 1}}, inputs));

  ChannelSource source = ChannelSource("_req_r", "_req_r_vld", "_req_r_rdy",
                                       /*io_probability=*/1.0, block);

  XLS_ASSERT_OK(source.SetDataSequence({7, 5, 3}));

  ChannelSink sink = ChannelSink("_resp_s", "_resp_s_vld", "_resp_s_rdy",
                                 /*io_probability=*/1.0, block);

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(&source, 1), absl::MakeSpan(&sink, 1), inputs,
          codegen_options.reset()));

  // Peek prevented receiving packets with value <= 4.
  EXPECT_FALSE(source.AllDataSent());
  EXPECT_THAT(sink.GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(7, 5, 0, 0, 0)));
}

TEST_P(PeekOperationTestFixture, PeekAfterReceiveWithStalls) {
  if (GetParam() < 2) {
    GTEST_SKIP() << "A peek after a receive needs a second stage.";
  }
  // Sends `peeked - received`, or 1 if nothing follows yet; with consecutive
  // inputs every output is 1 unless the peek sees the wrong element.
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  BSendChannel output = pb.AddOutputChannel(
      "_resp_s", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  output.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue token = pb.AfterAll({});
  BValue received = pb.Receive(input, token);
  BValue peek = pb.Peek(input, pb.TupleIndex(received, 0));
  BValue data = pb.Select(
      pb.TupleIndex(peek, 2),
      {pb.Literal(UBits(1, 32)),
       pb.Subtract(pb.TupleIndex(peek, 1), pb.TupleIndex(received, 1))});
  pb.Send(output, pb.TupleIndex(peek, 0), data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  EXPECT_THAT(SimulatePeekWithStalls(proc, GetSchedulingOptions()),
              IsOkAndHolds(ElementsAre(1, 1, 1, 1, 1, 1, 1, 1)));
}

TEST_P(PeekOperationTestFixture, PeekBeforeAndAfterReceiveWithStalls) {
  if (GetParam() < 2) {
    GTEST_SKIP() << "A peek after a receive needs a second stage.";
  }
  // Sends `(before - received) * 100 + (after - received)`, with 1 for the
  // second term if nothing follows yet; every output is 1 unless a peek sees
  // the wrong element.
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  BSendChannel output = pb.AddOutputChannel(
      "_resp_s", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  output.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue token = pb.AfterAll({});
  BValue before = pb.Peek(input, token);
  BValue received = pb.Receive(input, pb.TupleIndex(before, 0));
  BValue after = pb.Peek(input, pb.TupleIndex(received, 0));
  BValue before_difference =
      pb.Subtract(pb.TupleIndex(before, 1), pb.TupleIndex(received, 1));
  BValue after_difference = pb.Select(
      pb.TupleIndex(after, 2),
      {pb.Literal(UBits(1, 32)),
       pb.Subtract(pb.TupleIndex(after, 1), pb.TupleIndex(received, 1))});
  BValue data = pb.Add(pb.UMul(before_difference, pb.Literal(UBits(100, 32))),
                       after_difference);
  pb.Send(output, pb.TupleIndex(after, 0), data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  EXPECT_THAT(SimulatePeekWithStalls(proc, GetSchedulingOptions()),
              IsOkAndHolds(ElementsAre(1, 1, 1, 1, 1, 1, 1, 1)));
}

TEST_P(PeekOperationTestFixture, LoopbackChannelWithPeek) {
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  BSendChannel output = pb.AddOutputChannel(
      "_resp_s", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  output.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue token = pb.AfterAll({});
  BChannelWithInterfaces loopback = pb.AddChannel(
      "_loopback", package->GetBitsType(32), ChannelKind::kStreaming,
      /*initial_values=*/{},
      ChannelConfig(FifoConfig(/*depth=*/2, /*bypass=*/false,
                               /*register_push_outputs=*/true,
                               /*register_pop_outputs=*/false)));
  loopback.send_interface.channel_interface()->SetFlowControl(
      FlowControl::kNone);
  loopback.receive_interface.channel_interface()->SetFlowControl(
      FlowControl::kNone);
  loopback.send_interface.channel_interface()->SetFlopKind(FlopKind::kNone);
  loopback.receive_interface.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue processing = pb.ReadStateElement("processing", UBits(0, 1));
  BValue incoming = pb.ReceiveIf(input, token, pb.Not(processing));
  BValue peek = pb.Peek(loopback.receive_interface, pb.TupleIndex(incoming, 0));
  BValue received =
      pb.ReceiveIf(loopback.receive_interface, pb.TupleIndex(peek, 0),
                   pb.TupleIndex(peek, 2));
  BValue packet = pb.TupleIndex(received, 1);
  BValue finished = pb.UGt(packet, pb.Literal(UBits(100, 32)));
  BValue selected = pb.Select(processing, {pb.TupleIndex(incoming, 1), packet});
  pb.SendIf(loopback.send_interface, pb.TupleIndex(received, 0),
            pb.Not(finished), pb.Shll(selected, pb.Literal(UBits(1, 32))));
  pb.SendIf(output, pb.TupleIndex(received, 0), finished, packet);
  pb.Next(processing, pb.Not(finished));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions scheduling_options = GetSchedulingOptions();
  CodegenOptions codegen_options = GetCodegenOptions();

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(proc, codegen_options, scheduling_options));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 20, {{"rst", 0}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 0, {{"rst", 1}}, inputs));

  ChannelSource source = ChannelSource("_req_r", "_req_r_vld", "_req_r_rdy",
                                       /*io_probability=*/1.0, block);

  XLS_ASSERT_OK(source.SetDataSequence({3}));

  ChannelSink sink = ChannelSink("_resp_s", "_resp_s_vld", "_resp_s_rdy",
                                 /*io_probability=*/1.0, block);

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(&source, 1), absl::MakeSpan(&sink, 1), inputs,
          codegen_options.reset()));

  EXPECT_THAT(sink.GetOutputSequenceAsUint64(), IsOkAndHolds(ElementsAre(192)));
}

TEST_P(PeekOperationTestFixture, TwoPeeksOneRecv) {
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  BSendChannel output = pb.AddOutputChannel(
      "_resp_s", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  output.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue token = pb.AfterAll({});
  // Both peeks observe the same head before the consuming receive.
  BValue first = pb.Peek(input, token);
  BValue second = pb.Peek(input, token);
  BValue valid = pb.And(pb.TupleIndex(first, 2), pb.TupleIndex(second, 2));
  BValue received = pb.ReceiveIf(
      input, pb.AfterAll({pb.TupleIndex(first, 0), pb.TupleIndex(second, 0)}),
      valid);
  pb.SendIf(output, pb.TupleIndex(received, 0), valid,
            pb.TupleIndex(received, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions scheduling_options = GetSchedulingOptions();
  CodegenOptions codegen_options = GetCodegenOptions();

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(proc, codegen_options, scheduling_options));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 20, {{"rst", 0}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 0, {{"rst", 1}}, inputs));

  ChannelSource source = ChannelSource("_req_r", "_req_r_vld", "_req_r_rdy",
                                       /*io_probability=*/1.0, block);

  XLS_ASSERT_OK(source.SetDataSequence({3}));

  ChannelSink sink = ChannelSink("_resp_s", "_resp_s_vld", "_resp_s_rdy",
                                 /*io_probability=*/1.0, block);

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(&source, 1), absl::MakeSpan(&sink, 1), inputs,
          codegen_options.reset()));

  EXPECT_THAT(sink.GetOutputSequenceAsUint64(), IsOkAndHolds(ElementsAre(3)));
}

TEST_P(PeekOperationTestFixture, OnePeekTwoRecvs) {
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  BSendChannel output = pb.AddOutputChannel(
      "_resp_s", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kReadyValid);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  output.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue token = pb.AfterAll({});
  BValue peek = pb.Peek(input, token);
  BValue peek_token = pb.TupleIndex(peek, 0);
  BValue valid = pb.TupleIndex(peek, 2);
  BValue large = pb.UGt(pb.TupleIndex(peek, 1), pb.Literal(UBits(4, 32)));
  // The receives are mutually exclusive. Large packets are increased by ten.
  BValue large_received = pb.ReceiveIf(input, peek_token, pb.And(valid, large));
  BValue small_received =
      pb.ReceiveIf(input, peek_token, pb.And(valid, pb.Not(large)));
  BValue data = pb.Select(large, {pb.TupleIndex(small_received, 1),
                                  pb.Add(pb.TupleIndex(large_received, 1),
                                         pb.Literal(UBits(10, 32)))});
  pb.SendIf(output,
            pb.AfterAll({pb.TupleIndex(large_received, 0),
                         pb.TupleIndex(small_received, 0)}),
            valid, data);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  SchedulingOptions scheduling_options = GetSchedulingOptions();
  CodegenOptions codegen_options = GetCodegenOptions();

  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block, ConvertToBlock(proc, codegen_options, scheduling_options));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 20, {{"rst", 0}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 0, {{"rst", 1}}, inputs));

  ChannelSource source = ChannelSource("_req_r", "_req_r_vld", "_req_r_rdy",
                                       /*io_probability=*/1.0, block);

  XLS_ASSERT_OK(source.SetDataSequence({5, 3}));

  ChannelSink sink = ChannelSink("_resp_s", "_resp_s_vld", "_resp_s_rdy",
                                 /*io_probability=*/1.0, block);

  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, absl::MakeSpan(&source, 1), absl::MakeSpan(&sink, 1), inputs,
          codegen_options.reset()));

  EXPECT_THAT(sink.GetOutputSequenceAsUint64(),
              IsOkAndHolds(ElementsAre(15, 3)));
}

// A peek drives no ready signal, so it must not trigger the "valid data not
// ready" assertion while a receive in the same stage takes the data.
TEST_P(PeekOperationTestFixture, PeekThenReceiveValidDataDoesNotAssert) {
  auto package = CreatePackage();
  ProcBuilder pb(NewStyleProc{}, "Peek", package.get());
  BReceiveChannel input = pb.AddInputChannel(
      "_req_r", package->GetBitsType(32), ChannelKind::kStreaming,
      ChannelStrictness::kProvenMutuallyExclusive, FlowControl::kValidData);
  input.channel_interface()->SetFlopKind(FlopKind::kNone);
  BValue peek = pb.Peek(input, pb.AfterAll({}));
  pb.Receive(input, pb.TupleIndex(peek, 0));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  CodegenOptions codegen_options = GetCodegenOptions();
  codegen_options.assert_on_valid_data_not_ready(true);
  XLS_ASSERT_OK_AND_ASSIGN(
      Block * block,
      ConvertToBlock(proc, codegen_options, GetSchedulingOptions()));

  std::vector<absl::flat_hash_map<std::string, uint64_t>> inputs;
  XLS_ASSERT_OK(SetSignalsOverCycles(
      0, 5, {{"rst", 0}, {"_req_r", 5}, {"_req_r_vld", 1}}, inputs));
  XLS_ASSERT_OK(SetSignalsOverCycles(0, 0, {{"rst", 1}}, inputs));
  XLS_ASSERT_OK_AND_ASSIGN(
      BlockIOResultsAsUint64 results,
      InterpretChannelizedSequentialBlockWithUint64(
          block, /*channel_sources=*/{}, /*channel_sinks=*/{}, inputs,
          codegen_options.reset()));
  EXPECT_THAT(results.interpreter_events.GetAssertMessages(), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(PipelinedPeekOperationBlockConversionTests,
                         PeekOperationTestFixture,
                         /*stage_count=*/testing::Values(1, 2, 3),
                         PeekOperationTestFixture::PrintToStringParamName);

}  // namespace
}  // namespace verilog
}  // namespace xls
