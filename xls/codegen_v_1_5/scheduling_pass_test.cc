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

#include "xls/codegen_v_1_5/scheduling_pass.h"

#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/pass_test_base.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/package.h"
#include "xls/ir/verifier.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/pipeline_schedule.pb.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/scheduling_result.h"
#include "xls/tools/schedule.h"

namespace xls::codegen {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class SchedulingPassTest : public PassTestBase<SchedulingPass> {
 protected:
  SchedulingPassTest() : PassTestBase("scheduling_pass_test") {}
};

TEST_F(SchedulingPassTest, SimpleFunction) {
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string output, RunPassAndRoundTripIrText(
                              R"(
package test

top fn __test__f(a: bits[32] id=1, b: bits[32] id=2, c: bits[32] id=3, d: bits[32] id=4) -> bits[32] {
  umul.5: bits[32] = umul(a, b, id=5)
  umul.6: bits[32] = umul(c, d, id=6)
  ret add.7: bits[32] = add(umul.5, umul.6, id=7)
}
)",
                              /*expect_change=*/true, verilog::CodegenOptions(),
                              SchedulingOptions().pipeline_stages(2)));

  ExpectEqualToGoldenFile(output);
}

TEST_F(SchedulingPassTest, SimpleProcWithProcScopedChannels) {
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string output, RunPassAndRoundTripIrText(
                              R"(
package test

top proc __test__P_0_next<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state: bits[32], init={0}) {
  chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  after_all.5: token = after_all(id=5)
  literal.3: bits[1] = literal(value=1, id=3)
  receive.6: (token, bits[32]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
  tok: token = tuple_index(receive.6, index=0, id=8)
  receive.10: (token, bits[32]) = receive(tok, predicate=literal.3, channel=b, id=10)
  a_value: bits[32] = tuple_index(receive.6, index=1, id=9)
  b_value: bits[32] = tuple_index(receive.10, index=1, id=13)
  umul.14: bits[32] = umul(a_value, b_value, id=14)
  __state: bits[32] = state_read(state_element=__state, id=2)
  tok__1: token = tuple_index(receive.10, index=0, id=12)
  result_value: bits[32] = add(umul.14, __state, id=15)
  __token: token = literal(value=token, id=1)
  tuple.4: () = tuple(id=4)
  tuple_index.7: token = tuple_index(receive.6, index=0, id=7)
  tuple_index.11: token = tuple_index(receive.10, index=0, id=11)
  send.16: token = send(tok__1, result_value, predicate=literal.3, channel=result, id=16)
  next_value.17: () = next_value(state_element=__state, value=result_value, id=17)
}
)",
                              /*expect_change=*/true, verilog::CodegenOptions(),
                              SchedulingOptions().pipeline_stages(2)));

  ExpectEqualToGoldenFile(output);
}

TEST_F(SchedulingPassTest, SimpleProcWithGlobalChannels) {
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string output, RunPassAndRoundTripIrText(
                              R"(
package test

chan test__a(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan test__b(bits[32], id=1, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan test__result(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

top proc __test__P_0_next(__state: bits[32], init={0}) {
  after_all.4: token = after_all(id=4)
  literal.3: bits[1] = literal(value=1, id=3)
  receive.5: (token, bits[32]) = receive(after_all.4, predicate=literal.3, channel=test__a, id=5)
  tok: token = tuple_index(receive.5, index=0, id=7)
  receive.9: (token, bits[32]) = receive(tok, predicate=literal.3, channel=test__b, id=9)
  a_value: bits[32] = tuple_index(receive.5, index=1, id=8)
  b_value: bits[32] = tuple_index(receive.9, index=1, id=12)
  umul.13: bits[32] = umul(a_value, b_value, id=13)
  __state: bits[32] = state_read(state_element=__state, id=2)
  tok__1: token = tuple_index(receive.9, index=0, id=11)
  result_value: bits[32] = add(umul.13, __state, id=14)
  __token: token = literal(value=token, id=1)
  tuple_index.6: token = tuple_index(receive.5, index=0, id=6)
  tuple_index.10: token = tuple_index(receive.9, index=0, id=10)
  send.15: token = send(tok__1, result_value, predicate=literal.3, channel=test__result, id=15)
  next_value.16: () = next_value(state_element=__state, value=result_value, id=16)
}

)",
                              /*expect_change=*/true, verilog::CodegenOptions(),
                              SchedulingOptions().pipeline_stages(2)));

  ExpectEqualToGoldenFile(output);
}

TEST_F(SchedulingPassTest, MultiProcWithOneProcScheduled) {
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string output, RunPassAndRoundTripIrText(
                              R"(
package test

chan test__a(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan test__b(bits[32], id=1, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan test__result(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

proc __test2__P_0_next(__state: bits[32], init={0}) {
  __last_state: bits[32] = state_read(state_element=__state)
  next_value.100: () = next_value(state_element=__state, value=__last_state)
}

top proc __test__P_0_next(__state: bits[32], init={0}) {
  after_all.4: token = after_all(id=4)
  literal.3: bits[1] = literal(value=1, id=3)
  receive.5: (token, bits[32]) = receive(after_all.4, predicate=literal.3, channel=test__a, id=5)
  tok: token = tuple_index(receive.5, index=0, id=7)
  receive.9: (token, bits[32]) = receive(tok, predicate=literal.3, channel=test__b, id=9)
  a_value: bits[32] = tuple_index(receive.5, index=1, id=8)
  b_value: bits[32] = tuple_index(receive.9, index=1, id=12)
  umul.13: bits[32] = umul(a_value, b_value, id=13)
  __state: bits[32] = state_read(state_element=__state, id=2)
  tok__1: token = tuple_index(receive.9, index=0, id=11)
  result_value: bits[32] = add(umul.13, __state, id=14)
  __token: token = literal(value=token, id=1)
  tuple_index.6: token = tuple_index(receive.5, index=0, id=6)
  tuple_index.10: token = tuple_index(receive.9, index=0, id=10)
  send.15: token = send(tok__1, result_value, predicate=literal.3, channel=test__result, id=15)
  next_value.16: () = next_value(state_element=__state, value=result_value, id=16)
}

)",
                              /*expect_change=*/true, verilog::CodegenOptions(),
                              SchedulingOptions().pipeline_stages(2)));

  ExpectEqualToGoldenFile(output);
}

TEST_F(SchedulingPassTest, InvalidScheduleLeavesPackageIntactAndDumpable) {
  auto p = CreatePackage();
  FunctionBuilder fb("top_fn", p.get());
  BValue a = fb.Param("a", p->GetBitsType(8));
  BValue b = fb.Param("b", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top,
                           fb.BuildWithReturnValue(fb.Add(a, b)));
  XLS_ASSERT_OK(p->SetTop(top));

  PackageScheduleProto bad_schedule;
  auto& fn_schedule = (*bad_schedule.mutable_schedules())["top_fn"];
  fn_schedule.set_length(1);
  fn_schedule.add_stages()->add_timed_nodes()->set_node("nonexistent_node");

  BlockConversionPassOptions options{
      .codegen_options = verilog::CodegenOptions(),
      .package_schedule = std::move(bad_schedule),
  };
  PassResults results;
  BlockConversionContext context;
  EXPECT_THAT(SchedulingPass().Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("nonexistent_node")));

  // Package must remain uncorrupted and dumpable after a failed schedule load.
  EXPECT_FALSE(p->DumpIr().empty());
  EXPECT_EQ(p->functions().size(), 1);
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

TEST_F(SchedulingPassTest, InvalidScheduleLeavesEarlierValidFunctionIntact) {
  auto p = CreatePackage();
  FunctionBuilder valid_fb("valid_fn", p.get());
  BValue v_a = valid_fb.Param("a", p->GetBitsType(8));
  BValue v_b = valid_fb.Param("b", p->GetBitsType(8));
  BValue v_sum = valid_fb.Add(v_a, v_b);
  XLS_ASSERT_OK_AND_ASSIGN(Function * valid_fn,
                           valid_fb.BuildWithReturnValue(v_sum));

  FunctionBuilder bad_fb("bad_fn", p.get());
  BValue b_x = bad_fb.Param("x", p->GetBitsType(8));
  BValue b_y = bad_fb.Param("y", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * bad_fn,
                           bad_fb.BuildWithReturnValue(bad_fb.Add(b_x, b_y)));
  XLS_ASSERT_OK(p->SetTop(bad_fn));

  PackageScheduleProto schedule;
  auto& valid_schedule = (*schedule.mutable_schedules())["valid_fn"];
  valid_schedule.set_length(1);
  auto* valid_stage = valid_schedule.add_stages();
  valid_stage->add_timed_nodes()->set_node(v_a.node()->GetName());
  valid_stage->add_timed_nodes()->set_node(v_b.node()->GetName());
  valid_stage->add_timed_nodes()->set_node(v_sum.node()->GetName());

  auto& bad_schedule = (*schedule.mutable_schedules())["bad_fn"];
  bad_schedule.set_length(1);
  bad_schedule.add_stages()->add_timed_nodes()->set_node("nonexistent_node");

  BlockConversionPassOptions options{
      .codegen_options = verilog::CodegenOptions(),
      .package_schedule = std::move(schedule),
  };
  PassResults results;
  BlockConversionContext context;
  EXPECT_THAT(SchedulingPass().Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("nonexistent_node")));

  EXPECT_EQ(p->functions().size(), 2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * remaining_valid,
                           p->GetFunction("valid_fn"));
  EXPECT_EQ(remaining_valid, valid_fn);
  EXPECT_FALSE(remaining_valid->IsScheduled());
  XLS_ASSERT_OK_AND_ASSIGN(Function * remaining_bad, p->GetFunction("bad_fn"));
  EXPECT_EQ(remaining_bad, bad_fn);
  EXPECT_FALSE(remaining_bad->IsScheduled());
  EXPECT_FALSE(p->DumpIr().empty());
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

TEST_F(SchedulingPassTest, MultiFunctionWithOneFunctionScheduled) {
  auto p = CreatePackage();
  FunctionBuilder helper_fb("helper", p.get());
  BValue h_x = helper_fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           helper_fb.BuildWithReturnValue(helper_fb.Add(
                               h_x, helper_fb.Literal(UBits(1, 8)))));

  FunctionBuilder top_fb("top_fn", p.get());
  BValue a = top_fb.Param("a", p->GetBitsType(8));
  BValue b = top_fb.Param("b", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * top,
                           top_fb.BuildWithReturnValue(top_fb.Add(a, b)));
  XLS_ASSERT_OK(p->SetTop(top));

  TestDelayEstimator delay_estimator;
  XLS_ASSERT_OK_AND_ASSIGN(
      SchedulingResult scheduling_result,
      Schedule(p.get(), SchedulingOptions().opt_level(0).pipeline_stages(2),
               &delay_estimator));

  BlockConversionPassOptions options{
      .codegen_options = verilog::CodegenOptions(),
      .package_schedule = std::move(scheduling_result.package_schedule),
  };
  PassResults results;
  BlockConversionContext context;
  absl::StatusOr<bool> status =
      SchedulingPass().Run(p.get(), options, &results, context);
  EXPECT_THAT(status, IsOkAndHolds(true));
  EXPECT_FALSE(p->DumpIr().empty());
  XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * scheduled_top, p->GetFunction("top_fn"));
  EXPECT_TRUE(scheduled_top->IsScheduled());
  XLS_ASSERT_OK_AND_ASSIGN(Function * remaining_helper,
                           p->GetFunction("helper"));
  EXPECT_EQ(remaining_helper, helper);
  EXPECT_FALSE(remaining_helper->IsScheduled());
}

TEST_F(SchedulingPassTest, CombinationalModeSkipsNonTopFunctions) {
  auto p = CreatePackage();
  FunctionBuilder helper_fb("helper", p.get());
  BValue h_x = helper_fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           helper_fb.BuildWithReturnValue(helper_fb.Add(
                               h_x, helper_fb.Literal(UBits(1, 8)))));

  FunctionBuilder top_fb("top_fn", p.get());
  BValue a = top_fb.Param("a", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * top, top_fb.BuildWithReturnValue(top_fb.Invoke({a}, helper)));
  XLS_ASSERT_OK(p->SetTop(top));

  BlockConversionPassOptions options{
      .codegen_options = verilog::CodegenOptions().generate_combinational(true),
  };
  PassResults results;
  BlockConversionContext context;
  EXPECT_THAT(SchedulingPass().Run(p.get(), options, &results, context),
              IsOkAndHolds(true));
  EXPECT_FALSE(p->DumpIr().empty());
  XLS_ASSERT_OK(VerifyPackage(p.get(), {.incomplete_lowering = true}));

  XLS_ASSERT_OK_AND_ASSIGN(Function * scheduled_top, p->GetFunction("top_fn"));
  EXPECT_TRUE(scheduled_top->IsScheduled());
  XLS_ASSERT_OK_AND_ASSIGN(Function * remaining_helper,
                           p->GetFunction("helper"));
  EXPECT_EQ(remaining_helper, helper);
  EXPECT_FALSE(remaining_helper->IsScheduled());
}

TEST_F(SchedulingPassTest, RejectsInvokedFunctionWhenScheduledWithoutTop) {
  auto p = CreatePackage();
  FunctionBuilder helper_fb("helper", p.get());
  BValue h_x = helper_fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           helper_fb.BuildWithReturnValue(helper_fb.Add(
                               h_x, helper_fb.Literal(UBits(1, 8)))));

  FunctionBuilder caller_fb("caller", p.get());
  BValue a = caller_fb.Param("a", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * caller,
      caller_fb.BuildWithReturnValue(caller_fb.Invoke({a}, helper)));

  BlockConversionPassOptions options{
      .codegen_options = verilog::CodegenOptions().generate_combinational(true),
  };
  PassResults results;
  BlockConversionContext context;
  EXPECT_THAT(SchedulingPass().Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("non-FFI function `helper`")));

  EXPECT_EQ(p->functions().size(), 2);
  EXPECT_FALSE(helper->IsScheduled());
  EXPECT_FALSE(caller->IsScheduled());
  EXPECT_FALSE(p->DumpIr().empty());
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

TEST_F(SchedulingPassTest, RejectsInvokedFunctionWhenIncludedInSchedule) {
  auto p = CreatePackage();
  FunctionBuilder helper_fb("helper", p.get());
  BValue h_x = helper_fb.Param("x", p->GetBitsType(8));
  BValue h_lit = helper_fb.Literal(UBits(1, 8));
  BValue h_sum = helper_fb.Add(h_x, h_lit);
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           helper_fb.BuildWithReturnValue(h_sum));

  FunctionBuilder caller_fb("caller", p.get());
  BValue a = caller_fb.Param("a", p->GetBitsType(8));
  BValue inv = caller_fb.Invoke({a}, helper);
  XLS_ASSERT_OK_AND_ASSIGN(Function * caller,
                           caller_fb.BuildWithReturnValue(inv));
  XLS_ASSERT_OK(p->SetTop(caller));

  PackageScheduleProto schedule;
  auto& helper_schedule = (*schedule.mutable_schedules())["helper"];
  helper_schedule.set_length(1);
  auto* helper_stage = helper_schedule.add_stages();
  helper_stage->add_timed_nodes()->set_node(h_x.node()->GetName());
  helper_stage->add_timed_nodes()->set_node(h_lit.node()->GetName());
  helper_stage->add_timed_nodes()->set_node(h_sum.node()->GetName());

  BlockConversionPassOptions options{
      .codegen_options = verilog::CodegenOptions(),
      .package_schedule = std::move(schedule),
  };
  PassResults results;
  BlockConversionContext context;
  EXPECT_THAT(SchedulingPass().Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("non-FFI function `helper`")));

  EXPECT_EQ(p->functions().size(), 2);
  EXPECT_FALSE(helper->IsScheduled());
  EXPECT_FALSE(caller->IsScheduled());
  EXPECT_FALSE(p->DumpIr().empty());
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

}  // namespace
}  // namespace xls::codegen
