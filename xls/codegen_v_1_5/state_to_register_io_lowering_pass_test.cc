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

#include "xls/codegen_v_1_5/state_to_register_io_lowering_pass.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/codegen_v_1_5/pass_test_base.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/proc.h"
#include "xls/ir/register.h"
#include "xls/ir/scheduled_builder.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/passes/pass_base.h"
#include "xls/tools/codegen.h"

namespace m = ::xls::op_matchers;

namespace xls::codegen {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;

class StateToRegisterIoLoweringPassTest
    : public PassTestBase<StateToRegisterIoLoweringPass> {
 public:
  StateToRegisterIoLoweringPassTest()
      : PassTestBase("state_to_register_io_lowering_test") {}

 protected:
  // Attaches a source Proc, clock ("clk"), and synchronous reset ("rst") to
  // `sbb` and returns the non-owning source Proc pointer.
  absl::StatusOr<Proc*> InitProcBlock(ScheduledBlockBuilder& sbb,
                                      bool active_low = false) {
    auto owned_source = std::make_unique<Proc>(
        absl::StrCat("__", TestName(), "_src"), sbb.package());
    Proc* source = owned_source.get();
    sbb.SetSource(std::move(owned_source));
    XLS_RETURN_IF_ERROR(sbb.block()->AddClockPort("clk"));
    sbb.ResetPort(
        "rst", ResetBehavior{.asynchronous = false, .active_low = active_low});
    return source;
  }

  BlockConversionPassOptions DefaultResetOptions(bool active_low = false,
                                                 bool reset_data_path = false) {
    BlockConversionPassOptions options;
    options.codegen_options.clock_name("clk").reset(
        "rst", /*asynchronous=*/false, active_low, reset_data_path);
    return options;
  }
};

TEST_F(StateToRegisterIoLoweringPassTest, SimpleFunction) {
  constexpr std::string_view kInput = R"(package test

top scheduled_block __test__f(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source fn __test__f__src(a: bits[32] id=1, b: bits[32] id=2, c: bits[32] id=3, d: bits[32] id=4) -> bits[32] {
  }
  a: bits[32] = param(name=a, id=1)
  b: bits[32] = param(name=b, id=2)
  c: bits[32] = param(name=c, id=3)
  d: bits[32] = param(name=d, id=4)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=9)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=10)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=11)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=17)
    umul.5: bits[32] = umul(a, b, id=5)
    umul.6: bits[32] = umul(c, d, id=6)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=12)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=13)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=14)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=15)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=18)
    add.7: bits[32] = add(umul.5, umul.6, id=7)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=16)
  }
  rst: bits[1] = input_port(name=rst, id=8)
  ret add.7
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(
      std::string output,
      RunPassAndRoundTripIrText(kInput, /*expect_change=*/false));
  EXPECT_EQ(output, kInput);
}

TEST_F(StateToRegisterIoLoweringPassTest, SimpleProcWithProcScopedChannels) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state: bits[32], init={0}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=20)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=21)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=22)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=28)
    after_all.5: token = after_all(id=5)
    receive.6: (token, bits[32]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[32]) = receive(tok, predicate=literal.3, channel=b, id=10)
    a_value: bits[32] = tuple_index(receive.6, index=1, id=9)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    b_value: bits[32] = tuple_index(receive.10, index=1, id=13)
    umul.14: bits[32] = umul(a_value, b_value, id=14)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=23)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=24)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=25)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=26)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=29)
    __state: bits[32] = state_read(state_element=__state, id=2)
    result_value: bits[32] = add(umul.14, __state, id=15)
    send.16: token = send(tok__1, result_value, predicate=literal.3, channel=result, id=16)
    next_value.17: () = next_value(state_element=__state, value=result_value, id=17)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=27)
  }
  rst: bits[1] = input_port(name=rst, id=19)
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, SimpleProcWithGlobalChannels) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output,
                           RunPassAndRoundTripIrText(R"(package test

chan test__a(bits[32], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan test__b(bits[32], id=1, kind=streaming, ops=receive_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)
chan test__result(bits[32], id=2, kind=streaming, ops=send_only, flow_control=ready_valid, strictness=proven_mutually_exclusive)

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src(__state: bits[32], init={0}) {
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=19)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=20)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=21)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=27)
    after_all.4: token = after_all(id=4)
    receive.5: (token, bits[32]) = receive(after_all.4, predicate=literal.3, channel=test__a, id=5)
    tok: token = tuple_index(receive.5, index=0, id=7)
    receive.9: (token, bits[32]) = receive(tok, predicate=literal.3, channel=test__b, id=9)
    a_value: bits[32] = tuple_index(receive.5, index=1, id=8)
    tok__1: token = tuple_index(receive.9, index=0, id=11)
    b_value: bits[32] = tuple_index(receive.9, index=1, id=12)
    umul.13: bits[32] = umul(a_value, b_value, id=13)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=22)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=23)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=24)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=25)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=28)
    __state: bits[32] = state_read(state_element=__state, id=2)
    result_value: bits[32] = add(umul.13, __state, id=14)
    send.15: token = send(tok__1, result_value, predicate=literal.3, channel=test__result, id=15)
    next_value.16: () = next_value(state_element=__state, value=result_value, id=16)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=26)
  }
  rst: bits[1] = input_port(name=rst, id=18)
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, SimpleProcWithCrossStageState) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state: bits[32], init={0}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=20)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=21)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    after_all.5: token = after_all(id=5)
    receive.6: (token, bits[32]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[32]) = receive(tok, predicate=literal.3, channel=b, id=10)
    a_value: bits[32] = tuple_index(receive.6, index=1, id=9)
    b_value: bits[32] = tuple_index(receive.10, index=1, id=13)
    umul.14: bits[32] = umul(a_value, b_value, id=14)
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=22)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=33)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=23)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=24)
  rst: bits[1] = input_port(name=rst, id=19)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=25)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    __state: bits[32] = state_read(state_element=__state, id=2)
    result_value: bits[32] = add(umul.14, __state, id=15)
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=26)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=34)
    send.16: token = send(tok__1, result_value, predicate=literal.3, channel=result, id=16)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=27)
  }
  stage_inputs_valid_2: bits[1] = literal(value=1, id=28)
  stage_outputs_ready_2: bits[1] = literal(value=1, id=29)
  controlled_stage(stage_inputs_valid_2, stage_outputs_ready_2) {
    active_inputs_valid active_inputs_valid_2: bits[1] = literal(value=1, id=30)
    active_outputs_ready active_outputs_ready_2: bits[1] = literal(value=1, id=35)
    next_value.17: () = next_value(state_element=__state, value=result_value, id=17)
    ret stage_outputs_valid_2: bits[1] = and(stage_inputs_valid_2, active_inputs_valid_2, id=32)
  }
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, ProcWithCrossStageTokenState) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state: token, init={token}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=20)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=21)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    after_all.5: token = after_all(id=5)
    receive.6: (token, bits[32]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[32]) = receive(tok, predicate=literal.3, channel=b, id=10)
    a_value: bits[32] = tuple_index(receive.6, index=1, id=9)
    b_value: bits[32] = tuple_index(receive.10, index=1, id=13)
    umul.14: bits[32] = umul(a_value, b_value, id=14)
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=22)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=33)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=23)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=24)
  rst: bits[1] = input_port(name=rst, id=19)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=25)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    __state: token = state_read(state_element=__state, id=2)
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=26)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=34)
    send.16: token = send(tok__1, umul.14, predicate=literal.3, channel=result, id=16)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=27)
  }
  stage_inputs_valid_2: bits[1] = literal(value=1, id=28)
  stage_outputs_ready_2: bits[1] = literal(value=1, id=29)
  controlled_stage(stage_inputs_valid_2, stage_outputs_ready_2) {
    active_inputs_valid active_inputs_valid_2: bits[1] = literal(value=1, id=30)
    active_outputs_ready active_outputs_ready_2: bits[1] = literal(value=1, id=35)
    next_value.17: () = next_value(state_element=__state, value=tok, id=17)
    ret stage_outputs_valid_2: bits[1] = and(stage_inputs_valid_2, active_inputs_valid_2, id=32)
  }
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest,
       SimpleProcWithCrossStagePredicatedState) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state: bits[32], init={0}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  stage_inputs_valid_0: bits[1] = literal(value=1, id=36)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=37)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=38)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=44)
    after_all.5: token = after_all(id=5)
    literal.3: bits[1] = literal(value=1, id=3)
    receive.6: (token, bits[32]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[32]) = receive(tok, predicate=literal.3, channel=b, id=10)
    a_value: bits[32] = tuple_index(receive.6, index=1, id=9)
    b_value: bits[32] = tuple_index(receive.10, index=1, id=13)
    literal.15: bits[32] = literal(value=1, id=15)
    ugt.16: bits[1] = ugt(a_value, literal.15, id=16)
    literal.17: bits[32] = literal(value=52, id=17)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=39)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=40)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=41)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=42)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=45)
    __state: bits[32] = state_read(state_element=__state, predicate=ugt.16, id=2)
    __token: token = literal(value=token, id=1)
    tuple.4: () = tuple(id=4)
    tuple_index.7: token = tuple_index(receive.6, index=0, id=7)
    tuple_index.11: token = tuple_index(receive.10, index=0, id=11)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    umul.14: bits[32] = umul(a_value, b_value, id=14)
    sel.18: bits[32] = sel(ugt.16, cases=[literal.17, __state], id=18)
    result_value: bits[32] = add(umul.14, sel.18, id=19)
    literal.21: bits[32] = literal(value=1, id=21)
    ugt.22: bits[1] = ugt(b_value, literal.21, id=22)
    literal.23: bits[32] = literal(value=42, id=23)
    sel.24: bits[32] = sel(ugt.22, cases=[literal.23, result_value], id=24)
    send.20: token = send(tok__1, result_value, predicate=literal.3, channel=result, id=20)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=27)
  }
  stage_inputs_valid_2: bits[1] = literal(value=1, id=28)
  stage_outputs_ready_2: bits[1] = literal(value=1, id=29)
  controlled_stage(stage_inputs_valid_2, stage_outputs_ready_2) {
    active_inputs_valid active_inputs_valid_2: bits[1] = literal(value=1, id=30)
    active_outputs_ready active_outputs_ready_2: bits[1] = literal(value=1, id=46)
    next_value.25: () = next_value(state_element=__state, value=sel.24, predicate=ugt.22, id=25)
    ret stage_outputs_valid_2: bits[1] = and(stage_inputs_valid_2, active_inputs_valid_2, id=43)
  }
  rst: bits[1] = input_port(name=rst, id=35)
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, SimpleProcWithMultipleStateElements) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state_0: bits[32], __state_1: bits[32], init={0, 0}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=100)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=101)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=102)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=113)
    after_all.5: token = after_all(id=5)
    receive.31: (token, bits[32]) = receive(after_all.5, channel=a, id=31)
    tok: token = tuple_index(receive.31, index=0, id=8)
    receive.32: (token, bits[32]) = receive(tok, channel=b, id=32)
    a_value: bits[32] = tuple_index(receive.31, index=1, id=9)
    b_value: bits[32] = tuple_index(receive.32, index=1, id=13)
    umul.14: bits[32] = umul(a_value, b_value, id=14)
    __state_0: bits[32] = state_read(state_element=__state_0, id=41)
    add.17: bits[32] = add(umul.14, __state_0, id=17)
    __state_1: bits[32] = state_read(state_element=__state_1, id=43)
    tok__1: token = tuple_index(receive.32, index=0, id=12)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=103)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=104)
  rst: bits[1] = input_port(name=rst, id=105)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=106)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=107)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=114)
    result_value: bits[32] = add(add.17, __state_1, id=20)
    send.33: token = send(tok__1, result_value, channel=result, id=33)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=108)
  }
  stage_inputs_valid_2: bits[1] = literal(value=1, id=109)
  stage_outputs_ready_2: bits[1] = literal(value=1, id=110)
  controlled_stage(stage_inputs_valid_2, stage_outputs_ready_2) {
    active_inputs_valid active_inputs_valid_2: bits[1] = literal(value=1, id=111)
    active_outputs_ready active_outputs_ready_2: bits[1] = literal(value=1, id=115)
    next_value_23_0: () = next_value(state_element=__state_0, value=result_value, id=42)
    next_value_23_1: () = next_value(state_element=__state_1, value=result_value, id=44)
    ret stage_outputs_valid_2: bits[1] = and(stage_inputs_valid_2, active_inputs_valid_2, id=112)
  }
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, ProcWithNonZeroInitValue) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[32] in, b: bits[32] in, result: bits[32] out>(__state: bits[32], init={42}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=20)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=21)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=22)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=28)
    after_all.5: token = after_all(id=5)
    receive.6: (token, bits[32]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[32]) = receive(tok, predicate=literal.3, channel=b, id=10)
    a_value: bits[32] = tuple_index(receive.6, index=1, id=9)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    b_value: bits[32] = tuple_index(receive.10, index=1, id=13)
    umul.14: bits[32] = umul(a_value, b_value, id=14)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=23)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=24)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=25)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=26)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=29)
    __state: bits[32] = state_read(state_element=__state, id=2)
    result_value: bits[32] = add(umul.14, __state, id=15)
    send.16: token = send(tok__1, result_value, predicate=literal.3, channel=result, id=16)
    next_value.17: () = next_value(state_element=__state, value=result_value, id=17)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=27)
  }
  rst: bits[1] = input_port(name=rst, id=19)
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, ProcWithTupleState) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[24] in, b: bits[24] in, result: bits[24] out>(__state: (bits[1], bits[24]), init={(1, 5)}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=20)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=21)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=22)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=28)
    after_all.5: token = after_all(id=5)
    receive.6: (token, bits[24]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[24]) = receive(tok, predicate=literal.3, channel=b, id=10)
    a_value: bits[24] = tuple_index(receive.6, index=1, id=9)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    b_value: bits[24] = tuple_index(receive.10, index=1, id=13)
    umul.14: bits[24] = umul(a_value, b_value, id=14)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=23)
  }
  stage_inputs_valid_1: bits[1] = literal(value=1, id=24)
  stage_outputs_ready_1: bits[1] = literal(value=1, id=25)
  controlled_stage(stage_inputs_valid_1, stage_outputs_ready_1) {
    active_inputs_valid active_inputs_valid_1: bits[1] = literal(value=1, id=26)
    active_outputs_ready active_outputs_ready_1: bits[1] = literal(value=1, id=29)
    __state: (bits[1], bits[24]) = state_read(state_element=__state, id=2)
    state_bits: bits[24] = tuple_index(__state, index=1, id=200)
    result_value: bits[24] = add(umul.14, state_bits, id=15)
    send.16: token = send(tok__1, result_value, predicate=literal.3, channel=result, id=16)
    literal.201: bits[1] = literal(value=1, id=201)
    tuple.202: (bits[1], bits[24]) = tuple(literal.201, result_value, id=202)
    next_value.17: () = next_value(state_element=__state, value=tuple.202, id=17)
    ret stage_outputs_valid_1: bits[1] = and(stage_inputs_valid_1, active_inputs_valid_1, id=27)
  }
  rst: bits[1] = input_port(name=rst, id=19)
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, ProcWithMultiTokenTupleState) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string output, RunPassAndRoundTripIrText(R"(
package test

top scheduled_block __test__P_0_next(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  source proc __test__P_0_next__src<a: bits[24] in, b: bits[24] in, result: bits[24] out>(__state: (token, token), init={(token, token)}) {
    chan_interface a(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface b(direction=receive, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
    chan_interface result(direction=send, kind=streaming, strictness=proven_mutually_exclusive, flow_control=ready_valid, flop_kind=none)
  }
  literal.3: bits[1] = literal(value=1, id=3)
  stage_inputs_valid_0: bits[1] = literal(value=1, id=20)
  stage_outputs_ready_0: bits[1] = literal(value=1, id=21)
  controlled_stage(stage_inputs_valid_0, stage_outputs_ready_0) {
    active_inputs_valid active_inputs_valid_0: bits[1] = literal(value=1, id=22)
    active_outputs_ready active_outputs_ready_0: bits[1] = literal(value=1, id=28)
    __state: (token, token) = state_read(state_element=__state, id=2)
    after_all.5: token = after_all(id=5)
    receive.6: (token, bits[24]) = receive(after_all.5, predicate=literal.3, channel=a, id=6)
    tok: token = tuple_index(receive.6, index=0, id=8)
    receive.10: (token, bits[24]) = receive(tok, predicate=literal.3, channel=b, id=10)
    tok__1: token = tuple_index(receive.10, index=0, id=12)
    tuple.202: (token, token) = tuple(tok, tok__1, id=202)
    next_value.17: () = next_value(state_element=__state, value=tuple.202, id=17)
    ret stage_outputs_valid_0: bits[1] = and(stage_inputs_valid_0, active_inputs_valid_0, id=23)
  }
  rst: bits[1] = input_port(name=rst, id=19)
}
)"));

  ExpectEqualToGoldenFile(output);
}

TEST_F(StateToRegisterIoLoweringPassTest, LiteralZeroPredicatedWriteIgnored) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue dead_val = sbb.InputPort("dead_val", p->GetBitsType(32));
  BValue live_val = sbb.InputPort("live_val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_unchanging,
      source->AppendStateElement("unchanging", Value(UBits(17, 32))));

  // Stage 0: read `acc`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc = sbb.SourceNode(sr_acc);
  sbb.OutputPort("out_acc", r_acc);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: statically disabled (`pred = 0`) write to `acc`, and read of
  // `unchanging` (so Stage 1 is not masked by `acc`'s Stage 0 RAW stall).
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_unchanging = sbb.SourceNode(sr_unchanging);
  BValue out_unchanging = sbb.OutputPort("out_unchanging", r_unchanging);
  sbb.Next(r_acc, dead_val, /*pred=*/sbb.Literal(UBits(0, 1)));
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 2: single active write to `acc` and statically disabled (`pred = 0`)
  // sole write to `unchanging`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(r_acc, live_val);
  sbb.Next(r_unchanging, dead_val, /*pred=*/sbb.Literal(UBits(0, 1)));
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());

  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // The literal-0 write to `acc` is filtered out, leaving a direct single-arm
  // write of `live_val` with no `OneHotSelect` and no `pending_write` flop.
  EXPECT_THAT(sb->nodes(), Not(Contains(m::OneHotSelect())));
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("pending_write")))));
  XLS_ASSERT_OK_AND_ASSIGN(Register * acc_reg, sb->GetRegister("__acc"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * acc_rw,
                           sb->GetUniqueRegisterWrite(acc_reg));
  EXPECT_EQ(acc_rw->data(), live_val.node());

  // `unchanging` has only a literal-0 write, so its read folds directly to
  // `initial_value` (17) with no register allocation and no Stage 1 stall.
  EXPECT_FALSE(sb->GetRegister("__unchanging").ok());
  EXPECT_THAT(out_unchanging.node()->operand(0), m::Literal(UBits(17, 32)));
  EXPECT_THAT(sb->stages()[1].active_inputs_valid(), m::Literal(UBits(1, 1)));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       LiteralZeroPredicatedStateReadIgnored) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue live_val = sbb.InputPort("live_val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_acc0,
      source->AppendStateElement("acc", Value(UBits(0, 32))));
  StateElement* acc_se = sr_acc0->state_element();
  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_dead_only,
      source->AppendStateElement("dead_only", Value(UBits(0, 32))));
  StateElement* dead_only_se = sr_dead_only->state_element();

  // Stage 0: active read of `acc`, and statically disabled (`pred = 0`) sole
  // read of `dead_only`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc0 = sbb.SourceNode(sr_acc0);
  BValue r_dead_only = sbb.StateRead(BStateElement(dead_only_se),
                                     /*predicate=*/sbb.Literal(UBits(0, 1)));
  BValue out_acc = sbb.OutputPort("out_acc", r_acc0);
  BValue out_dead_only = sbb.OutputPort("out_dead_only", r_dead_only);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: active write to `acc`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(acc_se), live_val);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 2: statically disabled (`pred = 0`) late read of `acc` (must not
  // trigger a WAR `pending_read` scoreboard or stall Stage 1) and active write
  // to `dead_only` (dropped because `dead_only` has no active reads).
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc2_disabled =
      sbb.StateRead(BStateElement(acc_se),
                    /*predicate=*/sbb.Literal(UBits(0, 1)));
  BValue out_disabled = sbb.OutputPort("out_disabled", r_acc2_disabled);
  sbb.Next(BStateElement(dead_only_se), live_val);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());

  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // `acc`'s disabled Stage 2 read does not emit a `pending_read` register or
  // WAR-stall Stage 1, and shares `__acc` for SSA consistency.
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("pending_read")))));
  EXPECT_THAT(sb->stages()[1].active_inputs_valid(), m::Literal(UBits(1, 1)));
  EXPECT_THAT(out_disabled.node()->operand(0), m::RegisterRead("__acc"));
  EXPECT_THAT(out_acc.node()->operand(0), m::RegisterRead("__acc"));

  // `dead_only` has no active reads, so it allocates no state or scoreboard
  // registers and adds no Stage 2 RAW stall to Stage 0 (Stage 0 only stalls on
  // `acc`'s Stage 1 write).
  EXPECT_FALSE(sb->GetRegister("__dead_only").ok());
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("dead_only")))));
  EXPECT_THAT(out_dead_only.node()->operand(0), m::Literal(UBits(0, 32)));
  EXPECT_THAT(sb->stages()[0].active_inputs_valid(),
              m::Not(sb->stages()[1].inputs_valid()));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       PipelinedLiteralZeroPredicateOmitsScoreboardRegister) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue dead_val = sbb.InputPort("dead_val", p->GetBitsType(32));
  BValue live_val = sbb.InputPort("live_val", p->GetBitsType(32));
  BValue en = sbb.InputPort("en", p->GetBitsType(1));

  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_unchanging,
      source->AppendStateElement("unchanging", Value(UBits(23, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_multi,
      source->AppendStateElement("multi", Value(UBits(0, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_dead_read,
      source->AppendStateElement("dead_read", Value(UBits(0, 32))));

  // Stage 0: unconditional read of `unchanging`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_unchanging = sbb.SourceNode(sr_unchanging);
  BValue out_unchanging = sbb.OutputPort("out_unchanging", r_unchanging);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Construct an unconditional unreset pipeline register `p0_dead_pred` driven
  // by `Literal(0)` between stages so Stage 1 accesses can read it before
  // `sbb.Build()`.
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * pipe_reg,
      sbb.block()->AddRegister("p0_dead_pred", p->GetBitsType(1),
                               /*reset_value=*/std::nullopt));
  XLS_ASSERT_OK_AND_ASSIGN(Node * stage0_done,
                           sbb.block()->GetOrCreateStageDone(0));
  sbb.RegisterWrite(pipe_reg, sbb.Literal(UBits(0, 1)),
                    sbb.SourceNode(stage0_done), /*reset=*/std::nullopt,
                    SourceInfo(), "p0_dead_pred_write");

  // Stage 1: pipelined-0 `Next`s on `unchanging` and `multi`, plus pipelined-0
  // `StateRead`s on `multi` and `dead_read`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue pipe_rr = sbb.RegisterRead(pipe_reg, SourceInfo(), "p0_dead_pred");
  sbb.Next(r_unchanging, dead_val, /*pred=*/pipe_rr);
  sbb.Next(BStateElement(sr_multi->state_element()), dead_val,
           /*pred=*/pipe_rr);
  BValue r_multi_s1_dead =
      sbb.StateRead(BStateElement(sr_multi->state_element()),
                    /*predicate=*/pipe_rr);
  sbb.OutputPort("out_multi_s1_dead", r_multi_s1_dead);
  BValue r_dead_only_s1 =
      sbb.StateRead(BStateElement(sr_dead_read->state_element()),
                    /*predicate=*/pipe_rr);
  sbb.OutputPort("out_dead_read", r_dead_only_s1);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 2: active read + active predicated write on `multi`, and active write
  // on `dead_read`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_multi = sbb.SourceNode(sr_multi);
  sbb.OutputPort("out_multi", r_multi);
  sbb.Next(r_multi, live_val, /*pred=*/en);
  sbb.Next(BStateElement(sr_dead_read->state_element()), live_val, /*pred=*/en);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());

  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // Unwrapping `p0_dead_pred` filters all pipelined-0 accesses cleanly:
  // - No scoreboard registers, no `OneHotSelect`, and no stage hazard gates.
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("pending_write")))));
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("pending_read")))));
  EXPECT_THAT(sb->nodes(), Not(Contains(m::OneHotSelect())));
  EXPECT_THAT(sb->stages()[0].active_inputs_valid(), m::Literal(UBits(1, 1)));
  EXPECT_THAT(sb->stages()[1].active_inputs_valid(), m::Literal(UBits(1, 1)));

  // - `unchanging` folds directly to `initial_value` (23) with no register.
  EXPECT_FALSE(sb->GetRegister("__unchanging").ok());
  EXPECT_THAT(out_unchanging.node()->operand(0), m::Literal(UBits(23, 32)));

  // - `multi` has only its Stage 2 active write (`live_val`).
  XLS_ASSERT_OK_AND_ASSIGN(Register * multi_reg, sb->GetRegister("__multi"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * multi_rw,
                           sb->GetUniqueRegisterWrite(multi_reg));
  EXPECT_EQ(multi_rw->data(), live_val.node());

  // - `dead_read` has no active reads, so no state register is allocated.
  EXPECT_FALSE(sb->GetRegister("__dead_read").ok());

  // Verify the dumped IR parses and verifies cleanly.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> round_tripped,
                           Parser::ParsePackageNoVerify(p->DumpIr()));
  XLS_EXPECT_OK(
      VerifyPackage(round_tripped.get(), {.incomplete_lowering = true}));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       NextStageRawHazardsWithSameStagePredicates) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue sel_a = sbb.InputPort("sel_a", p->GetBitsType(1));
  BValue sel_b = sbb.InputPort("sel_b", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_s0, source->AppendStateElement(
                                                  "st0", Value(UBits(0, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_s1, source->AppendStateElement(
                                                  "st1", Value(UBits(0, 32))));

  // Stage 0: compute same-stage predicates `p_a`, `p_b`, `p_c`, and perform
  // two predicated reads of `st0` (multi-predicate DisjoinPredicates) plus a
  // predicated read of `st1` (second hazard gate on the same stage).
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue p_a = sbb.And(sel_a, sel_b);
  BValue p_b = sbb.Or(sel_a, sel_b);
  BValue p_c = sbb.Not(sel_a);
  BValue r_st0_a = sbb.StateRead(BStateElement(sr_s0->state_element()), p_a);
  BValue r_st0_b = sbb.StateRead(BStateElement(sr_s0->state_element()), p_b);
  BValue r_st1 = sbb.StateRead(BStateElement(sr_s1->state_element()), p_c);
  sbb.OutputPort("out", sbb.Add(sbb.Add(r_st0_a, r_st0_b), r_st1));
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: unconditional writes to both `st0` and `st1`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(sr_s0->state_element()), val);
  sbb.Next(BStateElement(sr_s1->state_element()), val);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // Unconditional Stage 1 writes fold to `stage_inputs_valid_1` without
  // allocating scoreboard flops, and Stage 0 gates `active_inputs_valid` on
  // both `~s1_valid | ~(p_a | p_b)` (for `st0`) and `~s1_valid | ~p_c` (for
  // `st1`), staged in Stage 0 so dumped IR round-trips cleanly.
  Node* s1_valid = sb->stages()[1].inputs_valid();
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("pending_write")))));
  EXPECT_THAT(
      sb->stages()[0].active_inputs_valid(),
      m::And(m::Or(m::Not(s1_valid), m::Not(m::Or(p_a.node(), p_b.node()))),
             m::Or(m::Not(s1_valid), m::Not(p_c.node()))));
  EXPECT_TRUE(sb->IsStaged(sb->stages()[0].active_inputs_valid()));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> round_tripped,
                           Parser::ParsePackageNoVerify(p->DumpIr()));
  XLS_EXPECT_OK(
      VerifyPackage(round_tripped.get(), {.incomplete_lowering = true}));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       ClockGatedPipelinePredicateFoldsConservatively) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue gate_cond = sbb.InputPort("gate_cond", p->GetBitsType(1));
  BValue raw_en = sbb.InputPort("raw_en", p->GetBitsType(1));
  BValue live_val = sbb.InputPort("live_val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));

  // Stage 0: unconditional read of `acc`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc = sbb.SourceNode(sr_acc);
  sbb.OutputPort("out_acc", r_acc);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Construct a clock-gated (`kObservableGate`) pipeline register between
  // stages whose load_enable is `stage0_done & gate_cond`.
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * gated_reg,
      sbb.block()->AddRegister("p0_gated_en", p->GetBitsType(1),
                               /*reset_value=*/std::nullopt));
  XLS_ASSERT_OK_AND_ASSIGN(Node * stage0_done,
                           sbb.block()->GetOrCreateStageDone(0));
  BValue gated_le = sbb.And(sbb.SourceNode(stage0_done), gate_cond);
  sbb.RegisterWrite(gated_reg, raw_en, gated_le, /*reset=*/std::nullopt,
                    SourceInfo(), "p0_gated_en_write");

  // Stage 1: write predicated on `p0_gated_en`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue gated_rr = sbb.RegisterRead(gated_reg, SourceInfo(), "p0_gated_en");
  sbb.Next(r_acc, live_val, /*pred=*/gated_rr);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());

  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // Clock-gated `p0_gated_en` can retain a stale `1` when `gate_cond` is 0, so
  // lowering must neither reuse it as a scoreboard register nor unwrap it to
  // `raw_en`; it conservatively folds `in_flight_write[1]` to
  // `stage_inputs_valid_1` (no `acc_pending_write` flop).
  EXPECT_TRUE(sb->IsStaged(gated_rr.node()));
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("acc_pending_write")))));
  EXPECT_THAT(sb->stages()[0].active_inputs_valid(),
              m::Not(sb->stages()[1].inputs_valid()));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       DisabledStateReadUsedAsNextValueIsConsistent) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));

  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_acc,
      source->AppendStateElement("acc", Value(UBits(42, 32))));
  StateElement* acc_se = sr_acc->state_element();

  // Stage 0: disabled read (`pred = 0`) of `acc` earlier than the active read.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_dead =
      sbb.StateRead(BStateElement(acc_se), sbb.Literal(UBits(0, 1)));
  BValue out_dead = sbb.OutputPort("out_dead", r_dead);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: active read of `acc` and unconditional `Next(acc, r_dead)`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_live = sbb.SourceNode(sr_acc);
  BValue out_live = sbb.OutputPort("out_live", r_live);
  sbb.Next(BStateElement(acc_se), r_dead);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // `Next(acc, r_dead)` is a no-op self-write, so `acc` has no active writes:
  // both `r_dead` and `r_live` fold directly to `initial_value` (42) with no
  // `__acc` register and no hazards.
  EXPECT_FALSE(sb->GetRegister("__acc").ok());
  EXPECT_THAT(out_dead.node()->operand(0), m::Literal(UBits(42, 32)));
  EXPECT_THAT(out_live.node()->operand(0), m::Literal(UBits(42, 32)));
  EXPECT_THAT(sb->stages()[0].active_inputs_valid(), m::Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> round_tripped,
                           Parser::ParsePackageNoVerify(p->DumpIr()));
  XLS_EXPECT_OK(
      VerifyPackage(round_tripped.get(), {.incomplete_lowering = true}));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       DownstreamStateElementPredicateUsesLaterStageStateRead) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue p0 = sbb.InputPort("p0", p->GetBitsType(1));
  BValue w_en = sbb.InputPort("w_en", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(
      StateRead * sr_flag0,
      source->AppendStateElement("flag", Value(UBits(0, 1))));
  StateElement* flag_se = sr_flag0->state_element();
  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_flag2, source->AddStateRead(flag_se));
  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));

  // Stage 0 reads `flag` (`r_min = 0`).
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_flag0 = sbb.SourceNode(sr_flag0);
  sbb.OutputPort("out_flag0", sbb.And(p0, r_flag0));
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1 reads `acc`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc = sbb.SourceNode(sr_acc);
  sbb.OutputPort("out_acc", r_acc);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 2 reads `flag` again (`r = 2 > r_min`) and uses it to predicate
  // `Next(acc)`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_flag2 = sbb.SourceNode(sr_flag2);
  sbb.Next(BStateElement(flag_se), sbb.Literal(UBits(1, 1)), /*pred=*/w_en);
  sbb.Next(r_acc, val, /*pred=*/r_flag2);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());

  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  // Because `StateRead` replacement is deferred until after all state elements
  // build their scoreboards, lowering `acc` still sees `sr_flag2` in Stage 2
  // (> Stage 1) rather than `__flag` at `r_min = 0`. Thus `acc`'s Stage 1->2
  // scoreboard folds conservatively to `stage_inputs_valid_2` (no
  // `acc_pending_write` register) and directly gates Stage 1's
  // `active_inputs_valid` on `!stage_inputs_valid_2`.
  EXPECT_THAT(sb->nodes(),
              Not(Contains(m::RegisterRead(HasSubstr("acc_pending_write")))));
  EXPECT_THAT(sb->stages()[1].active_inputs_valid(),
              m::Not(sb->stages()[2].inputs_valid()));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       CrossStageWritesBehindUnconditionalReadSkipWawSquashing) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue p_early = sbb.InputPort("p_early", p->GetBitsType(1));
  BValue p_late = sbb.InputPort("p_late", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));

  // Stage 0: unconditional read of `acc` + early write `w_early`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc = sbb.SourceNode(sr_acc);
  sbb.Next(r_acc, val, /*pred=*/p_early, /*label=*/"w_early");
  sbb.OutputPort("out", r_acc);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: late write `w_late`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(r_acc, val, /*pred=*/p_late, /*label=*/"w_late");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Register * pw_reg,
                           sb->GetRegister("p0_acc_pending_write"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * pw_rw,
                           sb->GetUniqueRegisterWrite(pw_reg));
  // Stage 0's unconditional read already serializes `w_early` behind older
  // in-flight writes via RAW, so squashing is skipped and `pending_write`
  // latches `p_late` directly without a `~squash` gate.
  EXPECT_EQ(pw_rw->data(), p_late.node());
}

TEST_F(StateToRegisterIoLoweringPassTest,
       CrossStageWritesBehindCoveringPredicatedReadSkipWawSquashing) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue p_read = sbb.InputPort("p_read", p->GetBitsType(1));
  BValue p_early = sbb.InputPort("p_early", p->GetBitsType(1));
  BValue p_extra = sbb.InputPort("p_extra", p->GetBitsType(1));
  BValue p_late = sbb.InputPort("p_late", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));
  StateElement* acc_se = sr_acc->state_element();

  // Stage 0: predicated read covering `p_read | p_early`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc = sbb.StateRead(BStateElement(acc_se), sbb.Or(p_read, p_early));
  sbb.OutputPort("out", r_acc);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Pipeline `p_early` unconditionally from Stage 0 to Stage 1.
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * p0_early_reg,
      sbb.block()->AddRegister("p0_p_early", p->GetBitsType(1),
                               /*reset_value=*/std::nullopt));
  XLS_ASSERT_OK_AND_ASSIGN(Node * stage0_done,
                           sbb.block()->GetOrCreateStageDone(0));
  sbb.RegisterWrite(p0_early_reg, p_early, sbb.SourceNode(stage0_done),
                    /*reset=*/std::nullopt, SourceInfo(), "p0_p_early_write");

  // Stage 1: write predicated on `p0_p_early & p_extra` (implies Stage 0 read).
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue p0_early_rr =
      sbb.RegisterRead(p0_early_reg, SourceInfo(), "p0_p_early");
  sbb.Next(BStateElement(acc_se), val, /*pred=*/sbb.And(p0_early_rr, p_extra),
           /*label=*/"w_early");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 2: late write `w_late`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(acc_se), val, /*pred=*/p_late, /*label=*/"w_late");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Register * pw1_reg,
                           sb->GetRegister("p1_acc_pending_write"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * pw1_rw,
                           sb->GetUniqueRegisterWrite(pw1_reg));
  // Because Stage 0's read covers `p_early` (and therefore `p_early & p_extra`
  // in Stage 1), squashing is skipped and `p1_acc_pending_write` latches
  // `p_late` directly without a `~squash` gate.
  EXPECT_EQ(pw1_rw->data(), p_late.node());
}

TEST_F(StateToRegisterIoLoweringPassTest,
       CrossStageWritesBehindConjunctReadKeepWawSquashing) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue p_a = sbb.InputPort("p_a", p->GetBitsType(1));
  BValue p_b = sbb.InputPort("p_b", p->GetBitsType(1));
  BValue p_late = sbb.InputPort("p_late", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));
  StateElement* acc_se = sr_acc->state_element();

  // Stage 0: read predicated on `p_a & p_b` and early write predicated on
  // `p_a`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.OutputPort("out",
                 sbb.StateRead(BStateElement(acc_se), sbb.And(p_a, p_b)));
  sbb.Next(BStateElement(acc_se), val, p_a, /*label=*/"w_early");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: late write `w_late`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(acc_se), val, p_late, /*label=*/"w_late");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(StateToRegisterIoLoweringPass().Run(
                  p.get(), DefaultResetOptions(), &results, context),
              IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Register * pw_reg,
                           sb->GetRegister("p0_acc_pending_write"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * pw_rw,
                           sb->GetUniqueRegisterWrite(pw_reg));
  // `p_a` does not imply `p_a & p_b`, so the read's `And` must not be split
  // and squashing stays enabled.
  EXPECT_THAT(pw_rw->data(),
              m::And(m::Not(m::And(sb->stages()[0].stage_done(), p_a.node())),
                     p_late.node()));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       CrossStageWritesWithDisjunctEarlyWriteKeepWawSquashing) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue p_a = sbb.InputPort("p_a", p->GetBitsType(1));
  BValue p_b = sbb.InputPort("p_b", p->GetBitsType(1));
  BValue p_late = sbb.InputPort("p_late", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));
  StateElement* acc_se = sr_acc->state_element();

  // Stage 0: read predicated on `p_a` and early write predicated on `p_a |
  // p_b`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue early_pred = sbb.Or(p_a, p_b);
  sbb.OutputPort("out", sbb.StateRead(BStateElement(acc_se), p_a));
  sbb.Next(BStateElement(acc_se), val, early_pred, /*label=*/"w_early");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: late write `w_late`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(acc_se), val, p_late, /*label=*/"w_late");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(StateToRegisterIoLoweringPass().Run(
                  p.get(), DefaultResetOptions(), &results, context),
              IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Register * pw_reg,
                           sb->GetRegister("p0_acc_pending_write"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * pw_rw,
                           sb->GetUniqueRegisterWrite(pw_reg));
  // `p_a | p_b` does not imply `p_a`, so the write's `Or` must not be split
  // and squashing stays enabled.
  EXPECT_THAT(
      pw_rw->data(),
      m::And(m::Not(m::And(sb->stages()[0].stage_done(), early_pred.node())),
             p_late.node()));
}

TEST_F(StateToRegisterIoLoweringPassTest,
       ThreeStageWriteSquashingIrAndRoundTrip) {
  auto p = CreatePackage();
  ScheduledBlockBuilder sbb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * source, InitProcBlock(sbb));
  BValue p_read = sbb.InputPort("p_read", p->GetBitsType(1));
  BValue p_early = sbb.InputPort("p_early", p->GetBitsType(1));
  BValue p_mid = sbb.InputPort("p_mid", p->GetBitsType(1));
  BValue p_late = sbb.InputPort("p_late", p->GetBitsType(1));
  BValue val = sbb.InputPort("val", p->GetBitsType(32));

  XLS_ASSERT_OK_AND_ASSIGN(StateRead * sr_acc, source->AppendStateElement(
                                                   "acc", Value(UBits(0, 32))));
  StateElement* acc_se = sr_acc->state_element();

  // Stage 0: predicated read `acc` (`p_read`) and blind early write `w_early`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  BValue r_acc = sbb.StateRead(BStateElement(acc_se), /*predicate=*/p_read);
  sbb.Next(BStateElement(acc_se), val, /*pred=*/p_early, /*label=*/"w_early");
  sbb.OutputPort("out", r_acc);
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 1: blind write `w_mid`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(acc_se), val, /*pred=*/p_mid, /*label=*/"w_mid");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  // Stage 2: write `w_late`.
  sbb.StartStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)));
  sbb.Next(BStateElement(acc_se), val, /*pred=*/p_late, /*label=*/"w_late");
  sbb.EndStage(sbb.Literal(UBits(1, 1)), sbb.Literal(UBits(1, 1)),
               sbb.Literal(UBits(1, 1)));

  XLS_ASSERT_OK_AND_ASSIGN(ScheduledBlock * sb, sbb.Build());
  BlockConversionPassOptions options = DefaultResetOptions();
  PassResults results;
  BlockConversionContext context;
  ASSERT_THAT(
      StateToRegisterIoLoweringPass().Run(p.get(), options, &results, context),
      IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(Register * pw0_reg,
                           sb->GetRegister("p0_acc_pending_write"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterRead * pw0_read,
                           sb->GetRegisterRead(pw0_reg));
  XLS_ASSERT_OK_AND_ASSIGN(Register * pw1_reg,
                           sb->GetRegister("p1_acc_pending_write"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * pw1_rw,
                           sb->GetUniqueRegisterWrite(pw1_reg));
  // Stage 2's pending-write token latches on `stage_done[1] | squash_before_2`
  // and computes `~squash_before_2 & p0_acc_pending_write & p_late`.
  ASSERT_TRUE(pw1_rw->load_enable().has_value());
  auto squash_before_2 =
      m::Or(m::And(sb->stages()[0].stage_done(), p_early.node()),
            m::And(sb->stages()[1].stage_done(), pw0_read, p_mid.node()));
  ASSERT_THAT(*pw1_rw->load_enable(),
              m::Or(sb->stages()[1].stage_done(), squash_before_2));
  ASSERT_THAT(pw1_rw->data(),
              m::And(m::Not(squash_before_2), pw0_read, p_late.node()));
  EXPECT_EQ(pw1_rw->data()->operand(0)->operand(0),
            (*pw1_rw->load_enable())->operand(1));

  // `__acc` merges the 3 write stages with a `OneHotSelect` and leaves no dead
  // combinational nodes (e.g., unused `commit_at[w_max]`).
  XLS_ASSERT_OK_AND_ASSIGN(Register * acc_reg, sb->GetRegister("__acc"));
  XLS_ASSERT_OK_AND_ASSIGN(RegisterWrite * acc_rw,
                           sb->GetUniqueRegisterWrite(acc_reg));
  EXPECT_THAT(acc_rw->data(), m::OneHotSelect());
  for (Node* n : sb->nodes()) {
    if (n->OpIn({Op::kAnd, Op::kOr, Op::kNot})) {
      EXPECT_FALSE(n->IsDead()) << "Dead combinational node: " << n->ToString();
    }
  }

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> reparsed,
                           Parser::ParsePackage(p->DumpIr()));
  XLS_EXPECT_OK(VerifyPackage(reparsed.get()));
}

}  // namespace
}  // namespace xls::codegen
