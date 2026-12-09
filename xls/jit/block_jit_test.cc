// Copyright 2023 The XLS Authors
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

#include "xls/jit/block_jit.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/interpreter/block_evaluator.h"
#include "xls/interpreter/block_evaluator_test_base.h"
#include "xls/interpreter/block_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/foreign_function_data.pb.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/value.h"
#include "xls/ir/value_view.h"

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ContainsRegex;
using ::testing::ElementsAre;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

static constexpr BlockJitContinuation::OutputPortSampleTime
    kAtLastPosEdgeClock =
        BlockJitContinuation::OutputPortSampleTime::kAtLastPosEdgeClock;
static constexpr BlockJitContinuation::OutputPortSampleTime kAfterLastClock =
    BlockJitContinuation::OutputPortSampleTime::kAfterLastClock;

class BlockJitTest : public IrTestBase {};
TEST_F(BlockJitTest, ConstantToPort) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  auto input = bb.Literal(UBits(42, 8));
  bb.OutputPort("answer", input);

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAtLastPosEdgeClock);
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));

  EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(42, 8))));
}
TEST_F(BlockJitTest, AddTwoPort) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  auto input1 = bb.InputPort("question", p->GetBitsType(8));
  auto input2 = bb.InputPort("question2", p->GetBitsType(8));
  bb.OutputPort("answer", bb.Add(input1, input2));

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAtLastPosEdgeClock);
  XLS_ASSERT_OK(
      cont->SetInputPorts({Value(UBits(12, 8)), Value(UBits(30, 8))}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));

  EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(42, 8))));
}
TEST_F(BlockJitTest, ConstantToReg) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(auto r,
                           bb.block()->AddRegister("test", p->GetBitsType(8)));
  auto input = bb.Literal(UBits(42, 8));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  bb.RegisterWrite(r, input);
  bb.RegisterRead(r);

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(
      BlockEvaluator::OutputPortSampleTime::kAtLastPosEdgeClock);
  XLS_ASSERT_OK(cont->SetRegisters({Value(UBits(2, 8))}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));

  EXPECT_THAT(cont->GetRegisters(), ElementsAre(Value(UBits(42, 8))));
}
TEST_F(BlockJitTest, DelaySlot) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(auto r,
                           bb.block()->AddRegister("test", p->GetBitsType(8)));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  auto input = bb.InputPort("input", p->GetBitsType(8));
  bb.RegisterWrite(r, input);
  auto read = bb.RegisterRead(r);
  bb.OutputPort("output", read);

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAtLastPosEdgeClock);

  XLS_ASSERT_OK(cont->SetRegisters({Value(UBits(2, 8))}));

  XLS_ASSERT_OK(cont->SetInputPorts({Value(UBits(42, 8))}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));
  EXPECT_THAT(cont->GetRegisters(), ElementsAre(Value(UBits(42, 8))));
  EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(2, 8))));

  XLS_ASSERT_OK(cont->SetInputPorts({Value(UBits(12, 8))}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));
  EXPECT_THAT(cont->GetRegisters(), ElementsAre(Value(UBits(12, 8))));
  EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(42, 8))));
}

TEST_F(BlockJitTest, DelaySlotRaw) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  auto input = bb.InputPort("input", p->GetBitsType(8));
  bb.OutputPort("output",
                bb.InsertRegister("reg_2", bb.InsertRegister("reg_1", input)));

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAfterLastClock);

  if (cont->GetRegisterIndices()["reg_1"] == 0) {
    XLS_ASSERT_OK(cont->SetRegisters(
        absl::Span<Value const>{Value(UBits(2, 8)), Value(UBits(22, 8))}));

    XLS_ASSERT_OK(cont->SetInputPorts({Value(UBits(42, 8))}));
    XLS_ASSERT_OK(jit->RunOneCycle(*cont));
    EXPECT_THAT(cont->GetRegisters(),
                ElementsAre(Value(UBits(42, 8)), Value(UBits(2, 8))));
    EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(2, 8))));

    XLS_ASSERT_OK(cont->SetInputPorts({Value(UBits(12, 8))}));
    XLS_ASSERT_OK(jit->RunOneCycle(*cont));
    EXPECT_THAT(cont->GetRegisters(),
                ElementsAre(Value(UBits(12, 8)), Value(UBits(42, 8))));
    EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(42, 8))));
  } else {
    XLS_ASSERT_OK(cont->SetRegisters(
        absl::Span<Value const>{Value(UBits(22, 8)), Value(UBits(2, 8))}));

    XLS_ASSERT_OK(cont->SetInputPorts({Value(UBits(42, 8))}));
    XLS_ASSERT_OK(jit->RunOneCycle(*cont));
    EXPECT_THAT(cont->GetRegisters(),
                ElementsAre(Value(UBits(2, 8)), Value(UBits(42, 8))));
    EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(2, 8))));

    XLS_ASSERT_OK(cont->SetInputPorts({Value(UBits(12, 8))}));
    XLS_ASSERT_OK(jit->RunOneCycle(*cont));
    EXPECT_THAT(cont->GetRegisters(),
                ElementsAre(Value(UBits(42, 8)), Value(UBits(12, 8))));
    EXPECT_THAT(cont->GetOutputPorts(), ElementsAre(Value(UBits(42, 8))));
  }
}

TEST_F(BlockJitTest, SetInputsWithViews) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  auto input1 = bb.InputPort("input1", p->GetBitsType(16));
  auto input2 = bb.InputPort("input2", p->GetBitsType(16));
  bb.OutputPort("output", bb.Add(input1, input2));

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAtLastPosEdgeClock);

  int16_t input_bits1 = -12;
  int16_t input_bits2 = 54;
  BitsView<16> bits1(reinterpret_cast<uint8_t*>(&input_bits1));
  BitsView<16> bits2(reinterpret_cast<uint8_t*>(&input_bits2));
  XLS_ASSERT_OK(cont->SetInputPorts(
      absl::Span<const uint8_t* const>{bits1.buffer(), bits2.buffer()}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));

  EXPECT_THAT(cont->GetOutputPorts(),
              testing::ElementsAre(Value(UBits(42, 16))));
}

TEST_F(BlockJitTest, ElaboratedBlockPreservesPositionalPortOrder) {
  auto p = CreatePackage();

  BlockBuilder bb_leaf("leaf", p.get());
  bb_leaf.OutputPort("out_payload",
                     bb_leaf.InputPort("payload", p->GetBitsType(32)));
  bb_leaf.OutputPort("out_flag", bb_leaf.InputPort("flag", p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(Block * leaf, bb_leaf.Build());

  BlockBuilder bb_top(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * sub,
                           bb_top.block()->AddBlockInstantiation("sub", leaf));
  // Declare a 1-bit input port before a 32-bit input port, while wiring the
  // 32-bit output first so DFS visits payload before flag during inlining.
  BValue flag = bb_top.InputPort("flag", p->GetBitsType(1));
  BValue payload = bb_top.InputPort("payload", p->GetBitsType(32));
  bb_top.InstantiationInput(sub, "flag", flag);
  bb_top.InstantiationInput(sub, "payload", payload);
  bb_top.OutputPort("out_payload",
                    bb_top.InstantiationOutput(sub, "out_payload"));
  bb_top.OutputPort("out_flag", bb_top.InstantiationOutput(sub, "out_flag"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * top, bb_top.Build());
  XLS_ASSERT_OK(top->ReorderOutputPorts({"out_flag", "out_payload"}));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<BlockJit> jit,
                           BlockJit::Create(top));
  std::unique_ptr<BlockJitContinuation> cont =
      jit->NewContinuation(kAtLastPosEdgeClock);

  // Positional Value-based API must follow top->GetInputPorts() order.
  XLS_ASSERT_OK(
      cont->SetInputPorts({Value(UBits(1, 1)), Value(UBits(0x12345678, 32))}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));
  EXPECT_THAT(cont->GetOutputPorts(),
              ElementsAre(Value(UBits(1, 1)), Value(UBits(0x12345678, 32))));

  // Positional raw-buffer API must also follow top->GetInputPorts() order
  // (using exact-sized heap buffers so ASan catches any size/order mismatch).
  std::vector<uint8_t> flag_buf(1, 0);
  std::vector<uint8_t> payload_buf(4, 0);
  XLS_ASSERT_OK(jit->runtime()->PackArgs(
      {Value(UBits(1, 1)), Value(UBits(0xdeadbeef, 32))},
      {p->GetBitsType(1), p->GetBitsType(32)},
      {flag_buf.data(), payload_buf.data()}));
  XLS_ASSERT_OK(cont->SetInputPorts(
      absl::Span<const uint8_t* const>{flag_buf.data(), payload_buf.data()}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));
  EXPECT_THAT(cont->GetOutputPorts(),
              ElementsAre(Value(UBits(1, 1)), Value(UBits(0xdeadbeef, 32))));
}

TEST_F(BlockJitTest, SetRegistersImmediatelyVisible) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto r1, bb.block()->AddRegister("test1", p->GetBitsType(16)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto r2, bb.block()->AddRegister("test2", p->GetBitsType(16)));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  bb.RegisterWrite(r1, bb.Literal(UBits(0, 16)));
  bb.RegisterWrite(r2, bb.Literal(UBits(0, 16)));
  auto read1 = bb.RegisterRead(r1);
  auto read2 = bb.RegisterRead(r2);
  bb.OutputPort("output", bb.Add(read1, read2));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(auto cont, kJitBlockEvaluator.NewContinuation(b));

  XLS_ASSERT_OK(cont->RunOneCycle({}));
  EXPECT_THAT(cont->registers(),
              testing::UnorderedElementsAre(
                  testing::Pair("test1", Value(UBits(0, 16))),
                  testing::Pair("test2", Value(UBits(0, 16)))));

  XLS_ASSERT_OK(cont->SetRegisters({
      {"test1", Value(UBits(1, 16))},
      {"test2", Value(UBits(2, 16))},
  }));

  // Should be visible without a `RunOneCycle()` call.
  EXPECT_THAT(cont->registers(),
              testing::UnorderedElementsAre(
                  testing::Pair("test1", Value(UBits(1, 16))),
                  testing::Pair("test2", Value(UBits(2, 16)))));
}

TEST_F(BlockJitTest, SetRegistersWithViews) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto r1, bb.block()->AddRegister("test1", p->GetBitsType(16)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto r2, bb.block()->AddRegister("test2", p->GetBitsType(16)));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  bb.RegisterWrite(r1, bb.Literal(UBits(0, 16)));
  bb.RegisterWrite(r2, bb.Literal(UBits(0, 16)));
  auto read1 = bb.RegisterRead(r1);
  auto read2 = bb.RegisterRead(r2);
  bb.OutputPort("output", bb.Add(read1, read2));

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAtLastPosEdgeClock);

  int16_t input_bits1 = -12;
  int16_t input_bits2 = 54;
  BitsView<16> bits1(reinterpret_cast<uint8_t*>(&input_bits1));
  BitsView<16> bits2(reinterpret_cast<uint8_t*>(&input_bits2));
  XLS_ASSERT_OK(cont->SetRegisters(
      absl::Span<const uint8_t* const>{bits1.buffer(), bits2.buffer()}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));

  EXPECT_THAT(cont->GetOutputPorts(),
              testing::ElementsAre(Value(UBits(42, 16))));
  EXPECT_THAT(cont->GetRegistersMap(),
              testing::UnorderedElementsAre(
                  testing::Pair("test1", Value(UBits(0, 16))),
                  testing::Pair("test2", Value(UBits(0, 16)))));
}

TEST_F(BlockJitTest, SetRegistersWithViewsRaw) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto r1, bb.block()->AddRegister("test1", p->GetBitsType(16)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto r2, bb.block()->AddRegister("test2", p->GetBitsType(16)));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  bb.RegisterWrite(r1, bb.Literal(UBits(0, 16)));
  bb.RegisterWrite(r2, bb.Literal(UBits(0, 16)));
  auto read1 = bb.RegisterRead(r1);
  auto read2 = bb.RegisterRead(r2);
  bb.FloppedOutputPort("output", bb.Add(read1, read2));

  XLS_ASSERT_OK_AND_ASSIGN(Block * b, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(b));
  auto cont = jit->NewContinuation(kAfterLastClock);

  int16_t input_bits1 = -12;
  int16_t input_bits2 = 54;
  int16_t output_bits = 0xdead;
  BitsView<16> bits1(reinterpret_cast<uint8_t*>(&input_bits1));
  BitsView<16> bits2(reinterpret_cast<uint8_t*>(&input_bits2));
  BitsView<16> out(reinterpret_cast<uint8_t*>(&output_bits));
  XLS_ASSERT_OK(cont->SetRegisters(absl::Span<const uint8_t* const>{
      bits1.buffer(), bits2.buffer(), out.buffer()}));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));

  EXPECT_THAT(cont->GetOutputPorts(),
              testing::ElementsAre(Value(UBits(42, 16))));
  EXPECT_THAT(cont->GetRegistersMap(),
              UnorderedElementsAre(Pair("test1", Value(UBits(0, 16))),
                                   Pair("test2", Value(UBits(0, 16))),
                                   Pair("output_reg", Value(UBits(42, 16)))));
}

TEST_F(BlockJitTest, ExternInstantiationIsAnError) {
  auto p = CreatePackage();
  FunctionBuilder fb("extern_target", p.get());
  fb.Add(fb.Param("foo", p->GetBitsType(32)), fb.Literal(UBits(32, 32)));
  ForeignFunctionData ffi_data;
  ffi_data.set_code_template("{fn}");
  fb.SetForeignFunctionData(ffi_data);
  XLS_ASSERT_OK_AND_ASSIGN(Function * extern_fn, fb.Build());
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto inst, bb.block()->AddExternInstantiation("ffi", extern_fn));
  bb.InstantiationInput(inst, "extern_target.0",
                        bb.InputPort("arg", p->GetBitsType(32)));
  bb.OutputPort("res", bb.InstantiationOutput(inst, "return"));
  XLS_ASSERT_OK_AND_ASSIGN(Block * blk, bb.Build());
  EXPECT_THAT(
      BlockJit::Create(blk),
      StatusIs(absl::StatusCode::kInternal,
               ContainsRegex("Jit is unable to implement instantiations")));
}

// TODO(allight): We should just support this.
TEST_F(BlockJitTest, ErrorOnUnhandledNameCollision) {
  // VerifiedPackage CHECKs there are no collisions.
  auto p = std::make_unique<Package>("not-verified");
  // Block without any instantiations that can be jitted even with name
  // collisions.
  BlockBuilder bb1("foo", p.get());
  bb1.OutputPort("a", bb1.InputPort("b", p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b1, bb1.Build());

  // Same name but now has fifo which needs the package to not have duplicate
  // 'foo' blocks.
  BlockBuilder bb("foo", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(FifoInstantiation * fifo_inst,
                           bb.block()->AddFifoInstantiation(
                               "fifo_inst", FifoConfig(10, false, false, false),
                               p->GetBitsType(32)));
  bb.OutputPort("pop_data", bb.InstantiationOutput(fifo_inst, "pop_data"));
  bb.OutputPort("pop_valid", bb.InstantiationOutput(fifo_inst, "pop_valid"));
  bb.OutputPort("push_ready", bb.InstantiationOutput(fifo_inst, "push_ready"));
  bb.InstantiationInput(fifo_inst, "rst",
                        bb.InputPort("reset", p->GetBitsType(1)));
  bb.InstantiationInput(fifo_inst, "push_data",
                        bb.InputPort("push_data", p->GetBitsType(32)));
  bb.InstantiationInput(fifo_inst, "push_valid",
                        bb.InputPort("push_valid", p->GetBitsType(1)));
  bb.InstantiationInput(fifo_inst, "pop_ready",
                        bb.InputPort("pop_ready", p->GetBitsType(1)));

  XLS_ASSERT_OK_AND_ASSIGN(Block * b2, bb.Build());

  XLS_ASSERT_OK(kJitBlockEvaluator.NewContinuation(b1).status());
  ASSERT_THAT(kJitBlockEvaluator.NewContinuation(b2).status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kInternal,
                  testing::HasSubstr("Multiple blocks have the same name")));
}

// TODO(allight): This is the current explicit behavior of the block-evaluator
// api and to reduce surprise also the direct JIT apis. We might want to
// consider if we should change it however since it might be different from the
// actual synthesized verilog behavior.
TEST_F(BlockJitTest, RegistersAreInitiallyZero) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(auto r1,
                           bb.block()->AddRegister("test1", p->GetBitsType(16),
                                                   Value(UBits(1234, 16))));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue reset_port = bb.ResetPort(
      "reset", ResetBehavior{.asynchronous = false, .active_low = false});
  bb.OutputPort("out", bb.RegisterRead(r1));
  bb.RegisterWrite(r1, bb.InputPort("in", p->GetBitsType(16)),
                   /*load_enable=*/std::nullopt, reset_port);
  XLS_ASSERT_OK_AND_ASSIGN(Block * blk, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto jit, BlockJit::Create(blk));
  std::unique_ptr<BlockJitContinuation> continuation =
      jit->NewContinuation(kAtLastPosEdgeClock);
  EXPECT_THAT(continuation->GetRegistersMap(),
              UnorderedElementsAre(Pair("test1", Value(UBits(0, 16)))));
  XLS_ASSERT_OK(
      continuation->SetInputPorts(absl::flat_hash_map<std::string, Value>{
          {"in", Value(UBits(12, 16))}, {"reset", Value(UBits(1, 1))}}));
  XLS_ASSERT_OK(jit->RunOneCycle(*continuation));
  EXPECT_THAT(continuation->GetOutputPortsMap(),
              UnorderedElementsAre(Pair("out", Value(UBits(0, 16)))));
  EXPECT_THAT(continuation->GetRegistersMap(),
              UnorderedElementsAre(Pair("test1", Value(UBits(1234, 16)))));
}

TEST_F(BlockJitTest, MultiWriteRegisterAfterLastClockAcrossCycles) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Register * reg,
                           bb.block()->AddRegister("r", p->GetBitsType(16)));
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue in_a = bb.InputPort("in_a", p->GetBitsType(16));
  BValue in_b = bb.InputPort("in_b", p->GetBitsType(16));
  BValue le_a = bb.InputPort("le_a", p->GetBitsType(1));
  BValue le_b = bb.InputPort("le_b", p->GetBitsType(1));
  bb.RegisterWrite(reg, in_a, le_a);
  bb.RegisterWrite(reg, in_b, le_b);
  bb.OutputPort("out", bb.RegisterRead(reg));
  XLS_ASSERT_OK_AND_ASSIGN(Block * blk, bb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<BlockJit> jit,
                           BlockJit::Create(blk));
  std::unique_ptr<BlockJitContinuation> cont = jit->NewContinuation(
      BlockEvaluator::OutputPortSampleTime::kAfterLastClock);

  // Cycle 1: write via port A.
  XLS_ASSERT_OK(cont->SetInputPorts(absl::flat_hash_map<std::string, Value>{
      {"in_a", Value(UBits(11, 16))},
      {"in_b", Value(UBits(22, 16))},
      {"le_a", Value(UBits(1, 1))},
      {"le_b", Value(UBits(0, 1))},
  }));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));
  EXPECT_THAT(cont->GetOutputPortsMap(),
              UnorderedElementsAre(Pair("out", Value(UBits(11, 16)))));

  // Cycle 2: write via port B; stale `active_register_writes` from Cycle 1's
  // `kAfterLastClock` pass must not cause a spurious conflict error.
  XLS_ASSERT_OK(cont->SetInputPorts(absl::flat_hash_map<std::string, Value>{
      {"in_a", Value(UBits(33, 16))},
      {"in_b", Value(UBits(44, 16))},
      {"le_a", Value(UBits(0, 1))},
      {"le_b", Value(UBits(1, 1))},
  }));
  XLS_ASSERT_OK(jit->RunOneCycle(*cont));
  EXPECT_THAT(cont->GetOutputPortsMap(),
              UnorderedElementsAre(Pair("out", Value(UBits(44, 16)))));
}

struct RegInput {
  uint32_t data;
  bool load_enable;
  bool reset;
  template <typename S>
  friend void AbslStringify(S& sink, RegInput reg) {
    absl::Format(&sink, "{data: %d, load_enable: %v, reset: %v}", reg.data,
                 reg.load_enable, reg.reset);
  }
};

void RegisterResetBehavior(absl::Span<RegInput const> inputs) {
  VerifiedPackage p("fuzz_test");
  BlockBuilder bb("fuzz_test", &p);
  bb.AddClockPort("clk");
  BValue reset_port = bb.ResetPort(
      "reset", ResetBehavior{.asynchronous = false, .active_low = false});
  XLS_ASSERT_OK_AND_ASSIGN(auto reg,
                           bb.block()->AddRegister("foo", p.GetBitsType(32),
                                                   Value(UBits(1234, 32))));
  bb.RegisterWrite(reg, bb.InputPort("reg_data", p.GetBitsType(32)),
                   bb.InputPort("le", p.GetBitsType(1)), reset_port);
  bb.OutputPort("reg_out", bb.RegisterRead(reg));
  XLS_ASSERT_OK_AND_ASSIGN(Block * blk, bb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto oracle,
      kInterpreterBlockEvaluator.NewContinuation(blk, kAtLastPosEdgeClock));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto test, kJitBlockEvaluator.NewContinuation(blk, kAtLastPosEdgeClock));
  for (const auto& [data, le, reset] : inputs) {
    absl::flat_hash_map<std::string, Value> input{
        {"reg_data", Value(UBits(data, 32))},
        {"le", Value::Bool(le)},
        {"reset", Value::Bool(reset)}};
    XLS_ASSERT_OK(oracle->RunOneCycle(input));
    XLS_ASSERT_OK(test->RunOneCycle(input));
    ASSERT_EQ(test->output_ports(), oracle->output_ports());
    ASSERT_EQ(test->registers(), oracle->registers());
  }
}

FUZZ_TEST(BlockJitFuzz, RegisterResetBehavior)
    .WithDomains(fuzztest::VectorOf(fuzztest::StructOf<RegInput>(
                                        fuzztest::InRange<uint32_t>(1, 20),
                                        fuzztest::Arbitrary<bool>(),
                                        fuzztest::Arbitrary<bool>()))
                     .WithMaxSize(20));

inline constexpr BlockEvaluatorTestParam kJitTestParam = {
    .evaluator = &kObservableJitBlockEvaluator,
    .supports_fifos = true,
    .supports_observer = true};

inline constexpr BlockEvaluatorTestParam kJitTestNoObserverParam = {
    .evaluator = &kJitBlockEvaluator,
    .supports_fifos = true,
    .supports_observer = false};

INSTANTIATE_TEST_SUITE_P(JitBlockCommonTest, BlockEvaluatorTest,
                         testing::Values(kJitTestParam,
                                         kJitTestNoObserverParam),
                         [](const auto& v) {
                           return std::string(v.param.evaluator->name());
                         });

INSTANTIATE_TEST_SUITE_P(
    BlockJitFifoTest, FifoTest,
    testing::ValuesIn(GenerateFifoTestParams(kJitTestParam)), FifoTestName);

}  // namespace
}  // namespace xls
