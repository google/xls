// Copyright 2024 The XLS Authors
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

#include "xls/passes/array_untuple_pass.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/interpreter/channel_queue.h"
#include "xls/interpreter/interpreter_proc_runtime.h"
#include "xls/interpreter/serial_proc_runtime.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/clone_package.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/ir/value.h"
#include "xls/ir/value_builder.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/dataflow_simplification_pass.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::_;
using ::testing::IsSupersetOf;
using ::testing::UnorderedElementsAre;

class ArrayUntuplePassTest : public IrTestBase {
 public:
  absl::StatusOr<bool> RunPass(Package* p) {
    // Do a little pipeline with dataflow to get rid of any (tuple-index (tuple
    // ...)) constructs.
    OptimizationCompoundPass pass("test", "test passes");
    pass.Add<ArrayUntuplePass>();
    pass.Add<DeadCodeEliminationPass>();
    pass.Add<DataflowSimplificationPass>();
    pass.Add<DeadCodeEliminationPass>();
    PassResults res;
    OptimizationContext context;
    return pass.Run(p, {}, &res, context);
  }
};

TEST_F(ArrayUntuplePassTest, BasicIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue lit = fb.Literal(ValueBuilder::ArrayB(
      {ValueBuilder::TupleB({ValueBuilder::Bits(UBits(1, 8)),
                             ValueBuilder::Bits(UBits(2, 8)),
                             ValueBuilder::Bits(UBits(3, 8))}),
       ValueBuilder::TupleB({ValueBuilder::Bits(UBits(4, 8)),
                             ValueBuilder::Bits(UBits(5, 8)),
                             ValueBuilder::Bits(UBits(6, 8))}),
       ValueBuilder::TupleB({ValueBuilder::Bits(UBits(7, 8)),
                             ValueBuilder::Bits(UBits(8, 8)),
                             ValueBuilder::Bits(UBits(9, 8))}),
       ValueBuilder::TupleB({ValueBuilder::Bits(UBits(10, 8)),
                             ValueBuilder::Bits(UBits(11, 8)),
                             ValueBuilder::Bits(UBits(12, 8))}),
       ValueBuilder::TupleB({ValueBuilder::Bits(UBits(13, 8)),
                             ValueBuilder::Bits(UBits(14, 8)),
                             ValueBuilder::Bits(UBits(15, 8))})}));
  BValue i = fb.Param("i", p->GetBitsType(8));
  BValue tmp =
      fb.Add(fb.TupleIndex(fb.ArrayIndex(lit, {i}), 0),
             fb.TupleIndex(
                 fb.ArrayIndex(lit, {fb.Add(i, fb.Literal(UBits(1, 8)))}), 1));
  fb.Add(tmp,
         fb.TupleIndex(
             fb.ArrayIndex(lit, {fb.Subtract(i, fb.Literal(UBits(1, 8)))}), 2));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());

  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(
      f->return_value(),
      m::Add(
          m::Add(m::ArrayIndex(m::Literal(), {m::Param()}),
                 m::ArrayIndex(m::Literal(),
                               {m::Add(m::Param(), m::Literal(UBits(1, 8)))})),
          m::ArrayIndex(m::Literal(),
                        {m::Sub(m::Param(), m::Literal(UBits(1, 8)))})));
  EXPECT_THAT(
      f->nodes(),
      IsSupersetOf(
          {m::Literal(Value::UBitsArray({1, 4, 7, 10, 13}, 8).value()),
           m::Literal(Value::UBitsArray({2, 5, 8, 11, 14}, 8).value()),
           m::Literal(Value::UBitsArray({3, 6, 9, 12, 15}, 8).value())}));
}

TEST_F(ArrayUntuplePassTest, EmptyTupleArray) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue lit = fb.Literal(ValueBuilder::ArrayB(
      {ValueBuilder::TupleB({}), ValueBuilder::TupleB({}),
       ValueBuilder::TupleB({}), ValueBuilder::TupleB({}),
       ValueBuilder::TupleB({}), ValueBuilder::TupleB({})}));
  BValue i = fb.Param("i", p->GetBitsType(8));
  fb.Tuple({fb.ArrayIndex(lit, {i}), fb.ArrayIndex(lit, {i})});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  solvers::ScopedVerifyEquivalence sve(f);
  ScopedRecordIr sri(p.get());

  // No point doing anything with empty tuple arrays.
  ArrayUntuplePass pass;
  PassResults res;
  OptimizationContext ctx;
  ASSERT_THAT(pass.Run(p.get(), {}, &res, ctx), IsOkAndHolds(false));
}

TEST_F(ArrayUntuplePassTest, MaybeUpdate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue do_up = fb.Param("do_up", p->GetBitsType(1));
  BValue up_val = fb.Param(
      "upval", p->GetTupleType({p->GetBitsType(1), p->GetBitsType(8)}));
  BValue wr_idx = fb.Param("wr_idx", p->GetBitsType(8));
  BValue rd_idx = fb.Param("rd_idx", p->GetBitsType(8));
  BValue init = fb.Literal(ValueBuilder::ArrayB({
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(1, 1)), ValueBuilder::Bits((UBits(1, 8)))}),
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(0, 1)), ValueBuilder::Bits((UBits(2, 8)))}),
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(1, 1)), ValueBuilder::Bits((UBits(3, 8)))}),
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(0, 1)), ValueBuilder::Bits((UBits(4, 8)))}),
  }));
  fb.ArrayIndex(
      fb.Select(do_up, {init, fb.ArrayUpdate(init, up_val, {wr_idx})}),
      {rd_idx});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));
  auto tup_0_lit_match = m::Literal(Value::UBitsArray({1, 0, 1, 0}, 1).value());
  auto tup_1_lit_match = m::Literal(Value::UBitsArray({1, 2, 3, 4}, 8).value());
  EXPECT_THAT(
      f->nodes(),
      IsSupersetOf({
          tup_0_lit_match,
          tup_1_lit_match,
          m::Select(m::Param(),
                    {tup_0_lit_match, m::ArrayUpdate(tup_0_lit_match, _, {_})}),
          m::Select(m::Param(),
                    {tup_1_lit_match, m::ArrayUpdate(tup_1_lit_match, _, {_})}),
      }));
}

TEST_F(ArrayUntuplePassTest, Compare) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue lhs = fb.Literal(ValueBuilder::ArrayB({
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(1, 1)), ValueBuilder::Bits((UBits(1, 8)))}),
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(0, 1)), ValueBuilder::Bits((UBits(2, 8)))}),
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(1, 1)), ValueBuilder::Bits((UBits(3, 8)))}),
      ValueBuilder::Tuple(
          {ValueBuilder::Bits(UBits(0, 1)), ValueBuilder::Bits((UBits(4, 8)))}),
  }));
  Type* rhs_ty = p->GetTupleType({p->GetBitsType(1), p->GetBitsType(8)});
  BValue rhs1 = fb.Param("rhs1", rhs_ty);
  BValue rhs2 = fb.Param("rhs2", rhs_ty);
  BValue rhs3 = fb.Param("rhs3", rhs_ty);
  BValue rhs4 = fb.Param("rhs4", rhs_ty);
  BValue rhs = fb.Array({rhs1, rhs2, rhs3, rhs4}, rhs_ty);

  fb.Tuple({fb.Eq(lhs, rhs), fb.Ne(lhs, rhs)});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  auto tup_0_lit_match = m::Literal(Value::UBitsArray({1, 0, 1, 0}, 1).value());
  auto tup_1_lit_match = m::Literal(Value::UBitsArray({1, 2, 3, 4}, 8).value());
  EXPECT_THAT(
      f->return_value(),
      m::Tuple(m::And(m::Eq(tup_0_lit_match, _), m::Eq(tup_1_lit_match, _)),
               m::Or(m::Ne(tup_0_lit_match, _), m::Ne(tup_1_lit_match, _))));
}

TEST_F(ArrayUntuplePassTest, Gate) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue do_gate = fb.Param("DoGate", p->GetBitsType(1));
  Type* rhs_ty = p->GetTupleType({p->GetBitsType(1), p->GetBitsType(8)});
  BValue rhs1 = fb.Param("rhs1", rhs_ty);
  BValue rhs2 = fb.Param("rhs2", rhs_ty);
  BValue rhs3 = fb.Param("rhs3", rhs_ty);
  BValue rhs4 = fb.Param("rhs4", rhs_ty);
  BValue rhs = fb.Array({rhs1, rhs2, rhs3, rhs4}, rhs_ty);

  fb.Eq(fb.Gate(do_gate, rhs), rhs);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::And(m::Eq(m::Gate(), _), m::Eq(m::Gate(), _)));
}

TEST_F(ArrayUntuplePassTest, ArrayConcat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue arr = fb.ArrayConcat({
      fb.Literal(ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(1, 3)), Value(UBits(2, 3))})})),
      fb.Literal(ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(3, 3)), Value(UBits(4, 3))})})),
      fb.Literal(ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(5, 3)), Value(UBits(6, 3))})})),
  });
  fb.ArrayIndex(arr, {fb.Param("idx", p->GetBitsType(32))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyEquivalence sve(f);
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(f->return_value(),
              m::Tuple(m::ArrayIndex(m::ArrayConcat(m::Literal(), m::Literal(),
                                                    m::Literal()),
                                     {m::Param()}),
                       m::ArrayIndex(m::ArrayConcat(m::Literal(), m::Literal(),
                                                    m::Literal()),
                                     {m::Param()})));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayWithNext) {
  // Really simple sram with written-bit type proc
  auto p = CreatePackage();
  // struct Request {
  //   bool do_write;
  //   bool clear_written;
  //   int addr;
  //   int data;
  // };
  constexpr int64_t kDoWriteOff = 0;
  constexpr int64_t kClearWrittenOff = 1;
  constexpr int64_t kAddrOff = 2;
  constexpr int64_t kDataOff = 3;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_req,
      p->CreateStreamingChannel(
          "cmd", ChannelOps::kReceiveOnly,
          p->GetTupleType({p->GetBitsType(1), p->GetBitsType(1),
                           p->GetBitsType(3), p->GetBitsType(3)})));
  // Old value of state index 'addr'
  // struct Response {
  //   bool ever_written;
  //   int data;
  // };
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_resp,
      p->CreateStreamingChannel(
          "resp", ChannelOps::kSendOnly,
          p->GetTupleType({p->GetBitsType(1), p->GetBitsType(3)})));
  ProcBuilder pb(TestName(), p.get());
  // struct State {
  //   bool ever_written;
  //   int data;
  // };
  BValue state = pb.ReadStateElement(
      "foo", ValueBuilder::ArrayB({
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(1, 3)))}),
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(2, 3)))}),
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(3, 3)))}),
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(4, 3)))}),
             }));
  BValue req_tup = pb.Receive(chan_req, pb.Literal(Value::Token()));
  BValue tok = pb.TupleIndex(req_tup, 0);
  BValue req = pb.TupleIndex(req_tup, 1);
  BValue req_addr = pb.TupleIndex(req, kAddrOff);
  BValue read_res = pb.ArrayIndex(state, {req_addr});
  pb.Send(chan_resp, tok, read_res);
  BValue request_clear_written = pb.TupleIndex(req, kClearWrittenOff);
  BValue next_written_val = pb.Not(request_clear_written);
  BValue write_requested = pb.TupleIndex(req, kDoWriteOff);
  BValue write_nxt = pb.ArrayUpdate(state,
                                    pb.Tuple({
                                        next_written_val,
                                        pb.TupleIndex(req, kDataOff),
                                    }),
                                    {req_addr});
  BValue clear_only_nxt = pb.ArrayUpdate(state,
                                         pb.Tuple({
                                             pb.Literal(UBits(0, 1)),
                                             pb.TupleIndex(read_res, 1),
                                         }),
                                         {req_addr});

  // Select next state.
  // Write actually happened
  pb.Next(state, write_nxt, write_requested);
  // Clear but not write.
  pb.Next(state, clear_only_nxt,
          pb.And(request_clear_written, pb.Not(write_requested)));
  // Nothing written or cleared.
  pb.Next(state, state,
          pb.And(pb.Not(request_clear_written), pb.Not(write_requested)));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  ScopedRecordIr sri(p.get());
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/4,
                                            /*include_state=*/false);
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(pr->StateElements(),
              IsSupersetOf({m::StateElement(_, m::Type("bits[1][4]")),
                            m::StateElement(_, m::Type("bits[3][4]"))}));
  auto state_read_of_type = [](std::string_view type) {
    return testing::AllOf(m::StateRead(), m::Type(type));
  };
  auto state_element_of_type = [](std::string_view type) {
    return testing::AllOf(m::StateElement(_, m::Type(type)));
  };
  EXPECT_THAT(pr->next_values(),
              UnorderedElementsAre(
                  m::Next(m::StateElement("foo"), m::StateRead("foo"), _),
                  m::Next(m::StateElement("foo"), m::StateRead("foo"), _),
                  m::Next(m::StateElement("foo"), m::StateRead("foo"), _),
                  m::Next(state_element_of_type("bits[1][4]"),
                          state_read_of_type("bits[1][4]"), _),
                  m::Next(state_element_of_type("bits[1][4]"),
                          m::Type("bits[1][4]"), _),
                  m::Next(state_element_of_type("bits[1][4]"),
                          m::Type("bits[1][4]"), _),
                  m::Next(state_element_of_type("bits[3][4]"),
                          state_read_of_type("bits[3][4]"), _),
                  m::Next(state_element_of_type("bits[3][4]"),
                          m::Type("bits[3][4]"), _),
                  m::Next(state_element_of_type("bits[3][4]"),
                          m::Type("bits[3][4]"), _)));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayImplicitNext) {
  // Really simple sram with written-bit type proc
  auto p = CreatePackage();
  // struct Request {
  //   bool do_write;
  //   bool clear_written;
  //   int addr;
  //   int data;
  // };
  constexpr int64_t kDoWriteOff = 0;
  constexpr int64_t kClearWrittenOff = 1;
  constexpr int64_t kAddrOff = 2;
  constexpr int64_t kDataOff = 3;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_req,
      p->CreateStreamingChannel(
          "cmd", ChannelOps::kReceiveOnly,
          p->GetTupleType({p->GetBitsType(1), p->GetBitsType(1),
                           p->GetBitsType(3), p->GetBitsType(3)})));
  // Old value of state index 'addr'
  // struct Response {
  //   bool ever_written;
  //   int data;
  // };
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_resp,
      p->CreateStreamingChannel(
          "resp", ChannelOps::kSendOnly,
          p->GetTupleType({p->GetBitsType(1), p->GetBitsType(3)})));
  ProcBuilder pb(TestName(), p.get());
  // struct State {
  //   bool ever_written;
  //   int data;
  // };
  BValue state = pb.ReadStateElement(
      "foo", ValueBuilder::ArrayB({
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(1, 3)))}),
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(2, 3)))}),
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(3, 3)))}),
                 ValueBuilder::Tuple({ValueBuilder::Bits(UBits(0, 1)),
                                      ValueBuilder::Bits((UBits(4, 3)))}),
             }));
  BValue req_tup = pb.Receive(chan_req, pb.Literal(Value::Token()));
  BValue tok = pb.TupleIndex(req_tup, 0);
  BValue req = pb.TupleIndex(req_tup, 1);
  BValue req_addr = pb.TupleIndex(req, kAddrOff);
  BValue read_res = pb.ArrayIndex(state, {req_addr});
  pb.Send(chan_resp, tok, read_res);
  BValue request_clear_written = pb.TupleIndex(req, kClearWrittenOff);
  BValue next_written_val = pb.Not(request_clear_written);
  BValue write_requested = pb.TupleIndex(req, kDoWriteOff);
  BValue write_nxt = pb.ArrayUpdate(state,
                                    pb.Tuple({
                                        next_written_val,
                                        pb.TupleIndex(req, kDataOff),
                                    }),
                                    {req_addr});
  BValue clear_only_nxt = pb.ArrayUpdate(state,
                                         pb.Tuple({
                                             pb.Literal(UBits(0, 1)),
                                             pb.TupleIndex(read_res, 1),
                                         }),
                                         {req_addr});

  // Select next state.
  BValue do_clear_only_next =
      pb.And(request_clear_written, pb.Not(write_requested));
  BValue next_state = pb.PrioritySelect(pb.Concat({
                                            // Clear but not write.
                                            do_clear_only_next,
                                            // Write actually happened
                                            write_requested,
                                        }),
                                        {
                                            // Write actually happened
                                            write_nxt,
                                            // Clear but not write.
                                            clear_only_nxt,
                                            // Nothing written or cleared.
                                        },
                                        state);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build({next_state}));
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/4,
                                            /*include_state=*/false);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(pr->StateElements(),
              IsSupersetOf({m::StateElement(_, m::Type("bits[1][4]")),
                            m::StateElement(_, m::Type("bits[3][4]"))}));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayWithInvoke) {
  auto p = CreatePackage();
  Type* u1 = p->GetBitsType(1);
  Type* u1_pair = p->GetTupleType({u1, u1});
  Type* st_type = p->GetArrayType(1, u1_pair);

  XLS_ASSERT_OK_AND_ASSIGN(
      auto ch_out,
      p->CreateStreamingChannel("ch_out", ChannelOps::kSendOnly, st_type));

  FunctionBuilder fb("for_body", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Param("st", st_type)));

  ProcBuilder pb("inner", p.get());
  BValue acc = pb.ReadStateElement("acc", ZeroOfType(st_type));
  BValue tok = pb.Literal(Value::Token());
  BValue red = pb.Invoke(absl::MakeConstSpan({acc}), f);
  BValue oa = pb.Literal(ValueBuilder::ArrayB({
      ValueBuilder::Tuple({Value(UBits(1, 1)), Value(UBits(1, 1))}),
  }));
  pb.Send(ch_out, tok, red);
  pb.Next(acc, oa);

  XLS_ASSERT_OK(pb.Build().status());

  // 1. Evaluate BEFORE the pass runs on a clone of the package.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> original_pkg,
                           ClonePackage(p.get()));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SerialProcRuntime> eval_before,
      CreateInterpreterSerialProcRuntime(original_pkg.get()));
  XLS_ASSERT_OK(eval_before->Tick());
  XLS_ASSERT_OK(eval_before->Tick());
  ChannelQueue& queue_before = eval_before->queue_manager().GetQueue(
      original_pkg->GetChannel("ch_out").value());
  ASSERT_EQ(queue_before.GetSize(), 2);
  std::optional<Value> val1_before = queue_before.Read();
  std::optional<Value> val2_before = queue_before.Read();

  // 2. Run the pass (mutates package `p` in-place).
  ScopedRecordIr sri(p.get());
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));

  // 3. Evaluate AFTER the pass runs.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> eval_after,
                           CreateInterpreterSerialProcRuntime(p.get()));
  XLS_ASSERT_OK(eval_after->Tick());
  XLS_ASSERT_OK(eval_after->Tick());
  ChannelQueue& queue_after = eval_after->queue_manager().GetQueue(ch_out);
  ASSERT_EQ(queue_after.GetSize(), 2);
  std::optional<Value> val1_after = queue_after.Read();
  std::optional<Value> val2_after = queue_after.Read();

  // Confirm that the output values agree before and after the pass runs.
  EXPECT_EQ(val1_before, val1_after);
  EXPECT_EQ(val2_before, val2_after);
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayIdentityNextWithStateElement) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))}),
           ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))})})
          .Build());

  BStateElement state_elem =
      pb.StateElement("my_state", init_val, /*non_synthesizable=*/false);
  BValue state_read = pb.StateRead(state_elem);

  // Identity next (decoupled)
  pb.Next(state_elem, state_read);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  ScopedRecordIr sri(p.get());
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));
  EXPECT_THAT(pr->StateElements(),
              UnorderedElementsAre(m::StateElement("my_state")));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayNextWithStateElement) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))}),
           ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))})})
          .Build());

  BStateElement state_elem =
      pb.StateElement("my_state", init_val, /*non_synthesizable=*/false);
  BValue state_read = pb.StateRead(state_elem);

  BValue updated = pb.ArrayUpdate(
      state_read, pb.Tuple({pb.Literal(UBits(1, 4)), pb.Literal(UBits(42, 8))}),
      {pb.Literal(UBits(0, 32))});

  // Construct Next node using StateElement* instead of StateRead
  pb.Next(state_elem, updated);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  // Verify it was untupled into separate state elements for each tuple field
  EXPECT_THAT(pr->StateElements(),
              IsSupersetOf({m::StateElement(_, m::Type("bits[4][2]")),
                            m::StateElement(_, m::Type("bits[8][2]"))}));

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * se0, pr->GetStateElementByName(
                                                   "my_state_tuple_element_0"));
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * se1, pr->GetStateElementByName(
                                                   "my_state_tuple_element_1"));

  // Verify next values are decoupled (no state_read operand)
  EXPECT_THAT(pr->next_values(se0), UnorderedElementsAre(m::Next(se0, _)));
  EXPECT_THAT(pr->next_values(se1), UnorderedElementsAre(m::Next(se1, _)));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayWithMultipleReads) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(1, 3))}),
           ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(2, 3))})})
          .Build());

  BStateElement state_elem =
      pb.StateElement("foo", init_val, /*non_synthesizable=*/false);

  BStateElement cond1_elem = pb.StateElement("cond1_state", Value(UBits(0, 1)),
                                             /*non_synthesizable=*/false);

  BValue cond1 = pb.StateRead(cond1_elem);
  BValue cond2 = pb.Not(cond1);
  pb.Next(cond1_elem, cond1);

  BValue read1 = pb.StateRead(state_elem, cond1);
  BValue read2 = pb.StateRead(state_elem, cond2);

  BValue idx = pb.Literal(UBits(0, 3));

  // One identity update, one non-identity update
  pb.Next(state_elem, read1, cond1);

  BValue update_val2 =
      pb.Tuple({pb.Literal(UBits(0, 1)), pb.Literal(UBits(4, 3))});
  BValue updated2 = pb.ArrayUpdate(read2, update_val2, {idx});
  pb.Next(state_elem, updated2, cond2);

  Type* tuple_type = p->GetTupleType({p->GetBitsType(1), p->GetBitsType(3)});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_out,
      p->CreateStreamingChannel("chan_out", ChannelOps::kSendOnly, tuple_type));
  BValue tok = pb.Literal(Value::Token());
  BValue send_val1 = pb.ArrayIndex(read1, {idx});
  BValue send_val2 = pb.ArrayIndex(read2, {idx});
  pb.SendIf(chan_out, tok, cond1, send_val1);
  pb.SendIf(chan_out, tok, cond2, send_val2);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/4,
                                            /*include_state=*/false);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(
      pr->StateElements(),
      IsSupersetOf({m::StateElement("foo_tuple_element_0", "bits[1][2]"),
                    m::StateElement("foo_tuple_element_1", "bits[3][2]")}));

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * se0,
                           pr->GetStateElementByName("foo_tuple_element_0"));
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * se1,
                           pr->GetStateElementByName("foo_tuple_element_1"));

  EXPECT_THAT(pr->next_values(se0),
              UnorderedElementsAre(
                  m::Next(se0, _, m::StateRead("cond1_state")),
                  m::Next(se0, _, m::Not(m::StateRead("cond1_state")))));

  EXPECT_THAT(pr->next_values(se1),
              UnorderedElementsAre(
                  m::Next(se1, _, m::StateRead("cond1_state")),
                  m::Next(se1, _, m::Not(m::StateRead("cond1_state")))));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayWithMultipleReadsIdentityNoOp) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(1, 3))}),
           ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(2, 3))})})
          .Build());

  BStateElement state_elem =
      pb.StateElement("foo", init_val, /*non_synthesizable=*/false);

  BStateElement cond1_elem = pb.StateElement("cond1_state", Value(UBits(0, 1)),
                                             /*non_synthesizable=*/false);

  BValue cond1 = pb.StateRead(cond1_elem);
  BValue cond2 = pb.Not(cond1);
  pb.Next(cond1_elem, cond1);

  BValue read1 = pb.StateRead(state_elem, cond1);
  BValue read2 = pb.StateRead(state_elem, cond2);

  // Both next values are identity updates
  pb.Next(state_elem, read1, cond1);
  pb.Next(state_elem, read2, cond2);

  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_out, p->CreateStreamingChannel(
                         "chan_out", ChannelOps::kSendOnly, p->GetBitsType(1)));
  BValue tok = pb.Literal(Value::Token());
  pb.Send(chan_out, tok, cond1);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/4,
                                            /*include_state=*/false);
  ScopedRecordIr sri(p.get());
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));

  EXPECT_THAT(pr->StateElements(),
              UnorderedElementsAre(m::StateElement("foo"),
                                   m::StateElement("cond1_state")));
}

TEST_F(ArrayUntuplePassTest, ZeroReadArrayOfTupleStateElementSucceeds) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_idx,
      p->CreateStreamingChannel("chan_idx", ChannelOps::kReceiveOnly,
                                p->GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_out, p->CreateStreamingChannel(
                         "chan_out", ChannelOps::kSendOnly, p->GetBitsType(8)));
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))}),
           ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))})})
          .Build());

  BStateElement state_elem =
      pb.StateElement("write_only", init_val, /*non_synthesizable=*/false);
  BValue recv = pb.Receive(chan_idx, pb.Literal(Value::Token()));
  BValue tok = pb.TupleIndex(recv, 0);
  BValue idx = pb.TupleIndex(recv, 1);
  BValue e0 = pb.Tuple({pb.Literal(UBits(1, 4)), pb.Literal(UBits(42, 8))});
  BValue e1 = pb.Tuple({pb.Literal(UBits(2, 4)), pb.Literal(UBits(99, 8))});
  BValue arr0 = pb.Array({e0, e1}, e0.node()->GetType());
  BValue arr1 = pb.Array({e1, e0}, e0.node()->GetType());
  pb.Next(state_elem, arr0, /*pred=*/idx);
  pb.Next(state_elem, arr1, /*pred=*/pb.Not(idx));
  BValue picked = pb.TupleIndex(pb.ArrayIndex(arr0, {idx}), 1);
  pb.Send(chan_out, tok, picked);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/2,
                                            /*include_state=*/false);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));
  EXPECT_THAT(pr->StateElements(),
              UnorderedElementsAre(
                  m::StateElement("write_only_tuple_element_0", "bits[4][2]"),
                  m::StateElement("write_only_tuple_element_1", "bits[8][2]")));
  // Verify a second run reaches fixed point without further changes.
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));
}

TEST_F(ArrayUntuplePassTest,
       ZeroReadArrayOfTupleNextWithMultipleUsersSucceeds) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))}),
           ValueBuilder::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8))})})
          .Build());

  BStateElement state_elem =
      pb.StateElement("write_only", init_val, /*non_synthesizable=*/false);
  BValue elem = pb.Tuple({pb.Literal(UBits(1, 4)), pb.Literal(UBits(42, 8))});
  BValue arr = pb.Array({elem, elem}, elem.node()->GetType());
  BValue next = pb.Next(state_elem, arr);
  // Give the empty-tuple result of `next` multiple distinct users to ensure
  // replacing uses does not invalidate `next->users()` mid-iteration.
  BValue user0 = pb.Identity(next);
  BValue user1 = pb.Tuple({next});

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  PassResults res;
  OptimizationContext context;
  ASSERT_THAT(ArrayUntuplePass().Run(p.get(), {}, &res, context),
              IsOkAndHolds(true));
  EXPECT_THAT(pr->StateElements(),
              UnorderedElementsAre(
                  m::StateElement("write_only_tuple_element_0", "bits[4][2]"),
                  m::StateElement("write_only_tuple_element_1", "bits[8][2]")));
  EXPECT_THAT(user0.node(), m::Identity(m::Literal(Value::Tuple({}))));
  EXPECT_THAT(user1.node(), m::Tuple(m::Literal(Value::Tuple({}))));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayPingPongCopyOnlyStateElement) {
  auto p = CreatePackage();
  Type* elem_ty = p->GetTupleType({p->GetBitsType(1), p->GetBitsType(4)});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_in,
      p->CreateStreamingChannel("chan_in", ChannelOps::kReceiveOnly, elem_ty));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_out,
      p->CreateStreamingChannel("chan_out", ChannelOps::kSendOnly, elem_ty));
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(0, 4))}),
           ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(0, 4))})})
          .Build());

  BStateElement a_elem =
      pb.StateElement("a", init_val, /*non_synthesizable=*/false);
  BStateElement b_elem =
      pb.StateElement("b", init_val, /*non_synthesizable=*/false);
  BStateElement phase_elem =
      pb.StateElement("phase", Value(UBits(0, 1)), /*non_synthesizable=*/false);

  BValue phase = pb.StateRead(phase_elem);
  BValue not_phase = pb.Not(phase);
  pb.Next(phase_elem, not_phase);

  BValue read_a = pb.StateRead(a_elem);
  BValue read_b = pb.StateRead(b_elem);
  // Schedule the sole user of `read_b` before `b`'s own `next_value` so that
  // rewriting `next(a, read_b)` empties `read_b->users()` first.
  pb.Next(a_elem, read_b, /*pred=*/phase);

  BValue tok0 = pb.Literal(Value::Token());
  BValue recv = pb.ReceiveIf(chan_in, tok0, not_phase);
  BValue tok1 = pb.TupleIndex(recv, 0);
  BValue in_val = pb.TupleIndex(recv, 1);
  BValue idx0 = pb.Literal(UBits(0, 1));
  BValue updated_a = pb.ArrayUpdate(read_a, in_val, {idx0});
  pb.Next(b_elem, updated_a, /*pred=*/not_phase);

  pb.Send(chan_out, tok1, pb.ArrayIndex(read_a, {idx0}));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/4,
                                            /*include_state=*/false);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * b0,
                           pr->GetStateElementByName("b_tuple_element_0"));
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * b1,
                           pr->GetStateElementByName("b_tuple_element_1"));
  EXPECT_THAT(pr->next_values(b0), UnorderedElementsAre(m::Next(b0, _, _)));
  EXPECT_THAT(pr->next_values(b1), UnorderedElementsAre(m::Next(b1, _, _)));
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayCopyOnlyIntoZeroReadStateElement) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(0, 4))}),
           ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(0, 4))})})
          .Build());

  BStateElement a_elem =
      pb.StateElement("write_only_a", init_val, /*non_synthesizable=*/false);
  BStateElement b_elem =
      pb.StateElement("b", init_val, /*non_synthesizable=*/false);

  BValue read_b = pb.StateRead(b_elem);
  // `write_only_a` has no `state_read`s, so removing this `next_value` drops
  // `read_b`'s sole user before `b`'s `next_value` is visited.
  pb.Next(a_elem, read_b);

  BValue elem = pb.Tuple({pb.Literal(UBits(1, 1)), pb.Literal(UBits(7, 4))});
  BValue arr = pb.Array({elem, elem}, elem.node()->GetType());
  pb.Next(b_elem, arr);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  EXPECT_THAT(pr->StateElements(),
              IsSupersetOf({
                  m::StateElement("write_only_a_tuple_element_0", "bits[1][2]"),
                  m::StateElement("write_only_a_tuple_element_1", "bits[4][2]"),
                  m::StateElement("b_tuple_element_0", "bits[1][2]"),
                  m::StateElement("b_tuple_element_1", "bits[4][2]"),
              }));
  EXPECT_FALSE(pr->GetStateElementByName("write_only_a").ok());
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * b0,
                           pr->GetStateElementByName("b_tuple_element_0"));
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * b1,
                           pr->GetStateElementByName("b_tuple_element_1"));
  EXPECT_THAT(pr->next_values(b0), UnorderedElementsAre(m::Next(b0, _)));
  EXPECT_THAT(pr->next_values(b1), UnorderedElementsAre(m::Next(b1, _)));
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));
}

TEST_F(ArrayUntuplePassTest, ProcStateArrayWithDeadFirstReadAndLiveSecondRead) {
  auto p = CreatePackage();
  Type* elem_ty = p->GetTupleType({p->GetBitsType(1), p->GetBitsType(4)});
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_in,
      p->CreateStreamingChannel("chan_in", ChannelOps::kReceiveOnly, elem_ty));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto chan_out,
      p->CreateStreamingChannel("chan_out", ChannelOps::kSendOnly, elem_ty));
  ProcBuilder pb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value init_val,
      ValueBuilder::Array(
          {ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(0, 4))}),
           ValueBuilder::Tuple({Value(UBits(0, 1)), Value(UBits(0, 4))})})
          .Build());

  BStateElement b_elem =
      pb.StateElement("b", init_val, /*non_synthesizable=*/false);
  pb.StateRead(b_elem);
  BValue live_read = pb.StateRead(b_elem);

  BValue recv = pb.Receive(chan_in, pb.Literal(Value::Token()));
  BValue tok = pb.TupleIndex(recv, 0);
  BValue in_val = pb.TupleIndex(recv, 1);
  BValue idx0 = pb.Literal(UBits(0, 1));
  pb.Next(b_elem, pb.ArrayUpdate(live_read, in_val, {idx0}));
  pb.Send(chan_out, tok, pb.ArrayIndex(live_read, {idx0}));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * pr, pb.Build());
  solvers::ScopedVerifyProcEquivalence svpe(pr, /*activation_count=*/3,
                                            /*include_state=*/false);
  ScopedRecordIr sri(p.get());
  ASSERT_THAT(RunPass(p.get()), IsOkAndHolds(true));

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * b0,
                           pr->GetStateElementByName("b_tuple_element_0"));
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * b1,
                           pr->GetStateElementByName("b_tuple_element_1"));
  EXPECT_THAT(pr->next_values(b0), UnorderedElementsAre(m::Next(b0, _)));
  EXPECT_THAT(pr->next_values(b1), UnorderedElementsAre(m::Next(b1, _)));
  EXPECT_THAT(RunPass(p.get()), IsOkAndHolds(false));
}

void IrFuzzArrayUntuple(FuzzPackageWithArgs fuzz_package_with_args) {
  ArrayUntuplePass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzArrayUntuple)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
