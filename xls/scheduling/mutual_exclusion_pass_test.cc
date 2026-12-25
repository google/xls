// Copyright 2022 The XLS Authors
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

#include "xls/scheduling/mutual_exclusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc_conversion.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/passes/cse_pass.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/scheduling/scheduling_pass.h"
#include "xls/solvers/solver.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

namespace m = ::xls::op_matchers;

class SimplificationPass : public OptimizationCompoundPass {
 public:
  explicit SimplificationPass()
      : OptimizationCompoundPass("simp", "Simplification") {
    Add<DeadCodeEliminationPass>();
    Add<CsePass>();
  }
};

class MutualExclusionPassTest : public IrTestBase,
                                public ::testing::WithParamInterface<bool> {
 public:
  absl::StatusOr<bool> RunMutualExclusionPass(
      Package* package, SchedulingContext&& context,
      const SchedulingPassOptions& options = SchedulingPassOptions()) {
    PassResults results;
    bool changed = false;
    bool subpass_changed;
    // The param here indicates whether we are testing with proc-scoped
    // channels.
    if (GetParam()) {
      XLS_RETURN_IF_ERROR(ConvertPackageToNewStyleProcs(package));
    }
    {
      PassResults scheduling_results;
      XLS_ASSIGN_OR_RETURN(subpass_changed,
                           MutualExclusionPass().Run(
                               package, options, &scheduling_results, context));
      changed = changed || subpass_changed;
    }
    OptimizationContext opt_context;
    XLS_ASSIGN_OR_RETURN(
        subpass_changed,
        SimplificationPass().Run(package, OptimizationPassOptions(), &results,
                                 opt_context));
    changed = changed || subpass_changed;
    return changed;
  }

  absl::StatusOr<bool> RunMutualExclusionPass(
      Package* p,
      const SchedulingPassOptions& options = SchedulingPassOptions()) {
    return RunMutualExclusionPass(
        p, SchedulingContext::CreateForWholePackage(p), options);
  }
  absl::StatusOr<bool> RunMutualExclusionPass(
      FunctionBase* f,
      const SchedulingPassOptions& options = SchedulingPassOptions()) {
    return RunMutualExclusionPass(
        f->package(), SchedulingContext::CreateForSingleFunction(f), options);
  }

  absl::StatusOr<bool> RunMutualExclusionPass(
      FunctionBase* f, const SchedulingOptions& options) {
    SchedulingPassOptions pass_options;
    pass_options.scheduling_options = options;
    return RunMutualExclusionPass(f->package(),
                                  SchedulingContext::CreateForSingleFunction(f),
                                  pass_options);
  }
};

absl::StatusOr<Proc*> CreateTwoParallelSendsProc(Package* p,
                                                 std::string_view name,
                                                 Channel* channel) {
  ProcBuilder pb(name, p);
  BValue tok = pb.ReadStateElement("__token", Value::Token());
  BValue st = pb.ReadStateElement("__state", Value(UBits(0, 1)));
  BValue not_st = pb.Not(st);
  BValue lit50 = pb.Literal(UBits(50, 32));
  BValue lit60 = pb.Literal(UBits(60, 32));
  BValue send0 = pb.SendIf(channel, tok, st, lit50);
  BValue send1 = pb.SendIf(channel, tok, not_st, lit60);
  return pb.Build({pb.AfterAll({send0, send1}), not_st});
}

absl::StatusOr<Node*> FindOp(FunctionBase* f, Op op) {
  Node* result = nullptr;
  for (Node* node : f->nodes()) {
    if (node->op() == op) {
      result = node;
      break;
    }
  }
  if (result == nullptr) {
    return absl::InternalError("Could not find op");
  }
  return result;
}

int64_t NumberOfOp(FunctionBase* f, Op op) {
  int64_t result = 0;
  for (Node* node : f->nodes()) {
    if (node->op() == op) {
      ++result;
    }
  }
  return result;
}

TEST_P(MutualExclusionPassTest, TwoParallelSends) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * test_channel,
      p->CreateStreamingChannel("test_channel", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Proc * proc, CreateTwoParallelSendsProc(p.get(), "main", test_channel));
  XLS_ASSERT_OK(p->SetTop(proc));
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 1);
  XLS_EXPECT_OK(VerifyProc(proc, true));
}

TEST_P(MutualExclusionPassTest,
       TwoParallelSendsWithSmallRlimitAndRequiredMerging) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * test_channel,
      p->CreateStreamingChannel("test_channel", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Proc * proc, CreateTwoParallelSendsProc(p.get(), "main", test_channel));
  XLS_ASSERT_OK(p->SetTop(proc));
  EXPECT_THAT(RunMutualExclusionPass(
                  proc, SchedulingOptions().mutual_exclusion_z3_rlimit(1)),
              IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 1);
  XLS_EXPECT_OK(VerifyProc(proc, true));
}

TEST_P(MutualExclusionPassTest,
       TwoParallelSendsWithSmallRlimitAndOptionalMerging) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * test_channel,
      p->CreateStreamingChannel(
          "test_channel", ChannelOps::kSendOnly, p->GetBitsType(32),
          /*initial_values=*/{}, /*fifo_config=*/std::nullopt,
          /*flow_control=*/FlowControl::kReadyValid,
          /*strictness=*/ChannelStrictness::kArbitraryStaticOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      Proc * proc, CreateTwoParallelSendsProc(p.get(), "main", test_channel));
  XLS_ASSERT_OK(p->SetTop(proc));
  EXPECT_THAT(RunMutualExclusionPass(
                  proc, SchedulingOptions().mutual_exclusion_z3_rlimit(1)),
              IsOkAndHolds(false));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 2);
}

TEST_P(MutualExclusionPassTest, ThreeParallelSends) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     top proc main(__state: bits[2], init={0}) {
       literal.1: bits[2] = literal(value=1)
       add.2: bits[2] = add(literal.1, __state)
       zero_ext.3: bits[32] = zero_ext(add.2, new_bit_count=32)
       literal.4: bits[32] = literal(value=50)
       literal.5: bits[32] = literal(value=60)
       literal.6: bits[32] = literal(value=70)
       eq.7: bits[1] = eq(zero_ext.3, literal.4)
       eq.8: bits[1] = eq(zero_ext.3, literal.5)
       eq.9: bits[1] = eq(zero_ext.3, literal.6)
       __token: token = literal(value=token, id=1000)
       send.10: token = send(__token, literal.4, predicate=eq.7, channel=test_channel)
       send.11: token = send(__token, literal.5, predicate=eq.8, channel=test_channel)
       send.12: token = send(__token, literal.6, predicate=eq.9, channel=test_channel)
       next (add.2)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 1);
  XLS_EXPECT_OK(VerifyProc(proc, true));
  XLS_ASSERT_OK_AND_ASSIGN(Node * one_hot_select, FindOp(proc, Op::kOneHotSel));
  EXPECT_THAT(
      one_hot_select,
      m::OneHotSelect(m::Concat(*proc->GetNode("eq.7"), *proc->GetNode("eq.8"),
                                *proc->GetNode("eq.9")),
                      {// Note the reversed order, because concat is
                       // in diagrammatic order but one_hot_sel uses
                       // little endian.
                       *proc->GetNode("literal.6"), *proc->GetNode("literal.5"),
                       *proc->GetNode("literal.4")}));
}

TEST_P(MutualExclusionPassTest, TwoSequentialSends) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       not.1: bits[1] = not(__state)
       literal.2: bits[32] = literal(value=50)
       literal.3: bits[32] = literal(value=60)
       __token: token = literal(value=token, id=1000)
       send.4: token = send(__token, literal.2, predicate=__state, channel=test_channel)
       send.5: token = send(send.4, literal.3, predicate=not.1, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 1);
}

TEST_P(MutualExclusionPassTest, TwoSequentialSendsWithInterveningIO) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     chan other_channel(
       bits[32], id=1, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       not.1: bits[1] = not(__state)
       literal.2: bits[32] = literal(value=50)
       literal.3: bits[32] = literal(value=60)
       __token: token = literal(value=token, id=1000)
       send.4: token = send(__token, literal.2, predicate=__state, channel=test_channel)
       send.5: token = send(send.4, literal.2, channel=other_channel)
       send.6: token = send(send.5, literal.3, predicate=not.1, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(false));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 3);
}

TEST_P(MutualExclusionPassTest, Complex) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[2], id=0, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     chan other_channel(
       bits[2], id=1, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     top proc main(__state: bits[2], init={0}) {
       literal.1: bits[2] = literal(value=1)
       add.2: bits[2] = add(__state, literal.1)
       literal.3: bits[2] = literal(value=0)
       literal.4: bits[2] = literal(value=1)
       literal.5: bits[2] = literal(value=2)
       eq.6: bits[1] = eq(__state, literal.3)
       eq.7: bits[1] = eq(__state, literal.4)
       eq.8: bits[1] = eq(__state, literal.5)
       __token: token = literal(value=token, id=1000)
       send.9: token = send(__token, literal.3, predicate=eq.6, channel=test_channel)
       send.10: token = send(send.9, literal.3, channel=other_channel)
       send.11: token = send(send.10, literal.4, predicate=eq.7, channel=test_channel)
       send.12: token = send(__token, literal.5, predicate=eq.8, channel=test_channel)
       next (add.2)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), 3);
}

TEST_P(MutualExclusionPassTest, TwoParallelReceives) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_receive,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       __token: token = literal(value=token, id=1000)
       not.1: bits[1] = not(__state)
       receive.2: (token, bits[32]) = receive(__token, predicate=__state, channel=test_channel)
       tuple_index.3: token = tuple_index(receive.2, index=0)
       tuple_index.4: bits[32] = tuple_index(receive.2, index=1)
       receive.5: (token, bits[32]) = receive(__token, predicate=not.1, channel=test_channel)
       tuple_index.6: token = tuple_index(receive.5, index=0)
       tuple_index.7: bits[32] = tuple_index(receive.5, index=1)
       add.8: bits[32] = add(tuple_index.4, tuple_index.7)
       after_all.9: token = after_all(tuple_index.3, tuple_index.6)
       send.10: token = send(after_all.9, add.8, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kReceive), 1);
  XLS_EXPECT_OK(VerifyProc(proc, true));
}

TEST_P(MutualExclusionPassTest, TwoSequentialReceives) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_receive,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       __token: token = literal(value=token, id=1000)
       not.1: bits[1] = not(__state)
       receive.2: (token, bits[32]) = receive(__token, predicate=__state, channel=test_channel)
       tuple_index.3: token = tuple_index(receive.2, index=0)
       tuple_index.4: bits[32] = tuple_index(receive.2, index=1)
       receive.5: (token, bits[32]) = receive(tuple_index.3, predicate=not.1, channel=test_channel)
       tuple_index.6: token = tuple_index(receive.5, index=0)
       tuple_index.7: bits[32] = tuple_index(receive.5, index=1)
       add.8: bits[32] = add(tuple_index.4, tuple_index.7)
       after_all.9: token = after_all(tuple_index.3, tuple_index.6)
       send.10: token = send(after_all.9, add.8, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kReceive), 1);
}

TEST_P(MutualExclusionPassTest, TwoSequentialReceivesWithInterveningIO) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_receive,
       flow_control=ready_valid)

     chan other_channel(
       bits[32], id=1, kind=streaming, ops=send_only,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       __token: token = literal(value=token, id=1000)
       not.1: bits[1] = not(__state)
       receive.2: (token, bits[32]) = receive(__token, predicate=__state, channel=test_channel)
       tuple_index.3: token = tuple_index(receive.2, index=0)
       tuple_index.4: bits[32] = tuple_index(receive.2, index=1)
       send.5: token = send(tuple_index.3, tuple_index.4, channel=other_channel)
       receive.6: (token, bits[32]) = receive(send.5, predicate=not.1, channel=test_channel)
       tuple_index.7: token = tuple_index(receive.6, index=0)
       tuple_index.8: bits[32] = tuple_index(receive.6, index=1)
       add.9: bits[32] = add(tuple_index.4, tuple_index.8)
       after_all.10: token = after_all(tuple_index.3, tuple_index.7)
       send.11: token = send(after_all.10, add.9, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(false));
  EXPECT_EQ(NumberOfOp(proc, Op::kReceive), 2);
}

TEST_P(MutualExclusionPassTest, TwoSequentialReceivesWithDataDep) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[1], id=0, kind=streaming, ops=send_receive,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       __token: token = literal(value=token, id=1000)
       not.1: bits[1] = not(__state)
       receive.2: (token, bits[1]) = receive(__token, predicate=__state, channel=test_channel)
       tuple_index.3: token = tuple_index(receive.2, index=0)
       tuple_index.4: bits[1] = tuple_index(receive.2, index=1)
       and.11: bits[1] = and(not.1, tuple_index.4)
       receive.5: (token, bits[1]) = receive(tuple_index.3, predicate=and.11, channel=test_channel)
       tuple_index.6: token = tuple_index(receive.5, index=0)
       tuple_index.7: bits[1] = tuple_index(receive.5, index=1)
       add.8: bits[1] = add(tuple_index.4, tuple_index.7)
       after_all.9: token = after_all(tuple_index.3, tuple_index.6)
       send.10: token = send(after_all.9, add.8, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(false));
  EXPECT_EQ(NumberOfOp(proc, Op::kReceive), 2);
}

TEST_P(MutualExclusionPassTest, TwoReceivesDependingOnReceive) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan test_channel(
       bits[32], id=0, kind=streaming, ops=send_receive,
       flow_control=ready_valid)

     chan other_channel(
       bits[32], id=1, kind=streaming, ops=receive_only,
       flow_control=ready_valid)

     top proc main(__state: bits[1], init={0}) {
       __token: token = literal(value=token, id=1000)
       not.1: bits[1] = not(__state)
       receive.2: (token, bits[32]) = receive(__token, channel=other_channel)
       tuple_index.3: token = tuple_index(receive.2, index=0)
       tuple_index.4: bits[32] = tuple_index(receive.2, index=1)
       receive.5: (token, bits[32]) = receive(tuple_index.3, predicate=__state, channel=test_channel)
       tuple_index.7: token = tuple_index(receive.5, index=0)
       tuple_index.8: bits[32] = tuple_index(receive.5, index=1)
       receive.9: (token, bits[32]) = receive(tuple_index.3, predicate=not.1, channel=test_channel)
       tuple_index.10: token = tuple_index(receive.9, index=0)
       tuple_index.11: bits[32] = tuple_index(receive.9, index=1)
       add.12: bits[32] = add(tuple_index.4, tuple_index.8)
       add.13: bits[32] = add(add.12, tuple_index.11)
       after_all.14: token = after_all(tuple_index.7, tuple_index.10)
       send.15: token = send(after_all.14, add.13, channel=test_channel)
       next (not.1)
     }
  )"));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_THAT(RunMutualExclusionPass(proc), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kReceive), 2);
}

TEST_P(MutualExclusionPassTest, TwoProcsBothHavingTwoParallelSends) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * test_channel0,
      p->CreateStreamingChannel("test_channel0", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * test_channel1,
      p->CreateStreamingChannel("test_channel1", ChannelOps::kSendOnly,
                                p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc0, CreateTwoParallelSendsProc(
                                             p.get(), "proc0", test_channel0));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc1, CreateTwoParallelSendsProc(
                                             p.get(), "proc1", test_channel1));
  XLS_ASSERT_OK(p->SetTop(proc0));
  EXPECT_THAT(RunMutualExclusionPass(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc0, Op::kSend), 1);
  EXPECT_EQ(NumberOfOp(proc1, Op::kSend), 1);
  XLS_EXPECT_OK(VerifyProc(proc0, true));
  XLS_EXPECT_OK(VerifyProc(proc1, true));
}

TEST_P(MutualExclusionPassTest, RequiredMergeFails) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan cin0(
       bits[32], id=0, kind=streaming, ops=receive_only,
       flow_control=ready_valid)

     chan cin1(
       bits[32], id=1, kind=streaming, ops=receive_only,
       flow_control=ready_valid)

     top proc main(s: bits[1], init={0}) {
       not_s: bits[1] = not(s)
       tok: token = literal(value=token)
       rcv0_not: (token, bits[32]) = receive(tok, predicate=not_s, channel=cin0)
       rcv1_not: (token, bits[32]) = receive(tok, predicate=not_s, channel=cin1)
       tok0: token = tuple_index(rcv0_not, index=0)
       tok1: token = tuple_index(rcv1_not, index=0)
       rcv0: (token, bits[32]) = receive(tok1, predicate=s, channel=cin0)
       rcv1: (token, bits[32]) = receive(tok0, predicate=s, channel=cin1)
       next (not_s)
     }
  )"));
  EXPECT_THAT(RunMutualExclusionPass(p.get()),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("without creating a cycle")));
}

TEST_P(MutualExclusionPassTest, AvoidsCycles) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p, ParsePackage(R"(
     package test_module

     chan cin0(
       bits[32], id=0, kind=streaming, ops=receive_only,
       flow_control=ready_valid, strictness=arbitrary_static_order)

     chan cin1(
       bits[32], id=1, kind=streaming, ops=receive_only,
       flow_control=ready_valid, strictness=arbitrary_static_order)

     top proc main(s: bits[1], init={0}) {
       not_s: bits[1] = not(s)
       tok: token = literal(value=token)
       rcv0_not: (token, bits[32]) = receive(tok, predicate=not_s, channel=cin0)
       rcv1_not: (token, bits[32]) = receive(tok, predicate=not_s, channel=cin1)
       tok0: token = tuple_index(rcv0_not, index=0)
       tok1: token = tuple_index(rcv1_not, index=0)
       rcv0: (token, bits[32]) = receive(tok1, predicate=s, channel=cin0)
       rcv1: (token, bits[32]) = receive(tok0, predicate=s, channel=cin1)
       next (not_s)
     }
  )"));
  EXPECT_THAT(RunMutualExclusionPass(p.get()), IsOkAndHolds(true));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, p->GetTopAsProc());
  EXPECT_EQ(NumberOfOp(proc, Op::kReceive), 3);
}

// Make sure that we finish in a reasonable amount of time even if we have an
// inordinate number of channels assuming few conflict.
TEST_P(MutualExclusionPassTest, MassiveNumberOfChannels) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BValue state = pb.ReadStateElement("val", UBits(0, 1));
  pb.Next(state, pb.Not(state));
  static constexpr int64_t kNumChannels = 128;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto* in_channel,
      p->CreateStreamingChannel("input", ChannelOps::kReceiveOnly,
                                p->GetBitsType(kNumChannels)));
  BValue tok_tup = pb.Receive(in_channel, pb.Literal(Value::Token()));
  BValue tok = pb.TupleIndex(tok_tup, 0);
  BValue sel = pb.TupleIndex(tok_tup, 1);
  for (int64_t i = 0; i < kNumChannels; ++i) {
    XLS_ASSERT_OK_AND_ASSIGN(
        auto* chan,
        p->CreateStreamingChannel(absl::StrCat("out_", i),
                                  ChannelOps::kSendOnly, p->GetBitsType(1)));
    BValue thiz_sel = pb.BitSlice(sel, i, 1);
    pb.SendIf(chan, tok, thiz_sel, state);
    pb.SendIf(chan, tok, pb.Not(thiz_sel), pb.Literal(UBits(0, 1)));
  }

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  EXPECT_THAT(RunMutualExclusionPass(p.get()), IsOkAndHolds(true));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), kNumChannels);
}

TEST_P(MutualExclusionPassTest, MassiveNumberOfChannelsNoChange) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BValue state = pb.ReadStateElement("val", UBits(0, 1));
  pb.Next(state, pb.Not(state));
  static constexpr int64_t kNumChannels = 2048;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto* in_channel,
      p->CreateStreamingChannel("input", ChannelOps::kReceiveOnly,
                                p->GetBitsType(kNumChannels)));
  BValue tok_tup = pb.Receive(in_channel, pb.Literal(Value::Token()));
  BValue tok = pb.TupleIndex(tok_tup, 0);
  BValue sel = pb.TupleIndex(tok_tup, 1);
  for (int64_t i = 0; i < kNumChannels; ++i) {
    XLS_ASSERT_OK_AND_ASSIGN(
        auto* chan,
        p->CreateStreamingChannel(absl::StrCat("out_", i),
                                  ChannelOps::kSendOnly, p->GetBitsType(1)));
    BValue thiz_sel = pb.BitSlice(sel, i, 1);
    pb.SendIf(chan, tok, thiz_sel, state);
  }

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK(p->SetTop(proc));

  EXPECT_THAT(RunMutualExclusionPass(p.get()), IsOkAndHolds(false));
  EXPECT_EQ(NumberOfOp(proc, Op::kSend), kNumChannels);
}

absl::StatusOr<solvers::ProverResult> TryProveExclusiveWithRlimit(
    solvers::Solver& solver, Function* f, Node* lhs, Node* rhs,
    int64_t rlimit) {
  XLS_ASSIGN_OR_RETURN(auto instance, solver.CreateSolverInstance(
                                          f, /*allow_unsupported=*/true));
  solvers::SolverLimit limit;
  limit.deterministic_limit = rlimit;
  instance->SetLimit(limit);
  return instance->TryProve(lhs, solvers::Predicate::IsExclusiveWith(rhs));
}

struct PairProbeResult {
  bool ab_ok;
  bool ba_ok;
};

absl::StatusOr<PairProbeResult> ProbeExclusivePairAtRlimit(
    solvers::Solver& solver, Function* f, Node* pa, Node* pb, int64_t rlimit) {
  absl::StatusOr<solvers::ProverResult> res_ab =
      TryProveExclusiveWithRlimit(solver, f, pa, pb, rlimit);
  bool ok_ab = res_ab.status().code() != absl::StatusCode::kDeadlineExceeded;
  if (ok_ab) {
    XLS_RETURN_IF_ERROR(res_ab.status());
    if (!std::holds_alternative<solvers::ProvenTrue>(*res_ab)) {
      return absl::InternalError("Expected ProvenTrue for (pa, pb)");
    }
  }
  absl::StatusOr<solvers::ProverResult> res_ba =
      TryProveExclusiveWithRlimit(solver, f, pb, pa, rlimit);
  bool ok_ba = res_ba.status().code() != absl::StatusCode::kDeadlineExceeded;
  if (ok_ba) {
    XLS_RETURN_IF_ERROR(res_ba.status());
    if (!std::holds_alternative<solvers::ProvenTrue>(*res_ba)) {
      return absl::InternalError("Expected ProvenTrue for (pb, pa)");
    }
  }
  return PairProbeResult{.ab_ok = ok_ab, .ba_ok = ok_ba};
}

struct OrderSensitiveRlimit {
  int64_t rlimit;
  bool ab_faster;
};

// Finds a deterministic rlimit at which proving mutual exclusion in one
// argument order succeeds while the reversed order exceeds the limit.
absl::StatusOr<OrderSensitiveRlimit> FindOrderSensitiveRlimit(
    solvers::Solver& solver, Function* f, Node* pa, Node* pb) {
  constexpr int64_t kMaxRlimit = 1000000;
  int64_t lo = 1;
  int64_t hi = 1;
  while (true) {
    XLS_ASSIGN_OR_RETURN(PairProbeResult probe,
                         ProbeExclusivePairAtRlimit(solver, f, pa, pb, hi));
    if (probe.ab_ok != probe.ba_ok) {
      return OrderSensitiveRlimit{.rlimit = hi, .ab_faster = probe.ab_ok};
    }
    if (probe.ab_ok && probe.ba_ok) {
      break;
    }
    if (hi >= kMaxRlimit) {
      return absl::DeadlineExceededError(
          "Could not prove exclusivity within kMaxRlimit");
    }
    lo = hi + 1;
    hi = std::min(hi * 2, kMaxRlimit);
  }
  while (lo < hi) {
    int64_t mid = lo + (hi - lo) / 2;
    XLS_ASSIGN_OR_RETURN(PairProbeResult probe,
                         ProbeExclusivePairAtRlimit(solver, f, pa, pb, mid));
    if (probe.ab_ok != probe.ba_ok) {
      return OrderSensitiveRlimit{.rlimit = mid, .ab_faster = probe.ab_ok};
    }
    if (!probe.ab_ok) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return absl::NotFoundError(
      "Could not find an order-sensitive rlimit threshold");
}

TEST_P(MutualExclusionPassTest, NonOrderRequestsCauseNonDeterministicResults) {
  auto p = std::make_unique<Package>("p");
  FunctionBuilder fb("f", p.get());
  BValue x = fb.Param("x", p->GetBitsType(7));
  BValue y = fb.Param("y", p->GetBitsType(7));
  BValue z = fb.Param("z", p->GetBitsType(7));

  // Mathematically (x + y) == (x ^ y) + ((x & y) << 1), so pa and pb are
  // mutually exclusive, but structurally asymmetric so Z3 consumes different
  // deterministic rlimits depending on argument order across Z3 versions.
  BValue sum = fb.Add(x, y);
  BValue carry_sum =
      fb.Add(fb.Xor(x, y), fb.Shll(fb.And(x, y), fb.Literal(UBits(1, 7))));
  BValue pa = fb.Eq(fb.UMul(sum, z), fb.Literal(UBits(0x2a, 7)));
  BValue pb = fb.Eq(fb.UMul(carry_sum, z), fb.Literal(UBits(0x2b, 7)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto solver,
                           solvers::CreateSolver(solvers::SolverKind::kZ3));

  XLS_ASSERT_OK_AND_ASSIGN(
      OrderSensitiveRlimit split,
      FindOrderSensitiveRlimit(*solver, f, pa.node(), pb.node()));
  Node* fast_lhs = split.ab_faster ? pa.node() : pb.node();
  Node* fast_rhs = split.ab_faster ? pb.node() : pa.node();

  auto res1 =
      TryProveExclusiveWithRlimit(*solver, f, fast_lhs, fast_rhs, split.rlimit);
  ASSERT_THAT(res1, absl_testing::IsOk());
  EXPECT_TRUE(std::holds_alternative<solvers::ProvenTrue>(*res1));

  auto res2 =
      TryProveExclusiveWithRlimit(*solver, f, fast_rhs, fast_lhs, split.rlimit);
  EXPECT_THAT(res2.status(),
              absl_testing::StatusIs(absl::StatusCode::kDeadlineExceeded));
}

INSTANTIATE_TEST_SUITE_P(MutualExclusionPassTestSuite, MutualExclusionPassTest,
                         testing::Values(false, true));

}  // namespace
}  // namespace xls
