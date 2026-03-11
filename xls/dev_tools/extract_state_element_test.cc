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

#include "xls/dev_tools/extract_state_element.h"

#include <filesystem>
#include <string_view>

#include "gtest/gtest.h"
#include "absl/strings/str_format.h"
#include "xls/common/golden_files.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/proc.h"
#include "xls/ir/value.h"

namespace xls {
namespace {

constexpr std::string_view kTestName = "extract_state_element_test";
constexpr std::string_view kTestdataPath = "xls/dev_tools/testdata";

static std::filesystem::path TestFilePath(std::string_view test_name) {
  return absl::StrFormat("%s/%s_%s.ir", kTestdataPath, kTestName, test_name);
}

class ExtractStateElementTest : public IrTestBase {};
TEST_F(ExtractStateElementTest, NoSendState) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan,
      p->CreateStreamingChannel("inp_chan", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue a = pb.ReadStateElement("a", UBits(1, 32));
  BValue b = pb.ReadStateElement("b", UBits(1, 32));
  BValue c = pb.ReadStateElement("c", UBits(1, 32));
  BValue d = pb.ReadStateElement("d", UBits(1, 32));
  pb.Next(a, pb.Add(a, b));
  pb.Next(b, pb.Add(c, a));
  pb.Next(c, pb.Add(a, d));
  pb.Next(d,
          pb.Add(pb.TupleIndex(pb.Receive(chan, pb.Literal(Value::Token())), 1),
                 c));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto new_pkg,
                           ExtractStateElementsInNewPackage(
                               proc,
                               {a.node()->As<StateRead>()->state_element(),
                                b.node()->As<StateRead>()->state_element()},
                               /*send_state_values=*/false));
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}

TEST_F(ExtractStateElementTest, SendState) {
  auto p = CreatePackage();
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * chan,
      p->CreateStreamingChannel("inp_chan", ChannelOps::kReceiveOnly,
                                p->GetBitsType(32)));
  ProcBuilder pb(TestName(), p.get());
  BValue a = pb.ReadStateElement("a", UBits(1, 32));
  BValue b = pb.ReadStateElement("b", UBits(1, 32));
  BValue c = pb.ReadStateElement("c", UBits(1, 32));
  BValue d = pb.ReadStateElement("d", UBits(1, 32));
  pb.Next(a, pb.Add(a, b));
  pb.Next(b, pb.Add(c, a));
  pb.Next(c, pb.Add(a, d));
  pb.Next(d,
          pb.Add(pb.TupleIndex(pb.Receive(chan, pb.Literal(Value::Token())), 1),
                 c));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto new_pkg,
                           ExtractStateElementsInNewPackage(
                               proc,
                               {a.node()->As<StateRead>()->state_element(),
                                b.node()->As<StateRead>()->state_element()},
                               /*send_state_values=*/true));
  RecordProperty("ir", new_pkg->DumpIr());
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}

TEST_F(ExtractStateElementTest, SendStateDecoupledNext) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel chan = pb.AddInputChannel("inp_chan", p->GetBitsType(32));
  BStateElement state_element_a = pb.StateElement("a", Value(UBits(1, 32)),
                                                  /*non_synthesizable=*/false);
  BStateElement state_element_b = pb.StateElement("b", Value(UBits(1, 32)),
                                                  /*non_synthesizable=*/false);
  BStateElement state_element_c = pb.StateElement("c", Value(UBits(1, 32)),
                                                  /*non_synthesizable=*/false);
  BStateElement state_element_d = pb.StateElement("d", Value(UBits(1, 32)),
                                                  /*non_synthesizable=*/false);
  BValue a = pb.StateRead(state_element_a);
  BValue b = pb.StateRead(state_element_b);
  BValue c = pb.StateRead(state_element_c);
  BValue d = pb.StateRead(state_element_d);
  pb.Next(state_element_a, pb.Add(a, b));
  pb.Next(state_element_b, pb.Add(c, a));
  pb.Next(state_element_c, pb.Add(a, d));
  pb.Next(state_element_d,
          pb.Add(pb.TupleIndex(pb.Receive(chan, pb.Literal(Value::Token())), 1),
                 c));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(auto new_pkg, ExtractStateElementsInNewPackage(
                                             proc,
                                             {state_element_a.state_element(),
                                              state_element_b.state_element()},
                                             /*send_state_values=*/true));
  RecordProperty("ir", new_pkg->DumpIr());
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}

TEST_F(ExtractStateElementTest, MultipleStateReads) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel chan = pb.AddInputChannel("inp_chan", p->GetBitsType(32));
  BStateElement cond_element = pb.StateElement("cond", Value(UBits(1, 1)));
  BValue cond = pb.StateRead(cond_element);
  BValue not_cond = pb.Not(cond);

  BStateElement a = pb.StateElement("a", Value(UBits(1, 32)));
  BStateElement b = pb.StateElement("b", Value(UBits(1, 32)));
  BStateElement c = pb.StateElement("c", Value(UBits(1, 32)));

  // Multiple reads on extracted state element 'a'.
  BValue a_read1 = pb.StateRead(a, cond);
  BValue a_read2 = pb.StateRead(a, not_cond);

  // Multiple reads on non-extracted state element 'b'.
  BValue b_read1 = pb.StateRead(b, cond);
  BValue b_read2 = pb.StateRead(b, not_cond);

  // Unused read on non-extracted state element 'c'.
  pb.StateRead(c);

  pb.Next(cond_element, not_cond);
  pb.Next(a, pb.Add(a_read1, b_read1), cond);
  pb.Next(a, pb.Add(a_read2, b_read2), not_cond);
  pb.Next(b,
          pb.Add(pb.TupleIndex(pb.Receive(chan, pb.Literal(Value::Token())), 1),
                 a_read1));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto new_pkg, ExtractStateElementsInNewPackage(
                        proc, {a.state_element(), cond_element.state_element()},
                        /*send_state_values=*/false));
  RecordProperty("ir", new_pkg->DumpIr());
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}

TEST_F(ExtractStateElementTest, SendStateMultipleStateReads) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel chan = pb.AddInputChannel("inp_chan", p->GetBitsType(32));
  BStateElement cond_element = pb.StateElement("cond", Value(UBits(1, 1)));
  BValue cond = pb.StateRead(cond_element);
  BValue not_cond = pb.Not(cond);

  BStateElement a = pb.StateElement("a", Value(UBits(1, 32)));
  BStateElement b = pb.StateElement("b", Value(UBits(1, 32)));
  BStateElement c = pb.StateElement("c", Value(UBits(1, 32)));

  // Multiple reads on extracted state element 'a'.
  BValue a_read1 = pb.StateRead(a, cond);
  BValue a_read2 = pb.StateRead(a, not_cond);

  // Multiple reads on non-extracted state element 'b'.
  BValue b_read1 = pb.StateRead(b, cond);
  BValue b_read2 = pb.StateRead(b, not_cond);

  // Unused read on non-extracted state element 'c'.
  pb.StateRead(c);

  pb.Next(cond_element, not_cond);
  pb.Next(a, pb.Add(a_read1, b_read1), cond);
  pb.Next(a, pb.Add(a_read2, b_read2), not_cond);
  pb.Next(b,
          pb.Add(pb.TupleIndex(pb.Receive(chan, pb.Literal(Value::Token())), 1),
                 a_read1));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto new_pkg, ExtractStateElementsInNewPackage(
                        proc, {a.state_element(), cond_element.state_element()},
                        /*send_state_values=*/true));
  RecordProperty("ir", new_pkg->DumpIr());
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}

TEST_F(ExtractStateElementTest, MultipleReceivesOnSameChannel) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel chan = pb.AddInputChannel("data_in", p->GetBitsType(32));

  BStateElement cond_element = pb.StateElement("cond", Value(UBits(1, 1)));
  BValue cond = pb.StateRead(cond_element);
  BValue not_cond = pb.Not(cond);

  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));

  // Two separate Receive nodes reading from the same channel with mutually
  // exclusive predicates:
  BValue recv1 =
      pb.TupleIndex(pb.ReceiveIf(chan, pb.Literal(Value::Token()), cond), 1);
  BValue recv2 = pb.TupleIndex(
      pb.ReceiveIf(chan, pb.Literal(Value::Token()), not_cond), 1);

  pb.Next(cond_element, not_cond);
  pb.Next(st, pb.Add(recv1, recv2));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto new_pkg,
      ExtractStateElementsInNewPackage(
          proc, {st.state_element(), cond_element.state_element()},
          /*send_state_values=*/false));
  RecordProperty("ir", new_pkg->DumpIr());
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}

TEST_F(ExtractStateElementTest, ReceiveThenRepeatedPeeksOnSameChannel) {
  auto p = CreatePackage();
  TokenlessProcBuilder pb(NewStyleProc{}, TestName(), "tkn", p.get());
  BReceiveChannel chan = pb.AddInputChannel("data_in", p->GetBitsType(32));
  BStateElement st = pb.StateElement("st", Value(UBits(0, 32)));
  BValue received = pb.Receive(chan);
  auto [first, first_valid] = pb.Peek(chan);
  auto [second, second_valid] = pb.Peek(chan);
  pb.Next(st, pb.Add(received, pb.Add(first, second)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());

  XLS_ASSERT_OK_AND_ASSIGN(auto new_pkg, ExtractStateElementsInNewPackage(
                                             proc, {st.state_element()},
                                             /*send_state_values=*/false));
  RecordProperty("ir", new_pkg->DumpIr());
  ExpectEqualToGoldenFile(TestFilePath(TestName()), new_pkg->DumpIr());
}
}  // namespace
}  // namespace xls
