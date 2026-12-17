// Copyright 2020 The XLS Authors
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

#include "xls/ir/function_builder.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/fileno.h"
#include "xls/ir/format_preference.h"
#include "xls/ir/format_strings.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"

namespace m = ::xls::op_matchers;

namespace xls {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Optional;
using ::testing::StrEq;

TEST(FunctionBuilderTest, SimpleSourceLocation) {
  // Lineno/Colno are faked out here.
  const Lineno lineno(7);
  const Colno colno(11);

  Package p("p");
  SourceLocation loc = p.AddSourceLocation(__FILE__, lineno, colno);
  FunctionBuilder b("f", &p);

  Type* bits_32 = p.GetBitsType(32);
  auto x = b.Param("x", bits_32, SourceInfo(loc));

  ASSERT_EQ(x.node()->loc().locations.size(), 1);
  EXPECT_EQ(__FILE__ ":7",
            p.SourceLocationToString(x.node()->loc().locations[0]));
}

TEST(FunctionBuilderTest, CheckFilenameToFilenoLookup) {
  const std::string filename("fake_file.cc");
  Package p("p");

  // Verify two AddSourceLocation calls to the same filename result in correct
  // filename lookups.

  SourceLocation loc0 = p.AddSourceLocation(filename, Lineno(7), Colno(11));
  EXPECT_EQ("fake_file.cc:7", p.SourceLocationToString(loc0));

  SourceLocation loc1 = p.AddSourceLocation(filename, Lineno(8), Colno(12));
  EXPECT_EQ("fake_file.cc:8", p.SourceLocationToString(loc1));
}

TEST(FunctionBuilderTest, CheckUnknownFileToString) {
  Package p("p");
  SourceLocation loc(Fileno(1), Lineno(7), Colno(11));
  EXPECT_EQ("UNKNOWN:7", p.SourceLocationToString(loc));
}

TEST(FunctionBuilderTest, EmptyFunctionTest) {
  Package p("p");
  FunctionBuilder b("empty", &p);
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Function cannot be empty")));
}

TEST(FunctionBuilderTest, LessThanTest) {
  Package p("p");
  FunctionBuilder b("lt", &p);
  BitsType* type = p.GetBitsType(33);
  b.ULt(b.Param("a", type), b.Param("b", type));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  Node* lt = func->return_value();
  EXPECT_EQ(lt->op(), Op::kULt);
  EXPECT_EQ(lt->GetType(), p.GetBitsType(1));
}

TEST(FunctionBuilderTest, NonRootReturnValue) {
  Package p("p");
  FunctionBuilder b("lt", &p);
  BitsType* type = p.GetBitsType(7);
  BValue and_node = b.And(b.Param("a", type), b.Param("b", type));
  b.Negate(and_node);
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.BuildWithReturnValue(and_node));
  Node* return_value = func->return_value();
  EXPECT_EQ(return_value->op(), Op::kAnd);
}

TEST(FunctionBuilderTest, LiteralTupleTest) {
  Package p("p");
  FunctionBuilder b("literal_tuple", &p);
  BValue literal_node =
      b.Literal(Value::Tuple({Value(UBits(1, 2)), Value(UBits(3, 3))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func,
                           b.BuildWithReturnValue(literal_node));
  EXPECT_TRUE(func->GetType()->return_type()->IsTuple());
}

TEST(FunctionBuilderTest, NonTupleValueToTupleIndex) {
  Package p("p");
  FunctionBuilder b("tuple_index_test", &p);
  b.TupleIndex(b.Param("x", p.GetBitsType(32)), 0);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Operand of tuple-index must be tuple-typed")));
}

TEST(FunctionBuilderTest, TupleIndexOutOfBounds) {
  Package p("p");
  FunctionBuilder b("tuple_index_oob_test", &p);
  BitsType* u32 = p.GetBitsType(32);
  BValue tup = b.Tuple({b.Param("a", u32), b.Param("b", u32)});
  b.TupleIndex(tup, 2);
  absl::Status status = b.Build().status();
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Tuple index 2 out of range for tuple "
                                         "type (bits[32], bits[32])")));
}

TEST(FunctionBuilderTest, LiteralArrayTest) {
  Package p("p");
  FunctionBuilder b("literal_array", &p);
  BValue literal_node =
      b.Literal(Value::ArrayOrDie({Value(UBits(1, 2)), Value(UBits(3, 2))}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func,
                           b.BuildWithReturnValue(literal_node));
  EXPECT_TRUE(func->GetType()->return_type()->IsArray());
}

TEST(FunctionBuilderTest, MapTest) {
  Package p("p");
  const int kElementCount = 123;
  BitsType* element_type = p.GetBitsType(42);
  ArrayType* array_type = p.GetArrayType(kElementCount, element_type);
  Function* to_apply;
  {
    FunctionBuilder b("to_apply", &p);
    b.ULt(b.Param("element", element_type),
          b.Literal(Value(UBits(10, element_type->bit_count()))));
    XLS_ASSERT_OK_AND_ASSIGN(to_apply, b.Build());
  }
  Function* top;
  {
    FunctionBuilder b("top_f", &p);
    b.Map(b.Param("input", array_type), to_apply);
    XLS_ASSERT_OK_AND_ASSIGN(top, b.Build());
  }
  Node* map = top->return_value();
  EXPECT_EQ(map->op(), Op::kMap);
  EXPECT_EQ(to_apply->return_value()->GetType(), p.GetBitsType(1));
  EXPECT_EQ(map->GetType(),
            p.GetArrayType(kElementCount, to_apply->return_value()->GetType()));
}

TEST(FunctionBuilderTest, Match) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* cond_type = p.GetBitsType(8);
  BitsType* value_type = p.GetBitsType(32);
  BValue cond = b.Param("cond", cond_type);
  BValue x = b.Param("x", value_type);
  BValue y = b.Param("y", value_type);
  BValue z = b.Param("z", value_type);
  BValue the_default = b.Param("default", value_type);
  b.Match(cond,
          {{b.Literal(UBits(42, 8)), x},
           {b.Literal(UBits(123, 8)), y},
           {b.Literal(UBits(8, 8)), z}},
          the_default);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Concat(m::Eq(m::Param("cond"), m::Literal(8)),
                                  m::Eq(m::Param("cond"), m::Literal(123)),
                                  m::Eq(m::Param("cond"), m::Literal(42))),
                        /*cases=*/{m::Param("x"), m::Param("y"), m::Param("z")},
                        m::Param("default")));
}

TEST(FunctionBuilderTest, MatchTrue) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* pred_type = p.GetBitsType(1);
  BitsType* value_type = p.GetBitsType(32);
  BValue p0 = b.Param("p0", pred_type);
  BValue p1 = b.Param("p1", pred_type);
  BValue p2 = b.Param("p2", pred_type);
  BValue x = b.Param("x", value_type);
  BValue y = b.Param("y", value_type);
  BValue z = b.Param("z", value_type);
  BValue the_default = b.Param("default", value_type);
  b.MatchTrue({{p0, x}, {p1, y}, {p2, z}}, the_default);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(
                  m::Concat(m::Param("p2"), m::Param("p1"), m::Param("p0")),
                  /*cases=*/{m::Param("x"), m::Param("y"), m::Param("z")},
                  m::Param("default")));
}

// Note: for API consistency we allow the definition of MatchTrue to work when
// there are zero cases given and only a default.
TEST(FunctionBuilderTest, MatchTrueNoCaseArmsOnlyDefault) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* value_type = p.GetBitsType(32);
  BValue the_default = b.Param("default", value_type);
  b.MatchTrue({}, the_default);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              m::PrioritySelect(m::Concat(),
                                /*cases=*/{}, m::Param("default")));
}

TEST(FunctionBuilderTest, PrioritySelectOp) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* sel_type = p.GetBitsType(3);
  BitsType* value_type = p.GetBitsType(32);
  BValue sel = b.Param("sel", sel_type);
  BValue x = b.Param("x", value_type);
  BValue y = b.Param("y", value_type);
  BValue z = b.Param("z", value_type);
  BValue d = b.Param("d", value_type);
  b.PrioritySelect(sel, {x, y, z}, d);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(
      f->return_value(),
      m::PrioritySelect(m::Param("sel"),
                        /*cases=*/{m::Param("x"), m::Param("y"), m::Param("z")},
                        /*default_value=*/m::Param("d")));
}

TEST(FunctionBuilderTest, ConcatTuples) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* value_type = p.GetBitsType(32);
  BValue x = b.Param("x", value_type);
  BValue t = b.Tuple({x});
  b.Concat({t, t});
  EXPECT_THAT(b.Build(), absl_testing::StatusIs(
                             absl::StatusCode::kInvalidArgument,
                             testing::HasSubstr("it has non-bits type")));
}

TEST(FunctionBuilderTest, AfterAll) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  BValue token_a = fb.AfterAll({});
  BValue token_b = fb.AfterAll({});
  fb.AfterAll({token_a, token_b});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(f->return_value(), m::AfterAll(m::AfterAll(), m::AfterAll()));
}

TEST(FunctionBuilderTest, AfterAllNonTokenArg) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  BValue token_a = fb.AfterAll({});
  BitsType* value_type = p.GetBitsType(32);
  BValue x = fb.Param("x", value_type);
  fb.AfterAll({token_a, x});

  EXPECT_THAT(
      fb.Build(),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr("Dependency type bits[32] is not a token.")));
}

TEST(FunctionBuilderTest, MinDelay) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  BValue token = fb.AfterAll({});
  fb.MinDelay(token, /*delay=*/3);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(f->return_value(), m::MinDelay(m::AfterAll(), /*delay=*/3));
}

TEST(FunctionBuilderTest, MinDelayZero) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  BValue token = fb.AfterAll({});
  fb.MinDelay(token, /*delay=*/0);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(f->return_value(), m::MinDelay(m::AfterAll(), /*delay=*/0));
}

TEST(FunctionBuilderTest, MinDelayNonTokenArg) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  BitsType* value_type = p.GetBitsType(32);
  BValue x = fb.Param("x", value_type);
  fb.MinDelay(x, /*delay=*/1);

  EXPECT_THAT(fb.Build(),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Input type bits[32] is not a token.")));
}

TEST(FunctionBuilderTest, MinDelayNegative) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  BValue token = fb.AfterAll({});
  fb.MinDelay(token, /*delay=*/-5);

  EXPECT_THAT(fb.Build(), absl_testing::StatusIs(
                              absl::StatusCode::kInvalidArgument,
                              testing::HasSubstr("Delay cannot be negative")));
}

TEST(FunctionBuilderTest, MinDelayNegativeWithGetError) {
  Package p("p");
  FunctionBuilder fb("f", &p);
  XLS_EXPECT_OK(fb.GetError());

  BValue token = fb.AfterAll({});
  fb.MinDelay(token, /*delay=*/-5);

  EXPECT_THAT(
      fb.GetError(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             testing::HasSubstr("Delay cannot be negative")));
}

TEST(FunctionBuilderTest, ArrayIndexBits) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* value_type = p.GetBitsType(32);
  BValue x = b.Param("x", value_type);
  b.ArrayIndex(x, {x});
  EXPECT_THAT(
      b.Build(),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr(
              "Too many indices (1) to index into array of type bits[32]")));
}

TEST(FunctionBuilderTest, ArrayUpdateLiterals) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.ArrayUpdate(b.Literal(Value::UBitsArray({1, 2}, 32).value()),
                b.Literal(Value(UBits(99, 32))),
                {b.Literal(Value(UBits(0, 32)))});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(), m::Type("bits[32][2]"));
  EXPECT_THAT(f->return_value(),
              m::ArrayUpdate(m::Literal("[bits[32]: 1, bits[32]: 2]"),
                             m::Literal("bits[32]: 99"),
                             /*indices=*/{m::Literal("bits[32]: 0")}));
}

TEST(FunctionBuilderTest, ArrayUpdateOnNonArray) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.ArrayUpdate(b.Literal(Value(UBits(1, 32))), b.Literal(Value(UBits(99, 32))),
                {b.Literal(Value(UBits(1, 32)))});
  EXPECT_THAT(
      b.Build(),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr(
              "Too many indices (1) to index into array of type bits[32]")));
}

TEST(FunctionBuilderTest, ArrayUpdateIncompatibleUpdateValue) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.ArrayUpdate(
      b.Literal(Value::ArrayOrDie({Value(UBits(1, 32)), Value(UBits(2, 32))})),
      b.Literal(Value(UBits(99, 64))), {b.Literal(Value(UBits(1, 32)))});
  EXPECT_THAT(b.Build(),
              absl_testing::StatusIs(
                  absl::StatusCode::kInvalidArgument,
                  testing::HasSubstr("Expected update value to have type "
                                     "bits[32]; has type bits[64]")));
}

TEST(FunctionBuilderTest, DynamicBitSlice) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* value_type = p.GetBitsType(32);
  BValue x = b.Param("x", value_type);
  BValue start = b.Param("start", value_type);
  b.DynamicBitSlice(x, start, 4);
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  EXPECT_THAT(func->return_value(),
              AllOf(m::DynamicBitSlice(), m::Type("bits[4]")));
}

TEST(FunctionBuilderTest, FullWidthDecode) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Decode(b.Param("x", p.GetBitsType(7)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Param()), m::Type("bits[128]")));
}

TEST(FunctionBuilderTest, NarrowedDecode) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Decode(b.Param("x", p.GetBitsType(7)), /*width=*/42);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Param()), m::Type("bits[42]")));
}

TEST(FunctionBuilderTest, OneBitDecode) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Decode(b.Param("x", p.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Decode(m::Param()), m::Type("bits[2]")));
}

TEST(FunctionBuilderTest, EncodePowerOfTwo) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Encode(b.Param("x", p.GetBitsType(256)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Encode(m::Param()), m::Type("bits[8]")));
}

TEST(FunctionBuilderTest, EncodeLessThanPowerOfTwo) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Encode(b.Param("x", p.GetBitsType(255)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Encode(m::Param()), m::Type("bits[8]")));
}

TEST(FunctionBuilderTest, EncodeGreaterThanPowerOfTwo) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Encode(b.Param("x", p.GetBitsType(257)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Encode(m::Param()), m::Type("bits[9]")));
}

TEST(FunctionBuilderTest, OneBitEncode) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Encode(b.Param("x", p.GetBitsType(1)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(),
              AllOf(m::Encode(m::Param()), m::Type("bits[0]")));
}

TEST(FunctionBuilderTest, BuildTwiceFails) {
  Package p("p");
  FunctionBuilder b("lt", &p);
  BitsType* type = p.GetBitsType(33);
  b.ULt(b.Param("a", type), b.Param("b", type));

  XLS_EXPECT_OK(b.Build());
  absl::StatusOr<Function*> result = b.Build();

  EXPECT_THAT(result, StatusIs(absl::StatusCode::kFailedPrecondition,
                               HasSubstr("multiple times")));
}

TEST(FunctionBuilderTest, UnreadStateElementAndStateRead) {
  Package p("p");
  ProcBuilder b("unread_state_test", &p);

  BStateElement state_element = b.StateElement("my_state", Value(UBits(42, 32)),
                                               /*non_synthesizable=*/false);

  BValue cond = b.Literal(UBits(1, 1));
  BValue not_cond = b.Not(cond);

  BValue read0 = b.StateRead(state_element, cond);
  BValue read1 = b.StateRead(state_element, not_cond, "labeled_read");

  BValue selected = b.Select(cond, {read1, read0});

  b.Next(state_element, selected);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build());

  EXPECT_THAT(proc->StateElements(),
              ElementsAre(m::StateElement("my_state", Value(UBits(42, 32)))));

  EXPECT_EQ(
      proc->GetStateReadsByStateElement(state_element.state_element()).size(),
      2);
}

TEST(FunctionBuilderTest, SendAndReceive) {
  Package p("p");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch0, p.CreateStreamingChannel("ch0", ChannelOps::kSendReceive,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch1, p.CreateStreamingChannel("ch1", ChannelOps::kSendReceive,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch2, p.CreateStreamingChannel("ch2", ChannelOps::kSendReceive,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch3, p.CreateStreamingChannel("ch3", ChannelOps::kSendReceive,
                                              p.GetBitsType(32)));

  ProcBuilder b("sending_receiving", &p);
  BValue my_token = b.ReadStateElement("my_token", Value::Token());
  BValue state = b.ReadStateElement("my_state", Value(UBits(42, 32)));
  BValue send = b.Send(ch0, my_token, state);
  BValue receive = b.Receive(ch1, my_token);
  BValue pred = b.Literal(UBits(1, 1));
  BValue send_if = b.SendIf(ch2, my_token, pred, state);
  BValue receive_if = b.ReceiveIf(ch3, my_token, pred);
  BValue after_all = b.AfterAll(
      {send, b.TupleIndex(receive, 0), send_if, b.TupleIndex(receive_if, 0)});
  BValue next_state =
      b.Add(b.TupleIndex(receive, 1), b.TupleIndex(receive_if, 1));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build({after_all, next_state}));

  EXPECT_THAT(
      proc->next_values(proc->GetStateElement(0)),
      ElementsAre(m::Next(
          proc->GetStateElement(0),
          m::AfterAll(m::Send(), m::TupleIndex(m::Receive()),
                      m::Send(m::StateRead(), m::StateRead(), m::Literal(1)),
                      m::TupleIndex(m::Receive())))));
  EXPECT_THAT(proc->next_values(proc->GetStateElement(1)),
              ElementsAre(m::Next(proc->GetStateElement(1),
                                  m::Add(m::TupleIndex(m::Receive()),
                                         m::TupleIndex(m::Receive())))));

  EXPECT_THAT(proc->StateElements(),
              ElementsAre(m::StateElement("my_token", Value::Token()),
                          m::StateElement("my_state", Value(UBits(42, 32)))));

  EXPECT_EQ(send.node()->GetType(), p.GetTokenType());
  EXPECT_EQ(send_if.node()->GetType(), p.GetTokenType());
  EXPECT_EQ(receive.node()->GetType(),
            p.GetTupleType({p.GetTokenType(), ch1->type()}));
  EXPECT_EQ(receive_if.node()->GetType(),
            p.GetTupleType({p.GetTokenType(), ch3->type()}));
}

TEST(FunctionBuilderTest, NonBlockingAndBlockingReceives) {
  Package p("p");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in0, p.CreateStreamingChannel("in0", ChannelOps::kReceiveOnly,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in1, p.CreateStreamingChannel("in1", ChannelOps::kReceiveOnly,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in2, p.CreateSingleValueChannel("in2", ChannelOps::kReceiveOnly,
                                                p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * in3, p.CreateSingleValueChannel("in3", ChannelOps::kReceiveOnly,
                                                p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out0, p.CreateStreamingChannel("out0", ChannelOps::kSendOnly,
                                               p.GetBitsType(32)));

  TokenlessProcBuilder b("nb_and_b_receives", /*token_name=*/"tkn", &p);

  // Streaming blocking receive.
  BValue in0_data = b.Receive(in0);

  // Streaming non-blocking receive.
  auto [in1_data, in1_valid] = b.ReceiveNonBlocking(in1);

  // Single-value blocking receive (which will not block).
  BValue in2_data = b.Receive(in2);

  // Single-value non-blocking receive which will always return a valid.
  auto [in3_data, in3_valid] = b.ReceiveNonBlocking(in3);

  BValue sum = b.Add(in0_data, b.Add(in1_data, b.Add(in2_data, in3_data)));
  b.Send(out0, sum);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build({}));

  // Check that the receive nodes are of the expected type.
  // Non-blocking nodes will have an extra bit for valid.
  EXPECT_EQ(in0_data.node()->GetType(), in0->type());
  EXPECT_EQ(in1_valid.node()->GetType(), p.GetBitsType(1));
  EXPECT_EQ(in2_data.node()->GetType(), in2->type());
  EXPECT_EQ(in3_data.node()->GetType(), in3->type());
  EXPECT_EQ(in3_valid.node()->GetType(), p.GetBitsType(1));

  // Check that the receive nodes are correctly built as either
  // blocking or non-blocking.
  for (Node* node : proc->nodes()) {
    if (!node->Is<Receive>()) {
      continue;
    }

    Receive* receive = node->As<Receive>();
    XLS_ASSERT_OK_AND_ASSIGN(Channel * channel, GetChannelUsedByNode(receive));

    if (channel == in0 || channel == in2) {
      EXPECT_TRUE(receive->is_blocking());
    } else {
      EXPECT_FALSE(receive->is_blocking());
    }
  }
}

TEST(FunctionBuilderTest, WrongAddOpMethodBinOp) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.AddBinOp(Op::kEq, b.Param("x", p.GetBitsType(32)),
             b.Param("y", p.GetBitsType(32)));
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Op eq is not a operation of class BinOp")));
}

TEST(FunctionBuilderTest, WrongAddOpMethodUnaryOp) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.AddUnOp(Op::kAdd, b.Param("x", p.GetBitsType(32)));
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Op add is not a operation of class UnOp")));
}

TEST(FunctionBuilderTest, WrongAddOpMethodCompareOp) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.AddCompareOp(Op::kNeg, b.Param("x", p.GetBitsType(32)),
                 b.Param("y", p.GetBitsType(32)));
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Op neg is not a operation of class CompareOp")));
}

TEST(FunctionBuilderTest, WrongAddOpMethodNaryOp) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.AddNaryOp(Op::kNe, {b.Param("x", p.GetBitsType(32)),
                        b.Param("y", p.GetBitsType(32))});
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Op ne is not a operation of class NaryOp")));
}

TEST(FunctionBuilderTest, NamedOps) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BitsType* type = p.GetBitsType(7);
  BValue and_node = b.And(b.Param("a", type), b.Param("b", type), SourceInfo(),
                          /*name=*/"foo");
  b.Negate(and_node, SourceInfo(), /*name=*/"bar");
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  Node* return_value = func->return_value();
  EXPECT_EQ(return_value->op(), Op::kNeg);
  EXPECT_TRUE(return_value->HasAssignedName());
  EXPECT_EQ(return_value->GetName(), "bar");
  EXPECT_TRUE(return_value->operand(0)->HasAssignedName());
  EXPECT_EQ(return_value->operand(0)->GetName(), "foo");
}

TEST(FunctionBuilderTest, ArrayIndex) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetArrayType(42, p.GetBitsType(123)));
  BValue idx = b.Param("idx", p.GetBitsType(123));
  b.ArrayIndex(a, {idx});

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  EXPECT_THAT(func->return_value(),
              m::ArrayIndex(m::Param("a"), /*indices=*/{m::Param("idx")}));
  EXPECT_EQ(func->return_value()->GetType(), p.GetBitsType(123));
}

TEST(FunctionBuilderTest, ArrayIndexMultipleDimensions) {
  Package p("p");
  FunctionBuilder b("f", &p);
  Type* element_type = p.GetArrayType(42, p.GetBitsType(123));
  BValue a =
      b.Param("a", p.GetArrayType(3333, p.GetArrayType(123, element_type)));
  BValue idx0 = b.Param("idx0", p.GetBitsType(123));
  BValue idx1 = b.Param("idx1", p.GetBitsType(1));
  b.ArrayIndex(a, {idx0, idx1});

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  EXPECT_THAT(func->return_value(),
              m::ArrayIndex(m::Param("a"),
                            /*indices=*/{m::Param("idx0"), m::Param("idx1")}));
  EXPECT_EQ(func->return_value()->GetType(), element_type);
}

TEST(FunctionBuilderTest, ArrayIndexBitsSubjectNilIndex) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetBitsType(123));
  b.ArrayIndex(a, {});

  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected operand 0 of array_index")));
}

TEST(FunctionBuilderTest, ArrayIndexWrongIndexType) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetBitsType(123));
  BValue idx = b.Param("idx", p.GetTupleType({p.GetBitsType(123)}));
  b.ArrayIndex(a, {idx});

  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Indices to multi-array index operation must all be "
                         "bits types, index 0 is: (bits[123])")));
}

TEST(FunctionBuilderTest, ArrayIndexTooManyElementsInIndex) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetArrayType(42, p.GetBitsType(123)));
  BValue idx = b.Param("idx", p.GetBitsType(123));
  b.ArrayIndex(a, {idx, idx});

  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Too many indices (2) to index into array of "
                                 "type bits[123][42]")));
}

TEST(FunctionBuilderTest, ArrayUpdate) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetArrayType(42, p.GetBitsType(123)));
  BValue idx = b.Param("idx", p.GetBitsType(123));
  BValue value = b.Param("value", p.GetBitsType(123));
  b.ArrayUpdate(a, value, {idx});

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  EXPECT_THAT(func->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("value"),
                             /*indices=*/{m::Param("idx")}));
  EXPECT_EQ(func->return_value()->GetType(),
            p.GetArrayType(42, p.GetBitsType(123)));
}

TEST(FunctionBuilderTest, ArrayUpdateNilIndex) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetBitsType(123));
  BValue value = b.Param("value", p.GetBitsType(123));
  b.ArrayUpdate(a, value, {});

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, b.Build());
  EXPECT_THAT(func->return_value(),
              m::ArrayUpdate(m::Param("a"), m::Param("value"), /*indices=*/{}));
  EXPECT_EQ(func->return_value()->GetType(), p.GetBitsType(123));
}

TEST(FunctionBuilderTest, ArrayUpdateTooManyElementsInIndex) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetArrayType(42, p.GetBitsType(123)));
  BValue idx = b.Param("idx", p.GetBitsType(123));
  BValue value = b.Param("value", p.GetBitsType(123));
  b.ArrayUpdate(a, value, {idx, idx});

  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Too many indices (2) to index into array of "
                                 "type bits[123][42]")));
}

TEST(FunctionBuilderTest, ArrayUpdateInvalidIndexType) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue a = b.Param("a", p.GetArrayType(42, p.GetBitsType(123)));
  BValue value = b.Param("value", p.GetBitsType(123));
  BValue idx = b.Param("idx", p.GetTupleType({p.GetBitsType(123)}));
  b.ArrayUpdate(a, value, {idx});

  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Indices to multi-array update operation must all be "
                         "bits types, index 0 is: (bits[123])")));
}

TEST(FunctionBuilderTest, MultipleParametersWithSameName) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Param("idx", p.GetBitsType(123));
  b.Param("idx", p.GetBitsType(123));

  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Parameter named \"idx\" already exists")));
}

TEST(FunctionBuilderTest, AddParamToProc) {
  Package p("p");
  ProcBuilder b("param_proc", &p);
  BValue state = b.ReadStateElement("my_state", Value(UBits(42, 32)));
  b.Param("x", p.GetBitsType(32));
  EXPECT_THAT(
      b.Build({state}).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Use StateElement to add state parameters to procs")));
}

TEST(FunctionBuilderTest, TokenlessProcBuilder) {
  Package p("p");
  Type* u16 = p.GetBitsType(16);
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * a_ch,
      p.CreateStreamingChannel("a", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * b_ch,
      p.CreateStreamingChannel("b", ChannelOps::kReceiveOnly, u16));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * out_ch,
      p.CreateStreamingChannel("out", ChannelOps::kSendOnly, u16));
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue state = pb.ReadStateElement("st", Value(UBits(42, 16)));
  BValue a_plus_b = pb.Add(pb.Receive(a_ch), pb.Receive(b_ch));
  pb.MinDelay(5);
  pb.Send(out_ch, pb.Add(state, a_plus_b), SourceInfo(), "final_send");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({a_plus_b}));

  EXPECT_THAT(
      proc->GetNode("final_send"),
      IsOkAndHolds(m::Send(
          m::MinDelay(m::TupleIndex(m::Receive(m::TupleIndex(m::Receive())))),
          m::Add())));

  EXPECT_THAT(proc->next_values(proc->GetStateElement(0)),
              ElementsAre(m::Next(
                  proc->GetStateElement(0),
                  m::Add(m::TupleIndex(m::Receive(m::Channel("a")), 1),
                         m::TupleIndex(m::Receive(m::Channel("b")), 1)))));
}

TEST(FunctionBuilderTest, StatelessProcBuilder) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));
  EXPECT_TRUE(proc->StateElements().empty());
}

TEST(FunctionBuilderTest, ProcWithMultipleStateElements) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  BValue tkn = pb.ReadStateElement("tkn", Value::Token());
  BValue x = pb.ReadStateElement("x", Value(UBits(1, 32)));
  BValue y = pb.ReadStateElement("y", Value(UBits(2, 32)));
  BValue z = pb.ReadStateElement("z", Value(UBits(3, 32)));

  EXPECT_EQ(pb.GetStateParam(0).node()->GetName(), "tkn");
  EXPECT_EQ(pb.GetStateParam(1).node()->GetName(), "x");
  EXPECT_EQ(pb.GetStateParam(2).node()->GetName(), "y");
  EXPECT_EQ(pb.GetStateParam(3).node()->GetName(), "z");

  XLS_ASSERT_OK_AND_ASSIGN(
      Proc * proc, pb.Build(/*next_state=*/{
                       tkn, x, pb.Add(x, y, SourceInfo(), "x_plus_y"), z}));
  EXPECT_THAT(proc->StateElements(),
              ElementsAre(m::StateElement("tkn"), m::StateElement("x"),
                          m::StateElement("y"), m::StateElement("z")));
  EXPECT_THAT(proc->DumpIr(),
              HasSubstr("proc the_proc(tkn: token, x: bits[32], y: bits[32], "
                        "z: bits[32], init={token, 1, 2, 3})"));
  EXPECT_THAT(
      proc->next_values(proc->GetStateElement(0)),
      ElementsAre(m::Next(proc->GetStateElement(0), m::StateRead("tkn"))));
  EXPECT_THAT(
      proc->next_values(proc->GetStateElement(1)),
      ElementsAre(m::Next(proc->GetStateElement(1), m::StateRead("x"))));
  EXPECT_THAT(
      proc->next_values(proc->GetStateElement(2)),
      ElementsAre(m::Next(proc->GetStateElement(2), m::Name("x_plus_y"))));
  EXPECT_THAT(
      proc->next_values(proc->GetStateElement(3)),
      ElementsAre(m::Next(proc->GetStateElement(3), m::StateRead("z"))));
}

TEST(FunctionBuilderTest, ProcWithNextValue) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  BValue x = pb.ReadStateElement("x", Value(UBits(1, 1)));
  BValue y = pb.ReadStateElement("y", Value(UBits(2, 32)));
  BValue z = pb.ReadStateElement("z", Value(UBits(3, 32)));
  BValue next = pb.Next(/*state_read=*/y, /*value=*/z, /*pred=*/x);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  EXPECT_THAT(next.node(), m::Next(proc->GetStateElementByName("y").value(),
                                   /*value=*/m::StateRead("z"),
                                   /*predicate=*/m::StateRead("x")));
}

TEST(FunctionBuilderTest, ProcWithNextValueWithLabel) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  BValue x = pb.ReadStateElement("x", Value(UBits(1, 1)));
  BValue y = pb.ReadStateElement("y", Value(UBits(2, 32)));
  BValue z = pb.ReadStateElement("z", Value(UBits(3, 32)));
  y.node()->As<StateRead>()->set_label("y_label");
  BValue next = pb.Next(/*state_read=*/y, /*value=*/z, /*pred=*/x,
                        /*label=*/"y_next_label");

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  EXPECT_THAT(next.node(),
              m::NextWithLabel(proc->GetStateElementByName("y").value(),
                               m::StateRead("z"), m::StateRead("x"),
                               Optional(StrEq("y_next_label"))));
  EXPECT_THAT(y.node(), m::StateReadWithLabel("y", Optional(StrEq("y_label"))));
}

TEST(FunctionBuilderTest, StateReadIsDefinitelyEqualTo) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  BValue pred = pb.Literal(UBits(1, 1));
  Value v = Value(UBits(0, 32));
  BValue y_pred_label0 = pb.ReadStateElement("y_pred_label0", v, pred,
                                             /*non_synthesizable=*/false);
  BValue y_pred_label1 = pb.ReadStateElement("y_pred_label1", v, pred,
                                             /*non_synthesizable=*/false);
  BValue y_pred_nolabel = pb.ReadStateElement("y_nolabel_nopred", v);
  BValue y_nopred_label0 = pb.ReadStateElement("y_nopred_label0", v);
  BValue y_pred_label0_copy = pb.ReadStateElement("y_nopred_copy", v, pred,
                                                  /*non_synthesizable=*/false);

  y_pred_label0.node()->As<StateRead>()->set_label("label0");
  y_pred_label1.node()->As<StateRead>()->set_label("label1");
  y_nopred_label0.node()->As<StateRead>()->set_label("label0");
  y_pred_label0_copy.node()->As<StateRead>()->set_label("label0");

  EXPECT_TRUE(y_pred_label0.node()->IsDefinitelyEqualTo(y_pred_label0.node()));
  EXPECT_FALSE(y_pred_label0.node()->IsDefinitelyEqualTo(y_pred_label1.node()));
  EXPECT_FALSE(
      y_pred_label0.node()->IsDefinitelyEqualTo(y_pred_nolabel.node()));
  EXPECT_FALSE(
      y_pred_label0.node()->IsDefinitelyEqualTo(y_nopred_label0.node()));
  EXPECT_FALSE(
      y_pred_label0.node()->IsDefinitelyEqualTo(y_pred_label0_copy.node()));
}

TEST(FunctionBuilderTest, NextIsDefinitelyEqualTo) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  BValue s = pb.ReadStateElement("s", Value(UBits(0, 32)));
  BValue pred = pb.Literal(UBits(1, 1));
  BValue v = pb.Literal(UBits(123, 32));
  BValue next_pred_label0 = pb.Next(s, v, pred, "label0");
  BValue next_pred_label1 = pb.Next(s, v, pred, "label1");
  BValue next_pred_nolabel = pb.Next(s, v, pred, std::nullopt);
  BValue next_nopred_label0 = pb.Next(s, v, std::nullopt, "label0");
  BValue next_pred_label0_copy = pb.Next(s, v, pred, "label0");

  EXPECT_TRUE(
      next_pred_label0.node()->IsDefinitelyEqualTo(next_pred_label0.node()));
  EXPECT_FALSE(
      next_pred_label0.node()->IsDefinitelyEqualTo(next_pred_label1.node()));
  EXPECT_FALSE(
      next_pred_label0.node()->IsDefinitelyEqualTo(next_pred_nolabel.node()));
  EXPECT_FALSE(
      next_pred_label0.node()->IsDefinitelyEqualTo(next_nopred_label0.node()));
  EXPECT_FALSE(next_pred_label0.node()->IsDefinitelyEqualTo(
      next_pred_label0_copy.node()));
}

TEST(FunctionBuilderTest, ProcWithNextValueBadPredicate) {
  Package p("p");
  ProcBuilder pb("the_proc", &p);
  BValue x = pb.ReadStateElement("x", Value(UBits(1, 32)));
  BValue y = pb.ReadStateElement("y", Value(UBits(2, 32)));
  BValue z = pb.ReadStateElement("z", Value(UBits(3, 32)));
  pb.Next(/*state_read=*/y, /*value=*/z, /*pred=*/x);

  EXPECT_THAT(pb.Build(/*next_state=*/{x, y, z}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("Predicate operand"),
                             HasSubstr("must be of bits type of width 1"),
                             HasSubstr("is: bits[32]"))));
}

TEST(FunctionBuilderTest, TokenlessProcBuilderNoChannelOps) {
  Package p("p");
  TokenlessProcBuilder pb("the_proc", "tkn", &p);
  BValue state = pb.ReadStateElement("st", Value(UBits(42, 16)));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({state}));

  EXPECT_THAT(
      proc->next_values(proc->GetStateElement(0)),
      ElementsAre(m::Next(proc->GetStateElement(0), m::StateRead("st"))));
}

TEST(FunctionBuilderTest, Assert) {
  Package p("p");
  FunctionBuilder b("f", &p);
  BValue tkn = b.Param("tkn", p.GetTokenType());
  BValue cond = b.Param("cond", p.GetBitsType(1));
  BValue unlabeled =
      b.Assert(tkn, cond, /*message=*/"It's about sending a message");
  BValue labeled =
      b.Assert(tkn, cond, /*message=*/"msg", /*label=*/"The foo is bar");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.BuildWithReturnValue(labeled));
  EXPECT_THAT(unlabeled.node(), m::Assert(m::Param("tkn"), m::Param("cond")));
  EXPECT_EQ(unlabeled.node()->As<Assert>()->message(),
            "It's about sending a message");
  EXPECT_EQ(unlabeled.node()->As<Assert>()->label(), std::nullopt);
  EXPECT_THAT(f->return_value(), m::Assert(m::Param("tkn"), m::Param("cond")));
  EXPECT_THAT(f->return_value()->As<Assert>()->label(),
              Optional(StrEq("The foo is bar")));
}

TEST(FunctionBuilderTest, AssertWrongTypeTokenOperand) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Assert(b.Param("blah", p.GetBitsType(42)),
           b.Param("cond", p.GetBitsType(1)),
           /*message=*/"It's about sending a message");
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("First operand of assert must be of token type")));
}

TEST(FunctionBuilderTest, AssertWrongTypeConditionOperand) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Assert(b.Param("blah", p.GetTokenType()), b.Param("cond", p.GetBitsType(2)),
           /*message=*/"It's about sending a message");
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "Condition operand of assert must be of bits type of width 1")));
}

TEST(FunctionBuilderTest, AssertWithEmptyLabel) {
  Package p("p");
  FunctionBuilder b("f", &p, /*should_verify=*/false);
  BValue a = b.Assert(b.Param("tkn", p.GetTokenType()),
                      b.Param("cond", p.GetBitsType(1)), /*message=*/"msg",
                      /*label=*/"");
  EXPECT_FALSE(a.valid());
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("The label of an assert node cannot be empty")));
}

TEST(FunctionBuilderTest, Cover) {
  Package p("p");
  FunctionBuilder b("f", &p);
  b.Cover(b.Param("cond", p.GetBitsType(1)), /*label=*/"The foo is bar");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_THAT(f->return_value(), m::Cover(m::Param("cond")));
  EXPECT_EQ(f->return_value()->As<Cover>()->label(), "The foo is bar");
}

TEST(FunctionBuilderTest, CoverWithEmptyLabel) {
  Package p("p");
  FunctionBuilder b("f", &p, /*should_verify=*/false);
  BValue c = b.Cover(b.Param("cond", p.GetBitsType(1)), /*label=*/"");
  EXPECT_FALSE(c.valid());
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("The label of a cover node cannot be empty")));
}

TEST(FunctionBuilderTest, Trace) {
  Package p("p");
  FunctionBuilder b("f", &p);

  std::vector<FormatStep> format = {"x is ", FormatPreference::kPlainHex,
                                    " in hex"};
  auto x = b.Param("x", p.GetBitsType(17));

  b.Trace(b.Param("tkn", p.GetTokenType()), b.Param("cond", p.GetBitsType(1)),
          {x}, "x is {:x} in hex");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  // TODO(amfv): 2021-08-02 Implement Trace matcher and add more tests of the
  // return value.
  EXPECT_EQ(OperandsExpectedByFormat(f->return_value()->As<Trace>()->format()),
            1);
  EXPECT_EQ(f->return_value()->As<Trace>()->format(), format);
}

TEST(FunctionBuilderTest, TraceWithVerbosity) {
  Package p("p");
  FunctionBuilder b("f", &p);

  auto x = b.Param("x", p.GetBitsType(17));

  b.Trace(b.Param("tkn", p.GetTokenType()), b.Param("cond", p.GetBitsType(1)),
          {x}, "x is {}", /*verbosity=*/1);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  EXPECT_EQ(f->return_value()->As<Trace>()->verbosity(), 1);
}

TEST(FunctionBuilderTest, TraceWrongTypeTokenOperand) {
  Package p("p");
  FunctionBuilder b("f", &p);

  auto x = b.Param("x", p.GetBitsType(17));

  b.Trace(b.Param("tkn", p.GetBitsType(23)), b.Param("cond", p.GetBitsType(1)),
          {x}, "x is {}");

  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("First operand of trace must be of token type")));
}

TEST(FunctionBuilderTest, TraceWrongTypeConditionOperand) {
  Package p("p");
  FunctionBuilder b("f", &p);

  auto x = b.Param("x", p.GetBitsType(17));

  b.Trace(b.Param("tkn", p.GetTokenType()), x, {x}, "x is {}");

  EXPECT_THAT(
      b.Build().status(),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "Condition operand of trace must be of bits type of width 1")));
}

TEST(FunctionBuilderTest, TraceWrongNumberOfArgs) {
  Package p("p");
  FunctionBuilder b("f", &p);

  auto x = b.Param("x", p.GetBitsType(17));

  b.Trace(b.Param("tkn", p.GetTokenType()), b.Param("cond", p.GetBitsType(1)),
          {x, x}, "x is {}");

  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr(
                   "Trace node expects 1 data operands, but 2 were supplied")));
}

TEST(FunctionBuilderTest, TraceNegativeVerbosity) {
  Package p("p");
  FunctionBuilder b("f", &p);

  auto x = b.Param("x", p.GetBitsType(17));

  b.Trace(b.Param("tkn", p.GetTokenType()), b.Param("cond", p.GetBitsType(1)),
          {x}, "x is {}", /*verbosity=*/-1);

  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Trace verbosity must be >= 0, got -1")));
}

TEST(FunctionBuilderTest, NaryBitwiseXor) {
  Package p("p");
  BitsType* u1 = p.GetBitsType(1);
  FunctionBuilder fb("f", &p);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue c = fb.Param("c", u1);
  BValue nary_node = fb.Xor({a, b, c});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(nary_node));
  EXPECT_THAT(f->return_value(),
              m::Xor(m::Param("a"), m::Param("b"), m::Param("c")));
}

TEST(FunctionBuilderTest, NaryBitwiseOr) {
  Package p("p");
  BitsType* u1 = p.GetBitsType(1);
  FunctionBuilder fb("f", &p);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue c = fb.Param("c", u1);
  BValue nary_node = fb.Or({a, b, c});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(nary_node));
  EXPECT_THAT(f->return_value(),
              m::Or(m::Param("a"), m::Param("b"), m::Param("c")));
}

TEST(FunctionBuilderTest, NaryBitwiseAnd) {
  Package p("p");
  BitsType* u1 = p.GetBitsType(1);
  FunctionBuilder fb("f", &p);
  BValue a = fb.Param("a", u1);
  BValue b = fb.Param("b", u1);
  BValue c = fb.Param("c", u1);
  BValue nary_node = fb.And({a, b, c});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(nary_node));
  EXPECT_THAT(f->return_value(),
              m::And(m::Param("a"), m::Param("b"), m::Param("c")));
}

TEST(FunctionBuilderTest, Ports) {
  Package p("p");
  BlockBuilder b("b", &p);
  b.OutputPort("bar", b.InputPort("foo", p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(Block * blk, b.Build());
  EXPECT_TRUE(blk->HasInputPort("foo"));
  EXPECT_FALSE(blk->HasOutputPort("foo"));
  EXPECT_TRUE(blk->HasOutputPort("bar"));
  EXPECT_FALSE(blk->HasInputPort("bar"));
}

TEST(FunctionBuilderTest, Registers) {
  Package p("p");
  BlockBuilder b("b", &p);
  XLS_ASSERT_OK(b.block()->AddClockPort("clk"));

  BValue x = b.InputPort("x", p.GetBitsType(32));
  BValue rst = b.ResetPort(
      "rst", ResetBehavior{.asynchronous = false, .active_low = false});
  BValue le = b.InputPort("le", p.GetBitsType(1));

  BValue x_1 = b.InsertRegister("x_1", x);
  BValue x_2 = b.InsertRegister("x_2", x, rst, Value(UBits(42, 32)));
  BValue x_3 = b.InsertRegister("x_3", x, rst, Value(UBits(123, 32)), le);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  auto get_reg_write = [&](BValue reg_read) {
    return block
        ->GetUniqueRegisterWrite(
            reg_read.node()->As<RegisterRead>()->GetRegister())
        .value();
  };
  EXPECT_FALSE(get_reg_write(x_1)->reset().has_value());
  EXPECT_FALSE(get_reg_write(x_1)->load_enable().has_value());

  EXPECT_TRUE(get_reg_write(x_2)->reset().has_value());
  EXPECT_THAT(get_reg_write(x_2)->reset().value(), m::InputPort("rst"));
  EXPECT_FALSE(get_reg_write(x_2)->load_enable().has_value());

  EXPECT_TRUE(get_reg_write(x_3)->reset().has_value());
  EXPECT_THAT(get_reg_write(x_3)->reset().value(), m::InputPort("rst"));
  EXPECT_THAT(get_reg_write(x_3)->load_enable().value(), m::InputPort("le"));
}

TEST(FunctionBuilderTest, InsertRegisterPreservesSourceInfo) {
  Package p("p");
  BlockBuilder b("b", &p);
  XLS_ASSERT_OK(b.block()->AddClockPort("clk"));

  BValue x = b.InputPort("x", p.GetBitsType(32));
  BValue rst = b.ResetPort(
      "rst", ResetBehavior{.asynchronous = false, .active_low = false});
  SourceInfo loc1(SourceLocation(Fileno(0), Lineno(10), Colno(1)));
  SourceInfo loc2(SourceLocation(Fileno(0), Lineno(20), Colno(2)));

  b.InsertRegister("x_1", x, /*load_enable=*/std::nullopt, loc1);
  b.InsertRegister("x_2", x, rst, Value(UBits(42, 32)),
                   /*load_enable=*/std::nullopt, loc2);

  XLS_ASSERT_OK_AND_ASSIGN(Block * block, b.Build());

  XLS_ASSERT_OK_AND_ASSIGN(Register * reg1, block->GetRegister("x_1"));
  EXPECT_EQ(reg1->loc().locations, loc1.locations);

  XLS_ASSERT_OK_AND_ASSIGN(Register * reg2, block->GetRegister("x_2"));
  EXPECT_EQ(reg2->loc().locations, loc2.locations);
}

TEST(FunctionBuilderTest, BinOpMismatchedWidths) {
  Package p("p");
  BitsType* type8 = p.GetBitsType(8);
  BitsType* type16 = p.GetBitsType(16);

  // Test Add
  {
    FunctionBuilder b_add("f_add", &p);
    BValue param8 = b_add.Param("p8", type8);
    BValue param16 = b_add.Param("p16", type16);
    b_add.Add(param8, param16);
    EXPECT_THAT(b_add.Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Expected operand 1 of add")));
  }

  // Test And
  {
    FunctionBuilder b_and("f_and", &p);
    BValue param8 = b_and.Param("p8", type8);
    BValue param16 = b_and.Param("p16", type16);
    b_and.And(param8, param16);
    EXPECT_THAT(b_and.Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Expected operand 1 of and")));
  }
}

TEST(FunctionBuilderTest, UnaryOpIncorrectType) {
  Package p("p");
  Type* token_type = p.GetTokenType();
  Type* array_type = p.GetArrayType(4, p.GetBitsType(8));

  // Test Negate on token
  {
    FunctionBuilder b_neg("f_neg", &p);
    BValue tok_param = b_neg.Param("tok", token_type);
    b_neg.Negate(tok_param);
    EXPECT_THAT(b_neg.Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Expected neg")));
  }

  // Test Not on array
  {
    FunctionBuilder b_not("f_not", &p);
    BValue arr_param = b_not.Param("arr", array_type);
    b_not.Not(arr_param);
    EXPECT_THAT(b_not.Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Expected not")));
  }
}

TEST(FunctionBuilderTest, BitSliceIncorrectType) {
  Package p("p");
  Type* tuple_type = p.GetTupleType({p.GetBitsType(8), p.GetBitsType(16)});

  FunctionBuilder b("f_slice", &p);
  BValue tuple_param = b.Param("tup", tuple_type);
  b.BitSlice(tuple_param, /*start=*/0, /*width=*/4);
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected operand 0 of bit_slice")));
}

TEST(FunctionBuilderTest, SelectMismatchedCaseTypes) {
  Package p("p");
  BitsType* type8 = p.GetBitsType(8);
  BitsType* type16 = p.GetBitsType(16);

  // Test 1: Mismatched bits widths between cases (no default value)
  {
    FunctionBuilder b("f_sel_cases_mismatch", &p);
    BValue sel = b.Param("sel", p.GetBitsType(1));
    BValue case0 = b.Param("case0", type8);
    BValue case1 = b.Param("case1", type16);
    b.Select(sel, {case0, case1});
    EXPECT_THAT(b.Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("type bits[16] does not match node type")));
  }

  // Test 2: Default value type mismatches case type
  {
    FunctionBuilder b("f_sel_default_mismatch", &p);
    BValue sel = b.Param("sel", p.GetBitsType(1));
    BValue case0 = b.Param("case0", type8);
    BValue default_val = b.Param("default_val", type16);
    b.Select(sel, {case0}, default_val);
    EXPECT_THAT(b.Build().status(),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("type bits[8] does not match node type")));
  }
}

TEST(FunctionBuilderTest, BValueEqualityAndHash) {
  Package p("p");
  FunctionBuilder b("f", &p);
  Type* type32 = p.GetBitsType(32);
  BValue x = b.Param("x", type32);
  BValue y = b.Param("y", type32);

  EXPECT_EQ(x, x);
  EXPECT_NE(x, y);

  EXPECT_EQ(BValue(), BValue());
  EXPECT_NE(x, BValue());

  absl::flat_hash_set<BValue> set;
  set.insert(x);
  set.insert(y);
  EXPECT_EQ(set.size(), 2);
  EXPECT_TRUE(set.contains(x));
  EXPECT_TRUE(set.contains(y));
  EXPECT_FALSE(set.contains(BValue()));
}

TEST(FunctionBuilderTest, ProcBuilderAddChannelStrictnessAndFlowControl) {
  Package p("p");
  ProcBuilder pb(NewStyleProc(), "my_proc", &p);
  BChannelWithInterfaces ch = pb.AddChannel(
      "ch", p.GetBitsType(32), ChannelKind::kStreaming, /*initial_values=*/{},
      ChannelConfig(FifoConfig(/*depth=*/2, /*bypass=*/false,
                               /*register_push_outputs=*/true,
                               /*register_pop_outputs=*/false)),
      ChannelStrictness::kTotalOrder, FlowControl::kValidData);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build());
  ASSERT_NE(proc, nullptr);
  auto* streaming = dynamic_cast<StreamingChannel*>(ch.channel.channel());
  ASSERT_NE(streaming, nullptr);
  EXPECT_EQ(streaming->strictness(), ChannelStrictness::kTotalOrder);
  EXPECT_EQ(streaming->flow_control(), FlowControl::kValidData);
  EXPECT_EQ(streaming->channel_config().fifo_config()->depth(), 2);
}

TEST(FunctionBuilderTest, ArrayConcatRejectsEmptyOperands) {
  Package p("p");
  FunctionBuilder b("empty_array_concat", &p);
  BValue c = b.ArrayConcat({});
  EXPECT_THAT(b.BuildWithReturnValue(c).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("ArrayConcat requires at least one operand")));
}

TEST(FunctionBuilderTest, MapRejectsNonArrayOperand) {
  Package p("p");
  FunctionBuilder id_b("id_fn", &p);
  BValue a = id_b.Param("a", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * id_fn, id_b.BuildWithReturnValue(a));

  FunctionBuilder b("map_non_array", &p);
  BValue x = b.Param("x", p.GetBitsType(1));
  b.Map(x, id_fn);
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Operand of map must be array-typed")));
}

TEST(FunctionBuilderTest, MapRejectsFunctionWithoutReturnValue) {
  Package p("p");
  FunctionBuilder no_ret_b("no_ret_fn", &p, /*should_verify=*/false);
  no_ret_b.Param("a", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * no_ret_fn,
                           no_ret_b.BuildWithNoReturnValue());

  FunctionBuilder b("map_no_return", &p);
  BValue arr = b.Param("arr", p.GetArrayType(2, p.GetBitsType(1)));
  b.Map(arr, no_ret_fn);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Map applied function must have a return value")));
}

TEST(FunctionBuilderTest, ConcatRejectsBitWidthOverflow) {
  Package p("p");
  FunctionBuilder b("concat_overflow", &p);
  BValue a =
      b.Param("a", p.GetBitsType(std::numeric_limits<int64_t>::max() - 2));
  BValue c = b.Param("b", p.GetBitsType(8));
  b.Concat({a, c});
  EXPECT_THAT(b.Build().status(), StatusIs(absl::StatusCode::kInvalidArgument,
                                           HasSubstr("overflows")));
}

TEST(FunctionBuilderTest, OneHotRejectsBitWidthOverflow) {
  Package p("p");
  FunctionBuilder b("one_hot_overflow", &p);
  BValue x = b.Param("x", p.GetBitsType(std::numeric_limits<int64_t>::max()));
  b.OneHot(x, LsbOrMsb::kLsb);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("One-hot output bit width overflows int64_t")));
}

TEST(FunctionBuilderTest, ZeroExtendRejectsNegativeBitCount) {
  Package p("p");
  FunctionBuilder b("zero_ext_neg", &p);
  BValue x = b.Param("x", p.GetBitsType(8));
  b.ZeroExtend(x, -1);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("ZeroExtend new_bit_count must be non-negative")));
}

TEST(FunctionBuilderTest, SignExtendRejectsNegativeBitCount) {
  Package p("p");
  FunctionBuilder b("sign_ext_neg", &p);
  BValue x = b.Param("x", p.GetBitsType(8));
  b.SignExtend(x, -1);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("SignExtend new_bit_count must be non-negative")));
}

TEST(FunctionBuilderTest, DecodeRejectsNegativeWidth) {
  Package p("p");
  FunctionBuilder b("decode_neg", &p);
  BValue x = b.Param("x", p.GetBitsType(8));
  b.Decode(x, -1);
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Decode width must be non-negative")));
}

TEST(FunctionBuilderTest, ArrayConcatRejectsFlatBitCountOverflow) {
  Package p("p");
  FunctionBuilder b("array_concat_bits_overflow", &p);
  BValue a = b.Param(
      "a",
      p.GetArrayType(1, p.GetBitsType(std::numeric_limits<int64_t>::max())));
  b.ArrayConcat({a, a});
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Array type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, ArrayConcatRejectsTotalSizeOverflow) {
  Package p("p");
  FunctionBuilder b("array_concat_size_overflow", &p);
  BValue a = b.Param("a", p.GetArrayType(std::numeric_limits<int64_t>::max(),
                                         p.GetTupleType({})));
  b.ArrayConcat({a, a});
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Total array-concat size overflows int64_t")));
}

TEST(FunctionBuilderTest, EmptyArrayRejectsNullElementType) {
  Package p("p");
  FunctionBuilder b("array_null_element_type", &p);
  b.Array({}, nullptr);
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Array element type must not be null")));
}

TEST(FunctionBuilderTest, NonEmptyArrayRejectsNullElementType) {
  Package p("p");
  FunctionBuilder b("array_non_empty_null_element_type", &p);
  BValue x = b.Param("x", p.GetBitsType(8));
  b.Array({x}, nullptr);
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Array element type must not be null")));
}

TEST(FunctionBuilderTest, ArraySliceRejectsFlatBitCountOverflow) {
  Package p("p");
  FunctionBuilder b("array_slice_bits_overflow", &p);
  BValue a = b.Param(
      "a",
      p.GetArrayType(1, p.GetBitsType(std::numeric_limits<int64_t>::max())));
  BValue s = b.Param("s", p.GetBitsType(1));
  b.ArraySlice(a, s, 2);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Array type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, ArraySliceRejectsLeafCountOverflow) {
  Package p("p");
  FunctionBuilder b("array_slice_leaf_overflow", &p);
  BValue a = b.Param("a", p.GetArrayType(1, p.GetBitsType(0)));
  BValue s = b.Param("s", p.GetBitsType(1));
  b.ArraySlice(a, s, std::numeric_limits<int64_t>::max());
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Array type leaf count exceeds maximum")));
}

TEST(FunctionBuilderTest, MapRejectsFlatBitCountOverflow) {
  Package p("p");
  FunctionBuilder wide_b("wide_fn", &p);
  wide_b.Param("a", p.GetBitsType(1));
  BValue wide =
      wide_b.Param("w", p.GetBitsType(std::numeric_limits<int64_t>::max()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * wide_fn,
                           wide_b.BuildWithReturnValue(wide));

  FunctionBuilder b("map_bits_overflow", &p);
  BValue arr = b.Param("arr", p.GetArrayType(2, p.GetBitsType(1)));
  b.Map(arr, wide_fn);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Array type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, ArrayRejectsFlatBitCountOverflow) {
  Package p("p");
  FunctionBuilder b("array_bits_overflow", &p);
  Type* max_bits = p.GetBitsType(std::numeric_limits<int64_t>::max());
  BValue x = b.Param("x", max_bits);
  b.Array({x, x}, max_bits);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Array type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, TupleRejectsFlatBitCountOverflow) {
  Package p("p");
  FunctionBuilder b("tuple_bits_overflow", &p);
  BValue x = b.Param("x", p.GetBitsType(std::numeric_limits<int64_t>::max()));
  b.Tuple({x, x});
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Tuple type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, UMulRejectsNegativeResultWidth) {
  Package p("p");
  FunctionBuilder b("umul_neg_width", &p);
  BValue x = b.Param("x", p.GetBitsType(8));
  b.UMul(x, x, -1);
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Arithmetic result width must be non-negative")));
}

TEST(FunctionBuilderTest, UMulpRejectsFlatBitCountOverflow) {
  Package p("p");
  FunctionBuilder b("umulp_overflow_width", &p);
  BValue x = b.Param("x", p.GetBitsType(8));
  b.UMulp(x, x, std::numeric_limits<int64_t>::max());
  EXPECT_THAT(
      b.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Tuple type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, ProcBuildReturnsPendingError) {
  Package p("p");
  ProcBuilder pb("proc_pending_error", &p);
  BValue st = pb.ReadStateElement("st", Value(UBits(0, 8)));
  BValue bad = pb.ZeroExtend(st, -1);
  EXPECT_THAT(
      pb.Build({bad}).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("ZeroExtend new_bit_count must be non-negative")));
}

TEST(FunctionBuilderTest,
     ProcReceiveNonBlockingRejectsTupleFlatBitCountOverflow) {
  Package p("p");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * max_bits_ch,
      p.CreateStreamingChannel(
          "max_bits_ch", ChannelOps::kReceiveOnly,
          p.GetBitsType(std::numeric_limits<int64_t>::max())));
  ProcBuilder pb("proc_receive_non_blocking_overflow", &p);
  BValue tok = pb.Literal(Value::Token());
  pb.ReceiveNonBlocking(max_bits_ch, tok);
  EXPECT_THAT(
      pb.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Tuple type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest,
     ProcReceiveIfNonBlockingRejectsTupleFlatBitCountOverflow) {
  Package p("p");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * max_bits_ch,
      p.CreateStreamingChannel(
          "max_bits_ch", ChannelOps::kReceiveOnly,
          p.GetBitsType(std::numeric_limits<int64_t>::max())));
  ProcBuilder pb("proc_receive_if_non_blocking_overflow", &p);
  BValue tok = pb.Literal(Value::Token());
  BValue pred = pb.Literal(UBits(1, 1));
  pb.ReceiveIfNonBlocking(max_bits_ch, tok, pred);
  EXPECT_THAT(
      pb.Build().status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Tuple type flat bit count overflows int64_t")));
}

TEST(FunctionBuilderTest, NaryAndRejectsEmptyOperands) {
  Package p("p");
  FunctionBuilder b("empty_nary", &p);
  b.And(absl::Span<const BValue>{});
  EXPECT_THAT(b.Build().status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected at least 1 operand for and")));
}

}  // namespace xls
