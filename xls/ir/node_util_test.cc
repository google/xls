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

#include "xls/ir/node_util.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "cppitertools/zip.hpp"
#include "xls/common/golden_files.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/fileno.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/fuzz_type_domain.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type_manager.h"
#include "xls/ir/value.h"
#include "xls/ir/value_builder.h"
#include "xls/ir/value_test_util.h"
#include "xls/ir/value_utils.h"
#include "xls/ir/xls_type.pb.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"
#include "xls/solvers/prover_matchers.h"
#include "xls/solvers/solver.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Key;
using ::testing::Not;
using ::testing::Truly;
using ::testing::UnorderedElementsAre;

class Result {
 public:
  Result(int64_t leading_zero_count, int64_t set_bit_count,
         int64_t trailing_zero_count)
      : leading_zero_count_(leading_zero_count),
        set_bit_count_(set_bit_count),
        trailing_zero_count_(trailing_zero_count) {}

  bool operator==(const Result& other) const {
    return leading_zero_count_ == other.leading_zero_count_ &&
           set_bit_count_ == other.set_bit_count_ &&
           trailing_zero_count_ == other.trailing_zero_count_;
  }

 private:
  friend std::ostream& operator<<(std::ostream& os, const Result& result);

  int64_t leading_zero_count_;
  int64_t set_bit_count_;
  int64_t trailing_zero_count_;
};

// NOLINTNEXTLINE(clang-diagnostic-unused-function)
std::ostream& operator<<(std::ostream& os, const Result& result) {
  os << absl::StreamFormat("{%d, %d, %d}", result.leading_zero_count_,
                           result.set_bit_count_, result.trailing_zero_count_);
  return os;
}

class NodeUtilTest : public IrTestBase {
 protected:
  absl::StatusOr<Result> RunOn(const Bits& bits) {
    auto p = CreatePackage();
    FunctionBuilder fb("f", p.get());
    fb.Literal(bits);
    XLS_ASSIGN_OR_RETURN(Function * f, fb.Build());
    Node* n = f->return_value();
    int64_t leading_zero_count, set_bit_count, trailing_zero_count;
    XLS_RET_CHECK(IsLiteralWithRunOfSetBits(
        n, &leading_zero_count, &set_bit_count, &trailing_zero_count));
    return Result{leading_zero_count, set_bit_count, trailing_zero_count};
  }

  void ExpectIr(std::string_view got, std::string_view test_name) {
    ExpectEqualToGoldenFile(
        absl::StrFormat("xls/ir/testdata/node_util_test_%s.ir", test_name),
        got);
  }
};

TEST_F(NodeUtilTest, RunOfSetBits) {
  Bits bits = UBits(0x0ff0, /*bit_count=*/16);
  XLS_ASSERT_OK_AND_ASSIGN(Result t, RunOn(bits));
  EXPECT_EQ(Result(4, 8, 4), t);

  bits = UBits(0x00ff, /*bit_count=*/16);
  XLS_ASSERT_OK_AND_ASSIGN(t, RunOn(bits));
  EXPECT_EQ(Result(8, 8, 0), t);

  bits = UBits(0x0500, /*bit_count=*/16);
  EXPECT_THAT(RunOn(bits), StatusIs(absl::StatusCode::kInternal));

  bits = UBits(0x0010, /*bit_count=*/16);
  XLS_ASSERT_OK_AND_ASSIGN(t, RunOn(bits));
  EXPECT_EQ(Result(11, 1, 4), t);
}

TEST_F(NodeUtilTest, GatherBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Node * gathered,
                           GatherBits(f->return_value(), {0, 2, 3, 4, 6}));
  XLS_ASSERT_OK(f->set_return_value(gathered));
  EXPECT_THAT(f->return_value(), m::Concat(m::BitSlice(6, 1), m::BitSlice(2, 3),
                                           m::BitSlice(0, 1)));
}

TEST_F(NodeUtilTest, GatherNoBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * gathered,
      GatherBits(f->return_value(), absl::Span<const int64_t>{}));
  XLS_ASSERT_OK(f->set_return_value(gathered));
  EXPECT_THAT(f->return_value(), m::Literal(0));
}

TEST_F(NodeUtilTest, GatherAllTheBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * gathered, GatherBits(f->return_value(), {0, 1, 2, 3, 4, 5, 6, 7}));
  XLS_ASSERT_OK(f->set_return_value(gathered));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(NodeUtilTest, MatchBinarySelectLikeSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue selector = fb.Param("p", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(32));
  BValue b = fb.Param("b", p->GetBitsType(32));
  BValue sel = fb.Select(selector, {a, b});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  XLS_ASSERT_OK_AND_ASSIGN(std::optional<BinarySelectView> arms,
                           MatchBinarySelectLike(f->return_value()));
  ASSERT_TRUE(arms.has_value());
  EXPECT_EQ(arms->selector, f->param(0));
  EXPECT_EQ(arms->on_false, f->param(1));
  EXPECT_EQ(arms->on_true, f->param(2));
}

TEST_F(NodeUtilTest, MatchBinarySelectLikeSelectSingleCaseWithDefault) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue selector = fb.Param("p", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(32));
  BValue b = fb.Param("b", p->GetBitsType(32));
  std::array<BValue, 1> cases = {a};
  BValue sel = fb.Select(selector, cases, /*default_value=*/b);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  XLS_ASSERT_OK_AND_ASSIGN(std::optional<BinarySelectView> arms,
                           MatchBinarySelectLike(f->return_value()));
  ASSERT_TRUE(arms.has_value());
  EXPECT_EQ(arms->selector, f->param(0));
  EXPECT_EQ(arms->on_false, f->param(1));
  EXPECT_EQ(arms->on_true, f->param(2));
}

TEST_F(NodeUtilTest, MatchBinarySelectLikePrioritySelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue selector = fb.Param("p", p->GetBitsType(1));
  BValue a = fb.Param("a", p->GetBitsType(32));
  BValue b = fb.Param("b", p->GetBitsType(32));
  BValue sel = fb.PrioritySelect(selector, {a}, b);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  XLS_ASSERT_OK_AND_ASSIGN(std::optional<BinarySelectView> arms,
                           MatchBinarySelectLike(f->return_value()));
  ASSERT_TRUE(arms.has_value());
  EXPECT_EQ(arms->selector, f->param(0));
  EXPECT_EQ(arms->on_false, f->param(2));
  EXPECT_EQ(arms->on_true, f->param(1));
}

TEST_F(NodeUtilTest, MatchBinarySelectLikeNonMatch) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue selector = fb.Param("p", p->GetBitsType(2));
  BValue a = fb.Param("a", p->GetBitsType(32));
  BValue b = fb.Param("b", p->GetBitsType(32));
  BValue sel = fb.Select(selector, {a, b}, /*default_value=*/a);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(sel));

  XLS_ASSERT_OK_AND_ASSIGN(std::optional<BinarySelectView> arms,
                           MatchBinarySelectLike(f->return_value()));
  EXPECT_FALSE(arms.has_value());
}

TEST_F(NodeUtilTest, GatherTreeBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  Type* ty = p->GetTupleType(
      {p->GetTupleType({p->GetBitsType(8), p->GetBitsType(16)}),
       p->GetTupleType({p->GetBitsType(16), p->GetBitsType(8)})});
  fb.Param("foo", ty);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      Value v, ValueBuilder::Tuple(
                   {ValueBuilder::Tuple(
                        {ValueBuilder::Bits(UBits(0b11110000, 8)),
                         ValueBuilder::Bits(UBits(0b0000111100001111, 16))}),
                    ValueBuilder::Tuple(
                        {ValueBuilder::Bits(UBits(0b1111000011110000, 16)),
                         ValueBuilder::Bits(UBits(0b00001111, 8))})})
                   .Build());
  XLS_ASSERT_OK_AND_ASSIGN(LeafTypeTree<Bits> mask,
                           ValueToBitsLeafTypeTree(v, ty));
  XLS_ASSERT_OK_AND_ASSIGN(Node * n,
                           GatherBits(f->return_value(), mask.AsView()));
  EXPECT_THAT(n, m::Concat(m::BitSlice(m::TupleIndex(), 0, 4),
                           m::Concat(m::BitSlice(m::TupleIndex(), 12, 4),
                                     m::BitSlice(m::TupleIndex(), 4, 4)),
                           m::Concat(m::BitSlice(m::TupleIndex(), 8, 4),
                                     m::BitSlice(m::TupleIndex(), 0, 4)),
                           m::BitSlice(m::TupleIndex(), 4, 4)));
}

TEST_F(NodeUtilTest, GatherBitsIndicesNotUnique) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(GatherBits(f->return_value(), {0, 2, 2}),
              StatusIs(absl::StatusCode::kInternal,
                       testing::HasSubstr("Gather indices not unique.")));
}

TEST_F(NodeUtilTest, FillPattern) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(6));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(TernaryVector pattern,
                           StringToTernaryVector("0b01XX1X0XXX"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * filled,
                           FillPattern(pattern, f->return_value()));
  XLS_ASSERT_OK(f->set_return_value(filled));
  EXPECT_THAT(f->return_value(),
              m::Concat(m::Literal("bits[2]:0b01"),
                        m::BitSlice(m::Param("x"), /*start=*/4, /*width=*/2),
                        m::Literal("bits[1]:0b1"),
                        m::BitSlice(m::Param("x"), /*start=*/3, /*width=*/1),
                        m::Literal("bits[1]:0b0"),
                        m::BitSlice(m::Param("x"), /*start=*/0, /*width=*/3)));
}

TEST_F(NodeUtilTest, FillPatternWithAllTheBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  TernaryVector pattern(8, TernaryValue::kUnknown);
  XLS_ASSERT_OK_AND_ASSIGN(Node * filled,
                           FillPattern(pattern, f->return_value()));
  XLS_ASSERT_OK(f->set_return_value(filled));
  EXPECT_THAT(f->return_value(), m::Param("x"));
}

TEST_F(NodeUtilTest, FillPatternWithNoBits) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  fb.Param("x", p->GetBitsType(0));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  TernaryVector pattern(8, TernaryValue::kKnownZero);
  XLS_ASSERT_OK_AND_ASSIGN(Node * filled,
                           FillPattern(pattern, f->return_value()));
  XLS_ASSERT_OK(f->set_return_value(filled));
  EXPECT_THAT(f->return_value(), m::Literal(0, 8));
}

TEST_F(NodeUtilTest, IsLiteralMask) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  auto seven_3b = fb.Literal(UBits(0b111, 3));
  auto two_3b = fb.Literal(UBits(0b011, 3));
  auto one_1b = fb.Literal(UBits(0b1, 1));
  auto zero_1b = fb.Literal(UBits(0b0, 1));
  auto zero_0b = fb.Literal(UBits(0b0, 0));

  int64_t leading_zeros, trailing_ones;
  EXPECT_TRUE(IsLiteralMask(seven_3b.node(), &leading_zeros, &trailing_ones));
  EXPECT_EQ(0, leading_zeros);
  EXPECT_EQ(3, trailing_ones);

  EXPECT_TRUE(IsLiteralMask(two_3b.node(), &leading_zeros, &trailing_ones));
  EXPECT_EQ(1, leading_zeros);
  EXPECT_EQ(2, trailing_ones);

  EXPECT_TRUE(IsLiteralMask(one_1b.node(), &leading_zeros, &trailing_ones));
  EXPECT_EQ(0, leading_zeros);
  EXPECT_EQ(1, trailing_ones);

  EXPECT_FALSE(IsLiteralMask(zero_1b.node(), &leading_zeros, &trailing_ones));
  EXPECT_FALSE(IsLiteralMask(zero_0b.node(), &leading_zeros, &trailing_ones));
}

TEST_F(NodeUtilTest, NonReductiveEquivalents) {
  XLS_ASSERT_OK_AND_ASSIGN(Op and_op, OpToNonReductionOp(Op::kAndReduce));
  EXPECT_EQ(and_op, Op::kAnd);
  XLS_ASSERT_OK_AND_ASSIGN(Op or_op, OpToNonReductionOp(Op::kOrReduce));
  EXPECT_EQ(or_op, Op::kOr);
  XLS_ASSERT_OK_AND_ASSIGN(Op xor_op, OpToNonReductionOp(Op::kXorReduce));
  EXPECT_EQ(xor_op, Op::kXor);
  EXPECT_FALSE(OpToNonReductionOp(Op::kBitSlice).ok());
}

TEST_F(NodeUtilTest, ChannelNodes) {
  Package p("my_package");

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch0, p.CreateStreamingChannel("ch0", ChannelOps::kReceiveOnly,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch1, p.CreateStreamingChannel("ch1", ChannelOps::kSendOnly,
                                              p.GetBitsType(32)));
  ProcBuilder b(TestName(), &p);
  BValue tkn = b.ReadStateElement("tkn", Value::Token());
  BValue state = b.ReadStateElement("st", Value(UBits(0, 0)));
  BValue rcv = b.Receive(ch0, tkn);
  BValue send = b.Send(ch1, tkn, b.Literal(Value(UBits(42, 32))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Proc * proc, b.Build({b.AfterAll({b.TupleIndex(rcv, 0), send}), state}));

  EXPECT_THAT(GetChannelUsedByNode(rcv.node()), IsOkAndHolds(ch0));
  EXPECT_THAT(GetChannelUsedByNode(send.node()), IsOkAndHolds(ch1));
  EXPECT_THAT(GetChannelUsedByNode(proc->GetStateReads(0).front()),
              StatusIs(absl::StatusCode::kNotFound,
                       HasSubstr("No channel associated with node")));
}

TEST_F(NodeUtilTest, ReplaceTupleIndicesWorksWithFunction) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  BValue in = b.Param("in", p.GetTupleType({p.GetBitsType(8), p.GetBitsType(16),
                                            p.GetBitsType(32)}));
  BValue arg0 = b.SignExtend(b.TupleIndex(in, 0), 32);
  BValue arg1 = b.SignExtend(b.TupleIndex(in, 1), 32);
  BValue arg2 = b.TupleIndex(in, 2);
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, b.BuildWithReturnValue(b.Add(b.Add(arg0, arg1), arg2)));

  XLS_ASSERT_OK_AND_ASSIGN(Node * in_param, f->GetParamByName("in"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Literal * lit0, f->MakeNode<Literal>(SourceInfo(), Value(UBits(0, 8))));
  XLS_ASSERT_OK_AND_ASSIGN(
      Literal * lit1, f->MakeNode<Literal>(SourceInfo(), Value(UBits(1, 32))));
  XLS_EXPECT_OK(ReplaceTupleElementsWith(in_param, {{0, lit0}, {2, lit1}}));

  ExpectIr(f->DumpIr(), TestName());
}

TEST_F(NodeUtilTest, ReplaceTupleIndicesWorksWithToken) {
  Package p("my_package");
  ProcBuilder b(TestName(), &p);
  BValue tkn = b.ReadStateElement("tkn", Value::Token());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch0, p.CreateStreamingChannel("ch0", ChannelOps::kReceiveOnly,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch1, p.CreateStreamingChannel("ch1", ChannelOps::kSendOnly,
                                              p.GetBitsType(32)));

  BValue receive = b.Receive(ch0, tkn, SourceInfo(), "receive");
  BValue rcv_token = b.TupleIndex(receive, 0);
  BValue rcv_data = b.TupleIndex(receive, 1);
  BValue send = b.Send(ch1, rcv_token, rcv_data);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, b.Build({send}));

  XLS_ASSERT_OK_AND_ASSIGN(Node * receive_node, proc->GetNode("receive"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Literal * lit0,
      proc->MakeNode<Literal>(SourceInfo(), Value(UBits(0, 32))));
  // Replace the receive (which is used by the send) with a literal and the
  // token parameter. Note that this example won't verify because we remove the
  // receive from the token chain of the next token. To make something that
  // works, we'd need to make an after_all and add the receive's output token to
  // it after calling ReplaceTupleElementsWith().
  XLS_EXPECT_OK(ReplaceTupleElementsWith(
      receive_node, {{0, proc->GetStateReads(0).front()}, {1, lit0}}));

  ExpectIr(proc->DumpIr(), TestName());
}

TEST_F(NodeUtilTest, ReplaceTupleIndicesFailsWithDependentReplacement) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  BValue in =
      b.Param("in", p.GetTupleType({p.GetBitsType(8), p.GetBitsType(32)}));
  BValue lhs =
      b.SignExtend(b.TupleIndex(in, 0), 32, SourceInfo(), /*name=*/"lhs");
  BValue rhs = b.TupleIndex(in, 1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           b.BuildWithReturnValue(b.Add(lhs, rhs)));

  XLS_ASSERT_OK_AND_ASSIGN(Node * in_param, f->GetParamByName("in"));
  XLS_ASSERT_OK_AND_ASSIGN(
      Literal * lit0, f->MakeNode<Literal>(SourceInfo(), Value(UBits(0, 8))));
  XLS_ASSERT_OK_AND_ASSIGN(Node * lhs_node, f->GetNode("lhs"));
  EXPECT_THAT(ReplaceTupleElementsWith(in_param, {{0, lit0}, {1, lhs_node}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Replacement index 1 (lhs) depends on")));
}

TEST_F(NodeUtilTest, SliceTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in =
      fb.Param("in", p->GetTupleType({p->GetBitsType(8), p->GetBitsType(16),
                                      p->GetBitsType(32)}));
  XLS_ASSERT_OK_AND_ASSIGN(Node * slice_0_0, SliceTuple(in.node(), 0, 0));
  XLS_ASSERT_OK_AND_ASSIGN(Node * slice_1_1, SliceTuple(in.node(), 1, 1));
  XLS_ASSERT_OK_AND_ASSIGN(Node * slice_1_none, SliceTuple(in.node(), 1));
  XLS_ASSERT_OK_AND_ASSIGN(Node * slice_3_none, SliceTuple(in.node(), 3));
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_THAT(slice_0_0, m::Literal(Value::Tuple({})));
  EXPECT_THAT(slice_1_1, m::Tuple(m::TupleIndex(m::Param("in"), 1)));
  EXPECT_THAT(slice_1_none, m::Tuple(m::TupleIndex(m::Param("in"), 1),
                                     m::TupleIndex(m::Param("in"), 2)));
  EXPECT_THAT(slice_3_none, m::Literal(Value::Tuple({})));
}

TEST_F(NodeUtilTest, SetTupleInex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param(
      "in", p->GetTupleType(
                {p->GetBitsType(8),
                 p->GetTupleType({p->GetBitsType(16), p->GetBitsType(32)})}));
  BValue repl8 = fb.Param("repl8", p->GetBitsType(8));
  BValue repl16 = fb.Param("repl16", p->GetBitsType(16));
  XLS_ASSERT_OK_AND_ASSIGN(Node * set_0,
                           SetTupleIndex(in.node(), repl8.node(), {0}));
  XLS_ASSERT_OK_AND_ASSIGN(Node * set_1_0,
                           SetTupleIndex(in.node(), repl16.node(), {1, 0}));
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_THAT(set_0,
              m::Tuple(m::Param("repl8"), m::TupleIndex(m::Param("in"), 1)));
  EXPECT_THAT(
      set_1_0,
      m::Tuple(m::TupleIndex(m::Param("in"), 0),
               m::Tuple(m::Param("repl16"),
                        m::TupleIndex(m::TupleIndex(m::Param("in"), 1), 1))));
}

TEST_F(NodeUtilTest, InsertIntoTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param(
      "in", p->GetTupleType(
                {p->GetBitsType(8),
                 p->GetTupleType({p->GetBitsType(16), p->GetBitsType(32)})}));
  BValue repl8 = fb.Param("repl8", p->GetBitsType(8));
  BValue repl16 = fb.Param("repl16", p->GetBitsType(16));
  // insert if index size == 1
  XLS_ASSERT_OK_AND_ASSIGN(Node * insert_0,
                           InsertIntoTuple(in.node(), repl8.node(), {0}));
  // acts as SetTupleInex in this case
  XLS_ASSERT_OK_AND_ASSIGN(Node * insert_1_0,
                           InsertIntoTuple(in.node(), repl16.node(), {1, 0}));
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_THAT(insert_0,
              m::Tuple(m::Param("repl8"), m::TupleIndex(m::Param("in"), 0),
                       m::TupleIndex(m::Param("in"), 1)));
  EXPECT_THAT(
      insert_1_0,
      m::Tuple(m::TupleIndex(m::Param("in"), 0),
               m::Tuple(m::Param("repl16"),
                        m::TupleIndex(m::TupleIndex(m::Param("in"), 1), 1))));
}

TEST_F(NodeUtilTest, RemoveFromTuple) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue in = fb.Param(
      "in", p->GetTupleType(
                {p->GetBitsType(8),
                 p->GetTupleType({p->GetBitsType(16), p->GetBitsType(32)})}));
  XLS_ASSERT_OK_AND_ASSIGN(Node * remove_0, RemoveFromTuple(in.node(), {0}));
  XLS_ASSERT_OK_AND_ASSIGN(Node * remove_1_0,
                           RemoveFromTuple(in.node(), {1, 0}));
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_THAT(remove_0, m::Tuple(m::TupleIndex(m::Param("in"), 1)));
  EXPECT_THAT(
      remove_1_0,
      m::Tuple(m::TupleIndex(m::Param("in"), 0),
               m::Tuple(m::TupleIndex(m::TupleIndex(m::Param("in"), 1), 1))));
}

TEST_F(NodeUtilTest, AndReduceTrailing) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Param * a, f->GetParamByName("a"));

  EXPECT_THAT(AndReduceTrailing(a, 2),
              IsOkAndHolds(m::AndReduce(m::BitSlice(a, 0, 2))));
}

TEST_F(NodeUtilTest, AndReduceTrailingEmpty) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Param * a, f->GetParamByName("a"));

  EXPECT_THAT(AndReduceTrailing(a, 0), IsOkAndHolds(m::Literal(UBits(1, 1))));
}

TEST_F(NodeUtilTest, OrReduceLeading) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Param * a, f->GetParamByName("a"));

  EXPECT_THAT(OrReduceLeading(a, 2),
              IsOkAndHolds(m::OrReduce(m::BitSlice(a, 6, 2))));
}

TEST_F(NodeUtilTest, OrReduceLeadingEmpty) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Param * a, f->GetParamByName("a"));

  EXPECT_THAT(OrReduceLeading(a, 0), IsOkAndHolds(m::Literal(UBits(0, 1))));
}

TEST_F(NodeUtilTest, NorReduceLeading) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Param * a, f->GetParamByName("a"));

  EXPECT_THAT(NorReduceLeading(a, 2),
              IsOkAndHolds(m::Not(m::OrReduce(m::BitSlice(a, 6, 2)))));
}

TEST_F(NodeUtilTest, NorReduceLeadingEmpty) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Param * a, f->GetParamByName("a"));

  EXPECT_THAT(NorReduceLeading(a, 0), IsOkAndHolds(m::Literal(UBits(1, 1))));
}

TEST_F(NodeUtilTest, NaryAndWithNoInputs) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());

  EXPECT_THAT(NaryAndIfNeeded(f, {}), IsOkAndHolds(m::Literal(UBits(1, 1))));
}

TEST_F(NodeUtilTest, NaryAndWithOneInput) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  BValue a = b.Param("a", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());

  EXPECT_THAT(NaryAndIfNeeded(f, std::vector<Node*>{a.node(), a.node()}),
              IsOkAndHolds(m::Param("a")));
}

TEST_F(NodeUtilTest, NaryAndWithMultipleInputs) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  BValue a0 = b.Param("a0", p.GetBitsType(1));
  BValue a1 = b.Param("a1", p.GetBitsType(1));
  BValue a2 = b.Param("a2", p.GetBitsType(1));
  BValue a3 = b.Param("a3", p.GetBitsType(1));
  BValue a4 = b.Param("a4", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());

  EXPECT_THAT(
      NaryAndIfNeeded(
          f, std::vector<Node*>{a0.node(), a1.node(), a2.node(), a3.node(),
                                a4.node(), a1.node(), a3.node(), a1.node()}),
      IsOkAndHolds(m::And(m::Param("a0"), m::Param("a1"), m::Param("a2"),
                          m::Param("a3"), m::Param("a4"))));
}

TEST_F(NodeUtilTest, NaryNorWithNoInputs) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  b.Param("a", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());

  EXPECT_THAT(NaryNorIfNeeded(f, {}), Not(IsOk()));
}

TEST_F(NodeUtilTest, NaryNorWithOneInput) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  BValue a = b.Param("a", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());

  EXPECT_THAT(NaryNorIfNeeded(f, std::vector<Node*>{a.node(), a.node()}),
              IsOkAndHolds(m::Not(m::Param("a"))));
}

TEST_F(NodeUtilTest, NaryNorWithMultipleInputs) {
  Package p("my_package");
  FunctionBuilder b(TestName(), &p);
  BValue a0 = b.Param("a0", p.GetBitsType(1));
  BValue a1 = b.Param("a1", p.GetBitsType(1));
  BValue a2 = b.Param("a2", p.GetBitsType(1));
  BValue a3 = b.Param("a3", p.GetBitsType(1));
  BValue a4 = b.Param("a4", p.GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, b.Build());

  EXPECT_THAT(
      NaryNorIfNeeded(
          f, std::vector<Node*>{a0.node(), a3.node(), a2.node(), a1.node(),
                                a4.node(), a1.node(), a3.node(), a1.node()}),
      IsOkAndHolds(m::Nor(m::Param("a0"), m::Param("a3"), m::Param("a2"),
                          m::Param("a1"), m::Param("a4"))));
}

TEST_F(NodeUtilTest, ChannelUsers) {
  Package p(TestName());
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch0, p.CreateStreamingChannel("ch0", ChannelOps::kReceiveOnly,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch1, p.CreateStreamingChannel("ch1", ChannelOps::kSendOnly,
                                              p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch2, p.CreateStreamingChannel("ch2", ChannelOps::kSendReceive,
                                              p.GetBitsType(32)));
  TokenlessProcBuilder pb(TestName(), "tok", &p);
  BValue recv0 = pb.Receive(ch0);
  BValue recv2 = pb.Receive(ch2);
  BValue sum = pb.Add(recv0, recv2);
  BValue send1_0 = pb.Send(ch1, sum);
  BValue send1_1 = pb.Send(ch1, sum);
  BValue send2 = pb.Send(ch2, sum);

  XLS_ASSERT_OK(pb.Build({}));

  absl::flat_hash_map<Channel*, std::vector<Node*>> channel_users;
  XLS_ASSERT_OK_AND_ASSIGN(channel_users, ChannelUsers(&p));

  EXPECT_THAT(channel_users,
              UnorderedElementsAre(Key(ch0), Key(ch1), Key(ch2)));

  // TokenlessProcBuilder returns the tuple_index() of the receive, so go
  // backwards to get the original receive node.
  ASSERT_TRUE(recv0.node()->op() == Op::kTupleIndex);
  Node* recv0_node = recv0.node()->As<TupleIndex>()->operand(0);
  ASSERT_TRUE(recv2.node()->op() == Op::kTupleIndex);
  Node* recv2_node = recv2.node()->As<TupleIndex>()->operand(0);

  EXPECT_THAT(channel_users[ch0], UnorderedElementsAre(recv0_node));
  EXPECT_THAT(channel_users[ch1],
              UnorderedElementsAre(send1_0.node(), send1_1.node()));
  EXPECT_THAT(channel_users[ch2],
              UnorderedElementsAre(send2.node(), recv2_node));
}

TEST_F(NodeUtilTest, GetNodeAtIndex) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  XLS_ASSERT_OK_AND_ASSIGN(
      Value val, ValueBuilder::Tuple(
                     {ValueBuilder::Token(), ValueBuilder::Bits(UBits(32, 32)),
                      ValueBuilder::Bits(UBits(33, 33)),
                      ValueBuilder::Tuple({ValueBuilder::Bits(UBits(1, 1)),
                                           ValueBuilder::UBits2DArray(
                                               {{1, 2, 3}, {4, 5, 6}}, 5)})})
                     .Build());
  BValue nd = fb.Literal(val);

  EXPECT_THAT(GetNodeAtIndex(nd.node(), {}), nd.node());
  EXPECT_THAT(GetNodeAtIndex(nd.node(), {0}),
              IsOkAndHolds(m::TupleIndex(nd.node(), 0)));
  EXPECT_THAT(GetNodeAtIndex(nd.node(), {2}),
              IsOkAndHolds(m::TupleIndex(nd.node(), 2)));
  EXPECT_THAT(GetNodeAtIndex(nd.node(), {2, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(GetNodeAtIndex(nd.node(), {3, 1, 1, 2}),
              IsOkAndHolds(m::ArrayIndex(
                  m::TupleIndex(m::TupleIndex(nd.node(), 3), 1),
                  {m::Literal(UBits(1, 64)), m::Literal(UBits(2, 64))})));
  EXPECT_THAT(GetNodeAtIndex(nd.node(), {3, 1, 1, 1, 1, 1, 1, 1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(GetNodeAtIndex(nd.node(), {44}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  RecordProperty("ir", fb.Build().value()->DumpIr());
}

TEST_F(NodeUtilTest, CompareLiteral) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * big, CompareLiteral(fb.Param("foo", p->GetBitsType(300)).node(),
                                 42, Op::kULt));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * little, CompareLiteral(fb.Param("foo2", p->GetBitsType(16)).node(),
                                    42, Op::kULt));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * same, CompareLiteral(fb.Param("foo3", p->GetBitsType(64)).node(),
                                  42, Op::kULt));
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({BValue(big, &fb), BValue(little, &fb),
                                        BValue(same, &fb)}))
          .status());
  EXPECT_THAT(big, m::ULt(m::Param("foo"), m::Literal(UBits(42, 300))));
  EXPECT_THAT(little, m::ULt(m::Param("foo2"), m::Literal(UBits(42, 16))));
  EXPECT_THAT(same, m::ULt(m::Param("foo3"), m::Literal(UBits(42, 64))));
}

TEST_F(NodeUtilTest, CompareNumeric) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * big,
      CompareNumeric(fb.Param("foo", p->GetBitsType(100)).node(),
                     fb.Param("bar", p->GetBitsType(16)).node(), Op::kULt));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * little,
      CompareNumeric(fb.Param("foo2", p->GetBitsType(16)).node(),
                     fb.Param("bar2", p->GetBitsType(100)).node(), Op::kULt));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * same,
      CompareNumeric(fb.Param("foo3", p->GetBitsType(16)).node(),
                     fb.Param("bar3", p->GetBitsType(16)).node(), Op::kULt));
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({BValue(big, &fb), BValue(little, &fb),
                                        BValue(same, &fb)}))
          .status());
  EXPECT_THAT(big, m::ULt(m::Param("foo"), m::ZeroExt(m::Param("bar"))));
  EXPECT_THAT(little, m::ULt(m::ZeroExt(m::Param("foo2")), m::Param("bar2")));
  EXPECT_THAT(same, m::ULt(m::Param("foo3"), m::Param("bar3")));
}

TEST_F(NodeUtilTest, UnsignedUpperBoundLiteral) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * big, UnsignedUpperBoundLiteral(
                      fb.Param("foo", p->GetBitsType(100)).node(), 42));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * small, UnsignedUpperBoundLiteral(
                        fb.Param("foo2", p->GetBitsType(10)).node(), 42));
  // NB 0x2000 needs 14 bits at least.
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * impossible,
      UnsignedUpperBoundLiteral(fb.Param("foo3", p->GetBitsType(10)).node(),
                                0x2000));
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({BValue(big, &fb), BValue(small, &fb),
                                        BValue(impossible, &fb)}))
          .status());
  EXPECT_THAT(big, m::PrioritySelect(
                       m::UGt(m::Param("foo"), m::Literal(UBits(42, 100))),
                       {m::Literal(UBits(42, 100))}, m::Param("foo")));
  EXPECT_THAT(small, m::PrioritySelect(
                         m::UGt(m::Param("foo2"), m::Literal(UBits(42, 10))),
                         {m::Literal(UBits(42, 10))}, m::Param("foo2")));
  EXPECT_THAT(impossible, m::Param("foo3"));
}

TEST_F(NodeUtilTest, UnsignedBoundByLiterals) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * standard,
      UnsignedBoundByLiterals(fb.Param("foo", p->GetBitsType(100)).node(), 10,
                              42));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * no_high,
      UnsignedBoundByLiterals(fb.Param("foo2", p->GetBitsType(10)).node(), 10,
                              0x1000));
  XLS_ASSERT_OK(fb.BuildWithReturnValue(
                      fb.Tuple({BValue(standard, &fb), BValue(no_high, &fb)}))
                    .status());
  RecordProperty("ir", p->DumpIr());
  EXPECT_THAT(
      standard,
      m::PrioritySelect(
          m::Concat(m::UGt(m::Param("foo"), m::Literal(UBits(42, 100))),
                    m::ULt(m::Param("foo"), m::Literal(UBits(10, 100)))),
          {m::Literal(UBits(10, 100)), m::Literal(UBits(42, 100))},
          m::Param("foo")));
  EXPECT_THAT(no_high, m::PrioritySelect(
                           m::ULt(m::Param("foo2"), m::Literal(UBits(10, 10))),
                           {m::Literal(UBits(10, 10))}, m::Param("foo2")));
}

TEST_F(NodeUtilTest, IsAncestorOf) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(100));
  BValue b = fb.Param("b", p->GetBitsType(100));
  BValue c = fb.Param("c", p->GetBitsType(100));
  BValue d = fb.Param("d", p->GetBitsType(100));
  BValue a_or_b = fb.Or({a, b});
  BValue a_or_b_or_d = fb.Or({a_or_b, d});
  BValue c_plus_d = fb.Add(c, d);
  BValue and_a_b_c = fb.And({a, b, c});
  BValue big_or = fb.Or({and_a_b_c, c_plus_d});

  EXPECT_FALSE(IsAncestorOf(a.node(), b.node()));
  EXPECT_FALSE(IsAncestorOf(c.node(), c.node()));
  EXPECT_FALSE(IsAncestorOf(d.node(), c.node()));

  EXPECT_TRUE(IsAncestorOf(a.node(), a_or_b.node()));
  EXPECT_TRUE(IsAncestorOf(b.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(c.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(d.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b_or_d.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(and_a_b_c.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(c_plus_d.node(), a_or_b.node()));
  EXPECT_FALSE(IsAncestorOf(big_or.node(), a_or_b.node()));

  EXPECT_TRUE(IsAncestorOf(a.node(), a_or_b_or_d.node()));
  EXPECT_TRUE(IsAncestorOf(b.node(), a_or_b_or_d.node()));
  EXPECT_FALSE(IsAncestorOf(c.node(), a_or_b_or_d.node()));
  EXPECT_TRUE(IsAncestorOf(d.node(), a_or_b_or_d.node()));
  EXPECT_TRUE(IsAncestorOf(a_or_b.node(), a_or_b_or_d.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b_or_d.node(), a_or_b_or_d.node()));
  EXPECT_FALSE(IsAncestorOf(and_a_b_c.node(), a_or_b_or_d.node()));
  EXPECT_FALSE(IsAncestorOf(c_plus_d.node(), a_or_b_or_d.node()));
  EXPECT_FALSE(IsAncestorOf(big_or.node(), a_or_b_or_d.node()));

  EXPECT_FALSE(IsAncestorOf(a.node(), c_plus_d.node()));
  EXPECT_FALSE(IsAncestorOf(b.node(), c_plus_d.node()));
  EXPECT_TRUE(IsAncestorOf(c.node(), c_plus_d.node()));
  EXPECT_TRUE(IsAncestorOf(d.node(), c_plus_d.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b.node(), c_plus_d.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b_or_d.node(), c_plus_d.node()));
  EXPECT_FALSE(IsAncestorOf(and_a_b_c.node(), c_plus_d.node()));
  EXPECT_FALSE(IsAncestorOf(c_plus_d.node(), c_plus_d.node()));
  EXPECT_FALSE(IsAncestorOf(big_or.node(), c_plus_d.node()));

  EXPECT_TRUE(IsAncestorOf(a.node(), and_a_b_c.node()));
  EXPECT_TRUE(IsAncestorOf(b.node(), and_a_b_c.node()));
  EXPECT_TRUE(IsAncestorOf(c.node(), and_a_b_c.node()));
  EXPECT_FALSE(IsAncestorOf(d.node(), and_a_b_c.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b.node(), and_a_b_c.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b_or_d.node(), and_a_b_c.node()));
  EXPECT_FALSE(IsAncestorOf(and_a_b_c.node(), and_a_b_c.node()));
  EXPECT_FALSE(IsAncestorOf(c_plus_d.node(), and_a_b_c.node()));
  EXPECT_FALSE(IsAncestorOf(big_or.node(), and_a_b_c.node()));

  EXPECT_TRUE(IsAncestorOf(a.node(), big_or.node()));
  EXPECT_TRUE(IsAncestorOf(b.node(), big_or.node()));
  EXPECT_TRUE(IsAncestorOf(c.node(), big_or.node()));
  EXPECT_TRUE(IsAncestorOf(d.node(), big_or.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b.node(), big_or.node()));
  EXPECT_FALSE(IsAncestorOf(a_or_b_or_d.node(), big_or.node()));
  EXPECT_TRUE(IsAncestorOf(and_a_b_c.node(), big_or.node()));
  EXPECT_TRUE(IsAncestorOf(c_plus_d.node(), big_or.node()));
  EXPECT_FALSE(IsAncestorOf(big_or.node(), big_or.node()));
}

TEST_F(NodeUtilTest, RemoveNodeFromBooleanExpression) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue d = fb.Param("d", p->GetBitsType(1));
  BValue a_or_b = fb.Or({a, b});
  BValue a_or_b_or_d = fb.Or({a_or_b, d});
  BValue c_plus_d = fb.Add(c, d);
  BValue and_a_b_c = fb.And({a, b, c});
  BValue big_nor = fb.Nor({and_a_b_c, c_plus_d});

  EXPECT_THAT(RemoveNodeFromBooleanExpression(a.node(), a_or_b.node(), true),
              IsOkAndHolds(m::Or(m::Literal(1), m::Param("b"))));
  EXPECT_THAT(RemoveNodeFromBooleanExpression(a.node(), a_or_b.node(), false),
              IsOkAndHolds(m::Or(m::Literal(0), m::Param("b"))));
  EXPECT_THAT(RemoveNodeFromBooleanExpression(c.node(), a_or_b.node(), true),
              IsOkAndHolds(a_or_b.node()));
  EXPECT_THAT(RemoveNodeFromBooleanExpression(c.node(), a_or_b.node(), false),
              IsOkAndHolds(a_or_b.node()));

  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(b.node(), a_or_b_or_d.node(), true),
      IsOkAndHolds(m::Or(m::Or(m::Param("a"), m::Literal(1)), m::Param("d"))));
  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(b.node(), a_or_b_or_d.node(), false),
      IsOkAndHolds(m::Or(m::Or(m::Param("a"), m::Literal(0)), m::Param("d"))));

  EXPECT_THAT(RemoveNodeFromBooleanExpression(c.node(), c_plus_d.node(), true),
              IsOkAndHolds(m::Literal(1)));
  EXPECT_THAT(RemoveNodeFromBooleanExpression(c.node(), c_plus_d.node(), false),
              IsOkAndHolds(m::Literal(0)));

  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(a.node(), big_nor.node(), true),
      IsOkAndHolds(m::Nor(m::And(m::Literal(0), m::Param("b"), m::Param("c")),
                          m::Add(m::Param("c"), m::Param("d")))));
  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(a.node(), big_nor.node(), false),
      IsOkAndHolds(m::Nor(m::And(m::Literal(1), m::Param("b"), m::Param("c")),
                          m::Add(m::Param("c"), m::Param("d")))));

  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(b.node(), big_nor.node(), true),
      IsOkAndHolds(m::Nor(m::And(m::Param("a"), m::Literal(0), m::Param("c")),
                          m::Add(m::Param("c"), m::Param("d")))));
  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(b.node(), big_nor.node(), false),
      IsOkAndHolds(m::Nor(m::And(m::Param("a"), m::Literal(1), m::Param("c")),
                          m::Add(m::Param("c"), m::Param("d")))));

  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(c.node(), big_nor.node(), true),
      IsOkAndHolds(m::Nor(m::And(m::Param("a"), m::Param("b"), m::Literal(0)),
                          m::Literal(0))));
  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(c.node(), big_nor.node(), false),
      IsOkAndHolds(m::Nor(m::And(m::Param("a"), m::Param("b"), m::Literal(1)),
                          m::Literal(1))));

  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(d.node(), big_nor.node(), true),
      IsOkAndHolds(m::Nor(m::And(m::Param("a"), m::Param("b"), m::Param("c")),
                          m::Literal(0))));
  EXPECT_THAT(
      RemoveNodeFromBooleanExpression(d.node(), big_nor.node(), false),
      IsOkAndHolds(m::Nor(m::And(m::Param("a"), m::Param("b"), m::Param("c")),
                          m::Literal(1))));
}

TEST_F(NodeUtilTest, ToTreeOfNodes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue param = fb.Param(
      "param", p->GetTupleType(
                   {p->GetBitsType(4), p->GetArrayType(2, p->GetBitsType(3))}));
  XLS_ASSERT_OK(fb.Build().status());
  XLS_ASSERT_OK_AND_ASSIGN(auto n, ToTreeOfNodes(param.node()));
  EXPECT_THAT(n.Get({0}), m::TupleIndex(param.node(), 0));
  EXPECT_THAT(n.Get({1, 0}), m::ArrayIndex(m::TupleIndex(param.node(), 1),
                                           {m::Literal(UBits(0, 64))}));
  EXPECT_THAT(n.Get({1, 1}), m::ArrayIndex(m::TupleIndex(param.node(), 1),
                                           {m::Literal(UBits(1, 64))}));
}

TEST_F(NodeUtilTest, RemoveKnownBitsType) {
  TypeManager tys;
  XLS_ASSERT_OK_AND_ASSIGN(auto lhs_mask, StringToTernaryVector("0bXXXX"));
  XLS_ASSERT_OK_AND_ASSIGN(auto rhs_mask,
                           StringToTernaryVector("0bX_XX1X_11XX"));
  Type* start = tys.GetTupleType({tys.GetBitsType(4), tys.GetBitsType(9)});
  LeafTypeTree<TernaryVector> tree(start, {lhs_mask, rhs_mask});
  XLS_ASSERT_OK_AND_ASSIGN(Type * res,
                           RemoveKnownBitsType(tys, start, tree.AsView()));
  EXPECT_THAT(res, m::Type("(bits[4], bits[6])"));
}

TEST_F(NodeUtilTest, RemoveKnownBitsTypeArray) {
  TypeManager tys;
  XLS_ASSERT_OK_AND_ASSIGN(auto lhs_mask, StringToTernaryVector("0bXXXX"));
  XLS_ASSERT_OK_AND_ASSIGN(auto arr1_mask,
                           StringToTernaryVector("0b1_X11X_11XX"));
  XLS_ASSERT_OK_AND_ASSIGN(auto arr2_mask,
                           StringToTernaryVector("0b1_1111_1111"));
  XLS_ASSERT_OK_AND_ASSIGN(auto arr3_mask,
                           StringToTernaryVector("0bX_XX1X_11XX"));
  Type* start = tys.GetTupleType(
      {tys.GetBitsType(4), tys.GetArrayType(3, tys.GetBitsType(9))});
  LeafTypeTree<TernaryVector> tree(start,
                                   {lhs_mask, arr1_mask, arr2_mask, arr3_mask});
  XLS_ASSERT_OK_AND_ASSIGN(Type * res,
                           RemoveKnownBitsType(tys, start, tree.AsView()));
  EXPECT_THAT(res, m::Type("(bits[4], (bits[4], bits[0], bits[6]))"));
}

namespace {
// Test pass which just removes and restores the known bits in 'mask' on
// 'target'.
class KnownBitsRoundTripPass final : public OptimizationFunctionBasePass {
 public:
  explicit KnownBitsRoundTripPass(Node* target,
                                  const LeafTypeTree<TernaryVector>& mask)
      : OptimizationFunctionBasePass(
            "known_bits_round_trip",
            "RemoveKnownBits RestoreKnownBits round trip"),
        target_(target),
        mask_(mask) {}

 protected:
  absl::StatusOr<bool> RunOnFunctionBaseInternal(
      FunctionBase* f, const OptimizationPassOptions& options,
      PassResults* results, OptimizationContext& ctx) const override {
    if (target_->function_base() != f) {
      return false;
    }
    XLS_RET_CHECK_EQ(f->AsFunctionOrDie()->return_value(), target_);
    bool changed = false;
    XLS_ASSIGN_OR_RETURN(Node * small,
                         RemoveKnownBits(target_, mask_.AsView(), &changed));
    XLS_ASSIGN_OR_RETURN(Node * res,
                         RestoreKnownBits(small, mask_.AsView(), &changed));
    XLS_RETURN_IF_ERROR(f->AsFunctionOrDie()->set_return_value(res));
    return changed;
  }

 private:
  Node* target_;
  const LeafTypeTree<TernaryVector>& mask_;
};

BValue ForceKnownBits(FunctionBuilder& fb, BValue n, TernarySpan ts) {
  auto vals = ternary_ops::ToKnownBitsValues(ts, /*default_set=*/false);
  auto mask = ternary_ops::ToKnownBits(ts);
  return fb.Or(fb.And(n, fb.Literal(bits_ops::Not(mask))), fb.Literal(vals));
}
}  // namespace

struct RemoveRestoreKnownBitsTy {
  // Type proto used to create an ltt with mask_list.
  TypeProto ty;
  // Flattened elements of a LTT of 'ty'
  std::vector<TernaryVector> mask_list;

  Type* type(TypeManager& man) const {
    auto res = man.GetTypeFromProto(ty);
    EXPECT_THAT(res.status(), IsOk());
    return res.value_or(man.GetTupleType({}));
  }
  LeafTypeTree<TernaryVector> mask(TypeManager& man) const {
    return LeafTypeTree<TernaryVector>(type(man), mask_list);
  }
};

void RemoveRestoreKnownBits(const RemoveRestoreKnownBitsTy& arg) {
  VerifiedPackage p("RemoveRestoreKnownBits");
  FunctionBuilder fb("RemoveRestoreKnownBits", &p);
  BValue param = fb.Param("param", arg.type(p.type_manager()));
  XLS_ASSERT_OK_AND_ASSIGN(auto tree, ToTreeOfNodes(param.node()));
  auto mask = arg.mask(p.type_manager());
  auto new_tree = leaf_type_tree::Zip<Node*, Node*, TernaryVector>(
      tree.AsView(), mask.AsView(), [&](Node* n, TernarySpan ts) -> Node* {
        return ForceKnownBits(fb, BValue(n, &fb), ts).node();
      });
  XLS_ASSERT_OK_AND_ASSIGN(Node * forced_nd,
                           FromTreeOfNodes(fb.function(), new_tree.AsView()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(BValue(forced_nd, &fb)));
  solvers::ScopedVerifyEquivalence sve(f);
  KnownBitsRoundTripPass kbrtp(forced_nd, mask);
  PassResults res;
  OptimizationContext ctx;
  EXPECT_THAT(kbrtp.Run(&p, {}, &res, ctx).status(), IsOk());
}

TEST_F(NodeUtilTest, BasicRemoveRestore) {
  TypeManager tys;
  XLS_ASSERT_OK_AND_ASSIGN(auto lhs_mask, StringToTernaryVector("0bXXXX"));
  XLS_ASSERT_OK_AND_ASSIGN(auto rhs_mask,
                           StringToTernaryVector("0bX_XX1X_11XX"));
  Type* start = tys.GetTupleType({tys.GetBitsType(4), tys.GetBitsType(9)});
  RemoveRestoreKnownBits(
      {.ty = start->ToProto(), .mask_list = {lhs_mask, rhs_mask}});
}

TEST_F(NodeUtilTest, RemoveRestoreAllBits) {
  TypeManager tys;
  XLS_ASSERT_OK_AND_ASSIGN(auto lhs_mask, StringToTernaryVector("0b1111"));
  XLS_ASSERT_OK_AND_ASSIGN(auto rhs_mask,
                           StringToTernaryVector("0b1_1111_1111"));
  Type* start = tys.GetTupleType({tys.GetBitsType(4), tys.GetBitsType(9)});
  RemoveRestoreKnownBits(
      {.ty = start->ToProto(), .mask_list = {lhs_mask, rhs_mask}});
}

FUZZ_TEST(NodeUtilFuzzTest, RemoveRestoreKnownBits)
    .WithDomains(fuzztest::FlatMap(
        [](TypeProto ty) -> fuzztest::Domain<RemoveRestoreKnownBitsTy> {
          return fuzztest::Map(
              [](TypeProto ty_proto, Value knowns,
                 Value values) -> RemoveRestoreKnownBitsTy {
                TypeManager man;
                auto ty_ptr = man.GetTypeFromProto(ty_proto);
                CHECK_OK(ty_ptr.status()) << "Unable to parse type info from "
                                          << ty_proto.DebugString();
                Type* ty = ty_ptr.value();
                auto known_ltt = ValueToLeafTypeTree(knowns, ty);
                auto vals_ltt = ValueToLeafTypeTree(values, ty);
                CHECK_OK(known_ltt.status());
                CHECK_OK(vals_ltt.status());
                std::vector<TernaryVector> masks;
                masks.reserve(known_ltt->size());
                for (const auto& [known, val] :
                     iter::zip(known_ltt->elements(), vals_ltt->elements())) {
                  if (!known.IsBits()) {
                    // Must be a zero-length leaf like empty-tuple or token.
                    masks.push_back({});
                    continue;
                  }
                  masks.push_back(
                      ternary_ops::FromKnownBits(known.bits(), val.bits()));
                }
                return {.ty = std::move(ty_proto),
                        .mask_list = std::move(masks)};
              },
              fuzztest::Just(ty), ArbitraryValue(ty), ArbitraryValue(ty));
        },
        TypeDomain(/*max_bit_count=*/10, /*max_elements=*/5)));

TEST_F(NodeUtilTest, OverlayBitsScalarDefaultOnes) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  const Bits mask = UBits(0b10110010, 8);
  XLS_ASSERT_OK_AND_ASSIGN(Node * overlaid, OverlayBits(mask, x.node()));
  EXPECT_THAT(
      overlaid,
      m::Concat(m::Literal(UBits(0b1, 1)), m::BitSlice(x.node(), 6, 1),
                m::Literal(UBits(0b11, 2)), m::BitSlice(x.node(), 2, 2),
                m::Literal(UBits(0b1, 1)), m::BitSlice(x.node(), 0, 1)));
  BValue expected = fb.Or(x, fb.Literal(mask));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Eq(
                                             BValue(overlaid, &fb), expected)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto solver_result,
      solvers::TryProve(f, f->return_value(),
                        solvers::Predicate::NotEqualToZero(),
                        solvers::SolverLimit{}));
  EXPECT_THAT(solver_result, solvers::IsProvenTrue());
}

TEST_F(NodeUtilTest, OverlayBitsScalarDynamicBit) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(6));
  BValue bit = fb.Param("bit", p->GetBitsType(1));
  const Bits mask = UBits(0b110010, 6);
  XLS_ASSERT_OK_AND_ASSIGN(Node * overlaid,
                           OverlayBits(mask, x.node(), bit.node()));
  EXPECT_THAT(overlaid,
              m::Concat(bit.node(), bit.node(), m::BitSlice(x.node(), 2, 2),
                        bit.node(), m::BitSlice(x.node(), 0, 1)));
  BValue expected =
      fb.Or(fb.And(x, fb.Literal(bits_ops::Not(mask))),
            fb.Select(bit, {fb.Literal(UBits(0, 6)), fb.Literal(mask)}));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Eq(
                                             BValue(overlaid, &fb), expected)));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto solver_result,
      solvers::TryProve(f, f->return_value(),
                        solvers::Predicate::NotEqualToZero(),
                        solvers::SolverLimit{}));
  EXPECT_THAT(solver_result, solvers::IsProvenTrue());
}

TEST_F(NodeUtilTest, OverlayBitsEdgeCases) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x0 = fb.Param("x0", p->GetBitsType(0));
  BValue x4 = fb.Param("x4", p->GetBitsType(4));
  BValue x1 = fb.Param("x1", p->GetBitsType(1));
  BValue bit = fb.Param("bit", p->GetBitsType(1));
  BValue tup = fb.Tuple({x4, x1});

  // Zero-width bits returns `on` unchanged.
  XLS_ASSERT_OK_AND_ASSIGN(Node * zero_width,
                           OverlayBits(Bits(), x0.node(), bit.node()));
  EXPECT_EQ(zero_width, x0.node());

  // All-zero mask returns `on` unchanged (both scalar and LeafTypeTree).
  XLS_ASSERT_OK_AND_ASSIGN(Node * noop,
                           OverlayBits(UBits(0, 4), x4.node(), bit.node()));
  EXPECT_EQ(noop, x4.node());
  LeafTypeTree<Bits> zero_tree(tup.GetType(), {UBits(0, 4), UBits(0, 1)});
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * noop_tree,
      OverlayBits(zero_tree.AsView(), tup.node(), bit.node()));
  EXPECT_EQ(noop_tree, tup.node());

  // 1-bit all-ones with dynamic bit returns `overlay_bit` directly.
  XLS_ASSERT_OK_AND_ASSIGN(Node * single,
                           OverlayBits(UBits(1, 1), x1.node(), bit.node()));
  EXPECT_EQ(single, bit.node());

  // Multi-bit all-ones with dynamic bit concats copies of `overlay_bit`.
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * all_dyn, OverlayBits(UBits(0b1111, 4), x4.node(), bit.node()));
  EXPECT_THAT(all_dyn,
              m::Concat(bit.node(), bit.node(), bit.node(), bit.node()));

  // Multi-bit all-ones with default nullopt returns literal all-ones.
  XLS_ASSERT_OK_AND_ASSIGN(Node * all_ones,
                           OverlayBits(UBits(0b1111, 4), x4.node()));
  EXPECT_THAT(all_ones, m::Literal(UBits(0b1111, 4)));

  // Token leaves (0-bit mask) pass through untouched in composite types.
  BValue tok = fb.Param("tok", p->GetTokenType());
  BValue tok_tup = fb.Tuple({tok, x4});
  LeafTypeTree<Bits> tok_mask(tok_tup.GetType(), {Bits(), UBits(0b1010, 4)});
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * tok_overlaid,
      OverlayBits(tok_mask.AsView(), tok_tup.node(), bit.node()));
  EXPECT_EQ(tok_overlaid->GetType(), tok_tup.GetType());

  XLS_ASSERT_OK(fb.BuildWithReturnValue(
                      fb.Tuple({BValue(zero_width, &fb), BValue(noop, &fb),
                                BValue(noop_tree, &fb), BValue(single, &fb),
                                BValue(all_dyn, &fb), BValue(all_ones, &fb),
                                BValue(tok_overlaid, &fb)}))
                    .status());
}

TEST_F(NodeUtilTest, OverlayBitsLeafTypeTreeComposite) {
  auto p = CreatePackage();
  Type* ty =
      p->GetTupleType({p->GetBitsType(4), p->GetArrayType(2, p->GetBitsType(3)),
                       p->GetTupleType({})});
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", ty);
  BValue bit = fb.Param("bit", p->GetBitsType(1));
  const Bits m0 = UBits(0b1001, 4);
  LeafTypeTree<Bits> mask(ty, {m0, UBits(0b000, 3), UBits(0b111, 3)});
  XLS_ASSERT_OK_AND_ASSIGN(Node * overlaid,
                           OverlayBits(mask.AsView(), x.node(), bit.node()));
  EXPECT_EQ(overlaid->GetType(), ty);

  BValue ov(overlaid, &fb);
  BValue x0 = fb.TupleIndex(x, 0);
  BValue x1 = fb.TupleIndex(x, 1);
  BValue x1_0 = fb.ArrayIndex(x1, {fb.Literal(UBits(0, 1))});
  BValue ov0 = fb.TupleIndex(ov, 0);
  BValue ov1 = fb.TupleIndex(ov, 1);
  BValue ov1_0 = fb.ArrayIndex(ov1, {fb.Literal(UBits(0, 1))});
  BValue ov1_1 = fb.ArrayIndex(ov1, {fb.Literal(UBits(1, 1))});

  BValue eq0 = fb.Eq(
      ov0, fb.Or(fb.And(x0, fb.Literal(bits_ops::Not(m0))),
                 fb.Select(bit, {fb.Literal(UBits(0, 4)), fb.Literal(m0)})));
  BValue eq1_0 = fb.Eq(ov1_0, x1_0);
  BValue eq1_1 = fb.Eq(ov1_1, fb.Select(bit, {fb.Literal(UBits(0, 3)),
                                              fb.Literal(UBits(0b111, 3))}));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f, fb.BuildWithReturnValue(fb.And({eq0, eq1_0, eq1_1})));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto solver_result,
      solvers::TryProve(f, f->return_value(),
                        solvers::Predicate::NotEqualToZero(),
                        solvers::SolverLimit{}));
  EXPECT_THAT(solver_result, solvers::IsProvenTrue());
}

TEST_F(NodeUtilTest, OverlayBitsValidationErrors) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue wide_bit = fb.Param("wide_bit", p->GetBitsType(2));
  FunctionBuilder other_fb("other", p.get());
  BValue other_bit = other_fb.Param("other_bit", p->GetBitsType(1));
  EXPECT_THAT(OverlayBits(UBits(0b11, 2), x.node()),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(OverlayBits(UBits(0b1010, 4), x.node(), wide_bit.node()),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(OverlayBits(UBits(0b1010, 4), x.node(), other_bit.node()),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(OverlayBits(UBits(0b1010, 4), nullptr),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(
      OverlayBits(UBits(0b1010, 4), x.node(), std::optional<Node*>(nullptr)),
      StatusIs(absl::StatusCode::kInternal));
  LeafTypeTree<Bits> wrong_type_mask(p->GetBitsType(2), {UBits(0b11, 2)});
  EXPECT_THAT(OverlayBits(wrong_type_mask.AsView(), x.node()),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(NodeUtilTest, GenericSelectSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(2));
  BValue c0 = fb.Param("c0", p->GetBitsType(8));
  BValue c1 = fb.Param("c1", p->GetBitsType(8));
  BValue c2 = fb.Param("c2", p->GetBitsType(8));
  BValue d = fb.Param("d", p->GetBitsType(8));
  BValue select = fb.Select(sel, {c0, c1, c2}, d);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(select));
  GenericSelect gs(select.node()->As<Select>());
  ASSERT_TRUE(gs.valid());
  EXPECT_EQ(gs.AsNode(), select.node());
  EXPECT_EQ(gs.selector(), sel.node());
  EXPECT_THAT(gs.cases(), ElementsAre(c0.node(), c1.node(), c2.node()));
  EXPECT_EQ(gs.default_value(), d.node());

  XLS_ASSERT_OK_AND_ASSIGN(Node * case0_pred, gs.MakePredicateForCase(0));
  XLS_ASSERT_OK_AND_ASSIGN(Node * case1_pred, gs.MakePredicateForCase(1));
  XLS_ASSERT_OK_AND_ASSIGN(Node * case2_pred, gs.MakePredicateForCase(2));
  XLS_ASSERT_OK_AND_ASSIGN(Node * default_pred, gs.MakePredicateForDefault());

  EXPECT_THAT(case0_pred, m::Eq(m::Param("sel"), m::Literal(0)));
  EXPECT_THAT(case1_pred, m::Eq(m::Param("sel"), m::Literal(1)));
  EXPECT_THAT(case2_pred, m::Eq(m::Param("sel"), m::Literal(2)));
  EXPECT_THAT(default_pred, m::UGt(m::Param("sel"), m::Literal(2)));
  RecordProperty("ir", f->DumpIr());
}

TEST_F(NodeUtilTest, GenericSelectPrioritySelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(3));
  BValue c0 = fb.Param("c0", p->GetBitsType(8));
  BValue c1 = fb.Param("c1", p->GetBitsType(8));
  BValue c2 = fb.Param("c2", p->GetBitsType(8));
  BValue d = fb.Param("d", p->GetBitsType(8));
  BValue prio_sel = fb.PrioritySelect(sel, {c0, c1, c2}, d);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(prio_sel));
  GenericSelect gs(prio_sel.node()->As<PrioritySelect>());
  ASSERT_TRUE(gs.valid());
  EXPECT_EQ(gs.AsNode(), prio_sel.node());
  EXPECT_EQ(gs.selector(), sel.node());
  EXPECT_THAT(gs.cases(), ElementsAre(c0.node(), c1.node(), c2.node()));
  EXPECT_EQ(gs.default_value(), d.node());

  XLS_ASSERT_OK_AND_ASSIGN(Node * case0_pred, gs.MakePredicateForCase(0));
  XLS_ASSERT_OK_AND_ASSIGN(Node * case1_pred, gs.MakePredicateForCase(1));
  XLS_ASSERT_OK_AND_ASSIGN(Node * case2_pred, gs.MakePredicateForCase(2));
  XLS_ASSERT_OK_AND_ASSIGN(Node * default_pred, gs.MakePredicateForDefault());

  EXPECT_THAT(case0_pred,
              m::Eq(m::BitSlice(m::Param("sel"), /*start=*/0, /*width=*/1),
                    m::Literal(1)));
  EXPECT_THAT(case1_pred,
              m::Eq(m::BitSlice(m::Param("sel"), /*start=*/0, /*width=*/2),
                    m::Literal(2)));
  EXPECT_THAT(case2_pred,
              m::Eq(m::BitSlice(m::Param("sel"), /*start=*/0, /*width=*/3),
                    m::Literal(4)));
  EXPECT_THAT(default_pred, m::Eq(m::Param("sel"), m::Literal(0)));
  RecordProperty("ir", f->DumpIr());
}

TEST_F(NodeUtilTest, GenericSelectOneHotSelect) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue sel = fb.Param("sel", p->GetBitsType(3));
  BValue c0 = fb.Param("c0", p->GetBitsType(8));
  BValue c1 = fb.Param("c1", p->GetBitsType(8));
  BValue c2 = fb.Param("c2", p->GetBitsType(8));
  BValue ohs = fb.OneHotSelect(sel, {c0, c1, c2});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(ohs));
  GenericSelect gs(ohs.node()->As<OneHotSelect>());
  ASSERT_TRUE(gs.valid());
  EXPECT_EQ(gs.AsNode(), ohs.node());
  EXPECT_EQ(gs.selector(), sel.node());
  EXPECT_THAT(gs.cases(), ElementsAre(c0.node(), c1.node(), c2.node()));
  EXPECT_EQ(gs.default_value(), std::nullopt);

  XLS_ASSERT_OK_AND_ASSIGN(Node * case0_pred, gs.MakePredicateForCase(0));
  XLS_ASSERT_OK_AND_ASSIGN(Node * case1_pred, gs.MakePredicateForCase(1));
  XLS_ASSERT_OK_AND_ASSIGN(Node * case2_pred, gs.MakePredicateForCase(2));
  XLS_ASSERT_OK_AND_ASSIGN(Node * default_pred, gs.MakePredicateForDefault());

  EXPECT_THAT(case0_pred,
              m::BitSlice(m::Param("sel"), /*start=*/0, /*width=*/1));
  EXPECT_THAT(case1_pred,
              m::BitSlice(m::Param("sel"), /*start=*/1, /*width=*/1));
  EXPECT_THAT(case2_pred,
              m::BitSlice(m::Param("sel"), /*start=*/2, /*width=*/1));
  EXPECT_THAT(default_pred, m::Literal(0));
  RecordProperty("ir", f->DumpIr());
}

TEST_F(NodeUtilTest, NodeNameConcat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(32));
  BValue c = fb.Literal(UBits(42, 32));
  BValue sum = fb.Add(a, a, SourceInfo(), "sum");

  EXPECT_EQ(NodeNameConcat("foo", "bar"), "foobar");
  EXPECT_EQ(NodeNameConcat("prefix_", sum.node()), "prefix_sum");
  EXPECT_EQ(NodeNameConcat(sum.node(), "_suffix"), "sum_suffix");
  EXPECT_EQ(NodeNameConcat("something_", c.node()), "something_lit_42");

  // Node without assigned name
  BValue anon = fb.Not(a);
  EXPECT_EQ(NodeNameConcat("anon_", anon.node()), "");
}

TEST_F(NodeUtilTest, NodeNameFormat) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(32));
  BValue sum = fb.Add(a, a, SourceInfo(), "the_sum");
  BValue c = fb.Literal(UBits(42, 32));
  BValue anon = fb.Not(a);

  EXPECT_EQ(NodeNameFormat("name: %s", sum.node()), "name: the_sum");
  EXPECT_EQ(NodeNameFormat("%s_%d_%v", sum.node(), 32, Value(UBits(123, 32))),
            "the_sum_32_bits[32]:123");
  EXPECT_EQ(NodeNameFormat("nodes: %s, %s", sum.node(), "extra"),
            "nodes: the_sum, extra");

  // NodeNameOr
  EXPECT_EQ(NodeNameFormat("maybe: %v", NodeNameOr{sum.node(), "default"}),
            "maybe: the_sum");
  EXPECT_EQ(NodeNameFormat("maybe: %v", NodeNameOr{anon.node(), "default"}),
            "maybe: default");

  // If node has no name and no NodeNameOr is used, NodeNameFormat returns ""
  EXPECT_EQ(NodeNameFormat("anon: %s", anon.node()), "");
  EXPECT_EQ(NodeNameFormat("lit: %s", c.node()), "lit: lit_42");
}

TEST_F(NodeUtilTest, FindAndFindOrMakeTupleIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue tup =
      fb.Param("tup", p->GetTupleType({p->GetBitsType(8), p->GetBitsType(16)}));
  BValue elem0 = fb.TupleIndex(tup, 0);
  XLS_ASSERT_OK(fb.BuildWithReturnValue(elem0).status());

  EXPECT_EQ(FindTupleIndexUser(tup.node(), 0), elem0.node());
  EXPECT_EQ(FindTupleIndexUser(tup.node(), 1), std::nullopt);

  XLS_ASSERT_OK_AND_ASSIGN(TupleIndex * found0,
                           FindOrMakeTupleIndex(tup.node(), 0));
  EXPECT_EQ(found0, elem0.node());

  XLS_ASSERT_OK_AND_ASSIGN(TupleIndex * made1,
                           FindOrMakeTupleIndex(tup.node(), 1));
  EXPECT_THAT(made1, m::TupleIndex(m::Param("tup"), 1));
  EXPECT_EQ(FindTupleIndexUser(tup.node(), 1), made1);
}

TEST_F(NodeUtilTest, FindAndFindOrMakeArrayIndex) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue arr = fb.Param("arr", p->GetArrayType(4, p->GetBitsType(8)));
  BValue elem2 = fb.ArrayIndex(arr, {fb.Literal(UBits(2, 32))});
  XLS_ASSERT_OK(fb.BuildWithReturnValue(elem2).status());

  EXPECT_EQ(FindArrayIndexUser(arr.node(), 2), elem2.node());
  EXPECT_EQ(FindArrayIndexUser(arr.node(), 0), std::nullopt);

  XLS_ASSERT_OK_AND_ASSIGN(ArrayIndex * found2,
                           FindOrMakeArrayIndex(arr.node(), 2));
  EXPECT_EQ(found2, elem2.node());

  XLS_ASSERT_OK_AND_ASSIGN(ArrayIndex * made0,
                           FindOrMakeArrayIndex(arr.node(), 0));
  EXPECT_THAT(made0, m::ArrayIndex(m::Param("arr"), {m::Literal(0)}));
  EXPECT_EQ(FindArrayIndexUser(arr.node(), 0), made0);
}

TEST_F(NodeUtilTest, FindAndFindOrMakeBitSlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue slice = fb.BitSlice(x, 4, 8);
  XLS_ASSERT_OK(fb.BuildWithReturnValue(slice).status());

  EXPECT_EQ(FindBitSliceUser(x.node(), 4, 8), slice.node());
  EXPECT_EQ(FindBitSliceUser(x.node(), 0, 4), std::nullopt);

  XLS_ASSERT_OK_AND_ASSIGN(BitSlice * found,
                           FindOrMakeBitSlice(x.node(), 4, 8));
  EXPECT_EQ(found, slice.node());

  XLS_ASSERT_OK_AND_ASSIGN(BitSlice * made, FindOrMakeBitSlice(x.node(), 0, 4));
  EXPECT_THAT(made, m::BitSlice(m::Param("x"), 0, 4));
  EXPECT_EQ(FindBitSliceUser(x.node(), 0, 4), made);
}

TEST_F(NodeUtilTest, SignedAndUnsignedOperations) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));

  // Arithmetic ops
  BValue smul = fb.SMul(x, y);
  BValue smulp = fb.SMulp(x, y);
  BValue sdiv = fb.SDiv(x, y);
  BValue smod = fb.SMod(x, y);

  BValue umul = fb.UMul(x, y);
  BValue umulp = fb.UMulp(x, y);
  BValue udiv = fb.UDiv(x, y);
  BValue umod = fb.UMod(x, y);

  // Comparison ops
  BValue eq = fb.Eq(x, y);
  BValue ne = fb.Ne(x, y);
  BValue sle = fb.SLe(x, y);
  BValue slt = fb.SLt(x, y);
  BValue sge = fb.SGe(x, y);
  BValue sgt = fb.SGt(x, y);
  BValue ule = fb.ULe(x, y);
  BValue ult = fb.ULt(x, y);
  BValue uge = fb.UGe(x, y);
  BValue ugt = fb.UGt(x, y);

  // Shift and extension ops
  BValue shra = fb.Shra(x, y);
  BValue shrl = fb.Shrl(x, y);
  BValue sign_ext = fb.SignExtend(x, 64);
  BValue zero_ext = fb.ZeroExtend(x, 64);

  // Sign-agnostic / other ops
  BValue add = fb.Add(x, y);
  BValue sub = fb.Subtract(x, y);
  BValue negate = fb.Negate(x);
  BValue not_op = fb.Not(x);
  BValue and_op = fb.And(x, y);
  BValue or_op = fb.Or(x, y);
  BValue xor_op = fb.Xor(x, y);
  BValue shll = fb.Shll(x, y);
  BValue concat = fb.Concat({x, y});
  BValue slice = fb.BitSlice(x, 0, 16);
  BValue lit = fb.Literal(UBits(42, 32));

  XLS_ASSERT_OK(fb.Build().status());

  std::vector<Node*> signed_arithmetic = {smul.node(), smulp.node(),
                                          sdiv.node(), smod.node()};
  std::vector<Node*> unsigned_arithmetic = {umul.node(), umulp.node(),
                                            udiv.node(), umod.node()};
  std::vector<Node*> signed_compare_only = {sle.node(), slt.node(), sge.node(),
                                            sgt.node()};
  std::vector<Node*> unsigned_compare_only = {ule.node(), ult.node(),
                                              uge.node(), ugt.node()};
  std::vector<Node*> common_compare = {eq.node(), ne.node()};
  std::vector<Node*> signed_shift_and_ext = {shra.node(), sign_ext.node()};
  std::vector<Node*> unsigned_shift_and_ext = {shrl.node(), zero_ext.node()};
  std::vector<Node*> sign_agnostic_examples = {
      add.node(),    sub.node(),   negate.node(), not_op.node(),
      and_op.node(), or_op.node(), xor_op.node(), shll.node(),
      concat.node(), slice.node(), lit.node(),    x.node()};

  // IsSignedArithmetic
  EXPECT_THAT(signed_arithmetic, Each(Truly(IsSignedArithmetic)));
  EXPECT_THAT(unsigned_arithmetic, Each(Not(Truly(IsSignedArithmetic))));
  EXPECT_THAT(signed_compare_only, Each(Not(Truly(IsSignedArithmetic))));
  EXPECT_THAT(unsigned_compare_only, Each(Not(Truly(IsSignedArithmetic))));
  EXPECT_THAT(common_compare, Each(Not(Truly(IsSignedArithmetic))));
  EXPECT_THAT(signed_shift_and_ext, Each(Not(Truly(IsSignedArithmetic))));
  EXPECT_THAT(unsigned_shift_and_ext, Each(Not(Truly(IsSignedArithmetic))));
  EXPECT_THAT(sign_agnostic_examples, Each(Not(Truly(IsSignedArithmetic))));

  // IsUnsignedArithmetic
  EXPECT_THAT(unsigned_arithmetic, Each(Truly(IsUnsignedArithmetic)));
  EXPECT_THAT(signed_arithmetic, Each(Not(Truly(IsUnsignedArithmetic))));
  EXPECT_THAT(signed_compare_only, Each(Not(Truly(IsUnsignedArithmetic))));
  EXPECT_THAT(unsigned_compare_only, Each(Not(Truly(IsUnsignedArithmetic))));
  EXPECT_THAT(common_compare, Each(Not(Truly(IsUnsignedArithmetic))));
  EXPECT_THAT(signed_shift_and_ext, Each(Not(Truly(IsUnsignedArithmetic))));
  EXPECT_THAT(unsigned_shift_and_ext, Each(Not(Truly(IsUnsignedArithmetic))));
  EXPECT_THAT(sign_agnostic_examples, Each(Not(Truly(IsUnsignedArithmetic))));

  // IsSignedCompare
  EXPECT_THAT(common_compare, Each(Truly(IsSignedCompare)));
  EXPECT_THAT(signed_compare_only, Each(Truly(IsSignedCompare)));
  EXPECT_THAT(unsigned_compare_only, Each(Not(Truly(IsSignedCompare))));
  EXPECT_THAT(signed_arithmetic, Each(Not(Truly(IsSignedCompare))));
  EXPECT_THAT(unsigned_arithmetic, Each(Not(Truly(IsSignedCompare))));
  EXPECT_THAT(signed_shift_and_ext, Each(Not(Truly(IsSignedCompare))));
  EXPECT_THAT(unsigned_shift_and_ext, Each(Not(Truly(IsSignedCompare))));
  EXPECT_THAT(sign_agnostic_examples, Each(Not(Truly(IsSignedCompare))));

  // IsUnsignedCompare
  EXPECT_THAT(common_compare, Each(Truly(IsUnsignedCompare)));
  EXPECT_THAT(unsigned_compare_only, Each(Truly(IsUnsignedCompare)));
  EXPECT_THAT(signed_compare_only, Each(Not(Truly(IsUnsignedCompare))));
  EXPECT_THAT(signed_arithmetic, Each(Not(Truly(IsUnsignedCompare))));
  EXPECT_THAT(unsigned_arithmetic, Each(Not(Truly(IsUnsignedCompare))));
  EXPECT_THAT(signed_shift_and_ext, Each(Not(Truly(IsUnsignedCompare))));
  EXPECT_THAT(unsigned_shift_and_ext, Each(Not(Truly(IsUnsignedCompare))));
  EXPECT_THAT(sign_agnostic_examples, Each(Not(Truly(IsUnsignedCompare))));

  // IsSigned
  EXPECT_THAT(signed_arithmetic, Each(Truly(IsSigned)));
  EXPECT_THAT(common_compare, Each(Truly(IsSigned)));
  EXPECT_THAT(signed_compare_only, Each(Truly(IsSigned)));
  EXPECT_THAT(signed_shift_and_ext, Each(Truly(IsSigned)));
  EXPECT_THAT(unsigned_arithmetic, Each(Not(Truly(IsSigned))));
  EXPECT_THAT(unsigned_compare_only, Each(Not(Truly(IsSigned))));
  EXPECT_THAT(unsigned_shift_and_ext, Each(Not(Truly(IsSigned))));
  EXPECT_THAT(sign_agnostic_examples, Each(Not(Truly(IsSigned))));

  // IsUnsigned
  EXPECT_THAT(unsigned_arithmetic, Each(Truly(IsUnsigned)));
  EXPECT_THAT(common_compare, Each(Truly(IsUnsigned)));
  EXPECT_THAT(unsigned_compare_only, Each(Truly(IsUnsigned)));
  EXPECT_THAT(unsigned_shift_and_ext, Each(Truly(IsUnsigned)));
  EXPECT_THAT(signed_arithmetic, Each(Not(Truly(IsUnsigned))));
  EXPECT_THAT(signed_compare_only, Each(Not(Truly(IsUnsigned))));
  EXPECT_THAT(signed_shift_and_ext, Each(Not(Truly(IsUnsigned))));
  EXPECT_THAT(sign_agnostic_examples, Each(Not(Truly(IsUnsigned))));
}

TEST_F(NodeUtilTest, ReplaceWithAndWithFilter) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue not_a = fb.Not(a, SourceInfo(), "not_a");
  BValue and_ab = fb.And(not_a, b, SourceInfo(), "and_ab");
  BValue xor_ac = fb.Xor(not_a, c, SourceInfo(), "xor_ac");
  fb.Tuple({and_ab, xor_ac});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  Node* not_a_node = f->GetNode("not_a").value();
  Node* b_node = f->GetNode("b").value();
  Node* and_ab_node = f->GetNode("and_ab").value();
  Node* xor_ac_node = f->GetNode("xor_ac").value();

  // Replace uses of not_a with not_a & b, but exclude and_ab.
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * replacement,
      ReplaceWithAnd(not_a_node, b_node, /*combine_literals=*/true,
                     /*name=*/"", std::nullopt,
                     [&](Node* user) { return user != and_ab_node; }));

  EXPECT_EQ(and_ab_node->operand(0), not_a_node);
  EXPECT_EQ(xor_ac_node->operand(0), replacement);
}

TEST_F(NodeUtilTest, ReplaceWithOrWithFilter) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue not_a = fb.Not(a, SourceInfo(), "not_a");
  BValue and_ab = fb.And(not_a, b, SourceInfo(), "and_ab");
  BValue xor_ac = fb.Xor(not_a, c, SourceInfo(), "xor_ac");
  fb.Tuple({and_ab, xor_ac});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  Node* not_a_node = f->GetNode("not_a").value();
  Node* b_node = f->GetNode("b").value();
  Node* and_ab_node = f->GetNode("and_ab").value();
  Node* xor_ac_node = f->GetNode("xor_ac").value();

  // Replace uses of not_a with not_a | b, but exclude and_ab.
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * replacement,
      ReplaceWithOr(not_a_node, b_node, /*combine_literals=*/true,
                    /*name=*/"", std::nullopt,
                    [&](Node* user) { return user != and_ab_node; }));

  EXPECT_EQ(and_ab_node->operand(0), not_a_node);
  EXPECT_EQ(xor_ac_node->operand(0), replacement);
}

TEST_F(NodeUtilTest, ResolveLocMergesAndDedups) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  SourceLocation loc_a(Fileno(0), Lineno(1), Colno(1));
  SourceLocation loc_b(Fileno(0), Lineno(2), Colno(1));
  BValue a = fb.Param("a", p->GetBitsType(32), SourceInfo(loc_a));
  BValue b = fb.Param("b", p->GetBitsType(32), SourceInfo(loc_b));
  BValue c = fb.Param("c", p->GetBitsType(32), SourceInfo(loc_a));
  XLS_ASSERT_OK(fb.Build().status());

  SourceInfo resolved = MergeLocs({a.node(), b.node(), c.node()});
  ASSERT_EQ(resolved.locations.size(), 2);
  EXPECT_EQ(resolved.locations[0].ToString(), loc_a.ToString());
  EXPECT_EQ(resolved.locations[1].ToString(), loc_b.ToString());
}

TEST_F(NodeUtilTest, PrioritySelectOfConcatIfNeeded) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue c = fb.Param("c", p->GetBitsType(1));
  BValue d = fb.Param("d", p->GetBitsType(1));
  BValue e = fb.Param("e", p->GetBitsType(1));
  BValue r1 = fb.Param("r1", p->GetBitsType(3));
  BValue r2 = fb.Param("r2", p->GetBitsType(3));
  BValue r3 = fb.Param("r3", p->GetBitsType(3));
  BValue r4 = fb.Param("r4", p->GetBitsType(3));
  BValue r5 = fb.Param("r5", p->GetBitsType(3));
  BValue r6 = fb.Param("r6", p->GetBitsType(3));
  XLS_ASSERT_OK_AND_ASSIGN(
      Node * priority_sel,
      PrioritySelectOfConcatIfNeeded(
          fb.function(), {a.node(), b.node(), c.node(), d.node(), e.node()},
          {r1.node(), r2.node(), r3.node(), r4.node(), r5.node()}, r6.node()));
  BValue ps(priority_sel, &fb);
  fb.Eq(ps, fb.Select(
                a, r1,
                fb.Select(
                    b, r2,
                    fb.Select(c, r3, fb.Select(d, r4, fb.Select(e, r5, r6))))));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      auto solver_result,
      solvers::TryProve(f, f->return_value(),
                        solvers::Predicate::NotEqualToZero(),
                        solvers::SolverLimit{}));
  EXPECT_THAT(solver_result, solvers::IsProvenTrue())
      << f->DumpIr(solvers::CounterExampleAnnotator(
             std::get<solvers::ProvenFalse>(solver_result)));
}

TEST_F(NodeUtilTest, RegisterOrNodeName) {
  auto p = CreatePackage();
  BlockBuilder bb(TestName(), p.get());
  XLS_ASSERT_OK(bb.block()->AddClockPort("clk"));
  BValue in = bb.InputPort("in", p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(
      Register * reg, bb.block()->AddRegister("p0_v0", p->GetBitsType(32)));
  bb.RegisterWrite(reg, in);
  BValue reg_read = bb.RegisterRead(reg, SourceInfo(), "p0_v0__1");
  BValue named_add = bb.Add(in, reg_read, SourceInfo(), "my_add");
  BValue unnamed_add = bb.Add(named_add, in);
  bb.OutputPort("out", unnamed_add);
  XLS_ASSERT_OK(bb.Build().status());

  EXPECT_EQ(reg_read.node()->GetName(), "p0_v0__1");
  EXPECT_EQ(RegisterOrNodeName(reg_read.node()), "p0_v0");
  EXPECT_EQ(RegisterOrNodeName(named_add.node()), "my_add");
  EXPECT_FALSE(unnamed_add.node()->HasAssignedName());
  EXPECT_EQ(RegisterOrNodeName(unnamed_add.node()),
            unnamed_add.node()->GetName());
}

TEST_F(NodeUtilTest, AreSameNodeOrLiteral) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue lit5_a = fb.Literal(UBits(5, 8));
  BValue lit5_b = fb.Literal(UBits(5, 8));
  BValue lit6 = fb.Literal(UBits(6, 8));
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_TRUE(AreSameNodeOrLiteral(x.node(), x.node()));
  EXPECT_FALSE(AreSameNodeOrLiteral(x.node(), y.node()));
  EXPECT_TRUE(AreSameNodeOrLiteral(lit5_a.node(), lit5_b.node()));
  EXPECT_FALSE(AreSameNodeOrLiteral(lit5_a.node(), lit6.node()));
}

TEST_F(NodeUtilTest, AreComplementaryPredicates) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue lit5_a = fb.Literal(UBits(5, 8));
  BValue lit5_b = fb.Literal(UBits(5, 8));
  BValue lit6 = fb.Literal(UBits(6, 8));
  BValue not_a = fb.Not(a);
  BValue not_x = fb.Not(x);
  BValue eq_xy = fb.Eq(x, y);
  BValue ne_xy = fb.Ne(x, y);
  BValue ne_yx = fb.Ne(y, x);
  BValue eq_x5 = fb.Eq(x, lit5_a);
  BValue ne_5x = fb.Ne(lit5_b, x);
  BValue ne_x6 = fb.Ne(x, lit6);
  BValue not_eq_xy = fb.Not(eq_xy);
  BValue and_ab = fb.And(a, b);
  BValue nand_ba = fb.Nand(b, a);
  BValue or_ab = fb.Or(a, b);
  BValue nor_ba = fb.Nor(b, a);
  BValue xor_ab = fb.Xor(a, b);
  BValue not_xor_ba = fb.Not(fb.Xor(b, a));
  BValue add_ab = fb.Add(a, b);
  BValue not_add_ba = fb.Not(fb.Add(b, a));
  BValue ult_xy = fb.ULt(x, y);
  BValue uge_xy = fb.UGe(x, y);
  BValue ugt_xy = fb.UGt(x, y);
  BValue ule_xy = fb.ULe(x, y);
  BValue uge_yx = fb.UGe(y, x);
  BValue ule_yx = fb.ULe(y, x);
  BValue not_ugt_yx = fb.Not(fb.UGt(y, x));
  BValue not_ule_yx = fb.Not(ule_yx);
  BValue ult_x5 = fb.ULt(x, lit5_a);
  BValue ule_5x = fb.ULe(lit5_b, x);
  BValue slt_xy = fb.SLt(x, y);
  BValue sge_xy = fb.SGe(x, y);
  BValue sgt_xy = fb.SGt(x, y);
  BValue sle_xy = fb.SLe(x, y);
  BValue sge_yx = fb.SGe(y, x);
  BValue sle_yx = fb.SLe(y, x);
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_TRUE(AreComplementaryPredicates(a.node(), not_a.node()));
  EXPECT_TRUE(AreComplementaryPredicates(not_a.node(), a.node()));
  EXPECT_FALSE(AreComplementaryPredicates(b.node(), not_a.node()));
  EXPECT_FALSE(AreComplementaryPredicates(x.node(), not_x.node()));
  EXPECT_TRUE(AreComplementaryPredicates(eq_xy.node(), ne_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ne_yx.node(), eq_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(eq_x5.node(), ne_5x.node()));
  EXPECT_FALSE(AreComplementaryPredicates(eq_x5.node(), ne_x6.node()));
  EXPECT_TRUE(AreComplementaryPredicates(eq_xy.node(), not_eq_xy.node()));
  EXPECT_FALSE(AreComplementaryPredicates(ne_yx.node(), not_eq_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(and_ab.node(), nand_ba.node()));
  EXPECT_TRUE(AreComplementaryPredicates(or_ab.node(), nor_ba.node()));
  EXPECT_FALSE(AreComplementaryPredicates(and_ab.node(), nor_ba.node()));
  EXPECT_TRUE(AreComplementaryPredicates(xor_ab.node(), not_xor_ba.node()));
  EXPECT_TRUE(AreComplementaryPredicates(add_ab.node(), not_add_ba.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ult_xy.node(), uge_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ult_xy.node(), ule_yx.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ugt_xy.node(), ule_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ugt_xy.node(), uge_yx.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ult_xy.node(), not_ugt_yx.node()));
  EXPECT_FALSE(AreComplementaryPredicates(ult_xy.node(), not_ule_yx.node()));
  EXPECT_FALSE(AreComplementaryPredicates(ult_xy.node(), ugt_xy.node()));
  EXPECT_FALSE(AreComplementaryPredicates(ult_xy.node(), uge_yx.node()));
  EXPECT_TRUE(AreComplementaryPredicates(ult_x5.node(), ule_5x.node()));
  EXPECT_TRUE(AreComplementaryPredicates(slt_xy.node(), sge_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(slt_xy.node(), sle_yx.node()));
  EXPECT_TRUE(AreComplementaryPredicates(sgt_xy.node(), sle_xy.node()));
  EXPECT_TRUE(AreComplementaryPredicates(sgt_xy.node(), sge_yx.node()));
  EXPECT_FALSE(AreComplementaryPredicates(ult_xy.node(), sge_xy.node()));
}

TEST_F(NodeUtilTest, HasComplementaryPredicates) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(1));
  BValue b = fb.Param("b", p->GetBitsType(1));
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue not_a = fb.Not(a);
  BValue eq_x5 = fb.Eq(x, fb.Literal(UBits(5, 8)));
  BValue eq_5x = fb.Eq(fb.Literal(UBits(5, 8)), x);
  BValue ne_5x = fb.Ne(fb.Literal(UBits(5, 8)), x);
  BValue ne_x6 = fb.Ne(x, fb.Literal(UBits(6, 8)));
  BValue and_ab = fb.And(a, b);
  BValue nand_ba = fb.Nand(b, a);
  BValue or_ab = fb.Or(a, b);
  BValue nor_ba = fb.Nor(b, a);
  BValue xor_ab = fb.Xor(a, b);
  BValue not_xor_ba = fb.Not(fb.Xor(b, a));
  BValue ult_x5 = fb.ULt(x, fb.Literal(UBits(5, 8)));
  BValue ule_5x = fb.ULe(fb.Literal(UBits(5, 8)), x);
  BValue ugt_xy = fb.UGt(x, y);
  BValue sgt_xy = fb.SGt(x, y);
  BValue sge_yx = fb.SGe(y, x);
  BValue sge_xy = fb.SGe(x, y);
  XLS_ASSERT_OK(fb.Build().status());

  EXPECT_TRUE(HasComplementaryPredicates({b.node(), a.node(), not_a.node()}));
  EXPECT_TRUE(HasComplementaryPredicates({not_a.node(), b.node(), a.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({eq_x5.node(), b.node(), ne_5x.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({ne_5x.node(), b.node(), eq_x5.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({and_ab.node(), b.node(), nand_ba.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({or_ab.node(), a.node(), nor_ba.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({xor_ab.node(), a.node(), not_xor_ba.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({ult_x5.node(), a.node(), ule_5x.node()}));
  EXPECT_TRUE(
      HasComplementaryPredicates({sgt_xy.node(), a.node(), sge_yx.node()}));
  EXPECT_FALSE(HasComplementaryPredicates(
      {a.node(), b.node(), eq_x5.node(), ne_x6.node(), and_ab.node(),
       nor_ba.node(), xor_ab.node(), ult_x5.node(), ugt_xy.node(),
       sge_xy.node()}));
  // Duplicate identical or canonically equivalent predicates with the same
  // polarity must not be treated as complementary.
  EXPECT_FALSE(HasComplementaryPredicates({a.node(), a.node()}));
  EXPECT_FALSE(HasComplementaryPredicates({eq_x5.node(), eq_5x.node()}));
}

TEST_F(NodeUtilTest, IsNoOpNext) {
  auto p = CreatePackage();
  ProcBuilder pb(TestName(), p.get());
  BValue st_a = pb.ReadStateElement("st_a", Value(UBits(0, 8)));
  BValue st_b = pb.ReadStateElement("st_b", Value(UBits(0, 8)));
  BValue noop_next = pb.Next(st_a, st_a);
  BValue cross_next = pb.Next(st_a, st_b);
  BValue lit_next = pb.Next(st_b, pb.Literal(UBits(1, 8)));
  XLS_ASSERT_OK(pb.Build().status());

  EXPECT_TRUE(IsNoOpNext(noop_next.node()->As<Next>()));
  EXPECT_FALSE(IsNoOpNext(cross_next.node()->As<Next>()));
  EXPECT_FALSE(IsNoOpNext(lit_next.node()->As<Next>()));
}

}  // namespace
}  // namespace xls
