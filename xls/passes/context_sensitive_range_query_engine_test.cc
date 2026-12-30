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

#include "xls/passes/context_sensitive_range_query_engine.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/log/check.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type.h"
#include "xls/ir/value_builder.h"
#include "xls/passes/predicate_state.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/range_query_engine.h"

namespace xls {
namespace {
using ::testing::AnyOf;
using ::testing::Eq;

class ContextSensitiveRangeQueryEngineTest : public IrTestBase {
 public:
  static constexpr PredicateState::ArmT kConsequentArm = 1;
  static constexpr PredicateState::ArmT kAlternateArm = 0;
  static const Bits kTrue;
  static const Bits kFalse;
};
const Bits ContextSensitiveRangeQueryEngineTest::kFalse = Bits(1);
const Bits ContextSensitiveRangeQueryEngineTest::kTrue = Bits::AllOnes(1);

enum class Signedness : int8_t {
  kSigned,
  kUnsigned,
};
template <typename Sink>
void AbslStringify(Sink& sink, const Signedness& src) {
  switch (src) {
    case Signedness::kSigned:
      sink.Append("kSigned");
      break;
    case Signedness::kUnsigned:
      sink.Append("kUnsigned");
      break;
  }
}

class BaseSignedContextSensitiveRangeQueryEngineTest {
 public:
  virtual ~BaseSignedContextSensitiveRangeQueryEngineTest() = default;
  virtual bool IsSigned() const = 0;
  Bits MinValue(int64_t bits) const {
    return IsSigned() ? Bits::MinSigned(bits) : Bits(bits);
  }
  Bits MaxValue(int64_t bits) const {
    return IsSigned() ? Bits::MaxSigned(bits) : Bits::AllOnes(bits);
  }
  BValue Gt(FunctionBuilder& fb, BValue l, BValue r) {
    if (IsSigned()) {
      return fb.SGt(l, r);
    }
    return fb.UGt(l, r);
  }
  BValue Lt(FunctionBuilder& fb, BValue l, BValue r) {
    if (IsSigned()) {
      return fb.SLt(l, r);
    }
    return fb.ULt(l, r);
  }
  BValue Ge(FunctionBuilder& fb, BValue l, BValue r) {
    if (IsSigned()) {
      return fb.SGe(l, r);
    }
    return fb.UGe(l, r);
  }
  BValue Le(FunctionBuilder& fb, BValue l, BValue r) {
    if (IsSigned()) {
      return fb.SLe(l, r);
    }
    return fb.ULe(l, r);
  }
};

class SignedContextSensitiveRangeQueryEngineTest
    : public ContextSensitiveRangeQueryEngineTest,
      public BaseSignedContextSensitiveRangeQueryEngineTest,
      public testing::WithParamInterface<Signedness> {
 public:
  bool IsSigned() const final { return GetParam() == Signedness::kSigned; }
};

enum class AndOrder : int8_t {
  kLeftFirst,
  kRightFirst,
};

enum class ComparisonType : int8_t {
  kOpen,
  kClosed,
};
template <typename Sink>
void AbslStringify(Sink& sink, const ComparisonType& src) {
  switch (src) {
    case ComparisonType::kOpen:
      sink.Append("kOpen");
      break;
    case ComparisonType::kClosed:
      sink.Append("kClosed");
      break;
  }
}

enum class ComparisonOrder : int8_t {
  kParamFirst,
  kLiteralFirst,
};

template <typename Sink>
void AbslStringify(Sink& sink, const ComparisonOrder& src) {
  switch (src) {
    case ComparisonOrder::kParamFirst:
      sink.Append("kParamFirst");
      break;
    case ComparisonOrder::kLiteralFirst:
      sink.Append("kLiteralFirst");
      break;
  }
}

struct SignedRangeComparison {
  Signedness sign;
  AndOrder order;
  ComparisonType left_cmp_type;
  ComparisonOrder left_cmp_order;
  ComparisonType right_cmp_type;
  ComparisonOrder right_cmp_order;

  using Tuple = std::tuple<Signedness, AndOrder, ComparisonType,
                           ComparisonOrder, ComparisonType, ComparisonOrder>;
  SignedRangeComparison(Tuple vals) {  // NOLINT: explicit
    std::tie(sign, order, left_cmp_type, left_cmp_order, right_cmp_type,
             right_cmp_order) = vals;
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const SignedRangeComparison& src) {
    absl::Format(&sink, "%v_", src.sign);
    if (src.order == AndOrder::kLeftFirst) {
      absl::Format(&sink, "LEFT_%v_%v__AND__RIGHT_%v_%v", src.left_cmp_type,
                   src.left_cmp_order, src.right_cmp_type, src.right_cmp_order);
    } else {
      absl::Format(&sink, "RIGHT_%v_%v__AND__LEFT_%v_%v", src.right_cmp_type,
                   src.right_cmp_order, src.left_cmp_type, src.left_cmp_order);
    }
  }
};

template <typename Sink>
void AbslStringify(Sink& sink, const SignedRangeComparison::Tuple& src) {
  absl::Format(&sink, "%v", SignedRangeComparison(src));
}

class SignedRangeComparisonContextSensitiveRangeQueryEngineTest
    : public ContextSensitiveRangeQueryEngineTest,
      public BaseSignedContextSensitiveRangeQueryEngineTest,
      public testing::WithParamInterface<SignedRangeComparison> {
 public:
  bool IsSigned() const final { return GetParam().sign == Signedness::kSigned; }

  BValue RangeComparison(FunctionBuilder& fb, BValue left, BValue param,
                         BValue right) {
    BValue left_cmp = LeftComparison(fb, left, param);
    BValue right_cmp = RightComparison(fb, right, param);
    if (GetParam().order == AndOrder::kLeftFirst) {
      return fb.And({left_cmp, right_cmp});
    }
    return fb.And({right_cmp, left_cmp});
  }

  std::vector<Interval> ParamInterval(const Bits& left, const Bits& right) {
    SignedRangeComparison cmp = GetParam();
    if (cmp.left_cmp_type == ComparisonType::kOpen) {
      if (cmp.right_cmp_type == ComparisonType::kOpen) {
        return {Interval::Open(left, right)};
      }
      return {Interval::LeftOpen(left, right)};
    }
    if (cmp.right_cmp_type == ComparisonType::kOpen) {
      return {Interval::RightOpen(left, right)};
    }
    return {Interval::Closed(left, right)};
  }
  std::vector<Interval> InverseParamInterval(const Bits& left,
                                             const Bits& right) {
    IntervalSet set = IntervalSet::Of(ParamInterval(left, right));
    auto complement = IntervalSet::Complement(set);
    auto intervals = complement.Intervals();
    return std::vector<Interval>(intervals.begin(), intervals.end());
  }

 private:
  BValue LessCmp(FunctionBuilder& fb, BValue left, BValue right,
                 ComparisonType type) {
    if (type == ComparisonType::kOpen) {
      return Lt(fb, left, right);
    }
    return Le(fb, left, right);
  }
  BValue GreaterCmp(FunctionBuilder& fb, BValue left, BValue right,
                    ComparisonType type) {
    if (type == ComparisonType::kOpen) {
      return Gt(fb, left, right);
    }
    return Ge(fb, left, right);
  }
  BValue LeftComparison(FunctionBuilder& fb, BValue literal, BValue param) {
    ComparisonType cmp = GetParam().left_cmp_type;
    if (GetParam().left_cmp_order == ComparisonOrder::kParamFirst) {
      return GreaterCmp(fb, param, literal, cmp);
    }
    return LessCmp(fb, literal, param, cmp);
  }
  BValue RightComparison(FunctionBuilder& fb, BValue literal, BValue param) {
    ComparisonType cmp = GetParam().right_cmp_type;
    if (GetParam().right_cmp_order == ComparisonOrder::kParamFirst) {
      return LessCmp(fb, param, literal, cmp);
    }
    return GreaterCmp(fb, literal, param, cmp);
  }
};

LeafTypeTree<IntervalSet> BitsLTT(Node* node,
                                  absl::Span<const Interval> intervals) {
  CHECK(!intervals.empty());
  IntervalSet interval_set = IntervalSet::Of(intervals);
  CHECK(node->GetType()->IsBits());
  LeafTypeTree<IntervalSet> result(node->GetType());
  result.Set({}, interval_set);
  return result;
}

TEST_F(ContextSensitiveRangeQueryEngineTest, Eq) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x == 12) { x + 10 } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue cond = fb.Eq(x, fb.Literal(UBits(12, 8)));
  BValue add_ten = fb.Add(x, fb.Literal(UBits(10, 8)));
  BValue res = fb.Select(cond, {x, add_ten});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval::Precise(UBits(12, 8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree add_ten_ist =
      BitsLTT(x.node(), {Interval::Precise(UBits(22, 8))});
  IntervalSetTree add_ten_ist_global =
      BitsLTT(x.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(
      res.node(), {Interval::Complement(Interval::Precise(UBits(12, 8)))});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(add_ten.node()), add_ten_ist_global);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);
  EXPECT_EQ(consequent_arm_range->GetIntervals(add_ten.node()), add_ten_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kFalse)}));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kTrue)}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(res.node()), res_ist);
}

TEST_F(ContextSensitiveRangeQueryEngineTest, Ne) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x != 12) { x } else { x + 10 }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue cond = fb.Ne(x, fb.Literal(UBits(12, 8)));
  BValue add_ten = fb.Add(x, fb.Literal(UBits(10, 8)));
  BValue res = fb.Select(cond, {add_ten, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval::Precise(UBits(12, 8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree add_ten_ist =
      BitsLTT(x.node(), {Interval::Precise(UBits(22, 8))});
  IntervalSetTree add_ten_ist_global =
      BitsLTT(x.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(
      res.node(), {Interval::Complement(Interval::Precise(UBits(12, 8)))});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(add_ten.node()), add_ten_ist_global);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(add_ten.node()), add_ten_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kFalse)}));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kTrue)}));
  EXPECT_EQ(alternate_arm_range->GetIntervals(res.node()), res_ist);
}

TEST_F(ContextSensitiveRangeQueryEngineTest, DeadBranchEq) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // x: u2; if ((x as u8) == 12) { (x as u8) + 12 } else { (x as u8) }
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue u8_x = fb.ZeroExtend(x, 8);
  BValue cond = fb.Eq(u8_x, fb.Literal(UBits(12, 8)));
  BValue add_ten = fb.Add(u8_x, fb.Literal(UBits(10, 8)));
  BValue res = fb.Select(cond, {u8_x, add_ten});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree cond_ist =
      BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))});

  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  // NB getting the consequent is impossible so we fall back to normal ranges.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))}));
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()), cond_ist);
}

TEST_F(ContextSensitiveRangeQueryEngineTest, DeadBranchNe) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // x: u2; if ((x as u8) != 12) { (x as u8) + 12 } else { (x as u8) }
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue u8_x = fb.ZeroExtend(x, 8);
  BValue cond = fb.Ne(u8_x, fb.Literal(UBits(12, 8)));
  BValue add_ten = fb.Add(u8_x, fb.Literal(UBits(10, 8)));
  BValue res = fb.Select(cond, {u8_x, add_ten});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree cond_ist =
      BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))});

  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  // NB getting the alternate is impossible so we fall back to normal ranges.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()), cond_ist);
}

TEST_F(ContextSensitiveRangeQueryEngineTest, DeadBranchCmp) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // x: u2; if ((x as u8) > 12) { (x as u8) + 12 } else { (x as u8) }
  BValue x = fb.Param("x", p->GetBitsType(2));
  BValue u8_x = fb.ZeroExtend(x, 8);
  BValue cond = fb.UGt(u8_x, fb.Literal(UBits(12, 8)));
  BValue add_ten = fb.Add(u8_x, fb.Literal(UBits(10, 8)));
  BValue res = fb.Select(cond, {u8_x, add_ten});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree cond_ist =
      BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))});
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()), cond_ist);
  // NB Getting the consequent is impossible so we fall back to normal ranges.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))}));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, VariableLtConstantUseInIf) {
  Bits max_bits = bits_ops::Sub(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x < 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Lt(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kTrue)}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       VariableLtConstantUseInElse) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x < 12) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Lt(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RecordProperty("graph", f->DumpIr());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kFalse)}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, VariableLeConstantUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x <= 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Le(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kTrue)}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       VariableLeConstantUseInElse) {
  Bits max_bits = bits_ops::Add(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x <= 12) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Le(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kFalse)}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, VariableGtConstantUseInIf) {
  Bits max_bits = bits_ops::Add(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x > 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Gt(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       VariableGtConstantUseInElse) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x > 12) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Gt(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, VariableGeConstantUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x >= 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Ge(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       VariableGeConstantUseInElse) {
  Bits max_bits = bits_ops::Sub(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x >= 12) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Ge(fb, x, fb.Literal(UBits(12, 8)));
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, ConstantLtVariableUseInIf) {
  Bits max_bits = bits_ops::Add(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 < x) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Lt(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect this
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kTrue)}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       ConstantLtVariableUseInElse) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 < x) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Lt(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RecordProperty("graph", f->DumpIr());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kFalse)}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, ConstantLeVariableUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 <= x) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Le(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kTrue)}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       ConstantLeVariableUseInElse) {
  Bits max_bits = bits_ops::Sub(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 <= x) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Le(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(kFalse)}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, ConstantGtVariableUseInIf) {
  Bits max_bits = bits_ops::Sub(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 > x) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Gt(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       ConstantGtVariableUseInElse) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 > x) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Gt(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest, ConstantGeVariableUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 >= x) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Ge(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(MinValue(8), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedContextSensitiveRangeQueryEngineTest,
       ConstantGeVariableUseInElse) {
  Bits max_bits = bits_ops::Add(UBits(12, 8), UBits(1, 8));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (12 >= x) { y } else { x }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cond = Ge(fb, fb.Literal(UBits(12, 8)), x);
  BValue res = fb.Select(cond, {x, y});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(max_bits, MaxValue(8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(0, 1))}));

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(alternate_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, OpenOpenRangeUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (4 < x && x < 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue left = fb.ULt(fb.Literal(UBits(4, 8)), x);
  BValue right = fb.ULt(x, fb.Literal(UBits(12, 8)));
  BValue cond = fb.And({left, right});
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(5, 8), UBits(11, 8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree left_ist = BitsLTT(left.node(), {Interval::Maximal(1)});
  IntervalSetTree right_ist = BitsLTT(right.node(), {Interval::Maximal(1)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(left.node()), left_ist);
  EXPECT_EQ(engine.GetIntervals(right.node()), right_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));

  EXPECT_EQ(alternate_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Maximal(1)}));
  EXPECT_EQ(alternate_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Maximal(1)}));
  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, OpenClosedRangeUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (4 < x && x <= 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue left = fb.ULt(fb.Literal(UBits(4, 8)), x);
  BValue right = fb.ULe(x, fb.Literal(UBits(12, 8)));
  BValue cond = fb.And({left, right});
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(5, 8), UBits(12, 8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree left_ist = BitsLTT(left.node(), {Interval::Maximal(1)});
  IntervalSetTree right_ist = BitsLTT(right.node(), {Interval::Maximal(1)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(left.node()), left_ist);
  EXPECT_EQ(engine.GetIntervals(right.node()), right_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));

  EXPECT_EQ(alternate_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Maximal(1)}));
  EXPECT_EQ(alternate_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Maximal(1)}));
  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, ClosedOpenRangeUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (4 <= x && x < 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue left = fb.ULe(fb.Literal(UBits(4, 8)), x);
  BValue right = fb.ULt(x, fb.Literal(UBits(12, 8)));
  BValue cond = fb.And({left, right});
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(4, 8), UBits(11, 8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree left_ist = BitsLTT(left.node(), {Interval::Maximal(1)});
  IntervalSetTree right_ist = BitsLTT(right.node(), {Interval::Maximal(1)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(left.node()), left_ist);
  EXPECT_EQ(engine.GetIntervals(right.node()), right_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));

  EXPECT_EQ(alternate_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Maximal(1)}));
  EXPECT_EQ(alternate_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Maximal(1)}));
  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}
TEST_F(ContextSensitiveRangeQueryEngineTest, ClosedClosedRangeUseInIf) {
  Bits max_bits = UBits(12, 8);
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (4 <= x && x <= 12) { x } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue left = fb.ULe(fb.Literal(UBits(4, 8)), x);
  BValue right = fb.ULe(x, fb.Literal(UBits(12, 8)));
  BValue cond = fb.And({left, right});
  BValue res = fb.Select(cond, {y, x});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist =
      BitsLTT(x.node(), {Interval(UBits(4, 8), UBits(12, 8))});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(8)});
  IntervalSetTree left_ist = BitsLTT(left.node(), {Interval::Maximal(1)});
  IntervalSetTree right_ist = BitsLTT(right.node(), {Interval::Maximal(1)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(8)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(left.node()), left_ist);
  EXPECT_EQ(engine.GetIntervals(right.node()), right_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Precise(UBits(1, 1))}));
  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));

  EXPECT_EQ(alternate_arm_range->GetIntervals(left.node()),
            BitsLTT(left.node(), {Interval::Maximal(1)}));
  EXPECT_EQ(alternate_arm_range->GetIntervals(right.node()),
            BitsLTT(right.node(), {Interval::Maximal(1)}));
  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       UseInComplicatedExpressionBubblesDown) {
  Bits max_bits = bits_ops::Sub(UBits(12, 64), UBits(1, 64));
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x < 12) { (x + 6) } else { y }
  BValue x = fb.Param("x", p->GetBitsType(64));
  BValue y = fb.Param("y", p->GetBitsType(64));
  BValue cond = fb.ULt(x, fb.Literal(UBits(12, 64)));
  BValue x_full = fb.Add(x, fb.Literal(UBits(6, 64)));
  BValue res = fb.Select(cond, {y, x_full});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  IntervalSetTree x_ist = BitsLTT(x.node(), {Interval(Bits(64), max_bits)});
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(64)});
  IntervalSetTree x_full_ist =
      BitsLTT(x_full.node(), {Interval(UBits(6, 64), UBits(17, 64))});
  IntervalSetTree x_full_ist_global =
      BitsLTT(x_full.node(), {Interval::Maximal(64)});

  IntervalSetTree y_ist = BitsLTT(y.node(), {Interval::Maximal(64)});
  IntervalSetTree cond_ist = BitsLTT(cond.node(), {Interval::Maximal(1)});
  IntervalSetTree res_ist = BitsLTT(res.node(), {Interval::Maximal(64)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(x_full.node()), x_full_ist_global);
  EXPECT_EQ(engine.GetIntervals(y.node()), y_ist);
  EXPECT_EQ(engine.GetIntervals(cond.node()), cond_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);
  EXPECT_EQ(consequent_arm_range->GetIntervals(x_full.node()), x_full_ist);

  // NB Result is same as base since the conditional values can't affect the
  // arm so no need to compute them.
  EXPECT_EQ(alternate_arm_range->GetIntervals(cond.node()),
            engine.GetIntervals(cond.node()));

  EXPECT_EQ(consequent_arm_range->GetIntervals(cond.node()),
            BitsLTT(cond.node(), {Interval::Precise(UBits(1, 1))}));
  // NB There is a restricted value for res given cond == 0 but it's not clear
  // that we actually want to bother to calculate it. Instead just verify that
  // the result is less than or equal to the unconstrained case.
  EXPECT_THAT(consequent_arm_range->GetIntervals(res.node()),
              AnyOf(Eq(x_ist), Eq(res_ist)));
}

TEST_P(SignedRangeComparisonContextSensitiveRangeQueryEngineTest,
       UsedInTrueRange) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // if (x in [10, 15]) { x + 10 } else { y }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  BValue cmp = RangeComparison(fb, fb.Literal(UBits(10, 8)), x,
                               fb.Literal(UBits(15, 8)));
  BValue add_ten = fb.Add(x, fb.Literal(UBits(10, 8)));
  BValue res = fb.Select(cmp, {y, add_ten});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  RecordProperty("f", f->DumpIr());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSetTree x_ist =
      BitsLTT(x.node(), ParamInterval(UBits(10, 8), UBits(15, 8)));
  IntervalSetTree x_ist_global = BitsLTT(x.node(), {Interval::Maximal(8)});
  IntervalSetTree add_ten_ist =
      BitsLTT(add_ten.node(), ParamInterval(UBits(20, 8), UBits(25, 8)));
  IntervalSetTree add_ten_ist_global =
      BitsLTT(add_ten.node(), {Interval::Maximal(8)});

  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_ist_global);
  EXPECT_EQ(engine.GetIntervals(add_ten.node()), add_ten_ist_global);

  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_ist);

  EXPECT_EQ(consequent_arm_range->GetIntervals(add_ten.node()), add_ten_ist);
}

// TODO(allight): Changes in the implementation of back-propagation meant we
// could no longer see through code like (X < 5 && X > 0) == FALSE. It would be
// nice to get this back but it is complicated by the sort of transform we need
// to do.

TEST_F(ContextSensitiveRangeQueryEngineTest, DirectUse) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Check we can get results for direct uses on many arms
  // match (x) { 0 => 0, 1 -> 0, 2 -> 0, 3 -> x + 1, 4 -> x + 2, _ -> 0 }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue zero = fb.Literal(UBits(0, 8));
  BValue x_plus_one = fb.Add(x, fb.Literal(UBits(1, 8)));
  BValue x_plus_two = fb.Add(x, fb.Literal(UBits(2, 8)));
  BValue res = fb.Select(x, {zero, zero, zero, x_plus_one, x_plus_two}, zero);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSetTree x_global_ist = BitsLTT(x.node(), {Interval::Maximal(8)});
  IntervalSetTree x_plus_one_global_ist =
      BitsLTT(x_plus_one.node(), {Interval::Maximal(8)});
  IntervalSetTree x_plus_two_global_ist =
      BitsLTT(x_plus_two.node(), {Interval::Maximal(8)});
  IntervalSetTree res_global_ist =
      BitsLTT(res.node(),
              {Interval::Precise(UBits(0, 8)), Interval::Precise(UBits(4, 8)),
               Interval::Precise(UBits(6, 8))});

  IntervalSetTree x_3_ist = BitsLTT(x.node(), {Interval::Precise(UBits(3, 8))});
  IntervalSetTree x_plus_one_3_ist =
      BitsLTT(x_plus_one.node(), {Interval::Precise(UBits(4, 8))});

  IntervalSetTree x_4_ist = BitsLTT(x.node(), {Interval::Precise(UBits(4, 8))});
  IntervalSetTree x_plus_two_4_ist =
      BitsLTT(x_plus_two.node(), {Interval::Precise(UBits(6, 8))});

  auto arm_3_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), 3)});
  auto arm_4_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), 4)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_global_ist);
  EXPECT_EQ(engine.GetIntervals(x_plus_one.node()), x_plus_one_global_ist);
  EXPECT_EQ(engine.GetIntervals(x_plus_two.node()), x_plus_two_global_ist);
  EXPECT_EQ(engine.GetIntervals(res.node()), res_global_ist);

  EXPECT_EQ(arm_3_range->GetIntervals(x.node()), x_3_ist);
  EXPECT_EQ(arm_3_range->GetIntervals(x_plus_one.node()), x_plus_one_3_ist);

  EXPECT_EQ(arm_4_range->GetIntervals(x.node()), x_4_ist);
  EXPECT_EQ(arm_4_range->GetIntervals(x_plus_two.node()), x_plus_two_4_ist);
}

TEST_F(ContextSensitiveRangeQueryEngineTest, HandlesDefaultArm) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Check we can get results for direct uses on many arms
  // let foo = [1, 2, 3, 0]
  // match (x) {
  //   0 => 0,
  //   1 -> 0,
  //   2 -> 0,
  //   _ -> foo[x], // nb always 0
  // }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue foo = fb.Literal(ValueBuilder::UBitsArray({1, 2, 3, 0}, 2));
  BValue zero = fb.Literal(UBits(0, 2));
  BValue arr_idx = fb.ArrayIndex(foo, {x});
  BValue res = fb.Select(x, {zero, zero, zero}, arr_idx);

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  auto default_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), PredicateState::kDefaultArm)});

  EXPECT_EQ(engine.GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Maximal(8)}));
  EXPECT_EQ(default_range->GetIntervals(arr_idx.node()),
            BitsLTT(arr_idx.node(), {Interval::Precise(UBits(0, 2))}));
  EXPECT_EQ(default_range->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval(UBits(3, 8), Bits::AllOnes(8))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, HandlesAllArms) {
  static constexpr uint64_t kMaxU8 =
      static_cast<uint64_t>(std::numeric_limits<uint8_t>::max());
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());

  // Check we can get results for more than a single arm
  // if (x <= 8) { (10 - x) as u64 } else { (x as u64) + 10 }
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue sub_ten = fb.ZeroExtend(fb.Subtract(fb.Literal(UBits(10, 8)), x), 64);
  BValue add_ten = fb.Add(fb.ZeroExtend(x, 64), fb.Literal(UBits(10, 64)));
  BValue cond = fb.ULe(x, fb.Literal(UBits(8, 8)));
  BValue res = fb.Select(cond, {add_ten, sub_ten});

  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  IntervalSetTree x_global_ist = BitsLTT(x.node(), {Interval::Maximal(8)});
  IntervalSetTree x_consequent_ist =  // [0, 8]
      BitsLTT(x.node(), {Interval(UBits(0, 8), UBits(8, 8))});
  IntervalSetTree x_alternate_ist =  // [9, max<u8>]
      BitsLTT(x.node(), {Interval(UBits(9, 8), Bits::AllOnes(8))});

  IntervalSetTree sub_ten_global_ist =
      BitsLTT(sub_ten.node(), {Interval::Maximal(8).ZeroExtend(64)});
  IntervalSetTree sub_ten_consequent_ist =  // [2, 10]
      BitsLTT(sub_ten.node(),
              {Interval(UBits(2, 8), UBits(10, 8)).ZeroExtend(64)});

  IntervalSetTree add_ten_global_ist = BitsLTT(
      add_ten.node(), {Interval(UBits(10, 64), UBits(kMaxU8 + 10, 64))});
  IntervalSetTree add_ten_alternate_ist = BitsLTT(
      add_ten.node(), {Interval(UBits(19, 64), UBits(kMaxU8 + 10, 64))});

  auto consequent_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kConsequentArm)});
  auto alternate_arm_range = engine.SpecializeGivenPredicate(
      {PredicateState(res.node()->As<Select>(), kAlternateArm)});

  EXPECT_EQ(engine.GetIntervals(x.node()), x_global_ist);
  EXPECT_EQ(consequent_arm_range->GetIntervals(x.node()), x_consequent_ist);
  EXPECT_EQ(alternate_arm_range->GetIntervals(x.node()), x_alternate_ist);
  EXPECT_EQ(engine.GetIntervals(sub_ten.node()), sub_ten_global_ist);
  EXPECT_EQ(consequent_arm_range->GetIntervals(sub_ten.node()),
            sub_ten_consequent_ist);
  EXPECT_EQ(engine.GetIntervals(add_ten.node()), add_ten_global_ist);
  EXPECT_EQ(alternate_arm_range->GetIntervals(add_ten.node()),
            add_ten_alternate_ist);
}

TEST_F(ContextSensitiveRangeQueryEngineTest, MaxMinValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(16));
  BValue sel = fb.Select(fb.ULt(idx, fb.Literal(UBits(10, 16))),
                         {fb.Literal(UBits(0, 16)), idx});
  BValue sel2 = fb.Select(fb.UGt(idx, fb.Literal(UBits(10, 16))),
                          {fb.Literal(UBits(10, 16)), idx});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           fb.BuildWithReturnValue(fb.Tuple({sel, sel2})));
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(engine.GetIntervals(sel.node()),
            BitsLTT(sel.node(), {Interval(UBits(0, 16), UBits(9, 16))}));
  EXPECT_EQ(engine.GetIntervals(sel2.node()),
            BitsLTT(sel2.node(), {Interval(UBits(10, 16), Bits::AllOnes(16))}));
  EXPECT_EQ(engine.MinUnsignedValue(sel2.node()), UBits(10, 16));
  EXPECT_EQ(engine
                .SpecializeGivenPredicate(
                    {PredicateState(sel2.node()->As<Select>(), kConsequentArm)})
                ->MinUnsignedValue(idx.node()),
            UBits(11, 16));
  EXPECT_EQ(engine
                .SpecializeGivenPredicate(
                    {PredicateState(sel.node()->As<Select>(), kConsequentArm)})
                ->MaxUnsignedValue(idx.node()),
            UBits(9, 16));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, SelectValue) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue idx = fb.Param("idx", p->GetBitsType(16));
  BValue sel = fb.Select(fb.ULt(idx, fb.Literal(UBits(10, 16))),
                         {fb.Literal(UBits(0, 16)), idx});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(engine.GetIntervals(sel.node()),
            BitsLTT(sel.node(), {Interval(UBits(0, 16), UBits(9, 16))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       SelectValueWithImpossibleBranches) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue unconstrained = fb.Param("unconstrained", p->GetBitsType(16));
  BValue idx = fb.Param("idx", p->GetBitsType(16));
  // NB Only entry 2 and default are possible.
  BValue sel =
      fb.Select(fb.Add(fb.ZeroExtend(idx, 32), fb.Literal(UBits(2, 32))),
                {unconstrained, unconstrained, fb.Literal(UBits(1, 16))},
                fb.Literal(UBits(0, 16)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(engine.GetIntervals(sel.node()),
            BitsLTT(sel.node(), {Interval(UBits(0, 16), UBits(1, 16))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       SelectLiteralWithImpossibleBranches) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue lit_zero = fb.Literal(UBits(0, 1));
  BValue sel =
      fb.Select(lit_zero, absl::Span<BValue const>{fb.Literal(UBits(1, 1))},
                // NB This identity is actually load-bearing for this test.
                fb.Identity(lit_zero));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  ContextSensitiveRangeQueryEngine engine;

  XLS_ASSERT_OK(engine.Populate(f));
  // This branch is actually unreachable but we should make sure that the
  // calculated range is still compatible with its actual range.
  auto specialized = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), PredicateState::kDefaultArm)});
  EXPECT_THAT(
      specialized->GetTernary(*sel.node()->As<Select>()->default_value())
          ->Get({}),
      // Make sure the contextual value does not conflict with the basic
      // calculation.
      testing::ElementsAre(
          testing::AnyOf(TernaryValue::kKnownZero, TernaryValue::kUnknown)));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       NarrowedBitSliceComparisonSpecializesOperand) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue raw = fb.Param("raw", p->GetBitsType(8));
  // x is in [0, 11], so bits [7:4] are known zero.
  BValue x = fb.UMod(raw, fb.Literal(UBits(12, 8)));
  BValue cmp = fb.UGt(fb.BitSlice(x, 0, 4), fb.Literal(UBits(5, 4)));
  BValue sel = fb.Select(cmp, {x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  auto alternate = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kAlternateArm)});
  EXPECT_EQ(consequent->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(6, 8), UBits(11, 8))}));
  EXPECT_EQ(alternate->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(0, 8), UBits(5, 8))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       DynamicSubBorrowPatternSpecializesBothOperands) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue pa = fb.Param("pa", p->GetBitsType(5));
  BValue pb = fb.Param("pb", p->GetBitsType(5));
  // a in [0, 11], b in [0, 9]; both have known leading zero.
  BValue a = fb.UMod(pa, fb.Literal(UBits(12, 5)));
  BValue b = fb.UMod(pb, fb.Literal(UBits(10, 5)));
  // Borrow-out of a[3:0] - b[3:0]: a[3:0] < b[3:0].
  BValue borrow = fb.ULt(fb.BitSlice(a, 0, 4), fb.BitSlice(b, 0, 4));
  BValue sel = fb.Select(borrow, {fb.Subtract(a, b), fb.Subtract(a, b)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  EXPECT_EQ(consequent->GetIntervals(a.node()),
            BitsLTT(a.node(), {Interval::Closed(UBits(0, 5), UBits(8, 5))}));
  EXPECT_EQ(consequent->GetIntervals(b.node()),
            BitsLTT(b.node(), {Interval::Closed(UBits(1, 5), UBits(9, 5))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, SelectOnNotOfHighBitSlice) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue sel = fb.Select(fb.Not(fb.BitSlice(x, 3, 1)), {x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  auto alternate = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kAlternateArm)});
  EXPECT_EQ(consequent->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(0, 4), UBits(7, 4))}));
  EXPECT_EQ(alternate->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(8, 4), UBits(15, 4))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, SelectOnConcatComparison) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue cc = fb.Concat({fb.Literal(UBits(0, 1)), x});
  BValue sel = fb.Select(fb.UGt(cc, fb.Literal(UBits(5, 5))), {x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  auto alternate = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kAlternateArm)});
  EXPECT_EQ(consequent->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(6, 4), UBits(15, 4))}));
  EXPECT_EQ(alternate->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(0, 4), UBits(5, 4))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       SelectOnCorrelatedXorCarryExpression) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  // Equivalent to bit 3 of (x + 3): x[3] ^ (x[2:0] > 4).
  BValue cond = fb.Xor(fb.BitSlice(x, 3, 1),
                       fb.UGt(fb.BitSlice(x, 0, 3), fb.Literal(UBits(4, 3))));
  BValue sel = fb.Select(cond, {x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  auto alternate = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kAlternateArm)});
  EXPECT_EQ(consequent->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(5, 4), UBits(12, 4))}));
  EXPECT_EQ(alternate->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(0, 4), UBits(4, 4)),
                               Interval::Closed(UBits(13, 4), UBits(15, 4))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, SelectOnXorWithConstant) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue cond =
      fb.Xor(fb.UGt(x, fb.Literal(UBits(5, 4))), fb.Literal(UBits(1, 1)));
  BValue sel = fb.Select(cond, {x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  auto alternate = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kAlternateArm)});
  EXPECT_EQ(consequent->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(0, 4), UBits(5, 4))}));
  EXPECT_EQ(alternate->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(6, 4), UBits(15, 4))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest, SelectOnWideXorWithConstant) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue cond = fb.Eq(fb.Xor(x, fb.Literal(UBits(0b0101, 4))),
                      fb.Literal(UBits(0b0110, 4)));
  BValue sel = fb.Select(cond, {x, x});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  auto consequent = engine.SpecializeGivenPredicate(
      {PredicateState(sel.node()->As<Select>(), kConsequentArm)});
  EXPECT_EQ(consequent->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Precise(UBits(0b0011, 4))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       SelectOnArithmeticAndExtendComparisons) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(4));
  BValue y = fb.Param("y", p->GetBitsType(4));
  BValue z = fb.Param("z", p->GetBitsType(4));

  // zero_ext(x, 5) + 3 < 8 iff x in [0, 4].
  BValue sel_add =
      fb.Select(fb.ULt(fb.Add(fb.ZeroExtend(x, 5), fb.Literal(UBits(3, 5))),
                       fb.Literal(UBits(8, 5))),
                {x, x});
  // y - 3 == 5 iff y == 8.
  BValue sel_sub = fb.Select(
      fb.Eq(fb.Subtract(y, fb.Literal(UBits(3, 4))), fb.Literal(UBits(5, 4))),
      {y, y});
  // sign_ext(z, 8) <s 0 iff z in [8, 15].
  BValue sel_sext =
      fb.Select(fb.SLt(fb.SignExtend(z, 8), fb.Literal(UBits(0, 8))), {z, z});
  fb.Tuple({sel_add, sel_sub, sel_sext});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_add.node()->As<Select>(), kConsequentArm)})
                ->GetIntervals(x.node()),
            BitsLTT(x.node(), {Interval::Closed(UBits(0, 4), UBits(4, 4))}));
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_sub.node()->As<Select>(), kConsequentArm)})
                ->GetIntervals(y.node()),
            BitsLTT(y.node(), {Interval::Precise(UBits(8, 4))}));
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_sext.node()->As<Select>(), kConsequentArm)})
                ->GetIntervals(z.node()),
            BitsLTT(z.node(), {Interval::Closed(UBits(8, 4), UBits(15, 4))}));
}

TEST_F(ContextSensitiveRangeQueryEngineTest,
       SelectOnBooleanAndReductionPredicates) {
  auto p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue a = fb.Param("a", p->GetBitsType(4));
  BValue b = fb.Param("b", p->GetBitsType(4));
  BValue c = fb.Param("c", p->GetBitsType(4));
  BValue d = fb.Param("d", p->GetBitsType(4));
  BValue e = fb.Param("e", p->GetBitsType(4));

  BValue sel_or = fb.Select(fb.Or(fb.Eq(a, fb.Literal(UBits(0, 4))),
                                  fb.ULt(a, fb.Literal(UBits(3, 4)))),
                            {a, a});
  BValue sel_nor = fb.Select(fb.Nor(fb.Eq(b, fb.Literal(UBits(0, 4))),
                                    fb.ULt(b, fb.Literal(UBits(3, 4)))),
                             {b, b});
  BValue sel_nand = fb.Select(fb.Nand(fb.UGt(c, fb.Literal(UBits(2, 4))),
                                      fb.ULt(c, fb.Literal(UBits(6, 4)))),
                              {c, c});
  BValue sel_or_red = fb.Select(fb.OrReduce(d), {d, d});
  BValue sel_and_red = fb.Select(fb.AndReduce(e), {e, e});
  fb.Tuple({sel_or, sel_nor, sel_nand, sel_or_red, sel_and_red});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ContextSensitiveRangeQueryEngine engine;
  XLS_ASSERT_OK(engine.Populate(f));

  // Or == 0 -> a >= 3.
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_or.node()->As<Select>(), kAlternateArm)})
                ->GetIntervals(a.node()),
            BitsLTT(a.node(), {Interval::Closed(UBits(3, 4), UBits(15, 4))}));
  // Nor == 1 -> b >= 3.
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_nor.node()->As<Select>(), kConsequentArm)})
                ->GetIntervals(b.node()),
            BitsLTT(b.node(), {Interval::Closed(UBits(3, 4), UBits(15, 4))}));
  // Nand == 0 -> c in [3, 5].
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_nand.node()->As<Select>(), kAlternateArm)})
                ->GetIntervals(c.node()),
            BitsLTT(c.node(), {Interval::Closed(UBits(3, 4), UBits(5, 4))}));
  // OrReduce == 0 -> d == 0.
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_or_red.node()->As<Select>(), kAlternateArm)})
                ->GetIntervals(d.node()),
            BitsLTT(d.node(), {Interval::Precise(UBits(0, 4))}));
  // AndReduce == 1 -> e == 15.
  EXPECT_EQ(engine
                .SpecializeGivenPredicate({PredicateState(
                    sel_and_red.node()->As<Select>(), kConsequentArm)})
                ->GetIntervals(e.node()),
            BitsLTT(e.node(), {Interval::Precise(UBits(15, 4))}));
}

MATCHER_P(TernaryTreeCompatible, base,
          absl::StrCat("Interval set tree overlaps with ", base->ToString())) {
  std::optional<TernaryTreeView> tree = base;
  const std::optional<SharedTernaryTree>& other = arg;
  if (!other || !tree) {
    return true;
  }
  auto bool_ltt = leaf_type_tree::Zip<bool, TernaryVector, TernaryVector>(
      *tree, other->AsView(), [](TernarySpan l, TernarySpan r) -> bool {
        return ternary_ops::IsCompatible(l, r);
      });
  return testing::ExplainMatchResult(testing::Each(testing::IsTrue()),
                                     bool_ltt.elements(), result_listener);
}
MATCHER_P(IntervalTreeCompatible, base,
          absl::StrCat("Interval set tree overlaps with ", base.ToString())) {
  IntervalSetTreeView tree = base;
  const IntervalSetTree& other = arg;
  auto bool_ltt = leaf_type_tree::Zip<bool, IntervalSet, IntervalSet>(
      tree, other.AsView(),
      [](const IntervalSet& l, const IntervalSet& r) -> bool {
        return !IntervalSet::Intersect(l, r).IsEmpty();
      });
  return testing::ExplainMatchResult(testing::Each(testing::IsTrue()),
                                     bool_ltt.elements(), result_listener);
}
void ContextIsBoundedByBaseRange(std::shared_ptr<Package> p) {
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, p->GetTopAsFunction());
  ContextSensitiveRangeQueryEngine ctx;
  XLS_ASSERT_OK(ctx.Populate(f));
  RangeQueryEngine rqe;
  XLS_ASSERT_OK(rqe.Populate(f));
  std::vector<std::pair<PredicateState, std::unique_ptr<QueryEngine>>>
      contextuals;
  for (Node* n : f->nodes()) {
    if (n->Is<Select>()) {
      Select* sel = n->As<Select>();
      for (int64_t arm = 0; arm < sel->cases().size(); ++arm) {
        contextuals.emplace_back(
            PredicateState(sel, arm),
            ctx.SpecializeGivenPredicate({PredicateState(sel, arm)}));
      }
      if (sel->default_value()) {
        contextuals.emplace_back(
            PredicateState(sel, PredicateState::kDefaultArm),
            ctx.SpecializeGivenPredicate(
                {PredicateState(sel, PredicateState::kDefaultArm)}));
      }
    }
    if (n->Is<PrioritySelect>()) {
      PrioritySelect* sel = n->As<PrioritySelect>();
      for (int64_t arm = 0; arm < sel->cases().size(); ++arm) {
        contextuals.emplace_back(
            PredicateState(sel, arm),
            ctx.SpecializeGivenPredicate({PredicateState(sel, arm)}));
      }
      if (sel->default_value()) {
        contextuals.emplace_back(
            PredicateState(sel, PredicateState::kDefaultArm),
            ctx.SpecializeGivenPredicate(
                {PredicateState(sel, PredicateState::kDefaultArm)}));
      }
    }
  }
  for (Node* n : f->nodes()) {
    auto base_intervals = rqe.GetIntervals(n);
    auto interval_view = base_intervals.AsView();
    auto base_tern = rqe.GetTernary(n);
    auto ternary_view =
        base_tern ? std::optional<TernaryTreeView>(base_tern->AsView())
                  : std::nullopt;
    ASSERT_THAT(ctx.GetIntervals(n), IntervalTreeCompatible(interval_view))
        << " for " << n;
    ASSERT_THAT(ctx.GetTernary(n), TernaryTreeCompatible(ternary_view))
        << " for " << n;
    for (const auto& [predicate, contextual] : contextuals) {
      ASSERT_THAT(contextual->GetIntervals(n),
                  IntervalTreeCompatible(interval_view))
          << " for " << n << " with " << predicate;
      ASSERT_THAT(contextual->GetTernary(n),
                  TernaryTreeCompatible(ternary_view))
          << " for " << n << " with " << predicate;
    }
  }
}

FUZZ_TEST(ContextSensitiveRangeQueryEngineFuzzTest, ContextIsBoundedByBaseRange)
    .WithDomains(IrFuzzDomain());

INSTANTIATE_TEST_SUITE_P(Signed, SignedContextSensitiveRangeQueryEngineTest,
                         testing::Values(Signedness::kSigned,
                                         Signedness::kUnsigned),
                         testing::PrintToStringParamName());
INSTANTIATE_TEST_SUITE_P(
    Range, SignedRangeComparisonContextSensitiveRangeQueryEngineTest,
    testing::ConvertGenerator<SignedRangeComparison::Tuple>(testing::Combine(
        testing::Values(Signedness::kSigned, Signedness::kUnsigned),
        testing::Values(AndOrder::kLeftFirst, AndOrder::kRightFirst),
        testing::Values(ComparisonType::kOpen, ComparisonType::kClosed),
        testing::Values(ComparisonOrder::kLiteralFirst,
                        ComparisonOrder::kParamFirst),
        testing::Values(ComparisonType::kOpen, ComparisonType::kClosed),
        testing::Values(ComparisonOrder::kLiteralFirst,
                        ComparisonOrder::kParamFirst))),
    testing::PrintToStringParamName());

}  // namespace
}  // namespace xls
