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

#ifndef XLS_IR_ABSTRACT_EVALUATOR_H_
#define XLS_IR_ABSTRACT_EVALUATOR_H_

#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <queue>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/types/span.h"
#include "xls/common/math_util.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"

namespace xls {

// Options struct which can be overridden using template specialization allowing
// for limited customization of AbstractEvaluator.
template <typename EvaluatorT>
struct AbstractEvaluatorOptions {
  // Is the ITE operation the fundamental operation for this evaluator. If true
  // then the evaluator will implement operations using ITE directly more often.
  // EG Selects will be translated into a binary tree of ITEs rather than or-ing
  // together masked values.
  static constexpr bool kIsITEFundamental = false;
};

// An abstract base class for constructing evaluators which perform common XLS
// operations such as bitwise logical operations, arithmetic operations,
// selects, shifts, etc. "Bit" values in an evaluator can be arbitrarily typed
// enabling logical forms other than boolean logic. An example is ternary logic
// where the primitive type has three possible values: zero, one and unknown.
//
// The derived class provides the primitive type (as a template parameter) and a
// set of fundamental operations (OR, AND, and NOT) on the primitive types as
// well as the one and zero values. The AbstractEvaluator base class provides
// implementations of more complicated operations (for example, select or
// one-hot) as compositions of these fundamental operations.
//
// The AbstractEvaluator uses the curiously recurring template pattern to avoid
// the overhead of virtual functions. Classes should be derived like so:
//
//   class FooEvaluator : public AbstractEvaluator<FooValue, FooEvaluator> {
//     ...
//
// And define non-virtual methods One, Zero, Not, And, and Or.
template <typename ElementT, typename EvaluatorT,
          typename OptionsT = AbstractEvaluatorOptions<EvaluatorT>>
class AbstractEvaluator {
  using ThisType = AbstractEvaluator<ElementT, EvaluatorT>;

 public:
  static constexpr bool kIsITEFundamental = OptionsT::kIsITEFundamental;

  using Evaluator = EvaluatorT;
  using Element = ElementT;
  using Vector = std::vector<Element>;
  using Span = absl::Span<Element const>;
  using SpanOfSpan = absl::Span<Span const>;

  Vector SpanToVec(Span s) { return Vector(s.cbegin(), s.cend()); }

  // Helper to create an unowned view of a set of owned elements. This is needed
  // to call some of the functions taking collections of things.
  std::vector<Span> SpanOfVectorsToVectorOfSpans(absl::Span<Vector const> sv) {
    return std::vector<Span>(sv.begin(), sv.end());
  }

  Element One() const { return static_cast<const EvaluatorT*>(this)->One(); }
  Element Zero() const { return static_cast<const EvaluatorT*>(this)->Zero(); }
  Element Not(const Element& input) const {
    return static_cast<const EvaluatorT*>(this)->Not(input);
  }
  Element And(const Element& a, const Element& b) const {
    return static_cast<const EvaluatorT*>(this)->And(a, b);
  }
  Element Or(const Element& a, const Element& b) const {
    return static_cast<const EvaluatorT*>(this)->Or(a, b);
  }

  // If operation. Consequent if 'sel' is true, alt if 'sel' is false.
  Element If(Element sel, Element consequent, Element alternate) const {
    return static_cast<const EvaluatorT*>(this)->If(sel, consequent, alternate);
  }

  // If operation applied to each bit of the consequent and alternate.
  Vector IfBits(Element sel, Span consequent, Span alternate) {
    Vector result;
    CHECK_EQ(consequent.size(), alternate.size());
    result.reserve(consequent.size());
    for (int64_t i = 0; i < consequent.size(); ++i) {
      result.push_back(If(sel, consequent[i], alternate[i]));
    }
    return result;
  }

  Element Xor(const Element& a, const Element& b) const {
    return If(a, Not(b), b);
  }
  Element Xnor(const Element& a, const Element& b) const {
    return If(a, b, Not(b));
  }

  Element Implies(const Element& a, const Element& b) const {
    return If(a, b, One());
  }

  struct AdderResult {
    Element sum;
    Element carry;
  };
  AdderResult HalfAdder(const Element& a, const Element& b) const {
    Element carry = And(a, b);
    Element sum = Xor(a, b);
    return {sum, carry};
  }
  AdderResult FullAdder(const Element& a, const Element& b,
                        const Element& carry_in) const {
    AdderResult first_result = HalfAdder(a, b);
    AdderResult second_result = HalfAdder(first_result.sum, carry_in);
    return {second_result.sum, Or(first_result.carry, second_result.carry)};
  }

  struct SubtractorResult {
    Element diff;
    Element borrow;
  };
  SubtractorResult HalfSubtractor(const Element& a, const Element& b) {
    Element diff = Xor(a, b);
    return {
        .diff = diff,
        .borrow = And(diff, b),
    };
  }
  SubtractorResult FullSubtractor(const Element& a, const Element& b,
                                  const Element& borrow_in) {
    Element not_a = Not(a);
    return {
        .diff = XorReduce({a, b, borrow_in}).front(),
        .borrow =
            OrReduce({And(not_a, borrow_in), And(not_a, b), And(b, borrow_in)})
                .front(),
    };
  }

  // Returns the given bits value as a Vector type.
  Vector BitsToVector(const Bits& bits) const {
    Vector result(bits.bit_count());
    for (int64_t i = 0; i < bits.bit_count(); ++i) {
      result[i] = bits.Get(i) ? One() : Zero();
    }
    return result;
  }

  Vector BitwiseNot(const Span& input) {
    Vector result(input.size());
    for (int64_t i = 0; i < input.size(); ++i) {
      result[i] = Not(input[i]);
    }
    return result;
  }

  // Bitwise n-ary logical operations.
  Vector BitwiseAnd(SpanOfSpan inputs) const {
    return NaryOp(
        inputs, [&](const Element& a, const Element& b) { return And(a, b); });
  }
  Vector BitwiseOr(SpanOfSpan inputs) const {
    return NaryOp(inputs,
                  [&](const Element& a, const Element& b) { return Or(a, b); });
  }
  Vector BitwiseXor(SpanOfSpan inputs) const {
    return NaryOp(
        inputs, [&](const Element& a, const Element& b) { return Xor(a, b); });
  }

  // Overloads of bitwise operations for two operands.
  Vector BitwiseAnd(Span a, Span b) const { return BitwiseAnd({a, b}); }
  Vector BitwiseOr(Span a, Span b) const { return BitwiseOr({a, b}); }
  Vector BitwiseXor(Span a, Span b) const { return BitwiseXor({a, b}); }

  Vector Gate(const Element& a, const Span& b) {
    if (b.empty()) {
      return {};
    }
    return BitwiseAnd(SignExtend({a}, b.size()), b);
  }

  Vector BitSlice(Span input, int64_t start, int64_t width) {
    CHECK_GE(start, 0);
    CHECK_LE(start + width, input.size());
    CHECK_GE(width, 0);
    Vector result(width);
    for (int64_t i = 0; i < width; ++i) {
      result[i] = input[start + i];
    }
    return result;
  }

  Vector Concat(SpanOfSpan inputs) {
    Vector result;
    for (int64_t i = static_cast<int64_t>(inputs.size()) - 1; i >= 0; --i) {
      result.insert(result.end(), inputs[i].begin(), inputs[i].end());
    }
    return result;
  }

  Element Equals(Span a, Span b) const {
    return Not(OrReduce(BitwiseXor(a, b)).front());
  }

  Element SLessThan(Span a, Span b) {
    CHECK_EQ(a.size(), b.size());
    if (a.empty()) {
      return Zero();
    }
    Element same_sign = Xnor(a.back(), b.back());
    if (a.size() == 1) {
      // If 1 bit then slessthen if not the same sign and a is negative.
      return If(same_sign, Zero(), a.back());
    }
    // Same sign means that the comparison is unsigned otherwise less then if
    // 'a' is negative.
    auto a_non_sign = a.subspan(0, a.size() - 1);
    auto b_non_sign = b.subspan(0, b.size() - 1);
    return If(same_sign,
              // NB Since they have the same sign the sign bit is equal so we
              // can remove it from the comparison.
              /*consequent=*/ULessThan(a_non_sign, b_non_sign),
              // Different signs so the < is true if 'a' is negative.
              /*alternate=*/a.back());
  }

  Element ULessThan(Span a, Span b) const {
    CHECK_EQ(a.size(), b.size());
    Element result = Zero();
    Element upper_bits_lte = One();
    for (int64_t i = static_cast<int64_t>(a.size()) - 1; i >= 0; --i) {
      result = Or(result, And(upper_bits_lte, And(Not(a[i]), b[i])));
      upper_bits_lte = And(upper_bits_lte, Or(Not(a[i]), b[i]));
    }
    return result;
  }
  Element ULessThanOrEqual(Span a, Span b) const {
    return Not(ULessThan(b, a));
  }
  Element UGreaterThan(Span a, Span b) const { return ULessThan(b, a); }
  Element UGreaterThanOrEqual(Span a, Span b) const {
    return Not(ULessThan(a, b));
  }

  Vector OneHotSelect(Span selector, SpanOfSpan cases,
                      bool selector_can_be_zero) {
    return OneHotSelectInternal(selector, cases, selector_can_be_zero);
  }

  Vector PrioritySelect(Span selector, SpanOfSpan cases,
                        bool selector_can_be_zero, Span default_value) {
    return PrioritySelectInternal(selector, cases, selector_can_be_zero,
                                  default_value);
  }

  Vector Select(Span selector, SpanOfSpan cases,
                std::optional<const Span> default_value = std::nullopt) {
    return SelectInternal(selector, cases, default_value);
  }

  // Performs an operation equivalent to the XLS IR Op::kOneHot
  // operation. OneHotMsbToLsb uses priority LsbOrMsb::kLsb, OneHotMsbToLsb uses
  // priority LsbOrMsb::kMsb
  Vector OneHotMsbToLsb(Span input) {
    Element all_zero = One();
    Element any_one = Zero();
    Vector result;
    for (int64_t i = static_cast<int64_t>(input.size()) - 1; i >= 0; --i) {
      result.push_back(And(all_zero, input[i]));
      all_zero = And(all_zero, Not(input[i]));
      any_one = Or(any_one, input[i]);
    }
    std::reverse(result.begin(), result.end());
    result.push_back(all_zero);
    return result;
  }
  Vector OneHotLsbToMsb(Span input) {
    Element all_zero = One();
    Element any_one = Zero();
    Vector result;
    for (int64_t i = 0; i < input.size(); ++i) {
      result.push_back(And(all_zero, input[i]));
      all_zero = And(all_zero, Not(input[i]));
      any_one = Or(any_one, input[i]);
    }
    result.push_back(all_zero);
    return result;
  }

  // Shifting by more than the width of the input results in all zeros for
  // logical shifts, and all sign bit for arithmetic shifts. Input and amount
  // need not be the same width.
  Vector ShiftRightLogical(Span input, Span amount) {
    return Shift(input, amount, /*right=*/true, /*arithmetic=*/false);
  }
  Vector ShiftRightArith(Span input, Span amount) {
    return Shift(input, amount, /*right=*/true, /*arithmetic=*/true);
  }
  Vector ShiftLeftLogical(Span input, Span amount) {
    return Shift(input, amount, /*right=*/false, /*arithmetic=*/false);
  }

  Vector DynamicBitSlice(Span input, Span start, int64_t width) {
    return DynamicBitSliceInternal(input, start, width);
  }

  Vector BitSliceUpdate(Span input, int64_t start, Span value) {
    if (start > input.size()) {
      return Vector(input.begin(), input.end());
    }
    int64_t remaining = start + value.size() > input.size()
                            ? (input.size() - start)
                            : value.size();
    Vector result(input.begin(), input.end());
    absl::c_copy(value.subspan(0, remaining), result.begin() + start);
    return result;
  }

  template <typename = void>
    requires(!kIsITEFundamental)
  Vector BitSliceUpdate(Span input, Span start, Span value) {
    // Create a mask which masks on the 'input' bits which are *not* updated. It
    // should look like:
    //
    //   11111100000000000000000011111111111
    //   <--------- width(input) ---------->
    //         <- width(value) -><- start ->
    //
    // This can by creating by starting with a constant mask (start_ones below)
    // that looks like:
    //
    //   00000000000000000111111111111111111
    //   <--------- width(input) ---------->
    //                    <- width(value) ->
    //
    // Then left shifting it the dynamic amount 'start' and bit-wise inverting
    // it.
    int64_t num_ones = std::min(input.size(), value.size());
    Bits start_ones =
        bits_ops::ZeroExtend(Bits::AllOnes(num_ones), input.size());
    Vector mask = BitwiseNot(ShiftLeftLogical(BitsToVector(start_ones), start));

    // Adjust 'value' to the same width as 'input' either by truncation or
    // zero-extension.
    Vector adjusted_value = value.size() >= input.size()
                                ? BitSlice(value, 0, input.size())
                                : ZeroExtend(value, input.size());
    return BitwiseOr(BitwiseAnd(mask, input),
                     ShiftLeftLogical(adjusted_value, start));
  }

  // If ITE is fundamental then we can create a simpler implementation by just
  // doing a select of all the possibilities.
  template <typename = void>
    requires(kIsITEFundamental)
  Vector BitSliceUpdate(Span input, Span start, Span value) {
    // ```
    // (select start
    //         (value[0] value[1] ... value[n] input[n] ... )
    //         (input[0] value[0] value[1] ... value[n] input[n+1] ... )
    //         (input[0] input[1] value[0] ... value[n] input[n+2] ... )
    //         ...
    //         (input[0] ... input[m-2] value[0] value[1] )
    //         (input[0] ... input[m - 1] value[0]))
    // ```
    value =
        value.size() > input.size() ? value.subspan(0, input.size()) : value;
    std::vector<Vector> cases;
    cases.reserve(input.size());
    for (int i = 0; i < input.size(); ++i) {
      cases.push_back(Vector(input.begin(), input.end()));
      absl::c_copy_n(value, std::min(value.size(), input.size() - i),
                     cases.back().begin() + i);
    }
    return SelectInternal(start, cases, /*default_value=*/input);
  }

  // Binary encode and decode operations.
  Vector Decode(Span input, int64_t result_width) {
    // To improve the density of BDD representations and generally simplify
    // things we pro actively check high bits which are out of range.
    //
    // How many bits of the input don't just force the result to 0.
    int64_t used_bits =
        Bits::MinBitCountUnsigned(std::bit_cast<uint64_t>(result_width)) + 1;
    if (used_bits < input.size()) {
      return IfBits(OrReduce(input.subspan(used_bits)).back(),
                    Vector(result_width, Zero()),
                    Decode(input.subspan(0, used_bits), result_width));
    }
    // Maybe cut down on the size of everything.
    if (input.size() < 64 && (uint64_t{1} << input.size()) < result_width) {
      // The input can never be large enough to force all the result bits to 1.
      // Just calculate the result for a small enough result_width and resize.
      return ZeroExtend(Decode(input, 1 << input.size()), result_width);
    }
    // Every bit is meaningful.
    Vector result(result_width);
    for (int64_t i = 0; i < result_width; ++i) {
      result[i] = Equals(input, BitsToVector(UBits(i, input.size())));
    }
    return result;
  }

  Vector Encode(Span input) {
    int64_t result_width = CeilOfLog2(input.size());
    Vector result(result_width, Zero());
    for (int64_t i = 0; i < input.size(); ++i) {
      for (int64_t j = 0; j < result_width; ++j) {
        if ((i >> j) & 1) {
          result[j] = Or(result[j], input[i]);
        }
      }
    }
    return result;
  }

  Vector ZeroExtend(Span input, int64_t new_width) {
    CHECK_GE(new_width, input.size());
    return Concat({Vector(new_width - input.size(), Zero()), input});
  }

  // A zero-width input has no sign bit and represents 0, so it extends with
  // zeros (matching `bits_ops::SignExtend`).
  Vector SignExtend(Span input, int64_t new_width) {
    CHECK_GE(new_width, input.size());
    if (input.empty()) {
      return Vector(new_width, Zero());
    }
    return Concat({Vector(new_width - input.size(), input.back()), input});
  }

  // Reduction ops.
  Vector AndReduce(Span a) const {
    return Vector{
        ReduceOp([&](Element a, Element b) { return And(a, b); }, a, One())};
  }

  Vector OrReduce(Span a) const {
    return Vector{
        ReduceOp([&](Element a, Element b) { return Or(a, b); }, a, Zero())};
  }

  Vector XorReduce(Span a) const {
    return Vector{
        ReduceOp([&](Element a, Element b) { return Xor(a, b); }, a, Zero())};
  }

  // Result which includes if an overflow/underflow occurs
  struct OverflowResult {
    Element overflow;
    Vector result;
  };
  OverflowResult AddWithCarry(Span a, Span b) {
    Vector result(a.size());
    Element carry = Zero();
    for (int i = 0; i < a.size(); i++) {
      AdderResult r = FullAdder(a[i], b[i], carry);
      result[i] = r.sum;
      carry = r.carry;
    }
    return {.overflow = carry, .result = std::move(result)};
  }
  Vector Add(Span a, Span b) { return std::move(AddWithCarry(a, b).result); }

  OverflowResult AddWithSignedOverflow(Span a, Span b) {
    CHECK_EQ(a.size(), b.size());
    if (a.empty()) {
      return {.overflow = Zero(), .result = {}};
    }
    OverflowResult res = AddWithCarry(a, b);
    // Overflow has occurred if sign changes but the sign of the inputs are the
    // same sign. Otherwise overflow can't happen due to 2s complement domain.
    Element overflow = And(Equals({a.back()}, {b.back()}),
                           Not(Equals({res.result.back()}, {a.back()})));
    return {.overflow = overflow, .result = std::move(res.result)};
  }

  OverflowResult SubWithUnsignedUnderflow(Span a, Span b) {
    Vector result(a.size());
    Element borrow = Zero();
    for (int i = 0; i < a.size(); i++) {
      SubtractorResult r = FullSubtractor(a[i], b[i], borrow);
      result[i] = r.diff;
      borrow = r.borrow;
    }
    return {.overflow = borrow, .result = std::move(result)};
  }

  Vector Sub(Span a, Span b) {
    return std::move(SubWithUnsignedUnderflow(a, b).result);
  }

  OverflowResult SubWithSignedUnderflow(Span a, Span b) {
    CHECK_EQ(a.size(), b.size());
    if (a.empty()) {
      return {.overflow = Zero(), .result = {}};
    }
    OverflowResult sub = SubWithUnsignedUnderflow(a, b);
    // 0 - int_min is an underflow so we need to check it separately. NB That
    // all positive non-zero RHS values end up with the sign being wrong except
    // for the RHS == 0 case.
    Element is_int_min =
        And(b.back(), Not(OrReduce(b.subspan(0, b.size() - 1)).back()));
    Element underflow = And(
        // Neg-neg and pos-pos can't underflow due to the 2s complement domain.
        Not(Equals({a.back()}, {b.back()})),
        // Pos - neg and Neg - pos underflow if the sign of the result matches
        // the sign of b or b is int_min (in which case we could have a double
        // underflow).
        Or(Equals({sub.result.back()}, {b.back()}), is_int_min));
    return {.overflow = std::move(underflow), .result = std::move(sub.result)};
  }

  Vector Neg(Span x) {
    if (x.empty()) {
      return SpanToVec(x);
    }
    return Sub(Vector(x.size(), Zero()), x);
  }

  Vector Abs(Span x) {
    if (x.empty()) {
      return {};
    }
    return IfBits(x.back(), Neg(x), x);
  }

  // Signed multiplication of two Vectors.
  // Returns a Vector of a.size() + b.size().
  // Note: This is an inefficient implementation, but is adequate for immediate
  // needs. Algorithm is listed as "No Thinking Method" on
  // http://pages.cs.wisc.edu/~david/courses/cs354/beyond354/int.mult.html
  // (by Karen Miller).
  // This will be optimized in the future.
  Vector SMul(Span a, Span b) {
    if (a.empty() || b.empty()) {
      return Vector(a.size() + b.size(), Zero());
    }
    int max = std::max(a.size(), b.size());
    Vector temp_a = SignExtend(a, max * 2);
    Vector temp_b = SignExtend(b, max * 2);
    Vector result = UMul(temp_a, temp_b);
    return BitSlice(result, 0, a.size() + b.size());
  }

  OverflowResult SMulWithOverflow(Span a, Span b, int64_t output_width) {
    CHECK_GE(output_width, 0);
    if (a.empty() || b.empty()) {
      return {.overflow = Zero(), .result = Vector(output_width, Zero())};
    }
    if (output_width == 0) {
      return {.overflow = And(OrReduce(a).back(), OrReduce(b).back()),
              .result = {}};
    }
    Vector mul = SMul(a, b);
    if (output_width >= a.size() + b.size()) {
      Element sign = mul.back();
      mul.resize(output_width, sign);
      return {.overflow = Zero(), .result = std::move(mul)};
    }
    Element any_zero = Or(Not(OrReduce(a).back()), Not(OrReduce(b).back()));
    // Negative if its not a multiply by zero and the signs of the two arguments
    // are not the same otherwise positive.
    Element expected_sign = And(Not(any_zero), Xor(a.back(), b.back()));
    // If the truncated bits and the sign bit are just sign-extend they will all
    // be true if expect_negative and false otherwise.
    Vector high_bits_expected(1 + a.size() + b.size() - output_width,
                              expected_sign);
    Element overflow =
        Not(Equals(high_bits_expected, Span(mul).subspan(output_width - 1)));
    // Truncate to the appropriate width.
    mul.resize(output_width);
    return {.overflow = overflow, .result = std::move(mul)};
  }

  // Unsigned multiplication of two Vectors.
  // Returns a Vector of a.size() + b.size().
  //
  // Implements a Dadda multiplier:
  // https://en.wikipedia.org/wiki/Dadda_multiplier
  Vector UMul(Span a, Span b) {
    std::vector<std::queue<Element>> partial_products(a.size() + b.size());
    for (int64_t i = 0; i < a.size(); ++i) {
      for (int64_t j = 0; j < b.size(); ++j) {
        partial_products[i + j].push(And(a[i], b[j]));
      }
    }
    // We reduce each column of partial products by stages, until all columns
    // have height <= 2. Our stages use a sequence of maximum heights d_n,
    // where d_1 = 2, and d_{j+1} = floor(1.5*d_j); the first pass starts with
    // the largest d_n such that `max_height < max(a.size(), b.size())`.
    int64_t max_height = 2;
    while (max_height < std::max(a.size(), b.size())) {
      max_height = FloorOfRatio<int64_t>(3 * max_height, 2);
    }

    while (max_height > 2) {
      max_height = CeilOfRatio<int64_t>(2 * max_height, 3);

      for (int64_t col = 0; col < partial_products.size(); ++col) {
        std::queue<Element>& column = partial_products[col];
        if (column.size() <= max_height) {
          continue;
        }
        // The last column should never need reduction.
        CHECK_LT(col + 1, partial_products.size());

        std::queue<Element>& next_column = partial_products[col + 1];
        while (column.size() > max_height + 1) {
          // By the while condition, the column should have at least 3 elements.
          // (Actually, it should have at least 4, but we only need 3.)
          CHECK_GE(column.size(), 3);

          // Use a full adder to combine the next 3 elements, outputting a sum
          // with a carry into the next column.
          Element a = column.front();
          column.pop();
          Element b = column.front();
          column.pop();
          Element c = column.front();
          column.pop();

          AdderResult r = FullAdder(a, b, c);
          column.push(r.sum);
          next_column.push(r.carry);
        }
        if (column.size() > max_height) {
          // By this condition, the column should have at least 2 elements.
          // (Actually, it should have at least 3, but we only need 2.)
          CHECK_GE(column.size(), 2);

          // Use a half-adder to combine the next 2 elements, outputting a sum
          // with a carry into the next column.
          Element a = column.front();
          column.pop();
          Element b = column.front();
          column.pop();

          AdderResult r = HalfAdder(a, b);
          column.push(r.sum);
          next_column.push(r.carry);
        }
      }
    }
    // All columns should now be reduced to height at most 2.
    // Implement a ripple-carry adder to reduce to height 1.
    Vector result(a.size() + b.size(), Zero());
    for (int64_t i = 0; i < result.size(); ++i) {
      std::queue<Element>& column = partial_products[i];

      // All columns should start with height <= 2, and end up <= 3 if they
      // receive a carry.
      CHECK_LE(column.size(), 3);

      // Reduce this column to a single entry, pushing any carry forward.
      switch (column.size()) {
        case 0:
          column.push(Zero());
          break;
        case 1:
          break;
        case 2: {
          // Combine all elements with a half-adder, and push the carry forward.
          Element a = column.front();
          column.pop();
          Element b = column.front();
          column.pop();
          CHECK(column.empty());

          AdderResult r = HalfAdder(a, b);
          column.push(r.sum);
          partial_products[i + 1].push(r.carry);
          break;
        }
        case 3: {
          // Combine all elements with a full adder, and push the carry forward.
          Element a = column.front();
          column.pop();
          Element b = column.front();
          column.pop();
          Element c = column.front();
          column.pop();
          CHECK(column.empty());

          AdderResult r = FullAdder(a, b, c);
          column.push(r.sum);
          partial_products[i + 1].push(r.carry);
          break;
        }
      }

      CHECK_EQ(column.size(), 1);
      result[i] = column.front();
    }
    return result;
  }

  OverflowResult UMulWithOverflow(Span a, Span b, int64_t output_width) {
    Vector mul = UMul(a, b);
    if (output_width >= a.size() + b.size()) {
      mul.resize(output_width, Zero());
      return {.overflow = Zero(), .result = std::move(mul)};
    }
    Element overflow = OrReduce(Span(mul).subspan(output_width)).back();
    // Truncate to the appropriate width.
    mul.resize(output_width);
    return {.overflow = overflow, .result = std::move(mul)};
  }

  struct DivisionResult {
    Vector quotient;
    Vector remainder;
  };

  // Unsigned division of two Vectors.
  // Returns a quotient Vector of n.size(), and a remainder Vector of d.size().
  //
  // Implements long division.
  DivisionResult UDivMod(Span n, Span d) {
    Element nonzero_divisor = OrReduce(d).front();
    Vector divisor = ZeroExtend(d, d.size() + 1);
    Vector neg_divisor = Neg(divisor);

    Vector q(n.size(), Zero());
    Vector r(d.size(), Zero());
    for (int64_t i = static_cast<int64_t>(q.size()) - 1; i >= 0; --i) {
      // Shift the next bit of n into r.
      r.insert(r.begin(), n[i]);
      // Now: r.size() == d.size() + 1 == divisor.size().

      // If r >= divisor, then subtract divisor from r and set q[i] := 1.
      // Otherwise, set q[i] := 0.
      q[i] = Not(ULessThan(r, divisor));
      r = IfBits(q[i], Add(r, neg_divisor), r);

      // Remove the MSB of r; guaranteed to be 0 because r < d.
      // Ensures r.size() == d.size().
      r.erase(r.end() - 1);
    }
    // If dividing by zero, return all 1s for q and all 0s for r.
    q = IfBits(nonzero_divisor, q, Vector(q.size(), One()));
    r = IfBits(nonzero_divisor, r, Vector(r.size(), Zero()));
    return {.quotient = q, .remainder = r};
  }
  Vector UDiv(Span n, Span d) { return UDivMod(n, d).quotient; }
  Vector UMod(Span n, Span d) { return UDivMod(n, d).remainder; }

  // Signed division of two Vectors.
  // Returns a quotient Vector of n.size(), and a remainder Vector of d.size().
  //
  // Convention: remainder has the same sign as n.
  DivisionResult SDivMod(Span n, Span d) {
    Element nonzero_divisor = OrReduce(d).back();
    Element n_negative = n.empty() ? Zero() : n.back();
    Element d_negative = d.empty() ? Zero() : d.back();
    DivisionResult result = UDivMod(Abs(n), Abs(d));
    result.remainder =
        IfBits(n_negative, Neg(result.remainder), result.remainder);
    result.quotient = IfBits(Xor(n_negative, d_negative), Neg(result.quotient),
                             result.quotient);
    // If dividing by zero and n is negative, return largest negative value;
    // otherwise, return largest positive value.
    Vector largest_positive = Vector(result.quotient.size(), One());
    Vector largest_negative = Vector(result.quotient.size(), Zero());
    if (result.quotient.size() > 0) {
      largest_positive.back() = Zero();
      largest_negative.back() = One();
    }
    result.quotient =
        Select({n_negative, nonzero_divisor},
               {largest_positive, largest_negative}, result.quotient);
    return result;
  }
  Vector SDiv(Span n, Span d) { return SDivMod(n, d).quotient; }
  Vector SMod(Span n, Span d) { return SDivMod(n, d).remainder; }

 private:
  template <typename = void>
    requires(!kIsITEFundamental)
  Vector DynamicBitSliceInternal(Span input, Span start, int64_t width) {
    return BitSlice(ShiftRightLogical(input, start), /*start=*/0, width);
  }

  template <typename = void>
    requires(kIsITEFundamental)
  Vector DynamicBitSliceInternal(Span input, Span start, int64_t width) {
    Vector ext = ZeroExtend(input, input.size() + width);
    std::vector<Span> cases;
    cases.reserve(input.size());
    for (int i = 0; i < input.size(); ++i) {
      cases.push_back(absl::MakeConstSpan(ext).subspan(i, width));
    }
    return SelectInternal(start, cases, Vector(width, Zero()));
  }

  // An implementation of OneHotSelect which takes a span of spans of Elements
  // rather than a span of Vectors. This enables the cases to be overlapping
  // spans of the same underlying vector as is used in the shift implementation.
  Vector OneHotSelectInternal(Span selector,
                              absl::Span<const absl::Span<const Element>> cases,
                              bool selector_can_be_zero) {
    CHECK_EQ(selector.size(), cases.size());
    CHECK_GT(selector.size(), 0);
    int64_t width = cases.front().size();
    Vector result(width, Zero());
    for (int64_t i = 0; i < selector.size(); ++i) {
      for (int64_t j = 0; j < width; ++j) {
        result[j] = Or(result[j], And(cases[i][j], selector[i]));
      }
    }
    if (!selector_can_be_zero) {
      // If the selector cannot be zero, then a bit of the output can only be
      // zero if one of the respective bits of one of the cases is zero.
      // Construct such a mask and or it with the result.
      Vector and_reduction(width, One());
      for (int64_t i = 0; i < selector.size(); ++i) {
        if (selector[i] != Zero()) {
          for (int64_t j = 0; j < width; ++j) {
            and_reduction[j] = And(and_reduction[j], cases[i][j]);
          }
        }
      }
      result = BitwiseOr(and_reduction, result);
    }
    return result;
  }

  template <typename SpanOfSpanLike>
    requires(!kIsITEFundamental)
  Vector SelectInternal(
      Span selector, SpanOfSpanLike cases_vec,
      std::optional<const Span> default_value = std::nullopt) {
    // Turn the binary selector into a one-hot selector.
    auto cases = absl::MakeConstSpan(cases_vec);
    if (cases.empty()) {
      CHECK(default_value.has_value())
          << "Selector has no default value and no cases";
      return SpanToVec(*default_value);
    }
    Vector one_hot_selector;
    int64_t max_cases = 0;
    for (int64_t i = 0; i < cases.size(); ++i) {
      if (Bits::MinBitCountUnsigned(i) > selector.size()) {
        break;
      }
      one_hot_selector.push_back(
          Equals(selector, BitsToVector(UBits(i, selector.size()))));
      max_cases++;
    }
    // Unreachable cases.
    if (cases.size() > max_cases) {
      default_value = std::nullopt;
      cases = cases.subspan(0, max_cases);
    }
    if (default_value.has_value()) {
      // Copy the cases span as we need to append to it.
      std::vector<Span> ohs_cases(cases.begin(), cases.end());
      one_hot_selector.push_back(
          ULessThan(BitsToVector(UBits(cases_vec.size() - 1, selector.size())),
                    selector));
      ohs_cases.push_back(*default_value);
      return OneHotSelectInternal(one_hot_selector, ohs_cases,
                                  /*selector_can_be_zero=*/false);
    } else {
      return OneHotSelectInternal(one_hot_selector, cases,
                                  /*selector_can_be_zero=*/false);
    }
  }

  template <typename SpanOfSpanLike>
    requires(kIsITEFundamental)
  Vector SelectInternal(
      Span selector, SpanOfSpanLike cases_spanlike,
      std::optional<const Span> default_value = std::nullopt) {
    auto cases = absl::MakeConstSpan(cases_spanlike);
    if (cases.empty()) {
      CHECK(default_value.has_value())
          << "Selector has no default value and no cases";
      return SpanToVec(*default_value);
    }
    if (selector.empty()) {
      return SpanToVec(cases.front());
    }
    int64_t case_bits = Bits::MinBitCountUnsigned(
        cases.size() - (default_value.has_value() ? 0 : 1));
    int64_t selector_bits = selector.size();
    if (selector_bits > case_bits) {
      Element high_bit_set = OrReduce(selector.subspan(case_bits)).front();
      selector = selector.subspan(0, case_bits);
      CHECK(default_value.has_value())
          << "Selector has no default value and selector width > required for "
             "number of cases";
      return IfBits(high_bit_set, *default_value,
                    SelectInternal(selector, cases, default_value));
    } else if (case_bits > selector_bits) {
      cases = cases.subspan(0, size_t{1} << selector_bits);
      default_value = std::nullopt;
    }
    if (selector_bits == 1) {
      CHECK(cases.size() >= 2 || default_value.has_value())
          << "Selector has no default value and not enough cases ("
          << cases.size() << ") for selector width (" << selector_bits << ")";
      return IfBits(selector[0], cases.size() >= 2 ? cases[1] : *default_value,
                    cases.front());
    }
    Element msb = selector.back();
    Span tail = selector.subspan(0, selector.size() - 1);
    return IfBits(
        msb,
        SelectInternal(tail, cases.subspan(size_t{1} << tail.size()),
                       default_value),
        // NB default is nullopt b/c selector_bits <= case_bits which
        // means that the default value is not observable.
        SelectInternal(tail, cases.subspan(0, size_t{1} << tail.size()),
                       std::nullopt));
  }

  // An implementation of PrioritySelect which takes a span of spans of Elements
  // rather than a span of Vectors. This enables the cases to be overlapping
  // spans of the same underlying vector as is used in the shift implementation.
  Vector PrioritySelectInternal(
      Span selector, absl::Span<const absl::Span<const Element>> cases,
      bool selector_can_be_zero, Span default_value) {
    CHECK_EQ(selector.size(), cases.size());
    if (selector.empty()) {
      // No actual cases. Strange but valid.
      return SpanToVec(default_value);
    }
    int64_t width = default_value.size();
    for (absl::Span<const Element> case_span : cases) {
      CHECK_EQ(case_span.size(), width);
    }
    if (!selector_can_be_zero) {
      CHECK(!cases.empty());
      default_value = cases.back();
      selector.remove_suffix(1);
      cases.remove_suffix(1);
    }
    Vector result(default_value.begin(), default_value.end());
    for (int64_t i = static_cast<int64_t>(selector.size()) - 1; i >= 0; --i) {
      result = IfBits(selector[i], /*consequent=*/cases[i],
                      /*alternate=*/result);
    }
    return result;
  }

  // Performs an N-ary logical operation on the given inputs. The operation is
  // defined by the given function.
  template <typename SpanOfSpanLike>
  Vector NaryOp(
      SpanOfSpanLike inputs,
      absl::FunctionRef<Element(const Element&, const Element&)> f) const {
    CHECK_GT(inputs.size(), 0);
    if constexpr (kIsITEFundamental) {
      // BDD construction is sensitive to the shape of intermediate results.
      // Match ReduceOp's balanced reduction for associative bitwise operations
      // so that an avoidable left-associated intermediate does not saturate
      // the BDD path budget.
      auto reduce = [&](auto&& self, int64_t begin, int64_t end,
                        int64_t bit_index) -> Element {
        if (end - begin == 1) {
          return inputs[begin][bit_index];
        }
        int64_t mid = begin + (end - begin) / 2;
        return f(self(self, begin, mid, bit_index),
                 self(self, mid, end, bit_index));
      };
      Vector result;
      result.reserve(inputs.front().size());
      for (int64_t bit_index = 0; bit_index < inputs.front().size();
           ++bit_index) {
        result.push_back(reduce(reduce, 0, inputs.size(), bit_index));
      }
      return result;
    }

    Vector result(inputs.front().begin(), inputs.front().end());
    for (int64_t i = 1; i < inputs.size(); ++i) {
      for (int64_t j = 0; j < result.size(); ++j) {
        result[j] = f(result[j], inputs[i][j]);
      }
    }
    return result;
  }

  // Returns the result of shifting 'input' by' amount. If 'right' is true, then
  // a right-shift is performed. If 'arithmetic' is true, the shift is
  // arithmetic otherwise it is logical.
  Vector Shift(Span input, Span amount, bool right, bool arithmetic) {
    // Short-circuit zero-length shifts.
    if (input.empty()) {
      return {};
    }
    int64_t case_cnt = input.size() + 1;

    // Create a span for each case in the select. Each span corresponds
    // to the input vector shifted by a particular amount. Because of this
    // special structure of the spans, they may be represented a spans (slices)
    // of the same underlying vector. This is much faster than creating a
    // separate vector (and allocation) for each case.
    //
    // First create an extended version of the input vector where additional
    // bits are added to the beginning or end of the vector. These
    // additional bits ensure that any shift amount corresponds to a particular
    // slice of the extended vector.
    //
    // In the comments below, the input vector is assumed to have the value
    // 'abcd' where 'a' through 'd' are the various bit values and 'd' is at
    // index 0.
    Vector extended;
    extended.reserve(input.size() + case_cnt - 1);
    std::vector<absl::Span<const Element>> cases;
    cases.reserve(case_cnt);
    if (right) {
      // Shifting right.
      //
      // The 'extended' vector and the corresponding slices forming the various
      // cases are below.
      //
      // Arithmetic shift right ('a' is the sign bit):
      //
      //                 index
      //                7......0
      //  extended   =  aaaaabcd
      //    cases[0] =      abcd  // shra abcd, 0
      //    cases[1] =     aabc   // shra abcd, 1
      //    cases[2] =    aaab    //  ...
      //    cases[3] =   aaaa
      //    cases[4] =  aaaa
      //
      // Logical shift right:
      //
      //  extended   = 0000abcd
      //    cases[0] =     abcd   // shrl abcd, 0
      //    cases[1] =    0abc    // shrl abcd, 1
      //    cases[2] =   00ab     //  ...
      //    cases[3] =  000a
      //    cases[4] = 0000
      extended.insert(extended.begin(), input.begin(), input.end());
      for (int64_t i = 0; i < case_cnt - 1; ++i) {
        extended.push_back(arithmetic ? input.back() : Zero());
      }
      for (int64_t i = 0; i < case_cnt; ++i) {
        cases.push_back(absl::MakeConstSpan(&extended[i], input.size()));
      }
    } else {
      // Logical shift left:
      //
      //                 index
      //               7......0
      //  extended   = abcd0000
      //    cases[0] = abcd       // shll abcd, 0
      //    cases[1] =  bcd0      // shll abcd, 1
      //    cases[2] =   cd00     // ...
      //    cases[3] =    c000
      //    cases[4] =     0000
      for (int64_t i = 0; i < case_cnt - 1; ++i) {
        extended.push_back(Zero());
      }
      for (int64_t i = 0; i < input.size(); ++i) {
        extended.push_back(input[i]);
      }
      for (int64_t i = 0; i < case_cnt; ++i) {
        cases.push_back(
            absl::MakeConstSpan(&extended[case_cnt - 1 - i], input.size()));
      }
    }
    return SelectInternal(
        amount, absl::MakeConstSpan(cases).subspan(0, cases.size() - 1),
        cases.back());
  }

  template <typename Op>
    requires(!kIsITEFundamental)
  Element ReduceOp(Op op, Span input, Element ident) const {
    Element result = ident;
    for (const Element& e : input) {
      result = op(result, e);
    }
    return result;
  }

  // Do a tree reduction for ITE fundamental operations since BDDs want minimal
  // depth.
  template <typename Op>
    requires(kIsITEFundamental)
  Element ReduceOp(Op op, Span input, Element ident) const {
    if (input.empty()) {
      return ident;
    }
    if (input.size() == 1) {
      return input.front();
    }
    if (input.size() == 2) {
      return op(input[0], input[1]);
    }
    int64_t mid = input.size() / 2;
    return op(ReduceOp(op, input.subspan(0, mid), ident),
              ReduceOp(op, input.subspan(mid), ident));
  }
};

}  // namespace xls

#endif  // XLS_IR_ABSTRACT_EVALUATOR_H_
