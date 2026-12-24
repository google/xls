// Copyright 2026 The XLS Authors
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

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "benchmark/benchmark.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/type_system/typecheck_test_utils.h"
#include "xls/dslx/type_system_v2/matchers.h"
#include "xls/dslx/virtualizable_file_system.h"
#include "xls/dslx/warning_kind.h"

// Tests for function definitions, calls, return types, and parametric
// functions.
namespace xls::dslx {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::HasSubstr;

TEST(TypecheckV2FunctionTest, SystemVerilogKeywordParameterNameGivesWarning) {
  XLS_ASSERT_OK_AND_ASSIGN(TypecheckResult result, TypecheckV2(R"(
fn f(input: u32) -> u32 { input }
)"));
  ASSERT_THAT(result.tm.warnings.warnings().size(), 1);
  EXPECT_EQ(result.tm.warnings.warnings()[0].kind,
            WarningKind::kVerilogKeywordName);
  EXPECT_EQ(result.tm.warnings.warnings()[0].message,
            "Parameter name `input` is a Verilog/SystemVerilog keyword; "
            "(System)Verilog code generation may fail");
}

TEST(TypecheckV2FunctionTest, ComparisonAsFunctionArgument) {
  EXPECT_THAT(R"(
fn foo(a: bool) -> bool { a }
const Y = foo(1 != 2);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("1 != 2", "uN[1]"),
                                      HasNodeWithType("1", "uN[2]"),
                                      HasNodeWithType("2", "uN[2]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallReturningNothing) {
  EXPECT_THAT(
      R"(
fn foo() { () }
const Y = foo();
)",
      TypecheckSucceeds(AllOf(HasOneLineBlockWithType("()", "()"),
                              HasNodeWithType("const Y = foo();", "()"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallReturningInteger) {
  EXPECT_THAT(
      R"(
fn foo() -> u32 { 3 }
const Y = foo();
)",
      TypecheckSucceeds(AllOf(HasOneLineBlockWithType("3", "uN[32]"),
                              HasNodeWithType("const Y = foo();", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallReturningBool) {
  EXPECT_THAT(
      R"(
fn foo() -> bool { true }
const Y = foo();
)",
      TypecheckSucceeds(AllOf(HasOneLineBlockWithType("true", "uN[1]"),
                              HasNodeWithType("const Y = foo();", "uN[1]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallReturningFunctionCall) {
  EXPECT_THAT(
      R"(
fn bar() -> s32 { 123 }
fn foo() -> s32 { bar() }
const Y = foo();
)",
      TypecheckSucceeds(AllOf(HasOneLineBlockWithType("123", "sN[32]"),
                              HasOneLineBlockWithType("bar()", "sN[32]"),
                              HasNodeWithType("const Y = foo();", "sN[32]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionInWrongContextWithoutInvocation) {
  EXPECT_THAT(
      R"(
fn foo<N: u32>() -> uN[N] { 3 }
const Y: u32 = foo;
)",
      TypecheckFails(HasSubstr("Expected type `uN[32]` but got `foo`, which is "
                               "a parametric function not being invoked")));
}

TEST(TypecheckV2FunctionTest, SumOfLiteralsAndParametricFunctionCall) {
  EXPECT_THAT(
      R"(
fn foo<N: u32>() -> uN[N] { 3 }
const Y = 1 + 2 + 3 + foo<32>();
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionWithParametricBinopParamType) {
  // The point here is to ensure that we solve for A and B by matching against
  // `uN[A][B][C]`, and the unsolvable `A * B` doesn't derail the solution of
  // any parametrics.
  EXPECT_THAT(
      R"(
fn foo<A: u32, B: u32, C: u32, D: u32>(
    _values: uN[A * B][D],
    _want: uN[A][B][C],
) -> uN[A][B][C][D] {
    zero!<uN[A][B][C][D]>()
}

const E = u32:12;
const F = u32:6;

fn main() {
    let values1 = zero!<uN[12][6]>();
    let result1 = foo(values1, zero!<uN[3][4][5]>());
    let values2 = zero!<uN[E][F]>();
    let result2 = foo(values2, zero!<uN[3][4][5]>());
}
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("result1", "uN[3][4][5][6]"),
                              HasNodeWithType("result2", "uN[3][4][5][6]"))));
}

TEST(TypecheckV2FunctionTest,
     FunctionReturningMismatchingIntegerAutoTypeFails) {
  EXPECT_THAT(R"(
fn foo() -> u4 { 65536 }
const Y = foo();
)",
              TypecheckFails(HasSizeMismatch("u17", "u4")));
}

TEST(TypecheckV2FunctionTest, FunctionReturningTooLargeExplicitTypeFails) {
  EXPECT_THAT(R"(
const X = u32:65536;
fn foo() -> u4 { X }
const Y = foo();
)",
              TypecheckFails(HasSizeMismatch("u32", "u4")));
}

TEST(TypecheckV2FunctionTest,
     FunctionReturningIntegerWithWrongSignednessFails) {
  EXPECT_THAT(R"(
const X = s32:65536;
fn foo() -> u32 { X }
const Y = foo();
)",
              TypecheckFails(HasSignednessMismatch("s32", "u32")));
}

TEST(TypecheckV2FunctionTest, FunctionCallReturningPassedInInteger) {
  EXPECT_THAT(
      R"(
fn foo(a: u32) -> u32 { a }
const Y = foo(4);
)",
      TypecheckSucceeds(AllOf(HasOneLineBlockWithType("a", "uN[32]"),
                              HasNodeWithType("const Y = foo(4);", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallReturningSumOfPassedInIntegers) {
  EXPECT_THAT(R"(
fn foo(a: u32, b: u32) -> u32 { a + b }
const Y = foo(4, 5);
)",
              TypecheckSucceeds(
                  AllOf(HasOneLineBlockWithType("a + b", "uN[32]"),
                        HasNodeWithType("const Y = foo(4, 5);", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallPassingInFunctionCalls) {
  EXPECT_THAT(
      R"(
fn foo(a: u32, b: u32) -> u32 { a + b }
const Y = foo(foo(3, 2), foo(4, 5));
)",
      TypecheckSucceeds(AllOf(
          HasOneLineBlockWithType("a + b", "uN[32]"),
          HasNodeWithType("const Y = foo(foo(3, 2), foo(4, 5));", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallPassingInSum) {
  EXPECT_THAT(R"(
const X: u32 = 4;
const Z: u32 = 5;
fn foo(a: u32) -> u32 { a }
const Y = foo(X + Z);
)",
              TypecheckSucceeds(
                  AllOf(HasOneLineBlockWithType("a", "uN[32]"),
                        HasNodeWithType("const Y = foo(X + Z);", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallWithUnusedResult) {
  EXPECT_THAT(R"(
fn foo(a: u32) -> u32 { a }

fn bar() -> u32 {
  foo(5);
  foo(6);
  7
}
  )",
              TypecheckSucceeds(AllOf(HasNodeWithType("foo(5)", "uN[32]"),
                                      HasNodeWithType("foo(6)", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallForwardingChannelParam) {
  EXPECT_THAT(R"(
fn foo(c: chan<u32> in) {}
fn bar(c: chan<u32> in) { foo(c); }
  )",
              TypecheckSucceeds(AllOf(HasNodeWithType("foo(c)", "()"))));
}

TEST(TypecheckV2FunctionTest, FunctionCallPassingInTooManyArgumentsFails) {
  EXPECT_THAT(R"(
fn foo(a: u4) -> u4 { a }
const Y:u32 = foo(1, 2);
)",
              TypecheckFails(HasSubstr("Expected 1 argument(s) but got 2.")));
}

TEST(TypecheckV2FunctionTest, FunctionCallPassingInTooFewArgumentsFails) {
  EXPECT_THAT(R"(
fn foo(a: u4, b: u4) -> u4 { a + b }
const Y:u32 = foo(1);
)",
              TypecheckFails(HasSubstr("Expected 2 argument(s) but got 1.")));
}

TEST(TypecheckV2FunctionTest, LocalLiteralPassedToConflictingParameterTypes) {
  EXPECT_THAT(R"(
fn take8(x: u8) -> u8 { x }
fn take16(x: u16) -> u16 { x }
fn f() -> (u8, u16) {
  let x = 1;
  (take8(x), take16(x))
}
)",
              TypecheckFails(HasSizeMismatch("u8", "u16")));
}

TEST(TypecheckV2FunctionTest, LocalLiteralArgumentsInConstControlFlow) {
  XLS_EXPECT_OK(TypecheckV2(R"(
fn take1(x: u1) -> bool { x }
fn take8(x: u8) -> bool { x + u8:1 == u8:2 }
fn f() -> bool {
  let n = 1;
  let a = const if true {
    let local = 1;
    take8(local)
  } else {
    take8(n)
  };
  let b = const match true { true => take1(n), _ => take8(n) };
  let c = const for (_i, _acc) in u32:0..u32:0 { take8(n) }(true);
  a && b && c && take1(n)
}
const_assert!(f());
)"));
}

TEST(TypecheckV2FunctionTest, UnrolledLoopDoesNotConstrainOtherInstantiations) {
  XLS_EXPECT_OK(TypecheckV2(R"(
fn take8(x: u8) -> bool { true }
fn f<N: u32>() -> bool {
  let x = 1;
  let result = const for (_i, acc) in u32:0..N { take8(x) && acc }(true);
  const if N == u32:0 { x } else { result }
}
const_assert!(f<u32:1>());
const_assert!(f<u32:0>());
)"));
}

TEST(TypecheckV2FunctionTest, CallWidthDependsOnLocalLiteralArgument) {
  EXPECT_THAT(R"(
fn take<N: u32>(x: uN[N]) -> uN[N] { x }
fn f() -> u1 {
  let x = 1;
  let width = x as u32;
  take<width>(x)
}
)",
              TypecheckSucceeds(HasNodeWithType("f", "() -> uN[1]")));
}

TEST(TypecheckV2FunctionTest, FunctionCallPassingInTooLargeAutoSizeFails) {
  EXPECT_THAT(R"(
fn foo(a: u4) -> u4 { a }
const Y = foo(32767);
)",
              TypecheckFails(HasSizeMismatch("u15", "u4")));
}

TEST(TypecheckV2FunctionTest,
     FunctionCallPassingInTooLargeExplicitIntegerSizeFails) {
  EXPECT_THAT(R"(
const X:u32 = 1;
fn foo(a: u4) -> u4 { a }
const Y = foo(X);
)",
              TypecheckFails(HasSizeMismatch("u32", "u4")));
}

TEST(TypecheckV2FunctionTest, FunctionCallPassingInWrongSignednessFails) {
  EXPECT_THAT(R"(
const X:u32 = 1;
fn foo(a: s32) -> s32 { a }
const Y = foo(X);
)",
              TypecheckFails(HasSignednessMismatch("u32", "s32")));
}

TEST(TypecheckV2FunctionTest, FunctionCallMismatchingLhsTypeFails) {
  EXPECT_THAT(R"(
fn foo(a: u4) -> u4 { a }
const Y:u32 = foo(1);
)",
              TypecheckFails(HasSizeMismatch("u4", "u32")));
}

TEST(TypecheckV2FunctionTest, FunctionCallToNonFunctionFails) {
  EXPECT_THAT(R"(
const X = u32:4;
const Y = X(1);
)",
              TypecheckFails(HasSubstr("callee `X` is not a function")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionCallWithTooManyParametricsFails) {
  EXPECT_THAT(R"(
fn foo<N: u32>() -> u32 { N }
const X = foo<3, 4>();
)",
              TypecheckFails(HasSubstr("Too many parametric values supplied")));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionReturningIntegerParameter) {
  EXPECT_THAT(R"(
fn foo<N: u32>() -> u32 { N }
const X = foo<3>();
)",
              TypecheckSucceeds(
                  AllOf(HasNodeWithType("const X = foo<3>();", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionReturningIntegerOfParameterSize) {
  EXPECT_THAT(R"(
fn foo<N: u32>() -> uN[N] { 5 }
const X = foo<16>();
const Y = foo<17>();
)",
              TypecheckSucceeds(
                  AllOf(HasNodeWithType("const X = foo<16>();", "uN[16]"),
                        HasNodeWithType("const Y = foo<17>();", "uN[17]"))));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionReturningIntegerOfNPlus1Size) {
  EXPECT_THAT(R"(
fn foo<N: u32>(a: uN[N + 1]) -> uN[N + 1] { a }
const X = foo<16>(1);
const Y = foo<17>(2);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[17]"),
                                      HasNodeWithType("Y", "uN[18]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionReturningIntegerOfParameterSignedness) {
  EXPECT_THAT(R"(
fn foo<S: bool>() -> xN[S][32] { 5 }
const X = foo<false>();
const Y = foo<true>();
)",
              TypecheckSucceeds(
                  AllOf(HasNodeWithType("const X = foo<false>();", "uN[32]"),
                        HasNodeWithType("const Y = foo<true>();", "sN[32]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionReturningIntegerOfParameterSignednessAndSize) {
  EXPECT_THAT(R"(
fn foo<S: bool, N: u32>() -> xN[S][N] { 5 }
const X = foo<false, 10>();
const Y = foo<true, 11>();
)",
              TypecheckSucceeds(AllOf(
                  HasNodeWithType("const X = foo<false, 10>();", "uN[10]"),
                  HasNodeWithType("const Y = foo<true, 11>();", "sN[11]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionReturningIntegerOfCastedDifference) {
  EXPECT_THAT(R"(
fn f<A: s32, B: s32>(a: u32) -> uN[(B - A) as u32] {
   a as uN[(B - A) as u32]
}
const X = f<1, 3>(50);
const Y = f<1, 4>(50);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[2]"),
                                      HasNodeWithType("Y", "uN[3]"))));
}

TEST(TypecheckV2FunctionTest,
     FunctionReturningIntegerOfSumOfInferredParametrics) {
  EXPECT_THAT(R"(
fn f<A: u32, B: u32>(a: uN[A], b: uN[B]) -> uN[A + B] {
   a as uN[A + B] + b as uN[A + B]
}
const X = f(u16:30, u8:40);
const Y = f(u32:30, u40:40);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[24]"),
                                      HasNodeWithType("Y", "uN[72]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerOfParameterizedSize) {
  EXPECT_THAT(R"(
fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
const X = foo<10>(u10:5);
const Y = foo<11>(u11:5);
)",
              TypecheckSucceeds(AllOf(
                  HasNodeWithType("const X = foo<10>(u10:5);", "uN[10]"),
                  HasNodeWithType("const Y = foo<11>(u11:5);", "uN[11]"))));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionWithNonInferrableParametric) {
  EXPECT_THAT(R"(
fn foo<M: u32, N: u32>(a: uN[M]) -> uN[M] { a }
const X = foo(u10:5);
)",
              TypecheckFails(HasSubstr(
                  "Could not infer parametric(s): N of function `foo`")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerOfParameterizedSignedness) {
  EXPECT_THAT(R"(
fn foo<S: bool>(a: xN[S][32]) -> xN[S][32] { a }
const X = foo<false>(u32:5);
const Y = foo<true>(s32:5);
)",
              TypecheckSucceeds(AllOf(
                  HasNodeWithType("const X = foo<false>(u32:5);", "uN[32]"),
                  HasNodeWithType("const Y = foo<true>(s32:5);", "sN[32]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerOfParameterizedSignednessAndSize) {
  EXPECT_THAT(
      R"(
fn foo<S: bool, N: u32>(a: xN[S][N]) -> xN[S][N] { a }
const X = foo<false, 10>(u10:5);
const Y = foo<true, 11>(s11:5);
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("const X = foo<false, 10>(u10:5);", "uN[10]"),
                HasNodeWithType("const Y = foo<true, 11>(s11:5);", "sN[11]"))));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerOfDefaultParameterizedSize) {
  EXPECT_THAT(
      R"(
fn foo<N: u32 = {10}>(a: uN[N]) -> uN[N] { a }
const X = foo(u10:5);
)",
      TypecheckSucceeds(HasNodeWithType("const X = foo(u10:5);", "uN[10]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerOfOverriddenDefaultParameterizedSize) {
  EXPECT_THAT(R"(
fn foo<N: u32 = {10}>(a: uN[N]) -> uN[N] { a }
const X = foo<11>(u11:5);
)",
              TypecheckSucceeds(
                  HasNodeWithType("const X = foo<11>(u11:5);", "uN[11]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerWithDependentDefaultParametric) {
  EXPECT_THAT(R"(
fn foo<M: u32, N: u32 = {M + 1}>(a: uN[N]) -> uN[N] { a }
const X = foo<11>(u12:5);
)",
              TypecheckSucceeds(
                  HasNodeWithType("const X = foo<11>(u12:5);", "uN[12]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionWithDefaultDependingOnInferredParametric) {
  EXPECT_THAT(
      R"(
fn foo<M: u32, N: u32 = {M + M}>(a: uN[M]) -> uN[M] { a }
const X = foo(u10:5);
)",
      TypecheckSucceeds(HasNodeWithType("const X = foo(u10:5);", "uN[10]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionWithInferredThenDefaultThenInferredParametric) {
  EXPECT_THAT(
      R"(
fn foo<A: u32, B: u32 = {A + 1}, C: u32>(x: uN[A], y: uN[C][B]) -> uN[A] {
   x
}
const X = foo(u3:1, [u24:6, u24:7, u24:8, u24:9]);
)",
      TypecheckSucceeds(HasNodeWithType(
          "const X = foo(u3:1, [u24:6, u24:7, u24:8, u24:9]);", "uN[3]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionTakingIntegerOfParameterizedSignednessAndSizeWithSum) {
  // The point here is to make sure that the uN[N] type annotation being
  // propagated onto a complex subtree in global scope is correctly dealt with.
  EXPECT_THAT(R"(
const X = u32:3;
const Y = u32:4;
fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
const Z = foo<32>(X + Y + X + 50);
)",
              TypecheckSucceeds(HasNodeWithType(
                  "const Z = foo<32>(X + Y + X + 50);", "uN[32]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionWithArgumentMismatchingParameterizedSizeFails) {
  EXPECT_THAT(R"(
fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
const X = foo<10>(u11:5);
)",
              TypecheckFails(HasSizeMismatch("u11", "uN[10]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionWithArgumentMismatchingParameterizedSignednessFails) {
  EXPECT_THAT(R"(
fn foo<S: bool>(a: xN[S][32]) -> xN[S][32] { a }
const X = foo<true>(u32:5);
)",
              TypecheckFails(HasSignednessMismatch("xN[bool:1][32]", "u32")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionCallingAnotherParametricFunction) {
  EXPECT_THAT(R"(
fn bar<A: u32>(a: uN[A]) -> uN[A] { a + 1 }
fn foo<A: u32, B: u32>(a: uN[A]) -> uN[B] { bar<B>(2) }
const X = foo<24, 23>(4);
)",
              TypecheckSucceeds(
                  HasNodeWithType("const X = foo<24, 23>(4);", "uN[23]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionCallingAnotherParametricFunctionMultiUse) {
  EXPECT_THAT(R"(
fn bar<A: u32>(a: uN[A]) -> uN[A] { a + 1 }
fn foo<A: u32>(a: uN[A]) -> uN[A] { bar<A>(a) }
const X = foo<24>(4);
const Y = foo<32>(5);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[24]"),
                                      HasNodeWithType("Y", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionInvocationNesting) {
  EXPECT_THAT(R"(
fn foo<N: u32>(a: uN[N]) -> uN[N] { a + 1 }
const X = foo<24>(foo<24>(4) + foo<24>(5));
)",
              TypecheckSucceeds(HasNodeWithType(
                  "const X = foo<24>(foo<24>(4) + foo<24>(5));", "uN[24]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionUsingGlobalConstantInParametricDefault) {
  EXPECT_THAT(R"(
const X = u32:3;
fn foo<M: u32, N: u32 = {M + X}>(a: uN[N]) -> uN[N] { a }
const Z = foo<12>(u15:1);
)",
              TypecheckSucceeds(
                  HasNodeWithType("const Z = foo<12>(u15:1);", "uN[15]")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionCallUsingGlobalConstantInParametricArgument) {
  EXPECT_THAT(
      R"(
fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
const X = u32:3;
const Z = foo<X>(u3:1);
)",
      TypecheckSucceeds(HasNodeWithType("const Z = foo<X>(u3:1);", "uN[3]")));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionCallFollowedByTypePropagation) {
  EXPECT_THAT(R"(
fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
const Y = foo<15>(u15:1);
const Z = Y + 1;
)",
              TypecheckSucceeds(HasNodeWithType("const Z = Y + 1;", "uN[15]")));
}

TEST(TypecheckV2FunctionTest, UnaryOperatorInFunction) {
  EXPECT_THAT(
      R"(
fn foo(y: bool) -> bool {
  !y
}
)",
      TypecheckSucceeds(HasNodeWithType("!y", "uN[1]")));
}

TEST(TypecheckV2FunctionTest, UnaryOperatorOnInvalidTypeInFunction) {
  EXPECT_THAT(
      R"(
fn foo(y: (u32, u3)) -> (u32, u3) {
  !y
}

const F = foo((u32:5, u3:0));
)",
      TypecheckFails(HasSubstr(
          "Unary operations can only be applied to bits-typed operands.")));
}

TEST(TypecheckV2FunctionTest, LogicalBinopAsFnReturn) {
  EXPECT_THAT(R"(
fn foo(x: bool, y: bool) -> bool {
  x || y
}
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("x: bool", "uN[1]"),
                                      HasNodeWithType("y: bool", "uN[1]"),
                                      HasNodeWithType("x || y", "uN[1]"))));
}

TEST(TypecheckV2FunctionTest, LogicalBinopAsFnReturnWrongReturnType) {
  EXPECT_THAT(
      R"(
fn foo(x: bool, y: bool) -> u32 {
  x && y
}
)",
      TypecheckFails(HasSizeMismatch("bool", "u32")));
}

TEST(TypecheckV2FunctionTest, LogicalBinopAsFnReturnWrongLhsType) {
  EXPECT_THAT(R"(
fn foo(x: u32, y: bool) -> bool {
  x || y
}
)",
              TypecheckFails(HasSizeMismatch("u32", "bool")));
}

TEST(TypecheckV2FunctionTest, LogicalBinopAsFnReturnWrongParameterTypes) {
  EXPECT_THAT(R"(
fn foo(x: u32, y: u32) -> bool {
  x || y
}
)",
              TypecheckFails(HasSizeMismatch("u32", "bool")));
}

TEST(TypecheckV2FunctionTest, IfTestFnCall) {
  EXPECT_THAT(R"(
fn f() -> bool { true }
const X = if f() { u32:1 } else { u32:0 };
)",
              TypecheckSucceeds(HasNodeWithType("X", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, IfTestBadFnCall) {
  EXPECT_THAT(R"(
fn f() -> u32 { u32:1 }
const X = if f() { u32:1 } else { u32:0 };
)",
              TypecheckFails(HasSizeMismatch("u32", "bool")));
}

TEST(TypecheckV2FunctionTest, FnReturnsIf) {
  EXPECT_THAT(R"(
fn f(x:u10) -> u32 { if x>u10:0 { u32:1 } else { u32:0 } }
const X = f(u10:1);
)",
              TypecheckSucceeds(HasNodeWithType("X", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, CallFnWithIf) {
  EXPECT_THAT(R"(
fn f(x:u32) -> u32 { x }
const X = f(if true { u32:1 } else { u32:0 });
)",
              TypecheckSucceeds(HasNodeWithType("X", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, ElseIfNotBool) {
  EXPECT_THAT(R"(const X = if false {
    u32:1
} else if u32:1 {
    u32:2
} else {
    u32:3
};)",
              TypecheckFails(HasSizeMismatch("u32", "bool")));
}

TEST(TypecheckV2FunctionTest, MatchArmFromFn) {
  EXPECT_THAT(R"(
fn f() -> u32 { u32:0 }
const X = u32:1;
const Y = u32:2;
const Z = match X {
  u32:1 => f(),
  _ => Y
};
)",
              TypecheckSucceeds(HasNodeWithType("Z", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, MatchInFn) {
  EXPECT_THAT(R"(
fn f(a: u32) -> u32 {
  match a {
    u32:1 => a,
    _ => u32:0
  }
}
const Z = f(u32:1);
)",
              TypecheckSucceeds(HasNodeWithType("Z", "uN[32]")));
}

TEST(TypecheckV2FunctionTest,
     ImportedParametricFunctionWithConstantInSignature) {
  constexpr std::string_view kImported = R"(
pub struct Foo {
  value: u32
}

pub const C = Foo { value: 5 };

pub fn foo<N: u32>(a: uN[C.value]) -> uN[C.value] { a }
)";
  constexpr std::string_view kProgram = R"(
import imported;
const Y = imported::foo<1>(u5:2);
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("Y", "uN[5]"))));
}

TEST(TypecheckV2FunctionTest, RShiftAsFnReturn) {
  EXPECT_THAT(R"(
fn foo(x: u32, y: u2) -> u32 {
  x >> y
}
)",
              TypecheckSucceeds(HasNodeWithType("x >> y", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, LShiftAsReturnFromParametricFn) {
  EXPECT_THAT(R"(
fn foo<N: u32>(x: u32) -> uN[N] {
  uN[N]:1 << x
}

const VAL = foo<u32:3>(u32:1);
)",
              TypecheckSucceeds(
                  HasNodeWithType("const VAL = foo<u32:3>(u32:1);", "uN[3]")));
}

TEST(TypecheckV2FunctionTest, LetInParametricFn) {
  EXPECT_THAT(R"(
fn f<N: u32>() -> uN[N] {
  const ZERO = uN[N]:0;
  ZERO
}

fn main() {
  let five_bits = f<5>();
  let four_bits = f<4>();
}
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("five_bits", "uN[5]"),
                                      HasNodeWithType("four_bits", "uN[4]"))));
}

TEST(TypecheckV2FunctionTest, ParametricConstantUsingParametricFunction) {
  EXPECT_THAT(R"(
struct S<N: u32> {}

fn f<N: u32>() -> u32 { N + 1 }

impl S<N> {
  const N_PLUS_1_VALUE = f<N>();
}

const X = uN[S<2>::N_PLUS_1_VALUE]:0;
const Y = uN[S<10>::N_PLUS_1_VALUE]:0;
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[3]"),
                                      HasNodeWithType("Y", "uN[11]"))));
}

TEST(TypecheckV2FunctionTest, ParametricFromFunctionUsedInConstantReference) {
  EXPECT_THAT(R"(
struct S<N: u32> {}

impl S<N> {
  const C = uN[N]:0;
}

fn f<N: u32>() -> uN[N] {
  S<N>::C
}

const C8 = f<8>();
const C9 = f<9>();
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("C8", "uN[8]"),
                                      HasNodeWithType("C9", "uN[9]"))));
}

TEST(TypecheckV2FunctionTest, TypeAliasInParametricFn) {
  EXPECT_THAT(R"(
fn f<T: u32>() -> uN[T] {
  type Ret = uN[T];
  Ret:0
}

fn main() {
  let x = f<8>();
  let y = f<15>();
}
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("x", "uN[8]"),
                                      HasNodeWithType("y", "uN[15]"))));
}

TEST(TypecheckV2FunctionTest, SliceOfNonBitsFails) {
  EXPECT_THAT(
      "const X = [u32:1, 2, 3][0:2];",
      TypecheckFails(HasSubstr("Value to slice is not of 'bits' type.")));
}

TEST(TypecheckV2FunctionTest, WidthSliceOfNonBitsFails) {
  EXPECT_THAT(
      "const X = [u32:1, u32:2, u32:3][0+:u2];",
      TypecheckFails(HasSubstr("Expected a bits-like type; got: `u32[3]`")));
}

TEST(TypecheckV2FunctionTest, UnrollForInParametricFunction) {
  EXPECT_THAT(
      R"(
fn factorial<N: u32>() -> u32 {
  unroll_for! (i, a) in 2..N + 1 {
    a * i
  } (1)
}

const X = factorial<3>();
const Y = factorial<4>();
const_assert!(X == 6);
const_assert!(Y == 24);
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[32]"),
                              HasNodeWithType("Y", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, ImportParametricFunctionWithDefaultExpression) {
  constexpr std::string_view kImported = R"(
pub fn some_function<N: u32, M: u32 = {N + 1}>() -> uN[M] { uN[M]:0 }
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u5 {
  let var = imported::some_function<4>();
  var
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("var", "uN[5]"))));
}

TEST(TypecheckV2FunctionTest, ImportParametricFunctionWithMultipleInvocations) {
  constexpr std::string_view kImported = R"(
pub fn add_one(x: u32) -> u32 { x + 1 }

pub fn some_function<N: u32, M: u32 = { add_one(N) }>() -> uN[M] { uN[M]:0 }

pub fn another_fn() -> u3 { some_function<2>() }

pub fn parametric_call<M: u32>() -> uN[M] { some_function<3, M>() }

)";
  constexpr std::string_view kInt = R"(
import imported;

pub fn mid() -> u32 { imported::some_function<31>() }

pub fn default_import<N: u32, M: u32 = { imported::add_one(N) }>() -> uN[M] { uN[M]:0 }

)";
  constexpr std::string_view kProgram = R"(
import imported;
import int;

const VAR = imported::some_function<4>();
const VAR2 = imported::some_function<3, 6>();
const VAR3 = imported::some_function<7>();
const VAR4 = imported::another_fn();
const VAR5 = imported::parametric_call<15>();
const VAR6 = int::mid();

fn main() -> u26 {
   int::default_import<25>()
}
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  XLS_EXPECT_OK(TypecheckV2(kInt, "int", &import_data).status());
  EXPECT_THAT(
      TypecheckV2(kProgram, "main", &import_data),
      IsOkAndHolds(HasTypeInfo(AllOf(
          HasNodeWithType("VAR", "uN[5]"), HasNodeWithType("VAR2", "uN[6]"),
          HasNodeWithType("VAR4", "uN[3]"), HasNodeWithType("VAR5", "uN[15]"),
          HasNodeWithType("VAR6", "uN[32]"),
          HasNodeWithType("int::default_import<25>()", "uN[26]"),
          HasNodeWithType("VAR3", "uN[8]")))));
}

TEST(TypecheckV2FunctionTest, ImportParametricFunction) {
  constexpr std::string_view kImported = R"(
pub fn some_function<N: u32>() -> uN[N] { uN[N]:0 }
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u4 {
  imported::some_function<4>()
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_ASSERT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(
                  HasNodeWithType("imported::some_function<4>()", "uN[4]"))));
}

TEST(TypecheckV2FunctionTest, ImportParametricFunctionInferredValue) {
  constexpr std::string_view kImported = R"(
pub fn some_function<N: u32 = {4}>() -> uN[N] { uN[N]:0 }
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u4 {
  imported::some_function()
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_ASSERT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(
                  HasNodeWithType("imported::some_function()", "uN[4]"))));
}

TEST(TypecheckV2FunctionTest, ImportParametricFunctionSizeMismatch) {
  constexpr std::string_view kImported = R"(
pub fn some_function<N: u32>() -> uN[N] { uN[N]:0 }
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u8 {
  imported::some_function<4>()
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSizeMismatch("uN[4]", "u8")));
}

TEST(TypecheckV2FunctionTest, ImportFunction) {
  constexpr std::string_view kImported = R"(
pub fn some_function(x: u32) -> u32 { x }
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u32 {
  let var = imported::some_function(1);
  var
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("var", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, ImportNonExistingFunction) {
  constexpr std::string_view kImported = "";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u32 {
  let var = imported::some_function(1);
  var
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(
      TypecheckV2(kProgram, "main", &import_data),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("doesn't exist")));
}

TEST(TypecheckV2FunctionTest, ImportNonPublicFunction) {
  constexpr std::string_view kImported = R"(
fn some_function(x: u32) -> u32 { x }
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn main() -> u32 {
  let var = imported::some_function(1);
  var
})";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  EXPECT_THAT(
      TypecheckV2(kProgram, "main", &import_data),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not public")));
}

TEST(TypecheckV2FunctionTest, UseFunction) {
  constexpr std::string_view kImported = R"(
pub fn get_val() -> u5[3] {
  [1, 2, 3]
}
)";
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use imported::get_val;

fn main() -> u5 {
  get_val()[1]
})";
  absl::flat_hash_map<std::filesystem::path, std::string> files = {
      {std::filesystem::path("/imported.x"), std::string(kImported)},
      {std::filesystem::path("/fake_main_path.x"), std::string(kProgram)},
  };
  auto vfs = std::make_unique<FakeFilesystem>(
      files, /*cwd=*/std::filesystem::path("/"));
  ImportData import_data = CreateImportDataForTest(std::move(vfs));
  EXPECT_THAT(
      TypecheckV2(kProgram, "fake_main_path", &import_data),
      IsOkAndHolds(HasTypeInfo(HasNodeWithType("get_val()[1]", "uN[5]"))));
}

TEST(TypecheckV2FunctionTest, UseConstantAsConstexprInTypePositions) {
  constexpr std::string_view kImported = R"(
pub const WIDTH = u32:16;

pub fn double_n<N: u32>(x: uN[N]) -> uN[N] { x + x }
)";
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use imported::WIDTH;
use imported::double_n;

type LocalAlias = uN[WIDTH];

fn with_default<N: u32 = {WIDTH}>() -> u32 { N }

fn use_as_type_alias_bitwidth() -> LocalAlias { 1 }

fn use_as_parametric_default() -> u32 { with_default() }

fn use_as_explicit_parametric() -> u16 { double_n<WIDTH>(21) }
)";
  absl::flat_hash_map<std::filesystem::path, std::string> files = {
      {std::filesystem::path("/imported.x"), std::string(kImported)},
      {std::filesystem::path("/fake_main_path.x"), std::string(kProgram)},
  };
  auto vfs = std::make_unique<FakeFilesystem>(
      files, /*cwd=*/std::filesystem::path("/"));
  ImportData import_data = CreateImportDataForTest(std::move(vfs));
  XLS_EXPECT_OK(TypecheckV2(kProgram, "fake_main_path", &import_data).status());
}

TEST(TypecheckV2FunctionTest,
     ModuleWithParametricProcAliasCallingParametricFn) {
  XLS_EXPECT_OK(TypecheckV2(R"(fn bar<Y: u32>(i: uN[Y]) -> uN[Y] {
    i + i
}
proc Foo<N: u32> {
    c: chan<uN[N]> out;
    config(output_c: chan<uN[N]> out) {
        (output_c,)
    }
    init {
        uN[N]:1
    }
    next(i: uN[N]) {
        let result = bar<N>(i);
        let tok = send(join(), c, result);
        result + uN[N]:1
    }
}
proc Bar = Foo<16>;)"));
}

TEST(TypecheckV2FunctionTest, UseProcSpawned) {
  constexpr std::string_view kImported = R"(
pub proc Doubler {
    in_r: chan<u32> in,
    out_s: chan<u32> out
}

impl Doubler {
    fn new(in_r: chan<u32> in, out_s: chan<u32> out) -> Self {
        Doubler { in_r, out_s }
    }
    fn next(self) {
        let (tok, v) = recv(join(), self.in_r);
        send(tok, self.out_s, v * 2);
    }
}
)";
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use imported::Doubler;

proc Main {}
impl Main {
    fn new() -> Self {
        let (in_s, in_r) = chan<u32>("in");
        let (out_s, out_r) = chan<u32>("out");
        Doubler::new(in_r, out_s).spawn();
        Main {}
    }
})";
  absl::flat_hash_map<std::filesystem::path, std::string> files = {
      {std::filesystem::path("/imported.x"), std::string(kImported)},
      {std::filesystem::path("/fake_main_path.x"), std::string(kProgram)},
  };
  auto vfs = std::make_unique<FakeFilesystem>(
      files, /*cwd=*/std::filesystem::path("/"));
  ImportData import_data = CreateImportDataForTest(std::move(vfs));
  XLS_EXPECT_OK(TypecheckV2(kProgram, "fake_main_path", &import_data).status());
}

TEST(TypecheckV2FunctionTest, ProcAliasTargetingBuiltinFails) {
  EXPECT_THAT(
      "proc Bar = join;",
      TypecheckFails(HasSubstr("Proc alias must have a proc as a target.")));
}

TEST(TypecheckV2FunctionTest, ProcAliasTargetingFunctionFails) {
  EXPECT_THAT(
      R"(
fn foo() {}
proc Bar = foo;
)",
      TypecheckFails(HasSubstr("Proc alias must have a proc as a target.")));
}

TEST(TypecheckV2FunctionTest, ImplConstantMethodInvocationOnTargetObject) {
  EXPECT_THAT(R"(
struct A {
  x: u32,
}
impl A {
  fn get_val(self) -> u32 {
    self.x
  }
}

struct B<N: u32> {
  val: uN[N],
}
impl B<N> {
  const FOO = A { x: N }.get_val();
}

fn test_fn() -> u32 {
  B<32>::FOO
}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, QuickcheckFn) {
  EXPECT_THAT(
      R"(
#[quickcheck]
fn f() -> bool { true }
)",
      TypecheckSucceeds(HasNodeWithType("f", "() -> uN[1]")));
}

TEST(TypecheckV2FunctionTest, QuickcheckFnBoolAlias) {
  EXPECT_THAT(
      R"(
type BoolAlias = bool;
#[quickcheck]
fn f() -> BoolAlias { true }
)",
      TypecheckSucceeds(HasNodeWithType("f", "() -> uN[1]")));
}

TEST(TypecheckV2FunctionTest, QuickcheckFnU1) {
  EXPECT_THAT(
      R"(
#[quickcheck]
fn f() -> u1 { u1:1 }
)",
      TypecheckSucceeds(HasNodeWithType("f", "() -> uN[1]")));
}

TEST(TypecheckV2FunctionTest, QuickcheckFnNotBool) {
  EXPECT_THAT(
      R"(
#[quickcheck]
fn f() -> u32 { u32:0 }
)",
      TypecheckFails(HasTypeMismatch("uN[1]", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, QuickcheckFnAliasNotBool) {
  EXPECT_THAT(
      R"(
type IntAlias = u32;
#[quickcheck]
fn f() -> IntAlias { IntAlias:0 }
)",
      TypecheckFails(HasTypeMismatch("uN[1]", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, ImportedEnumInFunction) {
  constexpr std::string_view kImported = R"(
pub enum MyEnum {
  A = s8:0,
  B = -128,
  C = 127,
}
)";
  constexpr std::string_view kProgram = R"(
import imported;

fn f(x: imported::MyEnum) -> imported::MyEnum {
  x
}
const_assert!(f(imported::MyEnum::A) as s8 == 0);
const_assert!(f(imported::MyEnum::B) as s8 == -128);
const_assert!(f(imported::MyEnum::C) as s8 == 127);
)";

  auto import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("x", "MyEnum"))));
}

TEST(TypecheckV2FunctionTest, ComparisonOfReturnValues) {
  EXPECT_THAT(R"(
fn foo(a: u32) -> u32 { a }
const Y = foo(1) > foo(2);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("Y", "uN[1]"),
                                      HasNodeWithType("foo(1)", "uN[32]"),
                                      HasNodeWithType("foo(2)", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest, TypeColonRefAsArgumentFails) {
  constexpr std::string_view kImported = R"(
pub type T = u32;
)";
  constexpr std::string_view kProgram = R"(
import imported;
fn f(a: u32) {}
fn g() {
  f(imported::T);
}
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  EXPECT_THAT(
      TypecheckV2(kProgram, "main", &import_data),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Cannot pass a type as a function argument.")));
}

TEST(TypecheckV2FunctionTest, UnassignedReturnValueIgnored) {
  EXPECT_THAT(
      R"(
fn ignored() -> u32 { u32:0 }

fn main() -> u32 {
  ignored();
  u32:1
}
)",
      TypecheckSucceeds(HasNodeWithType("ignored()", "uN[32]")));
}

TEST(TypecheckV2FunctionTest, BasicLet) {
  EXPECT_THAT(
      R"(
fn f() -> u4 {
  let x = u4:1;
  x
}
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("let x = u4:1;", "uN[4]"),
                              HasNodeWithType("x", "uN[4]"))));
}

TEST(TypecheckV2FunctionTest, FuzzTestDomainsSuccess) {
  EXPECT_THAT(R"(
#[fuzz_test(domains=`u32:0..1`)]
fn f(x: u32) {}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, FuzzTestBadRange) {
  EXPECT_THAT(R"(
#[fuzz_test(domains=`u32:0..u64:1`)]
fn f(x: u32) {}
)",
              TypecheckFails(HasSizeMismatch("u32", "u64")));
}

TEST(TypecheckV2FunctionTest, FuzzTestDomainNotSupported) {
  EXPECT_THAT(
      R"(
#[fuzz_test(domains=`u8:0`)]
fn f(x: u8) {}
)",
      TypecheckFails(HasSubstr("Unsupported domain `u8:0`")));
}

TEST(TypecheckV2FunctionTest, FuzzTestConstRange) {
  EXPECT_THAT(R"(
const C = u32:0..1;
#[fuzz_test(domains=`C`)]
fn f(x: u32) {}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, FuzzTestNoParameters) {
  EXPECT_THAT(
      R"(
#[fuzz_test]
fn f() {}
)",
      TypecheckFails(HasSubstr("Can only fuzz test functions with at least 1 "
                               "parameter; function `f` has 0")));
}

TEST(TypecheckV2FunctionTest, FuzzTestAttributeWithZeroArguments) {
  EXPECT_THAT(R"(
#[fuzz_test]
fn f(x: u32) {}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, FuzzTestParametric) {
  EXPECT_THAT(
      R"(
#[fuzz_test(domains=`u32:0..1`)]
fn f<N: u32>(x: uN[N]) {
   x+uN[N]:1
}
)",
      TypecheckFails(HasSubstr("Cannot fuzz test parametric function `f`")));
}

TEST(TypecheckV2FunctionTest, TabulateAttributeWithZeroArguments) {
  EXPECT_THAT(R"(
#[tabulate]
fn f(x: u2, flag: bool) -> u2 {
    if flag { x } else { u2:0 }
}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnValidSucceeds) {
  EXPECT_THAT(R"(
#[tabulate(row_md_fn=row_md_for_add, headers="A | B | Sum")]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn row_md_for_add(args: AddArgs, result: u3) {
    if result == u3:0 {
        emit_fmt!("{} | {} | zero", args.a, args.b);
    } else {
        emit_cells!(args.a, args.b, result);
    }
}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnUnknownFunctionFails) {
  EXPECT_THAT(
      R"(
#[tabulate(row_md_fn=does_not_exist)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}
)",
      TypecheckFails(HasSubstr("unknown row_md_fn `does_not_exist`")));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnSelfReferenceFails) {
  EXPECT_THAT(
      R"(
#[tabulate(row_md_fn=add)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}
)",
      TypecheckFails(
          HasSubstr("tabulate row_md_fn `add` cannot be the tabulated "
                    "function itself")));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnParametricFails) {
  EXPECT_THAT(
      R"(
#[tabulate(row_md_fn=fmt_add)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn fmt_add<N: u32>(args: AddArgs, result: uN[N]) {
    emit_cells!(args.a, args.b, result);
}
)",
      TypecheckFails(
          HasSubstr("tabulate row_md_fn `fmt_add` cannot be parametric")));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnWrongParamCountFails) {
  EXPECT_THAT(
      R"(
#[tabulate(row_md_fn=fmt_add)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn fmt_add(args: AddArgs) {
    emit_cells!(args.a, args.b);
}
)",
      TypecheckFails(HasSubstr("must take 2 parameters")));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnWrongFirstParamTypeFails) {
  EXPECT_THAT(
      R"(
struct Other { a: u3, b: u3 }

#[tabulate(row_md_fn=fmt_add)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn fmt_add(args: Other, result: u3) {
    emit_cells!(args.a, args.b, result);
}
)",
      TypecheckFails(HasSubstr(
          "First parameter of tabulate row_md_fn `fmt_add` must have type "
          "`AddArgs`")));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnWrongSecondParamTypeFails) {
  EXPECT_THAT(
      R"(
#[tabulate(row_md_fn=fmt_add)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn fmt_add(args: AddArgs, result: u4) {
    emit_cells!(args.a, args.b, result);
}
)",
      TypecheckFails(HasSubstr(
          "Second parameter of tabulate row_md_fn `fmt_add` must match return "
          "type")));
}

TEST(TypecheckV2FunctionTest, TabulateRowMdFnNonUnitReturnTypeFails) {
  EXPECT_THAT(
      R"(
#[tabulate(row_md_fn=fmt_add)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn fmt_add(args: AddArgs, result: u3) -> u3 {
    emit_cells!(args.a, args.b, result);
    result
}
)",
      TypecheckFails(HasSubstr(
          "tabulate row_md_fn `fmt_add` must have unit return type")));
}

TEST(TypecheckV2FunctionTest, TabulateEmptyHeadersFails) {
  EXPECT_THAT(
      R"(
#[tabulate(headers="   ")]
fn add(a: u3, b: u3) -> u3 {
    a + b
}
)",
      TypecheckFails(
          HasSubstr("tabulate attribute 'headers' cannot be empty")));
}

TEST(TypecheckV2FunctionTest, TabulateHeadersWithoutRowMdFnCountMismatchFails) {
  EXPECT_THAT(
      R"(
#[tabulate(headers="A | B")]
fn add(a: u3, b: u3) -> u3 {
    a + b
}
)",
      TypecheckFails(
          HasSubstr("tabulate attribute header count (2) does not match column "
                    "count (3) for function `add`")));
}

TEST(TypecheckV2FunctionTest, EmitFmtArgCountMismatchFails) {
  EXPECT_THAT(
      R"(
fn fmt(a: u3) {
    emit_fmt!("{} | {}", a);
}
)",
      TypecheckFails(HasSubstr("emit_fmt! macro expects 2 argument(s)")));
}

TEST(TypecheckV2FunctionTest, CallingTestUtilitySucceeds) {
  EXPECT_THAT(R"(
#[cfg(test)]
fn helper(input: u32) -> u32 {
  input
}

#[test]
fn my_test_fn() {
  let val = helper(u32:42);
  assert_eq(val, u32:42)
}
)",
              TypecheckSucceeds(::testing::_));
}

TEST(TypecheckV2FunctionTest, CallTestUtilityFromNormalFunctionConstLetFails) {
  EXPECT_THAT(
      R"(
#[cfg(test)]
fn helper() -> u32 { u32:4 }

fn normal_fn() -> u32 {
  let x: u32[helper()] = [u32:1, 2, 3, 4];
  x[0]
}
)",
      TypecheckFails(HasSubstr(
          "Test utility function 'helper' can only be called from tests")));
}

TEST(TypecheckV2FunctionTest, ParametricFunctionWithEnumParametricDefault) {
  XLS_EXPECT_OK(TypecheckV2(
      R"(
enum MyEnum : u2 {
  A = 0,
  B = 1,
}

fn foo<N: u32, E: MyEnum = {MyEnum::A}>(x: uN[N]) -> MyEnum {
  E
}

const X = foo<32>(5);
const_assert!(X == MyEnum::A);
)"));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionWithImportedEnumParametricDefault) {
  constexpr std::string_view kImported = R"(
pub enum MyEnum : u2 {
  A = 0,
  B = 1,
}
     )";

  constexpr std::string_view kProgram = R"(
import imported;

fn foo<N: u32, E: imported::MyEnum = {imported::MyEnum::A}>(x: uN[N])
    -> imported::MyEnum {
  E
}

const X = foo<32>(5);
const_assert!(X == imported::MyEnum::A);
)";

  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  XLS_EXPECT_OK(TypecheckV2(kProgram, "main", &import_data));
}

TEST(TypecheckV2FunctionTest, UserDefinedMapTest) {
  XLS_EXPECT_OK(TypecheckV2(
      R"(
fn not_map(arr: u32[5], f: fn(u32) -> u32) -> u32[5] {
  for (i, ret) in u32:0..5 {
    update(ret, i, f(i))
  } (arr)
}

fn double(i: u32) -> u32 {
  i * 2
}

fn add_one(i: u32) -> u32 {
  i + 1
}

const M = not_map(u32:0..5, double);
const_assert!(M == [0, 2, 4, 6, 8]);
const MAP_AGAIN = not_map(u32:0..5, add_one);
const_assert!(MAP_AGAIN == [1, 2, 3, 4, 5]);
)"));
}

// TODO(erinzmoore): Support this case.
TEST(TypecheckV2FunctionTest,
     DISABLED_UserDefinedFunctionTakesFunctionAndParameters) {
  XLS_EXPECT_OK(TypecheckV2(
      R"(
fn double(i: u32) -> u32 {
  i * 2
}

struct my_struct {
  value: u32,
}

impl my_struct {
  fn add(self, i: u32) -> u32 {
    i + self.value
  }
}

fn takes_fn_and_params(f: fn(u32) -> u32, y: u16, x: u32) -> u32 {
  f(x)
}

const STRUCT_PARAM = takes_fn_and_params(my_struct{value: 20}.add, 0, 3);
const_assert!(STRUCT_PARAM == 23);

const LAMBDA = takes_fn_and_params(|i: u32| -> u32 { i * 2 }, 0, 3);
const_assert!(LAMBDA == 6);

const FN = takes_fn_and_params(double, 0,  3);
const_assert!(FN == 6);
)"));
}

TEST(TypecheckV2FunctionTest, FunctionalParamWithNamedFunctionArg) {
  EXPECT_THAT(
      R"(
fn add_two(x: u32) -> u32 {
  x + 2
}

fn add_three(x: u32) -> u32 {
  x + 3
}

fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(add_two, 5)
}

const_assert!(main() == 7);
const_assert!(apply(add_three, 5) == 8);
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamWithColonRefFunctionArg) {
  EXPECT_THAT(
      R"(
struct S {}

impl S {
  fn add_two(x: u32) -> u32 {
    x + 2
  }
}

fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(S::add_two, 5)
}

const_assert!(main() == 7);
const_assert!(apply(S::add_two, 6) == 8);
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamWithLambda) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(|i: u32| -> u32 { i + 2 }, 6)
}

const_assert!(main() == 8);
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamWithLambdaMismatchedReturnType) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u16, x: u32) -> u16 {
  f(x)
}

fn main() -> u16 {
  apply(|i: u32| -> u32 { i + 2 }, 6)
}

const_assert!(main() == 8);
)",
      TypecheckFails(HasSizeMismatch("u16", "u32")));
}

// TODO(erinzmoore): Support this case.
TEST(TypecheckV2FunctionTest, DISABLED_FunctionalParamWithNoArgs) {
  EXPECT_THAT(
      R"(
fn apply(f: fn() -> u32) -> u32 {
  f()
}

fn main() -> u32 {
  apply(|| -> u32 { 7 })
}

const_assert!(main() == 7);
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

TEST(TypecheckV2FunctionTest, MultipleFunctionalParamsNamed) {
  EXPECT_THAT(
      R"(
fn apply_both(f: fn(u32) -> u32, g: fn(u32) -> u32, x: u32) -> u32 {
  g(f(x))
}

fn my_f(i: u32) -> u32 {
  i + 1
}

fn my_g(i: u32) -> u32 {
  i * 2
}

fn main() -> u32 {
  apply_both(my_f, my_g, 5)
}

const_assert!(main() == 12);
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

// TODO(erinzmoore): Support this case.
TEST(TypecheckV2FunctionTest, DISABLED_MultipleFunctionalParams) {
  EXPECT_THAT(
      R"(
fn apply_both(f: fn(u32) -> u32, g: fn(u32) -> u32, x: u32) -> u32 {
  g(f(x))
}

fn main() -> u32 {
  apply_both(|i| -> u32 { i + 1 }, |i| -> u32 { i * 2 }, 5)
}

const_assert!(main() == 12);
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

// TODO(erinzmoore): Support this case.
TEST(TypecheckV2FunctionTest, DISABLED_ParametricFunctionWithFunctionalParam) {
  EXPECT_THAT(
      R"(
fn apply<N: u32>(f: fn(uN[N]) -> uN[N], x: uN[N]) -> uN[N] {
  f(x)
}

const ONE = apply(|i| -> u16 { i + 1 }, u16:5);
const TWO = apply(|i| -> u24 { i + 1 }, u24:5);
const_assert!(ONE == u16:6);
const_assert!(TWO == u24:6);
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("ONE", "uN[16]"),
                              HasNodeWithType("TWO", "uN[24]"))));
}

TEST(TypecheckV2FunctionTest, FunctionalParamReturningUnit) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32), x: u32) {
  f(x)
}

fn main() {
  apply(|i| -> () { () }, 5)
}
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> ()")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamArgTypeMismatch) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(|i: u16| -> u32 { i as u32 }, 5)
}
)",
      TypecheckFails(HasSizeMismatch("u16", "u32")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamReturnTypeMismatch) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(|i| -> u16 { i as u16 }, 5)
}
)",
      TypecheckFails(HasSizeMismatch("u16", "u32")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamPassedNonFunction) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(u32:1, 5)
}
)",
      TypecheckFails(HasTypeMismatch("(u32) -> u32", "u32")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamArgCountMismatch) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn main() -> u32 {
  apply(|i, j| -> u32 { i + j }, 5)
}
)",
      TypecheckFails(HasSubstr("Expected 1 argument(s) but got 2.")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamCalledWithWrongArgType) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32) -> u32, x: u16) -> u32 {
  f(x)
}
)",
      TypecheckFails(HasSizeMismatch("u16", "u32")));
}

TEST(TypecheckV2FunctionTest, FunctionalParamPreservesOriginalAstParentage) {
  XLS_ASSERT_OK_AND_ASSIGN(TypecheckResult result, TypecheckV2(R"(
fn apply(f: fn(u32) -> u32, x: u32) -> u32 {
  f(x)
}

fn add_one(x: u32) -> u32 {
  x + 1
}

fn main() -> u32 {
  apply(add_one, 5)
}
)"));
  std::optional<Function*> apply_fn = result.tm.module->GetFunction("apply");
  ASSERT_TRUE(apply_fn.has_value());
  const Param* f_param = (*apply_fn)->params()[0];
  EXPECT_EQ(f_param->name_def()->parent(), f_param);
  const auto* fn_type =
      f_param->type_annotation()->AsAnnotation<FunctionTypeAnnotation>();
  EXPECT_EQ(fn_type->param_types()[0]->parent(), fn_type);
  EXPECT_EQ(fn_type->return_type()->parent(), fn_type);
}

TEST(TypecheckV2FunctionTest, FunctionalParamReturningEnumWithColonRefArg) {
  EXPECT_THAT(
      R"(
enum MyEnum : u2 {
  A = 0,
  B = 1,
}

struct S {}

impl S {
  fn make_enum(x: u2) -> MyEnum {
    if x == 0 { MyEnum::A } else { MyEnum::B }
  }
}

fn apply_enum(f: fn(u2) -> MyEnum, x: u2) -> MyEnum {
  f(x)
}

const R = apply_enum(S::make_enum, 1);
const_assert!(R == MyEnum::B);
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("R", "MyEnum"),
                HasNodeWithType("S::make_enum", "(uN[2]) -> MyEnum"))));
}

TEST(TypecheckV2FunctionTest,
     FunctionalParamWithConstexprMethodAndStaticImplAttr) {
  EXPECT_THAT(
      R"(
struct S {
  x: u32,
}

impl S {
  fn add_x(self, y: u32) -> u32 {
    self.x + y
  }

  fn static_add_one(y: u32) -> u32 {
    y + 1
  }
}

fn apply(f: fn(u32) -> u32, y: u32) -> u32 {
  f(y)
}

const S_VAL = S { x: 2 };
const_assert!(apply(S_VAL.add_x, 5) == 7);
const_assert!(apply(S_VAL.static_add_one, 5) == 6);
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("apply(S_VAL.add_x, 5)", "uN[32]"),
                HasNodeWithType("apply(S_VAL.static_add_one, 5)", "uN[32]"))));
}

TEST(TypecheckV2FunctionTest,
     FunctionalParamReturningUnitWithImplicitLambdaReturn) {
  EXPECT_THAT(
      R"(
fn apply(f: fn(u32), x: u32) {
  f(x)
}

fn main() {
  apply(|i| (), 5)
}
)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> ()")));
}

TEST(TypecheckV2FunctionTest,
     ParametricFunctionWithAliasEnumParametricDefault) {
  XLS_EXPECT_OK(TypecheckV2(
      R"(
enum MyEnum : u2 {
  A = 0,
  B = 1,
}

type MyEnumAlias = MyEnum;

fn foo<N: u32, E: MyEnumAlias = {MyEnumAlias::A}>(x: uN[N]) -> MyEnumAlias {
  E
}

const X = foo<32>(5);
const_assert!(X == MyEnum::A);
)"));
}

TEST(TypecheckV2FunctionTest, TwoFunctionWrappersForParametricStruct) {
  XLS_EXPECT_OK(TypecheckV2(R"(
struct Foo<U:u32> {}
impl Foo<U> {
    fn get_u(self) -> u32 { U }
}

fn fun_1<P:u32>() -> u32 {
    let x = Foo<P>{};
    x.get_u()
}

fn fun_2<P:u32>() -> u32 {
    let x = Foo<P>{};
    x.get_u()
}

const_assert!(fun_1<8>() == 8);
const_assert!(fun_2<8>() == 8);
)"));
}

// Generates a DSLX module whose `compute` function chains `depth` non-constexpr
// `let` bindings into a DAG (`x_i = (x_{i-1} ^ x_{i-1}) + (x_{i-2} ^ x_{i-1})`)
// and feeds them into nested invocations inside parametric `update(...)` calls.
// When `in_block_arg` is true, the `let` DAG is placed inside an unconverted
// block argument to `update(...)` so `ConvertConstantsReferencedUnder` also
// exercises out-of-order declaration conversion.
std::string GenerateChainedLetDagProgram(int64_t depth,
                                         bool in_block_arg = false) {
  CHECK_GE(depth, 4);
  std::string lets = "  let x0 = seed;\n  let x1 = (x0 ^ x0) + (x0 ^ x0);\n";
  for (int64_t i = 2; i < depth; ++i) {
    absl::StrAppendFormat(&lets, "  let x%d = (x%d ^ x%d) + (x%d ^ x%d);\n", i,
                          i - 1, i - 1, i - 2, i - 1);
  }
  const int64_t last = depth - 1;
  if (in_block_arg) {
    return absl::StrFormat(R"(fn id(x: u32) -> u32 { x }

fn compute(arr: u32[4], seed: u32) -> u32[4] {
  let res = update(arr, u32:0, {
%s    id(x%d ^ x%d)
  });
  res
}
)",
                           lets, last, last - 1);
  }
  return absl::StrFormat(R"(fn id(x: u32) -> u32 { x }

fn compute(arr: u32[4], seed: u32) -> u32[4] {
%s  let a0 = update(arr, u32:0, id(x%d));
  let a1 = update(a0, u32:1, id(x%d ^ x%d));
  let a2 = update(a1, u32:2, id(x%d ^ x%d));
  let res = update(a2, u32:3, id(x%d ^ x%d));
  res
}
)",
                         lets, last, last, last - 1, last, last - 2, last,
                         last - 3);
}

class ChainedLetDagDepthTest : public ::testing::TestWithParam<int64_t> {};

TEST_P(ChainedLetDagDepthTest, ChainedLetDagFeedingParametricInvocations) {
  const int64_t depth = GetParam();
  const int64_t last = depth - 1;
  EXPECT_THAT(GenerateChainedLetDagProgram(depth, /*in_block_arg=*/false),
              TypecheckSucceeds(HasNodeWithType(
                  absl::StrFormat("let res = update(a2, u32:3, id(x%d ^ x%d));",
                                  last, last - 3),
                  "uN[32][4]")));
}

TEST_P(ChainedLetDagDepthTest,
       ChainedLetDagInsideBlockArgOfParametricInvocation) {
  const int64_t depth = GetParam();
  EXPECT_THAT(GenerateChainedLetDagProgram(depth, /*in_block_arg=*/true),
              TypecheckSucceeds(HasNodeWithType("res", "uN[32][4]")));
}

INSTANTIATE_TEST_SUITE_P(ChainedLetDagDepths, ChainedLetDagDepthTest,
                         ::testing::Values(32, 256, 1024));

void BM_ChainedLetDagFeedingParametricInvocations(benchmark::State& state) {
  const std::string program = GenerateChainedLetDagProgram(state.range(0));
  for (auto _ : state) {
    XLS_ASSERT_OK_AND_ASSIGN(TypecheckResult result, TypecheckV2(program));
    benchmark::DoNotOptimize(result.tm.module);
  }
}
BENCHMARK(BM_ChainedLetDagFeedingParametricInvocations)
    ->DenseRange(4, 14, 2)
    ->Range(16, 1024);

}  // namespace
}  // namespace xls::dslx
