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

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status_matchers.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/type_system/typecheck_test_utils.h"
#include "xls/dslx/type_system_v2/matchers.h"
#include "xls/dslx/virtualizable_file_system.h"

namespace xls::dslx {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::HasSubstr;

TEST(TypecheckV2BuiltinTest, AndReduce) {
  EXPECT_THAT("const Y = and_reduce(u6:3);",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[1]")));
}

TEST(TypecheckV2BuiltinTest, ArrayRevExplicit) {
  EXPECT_THAT("const Y = array_rev<u6, 4>([1, 2, 3, 4]);",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[6][4]")));
}

TEST(TypecheckV2BuiltinTest, ArrayRevSizeMismatch) {
  EXPECT_THAT("const Y = array_rev<u6, 3>([u6:1, u6:2, u6:3, u6:4]);",
              TypecheckFails(HasSizeMismatch("u6[3]", "u6[4]")));
}

TEST(TypecheckV2BuiltinTest, ArrayRevElementMismatch) {
  EXPECT_THAT("const Y = array_rev<u6, 3>([1, 2, 3, 4]);",
              TypecheckFails(HasSizeMismatch("u6[3]", "u3[4]")));
}

TEST(TypecheckV2BuiltinTest, ArrayRevImplicitElementType) {
  EXPECT_THAT("const Y = array_rev([1, 2, 3, 4]);",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[3][4]")));
}

TEST(TypecheckV2BuiltinTest, ArrayRevImplicit) {
  EXPECT_THAT("const Y = array_rev([u32:1, u32:2, u32:3, u32:4]);",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32][4]")));
}

TEST(TypecheckV2BuiltinTest, ArraySizeExplicit) {
  EXPECT_THAT("const Y = array_size<u32, 4>([u32:1, u32:2, u32:3, u32:4]);",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ArraySizeArraySizeMismatch) {
  EXPECT_THAT("const Y = array_size<u32, 3>([u32:1, u32:2, u32:3, u32:4]);",
              TypecheckFails(HasSizeMismatch("u32[3]", "u32[4]")));
}

TEST(TypecheckV2BuiltinTest, ArraySizeElementBitsMismatch) {
  EXPECT_THAT("const Y = array_size<u31, 4>([u32:1, u32:2, u32:3, u32:4]);",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, ArraySizeImplicit) {
  EXPECT_THAT("const Y = array_size([1, 2, 3, 4]);",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ArraySliceAllImplicitSizes) {
  EXPECT_THAT(R"(
  const TM = [u16:1, u16:2, u16:3, u16:4];
  const TP = [u16:0, u16:0, u16:0];
  const Y = array_slice(TM, u32:10, TP);
  )",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[16][3]")));
}

TEST(TypecheckV2BuiltinTest, ArraySliceSomeImplicitSizes) {
  EXPECT_THAT(R"(
  const TM = [u16:1, u16:2, u16:3, u16:4];
  const TP = [u16:0, u16:0, u16:0];
  const Y = array_slice<u16>(TM, u32:10, TP);
  )",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[16][3]")));
}

TEST(TypecheckV2BuiltinTest, ArraySliceExplicitSizes) {
  EXPECT_THAT(R"(
  const TM = [u16:1, u16:2, u16:3, u16:4];
  const TP = [u16:0, u16:0, u16:0];
  const Y = array_slice<u16, 4, 32, 3>(TM, u32:10, TP);
  )",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[16][3]")));
}

TEST(TypecheckV2BuiltinTest, AssertEqExplicitParametricType) {
  EXPECT_THAT(R"(
fn f(x: u32, y: u32) {
  assert_eq<u32>(x, y);
}
)",
              TypecheckSucceeds(HasNodeWithType("x", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, AssertEqWithTokenTupleFails) {
  EXPECT_THAT("fn f(a: (token,), b: (token,)) { assert_eq(a, b); }",
              TypecheckFails(HasSubstr(
                  "'assert_eq' requires operands that support equality")));
}

TEST(TypecheckV2BuiltinTest, AssertNeWithTokenFails) {
  EXPECT_THAT("fn f(a: token, b: token) { assert_ne(a, b); }",
              TypecheckFails(HasSubstr(
                  "'assert_ne' requires operands that support equality")));
}

TEST(TypecheckV2BuiltinTest, AssertEqExplicitParametricTypeConstants) {
  EXPECT_THAT(R"(
fn f() {
  assert_eq<u32>(u32:1, u32:2);
}
)",
              TypecheckSucceeds(HasNodeWithType("u32:1", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, AssertEqExplicitParametricTypeSecondMismatch) {
  EXPECT_THAT(R"(
fn f(x: u32, y: u31) {
  assert_eq<u32>(x, y);
}
)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, AssertEqExplicitParametricTypeFirstMismatch) {
  EXPECT_THAT(R"(
fn f(x: u31, y: u32) {
  assert_eq<u32>(x, y);
}
)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, AssertEqExplicitParametricTypeBothMismatch) {
  EXPECT_THAT(R"(
fn f(x: u31, y: u31) {
  assert_eq<u32>(x, y);
}
)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, AssertEqExplicitParametricTypeNotAtype) {
  EXPECT_THAT(
      R"(
fn f(x: u32, y: u32) {
  assert_eq<u32:33>(x, y);
}
)",
      TypecheckFails(HasSubstr("Expected parametric type, saw `u32:33`")));
}

TEST(TypecheckV2BuiltinTest, AssertEqImplicitParametricType) {
  EXPECT_THAT(R"(
fn f(x: u32, y: u32) {
  assert_eq(x, y);
}
)",
              TypecheckSucceeds(HasNodeWithType("x", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, AssertEqImplicitParametricTypeTuple) {
  EXPECT_THAT(R"(
fn f(x: (u32), y: (u32)) {
  assert_eq(x, y);
}
)",
              TypecheckSucceeds(HasNodeWithType("x", "(uN[32])")));
}

TEST(TypecheckV2BuiltinTest, AssertEqImplicitParametricTypeMismatch) {
  EXPECT_THAT(R"(
fn f(x: u32, y: u31) {
  assert_eq(x, y);
}
)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, AssertEqImplicitParametricTypeMismatchTuple) {
  EXPECT_THAT(R"(
fn f(x: u32, y: (u31)) {
  assert_eq(x, y);
}
)",
              TypecheckFails(HasTypeMismatch("(u31,)", "u32")));
}

TEST(TypecheckV2BuiltinTest, AssertEqEnum) {
  EXPECT_THAT(
      R"(
enum E { A = 0, B = 1 }
fn f() {
  assert_eq(E::A, E::A);
}
)",
      TypecheckSucceeds(HasNodeWithType("assert_eq", "(E, E) -> ()")));
}

TEST(TypecheckV2BuiltinTest, AssertEqWithAutoLiteralFirst) {
  EXPECT_THAT(
      R"(
fn f() {
  let foo = u32:5;
  assert_eq(0, foo);
}
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("0", "uN[32]"),
                HasNodeWithType("assert_eq", "(uN[32], uN[32]) -> ()"))));
}

TEST(TypecheckV2BuiltinTest, AssertEqWithOnlyAutoLiteralsFails) {
  EXPECT_THAT(
      R"(
fn f() {
  assert_eq(0, 0);
}
)",
      TypecheckFails(HasSubstr("Could not infer parametric")));
}

TEST(TypecheckV2BuiltinTest, AssertLt) {
  EXPECT_THAT(
      R"(
fn foo(x: u10) -> u10 {
  assert_lt(x, 25);
  x
}

const X = foo(10);
)",
      TypecheckSucceeds(HasNodeWithType("25", "uN[10]")));
}

TEST(TypecheckV2BuiltinTest, AssertNe) {
  EXPECT_THAT(
      R"(
fn foo(x: u10) -> u10 {
  assert_ne(x, 25);
  x
}

const X = foo(10);
)",
      TypecheckSucceeds(HasNodeWithType("25", "uN[10]")));
}

TEST(TypecheckV2BuiltinTest, AssertNeEnum) {
  EXPECT_THAT(
      R"(
enum E { A = 0, B = 1 }
fn f() {
  assert_ne(E::A, E::B);
}
)",
      TypecheckSucceeds(HasNodeWithType("assert_ne", "(E, E) -> ()")));
}

TEST(TypecheckV2BuiltinTest, AssertLe) {
  EXPECT_THAT(
      R"(
fn foo(x: u10) -> u10 {
  assert_le(x, 25);
  x
}

const X = foo(10);
)",
      TypecheckSucceeds(HasNodeWithType("25", "uN[10]")));
}

TEST(TypecheckV2BuiltinTest, AssertGt) {
  EXPECT_THAT(
      R"(
fn foo(x: u10) -> u10 {
  assert_gt(x, 25);
  x
}

const X = foo(10);
)",
      TypecheckSucceeds(HasNodeWithType("25", "uN[10]")));
}

TEST(TypecheckV2BuiltinTest, AssertGe) {
  EXPECT_THAT(
      R"(
fn foo(x: u10) -> u10 {
  assert_ge(x, 25);
  x
}

const X = foo(10);
)",
      TypecheckSucceeds(HasNodeWithType("25", "uN[10]")));
}

TEST(TypecheckV2BuiltinTest, AssertWithArray) {
  EXPECT_THAT(
      R"(
fn foo(x:u32) -> u32 {
  assert!(x>32, [1,2,3]);
  x
}

const X = foo(10);
)",
      TypecheckFails(HasSubstr(
          "The second argument to assert!() must be a label string.")));
}

TEST(TypecheckV2BuiltinTest, Assert) {
  EXPECT_THAT(
      R"(
fn foo(x:u32) -> u32 {
  assert!(x>32, "Failed");
  x
}

const X = foo(10);
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[32]"),
                              HasNodeWithType("\"Failed\"", "uN[8][6]"))));
}

TEST(TypecheckV2BuiltinTest, BitCount) {
  EXPECT_THAT(R"(
struct MyPoint { x: u32, y: u32 }

fn test_bit_count_size() {
    const x = bit_count<u32[4]>();
    const y = bit_count<bool>();
    const z = bit_count<MyPoint>();
})",
              TypecheckSucceeds(AllOf(HasNodeWithType("x", "uN[32]"),
                                      HasNodeWithType("y", "uN[32]"),
                                      HasNodeWithType("z", "uN[32]"))));
}

TEST(TypecheckV2BuiltinTest, BitCountMismatch) {
  EXPECT_THAT(R"(
const x: u31 = bit_count<u32[4]>();
)",
              TypecheckFails(HasSizeMismatch("u32", "u31")));
}

TEST(TypecheckV2BuiltinTest, BitCountImplicitIsIllegal) {
  EXPECT_THAT(R"(
const x: u31 = bit_count();
)",
              TypecheckFails(HasSubstr("Could not infer parametric")));
}

TEST(TypecheckV2Test, BitCountImportedEnum) {
  constexpr std::string_view kImported = R"(
pub enum X : u3 {
    A = 0
}
)";
  constexpr std::string_view kProgram = R"(
import imported;
const_assert!(bit_count<imported::X>() == 3);
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  XLS_EXPECT_OK(TypecheckV2(kProgram, "main", &import_data));
}

TEST(TypecheckV2BuiltinTest, BitSliceUpdate) {
  EXPECT_THAT(R"(const Y = bit_slice_update(u32:10, u33:11, u34:12);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, BitSliceUpdateError) {
  EXPECT_THAT(R"(const Y: u64 = bit_slice_update(u32:10, u33:11, u34:12);)",
              TypecheckFails(HasSizeMismatch("uN[32]", "u64")));
}

TEST(TypecheckV2BuiltinTest, CheckedCast) {
  EXPECT_THAT(R"(const Y = checked_cast<u32>(u31:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, CheckedCastExplicit) {
  EXPECT_THAT(R"(const Y = checked_cast<u32, u31>(u31:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, CheckedCastMismatch) {
  EXPECT_THAT(R"(const Y = checked_cast<u32, u31>(u32:3);)",
              TypecheckFails(HasSizeMismatch("u32", "u31")));
}

TEST(TypecheckV2BuiltinTest, CheckedCastImplicitDestinationFails) {
  // This (intentionally) fails the same way as v1.
  EXPECT_THAT(R"(const Y: u32 = checked_cast(u31:3);)",
              TypecheckFails(HasSubstr("Could not infer parametric(s): DEST")));
}

TEST(TypecheckV2BuiltinTest, CeilLog2) {
  EXPECT_THAT(R"(const Y = ceillog2(u8:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8]")));
}

TEST(TypecheckV2BuiltinTest, CeilLog2ConstexprPreservesWidth) {
  XLS_EXPECT_OK(TypecheckV2(R"(
const_assert!((ceillog2<3>)(u3:0) == u3:0);
const_assert!(map([u3:1, u3:5], ceillog2<3>) == [u3:0, u3:3]);
)"));
}

TEST(TypecheckV2BuiltinTest, Clz) {
  EXPECT_THAT(R"(const Y = clz(u8:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8]")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOr) {
  EXPECT_THAT(R"(const Y = configured_value_or("foo", u32:123);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrSigned) {
  EXPECT_THAT(R"(const Y = configured_value_or("foo", s32:-123);)",
              TypecheckSucceeds(HasNodeWithType("Y", "sN[32]")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrBool) {
  EXPECT_THAT(R"(const Y = configured_value_or("foo", true);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[1]")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrEnum) {
  EXPECT_THAT(R"(
enum MyEnum : u2 {
  A = 0,
  B = 1,
}
const Y = configured_value_or("foo", MyEnum::B);)",
              TypecheckSucceeds(HasNodeWithType("Y", "MyEnum")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrMismatch) {
  EXPECT_THAT(R"(const Y: u31 = configured_value_or("foo", u32:123);)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrMismatchSigned) {
  EXPECT_THAT(R"(const Y: s31 = configured_value_or("foo", s32:-123);)",
              TypecheckFails(HasSizeMismatch("s31", "s32")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrMismatchBool) {
  EXPECT_THAT(R"(const Y: u2 = configured_value_or("foo", true);)",
              TypecheckFails(HasSizeMismatch("u2", "bool")));
}

TEST(TypecheckV2BuiltinTest, ConfiguredValueOrMismatchEnum) {
  EXPECT_THAT(R"(
enum MyEnum : u2 {
  A = 0,
  B = 1,
}
enum OtherEnum : u2 {
  X = 0,
  Y = 1,
}
const Y: OtherEnum = configured_value_or("foo", MyEnum::B);)",
              TypecheckFails(HasTypeMismatch("OtherEnum", "MyEnum")));
}

TEST(TypecheckV2BuiltinTest, Ctz) {
  EXPECT_THAT(R"(const Y = ctz(u8:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8]")));
}

TEST(TypecheckV2BuiltinTest, Decode) {
  EXPECT_THAT(R"(const Y = decode<u2, u32:5>(u5:1);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, DecodeImplicitSize) {
  EXPECT_THAT(R"(const Y = decode<u2>(u5:1);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, DecodeXn) {
  EXPECT_THAT(R"(const Y = decode<xN[bool:0x0][2]>(u1:1);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, DecodeSizeMismatch) {
  EXPECT_THAT(R"(const Y: u3 = decode<u3, 2>(u1:1);)",
              TypecheckFails(HasSizeMismatch("u1", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, DecodeNotParametricType) {
  EXPECT_THAT(
      R"(
  const Y = decode<u32:31>(u5:1);)",
      TypecheckFails(HasSubstr("Expected parametric type, saw `u32:31`")));
}

TEST(TypecheckV2BuiltinTest, DecodeSignMismatch) {
  EXPECT_THAT(R"(const Y = decode<s3>(u1:1);)",
              TypecheckFails(HasSubstr(
                  "`decode` return type must be unsigned, saw `sN[3]`")));
}

TEST(TypecheckV2BuiltinTest, DecodeSignMismatchTypeAlias) {
  EXPECT_THAT(R"(
  type SIGNED=s3;
  const Y = decode<SIGNED>(u1:1);
  )",
              TypecheckFails(HasSubstr(
                  "`decode` return type must be unsigned, saw `sN[3]`")));
}

TEST(TypecheckV2BuiltinTest, DecodeRequiresParametric) {
  EXPECT_THAT(R"(const Y = decode(u1:1);)",
              TypecheckFails(HasSubstr("Could not infer parametric")));
}

TEST(TypecheckV2BuiltinTest, DecodeRequiresParametricEvenWithTarget) {
  // TIV2 can't use return types to infer parametrics.
  EXPECT_THAT(R"(const Y: u32 = decode(u1:1);)",
              TypecheckFails(HasSubstr("Could not infer parametric")));
}

TEST(TypecheckV2BuiltinTest, DecodeToStructError) {
  EXPECT_THAT(R"(
  struct S {}
  const Y = decode<S>(u5:1);)",
              TypecheckFails(HasSubstr(
                  "`decode` return type must be a bits type, saw `S {}`")));
}

TEST(TypecheckV2BuiltinTest, Encode) {
  EXPECT_THAT(R"(const Y = encode(u32:0xbeef);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[5]")));
}

TEST(TypecheckV2BuiltinTest, EncodeSizeMismatch) {
  EXPECT_THAT(R"(const Y:u32 = encode(u32:0xbeef);)",
              TypecheckFails(HasSizeMismatch("u32", "uN[5]")));
}

TEST(TypecheckV2BuiltinTest, EncodeExplicitParametrics) {
  EXPECT_THAT(R"(const Y = encode<u32:32, u32:5>(u32:0xbeef);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[5]")));
}

TEST(TypecheckV2BuiltinTest, EncodeExplicitResultWidthMismatch) {
  EXPECT_THAT(R"(
fn g(x: bool) -> u2 {
  signex(x, encode<2, 2>(u2:1)) as u2
}
const K = g(true);
pub fn f(x: bool) -> bool { g(x) == K }
)",
              TypecheckFails(HasSubstr(
                  "`encode` result width must be 1 for input width 2, got 2")));
}

TEST(TypecheckV2BuiltinTest, EncodeOfEncode) {
  EXPECT_THAT(R"(
const X0 = encode(u32:0x00010000);
const X1 = encode(X0);
const X2 = encode(X1);
)",
              TypecheckSucceeds(HasNodeWithType("X2", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, ParenthesizedEncodeWrongResultWidth) {
  EXPECT_THAT(R"(const Y = (encode<2, 2>)(u2:1);)",
              TypecheckFails(HasSubstr(
                  "`encode` result width must be 1 for input width 2, got 2")));
}

TEST(TypecheckV2BuiltinTest, ParenthesizedOneHotWrongResultWidth) {
  EXPECT_THAT(
      R"(const Y = (one_hot<2, 2>)(u2:1, true);)",
      TypecheckFails(HasSubstr(
          "`one_hot` result width must be 3 for input width 2, got 2")));
}

TEST(TypecheckV2BuiltinTest, ParenthesizedEncodeMatchingResultWidth) {
  EXPECT_THAT(R"(
const Y = (encode<3, 2>)(u3:4);
const_assert!(Y == u2:2);
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, RepeatedBuiltinSpecialization) {
  EXPECT_THAT(
      R"(fn f(x: u2) -> u1 { (encode<2, 2>)<2, 1>(x) })",
      TypecheckFails(HasSubstr("Function already has explicit parametrics.")));
  EXPECT_THAT(
      R"(const Y = map([u2:1], (encode<2, 2>)<2, 1>);)",
      TypecheckFails(HasSubstr("Function already has explicit parametrics.")));
}

TEST(TypecheckV2BuiltinTest, ElementCountArray) {
  EXPECT_THAT(R"(
const Y = element_count<u32[4]>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountIsSetCorrectly) {
  EXPECT_THAT(R"(
const Y = element_count<u32[4]>();
const Z: u32[Y] = [1, ...];
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("Y", "uN[32]"),
                                      HasNodeWithType("Z", "uN[32][4]"))));
}

TEST(TypecheckV2BuiltinTest, ElementCount2DArray) {
  EXPECT_THAT(R"(
const Y = element_count<u32[4][u32:5]>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountBool) {
  EXPECT_THAT(R"(
const Y = element_count<bool>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountUN) {
  EXPECT_THAT(R"(
const Y = element_count<uN[64]>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountBits) {
  EXPECT_THAT(R"(
const Y = element_count<u32>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountStruct) {
  EXPECT_THAT(R"(
struct MyPoint { x: u32, y: u32 }
const Y = element_count<MyPoint>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountStructArray) {
  EXPECT_THAT(R"(
struct MyPoint { x: u32, y: u32 }
const Y = element_count<MyPoint[2]>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountParametricArg) {
  EXPECT_THAT(R"(
fn f<N:u32>() -> u32 {
  element_count<u32[N]>()
}
const Y = f<10>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountMissingParametric) {
  EXPECT_THAT(
      R"(
fn f<N:u32>() -> u32 {
  element_count<u32[M]>()
}
const Y = f<10>();
)",
      TypecheckFails(HasSubstr(R"(Cannot find a definition for name: "M")")));
}

TEST(TypecheckV2BuiltinTest, ElementCountMissingParam) {
  EXPECT_THAT(R"(const Y: u32 = element_count();)",
              TypecheckFails(HasSubstr(R"(Could not infer parametric(s): T)")));
}

TEST(TypecheckV2BuiltinTest, ElementCountParametricStruct) {
  EXPECT_THAT(R"(
struct T<N: u32> {
  a: uN[N],
  b: u32
}
const Y = element_count<T<u32:4>>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountAlias) {
  EXPECT_THAT(R"(
struct S {
  b: u32
}
type A=S;

const Y = element_count<A>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

// This fails with nullptr in Concretize
TEST(TypecheckV2BuiltinTest, DISABLED_ElementCountParametricAlias) {
  EXPECT_THAT(R"(
struct T<N: u32> {
  a: uN[N],
  b: u32
}
type A=T;

const Y = element_count<A<u32:4>>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountInstantiatedAlias) {
  EXPECT_THAT(R"(
struct T<N: u32> {
  a: uN[N],
  b: u32
}
type A=T<u32:4>;

const Y = element_count<A>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountTuple) {
  EXPECT_THAT(R"(const Y = element_count<(u32, bool)>();)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, ElementCountUnit) {
  EXPECT_THAT(R"(const Y = element_count<()>();)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2Test, ElementCountImportedType) {
  constexpr std::string_view kImported = R"(
pub type T = u32[10];
)";
  constexpr std::string_view kProgram = R"(
import imported;
const_assert!(element_count<imported::T>() == 10);
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  XLS_EXPECT_OK(TypecheckV2(kProgram, "main", &import_data));
}

TEST(TypecheckV2BuiltinTest, Fail) {
  EXPECT_THAT(
      R"(
fn f() {
  let true_result = fail!("t", true);
  let false_result = fail!("f", u2:0);
}
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("true_result", "uN[1]"),
                              HasNodeWithType("false_result", "uN[2]"))));
}

TEST(TypecheckV2BuiltinTest, FailExplicitParametrics) {
  EXPECT_THAT(
      R"(
fn f() {
  let true_result = fail!<1, u1>("t", true);
  let false_result = fail!<1, u2>("f", u2:0);
}
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("true_result", "uN[1]"),
                              HasNodeWithType("false_result", "uN[2]"))));
}

TEST(TypecheckV2BuiltinTest, FailConstExpr) {
  EXPECT_THAT(
      R"(
fn f() -> bool {
  fail!("Fail", 1 > 0)
}
)",
      TypecheckSucceeds(HasNodeWithType("f", "() -> uN[1]")));
}

TEST(TypecheckV2BuiltinTest, Gate) {
  EXPECT_THAT(R"(const Y = gate!(true, u32:123);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, GateMismatch) {
  EXPECT_THAT(R"(const Y = gate!<u31>(true, u32:123);)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, GateReturnTypeMismatch) {
  EXPECT_THAT(R"(const Y:u31 = gate!(true, u32:123);)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, MapTooFewArguments) {
  EXPECT_THAT(R"(const Y = map([u32:1]);)",
              TypecheckFails(HasSubstr(R"(Expected 2 argument(s) but got 1)")));
}

TEST(TypecheckV2BuiltinTest, MapTooManyArguments) {
  EXPECT_THAT(R"(const Y = map([u32:1], ctz, ctz);)",
              TypecheckFails(HasSubstr(R"(Expected 2 argument(s) but got 3)")));
}

TEST(TypecheckV2BuiltinTest, MapFirstArgNotArray) {
  EXPECT_THAT(
      R"(
const X = true;
const Y = map(X, ctz);)",
      TypecheckFails(HasSubstr("not an array")));
}

TEST(TypecheckV2BuiltinTest, MapSecondArgConstant) {
  EXPECT_THAT(
      R"(const Y = map([u32:1], u32:0);)",
      TypecheckFails(HasSubstr(R"(An invocation callee must be a function)")));
}

TEST(TypecheckV2BuiltinTest, MapSecondArgNotFn) {
  EXPECT_THAT(
      R"(
const X = u32:0;
const Y = map([u32:1], X);)",
      TypecheckFails(HasSubstr(R"(Invocation callee `X` is not a function)")));
}

TEST(TypecheckV2BuiltinTest, Map) {
  EXPECT_THAT(
      R"(
fn to_zero_31(x: uN[32]) -> uN[31] { u31:0 }
const Y = map([u32:2], to_zero_31);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[31][1]")));
}

TEST(TypecheckV2BuiltinTest, MapOverArrayFromStackedParametricCall) {
  EXPECT_THAT(
      R"(
#![feature(generics)]
fn foo<N: u32, T: type>(a: T) -> T[N] { [a, ...] }
fn id<T: type>(a: T) -> T { a }
const X = map(foo<5>(u32:3), id);
  )",
      TypecheckSucceeds(HasNodeWithType("X", "uN[32][5]")));
}

TEST(TypecheckV2BuiltinTest, MapSizeMismatch) {
  EXPECT_THAT(
      R"(
fn to_zero_31(x: uN[32]) -> uN[31] { u31:0 }
const Y = map([u30:2], to_zero_31);
)",
      TypecheckFails(HasSizeMismatch("u30", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, MapArgMismatch) {
  EXPECT_THAT(
      R"(
fn to_zero_31(x: uN[32], y: u32) -> uN[31] { u31:0 }
const Y = map([u32:2], to_zero_31);
)",
      TypecheckFails(HasSubstr(R"(Expected 1 argument(s) but got 2)")));
}

// This isn't allowed in v1, and will not be allowed in v2 either, because the
// "F" type needs to be (T)->U which is not expressible currently in DSLX.
TEST(TypecheckV2BuiltinTest, MapWithParametricsForbidden) {
  EXPECT_THAT(
      R"(
fn to_zero_31(x: uN[32]) -> u31 { u31:0 }
const Y = map<u31, u32, u32:1>([u32:1], to_zero_31);
)",
      TypecheckFails(
          HasSubstr(R"(Expected 0 parametric arguments to `map` but got 3)")));
}

TEST(TypecheckV2BuiltinTest, MapSameFunctionDifferentArraySize) {
  EXPECT_THAT(
      R"(
fn to_zero_31(x: uN[32]) -> u31 { u31:0 }
const Y = map([u32:1], to_zero_31);
const Z = map([u32:2, u32:3], to_zero_31);
)",
      TypecheckSucceeds(AllOf(HasNodeWithType("Y", "uN[31][1]"),
                              HasNodeWithType("Z", "uN[31][2]"))));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperExplicit) {
  EXPECT_THAT(
      R"(
fn identity<IDENT_N: u32>(input: uN[IDENT_N]) -> uN[IDENT_N] { input }
fn f() -> u30[2] {
  map([u30:5, u30:6], identity<u32:30>)
}
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("f", "() -> uN[30][2]"),
                HasNodeWithType("identity<u32:30>", "(uN[30]) -> uN[30]"))));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperImplied) {
  EXPECT_THAT(
      R"(
fn identity<IDENT_N: u32>(input: uN[IDENT_N]) -> uN[IDENT_N] { input }
fn f() -> u30[2] {
  map([u30:5, u30:6], identity)
}
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("f", "() -> uN[30][2]"),
                HasNodeWithType("identity", "(uN[30]) -> uN[30]"))));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperImpliedConst) {
  EXPECT_THAT(
      R"(
fn identity<IDENT_N: u32>(input: uN[IDENT_N]) -> uN[IDENT_N] { input }
const Y = map([u30:5, u30:6], identity);
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("Y", "uN[30][2]"),
                HasNodeWithType("identity", "(uN[30]) -> uN[30]"))));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperExplicitConstExpr) {
  EXPECT_THAT(
      R"(
fn one<M: u32>(input: uN[M]) -> uN[M] { uN[M]:1 }
const Y = map([u30:5, u30:6], one<u32:30>);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[30][2]")));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperBuiltin) {
  EXPECT_THAT(
      R"(
const Y = map([u30:5, u30:6], rev<u32:30>);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[30][2]")));
}

TEST(TypecheckV2BuiltinTest, MapEncodeExplicitResultWidthMismatch) {
  EXPECT_THAT(R"(const K: u2[1] = map([u2:1], encode<2, 2>);)",
              TypecheckFails(HasSubstr(
                  "`encode` result width must be 1 for input width 2, got 2")));
}

TEST(TypecheckV2BuiltinTest, MapEncodeMatchingExplicitResultWidth) {
  EXPECT_THAT(R"(fn f(x: u2) -> u1[1] { map([x], encode<2, 1>) })",
              TypecheckSucceeds(HasNodeWithType("f", "(uN[2]) -> uN[1][1]")));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperExplicitReturnParametric) {
  EXPECT_THAT(
      R"(
fn mapper<IDENT_IN: u32, IDENT_OUT: u32>(input: uN[IDENT_IN]) -> uN[IDENT_OUT] {
  zero!<uN[IDENT_OUT]>()
}

fn f() -> u31[2] {
  map([u30:5, u30:6], mapper<u32:30, u32:31>)
}
)",
      TypecheckSucceeds(AllOf(
          HasNodeWithType("f", "() -> uN[31][2]"),
          HasNodeWithType("mapper<u32:30, u32:31>", "(uN[30]) -> uN[31]"))));
}

TEST(TypecheckV2BuiltinTest, MapParametricMapperImpliedConstWithHint) {
  EXPECT_THAT(
      R"(
fn identity<N: u32>(input: uN[N]) -> uN[N] { input }
const Y: u30[1] = map([u30:5], identity);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[30][1]")));
}

TEST(TypecheckV2BuiltinTest, MapParametricBuiltinMapperImpliedConst) {
  EXPECT_THAT(R"(const Y = map([u32:1], ctz);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32][1]")));
}

TEST(TypecheckV2BuiltinTest, MapWithAttrInvocation) {
  EXPECT_THAT(
      R"(
struct S {
 x: u32
}

impl S {
  fn add(self, i: u32) -> u32 {
    self.x + i
  }
}

fn main() -> u32 {
  let s = u32:5;
  let arr = map(u32:0..5, S { x: s }.add);
  arr[2]
}

const_assert!(main() == 7);

)",
      TypecheckSucceeds(HasNodeWithType("main", "() -> uN[32]")));
}

TEST(TypecheckV2BuiltinTest, MapWithElementInstanceMethod) {
  EXPECT_THAT(
      R"(
struct S {
  x: u32
}

impl S {
  fn plus1(self) -> u32 {
    self.x + 1
  }
}

const Y = map([S { x: 10 }, S { x: 1 }, S { x: 5 }], S::plus1);
const_assert!(Y == [u32:11, 2, 6]);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, MapWithStaticImplFunction) {
  EXPECT_THAT(
      R"(
struct S {}

impl S {
  fn plus1(x: u32) -> u32 {
    x + 1
  }
}

const Y = map([u32: 10, 1, 5], S::plus1);
const_assert!(Y == [u32:11, 2, 6]);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, MapWithAuxiliaryObjectMethod) {
  EXPECT_THAT(
      R"(
struct S {
  x: u32
}

impl S {
  fn plus(self, y: u32) -> u32 {
    self.x + y
  }
}

const inst = S { x: 10 };
const Y = map([u32: 10, 1, 5], inst.plus);
const_assert!(Y == [u32:20, 11, 15]);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, OneHot) {
  EXPECT_THAT(R"(const Y = one_hot(u32:2, true);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[33]")));
}

TEST(TypecheckV2BuiltinTest, OneHotExplicitParametrics) {
  EXPECT_THAT(R"(const Y = one_hot<2, 3>(u2:0, true);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[3]")));
}

TEST(TypecheckV2BuiltinTest, OneHotExplicitResultWidthMismatch) {
  EXPECT_THAT(
      R"(fn f(x: u2) -> u2 { one_hot<2, 2>(x, true) })",
      TypecheckFails(HasSubstr(
          "`one_hot` result width must be 3 for input width 2, got 2")));
}

TEST(TypecheckV2BuiltinTest, MyOneHot) {
  EXPECT_THAT(R"(
fn my_one_hot<N: u32, M:u32={N+1}>(x: uN[N], y: u1) -> uN[M] {
  zero!<uN[M]>()
}

const Y = my_one_hot(u32:2, true);
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[33]")));
}

TEST(TypecheckV2BuiltinTest, OneHotSel) {
  EXPECT_THAT(R"(const Y = one_hot_sel(2, [s10:1, s10:2]);)",
              TypecheckSucceeds(HasNodeWithType("Y", "sN[10]")));
}

TEST(TypecheckV2BuiltinTest, OrReduce) {
  EXPECT_THAT(R"(const Y = or_reduce(u6:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[1]")));
}

TEST(TypecheckV2BuiltinTest, OrReduceError) {
  EXPECT_THAT(R"(const Y: u32 = or_reduce(u6:3);)",
              TypecheckFails(HasSizeMismatch("u1", "u32")));
}

TEST(TypecheckV2BuiltinTest, PrioritySel) {
  EXPECT_THAT(R"(const Y = priority_sel(2, [s10:1, s10:2], s10:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "sN[10]")));
}

TEST(TypecheckV2BuiltinTest, RevWithParametric) {
  EXPECT_THAT(R"(const Y = rev<u32:8>(u8:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8]")));
}

TEST(TypecheckV2BuiltinTest, RevWithParametricMismatch) {
  EXPECT_THAT(R"(const Y = rev<u32:8>(u6:3);)",
              TypecheckFails(HasSizeMismatch("uN[8]", "u6")));
}

TEST(TypecheckV2BuiltinTest, RevMismatch) {
  EXPECT_THAT(R"(const Y:u32 = rev(u6:3);)",
              TypecheckFails(HasSizeMismatch("u32", "uN[6]")));
}

TEST(TypecheckV2BuiltinTest, RevWithoutParametric) {
  EXPECT_THAT(R"(
const X = rev(u32:3);
const Y = rev(u8:3);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[32]"),
                                      HasNodeWithType("Y", "uN[8]"))));
}

TEST(TypecheckV2BuiltinTest, RevWithArithmetic) {
  EXPECT_THAT(R"(
const Y = rev(u8:3);
const Z = rev(Y) + 1;
)",
              TypecheckSucceeds(HasNodeWithType("rev(Y) + 1", "uN[8]")));
}

TEST(TypecheckV2BuiltinTest, RevIndex) {
  EXPECT_THAT(R"(
const X:uN[32][4] = [1,2,3,4];
const Y = X[rev(u32:0)];
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "uN[32][4]"),
                                      HasNodeWithType("Y", "uN[32]"))));
}

TEST(TypecheckV2BuiltinTest, RevArraySizeMismatch) {
  EXPECT_THAT(R"(const X:uN[rev(u2:1)][4] = [1,2,1,2];)",
              TypecheckFails(HasSizeMismatch("u32", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, RevArraySizeOK) {
  EXPECT_THAT(R"(
  // Should reverse to u32:2
const X:uN[rev(u32:0b1000000000000000000000000000000)][4] = [1,2,1,2];
)",
              TypecheckSucceeds(HasNodeWithType("X", "uN[2][4]")));
}

TEST(TypecheckV2BuiltinTest, RevTwiceArraySizeOK) {
  EXPECT_THAT(R"(
const X:uN[rev(rev(u32:2))][4] = [1,2,1,2];
)",
              TypecheckSucceeds(HasNodeWithType("X", "uN[2][4]")));
}

TEST(TypecheckV2BuiltinTest, SignEx) {
  EXPECT_THAT(R"(
const X = signex(s16:10, s16:0);
const Y = signex(u16:10, s32:0);
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("X", "sN[16]"),
                                      HasNodeWithType("Y", "sN[32]"))));
}

TEST(TypecheckV2BuiltinTest, Smulp) {
  EXPECT_THAT(R"(const Y = smulp(s16:10, s16:20);)",
              TypecheckSucceeds(HasNodeWithType("Y", "(uN[16], uN[16])")));
}

TEST(TypecheckV2BuiltinTest, Trace) {
  EXPECT_THAT(R"(const Y = trace!(u32:123);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, TraceMismatchedParamType) {
  EXPECT_THAT(R"(const Y = trace!<u31>(u32:123);)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, TraceMismatchedReturnType) {
  EXPECT_THAT(R"(const Y: u31 = trace!(u32:123);)",
              TypecheckFails(HasSizeMismatch("u31", "u32")));
}

TEST(TypecheckV2BuiltinTest, Umulp) {
  EXPECT_THAT(R"(const Y = umulp(u16:10, u16:20);)",
              TypecheckSucceeds(HasNodeWithType("Y", "(uN[16], uN[16])")));
}

TEST(TypecheckV2BuiltinTest, Update) {
  EXPECT_THAT(R"(const Y = update([u8:1, u8:2, u8:3], u8:2, u8:42);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8][3]")));
}

TEST(TypecheckV2BuiltinTest, UpdateWith1Tuple) {
  EXPECT_THAT(R"(const Y = update([u8:1, u8:2, u8:3], (u8:2,), u8:42);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8][3]")));
}

TEST(TypecheckV2BuiltinTest, UpdateMustBeArrayType) {
  EXPECT_THAT(R"(const Y = update((u8:1, u8:2), u8:2, u8:42);)",
              TypecheckFails(HasTypeMismatch("(u8, u8)", "Any[N]")));
}

TEST(TypecheckV2BuiltinTest, UpdateRejectsBitsAsArray) {
  EXPECT_THAT(R"(fn main(a: bits[1]) -> u1 { update(a, (), a) })",
              TypecheckFails(HasSubstr(
                  "`update` requires an array as its first argument")));
}

TEST(TypecheckV2BuiltinTest, UpdateValueTypeMustMatch) {
  EXPECT_THAT(R"(const Y = update([u8:1, u8:2, u8:3], u8:2, u9:42);)",
              TypecheckFails(HasTypeMismatch("uN[8]", "uN[9]")));
}

TEST(TypecheckV2BuiltinTest, Update1DIndexAndValueDimensionMismatch) {
  EXPECT_THAT(
      R"(const Y = update([u8:1, u8:2, u8:3], (u8:1, u8:0), u8:42);)",
      TypecheckFails(HasSubstr(
          R"(Array dimension in `update` expected to be at least the number of indices (2); got 1)")));
}

TEST(TypecheckV2BuiltinTest, UpdateTooManyIndicesIntoArrayOfTuples) {
  EXPECT_THAT(R"(const Y = update([()], (u1:0, u1:0), ());)",
              TypecheckFails(HasSubstr("number of indices (2); got 1")));
}

TEST(TypecheckV2BuiltinTest, Update1DValueDimensionMismatch) {
  EXPECT_THAT(R"(const Y = update([u8:1, u8:2, u8:3], u32:0, [u8:42, u8:43]);)",
              TypecheckFails(HasSizeMismatch("uN[8][2]", "uN[8]")));
}

TEST(TypecheckV2BuiltinTest, UpdateMustBeUnsigned) {
  EXPECT_THAT(R"(const Y = update([u8:1, u8:2, u8:3], s8:1, u8:42);)",
              TypecheckFails(HasSubstr(
                  R"(`update` index type must be unsigned; got `sN[8]`)")));
}

TEST(TypecheckV2BuiltinTest, UpdateIndexMustBeBits) {
  EXPECT_THAT(
      R"(
struct S {}
const Y = update([u8:1, u8:2, u8:3], S{}, u8:42);
)",
      TypecheckFails(
          HasSubstr("`update` index type must be a bits type; got `S {}`")));
}

TEST(TypecheckV2BuiltinTest, UpdateValueMustBeBits) {
  EXPECT_THAT(
      R"(
struct S {}
const Y = update([u8:1, u8:2, u8:3], u32:0, S{});
)",
      TypecheckFails(HasTypeMismatch("uN[8]", "S {}")));
}

TEST(TypecheckV2BuiltinTest, Update2DScalar) {
  EXPECT_THAT(
      R"(const Y = update([[u8:1, u8:2], [u8:3, u8:4]], (u32:0, u32:1), u8:42);)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[8][2][2]")));
}

TEST(TypecheckV2BuiltinTest, Update2DVector) {
  EXPECT_THAT(
      R"(const Y = update([[u8:1, u8:2], [u8:3, u8:4]], u32:0, [u8:42, u8:43]);)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[8][2][2]")));
}

TEST(TypecheckV2BuiltinTest, Update2DAll) {
  EXPECT_THAT(R"(
const Y = update([[u8:1, u8:2], [u8:3, u8:4]],
                 (),
                 [[u8:3, u8:4], [u8:5, u8:6]]);
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[8][2][2]")));
}

TEST(TypecheckV2BuiltinTest, Update2DAllMismatchType) {
  EXPECT_THAT(R"(
const Y = update([[u8:1, u8:2], [u8:3, u8:4]],
                 (),
                 [[u9:3, u9:4], [u9:5, u9:6]]);
)",
              TypecheckFails(HasTypeMismatch("uN[8]", "uN[9]")));
}

TEST(TypecheckV2BuiltinTest, Update2DAllMismatchSize) {
  EXPECT_THAT(
      R"(
const Y = update([[u8:1, u8:2], [u8:3, u8:4]],
                 (),
                 [[u8:5], [u8:6]]);
)",
      TypecheckFails(HasTypeMismatch("uN[8][2][2]", "uN[8][1][2]")));
}

TEST(TypecheckV2BuiltinTest, Update2DValueSizeMismatch) {
  EXPECT_THAT(R"(
const Y = update([[u8:1, u8:2], [u8:3, u8:4]],
                 (u32:0, u32:1),
                 [u8:42, u8:43]);
)",
              TypecheckFails(HasTypeMismatch("uN[8]", "uN[8][2]")));
}

TEST(TypecheckV2BuiltinTest, Update3D) {
  EXPECT_THAT(
      R"(
const Y = update([[[u8:1, u8:2], [u8:3, u8:4]], [[u8:5, u8:6], [u8:7, u8:8]]],
                 (u32:0, u32:1, u32:2),
                 u8:15);
)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[8][2][2][2]")));
}

TEST(TypecheckV2BuiltinTest, Update2DMismatchNewValue) {
  EXPECT_THAT(
      R"(const Y = update([[u8:1, u8:2], [u8:3, u8:4]], (u32:0, u32:1), [u8:42]);)",
      TypecheckFails(HasTypeMismatch("uN[8]", "uN[8][1]")));
}

TEST(TypecheckV2BuiltinTest, Update2DNewValueSizeMismatch) {
  EXPECT_THAT(
      R"(const Y = update([[u8:1, u8:2], [u8:3, u8:4]], u32:0, [u8:42, u8:43, u8:44]);)",
      TypecheckFails(HasTypeMismatch("uN[8][2]", "uN[8][3]")));
}

TEST(TypecheckV2BuiltinTest, Update2DMismatchIndex) {
  EXPECT_THAT(
      R"(const Y = update([[u8:1, u8:2], [u8:3, u8:4]], (u32:0, u32:1, u32:1), [u8:42, u8:43]);)",
      TypecheckFails(HasSubstr(
          R"(Array dimension in `update` expected to be at least the number of indices (3); got 2)")));
}

TEST(TypecheckV2BuiltinTest, Update2DIndexScalar) {
  EXPECT_THAT(
      R"(const Y = update([[u8:1, u8:2], [u8:3, u8:4]], u32:0, [u8:42, u8:43]);)",
      TypecheckSucceeds(HasNodeWithType("Y", "uN[8][2][2]")));
}

TEST(TypecheckV2BuiltinTest, WideningCast) {
  EXPECT_THAT("const Y = widening_cast<u31>(u30:3);", TopNodeHasType("uN[31]"));
}

TEST(TypecheckV2BuiltinTest, WideningCastWithNarrowingTypeFails) {
  EXPECT_THAT(
      R"(const Y = widening_cast<u31>(u32:3);)",
      TypecheckFails(HasSubstr("Cannot cast from type `uN[32]` (32 bits) to "
                               "`uN[31]` (31 bits) with widening_cast")));
}

TEST(TypecheckV2BuiltinTest, WideningCastToSameSizeSignedFails) {
  EXPECT_THAT(
      R"(const Y = widening_cast<s31>(u31:3);)",
      TypecheckFails(HasSubstr("Cannot cast from type `uN[31]` (31 bits) to "
                               "`sN[31]` (31 bits) with widening_cast")));
}

TEST(TypecheckV2BuiltinTest, WideningCastExplicit) {
  EXPECT_THAT(R"(const Y = widening_cast<u31, u30>(u30:3);)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[31]")));
}

TEST(TypecheckV2BuiltinTest, WideningCastMismatch) {
  EXPECT_THAT(R"(const Y = widening_cast<u31, u32>(u31:3);)",
              TypecheckFails(HasSizeMismatch("u32", "u31")));
}

TEST(TypecheckV2BuiltinTest, WideningCastImplicitDestinationFails) {
  // This (intentionally) fails the same way as v1.
  EXPECT_THAT(R"(const Y: u32 = widening_cast(u31:3);)",
              TypecheckFails(HasSubstr("Could not infer parametric(s): DEST")));
}

TEST(TypecheckV2BuiltinTest, WideningCastToImportedType) {
  constexpr std::string_view kImported = R"(
pub type MyInt = u10;
)";
  constexpr std::string_view kProgram = R"(
import imported;
const Y = widening_cast<imported::MyInt>(u8:1);
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("Y", "uN[10]"))));
}

TEST(TypecheckV2BuiltinTest, ZipExplicitSizes) {
  EXPECT_THAT(
      R"(const Y = zip<u16, 3, u32>([u16:1, u16:2, u16:3], [u32:1, u32:2, u32:3]);)",
      TypecheckSucceeds(HasNodeWithType("Y", "(uN[16], uN[32])[3]")));
}

TEST(TypecheckV2BuiltinTest, ZipImplicitSizes) {
  EXPECT_THAT(R"(const Y = zip([u16:1, u16:2, u16:3], [u32:1, u32:2, u32:3]);)",
              TypecheckSucceeds(HasNodeWithType("Y", "(uN[16], uN[32])[3]")));
}

TEST(TypecheckV2BuiltinTest, TokenFnImplicit) {
  EXPECT_THAT(R"(
  const Y = token();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenFnExplicit) {
  EXPECT_THAT(R"(
  const Y:token = token();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenReturnedFromFn) {
  EXPECT_THAT(R"(
fn f() -> token { token() }
const Y = f();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenReturnedFromParametricFn) {
  EXPECT_THAT(R"(
fn f<N: u32>() -> token { token() }
const Y = f<0>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenParam) {
  EXPECT_THAT(R"(
fn f(t: token) -> token { t }
const Y = f(token());
)",
              TypecheckSucceeds(HasNodeWithType("Y", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenFnMismatch) {
  EXPECT_THAT(R"(
  const Y: u32 = token();
)",
              TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenDeclarationMismatch) {
  EXPECT_THAT(R"(
  const Y = u32:0;
  const X: token = Y;
)",
              TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenFnAssignmentDeclarationMismatch) {
  EXPECT_THAT(R"(
  const Y = token();
  const X: u32 = Y;
)",
              TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, TokenAssignmentMismatch) {
  EXPECT_THAT(R"(
  const X: token = u32:0;
)",
              TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, Join) {
  EXPECT_THAT(R"(
proc P {
  init { }
  config() { }
  next(state: ()) {
    const T = token();
    const Y = join(T);
  }
}
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("T", "token"),
                                      HasNodeWithType("Y", "token"))));
}

TEST(TypecheckV2BuiltinTest, Join2) {
  EXPECT_THAT(R"(
proc P {
  init { }
  config() { }

  next(state: ()) {
    const T = token();
    const Y = join(T, T);
  }
}
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("T", "token"),
                                      HasNodeWithType("Y", "token"))));
}

TEST(TypecheckV2BuiltinTest, Join0) {
  EXPECT_THAT(R"(
proc P {
  init { }
  config() { }

  next(state: ()) {
    const T = token();
    const Y = join();
  }
}
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("T", "token"),
                                      HasNodeWithType("Y", "token"))));
}

TEST(TypecheckV2BuiltinTest, Join012) {
  EXPECT_THAT(
      R"(
proc P {
  init { }
  config() { }

  next(state: ()) {
    const T = token();
    const X = join();
    const Y = join(T);
    const Z = join(T, T);
  }
}
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("T", "token"), HasNodeWithType("X", "token"),
                HasNodeWithType("Y", "token"), HasNodeWithType("Z", "token"))));
}

TEST(TypecheckV2BuiltinTest, JoinMismatchReturnType) {
  EXPECT_THAT(
      R"(
proc P {
  init { }
  config() { }

  next(state: ()) {
    const X:u32 = join();
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, JoinMismatchParamType) {
  EXPECT_THAT(
      R"(
proc P {
  init { }
  config() { }

  next(state: ()) {
    const X = join(u32:0);
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, JoinMismatchSecondParamType) {
  EXPECT_THAT(
      R"(
proc P {
  init { }
  config() { }

  next(state: ()) {
    const X = join(token(), u32:0);
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "token")));
}

TEST(TypecheckV2BuiltinTest, JoinOutsideProc) {
  EXPECT_THAT(
      R"(
fn f() -> () {
  join(token(), token());
}
)",
      TypecheckFails(HasSubstr("Cannot call `join` outside a `proc`")));
}

TEST(TypecheckV2BuiltinTest, Send) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> out;
  v: u32;

  init { join() }
  config(c: chan<u32> out, v: u32) { (c, v) }

  next(state: token) {
    send(state, c, v)
  }
}
)",
      TypecheckSucceeds(HasOneLineBlockWithType("send(state, c, v)", "token")));
}

TEST(TypecheckV2BuiltinTest, SendWithDataMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> out;
  v: u64;

  init { join() }
  config(c: chan<u32> out, v: u64) { (c, v) }

  next(state: token) {
    send(state, c, v)
  }
}
)",
      TypecheckFails(HasSizeMismatch("u32", "u64")));
}

TEST(TypecheckV2BuiltinTest, SendWithChannelDirectionMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u32;

  init { join() }
  config(c: chan<u32> in, v: u32) { (c, v) }

  next(state: token) {
    send(state, c, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("chan<u32> out", "chan<u32> in")));
}

TEST(TypecheckV2BuiltinTest, SendWithChannelDimMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32>[2] out;
  v: u32;

  init { join() }
  config(c: chan<u32>[2] out, v: u32) { (c, v) }

  next(state: token) {
    send(state, c, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("chan<u32>[2] out", "chan<Any> out")));
}

TEST(TypecheckV2BuiltinTest, SendOutsideProc) {
  EXPECT_THAT(
      R"(
fn f(c: chan<u8> out) -> () {
  send(token(), c, u8:0);
}
)",
      TypecheckFails(HasSubstr("Cannot call `send` outside a `proc`")));
}

TEST(TypecheckV2BuiltinTest, SendIf) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> out;
  v: u32;

  init { join() }
  config(c: chan<u32> out, v: u32) { (c, v) }

  next(state: token) {
    send_if(state, c, false, v)
  }
}
)",
      TypecheckSucceeds(
          HasOneLineBlockWithType("send_if(state, c, false, v)", "token")));
}

TEST(TypecheckV2BuiltinTest, SendIfWithPredicateTypeMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> out;
  v: u32;

  init { join() }
  config(c: chan<u32> out, v: u32) { (c, v) }

  next(state: token) {
    send_if(state, c, u32:50, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("bool", "u32")));
}

TEST(TypecheckV2Test, SendWithWrongArgumentOrder) {
  EXPECT_THAT(
      R"(
struct S {
  x: u32
}

type Foo = S;

proc Rep {
  input: chan<Foo> in;
  output: chan<Foo> out;

  init { () }

  config(input: chan<Foo> in, output: chan<Foo> out) {
    (input, output)
  }

  next(a: ()) {
    let (data, tok) = recv(join(), input);
    let tok = send(tok, output, data);
  }
}
)",
      TypecheckFailsWithPayload(
          AllOf(
              HasTypeMismatch("S", "token"),
              HasSubstr(
                  "The first argument to send() is not a token. The definition "
                  "of `tok` may be in the wrong `let` tuple position.")),
          // The spans of the `tok` definition and use should be in the error.
          AllOf(HasSpan(20, 15, 20, 18), HasSpan(21, 19, 21, 22))));
}

TEST(TypecheckV2Test, SendWithWrongArgumentOrderWithLessSpecificError) {
  EXPECT_THAT(
      R"(
struct S {
  x: u32
}

type Foo = S;

proc Rep {
  input: chan<Foo> in;
  output: chan<Foo> out;

  init { () }

  config(input: chan<Foo> in, output: chan<Foo> out) {
    (input, output)
  }

  next(a: ()) {
    let (data, tok) = recv(join(), input);
    let t = tok;
    let tok = send(t, output, data);
  }
}
)",
      TypecheckFailsWithPayload(
          AllOf(HasTypeMismatch("S", "token"),
                HasSubstr("The first argument to send() is not a token.")),
          // The span of the `t` argument in the `send` call should be one of
          // them. It's not going to bother trying to trace the indirection with
          // the intermediate `t` declaration in this case.
          HasSpan(22, 19, 22, 20)));
}

TEST(TypecheckV2BuiltinTest, Recv) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;

  init { (join(), 0) }
  config(c: chan<u32> in) { (c,) }

  next(state: (token, u32)) {
    recv(state.0, c)
  }
}
)",
      TypecheckSucceeds(
          HasOneLineBlockWithType("recv(state.0, c)", "(token, uN[32])")));
}

TEST(TypecheckV2BuiltinTest, RecvWithDataMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;

  init { (join(), 0) }
  config(c: chan<u32> in) { (c,) }

  next(state: (token, u64)) {
    recv(state.0, c)
  }
}
)",
      TypecheckFails(HasSizeMismatch("u32", "u64")));
}

TEST(TypecheckV2BuiltinTest, RecvWithChannelDirectionMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> out;

  init { (join(), 0) }
  config(c: chan<u32> out) { (c,) }

  next(state: (token, u32)) {
    recv(state.0, c)
  }
}
)",
      TypecheckFails(HasTypeMismatch("chan<u32> in", "chan<u32> out")));
}

TEST(TypecheckV2BuiltinTest, RecvWithChannelDimMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32>[2] in;

  init { (join(), 0) }
  config(c: chan<u32>[2] in) { (c,) }

  next(state: (token, u32)) {
    recv(state.0, c)
  }
}
)",
      TypecheckFails(HasTypeMismatch("chan<u32>[2] in", "chan<Any> in")));
}

TEST(TypecheckV2BuiltinTest, RecvOutsideProc) {
  EXPECT_THAT(
      R"(
fn f(c: chan<u8> in) -> () {
  recv(token(), c);
}
)",
      TypecheckFails(HasSubstr("Cannot call `recv` outside a `proc`")));
}

TEST(TypecheckV2BuiltinTest, RecvIf) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u32;

  init { (join(), 0) }
  config(c: chan<u32> in, v: u32) { (c, v) }

  next(state: (token, u32)) {
    recv_if(state.0, c, false, v)
  }
}
)",
      TypecheckSucceeds(HasOneLineBlockWithType("recv_if(state.0, c, false, v)",
                                                "(token, uN[32])")));
}

TEST(TypecheckV2BuiltinTest, RecvIfWithPredicateTypeMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u32;

  init { (join(), 0) }
  config(c: chan<u32> in, v: u32) { (c, v) }

  next(state: (token, u32)) {
    recv_if(state.0, c, u32:50, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "bool")));
}

TEST(TypecheckV2BuiltinTest, RecvIfWithDefaultValueTypeMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u64;

  init { (join(), 0) }
  config(c: chan<u32> in, v: u64) { (c, v) }

  next(state: (token, u32)) {
    recv_if(state.0, c, false, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "u64")));
}

TEST(TypecheckV2BuiltinTest, RecvNonBlocking) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u32;

  init { (join(), 0, false) }
  config(c: chan<u32> in, v: u32) { (c, v) }

  next(state: (token, u32, bool)) {
    recv_non_blocking(state.0, c, v)
  }
}
)",
      TypecheckSucceeds(HasOneLineBlockWithType(
          "recv_non_blocking(state.0, c, v)", "(token, uN[32], uN[1])")));
}

TEST(TypecheckV2BuiltinTest, RecvNonBlockingWithDefaultValueMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u64;

  init { (join(), 0, false) }
  config(c: chan<u32> in, v: u64) { (c, v) }

  next(state: (token, u32, bool)) {
    recv_non_blocking(state.0, c, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "u64")));
}

TEST(TypecheckV2BuiltinTest, RecvIfNonBlocking) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u32;

  init { (join(), 0, false) }
  config(c: chan<u32> in, v: u32) { (c, v) }

  next(state: (token, u32, bool)) {
    recv_if_non_blocking(state.0, c, false, v)
  }
}
)",
      TypecheckSucceeds(
          HasOneLineBlockWithType("recv_if_non_blocking(state.0, c, false, v)",
                                  "(token, uN[32], uN[1])")));
}

TEST(TypecheckV2BuiltinTest, RecvIfNonBlockingWithPredicateTypeMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u32;

  init { (join(), 0, false) }
  config(c: chan<u32> in, v: u32) { (c, v) }

  next(state: (token, u32, bool)) {
    recv_if_non_blocking(state.0, c, u32:50, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "bool")));
}

TEST(TypecheckV2BuiltinTest,
     RecvIfNonBlockingWithDefaultValueTypeMismatchFails) {
  EXPECT_THAT(
      R"(
proc P {
  c: chan<u32> in;
  v: u64;

  init { (join(), 0, false) }
  config(c: chan<u32> in, v: u64) { (c, v) }

  next(state: (token, u32, bool)) {
    recv_if_non_blocking(state.0, c, false, v)
  }
}
)",
      TypecheckFails(HasTypeMismatch("u32", "u64")));
}

TEST(TypecheckV2BuiltinTest, TraceFmt) {
  EXPECT_THAT(
      R"(
fn f() { trace_fmt!("foo"); }
)",
      TypecheckSucceeds(HasNodeWithType(R"(trace_fmt!("foo"))", "token")));
}

TEST(TypecheckV2BuiltinTest, VtraceFmt) {
  EXPECT_THAT(
      R"(
fn f() { vtrace_fmt!(1, "foo"); }
)",
      TypecheckSucceeds(
          AllOf(HasNodeWithType("1", "uN[1]"),
                HasNodeWithType(R"(vtrace_fmt!(1, "foo"))", "token"))));
}

TEST(TypecheckV2BuiltinTest, TraceFmtInteger) {
  EXPECT_THAT(R"(
fn f(a: u32) { trace_fmt!("a is {}", 2); }
)",
              TypecheckSucceeds(HasNodeWithType("2", "uN[2]")));
}

TEST(TypecheckV2BuiltinTest, TraceTraceFmtWithTooFewArgsFails) {
  EXPECT_THAT(R"(
fn f(a: u32) { trace_fmt!("a is {}"); }
)",
              TypecheckFails(HasSubstr("trace_fmt! macro expects 1 argument(s) "
                                       "from format but has 0 argument(s)")));
}

TEST(TypecheckV2BuiltinTest, TraceTraceFmtWithTooManyArgsFails) {
  EXPECT_THAT(R"(
fn f(a: u32) { trace_fmt!("a is {}", a, a); }
)",
              TypecheckFails(HasSubstr("trace_fmt! macro expects 1 argument(s) "
                                       "from format but has 2 argument(s)")));
}

TEST(TypecheckV2BuiltinTest, VtraceFmtWithWrongTypeVerbosityFails) {
  EXPECT_THAT(R"(
fn f() { vtrace_fmt!((u32:1,), "foobar"); }
)",
              TypecheckFails(HasSubstr("vtrace_fmt! verbosity values must be "
                                       "positive integers; got `(u32:1,)`")));
}

TEST(TypecheckV2BuiltinTest, VtraceFmtWithNegativeVerbosityFails) {
  EXPECT_THAT(R"(
fn f() { vtrace_fmt!(-1, "foobar"); }
)",
              TypecheckFails(HasSubstr("vtrace_fmt! verbosity values must be "
                                       "positive integers; got `-1`")));
}

TEST(TypecheckV2BuiltinTest, VtraceFmtWithNonConstantVerbosityFails) {
  EXPECT_THAT(R"(
fn f(v: u32) { vtrace_fmt!(v, "foobar"); }
)",
              TypecheckFails(HasSubstr("vtrace_fmt! verbosity values must be "
                                       "compile-time constants; got `v`")));
}

TEST(TypecheckV2BuiltinTest, VtraceTraceFmtInteger) {
  EXPECT_THAT(R"(
fn f(a: u32) { vtrace_fmt!(4, "a is {}", 2); }
)",
              TypecheckSucceeds(AllOf(HasNodeWithType("2", "uN[2]"),
                                      HasNodeWithType("4", "uN[3]"))));
}

TEST(TypecheckV2BuiltinTest, TraceFmtFunctionCallResult) {
  EXPECT_THAT(R"(
fn g() -> u32 { 2 }
fn f(a: u32) { trace_fmt!("a is {}", g()); }
)",
              TypecheckSucceeds(HasNodeWithType("g()", "uN[32]")));
}

TEST(TypecheckV2BuiltinTest, TraceFmtStruct) {
  EXPECT_THAT(
      R"(
struct S {
 a: u32,
 b: u16
}

fn f(a: S) { trace_fmt!("a is {}", a); }
)",
      TypecheckSucceeds(
          HasNodeWithType(R"(trace_fmt!("a is {}", a))", "token")));
}

TEST(TypecheckV2BuiltinTest, TraceFmtFunctionFails) {
  EXPECT_THAT(R"(
fn g() -> u32 { 2 }
fn f(a: u32) { trace_fmt!("a is {}", g); }
)",
              TypecheckFails(
                  HasSubstr("Cannot format an expression with function type")));
}

TEST(TypecheckV2Test, ZeroMacroNumber) {
  EXPECT_THAT("const Y = zero!<u10>();",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[10]")));
}

TEST(TypecheckV2Test, ZeroMacroFromParametric) {
  EXPECT_THAT(R"(
fn f<N:u32>() -> uN[N] { zero!<uN[N]>() }
const Y = f<10>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[10]")));
}

TEST(TypecheckV2Test, ZeroMacroExprError) {
  EXPECT_THAT(R"(
const X = u32:10;
const Y = zero!<X>();
)",
              TypecheckFails(HasSubstr("in `zero!<X>()`")));
}

TEST(TypecheckV2Test, ZeroMacroImportedType) {
  constexpr std::string_view kImported = R"(
pub type X = u10;
)";
  constexpr std::string_view kProgram = R"(
import imported;
const Y = zero!<imported::X>();
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("Y", "uN[10]"))));
}

TEST(TypecheckV2Test, AllOnesMacroNumber) {
  EXPECT_THAT("const Y = all_ones!<u10>();",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[10]")));
}

TEST(TypecheckV2Test, AllOnesMacroFromParametric) {
  EXPECT_THAT(R"(
fn f<N:u32>() -> uN[N] { all_ones!<uN[N]>() }
const Y = f<10>();
)",
              TypecheckSucceeds(HasNodeWithType("Y", "uN[10]")));
}

TEST(TypecheckV2Test, AllOnesMacroExprError) {
  EXPECT_THAT(R"(
const X = u32:10;
const Y = all_ones!<X>();
)",
              TypecheckFails(HasSubstr("in `all_ones!<X>()`")));
}

TEST(TypecheckV2Test, AllOnesMacroImportedType) {
  constexpr std::string_view kImported = R"(
pub type X = u10;
)";
  constexpr std::string_view kProgram = R"(
import imported;
const Y = all_ones!<imported::X>();
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data));
  EXPECT_THAT(TypecheckV2(kProgram, "main", &import_data),
              IsOkAndHolds(HasTypeInfo(HasNodeWithType("Y", "uN[10]"))));
}

TEST(TypecheckV2Test, ConstAssertTrue) {
  EXPECT_THAT(
      R"(
const_assert!(true);
)",
      TypecheckSucceeds(HasNodeWithType("true", "uN[1]")));
}

TEST(TypecheckV2Test, ConstAssertFalseFails) {
  EXPECT_THAT(
      R"(
const_assert!(false);
)",
      TypecheckFails(HasSubstr("const_assert! failure: `false`")));
}

TEST(TypecheckV2Test, ConstAssertConstExpr) {
  EXPECT_THAT(
      R"(
const_assert!(1 > 0);
)",
      TypecheckSucceeds(HasNodeWithType("1 > 0", "uN[1]")));
}

TEST(TypecheckV2Test, ConstAssertFalseConstExprFails) {
  EXPECT_THAT(
      R"(
const_assert!(0 > 1);
)",
      TypecheckFails(HasSubstr("const_assert! failure: `0 > 1`")));
}

TEST(TypecheckV2Test, MinAttribute) {
  XLS_EXPECT_OK(TypecheckV2(R"(
const_assert!(u8::MIN == 0);
const_assert!(u32::MIN == 0);
const_assert!(s8::MIN == -128);
const_assert!(s32::MIN == -2147483648);
)"));
}

TEST(TypecheckV2Test, MaxAttribute) {
  XLS_EXPECT_OK(TypecheckV2(R"(
const_assert!(u8::MAX == 255);
const_assert!(u32::MAX == 4294967295);
const_assert!(s8::MAX == 127);
const_assert!(s32::MAX == 2147483647);
)"));
}

TEST(TypecheckV2Test, UseImportedBuiltinTypeAliasMember) {
  constexpr std::string_view kImported = R"(
pub type MyU8 = u8;
)";
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use imported::MyU8;

const X = MyU8::MAX;
const_assert!(X == u8::MAX);
)";

  absl::flat_hash_map<std::filesystem::path, std::string> files = {
      {std::filesystem::path("/imported.x"), std::string(kImported)},
      {std::filesystem::path("/fake_main_path.x"), std::string(kProgram)},
  };
  ImportData import_data = CreateImportDataForTest(
      std::make_unique<FakeFilesystem>(std::move(files), "/"));
  XLS_EXPECT_OK(TypecheckV2(kProgram, "fake_main_path", &import_data).status());
}

TEST(TypecheckV2Test, ZeroAttribute) {
  XLS_EXPECT_OK(TypecheckV2(R"(
const_assert!(u8::ZERO == 0);
const_assert!(u32::ZERO == 0);
const_assert!(s8::ZERO == 0);
const_assert!(s32::ZERO == 0);
)"));
}

TEST(TypecheckV2Test, ChannelConfigFromExplicitEnums) {
  EXPECT_THAT(R"(
#![feature(io_objects)]
const C = ChannelConfig {
  fifo_depth: u32:4,
  bypass: true,
  register_push_outputs: true,
  register_pop_outputs: false,
  strictness: ChannelStrictness::TOTAL_ORDER,
  flow_control: FlowControl::READY_VALID,
};
)",
              TypecheckSucceeds(HasNodeWithType(
                  "C",
                  "ChannelConfig { fifo_depth: uN[32], bypass: uN[1], "
                  "register_push_outputs: uN[1], register_pop_outputs: uN[1], "
                  "strictness: ChannelStrictness, flow_control: FlowControl "
                  "}")));
}

TEST(TypecheckV2Test, ChannelConfigNew) {
  EXPECT_THAT(
      R"(
#![feature(io_objects)]
const C = ChannelConfig::new(4);
const C0 = ChannelConfig::new(0);
const C2 = ChannelConfig { bypass: false, ..ChannelConfig::new(4) };
const_assert!(C.fifo_depth == u32:4);
const_assert!(C.bypass);
const_assert!(C.register_push_outputs);
const_assert!(!C.register_pop_outputs);
const_assert!(C.strictness == ChannelStrictness::PROVEN_MUTUALLY_EXCLUSIVE);
const_assert!(C.flow_control == FlowControl::READY_VALID);
const_assert!(!C0.register_push_outputs);
const_assert!(!C2.bypass);

fn make(depth: u32) -> ChannelConfig {
  ChannelConfig::new(depth)
}
)",
      TypecheckSucceeds(AllOf(
          HasNodeWithType("C",
                          "ChannelConfig { fifo_depth: uN[32], bypass: uN[1], "
                          "register_push_outputs: uN[1], register_pop_outputs: "
                          "uN[1], strictness: ChannelStrictness, flow_control: "
                          "FlowControl }"),
          HasNodeWithType("C2",
                          "ChannelConfig { fifo_depth: uN[32], bypass: uN[1], "
                          "register_push_outputs: uN[1], register_pop_outputs: "
                          "uN[1], strictness: ChannelStrictness, flow_control: "
                          "FlowControl }"))));
}

}  // namespace
}  // namespace xls::dslx
