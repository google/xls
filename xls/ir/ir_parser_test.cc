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

#include "xls/ir/ir_parser.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xls/common/attribute_data.h"
#include "xls/common/source_location.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/fileno.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/register.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/xls_ir_interface.pb.h"

namespace xls {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;

// EXPECTS that the two given strings are similar modulo extra whitespace.
static void ExpectStringsSimilar(
    std::string_view a, std::string_view b,
    xabsl::SourceLocation loc = xabsl::SourceLocation::current()) {
  std::string a_string(a);
  std::string b_string(b);
  testing::ScopedTrace trace(loc.file_name(), loc.line(),
                             "ExpectStringsSimilar failed");

  // After dumping remove any extra leading, trailing, and consecutive internal
  // whitespace verify that strings are the same.
  absl::RemoveExtraAsciiWhitespace(&a_string);
  absl::RemoveExtraAsciiWhitespace(&b_string);

  EXPECT_EQ(a_string, b_string);
}

TEST(IrParserTest, ParseVariousBitsLiterals) {
  const char tmplate[] = R"(fn f() -> bits[$0] {
  ret literal.1: bits[$0] = literal(value=$1)
})";
  struct TestCase {
    int64_t width;
    std::string literal;
    Bits expected;
  };
  for (const TestCase& test_case :
       {TestCase{1, "-1", UBits(1, 1)}, TestCase{8, "-1", UBits(0xff, 8)},
        TestCase{8, "-128", UBits(0x80, 8)},
        TestCase{32, "0xffffffff", UBits(0xffffffffULL, 32)},
        TestCase{32, "-0x80000000", UBits(0x80000000ULL, 32)},
        TestCase{32, "0x80000000", UBits(0x80000000ULL, 32)}}) {
    Package p("my_package");
    XLS_ASSERT_OK_AND_ASSIGN(
        auto function,
        Parser::ParseFunction(
            absl::Substitute(tmplate, test_case.width, test_case.literal), &p));
    EXPECT_EQ(function->return_value()->As<Literal>()->value().bits(),
              test_case.expected);
  }
}

TEST(IrParserTest, ParseTupleLiterals) {
  std::string text = R"(fn f() -> (bits[16], bits[96]) {
  ret literal.1: (bits[16], bits[96]) = literal(value=(1234, 0xdeadbeefdeadbeefdeadbeef))
})";
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(auto function, Parser::ParseFunction(text, &p));
  Bits deadbeef = UBits(0xdeadbeefULL, 32);
  EXPECT_EQ(
      function->return_value()->As<Literal>()->value(),
      Value::Tuple({Value(UBits(1234, 16)),
                    Value(bits_ops::Concat({deadbeef, deadbeef, deadbeef}))}));
}

TEST(IrParserTest, ParseVariousLiteralsTooFewBits) {
  const char tmplate[] = R"(fn f() -> bits[$0] {
  ret literal.1: bits[$0] = literal(value=$1)
})";
  struct TestCase {
    int64_t width;
    std::string literal;
  };
  for (const TestCase& test_case :
       {TestCase{1, "-2"}, TestCase{3, "42"}, TestCase{3, "-5"},
        TestCase{8, "-129"}, TestCase{64, "0x1_ffff_ffff_ffff_ffff"},
        TestCase{32, "-0x80000001"}}) {
    Package p("my_package");
    EXPECT_THAT(
        Parser::ParseFunction(
            absl::Substitute(tmplate, test_case.width, test_case.literal), &p)
            .status(),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("is not representable")));
  }
}

TEST(IrParserTest, ParseTwoPlusThreeCustomIdentifiers) {
  std::string program = R"(
fn two_plus_two() -> bits[32] {
  literal.1: bits[32] = literal(value=2, id=1)
  literal.2: bits[32] = literal(value=3, id=2)
  ret add.3: bits[32] = add(literal.1, literal.2, id=3)
}
)";
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(auto function, Parser::ParseFunction(program, &p));
  // The nodes are given canonical names when we dump because we don't note the
  // original names.
  ExpectStringsSimilar(function->DumpIr(), R"(
fn two_plus_two() -> bits[32] {
  literal.1: bits[32] = literal(value=2, id=1)
  literal.2: bits[32] = literal(value=3, id=2)
  ret add.3: bits[32] = add(literal.1, literal.2, id=3)
})");
}

TEST(IrParserTest, ParseSingleEmptyPackage) {
  std::string input = R"(package EmptyPackage)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(input));
  EXPECT_EQ(package->name(), "EmptyPackage");
  EXPECT_EQ(0, package->functions().size());
}

TEST(IrParserTest, ParseSingleEmptyPackageNamedKeywords) {
  for (const std::string_view name :
       {"top", "fn", "proc", "block", "chan", "file_number", "token", "bits",
        "package", "instantiation"}) {
    std::string input = absl::StrCat("package ", name);
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                             Parser::ParsePackage(input));
    EXPECT_EQ(package->name(), name);
    EXPECT_EQ(0, package->functions().size());
  }
}

TEST(IrParserTest, ProcWithMultipleReadsOfSameStateElement) {
  std::string program = R"(
package test_module

proc foo(__state: bits[32], __cond: bits[1], init={0, 1}) {
  cond: bits[1] = state_read(state_element=__cond)
  not_cond: bits[1] = not(cond)
  __state_1: bits[32] = state_read(state_element=__state, predicate=cond)
  __state_2: bits[32] = state_read(state_element=__state, predicate=not_cond)
  next_value.1: () = next_value(state_element=__state, value=__state_1, predicate=cond)
  next_value.2: () = next_value(state_element=__state, value=__state_2, predicate=not_cond)
  next_value.3: () = next_value(state_element=__cond, value=not_cond)
}

)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 2);
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * state,
                           proc->GetStateElementByName("__state"));
  absl::Span<StateRead* const> reads = proc->GetStateReadsByStateElement(state);
  EXPECT_EQ(reads.size(), 2);
}

TEST(IrParserTest, ParseSingleFunctionPackage) {
  std::string input = R"(package SingleFunctionPackage

fn two_plus_two() -> bits[32] {
  literal.1: bits[32] = literal(value=2, id=1)
  literal.2: bits[32] = literal(value=2, id=2)
  ret add.3: bits[32] = add(literal.1, literal.2, id=3)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(input));
  EXPECT_EQ(package->name(), "SingleFunctionPackage");
  EXPECT_EQ(1, package->functions().size());
  Function* func = package->functions().front().get();
  EXPECT_EQ(func->name(), "two_plus_two");
}

TEST(IrParserTest, ParseMultiFunctionPackage) {
  std::string input = R"(package MultiFunctionPackage

fn two_plus_two() -> bits[32] {
  literal.1: bits[32] = literal(value=2, id=1)
  literal.2: bits[32] = literal(value=2, id=2)
  ret add.3: bits[32] = add(literal.1, literal.2, id=3)
}

fn seven_and_five() -> bits[32] {
  literal.4: bits[32] = literal(value=7, id=4)
  literal.5: bits[32] = literal(value=5, id=5)
  ret and.6: bits[32] = and(literal.4, literal.5, id=6)
}
)";

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> package,
                           Parser::ParsePackage(input));
  EXPECT_EQ(package->name(), "MultiFunctionPackage");
  EXPECT_EQ(2, package->functions().size());
  EXPECT_EQ(package->functions()[0]->name(), "two_plus_two");
  EXPECT_EQ(package->functions()[1]->name(), "seven_and_five");
}

TEST(IrParserTest, ParseBinaryConcat) {
  std::string input = R"(package p
fn concat_wrapper(x: bits[31], y: bits[1]) -> bits[32] {
  ret concat.1: bits[32] = concat(x, y, id=1)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                           Parser::ParsePackage(input));
  ASSERT_EQ(1, p->functions().size());
  std::unique_ptr<Function>& f = p->functions()[0];
  EXPECT_EQ(f->return_value()->op(), Op::kConcat);
  EXPECT_FALSE(f->return_value()->Is<BinOp>());
  EXPECT_TRUE(f->return_value()->Is<Concat>());
  EXPECT_EQ(p->GetBitsType(32), f->return_value()->GetType());
}

TEST(IrParserTest, ParseNaryConcat) {
  std::string input = R"(package p
fn concat_wrapper(x: bits[31], y: bits[1]) -> bits[95] {
  ret concat.1: bits[95] = concat(x, y, x, x, y, id=1)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                           Parser::ParsePackage(input));
  ASSERT_EQ(1, p->functions().size());
  std::unique_ptr<Function>& f = p->functions()[0];
  EXPECT_EQ(f->return_value()->op(), Op::kConcat);
  EXPECT_TRUE(f->return_value()->Is<Concat>());
  EXPECT_EQ(p->GetBitsType(95), f->return_value()->GetType());
}

TEST(IrParserTest, ParseBinarySel) {
  const std::string input = R"(
package ParseSel

fn sel_wrapper(x: bits[1], y: bits[32], z: bits[32]) -> bits[32] {
  ret sel.1: bits[32] = sel(x, cases=[y, z], id=1)
}
  )";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Function& f = *(pkg->functions()[0]);
  EXPECT_EQ(f.return_value()->op(), Op::kSel);
  EXPECT_FALSE(f.return_value()->Is<BinOp>());
  EXPECT_TRUE(f.return_value()->Is<Select>());
  EXPECT_EQ(f.return_value()->GetType(), pkg->GetBitsType(32));
}

TEST(IrParserTest, ParseTernarySelectWithDefault) {
  const std::string input = R"(
package ParseSel

fn sel_wrapper(p: bits[2], x: bits[32], y: bits[32], z: bits[32]) -> bits[32] {
  literal.1: bits[32] = literal(value=0, id=1)
  ret sel.2: bits[32] = sel(p, cases=[x, y, z], default=literal.1, id=2)
}
  )";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Function& f = *(pkg->functions()[0]);
  EXPECT_EQ(f.return_value()->op(), Op::kSel);
  EXPECT_FALSE(f.return_value()->Is<BinOp>());
  EXPECT_TRUE(f.return_value()->Is<Select>());
  EXPECT_EQ(f.return_value()->GetType(), pkg->GetBitsType(32));
}

TEST(IrParserTest, ParseEndOfLineComment) {
  const std::string input = R"(// top comment
package foobar
// a comment

fn foo(x: bits[32]) -> bits[32] {  // another comment
  ret identity.2: bits[32] = identity(x)  // yep, another one

// comment

}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
}

TEST(IrParserTest, ParseTupleType) {
  const std::string input = R"(
    package foobar

    fn foo(x: bits[32]) -> (bits[32], bits[32]) {
       ret tuple.1: (bits[32], bits[32]) = tuple(x, x, id=1)
    }
  )";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Type* t = pkg->functions()[0]->return_value()->GetType();
  EXPECT_TRUE(t->IsTuple());
  EXPECT_EQ(t->AsTupleOrDie()->size(), 2);
  EXPECT_TRUE(t->AsTupleOrDie()->element_type(0)->IsBits());
  EXPECT_TRUE(t->AsTupleOrDie()->element_type(1)->IsBits());
}

TEST(IrParserTest, ParseEmptyTuple) {
  const std::string input = R"(
    package foobar

    fn foo(x: bits[32]) -> () {
       ret tuple.1: () = tuple(id=1)
    }
  )";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Type* t = pkg->functions()[0]->return_value()->GetType();
  EXPECT_TRUE(t->IsTuple());
  EXPECT_EQ(t->AsTupleOrDie()->size(), 0);
}

TEST(IrParserTest, ParseNestedTuple) {
  const std::string input = R"(
    package foobar

    fn foo(x: bits[32]) -> ((bits[32], bits[32]), bits[32]) {
       tuple.1: (bits[32], bits[32]) = tuple(x, x, id=1)
       ret tuple.2: ((bits[32], bits[32]), bits[32]) = tuple(tuple.1, x, id=2)
    }
  )";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Type* t = pkg->functions()[0]->return_value()->GetType();
  EXPECT_TRUE(t->IsTuple());
  EXPECT_EQ(t->AsTupleOrDie()->size(), 2);
  EXPECT_TRUE(t->AsTupleOrDie()->element_type(0)->IsTuple());
  EXPECT_EQ(t->AsTupleOrDie()->element_type(0)->AsTupleOrDie()->size(), 2);
  EXPECT_TRUE(t->AsTupleOrDie()->element_type(1)->IsBits());
}

TEST(IrParserTest, ReturnArrayLiteral) {
  const std::string input = R"(
package foobar

fn foo(x: bits[32]) -> bits[32][2] {
  ret literal.1: bits[32][2] = literal(value=[0, 1], id=1)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Type* t = pkg->functions()[0]->return_value()->GetType();
  EXPECT_TRUE(t->IsArray());
}

TEST(IrParserTest, ReturnArrayOfTuplesLiteral) {
  const std::string input = R"(
package foobar

fn foo() -> (bits[32], bits[3])[2] {
  ret literal.1: (bits[32], bits[3])[2] = literal(value=[(2, 2), (0, 1)], id=1)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  ASSERT_EQ(pkg->functions().size(), 1);
  Type* t = pkg->functions()[0]->return_value()->GetType();
  EXPECT_TRUE(t->IsArray());
}

TEST(IrParserTest, ParsesComplexValue) {
  const std::string input = "(0xf00, [0xba5, 0xba7], [0])";
  Package p("test_package");
  auto* u32 = p.GetBitsType(32);
  auto* u12 = p.GetBitsType(12);
  auto* u1 = p.GetBitsType(1);
  auto* array_1xu1 = p.GetArrayType(1, u1);
  auto* array_2xu12 = p.GetArrayType(2, u12);
  auto* overall = p.GetTupleType({u32, array_2xu12, array_1xu1});
  XLS_ASSERT_OK_AND_ASSIGN(Value v, Parser::ParseValue(input, overall));
  Value expected = Value::Tuple({
      Value(UBits(0xf00, /*bit_count=*/32)),
      Value::ArrayOrDie({
          Value(UBits(0xba5, /*bit_count=*/12)),
          Value(UBits(0xba7, /*bit_count=*/12)),
      }),
      Value::ArrayOrDie({Value(UBits(0, /*bit_count=*/1))}),
  });
  EXPECT_EQ(expected, v);
}

TEST(IrParserTest, ParsesComplexValueWithEmbeddedTypes) {
  const std::string input =
      "(bits[32]:0xf00, [bits[12]:0xba5, bits[12]:0xba7], [bits[1]:0])";
  XLS_ASSERT_OK_AND_ASSIGN(Value v, Parser::ParseTypedValue(input));
  Value expected = Value::Tuple({
      Value(UBits(0xf00, /*bit_count=*/32)),
      Value::ArrayOrDie({
          Value(UBits(0xba5, /*bit_count=*/12)),
          Value(UBits(0xba7, /*bit_count=*/12)),
      }),
      Value::ArrayOrDie({Value(UBits(0, /*bit_count=*/1))}),
  });
  EXPECT_EQ(expected, v);
}

TEST(IrParserTest, ParsesTokenType) {
  const std::string input = "token";
  XLS_ASSERT_OK_AND_ASSIGN(Value v, Parser::ParseTypedValue(input));
  Value expected = Value::Token();
  EXPECT_EQ(expected, v);
}

TEST(IrParserTest, ParsesComplexValueWithEmbeddedTokens) {
  const std::string input =
      "(bits[32]:0xf00, [bits[12]:0xba5, bits[12]:0xba7], [token, token], "
      "[bits[1]:0], token)";
  XLS_ASSERT_OK_AND_ASSIGN(Value v, Parser::ParseTypedValue(input));
  Value expected = Value::Tuple({
      Value(UBits(0xf00, /*bit_count=*/32)),
      Value::ArrayOrDie({
          Value(UBits(0xba5, /*bit_count=*/12)),
          Value(UBits(0xba7, /*bit_count=*/12)),
      }),
      Value::ArrayOrDie({Value::Token(), Value::Token()}),
      Value::ArrayOrDie({Value(UBits(0, /*bit_count=*/1))}),
      Value::Token(),
  });
  EXPECT_EQ(expected, v);
}

// TODO(leary): 2019-08-01 Figure out if we want to reify the type into the
// empty array Value.
TEST(IrParserTest, DISABLED_ParsesEmptyArray) {
  const std::string input = "[]";
  Package p("test_package");
  auto* u1 = p.GetBitsType(1);
  auto* array_0xu1 = p.GetArrayType(0, u1);
  XLS_ASSERT_OK_AND_ASSIGN(Value v, Parser::ParseValue(input, array_0xu1));
  Value expected = Value::ArrayOrDie({});
  EXPECT_EQ(expected, v);
}

TEST(IrParserTest, BigOrdinalAnnotation) {
  std::string program = R"(
package test

fn main() -> bits[1] {
  ret literal.1000: bits[1] = literal(value=0, id=1000)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_GT(package->next_node_id(), 1000);
}

TEST(IrParserTest, TrivialProc) {
  std::string program = R"(
package test

proc foo(my_token: token, my_state: bits[32], init={token, 42}) {
  next (my_token, my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_EQ(package->functions().size(), 0);
  EXPECT_EQ(package->procs().size(), 1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->node_count(), 4);
  EXPECT_EQ(proc->StateElements().size(), 2);
  EXPECT_EQ(proc->GetStateElement(0)->initial_value().ToString(), "token");
  EXPECT_EQ(proc->GetStateElement(0)->type()->ToString(), "token");
  EXPECT_EQ(proc->GetStateElement(1)->initial_value().ToString(),
            "bits[32]:42");
  EXPECT_EQ(proc->GetStateElement(1)->type()->ToString(), "bits[32]");
  EXPECT_EQ(proc->GetStateElement(0)->name(), "my_token");
  EXPECT_EQ(proc->GetStateElement(1)->name(), "my_state");
}

TEST(IrParserTest, StatelessProcWithInitAndNext) {
  std::string program = R"(
package test

proc foo(init={}) {
  next ()
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->node_count(), 0);
  EXPECT_THAT(proc->StateElements(), IsEmpty());
}

TEST(IrParserTest, StatelessProcWithNextButNotInit) {
  std::string program = R"(
package test

proc foo() {
  next ()
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->node_count(), 0);
  EXPECT_THAT(proc->StateElements(), IsEmpty());
}

TEST(IrParserTest, FunctionAndProc) {
  std::string program = R"(
package test

fn my_function() -> bits[1] {
  ret literal.1: bits[1] = literal(value=0, id=1)
}

proc my_proc(my_token: token, my_state: bits[32], init={token, 42}) {
  next (my_token, my_state)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_EQ(package->functions().size(), 1);
  EXPECT_EQ(package->procs().size(), 1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * function,
                           package->GetFunction("my_function"));
  EXPECT_EQ(function->name(), "my_function");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  EXPECT_EQ(proc->name(), "my_proc");
}

TEST(IrParserTest, ProcWithMultipleStateElements) {
  std::string program = R"(
package test

proc foo( x: bits[32], y: (), z: bits[32], init={42, (), 123}) {
  sum: bits[32] = add(x, z)
  next (x, y, sum)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 3);
}

TEST(IrParserTest, ProcWithTokenAfterStateElements) {
  std::string program = R"(
package test

proc foo(x: bits[32], y: (), z: bits[32], my_token: token, init={42, (), 123, token}) {
  sum: bits[32] = add(x, z)
  next (x, y, sum, my_token)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 4);
}

TEST(IrParserTest, ProcWithTokenBetweenStateElements) {
  std::string program = R"(
package test

proc foo(x: bits[32], my_token: token, y: (), z: bits[32], init={42, token, (), 123}) {
  sum: bits[32] = add(x, z)
  next (x, my_token, y, sum)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 4);
}

TEST(IrParserTest, ProcWithMultipleTokens) {
  std::string program = R"(
package test

proc foo(tok1: token, x: bits[32], tok2: token, y: (), z: bits[32], init={token, 42, token, (), 123}) {
  sum: bits[32] = add(x, z)
  next (tok2, x, tok1, y, sum)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 5);
}

TEST(IrParserTest, ProcWithExplicitStateRead) {
  std::string program = R"(
package test

proc foo( x: bits[32], y: (), z: bits[32], init={42, (), 123}) {
  x: bits[32] = state_read(state_element=x)
  sum: bits[32] = add(x, z)
  next (x, y, sum)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 3);
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * x, proc->GetStateElementByName("x"));
  absl::Span<StateRead* const> reads = proc->GetStateReadsByStateElement(x);
  ASSERT_EQ(reads.size(), 1);
  EXPECT_THAT(reads.front()->predicate(), std::nullopt);
}

TEST(IrParserTest, DecoupledNextProc) {
  std::string program = R"(
package test

proc decoupled_proc(__state: bits[32], init={0}) {
  sr: bits[32] = state_read(state_element=__state)
  one: bits[32] = literal(value=1)
  add: bits[32] = add(sr, one)
  next_state: () = next_value(state_element=__state, value=add)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("decoupled_proc"));
  EXPECT_EQ(proc->GetStateElementCount(), 1);
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * state,
                           proc->GetStateElementByName("__state"));
  absl::Span<StateRead* const> reads = proc->GetStateReadsByStateElement(state);
  ASSERT_EQ(reads.size(), 1);
  EXPECT_THAT(reads.front()->predicate(), std::nullopt);
}

TEST(IrParserTest, ProcWithPredicatedStateRead) {
  std::string program = R"(
package test

proc foo( x: bits[32], y: bits[1], z: bits[32], init={42, 1, 123}) {
  x: bits[32] = state_read(state_element=x, predicate=y)
  z: bits[32] = state_read(state_element=z)
  sum: bits[32] = add(x, z)
  next (x, y, sum)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  EXPECT_EQ(proc->GetStateElementCount(), 3);

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * x, proc->GetStateElementByName("x"));
  absl::Span<StateRead* const> reads_x = proc->GetStateReadsByStateElement(x);
  ASSERT_EQ(reads_x.size(), 1);
  std::optional<Node*> x_predicate = reads_x.front()->predicate();
  ASSERT_TRUE(x_predicate.has_value());
  ASSERT_EQ((*x_predicate)->op(), Op::kStateRead);
  EXPECT_EQ((*x_predicate)->As<StateRead>()->state_element()->name(), "y");

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * y, proc->GetStateElementByName("y"));
  absl::Span<StateRead* const> reads_y = proc->GetStateReadsByStateElement(y);
  ASSERT_EQ(reads_y.size(), 1);
  ASSERT_FALSE(reads_y.front()->predicate().has_value());

  XLS_ASSERT_OK_AND_ASSIGN(StateElement * z, proc->GetStateElementByName("z"));
  absl::Span<StateRead* const> reads_z = proc->GetStateReadsByStateElement(z);
  ASSERT_EQ(reads_z.size(), 1);
  ASSERT_FALSE(reads_z.front()->predicate().has_value());
}

TEST(IrParserTest, ParseSendReceiveChannel) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch,
                           Parser::ParseChannel(
                               R"(chan foo(bits[32], id=42, kind=single_value,
                      ops=send_receive))",
                               &p));
  EXPECT_EQ(ch->name(), "foo");
  EXPECT_EQ(ch->id(), 42);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kSendReceive);
  EXPECT_EQ(ch->kind(), ChannelKind::kSingleValue);
  EXPECT_EQ(ch->type(), p.GetBitsType(32));
  EXPECT_TRUE(ch->initial_values().empty());

  EXPECT_FALSE(p.ChannelsAreProcScoped());
}

TEST(IrParserTest, ParseSendReceiveChannelWithInitialValues) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * ch,
      Parser::ParseChannel(
          R"(chan foo(bits[32], initial_values={2, 4, 5}, id=42, kind=streaming,
                         flow_control=none, ops=send_receive))",
          &p));
  EXPECT_EQ(ch->name(), "foo");
  EXPECT_EQ(ch->id(), 42);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kSendReceive);
  EXPECT_EQ(ch->kind(), ChannelKind::kStreaming);
  EXPECT_EQ(ch->type(), p.GetBitsType(32));
  EXPECT_THAT(ch->initial_values(),
              ElementsAre(Value(UBits(2, 32)), Value(UBits(4, 32)),
                          Value(UBits(5, 32))));
}

TEST(IrParserTest, ParseSendReceiveChannelWithTupleType) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch, Parser::ParseChannel(
                                             R"(chan foo((bits[32], bits[1]),
                      initial_values={(123, 1), (42, 0)},
                      id=42, kind=streaming, flow_control=ready_valid,
                      ops=send_receive))",
                                             &p));
  EXPECT_EQ(ch->name(), "foo");
  EXPECT_THAT(
      ch->initial_values(),
      ElementsAre(Value::Tuple({Value(UBits(123, 32)), Value(UBits(1, 1))}),
                  Value::Tuple({Value(UBits(42, 32)), Value(UBits(0, 1))})));
}

TEST(IrParserTest, ParseSendOnlyChannel) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch, Parser::ParseChannel(
                                             R"(chan bar((bits[32], bits[1]),
                         id=7, kind=single_value, ops=send_only))",
                                             &p));
  EXPECT_EQ(ch->name(), "bar");
  EXPECT_EQ(ch->id(), 7);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kSendOnly);
  EXPECT_EQ(ch->type(), p.GetTupleType({p.GetBitsType(32), p.GetBitsType(1)}));
}

TEST(IrParserTest, ParseReceiveOnlyChannel) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch, Parser::ParseChannel(
                                             R"(chan meh(bits[32][4], id=0,
                         kind=single_value, ops=receive_only))",
                                             &p));
  EXPECT_EQ(ch->name(), "meh");
  EXPECT_EQ(ch->id(), 0);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kReceiveOnly);
  EXPECT_EQ(ch->type(), p.GetArrayType(4, p.GetBitsType(32)));
}

TEST(IrParserTest, ParseStreamingChannelWithStrictness) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch,
                           Parser::ParseChannel(
                               R"(chan foo(bits[32], id=42, kind=streaming,
                         flow_control=none, ops=send_receive,
                         strictness=arbitrary_static_order))",
                               &p));
  EXPECT_EQ(ch->name(), "foo");
  EXPECT_EQ(ch->id(), 42);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kSendReceive);
  EXPECT_EQ(ch->kind(), ChannelKind::kStreaming);
  EXPECT_EQ(ch->type(), p.GetBitsType(32));
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)->strictness(),
            ChannelStrictness::kArbitraryStaticOrder);
}

TEST(IrParserTest, ParseStreamingChannelWithExtraFifoMetadataNoFlops) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch,
                           Parser::ParseChannel(
                               R"(chan foo(bits[32], id=42, kind=streaming,
                         flow_control=none, ops=send_receive, fifo_depth=3,
                         bypass=false, fifo_wrapper=custom_fifo))",
                               &p));
  EXPECT_EQ(ch->name(), "foo");
  EXPECT_EQ(ch->id(), 42);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kSendReceive);
  ASSERT_EQ(ch->kind(), ChannelKind::kStreaming);
  EXPECT_EQ(ch->type(), p.GetBitsType(32));
  ASSERT_THAT(
      absl::down_cast<StreamingChannel*>(ch)->channel_config().fifo_config(),
      Not(Eq(std::nullopt)));
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .fifo_config()
                ->depth(),
            3);
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .fifo_config()
                ->bypass(),
            false);
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .fifo_config()
                ->fifo_wrapper(),
            "custom_fifo");
}

TEST(IrParserTest, ParseStreamingChannelWithExtraFifoMetadata) {
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * ch,
                           Parser::ParseChannel(
                               R"(chan foo(bits[32], id=42, kind=streaming,
                         flow_control=none, ops=send_receive, fifo_depth=3,
                         input_flop_kind=skid, output_flop_kind=zero_latency,
                         bypass=false))",
                               &p));
  EXPECT_EQ(ch->name(), "foo");
  EXPECT_EQ(ch->id(), 42);
  EXPECT_EQ(ch->supported_ops(), ChannelOps::kSendReceive);
  ASSERT_EQ(ch->kind(), ChannelKind::kStreaming);
  EXPECT_EQ(ch->type(), p.GetBitsType(32));
  ASSERT_THAT(
      absl::down_cast<StreamingChannel*>(ch)->channel_config().fifo_config(),
      Not(Eq(std::nullopt)));
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .fifo_config()
                ->depth(),
            3);
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .fifo_config()
                ->bypass(),
            false);
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .input_flop_kind(),
            FlopKind::kSkid);
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(ch)
                ->channel_config()
                .output_flop_kind(),
            FlopKind::kZeroLatency);
}

TEST(IrParserTest, PackageWithSingleDataElementChannels) {
  std::string program = R"(
package test

chan hbo(bits[32], id=0, kind=streaming, flow_control=none, ops=receive_only,
            fifo_depth=42)
chan mtv(bits[32], id=1, kind=streaming, flow_control=none, ops=send_only)

proc my_proc(my_token: token, my_state: bits[32], init={token, 42}) {
  receive.1: (token, bits[32]) = receive(my_token, channel=hbo)
  tuple_index.2: token = tuple_index(receive.1, index=0, id=2)
  tuple_index.3: bits[32] = tuple_index(receive.1, index=1, id=3)
  add.4: bits[32] = add(my_state, tuple_index.3, id=4)
  send.5: token = send(tuple_index.2, add.4, channel=mtv)
  next (send.5, add.4)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_EQ(package->procs().size(), 1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("my_proc"));
  EXPECT_EQ(proc->name(), "my_proc");
  XLS_ASSERT_OK_AND_ASSIGN(Channel * hbo, package->GetChannel("hbo"));
  EXPECT_THAT(absl::down_cast<StreamingChannel*>(hbo)->GetFifoDepth(),
              Optional(42));
  XLS_ASSERT_OK_AND_ASSIGN(Channel * mtv, package->GetChannel("mtv"));
  EXPECT_EQ(absl::down_cast<StreamingChannel*>(mtv)->GetFifoDepth(),
            std::nullopt);
}

TEST(IrParserTest, NodeNames) {
  std::string program = R"(package test

fn foo(x: bits[32] id=2, foobar: bits[32] id=3) -> bits[32] {
  add.1: bits[32] = add(x, foobar, id=1)
  ret qux: bits[32] = not(add.1, id=123)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, package->GetFunction("foo"));
  EXPECT_EQ(package->DumpIr(), program);

  Node* x = f->param(0);
  EXPECT_TRUE(x->HasAssignedName());
  EXPECT_EQ(x->GetName(), "x");
  EXPECT_EQ(x->id(), 2);

  Node* foobar = f->param(1);
  EXPECT_TRUE(foobar->HasAssignedName());
  EXPECT_EQ(foobar->GetName(), "foobar");
  EXPECT_EQ(foobar->id(), 3);

  Node* add = f->return_value()->operand(0);
  EXPECT_FALSE(add->HasAssignedName());
  EXPECT_EQ(add->GetName(), "add.1");
  EXPECT_EQ(add->id(), 1);

  Node* qux = f->return_value();
  EXPECT_TRUE(qux->HasAssignedName());
  EXPECT_EQ(qux->GetName(), "qux");
}

TEST(IrParserTest, IdAttributes) {
  const std::string input = R"(
fn f(x: bits[4]) -> bits[4] {
  foo: bits[4] = not(x)
  bar: bits[4] = not(foo, id=42)
  not.123: bits[4] = not(bar, id=123)
  ret not.333: bits[4] = not(not.123, id=333)
}
)";
  Package p("my_package");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, Parser::ParseFunction(input, &p));
  EXPECT_EQ(f->return_value()->id(), 333);
  EXPECT_EQ(f->return_value()->operand(0)->id(), 123);
  EXPECT_EQ(f->return_value()->operand(0)->operand(0)->id(), 42);
}

TEST(IrParserTest, ParseTopFunction) {
  const std::string input = R"(package test

top fn my_function(x: bits[32], y: bits[32]) -> bits[32] {
  ret add: bits[32] = add(x, y)
}

)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(FunctionBase * my_function,
                           pkg->GetFunction("my_function"));
  EXPECT_TRUE(pkg->GetTop().has_value());
  EXPECT_EQ(pkg->GetTop().value(), my_function);
}

TEST(IrParserTest, ParseTopProc) {
  const std::string input = R"(package test

top proc my_proc(tkn: token, st: bits[32], init={token, 42}) {
  literal: bits[32] = literal(value=1)
  add: bits[32] = add(literal, st)
  next (tkn, add)
}

)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(FunctionBase * my_proc, pkg->GetProc("my_proc"));
  EXPECT_TRUE(pkg->GetTop().has_value());
  EXPECT_EQ(pkg->GetTop().value(), my_proc);

  EXPECT_FALSE(pkg->ChannelsAreProcScoped());
}

TEST(IrParserTest, ParseTopBlock) {
  const std::string input = R"(package test

top block my_block(a: bits[32], b: bits[32], out: bits[32]) {
  a: bits[32] = input_port(name=a)
  b: bits[32] = input_port(name=b)
  add: bits[32] = add(a, b)
  out: () = output_port(add, name=out)
}

)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(FunctionBase * my_block, pkg->GetBlock("my_block"));
  EXPECT_TRUE(pkg->GetTop().has_value());
  EXPECT_EQ(pkg->GetTop().value(), my_block);
}

TEST(IrParserTest, ParseIIFunction) {
  std::string input = R"(package test

#[initiation_interval(12)]
top fn example() -> bits[32] {
  ret literal.1: bits[32] = literal(value=2, id=1)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(FunctionBase * f, pkg->GetFunction("example"));
  EXPECT_EQ(f->GetInitiationInterval(), 12);
}

TEST(IrParserTest, ParseIIProc) {
  std::string input = R"(package test

#[initiation_interval(12)]
top proc example(tkn: token, init={token}) {
  next (tkn)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(FunctionBase * f, pkg->GetProc("example"));
  EXPECT_EQ(f->GetInitiationInterval(), 12);
}

TEST(IrParserTest, ParseFifoInstantiationWithExtraFifoMeta) {
  constexpr std::string_view ir_text = R"(package test

block my_block(in: bits[32], out: bits[32]) {
  in: bits[32] = input_port(name=in)
  instantiation my_inst(data_type=bits[32], depth=3, bypass=true, register_push_outputs=false, register_pop_outputs=false, fifo_wrapper=custom_fifo, kind=fifo)
  in_inst_input: () = instantiation_input(in, instantiation=my_inst, port_name=push_data)
  pop_data_inst_output: bits[32] = instantiation_output(instantiation=my_inst, port_name=pop_data)
  out_output_port: () = output_port(pop_data_inst_output, name=out)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> p,
                           Parser::ParsePackage(ir_text));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b, p->GetBlock("my_block"));
  XLS_ASSERT_OK_AND_ASSIGN(Instantiation * inst,
                           b->GetInstantiation("my_inst"));
  ASSERT_EQ(inst->kind(), InstantiationKind::kFifo);
  const FifoConfig& fifo_config =
      inst->AsFifoInstantiation().value()->fifo_config();
  EXPECT_EQ(fifo_config.depth(), 3);
  EXPECT_EQ(fifo_config.bypass(), true);
  EXPECT_EQ(fifo_config.register_push_outputs(), false);
  EXPECT_EQ(fifo_config.register_pop_outputs(), false);
  EXPECT_EQ(fifo_config.fifo_wrapper(), "custom_fifo");
}

TEST(IrParserTest, ParseWithUnspecifiedIds) {
  std::string input = R"(package test

 top fn example() -> bits[32] {
   node0: bits[32] = literal(value=2)
   node1: bits[32] = literal(value=2, id=1)
   node2: bits[32] = literal(value=2)
   ret node3: bits[32] = literal(value=2, id=2)
 }
)";
  XLS_ASSERT_OK(Parser::ParsePackage(input).status());
}

TEST(IrParserTest, TrivialNewStyleProc) {
  const std::string input = R"(package test

top proc my_proc<>() {
}

)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  EXPECT_TRUE(pkg->ChannelsAreProcScoped());
}

TEST(IrParserTest, FfiAttribute) {
  const std::string input = R"(
package some_package

#[ffi_proto("""code_template: "verilog_module {fn} (.a({x}), .b({y}), .out({return}));"
""")]
fn ffi_callee(x: bits[32], y: bits[32]) -> bits[32] {
  ret add.1: bits[32] = add(x, y)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(FunctionBase * f, pkg->GetFunction("ffi_callee"));
  ASSERT_TRUE(f->ForeignFunctionData().has_value());
  EXPECT_EQ(f->ForeignFunctionData()->code_template(),
            "verilog_module {fn} (.a({x}), .b({y}), .out({return}));");
  EXPECT_FALSE(f->ForeignFunctionData()->has_delay_ps());
}

TEST(IrParserTest, ParseChannelPortMetadata) {
  constexpr std::string_view input = R"(package test

block my_block(in: bits[32], in_valid: bits[1], in_ready: bits[1],
               out: bits[32]) {
  #![channel_ports(name=foo, type=bits[32], direction=receive, kind=streaming, flop=skid, data_port=in, ready_port=in_ready, valid_port=in_valid, stage=3)]
  #![channel_ports(name=bar, type=bits[32], direction=send, kind=single_value, data_port=out)]
  in: bits[32] = input_port(name=in)
  in_valid: bits[1] = input_port(name=in_valid)
  data: bits[32] = literal(value=42)
  one: bits[1] = literal(value=1)
  out_port: () = output_port(data, name=out)
  in_ready_port: () = output_port(one, name=in_ready)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b, pkg->GetBlock("my_block"));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata foo_metadata,
      b->GetChannelPortMetadata("foo", ChannelDirection::kReceive));
  EXPECT_EQ(foo_metadata.channel_name, "foo");
  EXPECT_EQ(foo_metadata.type, pkg->GetBitsType(32));
  EXPECT_EQ(foo_metadata.direction, ChannelDirection::kReceive);
  EXPECT_EQ(foo_metadata.channel_kind, ChannelKind::kStreaming);
  EXPECT_EQ(foo_metadata.flop_kind, FlopKind::kSkid);
  EXPECT_THAT(foo_metadata.data_port, Optional(Eq("in")));
  EXPECT_THAT(foo_metadata.ready_port, Optional(Eq("in_ready")));
  EXPECT_THAT(foo_metadata.valid_port, Optional(Eq("in_valid")));
  EXPECT_THAT(foo_metadata.stage, Optional(3));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelPortMetadata bar_metadata,
      b->GetChannelPortMetadata("bar", ChannelDirection::kSend));
  EXPECT_EQ(bar_metadata.channel_name, "bar");
  EXPECT_EQ(bar_metadata.type, pkg->GetBitsType(32));
  EXPECT_EQ(bar_metadata.direction, ChannelDirection::kSend);
  EXPECT_EQ(bar_metadata.channel_kind, ChannelKind::kSingleValue);
  EXPECT_EQ(bar_metadata.flop_kind, FlopKind::kNone);
  EXPECT_THAT(bar_metadata.data_port, Optional(Eq("out")));
  EXPECT_EQ(bar_metadata.ready_port, std::nullopt);
  EXPECT_EQ(bar_metadata.valid_port, std::nullopt);
}

TEST(IrParserTest, BlockWithResetPort) {
  constexpr std::string_view input = R"(package test

block my_block(rst: bits[1]) {
  #![reset(port="rst", asynchronous=true, active_low=false)]
  rst: bits[1] = input_port(name=rst)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b, pkg->GetBlock("my_block"));
  EXPECT_THAT(
      b->GetResetBehavior(),
      Optional(ResetBehavior{.asynchronous = true, .active_low = false}));
}

TEST(IrParserTest, BlockWithProvenance) {
  constexpr std::string_view input = R"(package test

block my_block(rst: bits[1]) {
  #![provenance(name="foo", kind="proc")]
  rst: bits[1] = input_port(name=rst)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b, pkg->GetBlock("my_block"));
  EXPECT_THAT(b->GetProvenance(),
              Optional(BlockProvenance{.name = "foo",
                                       .kind = BlockProvenanceKind::kProc}));
}

TEST(IrParserTest, BlockWithSvTypes) {
  constexpr std::string_view ir_text = R"(package test

block my_block(in0: bits[32], in1: bits[32], out: bits[32]) {
  in0: bits[32] = input_port(name=in0, sv_type="foo")
  in1: bits[32] = input_port(name=in1)
  out_output_port: () = output_port(in0, name=out, sv_type="bar")
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(ir_text));
  XLS_ASSERT_OK_AND_ASSIGN(Block * b, pkg->GetBlock("my_block"));

  XLS_ASSERT_OK_AND_ASSIGN(InputPort * in0, b->GetInputPort("in0"));
  EXPECT_EQ(in0->system_verilog_type(), "foo");

  XLS_ASSERT_OK_AND_ASSIGN(InputPort * in1, b->GetInputPort("in1"));
  EXPECT_EQ(in1->system_verilog_type(), std::nullopt);

  XLS_ASSERT_OK_AND_ASSIGN(OutputPort * out, b->GetOutputPort("out"));
  EXPECT_EQ(out->system_verilog_type(), "bar");
}

TEST(IrParserTest, ParseScheduledBlock) {
  std::string input = R"(package test
scheduled_block b(x: bits[32], out: bits[32]) {
  iv0: bits[1] = literal(value=1, id=1)
  or0: bits[1] = literal(value=1, id=2)
  controlled_stage(iv0, or0) {
    x: bits[32] = input_port(name=x, id=3)
    out: () = output_port(x, name=out, id=4)
    active_inputs_valid aiv0: bits[1] = literal(value=1, id=5)
    active_outputs_ready aor0: bits[1] = literal(value=1, id=6)
    ret ov0: bits[1] = identity(aiv0, id=7)
  }
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, pkg->GetBlock("b"));
  EXPECT_TRUE(block->IsScheduled());
  ScheduledBlock* sb = absl::down_cast<ScheduledBlock*>(block);
  ASSERT_EQ(sb->stages().size(), 1);
  EXPECT_EQ(sb->stages()[0].inputs_valid(), sb->GetNode("iv0").value());
  EXPECT_EQ(sb->stages()[0].outputs_valid(), sb->GetNode("ov0").value());
  EXPECT_EQ(sb->stages()[0].active_inputs_valid(), sb->GetNode("aiv0").value());
  EXPECT_EQ(sb->stages()[0].active_outputs_ready(),
            sb->GetNode("aor0").value());
  EXPECT_EQ(sb->stages()[0].outputs_ready(), sb->GetNode("or0").value());
  EXPECT_TRUE(sb->stages()[0].contains(sb->GetInputPort("x").value()));
  EXPECT_TRUE(sb->stages()[0].contains(sb->GetOutputPort("out").value()));
  EXPECT_FALSE(sb->stages()[0].contains(sb->GetNode("iv0").value()));
  EXPECT_FALSE(sb->stages()[0].contains(sb->GetNode("or0").value()));
  EXPECT_TRUE(sb->stages()[0].contains(sb->GetNode("ov0").value()));
  EXPECT_TRUE(sb->stages()[0].contains(sb->GetNode("aiv0").value()));
  EXPECT_TRUE(sb->stages()[0].contains(sb->GetNode("aor0").value()));
}

TEST(IrParserTest, MultiStageScheduledBlock) {
  const std::string input = R"(package test
scheduled_block b(x: bits[32], out: bits[32]) {
  iv0: bits[1] = literal(value=1, id=1)
  or0: bits[1] = literal(value=1, id=2)
  controlled_stage(iv0, or0) {
    x: bits[32] = input_port(name=x, id=3)
    active_inputs_valid aiv0: bits[1] = literal(value=1, id=4)
    active_outputs_ready aor0: bits[1] = literal(value=1, id=5)
    ret ov0: bits[1] = identity(aiv0, id=6)
  }
  iv1: bits[1] = literal(value=1, id=7)
  or1: bits[1] = literal(value=1, id=8)
  controlled_stage(iv1, or1) {
    out: () = output_port(x, name=out, id=9)
    active_inputs_valid aiv1: bits[1] = literal(value=1, id=10)
    active_outputs_ready aor1: bits[1] = literal(value=1, id=11)
    ret ov1: bits[1] = identity(aiv1, id=12)
  }
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, pkg->GetBlock("b"));
  EXPECT_TRUE(block->IsScheduled());
  EXPECT_EQ(block->stages().size(), 2);
}

TEST(IrParserTest, ScheduledBlockWithNoStages) {
  const std::string input = R"(package test
scheduled_block b() {
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, pkg->GetBlock("b"));
  EXPECT_TRUE(block->IsScheduled());
  EXPECT_EQ(block->stages().size(), 0);
}

TEST(IrParserTest, ScheduledBlockWithMultipleStateReads) {
  const std::string input = R"(package test
scheduled_block b() {
  source proc foo(__state: bits[32], init={0}) {
  }
  iv0: bits[1] = literal(value=1, id=1)
  or0: bits[1] = literal(value=1, id=2)
  controlled_stage(iv0, or0) {
    active_inputs_valid aiv0: bits[1] = literal(value=1, id=3)
    active_outputs_ready aor0: bits[1] = literal(value=1, id=4)
    __state_1: bits[32] = state_read(state_element=__state, id=5)
    __state_2: bits[32] = state_read(state_element=__state, id=6)
    sum: bits[32] = add(__state_1, __state_2, id=7)
    ret ov0: bits[1] = identity(aiv0, id=8)
  }
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, pkg->GetBlock("b"));
  EXPECT_TRUE(block->IsScheduled());
}

TEST(IrParserTest, ScheduledBlockWithEmptyStage) {
  const std::string input = R"(package test
scheduled_block b() {
  iv0: bits[1] = literal(value=1, id=1)
  or0: bits[1] = literal(value=1, id=2)
  controlled_stage(iv0, or0) {
    active_inputs_valid aiv0: bits[1] = literal(value=1, id=3)
    active_outputs_ready aor0: bits[1] = literal(value=1, id=4)
    ret ov0: bits[1] = identity(aiv0, id=5)
  }
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Package> pkg,
                           Parser::ParsePackage(input));
  XLS_ASSERT_OK_AND_ASSIGN(Block * block, pkg->GetBlock("b"));
  EXPECT_TRUE(block->IsScheduled());
  EXPECT_EQ(block->stages().size(), 1);
}

TEST(IrParserTest, ParseAttributeWithArguments) {
  std::string program = R"(
package test

#[fuzz_test(domains = `parameter_domains { arbitrary: true }`)]
fn main(x: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_EQ(package->functions().size(), 1);
  Function* func = package->functions().front().get();
  EXPECT_TRUE(func->HasAttribute(AttributeKind::kFuzzTest));
  absl::Span<const AttributeData> attributes = func->attributes();
  ASSERT_EQ(attributes.size(), 1);
  const AttributeData& attr = attributes[0];
  EXPECT_EQ(attr.kind(), AttributeKind::kFuzzTest);
  ASSERT_EQ(attr.args().size(), 1);
  const AttributeData::Argument& arg = attr.args()[0];
  ASSERT_TRUE(
      std::holds_alternative<AttributeData::StringKeyValueArgument>(arg));
  const auto& skv = std::get<AttributeData::StringKeyValueArgument>(arg);
  EXPECT_EQ(skv.first, "domains");
  EXPECT_EQ(skv.second, "parameter_domains { arbitrary: true }");
  EXPECT_TRUE(skv.is_backticked);
}

TEST(IrParserTest, ParseAttributeWithRangeDomain) {
  xls::PackageInterfaceProto::Function function_proto;
  PackageInterfaceProto::FuzzTestDomain* domain =
      function_proto.add_parameter_domains();
  PackageInterfaceProto::FuzzTestDomain::Range* range = domain->mutable_range();
  range->mutable_min()->mutable_bits()->set_bit_count(8);
  range->mutable_min()->mutable_bits()->set_data("\000", 1);
  range->mutable_max()->mutable_bits()->set_bit_count(8);
  range->mutable_max()->mutable_bits()->set_data("\144", 1);

  google::protobuf::TextFormat::Printer printer;
  printer.SetSingleLineMode(true);
  std::string proto_str;
  ASSERT_TRUE(printer.PrintToString(function_proto, &proto_str));

  std::string program = absl::StrFormat(R"(
package test

#[fuzz_test(domains = `%s`)]
fn main(x: bits[8]) -> bits[8] {
  ret x: bits[8] = param(name=x)
}
)",
                                        proto_str);

  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_EQ(package->functions().size(), 1);
  Function* func = package->functions().front().get();
  EXPECT_TRUE(func->HasAttribute(AttributeKind::kFuzzTest));
  absl::Span<const AttributeData> attributes = func->attributes();
  ASSERT_EQ(attributes.size(), 1);
  const AttributeData& attr = attributes[0];
  EXPECT_EQ(attr.kind(), AttributeKind::kFuzzTest);
  ASSERT_EQ(attr.args().size(), 1);
  const AttributeData::Argument& arg = attr.args()[0];
  ASSERT_TRUE(
      std::holds_alternative<AttributeData::StringKeyValueArgument>(arg));
  const auto& skv = std::get<AttributeData::StringKeyValueArgument>(arg);
  EXPECT_EQ(skv.first, "domains");
  EXPECT_EQ(skv.second, proto_str);
  EXPECT_TRUE(skv.is_backticked);
}

TEST(IrParserTest, ParseAttributeWithBrokenBacktick) {
  std::string program = R"(
package test

#[fuzz_test(domains = `u32:0..100)]
fn main(x: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
)";
  EXPECT_THAT(Parser::ParsePackage(program).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unterminated quoted string")));
}

TEST(IrParserTest, ParseAttributeEmptyFuzzTest) {
  std::string program = R"ir(
package test

#[fuzz_test]
fn main(x: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
)ir";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  EXPECT_EQ(package->functions().size(), 1);
  Function* func = package->functions().front().get();
  EXPECT_TRUE(func->HasAttribute(AttributeKind::kFuzzTest));
  absl::Span<const AttributeData> attributes = func->attributes();
  ASSERT_EQ(attributes.size(), 1);
  const AttributeData& attr = attributes[0];
  EXPECT_EQ(attr.kind(), AttributeKind::kFuzzTest);
  EXPECT_TRUE(attr.args().empty());
}

TEST(IrParserTest, ParseAttributeExtraArgument) {
  std::string program = R"ir(
package test

#[fuzz_test(domains = `u32:0..100`, extra = 42)]
fn main(x: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
)ir";
  EXPECT_THAT(Parser::ParsePackage(program).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid keyword argument")));
}

TEST(IrParserTest, ParseAttributeInvalidDomainType) {
  std::string program = R"ir(
package test

#[fuzz_test(domains = "u32:0..100")]
fn main(x: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
)ir";
  EXPECT_THAT(
      Parser::ParsePackage(program).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected token of type \"backticked string\"")));
}

TEST(IrParserTest, FunctionParamWithSourceInfo) {
  std::string program = R"(package test
file_number 1 "path/to/source.x"

fn foo(x: bits[32] pos=[(1, 20, 5)]) -> bits[32] {
  ret x: bits[32] = param(name=x, pos=[(1, 20, 5)])
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Function * func, package->GetFunction("foo"));
  ASSERT_EQ(func->params().size(), 1);
  Param* param = func->params().front();
  EXPECT_FALSE(param->loc().Empty());
  EXPECT_EQ(param->loc().ToString(), "[(1,20,5)]");
}

TEST(IrParserTest, ProcStateWithSourceInfoAndRoundTrip) {
  std::string program = R"(package test
file_number 1 "path/to/source.x"

proc foo(x: bits[32] pos=[(1, 10, 2)], init={42}) {
  next (x)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  ASSERT_EQ(proc->GetStateElementCount(), 1);
  StateElement* state = proc->GetStateElement(0);
  EXPECT_FALSE(state->loc().Empty());
  EXPECT_EQ(state->loc().ToString(), "[(1,10,2)]");

  std::string dumped = proc->DumpIr();
  EXPECT_THAT(dumped, HasSubstr("x: bits[32] pos=[(1,10,2)]"));

  Package p2("p2");
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc2, Parser::ParseProc(dumped, &p2));
  ASSERT_EQ(proc2->GetStateElementCount(), 1);
  EXPECT_EQ(proc2->GetStateElement(0)->loc().ToString(), "[(1,10,2)]");
}

TEST(IrParserTest, ProcStateWithIdAndPosInAnyOrder) {
  std::string program = R"(package test
file_number 1 "path/to/source.x"

proc foo(a: bits[32] id=5 pos=[(1, 10, 2)], b: bits[32] pos=[(1, 20, 4)] id=12, init={42, 100}) {
  next (a, b)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  ASSERT_EQ(proc->GetStateElementCount(), 2);
  StateElement* a = proc->GetStateElement(0);
  StateElement* b = proc->GetStateElement(1);
  EXPECT_EQ(a->loc().ToString(), "[(1,10,2)]");
  EXPECT_EQ(b->loc().ToString(), "[(1,20,4)]");
}

TEST(IrParserTest, StateElementToStringWithPos) {
  Package p("my_package");
  StateElement state(
      "my_state", p.GetBitsType(32), Value(UBits(42, 32)),
      SourceInfo(SourceLocation(Fileno(1), Lineno(10), Colno(5))));
  EXPECT_EQ(state.ToString(),
            "state my_state(bits[32], initial_value=42, non_synth=false, "
            "pos=[(1,10,5)])");
}

TEST(IrParserTest, EmptyCasesSelectAndPrioritySelect) {
  constexpr std::string_view kProgram = R"(package test

fn f(s0: bits[0], s2: bits[2], d: bits[8]) -> (bits[8], bits[8], bits[8]) {
  ps: bits[8] = priority_sel(s0, cases=[], default=d)
  sel0: bits[8] = sel(s0, cases=[], default=d)
  sel2: bits[8] = sel(s2, cases=[], default=d)
  ret out: (bits[8], bits[8], bits[8]) = tuple(ps, sel0, sel2)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(kProgram));
  std::string dumped = package->DumpIr();
  XLS_ASSERT_OK(Parser::ParsePackage(dumped));

  constexpr std::string_view kBadSelNoDefault = R"(package test
fn f(s2: bits[2]) -> bits[8] {
  ret x: bits[8] = sel(s2, cases=[])
}
)";
  EXPECT_THAT(Parser::ParsePackage(kBadSelNoDefault),
              StatusIs(absl::StatusCode::kInvalidArgument));

  constexpr std::string_view kBadOneHotSel = R"(package test
fn f(s0: bits[0]) -> bits[8] {
  ret x: bits[8] = one_hot_sel(s0, cases=[])
}
)";
  EXPECT_THAT(Parser::ParsePackage(kBadOneHotSel),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(IrParserTest, ProcNextValuesAreSortedByParsedId) {
  // The parser adds each node before setting its id to the one in the text, so
  // next_value.20 is added before next_value.10 but must sort after it.
  std::string program = R"(
package test

proc foo(st: bits[32], init={0}) {
  st_read: bits[32] = state_read(state_element=st, id=1)
  lit: bits[1] = literal(value=1, id=2)
  not_lit: bits[1] = not(lit, id=3)
  next_value.20: () = next_value(state_element=st, value=st_read, predicate=lit, id=20)
  next_value.10: () = next_value(state_element=st, value=st_read, predicate=not_lit, id=10)
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, package->GetProc("foo"));
  XLS_ASSERT_OK_AND_ASSIGN(StateElement * st,
                           proc->GetStateElementByName("st"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * next_10, proc->GetNode("next_value.10"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * next_20, proc->GetNode("next_value.20"));
  ASSERT_THAT(proc->next_values(st), ElementsAre(next_10, next_20));

  // RemoveNode finds the node in the set by its id.
  XLS_ASSERT_OK(proc->RemoveNode(next_10));
  EXPECT_THAT(proc->next_values(st), ElementsAre(next_20));
}

TEST(IrParserTest, StagesAreSortedByAssignedId) {
  // `unused` has no id in the text, so the parser assigns it one after adding
  // it to its stage.
  std::string program = R"(
package test

scheduled_fn f(x: bits[32] id=1) -> bits[32] {
  stage {
    unused: bits[32] = not(x)
    ret neg.2: bits[32] = neg(x, id=2)
  }
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(auto package, Parser::ParsePackage(program));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, package->GetFunction("f"));
  XLS_ASSERT_OK_AND_ASSIGN(Node * unused, f->GetNode("unused"));
  Node* neg = f->return_value();
  ASSERT_GT(unused->id(), neg->id());
  ASSERT_THAT(f->stages()[0].logic(), ElementsAre(neg, unused));

  // RemoveNode finds the node in its stage by its id.
  XLS_ASSERT_OK(f->RemoveNode(unused));
  EXPECT_THAT(f->stages()[0].logic(), ElementsAre(neg));
}

namespace {

struct MalformedCase {
  std::string_view name;
  std::string_view ir;
  std::string_view expected_error;
};

class MalformedIrParserTest : public ::testing::TestWithParam<MalformedCase> {};

TEST_P(MalformedIrParserTest, RejectsMalformedInput) {
  const MalformedCase& test_case = GetParam();
  EXPECT_THAT(Parser::ParsePackageNoVerify(test_case.ir),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr(test_case.expected_error)))
      << test_case.ir;
}

INSTANTIATE_TEST_SUITE_P(
    MalformedInputs, MalformedIrParserTest,
    ::testing::Values(
        // Truncated inputs at EOF.
        MalformedCase{"TruncatedChannelAtEof", "package test\nchan c(bits[8],",
                      ""},
        MalformedCase{"TruncatedTupleParamAtEof",
                      "package test\nfn f(x: (bits[8]", "Expected ')'"},
        MalformedCase{"UnexpectedCloseParenInFunctionBody",
                      "package test\nfn f(x: bits[8]) -> bits[8] { ) }", ""},
        // Negative array size.
        MalformedCase{"NegativeArraySize",
                      R"(package test
fn f(x: bits[1][-1]) -> bits[1] {
  ret literal.1: bits[1] = literal(value=0, id=1)
}
)",
                      "Array size must be non-negative"},
        // Tuple literal with more elements than its declared tuple type.
        MalformedCase{"TupleLiteralTooManyElements",
                      R"(package test
fn f() -> (bits[8], bits[8]) {
  ret literal.1: (bits[8], bits[8]) = literal(value=(0, 1, 2), id=1)
}
)",
                      "Too many elements in tuple literal"},
        // Array literal with more elements than its declared array type.
        MalformedCase{"ArrayLiteralTooManyElements",
                      R"(package test
fn f() -> bits[8][2] {
  ret literal.1: bits[8][2] = literal(value=[0, 1, 2], id=1)
}
)",
                      "Too many elements in array literal"},
        // Non-bits return type on umul / smul.
        MalformedCase{"UMulNonBitsReturnType",
                      R"(package test
fn f(x: bits[8] id=1) -> () {
  ret umul.2: () = umul(x, x, id=2)
}
)",
                      "should be a bits type"},
        MalformedCase{"SMulNonBitsReturnType",
                      R"(package test
fn f(x: bits[8] id=1) -> () {
  ret smul.2: () = smul(x, x, id=2)
}
)",
                      "should be a bits type"},
        // Negative tuple_index and negative array_slice width.
        MalformedCase{"TupleIndexNegativeIndex",
                      R"(package test
fn f(x: (bits[8], bits[8]) id=1) -> bits[8] {
  ret tuple_index.2: bits[8] = tuple_index(x, index=-1, id=2)
}
)",
                      "out of range"},
        MalformedCase{"ArraySliceNegativeWidth",
                      R"(package test
fn f(x: bits[8][2] id=1, s: bits[1] id=2) -> bits[8][1] {
  ret array_slice.3: bits[8][1] = array_slice(x, s, width=-1, id=3)
}
)",
                      "must have width > 0"},
        // Negative widths on bit ops (using non-bits declared type for
        // extend/decode so parsing reaches the builder width checks).
        MalformedCase{"BitSliceNegativeWidth",
                      R"(package test
fn f(x: bits[8] id=1) -> bits[1] {
  ret bit_slice.2: bits[1] = bit_slice(x, start=0, width=-1, id=2)
}
)",
                      "BitSlice width must be non-negative"},
        MalformedCase{"DynamicBitSliceNegativeWidth",
                      R"(package test
fn f(x: bits[8] id=1, s: bits[2] id=2) -> bits[1] {
  ret dynamic_bit_slice.3: bits[1] = dynamic_bit_slice(x, s, width=-1, id=3)
}
)",
                      "DynamicBitSlice width must be non-negative"},
        MalformedCase{"ZeroExtendNegativeBitCount",
                      R"(package test
fn f(x: bits[8] id=1) -> () {
  ret zero_ext.2: () = zero_ext(x, new_bit_count=-1, id=2)
}
)",
                      "ZeroExtend new_bit_count must be non-negative"},
        MalformedCase{"SignExtendNegativeBitCount",
                      R"(package test
fn f(x: bits[8] id=1) -> () {
  ret sign_ext.2: () = sign_ext(x, new_bit_count=-1, id=2)
}
)",
                      "SignExtend new_bit_count must be non-negative"},
        MalformedCase{"DecodeNegativeWidth",
                      R"(package test
fn f(x: bits[8] id=1) -> () {
  ret decode.2: () = decode(x, width=-1, id=2)
}
)",
                      "Decode width must be non-negative"},
        // Overflowing concat and one_hot output bit widths.
        MalformedCase{"ConcatBitWidthOverflow",
                      R"(package test
fn f(a: bits[9223372036854775805] id=1, b: bits[8] id=2) -> bits[1] {
  ret concat.3: bits[1] = concat(a, b, id=3)
}
)",
                      "overflows int64_t"},
        MalformedCase{"OneHotBitWidthOverflow",
                      R"(package test
fn f(x: bits[9223372036854775807] id=1) -> bits[1] {
  ret oh.2: bits[1] = one_hot(x, lsb_prio=true, id=2)
}
)",
                      "One-hot output bit width overflows int64_t"},
        // Zero-operand array_concat and non-array map operand.
        MalformedCase{"ArrayConcatZeroOperands",
                      R"(package test
fn f() -> bits[1][1] {
  ret a: bits[1][1] = array_concat(id=1)
}
)",
                      "ArrayConcat requires at least one operand"},
        MalformedCase{"MapNonArrayOperand",
                      R"(package test
fn id(a: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(a, id=2)
}
fn f(x: bits[1] id=3) -> bits[1] {
  ret m: bits[1] = map(x, to_apply=id, id=4)
}
)",
                      "Operand of map must be array-typed"},
        // INT64_MAX node IDs (param, id attribute, generated name,
        // ParseNode overflow, SetUnassignedNodeIds overflow, and legacy proc
        // next-state overflow).
        MalformedCase{"ParamInt64MaxNodeId",
                      R"(package test
fn f(x: bits[8] id=9223372036854775807) -> bits[8] {
  ret not.1: bits[8] = not(x, id=1)
}
)",
                      "must be less than INT64_MAX"},
        MalformedCase{"NodeAttrInt64MaxNodeId",
                      R"(package test
fn f(x: bits[8] id=1) -> bits[8] {
  ret not.9223372036854775807: bits[8] = not(x, id=9223372036854775807)
}
)",
                      "must be less than INT64_MAX"},
        MalformedCase{"GeneratedNameInt64MaxNodeId",
                      R"(package test
fn f(x: bits[8] id=1) -> bits[8] {
  ret not.9223372036854775807: bits[8] = not(x)
}
)",
                      "must be less than INT64_MAX"},
        MalformedCase{"ParseNodeNextIdOverflow",
                      R"(package test
fn f(x: bits[8] id=9223372036854775806) -> bits[8] {
  ret y: bits[8] = not(x)
}
)",
                      "Package next_node_id overflowed INT64_MAX @"},
        MalformedCase{"SetUnassignedNodeIdsOverflow",
                      R"(package test
fn f(x: bits[8]) -> bits[8] {
  ret not.9223372036854775806: bits[8] = not(x, id=9223372036854775806)
}
)",
                      "while assigning unassigned node IDs"},
        MalformedCase{"LegacyProcNextStateNodeIdOverflow",
                      R"(package test
proc p(s: bits[8] id=9223372036854775806, init={0}) {
  next (s)
}
)",
                      "while building proc next-state nodes"},
        // Oversized int64_t/bool metadata literals are rejected without BigInt
        // conversion.
        MalformedCase{"OversizedBitsWidthMetadataLiteral",
                      R"(package test
fn f(x: bits[10000000000000000000]) -> bits[1] {
  ret literal.1: bits[1] = literal(value=0, id=1)
}
)",
                      "Value is not representable as an int64_t"},
        MalformedCase{"OversizedBoolMetadataLiteral",
                      R"(package test
fn f(x: bits[1] id=1) -> bits[2] {
  ret oh: bits[2] = one_hot(x, lsb_prio=10000000000000000000, id=2)
}
)",
                      "Value is not representable as a bool"},
        // Composite type flat bit count and leaf count limits in types and
        // ops.
        MalformedCase{"ArrayTypeFlatBitCountOverflow",
                      R"(package test
fn f(x: bits[9223372036854775807][2] id=1) -> bits[1] {
  ret literal.2: bits[1] = literal(value=0, id=2)
}
)",
                      "Array type flat bit count overflows int64_t"},
        MalformedCase{"ArrayTypeLeafCountOverflow",
                      R"(package test
fn f(x: bits[0][9223372036854775807] id=1) -> bits[1] {
  ret literal.2: bits[1] = literal(value=0, id=2)
}
)",
                      "Array type leaf count exceeds maximum"},
        MalformedCase{"TupleTypeFlatBitCountOverflow",
                      R"(package test
fn f(x: (bits[9223372036854775807], bits[9223372036854775807]) id=1) -> bits[1] {
  ret literal.2: bits[1] = literal(value=0, id=2)
}
)",
                      "Tuple type flat bit count overflows int64_t"},
        MalformedCase{"TupleOpFlatBitCountOverflow",
                      R"(package test
fn f(x: bits[9223372036854775807] id=1) -> bits[1] {
  ret t: bits[1] = tuple(x, x, id=2)
}
)",
                      "Tuple type flat bit count overflows int64_t"},
        MalformedCase{"ArrayConcatOpFlatBitCountOverflow",
                      R"(package test
fn f(a: bits[9223372036854775807][1] id=1) -> bits[1][1] {
  ret c: bits[1][1] = array_concat(a, a, id=2)
}
)",
                      "Array type flat bit count overflows int64_t"},
        // Malformed ops inside scheduled_fn, scheduled_proc,
        // scheduled_block, and block return errors immediately rather than
        // propagating a null BValue.
        MalformedCase{"ScheduledFnMalformedBitSlice",
                      R"(package test
scheduled_fn f(x: bits[8] id=1) -> bits[1] {
  stage {
    ret bit_slice.2: bits[1] = bit_slice(x, start=0, width=-1, id=2)
  }
}
)",
                      "BitSlice width must be non-negative"},
        MalformedCase{"ScheduledProcMalformedBitSlice",
                      R"(package test
scheduled_proc p(s: bits[8] id=1, init={0}) {
  stage {
    bad: bits[1] = bit_slice(s, start=0, width=-1, id=2)
  }
  next (s)
}
)",
                      "BitSlice width must be non-negative"},
        MalformedCase{"ScheduledBlockMalformedBitSlice",
                      R"(package test
scheduled_block b(in: bits[8], out: bits[1]) {
  in: bits[8] = input_port(name=in, id=1)
  iv: bits[1] = literal(value=1, id=2)
  or0: bits[1] = literal(value=1, id=3)
  controlled_stage(iv, or0) {
    active_inputs_valid aiv: bits[1] = literal(value=1, id=4)
    active_outputs_ready aor: bits[1] = literal(value=1, id=5)
    bad: bits[1] = bit_slice(in, start=0, width=-1, id=6)
    ret ov: bits[1] = identity(aiv, id=7)
  }
  out: () = output_port(iv, name=out, id=8)
}
)",
                      "BitSlice width must be non-negative"},
        MalformedCase{"BlockMalformedBitSlice",
                      R"(package test
block b(in: bits[8], out: bits[1]) {
  in: bits[8] = input_port(name=in, id=1)
  bad: bits[1] = bit_slice(in, start=0, width=-1, id=2)
  out: () = output_port(bad, name=out, id=3)
}
)",
                      "BitSlice width must be non-negative"},
        // Non-blocking receive on INT64_MAX-width channel with mismatched
        // declared type does not construct an overflowing tuple type.
        MalformedCase{"NonBlockingReceiveOverflowingChannelTypeMismatch",
                      R"(package test
chan ch(bits[9223372036854775807], id=0, kind=streaming, ops=receive_only, flow_control=none)
proc p(tkn: token, init={token}) {
  rcv: bits[1] = receive(tkn, channel=ch, blocking=false, id=1)
  next (tkn)
}
)",
                      "Receive op type is type:"},
        // Duplicate input_port / output_port names return builder errors
        // instead of dereferencing a null BValue before
        // set_system_verilog_type.
        MalformedCase{"DuplicateInputPortWithSvType",
                      R"(package test
block b(in: bits[8], out: bits[8]) {
  in: bits[8] = input_port(name=in, id=1)
  in2: bits[8] = input_port(name=in, sv_type="logic", id=2)
  out: () = output_port(in, name=out, id=3)
}
)",
                      "Unable to add port to block"},
        MalformedCase{"DuplicateOutputPortWithSvType",
                      R"(package test
block b(in: bits[8], out: bits[8]) {
  in: bits[8] = input_port(name=in, id=1)
  out: () = output_port(in, name=out, id=2)
  out2: () = output_port(in, name=out, sv_type="logic", id=3)
}
)",
                      "Unable to add port to block"}),
    [](const ::testing::TestParamInfo<MalformedCase>& info) {
      return std::string(info.param.name);
    });

}  // namespace

// Zero-leaf array with INT64_MAX elements parses in O(1) without hanging.
TEST(IrParserTest, ParsesZeroLeafInt64MaxArrayInConstantTime) {
  XLS_EXPECT_OK(Parser::ParsePackage(R"(package test
fn f(x: ()[9223372036854775807] id=1) -> bits[1] {
  ret literal.2: bits[1] = literal(value=0, id=2)
}
)"));
}

// Returning a parameter whose ID is INT64_MAX - 1 does not allocate a new
// node ID and should parse cleanly.
TEST(IrParserTest, ParsesFunctionReturningParamWithInt64MaxMinusOneId) {
  XLS_EXPECT_OK(Parser::ParsePackage(R"(package test
fn f(x: bits[8] id=9223372036854775806) -> bits[8] {
  ret x: bits[8] = param(name=x, id=9223372036854775806)
}
)"));
}

// scheduled_block `ret` without `source fn` returns InvalidArgumentError
// instead of hitting a CHECK failure.
TEST(IrParserTest, ScheduledBlockRetWithoutSourceFnRejected) {
  constexpr std::string_view kSchedBlockRetNoSourceIr = R"(package test
scheduled_block b() {
  x: bits[8] = literal(value=0, id=1)
  ret x
}
)";
  EXPECT_THAT(Parser::ParsePackageNoVerify(kSchedBlockRetNoSourceIr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("function source")));
}

// scheduled_block `ret` with `source proc` returns InvalidArgumentError
// instead of hitting a CHECK failure.
TEST(IrParserTest, ScheduledBlockRetWithSourceProcRejected) {
  constexpr std::string_view kSchedBlockRetProcSourceIr = R"(package test
scheduled_block b() {
  source proc foo(__state: bits[8], init={0}) {
  }
  x: bits[8] = literal(value=0, id=1)
  ret x
}
)";
  EXPECT_THAT(Parser::ParsePackageNoVerify(kSchedBlockRetProcSourceIr),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("function source")));
}

}  // namespace xls
