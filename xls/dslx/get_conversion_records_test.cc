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

#include "xls/dslx/get_conversion_records.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/conversion_record.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/parse_and_typecheck.h"
#include "xls/dslx/type_system/parametric_env.h"

namespace xls::dslx {
namespace {

class GetConversionRecordsTest : public ::testing::Test {
 public:
  absl::StatusOr<TypecheckedModule> ParseAndTypecheck(
      std::string_view text, std::string_view path,
      std::string_view module_name, ImportData* import_data) {
    return xls::dslx::ParseAndTypecheck(text, path, module_name, import_data,
                                        /* comments= */ nullptr);
  }
};

TEST_F(GetConversionRecordsTest, SimpleLinearCallgraph) {
  constexpr std::string_view kProgram = R"(
fn g() -> u32 { u32:42 }
fn f() -> u32 { g() }
fn main() -> u32 { f() }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(3, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "g");
  EXPECT_EQ(order[1].f()->identifier(), "f");
  EXPECT_EQ(order[2].f()->identifier(), "main");
}

TEST_F(GetConversionRecordsTest, SimpleLinearCallgraphWithEntry) {
  constexpr std::string_view kProgram = R"(
fn g() -> u32 { u32:42 }
fn f() -> u32 { g() }
fn main() -> u32 { f() }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           tm.module->GetMemberOrError<Function>("f"));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecordsForEntry(f, tm.type_info, std::nullopt));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "g");
  EXPECT_EQ(order[1].f()->identifier(), "f");
}

TEST_F(GetConversionRecordsTest, MultipleCallsToSameFunction) {
  constexpr std::string_view kProgram = R"(
fn g() -> u32 { u32:42 }
fn main() -> u32 { g() + g() }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "g");
  EXPECT_EQ(order[1].f()->identifier(), "main");
}

TEST_F(GetConversionRecordsTest, ParametricFn) {
  constexpr std::string_view kProgram = R"(
fn f<N: u32>(x: bits[N]) -> u32 { N }
fn main() -> u32 { f(u2:0) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "f");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}}));
  EXPECT_EQ(order[1].f()->identifier(), "main");
  EXPECT_EQ(order[1].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, ParametricFnWithEntry) {
  constexpr std::string_view kProgram = R"(
fn f<N: u32>(x: bits[N]) -> u32 { N }
fn g() -> u32 { f(u2:0) }
fn main() -> u32 { f(u3:0) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(Function * g,
                           tm.module->GetMemberOrError<Function>("g"));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecordsForEntry(g, tm.type_info, std::nullopt));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "f");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}}));
  EXPECT_EQ(order[1].f()->identifier(), "g");
  EXPECT_EQ(order[1].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, ParametricFnCalledTwice) {
  constexpr std::string_view kProgram = R"(
fn f<N: u32>(x: bits[N]) -> u32 { N }
fn main() -> u32 { f(u2:0) + f(u2:1) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "f");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}}));
  EXPECT_EQ(order[1].f()->identifier(), "main");
  EXPECT_EQ(order[1].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, ParametricFnCalledDifferentParametrics) {
  constexpr std::string_view kProgram = R"(
fn f<N: u32>(x: bits[N]) -> u32 { N }
fn main() -> u32 { f(u2:0) + f(u3:1) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  // Two for f, one for main.
  ASSERT_EQ(3, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "f");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}}));
  EXPECT_EQ(order[1].f()->identifier(), "f");
  EXPECT_EQ(order[1].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/3)}}));
  EXPECT_EQ(order[2].f()->identifier(), "main");
  EXPECT_EQ(order[2].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, ParametricProc) {
  constexpr std::string_view kProgram = R"(
proc P<N: u32> {
  x: uN[N];
  init {zero!<uN[N]>()}
  config(x: uN[N]) { (x, ) }
  next(x: uN[N]) { x }
}

proc top {
  init{}
  config() {
    spawn P<u32:2>(u2:1);
    spawn P<u32:2>(u2:1);
    spawn P<u32:4>(u4:2);
    ()
  }
  next(x: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(3, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "P.next");
  const ConversionRecord* config_record = order[0].config_record();
  EXPECT_NE(config_record, nullptr);
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}}));
  EXPECT_EQ(order[1].f()->identifier(), "P.next");
  config_record = order[1].config_record();
  EXPECT_NE(config_record, nullptr);
  EXPECT_NE(order[1].config_record(), nullptr);
  EXPECT_EQ(order[1].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/4)}}));
  EXPECT_EQ(order[2].f()->identifier(), "top.next");
  EXPECT_EQ(order[2].parametric_env(), ParametricEnv());
  EXPECT_TRUE(order[2].IsTop());
}

TEST_F(GetConversionRecordsTest, TransitiveParametric) {
  constexpr std::string_view kProgram = R"(
fn g<M: u32>(x: bits[M]) -> u32 { M }
fn f<N: u32>(x: bits[N]) -> u32 { g(x) }
fn main() -> u32 { f(u2:0) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(3, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "g");
  order[0].parametric_env(),
      ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
          {"M", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}});
  EXPECT_EQ(order[1].f()->identifier(), "f");
  EXPECT_EQ(order[1].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/2)}}));
  EXPECT_EQ(order[2].f()->identifier(), "main");
  EXPECT_EQ(order[2].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, BuiltinIsElided) {
  constexpr std::string_view kProgram = R"(
fn main() -> u32 { fail!("failure", u32:0) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(1, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "main");
  EXPECT_EQ(order[0].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, BasicProc) {
  constexpr std::string_view kProgram = R"(
proc foo {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc main {
  init { () }
  config() {
    spawn foo();
    ()
  }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "foo.next");
  // The first proc is spawned, so it cannot be top.
  EXPECT_TRUE(order[1].IsTop());
  EXPECT_EQ(order[1].f()->identifier(), "main.next");
}

TEST_F(GetConversionRecordsTest, TwoPossibleTopProcs) {
  constexpr std::string_view kProgram = R"(
proc foo {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc main {
  init { () }
  config() { () }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "foo.next");
  // It picks the first one as top.
  EXPECT_TRUE(order[0].IsTop());
  EXPECT_EQ(order[1].f()->identifier(), "main.next");
}

TEST_F(GetConversionRecordsTest, GetForEntry) {
  constexpr std::string_view kProgram = R"(
proc foo {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc main {
  init { () }
  config() { () }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           tm.module->GetMemberOrError<Proc>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecordsForEntry(proc, tm.type_info, std::nullopt));
  ASSERT_EQ(1, order.size());
  EXPECT_TRUE(order[0].IsTop());
  EXPECT_EQ(order[0].f()->identifier(), "main.next");
}

TEST_F(GetConversionRecordsTest, BasicProcWithEntry) {
  constexpr std::string_view kProgram = R"(
proc foo {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc bar {
  init { () }
  config() {
    spawn foo();
    ()
  }
  next(state: ()) { () }
}

proc main {
  init { () }
  config() {
    spawn foo();
    ()
  }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * bar,
                           tm.module->GetMemberOrError<Proc>("bar"));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecordsForEntry(bar, tm.type_info, std::nullopt));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "foo.next");
  EXPECT_EQ(order[1].f()->identifier(), "bar.next");
  EXPECT_TRUE(order[1].IsTop());
}

TEST_F(GetConversionRecordsTest, SpawnedProcWithEntry) {
  constexpr std::string_view kProgram = R"(
proc foo {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc bar {
  init { () }
  config() {
    spawn foo();
    ()
  }
  next(state: ()) { () }
}

proc main {
  init { () }
  config() {
    spawn foo();
    ()
  }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * foo,
                           tm.module->GetMemberOrError<Proc>("foo"));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecordsForEntry(foo, tm.type_info, std::nullopt));
  ASSERT_EQ(1, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "foo.next");
  EXPECT_TRUE(order[0].IsTop());
}

TEST_F(GetConversionRecordsTest, ProcNetwork) {
  constexpr std::string_view kProgram = R"(
fn f0() -> u32 {
  u32:42
}

fn f1() -> u32 {
  u32:24
}

proc p2 {
  init { u32:3 }
  config() { () }

  next(x: u32) {
    f0()
  }
}

proc p1 {
  init { u32:8 }
  config() {
    spawn p2();
    ()
  }
  next(i: u32) {
    i
  }
}

proc p0 {
  init { u32:1000 }
  config() {
    spawn p2();
    spawn p1();
    ()
  }
  next(i: u32) {
    let j = f1();
    f0() + j
  }
}

proc main {
  init { () }
  config() {
    spawn p0();
    spawn p1();
    spawn p2();
    ()
  }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(6, order.size());

  EXPECT_EQ(order[0].f()->identifier(), "f0");
  EXPECT_EQ(order[1].f()->identifier(), "f1");
  EXPECT_EQ(order[2].f()->identifier(), "p2.next");
  EXPECT_EQ(order[3].f()->identifier(), "p1.next");
  EXPECT_EQ(order[4].f()->identifier(), "p0.next");
  EXPECT_EQ(order[5].f()->identifier(), "main.next");
  // All the other procs are spawned, so they cannot be top, and we converted
  // the whole module so none of the functions are top.
  EXPECT_TRUE(order[5].IsTop());
}

TEST_F(GetConversionRecordsTest, ProcNetworkWithTwoTopLevelProcs) {
  constexpr std::string_view kProgram = R"(
proc p2 {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc p1 {
  init { () }
  config() { () }
  next(state: ()) { () }
}

proc p0 {
  init { () }
  config() {
    spawn p1();
    spawn p2();
    ()
  }
  next(state: ()) { () }
}

proc main {
  init { () }
  config() {
    spawn p1();
    spawn p2();
    ()
  }
  next(state: ()) { () }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(4, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "p2.next");
  EXPECT_EQ(order[1].f()->identifier(), "p1.next");
  EXPECT_EQ(order[2].f()->identifier(), "p0.next");
  EXPECT_EQ(order[3].f()->identifier(), "main.next");
}

TEST_F(GetConversionRecordsTest, TestFunction) {
  constexpr std::string_view kProgram = R"(
fn f<N: u32>(x: bits[N]) -> u32 { N }

#[test]
fn my_test() { assert_eq(f<u32:8>(u8:1), u32:8) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/true));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "f");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/8)}}));
  EXPECT_EQ(order[1].f()->identifier(), "my_test");
  EXPECT_EQ(order[1].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, TestFunctionOutputsErrorWhenDisabled) {
  constexpr std::string_view kProgram = R"(
fn f<N: u32>(x: bits[N]) -> u32 { N }

#[test]
fn my_test() { assert_eq(f<u32:8>(u8:1), u32:8) }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "my_test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto records,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/false));
  EXPECT_TRUE(records.empty());
}

TEST_F(GetConversionRecordsTest, TopProcSpawnedOnlyByTestUtility) {
  constexpr std::string_view kProgram = R"(
proc Unused {
  config(_x: u32) {}
  init {}
  next(_: ()) {}
}

proc NeedsConfigValue {
  x: u32;
  config(x: u32) { (x,) }
  init { u32:0 }
  next(state: u32) { state + x }
}

pub proc Producer {
  out_ch: chan<bool> out;
  config(out_ch: chan<bool> out) { (out_ch,) }
  init {}
  next(_: ()) { send(join(), out_ch, true); }
}

#[cfg(test)]
proc TestUtility {
  config(terminator: chan<bool> out) {
    spawn NeedsConfigValue(42);
    spawn Producer(terminator);
  }
  init {}
  next(_: ()) {}
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/false));
  ASSERT_EQ(order.size(), 1);
  EXPECT_EQ(order[0].f()->identifier(), "Producer.next");
  EXPECT_TRUE(order[0].IsTop());
}

constexpr std::string_view kTestProc = R"(
proc P<N: u32> {
  x: uN[N];
  init {zero!<uN[N]>()}
  config(x: uN[N]) { (x, ) }
  next(x: uN[N]) { x }
}

#[test_proc]
proc test {
  init{}
  config(terminator: chan<bool> out) {
    spawn P<u32:4>(u4:2);
    ()
  }
  next(x: ()) { () }
}
)";

TEST_F(GetConversionRecordsTest, TestProc) {
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kTestProc, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/true));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "P.next");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/4)}}));
  EXPECT_EQ(order[1].f()->identifier(), "test.next");
}

TEST_F(GetConversionRecordsTest, TestProcOutputsErrorWhenDisabled) {
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kTestProc, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto records,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/false));
  EXPECT_TRUE(records.empty());
}

constexpr std::string_view kTestProcDef = R"(
#![feature(explicit_state_access)]

proc P<N: u32> {
  c_in: chan<uN[N]> in,
  c_out: chan<uN[N]> out,
}

impl P<N> {
  fn new(c_in: chan<uN[N]> in, c_out: chan<uN[N]> out) -> Self {
    P { c_in, c_out }
  }

  fn next(self) {
    let (tok, val) = recv(join(), self.c_in);
    send(tok, self.c_out, val);
  }
}

#[test]
proc test_proc_def {
  c_out: chan<u4> out,
  c_in: chan<u4> in,
  terminator: chan<bool> out,
}

impl test_proc_def {
  fn new(terminator: chan<bool> out) -> Self {
    let (c_out, p_in) = chan<u4>("c_out");
    let (p_out, c_in) = chan<u4>("c_in");
    P<u32:4>::new(p_in, p_out).spawn();
    test_proc_def { c_out, c_in, terminator }
  }

  fn next(self) {
    send(join(), self.terminator, true);
  }
}
)";

TEST_F(GetConversionRecordsTest, TestProcDef) {
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kTestProcDef, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/true));
  ASSERT_EQ(2, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "next");
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/4)}}));
  EXPECT_EQ(order[1].f()->identifier(), "next");
}

TEST_F(GetConversionRecordsTest, TestProcDefOutputsEmptyWhenDisabled) {
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kTestProcDef, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      auto records,
      GetConversionRecords(tm.module, tm.type_info, /*include_tests=*/false));
  EXPECT_TRUE(records.empty());
}

TEST_F(GetConversionRecordsTest, Quickcheck) {
  constexpr std::string_view kProgram = R"(
#[quickcheck]
fn identity(x: u32) -> bool { x == x }
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(1, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "identity");
  EXPECT_EQ(order[0].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, ImplWithFn) {
  constexpr std::string_view kProgram = R"(
struct S {
  field: u32
}

impl S {
  fn f(self: Self) -> u32 { self.field }
}
)";
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "test", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  ASSERT_EQ(1, order.size());
  EXPECT_EQ(order[0].f()->identifier(), "f");
  EXPECT_EQ(order[0].parametric_env(), ParametricEnv());
}

TEST_F(GetConversionRecordsTest, SpawnTree) {
  constexpr std::string_view kProgram = R"(
proc spawnee2<N:u32, M:u16> {
  init { }
  config() { () }
  next(state: ()) { () }
}

proc spawnee1<N:u32> {
  init { }
  config() {
    spawn spawnee2<N, u16:1>();
    spawn spawnee2<N, u16:2>();
  }
  next(state: ()) { () }
}

pub proc main {
  init { }
  config() {
    spawn spawnee1<u32:3>();
    spawn spawnee1<u32:4>();
  }
  next(state: ()) { () }
}
)";

  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "test.x", "main", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<ConversionRecord> order,
      GetConversionRecords(tm.module, tm.type_info, false));
  // 4 of spawnee2, 2 of spawnee1 and 1 of main.
  ASSERT_EQ(7, order.size());
  EXPECT_EQ(order[0].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/3)},
                {"M", InterpValue::MakeUBits(/*bit_count=*/16, /*value=*/1)}}));
  EXPECT_EQ(order[1].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/3)},
                {"M", InterpValue::MakeUBits(/*bit_count=*/16, /*value=*/2)}}));
  EXPECT_EQ(order[2].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/4)},
                {"M", InterpValue::MakeUBits(/*bit_count=*/16, /*value=*/1)}}));
  EXPECT_EQ(order[3].parametric_env(),
            ParametricEnv(absl::flat_hash_map<std::string, InterpValue>{
                {"N", InterpValue::MakeUBits(/*bit_count=*/32, /*value=*/4)},
                {"M", InterpValue::MakeUBits(/*bit_count=*/16, /*value=*/2)}}));
  EXPECT_EQ(order[6].f()->identifier(), "main.next");
  EXPECT_TRUE(order[6].IsTop());
}

}  // namespace

}  // namespace xls::dslx
