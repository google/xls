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

#include "xls/dslx/frontend/tabulate_utils.h"

#include <memory>
#include <optional>
#include <string_view>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/parse_and_typecheck.h"

namespace xls::dslx {
namespace {

using ::testing::ElementsAre;

TEST(TabulateUtilsTest, GetTabulateRowMdFn) {
  constexpr std::string_view kProgram = R"(
fn plain(x: u3) -> u3 { x }

#[tabulate]
fn bare(x: u3) -> u3 { x }

#[tabulate(domains=`u3:0..2`)]
fn domains_only(x: u3) -> u3 { x }

#[tabulate(headers="In | Out")]
fn headers_only(x: u3) -> u3 { x }

#[tabulate(row_md_fn=fmt_row)]
fn row_fn_only(x: u3) -> u3 { x }

#[tabulate(headers="A | B | Sum", row_md_fn=fmt_add, domains=`u3:0..2, u3:0..2`)]
fn all_args(a: u3, b: u3) -> u3 { a + b }
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));

  std::optional<Function*> plain = module->GetMember<Function>("plain");
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(GetTabulateRowMdFn(**plain), std::nullopt);

  std::optional<Function*> bare = module->GetMember<Function>("bare");
  ASSERT_TRUE(bare.has_value());
  EXPECT_EQ(GetTabulateRowMdFn(**bare), std::nullopt);

  std::optional<Function*> domains_only =
      module->GetMember<Function>("domains_only");
  ASSERT_TRUE(domains_only.has_value());
  EXPECT_EQ(GetTabulateRowMdFn(**domains_only), std::nullopt);

  std::optional<Function*> headers_only =
      module->GetMember<Function>("headers_only");
  ASSERT_TRUE(headers_only.has_value());
  EXPECT_EQ(GetTabulateRowMdFn(**headers_only), std::nullopt);

  std::optional<Function*> row_fn_only =
      module->GetMember<Function>("row_fn_only");
  ASSERT_TRUE(row_fn_only.has_value());
  EXPECT_EQ(GetTabulateRowMdFn(**row_fn_only), "fmt_row");

  std::optional<Function*> all_args = module->GetMember<Function>("all_args");
  ASSERT_TRUE(all_args.has_value());
  EXPECT_EQ(GetTabulateRowMdFn(**all_args), "fmt_add");
}

TEST(TabulateUtilsTest, GetTabulateHeaders) {
  constexpr std::string_view kProgram = R"(
fn plain(x: u3) -> u3 { x }

#[tabulate]
fn bare(x: u3) -> u3 { x }

#[tabulate(domains=`u3:0..2`)]
fn domains_only(x: u3) -> u3 { x }

#[tabulate(row_md_fn=fmt_row)]
fn row_fn_only(x: u3) -> u3 { x }

#[tabulate(headers="In | Out")]
fn headers_only(x: u3) -> u3 { x }

#[tabulate(headers="A | B | Sum", row_md_fn=fmt_add, domains=`u3:0..2, u3:0..2`)]
fn all_args(a: u3, b: u3) -> u3 { a + b }
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));

  std::optional<Function*> plain = module->GetMember<Function>("plain");
  ASSERT_TRUE(plain.has_value());
  EXPECT_EQ(GetTabulateHeaders(**plain), std::nullopt);

  std::optional<Function*> bare = module->GetMember<Function>("bare");
  ASSERT_TRUE(bare.has_value());
  EXPECT_EQ(GetTabulateHeaders(**bare), std::nullopt);

  std::optional<Function*> domains_only =
      module->GetMember<Function>("domains_only");
  ASSERT_TRUE(domains_only.has_value());
  EXPECT_EQ(GetTabulateHeaders(**domains_only), std::nullopt);

  std::optional<Function*> row_fn_only =
      module->GetMember<Function>("row_fn_only");
  ASSERT_TRUE(row_fn_only.has_value());
  EXPECT_EQ(GetTabulateHeaders(**row_fn_only), std::nullopt);

  std::optional<Function*> headers_only =
      module->GetMember<Function>("headers_only");
  ASSERT_TRUE(headers_only.has_value());
  EXPECT_EQ(GetTabulateHeaders(**headers_only), "In | Out");

  std::optional<Function*> all_args = module->GetMember<Function>("all_args");
  ASSERT_TRUE(all_args.has_value());
  EXPECT_EQ(GetTabulateHeaders(**all_args), "A | B | Sum");
}

TEST(TabulateUtilsTest, SplitPipeDelimitedRow) {
  EXPECT_THAT(SplitPipeDelimitedRow(" a | b | c "), ElementsAre("a", "b", "c"));
  EXPECT_THAT(SplitPipeDelimitedRow("  | col one | col two |  "),
              ElementsAre("col one", "col two"));
  EXPECT_THAT(SplitPipeDelimitedRow("| a | b"), ElementsAre("", "a", "b"));
  EXPECT_THAT(SplitPipeDelimitedRow("a | b |"), ElementsAre("a", "b", ""));
  EXPECT_THAT(SplitPipeDelimitedRow(" only "), ElementsAre("only"));
  EXPECT_THAT(SplitPipeDelimitedRow("|only|"), ElementsAre("only"));
  EXPECT_THAT(SplitPipeDelimitedRow("| a |   | c |"),
              ElementsAre("a", "", "c"));
  EXPECT_THAT(SplitPipeDelimitedRow("|"), ElementsAre("", ""));
}

}  // namespace
}  // namespace xls::dslx
