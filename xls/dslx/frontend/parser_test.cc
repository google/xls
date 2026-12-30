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

#include "xls/dslx/frontend/parser.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest-spi.h"
#include "gtest/gtest.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xls/common/attribute_data.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/file/get_runfile_path.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/command_line_utils.h"
#include "xls/dslx/error_test_utils.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/bindings.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/builtins_metadata.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/scanner.h"
#include "xls/dslx/frontend/tabulate_utils.h"
#include "xls/dslx/virtualizable_file_system.h"
#include "xls/ir/channel.h"
#include "xls/ir/format_preference.h"
#include "xls/ir/format_strings.h"

namespace xls::dslx {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class ParserTest : public ::testing::Test {
 public:
  absl::StatusOr<std::unique_ptr<Module>> Parse(std::string_view program,
                                                bool parse_fn_stubs = false) {
    scanner_.emplace(file_table_, Fileno(0), std::string(program));
    parser_.emplace("test", &*scanner_, parse_fn_stubs);
    return parser_->ParseModule();
  }

  std::unique_ptr<Module> RoundTrip(
      std::string_view program,
      std::optional<std::string_view> target = std::nullopt,
      bool parse_fn_stubs = false) {
    absl::StatusOr<std::unique_ptr<Module>> module =
        Parse(program, parse_fn_stubs);
    if (!module.ok()) {
      UniformContentFilesystem vfs(program);
      TryPrintError(module.status(), file_table_, vfs);
      XLS_EXPECT_OK(module) << module.status();
      return nullptr;
    }
    std::unique_ptr<Module> module_ptr = std::move(*module);
    if (target.has_value()) {
      EXPECT_EQ(module_ptr->ToString(), *target);
    } else {
      EXPECT_EQ(module_ptr->ToString(), program);
    }
    return module_ptr;
  }

  std::unique_ptr<Module> ExpectParsesSuccessfully(std::string_view program) {
    absl::StatusOr<std::unique_ptr<Module>> module = Parse(program);
    if (!module.ok()) {
      UniformContentFilesystem vfs(program);
      TryPrintError(module.status(), file_table_, vfs);
      XLS_EXPECT_OK(module) << module.status();
      return nullptr;
    }
    return std::move(*module);
  }

  // Note: given expression text should have no free variables other than those
  // in "predefine": those are defined a builtin name definitions (like the DSLX
  // builtins are).
  absl::StatusOr<Expr*> ParseExpr(std::string_view expr_text,
                                  absl::Span<const std::string> predefine = {},
                                  bool populate_dslx_builtins = false) {
    scanner_.emplace(file_table_, Fileno(0), std::string{expr_text});
    parser_.emplace("test", &*scanner_);
    Bindings b;

    Module& mod = *parser_->module_;
    if (populate_dslx_builtins) {
      for (auto const& it : GetParametricBuiltins()) {
        std::string name(it.first);
        b.Add(name, mod.GetOrCreateBuiltinNameDef(name));
      }
    }

    for (const std::string& s : predefine) {
      b.Add(s, mod.GetOrCreateBuiltinNameDef(s));
    }
    absl::StatusOr<Expr*> expr = parser_->ParseExpression(/*bindings=*/b);
    if (!expr.ok()) {
      UniformContentFilesystem vfs(expr_text);
      TryPrintError(expr.status(), file_table_, vfs);
    }
    return expr;
  }

  Expr* RoundTripExpr(std::string_view expr_text,
                      absl::Span<const std::string> predefine = {},
                      bool populate_dslx_builtins = false,
                      std::optional<std::string> target = std::nullopt) {
    absl::StatusOr<Expr*> expr =
        ParseExpr(expr_text, predefine, populate_dslx_builtins);
    if (!expr.ok()) {
      XLS_EXPECT_OK(expr.status());
      return nullptr;
    }

    EXPECT_EQ((*expr)->ToString(), target.has_value() ? *target : expr_text);

    return *expr;
  }

  // Allows the private ParseTypeAnnotation method to be used by subtypes (test
  // instances).
  absl::StatusOr<TypeAnnotation*> ParseTypeAnnotation(Parser& p,
                                                      Bindings& bindings) {
    return p.ParseTypeAnnotation(bindings);
  }

  // Parses `program` with the builtin stubs module loaded, so that the builtin
  // I/O object structs (e.g. `Source`, `Sink`) are bound.
  absl::StatusOr<std::unique_ptr<Module>> ParseWithBuiltinStubs(
      std::string_view program) {
    XLS_ASSIGN_OR_RETURN(builtin_stubs_, LoadBuiltinStubs(file_table_));
    scanner_.emplace(file_table_, file_table_.GetOrCreate("test.x"),
                     std::string(program));
    parser_.emplace("test", &*scanner_);
    return parser_->ParseModule(/*bindings=*/nullptr, builtin_stubs_.get());
  }

  FileTable file_table_;
  std::unique_ptr<Module> builtin_stubs_;
  std::optional<Scanner> scanner_;
  std::optional<Parser> parser_;
};

TEST(BindingsTest, BindingsStack) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  Bindings top;
  Bindings leaf0(&top);
  Bindings leaf1(&top);

  auto* a = module.GetOrCreateBuiltinNameDef("a");
  auto* b = module.GetOrCreateBuiltinNameDef("b");
  auto* c = module.GetOrCreateBuiltinNameDef("c");

  top.Add("a", a);
  leaf0.Add("b", b);
  leaf1.Add("c", c);

  Pos pos(Fileno(0), 0, 0);
  Span span(pos, pos);

  // Everybody can resolve the binding in "top".
  EXPECT_THAT(leaf0.ResolveNodeOrError("a", span, file_table), IsOkAndHolds(a));
  EXPECT_THAT(leaf1.ResolveNodeOrError("a", span, file_table), IsOkAndHolds(a));
  EXPECT_THAT(top.ResolveNodeOrError("a", span, file_table), IsOkAndHolds(a));

  EXPECT_THAT(top.ResolveNodeOrError("b", span, file_table),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot find a definition for name: \"b\"")));
  EXPECT_THAT(leaf1.ResolveNodeOrError("b", span, file_table),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot find a definition for name: \"b\"")));
  EXPECT_THAT(leaf0.ResolveNodeOrError("c", span, file_table),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot find a definition for name: \"c\"")));

  EXPECT_THAT(leaf0.ResolveNodeOrError("b", span, file_table), IsOkAndHolds(b));
  EXPECT_THAT(leaf1.ResolveNodeOrError("c", span, file_table), IsOkAndHolds(c));
}

TEST_F(ParserTest, TestRoundTripFailsOnSyntaxError) {
  EXPECT_NONFATAL_FAILURE(RoundTrip("invalid-program"), "ParseError:");
}

TEST_F(ParserTest, TestIdentityFunction) {
  RoundTrip(R"(fn f(x: u32) -> u32 {
    x
})");
}

TEST_F(ParserTest, DuplicateFn) {
  EXPECT_NONFATAL_FAILURE(
      RoundTrip(R"(fn f(){} fn f(){})"),
      "Function 'f' is defined in this module multiple times");
}

TEST_F(ParserTest, DuplicateMember) {
  EXPECT_NONFATAL_FAILURE(RoundTrip(R"(fn f(){} struct f {})"),
                          "already contains a member named `f`");
}

TEST_F(ParserTest, TestIdentityFunctionWithLet) {
  std::unique_ptr<Module> module = RoundTrip(R"(fn f(x: u32) -> u32 {
    let y = x;
    y
})");
  std::optional<Function*> maybe_f = module->GetFunction("f");
  ASSERT_TRUE(maybe_f.has_value());
  Function* f = maybe_f.value();
  ASSERT_NE(f, nullptr);
  StatementBlock* f_body = f->body();
  ASSERT_EQ(f_body->statements().size(), 2);
}

TEST_F(ParserTest, TestBlockOfUnitNoSemi) {
  RoundTripExpr(R"({
    ()
})");
}

TEST_F(ParserTest, TestBlockOfUnitWithSemi) {
  RoundTripExpr(R"({
    ();
})");
}

TEST_F(ParserTest, TestBlockOfTwoUnits) {
  Expr* e = RoundTripExpr(R"({
    ();
    ()
})");
  ASSERT_NE(e, nullptr);
  auto* block = dynamic_cast<StatementBlock*>(e);
  ASSERT_NE(block, nullptr);
  ASSERT_EQ(block->statements().size(), 2);
  EXPECT_TRUE(
      std::holds_alternative<Expr*>(block->statements().at(0)->wrapped()));
  EXPECT_TRUE(
      std::holds_alternative<Expr*>(block->statements().at(1)->wrapped()));
}

TEST_F(ParserTest, TestTokenIdentity) {
  RoundTrip(R"(fn f(t: token) -> token {
    t
})");
}

TEST_F(ParserTest, ImplDefRoundTrip) {
  RoundTrip(R"(pub struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
})");
}

TEST_F(ParserTest, ImplWithFunctionDefRoundTrip) {
  RoundTrip(R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func() -> u9 {
        u9:0
    }
})");
}

TEST_F(ParserTest, ImplWithMethodDefRoundTrip) {
  std::unique_ptr<Module> module = RoundTrip(R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func(self) -> u9 {
        self.a
    }
}
fn main() -> u9 {
    let st = foo { a: u9:5, b: u16:0 };
    st.my_func()
})");
  Impl* impl = module->GetImpls().at(0);
  EXPECT_TRUE(impl->GetFunction("my_func").has_value());
}

TEST_F(ParserTest, ImplWithTypeAlias) {
  RoundTrip(R"(struct Foo {
    a: u32,
}
impl Foo {
    type T = u32;
    fn my_func(self, b: T) -> T {
        self.a + b
    }
})");
}

TEST_F(ParserTest, ImplWithParametricTypeAlias) {
  RoundTrip(R"(struct Foo<N: u32> {
}
impl Foo<N> {
    type T = uN[N];
    fn my_func(a: T) -> T {
        a
    }
})");
}

TEST_F(ParserTest, ImplWithExternallyUsedTypeAlias) {
  RoundTrip(R"(struct Foo {
}
impl Foo {
    type T = u32;
}
const C = zero!<Foo::T>();)");
}

TEST_F(ParserTest, StructDefWithSelfReference) {
  RoundTrip(R"(struct Foo {
    a: uN[Self::LIMIT],
})");
}

TEST_F(ParserTest, ParametricStructDefWithSelfReference) {
  RoundTrip(R"(struct Foo<N: u32> {
    a: uN[Self::LIMIT],
})");
}

TEST_F(ParserTest, ProcDefWithSelfReference) {
  RoundTrip(R"(proc Foo {
    a: uN[Self::LIMIT],
    b: u32,
})");
}

TEST_F(ParserTest, StructDefWithSelfTypeAliasReference) {
  RoundTrip(R"(struct Foo {
    a: Self::T,
})");
}

TEST_F(ParserTest, ParametricStructDefWithSelfTypeAliasReference) {
  RoundTrip(R"(struct Foo<N: u32> {
    a: Self::T<N>[3],
})");
}

TEST_F(ParserTest, ImplWithExplicitSelfType) {
  RoundTrip(R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func(self: Self) -> u9 {
        self.a
    }
}
fn main() -> u9 {
    let st = foo { a: u9:5, b: u16:0 };
    st.my_func()
})");
}

TEST_F(ParserTest, ImplFunctionOnTypeRefAnnotation) {
  RoundTrip(R"(struct foo<N: u32> {
}
impl foo {
    const CONST = u32:2;
}
fn main() -> u32 {
    foo<u32:2>::CONST
})");
}

TEST_F(ParserTest, ImplWithMethodMultipleParams) {
  RoundTrip(R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func(self, mult: u9) -> u9 {
        self.a * mult
    }
})");
}

TEST_F(ParserTest, ParametricStructsWithSameBindingName) {
  constexpr std::string_view kProgram = R"(
struct S<M: u32> {}
struct T<M: u32> {}

impl S<M> {}
impl T<M> {}
)";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module,
                           parser.ParseModule());
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s_struct,
                           module->GetMemberOrError<StructDef>("S"));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * t_struct,
                           module->GetMemberOrError<StructDef>("T"));
  EXPECT_NE(
      absl::down_cast<TypeRefTypeAnnotation*>((*s_struct->impl())->struct_ref())
          ->parametrics()[0],
      absl::down_cast<TypeRefTypeAnnotation*>((*t_struct->impl())->struct_ref())
          ->parametrics()[0]);
}

TEST_F(ParserTest, ParametricImplWithInterveningConstant) {
  constexpr std::string_view kProgram = R"(
struct S<M: u32> {}
const M = u32:5;

// M here refers to the formal parameter in S and not the constant M.
impl S<M> {}
)";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module,
                           parser.ParseModule());
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s_struct,
                           module->GetMemberOrError<StructDef>("S"));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * const_m,
                           module->GetMemberOrError<ConstantDef>("M"));
  EXPECT_NE(absl::down_cast<NameRef*>(
                ToAstNode(absl::down_cast<TypeRefTypeAnnotation*>(
                              (*s_struct->impl())->struct_ref())
                              ->parametrics()[0]))
                ->name_def(),
            const_m->name_def());
}

TEST_F(ParserTest, ParametricProcDef) {
  RoundTrip(R"(proc Loopback<N: u32> {
    c_in: chan<uN[N]> in,
    c_out: chan<uN[N]> out,
}
impl Loopback<N> {
    fn new(c_in: chan<uN[N]> in, c_out: chan<uN[N]> out) -> Self {
        Loopback { c_in: c_in, c_out: c_out }
    }
    fn next(self) {
        let (t, val) = recv(join(), self.c_in);
        send(t, self.c_out, val);
    }
})");
}

TEST_F(ParserTest, GenericProcDef) {
  RoundTrip(R"(#![feature(generics)]

proc Loopback<T: type> {
    c_in: chan<T> in,
    c_out: chan<T> out,
}
impl Loopback<T> {
    fn new(c_in: chan<T> in, c_out: chan<T> out) -> Self {
        Loopback { c_in: c_in, c_out: c_out }
    }
    fn next(self) {
        let (t, val) = recv(join(), self.c_in);
        send(t, self.c_out, val);
    }
})");
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagSourceUsed) {
  constexpr std::string_view kProgram = R"(
proc Loopback<N: u32> {
    c_in: Source<uN[N]>,
    c_out: chan<uN[N]> out,
}
impl Loopback<N> {
    fn new(c_in: Source<uN[N]>, c_out: chan<uN[N]> out) -> Self {
        Loopback { c_in: c_in, c_out: c_out }
    }
    fn next(self) {}
}
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`Source` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagSinkUsed) {
  constexpr std::string_view kProgram = R"(
proc Loopback<N: u32> {
    c_in: chan<uN[N]> in,
    c_out: Sink<uN[N]>,
}
impl Loopback<N> {
    fn new(c_in: chan<uN[N]> in, c_out: Sink<uN[N]>) -> Self {
        Loopback { c_in: c_in, c_out: c_out }
    }
    fn next(self) {}
}
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`Sink` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagIOResultUsed) {
  constexpr std::string_view kProgram = R"(
fn f(r: IOResult<u32>) {}
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`IOResult` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagChannelConfigCreation) {
  constexpr std::string_view kProgram = R"(
fn f() {
    let config = ChannelConfig { fifo_depth: u32:8 };
}
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`ChannelConfig` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsWithFeatureFlagBindToBuiltinStubs) {
  constexpr std::string_view kProgram = R"(
#![feature(io_objects)]
struct Foo {
    src: Source<u32>,
    snk: Sink<u32>,
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module,
                           ParseWithBuiltinStubs(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * foo,
                           module->GetMemberOrError<StructDef>("Foo"));
  ASSERT_EQ(foo->members().size(), 2);
  auto get_struct_def = [](const StructMemberNode* member) -> StructDef* {
    auto* type = dynamic_cast<const TypeRefTypeAnnotation*>(member->type());
    if (type == nullptr) {
      return nullptr;
    }
    TypeDefinition def = type->type_ref()->type_definition();
    return std::holds_alternative<StructDef*>(def) ? std::get<StructDef*>(def)
                                                   : nullptr;
  };

  StructDef* source = get_struct_def(foo->members()[0]);
  ASSERT_NE(source, nullptr);
  EXPECT_EQ(source->owner(), builtin_stubs_.get());
  ASSERT_TRUE(source->impl().has_value());
  EXPECT_TRUE((*source->impl())->GetFunction("recv").has_value());

  StructDef* sink = get_struct_def(foo->members()[1]);
  ASSERT_NE(sink, nullptr);
  EXPECT_EQ(sink->owner(), builtin_stubs_.get());
  ASSERT_TRUE(sink->impl().has_value());
  EXPECT_TRUE((*sink->impl())->GetFunction("send").has_value());
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagChannelStrictnessUsed) {
  constexpr std::string_view kProgram = R"(
const S = ChannelStrictness::TOTAL_ORDER;
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`ChannelStrictness` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagFlowControlType) {
  constexpr std::string_view kProgram = R"(
fn f(x: FlowControl) {}
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`FlowControl` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagChannelConfigNew) {
  constexpr std::string_view kProgram = R"(
const C = ChannelConfig::new(u32:4);
)";
  EXPECT_THAT(ParseWithBuiltinStubs(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("`ChannelConfig` requires "
                                 "#![feature(io_objects)]")));
}

TEST_F(ParserTest, IOObjectsNoFeatureFlagUserDefinedSameNames) {
  constexpr std::string_view kProgram = R"(
const ChannelStrictness = u32:2;

enum FlowControl : u2 {
  A = 0,
  B = 1,
}

struct ChannelConfig {
  x: FlowControl,
}

impl ChannelConfig {
  fn new() -> ChannelConfig {
    ChannelConfig { x: FlowControl::A }
  }
}

fn f(x: FlowControl, y: u32) -> (ChannelConfig, u32) {
  let _ = x;
  let z = match y {
    Source => Source + ChannelStrictness,
  };
  (ChannelConfig::new(), z)
}
)";
  XLS_EXPECT_OK(ParseWithBuiltinStubs(kProgram));
}

TEST_F(ParserTest, EmptyTrait) {
  RoundTrip(R"(pub trait Foo {
})",
            /*target=*/std::nullopt, /*parse_fn_stubs=*/true);
}

TEST_F(ParserTest, TraitWithFunctions) {
  RoundTrip(R"(pub trait Foo {
    fn foo(a: u32) -> u32;
    fn bar(self) -> uN[bit_count<Self>()];
})",
            /*target=*/std::nullopt, /*parse_fn_stubs=*/true);
}

TEST_F(ParserTest, NonPublicTrait) {
  RoundTrip(R"(trait Foo {
    fn foo(a: u32) -> u32;
    fn bar(self) -> uN[bit_count<Self>()];
})",
            /*target=*/std::nullopt, /*parse_fn_stubs=*/true);
}

TEST_F(ParserTest, TraitWithNoNameFails) {
  EXPECT_THAT(Parse(R"(pub trait {
    fn foo(a: u32) -> u32;
    fn bar(self) -> uN[bit_count<Self>()];
})",
                    /*parse_fn_stubs=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected 'identifier', got '{'")));
}

TEST_F(ParserTest, TraitWithConstantFails) {
  EXPECT_THAT(Parse(R"(pub trait Foo {
    const FOO = u32:1;
})",
                    /*parse_fn_stubs=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Only functions are supported in traits.")));
}

TEST(ParserErrorTest, LetMut) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    let mut x = u32:0;
    x
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr("`mut` and mutable bindings are not supported in DSLX")));
}

TEST(ParserErrorTest, ImplWithMisplacedSelf) {
  constexpr std::string_view kProgram = R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func(b: u32, self, mult: u9) -> u9 {
        self.a * mult
    }
}
fn main() -> u9 {
    self.a
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module.status(),
              IsPosError("ParseError",
                         HasSubstr("`self` must be the first parameter")));
}

TEST(ParserErrorTest, SelfOutsideImpl) {
  constexpr std::string_view kProgram = R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func(self, mult: u9) -> u9 {
        self.a * mult
    }
}
fn main() -> u9 {
    self.a
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("Cannot find a definition for name: \"self\"")));
}

TEST(ParserErrorTest, DuplicateParamNamesAreParseError) {
  constexpr std::string_view kProgram = R"(fn f(a: u4, a: u4) -> u4 { a })";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr("Name `a` is defined more than once in parameter list")));
}

TEST(ParserErrorTest, SelfParamOutsideImpl) {
  constexpr std::string_view kProgram = "fn n(self";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("`self` parameter cannot be used "
                                         "outside of a `trait` or `impl`")));
}

TEST(ParserErrorTest, SelfTypeOutsideImplReturnType) {
  constexpr std::string_view kProgram = R"(fn e(n: u2) -> Self { () })";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr(
              "Type `Self` cannot be used outside of a `trait` or `impl`")));
}

TEST(ParserErrorTest, RecursionInReturnTypeDefinition) {
  // The function name should not be in scope while parsing its signature;
  // referencing it in the return type should be a parse-time name error.
  constexpr std::string_view kProgram = "fn p()->xN[p()]{}";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("Cannot find a definition for name: \"p\"")));
}

TEST(ParserErrorTest, ImplUsingMisnamedSelf) {
  constexpr std::string_view kProgram = R"(struct foo { }
impl foo {
    fn my_func(me: Self) -> Self {
        me
    }
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("Parameter with type `Self` must be named `self`")));
}

TEST(ParserErrorTest, ImplUsingSelfInFunction) {
  constexpr std::string_view kProgram = R"(struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    fn my_func(self, mult: u9) -> u9 {
        self.a * mult
    }

    fn static_func() -> u16 {
        self.b
    }
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("Cannot find a definition for name: \"self\"")));
}

TEST_F(ParserTest, ImplSpanSetsCorrectSpan) {
  std::unique_ptr<Module> module = RoundTrip(R"(struct foo {
}
impl foo {
})");
  Impl* impl = module->GetImpls().at(0);
  EXPECT_EQ(impl->span().start().lineno(), 2);
  EXPECT_EQ(impl->span().start().colno(), 0);
  EXPECT_EQ(impl->span().limit().lineno(), 3);
  EXPECT_EQ(impl->span().limit().colno(), 1);
}

TEST_F(ParserTest, PubImplSetsCorrectSpan) {
  std::unique_ptr<Module> module = RoundTrip(R"(struct foo {
}
pub impl foo {
})");
  Impl* impl = module->GetImpls().at(0);
  EXPECT_EQ(impl->span().start().lineno(), 2);
  EXPECT_EQ(impl->span().start().colno(), 0);
  EXPECT_EQ(impl->span().limit().lineno(), 3);
  EXPECT_EQ(impl->span().limit().colno(), 1);
}

TEST_F(ParserTest, PubStructSetsCorrectSpan) {
  std::unique_ptr<Module> module = RoundTrip(R"(pub struct foo {
})");
  StructDef* struct_def = module->GetStructDefs().at(0);
  EXPECT_EQ(struct_def->span().start().lineno(), 0);
  EXPECT_EQ(struct_def->span().start().colno(), 0);
  EXPECT_EQ(struct_def->span().limit().lineno(), 1);
  EXPECT_EQ(struct_def->span().limit().colno(), 1);
}

TEST_F(ParserTest, ProcWithImplRoundTrip) {
  RoundTrip(R"(pub proc Foo {
    a: bits[9],
    b: bits[16],
}
impl Foo {
})");
}

TEST_F(ParserTest, ProcWithImplAndSemicolonSeparator) {
  constexpr std::string_view kProgram = R"(pub proc Foo {
    a: bits[9];
    b: bits[16];
}
impl Foo {
})";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Impl-style procs must use commas to separate members.")));
}

TEST_F(ParserTest, ProcWithImplEmptyInstantiation) {
  RoundTrip(R"(proc Foo {
}
impl Foo {
}
fn foo() -> Foo {
    Foo {  }
})",
            /*target=*/R"(proc Foo {
}
impl Foo {
}
fn foo() -> Foo {
    Foo { }
})");
}

TEST_F(ParserTest, ProcWithImplInstantiation) {
  RoundTrip(R"(proc Foo<N: u32> {
    foo: u32,
    bar: bits[N],
}
impl Foo {
}
fn foo() -> Foo<u32:8> {
    Foo<u32:8> { foo: u32:5, bar: u8:6 }
})");
}

TEST_F(ParserTest, ProcWithNoImplAndCommaSeparator) {
  constexpr std::string_view kProgram = R"(pub proc Foo {
    x: u32,
    y: u32,
    config() { () }
    init { (u32:0, u32:0) }
    next(addend: u32) { x + y + addend }
})";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module.status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Non-impl-style procs must use semicolons to "
                                 "separate members.")));
}

TEST_F(ParserTest, ImplWithConstRoundTrip) {
  RoundTrip(R"(pub struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    const FOO_VAL = u32:5;
    const FOO_STRING = "foo";
})");
}

TEST_F(ParserTest, PublicImplWithConstRoundTrip) {
  RoundTrip(R"(pub struct foo {
    a: bits[9],
    b: bits[16],
}
pub impl foo {
    const FOO_VAL = u32:5;
    const FOO_STRING = "foo";
})");
}

TEST_F(ParserTest, ImplWithParametricsRoundTrip) {
  RoundTrip(R"(pub struct foo<N: u32> {
    a: bits[9],
    b: bits[16],
}
impl foo<N> {
    const FOO_VAL = N;
    const FOO_STRING = "foo";
})");
}

TEST_F(ParserTest, ImplUseConstantDefRoundTrip) {
  RoundTrip(R"(pub struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    const FOO_VAL = u32:5;
    const FOO_STRING = "foo";
}
fn f(my_foo: foo) -> u32 {
    my_foo::FOO_VAL
})");
}

TEST_F(ParserTest, ImplWithFnDefinitionRoundTrip) {
  RoundTrip(R"(pub struct Foo {
    a: bits[9],
    b: bits[16],
}
impl Foo {
    fn get_foo() -> u32 {
        u32:5
    }
}
fn f(my_foo: Foo) -> u32 {
    my_foo.get_foo()
})");
}

TEST_F(ParserTest, ImplWithFnAndConstsDefinitionRoundTrip) {
  RoundTrip(R"(pub struct Foo {
    a: bits[9],
    b: bits[16],
}
impl Foo {
    const FOO_VAL = u32:5;
    fn get_foo() -> u32 {
        FOO_VAL
    }
    const SECOND_CONST = u32:1;
    fn nada() {}
}
fn f(my_foo: Foo) -> u32 {
    my_foo.get_foo()
})");
}

TEST_F(ParserTest, ParseErrorForDuplicateImpl) {
  constexpr std::string_view kProgram = R"(pub struct foo {
    a: bits[9],
    b: bits[16],
}
impl foo {
    const FOO_VAL = u32:5;
}
impl foo {
    const FOO_STRING = "foo";
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module.status(),
              IsPosError("ParseError", HasSubstr("can only be defined once")));
}

TEST(ParserErrorTest, ParseErrorForUseOutsideStruct) {
  constexpr std::string_view kProgram = R"(pub struct foo {
    a: bits[9],
    b: bits[16],
}

impl foo {
    const FOO_VAL = u32:5;
}

const MY_FOO = FOO_VAL;
)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Cannot find a definition for name")));
}

TEST(ParserErrorTest, ParseErrorForImplOnBuiltin) {
  constexpr std::string_view kProgram = R"(impl u32 {
    const ONE = u32:1;
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("'impl' can only be defined for a 'struct'")));
}

TEST(ParserErrorTest, ParseErrorForImplOnNonStruct) {
  constexpr std::string_view kProgram = R"(type foo = u32;

impl foo {
    const ONE = u32:1;
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("'impl' can only be defined for a 'struct'")));
}

TEST(ParserErrorTest, ParseErrorForImplWithoutStructDef) {
  constexpr std::string_view kProgram = (R"(impl foo {
    const FOO_VAL = u32:5;
    const FOO_STRING = "foo";
})");
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Cannot find a definition for name")));
}

TEST(ParserErrorTest, TypeKeywordInPatternPositionIsParseError) {
  constexpr std::string_view kProgram = R"(fn f(x: u2) -> u2 {
    match 0 {
      type
    }
  })";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module.status(),
              IsPosError("ParseError",
                         HasSubstr("Expected pattern; got keyword:type")));
}

TEST(ParserErrorTest, SelfMemberReferenceInTraitIsParseError) {
  constexpr std::string_view kProgram = R"(#![feature(traits)]
trait ToBits {
  fn to_bits(self) -> bits[bit_count<Self::LIMIT>()];
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("Cannot reference a member of `Self` outside of a "
                           "`struct`, `proc`, or `impl` context.")));
}

TEST_F(ParserTest, StructDefRoundTrip) {
  RoundTrip(R"(pub struct foo<A: u32, B: bits[16]> {
    a: bits[A],
    b: bits[16][B],
})");
}

TEST_F(ParserTest, ParseErrorSpan) {
  Scanner scanner(file_table_, Fileno(0), "+");
  Parser parser("test_module", &scanner);
  Bindings b;
  absl::StatusOr<Expr*> expr = parser.ParseExpression(b);
  ASSERT_THAT(expr, StatusIs(absl::StatusCode::kInvalidArgument,
                             "ParseError: <no-file>:1:1-1:2 Expected start of "
                             "an expression; got: +"));
}

TEST_F(ParserTest, EmptyTupleWithComma) {
  Scanner scanner(file_table_, Fileno(0), "(,)");
  Parser parser("test_module", &scanner);
  Bindings b;
  absl::StatusOr<Expr*> expr = parser.ParseExpression(b);
  ASSERT_THAT(
      expr,
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          testing::HasSubstr(
              "<no-file>:1:2-1:3 Expected start of an expression; got: ,")));
}

TEST_F(ParserTest, ParseLet) {
  const char* text = R"({
    let x: u32 = 2;
    x
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  XLS_ASSERT_OK_AND_ASSIGN(StatementBlock * block,
                           p.ParseBlockExpression(/*bindings=*/b));

  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 2);

  Let* let = std::get<Let*>(stmts.at(0)->wrapped());
  NameDef* name_def = std::get<NameDef*>(let->pattern());
  EXPECT_EQ(name_def->identifier(), "x");
  EXPECT_EQ(let->type_annotation()->ToString(), "u32");
  EXPECT_EQ(let->rhs()->ToString(), "2");

  Expr* e = std::get<Expr*>(stmts.at(1)->wrapped());
  auto* name_ref = dynamic_cast<NameRef*>(e);
  EXPECT_EQ(name_ref->ToString(), "x");
}

TEST_F(ParserTest, ParseLetWildcardBinding) {
  const char* text = R"({
  let _ = 2;
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  XLS_ASSERT_OK_AND_ASSIGN(StatementBlock * block,
                           p.ParseBlockExpression(/*bindings=*/b));

  ASSERT_TRUE(block->trailing_semi());
  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 1);

  Let* let = std::get<Let*>(stmts.at(0)->wrapped());
  EXPECT_EQ(AstNodeKindToString(ToAstNode(let->pattern())->kind()),
            "wildcard pattern");
  WildcardPattern* wildcard = std::get<WildcardPattern*>(let->pattern());
  ASSERT_NE(wildcard, nullptr);
  ASSERT_TRUE(IsWildcardLeaf(let->pattern()));
}

TEST_F(ParserTest, PatternTreePreservesParenthesizedShape) {
  const char* text = R"({
    let direct = x;
    let () = x;
    let (singleton) = x;
    let (trailing,) = x;
    let (a, (b, c)) = x;
    direct
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  b.Add("x", p.module().GetOrCreateBuiltinNameDef("x"));
  XLS_ASSERT_OK_AND_ASSIGN(StatementBlock * block,
                           p.ParseBlockExpression(/*bindings=*/b));

  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 6);

  Let* direct = std::get<Let*>(stmts.at(0)->wrapped());
  ASSERT_TRUE(std::holds_alternative<NameDef*>(direct->pattern()));
  EXPECT_EQ(ToAstNode(direct->pattern())->parent(), direct);

  Let* empty = std::get<Let*>(stmts.at(1)->wrapped());
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(empty->pattern()));
  EXPECT_TRUE(std::get<TuplePattern*>(empty->pattern())->members().empty());

  Let* singleton = std::get<Let*>(stmts.at(2)->wrapped());
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(singleton->pattern()));
  TuplePattern* singleton_pattern =
      std::get<TuplePattern*>(singleton->pattern());
  ASSERT_EQ(singleton_pattern->members().size(), 1);
  EXPECT_TRUE(
      std::holds_alternative<NameDef*>(singleton_pattern->members()[0]));

  Let* trailing = std::get<Let*>(stmts.at(3)->wrapped());
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(trailing->pattern()));
  TuplePattern* trailing_pattern = std::get<TuplePattern*>(trailing->pattern());
  ASSERT_EQ(trailing_pattern->members().size(), 1);
  EXPECT_TRUE(std::holds_alternative<NameDef*>(trailing_pattern->members()[0]));

  Let* nested = std::get<Let*>(stmts.at(4)->wrapped());
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(nested->pattern()));
  TuplePattern* outer = std::get<TuplePattern*>(nested->pattern());
  ASSERT_EQ(outer->members().size(), 2);
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(outer->members()[1]));
  TuplePattern* inner = std::get<TuplePattern*>(outer->members()[1]);
  ASSERT_EQ(inner->members().size(), 2);
  EXPECT_EQ(ToAstNode(outer->members()[0])->parent(), outer);
  EXPECT_EQ(ToAstNode(inner->members()[0])->parent(), inner);
  EXPECT_EQ(outer->parent(), nested);
}

TEST_F(ParserTest, MatchPatternNamesUseArmDefiner) {
  XLS_ASSERT_OK_AND_ASSIGN(
      Expr * e, ParseExpr("match x { (a, (b, c)) => a }", /*predefine=*/{"x"}));
  auto* match = absl::down_cast<Match*>(e);
  MatchArm* arm = match->arms()[0];
  const PatternTree& pattern = arm->patterns()[0];
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(pattern));
  TuplePattern* outer = std::get<TuplePattern*>(pattern);
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(outer->members()[1]));
  TuplePattern* inner = std::get<TuplePattern*>(outer->members()[1]);

  EXPECT_EQ(outer->parent(), arm);
  EXPECT_EQ(ToAstNode(outer->members()[0])->parent(), outer);
  EXPECT_EQ(ToAstNode(inner->members()[0])->parent(), inner);
  for (NameDef* name_def : GetPatternNameDefs(pattern)) {
    EXPECT_EQ(name_def->definer(), arm);
  }
}

TEST_F(ParserTest, ParseLetWildcardBindingTwice) {
  const char* text = R"({
  let (y, y) = (u32:0, u32:0);
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  absl::StatusOr<StatementBlock*> block =
      p.ParseBlockExpression(/*bindings=*/b);
  ASSERT_FALSE(block.ok());
  EXPECT_THAT(block,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::HasSubstr(
                           "Name 'y' is defined twice in this pattern")));
}

TEST_F(ParserTest, ParseLetExpressionWithShadowing) {
  const char* text = R"({
    let x: u32 = 2;
    let x: u32 = 4;
    x
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  XLS_ASSERT_OK_AND_ASSIGN(StatementBlock * block,
                           p.ParseBlockExpression(/*bindings=*/b));

  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 3);

  Let* second_let = std::get<Let*>(stmts.at(1)->wrapped());

  Expr* e = std::get<Expr*>(stmts.at(2)->wrapped());
  auto* name_ref = dynamic_cast<NameRef*>(e);
  EXPECT_EQ(name_ref->ToString(), "x");
  EXPECT_EQ(std::get<const NameDef*>(name_ref->name_def()),
            std::get<NameDef*>(second_let->pattern()));
}

TEST_F(ParserTest, RejectsParametricShadowing) {
  for (std::string_view program : {
           "fn f<N: u32>() { const N = u32:0; }",
           "fn f<N: u32>() { let N = u32:0; }",
           "fn f<N: u32>() { let (x, (N,)) = (u32:0, (u32:0,)); }",
           "struct S { N: u32 } fn f<N: u32>(s: S) { let S { N } = s; }",
           "struct S { x: u32 } fn f<N: u32>(s: S) { let S { x: N } = s; }",
           "fn f<N: u32>() { { let N = u32:0; }; }",
           "fn f<N: u32>() { for (N, acc) in u32:0..4 { acc }(u32:0) }",
           "fn f<N: u32>() { const for (i, N) in u32:0..4 { N }(u32:0) }",
           "fn f<N: u32>() { unroll_for! (N, acc) in u32:0..4 { acc }(u32:0) }",
           "fn f<N: u32>(N: u32) { N }",
           "fn f<N: u32>() { |N: u32| { N } }",
           "fn f<N: u32>() { |N| N }",
           "fn f<N: u32>() { type N = u32; }",
           "fn f<N: u32, M: u32 = {{ let N = u32:0; N }}>() {}",
           "fn f<N: u32 = {{ let N = u32:0; N }}>() {}",
       }) {
    SCOPED_TRACE(program);
    EXPECT_THAT(Parse(program),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Cannot shadow parametric binding `N`")));
  }
}

TEST_F(ParserTest, RejectsInheritedParametricShadowing) {
  for (std::string_view program : {
           "struct S<N: u32> {} impl S<N> { fn f(self) { let N = u32:0; } }",
           "struct S<N: u32> {} impl S<N> { fn f(N: u32) {} }",
           "struct S<N: u32> {} impl S<N> { fn f<N: u32>() {} }",
           "struct S<N: u32> {} impl S<N> { fn N(self) {} }",
           "struct S<N: u32> {} impl S<N> { const N = u32:0; }",
           "struct S<N: u32> {} impl S<N> { type N = u32; }",
           "proc P<N: u32> { N: u32, }",
           "proc P<N: u32> { config(N: u32) { () } init { () } "
           "next(state: ()) { state } }",
           "proc P<N: u32> {} impl P<N> { fn f(self) { const N = u32:0; } }",
       }) {
    SCOPED_TRACE(program);
    EXPECT_THAT(Parse(program),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Cannot shadow parametric binding `N`")));
  }
}

TEST_F(ParserTest, RejectsTypeParametricShadowing) {
  for (std::string_view program : {
           "#![feature(generics)] fn f<T: type>() { type T = u32; }",
           "#![feature(generics)] fn f<T: type>(T: u32) {}",
           "#![feature(generics)] struct S<T: type> {} "
           "impl S<T> { fn f(self) { let T = u32:0; } }",
       }) {
    SCOPED_TRACE(program);
    EXPECT_THAT(Parse(program),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Cannot shadow parametric binding `T`")));
  }
}

TEST_F(ParserTest, DuplicateParametricBinding) {
  EXPECT_THAT(Parse("fn f<N: u32, N: u32>() {}"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Duplicate parametric binding: `N`")));
}

TEST_F(ParserTest, ParametricShadowingDiagnostic) {
  EXPECT_THAT(
      Parse("fn f<N: u32>() { let N = u32:0; }").status(),
      IsPosError("ParseError",
                 HasSubstr("Cannot shadow parametric binding `N` defined at "
                           "<no-file>:1:6-1:7")));
}

TEST_F(ParserTest, ParametricNamesDoNotLeakAcrossScopes) {
  ExpectParsesSuccessfully(R"(
fn f<N: u32>() { const N_MOD = N % u32:4; N_MOD }
fn g<N: u32>() { N }
fn h() { let N = u32:0; let N = N + u32:1; N }
struct S<N: u32> { N: u32 }
struct T<N: u32> {}
impl T<N> { fn f(self) { N } }
fn k() { |N: u32| { N } }
fn match_parametric<N: u32>(x: u32) { match x { N => u32:0, _ => x } }
)");
}

TEST(BindingsTest, ParametricBindingsFollowScope) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  NameDef* name_def = module.Make<NameDef>(FakeSpan(), "N", nullptr);
  Bindings outer;
  Bindings inner(&outer);
  inner.AddParametricBinding(name_def);
  Bindings nested(&inner);
  EXPECT_EQ(nested.GetParametricBinding("N"), name_def);
  EXPECT_EQ(outer.GetParametricBinding("N"), nullptr);
  outer.ConsumeChild(&inner);
  EXPECT_EQ(outer.GetParametricBinding("N"), name_def);
  EXPECT_EQ(outer.ResolveNameOrNullopt("N"), AnyNameDef{name_def});
}

TEST_F(ParserTest, ParseBlockMultiLet) {
  const char* kProgram = R"({
    let x = f();
    let y = g(x);
    x + y
})";
  Scanner s{file_table_, Fileno(0), std::string{kProgram}};
  Parser p{"test", &s};
  Bindings bindings;
  Module& mod = p.module();
  bindings.Add("f", mod.GetOrCreateBuiltinNameDef("f"));
  bindings.Add("g", mod.GetOrCreateBuiltinNameDef("g"));
  XLS_ASSERT_OK_AND_ASSIGN(StatementBlock * block,
                           p.ParseBlockExpression(/*bindings=*/bindings));

  EXPECT_EQ(3, block->statements().size());
  Expr* add_expr = std::get<Expr*>(block->statements().back()->wrapped());
  auto* add = dynamic_cast<Binop*>(add_expr);
  NameRef* lhs = dynamic_cast<NameRef*>(add->lhs());
  const NameDef* lhs_def = std::get<const NameDef*>(lhs->name_def());
  EXPECT_NE(lhs_def->definer(), nullptr);
  EXPECT_EQ(lhs_def->definer()->ToString(), "f()");

  NameRef* rhs = dynamic_cast<NameRef*>(add->rhs());
  const NameDef* rhs_def = std::get<const NameDef*>(rhs->name_def());
  EXPECT_NE(rhs_def->definer(), nullptr);
  EXPECT_EQ(rhs_def->definer()->ToString(), "g(x)");
}

TEST_F(ParserTest, ParseIdentityFunction) {
  const char* text = "fn ident(x: bits) { x }";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  StatementBlock* block = f->body();
  ASSERT_TRUE(block != nullptr);
  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 1);
  Statement* stmt = stmts.at(0);

  NameRef* body = dynamic_cast<NameRef*>(std::get<Expr*>(stmt->wrapped()));
  ASSERT_TRUE(body != nullptr);
  EXPECT_EQ(body->identifier(), "x");
}

TEST_F(ParserTest, ParseSimpleProc) {
  const char* text = R"(proc simple {
    x: u32;
    config() {
        ()
    }
    init {
        u32:0
    }
    next(addend: u32) {
        x + addend
    }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  auto proc = parser.ParseProc(Pos(), /*is_public=*/false,
                               /*bindings=*/bindings);
  if (!proc.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(proc.status(), file_table_, vfs);
    XLS_ASSERT_OK(proc.status());
  }
  const Proc* p = std::get<Proc*>(*proc);
  EXPECT_EQ(p->ToString(), text);
  EXPECT_FALSE(p->IsStateless());
}

TEST_F(ParserTest, ParseStatelessProc) {
  const char* text = R"(proc simple {
    config() {
        ()
    }
    init {
        ()
    }
    next(state: ()) {
        ()
    }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  auto proc = parser.ParseProc(Pos(), /*is_public=*/false,
                               /*bindings=*/bindings);
  if (!proc.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(proc.status(), file_table_, vfs);
    XLS_ASSERT_OK(proc.status());
  }
  const Proc* p = std::get<Proc*>(*proc);
  EXPECT_EQ(p->ToString(), text);
  EXPECT_TRUE(p->IsStateless());
}

TEST_F(ParserTest, TraceFmtNoArgs) {
  RoundTrip(R"(fn main() {
    trace_fmt!("Hello world!");
})");
}

TEST_F(ParserTest, TraceFmtWithArgs) {
  RoundTrip(R"(fn main() {
    let foo = u32:2;
    trace_fmt!("Hello {} {:x}!", "world", foo + u32:1);
})");
}

TEST_F(ParserTest, VTraceFmtNoArgs) {
  RoundTrip(R"(fn main() {
    vtrace_fmt!(3, "Hello world!");
})");
}

TEST_F(ParserTest, VTraceFmtWithArgs) {
  RoundTrip(R"(fn main() {
    const VERBOSITY = u32:4;
    let foo = u32:3;
    vtrace_fmt!(VERBOSITY + u32:1, "Hello {} {:x}!", "world", foo + u32:1);
})");
}

TEST_F(ParserTest, TraceFmtExplicitParametricsDisallowed) {
  const std::string text = R"(fn main() {
    trace_fmt!<>;
  })";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module,
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("trace_fmt! macro does not expect parametric arguments.")));
}

TEST_F(ParserTest, ParseProcWithConst) {
  RoundTrip(R"(proc simple {
    const MAX_X = u32:10;
    x: u32;
    config() {
        ()
    }
    init {
        u32:0
    }
    next(addend: u32) {
        if x > MAX_X { x } else { x + addend }
    }
})");
}

TEST_F(ParserTest, ParseParametricProcWithConstant) {
  RoundTrip(R"(proc MyProc<X: u32> {
    const INC = u32:20;
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(state: ()) {
        state + INC
    }
})");
}

TEST_F(ParserTest, ParseParametricProcWithConstantRefParam) {
  RoundTrip(R"(proc MyProc<X: u32> {
    const DOUBLE_X = u32:2 * X;
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(state: ()) {
        state + DOUBLE_X
    }
})");
}

TEST_F(ParserTest, ParseProcWithConstantRefFunction) {
  RoundTrip(R"(fn double(x: u32) -> u32 {
    x * u32:2
}
proc MyProc<X: u32> {
    const DOUBLE_X = double(X);
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(state: ()) {
        state + DOUBLE_X
    }
})");
}

TEST_F(ParserTest, ParseProcWithConstantRefGlobalConstant) {
  RoundTrip(R"(const MY_VAL = u32:15;
proc MyProc {
    const DOUBLE_VAL = u32:2 * MY_VAL;
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(state: ()) {
        state + DOUBLE_VAL
    }
})");
}

TEST_F(ParserTest, ParseProcWithConstantInType) {
  RoundTrip(R"(const MY_VAL = u32:15;
proc MyProc {
    const DOUBLE_VAL = u32:2 * MY_VAL;
    c: chan<uN[DOUBLE_VAL]> in;
    config(c: chan<uN[DOUBLE_VAL]> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(state: ()) {
        state + DOUBLE_VAL
    }
})");
}

TEST_F(ParserTest, ParseProcWithConstantRefConstant) {
  RoundTrip(R"(proc MyProc {
    const MY_VAL = u32:15;
    const DOUBLE_VAL = u32:2 * MY_VAL;
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(state: ()) {
        state + DOUBLE_VAL
    }
})");
}

TEST_F(ParserTest, ParseNextTooManyArgs) {
  const char* text = R"(proc confused {
    config() { () }
    init { () }
    next(state: (), more: u32, even_more: u64) { () }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  auto proc = parser.ParseProc(Pos(), /*is_public=*/false,
                               /*bindings=*/bindings);
  if (!proc.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(proc.status(), file_table_, vfs);
  }
  EXPECT_THAT(proc,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::HasSubstr(
                           "<no-file>:4:47-4:47 A Proc next function takes one "
                           "argument (a recurrent state element); got 3 "
                           "parameters: [state, more, even_more]")));
}

TEST_F(ParserTest, ParseSimpleProcWithAlias) {
  const char* text = R"(proc simple {
    type MyU32 = u32;
    x: MyU32;
    config() {
        ()
    }
    init {
        MyU32:0
    }
    next(addend: MyU32) {
        x + addend
    }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  auto proc = parser.ParseProc(Pos(), /*is_public=*/false,
                               /*bindings=*/bindings);
  if (!proc.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(proc.status(), file_table_, vfs);
    XLS_ASSERT_OK(proc.status());
  }
  const Proc* p = std::get<Proc*>(*proc);
  EXPECT_EQ(p->ToString(), text)
      << "Proc ToString() did not match original text.";
}

TEST_F(ParserTest, ParseSimpleProcWithDepdenentTypeAlias) {
  const char* text = R"(proc simple {
    type MyU32 = u32;
    type MyOtherU32 = MyU32;
    x: MyOtherU32;
    config() {
        ()
    }
    init {
        MyOtherU32:0
    }
    next(addend: MyOtherU32) {
        x + addend
    }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  auto proc = parser.ParseProc(Pos(), /*is_public=*/false,
                               /*bindings=*/bindings);
  if (!proc.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(proc.status(), file_table_, vfs);
    XLS_ASSERT_OK(proc.status());
  }
  const Proc* p = std::get<Proc*>(*proc);
  EXPECT_EQ(p->ToString(), text)
      << "Proc ToString() did not match original text.";
}

// Parses the "iota" example.
TEST_F(ParserTest, ParseProcNetwork) {
  std::string_view kModule = R"(proc producer {
    c_: chan<u32> out;
    limit_: u32;
    config(limit: u32, c: chan<u32> out) {
        (c, limit)
    }
    init {
        u32:0
    }
    next(i: u32) {
        let tok = send(join(), c_, i);
        i + 1
    }
}
proc consumer<N: u32> {
    c_: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(i: u32) {
        let (tok1, e) = recv(join(), c_);
        i + 1
    }
}
proc main {
    config() {
        let (p, c) = chan<u32>("my_chan");
        spawn producer(u32:10, p);
        spawn consumer(range(10), c);
        ()
    }
    init {
        ()
    }
    next(state: ()) {
        ()
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseImplBasedProcNetwork) {
  std::string_view kModule = R"(#![feature(explicit_state_access)]

proc P {
    c_out: chan<u32> out,
    i: u32,
}
impl P {
    fn new(c_out: chan<u32> out) -> Self {
        P { c_out: c_out, i: 0 }
    }
    fn next(self) {
        let last_i = read(self.i);
        send(join(), self.c_out, last_i);
        write(self.i, last_i + 1);
    }
}
proc C {
    c_in: chan<u32> in,
    i: u32,
}
impl C {
    fn new(c_in: chan<u32> in) -> Self {
        C { c_in: c_in, i: 0 }
    }
    fn next(self) {
        let last_i = read(self.i);
        let (tok1, e) = recv(join(), self.c_in);
        write(self.i, e + last_i);
    }
}
proc Main {
}
impl Main {
    fn new() -> Self {
        let (c_out, c_in) = chan<u32>("my_chan");
        P::new(c_out, 0).spawn();
        let c = C::new(c_in);
        c.spawn();
    }
})";

  RoundTrip(std::string(kModule));
}

// Parses the "iota" example with fifo_depth set on the internal channel.
TEST_F(ParserTest, ParseProcNetworkWithFifoDepthOnInternalChannel) {
  std::string_view kModule = R"(proc producer {
    c_: chan<u32> out;
    limit_: u32;
    config(limit: u32, c: chan<u32> out) {
        (c, limit)
    }
    init {
        u32:0
    }
    next(i: u32) {
        let tok = send(join(), c_, i);
        i + 1
    }
}
proc consumer<N: u32> {
    c_: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        u32:0
    }
    next(i: u32) {
        let (tok1, e) = recv(join(), c_);
        i + 1
    }
}
proc main {
    config() {
        let (p, c) = chan<u32, 2>("my_chan");
        spawn producer(u32:10, p);
        spawn consumer(range(10), c);
        ()
    }
    init {
        ()
    }
    next(state: ()) {
        ()
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ChannelsNotAsNextArgs) {
  const char* text = R"(proc producer {
    c: chan<u32> out;
    config(c: chan<u32> out) {
        (c,)
    }
    next(i: (chan<u32> out, u32)) {
        let tok = send(join(), c, i);
        (c, i + i)
    }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Channels cannot be Proc next params.")));
}

TEST_F(ParserTest, ChannelArraysOneD) {
  constexpr std::string_view kModule = R"(proc consumer {
    c: chan<u32> out;
    config(c: chan<u32> out) {
        (c,)
    }
    init {
        u32:100
    }
    next(i: u32) {
        recv(join(), c);
        i + i
    }
}
proc producer {
    channels: chan<u32>[32] out;
    config() {
        let (ps, cs) = chan<u32>[32]("my_chan");
        spawn consumer(cs[0]);
        (ps,)
    }
    init {
        ()
    }
    next(state: ()) {
        send(join(), channels[0], u32:0);
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ChannelArraysThreeD) {
  constexpr std::string_view kModule = R"(proc consumer {
    c: chan<u32> out;
    config(c: chan<u32> out) {
        (c,)
    }
    init {
        u32:0
    }
    next(i: u32) {
        let tok = recv(join(), c);
        i + i
    }
}
proc producer {
    channels: chan<u32>[32][64][128] out;
    config() {
        let (ps, cs) = chan<u32>[32][64][128]("my_chan");
        spawn consumer(cs[0]);
        (ps,)
    }
    init {
        ()
    }
    next(state: ()) {
        send(join(), channels[0][1][2], u32:0);
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseSendIfAndRecvIf) {
  constexpr std::string_view kModule = R"(proc producer {
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        false
    }
    next(do_send: bool) {
        send_if(join(), c, do_send, do_send as u32);
        (!do_send,)
    }
}
proc consumer {
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        false
    }
    next(do_recv: bool) {
        let (_, foo) = recv_if(join(), c, do_recv, u32:0);
        let _ = assert_eq(foo, true);
        (!do_recv,)
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseSendIfAndRecvNb) {
  constexpr std::string_view kModule = R"(proc producer {
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        false
    }
    next(do_send: bool) {
        let _ = send_if(join(), c, do_send, do_send as u32);
        (!do_send,)
    }
}
proc consumer {
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        ()
    }
    next(state: ()) {
        let (_, foo, valid) = recv_non_blocking(join(), c, u32:0);
        assert_eq(!(foo ^ valid), true);
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseRecvIfNb) {
  constexpr std::string_view kModule = R"(proc foo {
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        ()
    }
    next(state: ()) {
        recv_if_non_blocking(join(), c, true, u32:0);
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseJoin) {
  constexpr std::string_view kModule = R"(proc foo {
    c0: chan<u32> out;
    c1: chan<u32> out;
    c2: chan<u32> out;
    c3: chan<u32> in;
    config(c0: chan<u32> out, c1: chan<u32> out, c2: chan<u32> out, c3: chan<u32> in) {
        (c0, c1, c2, c3)
    }
    init {
        u32:0
    }
    next(state: u32) {
        let tok = join();
        let tok0 = send(tok, c0, state as u32);
        let tok1 = send(tok, c1, state as u32);
        let tok2 = send(tok, c2, state as u32);
        let tok3 = send(tok0, c0, state as u32);
        let tok = join(tok0, tok1, tok2, send(tok0, c0, state as u32));
        let tok = recv(tok, c3);
        state + u32:1
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseTestProc) {
  constexpr std::string_view kModule = R"(proc testee {
    input: chan<u32> in;
    output: chan<u32> out;
    config(input: chan<u32> in, output: chan<u32> out) {
        (input, output)
    }
    init {
        u32:0
    }
    next(x: u32) {
        let (tok, y) = recv(join(), input);
        let tok = send(join(), output, x + y);
        (x + y,)
    }
}
#[test_proc]
proc tester {
    p: chan<u32> out;
    c: chan<u32> in;
    terminator: chan<u32> out;
    config(terminator: chan<u32> out) {
        let (input_p, input_c) = chan<u32>("input");
        let (output_p, output_c) = chan<u32>("output");
        spawn testee(input_c, output_p);
        (input_p, output_c, terminator)
    }
    init {
        u32:0
    }
    next(iter: u32) {
        let tok = join();
        let tok = send(tok, p, u32:0);
        let tok = send(tok, p, u32:1);
        let tok = send(tok, p, u32:2);
        let tok = send(tok, p, u32:3);
        let (tok, exp) = recv(tok, c);
        assert_eq(exp, u32:0);
        let (tok, exp) = recv(tok, c);
        assert_eq(exp, u32:1);
        let (tok, exp) = recv(tok, c);
        assert_eq(exp, u32:3);
        let (tok, exp) = recv(tok, c);
        assert_eq(exp, u32:6);
        let tok = send_if(tok, terminator, iter == u32:4, true);
        (iter + u32:1,)
    }
})";

  RoundTrip(std::string(kModule));
}

TEST_F(ParserTest, ParseTestProcDef) {
  RoundTrip(R"(#[test]
proc P {
    terminator: chan<u32> in,
}
impl P {
    fn new(terminator: chan<u32> in) -> Self {
        P { terminator: terminator }
    }
    fn next() {}
})");
}

TEST_F(ParserTest, ParseTestProcDefWithStrictness) {
  RoundTrip(R"(#![feature(channel_attributes)]

proc P {
    #[channel_strictness("runtime_ordered")]
    terminator: chan<u32> in,
}
impl P {
    fn new(terminator: chan<u32> in) -> Self {
        P { terminator: terminator }
    }
    fn next() {}
})");
}

TEST_F(ParserTest, ParseTestProcDefWithFlowControl) {
  RoundTrip(R"(#![feature(channel_attributes)]

proc P {
    #[channel_flow_control("valid_data")]
    terminator: chan<u32> in,
}
impl P {
    fn new(terminator: chan<u32> in) -> Self {
        P { terminator: terminator }
    }
    fn next() {}
})");
}

TEST_F(ParserTest, ParseTestProcDefWithStrictnessAndFlowControl) {
  RoundTrip(R"(#![feature(channel_attributes)]

proc P {
    #[channel_strictness("runtime_ordered")]
    #[channel_flow_control("ready_valid")]
    terminator: chan<u32> in,
}
impl P {
    fn new(terminator: chan<u32> in) -> Self {
        P { terminator: terminator }
    }
    fn next() {}
})");
}

TEST_F(ParserTest, ParseTestProcDefWithFlowControlDefinedMultipleTimes) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]

proc P {
    #[channel_flow_control("valid_data")]
    #[channel_flow_control("valid_data")]
    terminator: chan<u32> in,
}
impl P {
    fn new(terminator: chan<u32> in) -> Self {
        P { terminator: terminator }
    }
    fn next() {}
})";
  EXPECT_THAT(
      Parse(kProgram),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr(
                   "`channel_flow_control` attribute defined multiple times")));
}

TEST_F(ParserTest, ParseProcWithCfgAttributeWithTestParameter) {
  constexpr std::string_view kModule = R"(#[cfg(test)]
proc Tester {
    req_r: chan<()> in;
    config(req_r: chan<()> in) {
        (req_r,)
    }
    init {}
    next(state: ()) {
        let (tok, _) = recv(join(), req_r);
        trace_fmt!("Tester proc");
    }
})";
  RoundTrip(std::string(kModule));
}

TEST(ParserErrorTest, ParseTestProcWithCfgAttributeWithUnknownParameter) {
  constexpr std::string_view kProgram = R"(#[cfg(unknown_attribute)]
proc Tester {
    req_r: chan<()> in;
    config(req_r: chan<()> in) {
        (req_r,)
    }
    init {}
    next(state: ()) {
        let (tok, _) = recv(join(), req_r);
        trace_fmt!("Tester proc");
    }
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();

  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Unknown argument name in attribute: "
                                         "'#[cfg(unknown_attribute)]'")));
}

TEST(ParserErrorTest, ParseTestProcDefWithCfgAttributeWithUnknownParameter) {
  constexpr std::string_view kProgram = R"(#[cfg(unknown_attribute)]
proc Tester {
    req_r: chan<()> in,
}

impl Tester {
    fn new(req_r: chan<()> in) -> Self
        Tester { req_r }
    }

    fn next(self) {
        let (tok, _) = recv(join(), self.req_r);
        trace_fmt!("Tester proc");
    }
})";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();

  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Unknown argument name in attribute: "
                                         "'#[cfg(unknown_attribute)]'")));
}

TEST_F(ParserTest, ParseStructSplat) {
  const char* text = R"(struct Point {
    x: u32,
    y: u32,
}
fn f(p: Point) -> Point {
    Point { x: u32:42, ..p }
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> m, parser.ParseModule());
  XLS_ASSERT_OK_AND_ASSIGN(TypeDefinition c, m->GetTypeDefinition("Point"));
  ASSERT_TRUE(std::holds_alternative<StructDef*>(c));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, m->GetMemberOrError<Function>("f"));

  StatementBlock* block = f->body();
  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 1);
  Statement* stmt = stmts.at(0);

  SplatStructInstance* ssi =
      dynamic_cast<SplatStructInstance*>(std::get<Expr*>(stmt->wrapped()));
  ASSERT_TRUE(ssi != nullptr) << f->body()->ToString();
  NameRef* splatted = dynamic_cast<NameRef*>(ssi->splatted());
  ASSERT_TRUE(splatted != nullptr) << ssi->splatted()->ToString();
  EXPECT_EQ(splatted->identifier(), "p");
}

TEST_F(ParserTest, ParseTestProcWithExpectedFailAttribute) {
  constexpr std::string_view text =
      R"(#[test_proc(expected_fail_label="my_fail")]
proc tester {
    terminator: chan<bool> out;
    config(terminator: chan<bool> out) {
        (terminator,)
    }
    init {}
    next(_: ()) {
        assert!(false, "my_fail");
        send(join(), terminator, true);
    }
})";
  RoundTrip(std::string(text));
}

TEST_F(ParserTest, ParseTestProcWithUnknownAttribute) {
  constexpr std::string_view text = R"(#[test_proc(unknown_attribute)]
proc tester {
    terminator: chan<bool> out;
    config(terminator: chan<bool> out) {
        (terminator,)
    }
    init {}
    next(_: ()) {
        send(join(), terminator, true);
    }
})";
  Scanner s{file_table_, Fileno(0), std::string(text)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule().status(),
              IsPosError("ParseError",
                         HasSubstr("#[test_proc] attribute only supports "
                                   "expected_fail_label as an argument.")));
}

TEST_F(ParserTest, ConcatFunction) {
  // TODO(leary): 2021-01-24 Notably just "bits" is not a valid type here,
  // should make a test that doesn't make it through typechecking if it's not a
  // parse-time error.
  const char* text = "fn concat(x: bits, y: bits) { x ++ y }";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));
  EXPECT_EQ(f->params().size(), 2);

  StatementBlock* block = f->body();
  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 1);
  Statement* stmt = stmts.at(0);

  Binop* body = dynamic_cast<Binop*>(std::get<Expr*>(stmt->wrapped()));
  ASSERT_TRUE(body != nullptr);
  EXPECT_EQ(body->binop_kind(), BinopKind::kConcat);
  NameRef* lhs = dynamic_cast<NameRef*>(body->lhs());
  ASSERT_TRUE(lhs != nullptr);
  EXPECT_EQ(lhs->identifier(), "x");
  NameRef* rhs = dynamic_cast<NameRef*>(body->rhs());
  EXPECT_EQ(rhs->identifier(), "y");
}

// Verifies that the parameter sequence to a function can have a trailing comma
// and it's not a parse error.
TEST_F(ParserTest, TrailingParameterComma) {
  const char* text = R"(
fn concat(
  x: bits,
  y: bits,
) {
  x ++ y
}
)";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));
  EXPECT_EQ(f->params().size(), 2);
}

TEST_F(ParserTest, BitSlice) {
  const char* text = R"(
fn f(x: u32) -> u8 {
  x[0:8]
}
)";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  StatementBlock* block = f->body();
  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 1);
  Statement* stmt = stmts.at(0);

  auto* index = dynamic_cast<Index*>(std::get<Expr*>(stmt->wrapped()));
  ASSERT_NE(index, nullptr);
  IndexRhs rhs = index->rhs();
  ASSERT_TRUE(std::holds_alternative<Slice*>(rhs));
  auto* slice = std::get<Slice*>(rhs);
  EXPECT_EQ(slice->start()->ToString(), "0");
  EXPECT_EQ(slice->limit()->ToString(), "8");
}

TEST_F(ParserTest, LocalConstBinding) {
  const char* text = R"(fn f() -> u8 {
    const FOO = u8:42;
    FOO
})";
  RoundTrip(text);
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));
  StatementBlock* body = f->body();
  absl::Span<Statement* const> stmts = body->statements();
  ASSERT_EQ(stmts.size(), 2);

  Let* const_let = std::get<Let*>(stmts.at(0)->wrapped());
  ASSERT_NE(const_let, nullptr);
  ASSERT_TRUE(const_let->is_const());
  EXPECT_EQ("u8:42", const_let->rhs()->ToString());

  auto* name_ref =
      dynamic_cast<NameRef*>(std::get<Expr*>(stmts.at(1)->wrapped()));
  ASSERT_NE(name_ref, nullptr);
  auto* name_def = std::get<const NameDef*>(name_ref->name_def());
  EXPECT_EQ(name_def->ToString(), "FOO");
  AstNode* definer = name_def->definer();
  EXPECT_EQ(definer, const_let);
}

TEST_F(ParserTest, ParenthesizedUnop) {
  Expr* e = RoundTripExpr("(!x)", {"x"});
  EXPECT_EQ(e->span().ToString(file_table_), "<no-file>:1:2-1:4");
}

TEST_F(ParserTest, BitSliceOfCall) { RoundTripExpr("id(x)[0:8]", {"id", "x"}); }

TEST_F(ParserTest, BitSliceOfBitSlice) { RoundTripExpr("x[0:8][4:]", {"x"}); }

TEST_F(ParserTest, BitSliceWithWidth) { RoundTripExpr("x[1+:u8]", {"x"}); }

TEST_F(ParserTest, CmpChainParensOnLhs) {
  RoundTripExpr("(x == y) == z", {"x", "y", "z"});
}

TEST_F(ParserTest, CmpChainParensOnRhs) {
  RoundTripExpr("x == (y == z)", {"x", "y", "z"});
}

TEST_F(ParserTest, CmpChainParensOnLhsAndRhs) {
  RoundTripExpr("(x == y) == (y == z)", {"x", "y", "z"});
}

TEST_F(ParserTest, ZeroMacroSimple) {
  RoundTripExpr("zero!<u32>()", {}, /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, ZeroMacroSimpleStruct) {
  RoundTripExpr("zero!<MyType>()", {"MyType"}, /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, ZeroMacroSimpleArray) {
  RoundTripExpr("zero!<u32[10]>()", {}, /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, ZeroMacroSimpleBitsArray) {
  RoundTripExpr("zero!<bits[32][10]>()", {}, /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, ZeroMacroArrayOfImportedType) {
  RoundTrip(R"(import bar;
fn foo() -> bar::T[2] {
    zero!<bar::T[2]>()
})");
}

TEST_F(ParserTest, ZeroMacroImportedTypeWithParametric) {
  RoundTrip(R"(import bar;
fn foo() -> bar::T<2> {
    zero!<bar::T<2>>()
})");
}

TEST_F(ParserTest, ZeroMacroArrayOfImportedTypeWithParametric) {
  RoundTrip(R"(import bar;
fn foo() -> bar::T<2>[3] {
    zero!<bar::T<2>[3]>()
})");
}

TEST_F(ParserTest, UseOneItemFromModule) {
  std::unique_ptr<Module> m = RoundTrip(R"(#![feature(use_syntax)]

use foo::BAR;
fn main() -> u32 {
    BAR
})");
  std::optional<ModuleMember*> member = m->FindMemberWithName("BAR");
  ASSERT_TRUE(member.has_value());
  ASSERT_TRUE(std::holds_alternative<Use*>(*member.value()));
  Use* use = std::get<Use*>(*member.value());
  std::vector<UseSubject> subjects = use->LinearizeToSubjects();
  ASSERT_EQ(subjects.size(), 1);
  EXPECT_EQ(subjects.at(0).identifiers(),
            std::vector<std::string>({"foo", "BAR"}));
  EXPECT_EQ(subjects.at(0).name_def().identifier(), "BAR");
  EXPECT_EQ(subjects.at(0).ToErrorString(), "`foo::BAR`");
}

TEST_F(ParserTest, UseTwoItemsFromModule) {
  RoundTrip(R"(#![feature(use_syntax)]

use foo::{BAR, BAZ};
fn main() -> u32 {
    BAR + BAZ
})");
}

TEST_F(ParserTest, UseFunctionInvokedWithExplicitParametrics) {
  RoundTrip(R"(#![feature(use_syntax)]

use foo::{bar, N};
fn main() -> u32 {
    bar<N>(1)
})");
}

TEST_F(ParserTest, UseModuleParametricStructReferences) {
  RoundTrip(R"(#![feature(use_syntax)]

use foo;
fn f() -> foo::S<u32:8>[1] {
    foo::S<u32:8>[1]:[foo::S<u32:8> { x: u8:1 }]
}
fn g() -> u32 {
    foo::S<u32:8>::X
})");
}

TEST_F(ParserTest, UseModuleMemberComparison) {
  RoundTrip(R"(#![feature(use_syntax)]

use foo;
fn f(y: u32) -> bool {
    if foo::X < y { foo::X < foo::Y } else { y > foo::Y }
})");
}

TEST_F(ParserTest, UseWithNestedLevels) {
  RoundTrip(R"(#![feature(use_syntax)]

use foo::{bar::{baz, qux}, quux};
fn main() -> u32 {
    baz + qux + quux
})");
}

TEST_F(ParserTest, UseCollidesWithImport) {
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]

use foo; import foo;
)";
  absl::StatusOr<std::unique_ptr<Module>> module = Parse(kProgram);
  EXPECT_THAT(
      module.status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("`import` syntax is disabled for this module via "
                         "`#![feature(use_syntax)]` at module scope")));
}

TEST_F(ParserTest, UseWithPeersAtTopLevelNotAllowed) {
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use {foo, bar};)";
  absl::StatusOr<std::unique_ptr<Module>> module = Parse(kProgram);
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError",
                 HasSubstr("Cannot `use` multiple modules in one statement")));
}

TEST_F(ParserTest, ZeroMacroSimpleStructArray) {
  const char* text = R"(zero!<MyType[10]>())";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};

  Bindings b;

  Module& mod = p.module();
  for (auto const& it : GetParametricBuiltins()) {
    std::string name(it.first);
    b.Add(name, mod.GetOrCreateBuiltinNameDef(name));
  }

  NameDef* name_def =
      mod.Make<NameDef>(Span::Fake(), std::string("MyType"), nullptr);

  auto* struct_def = mod.Make<StructDef>(
      Span::Fake(), name_def, std::vector<ParametricBinding*>(),
      std::vector<StructMemberNode*>{}, false);
  b.Add(name_def->identifier(), struct_def);

  absl::StatusOr<Expr*> expr = p.ParseExpression(/*bindings=*/b);
  if (!expr.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(expr.status(), file_table_, vfs);
  }
  ASSERT_TRUE(expr.ok());
}

TEST_F(ParserTest, ZeroMacroParametricStruct) {
  const char* text = R"(zero!<MyType<MyParm0, MyParm1>>())";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};

  Bindings b;

  Module& mod = p.module();
  for (auto const& it : GetParametricBuiltins()) {
    std::string name(it.first);
    b.Add(name, mod.GetOrCreateBuiltinNameDef(name));
  }

  std::vector<ParametricBinding*> params;

  NameDef* name_def =
      mod.Make<NameDef>(Span::Fake(), std::string("MyParm0"), nullptr);
  b.Add(name_def->identifier(), name_def);
  BuiltinType builtin_type = BuiltinTypeFromString("u32").value();
  TypeAnnotation* elem_type = mod.Make<BuiltinTypeAnnotation>(
      Span::Fake(), builtin_type, mod.GetOrCreateBuiltinNameDef(builtin_type));
  params.push_back(
      mod.Make<ParametricBinding>(name_def, elem_type, std::nullopt));

  name_def = mod.Make<NameDef>(Span::Fake(), std::string("MyParm1"), nullptr);
  b.Add(name_def->identifier(), name_def);
  builtin_type = BuiltinTypeFromString("u32").value();
  elem_type = mod.Make<BuiltinTypeAnnotation>(
      Span::Fake(), builtin_type, mod.GetOrCreateBuiltinNameDef(builtin_type));
  params.push_back(
      mod.Make<ParametricBinding>(name_def, elem_type, std::nullopt));

  name_def = mod.Make<NameDef>(Span::Fake(), std::string("MyType"), nullptr);

  auto* struct_def = mod.Make<StructDef>(
      Span::Fake(), name_def, params, std::vector<StructMemberNode*>{}, false);
  b.Add(name_def->identifier(), struct_def);

  absl::StatusOr<Expr*> expr = p.ParseExpression(/*bindings=*/b);
  if (!expr.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(expr.status(), file_table_, vfs);
  }
  ASSERT_TRUE(expr.ok());
}

TEST_F(ParserTest, ZeroMacroParametricStructArray) {
  const char* text = R"(zero!<MyType<MyParm0, MyParm1>[10]>())";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};

  Bindings b;

  Module& mod = p.module();
  for (auto const& it : GetParametricBuiltins()) {
    std::string name(it.first);
    b.Add(name, mod.GetOrCreateBuiltinNameDef(name));
  }

  std::vector<ParametricBinding*> params;

  NameDef* name_def =
      mod.Make<NameDef>(Span::Fake(), std::string("MyParm0"), nullptr);
  b.Add(name_def->identifier(), name_def);
  BuiltinType builtin_type = BuiltinTypeFromString("u32").value();
  TypeAnnotation* elem_type = mod.Make<BuiltinTypeAnnotation>(
      Span::Fake(), builtin_type, mod.GetOrCreateBuiltinNameDef(builtin_type));
  params.push_back(
      mod.Make<ParametricBinding>(name_def, elem_type, std::nullopt));

  name_def = mod.Make<NameDef>(Span::Fake(), std::string("MyParm1"), nullptr);
  b.Add(name_def->identifier(), name_def);
  builtin_type = BuiltinTypeFromString("u32").value();
  elem_type = mod.Make<BuiltinTypeAnnotation>(
      Span::Fake(), builtin_type, mod.GetOrCreateBuiltinNameDef(builtin_type));
  params.push_back(
      mod.Make<ParametricBinding>(name_def, elem_type, std::nullopt));

  name_def = mod.Make<NameDef>(Span::Fake(), std::string("MyType"), nullptr);

  auto* struct_def = mod.Make<StructDef>(
      Span::Fake(), name_def, params, std::vector<StructMemberNode*>{}, false);
  b.Add(name_def->identifier(), struct_def);

  absl::StatusOr<Expr*> expr = p.ParseExpression(/*bindings=*/b);
  if (!expr.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(expr.status(), file_table_, vfs);
  }
  ASSERT_TRUE(expr.ok());
}

TEST_F(ParserTest, AllonesMacroSimple) {
  RoundTripExpr("all_ones!<u32>()", {}, /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, AllOnesMacroSimpleStruct) {
  RoundTripExpr("all_ones!<MyType>()", {"MyType"},
                /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, AllOnesMacroSimpleArray) {
  RoundTripExpr("all_ones!<u32[10]>()", {}, /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, AllOnesMacroSimpleBitsArray) {
  RoundTripExpr("all_ones!<bits[32][10]>()", {},
                /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, LocalParametricStruct) {
  ExpectParsesSuccessfully(R"(struct my_struct<N: u32> {
    my_field: uN[N],
}
const local_struct = my_struct<5> { my_field: u5:10 };)");
}

TEST_F(ParserTest, LocalParametricStructArray) {
  ExpectParsesSuccessfully(R"(struct my_struct<N: u32> {
    my_field: uN[N],
}
const local_struct = my_struct<5>[1]:[
  my_struct { my_field: u5:10 },
  my_struct { my_field: u5:11 }
];)");
}

TEST_F(ParserTest, ImportedStruct) {
  ExpectParsesSuccessfully(R"(import lib;
const lib_struct = lib::my_lib_struct { my_field: u5:10 };)");
}

// Exercises https://github.com/google/xls/issues/1030
TEST_F(ParserTest, ImportedParametricStruct) {
  ExpectParsesSuccessfully(R"(import lib;
const lib_struct = lib::my_lib_struct<5> { my_field: u5:10 };)");
}

TEST_F(ParserTest, SyntaxErrorParametricStruct) {
  constexpr std::string_view kProgram = R"(import lib;
const lib_struct = lib::my_lib_struct<{ my_field: u5:10 };)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected start of an expression; got: {")));
}

TEST_F(ParserTest, SyntaxErrorNoParametricForParametricStruct) {
  constexpr std::string_view kProgram = R"(import lib;
const lib_struct = lib::my_lib_struct<,>{ my_field: u5:10 };)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected start of an expression; got: ,")));
}

TEST_F(ParserTest, ImportedEnum) {
  ExpectParsesSuccessfully(R"(import lib;
const lib_enum_value = lib::my_lib_enum.value;
)");
}

TEST_F(ParserTest, ImportedParametricFn) {
  ExpectParsesSuccessfully(R"(import lib;
fn main() -> () {
    lib::my_proc<5>();
})");
}

TEST_F(ParserTest, ImportedParametricStructArray) {
  ExpectParsesSuccessfully(R"(import lib;
const imported_structs = lib::my_struct<5>[2]:[
  lib::my_struct { my_field: u5:10 },
  lib::my_struct { my_field: u5:11 }
];)");
}

TEST_F(ParserTest, ImportedParametricStructArrayField) {
  ExpectParsesSuccessfully(R"(import lib;
const imported_structs = lib::my_struct<5>[1]:[lib::my_struct { my_field: u5:10 }];
const imported_field = imported_structs[0].my_field;
)");
}

TEST_F(ParserTest, ImportedParametricLt) {
  ExpectParsesSuccessfully(R"(import lib;

fn main() -> bool {
  lib::OFFSET < u32:32
}
)");
}

TEST_F(ParserTest, ParseBlockWithTwoStatements) {
  RoundTripExpr(R"({
    type MyU32 = u32;
    MyU32:42
})");
}

TEST_F(ParserTest, ModuleConstWithEnumInside) {
  std::unique_ptr<Module> module = RoundTrip(R"(enum MyEnum : u2 {
    FOO = 0,
    BAR = 1,
}
const MY_TUPLE = (MyEnum::FOO, MyEnum::BAR) as (MyEnum, MyEnum);)");
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(EnumDef * my_enum,
                           module->GetMemberOrError<EnumDef>("MyEnum"));
  EXPECT_EQ(my_enum->span().ToString(file_table_), "<no-file>:1:1-4:2");
}

TEST_F(ParserTest, Struct) {
  const char* text = R"(struct Point {
    x: u32,
    y: u32,
})";
  RoundTrip(text);
}

TEST_F(ParserTest, StructAnnotation) {
  const char* text = R"(#[sv_type("cool")]
struct Point {
    x: u32,
    y: u32,
})";
  RoundTrip(text);
}

TEST_F(ParserTest, DuplicateSvTypeFails) {
  const char* text = R"(#[sv_type("cool")]
#[sv_type("cool")]
struct Point {
    x: u32,
    y: u32,
})";
  EXPECT_THAT(Parse(text), StatusIs(absl::StatusCode::kInvalidArgument,
                                    HasSubstr("Duplicate attribute")));
}

TEST_F(ParserTest, StructWithAccessFn) {
  const char* text = R"(struct Point {
    x: u32,
    y: u32,
}
fn f(p: Point) -> u32 {
    p.x
}
fn g(xy: u32) -> Point {
    Point { x: xy, y: xy }
})";
  RoundTrip(text);
}

TEST_F(ParserTest, ParametricWithEnumColonRefInvocation) {
  const char* text = R"(enum OneValue : u3 {
    ONE = 4,
}
fn p<X: OneValue>() -> OneValue {
    X
}
fn main() {
    p<OneValue::ONE>()
})";
  RoundTrip(text);
}

TEST_F(ParserTest, LetStructPattern) {
  RoundTrip(R"(import m;
fn f(p: m::Point) -> (u8, u8) {
    let m::Point { y: row, x, z: _, .. } = p;
    (x, row)
})");
}

TEST_F(ParserTest, LetStructPatternCannotRebindSelf) {
  constexpr std::string_view kProgram = R"(struct S { x: u8 }
impl S {
    fn get(self) -> u8 {
        let S { x: self } = self;
        self
    }
})";
  EXPECT_THAT(
      Parse(kProgram).status(),
      IsPosError("ParseError",
                 HasSubstr("Expected 'identifier', got 'keyword:self'")));
}

TEST_F(ParserTest, LetStructPatternDuplicateField) {
  EXPECT_THAT(Parse("struct S { x: u8 } fn f(s: S) { let S { x, x: _ } = s; }")
                  .status(),
              IsPosError("ParseError", HasSubstr("Duplicate field `x`")));
}

TEST_F(ParserTest, LetStructPatternDuplicateBinding) {
  EXPECT_THAT(
      Parse("struct S { x: u8, y: u8 } fn f(s: S) { let S { x, y: x } = s; }")
          .status(),
      IsPosError("ParseError", HasSubstr("Name 'x' is defined twice")));
}

TEST_F(ParserTest, LetStructPatternNonfinalRest) {
  EXPECT_THAT(
      Parse("struct S { x: u8 } fn f(s: S) { let S { .., x } = s; }").status(),
      IsPosError("ParseError", HasSubstr("`..` must be the last item")));
}

TEST_F(ParserTest, LetDestructureFlat) {
  RoundTripExpr(R"({
    let (x, y, z): (u32, u32, u32) = (1, 2, 3);
    y
})");
}

TEST_F(ParserTest, LetDestructureNested) {
  RoundTripExpr(
      R"({
    let (w, (x, (y)), z): (u32, (u32, (u32,)), u32) = (1, (2, (3,)), 4);
    y
})");
}

TEST_F(ParserTest, LetDestructureWildcard) {
  RoundTripExpr(R"({
    let (x, y, _): (u32, u32, u32) = (1, 2, 3);
    y
})");
}

TEST_F(ParserTest, LetDestructureRestEnd) {
  RoundTripExpr(R"({
    let (x, ..): (u32, u32, u32) = (1, 2, 3);
    x
})");
}

TEST_F(ParserTest, LetDestructureRestBeginning) {
  RoundTripExpr(R"({
    let (.., x): (u32, u32, u32) = (1, 2, 3);
    x
})");
}

TEST_F(ParserTest, LetDestructureRestMiddle) {
  RoundTripExpr(R"({
    let (x, .., y): (u32, u32, u32) = (1, 2, 3);
    x
})");
}

TEST_F(ParserTest, LetDestructureZeroMatches) {
  RoundTripExpr(R"({
    let (x, .., y): (u32, u32) = (1, 2);
    x
})");
}

TEST_F(ParserTest, For) {
  RoundTripExpr(R"({
    let accum: u32 = 0;
    let accum: u32 = for (i, accum): (u32, u32) in range(u32:0, u32:4) {
        let new_accum: u32 = accum + i;
        new_accum
    }(accum);
    accum
})",
                {"range"});
}

TEST_F(ParserTest, ConstFor) {
  RoundTripExpr(R"({
    let accum = const for (i, accum): (u32, u32) in u32:0..u32:4 {
        accum + i;
    }(u32:0);
    accum
})");
}

TEST_F(ParserTest, ForSansTypeAnnotation) {
  RoundTripExpr(
      R"({
    let init = ();
    for (i, accum) in range(u32:0, u32:4) {
        accum
    }(init)
})",
      {"range"});
}

TEST_F(ParserTest, MatchWithConstPattern) {
  RoundTrip(R"(const FOO = u32:64;
fn f(x: u32) {
    match x {
        FOO => u32:64,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, ConstMatchWithSimpleValue) {
  RoundTrip(R"(fn f(x: u32) {
    const COND = true;
    const match COND {
        true => u32:64,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, ConstMatchWithOutsideValue) {
  RoundTrip(R"(const FOO = u32:64;
fn f(x: u32) {
    const match x {
        FOO => u32:64,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, MatchWithMultiplePatterns) {
  RoundTrip(R"(fn f(x: u32) {
    match x {
        u32:42 | u32:64 => u32:64,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, MatchWithNumberRangePattern) {
  RoundTrip(R"(fn f(x: u32) {
    match x {
        u32:42..u32:64 => u32:64,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, MatchWithNumberRangePatternInclusiveEnd) {
  RoundTrip(R"(fn f(x: u32) {
    match x {
        u32:42..=u32:64 => u32:64,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, MatchWithRestOfTuple) {
  RoundTrip(R"(const FOO = u32:64;
fn f(x: u32) {
    match x {
        (FOO, ..) => u32:61,
        (.., FOO) => u32:62,
        (FOO, .., FOO) => u32:63,
        _ => u32:42,
    }
})");
}

TEST_F(ParserTest, MatchWithDuplicateRestOfTuple) {
  const char* kProgram = R"(const FOO = u32:64;
fn f(x: u32) {
    match x {
        (FOO, .., ..) => u32:61,
        _ => u32:42,
    }
})";
  EXPECT_NONFATAL_FAILURE(
      RoundTrip(kProgram),
      "Rest-of-tuple (`..`) can only be used once per tuple pattern");
}

TEST_F(ParserTest, MatchWithRestOfTupleOnly) {
  const char* kProgram = R"(const FOO = u32:64;
fn f(x: u32) {
    match x {
        .. => u32:41,
        _ => u32:42,
    }
})";
  EXPECT_NONFATAL_FAILURE(
      RoundTrip(kProgram),
      "`..` patterns are not allowed outside of a tuple pattern");
}

TEST_F(ParserTest, MatchWithSemanticSumConstructors) {
  std::unique_ptr<Module> module = RoundTrip(R"(#![feature(generics)]

enum Option<T: type> {
    None,
    Some(T),
    Point { x: u32, y: u32 },
}
fn f(x: Option<u32>) -> Option<u32> {
    match x {
        Option::Some(v) => Option::Some(v),
        Option::Point { x: px, y: py } => Option::Point { x: px, y: py },
        Option<u32>::None => Option<u32>::None,
    }
})");
  std::optional<ModuleMember*> maybe_member =
      module->FindMemberWithName("Option");
  ASSERT_TRUE(maybe_member.has_value());
  EXPECT_TRUE(std::holds_alternative<SumDef*>(*maybe_member.value()));
}

TEST_F(ParserTest, ParametricSemanticSumNamedConstructor) {
  constexpr std::string_view kProgram = R"(#![feature(generics)]

enum E<A: u32, B: u32> {
    V { x: uN[A], y: uN[B] },
}
const X = E<u32:8>::V { y: u16:2, x: u8:1 };
)";
  XLS_EXPECT_OK(Parse(kProgram));
}

TEST_F(ParserTest, ImportedParametricSemanticSumNamedConstructor) {
  constexpr std::string_view kProgram = R"(#![feature(generics)]

import imported;
const X = imported::E<u32:8>::V { y: u16:2, x: u8:1 };
)";
  XLS_EXPECT_OK(Parse(kProgram));
}

TEST_F(ParserTest, ParametricSemanticSumMatchSubjectPreservesBraces) {
  constexpr std::string_view kProgram = R"(#![feature(generics)]

enum E<N: u32> {
    Unit,
    V(uN[N]),
}
fn f() -> u32 {
    match E<u32:8>::Unit {
        E::Unit => u32:1,
        _ => u32:0,
    }
}
)";
  XLS_EXPECT_OK(Parse(kProgram));
}

TEST_F(ParserTest, ImportedParametricSemanticSumMatchSubjectPreservesBraces) {
  constexpr std::string_view kProgram = R"(#![feature(generics)]

import imported;
fn f() -> u32 {
    const match imported::E<u32:8>::Unit {
        _ => u32:0,
    }
}
)";
  XLS_EXPECT_OK(Parse(kProgram));
}

TEST_F(ParserTest, ParametricSemanticSumMatchSubjectWithNoArms) {
  constexpr std::string_view kProgram = R"(#![feature(generics)]

enum E<N: u32> {
    Unit,
    V(uN[N]),
}
fn f() {
    match E<u32:8>::Unit {}
}
)";
  // Exhaustiveness is checked after parsing. These braces belong to the match.
  XLS_EXPECT_OK(Parse(kProgram));
}

TEST_F(ParserTest, MatchRequiresParenthesesAroundBracedLiteralSubjects) {
  const std::string prelude = R"(#![feature(generics)]
import imported;
struct S<N: u32> { x: uN[N] }
enum E<N: u32> { V { x: uN[N] } }
fn f(x: u8, base: imported::S) -> u32 { )";
  for (const std::string literal :
       {"S<u32:8> { x: u8:1 }", "imported::S<u32:8> { x: u8:1 }",
        "E<u32:8>::V { x: u8:1 }", "imported::E<u32:8>::V { x: u8:1 }",
        "imported::Empty {}", "imported::S { x }", "imported::S { ..base }",
        "S<u32:8> { x: u8:1 }.x"}) {
    for (const std::string keyword : {"match", "const match"}) {
      SCOPED_TRACE(keyword + " " + literal);
      const std::string prefix = prelude + keyword + " ";
      const std::string suffix = " { _ => u32:0 } }";
      EXPECT_THAT(Parse(prefix + literal + suffix),
                  StatusIs(absl::StatusCode::kInvalidArgument));
      XLS_EXPECT_OK(Parse(prefix + "(" + literal + ")" + suffix));
    }
  }
}

TEST_F(ParserTest, MatchOnSelfAssociatedConstant) {
  XLS_EXPECT_OK(Parse(R"(
struct S {}
impl S {
    const LIMIT = u32:4;
    fn f() {
        let x = match Self::LIMIT { n => n };
        const match Self::LIMIT {}
    }
}
)"));
}

TEST_F(ParserTest, MatchRestrictsBracedLiteralAfterNegatedConditional) {
  for (const std::string conditional : {"if", "const if"}) {
    SCOPED_TRACE(conditional);
    const std::string prefix = "struct S { x: bool } fn f() { match !" +
                               conditional +
                               " true { false } else { true } || ";
    const std::string suffix = ".x { _ => u32:0 } }";
    EXPECT_THAT(Parse(prefix + "S { x: true }" + suffix),
                StatusIs(absl::StatusCode::kInvalidArgument));
    XLS_EXPECT_OK(Parse(prefix + "(S { x: true })" + suffix));
  }
}

TEST_F(ParserTest, MatchAllowsBracedLiteralsInBlocksAndCallArguments) {
  XLS_EXPECT_OK(Parse(R"(
struct S { x: u32 }
enum E { V { x: u32 }, Tuple(u32) }
fn id(e: E) -> E { e }
fn f() {
    let x = match (S { x: u32:1 }).x { n => n };
    let a = match { E::V { x } } { _ => u32:0 };
    let b = const match id(E::V { x: u32:1 }) { _ => a };
    match E::Tuple(b) { E::Tuple(n) => n, _ => u32:0 }
}
)"));
}

TEST_F(ParserTest, EmptyMatchArmsLeaveOuterContinuations) {
  const std::vector<std::pair<std::string_view, AstNodeKind>> continuations = {
      {"+ u32:1", AstNodeKind::kBinop},
      {"as u32", AstNodeKind::kCast},
      {".member", AstNodeKind::kAttr},
      {"[u32:0]", AstNodeKind::kIndex},
  };
  for (const auto& [suffix, kind] : continuations) {
    std::string program = "import imported; fn f() { match imported::ZERO {} " +
                          std::string(suffix) + " }";
    SCOPED_TRACE(program);
    XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(program));
    XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                             module->GetMemberOrError<Function>("f"));
    Expr* expression =
        std::get<Expr*>(f->body()->statements().back()->wrapped());
    ASSERT_EQ(expression->kind(), kind);
    std::vector<AstNode*> children = expression->GetChildren(false);
    ASSERT_FALSE(children.empty());
    auto* match = dynamic_cast<Match*>(children.front());
    ASSERT_NE(match, nullptr);
    EXPECT_TRUE(match->arms().empty());
    EXPECT_EQ(match->matched()->ToString(), "imported::ZERO");
  }
}

TEST_F(ParserTest, SemanticSumSupportsExplicitDiscriminants) {
  std::unique_ptr<Module> module = RoundTrip(R"(enum Message : u3 {
    Idle() = 0,
    Request(u8) = 3,
    Response { field: u8 } = 7,
})");
  std::optional<ModuleMember*> maybe_member =
      module->FindMemberWithName("Message");
  ASSERT_TRUE(maybe_member.has_value());
  ASSERT_TRUE(std::holds_alternative<SumDef*>(*maybe_member.value()));
  const auto* sum_def = std::get<SumDef*>(*maybe_member.value());
  ASSERT_TRUE(sum_def->GetVariant("Idle").has_value());
  const SumVariant* idle = *sum_def->GetVariant("Idle");
  const SumVariant* request = *sum_def->GetVariant("Request");
  ASSERT_TRUE(idle->discriminant().has_value());
  EXPECT_TRUE(idle->payload_span().has_value());
  EXPECT_TRUE(idle->discriminant_equals_span().has_value());
  EXPECT_TRUE(request->payload_span().has_value());
  EXPECT_TRUE(request->discriminant_equals_span().has_value());
  EXPECT_EQ(sum_def->tag_type_annotation()->ToString(), "u3");
}

TEST_F(ParserTest, SemanticSumRejectsMixedDiscriminants) {
  constexpr std::string_view kProgram = R"(enum Message {
    Idle(),
    Request(u8) = 3,
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must use either all implicit or all explicit "
                                 "discriminants")));
}

TEST_F(ParserTest, SemanticSumRejectsImplicitDiscriminantsWithTagAnnotation) {
  constexpr std::string_view kProgram = R"(enum Option : u1 {
    None(),
    Some(u8),
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("with a tag type annotation requires explicit "
                                 "discriminants on every variant")));
}

TEST_F(ParserTest, BareUnitEnumWithoutValuesIsStillRejected) {
  EXPECT_THAT(Parse("enum E { A, B }"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires a value for every member")));
}

TEST_F(ParserTest, MatchOrPatternRejectsBindingInLaterAlternative) {
  constexpr std::string_view kProgram = R"(enum Option {
    None,
    Some(u32),
}

fn f(x: Option) -> u32 {
    match x {
        Option::None | Option::Some(v) => v,
        _ => u32:0,
    }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::AllOf(HasSubstr("Cannot bind names in a match "
                                                "arm with multiple patterns"),
                                      HasSubstr("bound: v"))));
}

TEST_F(ParserTest, MatchOrPatternRejectsBindingInFirstAlternative) {
  constexpr std::string_view kProgram = R"(enum Option {
    None,
    Some(u32),
}

fn f(x: Option) -> u32 {
    match x {
        Option::Some(v) | Option::None => v,
        _ => u32:0,
    }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::AllOf(HasSubstr("Cannot bind names in a match "
                                                "arm with multiple patterns"),
                                      HasSubstr("bound: v"))));
}

TEST_F(ParserTest, MatchOrPatternAllowsBindingFreeAlternatives) {
  constexpr std::string_view kProgram = R"(enum Option {
    None,
    Some(u32),
}

fn f(x: Option) -> u32 {
    match x {
        Option::None | Option::Some(_) => u32:1,
    }
})";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  EXPECT_TRUE(module->GetFunction("f").has_value());
}

TEST_F(ParserTest, SumRemainsValidIdentifierOutsideTypeDeclarations) {
  std::unique_ptr<Module> module = RoundTrip(R"(fn f(x: u32) -> u32 {
    let sum = x + u32:1;
    sum
})");
  EXPECT_TRUE(module->GetFunction("f").has_value());
}

TEST_F(ParserTest, EmptyEnumWithTagAnnotationIsNumericEnum) {
  std::unique_ptr<Module> module = RoundTrip(R"(enum Never : u3 {
})");
  std::optional<ModuleMember*> maybe_member =
      module->FindMemberWithName("Never");
  ASSERT_TRUE(maybe_member.has_value());
  EXPECT_TRUE(std::holds_alternative<EnumDef*>(*maybe_member.value()));
}

TEST_F(ParserTest, EmptyEnumWithoutTagAnnotationIsSemanticSum) {
  std::unique_ptr<Module> module = RoundTrip(R"(enum Never {
})");
  std::optional<ModuleMember*> maybe_member =
      module->FindMemberWithName("Never");
  ASSERT_TRUE(maybe_member.has_value());
  EXPECT_TRUE(std::holds_alternative<SumDef*>(*maybe_member.value()));
}

TEST_F(ParserTest, PreserveEmptySemanticSumPayloadShapes) {
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(R"(enum Option {
    None,
    EmptyTuple(),
    EmptyStruct {},
    Some(u32),
    Point { x: u32 },
}
fn f(x: Option) -> Option {
    match x {
        Option::EmptyTuple() => Option::EmptyTuple(),
        Option::EmptyStruct {} => Option::EmptyStruct {},
        Option::Some(v) => Option::Some(v),
        Option::Point { x: px } => Option::Point { x: px },
        Option::None => Option::None,
    }
})");
  std::optional<ModuleMember*> maybe_member =
      module->FindMemberWithName("Option");
  ASSERT_TRUE(maybe_member.has_value());
  ASSERT_TRUE(std::holds_alternative<SumDef*>(*maybe_member.value()));
  auto* sum_def = std::get<SumDef*>(*maybe_member.value());

  ASSERT_TRUE(sum_def->GetVariant("None").has_value());
  ASSERT_TRUE(sum_def->GetVariant("EmptyTuple").has_value());
  ASSERT_TRUE(sum_def->GetVariant("EmptyStruct").has_value());
  EXPECT_TRUE((*sum_def->GetVariant("None"))->is_unit());
  EXPECT_TRUE((*sum_def->GetVariant("EmptyTuple"))->is_tuple());
  EXPECT_TRUE((*sum_def->GetVariant("EmptyTuple"))->tuple_members().empty());
  EXPECT_TRUE((*sum_def->GetVariant("EmptyStruct"))->is_struct());
  EXPECT_TRUE((*sum_def->GetVariant("EmptyStruct"))->struct_members().empty());
  EXPECT_EQ((*sum_def->GetVariant("EmptyStruct"))->ToString(),
            "EmptyStruct {}");

  std::optional<Function*> maybe_f = module->GetFunction("f");
  ASSERT_TRUE(maybe_f.has_value());
  StatementBlock* body = maybe_f.value()->body();
  ASSERT_EQ(body->statements().size(), 1);
  auto* match = dynamic_cast<Match*>(
      std::get<Expr*>(body->statements().at(0)->wrapped()));
  ASSERT_NE(match, nullptr);

  ASSERT_EQ(match->arms().size(), 5);

  const PatternTree& tuple_tree = match->arms().at(0)->patterns().at(0);
  ASSERT_TRUE(std::holds_alternative<SumVariantPayloadPattern*>(tuple_tree));
  const auto* tuple_pattern = std::get<SumVariantPayloadPattern*>(tuple_tree);
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(tuple_pattern->payload()));
  EXPECT_TRUE(
      std::get<TuplePattern*>(tuple_pattern->payload())->members().empty());
  std::vector<PatternLeaf> tuple_leaves = FlattenPattern(tuple_tree);
  ASSERT_EQ(tuple_leaves.size(), 1);
  EXPECT_EQ(std::get<ColonRef*>(tuple_leaves.at(0)),
            tuple_pattern->constructor_ref());
  EXPECT_FALSE(IsIrrefutablePattern(tuple_tree));

  const PatternTree& struct_tree = match->arms().at(1)->patterns().at(0);
  ASSERT_TRUE(std::holds_alternative<SumVariantPayloadPattern*>(struct_tree));
  const auto* struct_pattern = std::get<SumVariantPayloadPattern*>(struct_tree);
  ASSERT_TRUE(
      std::holds_alternative<StructPattern*>(struct_pattern->payload()));
  EXPECT_TRUE(
      std::get<StructPattern*>(struct_pattern->payload())->fields().empty());
  EXPECT_EQ(struct_pattern->ToString(), "Option::EmptyStruct {}");
  std::vector<PatternLeaf> struct_leaves = FlattenPattern(struct_tree);
  ASSERT_EQ(struct_leaves.size(), 1);
  EXPECT_EQ(std::get<ColonRef*>(struct_leaves.at(0)),
            struct_pattern->constructor_ref());
  EXPECT_FALSE(IsIrrefutablePattern(struct_tree));

  MatchArm* tuple_binding_arm = match->arms().at(2);
  std::vector<NameDef*> tuple_names =
      GetPatternNameDefs(tuple_binding_arm->patterns().at(0));
  ASSERT_EQ(tuple_names.size(), 1);
  EXPECT_EQ(tuple_names.at(0)->identifier(), "v");
  EXPECT_EQ(tuple_names.at(0)->definer(), tuple_binding_arm);

  MatchArm* struct_binding_arm = match->arms().at(3);
  std::vector<NameDef*> struct_names =
      GetPatternNameDefs(struct_binding_arm->patterns().at(0));
  ASSERT_EQ(struct_names.size(), 1);
  EXPECT_EQ(struct_names.at(0)->identifier(), "px");
  EXPECT_EQ(struct_names.at(0)->definer(), struct_binding_arm);

  const auto* point_pattern =
      std::get<SumVariantPayloadPattern*>(struct_binding_arm->patterns().at(0));
  const auto* point_payload =
      std::get<StructPattern*>(point_pattern->payload());
  ASSERT_EQ(point_payload->fields().size(), 1);
  EXPECT_EQ(point_payload->fields().at(0).name, "x");
  EXPECT_EQ(
      std::get<NameDef*>(point_payload->fields().at(0).pattern)->identifier(),
      "px");

  std::vector<PatternLeaf> point_leaves =
      FlattenPattern(struct_binding_arm->patterns().at(0));
  ASSERT_EQ(point_leaves.size(), 2);
  EXPECT_EQ(std::get<ColonRef*>(point_leaves.at(0)),
            point_pattern->constructor_ref());
  EXPECT_EQ(std::get<NameDef*>(point_leaves.at(1)), struct_names.at(0));
}

TEST_F(ParserTest, SumPayloadOwnsTupleAnnotationAndNamedFields) {
  std::unique_ptr<Module> module = RoundTrip(R"(enum E {
    Unit,
    EmptyTuple(),
    EmptyNamed {},
    One(u32),
    TupleValue((u32,)),
    Named { x: u32, y: u8 },
})");
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * sum, module->GetMemberOrError<SumDef>("E"));
  SumVariant* empty_tuple = *sum->GetVariant("EmptyTuple");
  EXPECT_TRUE(empty_tuple->is_tuple());
  EXPECT_TRUE(empty_tuple->tuple_payload()->empty());
  EXPECT_EQ(empty_tuple->tuple_payload()->parent(), empty_tuple);

  SumVariant* one = *sum->GetVariant("One");
  TupleTypeAnnotation* payload = one->tuple_payload();
  ASSERT_EQ(payload->size(), 1);
  EXPECT_EQ(payload->parent(), one);
  EXPECT_EQ(payload->members()[0]->parent(), payload);
  EXPECT_EQ(one->ToString(), "One(u32)");
  EXPECT_EQ(one->payload_span(), payload->span());

  SumVariant* tuple_value = *sum->GetVariant("TupleValue");
  ASSERT_EQ(tuple_value->payload_member_count(), 1);
  auto* member_tuple =
      dynamic_cast<TupleTypeAnnotation*>(tuple_value->tuple_members()[0]);
  ASSERT_NE(member_tuple, nullptr);
  EXPECT_EQ(member_tuple->parent(), tuple_value->tuple_payload());
  EXPECT_EQ(tuple_value->ToString(), "TupleValue((u32,))");

  SumVariant* named = *sum->GetVariant("Named");
  EXPECT_EQ(named->named_fields().GetMemberIndex("x"), 0);
  EXPECT_EQ(named->named_fields().GetMemberIndex("y"), 1);
  EXPECT_EQ(named->named_fields().GetMemberByName("x"),
            named->struct_members()[0]);
  EXPECT_EQ(named->struct_members()[0]->parent(), named);
  EXPECT_EQ(named->named_fields().GetMemberIndex("missing"), std::nullopt);
}

TEST_F(ParserTest, DefersConstructorLevelParametricsToTypechecking) {
  constexpr std::string_view kExplicitOnConstructor = R"(#![feature(generics)]

enum Option<T: type> {
  None,
  Some(T),
}

fn f(x: u32) -> Option<u32> {
  Option::Some<u32>(x)
}
)";
  XLS_EXPECT_OK(Parse(kExplicitOnConstructor));

  constexpr std::string_view kTurbofishOnConstructor = R"(#![feature(generics)]

enum Option<T: type> {
  None,
  Some(T),
}

fn f(x: u32) -> Option<u32> {
  Option::<u32>::Some(x)
}
)";
  EXPECT_THAT(
      Parse(kTurbofishOnConstructor),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("ParseError")));
}

TEST_F(ParserTest, RejectsDuplicateSemanticSumConstructors) {
  constexpr std::string_view kProgram = R"(enum Option {
    Some,
    Some(u32),
  })";
  EXPECT_THAT(
      Parse(kProgram),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "Sum variant `Some` is defined more than once in sum `Option`")));
}

TEST_F(ParserTest, RejectsDuplicateSemanticSumStructPayloadFields) {
  constexpr std::string_view kProgram = R"(enum S {
    V { x: u32, x: u64 },
  })";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       AllOf(HasSubstr("Sum variant `V`"),
                             HasSubstr("field `x` is defined more than once"),
                             HasSubstr("sum `S`"))));
}

TEST_F(ParserTest, ArrayTypeAnnotation) {
  std::string s = "u8[2]";
  scanner_.emplace(file_table_, Fileno(0), s);
  parser_.emplace("test", &*scanner_);
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(TypeAnnotation * ta,
                           ParseTypeAnnotation(parser_.value(), bindings));

  auto* array_type = dynamic_cast<ArrayTypeAnnotation*>(ta);
  EXPECT_EQ(array_type->span(),
            Span(Pos(Fileno(0), 0, 0), Pos(Fileno(0), 0, 5)));
  EXPECT_EQ(array_type->ToString(), "u8[2]");
  EXPECT_EQ(array_type->element_type()->span(),
            Span(Pos(Fileno(0), 0, 0), Pos(Fileno(0), 0, 2)));
  EXPECT_EQ(array_type->element_type()->ToString(), "u8");
}

TEST_F(ParserTest, UnsizedArrayTypeAnnotation) {
  const std::string kProgram = "u8[]";
  scanner_.emplace(file_table_, Fileno(0), kProgram);
  parser_.emplace("test", &*scanner_);
  Bindings bindings;
  absl::StatusOr<TypeAnnotation*> ta =
      ParseTypeAnnotation(parser_.value(), bindings);
  ASSERT_FALSE(ta.ok());
  EXPECT_THAT(ta.status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unsized arrays are not supported")));
}

// Tests parsing of a type annotation made from the `xN` bits constructor.
TEST_F(ParserTest, xNTypeAnnotation) {
  std::string s = "xN[false][128]";
  scanner_.emplace(file_table_, Fileno(0), s);
  parser_.emplace("test", &*scanner_);
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(TypeAnnotation * ta,
                           ParseTypeAnnotation(parser_.value(), bindings));

  // Outer array type gives the bit count.
  auto* outer_array_type = dynamic_cast<ArrayTypeAnnotation*>(ta);
  EXPECT_NE(outer_array_type, nullptr);
  auto* element_type = outer_array_type->element_type();
  EXPECT_NE(element_type, nullptr);
  auto* outer_dim = outer_array_type->dim();
  EXPECT_NE(outer_dim, nullptr);
  auto* outer_number = dynamic_cast<Number*>(outer_dim);
  EXPECT_NE(outer_number, nullptr);
  EXPECT_EQ(outer_number->ToString(), "128");

  // Inner array type gives the signedness.
  auto* inner_array_type = dynamic_cast<ArrayTypeAnnotation*>(element_type);
  EXPECT_NE(inner_array_type, nullptr);
  auto* inner_dim = inner_array_type->dim();
  EXPECT_NE(inner_dim, nullptr);
  auto* inner_number = dynamic_cast<Number*>(inner_dim);
  EXPECT_NE(inner_number, nullptr);
  EXPECT_EQ(inner_number->ToString(), "false");

  // The innermost element is an `xN` builtin type annotation.
  auto* builtin_type =
      dynamic_cast<BuiltinTypeAnnotation*>(inner_array_type->element_type());
  EXPECT_NE(builtin_type, nullptr);
  EXPECT_EQ(builtin_type->builtin_type(), BuiltinType::kXN);
  EXPECT_EQ(builtin_type->GetBitCount(), 0);
}

TEST_F(ParserTest, TupleArrayAndInt) {
  Expr* e = RoundTripExpr("(u8[4]:[1, 2, 3, 4], 7)", {}, false, std::nullopt);
  auto* tuple = dynamic_cast<XlsTuple*>(e);
  EXPECT_EQ(2, tuple->members().size());
  auto* array = tuple->members()[0];
  EXPECT_NE(dynamic_cast<Array*>(array), nullptr);
}

TEST_F(ParserTest, Cast) { RoundTripExpr("foo() as u32", {"foo"}); }

TEST_F(ParserTest, CastOfCast) { RoundTripExpr("x as s32 as u32", {"x"}); }

TEST_F(ParserTest, AddToCastOfConditional) {
  RoundTripExpr("3 + if x == 1 { x + 1 } else { 0 } as u32", {"x"});
}

TEST_F(ParserTest, ParenthesizedAddToCastOfConditional) {
  RoundTripExpr("(3 + if x == 1 { x + 1 } else { 0 } as u32)", {"x"});
}

TEST_F(ParserTest, ParenthesizedAddToCastOfConditionalInLargerExpr) {
  RoundTripExpr("2 + (3 + if x == 1 { x + 1 } else { 0 } as u32) as u16",
                {"x"});
}

TEST_F(ParserTest, ConditionalOnCast) {
  RoundTripExpr("if x as bool { x as u32 } else { 0 as u32 }", {"x"});
}

TEST_F(ParserTest, CheckedCast) {
  RoundTripExpr("checked_cast<u32>(foo())", {"foo"},
                /*populate_dslx_builtins=*/true, "checked_cast<u32>(foo())");
}

TEST_F(ParserTest, WideningCast) {
  RoundTripExpr("widening_cast<u32>(foo())", {"foo"},
                /*populate_dslx_builtins=*/true, "widening_cast<u32>(foo())");
}

TEST_F(ParserTest, WideningCastOfCheckedCastOfCast) {
  RoundTripExpr("widening_cast<u32>(checked_cast<u16>(x as u24))", {"x"},
                /*populate_dslx_builtins=*/true);
}

TEST_F(ParserTest, BitCount) {
  RoundTripExpr("bit_count<u32>()", {},
                /*populate_dslx_builtins=*/true, "bit_count<u32>()");
}

TEST_F(ParserTest, ElementCount) {
  RoundTripExpr("element_count<u32[u32:5]>()", {},
                /*populate_dslx_builtins=*/true, "element_count<u32[5]>()");
}

TEST_F(ParserTest, ConfiguredValueOr) {
  RoundTripExpr("configured_value_or<u32>(\"foo\", u32:42)", {},
                /*populate_dslx_builtins=*/true,
                "configured_value_or<u32>(\"foo\", u32:42)");
}

TEST_F(ParserTest, CastOfCastEnum) {
  RoundTrip(R"(enum MyEnum : u3 {
    SOME_VALUE = 0,
}
fn f(x: u8) -> MyEnum {
    x as u3 as MyEnum
})");
}

TEST_F(ParserTest, CastToTypeAlias) {
  RoundTrip(R"(type u128 = bits[128];
fn f(x: u32) -> u128 {
    x as u128
})");
}

TEST_F(ParserTest, xNTypeConstructor) {
  RoundTrip(R"(type u128 = xN[false][128];)");
  RoundTrip(R"(type s128 = xN[true][128];)");
}

// Note: parens around the left hand side are required or we attempt to parse
// the `u128<` as the start of a parameterized type for purposes of the cast.
TEST_F(ParserTest, CastToTypeAliasLtIdentifier) {
  RoundTrip(R"(type u128 = bits[128];
fn f(x: u32, y: u128) -> u128 {
    (x as u128) < y
})");
}

TEST_F(ParserTest, Enum) {
  RoundTrip(R"(enum MyEnum : u2 {
    A = 0,
    B = 1,
    C = 2,
    D = 3,
})");
}

TEST_F(ParserTest, EnumSvType) {
  RoundTrip(R"(#[sv_type("cool")]
enum MyEnum : u2 {
    A = 0,
    B = 1,
    C = 2,
    D = 3,
})");
}

TEST_F(ParserTest, ModuleWithSemis) {
  RoundTrip(R"(fn f() -> s32 {
    let x: s32 = 42;
    x
})");
}

TEST_F(ParserTest, ModuleWithParametric) {
  RoundTrip(R"(fn parametric<X: u32, Y: u32 = {X + X}>() -> (u32, u32) {
    (X, Y)
})");
}

TEST_F(ParserTest, ModuleWithGenericType) {
  RoundTrip(R"(#![feature(generics)]

fn parametric<T: type>() -> u32 {
    zero!<T>()
})");
}

TEST_F(ParserTest, ModuleWithGenericTypeDefault) {
  RoundTrip(R"(#![feature(generics)]

fn parametric<T: type = u32>() -> u32 {
    zero!<T>()
})");
}

TEST_F(ParserTest, ModuleWithGenericTypeDefaultInStruct) {
  RoundTrip(R"(#![feature(generics)]

struct Foo<T: type = u32> {
    x: T,
})");
}

TEST_F(ParserTest, ModuleWithGenericTypeDefaultDependent) {
  RoundTrip(R"(#![feature(generics)]

fn parametric<N: u32, T: type = uN[N]>() -> u32 {
    zero!<T>()
})");
}

TEST_F(ParserTest, ModuleWithGenericTypeDefaultDependentInStruct) {
  RoundTrip(R"(#![feature(generics)]

struct Foo<N: u32, T: type = uN[N]> {
    x: T,
})");
}

TEST_F(ParserTest, ModuleWithInvalidGenericType) {
  constexpr std::string_view text = R"(#![feature(generics)]

fn non_parametric(T: type) -> u32 {
    zero!<T>()
}
)";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  auto module_status = parser.ParseModule();
  ASSERT_THAT(
      module_status,
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "Generic type keyword 'type' is not permitted in this context")));
}

TEST_F(ParserTest, MultiLevelGenericStruct) {
  RoundTrip(
      R"(#![feature(generics)]

struct Wrapper<T: type> {
    value: T,
}
struct Foo {
    value: Wrapper<Wrapper<u32>>,
}
fn f<T: type>(a: Wrapper<Wrapper<Wrapper<T>>>) -> Wrapper<Wrapper<Wrapper<T>>> {
    a
}
fn f2<T: type>(a: Wrapper<Wrapper<Wrapper<T>>>) -> u32 {
    1
}
const C = Wrapper<Wrapper<u32>> { value: zero!<Wrapper<u32>>() };
const D = Wrapper<Wrapper<Wrapper<u32>>> { value: zero!<Wrapper<Wrapper<Wrapper<u32>>>>() };
const E = Foo { value: zero!<Wrapper<Wrapper<u32>>>() };
const F = f(zero!<Wrapper<Wrapper<Wrapper<u32>>>>());
const G: u32 = f2(zero!<Wrapper<Wrapper<Wrapper<u32>>>>()) >> 1;)");
}

TEST_F(ParserTest, MatchRangeFollowedByTypeIsParseError) {
  // Original sample that previously caused a BadStatusOrAccess crash; it should
  // now produce a regular parse error.
  constexpr std::string_view text = R"(fn f(x:u3)->u2{match 0{u2:0..type)";
  absl::StatusOr<std::unique_ptr<Module>> module_status = Parse(text);
  ASSERT_THAT(module_status, StatusIs(absl::StatusCode::kInvalidArgument,
                                      HasSubstr("Expected number; got")));
}

TEST_F(ParserTest, ParametricInvocation) { RoundTripExpr("f<u32:2>()", {"f"}); }

TEST_F(ParserTest, ParametricInvocationWithCastToTypeAlias) {
  RoundTrip(R"(type foo_t = bits[32];
fn f<N: u32>(x: u32) -> u32 {
    N + x
}
fn main(x: u32) -> u32 {
    f<foo_t:1>(x)
})");
}

TEST_F(ParserTest, ParametricInvocationWithCastToColonRef) {
  RoundTrip(R"(import foo;
fn f<N: u32>(x: u32) -> u32 {
    N + x
}
fn main(x: u32) -> u32 {
    f<foo::bar_t:1>(x)
})");
}

TEST_F(ParserTest, ColonRef) {
  Expr* e = RoundTripExpr("BuiltinEnum::VALUE", /*predefine=*/{"BuiltinEnum"});
  EXPECT_EQ(e->span(), Span(Pos(Fileno(0), 0, 0), Pos(Fileno(0), 0, 18)));
}

TEST_F(ParserTest, ColonRefPatternStaysTokenDirected) {
  XLS_ASSERT_OK_AND_ASSIGN(
      Expr * e, ParseExpr("match x { BuiltinEnum::VALUE => u32:0, _ => u32:1 }",
                          /*predefine=*/{"x", "BuiltinEnum"}));
  auto* match = absl::down_cast<Match*>(e);
  const PatternTree& pattern = match->arms()[0]->patterns()[0];
  ASSERT_TRUE(std::holds_alternative<ColonRef*>(pattern));
  EXPECT_EQ(std::get<ColonRef*>(pattern)->ToString(), "BuiltinEnum::VALUE");
}

TEST_F(ParserTest, ParametricColonRefInvocation) {
  RoundTripExpr("f<BuiltinEnum::VALUE>()", {"f", "BuiltinEnum"});
}

TEST_F(ParserTest, ImportedParametricStructMethodCall) {
  RoundTripExpr("imported::Foo<32>::new(1)", {"imported"});
}

TEST_F(ParserTest, ImportedParametricStructInstance) {
  RoundTripExpr("imported::Foo<32> { a: 1 }", {"imported"});
}

TEST_F(ParserTest, ModuleWithTypeAlias) { RoundTrip("type MyType = u32;"); }

TEST_F(ParserTest, ModuleWithProcAlias) {
  RoundTrip(R"(proc Foo {
    config() {}
    init {
        ()
    }
    next(state: ()) {
        state
    }
}
proc Bar = Foo;)");
}

TEST_F(ParserTest, ModuleWithParametricProcAlias) {
  RoundTrip(R"(proc Foo<A: u32, B: u32> {
    config() {}
    init {
        ()
    }
    next(state: ()) {
        state
    }
}
proc Bar = Foo<3, 4>;)");
}

TEST_F(ParserTest, ModuleWithPublicParametricProcAlias) {
  RoundTrip(R"(pub proc Foo<A: u32, B: u32> {
    config() {}
    init {
        ()
    }
    next(state: ()) {
        state
    }
}
pub proc Bar = Foo<3, 4>;)");
}

TEST_F(ParserTest, ModuleWithProcAssignedToNumber) {
  constexpr std::string_view kProgram = "proc Bar = 4;";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module.status(),
              IsPosError("ParseError",
                         HasSubstr("Expected 'identifier', got 'number'")));
}

TEST_F(ParserTest, ModuleWithProcAssignedToInvocation) {
  constexpr std::string_view kProgram = R"(
fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
proc Bar = foo<4>();
)";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr(
              "Expected ';' for construct starting with 'keyword:proc'")));
}

TEST_F(ParserTest, ModuleWithTypeAliasSvType) {
  RoundTrip(R"(#[sv_type("cool")]
type MyType = u32;)");
}

TEST_F(ParserTest, ModuleWithImport) { RoundTrip("import thing;"); }

TEST_F(ParserTest, ModuleWithImportDots) {
  RoundTrip("import thing.subthing;");
}

TEST_F(ParserTest, ModuleWithImportAs) { RoundTrip("import thing as other;"); }

TEST_F(ParserTest, ConstArrayOfEnumRefs) {
  RoundTrip(R"(enum MyEnum : u3 {
    FOO = 1,
    BAR = 2,
}
const A = MyEnum[2]:[MyEnum::FOO, MyEnum::BAR];)");
}

TEST_F(ParserTest, ImplicitWidthEnum) {
  RoundTrip(R"(const A = u32:42;
const B = u32:64;
enum ImplicitWidthEnum {
    FOO = A,
    BAR = B,
})");
}

TEST_F(ParserTest, ConstWithTypeAnnotation) {
  RoundTrip(R"(const MOL: u32 = u32:42;)");
}

TEST_F(ParserTest, ConstArrayOfConstantRefs) {
  RoundTrip(R"(const MOL = u32:42;
const ZERO = u32:0;
const ARR = u32[2]:[MOL, ZERO];)");
}

// As above, but uses a trailing ellipsis in the array definition.
TEST_F(ParserTest, ConstArrayOfConstantRefsEllipsis) {
  RoundTrip(R"(const MOL = u32:42;
const ZERO = u32:0;
const ARR = u32[2]:[MOL, ZERO, ...];)");
}

TEST_F(ParserTest, EllipsisNotInTrailingMiddle) {
  const char* text = R"({
  const ARR = u32[2]:[u32:0, ..., u32:0];
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  absl::StatusOr<Expr*> block = p.ParseBlockExpression(/*bindings=*/b);
  ASSERT_FALSE(block.ok());
  EXPECT_THAT(block,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::HasSubstr(
                           "Ellipsis may only be in trailing position.")));
}

TEST_F(ParserTest, EllipsisNotInTrailingLeading) {
  const char* text = R"({
  const ARR = u32[2]:[..., u32:0];
})";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings b;
  absl::StatusOr<Expr*> block = p.ParseBlockExpression(/*bindings=*/b);
  ASSERT_FALSE(block.ok());
  EXPECT_THAT(block,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::HasSubstr(
                           "Ellipsis may only be in trailing position.")));
}

TEST_F(ParserTest, QuickCheckAttribute) {
  RoundTrip(R"(#[quickcheck]
fn foo(x: u5) -> bool {
    true
})");
}

TEST_F(ParserTest, QuickCheckAttributeWithTestCount) {
  RoundTrip(R"(#[quickcheck(test_count=1024)]
fn foo(x: u5) -> bool {
    true
})");
}

TEST_F(ParserTest, ModuleWithTypeAliasArrayTuple) {
  RoundTrip(R"(type MyType = u32;
type MyTupleType = (MyType[2],);)");
}

TEST_F(ParserTest, ModuleWithEmptyTestFunction) {
  std::unique_ptr<Module> mod = RoundTrip(R"(#[test]
fn example() {
    ()
})");
  ASSERT_EQ(mod->top().size(), 1);
  auto* tf = std::get<TestFunction*>(mod->top()[0]);
  EXPECT_EQ(tf->span().ToString(file_table_), "<no-file>:1:1-4:2");
}

TEST_F(ParserTest, ModuleWithEmptyExternVerilogFunction) {
  RoundTrip(R"(#[extern_verilog("unit")]
fn example() {
    ()
})");
}

TEST_F(ParserTest, ModuleWithTestFunction) {
  RoundTrip(R"(fn id(x: u32) -> u32 {
    x
}
#[test]
fn id_4() {
    assert_eq(u32:4, id(u32:4))
})");
}

TEST_F(ParserTest, ModuleWithFunctionWithTestCfgAttribute) {
  RoundTrip(R"(#[cfg(test)]
fn assert_value_is_0<N: u32>(a: uN[N]) {
    assert_eq(0, a);
})");
}

TEST(ParserErrorTest, ModuleWithFunctionWithUnknownUnknownAttribute) {
  constexpr std::string_view kProgram = R"(#[cfg(unknown_attribute)]
fn assert_value_is_0<N: u32>(a: uN[N]) {
    assert_eq(0, a);
})";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Unknown argument name in attribute: "
                                         "'#[cfg(unknown_attribute)]'")));
}

TEST_F(ParserTest, TypeAliasForTupleWithConstSizedArray) {
  RoundTrip(R"(const HOW_MANY_THINGS = u32:42;
type MyTupleType = (u32[HOW_MANY_THINGS],);
fn get_things(x: MyTupleType) -> u32[HOW_MANY_THINGS] {
    x[0]
})");
}

TEST_F(ParserTest, ArrayOfNameRefs) {
  RoundTripExpr("[a, b, c, d]", {"a", "b", "c", "d"});
}

TEST_F(ParserTest, EmptyTuple) {
  Expr* e = RoundTripExpr("()", {}, false, std::nullopt);
  auto* tuple = dynamic_cast<XlsTuple*>(e);
  ASSERT_NE(tuple, nullptr);
  EXPECT_TRUE(tuple->empty());
}

TEST_F(ParserTest, SingleElementTuple) {
  Expr* e = RoundTripExpr("(a,)", {"a"}, false, std::nullopt);
  auto* tuple = dynamic_cast<XlsTuple*>(e);
  ASSERT_NE(tuple, nullptr);
  EXPECT_EQ(tuple->members().size(), 1);
  EXPECT_TRUE(tuple->has_trailing_comma());
}

TEST_F(ParserTest, Match) {
  RoundTripExpr(R"(match x {
    u32:42 => u32:64,
    _ => u32:42,
})",
                /*predefine=*/{"x"});
}

TEST_F(ParserTest, VisitsFreeVariablesInDepthFirstOrder) {
  Expr* expr =
      RoundTripExpr("((a, b), c, d, e, f, g, h, i, j)",
                    {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"});
  ASSERT_NE(expr, nullptr);
  std::vector<std::string> visited;
  GetFreeVariablesByLambda(expr, [&](const NameRef& ref) {
    visited.push_back(ref.identifier());
    return true;
  });
  EXPECT_THAT(visited, testing::ElementsAre("a", "b", "c", "d", "e", "f", "g",
                                            "h", "i", "j"));
}

TEST_F(ParserTest, MatchFreevars) {
  Expr* e = RoundTripExpr(R"(match x {
    y => z,
})",
                          {"x", "y", "z"});
  FreeVariables fv = GetFreeVariablesByPos(e, &e->span().start());
  EXPECT_THAT(fv.Keys(), testing::ContainerEq(
                             absl::flat_hash_set<std::string>{"x", "y", "z"}));
}

TEST_F(ParserTest, ForFreevars) {
  Expr* e = RoundTripExpr(R"(for (i, accum): (u32, u32) in range(u32:4) {
    let new_accum: u32 = accum + i + j;
    new_accum
}(u32:0))",
                          {"range", "j"});
  FreeVariables fv = GetFreeVariablesByPos(e, &e->span().start());
  EXPECT_THAT(fv.Keys(), testing::ContainerEq(
                             absl::flat_hash_set<std::string>{"j", "range"}));
}

TEST_F(ParserTest, IfWithoutElse) { RoundTripExpr("if true {}"); }

TEST_F(ParserTest, EmptyTernary) { RoundTripExpr("if true {} else {}"); }

TEST_F(ParserTest, TernaryConditional) {
  Expr* e = RoundTripExpr("if true { u32:42 } else { u32:24 }", {});

  EXPECT_FALSE(absl::down_cast<Conditional*>(e)->HasElseIf());
  EXPECT_FALSE(absl::down_cast<Conditional*>(e)->HasMultiStatementBlocks());

  RoundTripExpr(R"(if really_long_identifier_so_that_this_is_too_many_chars {
    u32:42
} else {
    u32:24
})",
                {"really_long_identifier_so_that_this_is_too_many_chars"});
}

TEST_F(ParserTest, ConstexprTernaryConditional) {
  Expr* e = RoundTripExpr("const if true { u32:42 } else { u32:24 }", {});

  EXPECT_TRUE(absl::down_cast<Conditional*>(e)->IsConst());
  EXPECT_FALSE(absl::down_cast<Conditional*>(e)->HasElseIf());
  EXPECT_FALSE(absl::down_cast<Conditional*>(e)->HasMultiStatementBlocks());

  RoundTripExpr(
      R"(const if really_long_identifier_so_that_this_is_too_many_chars {
    u32:42
} else {
    u32:24
})",
      {"really_long_identifier_so_that_this_is_too_many_chars"});
}

TEST_F(ParserTest, ConditionalInBinopChain) {
  RoundTrip("const X = if true { u32:42 } else { u32:24 } + u32:1;");
  RoundTrip("const X = u32:1 + if true { u32:42 } else { u32:24 };");
  RoundTrip("const X = u32:1 + if true { u32:42 } else { u32:24 } + u32:1;");
  RoundTrip("const X = if true { true } else { false } && true;");
  RoundTrip("const X = true && if true { true } else { false };");
  RoundTrip("const X = if true { true } else { false } && u32:2 == u32:2;");
  RoundTrip("const X = u32:1..if true { u32:2 } else { u32:3 };");
  RoundTrip(
      "const X = u32:1 + if true { u32:42 } else { u32:24 } + if true { u32:42 "
      "} else { u32:24 };");
}

TEST_F(ParserTest, LadderedConditional) {
  Expr* e = RoundTripExpr(
      "if true { u32:42 } else if false { u32:33 } else { u32:24 }");

  EXPECT_TRUE(absl::down_cast<Conditional*>(e)->HasElseIf());
  EXPECT_FALSE(absl::down_cast<Conditional*>(e)->HasMultiStatementBlocks());

  RoundTripExpr(
      R"(if really_long_identifier_so_that_this_is_too_many_chars {
    u32:42
} else if another_really_long_identifier_so_that_this_is_too_many_chars {
    u32:22
} else {
    u32:24
})",
      {"really_long_identifier_so_that_this_is_too_many_chars",
       "another_really_long_identifier_so_that_this_is_too_many_chars"});
}

TEST_F(ParserTest, TernaryWithComparisonTest) {
  RoundTripExpr("if a <= b { u32:42 } else { u32:24 }", {"a", "b"});
}

TEST_F(ParserTest, TernaryWithComparisonToColonRefTest) {
  RoundTripExpr("if a <= m::b { u32:42 } else { u32:24 }", {"a", "m"});
}

TEST_F(ParserTest, ConditionalWithEnumColonRefTest) {
  constexpr std::string_view kProgram = R"(enum Foo : u32 {
  THING = 0,
  OTHER = 1,
}

fn f(x: Foo) -> Foo {
  if x == Foo::THING { Foo::OTHER } else { Foo::THING }
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_TRUE(module != nullptr);
  ASSERT_TRUE(module->GetFunction("f").has_value());
  EXPECT_THAT(
      (*module->GetFunction("f"))->body()->ToString(),
      HasSubstr("if x == Foo::THING { Foo::OTHER } else { Foo::THING }"));
}

TEST_F(ParserTest, ForInWithColonRefAsRangeLimit) {
  RoundTripExpr(R"(for (x, s) in u32:0..m::SOME_CONST {
    x
}(i))",
                {"m", "i"});
}

TEST_F(ParserTest, ForIterableAllowsFieldOfStructLiteral) {
  XLS_EXPECT_OK(Parse(R"(
struct S { limit: u32 }
fn f() {
    for (i, acc) in u32:0..S { limit: u32:4 }.limit { acc + i }(u32:0)
}
)"));
}

TEST_F(ParserTest, ForExpressionAsRhsOfBinop) {
  // Regression test: inline `for` used as RHS operand of a binary expression.
  RoundTripExpr(
      R"(p ^ for (i, acc) in u32:0..u32:8 {
    acc
}(u1:1))",
      {"p"});
}

TEST_F(ParserTest, TernaryWithOrExpressionTest) {
  RoundTripExpr("if a || b { u32:42 } else { u32:24 }", {"a", "b"});
}

TEST_F(ParserTest, TernaryWithComparisonStructInstanceTest) {
  RoundTrip(R"(struct MyStruct {
    x: u32
}
fn f(a: MyStruct) -> u32 {
    if a.x <= MyStruct { x: u32:42 }.x { u32:42 } else { u32:24 }
})",
            /*target=*/R"(struct MyStruct {
    x: u32,
}
fn f(a: MyStruct) -> u32 {
    if a.x <= MyStruct { x: u32:42 }.x { u32:42 } else { u32:24 }
})");
}

TEST_F(ParserTest, ArrayOfConstantNumberLiterals) {
  Expr* e = RoundTripExpr("u32[2]:[0, 1]", {}, false, std::nullopt);
  ASSERT_TRUE(dynamic_cast<Array*>(e) != nullptr);
}

TEST_F(ParserTest, MixedArrayIsNotConstantArray) {
  std::unique_ptr<Module> module = RoundTrip(R"(const a = u32:0;
const b = u32[2]:[a, 1];)");
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * constant_def,
                           module->GetConstantDef("b"));
  auto array = constant_def->value();
  ASSERT_TRUE(dynamic_cast<Array*>(array) != nullptr);
}

TEST_F(ParserTest, NonConstantArrayIsNotConstantArray) {
  std::unique_ptr<Module> module = RoundTrip(R"(const a = u32:0;
const b = u32[2]:[a, a];)");
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * constant_def,
                           module->GetConstantDef("b"));
  auto array = constant_def->value();
  ASSERT_TRUE(dynamic_cast<Array*>(array) != nullptr);
}

TEST_F(ParserTest, EmptyArray) {
  Expr* e = RoundTripExpr("u32[2]:[]", {}, false, std::nullopt);
  ASSERT_TRUE(dynamic_cast<Array*>(e) != nullptr);
}

TEST_F(ParserTest, DoubleNegation) { RoundTripExpr("!!x", {"x"}, false); }

TEST_F(ParserTest, ArithmeticOperatorPrecedence) {
  Expr* e = RoundTripExpr("-a + b % c", {"a", "b", "c"});
  auto* binop = dynamic_cast<Binop*>(e);
  EXPECT_EQ(binop->binop_kind(), BinopKind::kAdd);

  auto* unop = dynamic_cast<Unop*>(binop->lhs());
  EXPECT_EQ(unop->unop_kind(), UnopKind::kNegate);

  auto* binop_rhs = dynamic_cast<Binop*>(binop->rhs());
  EXPECT_EQ(binop_rhs->binop_kind(), BinopKind::kMod);
}

TEST_F(ParserTest, LogicalOperatorPrecedence) {
  Expr* e = RoundTripExpr("!a || !b && c", {"a", "b", "c"});
  auto* binop = dynamic_cast<Binop*>(e);
  EXPECT_EQ(binop->binop_kind(), BinopKind::kLogicalOr);
  auto* binop_rhs = dynamic_cast<Binop*>(binop->rhs());
  EXPECT_EQ(binop_rhs->binop_kind(), BinopKind::kLogicalAnd);
  auto* unop = dynamic_cast<Unop*>(binop_rhs->lhs());
  EXPECT_EQ(unop->unop_kind(), UnopKind::kInvert);
}

TEST_F(ParserTest, LogicalEqualityPrecedence) {
  Expr* e = RoundTripExpr("a ^ !b == f()", {"a", "b", "f"});
  auto* binop = dynamic_cast<Binop*>(e);
  EXPECT_EQ(binop->binop_kind(), BinopKind::kEq);
  auto* binop_lhs = dynamic_cast<Binop*>(binop->lhs());
  EXPECT_EQ(binop_lhs->binop_kind(), BinopKind::kXor);
  auto* unop = dynamic_cast<Unop*>(binop_lhs->rhs());
  EXPECT_EQ(unop->unop_kind(), UnopKind::kInvert);
}

TEST_F(ParserTest, CastVsComparatorPrecedence) {
  Expr* e = RoundTripExpr("x >= y as u32", /*predefine=*/{"x", "y"});
  auto* binop = dynamic_cast<Binop*>(e);
  EXPECT_EQ(binop->binop_kind(), BinopKind::kGe);
  auto* cast = dynamic_cast<Cast*>(binop->rhs());
  ASSERT_NE(cast, nullptr);
  auto* casted_name_ref = dynamic_cast<NameRef*>(cast->expr());
  ASSERT_NE(casted_name_ref, nullptr);
  EXPECT_EQ(casted_name_ref->identifier(), "y");
}

TEST_F(ParserTest, CastVsUnaryPrecedence) {
  Expr* e = RoundTripExpr("-x as s32", /*predefine=*/{"x", "y"});
  auto* cast = dynamic_cast<Cast*>(e);
  ASSERT_NE(cast, nullptr);
  EXPECT_EQ(cast->type_annotation()->ToString(), "s32");
}

TEST_F(ParserTest, PatternTree) {
  RoundTripExpr(R"({
    let (a, (b, (c, d), e), f) = x;
    a
})",
                {"x"});
}

TEST_F(ParserTest, Strings) {
  RoundTripExpr(R"({
    let x = "dummy --> \" <-- string";
    x
})");
  RoundTripExpr(R"({
    let x = "dummy --> \"";
    x
})");
}

TEST_F(ParserTest, TupleCast) {
  const char* text = R"(
fn f() -> u8 {
    let a = (u8, u16):(u8:8, u16:64);
    a.0
}
)";
  Scanner s(file_table_, Fileno(0), std::string(text));
  Parser p("test", &s);
  Bindings bindings;
  XLS_ASSERT_OK(p.ParseFunction(Pos(), /*is_public=*/false,
                                /*bindings=*/bindings));
}

TEST_F(ParserTest, TupleArrayCast) {
  const char* text = R"(
fn f() -> u8 {
    let a = (u8, u16)[1]:[(u8:8, u16:64)];
    a[0].0
}
)";
  Scanner s(file_table_, Fileno(0), std::string(text));
  Parser p("test", &s);
  Bindings bindings;
  XLS_ASSERT_OK(p.ParseFunction(Pos(), /*is_public=*/false,
                                /*bindings=*/bindings));
}

TEST_F(ParserTest, InvalidParenthetical) {
  const char* text = R"(
fn f() -> u8 {
    let a = (u8, u16);
    a.0
}
)";
  Scanner s(file_table_, Fileno(0), std::string(text));
  Parser p("test", &s);
  Bindings bindings;
  absl::StatusOr<Function*> function =
      p.ParseFunction(Pos(), /*is_public=*/false,
                      /*bindings=*/bindings);
  EXPECT_THAT(function.status(),
              IsPosError("ParseError",
                         HasSubstr("Expected ':', got ',': Expect colon after "
                                   "type annotation in cast")));
}

TEST_F(ParserTest, NestedTupleCast) {
  const char* text = R"(
fn f() -> u8 {
    type MyTuple = (u8, u16);

    let a = 2*(MyTuple:(u8:5, u16: 42) + (u8, u16):(u8:8, u16:64)) + MyTuple:(u8:7, u16:42);
    a.0
}
)";
  Scanner s(file_table_, Fileno(0), std::string(text));
  Parser p("test", &s);
  Bindings bindings;
  XLS_ASSERT_OK(p.ParseFunction(Pos(), /*is_public=*/false,
                                /*bindings=*/bindings));
}

TEST_F(ParserTest, TupleIndex) {
  const char* text = R"(
fn f(x: u32) -> u8 {
    (u32:6, u32:7).1
}
)";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser p{"test", &s};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  StatementBlock* body = f->body();
  absl::Span<Statement* const> stmts = body->statements();
  ASSERT_EQ(stmts.size(), 1);

  auto* tuple_index =
      dynamic_cast<TupleIndex*>(std::get<Expr*>(stmts.at(0)->wrapped()));
  ASSERT_NE(tuple_index, nullptr);

  Expr* lhs = tuple_index->lhs();
  EXPECT_EQ(lhs->ToString(), "(u32:6, u32:7)");
  Number* index = tuple_index->index();
  EXPECT_EQ(index->ToString(), "1");

  RoundTripExpr(R"({
    let foo = tuple.0;
    foo
})",
                {"tuple"});
  RoundTripExpr(R"({
    let foo = (u32:6, u32:7).1;
    foo
})",
                {"tuple"});
}

TEST_F(ParserTest, BlockWithinBlock) {
  const char* kInput = R"({
    let a = u32:0;
    let b = {
        let c = u32:1;
        c
    };
    let d = u32:2;
})";
  RoundTripExpr(kInput);
}

TEST_F(ParserTest, UnrollFor) {
  RoundTripExpr(
      R"({
    let bar = u32:0;
    let res = unroll_for! (i, acc) in range(u32:0, u32:4) {
        let foo = i + 1;
    }(u32:0);
    let baz = u32:0;
    res
})",
      /*predefine=*/{"range"});
}

TEST_F(ParserTest, Range) {
  RoundTripExpr(R"({
    let foo = u32:8..u32:16;
    foo
})");
  RoundTripExpr(R"({
    let foo = a..b;
    foo
})",
                {"a", "b"});
}

TEST_F(ParserTest, RangeInclusiveEnd) {
  RoundTripExpr(R"({
    let foo = u32:0..=u32:0xFFFFFFFF;
    foo
})");
  RoundTripExpr(R"({
    let foo = a..=b;
    foo
})",
                {"a", "b"});
}

TEST_F(ParserTest, BuiltinFailWithLabels) {
  constexpr std::string_view kProgram = R"(fn main(x: u32) -> u32 {
    let _ = if x == u32:7 { fail!("x_is_7", u32:0) } else { u32:0 };
    let _ = {
        if x == u32:8 { fail!("x_is_8", u32:0) } else { u32:0 }
    };
    x
})";
  RoundTrip(std::string(kProgram));
}

TEST_F(ParserTest, LabeledExpr) {
  Expr* expr = RoundTripExpr("'my_label:foo()", {"foo"});
  ASSERT_NE(expr, nullptr);
  EXPECT_TRUE(expr->label().has_value());
  EXPECT_EQ(expr->label().value(), "my_label");
}

TEST_F(ParserTest, LabeledExpressions) {
  XLS_ASSERT_OK_AND_ASSIGN(Expr * e, ParseExpr(R"({
  let _ = ('foo_label:foo(x)) + ('bar_label:bar(y));
})",
                                               {"foo", "x", "bar", "y"}, true));
  auto* block = dynamic_cast<StatementBlock*>(e);
  ASSERT_NE(block, nullptr);
  ASSERT_EQ(block->statements().size(), 1);

  Let* let = std::get<Let*>(block->statements()[0]->wrapped());
  Binop* binop = dynamic_cast<Binop*>(let->rhs());
  ASSERT_NE(binop, nullptr);
  EXPECT_EQ(binop->binop_kind(), BinopKind::kAdd);

  auto* lhs = dynamic_cast<Invocation*>(binop->lhs());
  ASSERT_NE(lhs, nullptr);
  ASSERT_TRUE(lhs->label().has_value());
  EXPECT_EQ(lhs->label().value(), "foo_label");

  auto* rhs = dynamic_cast<Invocation*>(binop->rhs());
  ASSERT_NE(rhs, nullptr);
  ASSERT_TRUE(rhs->label().has_value());
  EXPECT_EQ(rhs->label().value(), "bar_label");
}

TEST_F(ParserTest, BadLabelNoIdentifier) {
  constexpr std::string_view kProgram = "'42:foo()";
  EXPECT_THAT(ParseExpr(kProgram, {"foo"}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected string identifier following \' for "
                                 "label definition")));
}

TEST_F(ParserTest, BadLabelNoColon) {
  constexpr std::string_view kProgram = "'label foo()";
  EXPECT_THAT(
      ParseExpr(kProgram, {"foo"}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Expected colon following identifier when using "
                         "\' for label definition")));
}

TEST_F(ParserTest, ProcWithInit) {
  constexpr std::string_view kProgram = R"(proc foo {
    member: u32;
    config() {
        (u32:1,)
    }
    init {
        u32:0
    }
    next(state: u32) {
        state
    }
})";

  RoundTrip(std::string(kProgram));
}

// -- Parse-time errors

TEST_F(ParserTest, BadEnumRef) {
  const char* text = R"(
enum MyEnum : u1 {
    FOO = 0
}

fn my_fun() -> MyEnum {
    FOO  // Should be qualified as MyEnum::FOO!
}
)";
  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  auto module_status = parser.ParseModule();
  ASSERT_THAT(module_status,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "ParseError: <no-file>:7:5-7:8 Cannot find "
                       "a definition for name: \"FOO\""));
}

TEST_F(ParserTest, ProcConfigCannotSeeMembers) {
  constexpr std::string_view kProgram = R"(
proc main {
    x12: chan<u8> in;
    config(x27: chan<u8> in) {
        (x12,)
    }
    next(s: ()) {
        ()
    }
})";
  Scanner s{file_table_, Fileno(0), std::string{kProgram}};
  Parser parser{"test", &s};
  auto module_status = parser.ParseModule();
  ASSERT_THAT(
      module_status,
      StatusIs(absl::StatusCode::kInvalidArgument,
               "ParseError: <no-file>:5:10-5:13 "
               "Cannot find a definition for name: \"x12\"; "
               "\"x12\" is a proc member, but those cannot be referenced "
               "from within a proc config function."));
}

TEST_F(ParserTest, ProcConfigCanSeeTypeAlias) {
  constexpr std::string_view kProgram = R"(
proc main {
    type MyU8RecvChan = chan<u8> in;
    x12: MyU8RecvChan;
    config(x27: MyU8RecvChan) {
        (x27,)
    }
    init { () }
    next(s: ()) { () }
})";
  Scanner s{file_table_, Fileno(0), std::string{kProgram}};
  Parser parser{"test", &s};
  XLS_ASSERT_OK(parser.ParseModule());
}

TEST_F(ParserTest, ProcDuplicateConfig) {
  constexpr std::string_view kProgram = R"(
proc main {
    x12: chan<u8> in;
    config(x27: chan<u8> in) { (x27,) }
    config(x27: chan<u8> in) { (x27,) }
    next(s: ()) { () }
})";
  Scanner s{file_table_, Fileno(0), std::string{kProgram}};
  Parser parser{"test", &s};
  auto module_status = parser.ParseModule();
  ASSERT_THAT(module_status,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("proc `main` config function was already "
                                 "specified @ <no-file>:5:5-5:11")));
}

TEST_F(ParserTest, ProcDuplicateNext) {
  constexpr std::string_view kProgram = R"(
proc main {
    x12: chan<u8> in;
    config(x27: chan<u8> in) { (x27,) }
    next(s: ()) { () }
    next(s: ()) { () }
})";
  Scanner s{file_table_, Fileno(0), std::string{kProgram}};
  Parser parser{"test", &s};
  auto module_status = parser.ParseModule();
  ASSERT_THAT(module_status,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("proc `main` next function was already "
                                 "specified @ <no-file>:6:5-6:9")));
}

TEST_F(ParserTest, NumberSpan) {
  XLS_ASSERT_OK_AND_ASSIGN(Expr * e, ParseExpr("u32:42"));
  auto* number = dynamic_cast<Number*>(e);
  ASSERT_NE(number, nullptr);
  EXPECT_EQ(number->span(), Span(Pos(Fileno(0), 0, 0), Pos(Fileno(0), 0, 6)));
}

TEST_F(ParserTest, DetectsDuplicateFailLabels) {
  constexpr std::string_view kProgram = R"(
fn main(x: u32) -> u32 {
    let _ = if x == u32:7 { fail!("x_is_7", u32:0) } else { u32:0 };
    let _ = if x == u32:7 { fail!("x_is_7", u32:0) } else { u32:0 };
    x
}
)";

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  ASSERT_FALSE(module.ok()) << module.status();
  LOG(INFO) << "status: " << module.status();
  EXPECT_THAT(module.status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be unique within a function")));
}

TEST_F(ParserTest, ParseAllowNonstandardConstantNamingAnnotation) {
  constexpr std::string_view kProgram = R"(
#![allow(nonstandard_constant_naming)]
)";

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module,
                           parser.ParseModule());
  EXPECT_THAT(
      module->attributes(),
      testing::ElementsAre(ModuleAttribute::kAllowNonstandardConstantNaming));
}

TEST_F(ParserTest, NoAttributeForTypeInferenceVersion) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(R"(
fn f() { () }
)"));
  EXPECT_THAT(module->attributes(), testing::IsEmpty());
}

TEST_F(ParserTest, ParseTypeInferenceV1Attribute) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(R"(
#![feature(type_inference_v1)]
)"));
  EXPECT_THAT(module->attributes(),
              testing::ElementsAre(ModuleAttribute::kTypeInferenceVersion1));
}

TEST_F(ParserTest, ParseTypeInferenceV2Attribute) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(R"(
#![feature(type_inference_v2)]
)"));
  EXPECT_THAT(module->attributes(),
              testing::ElementsAre(ModuleAttribute::kTypeInferenceVersion2));
}

TEST_F(ParserTest, ParseTypeInferenceV1AndV2Attributes) {
  EXPECT_THAT(
      Parse(R"(
#![feature(type_inference_v1)]
#![feature(type_inference_v2)]
)"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               testing::HasSubstr("Module cannot have both `type_inference_v1` "
                                  "and `type_inference_v2` attributes")));
}

TEST_F(ParserTest, ParseExplicitStateAccessAttribute) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(R"(
#![feature(explicit_state_access)]
)"));
  EXPECT_THAT(module->attributes(),
              testing::ElementsAre(ModuleAttribute::kExplicitStateAccess));
}

TEST_F(ParserTest, ParseExplicitStateAccessNoFeatureFlag) {
  constexpr std::string_view kProgram = R"(
proc foo {
    config() { () }
    init { u32: 10 }
    next(state: u32) {
        read(state);
        write(state, state + 1);
        state
    }
}
)";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("read() requires "
                                 "#![feature(explicit_state_access)]")));
}

TEST_F(ParserTest, ExplicitStateAccessProcNextReturnsEmptyTuple) {
  constexpr std::string_view kProgram = R"(#![feature(explicit_state_access)]
proc simple {
    config() {
        ()
    }
    init {
        u32:0
    }
    next(state: u32) {
    }
})";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           module->GetMemberOrError<Proc>("simple"));
  const Function& next = proc->next();
  ASSERT_NE(next.return_type(), nullptr);
  EXPECT_EQ(next.return_type()->ToString(), "()");
}

TEST_F(ParserTest, ExplicitStateAccessProcInitReturnsSameTypeAsSelf) {
  constexpr std::string_view kProgram = R"(#![feature(explicit_state_access)]
proc simple {
    config() {
        ()
    }
    init {
        u32:0
    }
    next(state: u32) {
    }
})";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           module->GetMemberOrError<Proc>("simple"));
  const Function& init = proc->init();
  ASSERT_NE(init.return_type(), nullptr);
  EXPECT_EQ(init.return_type()->ToString(), "u32");
}

TEST_F(ParserTest,
       ExplicitStateAccessProcInitMultipleStatesReturnsSameTypeAsSelf) {
  constexpr std::string_view kProgram = R"(#![feature(explicit_state_access)]
proc simple {
    config() {
        ()
    }
    init {
        ((u32:0, u32:1), u32:0)
    }
    next(state1: (u32, u32), state2: u32) {
    }
})";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc,
                           module->GetMemberOrError<Proc>("simple"));
  const Function& init = proc->init();
  ASSERT_NE(init.return_type(), nullptr);
  EXPECT_EQ(init.return_type()->ToString(), "((u32, u32), u32)");
}

TEST_F(ParserTest, ParseSourceSinkChannelSyntaxAttribute) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(R"(
#![feature(io_objects)]
)"));
  EXPECT_THAT(module->attributes(),
              testing::ElementsAre(ModuleAttribute::kIoObjects));
}

// Verifies that we can walk backwards through a tree. In this case, from the
// terminal node to the defining expr.
TEST(ParserBackrefTest, CanFindDefiner) {
  constexpr std::string_view kProgram = R"(
fn main() -> u32 {
    let foo = u32:0 + u32:1;
    let bar = u32:3 + foo;
    let baz = bar + foo;
    foo
}
)";

  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module,
                           parser.ParseModule());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));

  StatementBlock* body = f->body();
  absl::Span<Statement* const> stmts = body->statements();
  ASSERT_EQ(stmts.size(), 4);

  // Get the terminal expr.
  Expr* current_expr = std::get<Expr*>(stmts.back()->wrapped());
  NameRef* nameref = dynamic_cast<NameRef*>(current_expr);
  ASSERT_NE(nameref, nullptr);

  Let* foo_parent = std::get<Let*>(stmts.at(0)->wrapped());
  ASSERT_NE(foo_parent, nullptr);
  // The easiest way to verify what we've got the right node is just to do a
  // string comparison, even if it's not pretty.
  EXPECT_EQ(foo_parent->rhs()->ToString(), "u32:0 + u32:1");
}

TEST_F(ParserTest, ChainedEqualsComparisonError) {
  constexpr std::string_view kProgram = R"(
fn main(x: u32, y: u32, z: bool) -> bool {
    x == y == z
}
)";

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("ParseError: <no-file>:3:12-3:14 comparison "
                                 "operators cannot be chained")));
}

TEST_F(ParserTest, ChainedLtComparisonError) {
  constexpr std::string_view kProgram = R"(
fn main(x: u32, y: u32, z: bool) -> bool {
    x < y < z
}
)";

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("ParseError: <no-file>:3:11-3:12 comparison "
                                 "operators cannot be chained")));
}

TEST_F(ParserTest, ChainedLtGtComparisonError) {
  constexpr std::string_view kProgram = R"(
fn main(x: u32, y: u32, z: bool) -> bool {
    x < y > z
}
)";

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected '}', got 'identifier'")));
}

TEST_F(ParserTest, ChannelDeclWithFifoDepthExpression) {
  constexpr std::string_view kProgram = R"(proc foo<N: u32, M: u32> {
    c_in: chan<u32> in;
    c_out: chan<u32> out;
    config() {
        let (c_p, c_c) = chan<u32, {N + M}>("my_chan");
        (c_p, c_c)
    }
    init {}
    next(state: ()) {
      ()
    }
}
)";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_EXPECT_OK(parser.ParseModule());
}

TEST_F(ParserTest, UnterminatedString) {
  constexpr std::string_view kProgram = R"(const A=")";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(
      parser.ParseModule(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("ScanError: <no-file>:1:10-1:10 Reached end of file "
                         "without finding a closing double quote")));
}

TEST_F(ParserTest, UnterminatedEscapedChar) {
  constexpr std::string_view kProgram = "'\\d";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("ScanError: <no-file>:1:2-1:3 Unrecognized "
                                 "escape sequence: `\\d`")));
}

TEST_F(ParserTest, UnterminatedEscapedUnicodeChar) {
  constexpr std::string_view kProgram = R"(const A="\u)";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unexpected EOF in escaped unicode character")));
}

TEST_F(ParserTest, UnterminatedEscapedHexChar) {
  constexpr std::string_view kProgram = "const A='\\x";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unexpected EOF in escaped hexadecimal character")));
}

TEST_F(ParserTest, ConstShadowsImport) {
  constexpr std::string_view kProgram = R"(import x;
const x)";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(
      parser.ParseModule(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "ParseError: <no-file>:2:7-2:8 Constant definition is "
               "shadowing an existing definition from <no-file>:1:1-1:10"));
}

TEST_F(ParserTest, ConstShadowsUse) {
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use foo::C;
const C = u32:5;
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Constant definition is shadowing an existing "
                                 "definition")));
}

TEST_F(ParserTest, MemberShadowsUse) {
  EXPECT_THAT(Parse(R"(#![feature(use_syntax)]
use foo::S;
struct S {}
)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("already contains a member named `S`")));
}

TEST_F(ParserTest, UseShadowsMember) {
  EXPECT_THAT(Parse(R"(#![feature(use_syntax)]
struct S {}
use foo::S;
)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("already contains a member named `S`")));
}

TEST_F(ParserTest, ConstParseErrorIncludesContext) {
  constexpr std::string_view kProgram = R"(const x = 1)";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("after constant definition of `x`")));
}

TEST_F(ParserTest, ZeroLengthStringAtEof) {
  constexpr std::string_view kProgram = "const A=\"\"";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module,
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Zero-length strings are not supported.")));
}

TEST_F(ParserTest, RepetitiveImport) {
  constexpr std::string_view kProgram = R"(import repetitively;
import repetitively;)";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Import of `repetitively` is shadowing an existing "
                         "definition at <no-file>:1:1-1:21")));
}

TEST_F(ParserTest, UnreasonablyDeepExpr) {
  // Note: this is the minimum number of parentheses required to trigger the
  // error.
  constexpr std::string_view kProgram = R"(const E=
((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((()";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Extremely deep nesting detected")));
}

// Previously we could avoid the nesting detector by entering an interior
// production in the grammar like a Term.
TEST_F(ParserTest, UnreasonablyDeepTermExprNesting) {
  constexpr std::string_view kProgram = R"(const E=
0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0(0()";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Extremely deep nesting detected")));
}

// As above but guards the TypeAnnotation production in the grammar.
TEST_F(ParserTest, UnreasonablyDeepTypeDefinition) {
  constexpr std::string_view kProgram = R"(type T=
((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((()";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Extremely deep nesting detected")));
}

// As above but guards the pattern-match production in the grammar.
TEST_F(ParserTest, UnreasonablyDeepPatternMatch) {
  constexpr std::string_view kProgram = R"(fn f(x: u32) { match x {
((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((((()";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("Extremely deep nesting detected")));
}

TEST_F(ParserTest, NonTypeDefinitionBeforeArrayLiteralColon) {
  constexpr std::string_view kProgram = "const A=4[5]:[";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module,
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Type before ':' for presumed array literal was not a "
                         "type definition; got `4` (kind: number)")));
}

TEST(ParserErrorTest, WildcardPatternExpressionStatement) {
  constexpr std::string_view kProgram = R"(
const MOL = u32:42;
#[test]
fn test_f() {
    let _ = assert_eq(u32:42, MOL);
    _
}
)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr("Wildcard pattern `_` cannot be used as a reference")));
}

TEST(ParserErrorTest, BadTestTarget) {
  // Note that if you do "let" instead of "const" here, the error will be about
  // `let` not being a top-level entity rather than the presence of the
  // attribute.
  constexpr std::string_view kProgram = R"(#[test] const x=42;)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Attributes are only supported for a "
                                         "function, proc, struct, enum, or "
                                         "type.")));
}

TEST(ParserErrorTest, BadAttributeTokenType) {
  constexpr std::string_view kProgram = R"(#[3])";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Expected attribute identifier")));
}

TEST(ParserErrorTest, BadAttribute) {
  constexpr std::string_view kProgram = R"(#[foo])";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(module.status(),
              IsPosError("ParseError", HasSubstr("Unknown attribute: 'foo'")));
}

TEST(ParserErrorTest, FailLabelVerilogIdentifierConstraintReported) {
  constexpr std::string_view kProgram = R"(
fn will_fail(x:u32) -> u32 {
   fail!("not a proper label", x)
}
)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();

  // Check expected message
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr("The label parameter to fail!() must be a valid Verilog")));

  // Highlight span of the label parameter
  EXPECT_THAT(module.status(), StatusIs(absl::StatusCode::kInvalidArgument,
                                        HasSubstr("<no-file>:3:10-3:30")));
}

TEST_F(ParserTest, AssertLabelMustBeAnIdentifier) {
  constexpr std::string_view kProgram =
      R"(fn f(ok: bool) { assert!(ok, "not a label"); })";
  absl::Status status = Parse(kProgram).status();
  EXPECT_THAT(status,
              IsPosError("ParseError",
                         HasSubstr("The label parameter to assert!() must be a "
                                   "valid Verilog identifier.")));
  EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("<no-file>:1:30-1:43")));
}

TEST_F(ParserTest, SpecializedAssertionBuiltinsRequireDirectInvocation) {
  EXPECT_THAT(
      Parse(R"(fn f(x: bool) { (assert!<9>)(x, "bad label"); })").status(),
      IsPosError("ParseError", HasSubstr("Invoke assert! directly")));
  EXPECT_THAT(Parse(R"(fn f() { (fail!<2, ()>)("ok", ()); })").status(),
              IsPosError("ParseError", HasSubstr("Invoke fail! directly")));
  XLS_EXPECT_OK(Parse(R"(fn f(ok: bool) {
    assert!<5>(ok, "check");
    if ok { () } else { fail!<3, ()>("bad", ()) }
})"));
}

TEST_F(ParserTest, AssertRequiresTwoArguments) {
  EXPECT_THAT(
      Parse("fn f() { assert!(true); }").status(),
      IsPosError("ParseError", HasSubstr("assert!() requires two arguments")));
  EXPECT_THAT(
      Parse(R"(fn f() { assert!(true, "ok", ()); })").status(),
      IsPosError("ParseError", HasSubstr("assert!() requires two arguments")));
}

TEST_F(ParserTest, DetectsDuplicateAssertLabels) {
  constexpr std::string_view kProgram = R"(
fn f(ok: bool) {
    assert!(ok, "check");
    assert!(ok, "check");
}
)";
  EXPECT_THAT(
      Parse(kProgram).status(),
      IsPosError("ParseError", HasSubstr("must be unique within a function")));
}

TEST_F(ParserTest, AssertAndFailShareLabelScope) {
  XLS_EXPECT_OK(Parse(R"(
fn f(ok: bool) { assert!(ok, "check"); }
fn g() { fail!("check", ()) }
)"));
  constexpr std::string_view kProgram = R"(
fn f(ok: bool) {
    assert!(ok, "check");
    if ok { () } else { fail!("check", ()) }
}
)";
  EXPECT_THAT(
      Parse(kProgram).status(),
      IsPosError("ParseError", HasSubstr("must be unique within a function")));
}

TEST_F(ParserTest, ProcFunctionsHaveIndependentAssertionLabels) {
  XLS_EXPECT_OK(Parse(R"(
proc P {
    config() { assert!(true, "check"); () }
    init { if true { () } else { fail!("check", ()) } }
    next(state: ()) { assert!(true, "check"); state }
}
)"));
}

TEST_F(ParserTest, DuplicateAssertionLabelInProcInit) {
  constexpr std::string_view kProgram = R"(
proc P {
    config() { () }
    init {
        assert!(true, "check");
        if true { () } else { fail!("check", ()) }
    }
    next(state: ()) { state }
}
)";
  EXPECT_THAT(
      Parse(kProgram).status(),
      IsPosError("ParseError", HasSubstr("must be unique within a function")));
}

TEST_F(ParserTest, LambdaHasIndependentAssertionLabels) {
  XLS_EXPECT_OK(Parse(R"(
fn f(xs: u32[1]) -> u32[1] {
    assert!(xs[0] != u32:0, "check");
    map(xs, |x| { if x != u32:0 { x } else { fail!("check", x) } })
}
)"));
}

TEST_F(ParserTest, AssertionLabelInImportedParametricCall) {
  XLS_EXPECT_OK(Parse(R"(
import std;
fn f() -> u8 {
    std::unsigned_min_value<{if true {
        assert!(true, "check");
        u32:8
    } else {
        fail!("unreachable", u32:8)
    }}>()
}
)"));
}

TEST_F(ParserTest, AssertLabelAtTopLevel) {
  EXPECT_THAT(
      Parse(R"(const CHECK = assert!(true, "check");)").status(),
      IsPosError(
          "ParseError",
          HasSubstr("Cannot use the `assert!` builtin at module top-level.")));
}

TEST(ParserErrorTest, FailLabelAtTopLevel) {
  constexpr std::string_view kProgram = R"(
const ZERO_FAIL = fail!("always_fails", u32:0);
)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();

  // Check expected message
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr("Cannot use the `fail!` builtin at module top-level.")));
}

TEST_F(ParserTest, ParseParametricProcWithConstAssert) {
  const char* text = R"(proc MyProc<N: u32> {
    const_assert!(N == u32:42);
    config() {
        ()
    }
    init {
        ()
    }
    next(state: ()) {
        ()
    }
})";

  Scanner s{file_table_, Fileno(0), std::string{text}};
  Parser parser{"test", &s};
  Bindings bindings;
  auto proc = parser.ParseProc(Pos(), /*is_public=*/false,
                               /*bindings=*/bindings);
  if (!proc.ok()) {
    UniformContentFilesystem vfs(text);
    TryPrintError(proc.status(), file_table_, vfs);
    XLS_ASSERT_OK(proc.status());
  }
  const Proc* p = std::get<Proc*>(*proc);
  EXPECT_EQ(p->ToString(), text);
}

TEST_F(ParserTest, ParseMapWithLambdaParamAnnotation) {
  RoundTrip(R"(const ARR = map(range(0, u16:5), |i: u16| { 2 * i });)");
}

TEST_F(ParserTest, MultipleLambdas) {
  RoundTrip(R"(const ARR = map(0..10, |i: u32| { i });
fn uses_lambda(i: u32) -> u32 {
    let X = || { u32:2 * i };
    X()
})");
}

TEST_F(ParserTest, LambdaInLetNoParams) {
  RoundTrip(R"(fn uses_lambda(i: u32) -> u32 {
    let X = || { u32:2 * i };
    X()
})");
}

TEST_F(ParserTest, LambdaInLetNoParamsWithReturn) {
  RoundTrip(R"(fn uses_lambda(i: u32) -> u32 {
    let X = || -> u32 { u32:2 * i };
    X()
})");
}

TEST_F(ParserTest, ParseMapWithLambdaCapture) {
  RoundTrip(R"(const X = u16:3;
const ARR = map(range(0, u16:5), |i: u16| { X * i });)");
}

TEST_F(ParserTest, ParseMapWithLambdaWithReturnType) {
  RoundTrip(
      R"(const ARR = map(range(0, u16:5), |i: u16| -> u32 { 2 * i as u32 });)");
}

TEST_F(ParserTest, ParseMapWithLambdaMultilineBody) {
  RoundTrip(
      R"(const ARR = map(range(0, u16:5), |i: u16| {
    let x = 2 * i as u32;
    x
});)");
}

TEST_F(ParserTest, ParseMapWithLambdaNoParamAnnotation) {
  RoundTrip(R"(const ARR = map(range(0, u16:5), |i| { 2 * i });)");
}

TEST_F(ParserTest, ParseMapWithLambdaNoParamAnnotationMultipleParams) {
  RoundTrip(
      R"(import std;
const ARR = map(std::enumerate(range(0, u16:5)), |i, j| { 2 * i * j });)");
}

TEST_F(ParserTest, ParseLambdaWithNoBrackets) {
  RoundTrip(R"(const X = u16:3;
const ARR = map(range(0, u16:5), |i: u16| X * i);)");
}

TEST(ParserErrorTest, ParseLambdaWithNoBracketsAndReturnType) {
  constexpr std::string_view kProgram = R"(const X = u16:3;
const ARR = map(range(0, u16:5), |i: u16| -> u16 i );)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError("ParseError", HasSubstr("Lambda with explicit return type "
                                         "must use braces on block body")));
}

TEST(ParserErrorTest, ParseLambdaWithNoBracketsMultipleStatements) {
  constexpr std::string_view kProgram = R"(const X = u16:3;
const ARR = map(range(0, u16:5), |i: u16| let re = X * i; re );)";
  FileTable file_table;
  Scanner s{file_table, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  absl::StatusOr<std::unique_ptr<Module>> module = parser.ParseModule();
  EXPECT_THAT(
      module.status(),
      IsPosError(
          "ParseError",
          HasSubstr(
              "Block expressions with multiple statements must have braces")));
}

TEST_F(ParserTest, ParseParametricInMapBuiltin) {
  constexpr std::string_view kProgram = R"(
fn truncate<OUT: u32, IN: u32>(x: bits[IN]) -> bits[OUT] {
    x[0:OUT]
}

fn main(x: u32[64]) -> u16[64] {
    map(x, truncate<16>)
}
)";

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_EXPECT_OK(parser.ParseModule());
}

TEST_F(ParserTest, ParseWithUncompletedStateTransaction) {
  constexpr std::string_view kProgram =
      "import st0;fn n(x:u6){let()=st0::w<\xb0";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unrecognized character: '\xb0' (0xb0)")));
}

// This sample would previously cause a segfault because we'd try to set a
// definer on a NameDef binding but we only have a tuple pattern.
TEST_F(ParserTest, LocalConstWithNoNameDef) {
  constexpr std::string_view kProgram = "fn f(){const(X)=();}";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  XLS_EXPECT_OK(parser.ParseModule());
}

TEST_F(ParserTest, StubAcceptedWithStubOnlyFlag) {
  constexpr std::string_view kProgram = "fn f();";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s, true};
  XLS_EXPECT_OK(parser.ParseModule());
}

TEST_F(ParserTest, StubFunctionIsEmpty) {
  constexpr std::string_view kProgram = "fn ident(x: bits);";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser p{"test", &s, true};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  StatementBlock* block = f->body();
  absl::Span<Statement* const> stmts = block->statements();
  ASSERT_EQ(stmts.size(), 0);
}

TEST_F(ParserTest, FullFunctionRejectedWithStubOnlyFlag) {
  constexpr std::string_view kProgram = "fn f() { }";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s, true};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected ';', got '{'")));
}

TEST_F(ParserTest, StubRejectedWithoutStubOnlyFlag) {
  constexpr std::string_view kProgram = "fn f();";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected '{', got ';'")));
}

TEST_F(ParserTest, GenericTypeReturn) {
  constexpr std::string_view kProgram = "fn parametric<T: type>(a: u32) -> T;";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser p{"test", &s, true};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  const TypeAnnotation* return_type = f->return_type();
  const TypeVariableTypeAnnotation* tvta =
      dynamic_cast<const TypeVariableTypeAnnotation*>(return_type);
  EXPECT_NE(tvta, nullptr);
  const NameRef* name_ref = tvta->type_variable();
  EXPECT_EQ(name_ref->identifier(), "T");
}

TEST_F(ParserTest, GenericTypeParameters) {
  constexpr std::string_view kProgram =
      "fn parametric<T: type>(a: T, b: T) -> u32;";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser p{"test", &s, true};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  auto params = f->params();
  EXPECT_EQ(params.size(), 2);
  TypeAnnotation* first_type = params[0]->type_annotation();
  EXPECT_NE(dynamic_cast<TypeVariableTypeAnnotation*>(first_type), nullptr);
  TypeAnnotation* second_type = params[1]->type_annotation();
  EXPECT_NE(dynamic_cast<TypeVariableTypeAnnotation*>(second_type), nullptr);
  // They are actually different objects, but have the same name and span, so
  // it's OK.
  EXPECT_EQ(first_type->ToString(), second_type->ToString());
}

TEST_F(ParserTest, GenericTypeParametersDifferentTypes) {
  constexpr std::string_view kProgram =
      "fn parametric<T: type, S: type>(a: T, b: S) -> u32;";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser p{"test", &s, true};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  auto params = f->params();
  EXPECT_EQ(params.size(), 2);
  TypeAnnotation* first_type = params[0]->type_annotation();
  EXPECT_NE(dynamic_cast<TypeVariableTypeAnnotation*>(first_type), nullptr);
  TypeAnnotation* second_type = params[1]->type_annotation();
  EXPECT_NE(dynamic_cast<TypeVariableTypeAnnotation*>(second_type), nullptr);
  EXPECT_NE(first_type->ToString(), second_type->ToString());
}

TEST_F(ParserTest, GenericTypeArray) {
  constexpr std::string_view kProgram =
      "fn parametric<T: type, N: u32>() -> T[N];";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser p{"test", &s, true};
  Bindings bindings;
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           p.ParseFunction(Pos(), /*is_public=*/false,
                                           /*bindings=*/bindings));

  const TypeAnnotation* return_type = f->return_type();
  const ArrayTypeAnnotation* array_type =
      dynamic_cast<const ArrayTypeAnnotation*>(return_type);
  EXPECT_NE(array_type, nullptr);
  const TypeVariableTypeAnnotation* element_type =
      dynamic_cast<const TypeVariableTypeAnnotation*>(
          array_type->element_type());
  EXPECT_NE(element_type, nullptr);
  const NameRef* name_ref = element_type->type_variable();
  EXPECT_EQ(name_ref->identifier(), "T");
}

TEST_F(ParserTest, ReadStubFile) {
  const std::string path = "xls/dslx/frontend/builtin_stubs.x";
  XLS_ASSERT_OK_AND_ASSIGN(std::string text,
                           GetFileContents(GetXlsRunfilePath(path).value()));
  Fileno fileno = file_table_.GetOrCreate(path);
  Scanner s{file_table_, fileno, text};
  Parser parser{"test", &s, true};
  XLS_EXPECT_OK(parser.ParseModule());
}

TEST_F(ParserTest, DepthOutOfRange) {
  constexpr std::string_view kProgram = (R"(#![feature(channel_attributes)]

proc AProc {
    config() {
        let (_, _) = #[channel(depth=11111111111111111111)] chan<u32>("foo");
    }
    init {}
    next(_: ()) {}
})");

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule().status(),
              IsPosError("ParseError",
                         HasSubstr("Could not convert value to int64_t")));
}

TEST_F(ParserTest, DerivedValueOutOfRange) {
  constexpr std::string_view kProgram = (R"(
  #[derive(value=11111111111111111111)]
)");

  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(parser.ParseModule().status(),
              IsPosError("ParseError",
                         HasSubstr("Could not convert value to int64_t")));
}

TEST_F(ParserTest, BasicChannelAttributeUsage) {
  RoundTrip(R"(#![feature(channel_attributes)]

proc AProc {
    a: chan<u32> out;
    b: chan<u32> in;
    config() {
        let (a, b) =
        #[channel(depth=1, bypass=true, register_push_outputs=true, register_pop_outputs=true, input_flop_kind=flop, output_flop_kind=zero_latency)]
        chan<u32>("foo");
    }
    init {}
    next(_: ()) {}
})");

  RoundTrip(R"(#![feature(channel_attributes)]

proc AProc {
    a: chan<u32> out;
    b: chan<u32> in;
    config() {
        let (a, b) =
        #[channel(depth=1, bypass=true, register_push_outputs=true, register_pop_outputs=true, input_flop_kind=flop)]
        chan<u32>("foo");
    }
    init {}
    next(_: ()) {}
})");

  RoundTrip(R"(#![feature(channel_attributes)]

proc AProc {
    a: chan<u32> out;
    b: chan<u32> in;
    config() {
        let (a, b) =
        #[channel(depth=1, bypass=true, register_push_outputs=true, register_pop_outputs=true)]
        chan<u32>("foo");
    }
    init {}
    next(_: ()) {}
})");

  RoundTrip(R"(#![feature(channel_attributes)]

proc AProc {
    a: chan<u32> out;
    b: chan<u32> in;
    config() {
        let (a, b) =
        #[channel(depth=0)]
        chan<u32>("foo");
    }
    init {}
    next(_: ()) {}
})");
}

TEST_F(ParserTest, ChannelAttributeFifoWrapper) {
  RoundTrip(R"(#![feature(channel_attributes)]

proc AProc {
    a: chan<u32> out;
    b: chan<u32> in;
    config() {
        let (a, b) =
        #[channel(depth=1, bypass=false, register_push_outputs=false, register_pop_outputs=false, fifo_wrapper=custom_fifo)]
        chan<u32>("foo");
    }
    init {}
    next(_: ()) {}
})");
}

TEST_F(ParserTest, CannotUseOldDepthSyntaxWithChannelAttributes) {
  constexpr std::string_view kProgram = (R"(#![feature(channel_attributes)]

proc AProc {
    a: chan<u32> out;
    b: chan<u32> in;
    config() {
        let (a, b) = chan<u32, u32:0>("foo");
    }
    init {}
    next(_: ()) {}
})");
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(
      parser.ParseModule().status(),
      IsPosError(
          "ParseError",
          HasSubstr("Cannot specify fifo depth when new-style channel "
                    "attributes are enabled, please use the new syntax.")));
}

TEST_F(ParserTest, CannotSpecifyParametricsForNumber) {
  constexpr std::string_view kProgram = "fn f(x:u2) { 0<> }";
  Scanner s{file_table_, Fileno(0), std::string(kProgram)};
  Parser parser{"test", &s};
  EXPECT_THAT(
      parser.ParseModule().status(),
      IsPosError("ParseError", "Cannot specify parametrics for a number."));
}

TEST_F(ParserTest, ChannelStrictnessAttribute) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]

proc p {
    #[channel_strictness("runtime_ordered")]
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        ()
    }
    next(tok: token) {
        tok
    }
})";
  std::unique_ptr<Module> module = RoundTrip(kProgram);
  ASSERT_NE(module, nullptr);
  ModuleMember* member = module->FindMemberWithName("p").value();
  Proc* p = std::get<Proc*>(*member);
  ASSERT_EQ(p->members().size(), 1);
  ProcMember* pm = p->members()[0];
  EXPECT_TRUE(pm->strictness().has_value());
  EXPECT_EQ(*pm->strictness(), ChannelStrictness::kRuntimeOrdered);
}

TEST_F(ParserTest, ChannelFlowControlAttribute) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]

proc p {
    #[channel_flow_control("valid_data")]
    c: chan<u32> in;
    config(c: chan<u32> in) {
        (c,)
    }
    init {
        ()
    }
    next(tok: token) {
        tok
    }
})";
  std::unique_ptr<Module> module = RoundTrip(kProgram);
  ASSERT_NE(module, nullptr);
  ModuleMember* member = module->FindMemberWithName("p").value();
  Proc* p = std::get<Proc*>(*member);
  ASSERT_EQ(p->members().size(), 1);
  ProcMember* pm = p->members()[0];
  EXPECT_TRUE(pm->flow_control().has_value());
  EXPECT_EQ(*pm->flow_control(), FlowControl::kValidData);
}

TEST_F(ParserTest, ChannelStrictnessDefinedTwice) {
  constexpr std::string_view kProgram = R"(
#![feature(channel_attributes)]
proc p {
  #[channel_strictness("runtime_ordered")]
  #[channel_strictness("runtime_ordered")]
  c: chan<u32> in;
  config() { (c,) }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(
      Parse(kProgram),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("`channel_strictness` attribute defined multiple times")));
}

TEST_F(ParserTest, ChannelFlowControlDefinedTwice) {
  constexpr std::string_view kProgram = R"(
#![feature(channel_attributes)]
proc p {
  #[channel_flow_control("valid_data")]
  #[channel_flow_control("ready_valid")]
  c: chan<u32> in;
  config() { (c,) }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(
      Parse(kProgram),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr(
                   "`channel_flow_control` attribute defined multiple times")));
}

TEST_F(ParserTest, ChannelStrictnessAttributeMissingFeature) {
  constexpr std::string_view kProgram = R"(
proc p {
  #[channel_strictness("runtime_ordered")]
  c: chan<u32> in;
  config() { (c,) }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("syntax is not enabled for this module")));
}

TEST_F(ParserTest, ChannelStrictnessInvalidValue) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]
proc p {
  #[channel_strictness("invalid_value")]
  c: chan<u32> in;
  config() { (c,) }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid strictness: `invalid_value`")));
}

TEST_F(ParserTest, ChannelFlowControlInvalidValue) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]
proc p {
  #[channel_flow_control("invalid_value")]
  c: chan<u32> in;
  config() { (c,) }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid flow control: `invalid_value`")));
}

TEST_F(ParserTest, ChannelStrictnessOnTypeAlias) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]
proc p {
  #[channel_strictness("runtime_ordered")]
  type MyType = u32;
  config() { () }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Attribute not supported on type alias")));
}

TEST_F(ParserTest, StrictnessInChannelAttribute) {
  constexpr std::string_view kProgram = R"(#![feature(channel_attributes)]
proc p {
  c: chan<u32> in;
  config() {
    let (c, ch) = chan<u32>("ch");
    let c = #[channel(strictness="arbitrary")] c;
    (c,)
  }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(
      Parse(kProgram),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("must be specified via `#[channel_strictness(...)]`")));
}

TEST_F(ParserTest, ConflictingFunctionAttributes) {
  EXPECT_THAT(Parse(R"(#[test] #[fuzz_test] fn f() {})"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[test] and #[fuzz_test] cannot be combined "
                                 "on the same function.")));

  EXPECT_THAT(Parse(R"(#[test] #[quickcheck] fn f() {})"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[test] and #[quickcheck] cannot be combined "
                                 "on the same function.")));

  EXPECT_THAT(Parse(R"(#[fuzz_test] #[quickcheck] fn f() {})"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[fuzz_test] and #[quickcheck] cannot be "
                                 "combined on the same function.")));

  EXPECT_THAT(Parse(R"(#[test] #[fuzz_test] #[quickcheck] fn f() {})"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[test], #[fuzz_test], and #[quickcheck] "
                                 "cannot be combined on the same function.")));
}

TEST_F(ParserTest, FuzzTestAttributeSuccess) {
  constexpr std::string_view kProgram = R"(
#[fuzz_test]
fn f(x: u32) -> u32 {
  x
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  ModuleMember* member = module->FindMemberWithName("f").value();
  FuzzTestFunction* ftf = std::get<FuzzTestFunction*>(*member);
  EXPECT_FALSE(ftf->domains().has_value());
  Function* f = &ftf->fn();
  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kFuzzTest);
}

TEST_F(ParserTest, FuzzTestAttributeWithOtherAttributesSuccess) {
  constexpr std::string_view kProgram = R"(
#[extern_verilog("my_module")]
#[fuzz_test]
fn f(x: u32) -> u32 {
  x
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  ModuleMember* member = module->FindMemberWithName("f").value();
  FuzzTestFunction* ftf = std::get<FuzzTestFunction*>(*member);
  EXPECT_FALSE(ftf->domains().has_value());
  Function* f = &ftf->fn();
  ASSERT_EQ(f->attributes().size(), 2);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(),
            AttributeKind::kExternVerilog);
  EXPECT_EQ(f->attributes()[1]->attribute_kind(), AttributeKind::kFuzzTest);
}

TEST_F(ParserTest, FuzzTestAttributeOnProcFailure) {
  constexpr std::string_view kProgram = R"(
#[fuzz_test]
proc p {
  config() { () }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[fuzz_test] is only valid on a function.")));
}

TEST_F(ParserTest, FuzzTestAttributeOnStructFailure) {
  constexpr std::string_view kProgram = R"(
#[fuzz_test]
struct S {
  x: u32,
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[fuzz_test] is only valid on a function.")));
}

TEST_F(ParserTest, FuzzTestAttributeSingleArg) {
  const char* kProgram = R"(
#[fuzz_test(domains=`u32:0..1`)]
fn f(x: u32) {}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(ftf->domains().has_value());
  {
    const XlsTuple* tuple =
        dynamic_cast<const XlsTuple*>(ftf->domains().value());
    ASSERT_NE(tuple, nullptr);
    ASSERT_EQ(tuple->members().size(), 1);
    ASSERT_EQ(tuple->members()[0]->ToString(), "u32:0..1");
    const Range* range = dynamic_cast<const Range*>(tuple->members()[0]);
    ASSERT_NE(range, nullptr);
    const Number* start = dynamic_cast<const Number*>(range->start());
    ASSERT_NE(start, nullptr);
    EXPECT_EQ(start->ToString(), "u32:0");
    const Number* stop = dynamic_cast<const Number*>(range->end());
    ASSERT_NE(stop, nullptr);
    EXPECT_EQ(stop->ToString(), "1");
  }
  Function* f = &ftf->fn();
  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kFuzzTest);
  ASSERT_EQ(f->attributes()[0]->args().size(), 1);
  auto arg = std::get<AttributeData::StringKeyValueArgument>(
      f->attributes()[0]->args()[0]);
  EXPECT_EQ(arg.first, "domains");
  EXPECT_EQ(arg.second, "u32:0..1");
  EXPECT_EQ(f->attributes()[0]->ToString(),
            "#[fuzz_test(domains = `u32:0..1`)]");
}

TEST_F(ParserTest, FuzzTestAttributeComplexArgs) {
  const char* kProgram = R"(
enum Op : u32 { Add = 0, Sub = 1 }
#[fuzz_test(domains=`[u32:0, u32:10], [Op::Add, Op::Sub]`)]
fn f(x: u32, op: Op) {}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  Function* f = &ftf->fn();
  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kFuzzTest);
  ASSERT_EQ(f->attributes()[0]->args().size(), 1);
  auto arg = std::get<AttributeData::StringKeyValueArgument>(
      f->attributes()[0]->args()[0]);
  EXPECT_EQ(arg.first, "domains");
  EXPECT_EQ(arg.second, "[u32:0, u32:10], [Op::Add, Op::Sub]");

  ASSERT_TRUE(ftf->domains().has_value());
  {
    const Expr* domains_expr = ftf->domains().value();
    const XlsTuple* tuple = dynamic_cast<const XlsTuple*>(domains_expr);
    ASSERT_NE(tuple, nullptr);
    ASSERT_EQ(tuple->members().size(), 2);

    // First member is an Array: [u32:0, u32:10]
    const Array* array1 = dynamic_cast<const Array*>(tuple->members()[0]);
    ASSERT_NE(array1, nullptr);
    ASSERT_EQ(array1->members().size(), 2);
    ASSERT_FALSE(array1->in_parens());
    EXPECT_EQ(array1->members()[0]->ToString(), "u32:0");
    EXPECT_EQ(array1->members()[1]->ToString(), "u32:10");

    // Second member is an Array: [Op::Add, Op::Sub]
    const Array* array2 = dynamic_cast<const Array*>(tuple->members()[1]);
    ASSERT_NE(array2, nullptr);
    ASSERT_FALSE(array2->in_parens());
    ASSERT_EQ(array2->members().size(), 2);
    const ColonRef* cref1 = dynamic_cast<const ColonRef*>(array2->members()[0]);
    ASSERT_NE(cref1, nullptr);
    EXPECT_EQ(cref1->attr(), "Add");

    const ColonRef* cref2 = dynamic_cast<const ColonRef*>(array2->members()[1]);
    ASSERT_NE(cref2, nullptr);
    EXPECT_EQ(cref2->attr(), "Sub");
  }
}

TEST_F(ParserTest, FuzzTestAttributeStructDomain) {
  const char* kProgram = R"(
struct MyStruct { x: u32 }
#[fuzz_test(domains=`MyStruct { x: u32:0..10 }`)]
fn f(s: MyStruct) {}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(ftf->domains().has_value());
  const Expr* domains_expr = ftf->domains().value();
  const XlsTuple* tuple = dynamic_cast<const XlsTuple*>(domains_expr);
  ASSERT_NE(tuple, nullptr);
  ASSERT_EQ(tuple->members().size(), 1);

  const StructInstance* struct_inst =
      dynamic_cast<const StructInstance*>(tuple->members()[0]);
  ASSERT_NE(struct_inst, nullptr);
}

TEST_F(ParserTest, FuzzTestAttributeStructDomainConst) {
  const char* kProgram = R"(
struct MyStruct { x: u32 }
const DOMAINS = MyStruct { x: u32:0..10 };
#[fuzz_test(domains=`DOMAINS`)]
fn f(s: MyStruct) {}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(ftf->domains().has_value());
  const Expr* domains_expr = ftf->domains().value();
  const XlsTuple* tuple = dynamic_cast<const XlsTuple*>(domains_expr);
  ASSERT_NE(tuple, nullptr);
  ASSERT_EQ(tuple->members().size(), 1);

  const NameRef* name_ref = dynamic_cast<const NameRef*>(tuple->members()[0]);
  ASSERT_NE(name_ref, nullptr);
}

TEST_F(ParserTest, FuzzTestAttributeNestedStructDomain) {
  const char* kProgram = R"(
struct Inner { y: u32 }
struct Outer { x: Inner }
#[fuzz_test(domains=`Outer { x: Inner { y: u32:0..10 } }`)]
fn f(s: Outer) {}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(ftf->domains().has_value());
  const Expr* domains_expr = ftf->domains().value();
  const XlsTuple* tuple = dynamic_cast<const XlsTuple*>(domains_expr);
  ASSERT_NE(tuple, nullptr);
  ASSERT_EQ(tuple->members().size(), 1);

  const StructInstance* struct_inst =
      dynamic_cast<const StructInstance*>(tuple->members()[0]);
  ASSERT_NE(struct_inst, nullptr);
}

TEST_F(ParserTest, FuzzTestAttributeArbitraryNestedStructDomain) {
  const char* kProgram = R"(
struct Inner { y: u32 }
struct Outer { x: Inner }
#[fuzz_test(domains=`Outer { x: () }`)]
fn f(s: Outer) {}
)";
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module, Parse(kProgram));
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(ftf->domains().has_value());
  const Expr* domains_expr = ftf->domains().value();
  const XlsTuple* tuple = dynamic_cast<const XlsTuple*>(domains_expr);
  ASSERT_NE(tuple, nullptr);
  ASSERT_EQ(tuple->members().size(), 1);

  const StructInstance* struct_inst =
      dynamic_cast<const StructInstance*>(tuple->members()[0]);
  ASSERT_NE(struct_inst, nullptr);
}

TEST_F(ParserTest, FuzzTestAttributeInvalidNoDomains) {
  const char* kProgram = R"(
#[fuzz_test(`u32:0..1`)]
fn f(x: u32) {}
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected attribute argument.")));
}

TEST_F(ParserTest, FuzzTestAttributeInvalidNoList) {
  const char* kProgram = R"(
#[fuzz_test()]
fn f(x: u32) {}
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected attribute argument.")));
}

TEST_F(ParserTest, FuzzTestAttributeInvalidInteger) {
  const char* kProgram = R"(
#[fuzz_test(domains=1)]
fn f(x: u32) {}
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("that is a backtick-quoted DSLX string")));
}

TEST_F(ParserTest, FuzzTestInvalidArgInvalidInteger) {
  const char* kProgram = R"(
#[fuzz_test(foo=1)]
fn f(x: u32) {}
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("that is a backtick-quoted DSLX string")));
}

TEST_F(ParserTest, FuzzTestAttributeNoDomainInteger) {
  const char* kProgram = R"(
#[fuzz_test(1)]
fn f(x: u32) {}
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected attribute argument")));
}

TEST_F(ParserTest, FuzzTestAttributeInvalidArgName) {
  const char* kProgram = R"(
#[fuzz_test(foo=`u32:0..1`)]
fn f(x: u32) {}
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("that is a backtick-quoted DSLX string")));
}

TEST_F(ParserTest, FuzzTestEmptyTupleDomain) {
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(R"(
#[fuzz_test(domains=`()`)]
fn f(x: u8) {}
)");
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * f,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(f->domains().has_value());
  Expr* domains_expr = *f->domains();
  ASSERT_EQ(domains_expr->kind(), AstNodeKind::kXlsTuple);
  XlsTuple* domains_tuple = dynamic_cast<XlsTuple*>(domains_expr);
  EXPECT_EQ(domains_tuple->members().size(), 1);
  Expr* first_member = domains_tuple->members()[0];
  EXPECT_EQ(first_member->kind(), AstNodeKind::kXlsTuple);
  XlsTuple* first_member_tuple = dynamic_cast<XlsTuple*>(first_member);
  EXPECT_TRUE(first_member_tuple->members().empty());
}

TEST_F(ParserTest, FuzzTestEmptyTupleDomainList) {
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(R"(
#[fuzz_test(domains=`u32:0..1, ()`)]
fn f(x: u32, y: u8) {}
)");
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * f,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(f->domains().has_value());
  Expr* domains_expr = *f->domains();
  ASSERT_EQ(domains_expr->kind(), AstNodeKind::kXlsTuple);
  XlsTuple* domains_tuple = dynamic_cast<XlsTuple*>(domains_expr);
  EXPECT_EQ(domains_tuple->members().size(), 2);

  Expr* first_member = domains_tuple->members()[0];
  EXPECT_EQ(first_member->kind(), AstNodeKind::kRange);

  Expr* second_member = domains_tuple->members()[1];
  EXPECT_EQ(second_member->kind(), AstNodeKind::kXlsTuple);
  XlsTuple* second_member_tuple = dynamic_cast<XlsTuple*>(second_member);
  EXPECT_TRUE(second_member_tuple->members().empty());
}

TEST_F(ParserTest, FuzzDomainAttribute) {
  std::string_view program = R"(
#[fuzz_domain("MyDomain")]
struct MyStruct {
    x: u32,
}
)";
  auto module = ExpectParsesSuccessfully(program);
  ASSERT_NE(module, nullptr);

  // Verify MyStruct exists.
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * my_struct,
                           module->GetMemberOrError<StructDef>("MyStruct"));
  EXPECT_FALSE(my_struct->is_domain_struct());

  // Verify MyDomain exists and is linked.
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * my_domain,
                           module->GetMemberOrError<StructDef>("MyDomain"));
  EXPECT_TRUE(my_domain->is_domain_struct());
  EXPECT_EQ(my_domain->name_def()->definer(), my_struct);
}

TEST_F(ParserTest, FuzzDomainAttributeParametricError) {
  std::string_view program = R"(
#[fuzz_domain("MyDomain")]
struct MyStruct<N: u32> {
    x: uN[N],
}
)";
  EXPECT_THAT(Parse(program).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("fuzz_domain attribute is not supported on "
                                 "parametric structs.")));
}

TEST_F(ParserTest, FuzzDomainAttributeParametricWithDefaultsError) {
  std::string_view program = R"(
#[fuzz_domain("MyDomain")]
struct MyStruct<N: u32={u32:32}> {
    x: uN[N],
}
)";
  EXPECT_THAT(Parse(program).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("fuzz_domain attribute is not supported on "
                                 "parametric structs.")));
}

TEST_F(ParserTest, FuzzDomainAttributeImported) {
  std::string_view program = R"(
import imported;
#[fuzz_domain("MyDomain")]
struct MyStruct {
    inner: imported::Inner,
}
)";
  auto module = ExpectParsesSuccessfully(program);
  ASSERT_NE(module, nullptr);

  // Verify MyStruct exists.
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * my_struct,
                           module->GetMemberOrError<StructDef>("MyStruct"));
  EXPECT_FALSE(my_struct->is_domain_struct());

  // Verify MyDomain exists and is linked.
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * my_domain,
                           module->GetMemberOrError<StructDef>("MyDomain"));
  EXPECT_TRUE(my_domain->is_domain_struct());
  EXPECT_EQ(my_domain->name_def()->definer(), my_struct);
}

TEST_F(ParserTest, LambdaInUserFn) {
  RoundTrip(R"(fn foo(f: fn(u32) -> u32, x: u32) -> u32 {
    f(x)
})");
}

TEST_F(ParserTest, LambdaInUserFnNoParams) {
  RoundTrip(R"(fn foo(f: fn() -> u32, x: u32) -> u32 {
    f(x)
})");
}

TEST_F(ParserTest, LambdaInUserFnNoReturn) {
  RoundTrip(R"(fn foo(f: fn(u32) -> (), x: u32) -> u32 {
    f(x)
})");
}

TEST_F(ParserTest, LambdaInUserFnNoReturnImplicit) {
  RoundTrip(R"(fn foo(f: fn(u32), x: u32) -> u32 {
    f(x)
})");
}

TEST_F(ParserTest, LambdaInUserFnWithTypeAndParameterName) {
  EXPECT_THAT(Parse(R"(fn foo(f: fn(u32: y), x: u32) -> u32 {
    f(x)
})",
                    /*parse_fn_stubs=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must only contain types")));
}

TEST_F(ParserTest, LambdaInUserFnWithParameterName) {
  EXPECT_THAT(Parse(R"(fn foo(f: fn(y: u32), x: u32) -> u32 {
    f(x)
})",
                    /*parse_fn_stubs=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must only contain types")));
}

TEST_F(ParserTest, LambdaInUserFnWithMalformedSignature) {
  EXPECT_THAT(Parse("fn foo(f: fn(u32, y:u32), x:u32) -> u32 { 0 }",
                    /*parse_fn_stubs=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must only contain types")));
}

TEST_F(ParserTest, TabulateAttributeSuccess) {
  constexpr std::string_view kProgram = R"(#[tabulate]
pub fn f(x: u4) -> u4 {
    x
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kTabulate);
  EXPECT_TRUE(f->attributes()[0]->args().empty());
  EXPECT_FALSE(f->tabulate_domains().has_value());
  EXPECT_EQ(f->ToString(), kProgram);
}

TEST_F(ParserTest, TabulateAttributeSingleArg) {
  constexpr std::string_view kProgram = R"(#[tabulate(domains = `u32:0..4`)]
pub fn f(x: u32) -> u32 {
    x
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* tuple = *f->tabulate_domains();
  EXPECT_EQ(tuple->parent(), nullptr);
  ASSERT_EQ(tuple->members().size(), 1);
  EXPECT_EQ(tuple->members()[0]->ToString(), "u32:0..4");
  const Range* range = dynamic_cast<const Range*>(tuple->members()[0]);
  ASSERT_NE(range, nullptr);
  EXPECT_EQ(range->start()->ToString(), "u32:0");
  EXPECT_EQ(range->end()->ToString(), "4");

  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kTabulate);
  ASSERT_EQ(f->attributes()[0]->args().size(), 1);
  auto arg = std::get<AttributeData::StringKeyValueArgument>(
      f->attributes()[0]->args()[0]);
  EXPECT_EQ(arg.first, "domains");
  EXPECT_EQ(arg.second, "u32:0..4");
  EXPECT_TRUE(arg.is_backticked);
  EXPECT_EQ(f->ToString(), kProgram);
}

TEST_F(ParserTest, TabulateAttributeComplexArgs) {
  constexpr std::string_view kProgram = R"(
enum Op : u32 { Add = 0, Sub = 1 }
#[tabulate(domains=`[u32:0, u32:10], [Op::Add, Op::Sub]`)]
fn f(x: u32, op: Op) -> u32 { x }
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kTabulate);
  ASSERT_EQ(f->attributes()[0]->args().size(), 1);
  auto arg = std::get<AttributeData::StringKeyValueArgument>(
      f->attributes()[0]->args()[0]);
  EXPECT_EQ(arg.first, "domains");
  EXPECT_EQ(arg.second, "[u32:0, u32:10], [Op::Add, Op::Sub]");

  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* tuple = *f->tabulate_domains();
  ASSERT_EQ(tuple->members().size(), 2);

  const Array* array1 = dynamic_cast<const Array*>(tuple->members()[0]);
  ASSERT_NE(array1, nullptr);
  EXPECT_FALSE(array1->in_parens());
  ASSERT_EQ(array1->members().size(), 2);
  EXPECT_EQ(array1->members()[0]->ToString(), "u32:0");
  EXPECT_EQ(array1->members()[1]->ToString(), "u32:10");

  const Array* array2 = dynamic_cast<const Array*>(tuple->members()[1]);
  ASSERT_NE(array2, nullptr);
  EXPECT_FALSE(array2->in_parens());
  ASSERT_EQ(array2->members().size(), 2);
  const ColonRef* cref1 = dynamic_cast<const ColonRef*>(array2->members()[0]);
  ASSERT_NE(cref1, nullptr);
  EXPECT_EQ(cref1->attr(), "Add");
  const ColonRef* cref2 = dynamic_cast<const ColonRef*>(array2->members()[1]);
  ASSERT_NE(cref2, nullptr);
  EXPECT_EQ(cref2->attr(), "Sub");
}

TEST_F(ParserTest, TabulateAttributeStructDomain) {
  constexpr std::string_view kProgram = R"(
struct MyStruct { x: u32, y: u8 }
#[tabulate(domains=`MyStruct { x: u32:0..10 }`)]
fn f(s: MyStruct) -> u32 { s.x }
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* domains = *f->tabulate_domains();
  ASSERT_EQ(domains->members().size(), 1);
  const StructInstance* struct_inst =
      dynamic_cast<const StructInstance*>(domains->members()[0]);
  ASSERT_NE(struct_inst, nullptr);
  ASSERT_EQ(struct_inst->GetUnorderedMembers().size(), 1);
  EXPECT_EQ(struct_inst->GetUnorderedMembers()[0].first, "x");
  EXPECT_EQ(struct_inst->GetUnorderedMembers()[0].second->kind(),
            AstNodeKind::kRange);
}

TEST_F(ParserTest, TabulateAttributeConstDomains) {
  constexpr std::string_view kProgram = R"(
struct MyStruct { x: u32 }
const STRUCT_DOMAIN = MyStruct { x: u32:0..10 };
const SCALAR_DOMAIN = [u8:1, u8:2];
#[tabulate(domains=`STRUCT_DOMAIN, SCALAR_DOMAIN`)]
fn f(s: MyStruct, y: u8) -> u32 { s.x }
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(
      ConstantDef * struct_domain,
      module->GetMemberOrError<ConstantDef>("STRUCT_DOMAIN"));
  XLS_ASSERT_OK_AND_ASSIGN(
      ConstantDef * scalar_domain,
      module->GetMemberOrError<ConstantDef>("SCALAR_DOMAIN"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* domains = *f->tabulate_domains();
  ASSERT_EQ(domains->members().size(), 2);

  const NameRef* ref0 = dynamic_cast<const NameRef*>(domains->members()[0]);
  ASSERT_NE(ref0, nullptr);
  EXPECT_EQ(ref0->identifier(), "STRUCT_DOMAIN");
  EXPECT_EQ(ref0->GetDefiner(), struct_domain);

  const NameRef* ref1 = dynamic_cast<const NameRef*>(domains->members()[1]);
  ASSERT_NE(ref1, nullptr);
  EXPECT_EQ(ref1->identifier(), "SCALAR_DOMAIN");
  EXPECT_EQ(ref1->GetDefiner(), scalar_domain);
}

TEST_F(ParserTest, TabulateAttributeNestedStructDomain) {
  constexpr std::string_view kProgram = R"(
struct Inner { y: u32 }
struct Outer { x: Inner }
#[tabulate(domains=`Outer { x: Inner { y: u32:0..10 } }`)]
fn f(s: Outer) -> u32 { s.x.y }
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* domains = *f->tabulate_domains();
  ASSERT_EQ(domains->members().size(), 1);

  const StructInstance* outer =
      dynamic_cast<const StructInstance*>(domains->members()[0]);
  ASSERT_NE(outer, nullptr);
  ASSERT_EQ(outer->GetUnorderedMembers().size(), 1);
  EXPECT_EQ(outer->GetUnorderedMembers()[0].first, "x");

  const StructInstance* inner = dynamic_cast<const StructInstance*>(
      outer->GetUnorderedMembers()[0].second);
  ASSERT_NE(inner, nullptr);
  ASSERT_EQ(inner->GetUnorderedMembers().size(), 1);
  EXPECT_EQ(inner->GetUnorderedMembers()[0].first, "y");
  EXPECT_EQ(inner->GetUnorderedMembers()[0].second->kind(),
            AstNodeKind::kRange);
}

TEST_F(ParserTest, TabulateAttributeArbitraryNestedStructDomain) {
  constexpr std::string_view kProgram = R"(
struct Inner { y: u32 }
struct Outer { x: Inner }
#[tabulate(domains=`Outer { x: () }`)]
fn f(s: Outer) -> u32 { s.x.y }
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* domains = *f->tabulate_domains();
  ASSERT_EQ(domains->members().size(), 1);

  const StructInstance* outer =
      dynamic_cast<const StructInstance*>(domains->members()[0]);
  ASSERT_NE(outer, nullptr);
  ASSERT_EQ(outer->GetUnorderedMembers().size(), 1);
  EXPECT_EQ(outer->GetUnorderedMembers()[0].first, "x");
  const XlsTuple* inner_tuple =
      dynamic_cast<const XlsTuple*>(outer->GetUnorderedMembers()[0].second);
  ASSERT_NE(inner_tuple, nullptr);
  EXPECT_TRUE(inner_tuple->members().empty());
}

TEST_F(ParserTest, TabulateEmptyTupleDomain) {
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(R"(
#[tabulate(domains=`()`)]
fn f(x: u8) -> u8 { x }
)");
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* domains_tuple = *f->tabulate_domains();
  ASSERT_EQ(domains_tuple->members().size(), 1);
  const XlsTuple* first_member_tuple =
      dynamic_cast<const XlsTuple*>(domains_tuple->members()[0]);
  ASSERT_NE(first_member_tuple, nullptr);
  EXPECT_TRUE(first_member_tuple->members().empty());
}

TEST_F(ParserTest, TabulateEmptyTupleDomainList) {
  constexpr std::string_view kProgram =
      R"(#[tabulate(domains = `u32:0..4, [true, false], ()`)]
pub fn f(x: u32, flag: bool, y: u2) -> u32 {
    if flag { x } else { y as u32 }
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_EQ(f->attributes().size(), 1);
  EXPECT_EQ(f->attributes()[0]->attribute_kind(), AttributeKind::kTabulate);
  ASSERT_TRUE(f->tabulate_domains().has_value());
  const XlsTuple* domains = *f->tabulate_domains();
  ASSERT_EQ(domains->members().size(), 3);
  EXPECT_EQ(domains->members()[0]->kind(), AstNodeKind::kRange);
  EXPECT_EQ(domains->members()[1]->kind(), AstNodeKind::kArray);
  const XlsTuple* third_member =
      dynamic_cast<const XlsTuple*>(domains->members()[2]);
  ASSERT_NE(third_member, nullptr);
  EXPECT_TRUE(third_member->members().empty());
  EXPECT_EQ(f->ToString(), kProgram);
}

TEST_F(ParserTest, TabulateAndFuzzTestWithDifferentDomains) {
  constexpr std::string_view kProgram = R"(
enum Op : u2 { Add = 0, Sub = 1 }
struct Pair { a: u32, b: u32 }
const TAB_OPS = [Op::Add];

#[fuzz_test(domains=`Pair { a: u32:0..100, b: () }, [Op::Add, Op::Sub]`)]
#[tabulate(domains=`Pair { a: u32:0..4, b: [u32:1, u32:2] }, TAB_OPS`)]
fn f(p: Pair, op: Op) -> u32 { p.a }

#[tabulate(domains=`[u32:1, u32:2], ()`)]
#[fuzz_test(domains=`u32:0..1000, [true]`)]
fn g(x: u32, flag: bool) -> u32 { x }
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);

  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf_f,
                           module->GetMemberOrError<FuzzTestFunction>("f"));
  ASSERT_TRUE(ftf_f->domains().has_value());
  Function& f = ftf_f->fn();
  ASSERT_TRUE(f.tabulate_domains().has_value());
  EXPECT_NE(*f.tabulate_domains(), *ftf_f->domains());
  EXPECT_EQ((*f.tabulate_domains())->parent(), nullptr);

  const XlsTuple* f_fuzz_domains = *ftf_f->domains();
  ASSERT_EQ(f_fuzz_domains->members().size(), 2);
  const auto* f_fuzz_struct =
      dynamic_cast<const StructInstance*>(f_fuzz_domains->members()[0]);
  ASSERT_NE(f_fuzz_struct, nullptr);
  ASSERT_EQ(f_fuzz_struct->GetUnorderedMembers().size(), 2);
  EXPECT_EQ(f_fuzz_struct->GetUnorderedMembers()[0].first, "a");
  EXPECT_EQ(f_fuzz_struct->GetUnorderedMembers()[0].second->ToString(),
            "u32:0..100");
  EXPECT_EQ(f_fuzz_struct->GetUnorderedMembers()[1].first, "b");
  EXPECT_EQ(f_fuzz_struct->GetUnorderedMembers()[1].second->kind(),
            AstNodeKind::kXlsTuple);
  EXPECT_EQ(f_fuzz_domains->members()[1]->kind(), AstNodeKind::kArray);

  const XlsTuple* f_tab_domains = *f.tabulate_domains();
  ASSERT_EQ(f_tab_domains->members().size(), 2);
  const auto* f_tab_struct =
      dynamic_cast<const StructInstance*>(f_tab_domains->members()[0]);
  ASSERT_NE(f_tab_struct, nullptr);
  ASSERT_EQ(f_tab_struct->GetUnorderedMembers().size(), 2);
  EXPECT_EQ(f_tab_struct->GetUnorderedMembers()[0].first, "a");
  EXPECT_EQ(f_tab_struct->GetUnorderedMembers()[0].second->ToString(),
            "u32:0..4");
  EXPECT_EQ(f_tab_struct->GetUnorderedMembers()[1].first, "b");
  EXPECT_EQ(f_tab_struct->GetUnorderedMembers()[1].second->kind(),
            AstNodeKind::kArray);
  const auto* f_tab_op_ref =
      dynamic_cast<const NameRef*>(f_tab_domains->members()[1]);
  ASSERT_NE(f_tab_op_ref, nullptr);
  EXPECT_EQ(f_tab_op_ref->identifier(), "TAB_OPS");

  ASSERT_EQ(f.attributes().size(), 2);
  EXPECT_EQ(f.attributes()[0]->attribute_kind(), AttributeKind::kFuzzTest);
  EXPECT_EQ(f.attributes()[1]->attribute_kind(), AttributeKind::kTabulate);

  XLS_ASSERT_OK_AND_ASSIGN(FuzzTestFunction * ftf_g,
                           module->GetMemberOrError<FuzzTestFunction>("g"));
  ASSERT_TRUE(ftf_g->domains().has_value());
  Function& g = ftf_g->fn();
  ASSERT_TRUE(g.tabulate_domains().has_value());
  EXPECT_NE(*g.tabulate_domains(), *ftf_g->domains());

  ASSERT_EQ((*ftf_g->domains())->members().size(), 2);
  EXPECT_EQ((*ftf_g->domains())->members()[0]->kind(), AstNodeKind::kRange);
  EXPECT_EQ((*ftf_g->domains())->members()[1]->kind(), AstNodeKind::kArray);

  ASSERT_EQ((*g.tabulate_domains())->members().size(), 2);
  EXPECT_EQ((*g.tabulate_domains())->members()[0]->kind(), AstNodeKind::kArray);
  const auto* g_tab_empty =
      dynamic_cast<const XlsTuple*>((*g.tabulate_domains())->members()[1]);
  ASSERT_NE(g_tab_empty, nullptr);
  EXPECT_TRUE(g_tab_empty->members().empty());

  ASSERT_EQ(g.attributes().size(), 2);
  EXPECT_EQ(g.attributes()[0]->attribute_kind(), AttributeKind::kTabulate);
  EXPECT_EQ(g.attributes()[1]->attribute_kind(), AttributeKind::kFuzzTest);
}

TEST_F(ParserTest, TabulateAttributeInvalidNoKeyFailure) {
  EXPECT_THAT(Parse(R"(#[tabulate(`u4:0..2`)] fn f(x: u4) -> u4 { x })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected attribute argument.")));
  EXPECT_THAT(Parse(R"(#[tabulate(1)] fn f(x: u4) -> u4 { x })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected attribute argument.")));
}

TEST_F(ParserTest, TabulateAttributeInvalidIntegerValueFailure) {
  EXPECT_THAT(
      Parse(R"(#[tabulate(domains = 1)] fn f(x: u4) -> u4 { x })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("The 'tabulate' attribute only accepts optional "
                         "'domains' (backtick-quoted DSLX string), "
                         "'row_md_fn' (identifier), and 'headers' (quoted "
                         "string) arguments.")));
}

TEST_F(ParserTest, TabulateAttributeUnexpectedArgFailure) {
  EXPECT_THAT(
      Parse(R"(#[tabulate(unknown_key = "foo")] fn f(x: u4) -> u4 { x })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("The 'tabulate' attribute only accepts optional "
                         "'domains' (backtick-quoted DSLX string), "
                         "'row_md_fn' (identifier), and 'headers' (quoted "
                         "string) arguments.")));
  EXPECT_THAT(
      Parse(R"(#[tabulate(foo = `u4:0..2`)] fn f(x: u4) -> u4 { x })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("The 'tabulate' attribute only accepts optional "
                         "'domains' (backtick-quoted DSLX string), "
                         "'row_md_fn' (identifier), and 'headers' (quoted "
                         "string) arguments.")));
}

TEST_F(ParserTest, TabulateAttributeOnProcFailure) {
  constexpr std::string_view kProgram = R"(
#[tabulate]
proc p {
  config() { () }
  init { () }
  next(tok: token) { tok }
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[tabulate] is only valid on a function.")));
}

TEST_F(ParserTest, TabulateAttributeNonBacktickStringFailure) {
  constexpr std::string_view kProgram = R"(
#[tabulate(domains = "u4:0..2")]
fn f(x: u4) -> u4 {
  x
})";
  EXPECT_THAT(
      Parse(kProgram),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("The 'tabulate' attribute only accepts optional "
                         "'domains' (backtick-quoted DSLX string), "
                         "'row_md_fn' (identifier), and 'headers' (quoted "
                         "string) arguments.")));
}

TEST_F(ParserTest, TabulateAttributeDuplicateDomainsFailure) {
  constexpr std::string_view kProgram = R"(
#[tabulate(domains = `u4:0..1`, domains = `u4:1..2`)]
fn f(x: u4) -> u4 {
  x
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Duplicate 'domains' argument in 'tabulate' "
                                 "attribute.")));
}

TEST_F(ParserTest, TabulateAttributeEmptyParensFailure) {
  constexpr std::string_view kProgram = R"(
#[tabulate()]
fn f(x: u4) -> u4 {
  x
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected attribute argument.")));
}

TEST_F(ParserTest, TabulateAttributeOnStructFailure) {
  constexpr std::string_view kProgram = R"(
#[tabulate]
struct S {
  x: u32,
})";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("#[tabulate] is only valid on a function.")));
}

TEST_F(ParserTest, TabulateAttributeWithRowMdFnSynthesizesArgsStructStub) {
  constexpr std::string_view kProgram = R"(#[tabulate(row_md_fn=row_md_for_add)]
pub fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn row_md_for_add(args: AddArgs, result: u3) {
    emit_cells!(args.a, args.b, result);
})";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);

  XLS_ASSERT_OK_AND_ASSIGN(Function * add_fn,
                           module->GetMemberOrError<Function>("add"));
  EXPECT_EQ(GetTabulateRowMdFn(*add_fn), "row_md_for_add");
  EXPECT_FALSE(GetTabulateHeaders(*add_fn).has_value());
  ASSERT_EQ(add_fn->attributes().size(), 1);
  auto arg = std::get<AttributeData::StringKeyValueArgument>(
      add_fn->attributes()[0]->args()[0]);
  EXPECT_EQ(arg.first, "row_md_fn");
  EXPECT_EQ(arg.second, "row_md_for_add");
  EXPECT_FALSE(arg.is_backticked);
  EXPECT_TRUE(arg.is_identifier);
  EXPECT_THAT(add_fn->ToString(),
              HasSubstr("#[tabulate(row_md_fn = row_md_for_add)]"));

  XLS_ASSERT_OK_AND_ASSIGN(StructDef * args_struct,
                           module->GetMemberOrError<StructDef>("AddArgs"));
  EXPECT_TRUE(args_struct->is_synthetic());
  EXPECT_FALSE(args_struct->is_domain_struct());
  EXPECT_TRUE(args_struct->is_public());
  EXPECT_TRUE(args_struct->members().empty());
}

TEST_F(ParserTest, TabulateAttributeSnakeCaseArgsStructName) {
  constexpr std::string_view kProgram = R"(
#[tabulate(row_md_fn=fmt_routing)]
fn gen_routing(src: u2, dest: u2) -> u3 {
    (src as u3) + (dest as u3)
}

fn fmt_routing(args: GenRoutingArgs, result: u3) {
    emit_cells!(args.src, args.dest, result);
}
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(
      StructDef * args_struct,
      module->GetMemberOrError<StructDef>("GenRoutingArgs"));
  EXPECT_TRUE(args_struct->is_synthetic());
  EXPECT_TRUE(args_struct->members().empty());
}

TEST_F(ParserTest, TabulateAttributeWithDomainsRowMdFnAndHeaders) {
  constexpr std::string_view kProgram = R"(
#[tabulate(headers="A | B | Sum", row_md_fn=fmt_add, domains=`u3:0..2, u3:0..2`)]
fn add(a: u3, b: u3) -> u3 {
    a + b
}

fn fmt_add(args: AddArgs, result: u3) {
    emit_fmt!("{} | {} | {}", args.a, args.b, result);
}
)";
  std::unique_ptr<Module> module = ExpectParsesSuccessfully(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * add_fn,
                           module->GetMemberOrError<Function>("add"));
  EXPECT_EQ(GetTabulateHeaders(*add_fn), "A | B | Sum");
  EXPECT_EQ(GetTabulateRowMdFn(*add_fn), "fmt_add");
  EXPECT_TRUE(add_fn->tabulate_domains().has_value());
}

TEST_F(ParserTest, TabulateAttributeArgsStructCollisionFailure) {
  constexpr std::string_view kProgram = R"(
struct AddArgs { x: u3 }
#[tabulate(row_md_fn=row_md_for_add)]
fn add(a: u3, b: u3) -> u3 { a + b }
)";
  EXPECT_THAT(Parse(kProgram),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("already contains a member named `AddArgs`")));
}

TEST_F(ParserTest, TabulateAttributeDuplicateRowMdFnFailure) {
  EXPECT_THAT(
      Parse(R"(#[tabulate(row_md_fn=a, row_md_fn=b)] fn f(x: u4) -> u4 { x })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Duplicate 'row_md_fn' argument in 'tabulate' "
                         "attribute.")));
}

TEST_F(ParserTest, TabulateAttributeDuplicateHeadersFailure) {
  EXPECT_THAT(
      Parse(
          R"(#[tabulate(headers="a|b", headers="c|d")] fn f(x: u4) -> u4 { x })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Duplicate 'headers' argument in 'tabulate' "
                         "attribute.")));
}

TEST_F(ParserTest, TabulateAttributeInvalidRowMdFnQuotedFailure) {
  EXPECT_THAT(
      Parse(R"(#[tabulate(row_md_fn="fmt_f")] fn f(x: u4) -> u4 { x })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("'row_md_fn' (identifier)")));
}

TEST_F(ParserTest, TabulateAttributeInvalidHeadersNotQuotedFailure) {
  EXPECT_THAT(Parse(R"(#[tabulate(headers=foo)] fn f(x: u4) -> u4 { x })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("'headers' (quoted string)")));
  EXPECT_THAT(Parse(R"(#[tabulate(headers=`a|b`)] fn f(x: u4) -> u4 { x })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("'headers' (quoted string)")));
}

TEST_F(ParserTest, EmitFmtAndEmitCellsMacros) {
  constexpr std::string_view kProgram = R"(fn f(a: u3, b: u3) {
    emit_fmt!("{} | {:x}", a, b);
    emit_cells!(a, b, "zero");
})";
  std::unique_ptr<Module> module = RoundTrip(kProgram);
  ASSERT_NE(module, nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_EQ(f->body()->statements().size(), 2);
  auto* fmt_macro = dynamic_cast<FormatMacro*>(
      std::get<Expr*>(f->body()->statements()[0]->wrapped()));
  ASSERT_NE(fmt_macro, nullptr);
  EXPECT_EQ(fmt_macro->macro(), "emit_fmt!");
  EXPECT_EQ(fmt_macro->args().size(), 2);

  auto* cells_macro = dynamic_cast<FormatMacro*>(
      std::get<Expr*>(f->body()->statements()[1]->wrapped()));
  ASSERT_NE(cells_macro, nullptr);
  EXPECT_EQ(cells_macro->macro(), "emit_cells!");
  EXPECT_EQ(cells_macro->args().size(), 3);
  ASSERT_EQ(cells_macro->format().size(), 5);
  EXPECT_EQ(cells_macro->format()[0], FormatStep(FormatPreference::kDefault));
  EXPECT_EQ(cells_macro->format()[1], FormatStep(std::string("|")));
  EXPECT_EQ(cells_macro->format()[2], FormatStep(FormatPreference::kDefault));
  EXPECT_EQ(cells_macro->format()[3], FormatStep(std::string("|")));
  EXPECT_EQ(cells_macro->format()[4], FormatStep(FormatPreference::kDefault));
}

TEST_F(ParserTest, EmitCellsEmptyArgsFailure) {
  EXPECT_THAT(Parse(R"(fn f() { emit_cells!(); })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("emit_cells! macro must have at least 1 "
                                 "argument.")));
}

TEST_F(ParserTest, EmitCellsParametricsFailure) {
  EXPECT_THAT(Parse(R"(fn f(x: u3) { emit_cells!<u32:1>(x); })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("emit_cells! macro does not expect "
                                 "parametric arguments.")));
}

TEST_F(ParserTest, EmitFmtNonLiteralFormatFailure) {
  EXPECT_THAT(Parse(R"(fn f(x: u3) { emit_fmt!(x); })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Expected a literal format string")));
}

TEST_F(ParserTest, ConstWildcardFailure) {
  EXPECT_THAT(Parse(R"(fn f() { const _ = u32:1; })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Constant definitions")));
  EXPECT_THAT(Parse(R"(fn f() { const (_) = u32:1; })"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Constant definitions")));
}

TEST_F(ParserTest, ParametricWildcardFailure) {
  EXPECT_THAT(
      Parse(R"(fn f<_: u4>() {})"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Parametric definitions cannot use wildcard")));
  EXPECT_THAT(
      Parse(R"(fn f<N: u4, _: u4>() {})"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Parametric definitions cannot use wildcard")));
  EXPECT_THAT(
      Parse(R"(struct S<_: u4> { x: u4 })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Parametric definitions cannot use wildcard")));
  EXPECT_THAT(
      Parse(R"(enum E<_: u4> : u4 { A = 0 })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Parametric definitions cannot use wildcard")));
  EXPECT_THAT(
      Parse(R"(proc P<_: u4> { config() {} init {} next(_: ()) {} })"),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Parametric definitions cannot use wildcard")));
}

}  // namespace xls::dslx
