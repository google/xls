// Copyright 2022 The XLS Authors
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
#include "xls/dslx/frontend/ast_cloner.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/command_line_utils.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/parse_and_typecheck.h"
#include "xls/dslx/virtualizable_file_system.h"

namespace xls::dslx {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

std::optional<TypeRef*> FindFirstTypeRef(AstNode* node) {
  if (auto type_ref = dynamic_cast<TypeRef*>(node); type_ref) {
    return type_ref;
  }
  for (AstNode* child : node->GetChildren(true)) {
    std::optional type_ref = FindFirstTypeRef(child);
    if (type_ref.has_value()) {
      return type_ref;
    }
  }
  return std::nullopt;
}

static std::optional<NameRef*> FindFirstNameRefWithId(AstNode* node,
                                                      std::string_view id) {
  if (auto* name_ref = dynamic_cast<NameRef*>(node); name_ref) {
    if (name_ref->identifier() == id) {
      return name_ref;
    }
  }
  for (AstNode* child : node->GetChildren(true)) {
    std::optional<NameRef*> found = FindFirstNameRefWithId(child, id);
    if (found.has_value()) {
      return found;
    }
  }
  return std::nullopt;
}

static std::optional<Number*> FindFirstNumber(AstNode* node) {
  if (auto* number = dynamic_cast<Number*>(node); number) {
    return number;
  }
  for (AstNode* child : node->GetChildren(true)) {
    std::optional<Number*> found = FindFirstNumber(child);
    if (found.has_value()) {
      return found;
    }
  }
  return std::nullopt;
}

TEST(AstClonerTest, BasicOperation) {
  constexpr std::string_view kProgram = R"(
fn main() -> u32 {
    let a = u32:0;
    let b = u32:1;
    u32:3
})";

  constexpr std::string_view kExpected = R"({
    let a = u32:0;
    let b = u32:1;
    u32:3
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  StatementBlock* body_expr = f->body();
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(body_expr));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(body_expr, clone, *module->file_table()));
}

TEST(AstClonerTest, NameRefs) {
  constexpr std::string_view kProgram = R"(
fn main() -> u32 {
    let a = u32:0;
    a
})";

  constexpr std::string_view kExpected = R"({
    let a = u32:0;
    a
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  StatementBlock* body_expr = f->body();
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(body_expr));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(body_expr, clone, *module->file_table()));
}

TEST(AstClonerTest, Lambda) {
  constexpr std::string_view kProgram = R"(fn main() -> u32[10] {
    let a = u32:0;
    let ARR = map(range(0, 10), |i: u32| -> u32 { a * i });
    ARR
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, LambdaNoBraces) {
  constexpr std::string_view kProgram = R"(fn main() -> u32[10] {
    let a = u32:0;
    let ARR = map(range(0, 10), |i: u32| a * i);
    ARR
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, NameRefParens) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    let a = u32:0;
    let b = (a);
    b
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, FunctionRef) {
  constexpr std::string_view kProgram = R"(
fn f<X:u32>() -> u32 { X }

fn main() -> u32[3] {
    map([u32:1, u32:2, u32:3], f<u32:4>)
})";

  constexpr std::string_view kExpected = R"({
    map([u32:1, u32:2, u32:3], f<u32:4>)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  StatementBlock* body_expr = f->body();
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(body_expr));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(body_expr, clone, *module->file_table()));
}

TEST(AstClonerTest, ParametricInvocation) {
  constexpr std::string_view kProgram = R"(fn f<X: u32>() -> u32 {
    X
}
fn main() {
    f<u32:1>();
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, InvocationWithParens) {
  constexpr std::string_view kProgram =
      R"(struct MyStruct<WIDTH: u32> {
    myfield: bits[WIDTH],
}
fn myfunc<FIELD_WIDTH: u32>(arg: MyStruct<FIELD_WIDTH>) -> u32 {
    (arg.myfield as u32)
}
fn myfunc_spec1(arg: MyStruct<15>) -> u32 {
    (myfunc<u32:15>(arg))
}
fn myfunc_spec2(arg: MyStruct<15>) -> u32 {
    (myfunc(arg))
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, ReplaceOneOfTwoNameRefs) {
  constexpr std::string_view kProgram = R"(
fn main() -> u32 {
    let a = u32:0;
    let b = a + 2;
    b
})";

  constexpr std::string_view kExpected = R"({
    let a = u32:0;
    let b = 3 + 2;
    b
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  Number* a_replacement =
      module->Make<Number>(Span::Fake(), "3", NumberKind::kOther,
                           /*type=*/nullptr);
  StatementBlock* body_expr = f->body();
  XLS_ASSERT_OK_AND_ASSIGN(
      AstNode * clone,
      CloneAst(body_expr,
               [&](const AstNode* original_node, Module*,
                   const absl::flat_hash_map<const AstNode*, AstNode*>&)
                   -> std::optional<AstNode*> {
                 if (const auto* name_ref =
                         dynamic_cast<const NameRef*>(original_node);
                     name_ref && name_ref->identifier() == "a") {
                   return a_replacement;
                 }
                 return std::nullopt;
               }));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(body_expr, clone, *module->file_table()));
}

TEST(AstClonerTest, Number) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    (u32:3)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, Range) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    let x = u32:4..u32:7;
    let y = (u32:0..u32:3);
    y[0]
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, XlsTuple) {
  constexpr std::string_view kProgram = R"(
fn main() -> (u32, u32) {
    let a = u32:0;
    let b = u32:1;
    ((a, b))
}
)";

  constexpr std::string_view kExpected = R"({
    let a = u32:0;
    let b = u32:1;
    ((a, b))
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  StatementBlock* body_expr = f->body();
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(body_expr));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(body_expr, clone, *module->file_table()));
}

TEST(AstClonerTest, BasicFunction) {
  constexpr std::string_view kProgram = R"(fn main() -> (u32, u32) {
    let a = u32:0;
    let b = u32:1;
    (a, b)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, StructDefAndInstance) {
  constexpr std::string_view kProgram = R"(
struct MyStruct {
    a: u32,
    b: s64
}

fn main() -> MyStruct {
    MyStruct { a: u32:0, b: s64:0xbeef }
}
)";

  constexpr std::string_view kExpectedStructDef = R"(struct MyStruct {
    a: u32,
    b: s64,
})";

  constexpr std::string_view kExpectedFunction = R"(fn main() -> MyStruct {
    MyStruct { a: u32:0, b: s64:0xbeef }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  StructDef* struct_def = module->GetStructDefs().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(struct_def));
  EXPECT_EQ(kExpectedStructDef, clone->ToString());

  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(clone, CloneAst(f));
  EXPECT_EQ(kExpectedFunction, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, ProcDefAndImpl) {
  constexpr std::string_view kProgram = R"(
proc MyProc {
    a: u32,
    b: s64
}

impl MyProc {}
)";

  constexpr std::string_view kExpectedProcDef = R"(proc MyProc {
    a: u32,
    b: s64,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  ProcDef* proc_def = module->GetProcDefs().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(proc_def));
  EXPECT_EQ(kExpectedProcDef, clone->ToString());
}

TEST(AstClonerTest, ParametricStructDefAndImpl) {
  constexpr std::string_view kProgram = R"(
struct MyStruct<N: u32> {
    a: u32[N],
    b: s64
}

impl MyStruct {}
)";

  constexpr std::string_view kExpectedProcDef = R"(struct MyStruct<N: u32> {
    a: u32[N],
    b: s64,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  StructDef* struct_def = module->GetStructDefs().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(struct_def));
  EXPECT_EQ(kExpectedProcDef, clone->ToString());
}

TEST(AstClonerTest, SimpleParametricProc) {
  constexpr std::string_view kProgram = R"(
proc p<N: u32> {
    config() { () }
    init { uN[N]:0 }
    next(state: uN[N]) { state }
}
)";
  constexpr std::string_view kExpected = R"(proc p<N: u32> {
    config() {
        ()
    }
    init {
        uN[N]:0
    }
    next(state: uN[N]) {
        state
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, ParametricProcSpawn) {
  constexpr std::string_view kProgram = R"(
proc p<N: u32> {
    config() { () }
    init { () }
    next(state: ()) { () }
}

proc parent {
    config() {
        spawn p<u32:8>();
        ()
    }
    init { () }
    next(state: ()) { () }
}

)";

  constexpr std::string_view kExpected = R"(proc p<N: u32> {
    config() {
        ()
    }
    init {
        ()
    }
    next(state: ()) {
        ()
    }
}
proc parent {
    config() {
        spawn p<u32:8>();
        ()
    }
    init {
        ()
    }
    next(state: ()) {
        ()
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, ProcWithConstant) {
  constexpr std::string_view kProgram = R"(
proc p {
    const C = u32:0;
    type T = u32;
    config() { () }
    init { () }
    next(state: ()) { () }
}
)";
  constexpr std::string_view kExpected = R"(proc p {
    const C = u32:0;
    type T = u32;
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

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, ProcUsingConstantAndTypeAlias) {
  constexpr std::string_view kProgram = R"(
proc p {
    const C = u32:2;
    type T = u32;
    ch: chan<T>[C] in;
    config(ch: chan<T>[C] in) { (ch,) }
    init { C }
    next(state: T) { state + C }
}
)";
  constexpr std::string_view kExpected = R"(proc p {
    const C = u32:2;
    type T = u32;
    ch: chan<T>[C] in;
    config(ch: chan<T>[C] in) {
        (ch,)
    }
    init {
        C
    }
    next(state: T) {
        state + C
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, StructDefAndImpl) {
  constexpr std::string_view kProgram = R"(
struct MyStruct {
    a: u32,
    b: s64
}

impl MyStruct {
    const MY_CONST = u32:5;
}

fn main() -> u32 {
    MyStruct::MY_CONST
}
)";

  constexpr std::string_view kExpectedStructDef = R"(struct MyStruct {
    a: u32,
    b: s64,
})";

  constexpr std::string_view kExpectedImpl = R"(impl MyStruct {
    const MY_CONST = u32:5;
})";

  constexpr std::string_view kExpectedFunction = R"(fn main() -> u32 {
    MyStruct::MY_CONST
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  Impl* impl = module->GetImpls().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * impl_clone, CloneAst(impl));
  EXPECT_EQ(kExpectedImpl, impl_clone->ToString());

  StructDef* struct_def = module->GetStructDefs().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * struct_clone, CloneAst(struct_def));
  EXPECT_EQ(kExpectedStructDef, struct_clone->ToString());
  Impl* cloned_impl = dynamic_cast<StructDef*>(struct_clone)->impl().value();
  EXPECT_EQ(kExpectedImpl, cloned_impl->ToString());

  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kExpectedFunction, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, StructDefAndImplWithTypeAlias) {
  constexpr std::string_view kProgram = R"(
struct MyStruct {
    a: u32,
    b: s64
}

impl MyStruct {
    type MyType = u32;
}
)";

  constexpr std::string_view kExpectedImpl = R"(impl MyStruct {
    type MyType = u32;
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  Impl* impl = module->GetImpls().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * impl_clone, CloneAst(impl));
  EXPECT_EQ(kExpectedImpl, impl_clone->ToString());
}

TEST(AstClonerTest, StructDefAndImplWithFunc) {
  constexpr std::string_view kProgram = R"(
struct MyStruct { a: u32 }

impl MyStruct {
    const MY_CONST = u32:5;

    fn some_func(self: Self) -> u32 {
        self.a
    }

    fn another() -> Self {
        MyStruct { a: u32:0 }
    }
}

fn main() -> u32 {
    let a = MyStruct::another();
    a.some_func()
}
)";

  constexpr std::string_view kExpectedStructDef = R"(struct MyStruct {
    a: u32,
})";

  constexpr std::string_view kExpectedImpl = R"(impl MyStruct {
    const MY_CONST = u32:5;
    fn some_func(self: Self) -> u32 {
        self.a
    }
    fn another() -> Self {
        MyStruct { a: u32:0 }
    }
})";

  constexpr std::string_view kExpectedFunction = R"(fn main() -> u32 {
    let a = MyStruct::another();
    a.some_func()
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  Impl* impl = module->GetImpls().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * impl_clone, CloneAst(impl));
  EXPECT_EQ(kExpectedImpl, impl_clone->ToString());

  StructDef* struct_def = module->GetStructDefs().at(0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * struct_clone, CloneAst(struct_def));
  EXPECT_EQ(kExpectedStructDef, struct_clone->ToString());
  Impl* cloned_impl = dynamic_cast<StructDef*>(struct_clone)->impl().value();
  EXPECT_EQ(kExpectedImpl, cloned_impl->ToString());

  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kExpectedFunction, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));

  Function* cloned_impl_fn = *cloned_impl->GetFunction("some_func");
  EXPECT_EQ(cloned_impl_fn->impl(), cloned_impl);
}

TEST(AstClonerTest, ColonRefToImportedStruct) {
  constexpr std::string_view kProgram = R"(
import my.module as foo;

fn main() -> foo::ImportedStruct {
    let bar = foo::ImportedStruct { a: u32:0, b: s64:0xbeef };
    bar.b
})";

  constexpr std::string_view kExpectedFunction =
      R"(fn main() -> foo::ImportedStruct {
    let bar = foo::ImportedStruct { a: u32:0, b: s64:0xbeef };
    bar.b
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kExpectedFunction, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, ArraysAndConstantDefs) {
  constexpr std::string_view kProgram = R"(
const ARRAY_SIZE = uN[32]:5;
fn main() -> u32[ARRAY_SIZE] {
    u32[ARRAY_SIZE]:[u32:0, u32:1, u32:2, ...]
})";

  constexpr std::string_view kExpectedFunction =
      R"(fn main() -> u32[ARRAY_SIZE] {
    u32[ARRAY_SIZE]:[u32:0, u32:1, u32:2, ...]
})";

  constexpr std::string_view kExpectedConstant =
      R"(const ARRAY_SIZE = uN[32]:5;)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kExpectedFunction, clone->ToString());

  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * constant,
                           module->GetConstantDef("ARRAY_SIZE"));
  XLS_ASSERT_OK_AND_ASSIGN(clone, CloneAst(constant));
  EXPECT_EQ(kExpectedConstant, clone->ToString());

  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, Attr) {
  constexpr std::string_view kProgram = R"(import my.module as foo;
fn main() -> s64 {
    let bar = foo::ImportedStruct { a: u32:0, b: s64:0xbeef };
    (bar.b)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, ColonRef) {
  constexpr std::string_view kProgram = R"(import foo;
fn main() -> foo::BAR {
    (foo::BAR)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, IotaArray) {
  constexpr std::string_view kProgram = R"(const ARRAY_SIZE = uN[32]:5;
fn main() -> u32[ARRAY_SIZE] {
    ([u32:0, u32:1, u32:2, u32:3, u32:4])
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, NonConstantArray) {
  constexpr std::string_view kProgram = R"(fn main(a: u32) -> u32[2] {
    ([a, a + u32:0])
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, Binops) {
  constexpr std::string_view kProgram = R"(fn main() -> u13 {
    u13:5 + u13:500
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, Unops) {
  constexpr std::string_view kProgram = R"(fn main() -> u13 {
    let a = -u13:500;
    let b = (-u13:500);
    (-b)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, Casts) {
  constexpr std::string_view kProgram = R"(fn main() -> u13 {
    -u17:500 as u13
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("main"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(f));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(f, clone, *module->file_table()));
}

TEST(AstClonerTest, CastWithParens) {
  constexpr std::string_view kProgram = R"(fn main(x: u5) -> u13 {
    (x as u13) * u13:5
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, Procs) {
  constexpr std::string_view kProgram = R"(proc MyProc {
    a: u32;
    b: u64;
    config() {
        (u32:7, u64:0xfffffffffffff)
    }
    init {
        u19:0
    }
    next(state: u19) {
        (a as u64 + b) as u19
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * p, module->GetMemberOrError<Proc>("MyProc"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(p));
  auto* cloned_proc = absl::down_cast<Proc*>(clone);
  ASSERT_TRUE(cloned_proc->config().proc().has_value());
  ASSERT_TRUE(cloned_proc->next().proc().has_value());
  ASSERT_TRUE(cloned_proc->init().proc().has_value());
  EXPECT_EQ(cloned_proc->config().proc().value(), cloned_proc);
  EXPECT_EQ(cloned_proc->next().proc().value(), cloned_proc);
  EXPECT_EQ(cloned_proc->init().proc().value(), cloned_proc);
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(p, clone, *module->file_table()));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module_clone,
                           CloneModule(*module));
  EXPECT_EQ(kProgram, module_clone->ToString());
  XLS_ASSERT_OK(
      VerifyClone(module.get(), module_clone.get(), *module->file_table()));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc_clone,
                           module_clone->GetMemberOrError<Proc>("MyProc"));
  for (ProcMember* member : proc_clone->members()) {
    EXPECT_EQ(member->name_def()->definer(), member);
  }
  for (Param* param : proc_clone->next().params()) {
    EXPECT_EQ(param->name_def()->definer(), param);
  }
}

TEST(AstClonerTest, CloneModuleBindsEarlyProcMemberReferences) {
  constexpr std::string_view kProgram = R"(proc P {
    member: u32;
    config() { (u32:7,) }
    init { u32:0 }
    next(state: u32) { member }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module, ParseModule(kProgram, "proc.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * original,
                           module->GetMemberOrError<Proc>("P"));
  // The parser places next before the Proc that owns the member definition.
  ASSERT_EQ(module->top().size(), 4);
  ASSERT_EQ(ToAstNode(module->top()[2]), &original->next());
  ASSERT_EQ(ToAstNode(module->top()[3]), original);

  XLS_ASSERT_OK_AND_ASSIGN(auto clone, CloneModule(*module));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * cloned, clone->GetMemberOrError<Proc>("P"));
  ASSERT_EQ(cloned->members().size(), 1);
  ProcMember* member = cloned->members()[0];
  std::optional<NameRef*> reference =
      FindFirstNameRefWithId(cloned->next().body(), "member");
  ASSERT_TRUE(reference.has_value());
  ASSERT_TRUE(std::holds_alternative<const NameDef*>((*reference)->name_def()));
  EXPECT_EQ(std::get<const NameDef*>((*reference)->name_def()),
            member->name_def());
  EXPECT_NE(member->name_def(), original->members()[0]->name_def());
  EXPECT_EQ(member->name_def()->definer(), member);
}

TEST(AstClonerTest, TestFunctions) {
  constexpr std::string_view kProgram = R"(#[test]
fn my_test() {
    let a = u32:0;
    let _ = assert_eq(u32:0, a);
    ()
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(TestFunction * tf,
                           module->GetMemberOrError<TestFunction>("my_test"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(tf));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(tf, clone, file_table));
}

TEST(AstClonerTest, TestProcs) {
  constexpr std::string_view kProgram = R"(#[test_proc]
proc my_test_proc {
    a: u32;
    b: uN[127];
    terminator: chan<bool> out;
    config(terminator: chan<bool> out) {
        (u32:0, uN[127]:127, terminator)
    }
    init {
        u64:1
    }
    next(state: u64) {
        state + a as u64 + b as u64
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(TestProc * tp,
                           module->GetMemberOrError<TestProc>("my_test_proc"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(tp));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(tp, clone, file_table));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> module_clone,
                           CloneModule(*module));
  EXPECT_EQ(kProgram, module_clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), module_clone.get(), file_table));
}

TEST(AstClonerTest, Chan) {
  // This test just checks that the channel declaration in parentheses is cloned
  // properly.
  constexpr std::string_view kProgram = R"(proc MyProc {
    input_p: chan<u32> out;
    config() {
        let (input_p, _) = (chan<u32>("input"));
        (input_p,)
    }
    init {}
    next(state: ()) {
        ()
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * tp, module->GetMemberOrError<Proc>("MyProc"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(tp));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, EnumDef) {
  constexpr std::string_view kProgram = R"(enum MyEnum : u32 {
    PET = 0,
    ALL = 1,
    DOGS = 2,
    FOREVER = 3,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(EnumDef * enum_def,
                           module->GetMemberOrError<EnumDef>("MyEnum"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(enum_def));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(enum_def, clone, file_table));
}

TEST(AstClonerTest, TypeAlias) {
  constexpr std::string_view kProgram =
      R"(type RobsUnnecessaryType = uN[0xbeef];)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(
      TypeAlias * type_alias,
      module->GetMemberOrError<TypeAlias>("RobsUnnecessaryType"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(type_alias));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(type_alias, clone, file_table));
}

TEST(AstClonerTest, ProcAlias) {
  constexpr std::string_view kProgram =
      R"(
pub proc Foo<A: u32, B: u32> {
    config() {}
    init {
        ()
    }
    next(state: ()) {
        state
    }
}
pub proc Bar = Foo<3, 4>;
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(ProcAlias * proc_alias,
                           module->GetMemberOrError<ProcAlias>("Bar"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(proc_alias));
  XLS_ASSERT_OK(VerifyClone(proc_alias, clone, file_table));
}

// This is an interesting case because the start and limit of the slice are
// nullptr.
TEST(AstClonerTest, SliceWithNullptrs) {
  constexpr std::string_view kProgram =
      R"(const MOL = u32:42; const MOL2 = MOL[:];)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * top_member,
                           module->GetMemberOrError<ConstantDef>("MOL2"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(top_member));
  EXPECT_EQ("const MOL2 = MOL[:];", clone->ToString());
  XLS_ASSERT_OK(VerifyClone(top_member, clone, file_table));
}

TEST(AstClonerTest, PreserveTypeDefinitionsReplacer) {
  constexpr std::string_view kProgram =
      R"(
type my_type = u32;
fn foo() -> u32 {
  zero!<my_type>()
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone,
                           CloneAst(foo, &PreserveTypeDefinitionsReplacer));
  std::optional<TypeRef*> type_ref = FindFirstTypeRef(foo);
  ASSERT_TRUE(type_ref.has_value());
  std::optional<TypeRef*> cloned_type_ref = FindFirstTypeRef(clone);
  ASSERT_TRUE(cloned_type_ref.has_value());
  EXPECT_EQ((*cloned_type_ref)->type_definition(),
            (*type_ref)->type_definition());
}

TEST(AstClonerTest, ChainCloneReplacersSuccess) {
  constexpr std::string_view kProgram =
      R"(
fn foo(a: u32, b: u32, c: u32, d: u32) -> u32 {
  a + b + c + d
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  XLS_ASSERT_OK_AND_ASSIGN(
      AstNode * clone,
      CloneAst(
          foo,
          ChainCloneReplacers(
              // The first replacer does a => "3" and b => "4".
              [&](const AstNode* node, Module*,
                  const absl::flat_hash_map<const AstNode*, AstNode*>&)
                  -> absl::StatusOr<std::optional<AstNode*>> {
                if (const auto* name_ref = dynamic_cast<const NameRef*>(node)) {
                  if (name_ref->identifier() == "a") {
                    return module->Make<Number>(Span::Fake(), "3",
                                                NumberKind::kOther,
                                                /*type_annotation=*/nullptr);
                  }
                  if (name_ref->identifier() == "b") {
                    return module->Make<Number>(Span::Fake(), "4",
                                                NumberKind::kOther,
                                                /*type_annotation=*/nullptr);
                  }
                }
                return std::nullopt;
              },
              // The second replacer does "3" -> 5" and c => "6".
              [&](const AstNode* node, Module*,
                  const absl::flat_hash_map<const AstNode*, AstNode*>&)
                  -> absl::StatusOr<std::optional<AstNode*>> {
                if (const auto* number = dynamic_cast<const Number*>(node);
                    number) {
                  XLS_ASSIGN_OR_RETURN(uint64_t value,
                                       number->GetAsUint64(file_table));
                  if (value == 3) {
                    return module->Make<Number>(Span::Fake(), "5",
                                                NumberKind::kOther,
                                                /*type_annotation=*/nullptr);
                  }
                }
                if (const auto* name_ref = dynamic_cast<const NameRef*>(node);
                    name_ref != nullptr && name_ref->identifier() == "c") {
                  return module->Make<Number>(Span::Fake(), "6",
                                              NumberKind::kOther,
                                              /*type_annotation=*/nullptr);
                }
                return std::nullopt;
              })));
  EXPECT_EQ(clone->ToString(),
            R"(fn foo(a: u32, b: u32, c: u32, d: u32) -> u32 {
    5 + 4 + 6 + d
})");
}

TEST(AstClonerTest, ChainCloneReplacersFailureInFirst) {
  constexpr std::string_view kProgram =
      R"(
fn foo(a: u32) -> u32 {
  a
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  EXPECT_THAT(
      CloneAst(foo,
               ChainCloneReplacers(
                   [&](const AstNode* node, Module*,
                       const absl::flat_hash_map<const AstNode*, AstNode*>&)
                       -> absl::StatusOr<std::optional<AstNode*>> {
                     return absl::InvalidArgumentError("Invalid");
                   },
                   [&](const AstNode* node, Module*,
                       const absl::flat_hash_map<const AstNode*, AstNode*>&)
                       -> absl::StatusOr<std::optional<AstNode*>> {
                     return absl::FailedPreconditionError("Should not run");
                   })),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AstClonerTest, ChainCloneReplacersFailureInSecond) {
  constexpr std::string_view kProgram =
      R"(
fn foo(a: u32) -> u32 {
  a
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  EXPECT_THAT(
      CloneAst(foo,
               ChainCloneReplacers(
                   [&](const AstNode* node, Module*,
                       const absl::flat_hash_map<const AstNode*, AstNode*>&)
                       -> absl::StatusOr<std::optional<AstNode*>> {
                     return std::nullopt;
                   },
                   [&](const AstNode* node, Module*,
                       const absl::flat_hash_map<const AstNode*, AstNode*>&)
                       -> absl::StatusOr<std::optional<AstNode*>> {
                     return absl::InvalidArgumentError("Invalid");
                   })),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(AstClonerTest, ObservableCloneReplacerWithNoReplacement) {
  constexpr std::string_view kProgram =
      R"(
fn foo(a: u32, b: u32, c: u32, d: u32) -> u32 {
  a + b + c + d
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  bool flag = false;
  XLS_ASSERT_OK(
      CloneAst(foo,
               ObservableCloneReplacer(
                   &flag,
                   [&](const AstNode* source, Module*,
                       const absl::flat_hash_map<const AstNode*, AstNode*>&) {
                     return std::nullopt;
                   }))
          .status());
  EXPECT_FALSE(flag);
}

TEST(AstClonerTest, ObservableCloneReplacerWithReplacement) {
  constexpr std::string_view kProgram =
      R"(
fn foo(a: u32, b: u32, c: u32) -> u32 {
  a + b + 5 + c
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  bool flag = false;
  XLS_ASSERT_OK(
      CloneAst(foo,
               ObservableCloneReplacer(
                   &flag,
                   [&](const AstNode* source, Module*,
                       const absl::flat_hash_map<const AstNode*, AstNode*>&)
                       -> absl::StatusOr<std::optional<AstNode*>> {
                     if (source->ToString() == "5") {
                       return module->Make<Number>(Span::Fake(), "4",
                                                   NumberKind::kOther,
                                                   /*type_annotation=*/nullptr);
                     }
                     return std::nullopt;
                   }))
          .status());
  EXPECT_TRUE(flag);
}

TEST(AstClonerTest, ReplaceRoot) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module, ParseModule("fn foo() -> u32 { u32:0 }", "fake_path.x",
                               "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  XLS_ASSERT_OK_AND_ASSIGN(
      AstNode * clone,
      CloneAst(foo,
               // Replace the root with "3".
               [&](const AstNode* node, Module* new_module,
                   const absl::flat_hash_map<const AstNode*, AstNode*>&)
                   -> absl::StatusOr<std::optional<AstNode*>> {
                 if (node == foo) {
                   return new_module->Make<Number>(Span::Fake(), "3",
                                                   NumberKind::kOther,
                                                   /*type_annotation=*/nullptr);
                 }
                 return std::nullopt;
               }));
  EXPECT_EQ(clone->ToString(), "3");
  XLS_ASSERT_OK(VerifyClone(foo, clone, *module->file_table()));
}

TEST(AstClonerTest, ReplacerCreatesNodesInTargetModule) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 { u32:0 })";

  FileTable src_file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto src_module, ParseModule(kProgram, "src_path.x",
                                                        "src", src_file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * main_fn,
                           src_module->GetMemberOrError<Function>("main"));

  FileTable dst_file_table;
  Module dst_module("dst", /*fs_path=*/std::nullopt, dst_file_table);

  // Replace the literal with a new one allocated in the destination module.
  absl::flat_hash_map<const AstNode*, AstNode*> pairs;
  XLS_ASSERT_OK_AND_ASSIGN(
      pairs, CloneAstAndGetAllPairs(
                 main_fn, &dst_module,
                 [&](const AstNode* node, Module* new_module,
                     const absl::flat_hash_map<const AstNode*, AstNode*>&) {
                   if (node->kind() == AstNodeKind::kNumber) {
                     return std::optional<AstNode*>{new_module->Make<Number>(
                         Span::Fake(), "42", NumberKind::kOther,
                         /*type_annotation=*/nullptr)};
                   }
                   return std::optional<AstNode*>{std::nullopt};
                 }));

  XLS_ASSERT_OK(
      VerifyClone(main_fn, pairs.at(main_fn), *src_module->file_table()));

  // Find the original number and confirm the replacement lives in the dst
  // module.
  std::optional<Number*> old_number_opt = FindFirstNumber(main_fn);
  ASSERT_TRUE(old_number_opt.has_value());
  Number* old_number = *old_number_opt;
  auto* new_number = absl::down_cast<Number*>(pairs.at(old_number));
  EXPECT_EQ(new_number->owner(), &dst_module);
  XLS_ASSERT_OK_AND_ASSIGN(uint64_t value,
                           new_number->GetAsUint64(*dst_module.file_table()));
  EXPECT_EQ(value, 42u);
}

TEST(AstClonerTest, ReplacerUsesOldToNewMappingForNameRef) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
  let b = u32:7;
  let a = u32:1;
  a + 1
})";

  FileTable src_file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto src_module, ParseModule(kProgram, "src_path.x",
                                                        "src", src_file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * main_fn,
                           src_module->GetMemberOrError<Function>("main"));

  // Grab the old NameDef for "b" so the replacer can use the mapping to the new
  // one.
  NameDef* b_name_def = nullptr;
  for (Statement* stmt : main_fn->body()->statements()) {
    const auto& wrapped = stmt->wrapped();
    if (auto let_ptr =
            std::get_if<Let*>(&const_cast<Statement::Wrapped&>(wrapped));
        let_ptr != nullptr && *let_ptr != nullptr) {
      auto name_defs = GetPatternNameDefs((*let_ptr)->pattern());
      if (!name_defs.empty() && name_defs[0]->identifier() == "b") {
        b_name_def = name_defs[0];
        break;
      }
    }
  }
  ASSERT_NE(b_name_def, nullptr);

  FileTable dst_file_table;
  Module dst_module("dst", /*fs_path=*/std::nullopt, dst_file_table);

  absl::flat_hash_map<const AstNode*, AstNode*> pairs2;
  XLS_ASSERT_OK_AND_ASSIGN(
      pairs2,
      CloneAstAndGetAllPairs(
          main_fn, &dst_module,
          [&](const AstNode* node, Module* new_module,
              const absl::flat_hash_map<const AstNode*, AstNode*>& old_to_new)
              -> absl::StatusOr<std::optional<AstNode*>> {
            // Replace occurrences of the NameRef "a" with a NameRef to the
            // (new) "b".
            if (const auto* nr = dynamic_cast<const NameRef*>(node);
                nr != nullptr && nr->identifier() == "a") {
              auto it = old_to_new.find(b_name_def);
              XLS_RET_CHECK(it != old_to_new.end());
              auto* new_b_def = absl::down_cast<NameDef*>(it->second);
              return std::optional<AstNode*>{new_module->Make<NameRef>(
                  Span::Fake(), new_b_def->identifier(), new_b_def)};
            }
            return std::optional<AstNode*>{std::nullopt};
          }));

  XLS_ASSERT_OK(
      VerifyClone(main_fn, pairs2.at(main_fn), *src_module->file_table()));

  Function* cloned_main = nullptr;
  for (const auto& kv : pairs2) {
    if (auto* f = dynamic_cast<Function*>(kv.second)) {
      cloned_main = f;
      break;
    }
  }
  ASSERT_NE(cloned_main, nullptr);
  EXPECT_EQ(cloned_main->ToString(), R"(fn main() -> u32 {
    let b = u32:7;
    let a = u32:1;
    b + 1
})");

  // Verify the synthesized NameRef to "b" refers to the def in the destination
  // module.
  std::optional<NameRef*> found_name_ref_opt =
      FindFirstNameRefWithId(cloned_main, "b");
  ASSERT_TRUE(found_name_ref_opt.has_value());
  NameRef* found_name_ref = *found_name_ref_opt;
  auto name_def_variant = found_name_ref->name_def();
  ASSERT_TRUE(std::holds_alternative<const NameDef*>(name_def_variant));
  const NameDef* mapped_b = std::get<const NameDef*>(name_def_variant);
  EXPECT_EQ(mapped_b->owner(), &dst_module);
}

TEST(AstClonerTest,
     CloneModulePreservesExpressionMetadataAndSharedDefinitions) {
  constexpr std::string_view kProgram = R"(
type T = u32;
const X = (T:1) + T:2;
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * original, module->GetConstantDef("X"));
  auto* original_sum = absl::down_cast<Binop*>(original->value());
  Attribute* attribute = module->Make<Attribute>(
      Span::Fake(), std::nullopt, AttributeData(AttributeKind::kTest, {}));
  original_sum->lhs()->AddAttribute(attribute);

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone, CloneModule(*module));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * constant, clone->GetConstantDef("X"));
  XLS_ASSERT_OK_AND_ASSIGN(TypeAlias * alias,
                           clone->GetMemberOrError<TypeAlias>("T"));
  auto* sum = absl::down_cast<Binop*>(constant->value());
  EXPECT_EQ(sum->ToString(), "(T:1) + T:2");
  EXPECT_NE(sum->lhs(), original_sum->lhs());
  EXPECT_EQ(sum->lhs()->span(), original_sum->lhs()->span());
  ASSERT_EQ(sum->lhs()->attributes().size(), 1);
  EXPECT_NE(sum->lhs()->attributes().front(), attribute);
  EXPECT_EQ(sum->lhs()->attributes().front()->owner(), clone.get());
  EXPECT_EQ(sum->lhs()->attributes().front()->ToString(),
            attribute->ToString());
  for (Expr* operand : {sum->lhs(), sum->rhs()}) {
    EXPECT_EQ(operand->parent(), sum);
    auto* number = absl::down_cast<Number*>(operand);
    auto* annotation =
        absl::down_cast<TypeRefTypeAnnotation*>(number->type_annotation());
    EXPECT_EQ(std::get<TypeAlias*>(annotation->type_ref()->type_definition()),
              alias);
  }
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, ZeroMacro) {
  constexpr std::string_view kProgram = R"(const ZEROS = zero!<u32>();
const MORE_ZEROS = (zero!<u64>());)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, AllOnesMacro) {
  constexpr std::string_view kProgram = R"(const ZEROS = all_ones!<u32>();
const MORE_ZEROS = (all_ones!<u64>());)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, QuickCheck) {
  constexpr std::string_view kProgram = R"(#[quickcheck(test_count=1000)]
fn my_quickcheck(a: u32, b: u64, c: sN[128]) {
    (a + b) + c == a + (b + c)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(
      QuickCheck * quick_check,
      module->GetMemberOrError<QuickCheck>("my_quickcheck"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(quick_check));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(quick_check, clone, file_table));
}

TEST(AstClonerTest, CloneModule) {
  constexpr std::string_view kProgram = R"(import my_import;
enum MyEnum : u8 {
    DOGS = 0,
    ARE = 1,
    GOOD = 2,
}

fn my_function(a: u32) -> u16 {
    a as u16
}

proc my_proc {
    a: u8;
    b: u32;
    init {
        u16:0
    }
    config() {
        (u8:32, u32:8)
    }
    next(state: u16) {
        let x = my_function(state as u32);
        a as u16 + b as u16 + x
    }
})";

  // Note that we're dealing with a post-parsing AST, which means that the
  // proc config and next functions are present as top-level functions in the
  // AST, but they are not printed by ToString() because they are linked to the
  // proc.
  constexpr std::string_view kExpected = R"(import my_import;
enum MyEnum : u8 {
    DOGS = 0,
    ARE = 1,
    GOOD = 2,
}
fn my_function(a: u32) -> u16 {
    a as u16
}
proc my_proc {
    a: u8;
    b: u32;
    config() {
        (u8:32, u32:8)
    }
    init {
        u16:0
    }
    next(state: u16) {
        let x = my_function(state as u32);
        a as u16 + b as u16 + x
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, IndexVariants) {
  constexpr std::string_view kProgram = R"(fn main() {
    let array = u32[5]:[u32:0, u32:1, u32:2, u32:3, u32:4];
    let index = array[2];
    let slice = array[3][0:2];
    let parens_slice = (array[3])[0:2];
    let width_slice = array[3][array[0]+:u4];
    ()
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, StructInstance) {
  constexpr std::string_view kProgram = R"(import my.module as foo;
fn main() -> foo::ImportedStruct {
    let bar = (foo::ImportedStruct { a: u32:0, b: s64:0xbeef });
    bar
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, SplatStructInstance) {
  constexpr std::string_view kProgram = R"(struct MyStruct {
    a: u32,
    b: u33,
    c: u34,
}
fn main() {
    let x: MyStruct = MyStruct { a: u32:0, b: u33:1, c: u34:0xbeef };
    let y: MyStruct = MyStruct { a: u32:0xf00d, c: u34:0xbef0, ..x };
    ()
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, Ternary) {
  constexpr std::string_view kProgram =
      R"(fn main(a: u32, b: u32, c: u32) -> u32 {
    if a > u32:5 { b } else { c }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, Conditional) {
  constexpr std::string_view kProgram =
      R"(fn main(a: u32, b: u32, c: u32) -> u32 {
    let result = (if a > u32:5 { b } else { c });
    result
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
}

TEST(AstClonerTest, IfElseIf) {
  constexpr std::string_view kProgram =
      R"(fn ifelseif(s: bool, x: u32, y: u32) -> u32 {
    if s == true { x } else if x == u32:7 { y } else { u32:42 }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, FormatMacro) {
  constexpr std::string_view kProgram = R"(fn main(x: u32) -> u32 {
    let _ = trace_fmt!("x is {}, {:#x} in hex and {:#b} in binary", x, x, x);
    ()
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, FormatMacroWithVerbosity) {
  constexpr std::string_view kProgram = R"(fn main(x: u32) -> u32 {
    let _ = vtrace_fmt!(4, "x is {}, {:#x} in hex", x, x);
    ()
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, Match) {
  // Try every potential PatternTree leaf type (NameRef, NameDef,
  // WildcardPattern, Number, ColonRef).
  constexpr std::string_view kProgram = R"(import foo;
fn main(x: u32, y: u32) -> u32 {
    match (x, y) {
        (u32:0, y) => y,
        (u32:1, a) => a + u32:100,
        (u32:2, _) => foo::IMPORTED_CONSTANT,
        (_, u32:100) => u32:200,
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, PatternTreeShapeAndMatchDefiners) {
  constexpr std::string_view kProgram = R"(
fn main(x: u32) -> u32 {
    match x {
        () => u32:0,
        (a) => a,
        (b,) => b,
        (c, (d, e)) => c,
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * main,
                           clone->GetMemberOrError<Function>("main"));
  Statement* statement = main->body()->statements().back();
  auto* match = absl::down_cast<Match*>(std::get<Expr*>(statement->wrapped()));
  ASSERT_EQ(match->arms().size(), 4);

  const PatternTree& empty_pattern = match->arms()[0]->patterns()[0];
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(empty_pattern));
  EXPECT_TRUE(std::get<TuplePattern*>(empty_pattern)->members().empty());

  const PatternTree& singleton_pattern = match->arms()[1]->patterns()[0];
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(singleton_pattern));
  EXPECT_EQ(std::get<TuplePattern*>(singleton_pattern)->members().size(), 1);

  const PatternTree& trailing_pattern = match->arms()[2]->patterns()[0];
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(trailing_pattern));
  EXPECT_EQ(std::get<TuplePattern*>(trailing_pattern)->members().size(), 1);

  const PatternTree& nested_pattern = match->arms()[3]->patterns()[0];
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(nested_pattern));
  TuplePattern* outer = std::get<TuplePattern*>(nested_pattern);
  ASSERT_EQ(outer->members().size(), 2);
  ASSERT_TRUE(std::holds_alternative<TuplePattern*>(outer->members()[1]));
  TuplePattern* inner = std::get<TuplePattern*>(outer->members()[1]);
  ASSERT_EQ(inner->members().size(), 2);
  EXPECT_EQ(inner->parent(), outer);

  for (MatchArm* arm : match->arms()) {
    for (NameDef* name_def : GetPatternNameDefs(arm->patterns()[0])) {
      EXPECT_EQ(name_def->definer(), arm);
    }
  }
}

TEST(AstClonerTest, LetMatch) {
  constexpr std::string_view kProgram = R"(import foo;
fn main(x: u32, y: u32) -> u32 {
    let (x, y) = (match (x, y) {
        (u32:2, _) => foo::IMPORTED_CONSTANT,
        (_, u32:100) => u32:200,
    });
    x
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, String) {
  constexpr std::string_view kProgram = R"(fn main() -> u8[13] {
    const str = "dogs are good";
    ("other animals are ok")
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, ConstAssert) {
  constexpr std::string_view kProgram = R"(fn main() {
    const_assert!(true);
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, For) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    for (i, a): (u32, u32) in range(0, u32:100) {
        i + a
    }(u32:0)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, ConstFor) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    const for (i, a): (u32, u32) in range(0, u32:100) {
        i + a
    }(u32:0)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, ForWithoutTypeAnnotations) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    for (i, a) in range(0, u32:100) {
        i + a
    }(u32:0)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, UnrollFor) {
  constexpr std::string_view kProgram = R"(fn f(x: u32) -> u32 {
    let _ = (unroll_for! (i, accum) in u32:0..u32:4 {
        accum + i
    }(x));
    unroll_for! (i, accum) in u32:0..u32:4 {
        accum + i
    }(x)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, TupleIndex) {
  constexpr std::string_view kProgram = R"(fn main() -> u32 {
    ((u8:8, u16:16, u32:32, u64:64).2)
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, SendsAndRecvsAndSpawns) {
  constexpr std::string_view kProgram = R"(import other_module;
proc MyProc {
    input_p: chan<u32> out;
    output_c: chan<u64> out;
    config() {
        let (input_p, input_c) = chan<u32>("input");
        let (output_p, output_c) = chan<u64>("output");
        spawn other_module::OtherProc(input_c, output_p);
        (input_p, output_c)
    }
    init {
        u32:0
    }
    next(state: u32) {
        let tok = send(join(), input_p, state);
        let tok = send_if(tok, input_p, state > u32:32, state);
        let (tok1, state) = recv(tok, output_c);
        let (tok2, foo) = recv_if(tok, output_c, state > u32:32, u64:0);
        let tok = join(tok1, tok2);
        state + foo
    }
})";
  constexpr std::string_view kExpected = R"(import other_module;
proc MyProc {
    input_p: chan<u32> out;
    output_c: chan<u64> out;
    config() {
        let (input_p, input_c) = chan<u32>("input");
        let (output_p, output_c) = chan<u64>("output");
        spawn other_module::OtherProc(input_c, output_p);
        (input_p, output_c)
    }
    init {
        u32:0
    }
    next(state: u32) {
        let tok = send(join(), input_p, state);
        let tok = send_if(tok, input_p, state > u32:32, state);
        let (tok1, state) = recv(tok, output_c);
        let (tok2, foo) = recv_if(tok, output_c, state > u32:32, u64:0);
        let tok = join(tok1, tok2);
        state + foo
    }
})";

  FileTable file_table;
  absl::StatusOr<std::unique_ptr<Module>> module =
      ParseModule(kProgram, "fake_path.x", "the_module", file_table);
  if (!module.ok()) {
    UniformContentFilesystem vfs(kProgram);
    TryPrintError(module.status(), file_table, vfs);
  }
  XLS_ASSERT_OK(module.status());
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module->get()));
  EXPECT_EQ(kExpected, clone->ToString());
}

// A narrow clone of a NameRef borrows its underlying NameDef.
TEST(AstClonerTest, DoesntCloneNameRefNameDefs) {
  constexpr std::string_view kProgram = R"(
const FOO = u32:42;
fn bar() -> u32{
  FOO
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * main,
                           module->GetMemberOrError<Function>("bar"));
  StatementBlock* body_expr = main->body();
  ASSERT_EQ(body_expr->statements().size(), 1);
  ASSERT_TRUE(
      std::holds_alternative<Expr*>(body_expr->statements().at(0)->wrapped()));
  auto* orig_ref = absl::down_cast<NameRef*>(
      std::get<Expr*>(body_expr->statements().at(0)->wrapped()));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(orig_ref));
  NameRef* new_ref = absl::down_cast<NameRef*>(clone);
  EXPECT_EQ(orig_ref->name_def(), new_ref->name_def());
}

TEST(AstClonerTest, DoesntCloneTypeAliasTwice) {
  constexpr std::string_view kProgram = R"(
type MyU32 = u32;

fn foo(x: MyU32) -> MyU32 {
  x
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  XLS_ASSERT_OK(module->GetMemberOrError<TypeAlias>("MyU32"));

  // Clone just the function into the same target module.
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(foo));
  Function* cloned_foo = absl::down_cast<Function*>(clone);

  // Param type and the return type should reference the same alias.
  auto* param_trta = absl::down_cast<TypeRefTypeAnnotation*>(
      cloned_foo->params()[0]->type_annotation());
  TypeRef* param_tr = param_trta->type_ref();
  ASSERT_TRUE(std::holds_alternative<TypeAlias*>(param_tr->type_definition()));
  EXPECT_EQ(param_tr->owner(), clone->owner());
  TypeAlias* param_alias = std::get<TypeAlias*>(param_tr->type_definition());
  EXPECT_EQ(param_alias->owner(), clone->owner());
  auto* ret_trta =
      absl::down_cast<TypeRefTypeAnnotation*>(cloned_foo->return_type());
  TypeRef* ret_tr = ret_trta->type_ref();
  ASSERT_TRUE(std::holds_alternative<TypeAlias*>(ret_tr->type_definition()));
  EXPECT_EQ(std::get<TypeAlias*>(param_tr->type_definition()),
            std::get<TypeAlias*>(ret_tr->type_definition()));
}

TEST(AstClonerTest, DoesntCloneEnumTwice) {
  constexpr std::string_view kProgram = R"(
enum MyEnum : u32 {
    A = 0,
    B = 1,
}

fn id(x: MyEnum) -> MyEnum { x }
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));

  // Clone the whole module.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));

  // Get the cloned top-level enum and function.
  XLS_ASSERT_OK_AND_ASSIGN(EnumDef * enum_def,
                           clone->GetMemberOrError<EnumDef>("MyEnum"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * id,
                           clone->GetMemberOrError<Function>("id"));

  // Param type should reference the cloned top-level enum, not a detached copy.
  auto* param_trta = absl::down_cast<TypeRefTypeAnnotation*>(
      id->params()[0]->type_annotation());
  TypeRef* param_tr = param_trta->type_ref();
  ASSERT_TRUE(std::holds_alternative<EnumDef*>(param_tr->type_definition()));
  EXPECT_EQ(std::get<EnumDef*>(param_tr->type_definition()), enum_def);

  // Return type should also reference the same cloned top-level enum.
  auto* ret_trta = absl::down_cast<TypeRefTypeAnnotation*>(id->return_type());
  TypeRef* ret_tr = ret_trta->type_ref();
  ASSERT_TRUE(std::holds_alternative<EnumDef*>(ret_tr->type_definition()));
  EXPECT_EQ(std::get<EnumDef*>(ret_tr->type_definition()), enum_def);
}

TEST(AstClonerTest, DoesntCloneStructDefTwice) {
  constexpr std::string_view kProgram = R"(
struct MyStruct { a: u32 }

fn id(x: MyStruct) -> MyStruct { x }
)";

  constexpr std::string_view kExpectedFunction =
      R"(fn id(x: MyStruct) -> MyStruct {
    x
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  XLS_ASSERT_OK_AND_ASSIGN(StructDef * struct_def,
                           module->GetMemberOrError<StructDef>("MyStruct"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * id,
                           module->GetMemberOrError<Function>("id"));

  // Param and return types should be backed by the StructDef.
  auto* param_trta = absl::down_cast<TypeRefTypeAnnotation*>(
      id->params()[0]->type_annotation());
  TypeRef* param_tr = param_trta->type_ref();
  ASSERT_TRUE(std::holds_alternative<StructDef*>(param_tr->type_definition()));
  EXPECT_EQ(std::get<StructDef*>(param_tr->type_definition()), struct_def);

  auto* ret_trta = absl::down_cast<TypeRefTypeAnnotation*>(id->return_type());
  TypeRef* ret_tr = ret_trta->type_ref();
  ASSERT_TRUE(std::holds_alternative<StructDef*>(ret_tr->type_definition()));
  EXPECT_EQ(std::get<StructDef*>(ret_tr->type_definition()), struct_def);

  // Clone and ensure ToString and variant preservation.
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(id));
  EXPECT_EQ(kExpectedFunction, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(id, clone, *module->file_table()));

  auto* cloned_id = absl::down_cast<Function*>(clone);
  auto* cloned_param_trta = absl::down_cast<TypeRefTypeAnnotation*>(
      cloned_id->params()[0]->type_annotation());
  ASSERT_TRUE(std::holds_alternative<StructDef*>(
      cloned_param_trta->type_ref()->type_definition()));
}

TEST(AstClonerTest, CloneAstClonesVerbatimNode) {
  constexpr std::string_view kProgram = "const FOO = u32:42;";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  VerbatimNode original(module.get(), Span(), "foo");
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(&original));
  VerbatimNode* clone_node = absl::down_cast<VerbatimNode*>(clone);
  EXPECT_EQ(original.text(), clone_node->text());
  EXPECT_EQ(original.span(), clone_node->span());
}

TEST(AstClonerTest, CloneStatementBlockSkipsEmptyVerbatimNode) {
  constexpr std::string_view kProgram = "const FOO = {u32:42};";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  Number number(module.get(), Span(), "3", NumberKind::kOther, nullptr);
  Statement statement(module.get(), &number);
  StatementBlock statement_block(module.get(), Span(), {&statement},
                                 /*trailing_semi=*/true);

  VerbatimNode empty_verbatim(module.get(), Span());
  XLS_ASSERT_OK_AND_ASSIGN(
      AstNode * clone,
      CloneAst(&statement_block,
               [&](const AstNode* node, Module*,
                   const absl::flat_hash_map<const AstNode*, AstNode*>&)
                   -> std::optional<AstNode*> {
                 if (node->kind() == AstNodeKind::kStatement) {
                   // Replace with a verbatim node with no text.
                   return &empty_verbatim;
                 }
                 return std::nullopt;
               }));

  // The clone should have zero children now that we replaced the original
  // node with an empty VerbatimNode.
  StatementBlock* clone_node = absl::down_cast<StatementBlock*>(clone);
  EXPECT_THAT(clone_node->statements(), IsEmpty());
}

TEST(AstClonerTest, CloneStatementBlockUsesVerbatimNode) {
  constexpr std::string_view kProgram = "const FOO = {u32:42};";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  Number number(module.get(), Span(), "3", NumberKind::kOther, nullptr);
  Statement statement(module.get(), &number);
  StatementBlock statement_block(module.get(), Span(), {&statement},
                                 /*trailing_semi=*/true);

  VerbatimNode verbatim(module.get(), Span(), "replaced");
  XLS_ASSERT_OK_AND_ASSIGN(
      AstNode * clone,
      CloneAst(&statement_block,
               [&](const AstNode* node, Module*,
                   const absl::flat_hash_map<const AstNode*, AstNode*>&)
                   -> std::optional<AstNode*> {
                 if (node->kind() == AstNodeKind::kStatement) {
                   // Replace with the desired verbatim node
                   return &verbatim;
                 }
                 return std::nullopt;
               }));

  StatementBlock* clone_statement_block =
      absl::down_cast<StatementBlock*>(clone);
  ASSERT_EQ(clone_statement_block->statements().size(), 1);

  Statement* first = clone_statement_block->statements().at(0);
  EXPECT_EQ(std::get<VerbatimNode*>(first->wrapped()), &verbatim);
}

TEST(AstClonerTest, CloneModuleClonesVerbatimNode) {
  constexpr std::string_view kProgram = "const FOO = u32:42;";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));

  VerbatimNode original(module.get(), Span(), "foo");
  XLS_ASSERT_OK(
      module.get()->AddTop(&original, /*make_collision_error=*/nullptr));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*module.get()));
  EXPECT_EQ(cloned_module->top().size(), 2);

  VerbatimNode* cloned_verbatim_node =
      std::get<VerbatimNode*>(cloned_module->top().at(1));
  ASSERT_NE(cloned_verbatim_node, nullptr);

  EXPECT_EQ(original.text(), cloned_verbatim_node->text());
  EXPECT_EQ(original.span(), cloned_verbatim_node->span());
}

TEST(AstClonerTest, ModuleLevelAnnotations) {
  constexpr std::string_view kProgram =
      R"(#![allow(nonstandard_constant_naming)]
#![feature(type_inference_v2)]

const name = u32:42;)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, TypeAnnotations) {
  constexpr std::string_view kProgram =
      R"(#[sv_type("foo")]
type MyU32 = u32;)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, EnumAnnotation) {
  constexpr std::string_view kProgram =
      R"(#[sv_type("foo")]
enum MyEnum : u32 {
    A = 1,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, StructAnnotation) {
  constexpr std::string_view kProgram =
      R"(#[sv_type("foo")]
struct Point {
    x: u32,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, MemberAnnotation) {
  constexpr std::string_view kProgram =
      R"(
struct Point {
    x: u32,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * point,
                           module->GetMemberOrError<StructDef>("Point"));
  const MemberTypeAnnotation* annotation = module->Make<MemberTypeAnnotation>(
      Span::Fake(),
      module->Make<TypeRefTypeAnnotation>(
          Span::Fake(), module->Make<TypeRef>(Span::Fake(), point),
          /*parametrics=*/std::vector<ExprOrType>()),
      "x");

  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  EXPECT_EQ(annotation->ToString(), clone->ToString());
}

TEST(AstClonerTest, ConstructionOriginAndDeclaredMemberInSubtree) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseModule("struct S { x: u32 } const VALUE = S { x: u32:1 };", "test.x",
                  "test", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s,
                           module->GetMemberOrError<StructDef>("S"));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * value,
                           module->GetMemberOrError<ConstantDef>("VALUE"));
  auto* instance = absl::down_cast<StructInstance*>(value->value());
  auto* aggregate =
      instance->struct_ref()->AsAnnotation<TypeRefTypeAnnotation>();
  aggregate->set_construction_origin(instance);
  auto* member =
      module->Make<DeclaredMemberTypeAnnotation>(Span::Fake(), aggregate, s, 0);
  auto* operand =
      absl::down_cast<Number*>(instance->GetUnorderedMembers()[0].second);
  operand->SetTypeAnnotation(member, /*update_span=*/false);

  XLS_ASSERT_OK_AND_ASSIGN(auto pairs,
                           CloneAstAndGetAllPairs(instance, std::nullopt));
  auto* cloned_instance = absl::down_cast<StructInstance*>(pairs.at(instance));
  auto* cloned_aggregate =
      cloned_instance->struct_ref()->AsAnnotation<TypeRefTypeAnnotation>();
  auto* cloned_member =
      absl::down_cast<DeclaredMemberTypeAnnotation*>(pairs.at(member));
  EXPECT_EQ(cloned_aggregate->construction_origin(), cloned_instance);
  EXPECT_EQ(aggregate->construction_origin(), instance);
  EXPECT_EQ(cloned_member->aggregate_type(), cloned_aggregate);
  EXPECT_EQ(std::get<const StructDefBase*>(cloned_member->declaration()),
            pairs.at(s));
  EXPECT_EQ(cloned_member->member_index(), 0);
  EXPECT_THAT(cloned_member->GetChildren(true),
              ::testing::ElementsAre(cloned_aggregate));
  EXPECT_EQ(cloned_member->ToString(), member->ToString());
  EXPECT_NE(pairs.at(operand), operand);
}

TEST(AstClonerTest, ModuleCloneRemapsForwardOriginAndSumDeclaration) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module,
                           ParseModule(R"(enum E { Some(u32) }
type Alias = E;
const VALUE = E::Some(u32:1);
)",
                                       "test.x", "test", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * sum, module->GetMemberOrError<SumDef>("E"));
  XLS_ASSERT_OK_AND_ASSIGN(TypeAlias * alias,
                           module->GetMemberOrError<TypeAlias>("Alias"));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * value,
                           module->GetMemberOrError<ConstantDef>("VALUE"));
  auto* aggregate =
      alias->type_annotation().AsAnnotation<TypeRefTypeAnnotation>();
  aggregate->set_construction_origin(value->value());
  auto* projection = module->Make<DeclaredMemberTypeAnnotation>(
      Span::Fake(), aggregate, sum->variants()[0], 0);
  auto* name = module->Make<NameDef>(Span::Fake(), "Projection", nullptr);
  auto* projection_alias =
      module->Make<TypeAlias>(Span::Fake(), *name, *projection, false);
  name->set_definer(projection_alias);
  XLS_ASSERT_OK(module->InsertTopBefore(value, projection_alias));

  // Removing-members cloning accumulates one map across separate subtree
  // clones. Both entry points must fix references to a later module member.
  for (bool removing_members : {false, true}) {
    XLS_ASSERT_OK_AND_ASSIGN(
        auto clone, removing_members ? CloneModuleRemovingMembers(*module, {})
                                     : CloneModule(*module));
    XLS_ASSERT_OK_AND_ASSIGN(TypeAlias * cloned_alias,
                             clone->GetMemberOrError<TypeAlias>("Alias"));
    XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * cloned_value,
                             clone->GetMemberOrError<ConstantDef>("VALUE"));
    XLS_ASSERT_OK_AND_ASSIGN(SumDef * cloned_sum,
                             clone->GetMemberOrError<SumDef>("E"));
    XLS_ASSERT_OK_AND_ASSIGN(TypeAlias * cloned_projection_alias,
                             clone->GetMemberOrError<TypeAlias>("Projection"));
    const auto* cloned_aggregate =
        cloned_alias->type_annotation().AsAnnotation<TypeRefTypeAnnotation>();
    const auto* cloned_projection =
        cloned_projection_alias->type_annotation()
            .AsAnnotation<DeclaredMemberTypeAnnotation>();
    EXPECT_EQ(cloned_aggregate->construction_origin(), cloned_value->value());
    EXPECT_EQ(cloned_projection->aggregate_type(), cloned_aggregate);
    EXPECT_EQ(std::get<const SumVariant*>(cloned_projection->declaration()),
              cloned_sum->variants()[0]);
  }
  EXPECT_EQ(aggregate->construction_origin(), value->value());
}

TEST(AstClonerTest, AnnotationReplacementsKeepBorrowedReferences) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseModule("struct S { x: u32 } const VALUE = S { x: u32:1 };", "test.x",
                  "test", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s,
                           module->GetMemberOrError<StructDef>("S"));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * value,
                           module->GetMemberOrError<ConstantDef>("VALUE"));
  auto* instance = absl::down_cast<StructInstance*>(value->value());
  auto* aggregate =
      instance->struct_ref()->AsAnnotation<TypeRefTypeAnnotation>();
  aggregate->set_construction_origin(instance);
  auto* member =
      module->Make<DeclaredMemberTypeAnnotation>(Span::Fake(), aggregate, s, 0);
  absl::down_cast<Number*>(instance->GetUnorderedMembers()[0].second)
      ->SetTypeAnnotation(member, /*update_span=*/false);
  CloneReplacer borrow_annotations =
      [&](const AstNode* node, Module*,
          const absl::flat_hash_map<const AstNode*, AstNode*>&)
      -> std::optional<AstNode*> {
    if (node == aggregate || node == member) {
      return const_cast<AstNode*>(node);
    }
    return std::nullopt;
  };
  XLS_ASSERT_OK_AND_ASSIGN(auto clone,
                           CloneModule(*module, std::move(borrow_annotations)));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * cloned_value,
                           clone->GetMemberOrError<ConstantDef>("VALUE"));
  auto* cloned_instance =
      absl::down_cast<StructInstance*>(cloned_value->value());
  EXPECT_NE(cloned_instance, instance);
  EXPECT_EQ(cloned_instance->struct_ref(), aggregate);
  EXPECT_EQ(aggregate->construction_origin(), instance);
  EXPECT_EQ(std::get<const StructDefBase*>(member->declaration()), s);
}

TEST(AstClonerTest, DeclaredMemberClonePreservesExternalDeclarationAndOrigin) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto external,
      ParseModule("enum E { Some(u32) } const VALUE = E::Some(u32:1);", "ext.x",
                  "ext", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * sum,
                           external->GetMemberOrError<SumDef>("E"));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * value,
                           external->GetMemberOrError<ConstantDef>("VALUE"));
  Module local("local", std::nullopt, file_table);
  auto* aggregate = local.Make<TypeRefTypeAnnotation>(
      Span::Fake(), local.Make<TypeRef>(Span::Fake(), sum),
      std::vector<ExprOrType>{}, value->value());
  auto* member = local.Make<DeclaredMemberTypeAnnotation>(
      Span::Fake(), aggregate, sum->variants()[0], 0);
  XLS_ASSERT_OK_AND_ASSIGN(auto* clone, CloneNode(member));
  const auto* cloned_aggregate =
      clone->aggregate_type()->AsAnnotation<TypeRefTypeAnnotation>();
  EXPECT_NE(cloned_aggregate, aggregate);
  EXPECT_EQ(cloned_aggregate->construction_origin(), value->value());
  EXPECT_EQ(std::get<SumDef*>(cloned_aggregate->type_ref()->type_definition()),
            sum);
  EXPECT_EQ(std::get<const SumVariant*>(clone->declaration()),
            sum->variants()[0]);
}

TEST(AstClonerTest, ElementAnnotation) {
  constexpr std::string_view kProgram =
      R"(
const X:(u32, u24, u16) = (u32:1, u24:2, u16:3);
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * x,
                           module->GetMemberOrError<ConstantDef>("X"));
  const ElementTypeAnnotation* annotation = module->Make<ElementTypeAnnotation>(
      x->type_annotation(),
      module->Make<Number>(Span::Fake(), "1", NumberKind::kOther,
                           /*type=*/nullptr));

  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  EXPECT_EQ(annotation->ToString(), clone->ToString());
}

TEST(AstClonerTest, AnyAnnotation) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule("", "fake_path.x", "the_module", file_table));
  const AnyTypeAnnotation* annotation = module->Make<AnyTypeAnnotation>();
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  EXPECT_EQ(annotation->ToString(), clone->ToString());
}

TEST(AstClonerTest, FunctionAnnotation) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule("fn foo(a: u32, b: u16[5]) -> bool { false }", "fake_path.x",
                  "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module->GetMemberOrError<Function>("foo"));
  const FunctionTypeAnnotation* annotation =
      module->Make<FunctionTypeAnnotation>(
          Span::Fake(),
          std::vector<const TypeAnnotation*>{
              foo->params()[0]->type_annotation(),
              foo->params()[1]->type_annotation()},
          foo->return_type());
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  EXPECT_EQ(annotation->ToString(), clone->ToString());
}

TEST(AstClonerTest, ReturnTypeAnnotation) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule("fn foo(a: u32, b: u16[5]) -> bool { false }", "fake_path.x",
                  "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module->GetMemberOrError<Function>("foo"));
  const ReturnTypeAnnotation* annotation =
      module->Make<ReturnTypeAnnotation>(module->Make<FunctionTypeAnnotation>(
          Span::Fake(),
          std::vector<const TypeAnnotation*>{
              foo->params()[0]->type_annotation(),
              foo->params()[1]->type_annotation()},
          foo->return_type()));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  EXPECT_EQ(annotation->ToString(), clone->ToString());
}

TEST(AstClonerTest, ParamTypeAnnotation) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule("fn foo(a: u32, b: u16[5]) -> bool { false }", "fake_path.x",
                  "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module->GetMemberOrError<Function>("foo"));
  const ParamTypeAnnotation* annotation = module->Make<ParamTypeAnnotation>(
      module->Make<FunctionTypeAnnotation>(
          Span::Fake(),
          std::vector<const TypeAnnotation*>{
              foo->params()[0]->type_annotation(),
              foo->params()[1]->type_annotation()},
          foo->return_type()),
      0);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  EXPECT_EQ(annotation->ToString(), clone->ToString());
}

TEST(AstClonerTest, ExternVerilog) {
  // Note alternate string literal delimiter * so it can use )" on the
  // last line of the annotation.
  constexpr std::string_view kProgram =
      R"*(#[extern_verilog("external_divmod #(
     .divisor_width({B_WIDTH})
    ) {fn} (
     .dividend({a}),
     .by_zero({return.1})
    )")]
fn divmod() {})*";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, Use) {
  constexpr std::string_view kProgram =
      R"(#![feature(use_syntax)]

use foo::bar::{baz::{bat, qux}, ipsum};)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  EXPECT_EQ(kProgram, clone->ToString());
}

TEST(AstClonerTest, CloneAstAndGetAllPairs) {
  constexpr std::string_view kProgram =
      R"(
fn foo(a: u32, b: u32) -> u32 {
  a + b
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * foo,
                           module->GetMemberOrError<Function>("foo"));
  absl::flat_hash_map<const AstNode*, AstNode*> clones;
  XLS_ASSERT_OK_AND_ASSIGN(
      clones, CloneAstAndGetAllPairs(foo, foo->owner(), &NoopCloneReplacer));
  XLS_ASSERT_OK(VerifyClone(foo, clones.at(foo), *module->file_table()));
  absl::flat_hash_set<const AstNode*> original_nodes = FlattenToSet(foo);
  // This is EXPECT_GE because the cloner traverses nodes that are suppressed by
  // GetChildren() while the flattener doesn't.
  EXPECT_GE(clones.size(), original_nodes.size());
  absl::flat_hash_set<const AstNode*> cloned_nodes =
      FlattenToSet(clones.at(foo));
  for (const AstNode* original : original_nodes) {
    const auto it = clones.find(original);
    EXPECT_NE(it, clones.end());
    EXPECT_NE(it->second, original);
    EXPECT_TRUE(cloned_nodes.contains(it->second));
  }
}

TEST(AstClonerTest, ConstantSetsNameDefDefinerOnClone) {
  constexpr std::string_view kProgram = R"(
const ANSWER = u32:42;

fn read() -> u32 {
  ANSWER
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "constant.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * original,
                           module->GetConstantDef("ANSWER"));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * cloned,
                           clone->GetConstantDef("ANSWER"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * read,
                           clone->GetMemberOrError<Function>("read"));

  EXPECT_NE(cloned->name_def(), original->name_def());
  EXPECT_EQ(cloned->name_def()->definer(), cloned);

  std::optional<NameRef*> reference = FindFirstNameRefWithId(read, "ANSWER");
  ASSERT_TRUE(reference.has_value());
  ASSERT_TRUE(std::holds_alternative<const NameDef*>((*reference)->name_def()));
  EXPECT_EQ(std::get<const NameDef*>((*reference)->name_def()),
            cloned->name_def());
}

TEST(AstClonerTest, ImportSetsNameDefDefinerOnClone) {
  constexpr std::string_view kImportedProgram =
      "pub const PLACEHOLDER = u32:0;";
  constexpr std::string_view kProgram = R"(import my.module as foo;

fn main() -> u32 {
  foo::PLACEHOLDER
}
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  // Typecheck the module to confirm that cloning populated the imported
  // subject.
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK(ParseAndTypecheck(kImportedProgram, "my/module.x", "my.module",
                                  &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule cloned_tm,
      TypecheckModule(std::move(clone), "fake_path.x", &import_data));

  std::optional<ModuleMember*> member =
      cloned_tm.module->FindMemberWithName("foo");
  ASSERT_TRUE(member.has_value());
  ASSERT_TRUE(std::holds_alternative<Import*>(*member.value()));
  Import* import = std::get<Import*>(*member.value());
  EXPECT_EQ(import->name_def().definer(), import);
}

TEST(AstClonerTest, UseSetsNameDefDefinerOnClone) {
  // Minimal use of a single module to keep the test crisp while exercising
  // UseTreeEntry leaf definer behavior and typechecking via import.
  constexpr std::string_view kImportedProgram = R"(pub const D = u32:0; )";
  constexpr std::string_view kProgram = R"(#![feature(use_syntax)]
use foo;
fn main() -> u32 { foo::D }
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));

  // Prepare a fake filesystem so DoImportViaUse finds the module `foo`.
  absl::flat_hash_map<std::filesystem::path, std::string> files;
  files[std::filesystem::path("/foo.x")] = std::string(kImportedProgram);
  auto vfs = std::make_unique<FakeFilesystem>(std::move(files),
                                              std::filesystem::path("/"));
  auto import_data = CreateImportDataForTest(std::move(vfs));

  // Note: `use` only works with TIv1.
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule cloned_tm,
      TypecheckModule(std::move(clone), "fake_path.x", &import_data));

  // Verify the Use leaves have their NameDef definer set to the UseTreeEntry.
  Use* use = nullptr;
  for (const ModuleMember& mm : cloned_tm.module->top()) {
    if (std::holds_alternative<Use*>(mm)) {
      use = std::get<Use*>(mm);
      break;
    }
  }
  ASSERT_NE(use, nullptr);
  std::vector<UseSubject> subjects = use->LinearizeToSubjects();
  ASSERT_EQ(subjects.size(), 1);
  EXPECT_EQ(subjects[0].name_def().definer(), &subjects[0].use_tree_entry());
}

TEST(AstClonerTest, ModuleClonesPreserveConfiguredValues) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseModule("const DROP = u32:0;", "config.x", "config", file_table));
  module->SetConfiguredValuesMap(
      {{"K", "7"}, {"empty", ""}, {"qualified", "Thing::Value"}});
  XLS_ASSERT_OK_AND_ASSIGN(auto clone, CloneModule(*module));
  EXPECT_EQ(clone->configured_values(), module->configured_values());

  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * drop, module->GetConstantDef("DROP"));
  const std::array<const AstNode*, 1> removed = {drop};
  XLS_ASSERT_OK_AND_ASSIGN(auto pruned,
                           CloneModuleRemovingMembers(*module, removed));
  EXPECT_EQ(pruned->configured_values(), module->configured_values());
}

TEST(AstClonerTest, CloneModuleRemovingMembersDropsRequestedMembers) {
  constexpr std::string_view kProgram = R"(
const CONST_KEEP = u32:1;
const CONST_DROP = u32:2;

fn main() -> u32 {
    CONST_KEEP
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module, ParseModule(kProgram, "drop.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * const_drop,
                           module->GetMemberOrError<ConstantDef>("CONST_DROP"));
  const std::array<const AstNode*, 1> removed = {const_drop};
  XLS_ASSERT_OK_AND_ASSIGN(auto clone,
                           CloneModuleRemovingMembers(*module, removed));
  ASSERT_TRUE(module->GetSpan().has_value());
  EXPECT_EQ(clone->GetSpan(), module->GetSpan());
  EXPECT_THAT(clone->ToString(), HasSubstr("const CONST_KEEP"));
  EXPECT_THAT(clone->ToString(), Not(HasSubstr("CONST_DROP")));
  EXPECT_THAT(clone->GetConstantDef("CONST_KEEP"),
              StatusIs(absl::StatusCode::kOk));
  EXPECT_THAT(clone->GetConstantDef("CONST_DROP"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(AstClonerTest, CloneModuleRemovingMembersFailsOnDanglingNameRefs) {
  constexpr std::string_view kProgram = R"(
const VALUE = u32:7;

fn helper() -> u32 {
    VALUE
}

fn main() -> u32 {
    helper()
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module, ParseModule(kProgram, "dep.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           module->GetMemberOrError<Function>("helper"));
  const std::array<const AstNode*, 1> removed = {helper};
  EXPECT_THAT(
      CloneModuleRemovingMembers(*module, removed),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("helper")));
}

TEST(AstClonerTest, CloneModuleRemovingMembersFailsOnDanglingTypeRefs) {
  constexpr std::string_view kProgram = R"(
struct Foo {
    x: u32,
}

fn make() -> Foo {
    Foo { x: u32:0 }
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "type_dep.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * foo,
                           module->GetMemberOrError<StructDef>("Foo"));
  const std::array<const AstNode*, 1> removed = {foo};
  EXPECT_THAT(CloneModuleRemovingMembers(*module, removed),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Foo")));
}

TEST(AstClonerTest, CloneModuleRemovingMembersFailsOnDanglingUseTypeRefs) {
  constexpr std::string_view kProgram = R"(
#![feature(use_syntax)]
use foo::{Bar};

fn make(x: Bar) -> Bar {
    x
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "use_type.x",
                                                    "the_module", file_table));
  Use* use_member = nullptr;
  for (const ModuleMember& member : module->top()) {
    if (std::holds_alternative<Use*>(member)) {
      use_member = std::get<Use*>(member);
      break;
    }
  }
  ASSERT_NE(use_member, nullptr);
  const std::array<const AstNode*, 1> removed = {use_member};
  EXPECT_THAT(CloneModuleRemovingMembers(*module, removed),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Bar")));
}

TEST(AstClonerTest, CloneModuleRemovingMembersRebindsNameRefs) {
  constexpr std::string_view kProgram = R"(
fn helper(x: u32) -> u32 {
    x + u32:1
}

fn main(x: u32) -> u32 {
    helper(x)
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "ref_bug.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * original_helper,
                           module->GetMemberOrError<Function>("helper"));
  const std::array<const AstNode*, 0> removed = {};
  XLS_ASSERT_OK_AND_ASSIGN(auto clone,
                           CloneModuleRemovingMembers(*module, removed));
  XLS_ASSERT_OK_AND_ASSIGN(Function * clone_helper,
                           clone->GetMemberOrError<Function>("helper"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * clone_main,
                           clone->GetMemberOrError<Function>("main"));

  std::optional<NameRef*> maybe_ref =
      FindFirstNameRefWithId(clone_main, "helper");
  ASSERT_TRUE(maybe_ref.has_value());
  NameRef* name_ref = *maybe_ref;
  ASSERT_TRUE(std::holds_alternative<const NameDef*>(name_ref->name_def()));
  const NameDef* ref_def = std::get<const NameDef*>(name_ref->name_def());

  EXPECT_NE(clone_helper->name_def(), original_helper->name_def());
  EXPECT_EQ(ref_def, clone_helper->name_def());
}

TEST(AstClonerTest, CloneModuleRemovingMembersSupportsRemovingMultipleMembers) {
  constexpr std::string_view kProgram = R"(
fn helper(x: u32) -> u32 {
    x + u32:1
}

fn wrapper(x: u32) -> u32 {
    helper(x)
}

fn main(x: u32) -> u32 {
    x
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module, ParseModule(kProgram, "multi.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * helper,
                           module->GetMemberOrError<Function>("helper"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * wrapper,
                           module->GetMemberOrError<Function>("wrapper"));
  const std::array<const AstNode*, 2> removed = {helper, wrapper};
  XLS_ASSERT_OK_AND_ASSIGN(auto clone,
                           CloneModuleRemovingMembers(*module, removed));
  // Ensure only `main` remains and it still typechecks.
  EXPECT_EQ(clone->top().size(), 1);
  XLS_ASSERT_OK(clone->GetMemberOrError<Function>("main"));
}

TEST(AstClonerTest, CloneModuleRemovingMembersRemovesStruct) {
  constexpr std::string_view kProgram = R"(
struct Foo {
    x: u32,
}

fn make() -> Foo {
    Foo { x: u32:0 }
}

fn main() -> u32 {
    u32:1
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "struct_remove.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * foo,
                           module->GetMemberOrError<StructDef>("Foo"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * make_fn,
                           module->GetMemberOrError<Function>("make"));
  const std::array<const AstNode*, 2> removed = {foo, make_fn};
  XLS_ASSERT_OK_AND_ASSIGN(auto clone,
                           CloneModuleRemovingMembers(*module, removed));
  EXPECT_EQ(clone->top().size(), 1);
  XLS_ASSERT_OK(clone->GetMemberOrError<Function>("main"));
}

TEST(AstClonerTest, CloneModuleRemovingMembersFailsWhenStructReferenced) {
  constexpr std::string_view kProgram = R"(
struct Foo {
    x: u32,
}

fn make() -> Foo {
    Foo { x: u32:0 }
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "struct_fail.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * foo,
                           module->GetMemberOrError<StructDef>("Foo"));
  const std::array<const AstNode*, 1> removed = {foo};
  EXPECT_THAT(CloneModuleRemovingMembers(*module, removed),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Foo")));
}

TEST(AstClonerTest, CloneModuleWithSemanticSums) {
  constexpr std::string_view kProgram = R"(enum Option {
    None,
    Some(u32),
    Point { x: u32, y: u32 },
}

fn unwrap_or_sum(x: Option) -> u32 {
    match x {
        Option::Some(v) => v,
        Option::Point { x: px, y: py } => px + py,
        Option::None => u32:0,
    }
})";
  constexpr std::string_view kExpected = R"(enum Option {
    None,
    Some(u32),
    Point { x: u32, y: u32 },
}
fn unwrap_or_sum(x: Option) -> u32 {
    match x {
        Option::Some(v) => v,
        Option::Point { x: px, y: py } => px + py,
        Option::None => u32:0,
    }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  ASSERT_TRUE(module->GetSpan().has_value());
  EXPECT_EQ(clone->GetSpan(), module->GetSpan());
  EXPECT_EQ(kExpected, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));

  XLS_ASSERT_OK_AND_ASSIGN(SumDef * original,
                           module->GetMemberOrError<SumDef>("Option"));
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * copied,
                           clone->GetMemberOrError<SumDef>("Option"));
  SumVariant* some = *copied->GetVariant("Some");
  TupleTypeAnnotation* payload = some->tuple_payload();
  EXPECT_NE(payload, (*original->GetVariant("Some"))->tuple_payload());
  EXPECT_EQ(payload->owner(), clone.get());
  EXPECT_EQ(payload->parent(), some);
  ASSERT_EQ(payload->size(), 1);
  EXPECT_EQ(payload->members()[0]->parent(), payload);

  SumVariant* point = *copied->GetVariant("Point");
  ASSERT_EQ(point->named_fields().GetMemberIndex("y"), 1);
  StructMemberNode* y = *point->named_fields().GetMemberByName("y");
  EXPECT_EQ(y, point->struct_members()[1]);
  EXPECT_NE(y, (*original->GetVariant("Point"))->struct_members()[1]);
  EXPECT_EQ(y->owner(), clone.get());
  EXPECT_EQ(y->parent(), point);
  for (SumVariant* variant : copied->variants()) {
    EXPECT_EQ(copied->GetVariant(variant->identifier()), variant);
    EXPECT_NE(variant, *original->GetVariant(variant->identifier()));
  }
}

TEST(AstClonerTest, CloneModuleBindsEarlySumTagParametricReferences) {
  constexpr std::string_view kProgram = R"(
#![feature(generics)]
enum E<N: u32>: uN[N] {
    Value(u32) = 0,
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto module, ParseModule(kProgram, "sum.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * original,
                           module->GetMemberOrError<SumDef>("E"));
  XLS_ASSERT_OK_AND_ASSIGN(auto clone, CloneModule(*module));
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * cloned,
                           clone->GetMemberOrError<SumDef>("E"));
  ASSERT_EQ(cloned->parametric_bindings().size(), 1);
  ASSERT_NE(cloned->tag_type_annotation(), nullptr);
  ParametricBinding* binding = cloned->parametric_bindings()[0];
  std::optional<NameRef*> reference =
      FindFirstNameRefWithId(cloned->tag_type_annotation(), "N");
  ASSERT_TRUE(reference.has_value());
  ASSERT_TRUE(std::holds_alternative<const NameDef*>((*reference)->name_def()));
  EXPECT_EQ(std::get<const NameDef*>((*reference)->name_def()),
            binding->name_def());
  EXPECT_NE(binding->name_def(),
            original->parametric_bindings()[0]->name_def());
}

TEST(AstClonerTest, ParametricFunctionClonesParamTypeDefiner) {
  constexpr std::string_view kProgram = R"(
#![feature(generics)]

fn foo<T: type>(x: T) -> T {
  x
}
)";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "struct_fail.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone,
                           CloneModule(*module.get()));
  XLS_ASSERT_OK_AND_ASSIGN(Function * clone_foo,
                           clone->GetMemberOrError<Function>("foo"));

  // In the case of a generic parametric, we expect the param of the generic
  // type to use a TVTA defined by the parametric type.
  TypeAnnotation* binding_annotation =
      clone_foo->parametric_bindings().at(0)->type_annotation();
  Param* param = clone_foo->params().at(0);
  const AstNode* param_annotation_definer =
      absl::down_cast<const TypeVariableTypeAnnotation*>(
          param->type_annotation())
          ->type_variable()
          ->GetDefiner();
  ASSERT_EQ(binding_annotation, param_annotation_definer);
}

TEST(AstClonerTest, StructDefWithSelfReference) {
  constexpr std::string_view kProgram = R"(struct Foo {
    a: uN[Self::LIMIT],
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));

  XLS_ASSERT_OK_AND_ASSIGN(StructDef * foo,
                           module->GetMemberOrError<StructDef>("Foo"));
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * foo_clone, CloneAst(foo));
  EXPECT_EQ(foo_clone->ToString(), kProgram);
}

void FindNameRefs(const AstNode* node, std::vector<const NameRef*>& name_refs) {
  if (node->kind() == AstNodeKind::kNameRef) {
    name_refs.push_back(absl::down_cast<const NameRef*>(node));
  }
  for (const AstNode* child : node->GetChildren(true)) {
    if (child != nullptr) {
      FindNameRefs(child, name_refs);
    }
  }
}

TEST(AstClonerTest, CloneModuleWithBuiltins) {
  constexpr std::string_view kProgram = R"(
fn main() {
  let x = token();
  ()
})";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*module));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           cloned_module->GetMemberOrError<Function>("main"));
  std::vector<const NameRef*> name_refs;
  FindNameRefs(f, name_refs);
  const NameRef* token_ref = nullptr;
  for (auto* ref : name_refs) {
    if (ref->identifier() == "token") {
      token_ref = ref;
      break;
    }
  }
  ASSERT_NE(token_ref, nullptr);
  ASSERT_TRUE(token_ref->IsBuiltin());
  auto builtin_variant = token_ref->name_def();
  auto* builtin_def = std::get<BuiltinNameDef*>(builtin_variant);
  EXPECT_EQ(builtin_def->owner(), cloned_module.get());
}

TEST(AstClonerTest, CloneImplParentage) {
  constexpr std::string_view kProgram = R"(
struct S {}
impl S {
  fn f(self) {}
}
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*module));

  std::vector<Impl*> impls = cloned_module->GetImpls();
  ASSERT_EQ(impls.size(), 1);
  Impl* cloned_impl = impls[0];

  for (const auto& member : cloned_impl->members()) {
    AstNode* member_node = ToAstNode(member);
    EXPECT_EQ(member_node->parent(), cloned_impl);
  }
}

TEST(AstClonerTest, CloneStructParentage) {
  constexpr std::string_view kProgram = R"(
struct S {
  x: u32,
}
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*module));

  std::vector<StructDef*> structs = cloned_module->GetStructDefs();
  ASSERT_EQ(structs.size(), 1);
  StructDef* cloned_struct = structs[0];

  for (const auto* member : cloned_struct->members()) {
    EXPECT_EQ(member->type()->parent(), cloned_struct);
    EXPECT_EQ(member->name_def()->parent(), member);
    EXPECT_EQ(member->parent(), nullptr);
  }
}

TEST(AstClonerTest, StructMemberClonesDifferentNonStateWrappedType) {
  constexpr std::string_view kProgram = R"(
struct S {
  x: u32,
  y: u16,
}
)";
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(auto module, ParseModule(kProgram, "fake_path.x",
                                                    "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s,
                           module->GetMemberOrError<StructDef>("S"));
  ASSERT_EQ(s->members().size(), 2);
  StructMemberNode* x_member = s->members()[0];
  StructMemberNode* y_member = s->members()[1];

  x_member->set_non_state_wrapped_type(y_member->type());

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*module));

  XLS_ASSERT_OK_AND_ASSIGN(StructDef * cloned_s,
                           cloned_module->GetMemberOrError<StructDef>("S"));
  ASSERT_EQ(cloned_s->members().size(), 2);
  StructMemberNode* cloned_x = cloned_s->members()[0];
  StructMemberNode* cloned_y = cloned_s->members()[1];

  EXPECT_EQ(cloned_x->non_state_wrapped_type(), cloned_y->type());
  EXPECT_NE(cloned_x->non_state_wrapped_type(),
            x_member->non_state_wrapped_type());
}

TEST(AstClonerTest, StatefulProcClonesNonStateWrappedType) {
  constexpr std::string_view kProgram = R"(
#![feature(explicit_state_access)]
proc Counter {
    state: u32,
}
impl Counter {
    fn new() -> Self { Counter { state: u32:0 } }
    fn next(self) {
        let s = read(self.state);
        write(self.state, s + u32:1);
    }
}
)";
  FileTable file_table;
  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "fake_path.x", "the_module", &import_data));

  XLS_ASSERT_OK_AND_ASSIGN(ProcDef * proc,
                           tm.module->GetMemberOrError<ProcDef>("Counter"));
  ASSERT_EQ(proc->members().size(), 1);
  StructMemberNode* member = proc->members()[0];

  // After typechecking, member->type() should be State<u32> and
  // member->non_state_wrapped_type() should be u32
  ASSERT_NE(member->type(), member->non_state_wrapped_type());

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*tm.module));

  XLS_ASSERT_OK_AND_ASSIGN(ProcDef * cloned_proc,
                           cloned_module->GetMemberOrError<ProcDef>("Counter"));
  ASSERT_EQ(cloned_proc->members().size(), 1);
  StructMemberNode* cloned_member = cloned_proc->members()[0];

  EXPECT_NE(cloned_member->type(), cloned_member->non_state_wrapped_type());
  EXPECT_NE(cloned_member->non_state_wrapped_type(),
            member->non_state_wrapped_type());
  EXPECT_EQ(cloned_member->non_state_wrapped_type()->ToString(),
            member->non_state_wrapped_type()->ToString());
}

// Verifies that MemberTypeAnnotation preserves its
// `use_wrapped_type_if_proc_state` value when cloned. This flag is used during
// typechecking of stateful procs. If true, member access (like `self.state`)
// resolves to the wrapped `State<T>` type. If false (e.g. after we rewrite
// state access to read/write), it resolves to the unwrapped `T` type. It must
// be preserved during cloning to ensure the cloned AST is typechecked
// consistently.
TEST(AstClonerTest, MemberAnnotationPreservesUseWrappedTypeIfProcState) {
  constexpr std::string_view kProgram =
      R"(
struct Point {
    x: u32,
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * point,
                           module->GetMemberOrError<StructDef>("Point"));
  const MemberTypeAnnotation* annotation = module->Make<MemberTypeAnnotation>(
      Span::Fake(),
      module->Make<TypeRefTypeAnnotation>(
          Span::Fake(), module->Make<TypeRef>(Span::Fake(), point),
          /*parametrics=*/std::vector<ExprOrType>()),
      "x",
      /*use_wrapped_type_if_proc_state=*/false);

  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(annotation));
  auto* cloned_annotation = absl::down_cast<const MemberTypeAnnotation*>(clone);
  EXPECT_FALSE(cloned_annotation->use_wrapped_type_if_proc_state());
  EXPECT_FALSE(cloned_annotation->is_colon_ref());

  const MemberTypeAnnotation* colon_ref_annotation =
      module->Make<MemberTypeAnnotation>(
          Span::Fake(),
          module->Make<TypeRefTypeAnnotation>(
              Span::Fake(), module->Make<TypeRef>(Span::Fake(), point),
              /*parametrics=*/std::vector<ExprOrType>()),
          "x",
          /*use_wrapped_type_if_proc_state=*/true,
          /*is_colon_ref=*/true);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * colon_ref_clone,
                           CloneAst(colon_ref_annotation));
  auto* cloned_colon_ref =
      absl::down_cast<const MemberTypeAnnotation*>(colon_ref_clone);
  EXPECT_TRUE(cloned_colon_ref->use_wrapped_type_if_proc_state());
  EXPECT_TRUE(cloned_colon_ref->is_colon_ref());
}

// Verifies that CloneModuleRemovingMembers does not clone AST nodes that belong
// to external modules. If a TypeRef in the module being cloned points directly
// to a StructDef in an external module (which happens for the builtin `State`
// struct in stateful procs), the cloner must preserve the pointer to the
// external StructDef instead of cloning it into the target module. Cloning it
// would break pointer identity checks in the typechecker.
TEST(AstClonerTest, CloneModuleRemovingMembersPreservesExternalNodes) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto ext_parsed,
      ParseModule("struct Ext {}", "ext.x", "ext", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * ext_struct,
                           ext_parsed->GetMemberOrError<StructDef>("Ext"));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto main_module,
      ParseModule("struct S { x: u32 }", "main.x", "main", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s,
                           main_module->GetMemberOrError<StructDef>("S"));
  ASSERT_EQ(s->members().size(), 1);
  StructMemberNode* member = s->members()[0];

  TypeRefTypeAnnotation* ext_type_annot =
      main_module->Make<TypeRefTypeAnnotation>(
          Span::Fake(), main_module->Make<TypeRef>(Span::Fake(), ext_struct),
          /*parametrics=*/std::vector<ExprOrType>());

  member->set_type(ext_type_annot);

  const std::array<const AstNode*, 0> removed = {};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModuleRemovingMembers(*main_module, removed));

  XLS_ASSERT_OK_AND_ASSIGN(StructDef * cloned_s,
                           cloned_module->GetMemberOrError<StructDef>("S"));
  ASSERT_EQ(cloned_s->members().size(), 1);
  StructMemberNode* cloned_member = cloned_s->members()[0];

  auto* cloned_type_annot =
      dynamic_cast<TypeRefTypeAnnotation*>(cloned_member->type());
  ASSERT_NE(cloned_type_annot, nullptr);
  TypeRef* cloned_type_ref = cloned_type_annot->type_ref();

  EXPECT_TRUE(
      std::holds_alternative<StructDef*>(cloned_type_ref->type_definition()));
  EXPECT_EQ(std::get<StructDef*>(cloned_type_ref->type_definition()),
            ext_struct);
}

// Verifies that CloneModule does not clone a type definition owned by another
// module when a TypeRef in the cloned module points to it (which happens for
// the builtin I/O object structs, e.g. `Source`). The clone must keep pointing
// at the external definition.
TEST(AstClonerTest, CloneModulePreservesExternalTypeDefinitions) {
  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto ext_parsed,
      ParseModule("struct Ext {}", "ext.x", "ext", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * ext_struct,
                           ext_parsed->GetMemberOrError<StructDef>("Ext"));

  XLS_ASSERT_OK_AND_ASSIGN(
      auto main_module,
      ParseModule("struct S { x: u32 }", "main.x", "main", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * s,
                           main_module->GetMemberOrError<StructDef>("S"));
  ASSERT_EQ(s->members().size(), 1);
  s->members()[0]->set_type(main_module->Make<TypeRefTypeAnnotation>(
      Span::Fake(), main_module->Make<TypeRef>(Span::Fake(), ext_struct),
      /*parametrics=*/std::vector<ExprOrType>()));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> cloned_module,
                           CloneModule(*main_module));

  XLS_ASSERT_OK_AND_ASSIGN(StructDef * cloned_s,
                           cloned_module->GetMemberOrError<StructDef>("S"));
  ASSERT_EQ(cloned_s->members().size(), 1);
  auto* cloned_type_annot =
      dynamic_cast<TypeRefTypeAnnotation*>(cloned_s->members()[0]->type());
  ASSERT_NE(cloned_type_annot, nullptr);
  TypeDefinition cloned_def = cloned_type_annot->type_ref()->type_definition();
  ASSERT_TRUE(std::holds_alternative<StructDef*>(cloned_def));
  EXPECT_EQ(std::get<StructDef*>(cloned_def), ext_struct);
}

TEST(AstClonerTest, RetypePrunedModuleWithImportedParametricStruct) {
  constexpr std::string_view kImported = R"(
pub struct Pair<A: u32, B: u32> {
  first: uN[A],
  second: uN[B],
}
)";
  constexpr std::string_view kProgram = R"(
import imported;

pub fn unused(x: u4) -> u4 { x }

pub fn identity(x: imported::Pair<u32:2, u32:1>)
    -> imported::Pair<u32:2, u32:1> { x }
)";

  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK(
      ParseAndTypecheck(kImported, "imported.x", "imported", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "main.x", "main", &import_data));
  XLS_ASSERT_OK_AND_ASSIGN(Function * unused,
                           tm.module->GetMemberOrError<Function>("unused"));
  const std::array<const AstNode*, 1> removed = {unused};
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> pruned,
                           CloneModuleRemovingMembers(*tm.module, removed));
  ASSERT_TRUE(pruned->GetSpan().has_value());
  EXPECT_EQ(pruned->GetSpan(), tm.module->GetSpan());
  pruned->SetName("main.prune");

  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule retyped,
      TypecheckModule(std::move(pruned), "main.x", &import_data));
  EXPECT_TRUE(retyped.module->GetFunction("identity").has_value());
  EXPECT_FALSE(retyped.module->GetFunction("unused").has_value());
}

TEST(AstClonerTest, DerivedTrait) {
  constexpr std::string_view kProgram = R"(
#[derive(ToBits)]
struct Point {
    x: u32,
    y: u32,
}

fn main(p: Point) -> u64 {
  p.to_bits()
}
)";

  auto import_data = CreateImportDataForTest();
  XLS_ASSERT_OK_AND_ASSIGN(
      TypecheckedModule tm,
      ParseAndTypecheck(kProgram, "fake_path.x", "module", &import_data));
  StructDef* struct_def = tm.module->GetStructDefs()[0];
  ASSERT_TRUE(struct_def->impl().has_value());
  Impl* impl = struct_def->impl().value();
  std::vector<Function*> fns = impl->GetFunctions();
  ASSERT_EQ(fns.size(), 1);
  Function* derived_fn = fns[0];
  ASSERT_TRUE(derived_fn->IsCompilerDerived());

  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone, CloneAst(derived_fn));
  auto* cloned_fn = absl::down_cast<Function*>(clone);
  ASSERT_EQ(cloned_fn->identifier(), derived_fn->identifier());
  EXPECT_TRUE(cloned_fn->IsCompilerDerived());
}

TEST(AstClonerTest, TabulateFunctionWithDomains) {
  constexpr std::string_view kProgram =
      R"(#[tabulate(domains = `u32:0..4, [true, false]`)]
pub fn f(x: u32, flag: bool) -> u32 {
    if flag { x } else { u32:0 }
})";

  FileTable file_table;
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Module> module,
      ParseModule(kProgram, "fake_path.x", "the_module", file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f,
                           module->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(f->tabulate_domains().has_value());

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> clone, CloneModule(*module));
  EXPECT_EQ(kProgram, clone->ToString());
  XLS_ASSERT_OK(VerifyClone(module.get(), clone.get(), file_table));
  XLS_ASSERT_OK_AND_ASSIGN(Function * cloned_f,
                           clone->GetMemberOrError<Function>("f"));
  ASSERT_TRUE(cloned_f->tabulate_domains().has_value());
  EXPECT_NE(*cloned_f->tabulate_domains(), *f->tabulate_domains());
  EXPECT_EQ((*cloned_f->tabulate_domains())->parent(), nullptr);
  XLS_ASSERT_OK(VerifyClone(*f->tabulate_domains(),
                            *cloned_f->tabulate_domains(), file_table));
}

}  // namespace
}  // namespace xls::dslx
