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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/typecheck_test_utils.h"
#include "xls/dslx/type_system_v2/builtin_trait_deriver.h"
#include "xls/dslx/type_system_v2/matchers.h"
#include "xls/dslx/type_system_v2/trait_deriver_dispatcher.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"

namespace xls::dslx {
namespace {

class HasNonzeroFooFieldDeriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(
      Module& module, const Trait& trait, const StructDefBase& struct_def,
      const StructTypeBase&, const Function& function) override {
    Param* self_param = function.params()[0];
    Expr* self = module.Make<NameRef>(Span::None(), self_param->identifier(),
                                      self_param->name_def());
    Expr* attr = module.Make<Attr>(Span::None(), self, "foo");
    Expr* zero = module.Make<Number>(Span::None(), "0", NumberKind::kOther,
                                     nullptr, false);
    Expr* ne = module.Make<Binop>(Span::None(), BinopKind::kNe, attr, zero,
                                  Span::None(), false);
    Statement* statement = module.Make<Statement>(ne);
    return module.Make<StatementBlock>(Span::None(),
                                       std::vector<Statement*>{statement},
                                       /*trailing_semi=*/false);
  }
};

class ContainsDeriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(
      Module& module, const Trait& trait, const StructDefBase& struct_def,
      const StructTypeBase&, const Function& function) override {
    std::optional<Expr*> expr;
    if (struct_def.members().empty()) {
      expr = module.Make<Number>(Span::None(), "false", NumberKind::kBool,
                                 CreateBoolAnnotation(module, Span::None()),
                                 false);
    } else {
      Param* self_param = function.params()[0];
      Param* value_param = function.params()[1];
      Expr* self = module.Make<NameRef>(Span::None(), self_param->identifier(),
                                        self_param->name_def());
      Expr* arg = module.Make<NameRef>(Span::None(), value_param->identifier(),
                                       value_param->name_def());
      for (const std::string& next : struct_def.GetMemberNames()) {
        Expr* attr = module.Make<Attr>(Span::None(), self, next);
        Expr* next_clause = module.Make<Binop>(Span::None(), BinopKind::kEq,
                                               attr, arg, Span::None(), false);
        if (expr.has_value()) {
          expr = module.Make<Binop>(Span::None(), BinopKind::kOr, *expr,
                                    next_clause, Span::None(), false);
        } else {
          expr = next_clause;
        }
      }
    }
    Statement* statement = module.Make<Statement>(*expr);
    return module.Make<StatementBlock>(Span::None(),
                                       std::vector<Statement*>{statement},
                                       /*trailing_semi=*/false);
  }
};

class HasArrayOfSize3Deriver : public TraitDeriver {
 public:
  absl::StatusOr<StatementBlock*> DeriveFunctionBody(
      Module& module, const Trait& trait, const StructDefBase& struct_def,
      const StructTypeBase& struct_type, const Function& function) override {
    Expr* result = nullptr;
    for (const std::unique_ptr<Type>& member : struct_type.members()) {
      if (member->IsArray()) {
        XLS_ASSIGN_OR_RETURN(int64_t size,
                             member->AsArray().size().GetAsInt64());
        if (size == 3) {
          result = module.Make<Number>(Span::None(), "true", NumberKind::kBool,
                                       nullptr, false);
        }
      }
    }

    if (result == nullptr) {
      result = module.Make<Number>(Span::None(), "false", NumberKind::kBool,
                                   nullptr, false);
    }

    Statement* statement = module.Make<Statement>(result);
    return module.Make<StatementBlock>(Span::None(),
                                       std::vector<Statement*>{statement},
                                       /*trailing_semi=*/false);
  }
};

std::unique_ptr<TraitDeriver> CreateTestDeriver() {
  auto dispatcher = std::make_unique<TraitDeriverDispatcher>();
  dispatcher->SetHandler("HasNonzeroFooField", "has_nonzero_foo",
                         std::make_unique<HasNonzeroFooFieldDeriver>());
  dispatcher->SetHandler("Contains", "contains",
                         std::make_unique<ContainsDeriver>());
  dispatcher->SetHandler("HasArrayOfSize3", "has_array_of_size_3",
                         std::make_unique<HasArrayOfSize3Deriver>());
  return dispatcher;
}

TEST(TypecheckV2TraitTest, DeriveContains) {
  XLS_ASSERT_OK(TypecheckV2(R"(
trait Contains {
  fn contains(self, val: u32) -> bool;
}

#[derive(Contains)]
struct Foo {
  a: u32,
  foo: u32,
  c: u32
}

const_assert!(Foo {a: 5, foo: 6, c: 0}.contains(5));
const_assert!(Foo {a: 5, foo: 6, c: 0}.contains(6));
const_assert!(Foo {a: 0, foo: 5, c: 0}.contains(5));
const_assert!(!zero!<Foo>().contains(5));
)",
                            CreateTestDeriver()));
}

TEST(TypecheckV2TraitTest, DeriveMultiTraits) {
  XLS_ASSERT_OK(TypecheckV2(R"(
trait Contains {
  fn contains(self, val: u32) -> bool;
}

trait HasNonzeroFooField {
  fn has_nonzero_foo(self) -> bool;
}

#[derive(Contains, HasNonzeroFooField)]
struct Foo {
  a: u32,
  foo: u32,
  c: u32
}

const_assert!(Foo {a: 5, foo: 6, c: 0}.contains(5));
const_assert!(Foo {a: 1, foo: 5, c: 0}.has_nonzero_foo());
const_assert!(!zero!<Foo>().has_nonzero_foo());
)",
                            CreateTestDeriver()));
}

TEST(TypecheckV2TraitTest, DeriveUnknownTrait) {
  EXPECT_THAT(TypecheckV2(R"(
#[derive(Foobar)]
struct Foo {
  a: u32,
}

impl Foo {}

const C = Foo { a: 5 }.foobar();
)",
                          CreateTestDeriver()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unknown trait: `Foobar`")));
}

TEST(TypecheckV2TraitTest, DeriveClashingFunction) {
  EXPECT_THAT(
      TypecheckV2(R"(
trait Contains {
  fn contains(self, val: u32) -> bool;
}

#[derive(Contains)]
struct Foo {
  a: u32,
}

impl Foo {
    fn contains(self, val: u32) -> bool { true }
}

const_assert!(Foo { a: 3 }.contains(3));
)",
                  CreateTestDeriver()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Attempting to derive conflicting function `contains` "
                         "from trait `Contains`")));
}

TEST(TypecheckV2TraitTest, DeriveCoexistingWithHandwrittenImpl) {
  XLS_ASSERT_OK(TypecheckV2(R"(
trait Contains {
  fn contains(self, val: u32) -> bool;
}

#[derive(Contains)]
struct Foo {
  a: u32,
}

impl Foo {
    fn get_a_verbosely(self) -> u32 { self.a }
    fn check_contains_verbosely(self, val: u32) -> bool { self.contains(val) }
}

const F = Foo { a: 3 };
const_assert!(F.contains(3));
const_assert!(F.get_a_verbosely() == 3);
const_assert!(F.check_contains_verbosely(3));
)",
                            CreateTestDeriver()));
}

TEST(TypecheckV2TraitTest, DeriveHasArrayOfSize3) {
  XLS_ASSERT_OK(TypecheckV2(R"(
trait HasArrayOfSize3 {
  // Based on static knowledge of the concrete struct type.
  fn has_array_of_size_3(self) -> bool;
}

#[derive(HasArrayOfSize3)]
struct Foo<N: u32> {
  a: u32,
  b: u32[N],
  c: u32
}

#[derive(HasArrayOfSize3)]
struct Bar {
  field: s64[3]
}

const F1 = Foo {a: 5, b: [1], c: 0};
const F2 = Foo {a: 5, b: [1, 2, 3], c: 0};
const F3 = Bar { field: [1, 2, 3] };

const_assert!(!F1.has_array_of_size_3());
const_assert!(F2.has_array_of_size_3());
const_assert!(F3.has_array_of_size_3());
)",
                            CreateTestDeriver()));
}

TEST(TypecheckV2TraitTest, ToBitsSimple) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo {
  a: u32,
}

#[derive(ToBits)]
struct Bar {
  a: s16,
  b: u8
}

const F1 = Foo {a: 5};
const F2 = Bar {a: 10, b: 1};

const_assert!(F1.to_bits() == u32:5);
const_assert!(F2.to_bits() == (u16:10 ++ u8:1));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsWithTuple) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo {
  a: u32,
  b: (s8, u64)
}

const F1 = Foo {a: 5, b: (-1, 0xfffffff)};
const F2 = Foo {a: 5, b: (60, 12345)};

const_assert!(F1.to_bits() == (u32:5 ++ u8:0xff ++ u64:0xfffffff));
const_assert!(F2.to_bits() == (u32:5 ++ u8:60 ++ u64:12345));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsWithNestedEmptyTuple) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo { a: ((), bool) }

const_assert!(Foo { a: ((), true) }.to_bits() == u1:1);
const_assert!(Foo { a: ((), false) }.to_bits() == u1:0);
)"));
}

TEST(TypecheckV2TraitTest, ToBitsWithEnum) {
  XLS_ASSERT_OK(TypecheckV2(R"(
enum E : u8 {
  A = 10
}

#[derive(ToBits)]
struct Foo {
  a: u32,
  b: E
}

const F = Foo {a: 5, b: E::A};

const_assert!(F.to_bits() == (u32:5 ++ u8:10));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsWithArray) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo {
  a: u32,
  b: u8[3]
}

const F = Foo {a: 5, b: [5, 6, 7]};

const_assert!(F.to_bits() == (u32:5 ++ u8:5 ++ u8:6 ++ u8:7));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsWithArrayOfSingletonTuples) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo { a: (bool,)[2] }

const F = Foo { a: [(true,), (false,)] };
const_assert!(F.to_bits() == u2:0b10);
)"));
}

TEST(TypecheckV2TraitTest, ToBitsWithSubStruct) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo {
  a: u32,
  b: u8[3]
}

#[derive(ToBits)]
struct Bar {
  f: Foo,
  g: s64
}

const B = Bar {f: Foo { a: 5, b: [5, 6, 7] }, g: 0xfffffffff};

const_assert!(B.to_bits() ==
    (u32:5 ++ u8:5 ++ u8:6 ++ u8:7 ++ u64:0xfffffffff));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsOnImportedStruct) {
  constexpr std::string_view kImported = R"(
#[derive(ToBits)]
pub struct Foo {
  a: u32,
  b: u8[3]
}

#[derive(ToBits)]
pub struct Bar {
  f: Foo,
  g: s64
}
)";
  constexpr std::string_view kProgram = R"(
import imported;

const B1 = imported::Bar {
    f: imported::Foo { a: 5, b: [5, 6, 7] }, g: 0xfffffffff};
const B2 = imported::Bar {
    f: imported::Foo { a: 5, b: [5, 6, 7] }, g: 0xffffffff1};

const_assert!(B1.to_bits() ==
    (u32:5 ++ u8:5 ++ u8:6 ++ u8:7 ++ u64:0xfffffffff));
const_assert!(B2.to_bits() ==
    (u32:5 ++ u8:5 ++ u8:6 ++ u8:7 ++ u64:0xffffffff1));
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  XLS_EXPECT_OK(TypecheckV2(kProgram, "main", &import_data));
}

TEST(TypecheckV2TraitTest, ToBitsWithUnsupportedSubStruct) {
  EXPECT_THAT(R"(
struct Foo {
  a: u32,
  b: u8[3]
}

#[derive(ToBits)]
struct Bar {
  f: Foo,
  g: s64
}

const B = Bar {f: Foo { a: 5, b: [5, 6, 7] }, g: 0xfffffffff};

const_assert!(B.to_bits() ==
    (u32:5 ++ u8:5 ++ u8:6 ++ u8:7 ++ u64:0xfffffffff));
)",
              TypecheckFails(
                  HasSubstr("No function `to_bits` on object of type: `Foo`")));
}

TEST(TypecheckV2TraitTest, ToBitsWithManuallySupportedSubStruct) {
  XLS_EXPECT_OK(TypecheckV2(R"(
struct Foo {
  a: u32,
  b: u8[3]
}

impl Foo {
  fn to_bits(self) -> uN[56] {
    self.b[2] ++ self.a ++ self.b[0] ++ self.b[1]
  }
}

#[derive(ToBits)]
struct Bar {
  f: Foo,
  g: s64
}

const B = Bar {f: Foo { a: 5, b: [5, 6, 7] }, g: 0xfffffffff};

const_assert!(B.to_bits() ==
    (u8:7 ++ u32:5 ++ u8:5 ++ u8:6 ++ u64:0xfffffffff));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsOnParametricStruct) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo<N: u32> {
  a: uN[N],
  b: u32[N]
}

const F1 = Foo {a: u4:2, b: [1, 2, 3, 4]};
const F2 = Foo {a: u2:1, b: [1000, 2000]};

const_assert!(F1.to_bits() == (u4:2 ++ u32:1 ++ u32:2 ++ u32:3 ++ u32:4));
const_assert!(F2.to_bits() == (u2:1 ++ u32:1000 ++ u32:2000));
)"));
}

TEST(TypecheckV2TraitTest, ToBitsOnEmptyStruct) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo {}

const_assert!(Foo{}.to_bits() == bits[0]:0);
)"));
}

TEST(TypecheckV2TraitTest, MapToBits) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo<N: u32> {
  a: uN[N],
  b: u32[N]
}

const F1 = Foo {a: u4:2, b: [1, 2, 3, 4]};
const F2 = Foo {a: u4:1, b: [0, 1, 1000, 2000]};

const_assert!(map([F1, F2], Foo<4>::to_bits) == [F1.to_bits(), F2.to_bits()]);
)"));
}

TEST(TypecheckV2TraitTest, SpawnOnStructFails) {
  EXPECT_THAT(TypecheckV2(R"(
#[derive(Spawn)]
struct Foo {
  a: u32,
}

fn main() {
  Foo { a: 0 }.spawn();
}
)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Trait `Spawn` is only supported on procs, "
                                 "but struct `Foo` attempted to derive it")));
}

TEST(TypecheckV2TraitTest, ToBitsOnProcFails) {
  EXPECT_THAT(TypecheckV2(R"(
#[derive(ToBits)]
proc Foo {}

impl Foo {
  fn new() -> Self {
    Foo {}
  }
}

fn main() {
  Foo::new().to_bits();
}
)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Trait `ToBits` is only supported on structs, "
                                 "but proc `Foo` attempted to derive it")));
}

TEST(TypecheckV2TraitTest, FromBitsUsesMostSignificantFieldFirst) {
  XLS_ASSERT_OK(TypecheckV2(R"(
enum E : s2 { A = -2, B = -1, C = 0, D = 1 }

#[derive(FromBits)]
struct Foo { a: s3, b: (E, u2)[2], c: bool }

const F = Foo::from_bits(u12:0b101_1001_0110_1);
const_assert!(F == Foo { a: -3, b: [(E::A, 1), (E::D, 2)], c: true });
)"));
}

TEST(TypecheckV2TraitTest, FromBitsWithEmptyAggregates) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits, FromBits)]
struct Empty {}

#[derive(ToBits, FromBits)]
struct Foo { a: ((), bool), b: Empty, c: u8[0] }

const_assert!(Empty::from_bits(bits[0]:0) == Empty {});
const F = Foo { a: ((), true), b: Empty {}, c: u8[0]:[] };
const_assert!(Foo::from_bits(F.to_bits()) == F);
)"));
}

TEST(TypecheckV2TraitTest, FromBitsWithImportedParametricStruct) {
  constexpr std::string_view kImported = R"(
pub enum Flag : u1 { OFF = 0, ON = 1 }

#[derive(ToBits, FromBits)]
pub struct Word<N: u32> { value: uN[N] }
)";
  constexpr std::string_view kProgram = R"(
import imported;

#[derive(ToBits, FromBits)]
struct Foo<N: u32> { flag: imported::Flag, words: imported::Word<N>[2] }

const F = Foo<3>::from_bits(u7:0b1_010_110);
const_assert!(F.flag == imported::Flag::ON);
const_assert!(F.words[0].value == 2);
const_assert!(F.words[1].value == 6);
const_assert!(Foo<4>::from_bits(u9:0x182).to_bits() == u9:0x182);
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_ASSERT_OK(TypecheckV2(kImported, "imported", &import_data));
  XLS_ASSERT_OK(TypecheckV2(kProgram, "main", &import_data));
}

TEST(TypecheckV2TraitTest, FromBitsWithEnumParametric) {
  XLS_ASSERT_OK(TypecheckV2(R"(
enum Mode : u1 { A = 0, B = 1 }

#[derive(ToBits, FromBits)]
struct Word<M: Mode> { value: u4 }

#[derive(ToBits, FromBits)]
struct Packet { data: Word<Mode::B> }

const P = Packet::from_bits(u4:11);
const_assert!(P.data == Word<Mode::B> { value: 11 });
const_assert!(P.to_bits() == u4:11);
)"));
}

TEST(TypecheckV2TraitTest, FromBitsCallsManualDecoder) {
  XLS_ASSERT_OK(TypecheckV2(R"(
struct Child { a: u4, b: u4 }

impl Child {
  fn to_bits(self) -> u8 { self.b ++ self.a }
  fn from_bits(x: u8) -> Self { Child { a: x[0+:u4], b: x[4+:u4] } }
}

#[derive(ToBits, FromBits)]
struct Foo { child: Child }

const F = Foo::from_bits(u8:0x12);
const_assert!(F.child == Child { a: 2, b: 1 });
const_assert!(F.to_bits() == u8:0x12);
)"));
}

TEST(TypecheckV2TraitTest, FromBitsRejectsEnumMissingLastValue) {
  EXPECT_THAT(
      R"(
enum E : u2 { A = 0, B = 1, C = 2 }

#[derive(FromBits)]
struct Foo { e: E }

const F = Foo::from_bits(0);
)",
      TypecheckFails(
          HasSubstr("Cannot derive `FromBits` for `Foo`: enum `E` in field `e` "
                    "does not cover all 2-bit patterns.")));
}

TEST(TypecheckV2TraitTest, FromBitsRejectsSparseEnumInManuallyDecodedStruct) {
  EXPECT_THAT(
      R"(
enum E : u2 { A = 0, B = 3 }

struct Child { e: E }

impl Child {
  fn from_bits(_x: u2) -> Self { Child { e: E::A } }
}

#[derive(FromBits)]
struct Foo { nested: (bool, Child[2]) }

const F = Foo::from_bits(0);
)",
      TypecheckFails(HasSubstr(
          "Cannot derive `FromBits` for `Foo`: enum `E` in field `nested` "
          "does not cover all 2-bit patterns.")));
}

TEST(TypecheckV2TraitTest, FromBitsRejectsDuplicateEncodingsHidingGap) {
  EXPECT_THAT(
      R"(
enum E : u2 { A = 0, B = 1, C = 1, D = 3 }

#[derive(FromBits)]
struct Foo { e: E }

const F = Foo::from_bits(0);
)",
      TypecheckFails(
          HasSubstr("Cannot derive `FromBits` for `Foo`: enum `E` in field `e` "
                    "does not cover all 2-bit patterns.")));
}

TEST(TypecheckV2TraitTest, FromBitsRejectsWideSparseEnum) {
  EXPECT_THAT(
      R"(
enum E : uN[65] { A = 0, B = 1 }

#[derive(FromBits)]
struct Foo { e: E }

const F = Foo::from_bits(0);
)",
      TypecheckFails(
          HasSubstr("Cannot derive `FromBits` for `Foo`: enum `E` in field `e` "
                    "does not cover all 65-bit patterns.")));
}

TEST(TypecheckV2TraitTest, DefaultSimple) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits, Default)]
struct Foo {
  a: u32,
  b: s8,
  c: bool,
  d: (u2, u8),
}

#[derive(Default)]
struct Big {
  a: u16[1024],
  b: (u2, u8[0]),
}

#[derive(Default)]
struct Empty {}

const_assert!(Foo::default() == Foo { a: 0, b: 0, c: false, d: (0, 0) });
const_assert!(Foo::default().to_bits() == 0);
const_assert!(Big::default() == zero!<Big>());
const_assert!(Empty::default() == Empty {});
)"));
}

TEST(TypecheckV2TraitTest, DefaultUsesNestedDefaults) {
  XLS_ASSERT_OK(TypecheckV2(R"(
struct Leaf {
  x: u8,
}

impl Leaf {
  fn default() -> Self { Leaf { x: 7 } }
}

#[derive(Default)]
struct Middle {
  leaf: Leaf,
  leaves: Leaf[2],
}

#[derive(Default)]
struct Top {
  middle: Middle,
  pair: (u4, Leaf),
  row: (u8, Leaf[3]),
  grid: Leaf[2][3],
}

const T = Top::default();
const_assert!(T.middle.leaf.x == 7);
const_assert!(T.middle.leaves == [Leaf { x: 7 }, Leaf { x: 7 }]);
const_assert!(T.pair == (u4:0, Leaf { x: 7 }));
const_assert!(T.row.1[2].x == 7);
const_assert!(T.grid[2][1].x == 7);
const_assert!(zero!<Top>().middle.leaf.x == 0);
)"));
}

TEST(TypecheckV2TraitTest, DefaultOnStructArrays) {
  XLS_ASSERT_OK(TypecheckV2(R"(
struct Leaf {
  x: u8,
}

impl Leaf {
  fn default() -> Self { Leaf { x: 7 } }
}

#[derive(Default)]
struct Arrays {
  none: Leaf[0],
  one: Leaf[1],
  many: Leaf[65536],
}

const A = Arrays::default();
const_assert!(A.none == Leaf[0]:[]);
const_assert!(A.one == [Leaf { x: 7 }]);
const_assert!(A.many[65535].x == 7);
)"));
}

TEST(TypecheckV2TraitTest, DefaultWithTypeAliases) {
  XLS_ASSERT_OK(TypecheckV2(R"(
struct Inner<M: u32> {
  v: uN[M],
}

impl Inner<M> {
  fn default() -> Self { Inner { v: all_ones!<uN[M]>() } }
}

type Inner4 = Inner<4>;
type Pair = Inner<4>[2];

#[derive(Default)]
struct Foo {
  a: u16,
  b: Inner4,
  c: Pair,
}

type FooAlias = Foo;

const_assert!(FooAlias::default() ==
    Foo { a: 0, b: Inner { v: 15 }, c: [Inner { v: 15 }, Inner { v: 15 }] });
)"));
}

TEST(TypecheckV2TraitTest, DefaultOnParametricStruct) {
  XLS_ASSERT_OK(TypecheckV2(R"(
struct Inner<M: u32> {
  v: uN[M],
}

impl Inner<M> {
  fn default() -> Self { Inner { v: all_ones!<uN[M]>() } }
}

#[derive(Default)]
struct Leaf {
  x: u8,
}

#[derive(Default)]
struct Foo<N: u32> {
  values: u32[N],
  inners: Inner<N>[N],
  leaf: Leaf,
}

const_assert!(Foo<2>::default() == Foo<2> {
    values: [0, 0], inners: [Inner { v: 3 }, Inner { v: 3 }], leaf: Leaf { x: 0 } });
const_assert!(Foo<3>::default().inners[2].v == 7);

#[derive(Default)]
struct Bar<N: u32> {
  x: uN[N],
}

fn MakeBar<N: u32>() -> Bar<N> {
  Bar<N>::default()
}

const_assert!(MakeBar<8>().x == u8:0);
const_assert!(MakeBar<64>().x == u64:0);
)"));
}

TEST(TypecheckV2TraitTest, DefaultOnGenericStruct) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#![feature(generics)]

struct Inner<M: u32> {
  v: uN[M],
}

impl Inner<M> {
  fn default() -> Self { Inner { v: all_ones!<uN[M]>() } }
}

#[derive(Default)]
struct Wrapper<T: type> {
  value: T,
}

const_assert!(Wrapper<Inner<4>>::default().value.v == 15);

#[derive(Default)]
struct Complex<T: type, N: u32> {
  x: T[N],
}

const_assert!(Complex<u8, 2>::default().x == u8[2]:[0, 0]);
)"));
}

TEST(TypecheckV2TraitTest, DefaultOnImportedStruct) {
  constexpr std::string_view kImported = R"(
pub struct Child {
  x: u32,
}

impl Child {
  pub fn default() -> Self { Child { x: 5 } }
}

#[derive(Default)]
pub struct Parent<N: u32> {
  child: Child,
  values: uN[N],
}

pub const W = u32:4;
pub type Parents = Parent<W>[2];
)";
  constexpr std::string_view kProgram = R"(
import imported;

#[derive(Default)]
struct Local {
  parent: imported::Parent<4>,
  parents: imported::Parents,
  child: imported::Child,
}

const_assert!(Local::default().parent.child.x == 5);
const_assert!(Local::default().parents[1].child.x == 5);
const_assert!(Local::default().child.x == 5);
)";
  ImportData import_data = CreateImportDataForTest();
  XLS_EXPECT_OK(TypecheckV2(kImported, "imported", &import_data).status());
  XLS_EXPECT_OK(TypecheckV2(kProgram, "main", &import_data));
}

TEST(TypecheckV2TraitTest, DefaultDerivedLazily) {
  XLS_ASSERT_OK(TypecheckV2(R"(
enum E : u2 {
  A = 0,
}

#[derive(Default)]
struct Foo {
  e: E,
}

impl Foo {
  const LIMIT = u32:5;
}

const_assert!(Foo::LIMIT == 5);
)"));
}

TEST(TypecheckV2TraitTest, ExplicitHelperDoesNotDeriveDefault) {
  XLS_ASSERT_OK(TypecheckV2(R"(
enum E: u2 { A = 0 }

#[derive(Default)]
struct Foo { e: E }

impl Foo {
  fn helper() -> u32 { u32:42 }
}

const_assert!(Foo::helper() == u32:42);
)"));
}

TEST(TypecheckV2TraitTest, ExplicitHelperDoesNotDeriveToBits) {
  XLS_ASSERT_OK(TypecheckV2(R"(
#[derive(ToBits)]
struct Foo { t: token }

impl Foo {
  fn helper() -> u32 { u32:42 }
}

const_assert!(Foo::helper() == u32:42);
)"));
}

TEST(TypecheckV2TraitTest, DefaultWithFieldLackingDefaultFails) {
  EXPECT_THAT(R"(
struct Child {
  x: u32,
}

#[derive(Default)]
struct Parent {
  child: Child,
}

const P = Parent::default();
)",
              TypecheckFails(
                  HasSubstr("Struct 'Child' has no impl defining 'default'")));
}

TEST(TypecheckV2TraitTest, DefaultWithEnumFieldFails) {
  EXPECT_THAT(R"(
enum E : u2 {
  A = 0,
}

#[derive(Default)]
struct Foo {
  e: (u8, E),
}

const F = Foo::default();
)",
              TypecheckFails(HasSubstr(
                  "Cannot derive `Default` for `Foo`: field `e` has type "
                  "`(uN[8], E)`, which does not implement `Default`.")));
}

TEST(TypecheckV2TraitTest, DefaultDerivedAndExplicitFails) {
  EXPECT_THAT(TypecheckV2(R"(
#[derive(Default)]
struct Foo {
  a: u32,
}

impl Foo {
  fn default() -> Self { Foo { a: 1 } }
}

const F = Foo::default();
)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Attempting to derive conflicting function "
                                 "`default` from trait `Default`")));
}

TEST(TypecheckV2TraitTest, DefaultOnProcFails) {
  EXPECT_THAT(TypecheckV2(R"(
#[derive(Default)]
proc Foo {}

impl Foo {
  fn new() -> Self {
    Foo {}
  }
}

fn main() {
  let f = Foo::default();
}
)"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Trait `Default` is only supported on "
                                 "structs, but proc `Foo` attempted to "
                                 "derive it")));
}

}  // namespace
}  // namespace xls::dslx
