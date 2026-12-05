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

#include "xls/dslx/type_system/type.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/mangle.h"
#include "xls/ir/bits.h"

namespace xls::dslx {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

const Pos kFakePos(Fileno(0), 0, 0);
const Span kFakeSpan(kFakePos, kFakePos);

// Creates a struct type of the following form in the module, and returns the
// `StructType` for it:
//
// ```dslx
// struct S {
//   x: u8,
//   y: u1,
// }
// ```
//
// Note that the `StructType` has to refer to a `StructDef` AST node which is
// why this helper is needed.
StructType CreateSimpleStruct(Module& module) {
  std::vector<StructMemberNode*> ast_members;
  ast_members.emplace_back(module.Make<StructMemberNode>(
      kFakeSpan, module.Make<NameDef>(kFakeSpan, "x", nullptr), kFakeSpan,
      module.Make<BuiltinTypeAnnotation>(
          kFakeSpan, BuiltinType::kU8,
          module.GetOrCreateBuiltinNameDef(dslx::BuiltinType::kU8))));
  ast_members.emplace_back(module.Make<StructMemberNode>(
      kFakeSpan, module.Make<NameDef>(kFakeSpan, "y", nullptr), kFakeSpan,
      module.Make<BuiltinTypeAnnotation>(
          kFakeSpan, BuiltinType::kU1,
          module.GetOrCreateBuiltinNameDef(dslx::BuiltinType::kU1))));

  auto* struct_def = module.Make<StructDef>(
      kFakeSpan, module.Make<NameDef>(kFakeSpan, "S", nullptr),
      std::vector<ParametricBinding*>{}, ast_members, /*is_public=*/false);
  std::vector<std::unique_ptr<Type>> members;
  members.push_back(BitsType::MakeU8());
  members.push_back(BitsType::MakeU1());
  return StructType(std::move(members), *struct_def);
}

class TestCheckedTypeReferenceData final
    : public InterpValue::TypeReferenceData {
 public:
  explicit TestCheckedTypeReferenceData(std::shared_ptr<const Type> type)
      : type_(std::move(type)) {}

  bool IsSameSpecialization(
      const InterpValue::TypeReferenceData& other) const override {
    const auto* checked =
        dynamic_cast<const TestCheckedTypeReferenceData*>(&other);
    return checked != nullptr && type_->IsSameSpecialization(*checked->type_);
  }

  absl::StatusOr<std::string> GetSpecializationName() const override {
    return MangleType(*type_);
  }

 private:
  std::shared_ptr<const Type> type_;
};

TEST(TypeTest, TestU32) {
  BitsType t(false, 32);
  EXPECT_EQ("uN[32]", t.ToString());
  EXPECT_EQ("uN[32]", t.ToInlayHintString());
  EXPECT_EQ("ubits", t.GetDebugTypeName());
  EXPECT_EQ(false, t.is_signed());
  EXPECT_EQ(false, t.HasEnum());
  EXPECT_EQ(std::vector<TypeDim>{TypeDim::CreateU32(32)}, t.GetAllDims());
  EXPECT_EQ(t, *t.ToUBits());
  EXPECT_TRUE(IsBitsLikeWithNBitsAndSignedness(t, false, 32));
  EXPECT_FALSE(t.IsTuple());
}

// Verifies: Equivalent bits representations share specialization identity.
// Catches: Asymmetric equality or different names for equivalent types.
TEST(TypeTest, SpecializationNormalizesBitsRepresentationsSymmetrically) {
  BitsType bits(false, 8);
  ArrayType constructed(
      std::make_unique<BitsConstructorType>(TypeDim::CreateBool(false)),
      TypeDim::CreateU32(8));
  EXPECT_TRUE(bits.IsSameSpecialization(constructed));
  EXPECT_TRUE(constructed.IsSameSpecialization(bits));
  XLS_ASSERT_OK_AND_ASSIGN(std::string bits_name, MangleType(bits));
  XLS_ASSERT_OK_AND_ASSIGN(std::string constructed_name,
                           MangleType(constructed));
  EXPECT_EQ(bits_name, constructed_name);
  BitsConstructorType unsized(TypeDim::CreateBool(false));
  BitsType zero_width(false, 0);
  EXPECT_TRUE(unsized.IsSameSpecialization(zero_width));
  EXPECT_TRUE(zero_width.IsSameSpecialization(unsized));
  XLS_ASSERT_OK_AND_ASSIGN(std::string unsized_name, MangleType(unsized));
  XLS_ASSERT_OK_AND_ASSIGN(std::string zero_width_name, MangleType(zero_width));
  EXPECT_EQ(unsized_name, zero_width_name);
}

// Verifies: Cloning retains bindings absent from fields.
// Catches: Merging structs whose associated constants differ.
TEST(TypeTest, SpecializationRetainsPhantomNominalBindingsAndClones) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType first = CreateSimpleStruct(module);
  first.SetNominalTypeBindings({{"C", InterpValue::MakeU32(5)}});
  std::unique_ptr<StructType> second = CloneToUnique(first);
  second->SetNominalTypeBindings({{"C", InterpValue::MakeU32(6)}});

  EXPECT_EQ(first, *second);
  EXPECT_FALSE(first.IsSameSpecialization(*second));
  EXPECT_FALSE(second->IsSameSpecialization(first));
  XLS_ASSERT_OK_AND_ASSIGN(std::string first_name, MangleType(first));
  XLS_ASSERT_OK_AND_ASSIGN(std::string second_name, MangleType(*second));
  EXPECT_NE(first_name, second_name);
  std::unique_ptr<Type> clone = first.CloneToUnique();
  EXPECT_TRUE(first.IsSameSpecialization(*clone));
  EXPECT_THAT(MangleType(*clone), IsOkAndHolds(first_name));
}

TEST(TypeTest, NominalArrayBindingsCompareTheirEncodedSequences) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType original = CreateSimpleStruct(module);
  auto bind = [&](InterpValue value) {
    auto type = CloneToUnique(original);
    type->SetNominalTypeBindings({{"R", std::move(value)}});
    return type;
  };
  auto unsigned_range = bind(InterpValue::MakeSymbolicRange(
      InterpValue::MakeU8(128), InterpValue::MakeU8(127)));
  auto signed_range = bind(InterpValue::MakeSymbolicRange(
      InterpValue::MakeSBits(8, -128), InterpValue::MakeSBits(8, 127)));
  auto empty_array = bind(InterpValue::MakeArray({}).value());

  EXPECT_FALSE(unsigned_range->IsSameSpecialization(*signed_range));
  EXPECT_TRUE(unsigned_range->IsSameSpecialization(*empty_array));
  XLS_ASSERT_OK_AND_ASSIGN(std::string empty_name, MangleType(*empty_array));
  EXPECT_THAT(MangleType(*unsigned_range), IsOkAndHolds(empty_name));
  XLS_ASSERT_OK_AND_ASSIGN(std::string signed_name, MangleType(*signed_range));
  EXPECT_NE(empty_name, signed_name);

  const InterpValue one = InterpValue::MakeU8(1);
  const InterpValue two = InterpValue::MakeU8(2);
  auto ascending = bind(InterpValue::MakeArray({one, two}).value());
  auto descending = bind(InterpValue::MakeArray({two, one}).value());
  EXPECT_FALSE(ascending->IsSameSpecialization(*descending));
  XLS_ASSERT_OK_AND_ASSIGN(std::string ascending_name, MangleType(*ascending));
  XLS_ASSERT_OK_AND_ASSIGN(std::string descending_name,
                           MangleType(*descending));
  EXPECT_NE(ascending_name, descending_name);
}

TEST(TypeTest, NominalOversizedRangeComparisonDoesNotAbort) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType huge = CreateSimpleStruct(module);
  huge.SetNominalTypeBindings(
      {{"R",
        InterpValue::MakeSymbolicRange(InterpValue::MakeU64(0),
                                       InterpValue::MakeMaxValue(false, 64))}});
  auto empty = CloneToUnique(huge);
  empty->SetNominalTypeBindings({{"R", InterpValue::MakeArray({}).value()}});

  EXPECT_FALSE(huge.IsSameSpecialization(*empty));
  EXPECT_TRUE(huge.IsSameSpecialization(*huge.CloneToUnique()));
  EXPECT_FALSE(MangleType(huge).ok());
}

TEST(TypeTest, NominalDimensionsAreDerivedFromResolvedBindings) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType original = CreateSimpleStruct(module);
  std::vector<std::unique_ptr<Type>> members;
  for (const auto& member : original.members()) {
    members.push_back(member->CloneToUnique());
  }
  StructType type(std::move(members), original.nominal_type(),
                  {{"M", TypeDim::CreateU32(5)}});
  type.SetNominalTypeBindings(
      {{"M", InterpValue::MakeU32(6)}, {"N", InterpValue::MakeU32(10)}});
  auto dims = type.nominal_type_dims_by_identifier();
  ASSERT_EQ(dims.size(), 1);
  EXPECT_EQ(dims.at("M"), TypeDim::CreateU32(6));
  std::unique_ptr<StructType> clone = CloneToUnique(type);
  EXPECT_EQ(clone->nominal_type_dims_by_identifier(), dims);
  EXPECT_TRUE(clone->IsSameSpecialization(type));
}

// A checked Box<T> stores T as both a binding and a derived member type. The
// specialization name must include the binding once per nesting level.
TEST(TypeTest, NestedNominalSpecializationNamesGrowLinearly) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  auto* annotation = module.Make<BuiltinTypeAnnotation>(
      kFakeSpan, BuiltinType::kU32,
      module.GetOrCreateBuiltinNameDef(BuiltinType::kU32));
  auto* member = module.Make<StructMemberNode>(
      kFakeSpan, module.Make<NameDef>(kFakeSpan, "value", nullptr), kFakeSpan,
      annotation);
  auto* declaration = module.Make<StructDef>(
      kFakeSpan, module.Make<NameDef>(kFakeSpan, "Box", nullptr),
      std::vector<ParametricBinding*>{}, std::vector<StructMemberNode*>{member},
      /*is_public=*/false);

  std::shared_ptr<const Type> nested = std::make_shared<BitsType>(false, 32);
  XLS_ASSERT_OK_AND_ASSIGN(std::string name, MangleType(*nested));
  EXPECT_EQ(name, "u32_");
  std::optional<std::string::size_type> growth_per_level;
  for (int64_t depth = 1; depth <= 12; ++depth) {
    std::string::size_type previous_size = name.size();
    std::vector<std::unique_ptr<Type>> members;
    members.push_back(nested->CloneToUnique());
    auto box = std::make_shared<StructType>(std::move(members), *declaration);
    box->SetNominalTypeBindings(
        {{"T", InterpValue::MakeTypeReference(
                   annotation,
                   std::make_shared<TestCheckedTypeReferenceData>(nested))}});
    nested = std::move(box);
    XLS_ASSERT_OK_AND_ASSIGN(name, MangleType(*nested));
    std::string::size_type growth = name.size() - previous_size;
    if (!growth_per_level.has_value()) {
      growth_per_level = growth;
    }
    EXPECT_EQ(growth, *growth_per_level);
  }
  EXPECT_TRUE(nested->IsSameSpecialization(*nested->CloneToUnique()));
  auto* different_annotation = module.Make<BuiltinTypeAnnotation>(
      kFakeSpan, BuiltinType::kU16,
      module.GetOrCreateBuiltinNameDef(BuiltinType::kU16));
  std::unique_ptr<StructType> different = CloneToUnique(nested->AsStruct());
  different->SetNominalTypeBindings(
      {{"T", InterpValue::MakeTypeReference(
                 different_annotation,
                 std::make_shared<TestCheckedTypeReferenceData>(
                     std::make_shared<BitsType>(false, 16)))}});
  EXPECT_FALSE(nested->IsSameSpecialization(*different));
  EXPECT_FALSE(different->IsSameSpecialization(*nested));
  XLS_ASSERT_OK_AND_ASSIGN(std::string different_name, MangleType(*different));
  EXPECT_NE(name, different_name);
}

// Verifies: Defining module and declaration names are encoded unambiguously.
// Catches: Collisions caused by underscores or ambiguous identifier boundaries.
TEST(TypeTest, SpecializationFramesNominalIdentifiers) {
  FileTable file_table;
  Module first_module("a__b", /*fs_path=*/std::nullopt, file_table);
  Module second_module("a", /*fs_path=*/std::nullopt, file_table);
  auto make_enum = [](Module& module, std::string name) {
    auto* name_def = module.Make<NameDef>(kFakeSpan, std::move(name), nullptr);
    auto* def = module.Make<EnumDef>(kFakeSpan, name_def, /*type=*/nullptr,
                                     std::vector<EnumMember>{}, false);
    name_def->set_definer(def);
    return EnumType(*def, TypeDim::CreateU32(2), false, {});
  };
  EnumType first = make_enum(first_module, "C");
  EnumType second = make_enum(second_module, "b__C");
  EXPECT_FALSE(first.IsSameSpecialization(second));
  XLS_ASSERT_OK_AND_ASSIGN(std::string first_name, MangleType(first));
  XLS_ASSERT_OK_AND_ASSIGN(std::string second_name, MangleType(second));
  EXPECT_NE(first_name, second_name);
}

TEST(TypeTest, TestUnit) {
  TupleType t({});
  EXPECT_EQ("()", t.ToString());
  EXPECT_EQ("()", t.ToInlayHintString());
  EXPECT_EQ("tuple", t.GetDebugTypeName());
  EXPECT_EQ(false, t.HasEnum());
  EXPECT_TRUE(t.GetAllDims().empty());
  EXPECT_TRUE(t.IsTuple());
  EXPECT_FALSE(IsBitsLikeWithNBitsAndSignedness(t, false, 0));

  Type* generic_type = &t;
  EXPECT_TRUE(generic_type->IsTuple());
  EXPECT_EQ(&generic_type->AsTuple(), &t);
}

TEST(TypeTest, TestMetaUnit) {
  MetaType meta_t(std::make_unique<BitsType>(false, 32));
  EXPECT_TRUE(meta_t.IsMeta());

  Type* generic_type = &meta_t;
  EXPECT_FALSE(generic_type->IsTuple());
  EXPECT_EQ(&generic_type->AsMeta(), &meta_t);
}

TEST(TypeTest, TestTwoTupleOfStruct) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType s = CreateSimpleStruct(module);
  std::unique_ptr<TupleType> t2 =
      TupleType::Create2(s.CloneToUnique(), s.CloneToUnique());
  EXPECT_EQ("(S { x: uN[8], y: uN[1] }, S { x: uN[8], y: uN[1] })",
            t2->ToString());
  EXPECT_EQ("(S, S)", t2->ToInlayHintString());
  EXPECT_EQ("tuple", t2->GetDebugTypeName());
  EXPECT_FALSE(t2->HasEnum());
  EXPECT_TRUE(t2->HasStruct());
}

TEST(TypeTest, TestArrayOfStruct) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType s = CreateSimpleStruct(module);
  ArrayType a(s.CloneToUnique(), TypeDim::CreateU32(2));
  EXPECT_EQ("S { x: uN[8], y: uN[1] }[2]", a.ToString());
  EXPECT_EQ("S[2]", a.ToInlayHintString());
  EXPECT_EQ("array", a.GetDebugTypeName());
  EXPECT_FALSE(a.HasEnum());
  EXPECT_TRUE(a.HasStruct());
}

TEST(TypeTest, TestArrayOfU32) {
  ArrayType t(std::make_unique<BitsType>(false, 32), TypeDim::CreateU32(1));
  EXPECT_EQ("uN[32][1]", t.ToString());
  EXPECT_EQ("uN[32][1]", t.ToInlayHintString());
  EXPECT_EQ("array", t.GetDebugTypeName());
  EXPECT_EQ(false, t.HasEnum());
  std::vector<TypeDim> want_dims = {TypeDim::CreateU32(1),
                                    TypeDim::CreateU32(32)};
  EXPECT_EQ(want_dims, t.GetAllDims());
  EXPECT_FALSE(IsBitsLikeWithNBitsAndSignedness(t, false, 32));
}

TEST(TypeTest, TestEnum) {
  FileTable file_table;
  Module m("test", /*fs_path=*/std::nullopt, file_table);
  Pos fake_pos(Fileno(0), 0, 0);
  Span fake_span(fake_pos, fake_pos);
  auto* my_enum = m.Make<NameDef>(fake_span, "MyEnum", nullptr);
  auto* e = m.Make<EnumDef>(fake_span, my_enum, /*type=*/nullptr,
                            /*values=*/std::vector<EnumMember>{},
                            /*is_public=*/false);
  my_enum->set_definer(e);
  EnumType t(*e, /*bit_count=*/TypeDim::CreateU32(2),
             /*is_signed=*/false, {});
  EXPECT_TRUE(t.HasEnum());
  EXPECT_FALSE(t.HasStruct());
  EXPECT_EQ(std::vector<TypeDim>{TypeDim::CreateU32(2)}, t.GetAllDims());
  EXPECT_EQ("MyEnum", t.ToString());
  EXPECT_EQ("MyEnum", t.ToInlayHintString());
  EXPECT_EQ("<no-file>:MyEnum", t.ToStringFullyQualified(file_table));
}

TEST(TypeTest, FunctionTypeU32ToS32) {
  std::vector<std::unique_ptr<Type>> params;
  params.push_back(std::make_unique<BitsType>(false, 32));
  FunctionType t(std::move(params), std::make_unique<BitsType>(true, 32));
  EXPECT_EQ(1, t.GetParams().size());
  EXPECT_EQ("uN[32]", t.GetParams()[0]->ToString());
  EXPECT_EQ("sN[32]", t.return_type().ToString());
}

TEST(TypeTest, FromInterpValueSbits) {
  auto s8_m1 = InterpValue::MakeSBits(8, -1);
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Type> ct,
                           Type::FromInterpValue(s8_m1));
  EXPECT_EQ(ct->ToString(), "sN[8]");
  EXPECT_EQ(ct->ToInlayHintString(), "sN[8]");
}

TEST(TypeTest, FromInterpValueArrayU2) {
  auto v = InterpValue::MakeArray({
                                      InterpValue::MakeUBits(2, 0b10),
                                      InterpValue::MakeUBits(2, 0b01),
                                      InterpValue::MakeUBits(2, 0b11),
                                  })
               .value();
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Type> ct, Type::FromInterpValue(v));
  EXPECT_EQ(ct->ToString(), "uN[2][3]");
  EXPECT_THAT(ct->GetTotalBitCount(), IsOkAndHolds(TypeDim::CreateU32(6)));
}

TEST(TypeTest, FromInterpValueTupleEmpty) {
  auto v = InterpValue::MakeTuple({});
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Type> ct, Type::FromInterpValue(v));
  EXPECT_EQ(ct->ToString(), "()");
  EXPECT_TRUE(ct->IsUnit());
  EXPECT_THAT(ct->GetTotalBitCount(), IsOkAndHolds(TypeDim::CreateU32(0)));
}

TEST(TypeTest, FromInterpValueTupleOfTwoNumbers) {
  auto v = InterpValue::MakeTuple({
      InterpValue::MakeUBits(2, 0b10),
      InterpValue::MakeSBits(3, -1),
  });
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Type> ct, Type::FromInterpValue(v));
  EXPECT_EQ(ct->ToString(), "(uN[2], sN[3])");
  EXPECT_EQ(ct->ToInlayHintString(), "(uN[2], sN[3])");
  EXPECT_FALSE(ct->IsUnit());
  EXPECT_THAT(ct->GetTotalBitCount(), IsOkAndHolds(TypeDim::CreateU32(5)));
}

TEST(TypeTest, StructTypeGetTotalBitCount) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  StructType s = CreateSimpleStruct(module);
  EXPECT_THAT(s.GetTotalBitCount(), IsOkAndHolds(TypeDim::CreateU32(9)));
  EXPECT_THAT(s.GetAllDims(),
              ElementsAre(TypeDim::CreateU32(8), TypeDim::CreateU32(1)));
  EXPECT_FALSE(s.HasEnum());
}

TEST(TypeTest, EmptyStructTypeIsNotUnit) {
  FileTable file_table;
  std::filesystem::path fs_path = "relpath/to/test.x";
  Fileno fileno = file_table.GetOrCreate(fs_path.c_str());
  Module module("test", fs_path, file_table);
  Span fake_span(Pos(fileno, 0, 0), Pos(fileno, 0, 0));
  auto* struct_def = module.Make<StructDef>(
      fake_span, module.Make<NameDef>(fake_span, "S", nullptr),
      std::vector<ParametricBinding*>{}, std::vector<StructMemberNode*>{},
      /*is_public=*/false);
  std::vector<std::unique_ptr<Type>> members;
  StructType s(std::move(members), *struct_def);
  EXPECT_THAT(s.GetTotalBitCount(), IsOkAndHolds(TypeDim::CreateU32(0)));
  EXPECT_TRUE(s.GetAllDims().empty());
  EXPECT_FALSE(s.HasEnum());
  EXPECT_TRUE(s.HasStruct());
  EXPECT_FALSE(s.IsUnit());
  EXPECT_EQ(s.ToString(), "S {}");
  EXPECT_EQ(s.ToInlayHintString(), "S");
  EXPECT_EQ(s.ToStringFullyQualified(file_table), "relpath/to/test.x:S {}");
}

// -- TypeDimTest

TEST(TypeDimTest, TestArithmetic) {
  auto two = TypeDim::CreateU32(2);
  auto three = TypeDim::CreateU32(3);
  auto five = TypeDim::CreateU32(5);
  auto six = TypeDim::CreateU32(6);
  EXPECT_THAT(two.Add(three), IsOkAndHolds(five));
  EXPECT_THAT(two.Mul(three), IsOkAndHolds(six));
}

TEST(TypeDimTest, TestGetAs64BitsU64) {
  EXPECT_THAT(TypeDim::GetAs64Bits(InterpValue::MakeUBits(
                  /*bit_count=*/64, static_cast<uint64_t>(-1))),
              IsOkAndHolds(int64_t{-1}));
}

TEST(TypeDimTest, TestGetAs64BitsU128) {
  EXPECT_THAT(
      TypeDim::GetAs64Bits(
          InterpValue::MakeBits(/*is_signed=*/false, Bits::AllOnes(128))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("cannot be represented as an unsigned 64-bit value")));
}

TEST(TypeDimTest, TestGetAs64BitsS128) {
  EXPECT_THAT(TypeDim::GetAs64Bits(InterpValue::MakeBits(/*is_signed=*/true,
                                                         Bits::AllOnes(128))),
              IsOkAndHolds(-1));
}

TEST(TypeTest, TestEqualityOfBitsConstructorType) {
  BitsConstructorType bct_unsigned0(TypeDim::CreateBool(false));
  BitsConstructorType bct_unsigned1(TypeDim::CreateBool(false));
  BitsConstructorType bct_signed0(TypeDim::CreateBool(true));
  BitsConstructorType bct_signed1(TypeDim::CreateBool(true));
  EXPECT_EQ(bct_unsigned0, bct_unsigned1);
  EXPECT_EQ(bct_signed0, bct_signed1);
  EXPECT_NE(bct_unsigned0, bct_signed0);
  EXPECT_NE(bct_unsigned1, bct_signed1);
}

TEST(TypeTest, TestEqualityOfBitsConstructorTypeArrays) {
  BitsConstructorType bct_unsigned0(TypeDim::CreateBool(false));
  BitsConstructorType bct_unsigned1(TypeDim::CreateBool(false));

  BitsConstructorType bct_signed0(TypeDim::CreateBool(true));
  BitsConstructorType bct_signed1(TypeDim::CreateBool(true));

  ArrayType array_u8_0(bct_unsigned0.CloneToUnique(), TypeDim::CreateU32(8));
  ArrayType array_s8_0(bct_signed0.CloneToUnique(), TypeDim::CreateU32(8));

  ArrayType array_u8_1(bct_unsigned1.CloneToUnique(), TypeDim::CreateU32(8));
  ArrayType array_s8_1(bct_signed1.CloneToUnique(), TypeDim::CreateU32(8));

  EXPECT_EQ(array_u8_0, array_u8_1);
  EXPECT_EQ(array_s8_0, array_s8_1);
  EXPECT_NE(array_u8_0, array_s8_0);
  EXPECT_NE(array_u8_1, array_s8_1);
}

}  // namespace
}  // namespace xls::dslx
