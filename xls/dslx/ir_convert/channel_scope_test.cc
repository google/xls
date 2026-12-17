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

#include "xls/dslx/ir_convert/channel_scope.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xls/common/proto_test_utils.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/proc_id.h"
#include "xls/dslx/frontend/proc_test_utils.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/ir_convert/conversion_info.h"
#include "xls/dslx/ir_convert/convert_options.h"
#include "xls/dslx/ir_convert/proc_scoped_channel_scope.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/package.h"

namespace xls::dslx {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::xls::proto_testing::EqualsProto;

constexpr std::string_view kPackageName = "the_package";

// TODO: https://github.com/google/xls/issues/2078 - remove the parameter
// and only test with lowering to proc-scoped channels.
class ChannelScopeTest : public ::testing::TestWithParam<bool> {
 public:
  void SetUp() override {
    options_.lower_to_proc_scoped_channels = GetParam();
    conv_.package = std::make_unique<Package>(kPackageName);
    import_data_ = std::make_unique<ImportData>(CreateImportDataForTest());
    module_ = std::make_unique<Module>("test", /*fs_path=*/std::nullopt,
                                       import_data_->file_table());
    XLS_ASSERT_OK_AND_ASSIGN(
        type_info_,
        type_info_owner_.New(import_data_->file_table(), TypeInfo::kRootName));
    scope_ =
        std::make_unique<ChannelScope>(&conv_, import_data_.get(), options_);
    scope_->EnterFunctionContext(type_info_, bindings_);
  }

 protected:
  TypeAnnotation* GetU32TypeAnnotation() {
    BuiltinType builtin_type = BuiltinTypeFromString("u32").value();
    TypeAnnotation* type_annot = module_->Make<BuiltinTypeAnnotation>(
        Span::Fake(), builtin_type,
        module_->GetOrCreateBuiltinNameDef(builtin_type));
    type_info_->SetItem(type_annot, MetaType(BitsType::MakeU32()));
    return type_annot;
  }

  ChannelDecl* MakeU32ChannelDecl(
      std::string_view name,
      const std::optional<std::vector<Expr*>>& dims = std::nullopt) {
    TypeAnnotation* data_type_annot = GetU32TypeAnnotation();
    type_info_->SetItem(data_type_annot, MetaType(BitsType::MakeU32()));
    String* name_expr = module_->Make<String>(Span::Fake(), name);
    return module_->Make<ChannelDecl>(Span::Fake(), data_type_annot, dims,
                                      /*channel_metadata=*/std::monostate{},
                                      *name_expr);
  }

  Param* MakeU32Param(
      std::string_view name, ChannelDirection direction,
      const std::optional<std::vector<Expr*>>& dims = std::nullopt) {
    TypeAnnotation* data_type_annot = GetU32TypeAnnotation();
    type_info_->SetItem(data_type_annot, MetaType(BitsType::MakeU32()));
    NameDef* name_def =
        module_->Make<NameDef>(Span::Fake(), std::string(name), nullptr);
    TypeAnnotation* channel_type_annot = module_->Make<ChannelTypeAnnotation>(
        Span::Fake(), direction, data_type_annot, dims);
    return module_->Make<Param>(name_def, channel_type_annot);
  }

  Number* MakeU32(std::string_view value) {
    return module_->Make<Number>(Span::Fake(), std::string(value),
                                 NumberKind::kOther, GetU32TypeAnnotation());
  }

  Index* CreateIndexOp(NameRef* name_ref,
                       const std::vector<std::string_view>& indices) {
    Index* index =
        module_->Make<Index>(Span::Fake(), name_ref, MakeU32(indices[0]));
    for (int i = 1; i < indices.size(); i++) {
      index = module_->Make<Index>(Span::Fake(), index, MakeU32(indices[i]));
    }
    return index;
  }

  Index* CreateIndexOp(ChannelDecl* decl,
                       const std::vector<std::string_view>& indices) {
    NameDef* fake_array = module_->Make<NameDef>(Span::Fake(), "arr", nullptr);
    absl::StatusOr<ChannelOrArray> channel_or_array =
        scope_->AssociateWithExistingChannelOrArray(ProcId{}, fake_array, decl);
    XLS_EXPECT_OK(channel_or_array);
    return CreateIndexOp(
        module_->Make<NameRef>(Span::Fake(), "arr", fake_array), indices);
  }

  std::unique_ptr<ImportData> import_data_;
  ParametricEnv bindings_;
  PackageConversionData conv_;
  std::unique_ptr<Module> module_;
  TypeInfoOwner type_info_owner_;
  ConvertOptions options_;
  TypeInfo* type_info_;
  std::unique_ptr<ChannelScope> scope_;
};

TEST_P(ChannelScopeTest, DefineChannel) {
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel");
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<Channel*>(result));
  Channel* channel = std::get<Channel*>(result);
  if (GetParam()) {
    EXPECT_EQ(channel->name(), "_the_channel");
  } else {
    EXPECT_EQ(channel->name(), "the_package__the_channel");
  }
  EXPECT_EQ(channel->supported_ops(), ChannelOps::kSendReceive);
  EXPECT_TRUE(channel->type()->IsBits());
  EXPECT_THAT(channel->initial_values(), IsEmpty());

  StreamingChannel* streaming_channel =
      dynamic_cast<StreamingChannel*>(channel);
  EXPECT_TRUE(streaming_channel != nullptr);
  EXPECT_FALSE(streaming_channel->GetFifoDepth().has_value());
}

TEST_P(ChannelScopeTest, DefineChannelWithDefaultFifoConfig) {
  FifoConfig fifo_config(10, false, false, false);
  options_.default_fifo_config = fifo_config;

  ChannelDecl* decl = MakeU32ChannelDecl("the_channel");
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<Channel*>(result));
  Channel* channel = std::get<Channel*>(result);
  if (GetParam()) {
    EXPECT_EQ(channel->name(), "_the_channel");
  } else {
    EXPECT_EQ(channel->name(), "the_package__the_channel");
  }
  EXPECT_EQ(channel->supported_ops(), ChannelOps::kSendReceive);
  EXPECT_TRUE(channel->type()->IsBits());
  EXPECT_THAT(channel->initial_values(), IsEmpty());

  StreamingChannel* streaming_channel =
      dynamic_cast<StreamingChannel*>(channel);
  EXPECT_TRUE(streaming_channel != nullptr);
  EXPECT_EQ(streaming_channel->GetFifoDepth().value(), 10);
}

TEST_P(ChannelScopeTest, DefineChannelArray) {
  std::vector<Expr*> dims = {MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
}

TEST_P(ChannelScopeTest, DefineBoundaryChannel) {
  Param* param = MakeU32Param("the_channel", ChannelDirection::kIn);
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelOrArray result,
      scope_->DefineBoundaryChannelOrArray(param, type_info_));
  EXPECT_TRUE(std::holds_alternative<Channel*>(result));
  if (GetParam()) {
    EXPECT_THAT(conv_.interface.channels(), ElementsAre(EqualsProto(R"pb(
                  name: "_the_channel"
                  type { type_enum: BITS bit_count: 32 }
                  direction: IN
                )pb")));
  } else {
    EXPECT_THAT(conv_.interface.channels(), ElementsAre(EqualsProto(R"pb(
                  name: "the_package__the_channel"
                  type { type_enum: BITS bit_count: 32 }
                  direction: IN
                )pb")));
  }
}

TEST_P(ChannelScopeTest, DefineBoundaryInputChannelArray) {
  std::vector<Expr*> dims = {MakeU32("2")};
  Param* param = MakeU32Param("the_channel", ChannelDirection::kIn, dims);
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelOrArray result,
      scope_->DefineBoundaryChannelOrArray(param, type_info_));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  if (GetParam()) {
    EXPECT_THAT(conv_.interface.channels(),
                ElementsAre(EqualsProto(R"pb(
                              name: "_the_channel__0"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb"),
                            EqualsProto(R"pb(
                              name: "_the_channel__1"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb")));
  } else {
    EXPECT_THAT(conv_.interface.channels(),
                ElementsAre(EqualsProto(R"pb(
                              name: "the_package__the_channel__0"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb"),
                            EqualsProto(R"pb(
                              name: "the_package__the_channel__1"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb")));
  }
}

TEST_P(ChannelScopeTest, DefineBoundaryOutputChannelArray) {
  std::vector<Expr*> dims = {MakeU32("2")};
  Param* param = MakeU32Param("the_channel", ChannelDirection::kOut, dims);
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelOrArray result,
      scope_->DefineBoundaryChannelOrArray(param, type_info_));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  if (GetParam()) {
    EXPECT_THAT(conv_.interface.channels(),
                ElementsAre(EqualsProto(R"pb(
                              name: "_the_channel__0"
                              type { type_enum: BITS bit_count: 32 }
                              direction: OUT
                            )pb"),
                            EqualsProto(R"pb(
                              name: "_the_channel__1"
                              type { type_enum: BITS bit_count: 32 }
                              direction: OUT
                            )pb")));
  } else {
    EXPECT_THAT(conv_.interface.channels(),
                ElementsAre(EqualsProto(R"pb(
                              name: "the_package__the_channel__0"
                              type { type_enum: BITS bit_count: 32 }
                              direction: OUT
                            )pb"),
                            EqualsProto(R"pb(
                              name: "the_package__the_channel__1"
                              type { type_enum: BITS bit_count: 32 }
                              direction: OUT
                            )pb")));
  }
}

// An element with an entry in `element_channel_names` gets that exact name and
// is still found by its index.
TEST_P(ChannelScopeTest, DefineBoundaryChannelArrayWithElementChannelNames) {
  std::vector<Expr*> dims = {MakeU32("2")};
  Param* param = MakeU32Param("the_channel", ChannelDirection::kIn, dims);
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelOrArray result,
      scope_->DefineBoundaryChannelOrArray(
          param, type_info_, /*channel_options=*/{}, /*name=*/std::nullopt,
          /*element_channel_names=*/{{"1", "named_element"}}));
  ASSERT_TRUE(std::holds_alternative<ChannelArray*>(result));
  if (GetParam()) {
    EXPECT_THAT(conv_.interface.channels(),
                ElementsAre(EqualsProto(R"pb(
                              name: "_the_channel__0"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb"),
                            EqualsProto(R"pb(
                              name: "named_element"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb")));
  } else {
    EXPECT_THAT(conv_.interface.channels(),
                ElementsAre(EqualsProto(R"pb(
                              name: "the_package__the_channel__0"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb"),
                            EqualsProto(R"pb(
                              name: "named_element"
                              type { type_enum: BITS bit_count: 32 }
                              direction: IN
                            )pb")));
  }

  NameDef* array_def = module_->Make<NameDef>(Span::Fake(), "arr", nullptr);
  XLS_ASSERT_OK(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, array_def, result));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelRef channel_ref,
      scope_->GetChannelForArrayIndex(
          ProcId{},
          CreateIndexOp(module_->Make<NameRef>(Span::Fake(), "arr", array_def),
                        {"1"})));
  EXPECT_EQ(ChannelRefName(channel_ref), "named_element");
}

TEST_P(ChannelScopeTest, AssociateWithExistingChannelDecl) {
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel");
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<Channel*>(result));
  NameDef* name_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  XLS_EXPECT_OK_AND_EQ(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, name_def, decl),
      std::get<Channel*>(result));
}

TEST_P(ChannelScopeTest, AssociateWithExistingChannelArrayDecl) {
  std::vector<Expr*> dims = {MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  NameDef* name_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  XLS_EXPECT_OK_AND_EQ(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, name_def, decl),
      std::get<ChannelArray*>(result));
}

TEST_P(ChannelScopeTest, AssociateWithExistingChannelOrArrayNonexistent) {
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel");
  NameDef* name_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  EXPECT_THAT(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, name_def, decl),
      StatusIs(absl::StatusCode::kNotFound));
}

TEST_P(ChannelScopeTest, AssociateWithExistingChannel) {
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel");
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<Channel*>(result));
  NameDef* name_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  XLS_EXPECT_OK(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, name_def, result));
}

TEST_P(ChannelScopeTest, AssociateWithExistingChannelArray) {
  std::vector<Expr*> dims = {MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  NameDef* name_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  XLS_EXPECT_OK(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, name_def, result));
}

TEST_P(ChannelScopeTest, AssociateWithExistingChannelArrayDifferentProcIds) {
  std::vector<Expr*> dims = {MakeU32("5")};
  ChannelDecl* arr1_decl = MakeU32ChannelDecl("arr1", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray arr1,
                           scope_->DefineChannelOrArray(arr1_decl));
  ChannelDecl* arr2_decl = MakeU32ChannelDecl("arr2", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray arr2,
                           scope_->DefineChannelOrArray(arr2_decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(arr1));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(arr2));

  NameDef* ch_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  NameRef* ch_ref = module_->Make<NameRef>(Span::Fake(), "ch", ch_def);
  FileTable file_table;
  auto [proc_a_module, proc_a] = CreateEmptyProc(file_table, "A");
  auto [proc_b_module, proc_b] = CreateEmptyProc(file_table, "B");
  // Simulate two spawns of B from A, the first passing `arr1` for `ch` and the
  // second passing `arr2` for `ch`.
  ProcId proc_id1{.proc_instance_stack = {{proc_a, 0}, {proc_b, 0}}};
  ProcId proc_id2{.proc_instance_stack = {{proc_a, 0}, {proc_b, 1}}};
  XLS_EXPECT_OK(
      scope_->AssociateWithExistingChannelOrArray(proc_id1, ch_def, arr1_decl));
  XLS_EXPECT_OK(
      scope_->AssociateWithExistingChannelOrArray(proc_id2, ch_def, arr2_decl));

  // Trying to evaluate `ch[some_index]` now should give us a different object
  // depending on the proc ID.
  if (GetParam()) {
    XLS_ASSERT_OK_AND_ASSIGN(ChannelRef test_channel1_ref,
                             scope_->GetChannelForArrayIndex(
                                 proc_id1, CreateIndexOp(ch_ref, {"2"})));
    EXPECT_EQ(std::get<Channel*>(test_channel1_ref)->name(), "_arr1__2");
    XLS_ASSERT_OK_AND_ASSIGN(ChannelRef test_channel2_ref,
                             scope_->GetChannelForArrayIndex(
                                 proc_id2, CreateIndexOp(ch_ref, {"2"})));
    EXPECT_EQ(std::get<Channel*>(test_channel2_ref)->name(), "_arr2__2");
  } else {
    XLS_ASSERT_OK_AND_ASSIGN(ChannelRef test_channel1_ref,
                             scope_->GetChannelForArrayIndex(
                                 proc_id1, CreateIndexOp(ch_ref, {"2"})));
    EXPECT_EQ(std::get<Channel*>(test_channel1_ref)->name(),
              "the_package__arr1__2");
    XLS_ASSERT_OK_AND_ASSIGN(ChannelRef test_channel2_ref,
                             scope_->GetChannelForArrayIndex(
                                 proc_id2, CreateIndexOp(ch_ref, {"2"})));
    EXPECT_EQ(std::get<Channel*>(test_channel2_ref)->name(),
              "the_package__arr2__2");
  }
}

TEST_P(ChannelScopeTest, HandleChannelIndex1DValid) {
  std::vector<Expr*> dims = {MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelRef channel_ref,
      scope_->GetChannelForArrayIndex(ProcId{}, CreateIndexOp(decl, {"2"})));
  if (GetParam()) {
    EXPECT_EQ(std::get<Channel*>(channel_ref)->name(), "_the_channel__2");
  } else {
    EXPECT_EQ(std::get<Channel*>(channel_ref)->name(),
              "the_package__the_channel__2");
  }
}

TEST_P(ChannelScopeTest, HandleChannelIndex2DValid) {
  std::vector<Expr*> dims = {MakeU32("2"), MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelRef channel_ref,
                           scope_->GetChannelForArrayIndex(
                               ProcId{}, CreateIndexOp(decl, {"4", "1"})));
  if (GetParam()) {
    EXPECT_EQ(std::get<Channel*>(channel_ref)->name(), "_the_channel__4_1");
  } else {
    EXPECT_EQ(std::get<Channel*>(channel_ref)->name(),
              "the_package__the_channel__4_1");
  }
}

TEST_P(ChannelScopeTest, HandleChannelIndexWithNonArray) {
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel");
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<Channel*>(result));
  EXPECT_THAT(
      scope_->GetChannelForArrayIndex(ProcId{}, CreateIndexOp(decl, {"4"})),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(ChannelScopeTest, HandleChannelIndexWithTooManyIndices) {
  std::vector<Expr*> dims = {MakeU32("2"), MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  EXPECT_THAT(scope_->GetChannelForArrayIndex(
                  ProcId{}, CreateIndexOp(decl, {"4", "1", "1"})),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_P(ChannelScopeTest, HandleChannelIndexWithInsufficientIndices) {
  std::vector<Expr*> dims = {MakeU32("2"), MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  EXPECT_THAT(
      scope_->GetChannelForArrayIndex(ProcId{}, CreateIndexOp(decl, {"4"})),
      StatusIs(absl::StatusCode::kNotFound));
}

TEST_P(ChannelScopeTest, HandleSubarrayIndex) {
  std::vector<Expr*> dims = {MakeU32("2"), MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));

  // Get a subarray of "the_channel" and assign a `NameDef` to that.
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray subarray,
                           scope_->GetChannelOrArrayForArrayIndex(
                               ProcId{}, CreateIndexOp(decl, {"4"})));
  ASSERT_TRUE(std::holds_alternative<ChannelArray*>(subarray));
  NameDef* subarray_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  NameRef* subarray_ref =
      module_->Make<NameRef>(Span::Fake(), "ch", subarray_def);
  XLS_EXPECT_OK(scope_->AssociateWithExistingChannelOrArray(
      ProcId{}, subarray_def, subarray));

  // Now index into the subarray.
  XLS_ASSERT_OK_AND_ASSIGN(ChannelRef channel_ref,
                           scope_->GetChannelForArrayIndex(
                               ProcId{}, CreateIndexOp(subarray_ref, {"1"})));
  if (GetParam()) {
    EXPECT_EQ(std::get<Channel*>(channel_ref)->name(), "_the_channel__4_1");
  } else {
    EXPECT_EQ(std::get<Channel*>(channel_ref)->name(),
              "the_package__the_channel__4_1");
  }
}

// A subarray of a bound `Sink<u32>[2][2]` whose channels are named apart from
// their positions, as by `set_name`, still finds its elements by index.
TEST_P(ChannelScopeTest, HandleSubarrayIndexWithNamedElements) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> stubs,
                           LoadBuiltinStubs(import_data_->file_table()));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * sink, stubs->GetMemberOrError<StructDef>(
                                                 kBuiltinSinkStructName));
  TypeAnnotation* type = module_->Make<TypeRefTypeAnnotation>(
      Span::Fake(), module_->Make<TypeRef>(Span::Fake(), sink),
      std::vector<ExprOrType>{GetU32TypeAnnotation()});
  for (int i = 0; i < 2; ++i) {
    type = module_->Make<ArrayTypeAnnotation>(Span::Fake(), type, MakeU32("2"));
  }
  NameDef* member_def = module_->Make<NameDef>(Span::Fake(), "x", nullptr);
  auto* member = module_->Make<StructMemberNode>(Span::Fake(), member_def,
                                                 Span::Fake(), type);
  // The elements in scope order: `x[0][0]`, `x[1][0]`, `x[0][1]`, `x[1][1]`.
  std::vector<ChannelRef> elements;
  for (std::string_view name : {"a", "b", "c", "d"}) {
    XLS_ASSERT_OK_AND_ASSIGN(
        Channel * channel,
        conv_.package->CreateStreamingChannel(name, ChannelOps::kSendReceive,
                                              conv_.package->GetBitsType(32)));
    elements.push_back(channel);
  }
  XLS_ASSERT_OK_AND_ASSIGN(ChannelArray * array,
                           scope_->DefineChannelArray(member, elements));
  NameDef* array_def = module_->Make<NameDef>(Span::Fake(), "arr", nullptr);
  XLS_ASSERT_OK(
      scope_->AssociateWithExistingChannelOrArray(ProcId{}, array_def, array));

  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelOrArray subarray,
      scope_->GetChannelOrArrayForArrayIndex(
          ProcId{},
          CreateIndexOp(module_->Make<NameRef>(Span::Fake(), "arr", array_def),
                        {"1"})));
  ASSERT_TRUE(std::holds_alternative<ChannelArray*>(subarray));
  NameDef* subarray_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  XLS_ASSERT_OK(scope_->AssociateWithExistingChannelOrArray(
      ProcId{}, subarray_def, subarray));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelRef channel_ref,
      scope_->GetChannelForArrayIndex(
          ProcId{}, CreateIndexOp(module_->Make<NameRef>(Span::Fake(), "ch",
                                                         subarray_def),
                                  {"0"})));
  EXPECT_EQ(std::get<Channel*>(channel_ref)->name(), "b");
}

TEST_P(ChannelScopeTest,
       DefineImplicitChannelPreservesConfigStrictnessAndFlowControl) {
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<Module> stubs,
                           LoadBuiltinStubs(import_data_->file_table()));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * sink, stubs->GetMemberOrError<StructDef>(
                                                 kBuiltinSinkStructName));
  TypeAnnotation* type = module_->Make<TypeRefTypeAnnotation>(
      Span::Fake(), module_->Make<TypeRef>(Span::Fake(), sink),
      std::vector<ExprOrType>{GetU32TypeAnnotation()});
  NameDef* member_def = module_->Make<NameDef>(Span::Fake(), "ch", nullptr);
  auto* member = module_->Make<StructMemberNode>(Span::Fake(), member_def,
                                                 Span::Fake(), type);

  ChannelConfig config(FifoConfig(/*depth=*/4, /*bypass=*/false,
                                  /*register_push_outputs=*/true,
                                  /*register_pop_outputs=*/true));
  ChannelOptions channel_options{
      .channel_config = config,
      .strictness = ChannelStrictness::kTotalOrder,
      .flow_control = FlowControl::kValidData,
  };
  Channel* channel = nullptr;
  std::optional<ProcBuilder> pb;
  if (GetParam()) {
    pb.emplace(NewStyleProc(), "my_proc", conv_.package.get());
    ProcScopedChannelScope proc_scope(&conv_, import_data_.get(), options_,
                                      &*pb);
    proc_scope.EnterFunctionContext(type_info_, bindings_);
    XLS_ASSERT_OK_AND_ASSIGN(
        channel, proc_scope.DefineImplicitChannel("_ch", member, type_info_,
                                                  channel_options));
    XLS_ASSERT_OK(pb->Build());
  } else {
    XLS_ASSERT_OK_AND_ASSIGN(
        channel, scope_->DefineImplicitChannel("_ch", member, type_info_,
                                               channel_options));
  }
  auto* streaming = dynamic_cast<StreamingChannel*>(channel);
  ASSERT_NE(streaming, nullptr);
  EXPECT_EQ(streaming->channel_config(), config);
  EXPECT_EQ(streaming->strictness(), ChannelStrictness::kTotalOrder);
  EXPECT_EQ(streaming->flow_control(), FlowControl::kValidData);
}

TEST_P(ChannelScopeTest, HandleChannelIndexWithOutOfRangeIndices) {
  std::vector<Expr*> dims = {MakeU32("2"), MakeU32("5")};
  ChannelDecl* decl = MakeU32ChannelDecl("the_channel", dims);
  XLS_ASSERT_OK_AND_ASSIGN(ChannelOrArray result,
                           scope_->DefineChannelOrArray(decl));
  EXPECT_TRUE(std::holds_alternative<ChannelArray*>(result));
  EXPECT_THAT(scope_->GetChannelForArrayIndex(ProcId{},
                                              CreateIndexOp(decl, {"5", "0"})),
              StatusIs(absl::StatusCode::kNotFound));
}

INSTANTIATE_TEST_SUITE_P(ChannelScopeTestSuite, ChannelScopeTest,
                         testing::Values(false, true),
                         [](const testing::TestParamInfo<bool> value) {
                           return value.param ? "ProcScopedChannels"
                                              : "GlobalChannels";
                         });

}  // namespace
}  // namespace xls::dslx
