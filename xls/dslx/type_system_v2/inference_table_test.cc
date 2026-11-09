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

#include "xls/dslx/type_system_v2/inference_table.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/create_import_data.h"
#include "xls/dslx/frontend/aggregate_construction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_cloner.h"
#include "xls/dslx/frontend/bindings.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/parser.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/scanner.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/inference_table_converter.h"
#include "xls/dslx/type_system_v2/inference_table_converter_impl.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"
#include "xls/dslx/type_system_v2/type_system_test_utils.h"
#include "xls/dslx/type_system_v2/type_system_tracer.h"
#include "xls/dslx/warning_collector.h"
#include "xls/dslx/warning_kind.h"

namespace xls::dslx {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

class InferenceTableTest : public ::testing::Test {
 public:
  void SetUp() override {
    import_data_.emplace(CreateImportDataForTest());
    warning_collector_.emplace(kAllWarningsSet);
    module_ =
        std::make_unique<Module>("test", /*fs_path=*/std::nullopt, file_table_);
    table_ = InferenceTable::Create();
  }

  absl::StatusOr<TypeInfo*> ConvertTableToTypeInfo() {
    XLS_ASSIGN_OR_RETURN(
        std::unique_ptr<InferenceTableConverter> converter,
        CreateInferenceTableConverter(
            *table_, *module_, *import_data_, *warning_collector_, file_table_,
            TypeSystemTracer::Create(/*active=*/false),
            /*semantics_analysis=*/nullptr, /*error_handler=*/nullptr,
            /*trait_deriver=*/std::nullopt));
    XLS_RETURN_IF_ERROR(
        converter->ConvertSubtree(module_.get(), /*function=*/std::nullopt,
                                  /*parametric_context=*/std::nullopt));
    return converter->GetBaseTypeInfo();
  }

  absl::StatusOr<std::string> ConvertTableToTypeInfoString() {
    XLS_ASSIGN_OR_RETURN(TypeInfo * ti, ConvertTableToTypeInfo());
    return TypeInfoToString(*ti, file_table_);
  }

  void ParseAndInitModuleAndTable(std::string_view program) {
    Scanner scanner(file_table_, file_table_.GetOrCreate("fake.x"),
                    std::string(program));
    Parser parser("fake", &scanner);
    XLS_ASSERT_OK_AND_ASSIGN(module_, parser.ParseModule());
    root_type_info_ =
        *import_data_->type_info_owner().New(file_table_, TypeInfo::kRootName);
    table_ = InferenceTable::Create();
  }

  TypeInfo* CreateTypeInfo() {
    if (root_type_info_ == nullptr) {
      root_type_info_ = *import_data_->type_info_owner().New(
          file_table_, TypeInfo::kRootName);
    }
    return *import_data_->type_info_owner().New(
        file_table_, TypeInfo::kRootName, root_type_info_);
  }

  FileTable file_table_;
  std::optional<ImportData> import_data_;
  std::optional<WarningCollector> warning_collector_;
  std::unique_ptr<Module> module_;
  std::unique_ptr<InferenceTable> table_;
  TypeInfo* root_type_info_ = nullptr;
};

TEST_F(InferenceTableTest, TypeInfoForEmptyTable) {
  XLS_ASSERT_OK_AND_ASSIGN(std::string type_info_string,
                           ConvertTableToTypeInfoString());
  EXPECT_EQ(type_info_string, "");
}

TEST_F(InferenceTableTest, AddOneSimpleAnnotation) {
  // Just one def for x:u32.
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  TypeAnnotation* annotation = module_->Make<BuiltinTypeAnnotation>(
      Span::Fake(), BuiltinType::kU32,
      module_->GetOrCreateBuiltinNameDef("u32"));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(x, annotation));
  EXPECT_EQ(table_->GetTypeAnnotation(x), annotation);
  EXPECT_EQ(table_->GetTypeVariable(x), std::nullopt);
}

TEST_F(InferenceTableTest, SetTypeVariableToNonInferenceVariable) {
  // Set type for `x` to a `NameRef` to `N` which is not an inference variable.
  // It should fail because it needs to be an inference variable.
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  NameDef* n = module_->Make<NameDef>(Span::Fake(), "N", /*definer=*/nullptr);
  NameRef* n_ref = module_->Make<NameRef>(Span::Fake(), "N", n);
  EXPECT_THAT(table_->SetTypeVariable(x, n_ref),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST_F(InferenceTableTest, SetTypeVariableToNonType) {
  // Set type for `x` to `N` which is an integer-kind inference variable. It
  // should fail because it needs to be type-kind.
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  NameDef* n = module_->Make<NameDef>(Span::Fake(), "N", /*definer=*/nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* n_var,
      table_->DefineInternalVariable(InferenceVariableKind::kInteger, n, "N"));
  EXPECT_THAT(table_->SetTypeVariable(x, n_var),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(InferenceTableTest, DeclarationTypeFlag) {
  NameDef* t = module_->Make<NameDef>(Span::Fake(), "T", /*definer=*/nullptr);
  const TypeAnnotation* annotation =
      CreateU32Annotation(*module_, Span::Fake());
  XLS_ASSERT_OK(
      table_
          ->DefineInternalVariable(InferenceVariableKind::kType, t, "T",
                                   /*declaration_annotation=*/annotation)
          .status());
  EXPECT_TRUE(table_->GetAnnotationFlag(annotation)
                  .HasFlag(TypeInferenceFlag::kDeclarationType));
}

TEST_F(InferenceTableTest, AddAnnotationsWithConflictingSignedness) {
  // Apply the same type variable to the LHS and RHS of an addition, then claim
  // that the LHS (x) is annotated as u32 and the RHS (y) is annotated as s32.
  // This should be allowed by the table, as it's caught at the conversion
  // stage.
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  NameDef* y = module_->Make<NameDef>(Span::Fake(), "y", /*definer=*/nullptr);
  NameRef* x_ref = module_->Make<NameRef>(Span::Fake(), "x", x);
  NameRef* y_ref = module_->Make<NameRef>(Span::Fake(), "y", y);
  AstNode* add_node = module_->Make<Binop>(Span::Fake(), BinopKind::kAdd, x_ref,
                                           y_ref, Span::Fake());

  TypeAnnotation* u32_annotation = module_->Make<BuiltinTypeAnnotation>(
      Span::Fake(), BuiltinType::kU32,
      module_->GetOrCreateBuiltinNameDef("u32"));
  TypeAnnotation* s32_annotation = module_->Make<BuiltinTypeAnnotation>(
      Span::Fake(), BuiltinType::kS32,
      module_->GetOrCreateBuiltinNameDef("s32"));

  XLS_ASSERT_OK_AND_ASSIGN(const NameRef* t0,
                           table_->DefineInternalVariable(
                               InferenceVariableKind::kType, add_node, "T0"));
  XLS_EXPECT_OK(table_->SetTypeVariable(x_ref, t0));
  XLS_EXPECT_OK(table_->SetTypeVariable(y_ref, t0));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(x_ref, u32_annotation));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(y_ref, s32_annotation));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<const TypeAnnotation*> annotations,
      table_->GetTypeAnnotationsForTypeVariable(std::nullopt, t0));
  EXPECT_THAT(annotations, ElementsAre(u32_annotation, s32_annotation));
}

TEST_F(InferenceTableTest, AddAnnotationsWithSameSignedness) {
  // Apply the same type variable to the LHS and RHS of an addition, then claim
  // that the LHS (x) and the RHS (y) are both annotated as u32.
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  NameDef* y = module_->Make<NameDef>(Span::Fake(), "y", /*definer=*/nullptr);
  NameRef* x_ref = module_->Make<NameRef>(Span::Fake(), "x", x);
  NameRef* y_ref = module_->Make<NameRef>(Span::Fake(), "y", y);
  AstNode* add_node = module_->Make<Binop>(Span::Fake(), BinopKind::kAdd, x_ref,
                                           y_ref, Span::Fake());

  TypeAnnotation* u32_annotation = module_->Make<BuiltinTypeAnnotation>(
      Span::Fake(), BuiltinType::kU32,
      module_->GetOrCreateBuiltinNameDef("u32"));

  XLS_ASSERT_OK_AND_ASSIGN(const NameRef* t0,
                           table_->DefineInternalVariable(
                               InferenceVariableKind::kType, add_node, "T0"));
  XLS_EXPECT_OK(table_->SetTypeVariable(x_ref, t0));
  XLS_EXPECT_OK(table_->SetTypeVariable(y_ref, t0));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(x_ref, u32_annotation));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(y_ref, u32_annotation));
  XLS_ASSERT_OK_AND_ASSIGN(
      std::vector<const TypeAnnotation*> annotations,
      table_->GetTypeAnnotationsForTypeVariable(std::nullopt, t0));
  EXPECT_THAT(annotations, ElementsAre(u32_annotation, u32_annotation));
}

TEST_F(InferenceTableTest, ParametricVariable) {
  ParseAndInitModuleAndTable(R"(
    fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
    fn bar() {
      foo<u32:4>(u4:1);
      foo<u32:5>(u5:3);
    }
)");

  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module_->GetMemberOrError<Function>("foo"));
  ASSERT_EQ(foo->parametric_bindings().size(), 1);
  ASSERT_EQ(foo->params().size(), 1);
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*foo->parametric_bindings()[0]));
  for (const Param* param : foo->params()) {
    XLS_ASSERT_OK(table_->SetTypeAnnotation(param, param->type_annotation()));
  }
  const NameDef* n = foo->parametric_bindings()[0]->name_def();
  XLS_ASSERT_OK_AND_ASSIGN(const Function* bar,
                           module_->GetMemberOrError<Function>("bar"));
  ASSERT_EQ(bar->body()->statements().size(), 2);
  const Invocation* invocation1 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(0)->wrapped()));
  const Invocation* invocation2 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(1)->wrapped()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context1,
                           table_->AddParametricInvocation(
                               *invocation1, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context2,
                           table_->AddParametricInvocation(
                               *invocation2, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));

  EXPECT_THAT(table_->GetParametricInvocations(),
              ElementsAre(parametric_context1, parametric_context2));

  std::optional<ParametricContextScopedExpr> parametric_inv1_n_value =
      table_->GetParametricValue(*n, *parametric_context1);
  std::optional<ParametricContextScopedExpr> parametric_inv2_n_value =
      table_->GetParametricValue(*n, *parametric_context2);
  ASSERT_TRUE(parametric_inv1_n_value.has_value());
  ASSERT_TRUE(parametric_inv2_n_value.has_value());
  // These exprs are scoped to `nullopt` invocation because they reside in the
  // non-parametric calling context.
  EXPECT_EQ(parametric_inv1_n_value->context(), std::nullopt);
  EXPECT_EQ(parametric_inv2_n_value->context(), std::nullopt);
  EXPECT_EQ(parametric_inv1_n_value->expr()->ToString(), "u32:4");
  EXPECT_EQ(parametric_inv2_n_value->expr()->ToString(), "u32:5");
}

TEST_F(InferenceTableTest, ParametricVariableWithDefault) {
  ParseAndInitModuleAndTable(R"(
    fn foo<M: u32 = {u32:4}, N: u32 = {M * M}>(a: uN[M], b: uN[N])
        -> uN[M + N] { a ++ b }

    fn bar() {
      // Use both defaults.
      foo(u4:1);
      // Use the default for N only.
      foo<u32:5>(u5:3, u25:4);
    }
)");

  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module_->GetMemberOrError<Function>("foo"));
  ASSERT_EQ(foo->parametric_bindings().size(), 2);
  const NameDef* m = foo->parametric_bindings()[0]->name_def();
  const NameDef* n = foo->parametric_bindings()[1]->name_def();
  ASSERT_EQ(foo->params().size(), 2);
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*foo->parametric_bindings()[0]));
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*foo->parametric_bindings()[1]));
  for (const Param* param : foo->params()) {
    XLS_ASSERT_OK(table_->SetTypeAnnotation(param, param->type_annotation()));
  }
  XLS_ASSERT_OK_AND_ASSIGN(const Function* bar,
                           module_->GetMemberOrError<Function>("bar"));
  ASSERT_EQ(bar->body()->statements().size(), 2);
  const Invocation* invocation1 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(0)->wrapped()));
  const Invocation* invocation2 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(1)->wrapped()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context1,
                           table_->AddParametricInvocation(
                               *invocation1, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context2,
                           table_->AddParametricInvocation(
                               *invocation2, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));

  EXPECT_THAT(table_->GetParametricInvocations(),
              ElementsAre(parametric_context1, parametric_context2));

  std::optional<ParametricContextScopedExpr> parametric_inv1_m_value =
      table_->GetParametricValue(*m, *parametric_context1);
  std::optional<ParametricContextScopedExpr> parametric_inv1_n_value =
      table_->GetParametricValue(*n, *parametric_context1);
  std::optional<ParametricContextScopedExpr> parametric_inv2_m_value =
      table_->GetParametricValue(*m, *parametric_context2);
  std::optional<ParametricContextScopedExpr> parametric_inv2_n_value =
      table_->GetParametricValue(*n, *parametric_context2);
  ASSERT_TRUE(parametric_inv1_m_value.has_value());
  ASSERT_TRUE(parametric_inv1_n_value.has_value());
  ASSERT_TRUE(parametric_inv2_m_value.has_value());
  ASSERT_TRUE(parametric_inv2_n_value.has_value());

  // Exprs that reside in the callee are scoped to the callee invocation.
  EXPECT_EQ(parametric_inv1_m_value->context(), parametric_context1);
  EXPECT_EQ(parametric_inv2_m_value->context(), std::nullopt);
  EXPECT_EQ(parametric_inv1_n_value->context(), parametric_context1);
  EXPECT_EQ(parametric_inv2_n_value->context(), parametric_context2);
  EXPECT_EQ(parametric_inv1_m_value->expr()->ToString(), "u32:4");
  EXPECT_EQ(parametric_inv2_m_value->expr()->ToString(), "u32:5");
  EXPECT_EQ(parametric_inv1_n_value->expr()->ToString(), "M * M");
  EXPECT_EQ(parametric_inv2_n_value->expr()->ToString(), "M * M");

  EXPECT_THAT(
      table_->ToString(),
      AllOf(
          HasSubstr("Node: b: uN[N]"), HasSubstr("Annotation: uN[N]"),
          HasSubstr("Node: a: uN[M]"), HasSubstr("Annotation: uN[M]"),
          HasSubstr("Node: M"), HasSubstr("Annotation: u32"),
          HasSubstr("Node: N"), HasSubstr("Variable: N"),
          HasSubstr("Variable: M"), HasSubstr("Parametric contexts:"),
          HasSubstr("ParametricContext(id=0, parent_id=none, self_type=none, "
                    "node=foo(u4:1), data=(foo, caller: bar)"),
          HasSubstr("ParametricContext(id=1, parent_id=none, self_type=none, "
                    "node=foo<u32:5>(u5:3, u25:4), data=(foo, caller: bar)")));
}

TEST_F(InferenceTableTest, ParametricVariableWithArrayAnnotation) {
  ParseAndInitModuleAndTable(R"(
    // The point here is to exercise the conversion of `uN[32]` to an
    // `InferenceVariableKind`, as opposed to the more common `u32`.
    fn foo<M: uN[32]>(a: uN[M]) -> uN[M] { a }

    fn bar() {
      foo<u32:5>(u5:3);
    }
)");

  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module_->GetMemberOrError<Function>("foo"));
  ASSERT_EQ(foo->parametric_bindings().size(), 1);
  const NameDef* m = foo->parametric_bindings()[0]->name_def();
  ASSERT_EQ(foo->params().size(), 1);
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*foo->parametric_bindings()[0]));
  for (const Param* param : foo->params()) {
    XLS_ASSERT_OK(table_->SetTypeAnnotation(param, param->type_annotation()));
  }
  XLS_ASSERT_OK_AND_ASSIGN(const Function* bar,
                           module_->GetMemberOrError<Function>("bar"));
  ASSERT_EQ(bar->body()->statements().size(), 1);
  const Invocation* invocation = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(0)->wrapped()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context,
                           table_->AddParametricInvocation(
                               *invocation, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));

  std::optional<ParametricContextScopedExpr> parametric_inv_m_value =
      table_->GetParametricValue(*m, *parametric_context);
  ASSERT_TRUE(parametric_inv_m_value.has_value());
  EXPECT_EQ(parametric_inv_m_value->context(), std::nullopt);
  EXPECT_EQ(parametric_inv_m_value->expr()->ToString(), "u32:5");
  EXPECT_THAT(table_->ToString(),
              AllOf(HasSubstr("Node: a: uN[M]"), HasSubstr("Annotation: uN[M]"),
                    HasSubstr("Node: M"), HasSubstr("Annotation: uN[32]"),
                    HasSubstr("Variable: M")));
}

TEST_F(InferenceTableTest, ParametricVariableWithUnsupportedAnnotation) {
  ParseAndInitModuleAndTable(R"(
    fn foo<X: token>() -> u32 { 0 }

    fn bar() {
      foo<{token()}>();
    }
)");

  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module_->GetMemberOrError<Function>("foo"));
  ASSERT_EQ(foo->parametric_bindings().size(), 1);
  EXPECT_THAT(
      table_->DefineParametricVariable(*foo->parametric_bindings()[0]),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("Inference variables of type token are not supported")));
}

TEST_F(InferenceTableTest, Clone) {
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  NameDef* y = module_->Make<NameDef>(Span::Fake(), "y", /*definer=*/nullptr);
  NameRef* x_ref = module_->Make<NameRef>(Span::Fake(), "x", x);
  NameRef* y_ref = module_->Make<NameRef>(Span::Fake(), "y", y);
  AstNode* add_node = module_->Make<Binop>(Span::Fake(), BinopKind::kAdd, x_ref,
                                           y_ref, Span::Fake());
  XLS_ASSERT_OK_AND_ASSIGN(const NameRef* t0,
                           table_->DefineInternalVariable(
                               InferenceVariableKind::kType, add_node, "T0"));

  const TypeAnnotation* annotation =
      CreateU32Annotation(*module_, Span::Fake());

  XLS_EXPECT_OK(table_->SetTypeVariable(add_node, t0));
  XLS_EXPECT_OK(table_->SetTypeVariable(y_ref, t0));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(add_node, annotation));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(x_ref, annotation));

  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone,
                           table_->Clone(add_node, &NoopCloneReplacer));

  Binop* cloned_add_node = absl::down_cast<Binop*>(clone);
  EXPECT_EQ(table_->GetTypeAnnotation(cloned_add_node), annotation);
  EXPECT_EQ(table_->GetTypeAnnotation(cloned_add_node->lhs()), annotation);
  EXPECT_EQ(table_->GetTypeAnnotation(cloned_add_node->rhs()), std::nullopt);

  EXPECT_EQ(table_->GetTypeVariable(cloned_add_node), t0);
  EXPECT_EQ(table_->GetTypeVariable(cloned_add_node->lhs()), std::nullopt);
  EXPECT_EQ(table_->GetTypeVariable(cloned_add_node->rhs()), t0);
}

TEST_F(InferenceTableTest,
       NamedBindingUsesDeclarationSlotsAndSourceErrorOrder) {
  ParseAndInitModuleAndTable(R"(
    struct S { x: u8, y: u16 }
    const VALUE = S { y: u16:2, x: u8:1 };
)");
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * declaration,
                           module_->GetMemberOrError<StructDef>("S"));
  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * value,
                           module_->GetConstantDef("VALUE"));
  const auto* expression =
      absl::down_cast<const StructInstance*>(value->value());
  NamedFieldBindingResult result =
      BindNamedFields(declaration->named_fields(), {"y", "x"});
  ASSERT_TRUE(std::holds_alternative<NamedFieldCorrespondence>(result));
  BoundConstruction construction(expression, declaration,
                                 std::get<NamedFieldCorrespondence>(result));
  EXPECT_EQ(construction.GetMember(0), expression->members()[1].second);
  EXPECT_EQ(construction.GetMember(1), expression->members()[0].second);
  EXPECT_EQ(expression->members()[0].second->parent(), expression);

  result = BindNamedFields(declaration->named_fields(), {"y"});
  ASSERT_TRUE(std::holds_alternative<NamedFieldCorrespondence>(result));
  EXPECT_THAT(std::get<NamedFieldCorrespondence>(result),
              ElementsAre(std::nullopt, 0));
  result = BindNamedFields(declaration->named_fields(), {"y", "y", "unknown"});
  ASSERT_TRUE(std::holds_alternative<DuplicateNamedField>(result));
  EXPECT_EQ(std::get<DuplicateNamedField>(result).source_index, 1);
  result = BindNamedFields(declaration->named_fields(), {"unknown", "y", "y"});
  ASSERT_TRUE(std::holds_alternative<UnknownNamedField>(result));
  EXPECT_EQ(std::get<UnknownNamedField>(result).source_index, 0);
}

TEST_F(InferenceTableTest,
       BoundConstructionsKeepContextAndEquivalentUseIdentity) {
  ParseAndInitModuleAndTable(R"(
    #![feature(generics)]
    struct A { x: u8, y: u8 }
    struct B { y: u8, x: u8 }
    fn make<T: type>() -> T { T { y: u8:2, x: u8:1 } }
    fn main() { make<A>(); make<B>(); }
    const STATIC = A { y: u8:2, x: u8:1 };
)");
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * a,
                           module_->GetMemberOrError<StructDef>("A"));
  XLS_ASSERT_OK_AND_ASSIGN(StructDef * b,
                           module_->GetMemberOrError<StructDef>("B"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * make,
                           module_->GetMemberOrError<Function>("make"));
  XLS_ASSERT_OK_AND_ASSIGN(Function * main,
                           module_->GetMemberOrError<Function>("main"));
  const auto* expression = absl::down_cast<const StructInstance*>(
      ToAstNode(make->body()->statements()[0]->wrapped()));
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*make->parametric_bindings()[0]));
  std::vector<const ParametricContext*> contexts;
  for (const Statement* statement : main->body()->statements()) {
    const auto* invocation =
        absl::down_cast<const Invocation*>(ToAstNode(statement->wrapped()));
    XLS_ASSERT_OK_AND_ASSIGN(
        const ParametricContext* context,
        table_->AddParametricInvocation(*invocation, *make, main, std::nullopt,
                                        std::nullopt, CreateTypeInfo()));
    contexts.push_back(context);
  }
  EXPECT_EQ(table_->GetBoundConstruction(expression, contexts[0]),
            std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone,
                           table_->Clone(expression, &NoopCloneReplacer));
  const auto* equivalent = absl::down_cast<const Expr*>(clone);
  const BoundConstruction* bound_a = table_->RegisterBoundConstruction(
      BoundConstruction(expression, a, NamedFieldCorrespondence{1, 0}),
      contexts[0]);
  const BoundConstruction* bound_b = table_->RegisterBoundConstruction(
      BoundConstruction(equivalent, b, NamedFieldCorrespondence{0, 1}),
      contexts[1]);
  EXPECT_NE(bound_a, bound_b);
  EXPECT_EQ(table_->GetBoundConstruction(expression), std::nullopt);
  EXPECT_EQ(table_->GetBoundConstruction(equivalent, contexts[0]), bound_a);
  EXPECT_EQ(table_->GetBoundConstruction(expression, contexts[1]), bound_b);
  EXPECT_EQ(bound_b->expression(), expression);
  EXPECT_EQ(bound_a->GetMember(0), expression->members()[1].second);
  EXPECT_EQ(bound_b->GetMember(0), expression->members()[0].second);

  XLS_ASSERT_OK_AND_ASSIGN(ConstantDef * constant,
                           module_->GetConstantDef("STATIC"));
  const BoundConstruction* static_binding = table_->RegisterBoundConstruction(
      BoundConstruction(constant->value(), a, NamedFieldCorrespondence{1, 0}));
  EXPECT_EQ(table_->GetBoundConstruction(constant->value(), contexts[1]),
            static_binding);
  // Register a separate binding for each expression created by `CloneAst` and
  // check that pointers to earlier bindings remain valid.
  for (int i = 0; i < 64; ++i) {
    XLS_ASSERT_OK_AND_ASSIGN(
        AstNode * fresh,
        CloneAst(constant->value(), &PreserveTypeDefinitionsReplacer));
    const auto* fresh_expression = absl::down_cast<const Expr*>(fresh);
    EXPECT_EQ(table_->GetBoundConstruction(fresh_expression), std::nullopt);
    EXPECT_NE(table_->RegisterBoundConstruction(BoundConstruction(
                  fresh_expression, a, NamedFieldCorrespondence{1, 0})),
              static_binding);
  }
  EXPECT_EQ(table_->GetBoundConstruction(expression, contexts[0]), bound_a);
  EXPECT_EQ(table_->GetBoundConstruction(constant->value()), static_binding);
  EXPECT_EQ(bound_a->GetMember(0), expression->members()[1].second);
  EXPECT_EQ(table_->RegisterBoundConstruction(BoundConstruction(
                constant->value(), a, NamedFieldCorrespondence{1, 0})),
            static_binding);
}

TEST_F(InferenceTableTest,
       OnlyRegisteredCallsFeedVariablesAndFollowReassignment) {
  ParseAndInitModuleAndTable(R"(
    enum E { Tuple(u32) }
    fn f() -> u32 { u32:0 }
    fn main() { f(); f(); E::Tuple(f()) }
)");
  XLS_ASSERT_OK_AND_ASSIGN(Function * main,
                           module_->GetMemberOrError<Function>("main"));
  const auto* first = absl::down_cast<const Invocation*>(
      ToAstNode(main->body()->statements()[0]->wrapped()));
  const auto* second = absl::down_cast<const Invocation*>(
      ToAstNode(main->body()->statements()[1]->wrapped()));
  const auto* constructor = absl::down_cast<const Invocation*>(
      ToAstNode(main->body()->statements()[2]->wrapped()));
  const auto* payload_call =
      absl::down_cast<const Invocation*>(constructor->args()[0]);
  XLS_ASSERT_OK_AND_ASSIGN(SumDef * sum,
                           module_->GetMemberOrError<SumDef>("E"));
  const BoundConstruction* bound = table_->RegisterBoundConstruction(
      BoundConstruction(constructor, sum->variants()[0]));
  EXPECT_EQ(bound->GetMember(0), payload_call);
  EXPECT_EQ(payload_call->parent(), constructor);
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t0,
      table_->DefineInternalVariable(InferenceVariableKind::kType, main, "T0"));
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t1,
      table_->DefineInternalVariable(InferenceVariableKind::kType, main, "T1"));
  XLS_ASSERT_OK(table_->SetTypeVariable(first, t0));
  XLS_ASSERT_OK(table_->SetTypeVariable(constructor, t0));
  XLS_ASSERT_OK_AND_ASSIGN(auto calls,
                           table_->GetInvocationsFeedingTypeVariable(t0));
  EXPECT_THAT(calls, ElementsAre());
  const TypeAnnotation* annotation =
      CreateU32Annotation(*module_, Span::Fake());
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, annotation);
  table_->RegisterInvocation(first);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);
  table_->RegisterInvocation(second);
  XLS_ASSERT_OK(table_->SetTypeVariable(second, t0));
  table_->RegisterInvocation(payload_call);
  XLS_ASSERT_OK(table_->SetTypeVariable(payload_call, t0));
  table_->RegisterInvocation(first);
  XLS_ASSERT_OK(table_->SetTypeAnnotation(first, annotation));
  XLS_ASSERT_OK_AND_ASSIGN(calls,
                           table_->GetInvocationsFeedingTypeVariable(t0));
  EXPECT_THAT(calls, ElementsAre(first, second, payload_call));

  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, annotation);
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t1, {}, annotation);
  XLS_ASSERT_OK(table_->SetTypeVariable(first, t1));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t1),
            std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(calls,
                           table_->GetInvocationsFeedingTypeVariable(t0));
  EXPECT_THAT(calls, ElementsAre(second, payload_call));
  XLS_ASSERT_OK(table_->SetTypeVariable(first, t0));
  XLS_ASSERT_OK_AND_ASSIGN(calls,
                           table_->GetInvocationsFeedingTypeVariable(t0));
  EXPECT_THAT(calls, ElementsAre(first, second, payload_call));

  XLS_ASSERT_OK_AND_ASSIGN(AstNode * clone,
                           table_->Clone(first, &NoopCloneReplacer));
  const auto* cloned_call = absl::down_cast<const Invocation*>(clone);
  XLS_ASSERT_OK_AND_ASSIGN(calls,
                           table_->GetInvocationsFeedingTypeVariable(t0));
  EXPECT_THAT(calls, ElementsAre(first, second, payload_call, cloned_call));
  XLS_ASSERT_OK(table_->SetTypeVariable(cloned_call, t1));
  XLS_ASSERT_OK_AND_ASSIGN(calls,
                           table_->GetInvocationsFeedingTypeVariable(t1));
  EXPECT_THAT(calls, ElementsAre(cloned_call));
  XLS_ASSERT_OK_AND_ASSIGN(calls,
                           table_->GetInvocationsFeedingTypeVariable(t0));
  EXPECT_THAT(calls, ElementsAre(first, second, payload_call));
}

TEST_F(InferenceTableTest, SimpleCaching) {
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t0,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T0"));

  TypeAnnotation* u32_auto = CreateU32Annotation(*module_, Span::Fake());
  table_->SetAnnotationFlag(u32_auto, TypeInferenceFlag::kMinSize);
  TypeAnnotation* u64 =
      CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 64);
  XLS_EXPECT_OK(table_->SetTypeVariable(x, t0));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(x, u32_auto));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);

  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
}

TEST_F(InferenceTableTest, CachingInvalidationOfCachedVariable) {
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);

  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t0,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T0"));
  TypeAnnotation* u64 =
      CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 64);

  XLS_EXPECT_OK(table_->SetTypeVariable(x, t0));

  // Setting a type annotation on a node associated with the variable should
  // invalidate the cache.
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
  XLS_EXPECT_OK(table_->SetTypeAnnotation(x, u64));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);

  // Adding an annotation to the variable should invalidate the cache.
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
  XLS_EXPECT_OK(table_->AddTypeAnnotationToVariableForParametricContext(
      std::nullopt, t0, u64));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);

  // Removing type annotations from the variable should invalidate the cache.
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
  XLS_EXPECT_OK(table_->RemoveTypeAnnotationsFromTypeVariable(
      t0, [](const TypeAnnotation*) { return true; }));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);

  // Changing the variable on a node should invalidate both variables.
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t1,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T1"));
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {}, u64);
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t1, {}, u64);
  XLS_EXPECT_OK(table_->SetTypeVariable(x, t1));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t1),
            std::nullopt);
}

TEST_F(InferenceTableTest, CachingInvalidationOfDeps) {
  NameDef* x = module_->Make<NameDef>(Span::Fake(), "x", /*definer=*/nullptr);
  NameDef* y = module_->Make<NameDef>(Span::Fake(), "y", /*definer=*/nullptr);

  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t0,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T0"));
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t1,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T1"));
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t2,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T2"));
  XLS_ASSERT_OK_AND_ASSIGN(
      const NameRef* t3,
      table_->DefineInternalVariable(InferenceVariableKind::kType, x, "T3"));

  TypeAnnotation* u64 =
      CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 64);
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {t1, t3}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);

  // Manipulating t1 or t3 should clear the t0 cache.
  XLS_EXPECT_OK(table_->AddTypeAnnotationToVariableForParametricContext(
      std::nullopt, t1, u64));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {t1, t3}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
  XLS_EXPECT_OK(table_->RemoveTypeAnnotationsFromTypeVariable(
      t1, [](const TypeAnnotation*) { return true; }));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {t1, t3}, u64);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
  XLS_EXPECT_OK(table_->SetTypeVariable(y, t3));
  XLS_EXPECT_OK(table_->SetTypeAnnotation(y, u64));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0),
            std::nullopt);

  // Manipulating a non-dep var has no effect.
  table_->SetCachedUnifiedTypeForVariable(std::nullopt, t0, {t1, t3}, u64);
  XLS_EXPECT_OK(table_->AddTypeAnnotationToVariableForParametricContext(
      std::nullopt, t2, u64));
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, t0), u64);
}

TEST_F(InferenceTableTest, CachingForSpecificParametricContext) {
  ParseAndInitModuleAndTable(R"(
    fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
    fn bar() {
      foo<u32:4>(u4:1);
      foo<u32:5>(u5:3);
    }
)");

  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module_->GetMemberOrError<Function>("foo"));
  ASSERT_EQ(foo->parametric_bindings().size(), 1);
  ASSERT_EQ(foo->params().size(), 1);
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*foo->parametric_bindings()[0]));
  for (const Param* param : foo->params()) {
    XLS_ASSERT_OK(table_->SetTypeAnnotation(param, param->type_annotation()));
  }
  const NameDef* n = foo->parametric_bindings()[0]->name_def();
  const NameRef* n_ref = module_->Make<NameRef>(Span::Fake(), "n", n);
  XLS_ASSERT_OK_AND_ASSIGN(const Function* bar,
                           module_->GetMemberOrError<Function>("bar"));
  ASSERT_EQ(bar->body()->statements().size(), 2);
  const Invocation* invocation1 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(0)->wrapped()));
  const Invocation* invocation2 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(1)->wrapped()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context1,
                           table_->AddParametricInvocation(
                               *invocation1, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* parametric_context2,
                           table_->AddParametricInvocation(
                               *invocation2, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));

  EXPECT_THAT(table_->GetParametricInvocations(),
              ElementsAre(parametric_context1, parametric_context2));

  TypeAnnotation* u4 = CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 4);
  table_->SetCachedUnifiedTypeForVariable(parametric_context1, n_ref, {}, u4);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(parametric_context1, n_ref),
            u4);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, n_ref),
            std::nullopt);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(parametric_context2, n_ref),
            std::nullopt);

  TypeAnnotation* u5 = CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 5);
  table_->SetCachedUnifiedTypeForVariable(parametric_context2, n_ref, {}, u5);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(parametric_context1, n_ref),
            u4);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(parametric_context2, n_ref),
            u5);
}

TEST_F(InferenceTableTest, CachingForCanonicalizedParametricContext) {
  ParseAndInitModuleAndTable(R"(
    fn foo<N: u32>(a: uN[N]) -> uN[N] { a }
    fn bar() {
      foo<u32:4>(u4:1);
      foo<u32:4>(u4:2);
      foo<u32:5>(u5:3);
    }
)");

  XLS_ASSERT_OK_AND_ASSIGN(const Function* foo,
                           module_->GetMemberOrError<Function>("foo"));
  ASSERT_EQ(foo->parametric_bindings().size(), 1);
  ASSERT_EQ(foo->params().size(), 1);
  XLS_ASSERT_OK(
      table_->DefineParametricVariable(*foo->parametric_bindings()[0]));
  for (const Param* param : foo->params()) {
    XLS_ASSERT_OK(table_->SetTypeAnnotation(param, param->type_annotation()));
  }
  const NameDef* n = foo->parametric_bindings()[0]->name_def();
  const NameRef* n_ref = module_->Make<NameRef>(Span::Fake(), "n", n);
  XLS_ASSERT_OK_AND_ASSIGN(const Function* bar,
                           module_->GetMemberOrError<Function>("bar"));
  ASSERT_EQ(bar->body()->statements().size(), 3);
  const Invocation* invocation1 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(0)->wrapped()));
  const Invocation* invocation2 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(1)->wrapped()));
  const Invocation* invocation3 = absl::down_cast<const Invocation*>(
      ToAstNode(bar->body()->statements().at(2)->wrapped()));
  ParametricEnv canonical_env(absl::flat_hash_map<std::string, InterpValue>{
      {"N", InterpValue::MakeU32(4)}});
  XLS_ASSERT_OK_AND_ASSIGN(ParametricContext * canonicalized_context1,
                           table_->AddParametricInvocation(
                               *invocation1, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));
  EXPECT_FALSE(table_->MapToCanonicalInvocationTypeInfo(canonicalized_context1,
                                                        canonical_env));
  const FunctionTypeAnnotation* function_type =
      module_->Make<FunctionTypeAnnotation>(
          Span::Fake(),
          std::vector<const TypeAnnotation*>{
              CreateU32Annotation(*module_, Span::Fake())},
          CreateU32Annotation(*module_, Span::Fake()));
  canonicalized_context1->SetParametricFreeFunctionType(function_type);
  XLS_ASSERT_OK_AND_ASSIGN(ParametricContext * canonicalized_context2,
                           table_->AddParametricInvocation(
                               *invocation2, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));
  EXPECT_TRUE(table_->MapToCanonicalInvocationTypeInfo(canonicalized_context2,
                                                       canonical_env));
  EXPECT_EQ(canonicalized_context1->type_info(),
            canonicalized_context2->type_info());
  EXPECT_EQ(
      std::get<ParametricInvocationDetails>(canonicalized_context2->details())
          .parametric_free_function_type,
      function_type);
  XLS_ASSERT_OK_AND_ASSIGN(const ParametricContext* context3,
                           table_->AddParametricInvocation(
                               *invocation3, *foo, bar,
                               /*parent_context=*/std::nullopt,
                               /*self_type=*/std::nullopt, CreateTypeInfo()));

  TypeAnnotation* u4 = CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 4);
  table_->SetCachedUnifiedTypeForVariable(canonicalized_context1, n_ref, {},
                                          u4);
  EXPECT_EQ(
      table_->GetCachedUnifiedTypeForVariable(canonicalized_context1, n_ref),
      u4);
  EXPECT_EQ(
      table_->GetCachedUnifiedTypeForVariable(canonicalized_context2, n_ref),
      u4);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(std::nullopt, n_ref),
            std::nullopt);
  EXPECT_EQ(table_->GetCachedUnifiedTypeForVariable(context3, n_ref),
            std::nullopt);

  TypeAnnotation* u5 = CreateUnOrSnAnnotation(*module_, Span::Fake(), false, 5);
  table_->SetCachedUnifiedTypeForVariable(canonicalized_context2, n_ref, {},
                                          u5);
  EXPECT_EQ(
      table_->GetCachedUnifiedTypeForVariable(canonicalized_context1, n_ref),
      u5);
  EXPECT_EQ(
      table_->GetCachedUnifiedTypeForVariable(canonicalized_context2, n_ref),
      u5);
}

TEST_F(InferenceTableTest, ConcretizeAnyTypeAnnotationProducesPositionalError) {
  ParseAndInitModuleAndTable("const X = 1;");
  XLS_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<InferenceTableConverter> converter,
      CreateInferenceTableConverter(
          *table_, *module_, *import_data_, *warning_collector_, file_table_,
          TypeSystemTracer::Create(/*active=*/false),
          /*semantics_analysis=*/nullptr, /*error_handler=*/nullptr,
          /*trait_deriver=*/std::nullopt));
  TypeAnnotation* any_type = module_->Make<AnyTypeAnnotation>();
  absl::StatusOr<std::unique_ptr<Type>> result =
      converter->Concretize(any_type, /*parametric_context=*/std::nullopt,
                            /*needs_conversion_before_eval=*/true);
  EXPECT_THAT(result.status(), StatusIs(absl::StatusCode::kInvalidArgument,
                                        HasSubstr("TypeInferenceError: ")));
  EXPECT_THAT(
      GetPositionalErrorData(result.status(), std::nullopt, file_table_),
      absl_testing::IsOk());
}

}  // namespace
}  // namespace xls::dslx
