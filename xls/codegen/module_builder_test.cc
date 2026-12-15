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

#include "xls/codegen/module_builder.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xls/codegen/codegen_options.h"
#include "xls/codegen/module_signature.pb.h"
#include "xls/codegen/op_override.h"
#include "xls/codegen/vast/vast.h"
#include "xls/common/status/matchers.h"
#include "xls/ir/bits.h"
#include "xls/ir/fileno.h"
#include "xls/ir/function.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/simulation/verilog_test_base.h"

namespace xls {
namespace verilog {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;

constexpr char kTestName[] = "module_builder_test";
constexpr char kTestdataPath[] = "xls/codegen/testdata";

Value Make1DArray(int64_t element_width, absl::Span<const int64_t> elements) {
  std::vector<Value> values;
  for (int64_t element : elements) {
    values.push_back(Value(UBits(element, element_width)));
  }
  return Value::ArrayOrDie(values);
}

Value Make2DArray(int64_t element_width,
                  absl::Span<const absl::Span<const int64_t>> elements) {
  std::vector<Value> rows;
  for (const auto& row : elements) {
    rows.push_back(Make1DArray(element_width, row));
  }
  return Value::ArrayOrDie(rows);
}

class ModuleBuilderTest : public VerilogTestBase {};

TEST_P(ModuleBuilderTest, AddTwoNumbers) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x,
                           mb.AddInputPort("x", p.GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y,
                           mb.AddInputPort("y", p.GetBitsType(32)));
  XLS_ASSERT_OK(
      mb.AddOutputPort("out", p.GetBitsType(32), file.Add(x, y, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, AddZeroWidthInputPortFails) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  EXPECT_THAT(mb.AddInputPort("x", p.GetBitsType(0)), Not(IsOk()));
}

TEST_P(ModuleBuilderTest, NewSections) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));

  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a, mb.DeclareVariable("a", u32));
  XLS_ASSERT_OK(mb.Assign(a, file.Add(x, y, SourceInfo()), u32));

  mb.NewDeclarationAndAssignmentSections();
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * b, mb.DeclareVariable("b", u32));
  XLS_ASSERT_OK(mb.Assign(b, file.Add(a, y, SourceInfo()), u32));

  XLS_ASSERT_OK(mb.AddOutputPort("out", u32, file.Negate(b, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, Registers) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register a,
      mb.DeclareRegister("a", u32, file.Add(x, y, SourceInfo())));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleBuilder::Register b,
                           mb.DeclareRegister("b", u32, y));
  XLS_ASSERT_OK(mb.AssignRegisters({a, b}));

  XLS_ASSERT_OK(
      mb.AddOutputPort("out", u32, file.Add(a.ref, b.ref, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, DeclareZeroWidthRegisterFails) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  Type* u0 = p.GetBitsType(0);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  EXPECT_THAT(mb.DeclareRegister("a", u0, x), Not(IsOk()));
}

TEST_P(ModuleBuilderTest, DifferentResetPassedToAssignRegisters) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ResetProto reset;
  reset.set_name("rst");
  reset.set_asynchronous(false);
  reset.set_active_low(false);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk", reset);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register has_reset,
      mb.DeclareRegister("has_reset_reg", u32, x,
                         file.Literal(UBits(0, 32), SourceInfo())));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleBuilder::Register no_reset,
                           mb.DeclareRegister("no_reset_reg", u32, x));
  EXPECT_THAT(
      mb.AssignRegisters({has_reset, no_reset}),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("All registers passed to AssignRegisters must either have "
                    "a reset or none have a reset. Registers no_reset_reg (no "
                    "reset) and has_reset_reg (has reset) differ.")));
}

TEST_P(ModuleBuilderTest, RegisterWithSynchronousReset) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ResetProto reset;
  reset.set_name("rst");
  reset.set_asynchronous(false);
  reset.set_active_low(false);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk", reset);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register a,
      mb.DeclareRegister(
          "a", u32, file.Add(x, y, SourceInfo()),
          /*reset_value=*/file.Literal(UBits(0, 32), SourceInfo())));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register b,
      mb.DeclareRegister(
          "b", u32, y,
          /*reset_value=*/file.Literal(UBits(0x42, 32), SourceInfo())));
  XLS_ASSERT_OK(mb.AssignRegisters({a, b}));

  XLS_ASSERT_OK(
      mb.AddOutputPort("out", u32, file.Add(a.ref, b.ref, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, RegisterWithAsynchronousActiveLowReset) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ResetProto reset;
  reset.set_name("rst");
  reset.set_asynchronous(true);
  reset.set_active_low(true);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk", reset);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register a,
      mb.DeclareRegister(
          "a", u32, file.Add(x, y, SourceInfo()),
          /*reset_value=*/file.Literal(UBits(0, 32), SourceInfo())));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register b,
      mb.DeclareRegister(
          "b", u32, y,
          /*reset_value=*/file.Literal(UBits(0x42, 32), SourceInfo())));
  XLS_ASSERT_OK(mb.AssignRegisters({a, b}));

  XLS_ASSERT_OK(
      mb.AddOutputPort("out", u32, file.Add(a.ref, b.ref, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, RegisterWithLoadEnable) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * load_enable, mb.AddInputPort("le", 1));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register a,
      mb.DeclareRegister("a", u32, file.Add(x, y, SourceInfo())));
  XLS_ASSERT_OK_AND_ASSIGN(ModuleBuilder::Register b,
                           mb.DeclareRegister("b", u32, y));
  a.load_enable = load_enable;
  b.load_enable = load_enable;
  XLS_ASSERT_OK(mb.AssignRegisters({a, b}));

  XLS_ASSERT_OK(
      mb.AddOutputPort("out", u32, file.Add(a.ref, b.ref, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, RegisterWithLoadEnableAndReset) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ResetProto reset;
  reset.set_name("rstn");
  reset.set_asynchronous(true);
  reset.set_active_low(true);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk", reset);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * load_enable, mb.AddInputPort("le", 1));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register a,
      mb.DeclareRegister(
          "a", u32, file.Add(x, y, SourceInfo()),
          /*reset_value=*/file.Literal(UBits(0, 32), SourceInfo())));
  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register b,
      mb.DeclareRegister(
          "b", u32, y,
          /*reset_value=*/file.Literal(UBits(0x42, 32), SourceInfo())));
  a.load_enable = load_enable;
  b.load_enable = load_enable;

  XLS_ASSERT_OK(mb.AssignRegisters({a, b}));

  XLS_ASSERT_OK(
      mb.AddOutputPort("out", u32, file.Add(a.ref, b.ref, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ComplexComputation) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  Type* u16 = p.GetBitsType(16);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  mb.declaration_section()->Add<Comment>(SourceInfo(), "Declaration section.");
  mb.assignment_section()->Add<Comment>(SourceInfo(), "Assignment section.");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a, mb.DeclareVariable("a", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * b, mb.DeclareVariable("b", u16));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * c, mb.DeclareVariable("c", u16));
  XLS_ASSERT_OK(mb.Assign(a, file.Shrl(x, y, SourceInfo()), u32));
  XLS_ASSERT_OK(mb.Assign(b, file.Slice(y, 16, 0, SourceInfo()), u16));
  XLS_ASSERT_OK(mb.Assign(c, file.Add(b, b, SourceInfo()), u16));
  XLS_ASSERT_OK(mb.AddOutputPort("out", u16, file.Add(b, c, SourceInfo())));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ReturnConstantArray) {
  VerilogFile file = NewVerilogFile();
  // The XLS IR package is just used for type management.
  Package package(TestBaseName());
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  Value ar_value = Make2DArray(7, {{0x33, 0x12, 0x42}, {0x1, 0x2, 0x3}});
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * ar,
                           mb.DeclareModuleConstant("ar", ar_value));
  XLS_ASSERT_OK(mb.AddOutputPort("out", package.GetTypeForValue(ar_value), ar));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, PassThroughArray) {
  VerilogFile file = NewVerilogFile();
  // The XLS IR package is just used for type management.
  Package package(TestBaseName());
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  ArrayType* ar_type = package.GetArrayType(4, package.GetBitsType(13));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a, mb.AddInputPort("a", ar_type));
  XLS_ASSERT_OK(mb.AddOutputPort("out", ar_type, a));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ReturnConstantTuple) {
  VerilogFile file = NewVerilogFile();
  // The XLS IR package is just used for type management.
  Package package(TestBaseName());
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  Value tuple =
      Value::Tuple({Value(UBits(0x8, 8)), Make1DArray(24, {0x3, 0x6, 0x9}),
                    Value(UBits(0xab, 16))});
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * t, mb.DeclareModuleConstant("t", tuple));
  XLS_ASSERT_OK(mb.AddOutputPort("out", package.GetTypeForValue(tuple), t));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, PassThroughTuple) {
  VerilogFile file = NewVerilogFile();
  // The XLS IR package is just used for type management.
  Package package(TestBaseName());
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  TupleType* tuple_type = package.GetTupleType(
      {package.GetBitsType(42), package.GetArrayType(7, package.GetBitsType(6)),
       package.GetTupleType({})});
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a, mb.AddInputPort("a", tuple_type));
  XLS_ASSERT_OK(mb.AddOutputPort("out", tuple_type, a));

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, SmulAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  BValue x_param = fb.Param("x", u32);
  BValue y_param = fb.Param("y", u32);
  BValue x_smul_y = fb.SMul(x_param, y_param);
  BValue z_param = fb.Param("z", u32);
  BValue z_smul_z = fb.SMul(z_param, z_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u32));
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("x_smul_y", x_smul_y.node(), {x, y}).status());
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("z_smul_z", z_smul_z.node(), {z, z}).status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, SmulpAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  BValue x_param = fb.Param("x", u32);
  BValue y_param = fb.Param("y", u32);
  BValue x_smulp_y = fb.SMulp(x_param, y_param);
  BValue z_param = fb.Param("z", u32);
  BValue z_smulp_z = fb.SMulp(z_param, z_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u32));
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("x_smulp_y", x_smulp_y.node(), {x, y}).status());
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("z_smulp_z", z_smulp_z.node(), {z, z}).status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, UmulpAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  BValue x_param = fb.Param("x", u32);
  BValue y_param = fb.Param("y", u32);
  BValue x_umulp_y = fb.UMulp(x_param, y_param);
  BValue z_param = fb.Param("z", u32);
  BValue z_umulp_z = fb.UMulp(z_param, z_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u32));
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("x_umulp_y", x_umulp_y.node(), {x, y}).status());
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("z_umulp_z", z_umulp_z.node(), {z, z}).status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, DynamicBitSliceAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  Type* u16 = package.GetBitsType(16);
  BValue y_param = fb.Param("y", u32);
  BValue z_param = fb.Param("z", u32);
  BValue dyn_slice_x_y_5 = fb.DynamicBitSlice(fb.Param("x", u32), y_param, 5);
  BValue dyn_slice_y_z_5 = fb.DynamicBitSlice(y_param, z_param, 5);
  BValue dyn_slice_w_z_10 = fb.DynamicBitSlice(fb.Param("w", u16), z_param, 10);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * w, mb.AddInputPort("w", u16));

  XLS_ASSERT_OK(
      mb.EmitAsAssignment("dyn_slice_x_y_5", dyn_slice_x_y_5.node(), {x, y})
          .status());
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("dyn_slice_y_z_5", dyn_slice_y_z_5.node(), {y, z})
          .status());
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("dyn_slice_w_z_10", dyn_slice_w_z_10.node(), {w, z})
          .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, DynamicBitSliceStartAlwaysInBounds) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u8 = package.GetBitsType(8);
  Type* u3 = package.GetBitsType(3);
  Type* u4 = package.GetBitsType(4);
  BValue x_param = fb.Param("x", u8);
  BValue y_param = fb.Param("y", u3);
  BValue z_param = fb.Param("z", u4);
  BValue dyn_slice_x_u8_y_u3_1 = fb.DynamicBitSlice(x_param, y_param, 1);
  BValue dyn_slice_x_u8_z_u4_1 = fb.DynamicBitSlice(x_param, z_param, 1);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u8));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u3));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u4));

  XLS_ASSERT_OK(mb.EmitAsAssignment("dyn_slice_x_u8_y_u3_1",
                                    dyn_slice_x_u8_y_u3_1.node(), {x, y})
                    .status());

  XLS_ASSERT_OK(mb.EmitAsAssignment("dyn_slice_x_u8_y_u4_1",
                                    dyn_slice_x_u8_z_u4_1.node(), {x, z})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, BitSliceUpdateAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  Type* u16 = package.GetBitsType(16);
  Type* u8 = package.GetBitsType(8);

  BValue x_param = fb.Param("x", u32);
  BValue start_param = fb.Param("start", u16);
  BValue value_param = fb.Param("value", u8);
  BValue update = fb.BitSliceUpdate(x_param, start_param, value_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * start, mb.AddInputPort("start", u16));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * value, mb.AddInputPort("value", u8));
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("slice_update", update.node(), {x, start, value})
          .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ArrayIndexAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  Type* big_array = package.GetArrayType(
      6, package.GetArrayType(16, package.GetArrayType(4, u32)));
  BValue x_param = fb.Param("x", big_array);
  BValue y_param = fb.Param("y", u32);
  BValue z_param = fb.Param("z", u32);
  BValue array_index_x_y_z = fb.ArrayIndex(x_param, {y_param, z_param});
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u32));

  XLS_ASSERT_OK(mb.EmitAsAssignment("array_index_x_y_z",
                                    array_index_x_y_z.node(), {x, y, z})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, PrioritySelectAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u3 = package.GetBitsType(3);
  Type* u32 = package.GetBitsType(32);
  BValue s_param = fb.Param("s", u3);
  BValue x_param = fb.Param("x", u32);
  BValue y_param = fb.Param("y", u32);
  BValue z_param = fb.Param("z", u32);
  BValue d_param = fb.Param("d", u32);
  BValue priority_select =
      fb.PrioritySelect(s_param, {x_param, y_param, z_param}, d_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s, mb.AddInputPort("s", u3));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * z, mb.AddInputPort("z", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d, mb.AddInputPort("d", u32));

  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select", priority_select.node(),
                                    {s, x, y, z, d})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, TwoWayPrioritySelectAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u1 = package.GetBitsType(1);
  Type* u32 = package.GetBitsType(32);
  BValue s_param = fb.Param("s", u1);
  BValue x_param = fb.Param("x", u32);
  BValue d_param = fb.Param("d", u32);
  BValue priority_select = fb.PrioritySelect(s_param, {x_param}, d_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s, mb.AddInputPort("s", u1));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d, mb.AddInputPort("d", u32));

  XLS_ASSERT_OK(
      mb.EmitAsAssignment("priority_select", priority_select.node(), {s, x, d})
          .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, SimilarPrioritySelects) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u2 = package.GetBitsType(2);
  Type* u32 = package.GetBitsType(32);
  BValue s1_param = fb.Param("s1", u2);
  BValue s2_param = fb.Param("s2", u2);
  BValue x1_param = fb.Param("x1", u32);
  BValue x2_param = fb.Param("x2", u32);
  BValue y1_param = fb.Param("y1", u32);
  BValue y2_param = fb.Param("y2", u32);
  BValue d1_param = fb.Param("d1", u32);
  BValue d2_param = fb.Param("d2", u32);
  BValue priority_select1 =
      fb.PrioritySelect(s1_param, {x1_param, y1_param}, d1_param);
  BValue priority_select2 =
      fb.PrioritySelect(s2_param, {x2_param, y2_param}, d2_param);
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({priority_select1, priority_select2})));

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s1, mb.AddInputPort("s1", u2));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s2, mb.AddInputPort("s2", u2));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x1, mb.AddInputPort("x1", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x2, mb.AddInputPort("x2", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y1, mb.AddInputPort("y1", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y2, mb.AddInputPort("y2", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d1, mb.AddInputPort("d1", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d2, mb.AddInputPort("d2", u32));

  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select1", priority_select1.node(),
                                    {s1, x1, y1, d1})
                    .status());
  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select2", priority_select2.node(),
                                    {s2, x2, y2, d2})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, DifferentPrioritySelects) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u1 = package.GetBitsType(1);
  Type* u2 = package.GetBitsType(2);
  Type* u32 = package.GetBitsType(32);
  BValue s1_param = fb.Param("s1", u2);
  BValue x1_param = fb.Param("x1", u32);
  BValue y1_param = fb.Param("y1", u32);
  BValue d1_param = fb.Param("d1", u32);
  BValue s2_param = fb.Param("s2", u1);
  BValue x2_param = fb.Param("x2", u32);
  BValue d2_param = fb.Param("d2", u32);
  BValue priority_select1 =
      fb.PrioritySelect(s1_param, {x1_param, y1_param}, d1_param);
  BValue priority_select2 = fb.PrioritySelect(s2_param, {x2_param}, d2_param);
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({priority_select1, priority_select2})));

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s1, mb.AddInputPort("s1", u2));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x1, mb.AddInputPort("x1", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y1, mb.AddInputPort("y1", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d1, mb.AddInputPort("d1", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s2, mb.AddInputPort("s2", u1));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x2, mb.AddInputPort("x2", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d2, mb.AddInputPort("d2", u32));

  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select1", priority_select1.node(),
                                    {s1, x1, y1, d1})
                    .status());
  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select2", priority_select2.node(),
                                    {s2, x2, d2})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, SimilarArrayPrioritySelects) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u2 = package.GetBitsType(2);
  Type* u32 = package.GetBitsType(32);
  Type* big_array = package.GetArrayType(
      6, package.GetArrayType(16, package.GetArrayType(4, u32)));
  BValue s1_param = fb.Param("s1", u2);
  BValue s2_param = fb.Param("s2", u2);
  BValue x1_param = fb.Param("x1", big_array);
  BValue x2_param = fb.Param("x2", big_array);
  BValue y1_param = fb.Param("y1", big_array);
  BValue y2_param = fb.Param("y2", big_array);
  BValue d1_param = fb.Param("d1", big_array);
  BValue d2_param = fb.Param("d2", big_array);
  BValue priority_select1 =
      fb.PrioritySelect(s1_param, {x1_param, y1_param}, d1_param);
  BValue priority_select2 =
      fb.PrioritySelect(s2_param, {x2_param, y2_param}, d2_param);
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({priority_select1, priority_select2})));

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s1, mb.AddInputPort("s1", u2));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s2, mb.AddInputPort("s2", u2));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x1, mb.AddInputPort("x1", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x2, mb.AddInputPort("x2", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y1, mb.AddInputPort("y1", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y2, mb.AddInputPort("y2", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d1, mb.AddInputPort("d1", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d2, mb.AddInputPort("d2", big_array));

  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select1", priority_select1.node(),
                                    {s1, x1, y1, d1})
                    .status());
  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select2", priority_select2.node(),
                                    {s2, x2, y2, d2})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, DifferentArrayPrioritySelects) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u1 = package.GetBitsType(1);
  Type* u2 = package.GetBitsType(2);
  Type* u32 = package.GetBitsType(32);
  Type* big_array = package.GetArrayType(
      6, package.GetArrayType(16, package.GetArrayType(4, u32)));
  BValue s1_param = fb.Param("s1", u2);
  BValue x1_param = fb.Param("x1", big_array);
  BValue y1_param = fb.Param("y1", big_array);
  BValue d1_param = fb.Param("d1", big_array);
  BValue s2_param = fb.Param("s2", u1);
  BValue x2_param = fb.Param("x2", big_array);
  BValue d2_param = fb.Param("d2", big_array);
  BValue priority_select1 =
      fb.PrioritySelect(s1_param, {x1_param, y1_param}, d1_param);
  BValue priority_select2 = fb.PrioritySelect(s2_param, {x2_param}, d2_param);
  XLS_ASSERT_OK(
      fb.BuildWithReturnValue(fb.Tuple({priority_select1, priority_select2})));

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s1, mb.AddInputPort("s1", u2));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x1, mb.AddInputPort("x1", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y1, mb.AddInputPort("y1", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d1, mb.AddInputPort("d1", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * s2, mb.AddInputPort("s2", u1));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x2, mb.AddInputPort("x2", big_array));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * d2, mb.AddInputPort("d2", big_array));

  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select1", priority_select1.node(),
                                    {s1, x1, y1, d1})
                    .status());
  XLS_ASSERT_OK(mb.EmitAsAssignment("priority_select2", priority_select2.node(),
                                    {s2, x2, d2})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ShraAsFunction) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u32 = package.GetBitsType(32);
  BValue x_param = fb.Param("x", u32);
  BValue y_param = fb.Param("y", u32);
  BValue x_shra_y = fb.Shra(x_param, y_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("x_smul_y", x_shra_y.node(), {x, y}).status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ShraAsFunctionSingleBit) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  Type* u1 = package.GetBitsType(1);
  BValue x_param = fb.Param("x", u1);
  BValue y_param = fb.Param("y", u1);
  BValue x_shra_y = fb.Shra(x_param, y_param);
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u1));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u1));
  XLS_ASSERT_OK(
      mb.EmitAsAssignment("x_smul_y", x_shra_y.node(), {x, y}).status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ArrayUpdate1D) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  ArrayType* array_type = package.GetArrayType(4, package.GetBitsType(32));
  BValue array = fb.Param("array", array_type);
  BValue index = fb.Param("index", package.GetBitsType(2));
  BValue value = fb.Param("value", package.GetBitsType(32));
  BValue updated_array = fb.ArrayUpdate(array, value, /*indices=*/{index});
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * array_ref,
                           mb.AddInputPort("array", array_type));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * index_ref,
                           mb.AddInputPort("index", package.GetBitsType(2)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * value_ref,
                           mb.AddInputPort("value", package.GetBitsType(32)));
  XLS_ASSERT_OK(mb.EmitAsAssignment("updated_array", updated_array.node(),
                                    {array_ref, index_ref, value_ref})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ArrayUpdateRepeatedUse) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  ArrayType* array_type = package.GetArrayType(4, package.GetBitsType(32));
  BValue array = fb.Param("array", array_type);
  BValue index = fb.Param("index", package.GetBitsType(2));
  BValue value = fb.Param("value", package.GetBitsType(32));
  BValue updated_array = fb.ArrayUpdate(array, value, /*indices=*/{index});
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * array_ref,
                           mb.AddInputPort("array", array_type));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * index_ref,
                           mb.AddInputPort("index", package.GetBitsType(2)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * value_ref,
                           mb.AddInputPort("value", package.GetBitsType(32)));

  XLS_ASSERT_OK(mb.EmitAsAssignment("updated_array_a", updated_array.node(),
                                    {array_ref, index_ref, value_ref})
                    .status());
  XLS_ASSERT_OK(mb.EmitAsAssignment("updated_array_b", updated_array.node(),
                                    {array_ref, index_ref, value_ref})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ArrayUpdateGenvarCollision) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  ArrayType* array_type = package.GetArrayType(4, package.GetBitsType(1));
  BValue array = fb.Param("array", array_type);
  BValue index = fb.Param("index", package.GetBitsType(2));
  BValue colliding_value = fb.Param("__i0", package.GetBitsType(1));
  BValue updated_array =
      fb.ArrayUpdate(array, colliding_value, /*indices=*/{index});
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * array_ref,
                           mb.AddInputPort("array", array_type));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * index_ref,
                           mb.AddInputPort("index", package.GetBitsType(2)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * colliding_ref,
                           mb.AddInputPort("__i0", package.GetBitsType(1)));

  XLS_ASSERT_OK(mb.EmitAsAssignment("updated_array", updated_array.node(),
                                    {array_ref, colliding_ref, index_ref})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ArrayUpdate4D) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  // 4D array of shape [4][3][2][5] with element type u32
  Type* u32 = package.GetBitsType(32);
  Type* d3 = package.GetArrayType(5, u32);
  Type* d2 = package.GetArrayType(2, d3);
  Type* d1 = package.GetArrayType(3, d2);
  ArrayType* array_type = package.GetArrayType(4, d1);

  // Parameters: 4D array, two indices (for the first two dimensions), and a 2D
  // value
  BValue array = fb.Param("array", array_type);
  BValue idx0 = fb.Param("idx0", package.GetBitsType(2));  // for dim size 4
  BValue idx1 = fb.Param("idx1", package.GetBitsType(2));  // for dim size 3
  BValue value = fb.Param("value", d2);                    // 2D subarray [2][5]

  // Update slice array[idx0][idx1][*][*] with 2D value
  BValue updated_array = fb.ArrayUpdate(array, value, /*indices=*/{idx0, idx1});
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * array_ref,
                           mb.AddInputPort("array", array_type));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * idx0_ref,
                           mb.AddInputPort("idx0", package.GetBitsType(2)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * idx1_ref,
                           mb.AddInputPort("idx1", package.GetBitsType(2)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * value_ref, mb.AddInputPort("value", d2));
  // Emit with inputs ordered to match ArrayUpdate operands: array, value,
  // indices...
  XLS_ASSERT_OK(mb.EmitAsAssignment("updated_array", updated_array.node(),
                                    {array_ref, value_ref, idx0_ref, idx1_ref})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, ArrayUpdateWithTupleWithNestedArray) {
  VerilogFile file = NewVerilogFile();
  Package package(TestBaseName());
  FunctionBuilder fb(TestBaseName(), &package);
  // Make a 1D array of tuples. Each tuple has:
  //  - a 1D array of 4 elements of u8, and
  //  - a single u16 scalar.
  Type* u8 = package.GetBitsType(8);
  Type* u16 = package.GetBitsType(16);
  ArrayType* inner_array_type = package.GetArrayType(4, u8);
  TupleType* tuple_type = package.GetTupleType({inner_array_type, u16});
  ArrayType* array_type = package.GetArrayType(3, tuple_type);

  // Parameters: the array, an index into the 1D array, and a tuple value to
  // replace the array element at that index.
  BValue array = fb.Param("array", array_type);
  BValue idx = fb.Param("idx", package.GetBitsType(2));  // for dim size 3
  BValue value = fb.Param("value", tuple_type);

  // Update array[idx] with the tuple value.
  BValue updated_array = fb.ArrayUpdate(array, value, /*indices=*/{idx});
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * array_ref,
                           mb.AddInputPort("array", array_type));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * idx_ref,
                           mb.AddInputPort("idx", package.GetBitsType(2)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * value_ref,
                           mb.AddInputPort("value", tuple_type));
  // Emit with inputs ordered to match ArrayUpdate operands: array, value, idx.
  XLS_ASSERT_OK(mb.EmitAsAssignment("updated_array", updated_array.node(),
                                    {array_ref, value_ref, idx_ref})
                    .status());

  ExpectVerilogEqualToGoldenFile(GoldenFilePath(kTestName, kTestdataPath),
                                 file.Emit());
}

TEST_P(ModuleBuilderTest, NameCollisionsOnPorts) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  XLS_ASSERT_OK(mb.AddInputPort("x", u32).status());
  EXPECT_THAT(mb.AddInputPort("x", u32),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unable to name input port `x` on module")));
}

TEST_P(ModuleBuilderTest, NameCollisionsBetweenRegAndPortRegDeclaredFirst) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  XLS_ASSERT_OK(
      mb.DeclareRegister("x", u32, file.Literal(UBits(0, 32), SourceInfo()))
          .status());
  EXPECT_THAT(mb.AddInputPort("x", u32),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unable to name input port `x` on module")));
}

TEST_P(ModuleBuilderTest, NameCollisionsBetweenRegAndPortRegDeclaredSecond) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");

  // A name collision is not an error if the port is declared before the reg
  // because the reg has some flexibility when named (it can have a uniquifying
  // suffix);
  XLS_ASSERT_OK(mb.AddInputPort("x", u32).status());
  XLS_ASSERT_OK(
      mb.DeclareRegister("x", u32, file.Literal(UBits(0, 32), SourceInfo()))
          .status());
}

TEST_P(ModuleBuilderTest, PortNamedWithVerilogKeyword) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  EXPECT_THAT(
      mb.AddInputPort("module", u32),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Unable to name input port `module` on module")));
}

TEST_P(ModuleBuilderTest, RegNamedWithVerilogKeyword) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  // Reg names have some flexibility when named (it can have a
  // uniquifying/sanitizing suffix);
  XLS_ASSERT_OK(mb.DeclareRegister("module", u32,
                                   file.Literal(UBits(0, 32), SourceInfo()))
                    .status());
}

TEST_P(ModuleBuilderTest, PortCollidesWithClockName) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  EXPECT_THAT(mb.AddInputPort("clk", u32),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Unable to name input port `clk` on module")));
}

TEST_P(ModuleBuilderTest, PortCollidesWithModuleName) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb("my,module", &file, codegen_options(),
                   /*clk_name=*/"clk");
  EXPECT_THAT(
      mb.AddInputPort("my_module", u32),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr(
              "Unable to name input port `my_module` on module `my_module`")));
}

TEST_P(ModuleBuilderTest, PropagatesSourceInfo) {
  Package package(TestBaseName());
  package.SetFileno(Fileno(0), "test.x");
  Type* u1 = package.GetBitsType(1);
  Type* u32 = package.GetBitsType(32);

  SourceInfo type_var_loc(SourceLocation(Fileno(0), Lineno(1), Colno(2)));
  SourceInfo bits_var_loc(SourceLocation(Fileno(0), Lineno(3), Colno(4)));
  SourceInfo add_loc(SourceLocation(Fileno(0), Lineno(5), Colno(6)));
  SourceInfo gate_loc(SourceLocation(Fileno(0), Lineno(7), Colno(8)));
  SourceInfo reg_loc(SourceLocation(Fileno(0), Lineno(9), Colno(10)));

  FunctionBuilder fb(TestBaseName(), &package);
  BValue cond_param = fb.Param("cond", u1);
  BValue x_param = fb.Param("x", u32);
  BValue y_param = fb.Param("y", u32);
  BValue sum_node = fb.Add(x_param, y_param, add_loc, "sum");
  BValue gated_node = fb.Gate(cond_param, sum_node, gate_loc, "gated");
  XLS_ASSERT_OK(fb.Build());

  VerilogFile file(GetFileType(), AnnotationType::kSrcAttribute,
                   package.fileno_to_name());
  ResetProto reset;
  reset.set_name("rst");
  reset.set_asynchronous(false);
  reset.set_active_low(false);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk", reset);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond, mb.AddInputPort("cond", u1));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * y, mb.AddInputPort("y", u32));

  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * type_var,
                           mb.DeclareVariable("type_var", u32, type_var_loc));
  XLS_ASSERT_OK(mb.Assign(type_var, x, u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * bits_var,
                           mb.DeclareVariable("bits_var", 16, bits_var_loc));
  XLS_ASSERT_OK(mb.Assign(bits_var, file.Slice(x, 15, 0, SourceInfo()),
                          package.GetBitsType(16)));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * sum,
                           mb.EmitAsAssignment("sum", sum_node.node(), {x, y}));
  XLS_ASSERT_OK_AND_ASSIGN(
      IndexableExpression * gated,
      mb.EmitGate(gated_node.node()->As<Gate>(), cond, sum));

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register reg,
      mb.DeclareRegister("r", u32, gated,
                         file.Literal(UBits(0, 32), SourceInfo()), reg_loc));
  XLS_ASSERT_OK(mb.AssignRegisters({reg}));
  XLS_ASSERT_OK(mb.AddOutputPort("out", u32, reg.ref));

  std::string verilog = file.Emit();
  EXPECT_THAT(
      verilog,
      HasSubstr("  (* src = \"test.x:1.2-1.2\" *)\n  wire [31:0] type_var;"));
  EXPECT_THAT(
      verilog,
      HasSubstr("  (* src = \"test.x:3.4-3.4\" *)\n  wire [15:0] bits_var;"));
  EXPECT_THAT(
      verilog,
      HasSubstr("  (* src = \"test.x:5.6-5.6\" *)\n  wire [31:0] sum;"));
  EXPECT_THAT(
      verilog,
      HasSubstr("  (* src = \"test.x:7.8-7.8\" *)\n  wire [31:0] gated;"));
  EXPECT_THAT(verilog,
              HasSubstr("  (* src = \"test.x:9.10-9.10\" *)\n  reg [31:0] r;"));
  EXPECT_THAT(verilog, HasSubstr("      (* src = \"test.x:9.10-9.10\" *)\n"
                                 "      r <= 32'h0000_0000;"));
  EXPECT_THAT(verilog, HasSubstr("      (* src = \"test.x:9.10-9.10\" *)\n"
                                 "      r <= gated;"));
}

TEST_P(ModuleBuilderTest, DoubleUnderscoreNumericPortsAndModuleName) {
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);

  // Input/output (both Type* and bit_count overloads), clock, and reset ports
  // named "__1" all succeed verbatim without mangling to "name__1".
  {
    VerilogFile file = NewVerilogFile();
    ModuleBuilder in_type("in_type", &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * in32, in_type.AddInputPort("__1", u32));
    EXPECT_EQ(in32->GetName(), "__1");

    ModuleBuilder in_bits("in_bits", &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * in8, in_bits.AddInputPort("__1", 8));
    EXPECT_EQ(in8->GetName(), "__1");

    ModuleBuilder out_type("out_type", &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a32, out_type.AddInputPort("in", u32));
    XLS_ASSERT_OK(out_type.AddOutputPort("__1", u32, a32));

    ModuleBuilder out_bits("out_bits", &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a8, out_bits.AddInputPort("in", 8));
    XLS_ASSERT_OK(out_bits.AddOutputPort("__1", 8, a8));

    ModuleBuilder with_clk("with_clk", &file, codegen_options(),
                           /*clk_name=*/"__1");
    ASSERT_NE(with_clk.clock(), nullptr);
    EXPECT_EQ(with_clk.clock()->GetName(), "__1");

    ResetProto reset;
    reset.set_name("__1");
    reset.set_asynchronous(false);
    reset.set_active_low(false);
    ModuleBuilder with_rst("with_rst", &file, codegen_options(),
                           /*clk_name=*/"clk", reset);
    ASSERT_TRUE(with_rst.reset().has_value());
    EXPECT_EQ(with_rst.reset()->signal->GetName(), "__1");

    std::string verilog = file.Emit();
    EXPECT_THAT(verilog, HasSubstr("input wire [31:0] __1"));
    EXPECT_THAT(verilog, HasSubstr("input wire [7:0] __1"));
    EXPECT_THAT(verilog, HasSubstr("output wire [31:0] __1"));
    EXPECT_THAT(verilog, HasSubstr("output wire [7:0] __1"));
    EXPECT_THAT(verilog, HasSubstr("input wire __1"));
    EXPECT_THAT(verilog, Not(HasSubstr("name__1")));
  }

  // Module named "__1" rejects port/assert "__1" as collision and allows
  // "name__1".
  {
    VerilogFile file = NewVerilogFile();
    ModuleBuilder mb("__1", &file, codegen_options());
    EXPECT_THAT(
        mb.AddInputPort("__1", u32),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("Unable to name input port `__1` on module `__1` "
                           "because it collides with another identifier")));
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * in, mb.AddInputPort("name__1", u32));
    EXPECT_EQ(in->GetName(), "name__1");
    EXPECT_THAT(
        mb.AddOutputPort("__1", u32, in),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("Unable to name output port `__1` on module `__1` "
                           "because it collides with another identifier")));
    if (UseSystemVerilog()) {
      FunctionBuilder fb("assert_fn", &p);
      BValue cond = fb.Param("cond", p.GetBitsType(1));
      BValue asrt = fb.Assert(fb.AfterAll({}), cond, "fail", "__1");
      XLS_ASSERT_OK(fb.Build());
      EXPECT_THAT(
          mb.EmitAssert(asrt.node()->As<Assert>(),
                        file.Literal1(1, SourceInfo())),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   AllOf(HasSubstr("Unable to name assert label `__1` on "
                                   "module `__1` because it collides with "
                                   "another identifier"),
                         Not(HasSubstr("valid SystemVerilog identifier")))));
    }
  }
}

TEST_P(ModuleBuilderTest, EmitAssertAndDeclareVariableInteraction) {
  if (!UseSystemVerilog()) {
    return;
  }
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  BValue asrt_num = fb.Assert(fb.AfterAll({}), cond, "fail_num", "__1");
  BValue asrt_foo = fb.Assert(fb.AfterAll({}), cond, "fail_foo", "foo");
  XLS_ASSERT_OK(fb.Build());

  // EmitAssert("__1") and DeclareVariable("__1") succeed in either order.
  for (bool assert_first : {true, false}) {
    SCOPED_TRACE(assert_first);
    VerilogFile file = NewVerilogFile();
    ModuleBuilder mb(TestBaseName(), &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
    if (assert_first) {
      XLS_ASSERT_OK(mb.EmitAssert(asrt_num.node()->As<Assert>(), cond_ref));
    }
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * var, mb.DeclareVariable("__1", u1));
    EXPECT_EQ(var->GetName(), "name__1");
    if (!assert_first) {
      XLS_ASSERT_OK(mb.EmitAssert(asrt_num.node()->As<Assert>(), cond_ref));
    }
    std::string verilog = file.Emit();
    EXPECT_THAT(verilog, HasSubstr("__1: assert"));
    EXPECT_THAT(verilog, HasSubstr("wire name__1;"));
    EXPECT_THAT(verilog, Not(HasSubstr("name__1: assert")));
  }

  // EmitAssert("foo") followed by DeclareVariable("foo") -> wire "foo__1".
  {
    VerilogFile file = NewVerilogFile();
    ModuleBuilder mb(TestBaseName(), &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
    XLS_ASSERT_OK(mb.EmitAssert(asrt_foo.node()->As<Assert>(), cond_ref));
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * var, mb.DeclareVariable("foo", u1));
    EXPECT_EQ(var->GetName(), "foo__1");
    std::string verilog = file.Emit();
    EXPECT_THAT(verilog, HasSubstr("foo: assert"));
    EXPECT_THAT(verilog, HasSubstr("wire foo__1;"));
  }

  // Earlier wire "foo" followed by EmitAssert("foo") -> kInvalidArgument
  // collision.
  {
    VerilogFile file = NewVerilogFile();
    ModuleBuilder mb(TestBaseName(), &file, codegen_options());
    XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
    XLS_ASSERT_OK(mb.DeclareVariable("foo", u1).status());
    EXPECT_THAT(
        mb.EmitAssert(asrt_foo.node()->As<Assert>(), cond_ref),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("collides with another identifier"),
                       Not(HasSubstr("valid SystemVerilog identifier")))));
  }
}

TEST_P(ModuleBuilderTest, SanitizeBeforeUniquifyKeywordRegisterAndAssert) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register reg1,
      mb.DeclareRegister("module", u32,
                         file.Literal(UBits(0, 32), SourceInfo())));
  EXPECT_EQ(reg1.ref->GetName(), "module_");

  XLS_ASSERT_OK_AND_ASSIGN(
      ModuleBuilder::Register reg2,
      mb.DeclareRegister("module_", u32,
                         file.Literal(UBits(0, 32), SourceInfo())));
  EXPECT_EQ(reg2.ref->GetName(), "module___1");

  if (UseSystemVerilog()) {
    FunctionBuilder fb(TestBaseName(), &p);
    BValue cond = fb.Param("cond", u1);
    BValue asrt = fb.Assert(fb.AfterAll({}), cond, "fail", "module_");
    XLS_ASSERT_OK(fb.Build());
    EXPECT_THAT(
        mb.EmitAssert(asrt.node()->As<Assert>(),
                      file.Literal1(1, SourceInfo())),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("collides with another identifier"),
                       Not(HasSubstr("valid SystemVerilog identifier")))));
  }
}

TEST_P(ModuleBuilderTest, FailedExactNameReservationsDoNotPoisonNameUniquer) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  Type* u32 = p.GetBitsType(32);
  ArrayType* arr_type = p.GetArrayType(2, u32);

  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  BValue asrt_bad = fb.Assert(fb.AfterAll({}), cond, "fail", "a bad");
  BValue asrt_x = fb.Assert(fb.AfterAll({}), cond, "fail", "x");
  XLS_ASSERT_OK(fb.Build());

  CodegenOptions options = codegen_options();
  options.emit_sv_types(true);
  ModuleBuilder mb(TestBaseName(), &file, options);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * arr_in, mb.AddInputPort("arr", arr_type));

  // Invalid syntax "a bad" must not poison "a_bad" in name_uniquer_.
  EXPECT_THAT(mb.AddInputPort("a bad", u32),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(mb.AddOutputPort("a bad", u32, x),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(mb.AddOutputPort("a bad", 32, x),
              StatusIs(absl::StatusCode::kInvalidArgument));
  if (UseSystemVerilog()) {
    EXPECT_THAT(mb.EmitAssert(asrt_bad.node()->As<Assert>(),
                              file.Literal1(1, SourceInfo())),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Assert label must be a valid SystemVerilog "
                                   "identifier.")));
  }
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * a_bad_var,
                           mb.DeclareVariable("a_bad", u32));
  EXPECT_EQ(a_bad_var->GetName(), "a_bad");

  // Colliding "x" must not consume sequential IDs in name_uniquer_.
  auto collision = StatusIs(absl::StatusCode::kInvalidArgument,
                            HasSubstr("collides with another identifier"));
  EXPECT_THAT(mb.AddInputPort("x", u32), collision);
  EXPECT_THAT(mb.AddOutputPort("x", u32, x), collision);
  EXPECT_THAT(mb.AddOutputPort("x", 32, x), collision);
  if (UseSystemVerilog()) {
    EXPECT_THAT(mb.EmitAssert(asrt_x.node()->As<Assert>(),
                              file.Literal1(1, SourceInfo())),
                collision);
  }
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x_var, mb.DeclareVariable("x", u32));
  EXPECT_EQ(x_var->GetName(), "x__1");

  // Precondition failures (zero-width input, array sv_type output) must not
  // leak the port name.
  EXPECT_THAT(mb.AddInputPort("zero_w", p.GetBitsType(0)), Not(IsOk()));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * zero_w_ok,
                           mb.AddInputPort("zero_w", u32));
  EXPECT_EQ(zero_w_ok->GetName(), "zero_w");

  EXPECT_THAT(mb.AddOutputPort("arr_out", arr_type, arr_in,
                               /*sv_type=*/"my_arr_t"),
              StatusIs(absl::StatusCode::kUnimplemented));
  XLS_ASSERT_OK(mb.AddOutputPort("arr_out", arr_type, arr_in));
}

TEST_P(ModuleBuilderTest, DialectKeywordsForPortsAndOverriddenAsserts) {
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  Type* u32 = p.GetBitsType(32);

  // Port named "class" is accepted in Verilog mode and rejected in
  // SystemVerilog mode.
  {
    VerilogFile file = NewVerilogFile();
    ModuleBuilder mb(TestBaseName(), &file, codegen_options());
    if (UseSystemVerilog()) {
      EXPECT_THAT(
          mb.AddInputPort("class", u32),
          StatusIs(absl::StatusCode::kInvalidArgument,
                   HasSubstr("not a valid SystemVerilog identifier or is a "
                             "reserved keyword")));
    } else {
      XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cls, mb.AddInputPort("class", u32));
      EXPECT_EQ(cls->GetName(), "class");
    }
  }

  // EmitAssert directly with use_system_verilog = false + OpOverride(kAssert)
  // still rejects SystemVerilog-only keywords such as "unique0" and "assert".
  if (!UseSystemVerilog()) {
    VerilogFile file = NewVerilogFile();
    CodegenOptions options = codegen_options();
    options.SetOpOverride(
        Op::kAssert, OpOverrideAssertion(
                         R"({label}: `MY_ASSERT({condition}, "{message}"))"));
    ModuleBuilder mb(TestBaseName(), &file, options);
    Expression* one = file.Literal1(1, SourceInfo());

    FunctionBuilder fb(TestBaseName(), &p);
    BValue cond = fb.Param("cond", u1);
    BValue asrt_unique0 = fb.Assert(fb.AfterAll({}), cond, "fail", "unique0");
    BValue asrt_assert = fb.Assert(fb.AfterAll({}), cond, "fail", "assert");
    BValue asrt_ok = fb.Assert(fb.AfterAll({}), cond, "ok", "valid_label");
    XLS_ASSERT_OK(fb.Build());

    for (Node* asrt : {asrt_unique0.node(), asrt_assert.node()}) {
      EXPECT_THAT(mb.EmitAssert(asrt->As<Assert>(), one),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("Assert label must be a valid "
                                     "SystemVerilog identifier.")));
    }
    XLS_ASSERT_OK(mb.EmitAssert(asrt_ok.node()->As<Assert>(), one));
  }
}

TEST_P(ModuleBuilderTest, ReserveAndClaimExactName) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  Type* u32 = p.GetBitsType(32);
  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  BValue asrt_out = fb.Assert(fb.AfterAll({}), cond, "fail", "out");
  BValue asrt_lbl = fb.Assert(fb.AfterAll({}), cond, "fail", "lbl");
  XLS_ASSERT_OK(fb.Build());

  auto collision_for = [](std::string_view kind, std::string_view name) {
    return StatusIs(absl::StatusCode::kInvalidArgument,
                    AllOf(HasSubstr(absl::StrCat("Unable to name ", kind, " `",
                                                 name, "` on module")),
                          HasSubstr("collides with another identifier")));
  };

  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK(
      mb.ReserveExactName("in", ModuleBuilder::ExactNameKind::kInputPort));
  XLS_ASSERT_OK(
      mb.ReserveExactName("out", ModuleBuilder::ExactNameKind::kOutputPort));

  // Flexible variables are uniquified around a pre-reserved port, while the
  // matching port claims the exact name once.
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * in_var, mb.DeclareVariable("in", u32));
  EXPECT_EQ(in_var->GetName(), "in__1");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * in, mb.AddInputPort("in", u32));
  EXPECT_EQ(in->GetName(), "in");
  EXPECT_THAT(mb.AddInputPort("in", u32), collision_for("input port", "in"));

  // Wrong-kind claims cannot steal a pre-reserved output port slot.
  Expression* one = file.Literal1(1, SourceInfo());
  if (UseSystemVerilog()) {
    EXPECT_THAT(mb.EmitAssert(asrt_out.node()->As<Assert>(), one),
                AllOf(collision_for("assert label", "out"),
                      StatusIs(absl::StatusCode::kInvalidArgument,
                               Not(HasSubstr("output port")))));
  }
  EXPECT_THAT(mb.AddInputPort("out", u32), collision_for("input port", "out"));

  // Matching output port consumes the reservation once; both overloads then
  // reject duplicates.
  XLS_ASSERT_OK(mb.AddOutputPort("out", u32, in));
  EXPECT_THAT(mb.AddOutputPort("out", u32, in),
              collision_for("output port", "out"));
  EXPECT_THAT(mb.AddOutputPort("out", 32, in),
              collision_for("output port", "out"));

  if (UseSystemVerilog()) {
    XLS_ASSERT_OK(
        mb.ReserveExactName("lbl", ModuleBuilder::ExactNameKind::kAssertLabel));
    XLS_ASSERT_OK(mb.EmitAssert(asrt_lbl.node()->As<Assert>(), one));
    EXPECT_THAT(mb.EmitAssert(asrt_lbl.node()->As<Assert>(), one),
                collision_for("assert label", "lbl"));
  }
}

TEST_P(ModuleBuilderTest, FailedReserveExactNameDoesNotMutateState) {
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u32 = p.GetBitsType(32);
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());

  auto collision = StatusIs(absl::StatusCode::kInvalidArgument,
                            HasSubstr("collides with another identifier"));

  // Duplicate and wrong-kind pre-reservations fail without replacing or
  // consuming the original `kInputPort` slot.
  XLS_ASSERT_OK(
      mb.ReserveExactName("x", ModuleBuilder::ExactNameKind::kInputPort));
  EXPECT_THAT(
      mb.ReserveExactName("x", ModuleBuilder::ExactNameKind::kInputPort),
      collision);
  EXPECT_THAT(
      mb.ReserveExactName("x", ModuleBuilder::ExactNameKind::kOutputPort),
      collision);
  EXPECT_THAT(
      mb.AddOutputPort("x", 32, file.Literal(UBits(0, 32), SourceInfo())),
      collision);
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * x, mb.AddInputPort("x", u32));
  EXPECT_EQ(x->GetName(), "x");
  EXPECT_THAT(mb.AddInputPort("x", u32), collision);

  // A name already taken by a wire cannot be reserved, and the failure does not
  // let a later port claim it either.
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * w, mb.DeclareVariable("w", u32));
  EXPECT_EQ(w->GetName(), "w");
  EXPECT_THAT(
      mb.ReserveExactName("w", ModuleBuilder::ExactNameKind::kOutputPort),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("collides with another identifier")));
  EXPECT_THAT(mb.AddOutputPort("w", u32, x),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("collides with another identifier")));
}

auto IsInvalidCoverLabelError(std::string_view label) {
  return StatusIs(
      absl::StatusCode::kInvalidArgument,
      AllOf(HasSubstr("Unable to name cover label `" + std::string(label) +
                      "` on module"),
            HasSubstr("because it is not a valid SystemVerilog identifier or "
                      "is a reserved keyword."),
            Not(HasSubstr("collides"))));
}

auto IsCoverLabelCollisionError(std::string_view label) {
  return StatusIs(
      absl::StatusCode::kInvalidArgument,
      AllOf(HasSubstr("Unable to name cover label `" + std::string(label) +
                      "` on module"),
            HasSubstr("because it collides with another identifier"),
            Not(HasSubstr("valid SystemVerilog identifier"))));
}

TEST_P(ModuleBuilderTest, EmitCoverLabelValidation) {
  if (!UseSystemVerilog()) {
    return;
  }
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  BValue cover_num = fb.Cover(cond, "__1");
  BValue cover_dollar = fb.Cover(cond, "foo$bar");
  std::vector<xls::Cover*> bad_covers;
  for (std::string_view label : {"bad label", "cover", "$foo", "foo__1 "}) {
    bad_covers.push_back(fb.Cover(cond, label).node()->As<xls::Cover>());
  }
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  // `FunctionBuilder::Cover` rejects empty labels, but nodes made directly do
  // not go through that check.
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Cover * empty_cover,
      f->MakeNode<xls::Cover>(SourceInfo(), cond.node(), /*label=*/"",
                              /*original_label=*/std::nullopt));
  bad_covers.push_back(empty_cover);

  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
  // "foo__1 " must be reported as invalid syntax rather than a collision.
  XLS_ASSERT_OK(mb.AddInputPort("foo__1", u1).status());

  for (xls::Cover* cover : bad_covers) {
    EXPECT_THAT(mb.EmitCover(cover, cond_ref),
                IsInvalidCoverLabelError(cover->label()))
        << "label: `" << cover->label() << "`";
  }

  // Failed claims must not reserve the labels, not even in sanitized form.
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * bad_label,
                           mb.DeclareVariable("bad label", u1));
  EXPECT_EQ(bad_label->GetName(), "bad_label");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cover_var,
                           mb.DeclareVariable("cover", u1));
  EXPECT_EQ(cover_var->GetName(), "cover_");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * foo_var,
                           mb.DeclareVariable("foo__1", u1));
  EXPECT_EQ(foo_var->GetName(), "foo__2");

  // Valid numeric-underscore and non-leading-$ labels are emitted verbatim.
  XLS_ASSERT_OK(mb.EmitCover(cover_num.node()->As<xls::Cover>(), cond_ref));
  XLS_ASSERT_OK(mb.EmitCover(cover_dollar.node()->As<xls::Cover>(), cond_ref));
  std::string verilog = file.Emit();
  EXPECT_THAT(verilog, HasSubstr("__1: cover property"));
  EXPECT_THAT(verilog, HasSubstr("foo$bar: cover property"));
  EXPECT_THAT(verilog, Not(HasSubstr("name__1")));
}

TEST_P(ModuleBuilderTest, EmitCoverLabelCollisions) {
  if (!UseSystemVerilog()) {
    return;
  }
  VerilogFile file = NewVerilogFile();
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  BValue asrt = fb.Assert(fb.AfterAll({}), cond, "fail", "lbl");
  BValue cover_dup = fb.Cover(cond, "dup");
  // Covers colliding with: earlier cover, assert, input/output/clock ports,
  // module name, and earlier wire.
  std::vector<xls::Cover*> colliding_covers;
  for (std::string_view label :
       {"dup", "lbl", "cond", "out", "my_mod", "w", "clk"}) {
    colliding_covers.push_back(fb.Cover(cond, label).node()->As<xls::Cover>());
  }
  XLS_ASSERT_OK(fb.Build());

  ModuleBuilder mb("my_mod", &file, codegen_options(), /*clk_name=*/"clk");
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
  XLS_ASSERT_OK(mb.AddOutputPort("out", u1, cond_ref));
  XLS_ASSERT_OK(mb.DeclareVariable("w", u1).status());
  XLS_ASSERT_OK(mb.EmitAssert(asrt.node()->As<Assert>(), cond_ref));
  XLS_ASSERT_OK(mb.EmitCover(cover_dup.node()->As<xls::Cover>(), cond_ref));
  for (xls::Cover* cover : colliding_covers) {
    EXPECT_THAT(mb.EmitCover(cover, cond_ref),
                IsCoverLabelCollisionError(cover->label()))
        << "label: `" << cover->label() << "`";
  }

  // Colliding cover claims must not consume sequential IDs in `name_uniquer_`.
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_var, mb.DeclareVariable("cond", u1));
  EXPECT_EQ(cond_var->GetName(), "cond__1");
  EXPECT_THAT(file.Emit(), Not(HasSubstr("lbl: cover property")));
}

TEST_P(ModuleBuilderTest, EmitCoverWithoutSystemVerilogOrClockIgnoresLabels) {
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  std::vector<xls::Cover*> covers;
  for (std::string_view label : {"bad label", "cond", "dup", "dup"}) {
    covers.push_back(fb.Cover(cond, label).node()->As<xls::Cover>());
  }
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Cover * empty_cover,
      f->MakeNode<xls::Cover>(SourceInfo(), cond.node(), /*label=*/"",
                              /*original_label=*/std::nullopt));
  covers.push_back(empty_cover);

  if (!UseSystemVerilog()) {
    // Plain Verilog is a no-op with or without a clock, without reserving.
    for (std::optional<std::string_view> clk_name :
         {std::optional<std::string_view>(std::nullopt),
          std::optional<std::string_view>("clk")}) {
      VerilogFile file = NewVerilogFile();
      ModuleBuilder mb(TestBaseName(), &file, codegen_options(), clk_name);
      XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref,
                               mb.AddInputPort("cond", u1));
      for (xls::Cover* cover : covers) {
        EXPECT_THAT(mb.EmitCover(cover, cond_ref), IsOk()) << cover->label();
      }
      XLS_ASSERT_OK_AND_ASSIGN(LogicRef * dup, mb.DeclareVariable("dup", u1));
      EXPECT_EQ(dup->GetName(), "dup");
      EXPECT_THAT(file.Emit(), Not(HasSubstr("cover property")));
    }
    return;
  }

  // In SystemVerilog without a clock, missing-clock error takes precedence
  // without reserving labels.
  VerilogFile file = NewVerilogFile();
  ModuleBuilder mb(TestBaseName(), &file, codegen_options());
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
  for (xls::Cover* cover : covers) {
    EXPECT_THAT(
        mb.EmitCover(cover, cond_ref),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("Coverpoints require a clock to be present "
                                 "in the module."),
                       Not(HasSubstr("cover label")))))
        << cover->label();
  }
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * dup, mb.DeclareVariable("dup", u1));
  EXPECT_EQ(dup->GetName(), "dup");
}

TEST_P(ModuleBuilderTest, ReservedExactNamesForCoverLabels) {
  Package p(TestBaseName());
  Type* u1 = p.GetBitsType(1);
  FunctionBuilder fb(TestBaseName(), &p);
  BValue cond = fb.Param("cond", u1);
  BValue cover_out = fb.Cover(cond, "out");
  BValue cover_cov = fb.Cover(cond, "cov");
  BValue asrt_cov = fb.Assert(fb.AfterAll({}), cond, "fail", "cov");
  XLS_ASSERT_OK(fb.Build());

  VerilogFile file = NewVerilogFile();
  ModuleBuilder mb(TestBaseName(), &file, codegen_options(),
                   /*clk_name=*/"clk");

  // Cover labels always validate against SystemVerilog keywords regardless of
  // output dialect.
  EXPECT_THAT(
      mb.ReserveExactName("cover", ModuleBuilder::ExactNameKind::kCoverLabel),
      IsInvalidCoverLabelError("cover"));

  XLS_ASSERT_OK(
      mb.ReserveExactName("out", ModuleBuilder::ExactNameKind::kOutputPort));
  XLS_ASSERT_OK(
      mb.ReserveExactName("cov", ModuleBuilder::ExactNameKind::kCoverLabel));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cond_ref, mb.AddInputPort("cond", u1));
  XLS_ASSERT_OK_AND_ASSIGN(LogicRef * cov_var, mb.DeclareVariable("cov", u1));
  EXPECT_EQ(cov_var->GetName(), "cov__1");

  if (UseSystemVerilog()) {
    // Wrong-kind claims fail without consuming the reservation.
    EXPECT_THAT(mb.EmitCover(cover_out.node()->As<xls::Cover>(), cond_ref),
                IsCoverLabelCollisionError("out"));
    EXPECT_THAT(
        mb.EmitAssert(asrt_cov.node()->As<Assert>(), cond_ref),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("Unable to name assert label `cov` on module"),
                       HasSubstr("collides with another identifier"))));

    // The cover's reservation can be claimed exactly once.
    XLS_ASSERT_OK(mb.EmitCover(cover_cov.node()->As<xls::Cover>(), cond_ref));
    EXPECT_THAT(mb.EmitCover(cover_cov.node()->As<xls::Cover>(), cond_ref),
                IsCoverLabelCollisionError("cov"));
  }

  XLS_ASSERT_OK(mb.AddOutputPort("out", u1, cond_ref));
  std::string verilog = file.Emit();
  EXPECT_THAT(verilog, HasSubstr("output wire out"));
  if (UseSystemVerilog()) {
    EXPECT_THAT(verilog, HasSubstr("cov: cover property"));
    EXPECT_THAT(verilog, Not(HasSubstr("out: cover property")));
  }
}

INSTANTIATE_TEST_SUITE_P(ModuleBuilderTestInstantiation, ModuleBuilderTest,
                         testing::ValuesIn(kDefaultSimulationTargets),
                         ParameterizedTestName<ModuleBuilderTest>);

}  // namespace
}  // namespace verilog
}  // namespace xls
