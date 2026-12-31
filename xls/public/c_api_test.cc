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

#include "xls/public/c_api.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"
#include "llvm/include/llvm/ADT/StringRef.h"
#include "llvm/include/llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/include/llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/include/llvm/ExecutionEngine/Orc/Shared/ExecutorAddress.h"
#include "llvm/include/llvm/Support/Error.h"
#include "llvm/include/llvm/Support/MemoryBuffer.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/file/temp_directory.h"
#include "xls/common/logging/log_lines.h"
#include "xls/common/status/matchers.h"
#include "xls/dslx/default_dslx_stdlib_path.h"
#include "xls/jit/aot_entrypoint.pb.h"
#include "xls/public/c_api_dslx.h"
#include "xls/public/c_api_format_preference.h"
#include "xls/public/c_api_ir_analysis.h"
#include "xls/public/c_api_ir_builder.h"

namespace {

using ::testing::HasSubstr;

// Smoke test for `xls_convert_dslx_to_ir` C API.
TEST(XlsCApiTest, ConvertDslxToIrSimple) {
  const std::string kProgram = "fn id(x: u32) -> u32 { x }";
  const char* additional_search_paths[] = {};
  char* error_out = nullptr;
  char* ir_out = nullptr;
  std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  bool ok =
      xls_convert_dslx_to_ir(kProgram.c_str(), "my_module.x", "my_module",
                             /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(),
                             additional_search_paths, 0, &error_out, &ir_out);

  absl::Cleanup free_cstrs([&] {
    xls_c_str_free(error_out);
    xls_c_str_free(ir_out);
  });

  // We should get IR and no error.
  ASSERT_TRUE(ok);
  ASSERT_EQ(error_out, nullptr);
  ASSERT_NE(ir_out, nullptr);

  EXPECT_THAT(ir_out, HasSubstr("fn __my_module__id"));
}

TEST(XlsCApiTest, TypecheckedModuleToIrWithInMemoryImport) {
  xls_dslx_import_data* imports = xls_dslx_import_data_create(
      std::string(xls::kDefaultDslxStdlibPath).c_str(), nullptr, 0);
  absl::Cleanup free_imports([&] { xls_dslx_import_data_free(imports); });
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_dslx_typechecked_module* helper = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(
      "pub fn bump(x: u8) -> u8 { x + u8:1 }", "mem_helper.x", "mem_helper",
      imports, &error, &helper))
      << error;
  absl::Cleanup free_helper([&] { xls_dslx_typechecked_module_free(helper); });

  constexpr char kEntry[] = R"(
import mem_helper;
fn entry(x: u8) -> u8 { mem_helper::bump(x) }
)";
  xls_dslx_typechecked_module* entry = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kEntry, "mem_entry.x", "mem_entry",
                                           imports, &error, &entry))
      << error;
  absl::Cleanup free_entry([&] { xls_dslx_typechecked_module_free(entry); });

  char* ir = nullptr;
  ASSERT_TRUE(xls_dslx_typechecked_module_to_ir(
      entry, imports, /*force_implicit_token_calling_convention=*/false, &error,
      &ir))
      << error;
  absl::Cleanup free_ir([&] { xls_c_str_free(ir); });
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(ir, nullptr);

  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(ir, "mem_entry.ir", &error, &package))
      << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });
  xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "__mem_entry__entry", &error,
                                       &function))
      << error;
  xls_value* input = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 41, &error, &input)) << error;
  absl::Cleanup free_input([&] { xls_value_free(input); });
  const xls_value* args[] = {input};
  xls_value* result = nullptr;
  ASSERT_TRUE(xls_interpret_function(function, 1, args, &error, &result))
      << error;
  absl::Cleanup free_result([&] { xls_value_free(result); });
  char* result_text = nullptr;
  ASSERT_TRUE(xls_value_to_string(result, &result_text));
  absl::Cleanup free_result_text([&] { xls_c_str_free(result_text); });
  EXPECT_STREQ(result_text, "bits[8]:42");
}

TEST(XlsCApiTest, TypecheckedModuleToIrRejectsInvalidHandles) {
  const std::string stdlib_path(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* imports =
      xls_dslx_import_data_create(stdlib_path.c_str(), nullptr, 0);
  absl::Cleanup free_imports([&] { xls_dslx_import_data_free(imports); });
  xls_dslx_import_data* other_imports =
      xls_dslx_import_data_create(stdlib_path.c_str(), nullptr, 0);
  absl::Cleanup free_other_imports(
      [&] { xls_dslx_import_data_free(other_imports); });
  constexpr char kProgram[] = "fn id(x: u8) -> u8 { x }";
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_dslx_typechecked_module* tm = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kProgram, "entry.x", "entry",
                                           imports, &error, &tm))
      << error;
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  auto expect_invalid_pair = [](const xls_dslx_typechecked_module* module,
                                xls_dslx_import_data* context) {
    char previous_ir[] = "previous IR";
    char* ir = previous_ir;
    char* diagnostic = nullptr;
    ASSERT_FALSE(xls_dslx_typechecked_module_to_ir(
        module, context, /*force_implicit_token_calling_convention=*/false,
        &diagnostic, &ir));
    absl::Cleanup free_diagnostic([&] { xls_c_str_free(diagnostic); });
    EXPECT_EQ(ir, nullptr);
    ASSERT_NE(diagnostic, nullptr);
    EXPECT_THAT(diagnostic, HasSubstr("INVALID_ARGUMENT"));
  };
  expect_invalid_pair(nullptr, imports);
  expect_invalid_pair(tm, nullptr);
  expect_invalid_pair(tm, other_imports);

  xls_dslx_typechecked_module* other_tm = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kProgram, "entry.x", "entry",
                                           other_imports, &error, &other_tm))
      << error;
  absl::Cleanup free_other_tm(
      [&] { xls_dslx_typechecked_module_free(other_tm); });
  expect_invalid_pair(tm, other_imports);

  char previous_error[] = "previous diagnostic";
  char* conversion_error = previous_error;
  char* ir = nullptr;
  ASSERT_TRUE(xls_dslx_typechecked_module_to_ir(
      tm, imports, /*force_implicit_token_calling_convention=*/false,
      &conversion_error, &ir))
      << conversion_error;
  absl::Cleanup free_ir([&] { xls_c_str_free(ir); });
  EXPECT_EQ(conversion_error, nullptr);
  EXPECT_THAT(ir, HasSubstr("fn __entry__id"));
}

TEST(XlsCApiTest, TypecheckedModuleToIrWithWarning) {
  const std::string stdlib_path(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* imports =
      xls_dslx_import_data_create(stdlib_path.c_str(), nullptr, 0);
  absl::Cleanup free_imports([&] { xls_dslx_import_data_free(imports); });
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_dslx_typechecked_module* tm = nullptr;
  // Typechecking warns that `input` is a Verilog keyword.
  ASSERT_TRUE(xls_dslx_parse_and_typecheck("fn id(input: u8) -> u8 { input }",
                                           "entry.x", "entry", imports, &error,
                                           &tm))
      << error;
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  char* ir = nullptr;
  absl::Cleanup free_ir([&] { xls_c_str_free(ir); });
  ASSERT_TRUE(xls_dslx_typechecked_module_to_ir(
      tm, imports, /*force_implicit_token_calling_convention=*/false, &error,
      &ir))
      << error;
  EXPECT_EQ(error, nullptr);
  EXPECT_THAT(ir, HasSubstr("fn __entry__id"));
}

TEST(XlsCApiTest, TypecheckedModuleToIrMatchesSourceConversion) {
  constexpr char kProgram[] = R"(
fn id(x: u8) -> u8 { x }
proc producer {
  output: chan<u8> out;
  config(output: chan<u8> out) { (output,) }
  init { u8:0 }
  next(state: u8) {
    let _ = send(join(), output, state);
    state + u8:1
  }
}
)";
  const std::string stdlib_path(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* imports =
      xls_dslx_import_data_create(stdlib_path.c_str(), nullptr, 0);
  absl::Cleanup free_imports([&] { xls_dslx_import_data_free(imports); });
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_dslx_typechecked_module* tm = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kProgram, "parity.x", "parity",
                                           imports, &error, &tm))
      << error;
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  for (bool force_implicit_token : {false, true}) {
    SCOPED_TRACE(force_implicit_token);
    char* source_ir = nullptr;
    ASSERT_TRUE(xls_convert_dslx_to_ir_with_warnings(
        kProgram, "parity.x", "parity", stdlib_path.c_str(),
        /*additional_search_paths=*/nullptr, 0, /*enable_warnings=*/nullptr, 0,
        /*disable_warnings=*/nullptr, 0, /*warnings_as_errors=*/false,
        force_implicit_token, /*warnings_out=*/nullptr,
        /*warnings_out_count=*/nullptr, &error, &source_ir))
        << error;
    absl::Cleanup free_source_ir([&] { xls_c_str_free(source_ir); });
    char* checked_ir = nullptr;
    ASSERT_TRUE(xls_dslx_typechecked_module_to_ir(
        tm, imports, force_implicit_token, &error, &checked_ir))
        << error;
    absl::Cleanup free_checked_ir([&] { xls_c_str_free(checked_ir); });
    EXPECT_STREQ(checked_ir, source_ir);
    if (force_implicit_token) {
      EXPECT_THAT(checked_ir, HasSubstr("fn __itok__parity__id("));
    } else {
      EXPECT_THAT(checked_ir,
                  ::testing::Not(HasSubstr("fn __itok__parity__id(")));
    }
  }
}

TEST(XlsCApiTest, DslxBuildFunctionCallGraph) {
  constexpr std::string_view kProgram = R"DSLX(
fn callee(x: u32) -> u32 {
  x
}

fn caller(x: u32) -> u32 {
  callee(x) + callee(x)
}

fn apply_map(xs: u32[2]) -> u32[2] {
  map(xs, callee)
}
)DSLX";

  const char* additional_search_paths[] = {};
  std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      dslx_stdlib_path.c_str(), additional_search_paths, 0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [import_data] { xls_dslx_import_data_free(import_data); });

  char* error_out = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(std::string(kProgram).c_str(),
                                           "call_graph.x", "call_graph",
                                           import_data, &error_out, &tm));
  absl::Cleanup free_tm([tm] { xls_dslx_typechecked_module_free(tm); });
  xls_c_str_free(error_out);
  error_out = nullptr;

  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);
  ASSERT_NE(type_info, nullptr);
  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  ASSERT_NE(module, nullptr);
  xls_dslx_call_graph* graph = nullptr;
  ASSERT_TRUE(xls_dslx_type_info_build_function_call_graph_for_module(
      type_info, module, &error_out, &graph));
  absl::Cleanup free_graph([graph] { xls_dslx_call_graph_free(graph); });
  ASSERT_EQ(error_out, nullptr);
  ASSERT_NE(graph, nullptr);

  ASSERT_EQ(xls_dslx_call_graph_get_function_count(graph), 3);

  auto get_fn_name = [](xls_dslx_function* fn) {
    char* identifier = xls_dslx_function_get_identifier(fn);
    std::string result(identifier);
    xls_c_str_free(identifier);
    return result;
  };

  xls_dslx_function* fn0 = xls_dslx_call_graph_get_function(graph, 0);
  ASSERT_NE(fn0, nullptr);
  EXPECT_EQ(get_fn_name(fn0), "callee");

  xls_dslx_function* fn1 = xls_dslx_call_graph_get_function(graph, 1);
  ASSERT_NE(fn1, nullptr);
  EXPECT_EQ(get_fn_name(fn1), "caller");

  xls_dslx_function* fn2 = xls_dslx_call_graph_get_function(graph, 2);
  ASSERT_NE(fn2, nullptr);
  EXPECT_EQ(get_fn_name(fn2), "apply_map");

  EXPECT_EQ(xls_dslx_call_graph_get_callee_count(graph, fn0), 0);

  ASSERT_EQ(xls_dslx_call_graph_get_callee_count(graph, fn1), 1);
  xls_dslx_function* caller_callee =
      xls_dslx_call_graph_get_callee_function(graph, fn1, 0);
  ASSERT_NE(caller_callee, nullptr);
  EXPECT_EQ(get_fn_name(caller_callee), "callee");

  ASSERT_EQ(xls_dslx_call_graph_get_callee_count(graph, fn2), 1);
  xls_dslx_function* mapped_fn =
      xls_dslx_call_graph_get_callee_function(graph, fn2, 0);
  ASSERT_NE(mapped_fn, nullptr);
  EXPECT_EQ(get_fn_name(mapped_fn), "callee");

  xls_c_str_free(error_out);
}

TEST(XlsCApiTest, DslxBuildFunctionCallGraphDeprecatedErrors) {
  constexpr std::string_view kProgram = R"DSLX(
fn callee(x: u32) -> u32 {
  x
}
fn caller(x: u32) -> u32 {
  callee(x)
}
)DSLX";

  const char* additional_search_paths[] = {};
  std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      dslx_stdlib_path.c_str(), additional_search_paths, 0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [import_data] { xls_dslx_import_data_free(import_data); });

  char* error_out = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(std::string(kProgram).c_str(),
                                           "call_graph.x", "call_graph",
                                           import_data, &error_out, &tm));
  absl::Cleanup free_tm([tm] { xls_dslx_typechecked_module_free(tm); });
  xls_c_str_free(error_out);
  error_out = nullptr;

  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);
  ASSERT_NE(type_info, nullptr);
  xls_dslx_call_graph* graph = nullptr;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  ASSERT_FALSE(xls_dslx_type_info_build_function_call_graph(
      type_info, &error_out, &graph));
#pragma clang diagnostic pop
  ASSERT_EQ(graph, nullptr);
  ASSERT_NE(error_out, nullptr);
  EXPECT_THAT(error_out, HasSubstr("is deprecated"));
  xls_c_str_free(error_out);
}

TEST(XlsCApiTest, FunctionInsertSpecialization) {
  const std::string kProgram = R"(fn id<N: u32>(x: bits[N]) -> bits[N] { x }
fn call() -> bits[32] { id(bits[32]:0x0) }
)";
  const char* additional_search_paths[] = {};
  std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      dslx_stdlib_path.c_str(), additional_search_paths, 0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  char* parse_error = nullptr;
  struct xls_dslx_typechecked_module* tm = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.c_str(), "specialize.x",
                                         "specialize_module", import_data,
                                         &parse_error, &tm);
  absl::Cleanup free_parse_error([&] { xls_c_str_free(parse_error); });
  ASSERT_TRUE(ok) << (parse_error ? parse_error : "");
  ASSERT_NE(tm, nullptr);
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  struct xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  ASSERT_NE(module, nullptr);

  ASSERT_EQ(xls_dslx_module_get_member_count(module), 2);
  struct xls_dslx_module_member* member0 =
      xls_dslx_module_get_member(module, 0);
  ASSERT_EQ(xls_dslx_module_member_get_kind(member0),
            xls_dslx_module_member_kind_function);
  struct xls_dslx_function* source_function =
      xls_dslx_module_member_get_function(member0);
  ASSERT_TRUE(xls_dslx_function_is_parametric(source_function));

  struct xls_dslx_interp_value* value =
      xls_dslx_interp_value_make_ubits(/*bit_count=*/32, /*value=*/32);
  absl::Cleanup free_value([&] { xls_dslx_interp_value_free(value); });

  xls_dslx_parametric_env_item items[] = {{"N", value}};
  char* env_error = nullptr;
  struct xls_dslx_parametric_env* env = nullptr;
  ASSERT_TRUE(xls_dslx_parametric_env_create(items, /*items_count=*/1,
                                             &env_error, &env));
  absl::Cleanup free_env([&] { xls_dslx_parametric_env_free(env); });
  absl::Cleanup free_env_error([&] { xls_c_str_free(env_error); });

  xls_dslx_function_specialization_request requests[] = {
      {.function_name = "id", .specialized_name = "id_N32", .env = env},
  };

  char* specialize_error = nullptr;
  struct xls_dslx_typechecked_module* specialized_tm = nullptr;
  ASSERT_TRUE(xls_dslx_typechecked_module_insert_function_specializations(
      tm, requests, /*request_count=*/1, import_data,
      "specialize_module.specializations", &specialize_error, &specialized_tm))
      << "specialization error: "
      << (specialize_error == nullptr ? "<none>" : specialize_error);
  absl::Cleanup free_specialize_error(
      [&] { xls_c_str_free(specialize_error); });
  ASSERT_NE(specialized_tm, nullptr);
  absl::Cleanup free_specialized_tm(
      [&] { xls_dslx_typechecked_module_free(specialized_tm); });

  struct xls_dslx_module* specialized_module =
      xls_dslx_typechecked_module_get_module(specialized_tm);
  ASSERT_NE(specialized_module, nullptr);

  EXPECT_EQ(xls_dslx_module_get_member_count(module), 2);
  ASSERT_EQ(xls_dslx_module_get_member_count(specialized_module), 3);
  struct xls_dslx_module_member* member1 =
      xls_dslx_module_get_member(specialized_module, 1);
  ASSERT_EQ(xls_dslx_module_member_get_kind(member1),
            xls_dslx_module_member_kind_function);
  struct xls_dslx_function* specialized_function =
      xls_dslx_module_member_get_function(member1);
  ASSERT_NE(specialized_function, nullptr);

  struct xls_dslx_module_member* member2 =
      xls_dslx_module_get_member(specialized_module, 2);
  ASSERT_EQ(xls_dslx_module_member_get_kind(member2),
            xls_dslx_module_member_kind_function);
  struct xls_dslx_function* call_function =
      xls_dslx_module_member_get_function(member2);
  ASSERT_NE(call_function, nullptr);

  char* name_source = xls_dslx_function_get_identifier(source_function);
  char* name_specialized =
      xls_dslx_function_get_identifier(specialized_function);
  char* name_call = xls_dslx_function_get_identifier(call_function);
  absl::Cleanup free_name_source([&] { xls_c_str_free(name_source); });
  absl::Cleanup free_name_specialized(
      [&] { xls_c_str_free(name_specialized); });
  absl::Cleanup free_name_call([&] { xls_c_str_free(name_call); });

  EXPECT_STREQ(name_source, "id");
  EXPECT_STREQ(name_specialized, "id_N32");
  EXPECT_STREQ(name_call, "call");
}

// -- Bits comparisons

TEST(XlsCApiTest, BitsUnsignedComparisonsMixedWidths) {
  char* error_out = nullptr;
  xls_bits* a8 = nullptr;
  xls_bits* b16 = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(8, /*value=*/0x10, &error_out, &a8));
  absl::Cleanup free_a8([a8] { xls_bits_free(a8); });
  ASSERT_TRUE(xls_bits_make_ubits(16, /*value=*/0x20, &error_out, &b16));
  absl::Cleanup free_b16([b16] { xls_bits_free(b16); });

  EXPECT_TRUE(xls_bits_ult(a8, b16));
  EXPECT_TRUE(xls_bits_ule(a8, b16));
  EXPECT_FALSE(xls_bits_ugt(a8, b16));
  EXPECT_FALSE(xls_bits_uge(a8, b16));

  // Reflexive equal case across mixed widths.
  xls_bits* a16_same = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(16, /*value=*/0x0010, &error_out, &a16_same));
  absl::Cleanup free_a16_same([a16_same] { xls_bits_free(a16_same); });
  EXPECT_FALSE(xls_bits_ult(a8, a16_same));
  EXPECT_TRUE(xls_bits_ule(a8, a16_same));
  EXPECT_FALSE(xls_bits_ugt(a8, a16_same));
  EXPECT_TRUE(xls_bits_uge(a8, a16_same));
}

TEST(XlsCApiTest, BitsSignedComparisons) {
  char* error_out = nullptr;
  xls_bits* neg8 = nullptr;
  xls_bits* pos8 = nullptr;
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/-1, &error_out, &neg8));
  absl::Cleanup free_neg8([neg8] { xls_bits_free(neg8); });
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/1, &error_out, &pos8));
  absl::Cleanup free_pos8([pos8] { xls_bits_free(pos8); });

  EXPECT_TRUE(xls_bits_slt(neg8, pos8));
  EXPECT_TRUE(xls_bits_sle(neg8, pos8));
  EXPECT_FALSE(xls_bits_sgt(neg8, pos8));
  EXPECT_FALSE(xls_bits_sge(neg8, pos8));

  // Equal values.
  xls_bits* neg8_copy = nullptr;
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/-1, &error_out, &neg8_copy));
  absl::Cleanup free_neg8_copy([neg8_copy] { xls_bits_free(neg8_copy); });
  EXPECT_FALSE(xls_bits_slt(neg8, neg8_copy));
  EXPECT_TRUE(xls_bits_sle(neg8, neg8_copy));
  EXPECT_FALSE(xls_bits_sgt(neg8, neg8_copy));
  EXPECT_TRUE(xls_bits_sge(neg8, neg8_copy));
}

TEST(XlsCApiTest, BitsSignedComparisonsMixedWidths) {
  char* error_out = nullptr;
  // -1 (8-bit) vs +1 (16-bit)
  xls_bits* neg8 = nullptr;
  xls_bits* pos16 = nullptr;
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/-1, &error_out, &neg8));
  absl::Cleanup free_neg8([neg8] { xls_bits_free(neg8); });
  ASSERT_TRUE(xls_bits_make_sbits(16, /*value=*/1, &error_out, &pos16));
  absl::Cleanup free_pos16([pos16] { xls_bits_free(pos16); });

  EXPECT_TRUE(xls_bits_slt(neg8, pos16));
  EXPECT_TRUE(xls_bits_sle(neg8, pos16));
  EXPECT_FALSE(xls_bits_sgt(neg8, pos16));
  EXPECT_FALSE(xls_bits_sge(neg8, pos16));

  // +1 (8-bit) vs -1 (16-bit)
  xls_bits* pos8 = nullptr;
  xls_bits* neg16 = nullptr;
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/1, &error_out, &pos8));
  absl::Cleanup free_pos8([pos8] { xls_bits_free(pos8); });
  ASSERT_TRUE(xls_bits_make_sbits(16, /*value=*/-1, &error_out, &neg16));
  absl::Cleanup free_neg16([neg16] { xls_bits_free(neg16); });

  EXPECT_FALSE(xls_bits_slt(pos8, neg16));
  EXPECT_FALSE(xls_bits_sle(pos8, neg16));
  EXPECT_TRUE(xls_bits_sgt(pos8, neg16));
  EXPECT_TRUE(xls_bits_sge(pos8, neg16));
}

TEST(XlsCApiTest, BitsEqualityAndInequalityComparisons) {
  char* error_out = nullptr;
  xls_bits* a = nullptr;
  xls_bits* b = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(5, 0b10101, &error_out, &a));
  absl::Cleanup free_a([a] { xls_bits_free(a); });
  ASSERT_TRUE(xls_bits_make_ubits(5, 0b10101, &error_out, &b));
  absl::Cleanup free_b([b] { xls_bits_free(b); });

  EXPECT_TRUE(xls_bits_eq(a, b));
  EXPECT_FALSE(xls_bits_ne(a, b));

  xls_bits* c = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(6, 0b010101, &error_out, &c));
  absl::Cleanup free_c([c] { xls_bits_free(c); });

  // Mixed-width equality should be false; inequality true.
  EXPECT_FALSE(xls_bits_eq(a, c));
  EXPECT_TRUE(xls_bits_ne(a, c));
}

TEST(XlsCApiTest, BitsUnsignedDivMod) {
  char* error_out = nullptr;
  xls_bits* lhs = nullptr;
  xls_bits* rhs = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(8, /*value=*/20, &error_out, &lhs));
  absl::Cleanup free_lhs([lhs] { xls_bits_free(lhs); });
  ASSERT_TRUE(xls_bits_make_ubits(8, /*value=*/6, &error_out, &rhs));
  absl::Cleanup free_rhs([rhs] { xls_bits_free(rhs); });

  xls_bits* div = xls_bits_udiv(lhs, rhs);
  absl::Cleanup free_div([div] { xls_bits_free(div); });
  xls_bits* mod = xls_bits_umod(lhs, rhs);
  absl::Cleanup free_mod([mod] { xls_bits_free(mod); });

  uint64_t div_value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(div, &error_out, &div_value));
  EXPECT_EQ(div_value, 3);

  uint64_t mod_value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(mod, &error_out, &mod_value));
  EXPECT_EQ(mod_value, 2);
}

TEST(XlsCApiTest, BitsSignedDivMod) {
  char* error_out = nullptr;
  xls_bits* lhs = nullptr;
  xls_bits* rhs = nullptr;
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/-18, &error_out, &lhs));
  absl::Cleanup free_lhs([lhs] { xls_bits_free(lhs); });
  ASSERT_TRUE(xls_bits_make_sbits(8, /*value=*/6, &error_out, &rhs));
  absl::Cleanup free_rhs([rhs] { xls_bits_free(rhs); });

  xls_bits* div = xls_bits_sdiv(lhs, rhs);
  absl::Cleanup free_div([div] { xls_bits_free(div); });
  xls_bits* mod = xls_bits_smod(lhs, rhs);
  absl::Cleanup free_mod([mod] { xls_bits_free(mod); });

  int64_t div_value = 0;
  ASSERT_TRUE(xls_bits_to_int64(div, &error_out, &div_value));
  EXPECT_EQ(div_value, -3);

  int64_t mod_value = 0;
  ASSERT_TRUE(xls_bits_to_int64(mod, &error_out, &mod_value));
  EXPECT_EQ(mod_value, 0);
}

// TODO(williamjhuang) - Many warnings that may be generated under TIv1 are not
// generated under TIv2, so we are forcing TIv1 in this case.
TEST(XlsCApiTest, ConvertDslxToIrWithWarningsSet) {
  const std::string kProgram = R"(#![feature(type_inference_v1)]
fn id() { let x = u32:1; })";
  const char* additional_search_paths[] = {};
  const std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);

  {
    char* error_out = nullptr;
    char* ir_out = nullptr;

    absl::Cleanup free_cstrs([&] {
      xls_c_str_free(error_out);
      xls_c_str_free(ir_out);
    });

    LOG(INFO)
        << "converting with warnings in default state, should see warning...";
    char** warnings = nullptr;
    size_t warnings_count = 0;
    absl::Cleanup free_warnings(
        [&] { xls_c_strs_free(warnings, warnings_count); });

    bool ok = xls_convert_dslx_to_ir_with_warnings(
        kProgram.c_str(), "my_module.x", "my_module",
        /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(), additional_search_paths,
        0,
        /*enable_warnings=*/nullptr, 0, /*disable_warnings=*/nullptr, 0,
        /*warnings_as_errors=*/true,
        /*force_implicit_token_calling_convention=*/false, &warnings,
        &warnings_count, &error_out, &ir_out);

    // Check we got the warning data even though the return code is non-ok.
    ASSERT_EQ(warnings_count, 1);
    ASSERT_NE(warnings, nullptr);
    ASSERT_NE(warnings[0], nullptr);
    EXPECT_THAT(warnings[0], HasSubstr("is not used in function"));

    // Since we set warnings-as-errors to true, we should have gotten "not ok"
    // back.
    ASSERT_FALSE(ok);
    ASSERT_EQ(ir_out, nullptr);
    EXPECT_THAT(error_out, HasSubstr("Conversion of DSLX to IR failed due to "
                                     "warnings during parsing/typechecking."));
  }

  // Now try with the warning disabled.
  {
    char* error_out = nullptr;
    char* ir_out = nullptr;

    absl::Cleanup free_cstrs([&] {
      xls_c_str_free(error_out);
      xls_c_str_free(ir_out);
    });
    const char* enable_warnings[] = {};
    const char* disable_warnings[] = {"unused_definition"};
    LOG(INFO) << "converting with warning disabled, should not see warning...";
    bool ok = xls_convert_dslx_to_ir_with_warnings(
        kProgram.c_str(), "my_module.x", "my_module",
        /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(), additional_search_paths,
        0, enable_warnings, 0, disable_warnings, 1, /*warnings_as_errors=*/true,
        /*force_implicit_token_calling_convention=*/false,
        /*warnings_out=*/nullptr, /*warnings_out_count=*/nullptr, &error_out,
        &ir_out);
    ASSERT_TRUE(ok);
    ASSERT_EQ(error_out, nullptr);
    ASSERT_NE(ir_out, nullptr);
  }
}

TEST(XlsCApiTest, ConvertWithNoWarnings) {
  const std::string kProgram = "fn id(x: u32) -> u32 { x }";
  const std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  const char* additional_search_paths[] = {};
  char* error_out = nullptr;
  char* ir_out = nullptr;

  absl::Cleanup free_cstrs([&] {
    xls_c_str_free(error_out);
    xls_c_str_free(ir_out);
  });

  char** warnings = nullptr;
  size_t warnings_count = 0;
  absl::Cleanup free_warnings(
      [&] { xls_c_strs_free(warnings, warnings_count); });

  bool ok = xls_convert_dslx_to_ir_with_warnings(
      kProgram.c_str(), "my_module.x", "my_module",
      /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(), additional_search_paths, 0,
      /*enable_warnings=*/nullptr, 0, /*disable_warnings=*/nullptr, 0,
      /*warnings_as_errors=*/true,
      /*force_implicit_token_calling_convention=*/false, &warnings,
      &warnings_count, &error_out, &ir_out);
  ASSERT_TRUE(ok);
  ASSERT_EQ(error_out, nullptr);
  ASSERT_NE(ir_out, nullptr);
  EXPECT_THAT(ir_out, HasSubstr("fn __my_module__id"));
  // Validate that in the no-warnings case we get a zero count and also a
  // nullptr value populating our warnings ptr.
  ASSERT_EQ(warnings_count, 0);
  ASSERT_EQ(warnings, nullptr);
}

TEST(XlsCApiTest, ConvertWithForcedImplicitToken) {
  const std::string kProgram = "fn id(x: u32) -> u32 { x }";
  const std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  const char* additional_search_paths[] = {};
  char* error_out = nullptr;
  char* ir_out = nullptr;

  absl::Cleanup free_cstrs([&] {
    xls_c_str_free(error_out);
    xls_c_str_free(ir_out);
  });

  bool ok = xls_convert_dslx_to_ir_with_warnings(
      kProgram.c_str(), "my_module.x", "my_module",
      /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(), additional_search_paths, 0,
      /*enable_warnings=*/nullptr, 0, /*disable_warnings=*/nullptr, 0,
      /*warnings_as_errors=*/false,
      /*force_implicit_token_calling_convention=*/true,
      /*warnings_out=*/nullptr, /*warnings_out_count=*/nullptr, &error_out,
      &ir_out);
  ASSERT_TRUE(ok);
  ASSERT_EQ(error_out, nullptr);
  ASSERT_NE(ir_out, nullptr);
  EXPECT_THAT(ir_out, HasSubstr("fn __itok__my_module__id"));
}

TEST(XlsCApiTest, ConvertDslxToIrError) {
  const std::string kInvalidProgram = "@!";
  const char* additional_search_paths[] = {};
  char* error_out = nullptr;
  char* ir_out = nullptr;

  absl::Cleanup free_cstrs([&] {
    xls_c_str_free(error_out);
    xls_c_str_free(ir_out);
  });

  const std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  bool ok = xls_convert_dslx_to_ir(
      kInvalidProgram.c_str(), "my_module.x", "my_module",
      /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(), additional_search_paths, 0,
      &error_out, &ir_out);
  ASSERT_FALSE(ok);

  // We should get an error and not get IR.
  ASSERT_NE(error_out, nullptr);
  ASSERT_EQ(ir_out, nullptr);

  EXPECT_THAT(error_out, HasSubstr("Unrecognized character: '@'"));
}

// Smoke test for `xls_convert_dslx_path_to_ir` C API.
TEST(XlsCApiTest, ConvertDslxPathToIr) {
  const std::string kProgram = "fn id(x: u32) -> u32 { x }";

  XLS_ASSERT_OK_AND_ASSIGN(xls::TempDirectory tempdir,
                           xls::TempDirectory::Create());
  const std::filesystem::path module_path = tempdir.path() / "my_module.x";
  XLS_ASSERT_OK(xls::SetFileContents(module_path, kProgram));

  const char* additional_search_paths[] = {};
  char* error_out = nullptr;
  char* ir_out = nullptr;
  const std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  bool ok = xls_convert_dslx_path_to_ir(
      module_path.c_str(),
      /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(), additional_search_paths, 0,
      &error_out, &ir_out);

  absl::Cleanup free_cstrs([&] {
    xls_c_str_free(error_out);
    xls_c_str_free(ir_out);
  });

  // We should get IR and no error.
  ASSERT_TRUE(ok);
  ASSERT_EQ(error_out, nullptr);
  ASSERT_NE(ir_out, nullptr);

  EXPECT_THAT(ir_out, HasSubstr("fn __my_module__id"));

  // Now we take the IR and schedule/codegen it.
  struct xls_package* package = nullptr;
  ASSERT_TRUE(
      xls_parse_ir_package(ir_out, "my_module.ir", &error_out, &package));
  absl::Cleanup free_package([package] { xls_package_free(package); });

  EXPECT_EQ(xls_package_get_top(package), nullptr);
  ASSERT_TRUE(
      xls_package_set_top_by_name(package, "__my_module__id", &error_out));
  EXPECT_NE(xls_package_get_top(package), nullptr);

  const char* kSchedulingOptionsFlagsProto = R"(
pipeline_stages: 1
delay_model: "unit"
)";
  const char* kCodegenFlagsProto = R"(
register_merge_strategy: STRATEGY_DONT_MERGE
generator: GENERATOR_KIND_PIPELINE
)";

  struct xls_schedule_and_codegen_result* result = nullptr;
  ASSERT_TRUE(xls_schedule_and_codegen_package(
      package, /*scheduling_options_flags_proto=*/kSchedulingOptionsFlagsProto,
      /*codegen_flags_proto=*/kCodegenFlagsProto, /*with_delay_model=*/false,
      &error_out, &result))
      << "xls_schedule_and_codegen_package error: " << error_out;
  absl::Cleanup free_result(
      [result] { xls_schedule_and_codegen_result_free(result); });

  char* verilog_out = xls_schedule_and_codegen_result_get_verilog_text(result);
  ASSERT_NE(verilog_out, nullptr);
  absl::Cleanup free_verilog([verilog_out] { xls_c_str_free(verilog_out); });

  LOG(INFO) << "== Verilog";
  XLS_LOG_LINES(INFO, verilog_out);

  EXPECT_THAT(verilog_out, HasSubstr("module __my_module__id"));
}

TEST(XlsCApiTest, ParseTypedValueAndFreeIt) {
  char* error = nullptr;
  struct xls_value* value = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[32]:0x42", &error, &value));

  char* string_out = nullptr;
  ASSERT_TRUE(xls_value_to_string(value, &string_out));
  EXPECT_EQ(std::string{string_out}, "bits[32]:66");
  xls_c_str_free(string_out);
  string_out = nullptr;

  // Also to-string it via a format preference.
  xls_format_preference fmt_pref;
  ASSERT_TRUE(xls_format_preference_from_string("hex", &error, &fmt_pref));
  ASSERT_TRUE(xls_value_to_string_format_preference(value, fmt_pref, &error,
                                                    &string_out));
  EXPECT_EQ(std::string{string_out}, "bits[32]:0x42");
  xls_c_str_free(string_out);

  xls_value_free(value);
}

// Takes a bits-based value and flattens it to a bits buffer and checks it's the
// same as the bits inside the value.
TEST(XlsCApiTest, FlattenBitsValueToBits) {
  char* error_out = nullptr;
  xls_value* value = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[32]:0x42", &error_out, &value));
  absl::Cleanup free_value([value] { xls_value_free(value); });

  xls_value_kind kind = xls_value_kind_invalid;
  ASSERT_TRUE(xls_value_get_kind(value, &error_out, &kind));
  EXPECT_EQ(kind, xls_value_kind_bits);
  ASSERT_EQ(error_out, nullptr);

  // Get the bits from within the value. Note that it's owned by the caller.
  xls_bits* value_bits = nullptr;
  ASSERT_TRUE(xls_value_get_bits(value, &error_out, &value_bits));
  absl::Cleanup free_value_bits([value_bits] { xls_bits_free(value_bits); });

  // Flatten the value to a bits buffer.
  xls_bits* flattened = xls_value_flatten_to_bits(value);
  absl::Cleanup free_flattened([flattened] { xls_bits_free(flattened); });

  // The flattened bits should be the same as the original bits.
  char* value_bits_str = xls_bits_to_debug_string(value_bits);
  absl::Cleanup free_value_bits_str(
      [=] { xls_c_str_free(value_bits_str); });  // Ensure free
  char* flattened_str = xls_bits_to_debug_string(flattened);
  absl::Cleanup free_flattened_str(
      [=] { xls_c_str_free(flattened_str); });  // Ensure free
  EXPECT_TRUE(xls_bits_eq(value_bits, flattened))
      << "value_bits: " << value_bits_str << "\nflattened:  " << flattened_str;
}

TEST(XlsCApiTest, FlattenTupleValueToBits) {
  char* error_out = nullptr;
  xls_value* u3_7 = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[3]:0x7", &error_out, &u3_7));
  absl::Cleanup free_u3_7([u3_7] { xls_value_free(u3_7); });

  xls_value* u2_0 = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[2]:0x0", &error_out, &u2_0));
  absl::Cleanup free_u2_0([u2_0] { xls_value_free(u2_0); });

  // Make them into a tuple; i.e. (bits[3]:0x7, bits[2]:0x0).
  xls_value* elements[] = {u3_7, u2_0};
  xls_value* tuple = xls_value_make_tuple(/*element_count=*/2, elements);
  absl::Cleanup free_tuple([tuple] { xls_value_free(tuple); });

  xls_value_kind kind = xls_value_kind_invalid;
  ASSERT_TRUE(xls_value_get_kind(tuple, &error_out, &kind));
  EXPECT_EQ(kind, xls_value_kind_tuple);

  // Get the elements and check they are equal to the originals.
  xls_value* u3_7_extracted = nullptr;
  ASSERT_TRUE(xls_value_get_element(tuple, 0, &error_out, &u3_7_extracted));
  absl::Cleanup free_u3_7_extracted(
      [u3_7_extracted] { xls_value_free(u3_7_extracted); });
  EXPECT_TRUE(xls_value_eq(u3_7, u3_7_extracted));
  // White-box check that the pointers are not the same as the extracted value
  // is an independent value owned by the caller.
  EXPECT_NE(u3_7, u3_7_extracted);

  xls_value* u2_0_extracted = nullptr;
  ASSERT_TRUE(xls_value_get_element(tuple, 1, &error_out, &u2_0_extracted));
  absl::Cleanup free_u2_0_extracted(
      [u2_0_extracted] { xls_value_free(u2_0_extracted); });
  EXPECT_TRUE(xls_value_eq(u2_0, u2_0_extracted));
  // White-box check that the pointers are not the same as the extracted value
  // is an independent value owned by the caller.
  EXPECT_NE(u2_0, u2_0_extracted);

  // Flatten the tuple to a bits value.
  xls_bits* flattened = xls_value_flatten_to_bits(tuple);
  absl::Cleanup free_flattened([flattened] { xls_bits_free(flattened); });

  // Make the desired value.
  xls_bits* want_bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(5, 0b11100, &error_out, &want_bits));
  absl::Cleanup free_want_bits([want_bits] { xls_bits_free(want_bits); });

  // Check they're equivalent.
  char* flattened_str = xls_bits_to_debug_string(flattened);
  absl::Cleanup free_flattened_str(
      [=] { xls_c_str_free(flattened_str); });  // Ensure free
  char* want_bits_str = xls_bits_to_debug_string(want_bits);
  absl::Cleanup free_want_bits_str(
      [=] { xls_c_str_free(want_bits_str); });  // Ensure free
  EXPECT_TRUE(xls_bits_eq(flattened, want_bits))
      << "flattened: " << flattened_str << "\nwant_bits: " << want_bits_str;
}

TEST(XlsCApiTest, MakeArrayValue) {
  char* error_out = nullptr;

  xls_value* u3_7 = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[3]:0x7", &error_out, &u3_7));
  absl::Cleanup free_u3_7([u3_7] { xls_value_free(u3_7); });

  xls_value* u2_0 = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[2]:0x0", &error_out, &u2_0));
  absl::Cleanup free_u2_0([u2_0] { xls_value_free(u2_0); });

  // Make a valid array of two elements.
  {
    xls_value* elements[] = {u3_7, u3_7};
    xls_value* array = nullptr;
    ASSERT_TRUE(xls_value_make_array(
        /*element_count=*/2, elements, &error_out, &array));
    absl::Cleanup free_array([array] { xls_value_free(array); });

    xls_value_kind kind = xls_value_kind_invalid;
    ASSERT_TRUE(xls_value_get_kind(array, &error_out, &kind));
    EXPECT_EQ(kind, xls_value_kind_array);

    char* value_str = nullptr;
    ASSERT_TRUE(xls_value_to_string(array, &value_str));
    absl::Cleanup free_value_str([value_str] { xls_c_str_free(value_str); });
    EXPECT_EQ(std::string_view{value_str}, "[bits[3]:7, bits[3]:7]");
  }

  // Make an invalid array of two elements.
  {
    xls_value* elements[] = {u3_7, u2_0};
    xls_value* array = nullptr;
    ASSERT_FALSE(xls_value_make_array(
        /*element_count=*/2, elements, &error_out, &array));
    absl::Cleanup free_error([error_out] { xls_c_str_free(error_out); });
    EXPECT_THAT(std::string_view{error_out}, HasSubstr("SameTypeAs"));
  }
}

TEST(XlsCApiTest, MakeBitsFromUint8DataWithMsbPadding) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(6, 0b11'0000, &error_out, &bits));
  absl::Cleanup free_bits([bits] { xls_bits_free(bits); });

  EXPECT_EQ(xls_bits_get_bit_count(bits), 6);
  EXPECT_EQ(xls_bits_get_bit(bits, 0), 0);
  EXPECT_EQ(xls_bits_get_bit(bits, 1), 0);
  EXPECT_EQ(xls_bits_get_bit(bits, 2), 0);
  EXPECT_EQ(xls_bits_get_bit(bits, 3), 0);
  EXPECT_EQ(xls_bits_get_bit(bits, 4), 1);
  EXPECT_EQ(xls_bits_get_bit(bits, 5), 1);
}

TEST(XlsCApiTest, BitsToBytes) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(32, 0x0A0B0C0D, &error_out, &bits));
  uint8_t* bytes = nullptr;
  size_t byte_count = 0;

  absl::Cleanup free_memory([&error_out, &bits, &bytes] {
    xls_c_str_free(error_out);
    xls_bits_free(bits);
    xls_bytes_free(bytes);
  });

  ASSERT_TRUE(xls_bits_to_bytes(bits, &error_out, &bytes, &byte_count));
  EXPECT_EQ(byte_count, 4);
  EXPECT_EQ(bytes[0], 0x0D);
  EXPECT_EQ(bytes[1], 0x0C);
  EXPECT_EQ(bytes[2], 0x0B);
  EXPECT_EQ(bytes[3], 0x0A);
}

TEST(XlsCApiTest, BitsToBytesWithPadding) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(
      34, 0b11'0000'0000'0000'0000'0000'0000'0000'0000, &error_out, &bits));
  uint8_t* bytes = nullptr;
  size_t byte_count = 0;

  absl::Cleanup free_memory([&error_out, &bits, &bytes] {
    xls_c_str_free(error_out);
    xls_bits_free(bits);
    xls_bytes_free(bytes);
  });

  ASSERT_TRUE(xls_bits_to_bytes(bits, &error_out, &bytes, &byte_count));
  EXPECT_EQ(byte_count, 5);
  EXPECT_EQ(bytes[0], 0x00);
  EXPECT_EQ(bytes[1], 0x00);
  EXPECT_EQ(bytes[2], 0x00);
  EXPECT_EQ(bytes[3], 0x00);
  EXPECT_EQ(bytes[4], 0b11);
}

TEST(XlsCApiTest, BitsToUint64Fit) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(64, 0x0A0B0C0D, &error_out, &bits));
  absl::Cleanup free_memory([&error_out, &bits] {
    xls_c_str_free(error_out);
    xls_bits_free(bits);
  });

  uint64_t value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(bits, &error_out, &value));
  EXPECT_EQ(value, 0x0A0B0C0D);
}

TEST(XlsCApiTest, BitsToInt64Fit) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(64, 0x0A0B0C0D, &error_out, &bits));
  absl::Cleanup free_memory([&error_out, &bits] {
    xls_c_str_free(error_out);
    xls_bits_free(bits);
  });

  int64_t value = 0;
  ASSERT_TRUE(xls_bits_to_int64(bits, &error_out, &value));
  EXPECT_EQ(value, 0x0A0B0C0D);
}

TEST(XlsCApiTest, MakeSbitsDoesNotFit) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_FALSE(xls_bits_make_sbits(1, -2, &error_out, &bits));
  absl::Cleanup free_error([error_out] { xls_c_str_free(error_out); });
  EXPECT_THAT(std::string_view{error_out},
              HasSubstr("Value 0xfffffffffffffffe requires 2 bits to fit in an "
                        "signed datatype"));

  ASSERT_TRUE(xls_bits_make_sbits(2, -2, &error_out, &bits));
  char* bits_str = xls_bits_to_debug_string(bits);
  absl::Cleanup free_bits_str(
      [=] { xls_c_str_free(bits_str); });  // Ensure free
  EXPECT_EQ(std::string(bits_str), "0b10");
  absl::Cleanup free_bits([bits] { xls_bits_free(bits); });
}

TEST(XlsCApiTest, FlattenArrayValueToBits) {
  char* error_out = nullptr;
  xls_value* array = nullptr;
  ASSERT_TRUE(
      xls_parse_typed_value("[bits[3]:0x7, bits[3]:0x0]", &error_out, &array));
  absl::Cleanup free_array([array] { xls_value_free(array); });

  xls_bits* flattened = xls_value_flatten_to_bits(array);
  absl::Cleanup free_flattened([flattened] { xls_bits_free(flattened); });

  xls_bits* want_bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(6, 0b111000, &error_out, &want_bits));
  absl::Cleanup free_want_bits([want_bits] { xls_bits_free(want_bits); });

  char* flattened_str = xls_bits_to_debug_string(flattened);
  absl::Cleanup free_flattened_str(
      [=] { xls_c_str_free(flattened_str); });  // Ensure free
  char* want_bits_str = xls_bits_to_debug_string(want_bits);
  absl::Cleanup free_want_bits_str(
      [=] { xls_c_str_free(want_bits_str); });  // Ensure free
  EXPECT_TRUE(xls_bits_eq(flattened, want_bits))
      << "flattened: " << flattened_str << "\nwant_bits: " << want_bits_str;
}

TEST(XlsCApiTest, MakeBitsFromBytesNoPadding) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  xls_bits* bits_byte0 = nullptr;
  xls_bits* bits_byte1 = nullptr;
  uint8_t bytes[] = {0x01, 0x02, 0x03, 0x04};

  ASSERT_TRUE(xls_bits_make_bits_from_bytes(16, bytes, 3, &error_out, &bits));

  ASSERT_NE(bits, nullptr);
  ASSERT_EQ(error_out, nullptr);
  EXPECT_EQ(xls_bits_get_bit_count(bits), 16);

  bits_byte0 = xls_bits_width_slice(bits, 0, 8);
  bits_byte1 = xls_bits_width_slice(bits, 8, 8);

  ASSERT_NE(bits_byte0, nullptr);
  ASSERT_NE(bits_byte1, nullptr);

  EXPECT_EQ(xls_bits_get_bit_count(bits_byte0), 8);

  uint64_t byte0_value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(bits_byte0, &error_out, &byte0_value));
  ASSERT_EQ(error_out, nullptr);
  uint64_t byte1_value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(bits_byte1, &error_out, &byte1_value));
  ASSERT_EQ(error_out, nullptr);

  ASSERT_EQ(byte0_value, 0x01);
  ASSERT_EQ(byte1_value, 0x02);

  absl::Cleanup free_bits([bits, bits_byte0, bits_byte1, error_out] {
    xls_bits_free(bits);
    xls_bits_free(bits_byte0);
    xls_bits_free(bits_byte1);
    xls_c_str_free(error_out);
  });
}

TEST(XlsCApiTest, MakeBitsFromBytesWithPadding) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  xls_bits* bits_byte0 = nullptr;
  xls_bits* bits_byte1 = nullptr;
  uint8_t bytes[] = {0x01, 0x02, 0x03, 0x04};

  ASSERT_TRUE(xls_bits_make_bits_from_bytes(14, bytes, 2, &error_out, &bits));

  ASSERT_NE(bits, nullptr);
  ASSERT_EQ(error_out, nullptr);
  EXPECT_EQ(xls_bits_get_bit_count(bits), 14);

  bits_byte0 = xls_bits_width_slice(bits, 0, 8);
  bits_byte1 = xls_bits_width_slice(bits, 8, 6);

  ASSERT_NE(bits_byte0, nullptr);
  ASSERT_NE(bits_byte1, nullptr);

  EXPECT_EQ(xls_bits_get_bit_count(bits_byte0), 8);
  EXPECT_EQ(xls_bits_get_bit_count(bits_byte1), 6);

  uint64_t byte0_value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(bits_byte0, &error_out, &byte0_value));
  ASSERT_EQ(error_out, nullptr);
  uint64_t byte1_value = 0;
  ASSERT_TRUE(xls_bits_to_uint64(bits_byte1, &error_out, &byte1_value));
  ASSERT_EQ(error_out, nullptr);

  ASSERT_EQ(byte0_value, 0x01);
  ASSERT_EQ(byte1_value, 0x02);

  absl::Cleanup free_bits([bits, bits_byte0, bits_byte1, error_out] {
    xls_bits_free(bits);
    xls_bits_free(bits_byte0);
    xls_bits_free(bits_byte1);
    xls_c_str_free(error_out);
  });
}

TEST(XlsCApiTest, MakeBitsFromBytesWithInvalidInputs) {
  uint8_t bytes[] = {0x01, 0x02, 0x03, 0x04};
  {
    char* error_out = nullptr;
    xls_bits* bits = nullptr;
    ASSERT_FALSE(
        xls_bits_make_bits_from_bytes(16, nullptr, 0, &error_out, &bits));
    ASSERT_NE(error_out, nullptr);
    ASSERT_EQ(bits, nullptr);
    EXPECT_THAT(std::string_view{error_out}, HasSubstr("bytes is null"));
    absl::Cleanup free_error([&error_out] { xls_c_str_free(error_out); });
  }
  {
    char* error_out = nullptr;
    xls_bits* bits = nullptr;
    ASSERT_FALSE(
        xls_bits_make_bits_from_bytes(16, bytes, 0, &error_out, &bits));
    ASSERT_NE(error_out, nullptr);
    ASSERT_EQ(bits, nullptr);
    EXPECT_THAT(std::string_view{error_out}, HasSubstr("byte_count is 0"));
    absl::Cleanup free_error([&error_out] { xls_c_str_free(error_out); });
  }
  {
    char* error_out = nullptr;
    xls_bits* bits = nullptr;
    ASSERT_FALSE(xls_bits_make_bits_from_bytes(0, bytes, 5, &error_out, &bits));
    ASSERT_NE(error_out, nullptr);
    ASSERT_EQ(bits, nullptr);
    EXPECT_THAT(std::string_view{error_out}, HasSubstr("bit_count is 0"));
    absl::Cleanup free_error([&error_out] { xls_c_str_free(error_out); });
  }
  {
    char* error_out = nullptr;
    xls_bits* bits = nullptr;
    ASSERT_FALSE(xls_bits_make_bits_from_bytes(16, bytes, UINT64_MAX / 8 + 1,
                                               &error_out, &bits));
    ASSERT_NE(error_out, nullptr);
    ASSERT_EQ(bits, nullptr);
    EXPECT_THAT(std::string_view{error_out},
                HasSubstr("byte_count is too large"));
    absl::Cleanup free_error([&error_out] { xls_c_str_free(error_out); });
  }
  {
    char* error_out = nullptr;
    xls_bits* bits = nullptr;
    ASSERT_FALSE(
        xls_bits_make_bits_from_bytes(16, bytes, 1, &error_out, &bits));
    ASSERT_NE(error_out, nullptr);
    ASSERT_EQ(bits, nullptr);
    EXPECT_THAT(std::string_view{error_out},
                HasSubstr("byte_count*8 < bit_count"));
    absl::Cleanup free_error([&error_out] { xls_c_str_free(error_out); });
  }
}

TEST(XlsCApiTest, MakeSignedBits) {
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_sbits(5, -1, &error_out, &bits));
  absl::Cleanup free_bits([bits] { xls_bits_free(bits); });

  EXPECT_EQ(xls_bits_get_bit_count(bits), 5);
  EXPECT_EQ(xls_bits_get_bit(bits, 0), 1);

  xls_value* value = nullptr;
  ASSERT_TRUE(xls_value_make_sbits(5, -1, &error_out, &value));
  absl::Cleanup free_value([value] { xls_value_free(value); });

  xls_bits* value_bits = nullptr;
  ASSERT_TRUE(xls_value_get_bits(value, &error_out, &value_bits));
  absl::Cleanup free_value_bits([value_bits] { xls_bits_free(value_bits); });

  EXPECT_EQ(xls_bits_get_bit_count(value_bits), 5);
  EXPECT_EQ(xls_bits_get_bit(value_bits, 0), 1);
  // Check that they are equal even though they were created different ways, and
  // that their pointer are different because one is held inside a value (white
  // box knowledge but just a gut check).
  EXPECT_TRUE(xls_bits_eq(bits, value_bits));
  EXPECT_NE(bits, value_bits);
}

TEST(XlsCApiTest, MakeUnsignedBits) {
  // First create via the xls_bits_make_ubits API.
  char* error_out = nullptr;
  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(5, 0b10101, &error_out, &bits));
  absl::Cleanup free_bits([bits] { xls_bits_free(bits); });

  // Now create via the xls_value_make_ubits API.
  xls_value* value = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(5, 0b10101, &error_out, &value));
  absl::Cleanup free_value([value] { xls_value_free(value); });

  // Check that the bits are the same.
  xls_bits* value_bits = nullptr;
  ASSERT_TRUE(xls_value_get_bits(value, &error_out, &value_bits));
  absl::Cleanup free_value_bits([value_bits] { xls_bits_free(value_bits); });

  EXPECT_TRUE(xls_bits_eq(bits, value_bits));
  EXPECT_NE(bits, value_bits);
}

TEST(XlsCApiTest, ParsePackageAndGetFunctions) {
  const std::string kPackage0 = R"(package p)";
  const std::string kPackage1 = R"(package p
fn f(x: bits[32] id=3) -> bits[32] {
  ret y: bits[32] = identity(x, id=2)
}
)";
  const std::string kPackage2 = R"(package p
fn f(x: bits[32] id=3) -> bits[32] {
  ret y: bits[32] = identity(x, id=2)
}
fn g(x: bits[32] id=4) -> bits[32] {
  ret y: bits[32] = identity(x, id=5)
}
)";

  char* error = nullptr;
  struct xls_package* package0 = nullptr;
  ASSERT_TRUE(
      xls_parse_ir_package(kPackage0.c_str(), "p.ir", &error, &package0))
      << "xls_parse_ir_package error: " << error;
  ASSERT_TRUE(error == nullptr);
  absl::Cleanup free_package0([&package0] { xls_package_free(package0); });

  struct xls_function** functions0 = nullptr;
  size_t function_count = 0;
  ASSERT_TRUE(xls_package_get_functions(package0, &error, &functions0,
                                        &function_count));
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package0, nullptr);

  ASSERT_EQ(function_count, 0);
  ASSERT_EQ(functions0, nullptr);

  ASSERT_EQ(error, nullptr);

  struct xls_package* package1 = nullptr;
  struct xls_function** functions1 = nullptr;
  ASSERT_TRUE(
      xls_parse_ir_package(kPackage1.c_str(), "p.ir", &error, &package1))
      << "xls_parse_ir_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package1, nullptr);
  ASSERT_TRUE(xls_package_get_functions(package1, &error, &functions1,
                                        &function_count));
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_package_and_function_array1([&package1, &functions1] {
    xls_function_ptr_array_free(functions1);
    xls_package_free(package1);
  });
  ASSERT_EQ(function_count, 1);
  ASSERT_NE(functions1, nullptr);
  ASSERT_NE(functions1[0], nullptr);

  struct xls_package* package2 = nullptr;
  struct xls_function** functions2 = nullptr;
  ASSERT_TRUE(
      xls_parse_ir_package(kPackage2.c_str(), "p.ir", &error, &package2))
      << "xls_parse_ir_package error: " << error;
  ASSERT_NE(package2, nullptr);
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_package_get_functions(package2, &error, &functions2,
                                        &function_count));
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free__package_and_function_array2([&package2, &functions2] {
    xls_function_ptr_array_free(functions2);
    xls_package_free(package2);
  });
  ASSERT_EQ(error, nullptr);
  ASSERT_EQ(function_count, 2);
  ASSERT_NE(functions2, nullptr);
  ASSERT_NE(functions2[0], nullptr);
  ASSERT_NE(functions2[1], nullptr);
}

TEST(XlsCApiTest, FunctionForeignFunctionData) {
  const std::string kPackage = R"(package p

#[ffi_proto("""code_template: "ext {fn} (.a({x}), .out({return}));"
""")]
fn ffi_callee(x: bits[32] id=1) -> bits[32] {
  ret y: bits[32] = identity(x, id=2)
}

fn plain(x: bits[32] id=3) -> bits[32] {
  ret y: bits[32] = identity(x, id=4)
}
)";

  char* error = nullptr;
  struct xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kPackage.c_str(), "p.ir", &error, &package))
      << "xls_parse_ir_package error: " << error;
  absl::Cleanup free_package([package] { xls_package_free(package); });

  struct xls_function* ffi_callee = nullptr;
  ASSERT_TRUE(
      xls_package_get_function(package, "ffi_callee", &error, &ffi_callee));
  EXPECT_TRUE(xls_function_has_foreign_function_data(ffi_callee));
  char sentinel = '\0';
  char* ffi_error = &sentinel;
  char* code_template = nullptr;
  ASSERT_TRUE(xls_function_get_foreign_function_code_template(
      ffi_callee, &ffi_error, &code_template));
  absl::Cleanup free_code_template(
      [code_template] { xls_c_str_free(code_template); });
  EXPECT_EQ(ffi_error, nullptr);
  EXPECT_EQ(std::string_view(code_template),
            "ext {fn} (.a({x}), .out({return}));");

  struct xls_function* plain = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "plain", &error, &plain));
  EXPECT_FALSE(xls_function_has_foreign_function_data(plain));
  char* no_template = &sentinel;
  char* no_template_error = nullptr;
  EXPECT_FALSE(xls_function_get_foreign_function_code_template(
      plain, &no_template_error, &no_template));
  absl::Cleanup free_no_template_error(
      [no_template_error] { xls_c_str_free(no_template_error); });
  EXPECT_EQ(no_template, nullptr);
  ASSERT_NE(no_template_error, nullptr);
  EXPECT_EQ(std::string_view(no_template_error),
            "Function `plain` has no foreign function data.");
}

struct ProcRuntimeBackend {
  const char* name;
  decltype(&xls_proc_runtime_create) create;
};

using ProcRuntimeTest = ::testing::TestWithParam<ProcRuntimeBackend>;

INSTANTIATE_TEST_SUITE_P(
    Backends, ProcRuntimeTest,
    ::testing::Values(ProcRuntimeBackend{"Interpreter",
                                         xls_proc_runtime_create},
                      ProcRuntimeBackend{"Jit", xls_proc_runtime_create_jit}),
    [](const ::testing::TestParamInfo<ProcRuntimeBackend>& info) {
      return info.param.name;
    });

constexpr char kEchoProcScopedChannels[] =
    R"(<input: bits[8] in, output: bits[8] out>() {
  chan_interface input(direction=receive, kind=streaming, strictness=proven_mutually_exclusive)
  chan_interface output(direction=send, kind=streaming, strictness=proven_mutually_exclusive)
)";
constexpr char kEchoProcBody[] = R"(
  tok: token = literal(value=token)
  received: (token, bits[8]) = receive(tok, channel=input)
  received_tok: token = tuple_index(received, index=0)
  data: bits[8] = tuple_index(received, index=1)
  sent: token = send(received_tok, data, channel=output)
}
)";

TEST_P(ProcRuntimeTest, ChannelIo) {
  constexpr char kPackageChannels[] = R"(package test
chan input(bits[8], id=0, kind=streaming, ops=receive_only, flow_control=none)
chan output(bits[8], id=1, kind=streaming, ops=send_only, flow_control=none)
top proc echo() {
)";
  for (const std::string& ir : {std::string(kPackageChannels) + kEchoProcBody,
                                std::string("package test\ntop proc echo") +
                                    kEchoProcScopedChannels + kEchoProcBody}) {
    SCOPED_TRACE(ir);
    char* error = nullptr;
    absl::Cleanup free_error([&] { xls_c_str_free(error); });
    xls_package* package = nullptr;
    ASSERT_TRUE(xls_parse_ir_package(ir.c_str(), "test.ir", &error, &package))
        << error;
    absl::Cleanup free_package([&] { xls_package_free(package); });

    xls_proc_runtime* runtime = nullptr;
    ASSERT_TRUE(GetParam().create(package, &error, &runtime)) << error;
    absl::Cleanup free_runtime([&] { xls_proc_runtime_free(runtime); });

    {
      xls_value* token = xls_value_make_token();
      absl::Cleanup free_token([&] { xls_value_free(token); });
      char* write_error = nullptr;
      absl::Cleanup free_write_error([&] { xls_c_str_free(write_error); });
      EXPECT_FALSE(
          xls_proc_runtime_write(runtime, "input", token, &write_error));
      EXPECT_THAT(write_error, HasSubstr("bits[8]"));
    }
    {
      xls_value* input = nullptr;
      ASSERT_TRUE(xls_value_make_ubits(8, 42, &error, &input)) << error;
      absl::Cleanup free_input([&] { xls_value_free(input); });
      ASSERT_TRUE(xls_proc_runtime_write(runtime, "input", input, &error))
          << error;
    }
    ASSERT_TRUE(xls_proc_runtime_tick(runtime, &error)) << error;
    xls_value* output = nullptr;
    ASSERT_TRUE(xls_proc_runtime_try_read(runtime, "output", &error, &output))
        << error;
    ASSERT_NE(output, nullptr);
    absl::Cleanup free_output([&] { xls_value_free(output); });

    xls_value* empty = output;
    ASSERT_TRUE(xls_proc_runtime_try_read(runtime, "output", &error, &empty))
        << error;
    EXPECT_EQ(empty, nullptr);
    EXPECT_EQ(error, nullptr);

    xls_value* missing = output;
    ASSERT_FALSE(
        xls_proc_runtime_try_read(runtime, "missing", &error, &missing));
    EXPECT_THAT(error, HasSubstr("missing"));
    EXPECT_EQ(missing, nullptr);

    std::move(free_runtime).Invoke();
    std::move(free_package).Invoke();
    char* text = nullptr;
    ASSERT_TRUE(xls_value_to_string(output, &text));
    absl::Cleanup free_text([&] { xls_c_str_free(text); });
    EXPECT_STREQ(text, "bits[8]:42");
  }
}

TEST_P(ProcRuntimeTest, RejectsSameNameInterfacesBoundToDistinctChannels) {
  constexpr char kIr[] = R"(package test
proc echo<port: bits[8] out, port: bits[8] in>() {
  chan_interface port(direction=send, kind=streaming, strictness=proven_mutually_exclusive)
  chan_interface port(direction=receive, kind=streaming, strictness=proven_mutually_exclusive)
  tok: token = literal(value=token)
  received: (token, bits[8]) = receive(tok, channel=port)
  received_tok: token = tuple_index(received, index=0)
  data: bits[8] = tuple_index(received, index=1)
  sent: token = send(received_tok, data, channel=port)
}
top proc parent<input: bits[8] in, output: bits[8] out>() {
  chan_interface input(direction=receive, kind=streaming, strictness=proven_mutually_exclusive)
  chan_interface output(direction=send, kind=streaming, strictness=proven_mutually_exclusive)
  proc_instantiation echo_inst(output, input, proc=echo)
}
proc unused_top<>() {}
)";
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr, "test.ir", &error, &package)) << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });
  for (auto [top, path] : {std::pair{"echo", "echo"},
                           std::pair{"parent", "parent::echo_inst->echo"}}) {
    SCOPED_TRACE(top);
    ASSERT_TRUE(xls_package_set_top_by_name(package, top, &error)) << error;
    xls_proc_runtime* runtime = nullptr;
    absl::Cleanup free_runtime([&] { xls_proc_runtime_free(runtime); });
    char* create_error = nullptr;
    absl::Cleanup free_create_error([&] { xls_c_str_free(create_error); });
    EXPECT_FALSE(GetParam().create(package, &create_error, &runtime));
    EXPECT_EQ(runtime, nullptr);
    EXPECT_THAT(create_error, HasSubstr("named `port`"));
    EXPECT_THAT(create_error, HasSubstr("distinct queues"));
    EXPECT_THAT(create_error, HasSubstr(path));
  }
  ASSERT_TRUE(xls_package_set_top_by_name(package, "unused_top", &error))
      << error;
  xls_proc_runtime* runtime = nullptr;
  ASSERT_TRUE(GetParam().create(package, &error, &runtime)) << error;
  xls_proc_runtime_free(runtime);
}

TEST_P(ProcRuntimeTest, SameNameInterfacesShareLoopbackChannel) {
  constexpr char kIr[] = R"(package test
proc child<ch: bits[8] out, ch: bits[8] in>() {
  chan_interface ch(direction=send, kind=streaming, strictness=proven_mutually_exclusive)
  chan_interface ch(direction=receive, kind=streaming, strictness=proven_mutually_exclusive)
  tok: token = literal(value=token)
  payload: bits[8] = literal(value=42)
  sent: token = send(tok, payload, channel=ch)
  received: (token, bits[8]) = receive(sent, channel=ch)
  received_tok: token = tuple_index(received, index=0)
  data: bits[8] = tuple_index(received, index=1)
  enabled: bits[1] = literal(value=1)
  traced: token = trace(received_tok, enabled, format="loopback={}", data_operands=[data])
}
top proc parent<>() {
  chan loop(bits[8], id=0, kind=streaming, ops=send_receive, flow_control=none)
  chan_interface loop(direction=send, kind=streaming, strictness=proven_mutually_exclusive)
  chan_interface loop(direction=receive, kind=streaming, strictness=proven_mutually_exclusive)
  proc_instantiation child_inst(loop, loop, proc=child)
}
)";
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr, "test.ir", &error, &package)) << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });
  xls_proc_runtime* runtime = nullptr;
  ASSERT_TRUE(GetParam().create(package, &error, &runtime)) << error;
  absl::Cleanup free_runtime([&] { xls_proc_runtime_free(runtime); });

  ASSERT_TRUE(xls_proc_runtime_tick(runtime, &error)) << error;
  xls_trace_message* messages = nullptr;
  size_t count = 0;
  xls_proc_runtime_take_trace_messages(runtime, &messages, &count);
  absl::Cleanup free_messages(
      [&] { xls_trace_messages_free(messages, count); });
  ASSERT_EQ(count, 1);
  ASSERT_NE(messages, nullptr);
  EXPECT_STREQ(messages[0].message, "loopback=42");

  xls_value* internal = nullptr;
  ASSERT_FALSE(xls_proc_runtime_try_read(runtime, "loop", &error, &internal));
  EXPECT_EQ(internal, nullptr);
  EXPECT_THAT(error, HasSubstr("internal"));
}

TEST_P(ProcRuntimeTest, TakesLatestTickTracesFromEachInstance) {
  constexpr char kIr[] = R"(package test
proc child<>(count: bits[8], init={0}) {
  tok: token = literal(value=token)
  enabled: bits[1] = literal(value=1)
  current: bits[8] = state_read(state_element=count)
  traced: token = trace(tok, enabled, format="count={}", data_operands=[current], verbosity=3)
  one: bits[8] = literal(value=1)
  incremented: bits[8] = add(current, one)
  update: () = next_value(state_element=count, value=incremented)
}
top proc parent<>() {
  proc_instantiation a(proc=child)
  proc_instantiation b(proc=child)
}
)";
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr, "test.ir", &error, &package)) << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });
  xls_proc_runtime* runtime = nullptr;
  ASSERT_TRUE(GetParam().create(package, &error, &runtime)) << error;
  absl::Cleanup free_runtime([&] { xls_proc_runtime_free(runtime); });

  xls_trace_message* messages = nullptr;
  size_t count = 1;
  xls_proc_runtime_take_trace_messages(runtime, &messages, &count);
  EXPECT_EQ(messages, nullptr);
  EXPECT_EQ(count, 0);

  ASSERT_TRUE(xls_proc_runtime_tick(runtime, &error)) << error;
  ASSERT_TRUE(xls_proc_runtime_tick(runtime, &error)) << error;
  xls_proc_runtime_take_trace_messages(runtime, &messages, &count);
  absl::Cleanup free_messages(
      [=] { xls_trace_messages_free(messages, count); });
  ASSERT_EQ(count, 2);
  ASSERT_NE(messages, nullptr);

  xls_trace_message* empty = messages;
  size_t empty_count = count;
  xls_proc_runtime_take_trace_messages(runtime, &empty, &empty_count);
  EXPECT_EQ(empty, nullptr);
  EXPECT_EQ(empty_count, 0);

  ASSERT_TRUE(xls_proc_runtime_tick(runtime, &error)) << error;
  std::move(free_runtime).Invoke();
  std::move(free_package).Invoke();
  for (size_t i = 0; i < count; ++i) {
    EXPECT_STREQ(messages[i].message, "count=1");
    EXPECT_EQ(messages[i].verbosity, 3);
  }
}

TEST_P(ProcRuntimeTest, TakesTracesFromFailedTick) {
  constexpr char kIr[] = R"(package test
top proc p<>() {
  tok: token = literal(value=token)
  enabled: bits[1] = literal(value=1)
  traced: token = trace(tok, enabled, format="before failure", data_operands=[])
  disabled: bits[1] = literal(value=0)
  checked: token = assert(traced, disabled, message="expected failure")
}
)";
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr, "test.ir", &error, &package)) << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });
  xls_proc_runtime* runtime = nullptr;
  ASSERT_TRUE(GetParam().create(package, &error, &runtime)) << error;
  absl::Cleanup free_runtime([&] { xls_proc_runtime_free(runtime); });

  ASSERT_FALSE(xls_proc_runtime_tick(runtime, &error));
  EXPECT_THAT(error, HasSubstr("expected failure"));
  xls_trace_message* messages = nullptr;
  size_t count = 0;
  xls_proc_runtime_take_trace_messages(runtime, &messages, &count);
  absl::Cleanup free_messages(
      [=] { xls_trace_messages_free(messages, count); });
  ASSERT_EQ(count, 1);
  ASSERT_NE(messages, nullptr);
  EXPECT_STREQ(messages[0].message, "before failure");
  EXPECT_EQ(messages[0].verbosity, 0);
}

TEST_P(ProcRuntimeTest, KeepsItsTopAfterPackageTopChanges) {
  const std::string echo = std::string(kEchoProcScopedChannels) + kEchoProcBody;
  const std::string ir =
      absl::StrFormat("package test\ntop proc a%s\nproc b%s", echo, echo);
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(ir.c_str(), "test.ir", &error, &package))
      << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });

  xls_proc_runtime* a = nullptr;
  ASSERT_TRUE(GetParam().create(package, &error, &a)) << error;
  absl::Cleanup free_a([&] { xls_proc_runtime_free(a); });
  ASSERT_TRUE(xls_package_set_top_by_name(package, "b", &error)) << error;
  xls_proc_runtime* b = nullptr;
  ASSERT_TRUE(GetParam().create(package, &error, &b)) << error;
  absl::Cleanup free_b([&] { xls_proc_runtime_free(b); });

  xls_value* input_a = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 11, &error, &input_a)) << error;
  absl::Cleanup free_input_a([&] { xls_value_free(input_a); });
  xls_value* input_b = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 22, &error, &input_b)) << error;
  absl::Cleanup free_input_b([&] { xls_value_free(input_b); });

  ASSERT_TRUE(xls_proc_runtime_write(a, "input", input_a, &error)) << error;
  ASSERT_TRUE(xls_proc_runtime_write(b, "input", input_b, &error)) << error;
  ASSERT_TRUE(xls_proc_runtime_tick(a, &error)) << error;
  ASSERT_TRUE(xls_proc_runtime_tick(b, &error)) << error;
  for (auto [runtime, expected] :
       {std::pair{b, input_b}, std::pair{a, input_a}}) {
    xls_value* output = nullptr;
    ASSERT_TRUE(xls_proc_runtime_try_read(runtime, "output", &error, &output))
        << error;
    absl::Cleanup free_output([&] { xls_value_free(output); });
    ASSERT_NE(output, nullptr);
    EXPECT_TRUE(xls_value_eq(output, expected));
  }
}

TEST_P(ProcRuntimeTest, CreateWithoutTopProc) {
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package("package test\nproc p<>() {}", "test.ir",
                                   &error, &package))
      << error;
  absl::Cleanup free_package([&] { xls_package_free(package); });
  xls_proc_runtime* runtime = nullptr;
  EXPECT_FALSE(GetParam().create(package, &error, &runtime));
  EXPECT_EQ(runtime, nullptr);
  EXPECT_THAT(error, HasSubstr("Top entity not set"));
}

TEST(XlsCApiTest, ParsePackageAndInterpretFunctionInIt) {
  const std::string kPackage = R"(package p

fn f(x: bits[32] id=3) -> bits[32] {
  ret y: bits[32] = identity(x, id=2)
}
)";
  const std::string kFunction = R"(fn f(x: bits[32] id=3) -> bits[32] {
  ret y: bits[32] = identity(x, id=2)
}
)";

  char* error = nullptr;
  struct xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kPackage.c_str(), "p.ir", &error, &package))
      << "xls_parse_ir_package error: " << error;
  absl::Cleanup free_package([package] { xls_package_free(package); });

  struct xls_function** functions = nullptr;
  size_t function_count = 0;
  char* function_name = nullptr;
  ASSERT_TRUE(
      xls_package_get_functions(package, &error, &functions, &function_count));
  absl::Cleanup free_function_array_and_function_name(
      [&functions, &function_name] {
        xls_function_ptr_array_free(functions);
        xls_c_str_free(function_name);
      });
  ASSERT_EQ(function_count, 1);
  ASSERT_TRUE(xls_function_get_name(functions[0], &error, &function_name));
  EXPECT_EQ(std::string_view(function_name), "f");

  char* dumped = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &dumped));
  absl::Cleanup free_dumped([dumped] { xls_c_str_free(dumped); });
  EXPECT_EQ(std::string_view(dumped), kPackage);

  struct xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "f", &error, &function));

  char* function_dumped = nullptr;
  ASSERT_TRUE(xls_function_to_string(function, &function_dumped));
  absl::Cleanup free_function_dumped(
      [function_dumped] { xls_c_str_free(function_dumped); });
  EXPECT_EQ(std::string_view(function_dumped), kFunction);

  // Test out the get_name functionality on the function.
  char* name = nullptr;
  ASSERT_TRUE(xls_function_get_name(function, &error, &name));
  absl::Cleanup free_name([name] { xls_c_str_free(name); });
  EXPECT_EQ(std::string_view(name), "f");

  // Test out the get_type functionality on the function.
  struct xls_function_type* f_type = nullptr;
  ASSERT_TRUE(xls_function_get_type(function, &error, &f_type));

  char* type_str = nullptr;
  ASSERT_TRUE(xls_function_type_to_string(f_type, &error, &type_str));
  absl::Cleanup free_type_str([type_str] { xls_c_str_free(type_str); });
  EXPECT_EQ(std::string_view(type_str), "(bits[32]) -> bits[32]");

  int64_t param_count = xls_function_type_get_param_count(f_type);
  EXPECT_EQ(param_count, 1);

  struct xls_type* param_type = nullptr;
  ASSERT_TRUE(xls_function_type_get_param_type(f_type, /*index=*/0, &error,
                                               &param_type));
  ASSERT_NE(param_type, nullptr);

  xls_value_kind kind;
  char* kind_error = nullptr;
  ASSERT_TRUE(xls_type_get_kind(param_type, &kind_error, &kind));
  absl::Cleanup free_kind_error([kind_error] { xls_c_str_free(kind_error); });
  EXPECT_EQ(kind_error, nullptr);
  ASSERT_EQ(kind, xls_value_kind_bits);

  int64_t bit_count = xls_type_get_flat_bit_count(param_type);
  EXPECT_EQ(bit_count, 32);

  int64_t leaf_count = xls_type_get_leaf_count(param_type);
  EXPECT_EQ(leaf_count, 1);

  EXPECT_EQ(kind, xls_value_kind_bits);
  char* param_type_str = nullptr;
  ASSERT_TRUE(xls_type_to_string(param_type, &error, &param_type_str));
  absl::Cleanup free_param_type_str(
      [param_type_str] { xls_c_str_free(param_type_str); });
  EXPECT_EQ(std::string_view(param_type_str), "bits[32]");

  struct xls_type* ret_type = xls_function_type_get_return_type(f_type);
  ASSERT_NE(ret_type, nullptr);
  char* ret_type_str = nullptr;
  ASSERT_TRUE(xls_type_to_string(ret_type, &error, &ret_type_str));
  absl::Cleanup free_ret_type_str(
      [ret_type_str] { xls_c_str_free(ret_type_str); });
  EXPECT_EQ(std::string_view(ret_type_str), "bits[32]");

  struct xls_value* ft = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[32]:0x42", &error, &ft));
  absl::Cleanup free_ft([ft] { xls_value_free(ft); });

  // Check that we can get the type of the value.
  struct xls_type* ft_type = nullptr;
  ASSERT_TRUE(xls_package_get_type_for_value(package, ft, &error, &ft_type));

  // Now convert that type to a string so we can observe it.
  char* ft_type_str = nullptr;
  ASSERT_TRUE(xls_type_to_string(ft_type, &error, &ft_type_str));
  absl::Cleanup free_ft_type_str(
      [ft_type_str] { xls_c_str_free(ft_type_str); });
  EXPECT_EQ(std::string_view(ft_type_str), "bits[32]");

  const struct xls_value* args[] = {ft};

  struct xls_value* result = nullptr;
  ASSERT_TRUE(
      xls_interpret_function(function, /*argc=*/1, args, &error, &result));
  absl::Cleanup free_result([result] { xls_value_free(result); });

  ASSERT_TRUE(xls_value_eq(ft, result));
}

TEST(XlsCApiTest, ParsePackageAndOptimizeFunctionInIt) {
  const std::string kPackage = R"(
package p

fn f() -> bits[32] {
  one: bits[32] = literal(value=1)
  ret result: bits[32] = add(one, one)
}
)";

  char* error = nullptr;
  char* opt_ir = nullptr;
  ASSERT_TRUE(xls_optimize_ir(kPackage.c_str(), "f", &error, &opt_ir));
  absl::Cleanup free_opt_ir([opt_ir] { xls_c_str_free(opt_ir); });

  ASSERT_NE(opt_ir, nullptr);

  const std::string kWant = R"(package p

top fn f() -> bits[32] {
  ret result: bits[32] = literal(value=2, id=5)
}
)";

  EXPECT_EQ(std::string_view(opt_ir), kWant);
}

TEST(XlsCApiTest, MangleDslxName) {
  std::string module_name = "foo_bar";
  std::string function_name = "baz_bat";

  char* error = nullptr;
  char* mangled = nullptr;
  ASSERT_TRUE(xls_mangle_dslx_name(module_name.c_str(), function_name.c_str(),
                                   &error, &mangled));
  absl::Cleanup free_mangled([mangled] { xls_c_str_free(mangled); });

  EXPECT_EQ(std::string_view(mangled), "__foo_bar__baz_bat");
}

TEST(XlsCApiTest, MangleDslxNameFullBasic) {
  char* error = nullptr;
  char* mangled = nullptr;
  ASSERT_TRUE(xls_mangle_dslx_name_full(
      /*module_name=*/"my_mod", /*function_name=*/"f",
      xls_calling_convention_typical,
      /*free_keys=*/nullptr, /*free_keys_count=*/0,
      /*param_env=*/nullptr,
      /*scope=*/nullptr, &error, &mangled))
      << (error ? error : "");
  absl::Cleanup free_mangled([&] { xls_c_str_free(mangled); });
  EXPECT_EQ(std::string_view(mangled), "__my_mod__f");
}

TEST(XlsCApiTest, MangleDslxNameFullScope) {
  char* error = nullptr;
  char* mangled = nullptr;
  ASSERT_TRUE(xls_mangle_dslx_name_full(
      /*module_name=*/"my_mod", /*function_name=*/"f",
      xls_calling_convention_typical,
      /*free_keys=*/nullptr, /*free_keys_count=*/0,
      /*param_env=*/nullptr,
      /*scope=*/"Point", &error, &mangled))
      << (error ? error : "");
  absl::Cleanup free_mangled([&] { xls_c_str_free(mangled); });
  EXPECT_EQ(std::string_view(mangled), "__my_mod__Point__f");
}

TEST(XlsCApiTest, MangleDslxNameFullParametrics) {
  char* error = nullptr;
  struct xls_dslx_interp_value* x_val =
      xls_dslx_interp_value_make_ubits(/*bit_count=*/32, /*value=*/42);
  struct xls_dslx_interp_value* y_val =
      xls_dslx_interp_value_make_ubits(/*bit_count=*/32, /*value=*/64);
  absl::Cleanup free_vals([&] {
    xls_dslx_interp_value_free(x_val);
    xls_dslx_interp_value_free(y_val);
  });
  const char* free_keys[] = {"X", "Y"};
  struct xls_dslx_parametric_env_item items[] = {
      {.identifier = "X", .value = x_val},
      {.identifier = "Y", .value = y_val},
  };
  struct xls_dslx_parametric_env* env = nullptr;
  ASSERT_TRUE(
      xls_dslx_parametric_env_create(items, /*items_count=*/2, &error, &env))
      << (error ? error : "");
  absl::Cleanup free_env([&] { xls_dslx_parametric_env_free(env); });
  char* mangled = nullptr;
  ASSERT_TRUE(xls_mangle_dslx_name_full(
      /*module_name=*/"my_mod", /*function_name=*/"p",
      xls_calling_convention_typical, free_keys,
      /*free_keys_count=*/2, env,
      /*scope=*/nullptr, &error, &mangled))
      << (error ? error : "");
  absl::Cleanup free_mangled([&] { xls_c_str_free(mangled); });
  EXPECT_EQ(std::string_view(mangled), "__my_mod__p__42_64");
}

TEST(XlsCApiTest, MangleDslxNameFullImplicitToken) {
  char* error = nullptr;
  char* mangled = nullptr;
  ASSERT_TRUE(xls_mangle_dslx_name_full(
      /*module_name=*/"my_mod", /*function_name=*/"f",
      xls_calling_convention_implicit_token,
      /*free_keys=*/nullptr, /*free_keys_count=*/0,
      /*param_env=*/nullptr,
      /*scope=*/nullptr, &error, &mangled))
      << (error ? error : "");
  absl::Cleanup free_mangled([&] { xls_c_str_free(mangled); });
  EXPECT_EQ(std::string_view(mangled), "__itok__my_mod__f");
}

TEST(XlsCApiTest, MangleDslxNameFullProcNext) {
  char* error = nullptr;
  char* mangled = nullptr;
  ASSERT_TRUE(xls_mangle_dslx_name_full(
      /*module_name=*/"my_mod", /*function_name=*/"f",
      xls_calling_convention_proc_next,
      /*free_keys=*/nullptr, /*free_keys_count=*/0,
      /*param_env=*/nullptr,
      /*scope=*/nullptr, &error, &mangled))
      << (error ? error : "");
  absl::Cleanup free_mangled([&] { xls_c_str_free(mangled); });
  EXPECT_EQ(std::string_view(mangled), "__my_mod__f_next");
}

TEST(XlsCApiTest, ValueToStringFormatPreferences) {
  char* error = nullptr;
  struct xls_value* value = nullptr;
  ASSERT_TRUE(xls_parse_typed_value("bits[32]:0x42", &error, &value));
  absl::Cleanup free_value([value] { xls_value_free(value); });

  struct TestCase {
    std::string name;
    std::string want;
  } kTestCases[] = {
      {.name = "default", .want = "bits[32]:66"},
      {.name = "binary", .want = "bits[32]:0b100_0010"},
      {.name = "signed_decimal", .want = "bits[32]:66"},
      {.name = "unsigned_decimal", .want = "bits[32]:66"},
      {.name = "hex", .want = "bits[32]:0x42"},
      {.name = "plain_binary", .want = "bits[32]:1000010"},
      {.name = "plain_hex", .want = "bits[32]:42"},
  };

  for (const auto& [name, want] : kTestCases) {
    xls_format_preference fmt_pref;
    ASSERT_TRUE(
        xls_format_preference_from_string(name.c_str(), &error, &fmt_pref));

    char* string_out = nullptr;
    ASSERT_TRUE(xls_value_to_string_format_preference(value, fmt_pref, &error,
                                                      &string_out));
    absl::Cleanup free_string_out([string_out] { xls_c_str_free(string_out); });
    EXPECT_EQ(std::string{string_out}, want);
  }
}

TEST(XlsCApiTest, InterpretDslxFailFunction) {
  // Convert the DSLX function to IR.
  const std::string kDslxModule = R"(fn just_fail() {
  fail!("only_failure_here", ())
})";

  const char* additional_search_paths[] = {};
  char* error = nullptr;
  char* ir = nullptr;
  const std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  ASSERT_TRUE(
      xls_convert_dslx_to_ir(kDslxModule.c_str(), "my_module.x", "my_module",
                             /*dslx_stdlib_path=*/dslx_stdlib_path.c_str(),
                             additional_search_paths, 0, &error, &ir))
      << error;

  absl::Cleanup free_cstrs([&] {
    xls_c_str_free(error);
    xls_c_str_free(ir);
  });

  struct xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(ir, "p.ir", &error, &package))
      << "xls_parse_ir_package error: " << error;
  absl::Cleanup free_package([package] { xls_package_free(package); });

  // Get the function.
  struct xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "__itok__my_module__just_fail",
                                       &error, &function));

  struct xls_value* token = xls_value_make_token();
  struct xls_value* activated = xls_value_make_true();
  absl::Cleanup free_values([&] {
    xls_value_free(token);
    xls_value_free(activated);
  });

  const struct xls_value* args[] = {token, activated};
  struct xls_value* result = nullptr;
  ASSERT_FALSE(
      xls_interpret_function(function, /*argc=*/2, args, &error, &result));
  EXPECT_EQ(std::string{error},
            "ABORTED: Assertion failure via fail! @ my_module.x:2:8-2:33");
}

TEST(XlsCApiTest, DslxInspectTypeDefinitions) {
  const char kProgram[] = R"(const EIGHT = u5:8;

struct MyStruct {
    some_field: s42,
    other_field: u64,
}

enum MyEnum : u5 {
    A = u5:2,
    B = u5:4,
    C = EIGHT,
}
)";
  const char* additional_search_paths[] = {};

  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram, "foo.x", "foo", import_data,
                                         &error, &tm);
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });
  ASSERT_TRUE(ok) << "got not-ok result from parse-and-typecheck; error: "
                  << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);

  char* module_name = xls_dslx_module_get_name(module);
  absl::Cleanup free_module_name([=] { xls_c_str_free(module_name); });
  EXPECT_EQ(std::string_view{module_name}, std::string_view{"foo"});

  int64_t type_definition_count =
      xls_dslx_module_get_type_definition_count(module);
  ASSERT_EQ(type_definition_count, 2);

  xls_dslx_type_definition_kind kind0 =
      xls_dslx_module_get_type_definition_kind(module, 0);
  xls_dslx_type_definition_kind kind1 =
      xls_dslx_module_get_type_definition_kind(module, 1);
  EXPECT_EQ(kind0, xls_dslx_type_definition_kind_struct_def);
  EXPECT_EQ(kind1, xls_dslx_type_definition_kind_enum_def);

  {
    xls_dslx_struct_def* struct_def =
        xls_dslx_module_get_type_definition_as_struct_def(module, 0);
    char* identifier = xls_dslx_struct_def_get_identifier(struct_def);
    absl::Cleanup free_identifier([=] { xls_c_str_free(identifier); });
    EXPECT_EQ(std::string_view{identifier}, std::string_view{"MyStruct"});

    EXPECT_FALSE(xls_dslx_struct_def_is_parametric(struct_def));
    EXPECT_EQ(xls_dslx_struct_def_get_member_count(struct_def), 2);

    // Get the concrete type that this resolves to.
    const xls_dslx_type* struct_def_type =
        xls_dslx_type_info_get_type_struct_def(type_info, struct_def);
    int64_t total_bit_count = 0;
    ASSERT_TRUE(xls_dslx_type_get_total_bit_count(struct_def_type, &error,
                                                  &total_bit_count))
        << "got not-ok result from get-total-bit-count; error: " << error;
    ASSERT_EQ(error, nullptr);
    EXPECT_EQ(total_bit_count, 42 + 64);

    // Get the two members and see how many bits they resolve to.
    xls_dslx_struct_member* member0 =
        xls_dslx_struct_def_get_member(struct_def, 0);
    xls_dslx_struct_member* member1 =
        xls_dslx_struct_def_get_member(struct_def, 1);
    EXPECT_EQ(member0, xls_dslx_struct_def_get_member(struct_def, 0));

    char* member0_name = xls_dslx_struct_member_get_name(member0);
    absl::Cleanup free_member0_name([=] { xls_c_str_free(member0_name); });
    ASSERT_NE(member0_name, nullptr);
    EXPECT_EQ(std::string_view{member0_name}, "some_field");

    xls_dslx_type_annotation* member0_type_annotation =
        xls_dslx_struct_member_get_type(member0);
    xls_dslx_type_annotation* member1_type_annotation =
        xls_dslx_struct_member_get_type(member1);

    const xls_dslx_type* member0_type =
        xls_dslx_type_info_get_type_type_annotation(type_info,
                                                    member0_type_annotation);
    const xls_dslx_type* member1_type =
        xls_dslx_type_info_get_type_type_annotation(type_info,
                                                    member1_type_annotation);
    EXPECT_EQ(member0_type,
              xls_dslx_type_info_get_type_struct_member(type_info, member0));
    EXPECT_EQ(member1_type,
              xls_dslx_type_info_get_type_struct_member(type_info, member1));

    bool is_signed;
    ASSERT_TRUE(xls_dslx_type_is_signed_bits(member0_type, &error, &is_signed));
    EXPECT_TRUE(is_signed);
    ASSERT_TRUE(xls_dslx_type_is_signed_bits(member1_type, &error, &is_signed));
    EXPECT_FALSE(is_signed);

    ASSERT_TRUE(xls_dslx_type_get_total_bit_count(member0_type, &error,
                                                  &total_bit_count));
    EXPECT_EQ(total_bit_count, 42);

    ASSERT_TRUE(xls_dslx_type_get_total_bit_count(member1_type, &error,
                                                  &total_bit_count));
    EXPECT_EQ(total_bit_count, 64);
  }

  {
    xls_dslx_enum_def* enum_def =
        xls_dslx_module_get_type_definition_as_enum_def(module, 1);
    char* enum_identifier = xls_dslx_enum_def_get_identifier(enum_def);
    absl::Cleanup free_enum_identifier(
        [=] { xls_c_str_free(enum_identifier); });
    EXPECT_EQ(std::string_view{enum_identifier}, std::string_view{"MyEnum"});

    int64_t enum_member_count = xls_dslx_enum_def_get_member_count(enum_def);
    EXPECT_EQ(enum_member_count, 3);

    xls_dslx_enum_member* member2 = xls_dslx_enum_def_get_member(enum_def, 2);
    xls_dslx_expr* member2_expr = xls_dslx_enum_member_get_value(member2);

    char* member2_name = xls_dslx_enum_member_get_name(member2);
    absl::Cleanup free_member2_name([=] { xls_c_str_free(member2_name); });
    ASSERT_NE(member2_name, nullptr);
    EXPECT_EQ(std::string_view{member2_name}, "C");

    xls_dslx_interp_value* member2_value = nullptr;
    ASSERT_TRUE(xls_dslx_type_info_get_const_expr(type_info, member2_expr,
                                                  &error, &member2_value));
    absl::Cleanup free_member2_value(
        [=] { xls_dslx_interp_value_free(member2_value); });
    ASSERT_NE(member2_value, nullptr);

    xls_value* member2_ir_value = nullptr;
    ASSERT_TRUE(xls_dslx_interp_value_convert_to_ir(member2_value, &error,
                                                    &member2_ir_value));
    absl::Cleanup free_member2_ir_value(
        [=] { xls_value_free(member2_ir_value); });

    char* value_str = nullptr;
    ASSERT_TRUE(xls_value_to_string(member2_ir_value, &value_str));
    absl::Cleanup free_value_str([=] { xls_c_str_free(value_str); });
    EXPECT_EQ(std::string_view{value_str}, "bits[5]:8");

    const xls_dslx_type* enum_def_type =
        xls_dslx_type_info_get_type_enum_def(type_info, enum_def);
    int64_t total_bit_count = 0;
    ASSERT_TRUE(xls_dslx_type_get_total_bit_count(enum_def_type, &error,
                                                  &total_bit_count))
        << "got not-ok result from get-total-bit-count; error: " << error;
    ASSERT_EQ(error, nullptr);
    EXPECT_EQ(total_bit_count, 5);

    // Check the signedness of the underlying type.
    bool is_signed = true;
    ASSERT_TRUE(
        xls_dslx_type_is_signed_bits(enum_def_type, &error, &is_signed));
    ASSERT_EQ(error, nullptr);
    EXPECT_FALSE(is_signed);
  }
}

TEST(XlsCApiTest, DslxInspectTypeRefTypeAnnotation) {
  const char kImported[] = "pub type SomeType = u32;";
  XLS_ASSERT_OK_AND_ASSIGN(xls::TempDirectory tempdir,
                           xls::TempDirectory::Create());
  const std::filesystem::path& tempdir_path = tempdir.path();
  const std::filesystem::path module_path =
      tempdir_path / "my_imported_module.x";
  XLS_ASSERT_OK(xls::SetFileContents(module_path, kImported));

  const char kProgram[] = R"(import my_imported_module as dep;

type MyTypeAlias = dep::SomeType;
type MyOtherTypeAlias = MyTypeAlias;
)";
  const char* additional_search_paths[] = {tempdir_path.c_str()};

  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      std::size(additional_search_paths));
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram, "foo.x", "foo", import_data,
                                         &error, &tm);
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });
  ASSERT_TRUE(ok) << "got not-ok result from parse-and-typecheck; error: "
                  << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  xls_dslx_type_alias* my_type_alias =
      xls_dslx_module_get_type_definition_as_type_alias(module, 0);

  // Validate that the name is "MyTypeAlias".
  {
    char* identifier = xls_dslx_type_alias_get_identifier(my_type_alias);
    absl::Cleanup free_identifier([=] { xls_c_str_free(identifier); });
    EXPECT_EQ(std::string_view{identifier}, std::string_view{"MyTypeAlias"});
  }

  // Get the type definition for the right hand side -- it should be a
  // TypeRefTypeAnnotation, which we traverse to a TypeRef where we can resolve
  // its subject as an import.
  {
    xls_dslx_type_annotation* type =
        xls_dslx_type_alias_get_type_annotation(my_type_alias);
    xls_dslx_type_ref_type_annotation* type_ref_type_annotation =
        xls_dslx_type_annotation_get_type_ref_type_annotation(type);
    xls_dslx_type_ref* type_ref =
        xls_dslx_type_ref_type_annotation_get_type_ref(
            type_ref_type_annotation);
    xls_dslx_type_definition* type_definition =
        xls_dslx_type_ref_get_type_definition(type_ref);
    xls_dslx_colon_ref* colon_ref =
        xls_dslx_type_definition_get_colon_ref(type_definition);
    xls_dslx_import* import_subject =
        xls_dslx_colon_ref_resolve_import_subject(colon_ref);
    ASSERT_NE(import_subject, nullptr);
    xls_dslx_type_info* type_info =
        xls_dslx_typechecked_module_get_type_info(tm);
    xls_dslx_module* imported_module =
        xls_dslx_type_info_get_imported_module(type_info, import_subject);
    ASSERT_NE(imported_module, nullptr);
    char* module_name = xls_dslx_module_get_name(imported_module);
    absl::Cleanup free_module_name([=] { xls_c_str_free(module_name); });
    EXPECT_EQ(std::string_view{module_name}, "my_imported_module");
    xls_dslx_type_info* imported_info =
        xls_dslx_type_info_get_imported_type_info(type_info, imported_module);
    EXPECT_NE(imported_info, nullptr);

    char* attr = xls_dslx_colon_ref_get_attr(colon_ref);
    absl::Cleanup free_attr([=] { xls_c_str_free(attr); });
    EXPECT_EQ(std::string_view{attr}, std::string_view{"SomeType"});
  }

  // Validate that we can get the type definition for `MyOtherTypeAlias`.
  {
    xls_dslx_type_alias* other_type_alias =
        xls_dslx_module_get_type_definition_as_type_alias(module, 1);
    // Check it's the alias we were expecting via its identifier.
    char* other_type_alias_identifier =
        xls_dslx_type_alias_get_identifier(other_type_alias);
    absl::Cleanup free_other_type_alias_identifier(
        [=] { xls_c_str_free(other_type_alias_identifier); });
    EXPECT_EQ(std::string_view{other_type_alias_identifier},
              std::string_view{"MyOtherTypeAlias"});

    // Get the right hand side and understand it is referencing the other type
    // alias.
    xls_dslx_type_annotation* rhs =
        xls_dslx_type_alias_get_type_annotation(other_type_alias);
    xls_dslx_type_ref_type_annotation* rhs_type_ref_type_annotation =
        xls_dslx_type_annotation_get_type_ref_type_annotation(rhs);
    xls_dslx_type_ref* rhs_type_ref =
        xls_dslx_type_ref_type_annotation_get_type_ref(
            rhs_type_ref_type_annotation);
    xls_dslx_type_definition* rhs_type_definition =
        xls_dslx_type_ref_get_type_definition(rhs_type_ref);
    xls_dslx_type_alias* rhs_type_alias =
        xls_dslx_type_definition_get_type_alias(rhs_type_definition);
    EXPECT_EQ(rhs_type_alias, my_type_alias);
  }
}

TEST(XlsCApiTest, DslxInspectArrayTypeAnnotationElement) {
  const char kImported[] = "pub struct Widget { value: u32 }";
  XLS_ASSERT_OK_AND_ASSIGN(xls::TempDirectory tempdir,
                           xls::TempDirectory::Create());
  const std::filesystem::path& tempdir_path = tempdir.path();
  const std::filesystem::path module_path =
      tempdir_path / "my_imported_module.x";
  XLS_ASSERT_OK(xls::SetFileContents(module_path, kImported));

  const char kProgram[] = R"(import my_imported_module;

type Widgets = my_imported_module::Widget[2];
)";
  const char* additional_search_paths[] = {tempdir_path.c_str()};

  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      std::size(additional_search_paths));
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [&] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  bool ok = xls_dslx_parse_and_typecheck(kProgram, "foo.x", "foo", import_data,
                                         &error, &tm);
  ASSERT_TRUE(ok) << "got not-ok result from parse-and-typecheck; error: "
                  << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  ASSERT_EQ(xls_dslx_module_get_type_definition_count(module), 1);
  xls_dslx_type_alias* type_alias =
      xls_dslx_module_get_type_definition_as_type_alias(module, 0);
  xls_dslx_type_annotation* type =
      xls_dslx_type_alias_get_type_annotation(type_alias);
  xls_dslx_array_type_annotation* array_type =
      xls_dslx_type_annotation_get_array_type_annotation(type);
  ASSERT_NE(array_type, nullptr);

  xls_dslx_type_annotation* element_type =
      xls_dslx_array_type_annotation_get_element_type(array_type);
  ASSERT_NE(element_type, nullptr);
  xls_dslx_type_ref_type_annotation* element_type_ref_annotation =
      xls_dslx_type_annotation_get_type_ref_type_annotation(element_type);
  ASSERT_NE(element_type_ref_annotation, nullptr);
  xls_dslx_type_ref* element_type_ref =
      xls_dslx_type_ref_type_annotation_get_type_ref(
          element_type_ref_annotation);
  xls_dslx_type_definition* element_type_definition =
      xls_dslx_type_ref_get_type_definition(element_type_ref);
  xls_dslx_colon_ref* colon_ref =
      xls_dslx_type_definition_get_colon_ref(element_type_definition);
  ASSERT_NE(colon_ref, nullptr);

  xls_dslx_import* import_subject =
      xls_dslx_colon_ref_resolve_import_subject(colon_ref);
  ASSERT_NE(import_subject, nullptr);
  EXPECT_EQ(xls_dslx_import_get_subject_count(import_subject), 1);
  char* subject = xls_dslx_import_get_subject(import_subject, 0);
  absl::Cleanup free_subject([&] { xls_c_str_free(subject); });
  EXPECT_EQ(std::string_view{subject}, "my_imported_module");

  char* attr = xls_dslx_colon_ref_get_attr(colon_ref);
  absl::Cleanup free_attr([&] { xls_c_str_free(attr); });
  EXPECT_EQ(std::string_view{attr}, "Widget");
}

TEST(XlsCApiTest, DslxInspectTypeRefParametricExprsAndStructBindings) {
  const char kProgram[] = R"(
struct Box<N: u32> {
  value: bits[N],
}

type Box8 = Box<u32:8>;
)";
  const char* additional_search_paths[] = {};

  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [&] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  bool ok = xls_dslx_parse_and_typecheck(kProgram, "foo.x", "foo", import_data,
                                         &error, &tm);
  ASSERT_TRUE(ok) << "got not-ok result from parse-and-typecheck; error: "
                  << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);
  ASSERT_EQ(xls_dslx_module_get_type_definition_count(module), 2);

  xls_dslx_struct_def* box_struct =
      xls_dslx_module_get_type_definition_as_struct_def(module, 0);
  ASSERT_TRUE(xls_dslx_struct_def_is_parametric(box_struct));
  ASSERT_EQ(xls_dslx_struct_def_get_parametric_binding_count(box_struct), 1);
  xls_dslx_parametric_binding* binding =
      xls_dslx_struct_def_get_parametric_binding(box_struct, 0);
  ASSERT_NE(binding, nullptr);
  char* identifier = xls_dslx_parametric_binding_get_identifier(binding);
  absl::Cleanup free_identifier([&] { xls_c_str_free(identifier); });
  EXPECT_EQ(std::string_view{identifier}, "N");

  xls_dslx_type_alias* type_alias =
      xls_dslx_module_get_type_definition_as_type_alias(module, 1);
  xls_dslx_type_annotation* rhs =
      xls_dslx_type_alias_get_type_annotation(type_alias);
  xls_dslx_type_ref_type_annotation* type_ref_type_annotation =
      xls_dslx_type_annotation_get_type_ref_type_annotation(rhs);
  ASSERT_NE(type_ref_type_annotation, nullptr);
  ASSERT_EQ(xls_dslx_type_ref_type_annotation_get_parametric_count(
                type_ref_type_annotation),
            1);
  xls_dslx_expr* parametric_expr =
      xls_dslx_type_ref_type_annotation_get_parametric_expr(
          type_ref_type_annotation, 0);
  ASSERT_NE(parametric_expr, nullptr);

  xls_dslx_interp_value* parametric_value = nullptr;
  ASSERT_TRUE(xls_dslx_type_info_get_const_expr(type_info, parametric_expr,
                                                &error, &parametric_value))
      << error;
  ASSERT_NE(parametric_value, nullptr);
  absl::Cleanup free_parametric_value(
      [&] { xls_dslx_interp_value_free(parametric_value); });

  char* parametric_value_str =
      xls_dslx_interp_value_to_string(parametric_value);
  absl::Cleanup free_parametric_value_str(
      [&] { xls_c_str_free(parametric_value_str); });
  EXPECT_EQ(std::string_view{parametric_value_str}, "u32:8");
}

TEST(XlsCApiTest, DslxInspectImportModuleMember) {
  const char kImported[] = "pub const VALUE = u32:7;";
  XLS_ASSERT_OK_AND_ASSIGN(xls::TempDirectory tempdir,
                           xls::TempDirectory::Create());
  const std::filesystem::path& tempdir_path = tempdir.path();
  const std::filesystem::path module_path =
      tempdir_path / "my_imported_module.x";
  XLS_ASSERT_OK(xls::SetFileContents(module_path, kImported));

  const char kProgram[] = "import my_imported_module as mim;";
  const char* additional_search_paths[] = {tempdir_path.c_str()};

  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      std::size(additional_search_paths));
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [&] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  bool ok = xls_dslx_parse_and_typecheck(kProgram, "foo.x", "foo", import_data,
                                         &error, &tm);
  ASSERT_TRUE(ok) << "got not-ok result from parse-and-typecheck; error: "
                  << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  ASSERT_EQ(xls_dslx_module_get_member_count(module), 1);
  xls_dslx_module_member* member = xls_dslx_module_get_member(module, 0);
  EXPECT_EQ(xls_dslx_module_member_get_kind(member),
            xls_dslx_module_member_kind_import);
  xls_dslx_import* import = xls_dslx_module_member_get_import(member);
  ASSERT_NE(import, nullptr);
  EXPECT_EQ(xls_dslx_import_get_subject_count(import), 1);
  char* subject = xls_dslx_import_get_subject(import, 0);
  absl::Cleanup free_subject([&] { xls_c_str_free(subject); });
  EXPECT_EQ(std::string_view{subject}, "my_imported_module");
}

TEST(XlsCApiTest, DslxModuleMembers) {
  const std::string_view kProgram = R"(
    struct MyStruct {}
    enum MyEnum: u32 {}
    type MyTypeAlias = ();
    const MY_CONSTANT: u32 = u32:42;
  )";

  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  char* error = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.data(), "<test>", "top",
                                         import_data, &error, &tm);
  ASSERT_TRUE(ok) << "error: " << error;
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);

  int64_t member_count = xls_dslx_module_get_member_count(module);
  EXPECT_EQ(member_count, 4);

  // module member 0: `MyStruct`
  {
    xls_dslx_module_member* struct_def_member =
        xls_dslx_module_get_member(module, 0);
    xls_dslx_struct_def* struct_def =
        xls_dslx_module_member_get_struct_def(struct_def_member);
    xls_dslx_module_member* struct_def_via_from =
        xls_dslx_module_member_from_struct_def(struct_def);
    EXPECT_EQ(struct_def_via_from, struct_def_member);
    char* struct_def_identifier =
        xls_dslx_struct_def_get_identifier(struct_def);
    absl::Cleanup free_struct_def_identifier(
        [&] { xls_c_str_free(struct_def_identifier); });
    EXPECT_EQ(std::string_view{struct_def_identifier}, "MyStruct");
  }

  // module member 1: `MyEnum`
  {
    xls_dslx_module_member* enum_def_member =
        xls_dslx_module_get_member(module, 1);
    xls_dslx_enum_def* enum_def =
        xls_dslx_module_member_get_enum_def(enum_def_member);
    xls_dslx_module_member* enum_def_via_from =
        xls_dslx_module_member_from_enum_def(enum_def);
    EXPECT_EQ(enum_def_via_from, enum_def_member);
    char* enum_def_identifier = xls_dslx_enum_def_get_identifier(enum_def);
    absl::Cleanup free_enum_def_identifier(
        [&] { xls_c_str_free(enum_def_identifier); });
    EXPECT_EQ(std::string_view{enum_def_identifier}, "MyEnum");
  }

  // module member 2: `MyTypeAlias`
  {
    xls_dslx_module_member* type_alias_member =
        xls_dslx_module_get_member(module, 2);
    xls_dslx_type_alias* type_alias =
        xls_dslx_module_member_get_type_alias(type_alias_member);
    xls_dslx_module_member* type_alias_via_from =
        xls_dslx_module_member_from_type_alias(type_alias);
    EXPECT_EQ(type_alias_via_from, type_alias_member);
    char* type_alias_identifier =
        xls_dslx_type_alias_get_identifier(type_alias);
    absl::Cleanup free_type_alias_identifier(
        [&] { xls_c_str_free(type_alias_identifier); });
    EXPECT_EQ(std::string_view{type_alias_identifier}, "MyTypeAlias");
  }

  // module member 3: `MY_CONSTANT`
  {
    xls_dslx_module_member* constant_def_member =
        xls_dslx_module_get_member(module, 3);
    xls_dslx_constant_def* constant_def =
        xls_dslx_module_member_get_constant_def(constant_def_member);
    xls_dslx_module_member* constant_def_via_from =
        xls_dslx_module_member_from_constant_def(constant_def);
    EXPECT_EQ(constant_def_via_from, constant_def_member);
    char* constant_def_name = xls_dslx_constant_def_get_name(constant_def);
    absl::Cleanup free_constant_def_name(
        [&] { xls_c_str_free(constant_def_name); });
    EXPECT_EQ(std::string_view{constant_def_name}, "MY_CONSTANT");

    xls_dslx_expr* interp_value = xls_dslx_constant_def_get_value(constant_def);
    // Get the constexpr value via the type information.
    char* error = nullptr;
    xls_dslx_interp_value* result = nullptr;
    ASSERT_TRUE(xls_dslx_type_info_get_const_expr(type_info, interp_value,
                                                  &error, &result));
    absl::Cleanup free_result([&] { xls_dslx_interp_value_free(result); });

    // Spot check the interpreter value we got from constexpr evaluation.
    char* interp_value_str = xls_dslx_interp_value_to_string(result);
    absl::Cleanup free_interp_value_str(
        [&] { xls_c_str_free(interp_value_str); });
    EXPECT_EQ(std::string_view{interp_value_str}, "u32:42");
  }
}

TEST(XlsCApiTest, DslxCloneTypecheckedModuleRemovingMembersSuccess) {
  const std::string_view kProgram = R"(
fn helper(x: u32) -> u32 {
    x + u32:1
}

fn unused() -> u32 {
    helper(u32:41)
}

fn main(x: u32) -> u32 {
    x
}
)";

  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  char* error = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.data(), "<test>", "top",
                                         import_data, &error, &tm);
  ASSERT_TRUE(ok) << "error: " << error;
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  auto find_function_member =
      [&](std::string_view target) -> xls_dslx_module_member* {
    int64_t member_count = xls_dslx_module_get_member_count(module);
    for (int64_t i = 0; i < member_count; ++i) {
      xls_dslx_module_member* member = xls_dslx_module_get_member(module, i);
      xls_dslx_function* fn = xls_dslx_module_member_get_function(member);
      if (fn == nullptr) {
        continue;
      }
      char* identifier = xls_dslx_function_get_identifier(fn);
      absl::Cleanup free_identifier([&] { xls_c_str_free(identifier); });
      if (std::string_view{identifier} == target) {
        return member;
      }
    }
    return nullptr;
  };

  xls_dslx_module_member* unused_member = find_function_member("unused");
  ASSERT_NE(unused_member, nullptr);
  xls_dslx_function* unused_fn =
      xls_dslx_module_member_get_function(unused_member);
  ASSERT_NE(unused_fn, nullptr);
  EXPECT_EQ(xls_dslx_module_member_from_function(unused_fn), unused_member);

  xls_dslx_module_member* removed[] = {unused_member};
  xls_dslx_typechecked_module* cloned_tm = nullptr;
  ASSERT_TRUE(xls_dslx_typechecked_module_clone_removing_members(
      tm, removed, std::size(removed), "top_clone_members", import_data, &error,
      &cloned_tm));
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_cloned_tm(
      [=] { xls_dslx_typechecked_module_free(cloned_tm); });

  xls_dslx_module* cloned_module =
      xls_dslx_typechecked_module_get_module(cloned_tm);
  EXPECT_EQ(xls_dslx_module_get_member_count(cloned_module), 2);
  xls_dslx_module_member* first_member =
      xls_dslx_module_get_member(cloned_module, 0);
  xls_dslx_function* helper_fn =
      xls_dslx_module_member_get_function(first_member);
  ASSERT_NE(helper_fn, nullptr);
  EXPECT_EQ(xls_dslx_module_member_from_function(helper_fn), first_member);
  char* helper_name = xls_dslx_function_get_identifier(helper_fn);
  absl::Cleanup free_helper_name([&] { xls_c_str_free(helper_name); });
  EXPECT_EQ(std::string_view{helper_name}, "helper");
  char* module_name = xls_dslx_module_get_name(cloned_module);
  absl::Cleanup free_module_name([&] { xls_c_str_free(module_name); });
  EXPECT_EQ(std::string_view{module_name}, "top_clone_members");

  xls_dslx_function* removed_functions[] = {unused_fn};
  xls_dslx_typechecked_module* cloned_tm_functions = nullptr;
  ASSERT_TRUE(xls_dslx_typechecked_module_clone_removing_functions(
      tm, removed_functions, std::size(removed_functions),
      "top_clone_functions", import_data, &error, &cloned_tm_functions));
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_cloned_tm_functions(
      [=] { xls_dslx_typechecked_module_free(cloned_tm_functions); });

  xls_dslx_module* cloned_module_functions =
      xls_dslx_typechecked_module_get_module(cloned_tm_functions);
  EXPECT_EQ(xls_dslx_module_get_member_count(cloned_module_functions), 2);
  xls_dslx_module_member* first_member_functions =
      xls_dslx_module_get_member(cloned_module_functions, 0);
  xls_dslx_function* helper_fn_functions =
      xls_dslx_module_member_get_function(first_member_functions);
  ASSERT_NE(helper_fn_functions, nullptr);
  char* helper_name_functions =
      xls_dslx_function_get_identifier(helper_fn_functions);
  absl::Cleanup free_helper_name_functions(
      [&] { xls_c_str_free(helper_name_functions); });
  EXPECT_EQ(std::string_view{helper_name_functions}, "helper");
  char* module_name_functions =
      xls_dslx_module_get_name(cloned_module_functions);
  absl::Cleanup free_module_name_functions(
      [&] { xls_c_str_free(module_name_functions); });
  EXPECT_EQ(std::string_view{module_name_functions}, "top_clone_functions");
}

TEST(XlsCApiTest, DslxCloneTypecheckedModuleRemovingMembersFailure) {
  const std::string_view kProgram = R"(
fn helper(x: u32) -> u32 {
    x + u32:1
}

fn main(x: u32) -> u32 {
    helper(x)
}
)";

  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  char* error = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.data(), "<test>", "top",
                                         import_data, &error, &tm);
  ASSERT_TRUE(ok) << "error: " << error;
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  auto find_function = [&](std::string_view target) -> xls_dslx_function* {
    int64_t member_count = xls_dslx_module_get_member_count(module);
    for (int64_t i = 0; i < member_count; ++i) {
      xls_dslx_module_member* member = xls_dslx_module_get_member(module, i);
      xls_dslx_function* fn = xls_dslx_module_member_get_function(member);
      if (fn == nullptr) {
        continue;
      }
      char* identifier = xls_dslx_function_get_identifier(fn);
      absl::Cleanup free_identifier([&] { xls_c_str_free(identifier); });
      if (std::string_view{identifier} == target) {
        return fn;
      }
    }
    return nullptr;
  };

  xls_dslx_function* helper_fn = find_function("helper");
  ASSERT_NE(helper_fn, nullptr);

  xls_dslx_function* removed[] = {helper_fn};
  xls_dslx_typechecked_module* cloned_tm = nullptr;
  EXPECT_FALSE(xls_dslx_typechecked_module_clone_removing_functions(
      tm, removed, std::size(removed), "top", import_data, &error, &cloned_tm));
  EXPECT_NE(error, nullptr);
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  EXPECT_THAT(error, HasSubstr("helper"));
  EXPECT_EQ(cloned_tm, nullptr);
}

// Pruning through the C API re-typechecks a cloned module. This previously
// threw std::bad_optional_access for imported parametric structs because the
// clone had lost the module span needed to instantiate their parametrics.
TEST(XlsCApiTest, DslxCloneRetypesImportedParametricStruct) {
  constexpr char kImported[] = R"(
pub struct Pair<A: u32, B: u32> {
  first: uN[A],
  second: uN[B],
}
)";
  XLS_ASSERT_OK_AND_ASSIGN(xls::TempDirectory tempdir,
                           xls::TempDirectory::Create());
  XLS_ASSERT_OK(xls::SetFileContents(tempdir.path() / "imported.x", kImported));

  constexpr char kProgram[] = R"(
import imported;

pub fn unused(x: u4) -> u4 { x }

pub fn identity(x: imported::Pair<u32:2, u32:1>)
    -> imported::Pair<u32:2, u32:1> { x }
)";
  const char* search_paths[] = {tempdir.path().c_str()};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), search_paths,
      std::size(search_paths));
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  char* error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(error); });
  xls_dslx_typechecked_module* tm = nullptr;
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kProgram, "main.x", "main",
                                           import_data, &error, &tm))
      << (error == nullptr ? "" : error);
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  ASSERT_EQ(xls_dslx_module_get_member_count(module), 3);
  xls_dslx_module_member* unused = xls_dslx_module_get_member(module, 1);
  xls_dslx_function* unused_fn = xls_dslx_module_member_get_function(unused);
  ASSERT_NE(unused_fn, nullptr);
  char* unused_name = xls_dslx_function_get_identifier(unused_fn);
  absl::Cleanup free_unused_name([&] { xls_c_str_free(unused_name); });
  ASSERT_EQ(std::string_view{unused_name}, "unused");

  xls_dslx_module_member* removed[] = {unused};
  xls_dslx_typechecked_module* pruned = nullptr;
  absl::Cleanup free_pruned([&] { xls_dslx_typechecked_module_free(pruned); });
  ASSERT_TRUE(xls_dslx_typechecked_module_clone_removing_members(
      tm, removed, std::size(removed), "main_pruned", import_data, &error,
      &pruned))
      << (error == nullptr ? "" : error);
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(pruned, nullptr);

  xls_dslx_module* pruned_module =
      xls_dslx_typechecked_module_get_module(pruned);
  ASSERT_EQ(xls_dslx_module_get_member_count(pruned_module), 2);
  xls_dslx_module_member* identity =
      xls_dslx_module_get_member(pruned_module, 1);
  xls_dslx_function* identity_fn =
      xls_dslx_module_member_get_function(identity);
  ASSERT_NE(identity_fn, nullptr);
  char* identity_name = xls_dslx_function_get_identifier(identity_fn);
  absl::Cleanup free_identity_name([&] { xls_c_str_free(identity_name); });
  EXPECT_EQ(std::string_view{identity_name}, "identity");
}

TEST(XlsCApiTest, ValueGetElementCount) {
  const std::initializer_list<
      std::pair<const char*, std::variant<int64_t, std::string_view>>>
      kTestCases = {
          {"())", 0},
          {"(bits[32]:42)", 1},
          {"(bits[32]:42, bits[32]:43)", 2},
          // Arrays
          {"[bits[32]:42]", 1},
          {"[bits[32]:42, bits[32]:43]", 2},
          // Errors
          {"bits[32]:42", "no element count"},
      };
  for (const auto& [input, expected] : kTestCases) {
    xls_value* value = nullptr;
    char* error = nullptr;
    absl::Cleanup free_error([&] { xls_c_str_free(error); });
    ASSERT_TRUE(xls_parse_typed_value(input, &error, &value));
    absl::Cleanup free_value([&] { xls_value_free(value); });

    int64_t element_count = 0;
    bool success = xls_value_get_element_count(value, &error, &element_count);
    ASSERT_EQ(success, std::holds_alternative<int64_t>(expected));
    if (std::holds_alternative<int64_t>(expected)) {
      EXPECT_EQ(element_count, std::get<int64_t>(expected));
    } else {
      EXPECT_THAT(error, HasSubstr(std::get<std::string_view>(expected)));
    }
  }
}

// In the `_owned` variation of the API we don't need to free the bits value.
TEST(XlsCApiTest, ValueFromBitsOwned) {
  xls_bits* bits = nullptr;
  char* error = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(32, 42, &error, &bits));

  {
    char* bits_str = xls_bits_to_debug_string(bits);
    absl::Cleanup free_bits_str([=] { xls_c_str_free(bits_str); });
    EXPECT_EQ(std::string_view{bits_str}, "0b00000000000000000000000000101010");
  }

  xls_value* value = xls_value_from_bits_owned(bits);
  absl::Cleanup free_value([=] { xls_value_free(value); });

  {
    char* value_str = nullptr;
    ASSERT_TRUE(xls_value_to_string(value, &value_str));
    absl::Cleanup free_value_str([=] { xls_c_str_free(value_str); });
    EXPECT_EQ(std::string_view{value_str}, "bits[32]:42");
  }
}

TEST(XlsCApiTest, ValueFromBitsUnowned) {
  xls_bits* bits = nullptr;
  char* error = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(32, 42, &error, &bits));
  absl::Cleanup free_bits([=] { xls_bits_free(bits); });

  // We'll create two values from this one bits object to try to show its guts
  // are not moved or corrupted in some way.
  xls_value* value1 = xls_value_from_bits(bits);
  absl::Cleanup free_value1([=] { xls_value_free(value1); });
  xls_value* value2 = xls_value_from_bits(bits);
  absl::Cleanup free_value2([=] { xls_value_free(value2); });

  EXPECT_TRUE(xls_value_eq(value1, value2));
  EXPECT_TRUE(xls_value_eq(value2, value1));

  // Check that the bits object can be turned to string still.
  char* bits_str = xls_bits_to_debug_string(bits);
  absl::Cleanup free_bits_str([=] { xls_c_str_free(bits_str); });
  EXPECT_EQ(std::string_view{bits_str}, "0b00000000000000000000000000101010");
}

TEST(XlsCApiTest, FunctionJit) {
  const std::string_view kIr = R"(package my_package

top fn add_one(tok: token, x: bits[32]) -> bits[32] {
  one: bits[32] = literal(value=1)
  add: bits[32] = add(x, one)
  always_on: bits[1] = literal(value=1)
  trace: token = trace(tok, always_on, format="result: {}", data_operands=[add])
  ret result: bits[32] =identity(add)
}
)";
  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr.data(), "test.ir", &error, &package))
      << "error: " << error;
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "add_one", &error, &function));
  ASSERT_NE(function, nullptr);

  xls_function_jit* fn_jit = nullptr;
  ASSERT_TRUE(xls_make_function_jit(function, &error, &fn_jit));
  ASSERT_NE(fn_jit, nullptr);
  absl::Cleanup free_fn_jit([=] { xls_function_jit_free(fn_jit); });

  xls_bits* mol_bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(32, 42, &error, &mol_bits));
  xls_value* mol = xls_value_from_bits_owned(mol_bits);
  absl::Cleanup free_mol([=] { xls_value_free(mol); });

  xls_value* tok = xls_value_make_token();
  absl::Cleanup free_tok([=] { xls_value_free(tok); });

  std::vector<xls_value*> args = {tok, mol};
  xls_value* result = nullptr;
  xls_trace_message* trace_messages = nullptr;
  size_t trace_messages_count = 0;
  char** assert_messages = nullptr;
  size_t assert_messages_count = 0;
  ASSERT_TRUE(xls_function_jit_run(fn_jit, args.size(), args.data(), &error,
                                   &trace_messages, &trace_messages_count,
                                   &assert_messages, &assert_messages_count,
                                   &result));
  absl::Cleanup free_result([=] { xls_value_free(result); });
  absl::Cleanup free_trace_messages(
      [=] { xls_trace_messages_free(trace_messages, trace_messages_count); });
  absl::Cleanup free_assert_messages(
      [=] { xls_c_strs_free(assert_messages, assert_messages_count); });

  ASSERT_EQ(trace_messages_count, 1);
  ASSERT_EQ(assert_messages_count, 0);
  EXPECT_EQ(std::string_view{trace_messages[0].message}, "result: 43");
  EXPECT_EQ(trace_messages[0].verbosity, 0);

  char* result_str = nullptr;
  ASSERT_TRUE(xls_value_to_string(result, &result_str));
  absl::Cleanup free_result_str([=] { xls_c_str_free(result_str); });
  EXPECT_EQ(std::string_view{result_str}, "bits[32]:43");
}

TEST(XlsCApiTest, AotCompileFunction) {
  const std::string_view kIr = R"(package my_package

top fn add_one(x: bits[32]) -> bits[32] {
  one: bits[32] = literal(value=1)
  ret result: bits[32] = add(x, one)
}
)";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr.data(), "test.ir", &error, &package))
      << "error: " << error;
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "add_one", &error, &function));
  ASSERT_NE(function, nullptr);

  uint8_t* object_bytes = nullptr;
  size_t object_byte_count = 0;
  uint8_t* proto_bytes = nullptr;
  size_t proto_byte_count = 0;
  ASSERT_TRUE(xls_aot_compile_function(function, &error, &object_bytes,
                                       &object_byte_count, &proto_bytes,
                                       &proto_byte_count))
      << "error: " << error;
  ASSERT_GT(object_byte_count, 0);
  absl::Cleanup free_object_bytes(
      [=] { xls_aot_object_code_free(object_bytes); });
  ASSERT_GT(proto_byte_count, 0);
  absl::Cleanup free_proto_bytes(
      [=] { xls_aot_entrypoints_proto_free(proto_bytes); });

  xls::AotPackageEntrypointsProto entrypoints;
  ASSERT_TRUE(entrypoints.ParseFromArray(proto_bytes, proto_byte_count));
  EXPECT_TRUE(entrypoints.has_target_layout());
  ASSERT_EQ(entrypoints.entrypoint_size(), 1);
  EXPECT_EQ(entrypoints.entrypoint(0).type(),
            xls::AotEntrypointProto::FUNCTION);
  EXPECT_TRUE(entrypoints.entrypoint(0).has_function_symbol());
  EXPECT_TRUE(entrypoints.entrypoint(0).has_packed_function_symbol());
}

struct AotExecContextResult {
  bool ok = false;
  std::unique_ptr<xls_aot_exec_context, decltype(&xls_aot_exec_context_free)>
      context{nullptr, xls_aot_exec_context_free};
  std::string error;
};

AotExecContextResult CreateAotExecContextFromProto(
    const xls::AotPackageEntrypointsProto& proto) {
  std::string serialized = proto.SerializeAsString();
  char* raw_error = nullptr;
  absl::Cleanup free_error([&] { xls_c_str_free(raw_error); });
  xls_aot_exec_context* raw_context = nullptr;
  bool ok = xls_aot_exec_context_create(
      reinterpret_cast<const uint8_t*>(serialized.data()), serialized.size(),
      &raw_error, &raw_context);
  AotExecContextResult result;
  result.ok = ok;
  result.context.reset(raw_context);
  if (raw_error != nullptr) {
    result.error = raw_error;
  }
  return result;
}

TEST(XlsCApiTest, AotExecContextCreateLayoutResolutionAndValidation) {
  xls_package* package = xls_package_create("aot_layout_pkg");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u8 = xls_package_get_bits_type(package, 8);
  xls_function_builder* fb =
      xls_function_builder_create("id", package, /*should_verify=*/true);
  absl::Cleanup free_fb([=] { xls_function_builder_free(fb); });
  xls_bvalue* x = xls_function_builder_add_parameter(fb, "x", u8);
  absl::Cleanup free_x([=] { xls_bvalue_free(x); });

  char* build_error = nullptr;
  absl::Cleanup free_build_error([&] { xls_c_str_free(build_error); });
  xls_function* function = nullptr;
  ASSERT_TRUE(xls_function_builder_build_with_return_value(fb, x, &build_error,
                                                           &function))
      << "error: " << build_error;
  ASSERT_NE(function, nullptr);

  char* compile_error = nullptr;
  absl::Cleanup free_compile_error([&] { xls_c_str_free(compile_error); });
  uint8_t* object_bytes = nullptr;
  size_t object_byte_count = 0;
  uint8_t* proto_bytes = nullptr;
  size_t proto_byte_count = 0;
  ASSERT_TRUE(xls_aot_compile_function(function, &compile_error, &object_bytes,
                                       &object_byte_count, &proto_bytes,
                                       &proto_byte_count))
      << "error: " << compile_error;
  absl::Cleanup free_object_bytes(
      [=] { xls_aot_object_code_free(object_bytes); });
  absl::Cleanup free_proto_bytes(
      [=] { xls_aot_entrypoints_proto_free(proto_bytes); });

  xls::AotPackageEntrypointsProto base_proto;
  ASSERT_TRUE(base_proto.ParseFromArray(proto_bytes, proto_byte_count));
  ASSERT_TRUE(base_proto.has_target_layout());
  ASSERT_TRUE(base_proto.has_data_layout());

  // Succeeds with `target_layout` alone.
  {
    xls::AotPackageEntrypointsProto target_only = base_proto;
    target_only.clear_data_layout();
    AotExecContextResult result = CreateAotExecContextFromProto(target_only);
    EXPECT_TRUE(result.ok) << "error: " << result.error;
    EXPECT_NE(result.context, nullptr);
  }

  // Succeeds with `data_layout` alone (legacy fallback).
  {
    xls::AotPackageEntrypointsProto string_only = base_proto;
    string_only.clear_target_layout();
    AotExecContextResult result = CreateAotExecContextFromProto(string_only);
    EXPECT_TRUE(result.ok) << "error: " << result.error;
    EXPECT_NE(result.context, nullptr);
  }

  // Rejects proto missing both `target_layout` and `data_layout`.
  {
    xls::AotPackageEntrypointsProto empty_layout = base_proto;
    empty_layout.clear_target_layout();
    empty_layout.clear_data_layout();
    AotExecContextResult result = CreateAotExecContextFromProto(empty_layout);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(result.context, nullptr);
    EXPECT_THAT(result.error, HasSubstr("target_layout"));
  }

  // Rejects invalid `target_layout` alignment.
  {
    xls::AotPackageEntrypointsProto bad_layout = base_proto;
    bad_layout.mutable_target_layout()->set_stack_alignment(0);
    AotExecContextResult result = CreateAotExecContextFromProto(bad_layout);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(result.context, nullptr);
    EXPECT_THAT(result.error, HasSubstr("stack_alignment"));
  }
}

TEST(XlsCApiTest, AotEntrypointTrampoline) {
  const std::string_view kIr = R"(package my_package

top fn add_one(x: bits[8]) -> bits[8] {
  one: bits[8] = literal(value=1)
  ret result: bits[8] = add(x, one)
}
)";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kIr.data(), "test.ir", &error, &package))
      << "error: " << error;
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([=] { xls_package_free(package); });
  absl::Cleanup free_error([&] { xls_c_str_free(error); });

  xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "add_one", &error, &function));
  ASSERT_NE(function, nullptr);

  uint8_t* object_bytes = nullptr;
  size_t object_byte_count = 0;
  uint8_t* proto_bytes = nullptr;
  size_t proto_byte_count = 0;
  ASSERT_TRUE(xls_aot_compile_function(function, &error, &object_bytes,
                                       &object_byte_count, &proto_bytes,
                                       &proto_byte_count))
      << "error: " << error;
  ASSERT_GT(object_byte_count, 0);
  absl::Cleanup free_object_bytes(
      [=] { xls_aot_object_code_free(object_bytes); });
  ASSERT_GT(proto_byte_count, 0);
  absl::Cleanup free_proto_bytes(
      [=] { xls_aot_entrypoints_proto_free(proto_bytes); });

  xls::AotPackageEntrypointsProto entrypoints;
  ASSERT_TRUE(entrypoints.ParseFromArray(proto_bytes, proto_byte_count));
  ASSERT_EQ(entrypoints.entrypoint_size(), 1);
  const xls::AotEntrypointProto& entrypoint = entrypoints.entrypoint(0);
  ASSERT_TRUE(entrypoint.has_packed_function_symbol());

  llvm::Expected<std::unique_ptr<llvm::orc::LLJIT>> maybe_jit =
      llvm::orc::LLJITBuilder().create();
  ASSERT_TRUE(static_cast<bool>(maybe_jit))
      << llvm::toString(maybe_jit.takeError());
  std::unique_ptr<llvm::orc::LLJIT> jit = std::move(*maybe_jit);
  jit->getMainJITDylib().addGenerator(llvm::cantFail(
      llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
          jit->getDataLayout().getGlobalPrefix())));

  auto object_buffer = llvm::MemoryBuffer::getMemBufferCopy(
      llvm::StringRef(reinterpret_cast<const char*>(object_bytes),
                      object_byte_count),
      "xls_aot_object_code");
  llvm::Error add_object_error = jit->addObjectFile(std::move(object_buffer));
  ASSERT_FALSE(static_cast<bool>(add_object_error))
      << llvm::toString(std::move(add_object_error));

  std::string packed_symbol = entrypoint.packed_function_symbol();
  llvm::Expected<llvm::orc::ExecutorAddr> maybe_packed_address =
      jit->lookup(packed_symbol);
  ASSERT_TRUE(static_cast<bool>(maybe_packed_address))
      << llvm::toString(maybe_packed_address.takeError());
  llvm::orc::ExecutorAddr packed_address = *maybe_packed_address;

  xls_aot_exec_context* context = nullptr;
  ASSERT_TRUE(xls_aot_exec_context_create(proto_bytes, proto_byte_count, &error,
                                          &context))
      << "error: " << error;
  ASSERT_NE(context, nullptr);
  absl::Cleanup free_context([=] { xls_aot_exec_context_free(context); });

  uint8_t input = 41;
  uint8_t output = 0;
  const uint8_t* inputs[1] = {&input};
  uint8_t* outputs[1] = {&output};

  int64_t alignment = entrypoint.temp_buffer_alignment();
  if (alignment < 1) {
    alignment = 1;
  }
  int64_t size = entrypoint.temp_buffer_size();
  if (size < 1) {
    size = 1;
  }
  int64_t alloc_size = ((size + alignment - 1) / alignment) * alignment;
  void* temp_buffer = std::aligned_alloc(static_cast<size_t>(alignment),
                                         static_cast<size_t>(alloc_size));
  ASSERT_NE(temp_buffer, nullptr);
  absl::Cleanup free_temp_buffer([=] { std::free(temp_buffer); });

  size_t trace_messages_count = 0;
  size_t assert_messages_count = 0;
  int64_t continuation = xls_aot_entrypoint_trampoline(
      packed_address.toPtr<void*>(), inputs, outputs, temp_buffer, context,
      /*continuation_point=*/0, &trace_messages_count, &assert_messages_count);

  EXPECT_EQ(continuation, 0);
  EXPECT_EQ(output, 42);
  EXPECT_EQ(trace_messages_count, 0);
  EXPECT_EQ(assert_messages_count, 0);
  xls_aot_exec_context_clear_events(context);
}

// Tests that we can build a simple sample function. For fun we make one that
// corresponds to an AOI21 gate.
//
// AOI21 formula is `fn aoi21(a, b, c) { !((a & b) | c) }`
//
// Just to test we can also handle tuple types we replicate the bit to be a
// member of the result tuple 2x.
TEST(XlsCApiTest, FnBuilder) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  // Note: this is tied to the package lifetime.
  xls_type* u1 = xls_package_get_bits_type(package, 1);
  xls_type* tuple_members[] = {u1, u1, u1};
  xls_type* tuple_u1_u1_u1 =
      xls_package_get_tuple_type(package, tuple_members, 3);

  const char kFunctionName[] = "aoi21";
  xls_function_builder* fn_builder = xls_function_builder_create(
      kFunctionName, package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  // This value aliases the `fn_builder` so it does not need to be freed.
  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  xls_bvalue* t =
      xls_function_builder_add_parameter(fn_builder, "inputs", tuple_u1_u1_u1);
  bvalues_to_free.push_back(t);

  xls_bvalue* a = xls_builder_base_add_tuple_index(fn_builder_base, t, 0, "a");
  bvalues_to_free.push_back(a);

  xls_bvalue* b = xls_builder_base_add_tuple_index(fn_builder_base, t, 1, "b");
  bvalues_to_free.push_back(b);

  xls_bvalue* c = xls_builder_base_add_tuple_index(fn_builder_base, t, 2, "c");
  bvalues_to_free.push_back(c);

  // Show passing nullptr for the name.
  xls_bvalue* a_and_b =
      xls_builder_base_add_and(fn_builder_base, a, b, /*name=*/nullptr);
  bvalues_to_free.push_back(a_and_b);

  xls_bvalue* a_and_b_or_c =
      xls_builder_base_add_or(fn_builder_base, a_and_b, c, "a_and_b_or_c");
  bvalues_to_free.push_back(a_and_b_or_c);

  xls_bvalue* not_a_and_b_or_c = xls_builder_base_add_not(
      fn_builder_base, a_and_b_or_c, "not_a_and_b_or_c");
  bvalues_to_free.push_back(not_a_and_b_or_c);

  xls_bvalue* tuple_operands[] = {not_a_and_b_or_c, not_a_and_b_or_c};
  xls_bvalue* result =
      xls_builder_base_add_tuple(fn_builder_base, tuple_operands, 2, "result");
  bvalues_to_free.push_back(result);

  xls_function* function = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, result,
                                                             &error, &function))
        << "error: " << error;
    ASSERT_NE(function, nullptr);
    // Note: the built function is placed in the package's lifetime and so there
    // is no need to free it.
  }

  // Mark this function we built as the package top.
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_package_set_top_by_name(package, kFunctionName, &error));
    ASSERT_EQ(error, nullptr);
  }

  // Convert the package to string and make sure it's what we expect the
  // contents are.
  char* package_str = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &package_str));
  absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
  const std::string_view kWant = R"(package my_package

top fn aoi21(inputs: (bits[1], bits[1], bits[1]) id=1) -> (bits[1], bits[1]) {
  a: bits[1] = tuple_index(inputs, index=0, id=2)
  b: bits[1] = tuple_index(inputs, index=1, id=3)
  and.5: bits[1] = and(a, b, id=5)
  c: bits[1] = tuple_index(inputs, index=2, id=4)
  a_and_b_or_c: bits[1] = or(and.5, c, id=6)
  not_a_and_b_or_c: bits[1] = not(a_and_b_or_c, id=7)
  ret result: (bits[1], bits[1]) = tuple(not_a_and_b_or_c, not_a_and_b_or_c, id=8)
}
)";
  EXPECT_EQ(std::string_view{package_str}, kWant);
}

TEST(XlsCApiTest, VerifyPackageOk) {
  xls_package* package = xls_package_create("verify_ok");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u1 = xls_package_get_bits_type(package, 1);
  xls_function_builder* fb =
      xls_function_builder_create("id1", package, /*should_verify=*/true);
  absl::Cleanup free_fb([=] { xls_function_builder_free(fb); });
  xls_builder_base* b = xls_function_builder_as_builder_base(fb);
  xls_bvalue* x = xls_function_builder_add_parameter(fb, "x", u1);
  absl::Cleanup free_x([=] { xls_bvalue_free(x); });
  xls_bvalue* ret = xls_builder_base_add_identity(b, x, "ret");
  absl::Cleanup free_ret([=] { xls_bvalue_free(ret); });
  xls_function* fn = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(
        xls_function_builder_build_with_return_value(fb, ret, &error, &fn))
        << "error: " << (error == nullptr ? "<none>" : error);
  }
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_verify_package(package, &error))
        << "error: " << (error == nullptr ? "<none>" : error);
    ASSERT_EQ(error, nullptr);
  }
}

TEST(XlsCApiTest, VerifyPackageDuplicateFunctionNameFails) {
  xls_package* package = xls_package_create("verify_dup");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u1 = xls_package_get_bits_type(package, 1);
  // Build two functions with the same name; skip verification on build so that
  // package-level verify detects the duplicate.
  for (int i = 0; i < 2; ++i) {
    xls_function_builder* fb =
        xls_function_builder_create("dup", package, /*should_verify=*/false);
    absl::Cleanup free_fb([=] { xls_function_builder_free(fb); });
    xls_builder_base* b = xls_function_builder_as_builder_base(fb);
    xls_bvalue* x = xls_function_builder_add_parameter(fb, "x", u1);
    absl::Cleanup free_x([=] { xls_bvalue_free(x); });
    xls_bvalue* ret = xls_builder_base_add_identity(b, x, "ret");
    absl::Cleanup free_ret([=] { xls_bvalue_free(ret); });
    xls_function* fn = nullptr;
    char* error = nullptr;
    ASSERT_TRUE(
        xls_function_builder_build_with_return_value(fb, ret, &error, &fn))
        << "error: " << (error == nullptr ? "<none>" : error);
  }

  char* error = nullptr;
  EXPECT_FALSE(xls_verify_package(package, &error));
  ASSERT_NE(error, nullptr);
  {
    const std::string_view got(error);
    const std::string_view want_suffix =
        "Function/proc/block with name dup is not unique within package "
        "verify_dup";
    EXPECT_NE(got.find(want_suffix), std::string_view::npos) << got;
  }
  xls_c_str_free(error);
}

TEST(XlsCApiTest, FnBuilderConcatAndSlice) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_function_builder* fn_builder = xls_function_builder_create(
      "concat_and_slice", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  // Concat two 16 bit values and slice out the last 8 bits statically and some
  // other 8 bits dynamically.
  xls_type* u16 = xls_package_get_bits_type(package, 16);

  xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u16);
  absl::Cleanup free_x([=] { xls_bvalue_free(x); });
  xls_bvalue* y = xls_function_builder_add_parameter(fn_builder, "y", u16);
  absl::Cleanup free_y([=] { xls_bvalue_free(y); });

  xls_bvalue* concat_operands[] = {x, y};
  xls_bvalue* concat = xls_builder_base_add_concat(
      fn_builder_base, concat_operands, 2, "concat");
  absl::Cleanup free_concat([=] { xls_bvalue_free(concat); });

  xls_bvalue* last_8b = xls_builder_base_add_bit_slice(fn_builder_base, concat,
                                                       32 - 8, 8, "last_8b");
  absl::Cleanup free_last_8b([=] { xls_bvalue_free(last_8b); });

  xls_value* dynamic_start_value = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_value_make_ubits(32, 0, &error, &dynamic_start_value));
  }
  absl::Cleanup free_dynamic_start_value(
      [=] { xls_value_free(dynamic_start_value); });

  xls_bvalue* dynamic_start = xls_builder_base_add_literal(
      fn_builder_base, dynamic_start_value, "dynamic_start");
  absl::Cleanup free_dynamic_start([=] { xls_bvalue_free(dynamic_start); });

  xls_bvalue* dynamic_slice = xls_builder_base_add_dynamic_bit_slice(
      fn_builder_base, concat, dynamic_start, 8, "dynamic_slice");
  absl::Cleanup free_dynamic_slice([=] { xls_bvalue_free(dynamic_slice); });

  xls_bvalue* slices_members[] = {last_8b, dynamic_slice};
  xls_bvalue* slices =
      xls_builder_base_add_tuple(fn_builder_base, slices_members, 2, "slices");
  absl::Cleanup free_slices([=] { xls_bvalue_free(slices); });

  xls_function* function = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_function_builder_build_with_return_value(
        fn_builder, slices, &error, &function));
    ASSERT_NE(function, nullptr);
  }

  // Convert the package to string and make sure it's what we expect the
  // contents are.
  char* package_str = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &package_str));
  absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
  const std::string_view kWant = R"(package my_package

fn concat_and_slice(x: bits[16] id=1, y: bits[16] id=2) -> (bits[8], bits[8]) {
  concat: bits[32] = concat(x, y, id=3)
  dynamic_start: bits[32] = literal(value=0, id=5)
  last_8b: bits[8] = bit_slice(concat, start=24, width=8, id=4)
  dynamic_slice: bits[8] = dynamic_bit_slice(concat, dynamic_start, width=8, id=6)
  ret slices: (bits[8], bits[8]) = tuple(last_8b, dynamic_slice, id=7)
}
)";
  EXPECT_EQ(std::string_view{package_str}, kWant);
}

TEST(XlsCApiTest, FnBuilderBinops) {
  struct TestCase {
    std::string_view op_name;
    bool is_comparison;
    std::function<xls_bvalue*(xls_builder_base*, xls_bvalue*, xls_bvalue*,
                              const char*)>
        add_op;
  };
  const std::vector<TestCase> kBinops = {
      {"add", false, xls_builder_base_add_add},    // +
      {"umul", false, xls_builder_base_add_umul},  // *
      {"smul", false, xls_builder_base_add_smul},  // *
      {"sub", false, xls_builder_base_add_sub},    // -
      {"and", false, xls_builder_base_add_and},    // &
      {"nand", false, xls_builder_base_add_nand},  // !&
      {"or", false, xls_builder_base_add_or},      // |
      {"xor", false, xls_builder_base_add_xor},    // ^
      {"eq", true, xls_builder_base_add_eq},       // ==
      {"ne", true, xls_builder_base_add_ne},       // !=
      {"ult", true, xls_builder_base_add_ult},     // unsigned <
      {"ule", true, xls_builder_base_add_ule},     // unsigned <=
      {"ugt", true, xls_builder_base_add_ugt},     // unsigned >
      {"uge", true, xls_builder_base_add_uge},     // unsigned >=
      {"slt", true, xls_builder_base_add_slt},     // signed <
      {"sle", true, xls_builder_base_add_sle},     // signed <=
      {"sgt", true, xls_builder_base_add_sgt},     // signed >
      {"sge", true, xls_builder_base_add_sge},     // signed >=
      {"udiv", false, xls_builder_base_add_udiv},  // unsigned /
      {"sdiv", false, xls_builder_base_add_sdiv},  // signed /
      {"umod", false, xls_builder_base_add_umod},  // unsigned %
      {"smod", false, xls_builder_base_add_smod},  // signed %
  };

  for (const TestCase& test_case : kBinops) {
    xls_package* package = xls_package_create("my_package");
    absl::Cleanup free_package([=] { xls_package_free(package); });

    xls_type* u8 = xls_package_get_bits_type(package, 8);

    xls_function_builder* fn_builder =
        xls_function_builder_create("binop", package, /*should_verify=*/true);
    absl::Cleanup free_fn_builder(
        [=] { xls_function_builder_free(fn_builder); });

    xls_builder_base* fn_builder_base =
        xls_function_builder_as_builder_base(fn_builder);

    xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u8);
    absl::Cleanup free_x([=] { xls_bvalue_free(x); });
    xls_bvalue* y = xls_function_builder_add_parameter(fn_builder, "y", u8);
    absl::Cleanup free_y([=] { xls_bvalue_free(y); });

    xls_bvalue* result = test_case.add_op(fn_builder_base, x, y, "result");
    absl::Cleanup free_result([=] { xls_bvalue_free(result); });

    xls_function* function = nullptr;
    {
      char* error = nullptr;
      ASSERT_TRUE(xls_function_builder_build_with_return_value(
          fn_builder, result, &error, &function))
          << "error: " << error;
      ASSERT_NE(function, nullptr);
    }

    // Convert to string and extract the one node from the body.
    char* package_str = nullptr;
    ASSERT_TRUE(xls_package_to_string(package, &package_str));
    absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
    const std::string_view kWantTmpl =
        R"(package my_package

fn binop(x: bits[8] id=1, y: bits[8] id=2) -> bits[%d] {
  ret result: bits[%d] = %s(x, y, id=3)
}
)";

    int64_t result_bits = test_case.is_comparison ? 1 : 8;
    EXPECT_THAT(std::string_view{package_str},
                HasSubstr(absl::StrFormat(kWantTmpl, result_bits, result_bits,
                                          test_case.op_name)));
  }
}

TEST(XlsCApiTest, FnBuilderUnaryOps) {
  struct TestCase {
    // Operation name to expect in the IR text.
    std::string_view op_name;
    // The number of output result bits we expect for the op.
    int64_t result_bits;
    // Builder operation to add the unary operation.
    std::function<xls_bvalue*(xls_builder_base*, xls_bvalue*, const char*)>
        add_op;
    // Any extra attributes we expect in the unary operation output IR text.
    std::string extra_attributes;
  };
  const std::vector<TestCase> kUnaryOps = {
      TestCase{"not", 8, xls_builder_base_add_not},
      TestCase{"neg", 8, xls_builder_base_add_negate},
      TestCase{"reverse", 8, xls_builder_base_add_reverse},
      TestCase{"and_reduce", 1, xls_builder_base_add_and_reduce},
      TestCase{"or_reduce", 1, xls_builder_base_add_or_reduce},
      TestCase{"xor_reduce", 1, xls_builder_base_add_xor_reduce},
      TestCase{"one_hot", 9,
               [](xls_builder_base* builder, xls_bvalue* x, const char* name) {
                 return xls_builder_base_add_one_hot(
                     builder, x, /*lsb_is_priority=*/true, name);
               },
               ", lsb_prio=true"},
      TestCase{"one_hot", 9,
               [](xls_builder_base* builder, xls_bvalue* x, const char* name) {
                 return xls_builder_base_add_one_hot(
                     builder, x, /*lsb_is_priority=*/false, name);
               },
               ", lsb_prio=false"},
      TestCase{"sign_ext", 16,
               [](xls_builder_base* builder, xls_bvalue* x, const char* name) {
                 return xls_builder_base_add_sign_extend(builder, x, 16, name);
               },
               ", new_bit_count=16"},
      TestCase{"zero_ext", 16,
               [](xls_builder_base* builder, xls_bvalue* x, const char* name) {
                 return xls_builder_base_add_zero_extend(builder, x, 16, name);
               },
               ", new_bit_count=16"},
  };

  for (const TestCase& test_case : kUnaryOps) {
    xls_package* package = xls_package_create("my_package");
    absl::Cleanup free_package([=] { xls_package_free(package); });

    xls_type* u8 = xls_package_get_bits_type(package, 8);

    xls_function_builder* fn_builder =
        xls_function_builder_create("unaryop", package, /*should_verify=*/true);
    absl::Cleanup free_fn_builder(
        [=] { xls_function_builder_free(fn_builder); });

    xls_builder_base* fn_builder_base =
        xls_function_builder_as_builder_base(fn_builder);

    xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u8);
    absl::Cleanup free_x([=] { xls_bvalue_free(x); });

    xls_bvalue* result = test_case.add_op(fn_builder_base, x, "result");
    absl::Cleanup free_result([=] { xls_bvalue_free(result); });

    xls_function* function = nullptr;
    {
      char* error = nullptr;
      ASSERT_TRUE(xls_function_builder_build_with_return_value(
          fn_builder, result, &error, &function))
          << "error: " << error;
      ASSERT_NE(function, nullptr);
    }

    // Convert to string and extract the one node from the body.
    char* package_str = nullptr;
    ASSERT_TRUE(xls_package_to_string(package, &package_str));
    absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
    const std::string_view kWantTmpl =
        R"(package my_package

fn unaryop(x: bits[8] id=1) -> bits[%d] {
  ret result: bits[%d] = %s(x%s, id=2)
}
)";
    EXPECT_THAT(std::string_view{package_str},
                HasSubstr(absl::StrFormat(
                    kWantTmpl, test_case.result_bits, test_case.result_bits,
                    test_case.op_name, test_case.extra_attributes)));
  }
}

TEST(XlsCApiTest, FnBuilderArrayOps) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u8 = xls_package_get_bits_type(package, 8);
  xls_type* u32 = xls_package_get_bits_type(package, 32);
  xls_type* u8_arr3 = xls_package_get_array_type(package, u8, 3);

  xls_function_builder* fn_builder =
      xls_function_builder_create("array_ops", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u8_arr3);
  bvalues_to_free.push_back(x);
  xls_bvalue* y = xls_function_builder_add_parameter(fn_builder, "y", u8_arr3);
  bvalues_to_free.push_back(y);
  xls_bvalue* idx = xls_function_builder_add_parameter(fn_builder, "idx", u32);
  bvalues_to_free.push_back(idx);
  xls_bvalue* update_val =
      xls_function_builder_add_parameter(fn_builder, "update_val", u8);
  bvalues_to_free.push_back(update_val);

  // Array literal: lit = u8[3]:[1, 2, 3]
  xls_bvalue* lit = nullptr;
  {
    char* error = nullptr;
    xls_value* v1 = nullptr;
    ASSERT_TRUE(xls_value_make_ubits(8, 1, &error, &v1));
    absl::Cleanup free_v1([=] { xls_value_free(v1); });
    xls_value* v2 = nullptr;
    ASSERT_TRUE(xls_value_make_ubits(8, 2, &error, &v2));
    absl::Cleanup free_v2([=] { xls_value_free(v2); });
    xls_value* v3 = nullptr;
    ASSERT_TRUE(xls_value_make_ubits(8, 3, &error, &v3));
    absl::Cleanup free_v3([=] { xls_value_free(v3); });

    xls_value* elements[] = {v1, v2, v3};
    xls_value* arr_val = nullptr;
    ASSERT_TRUE(
        xls_value_make_array(/*element_count=*/3, elements, &error, &arr_val));
    absl::Cleanup free_arr_val([=] { xls_value_free(arr_val); });

    lit = xls_builder_base_add_literal(fn_builder_base, arr_val, "lit");
    bvalues_to_free.push_back(lit);
  }

  // Index into x: x_idx = x[idx]
  xls_bvalue* indices_idx[] = {idx};
  xls_bvalue* x_idx = xls_builder_base_add_array_index(
      fn_builder_base, x, indices_idx, 1, /*assumed_in_bounds=*/true, "x_idx");
  bvalues_to_free.push_back(x_idx);

  // Slice x: x_slice = x[idx: width 2]
  xls_bvalue* x_slice =
      xls_builder_base_add_array_slice(fn_builder_base, x, idx, 2, "x_slice");
  bvalues_to_free.push_back(x_slice);

  // Update x: x_upd = x[idx: update_val]
  xls_bvalue* indices_upd[] = {idx};
  xls_bvalue* x_upd = xls_builder_base_add_array_update(
      fn_builder_base, x, update_val, indices_upd, 1,
      /*assumed_in_bounds=*/true, "x_upd");
  bvalues_to_free.push_back(x_upd);

  // Concat x and y: concat = x ++ y
  xls_bvalue* concat_ops[] = {x, y};
  xls_bvalue* concat_arr = xls_builder_base_add_array_concat(
      fn_builder_base, concat_ops, 2, "concat_arr");
  bvalues_to_free.push_back(concat_arr);

  xls_bvalue* return_elts[] = {lit, x_idx, x_slice, x_upd, concat_arr};
  xls_bvalue* result =
      xls_builder_base_add_tuple(fn_builder_base, return_elts, 5, "result");
  bvalues_to_free.push_back(result);

  xls_function* function = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, result,
                                                             &error, &function))
        << "error: " << error;
    ASSERT_NE(function, nullptr);
  }

  char* package_str = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &package_str));
  absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
  const std::string_view kWant = R"(package my_package

fn array_ops(x: bits[8][3] id=1, y: bits[8][3] id=2, idx: bits[32] id=3, update_val: bits[8] id=4) -> (bits[8][3], bits[8], bits[8][2], bits[8][3], bits[8][6]) {
  lit: bits[8][3] = literal(value=[1, 2, 3], id=5)
  x_idx: bits[8] = array_index(x, indices=[idx], assumed_in_bounds=true, id=6)
  x_slice: bits[8][2] = array_slice(x, idx, width=2, id=7)
  x_upd: bits[8][3] = array_update(x, update_val, indices=[idx], assumed_in_bounds=true, id=8)
  concat_arr: bits[8][6] = array_concat(x, y, id=9)
  ret result: (bits[8][3], bits[8], bits[8][2], bits[8][3], bits[8][6]) = tuple(lit, x_idx, x_slice, x_upd, concat_arr, id=10)
}
)";
  EXPECT_EQ(std::string_view{package_str}, kWant);
}

TEST(XlsCApiTest, FnBuilderShiftOps) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u8 = xls_package_get_bits_type(package, 8);
  xls_type* u3 = xls_package_get_bits_type(package, 3);

  xls_function_builder* fn_builder =
      xls_function_builder_create("shift_ops", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u8);
  bvalues_to_free.push_back(x);
  xls_bvalue* amt = xls_function_builder_add_parameter(fn_builder, "amt", u3);
  bvalues_to_free.push_back(amt);

  xls_bvalue* shra_op =
      xls_builder_base_add_shra(fn_builder_base, x, amt, "shra_op");
  bvalues_to_free.push_back(shra_op);
  xls_bvalue* shrl_op =
      xls_builder_base_add_shrl(fn_builder_base, x, amt, "shrl_op");
  bvalues_to_free.push_back(shrl_op);
  xls_bvalue* shll_op =
      xls_builder_base_add_shll(fn_builder_base, x, amt, "shll_op");
  bvalues_to_free.push_back(shll_op);

  xls_bvalue* return_elts[] = {shra_op, shrl_op, shll_op};
  xls_bvalue* result =
      xls_builder_base_add_tuple(fn_builder_base, return_elts, 3, "result");
  bvalues_to_free.push_back(result);

  xls_function* function = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, result,
                                                             &error, &function))
        << "error: " << error;
    ASSERT_NE(function, nullptr);
  }

  char* package_str = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &package_str));
  absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
  const std::string_view kWant = R"(package my_package

fn shift_ops(x: bits[8] id=1, amt: bits[3] id=2) -> (bits[8], bits[8], bits[8]) {
  shra_op: bits[8] = shra(x, amt, id=3)
  shrl_op: bits[8] = shrl(x, amt, id=4)
  shll_op: bits[8] = shll(x, amt, id=5)
  ret result: (bits[8], bits[8], bits[8]) = tuple(shra_op, shrl_op, shll_op, id=6)
}
)";
  EXPECT_EQ(std::string_view{package_str}, kWant);
}

TEST(XlsCApiTest, FnBuilderBitwiseUpdateAndNor) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u16 = xls_package_get_bits_type(package, 16);
  xls_type* u8 = xls_package_get_bits_type(package, 8);
  xls_type* u4 = xls_package_get_bits_type(package, 4);

  xls_function_builder* fn_builder = xls_function_builder_create(
      "bitwise_update_nor", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u16);
  bvalues_to_free.push_back(x);
  xls_bvalue* start =
      xls_function_builder_add_parameter(fn_builder, "start", u4);
  bvalues_to_free.push_back(start);
  xls_bvalue* update =
      xls_function_builder_add_parameter(fn_builder, "update", u8);
  bvalues_to_free.push_back(update);
  xls_bvalue* y = xls_function_builder_add_parameter(fn_builder, "y", u16);
  bvalues_to_free.push_back(y);

  xls_bvalue* bsu = xls_builder_base_add_bit_slice_update(fn_builder_base, x,
                                                          start, update, "bsu");
  bvalues_to_free.push_back(bsu);

  xls_bvalue* nor_op =
      xls_builder_base_add_nor(fn_builder_base, x, y, "nor_op");
  bvalues_to_free.push_back(nor_op);

  xls_bvalue* return_elts[] = {bsu, nor_op};
  xls_bvalue* result =
      xls_builder_base_add_tuple(fn_builder_base, return_elts, 2, "result");
  bvalues_to_free.push_back(result);

  xls_function* function = nullptr;
  char* error = nullptr;
  ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, result,
                                                           &error, &function))
      << "error: " << error;
  ASSERT_NE(function, nullptr);

  // Prepare inputs
  // x = 0b1111_0000_1111_0000 = 0xF0F0
  // start = 4
  // update = 0b_1010_1010 = 0xAA
  // y = 0b0000_1111_0000_1111 = 0x0F0F
  xls_value* x_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 0xF0F0, &error, &x_v));
  absl::Cleanup c_x([=] { xls_value_free(x_v); });
  xls_value* start_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(4, 4, &error, &start_v));
  absl::Cleanup c_start([=] { xls_value_free(start_v); });
  xls_value* update_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 0xAA, &error, &update_v));
  absl::Cleanup c_update([=] { xls_value_free(update_v); });
  xls_value* y_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 0x0F0F, &error, &y_v));
  absl::Cleanup c_y([=] { xls_value_free(y_v); });

  std::vector<xls_value*> args = {x_v, start_v, update_v, y_v};

  // Run Interpreter
  xls_value* actual_result = nullptr;
  ASSERT_TRUE(xls_interpret_function(function, args.size(), args.data(), &error,
                                     &actual_result))
      << "error: " << error;
  absl::Cleanup free_actual_result([=] { xls_value_free(actual_result); });

  // Prepare expected output
  // bsu = x with bits[11:4] replaced by update
  // x     = 1111_0000_1111_0000
  // update=       1010_1010
  // result= 1111_1010_1010_0000 = 0xFAAF
  xls_value* exp_bsu = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 0xFAA0, &error, &exp_bsu));
  absl::Cleanup c_exp_bsu([=] { xls_value_free(exp_bsu); });
  // nor = !(x | y)
  // x | y = 0xF0F0 | 0x0F0F = 0xFFF
  // !(0xFFF) = 0x0000
  xls_value* exp_nor = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 0x0000, &error, &exp_nor));
  absl::Cleanup c_exp_nor([=] { xls_value_free(exp_nor); });

  xls_value* expected_elts[] = {exp_bsu, exp_nor};
  xls_value* expected_result = xls_value_make_tuple(2, expected_elts);
  absl::Cleanup free_expected_result([=] { xls_value_free(expected_result); });

  // Compare results
  char* actual_str = nullptr;
  char* expected_str = nullptr;
  ASSERT_TRUE(xls_value_to_string(actual_result, &actual_str));
  absl::Cleanup free_actual_str([=] { xls_c_str_free(actual_str); });
  ASSERT_TRUE(xls_value_to_string(expected_result, &expected_str));
  absl::Cleanup free_expected_str([=] { xls_c_str_free(expected_str); });
  EXPECT_TRUE(xls_value_eq(actual_result, expected_result))
      << "Actual: " << actual_str << "\\nExpected: " << expected_str;
}

TEST(XlsCApiTest, FnBuilderMiscOps) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u2 = xls_package_get_bits_type(package, 2);
  xls_type* u4 = xls_package_get_bits_type(package, 4);
  xls_type* u8 = xls_package_get_bits_type(package, 8);
  xls_type* u16 = xls_package_get_bits_type(package, 16);

  xls_function_builder* fn_builder =
      xls_function_builder_create("misc_ops", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  // Parameters
  xls_bvalue* sel = xls_function_builder_add_parameter(fn_builder, "sel", u2);
  bvalues_to_free.push_back(sel);
  xls_bvalue* c0 = xls_function_builder_add_parameter(fn_builder, "c0", u8);
  bvalues_to_free.push_back(c0);
  xls_bvalue* c1 = xls_function_builder_add_parameter(fn_builder, "c1", u8);
  bvalues_to_free.push_back(c1);
  xls_bvalue* c2 = xls_function_builder_add_parameter(fn_builder, "c2", u8);
  bvalues_to_free.push_back(c2);
  xls_bvalue* c3 = xls_function_builder_add_parameter(fn_builder, "c3", u8);
  bvalues_to_free.push_back(c3);
  xls_bvalue* z_arg =
      xls_function_builder_add_parameter(fn_builder, "z_arg", u16);
  bvalues_to_free.push_back(z_arg);
  xls_bvalue* enc_arg =
      xls_function_builder_add_parameter(fn_builder, "enc_arg", u4);
  bvalues_to_free.push_back(enc_arg);
  xls_bvalue* dec_arg =
      xls_function_builder_add_parameter(fn_builder, "dec_arg", u4);
  bvalues_to_free.push_back(dec_arg);
  xls_bvalue* id_arg =
      xls_function_builder_add_parameter(fn_builder, "id_arg", u8);
  bvalues_to_free.push_back(id_arg);

  // Operations
  xls_bvalue* cases[] = {c0, c1, c2, c3};
  xls_bvalue* select_op = xls_builder_base_add_select(
      fn_builder_base, sel, cases, 4, /*default_value=*/nullptr, "select_op");
  bvalues_to_free.push_back(select_op);

  xls_bvalue* clz_op =
      xls_builder_base_add_clz(fn_builder_base, z_arg, "clz_op");
  bvalues_to_free.push_back(clz_op);
  xls_bvalue* ctz_op =
      xls_builder_base_add_ctz(fn_builder_base, z_arg, "ctz_op");
  bvalues_to_free.push_back(ctz_op);

  xls_bvalue* encode_op =
      xls_builder_base_add_encode(fn_builder_base, enc_arg, "encode_op");
  bvalues_to_free.push_back(encode_op);

  xls_bvalue* decode_op = xls_builder_base_add_decode(fn_builder_base, dec_arg,
                                                      nullptr, "decode_op");
  bvalues_to_free.push_back(decode_op);
  int64_t decode_width = 8;
  xls_bvalue* decode_op_wide = xls_builder_base_add_decode(
      fn_builder_base, dec_arg, &decode_width, "decode_op_wide");
  bvalues_to_free.push_back(decode_op_wide);

  xls_bvalue* id_op =
      xls_builder_base_add_identity(fn_builder_base, id_arg, "id_op");
  bvalues_to_free.push_back(id_op);

  // Result tuple
  xls_bvalue* return_elts[] = {select_op, clz_op,         ctz_op, encode_op,
                               decode_op, decode_op_wide, id_op};
  xls_bvalue* result =
      xls_builder_base_add_tuple(fn_builder_base, return_elts, 7, "result");
  bvalues_to_free.push_back(result);

  // Build function
  xls_function* function = nullptr;
  char* error = nullptr;
  ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, result,
                                                           &error, &function))
      << "error: " << error;
  ASSERT_NE(function, nullptr);

  // Prepare inputs
  xls_value* sel_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(2, 1, &error, &sel_v));
  absl::Cleanup c_sel([=] { xls_value_free(sel_v); });
  xls_value* c0_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 10, &error, &c0_v));
  absl::Cleanup c_c0([=] { xls_value_free(c0_v); });
  xls_value* c1_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 20, &error, &c1_v));
  absl::Cleanup c_c1([=] { xls_value_free(c1_v); });
  xls_value* c2_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 30, &error, &c2_v));
  absl::Cleanup c_c2([=] { xls_value_free(c2_v); });
  xls_value* c3_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 40, &error, &c3_v));
  absl::Cleanup c_c3([=] { xls_value_free(c3_v); });
  xls_value* z_arg_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 0b0000101100001000, &error, &z_arg_v));
  absl::Cleanup c_z_arg([=] { xls_value_free(z_arg_v); });
  xls_value* enc_arg_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(4, 0b1000, &error, &enc_arg_v));
  absl::Cleanup c_enc_arg([=] { xls_value_free(enc_arg_v); });
  xls_value* dec_arg_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(4, 0b0100, &error, &dec_arg_v));
  absl::Cleanup c_dec_arg([=] { xls_value_free(dec_arg_v); });
  xls_value* id_arg_v = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 55, &error, &id_arg_v));
  absl::Cleanup c_id_arg([=] { xls_value_free(id_arg_v); });

  std::vector<xls_value*> args = {sel_v,   c0_v,      c1_v,      c2_v,    c3_v,
                                  z_arg_v, enc_arg_v, dec_arg_v, id_arg_v};

  // Run Interpreter
  xls_value* actual_result = nullptr;
  ASSERT_TRUE(xls_interpret_function(function, args.size(), args.data(), &error,
                                     &actual_result))
      << "error: " << error;
  absl::Cleanup free_actual_result([=] { xls_value_free(actual_result); });

  // Prepare expected output
  xls_value* exp_sel = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 20, &error, &exp_sel));
  absl::Cleanup c_exp_sel([=] { xls_value_free(exp_sel); });  // sel=1 -> c1_v
  xls_value* exp_clz = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 4, &error, &exp_clz));
  absl::Cleanup c_exp_clz([=] {
    xls_value_free(exp_clz);
  });  // clz(0b00001...) = 4. Actual type seems to be input width.
  xls_value* exp_ctz = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 3, &error, &exp_ctz));
  absl::Cleanup c_exp_ctz([=] {
    xls_value_free(exp_ctz);
  });  // ctz(...01000) = 3. Actual type seems to be input width.
  xls_value* exp_enc = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(2, 3, &error, &exp_enc));
  absl::Cleanup c_exp_enc(
      [=] { xls_value_free(exp_enc); });  // encode(0b1000) = 3. ceil(log2(4))=2
  xls_value* exp_dec = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(16, 16, &error, &exp_dec));
  absl::Cleanup c_exp_dec([=] {
    xls_value_free(exp_dec);
  });  // decode(bits[4]:4) = 16 (0b10000). default width 2^4=16
  xls_value* exp_dec_w = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 16, &error, &exp_dec_w));
  absl::Cleanup c_exp_dec_w([=] {
    xls_value_free(exp_dec_w);
  });  // decode(bits[4]:4, width=8) = 16 (0b10000)
  xls_value* exp_id = nullptr;
  ASSERT_TRUE(xls_value_make_ubits(8, 55, &error, &exp_id));
  absl::Cleanup c_exp_id([=] { xls_value_free(exp_id); });  // identity(55) = 55

  xls_value* expected_elts[] = {exp_sel, exp_clz,   exp_ctz, exp_enc,
                                exp_dec, exp_dec_w, exp_id};
  xls_value* expected_result = xls_value_make_tuple(7, expected_elts);
  absl::Cleanup free_expected_result([=] { xls_value_free(expected_result); });

  // Compare results
  char* actual_str = nullptr;
  char* expected_str = nullptr;
  ASSERT_TRUE(xls_value_to_string(actual_result, &actual_str));
  absl::Cleanup free_actual_str(
      [=] { xls_c_str_free(actual_str); });  // Ensure free
  ASSERT_TRUE(xls_value_to_string(expected_result, &expected_str));
  absl::Cleanup free_expected_str(
      [=] { xls_c_str_free(expected_str); });  // Ensure free
  EXPECT_TRUE(xls_value_eq(actual_result, expected_result))
      << "Actual: " << actual_str          // Use directly now
      << "\\nExpected: " << expected_str;  // Use directly now
}

TEST(XlsCApiTest, FnBuilderTokenOps) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* token_type = xls_package_get_token_type(package);

  xls_function_builder* fn_builder =
      xls_function_builder_create("token_ops", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  xls_bvalue* tok1 =
      xls_function_builder_add_parameter(fn_builder, "tok1", token_type);
  bvalues_to_free.push_back(tok1);
  xls_bvalue* tok2 =
      xls_function_builder_add_parameter(fn_builder, "tok2", token_type);
  bvalues_to_free.push_back(tok2);

  xls_bvalue* deps[] = {tok1, tok2};
  xls_bvalue* after_all_op =
      xls_builder_base_add_after_all(fn_builder_base, deps, 2, "after_all_op");
  bvalues_to_free.push_back(after_all_op);

  xls_function* function = nullptr;
  {
    char* error = nullptr;
    ASSERT_TRUE(xls_function_builder_build_with_return_value(
        fn_builder, after_all_op, &error, &function))
        << "error: " << error;
    ASSERT_NE(function, nullptr);
  }

  char* package_str = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &package_str));
  absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
  const std::string_view kWant = R"(package my_package

fn token_ops(tok1: token id=1, tok2: token id=2) -> token {
  ret after_all_op: token = after_all(tok1, tok2, id=3)
}
)";
  EXPECT_EQ(std::string_view{package_str}, kWant);
}

TEST(XlsCApiTest, FnBuilderGetTypeAndLastValue) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  xls_type* u32 = xls_package_get_bits_type(package, 32);

  xls_function_builder* fn_builder = xls_function_builder_create(
      "get_type_last_val", package, /*should_verify=*/true);
  absl::Cleanup free_fn_builder([=] { xls_function_builder_free(fn_builder); });

  xls_builder_base* fn_builder_base =
      xls_function_builder_as_builder_base(fn_builder);

  std::vector<xls_bvalue*> bvalues_to_free;
  absl::Cleanup free_bvalues([&] {
    for (xls_bvalue* b : bvalues_to_free) {
      xls_bvalue_free(b);
    }
  });

  xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u32);
  bvalues_to_free.push_back(x);

  xls_bvalue* y = xls_builder_base_add_add(fn_builder_base, x, x, "y");
  bvalues_to_free.push_back(y);  // Add y to cleanup list

  // Test GetLastValue
  xls_bvalue* last_val = nullptr;
  char* error = nullptr;
  ASSERT_TRUE(
      xls_builder_base_get_last_value(fn_builder_base, &error, &last_val))
      << "error: " << error;
  absl::Cleanup free_last_val([=] { xls_bvalue_free(last_val); });
  ASSERT_NE(last_val, nullptr);
  // Note: Cannot directly compare BValue pointers reliably. The IR string check
  // implicitly verifies GetLastValue returned the correct BValue `y`.

  // Test GetType
  xls_type* last_val_type =
      xls_builder_base_get_type(fn_builder_base, last_val);
  ASSERT_NE(last_val_type, nullptr);
  EXPECT_EQ(last_val_type, u32);  // Check if the type pointer matches u32

  // Test GetType on an earlier value
  xls_type* x_type = xls_builder_base_get_type(fn_builder_base, x);
  ASSERT_NE(x_type, nullptr);
  EXPECT_EQ(x_type, u32);  // Check if the type pointer matches u32

  xls_function* function = nullptr;
  ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, last_val,
                                                           &error, &function))
      << "error: " << error;
  ASSERT_NE(function, nullptr);

  char* package_str = nullptr;
  ASSERT_TRUE(xls_package_to_string(package, &package_str));
  absl::Cleanup free_package_str([=] { xls_c_str_free(package_str); });
  const std::string_view kWant = R"(package my_package

fn get_type_last_val(x: bits[32] id=1) -> bits[32] {
  ret y: bits[32] = add(x, x, id=2)
}
)";
  EXPECT_EQ(std::string_view{package_str}, kWant);

  char* param_name = nullptr;
  ASSERT_TRUE(
      xls_function_get_param_name(function, /*index=*/0, &error, &param_name));
  absl::Cleanup free_param_name([param_name] { xls_c_str_free(param_name); });
  EXPECT_EQ(std::string_view(param_name), "x");

  // Out-of-bounds param name.
  char* bogus_param_name = nullptr;
  ASSERT_FALSE(xls_function_get_param_name(function, /*index=*/1, &error,
                                           &bogus_param_name));
  EXPECT_THAT(std::string_view{error}, HasSubstr("out of range"));
  xls_c_str_free(error);
  error = nullptr;
}

TEST(XlsCApiTest, TypeGetFlatBitCount) {
  xls_package* package = xls_package_create("my_package");
  absl::Cleanup free_package([=] { xls_package_free(package); });

  // Simple bits type
  xls_type* u32_type = xls_package_get_bits_type(package, 32);
  EXPECT_EQ(xls_type_get_flat_bit_count(u32_type), 32);

  // Token type
  xls_type* token_type = xls_package_get_token_type(package);
  EXPECT_EQ(xls_type_get_flat_bit_count(token_type), 0);

  // Tuple type
  xls_type* u8_type = xls_package_get_bits_type(package, 8);
  xls_type* u16_type = xls_package_get_bits_type(package, 16);
  xls_type* tuple_members[] = {u8_type, u16_type};
  xls_type* tuple_type = xls_package_get_tuple_type(package, tuple_members, 2);
  EXPECT_EQ(xls_type_get_flat_bit_count(tuple_type), 24);  // 8 + 16

  // Array type
  xls_type* u4_type = xls_package_get_bits_type(package, 4);
  xls_type* array_type = xls_package_get_array_type(package, u4_type, 3);
  EXPECT_EQ(xls_type_get_flat_bit_count(array_type), 12);  // 4 * 3

  // Nested tuple and array
  // ((bits[2], bits[3]), bits[1][5])
  xls_type* u2_type = xls_package_get_bits_type(package, 2);
  xls_type* u3_type = xls_package_get_bits_type(package, 3);
  xls_type* inner_tuple_members[] = {u2_type, u3_type};
  xls_type* inner_tuple_type =
      xls_package_get_tuple_type(package, inner_tuple_members, 2);  // 2 + 3 = 5

  xls_type* u1_type = xls_package_get_bits_type(package, 1);
  xls_type* inner_array_type =
      xls_package_get_array_type(package, u1_type, 5);  // 1 * 5 = 5

  xls_type* outer_tuple_members[] = {inner_tuple_type, inner_array_type};
  xls_type* nested_type =
      xls_package_get_tuple_type(package, outer_tuple_members, 2);
  EXPECT_EQ(xls_type_get_flat_bit_count(nested_type), 10);  // 5 + 5
}

TEST(XlsCApiTest, BitsRopeCreateFree) {
  xls_bits_rope* rope = xls_create_bits_rope(10);
  ASSERT_NE(rope, nullptr);
  xls_bits_rope_free(rope);
}

TEST(XlsCApiTest, BitsRopePushBack) {
  char* error_out = nullptr;
  xls_bits_rope* rope = xls_create_bits_rope(10);
  ASSERT_NE(rope, nullptr);
  absl::Cleanup free_rope([rope] { xls_bits_rope_free(rope); });

  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(3, 0b101, &error_out, &bits));
  absl::Cleanup free_bits([bits] { xls_bits_free(bits); });

  xls_bits_rope_append_bits(rope, bits);
  ASSERT_EQ(error_out, nullptr);
}

TEST(XlsCApiTest, BitsRopeBuild) {
  char* error_out = nullptr;
  xls_bits_rope* rope = xls_create_bits_rope(3);
  ASSERT_NE(rope, nullptr);
  absl::Cleanup free_rope([rope] { xls_bits_rope_free(rope); });

  xls_bits* bits = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(3, 0b101, &error_out, &bits));
  absl::Cleanup free_bits([bits] { xls_bits_free(bits); });

  xls_bits_rope_append_bits(rope, bits);
  ASSERT_EQ(error_out, nullptr);

  xls_bits* result = xls_bits_rope_get_bits(rope);
  ASSERT_NE(result, nullptr);
  absl::Cleanup free_result([result] { xls_bits_free(result); });

  char* result_str = xls_bits_to_debug_string(result);
  absl::Cleanup free_result_str([result_str] { xls_c_str_free(result_str); });
  EXPECT_EQ(std::string(result_str), "0b101");
}

TEST(XlsCApiTest, BitsRopePushMultipleAndBuild) {
  char* error_out = nullptr;
  xls_bits_rope* rope = xls_create_bits_rope(5);
  ASSERT_NE(rope, nullptr);
  absl::Cleanup free_rope([rope] { xls_bits_rope_free(rope); });

  xls_bits* bits1 = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(3, 0b101, &error_out, &bits1));
  absl::Cleanup free_bits1([bits1] { xls_bits_free(bits1); });

  xls_bits* bits2 = nullptr;
  ASSERT_TRUE(xls_bits_make_ubits(2, 0b10, &error_out, &bits2));
  absl::Cleanup free_bits2([bits2] { xls_bits_free(bits2); });

  xls_bits_rope_append_bits(rope, bits1);
  ASSERT_EQ(error_out, nullptr);
  xls_bits_rope_append_bits(rope, bits2);
  ASSERT_EQ(error_out, nullptr);

  xls_bits* result = xls_bits_rope_get_bits(rope);
  ASSERT_NE(result, nullptr);
  absl::Cleanup free_result([result] { xls_bits_free(result); });

  char* result_str = xls_bits_to_debug_string(result);
  absl::Cleanup free_result_str([result_str] { xls_c_str_free(result_str); });
  EXPECT_EQ(std::string(result_str), "0b10101");
}

TEST(XlsCApiTest, FnBuilderPartialProductOps) {
  struct TestCase {
    std::string_view op_name;
    std::function<xls_bvalue*(xls_builder_base*, xls_bvalue*, xls_bvalue*,
                              const char*)>
        add_op;
  };
  const std::vector<TestCase> kCases = {
      {"umulp", xls_builder_base_add_umulp},
      {"smulp", xls_builder_base_add_smulp},
  };

  for (const auto& tc : kCases) {
    xls_package* package = xls_package_create("my_package");
    absl::Cleanup free_package([=] { xls_package_free(package); });

    xls_type* u8 = xls_package_get_bits_type(package, 8);
    xls_function_builder* fn_builder =
        xls_function_builder_create("pp", package, /*should_verify=*/true);
    absl::Cleanup free_fn_builder(
        [=] { xls_function_builder_free(fn_builder); });
    xls_builder_base* base = xls_function_builder_as_builder_base(fn_builder);

    xls_bvalue* x = xls_function_builder_add_parameter(fn_builder, "x", u8);
    absl::Cleanup free_x([=] { xls_bvalue_free(x); });
    xls_bvalue* y = xls_function_builder_add_parameter(fn_builder, "y", u8);
    absl::Cleanup free_y([=] { xls_bvalue_free(y); });

    xls_bvalue* result = tc.add_op(base, x, y, "result");
    absl::Cleanup free_result([=] { xls_bvalue_free(result); });

    xls_function* function = nullptr;
    char* error = nullptr;
    ASSERT_TRUE(xls_function_builder_build_with_return_value(fn_builder, result,
                                                             &error, &function))
        << error;

    // Check that the IR contains the operation.
    char* pkg_str = nullptr;
    ASSERT_TRUE(xls_package_to_string(package, &pkg_str));
    absl::Cleanup free_pkg_str([=] { xls_c_str_free(pkg_str); });
    std::string_view text(pkg_str);
    EXPECT_THAT(text, HasSubstr(absl::StrFormat(" = %s(", tc.op_name)));
  }
}

TEST(XlsCApiTest, FunctionToZ3Smtlib) {
  const std::string kPackage = R"(package p

top fn add(x: bits[32], y: bits[32]) -> bits[32] {
  ret result: bits[32] = add(x, y)
}
)";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(kPackage.c_str(), "p.ir", &error, &package))
      << "xls_parse_ir_package error: " << error;
  absl::Cleanup free_package([package] { xls_package_free(package); });

  xls_function* function = nullptr;
  ASSERT_TRUE(xls_package_get_function(package, "add", &error, &function));

  char* smtlib = nullptr;
  ASSERT_TRUE(xls_function_to_z3_smtlib(function, &error, &smtlib))
      << "xls_function_to_z3_smtlib error: " << error;
  absl::Cleanup free_smtlib([smtlib] { xls_c_str_free(smtlib); });

  EXPECT_EQ(
      std::string_view{smtlib},
      R"((declare-fun add () (Array (_ BitVec 32) (_ BitVec 32) (_ BitVec 32)))
(assert (= add (lambda ((x (_ BitVec 32)) (y (_ BitVec 32))) (bvadd x y))))
)");
}

// Tests that we can determine whether a DSLX function is parametric via the
// C API.
TEST(XlsCApiTest, DslxFunctionIsParametric) {
  const std::string_view kProgram = R"(
fn non_parametric(x: u32) -> u32 { x }

fn parametric_fn<N: u32>(x: bits[N]) -> bits[N] { x }
)";
  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  bool ok =
      xls_dslx_parse_and_typecheck(kProgram.data(), "test_module.x",
                                   "test_module", import_data, &error, &tm);
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });
  ASSERT_TRUE(ok) << "parse-and-typecheck error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  int64_t member_count = xls_dslx_module_get_member_count(module);
  ASSERT_EQ(member_count, 2);

  // First function: non-parametric.
  xls_dslx_module_member* member0 = xls_dslx_module_get_member(module, 0);
  xls_dslx_function* fn0 = xls_dslx_module_member_get_function(member0);
  ASSERT_NE(fn0, nullptr);
  EXPECT_FALSE(xls_dslx_function_is_parametric(fn0));

  // Second function: parametric.
  xls_dslx_module_member* member1 = xls_dslx_module_get_member(module, 1);
  xls_dslx_function* fn1 = xls_dslx_module_member_get_function(member1);
  ASSERT_NE(fn1, nullptr);
  EXPECT_TRUE(xls_dslx_function_is_parametric(fn1));
}

// Tests that QuickCheck module members can be accessed and their properties
// inspected via the C API.
TEST(XlsCApiTest, DslxQuickCheckIntrospection) {
  // A simple property test with an explicit test_count.
  const std::string_view kProgram = R"(
#[quickcheck(test_count=123)]
fn prop(x: u8) -> bool {
  x == x
})";

  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [&] { xls_dslx_import_data_free(import_data); });

  char* error = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.data(), "<test>", "top",
                                         import_data, &error, &tm);
  ASSERT_TRUE(ok) << "error: " << error;
  absl::Cleanup free_tm([&] { xls_dslx_typechecked_module_free(tm); });

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  ASSERT_NE(module, nullptr);

  int64_t member_count = xls_dslx_module_get_member_count(module);
  ASSERT_EQ(member_count, 1);  // Only the QuickCheck member is present.

  xls_dslx_module_member* member = xls_dslx_module_get_member(module, 0);
  ASSERT_NE(member, nullptr);

  // Retrieve the QuickCheck node.
  xls_dslx_quickcheck* qc = xls_dslx_module_member_get_quickcheck(member);
  ASSERT_NE(qc, nullptr);
  EXPECT_EQ(xls_dslx_module_member_from_quickcheck(qc), member);

  // Inspect the associated function.
  xls_dslx_function* fn = xls_dslx_quickcheck_get_function(qc);
  EXPECT_NE(fn, nullptr);

  // Inspect the test-cases specifier.
  EXPECT_FALSE(xls_dslx_quickcheck_is_exhaustive(qc));
  int64_t count = 0;
  ASSERT_TRUE(xls_dslx_quickcheck_get_count(qc, &count));
  EXPECT_EQ(count, 123);
}

TEST(XlsCApiTest, FunctionRequiresImplicitToken) {
  const std::string kProgram =
      R"(// Function that requires implicit token due to fail! macro.
fn need_token() {
  fail!("boom", ())
}

// Function that does not require implicit token.
fn no_token(x: u32) -> u32 {
  x
})";
  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.c_str(), "test.x", "test",
                                         import_data, &error, &tm);
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });
  ASSERT_TRUE(ok) << "error: " << (error == nullptr ? "<none>" : error);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);

  int64_t member_count = xls_dslx_module_get_member_count(module);
  EXPECT_EQ(member_count, 2);

  // Function that requires implicit token.
  xls_dslx_module_member* member0 = xls_dslx_module_get_member(module, 0);
  xls_dslx_function* need_token_fn =
      xls_dslx_module_member_get_function(member0);
  ASSERT_NE(need_token_fn, nullptr);
  bool requires_implicit_token = false;
  ASSERT_TRUE(xls_dslx_type_info_get_requires_implicit_token(
      type_info, need_token_fn, &error, &requires_implicit_token));
  EXPECT_TRUE(requires_implicit_token);
  EXPECT_EQ(error, nullptr);

  // Function that does not require implicit token.
  xls_dslx_module_member* member1 = xls_dslx_module_get_member(module, 1);
  xls_dslx_function* no_token_fn = xls_dslx_module_member_get_function(member1);
  ASSERT_NE(no_token_fn, nullptr);
  requires_implicit_token = false;
  ASSERT_TRUE(xls_dslx_type_info_get_requires_implicit_token(
      type_info, no_token_fn, &error, &requires_implicit_token));
  EXPECT_FALSE(requires_implicit_token);
  EXPECT_EQ(error, nullptr);
}

TEST(XlsCApiTest, DslxInvocationCalleeDataIntrospection) {
  const std::string kProgram = R"(
fn id<N: u32>(x: bits[N]) -> bits[N] { x }

fn caller<N: u32>(x: bits[N]) -> bits[N] {
  let _ = id(x);
  id(x)
}

fn main() -> u32 {
  caller(u32:42)
})";

  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [=] { xls_dslx_import_data_free(import_data); });

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  bool ok = xls_dslx_parse_and_typecheck(kProgram.c_str(), "test.x", "test",
                                         import_data, &error, &tm);
  absl::Cleanup free_tm([=] { xls_dslx_typechecked_module_free(tm); });
  ASSERT_TRUE(ok) << "error: " << (error == nullptr ? "<none>" : error);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  xls_dslx_type_info* type_info = xls_dslx_typechecked_module_get_type_info(tm);
  ASSERT_NE(module, nullptr);
  ASSERT_NE(type_info, nullptr);

  xls_dslx_function* id_fn = nullptr;
  xls_dslx_function* caller_fn = nullptr;
  int64_t member_count = xls_dslx_module_get_member_count(module);
  for (int64_t i = 0; i < member_count; ++i) {
    xls_dslx_module_member* member = xls_dslx_module_get_member(module, i);
    if (member == nullptr) {
      continue;
    }
    xls_dslx_function* fn = xls_dslx_module_member_get_function(member);
    if (fn == nullptr) {
      continue;
    }
    char* name = xls_dslx_function_get_identifier(fn);
    ASSERT_NE(name, nullptr);
    absl::Cleanup free_name([name] { xls_c_str_free(name); });
    if (std::string_view{name} == "id") {
      id_fn = fn;
    } else if (std::string_view{name} == "caller") {
      caller_fn = fn;
    }
  }

  ASSERT_NE(id_fn, nullptr);
  ASSERT_NE(caller_fn, nullptr);

  xls_dslx_invocation_callee_data_array* unique_array =
      xls_dslx_type_info_get_unique_invocation_callee_data(type_info, id_fn);
  ASSERT_NE(unique_array, nullptr);
  absl::Cleanup free_unique_array([unique_array] {
    xls_dslx_invocation_callee_data_array_free(unique_array);
  });

  int64_t unique_count =
      xls_dslx_invocation_callee_data_array_get_count(unique_array);
  ASSERT_EQ(unique_count, 1);

  xls_dslx_invocation_callee_data* callee_data_unique =
      xls_dslx_invocation_callee_data_array_get(unique_array, 0);
  ASSERT_NE(callee_data_unique, nullptr);

  const xls_dslx_parametric_env* callee_env =
      xls_dslx_invocation_callee_data_get_callee_bindings(callee_data_unique);
  ASSERT_NE(callee_env, nullptr);
  EXPECT_EQ(xls_dslx_parametric_env_get_binding_count(callee_env), 1);
  const char* callee_identifier =
      xls_dslx_parametric_env_get_binding_identifier(callee_env, 0);
  ASSERT_NE(callee_identifier, nullptr);
  EXPECT_STREQ(callee_identifier, "N");
  xls_dslx_interp_value* callee_value =
      xls_dslx_parametric_env_get_binding_value(callee_env, 0);
  ASSERT_NE(callee_value, nullptr);
  char* callee_value_string = xls_dslx_interp_value_to_string(callee_value);
  ASSERT_NE(callee_value_string, nullptr);
  absl::Cleanup free_callee_value_string(
      [callee_value_string] { xls_c_str_free(callee_value_string); });
  EXPECT_EQ(std::string_view{callee_value_string}, "u32:32");

  const xls_dslx_parametric_env* caller_env =
      xls_dslx_invocation_callee_data_get_caller_bindings(callee_data_unique);
  ASSERT_NE(caller_env, nullptr);
  EXPECT_EQ(xls_dslx_parametric_env_get_binding_count(caller_env), 1);
  const char* caller_identifier =
      xls_dslx_parametric_env_get_binding_identifier(caller_env, 0);
  ASSERT_NE(caller_identifier, nullptr);
  EXPECT_STREQ(caller_identifier, "N");

  xls_dslx_type_info* derived_type_info =
      xls_dslx_invocation_callee_data_get_derived_type_info(callee_data_unique);
  ASSERT_NE(derived_type_info, nullptr);

  xls_dslx_invocation* invocation =
      xls_dslx_invocation_callee_data_get_invocation(callee_data_unique);
  ASSERT_NE(invocation, nullptr);

  xls_dslx_invocation_data* invocation_data =
      xls_dslx_type_info_get_root_invocation_data(type_info, invocation);
  ASSERT_NE(invocation_data, nullptr);

  EXPECT_EQ(xls_dslx_invocation_data_get_callee(invocation_data), id_fn);
  EXPECT_EQ(xls_dslx_invocation_data_get_caller(invocation_data), caller_fn);
  EXPECT_EQ(xls_dslx_invocation_data_get_invocation(invocation_data),
            invocation);

  xls_dslx_invocation_callee_data_array* all_array =
      xls_dslx_type_info_get_all_invocation_callee_data(type_info, id_fn);
  ASSERT_NE(all_array, nullptr);
  absl::Cleanup free_all_array(
      [all_array] { xls_dslx_invocation_callee_data_array_free(all_array); });
  int64_t all_count =
      xls_dslx_invocation_callee_data_array_get_count(all_array);
  ASSERT_EQ(all_count, 2);
  xls_dslx_invocation_callee_data* callee_data_all_0 =
      xls_dslx_invocation_callee_data_array_get(all_array, 0);
  ASSERT_NE(callee_data_all_0, nullptr);
  xls_dslx_invocation_callee_data* callee_data_all_1 =
      xls_dslx_invocation_callee_data_array_get(all_array, 1);
  ASSERT_NE(callee_data_all_1, nullptr);
  xls_dslx_invocation* invocation0 =
      xls_dslx_invocation_callee_data_get_invocation(callee_data_all_0);
  xls_dslx_invocation* invocation1 =
      xls_dslx_invocation_callee_data_get_invocation(callee_data_all_1);
  ASSERT_NE(invocation0, nullptr);
  ASSERT_NE(invocation1, nullptr);
  EXPECT_NE(invocation0, invocation1);
}

TEST(XlsCApiTest, DslxFunctionParamIntrospection) {
  const char kProgram[] = R"(enum MyE : u3 { A = u3:0, B = u3:1 }
fn top(x: u32, y: MyE) -> u32 { x }
)";
  const char* additional_search_paths[] = {};
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      std::string{xls::kDefaultDslxStdlibPath}.c_str(), additional_search_paths,
      0);
  ASSERT_NE(import_data, nullptr);

  xls_dslx_typechecked_module* tm = nullptr;
  char* error = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kProgram, "m.x", "m", import_data,
                                           &error, &tm))
      << (error ? error : "");
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(tm, nullptr);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  int64_t members = xls_dslx_module_get_member_count(module);

  xls_dslx_function* fn = nullptr;
  for (int64_t i = 0; i < members; ++i) {
    xls_dslx_module_member* mm = xls_dslx_module_get_member(module, i);
    fn = xls_dslx_module_member_get_function(mm);
    if (fn != nullptr) {
      break;
    }
  }
  ASSERT_NE(fn, nullptr);

  EXPECT_EQ(xls_dslx_function_get_param_count(fn), 2);

  xls_dslx_param* p0 = xls_dslx_function_get_param(fn, 0);
  xls_dslx_param* p1 = xls_dslx_function_get_param(fn, 1);
  ASSERT_NE(p0, nullptr);
  ASSERT_NE(p1, nullptr);

  char* p0_name = xls_dslx_param_get_name(p0);
  char* p1_name = xls_dslx_param_get_name(p1);
  ASSERT_NE(p0_name, nullptr);
  ASSERT_NE(p1_name, nullptr);
  EXPECT_STREQ(p0_name, "x");
  EXPECT_STREQ(p1_name, "y");
  xls_c_str_free(p0_name);
  xls_c_str_free(p1_name);

  EXPECT_NE(xls_dslx_param_get_type_annotation(p0), nullptr);
  EXPECT_NE(xls_dslx_param_get_type_annotation(p1), nullptr);

  xls_dslx_typechecked_module_free(tm);
  xls_dslx_import_data_free(import_data);
}

TEST(XlsCApiTest, DslxStringLiteralAttribute) {
  const char* kDslx = R"DSLX(
#[dslx_format_disable("fmt-off")]
fn fmt_fn(x: u32) -> u32 { x }
)DSLX";
  const char* additional_search_paths[] = {};
  std::string dslx_stdlib_path = std::string(xls::kDefaultDslxStdlibPath);
  xls_dslx_import_data* import_data = xls_dslx_import_data_create(
      dslx_stdlib_path.c_str(), additional_search_paths, 0);
  ASSERT_NE(import_data, nullptr);
  absl::Cleanup free_import_data(
      [&]() { xls_dslx_import_data_free(import_data); });
  char* error = nullptr;
  xls_dslx_typechecked_module* tm = nullptr;
  ASSERT_TRUE(xls_dslx_parse_and_typecheck(kDslx, "attr_test.x", "attr_test",
                                           import_data, &error, &tm))
      << (error ? error : "");
  absl::Cleanup free_tm([&]() { xls_dslx_typechecked_module_free(tm); });
  xls_c_str_free(error);

  xls_dslx_module* module = xls_dslx_typechecked_module_get_module(tm);
  auto find_function = [&](std::string_view target) -> xls_dslx_function* {
    int64_t member_count = xls_dslx_module_get_member_count(module);
    for (int64_t i = 0; i < member_count; ++i) {
      xls_dslx_module_member* member = xls_dslx_module_get_member(module, i);
      xls_dslx_function* fn = xls_dslx_module_member_get_function(member);
      if (fn) {
        char* id = xls_dslx_function_get_identifier(fn);
        absl::Cleanup free_id([&]() { xls_c_str_free(id); });
        if (std::string_view(id) == target) {
          return fn;
        }
      }
    }
    return nullptr;
  };

  xls_dslx_function* fmt_fn = find_function("fmt_fn");
  ASSERT_NE(fmt_fn, nullptr);

  ASSERT_EQ(xls_dslx_function_get_attribute_count(fmt_fn), 1);
  xls_dslx_attribute* fmt_attr = xls_dslx_function_get_attribute(fmt_fn, 0);
  EXPECT_EQ(xls_dslx_attribute_get_kind(fmt_attr),
            xls_dslx_attribute_kind_dslx_format_disable);
  ASSERT_EQ(xls_dslx_attribute_get_argument_count(fmt_attr), 1);
  EXPECT_EQ(xls_dslx_attribute_get_argument_kind(fmt_attr, 0),
            xls_dslx_attribute_argument_kind_string_literal);
  char* fmt_arg = xls_dslx_attribute_get_string_literal_argument(fmt_attr, 0);
  absl::Cleanup free_fmt_arg([&]() { xls_c_str_free(fmt_arg); });
  EXPECT_EQ(std::string(fmt_arg), "fmt-off");
}

TEST(XlsCApiTest, IrAnalysisKnownBitsAndIntervalsByNodeId) {
  const std::string_view kIr = R"(package p
top fn f() -> bits[8] {
  ret lit: bits[8] = literal(value=42, id=1)
})";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(std::string(kIr).c_str(), "test.ir", &error,
                                   &package))
      << "xls_parse_ir_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([&] { xls_package_free(package); });

  xls_ir_analysis* analysis = nullptr;
  ASSERT_TRUE(xls_ir_analysis_create_from_package(package, &error, &analysis))
      << "xls_ir_analysis_create_from_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(analysis, nullptr);
  absl::Cleanup free_analysis([&] { xls_ir_analysis_free(analysis); });

  xls_bits* known_mask = nullptr;
  xls_bits* known_value = nullptr;
  ASSERT_TRUE(xls_ir_analysis_get_known_bits_for_node_id(
      analysis, /*node_id=*/1, &error, &known_mask, &known_value))
      << "xls_ir_analysis_get_known_bits_for_node_id error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(known_mask, nullptr);
  ASSERT_NE(known_value, nullptr);
  absl::Cleanup free_known_bits([&] {
    xls_bits_free(known_mask);
    xls_bits_free(known_value);
  });

  char* known_mask_s = nullptr;
  char* known_value_s = nullptr;
  ASSERT_TRUE(xls_bits_to_string(known_mask, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error,
                                 &known_mask_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(known_value, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error,
                                 &known_value_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_known_bits_strs([&] {
    xls_c_str_free(known_mask_s);
    xls_c_str_free(known_value_s);
  });

  EXPECT_EQ(std::string_view(known_mask_s), "0xff [8 bits]");
  EXPECT_EQ(std::string_view(known_value_s), "0x2a [8 bits]");

  xls_interval_set* intervals = nullptr;
  ASSERT_TRUE(xls_ir_analysis_get_intervals_for_node_id(analysis, /*node_id=*/1,
                                                        &error, &intervals))
      << "xls_ir_analysis_get_intervals_for_node_id error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(intervals, nullptr);
  absl::Cleanup free_intervals([&] { xls_interval_set_free(intervals); });

  EXPECT_EQ(xls_interval_set_get_interval_count(intervals), 1);

  xls_bits* lo = nullptr;
  xls_bits* hi = nullptr;
  ASSERT_TRUE(xls_interval_set_get_interval_bounds(intervals, /*i=*/0, &error,
                                                   &lo, &hi))
      << "xls_interval_set_get_interval_bounds error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(lo, nullptr);
  ASSERT_NE(hi, nullptr);
  absl::Cleanup free_bounds([&] {
    xls_bits_free(lo);
    xls_bits_free(hi);
  });

  char* lo_s = nullptr;
  char* hi_s = nullptr;
  ASSERT_TRUE(xls_bits_to_string(lo, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &lo_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(hi, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &hi_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_bounds_strs([&] {
    xls_c_str_free(lo_s);
    xls_c_str_free(hi_s);
  });

  EXPECT_EQ(std::string_view(lo_s), "0x2a [8 bits]");
  EXPECT_EQ(std::string_view(hi_s), "0x2a [8 bits]");
}

TEST(XlsCApiTest, IrAnalysisFullIntervalByNodeId) {
  const std::string_view kIr = R"(package p
top fn f(x: bits[8] id=1) -> bits[8] {
  ret y: bits[8] = identity(x, id=2)
})";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(std::string(kIr).c_str(), "test.ir", &error,
                                   &package))
      << "xls_parse_ir_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([&] { xls_package_free(package); });

  xls_ir_analysis* analysis = nullptr;
  ASSERT_TRUE(xls_ir_analysis_create_from_package(package, &error, &analysis))
      << "xls_ir_analysis_create_from_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(analysis, nullptr);
  absl::Cleanup free_analysis([&] { xls_ir_analysis_free(analysis); });

  xls_bits* known_mask = nullptr;
  xls_bits* known_value = nullptr;
  ASSERT_TRUE(xls_ir_analysis_get_known_bits_for_node_id(
      analysis, /*node_id=*/2, &error, &known_mask, &known_value))
      << "xls_ir_analysis_get_known_bits_for_node_id error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(known_mask, nullptr);
  ASSERT_NE(known_value, nullptr);
  absl::Cleanup free_known_bits([&] {
    xls_bits_free(known_mask);
    xls_bits_free(known_value);
  });

  char* known_mask_s = nullptr;
  char* known_value_s = nullptr;
  ASSERT_TRUE(xls_bits_to_string(known_mask, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error,
                                 &known_mask_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(known_value, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error,
                                 &known_value_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_known_strs([&] {
    xls_c_str_free(known_mask_s);
    xls_c_str_free(known_value_s);
  });

  EXPECT_EQ(std::string_view(known_mask_s), "0x0 [8 bits]");
  EXPECT_EQ(std::string_view(known_value_s), "0x0 [8 bits]");

  xls_interval_set* intervals = nullptr;
  ASSERT_TRUE(xls_ir_analysis_get_intervals_for_node_id(analysis, /*node_id=*/2,
                                                        &error, &intervals))
      << "xls_ir_analysis_get_intervals_for_node_id error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(intervals, nullptr);
  absl::Cleanup free_intervals([&] { xls_interval_set_free(intervals); });

  EXPECT_EQ(xls_interval_set_get_interval_count(intervals), 1);

  xls_bits* lo = nullptr;
  xls_bits* hi = nullptr;
  ASSERT_TRUE(xls_interval_set_get_interval_bounds(intervals, /*i=*/0, &error,
                                                   &lo, &hi))
      << "xls_interval_set_get_interval_bounds error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(lo, nullptr);
  ASSERT_NE(hi, nullptr);
  absl::Cleanup free_bounds([&] {
    xls_bits_free(lo);
    xls_bits_free(hi);
  });

  char* lo_s = nullptr;
  char* hi_s = nullptr;
  ASSERT_TRUE(xls_bits_to_string(lo, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &lo_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(hi, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &hi_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_bounds_strs([&] {
    xls_c_str_free(lo_s);
    xls_c_str_free(hi_s);
  });

  EXPECT_EQ(std::string_view(lo_s), "0x0 [8 bits]");
  EXPECT_EQ(std::string_view(hi_s), "0xff [8 bits]");
}

TEST(XlsCApiTest, IrAnalysisMultiIntervalByNodeId) {
  const std::string_view kIr = R"(package p
top fn f(s: bits[1] id=1) -> bits[8] {
  zero: bits[8] = literal(value=0, id=2)
  two: bits[8] = literal(value=2, id=3)
  ret result: bits[8] = sel(s, cases=[zero, two], id=4)
})";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(std::string(kIr).c_str(), "test.ir", &error,
                                   &package))
      << "xls_parse_ir_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([&] { xls_package_free(package); });

  xls_ir_analysis* analysis = nullptr;
  ASSERT_TRUE(xls_ir_analysis_create_from_package(package, &error, &analysis))
      << "xls_ir_analysis_create_from_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(analysis, nullptr);
  absl::Cleanup free_analysis([&] { xls_ir_analysis_free(analysis); });

  xls_bits* known_mask = nullptr;
  xls_bits* known_value = nullptr;
  ASSERT_TRUE(xls_ir_analysis_get_known_bits_for_node_id(
      analysis, /*node_id=*/4, &error, &known_mask, &known_value))
      << "xls_ir_analysis_get_known_bits_for_node_id error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(known_mask, nullptr);
  ASSERT_NE(known_value, nullptr);
  absl::Cleanup free_known_bits([&] {
    xls_bits_free(known_mask);
    xls_bits_free(known_value);
  });

  char* known_mask_s = nullptr;
  char* known_value_s = nullptr;
  ASSERT_TRUE(xls_bits_to_string(known_mask, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error,
                                 &known_mask_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(known_value, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error,
                                 &known_value_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_known_strs([&] {
    xls_c_str_free(known_mask_s);
    xls_c_str_free(known_value_s);
  });

  // Possible values are {0, 2}, so all bits are known to be 0 except bit 1.
  EXPECT_EQ(std::string_view(known_mask_s), "0xfd [8 bits]");
  EXPECT_EQ(std::string_view(known_value_s), "0x0 [8 bits]");

  xls_interval_set* intervals = nullptr;
  ASSERT_TRUE(xls_ir_analysis_get_intervals_for_node_id(analysis, /*node_id=*/4,
                                                        &error, &intervals))
      << "xls_ir_analysis_get_intervals_for_node_id error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(intervals, nullptr);
  absl::Cleanup free_intervals([&] { xls_interval_set_free(intervals); });

  EXPECT_EQ(xls_interval_set_get_interval_count(intervals), 2);

  xls_bits* lo0 = nullptr;
  xls_bits* hi0 = nullptr;
  ASSERT_TRUE(xls_interval_set_get_interval_bounds(intervals, /*i=*/0, &error,
                                                   &lo0, &hi0))
      << "xls_interval_set_get_interval_bounds error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(lo0, nullptr);
  ASSERT_NE(hi0, nullptr);
  absl::Cleanup free_bounds0([&] {
    xls_bits_free(lo0);
    xls_bits_free(hi0);
  });

  xls_bits* lo1 = nullptr;
  xls_bits* hi1 = nullptr;
  ASSERT_TRUE(xls_interval_set_get_interval_bounds(intervals, /*i=*/1, &error,
                                                   &lo1, &hi1))
      << "xls_interval_set_get_interval_bounds error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(lo1, nullptr);
  ASSERT_NE(hi1, nullptr);
  absl::Cleanup free_bounds1([&] {
    xls_bits_free(lo1);
    xls_bits_free(hi1);
  });

  char* lo0_s = nullptr;
  char* hi0_s = nullptr;
  char* lo1_s = nullptr;
  char* hi1_s = nullptr;
  ASSERT_TRUE(xls_bits_to_string(lo0, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &lo0_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(hi0, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &hi0_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(lo1, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &lo1_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_TRUE(xls_bits_to_string(hi1, xls_format_preference_hex,
                                 /*include_bit_count=*/true, &error, &hi1_s))
      << "xls_bits_to_string error: " << error;
  ASSERT_EQ(error, nullptr);
  absl::Cleanup free_bounds_strs([&] {
    xls_c_str_free(lo0_s);
    xls_c_str_free(hi0_s);
    xls_c_str_free(lo1_s);
    xls_c_str_free(hi1_s);
  });

  EXPECT_EQ(std::string_view(lo0_s), "0x0 [8 bits]");
  EXPECT_EQ(std::string_view(hi0_s), "0x0 [8 bits]");
  EXPECT_EQ(std::string_view(lo1_s), "0x2 [8 bits]");
  EXPECT_EQ(std::string_view(hi1_s), "0x2 [8 bits]");
}

TEST(XlsCApiTest, IrAnalysisBddPredicateQueriesByNodeId) {
  const std::string_view kIr = R"(package p
top fn f(x: bits[8] id=1) -> bits[1] {
  zero: bits[8] = literal(value=0, id=2)
  one: bits[8] = literal(value=1, id=3)
  two: bits[8] = literal(value=2, id=4)
  x_eq_0: bits[1] = eq(x, zero, id=5)
  x_ne_0: bits[1] = not(x_eq_0, id=6)
  x_eq_1: bits[1] = eq(x, one, id=7)
  x_lt_2: bits[1] = ult(x, two, id=8)
  exclusive_eqs: bits[2] = concat(x_eq_0, x_eq_1, id=9)
  exhaustive_pair: bits[2] = concat(x_eq_0, x_ne_0, id=10)
  ret result: bits[1] = identity(x_lt_2, id=11)
})";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(std::string(kIr).c_str(), "test.ir", &error,
                                   &package))
      << "xls_parse_ir_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([&] { xls_package_free(package); });

  xls_ir_analysis* analysis = nullptr;
  ASSERT_TRUE(xls_ir_analysis_create_from_package(package, &error, &analysis))
      << "xls_ir_analysis_create_from_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(analysis, nullptr);
  absl::Cleanup free_analysis([&] { xls_ir_analysis_free(analysis); });

  bool result = false;
  ASSERT_TRUE(xls_ir_analysis_at_most_one_bit_true(analysis, /*node_id=*/9,
                                                   &error, &result))
      << "xls_ir_analysis_at_most_one_bit_true error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_TRUE(result);

  ASSERT_TRUE(xls_ir_analysis_at_least_one_bit_true(analysis, /*node_id=*/9,
                                                    &error, &result))
      << "xls_ir_analysis_at_least_one_bit_true error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_FALSE(result);

  ASSERT_TRUE(xls_ir_analysis_at_least_one_bit_true(analysis, /*node_id=*/10,
                                                    &error, &result))
      << "xls_ir_analysis_at_least_one_bit_true error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_TRUE(result);

  ASSERT_TRUE(xls_ir_analysis_exactly_one_bit_true(analysis, /*node_id=*/10,
                                                   &error, &result))
      << "xls_ir_analysis_exactly_one_bit_true error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_TRUE(result);

  ASSERT_TRUE(xls_ir_analysis_exactly_one_bit_true(analysis, /*node_id=*/9,
                                                   &error, &result))
      << "xls_ir_analysis_exactly_one_bit_true error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_FALSE(result);

  ASSERT_TRUE(xls_ir_analysis_known_not_equals(
      analysis, /*lhs_node_id=*/10, /*lhs_bit_index=*/1, /*rhs_node_id=*/10,
      /*rhs_bit_index=*/0, &error, &result))
      << "xls_ir_analysis_known_not_equals error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_TRUE(result);

  ASSERT_TRUE(xls_ir_analysis_known_not_equals(
      analysis, /*lhs_node_id=*/9, /*lhs_bit_index=*/1, /*rhs_node_id=*/9,
      /*rhs_bit_index=*/0, &error, &result))
      << "xls_ir_analysis_known_not_equals error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_FALSE(result);

  ASSERT_TRUE(xls_ir_analysis_implies(analysis, /*lhs_node_id=*/9,
                                      /*lhs_bit_index=*/1, /*rhs_node_id=*/8,
                                      /*rhs_bit_index=*/0, &error, &result))
      << "xls_ir_analysis_implies error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_TRUE(result);

  ASSERT_TRUE(xls_ir_analysis_implies(analysis, /*lhs_node_id=*/8,
                                      /*lhs_bit_index=*/0, /*rhs_node_id=*/9,
                                      /*rhs_bit_index=*/1, &error, &result))
      << "xls_ir_analysis_implies error: " << error;
  ASSERT_EQ(error, nullptr);
  EXPECT_FALSE(result);
}

TEST(XlsCApiTest, IrAnalysisOptionsEnableContextSensitiveRange) {
  const std::string_view kIr = R"(package p
top fn f(x: bits[4] id=1) -> bits[4] {
  k: bits[4] = literal(value=2, id=2)
  p: bits[1] = sgt(x, k, id=3)
  ret y: bits[4] = sel(p, cases=[k, x], id=4)
})";

  char* error = nullptr;
  xls_package* package = nullptr;
  ASSERT_TRUE(xls_parse_ir_package(std::string(kIr).c_str(), "test.ir", &error,
                                   &package))
      << "xls_parse_ir_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(package, nullptr);
  absl::Cleanup free_package([&] { xls_package_free(package); });

  // Default analysis (fast).
  xls_ir_analysis* default_analysis = nullptr;
  ASSERT_TRUE(
      xls_ir_analysis_create_from_package(package, &error, &default_analysis))
      << "xls_ir_analysis_create_from_package error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(default_analysis, nullptr);
  absl::Cleanup free_default_analysis(
      [&] { xls_ir_analysis_free(default_analysis); });

  // Context-sensitive analysis.
  xls_ir_analysis* context_analysis = nullptr;
  xls_ir_analysis_options options;
  options.level = xls_ir_analysis_level_range_with_context;
  ASSERT_TRUE(xls_ir_analysis_create_from_package_with_options(
      package, &options, &error, &context_analysis))
      << "xls_ir_analysis_create_from_package_with_options error: " << error;
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(context_analysis, nullptr);
  absl::Cleanup free_context_analysis(
      [&] { xls_ir_analysis_free(context_analysis); });

  // Node id 4 is the clamp select: sel(sgt(x, 2), cases=[2, x]).
  uint64_t default_lo = 0;
  uint64_t default_hi = 0;
  {
    xls_interval_set* intervals = nullptr;
    ASSERT_TRUE(xls_ir_analysis_get_intervals_for_node_id(
        default_analysis, /*node_id=*/4, &error, &intervals))
        << "xls_ir_analysis_get_intervals_for_node_id error: " << error;
    ASSERT_EQ(error, nullptr);
    ASSERT_NE(intervals, nullptr);
    absl::Cleanup free_intervals([&] { xls_interval_set_free(intervals); });

    ASSERT_EQ(xls_interval_set_get_interval_count(intervals), 1);

    xls_bits* lo = nullptr;
    xls_bits* hi = nullptr;
    ASSERT_TRUE(xls_interval_set_get_interval_bounds(intervals, /*i=*/0, &error,
                                                     &lo, &hi))
        << "xls_interval_set_get_interval_bounds error: " << error;
    ASSERT_EQ(error, nullptr);
    ASSERT_NE(lo, nullptr);
    ASSERT_NE(hi, nullptr);
    absl::Cleanup free_bounds([&] {
      xls_bits_free(lo);
      xls_bits_free(hi);
    });

    ASSERT_TRUE(xls_bits_to_uint64(lo, &error, &default_lo))
        << "xls_bits_to_uint64(lo) error: " << error;
    ASSERT_EQ(error, nullptr);
    ASSERT_TRUE(xls_bits_to_uint64(hi, &error, &default_hi))
        << "xls_bits_to_uint64(hi) error: " << error;
    ASSERT_EQ(error, nullptr);
  }

  uint64_t context_lo = 0;
  uint64_t context_hi = 0;
  {
    xls_interval_set* intervals = nullptr;
    ASSERT_TRUE(xls_ir_analysis_get_intervals_for_node_id(
        context_analysis, /*node_id=*/4, &error, &intervals))
        << "xls_ir_analysis_get_intervals_for_node_id error: " << error;
    ASSERT_EQ(error, nullptr);
    ASSERT_NE(intervals, nullptr);
    absl::Cleanup free_intervals([&] { xls_interval_set_free(intervals); });

    ASSERT_EQ(xls_interval_set_get_interval_count(intervals), 1);

    xls_bits* lo = nullptr;
    xls_bits* hi = nullptr;
    ASSERT_TRUE(xls_interval_set_get_interval_bounds(intervals, /*i=*/0, &error,
                                                     &lo, &hi))
        << "xls_interval_set_get_interval_bounds error: " << error;
    ASSERT_EQ(error, nullptr);
    ASSERT_NE(lo, nullptr);
    ASSERT_NE(hi, nullptr);
    absl::Cleanup free_bounds([&] {
      xls_bits_free(lo);
      xls_bits_free(hi);
    });

    ASSERT_TRUE(xls_bits_to_uint64(lo, &error, &context_lo))
        << "xls_bits_to_uint64(lo) error: " << error;
    ASSERT_EQ(error, nullptr);
    ASSERT_TRUE(xls_bits_to_uint64(hi, &error, &context_hi))
        << "xls_bits_to_uint64(hi) error: " << error;
    ASSERT_EQ(error, nullptr);
  }

  // The clamp implies the result is always >= 2, and always <= 7.
  EXPECT_EQ(context_lo, 2);
  EXPECT_EQ(context_hi, 7);

  // Default analysis is expected to be weaker (at least on the lower bound).
  EXPECT_LT(default_lo, 2);
  EXPECT_GE(default_hi, context_hi);
}

}  // namespace
