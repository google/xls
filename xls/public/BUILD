# Copyright 2021 The XLS Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Public (exported) XLS APIs.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("//xls/public:xls_public_macros.oss.bzl", "libxls_dylib_binary", "py_test_c_api_symbols")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//xls:xls_public"],
    features = [
        "layering_check",
        "parse_headers",
    ],
    licenses = ["notice"],  # Apache 2.0
)

cc_library(
    name = "runtime_dslx_actions",
    srcs = ["runtime_dslx_actions.cc"],
    hdrs = ["runtime_dslx_actions.h"],
    deps = [
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/dslx:create_import_data",
        "//xls/dslx:default_dslx_stdlib_path",
        "//xls/dslx:extract_module_name",
        "//xls/dslx:import_data",
        "//xls/dslx:mangle",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:virtualizable_file_system",
        "//xls/dslx:warning_collector",
        "//xls/dslx:warning_kind",
        "//xls/dslx/frontend:ast",
        "//xls/dslx/frontend:pos",
        "//xls/dslx/ir_convert:convert_options",
        "//xls/dslx/ir_convert:ir_converter",
        "//xls/tools:proto_to_dslx",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "runtime_ir_opt_actions",
    srcs = ["runtime_ir_opt_actions.cc"],
    hdrs = ["runtime_ir_opt_actions.h"],
    deps = [
        "//xls/passes:optimization_pass",
        "//xls/tools:opt",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_library(
    name = "runtime_codegen_actions",
    srcs = ["runtime_codegen_actions.cc"],
    hdrs = ["runtime_codegen_actions.h"],
    deps = [
        ":ir",
        "//xls/codegen:codegen_result",
        "//xls/codegen_v_1_5:passes",
        "//xls/common/status:status_macros",
        "//xls/ir",
        "//xls/scheduling:scheduling_result",
        "//xls/tools:codegen",
        "//xls/tools:codegen_flags_cc_proto",
        "//xls/tools:scheduling_options_flags_cc_proto",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_library(
    name = "runtime_build_actions",
    hdrs = ["runtime_build_actions.h"],
    deprecation = "Use the runtime_{ir_opt,dslx,codegen}_actions targets instead.",
    deps = [
        ":runtime_codegen_actions",
        ":runtime_dslx_actions",
        ":runtime_ir_opt_actions",
    ],
)

cc_test(
    name = "runtime_build_actions_test",
    srcs = ["runtime_build_actions_test.cc"],
    deps = [
        ":runtime_build_actions",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:default_dslx_stdlib_path",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "function_builder",
    hdrs = ["function_builder.h"],
    deps = [
        "//xls/ir:function_builder",
        "//xls/ir:source_location",
    ],
)

cc_library(
    name = "status_macros",
    hdrs = ["status_macros.h"],
    deps = [
        "//xls/common/status:status_macros",
    ],
)

cc_library(
    name = "status_matchers",
    testonly = True,
    hdrs = ["status_matchers.h"],
    deps = [
        "//xls/common/status:matchers",
    ],
)

cc_library(
    name = "value",
    hdrs = ["value.h"],
    deps = [
        "//xls/ir:bits",
        "//xls/ir:bits_ops",
        "//xls/ir:value",
        "//xls/ir:value_view",
    ],
)

cc_library(
    name = "xls_gunit_main",
    testonly = True,
    deps = [
        "//xls/common:xls_gunit_main",
    ],
)

py_binary(
    name = "verify_checksum",
    srcs = ["verify_checksum.py"],
    deps = [
        "//xls/common:runfiles",
        "@abseil-py//absl:app",
    ],
)

cc_library(
    name = "ir",
    srcs = ["ir.cc"],
    hdrs = ["ir.h"],
    deps = [
        "//xls/ir",
        "//xls/ir:events",
    ],
)

cc_library(
    name = "vast",
    hdrs = ["vast.h"],
    deps = [
        "//xls/codegen/vast",  # buildcleaner: keep
    ],
)

cc_library(
    name = "ir_parser",
    srcs = ["ir_parser.cc"],
    hdrs = ["ir_parser.h"],
    deps = [
        ":ir",
        "//xls/ir",
        "//xls/ir:ir_parser",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_library(
    name = "c_api_impl_helpers",
    srcs = ["c_api_impl_helpers.cc"],
    hdrs = ["c_api_impl_helpers.h"],
    deps = [
        ":c_api_format_preference",
        "//xls/ir:format_preference",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "c_api_format_preference",
    hdrs = ["c_api_format_preference.h"],
)

cc_library(
    name = "c_api_vast",
    srcs = ["c_api_vast.cc"],
    hdrs = ["c_api_vast.h"],
    deps = [
        ":c_api_format_preference",
        ":c_api_impl_helpers",
        "//xls/codegen/vast",
        "//xls/ir:bits",
        "//xls/ir:format_preference",
        "//xls/ir:source_location",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "c_api_dslx",
    srcs = ["c_api_dslx.cc"],
    hdrs = ["c_api_dslx.h"],
    deps = [
        ":c_api_impl_helpers",
        "//xls/common:attribute_data",
        "//xls/common:visitor",
        "//xls/common/status:status_macros",
        "//xls/dslx:create_import_data",
        "//xls/dslx:import_data",
        "//xls/dslx:interp_value",
        "//xls/dslx:interp_value_from_string",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:replace_invocations",
        "//xls/dslx:virtualizable_file_system",
        "//xls/dslx:warning_kind",
        "//xls/dslx/frontend:ast",
        "//xls/dslx/frontend:ast_cloner",
        "//xls/dslx/frontend:ast_node",
        "//xls/dslx/frontend:function_specializer",
        "//xls/dslx/frontend:module",
        "//xls/dslx/ir_convert:convert_options",
        "//xls/dslx/ir_convert:ir_converter",
        "//xls/dslx/type_system:parametric_env",
        "//xls/dslx/type_system:type",
        "//xls/dslx/type_system:type_info",
        "//xls/dslx/type_system:unwrap_meta_type",
        "//xls/ir:bits",
        "//xls/ir:value",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/hash",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional_ref",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_library(
    name = "c_api_ir_analysis",
    srcs = ["c_api_ir_analysis.cc"],
    hdrs = ["c_api_ir_analysis.h"],
    deps = [
        ":c_api_impl_helpers",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:interval",
        "//xls/ir:interval_set",
        "//xls/ir:ternary",
        "//xls/ir:type",
        "//xls/passes:bdd_query_engine",
        "//xls/passes:bit_count_query_engine",
        "//xls/passes:context_sensitive_range_query_engine",
        "//xls/passes:partial_info_query_engine",
        "//xls/passes:proc_state_range_query_engine",
        "//xls/passes:query_engine",
        "//xls/passes:union_query_engine",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "c_api_ir_builder",
    srcs = ["c_api_ir_builder.cc"],
    hdrs = ["c_api_ir_builder.h"],
    deps = [
        ":c_api_impl_helpers",
        "//xls/ir",
        "//xls/ir:function_builder",
        "//xls/ir:op",
        "//xls/ir:source_location",
        "//xls/ir:value",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "c_api",
    srcs = ["c_api.cc"],
    hdrs = ["c_api.h"],
    deps = [
        ":c_api_dslx",
        ":c_api_format_preference",
        ":c_api_impl_helpers",
        ":c_api_ir_analysis",
        ":c_api_ir_builder",
        ":c_api_vast",
        ":runtime_codegen_actions",
        ":runtime_dslx_actions",
        ":runtime_ir_opt_actions",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/dslx:mangle",
        "//xls/dslx/type_system:parametric_env",
        "//xls/interpreter:channel_queue",
        "//xls/interpreter:interpreter_proc_runtime",
        "//xls/interpreter:ir_interpreter",
        "//xls/interpreter:serial_proc_runtime",
        "//xls/ir",
        "//xls/ir:bit_push_buffer",
        "//xls/ir:bits",
        "//xls/ir:bits_ops",
        "//xls/ir:channel",
        "//xls/ir:evaluator_result_cc_proto",
        "//xls/ir:events",
        "//xls/ir:foreign_function_data_cc_proto",
        "//xls/ir:format_preference",
        "//xls/ir:ir_parser",
        "//xls/ir:proc_elaboration",
        "//xls/ir:type",
        "//xls/ir:value",
        "//xls/ir:verifier",
        "//xls/jit:aot_entrypoint",
        "//xls/jit:aot_entrypoint_cc_proto",
        "//xls/jit:function_base_jit",
        "//xls/jit:function_jit",
        "//xls/jit:jit_callbacks",
        "//xls/jit:jit_proc_runtime",
        "//xls/jit:jit_runtime",
        "//xls/jit:llvm_type_converter",
        "//xls/solvers:z3_ir_translator",
        "//xls/tools:codegen_flags_cc_proto",
        "//xls/tools:scheduling_options_flags_cc_proto",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@llvm-project//llvm:ir_headers",
    ],
)

cc_library(
    name = "passes_and_estimators",
    tags = ["keep_dep"],
    deps = [
        "//xls/codegen_v_1_5:passes",
        "//xls/estimators",
        "//xls/passes",
    ],
)

cc_test(
    name = "c_api_test",
    srcs = ["c_api_test.cc"],
    deps = [
        ":c_api",
        ":c_api_dslx",
        ":c_api_format_preference",
        ":c_api_ir_analysis",
        ":c_api_ir_builder",
        ":passes_and_estimators",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:temp_directory",
        "//xls/common/logging:log_lines",
        "//xls/common/status:matchers",
        "//xls/dslx:default_dslx_stdlib_path",
        "//xls/jit:aot_entrypoint_cc_proto",
        "@abseil-cpp//absl/cleanup",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/strings:str_format",
        "@googletest//:gtest",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:OrcShared",
        "@llvm-project//llvm:Support",
    ],
)

cc_test(
    name = "c_api_vast_test",
    srcs = ["c_api_vast_test.cc"],
    deps = [
        ":c_api",
        ":c_api_format_preference",
        ":c_api_vast",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/cleanup",
        "@googletest//:gtest",
    ],
)

# This allows export of all symbols that start with `xls_`
filegroup(
    name = "exported_symbols_map",
    srcs = ["exported_symbols.map"],
)

# We have to note that all these symbols, though unused, should be
# included/exposed in the resulting artifact's symbol set.
genrule(
    name = "generate_linker_params",
    srcs = ["c_api_symbols.txt"],
    outs = ["dso_linker_params.txt"],
    cmd = "sed 's|^|-Wl,-u,|' $(location c_api_symbols.txt) > $@",
)

# As above, but with leading underscores for OS X.
genrule(
    name = "generate_linker_params_underscores",
    srcs = ["c_api_symbols.txt"],
    outs = ["dso_linker_params_underscores.txt"],
    cmd = "sed 's|^|-Wl,-u,_|' $(location c_api_symbols.txt) > $@",
)

cc_binary(
    name = "libxls_min.so",
    additional_linker_inputs = [
        ":exported_symbols_map",
        ":generate_linker_params",
    ],
    linkopts = [
        "-Wl,--version-script=$(location :exported_symbols_map)",
        "@$(location :generate_linker_params)",
    ],
    linkshared = True,
    # We're not using any headers provided by c_api, and is not alwayslink,
    # so make sure a build_cleaner does not accidentally remove the library
    # we want to wrap.
    deps = [
        ":c_api",  # build_cleaner: keep
    ],
)

cc_binary(
    name = "libxls.so",
    additional_linker_inputs = [
        ":exported_symbols_map",
        ":generate_linker_params",
    ],
    linkopts = [
        "-Wl,--version-script=$(location :exported_symbols_map)",
        "@$(location :generate_linker_params)",
    ],
    linkshared = True,
    # We're not using any headers provided by c_api, and is not alwayslink,
    # so make sure a build_cleaner does not accidentally remove the library
    # we want to wrap.
    deps = [
        ":c_api",  # build_cleaner: keep
        ":passes_and_estimators",  # build_cleaner: keep
    ],
)

cc_library(
    name = "verilog_fuzz_domain",
    testonly = True,
    hdrs = ["verilog_fuzz_domain.h"],
    deps = [
        "//xls/fuzzer/verilog_fuzzer:verilog_fuzz_domain",
    ],
)

libxls_dylib_binary()

py_test_c_api_symbols()
