# Copyright 2023 The XLS Authors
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

# Front-end types and routines for e.g. parsing/scanning/AST.

load("@protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@protobuf//bazel:proto_library.bzl", "proto_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//xls:xls_internal"],
    features = [
        "layering_check",
        "parse_headers",
    ],
    licenses = ["notice"],  # Apache 2.0
)

cc_library(
    name = "ast_cloner",
    srcs = ["ast_cloner.cc"],
    hdrs = ["ast_cloner.h"],
    deps = [
        ":ast",
        ":ast_utils",
        ":module",
        ":pos",
        ":proc",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/ir:format_strings",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_library(
    name = "function_specializer",
    srcs = ["function_specializer.cc"],
    hdrs = ["function_specializer.h"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":module",
        ":pos",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:interp_value",
        "//xls/dslx/type_system:parametric_env",
        "//xls/ir:bits",
        "//xls/ir:bits_ops",
        "//xls/ir:format_preference",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "function_specializer_test",
    srcs = ["function_specializer_test.cc"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":function_specializer",
        ":pos",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:create_import_data",
        "//xls/dslx:import_data",
        "//xls/dslx:interp_value",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:replace_invocations",
        "//xls/dslx/type_system:parametric_env",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "ast_cloner_test",
    srcs = ["ast_cloner_test.cc"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":ast_node",
        ":ast_utils",
        ":module",
        ":pos",
        ":tabulate_utils",
        "//xls/common:attribute_data",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:command_line_utils",
        "//xls/dslx:create_import_data",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:virtualizable_file_system",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "semantics_analysis_test",
    srcs = ["semantics_analysis_test.cc"],
    deps = [
        ":ast",
        ":module",
        ":semantics_analysis",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:create_import_data",
        "//xls/dslx:import_data",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:warning_collector",
        "//xls/dslx:warning_kind",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "token_parser",
    srcs = ["token_parser.cc"],
    hdrs = ["token_parser.h"],
    deps = [
        ":bindings",
        ":pos",
        ":scanner",
        ":token",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:die_if_null",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "parser",
    srcs = ["parser.cc"],
    hdrs = ["parser.h"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":ast_node",
        ":ast_utils",
        ":bindings",
        ":builtins_metadata",
        ":module",
        ":pos",
        ":proc",
        ":scanner",
        ":tabulate_utils",
        ":token",
        ":token_parser",
        "//xls/common:attribute_data",
        "//xls/common:strong_int",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:channel_direction",
        "//xls/ir:channel",
        "//xls/ir:code_template",
        "//xls/ir:foreign_function",
        "//xls/ir:foreign_function_data_cc_proto",
        "//xls/ir:format_preference",
        "//xls/ir:format_strings",
        "//xls/ir:name_uniquer",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/cleanup",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/functional:bind_front",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_test(
    name = "parser_test",
    srcs = ["parser_test.cc"],
    data = ["builtin_stubs.x"],
    deps = [
        ":ast",
        ":bindings",
        ":builtin_stubs_utils",
        ":builtins_metadata",
        ":module",
        ":parser",
        ":pos",
        ":scanner",
        ":tabulate_utils",
        "//xls/common:attribute_data",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/dslx:command_line_utils",
        "//xls/dslx:error_test_utils",
        "//xls/dslx:virtualizable_file_system",
        "//xls/ir:channel",
        "//xls/ir:format_preference",
        "//xls/ir:format_strings",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

# Note: ast_utils layers on top of the AST implementation.
cc_library(
    name = "ast_utils",
    srcs = ["ast_utils.cc"],
    hdrs = ["ast_utils.h"],
    deps = [
        ":ast",
        ":ast_node_visitor_with_default",
        ":builtins_metadata",
        ":module",
        ":pos",
        ":proc",
        ":token_utils",
        "//xls/common:attribute_data",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:interp_value",
        "//xls/ir:bits",
        "//xls/ir:format_preference",
        "//xls/ir:number_parser",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_test(
    name = "ast_utils_test",
    srcs = ["ast_utils_test.cc"],
    deps = [
        ":ast",
        ":ast_utils",
        ":module",
        ":parser",
        ":pos",
        ":scanner",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:parse_and_typecheck",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/log",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "tabulate_utils",
    srcs = ["tabulate_utils.cc"],
    hdrs = ["tabulate_utils.h"],
    deps = [
        ":ast",
        "//xls/common:attribute_data",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "tabulate_utils_test",
    srcs = ["tabulate_utils_test.cc"],
    deps = [
        ":ast",
        ":module",
        ":pos",
        ":tabulate_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:parse_and_typecheck",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "token_utils",
    srcs = [
        "scanner_keywords.inc",
        "token_utils.cc",
    ],
    hdrs = ["token_utils.h"],
    deps = [
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "token_utils_test",
    srcs = ["token_utils_test.cc"],
    deps = [
        ":token_utils",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "token",
    srcs = ["token.cc"],
    hdrs = [
        "scanner_keywords.inc",
        "token.h",
    ],
    deps = [
        ":pos",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "token_test",
    srcs = ["token_test.cc"],
    deps = [
        ":pos",
        ":token",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "scanner",
    srcs = ["scanner.cc"],
    hdrs = ["scanner.h"],
    deps = [
        ":comment_data",
        ":pos",
        ":token",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest_prod",
    ],
)

cc_test(
    name = "scanner_test",
    srcs = ["scanner_test.cc"],
    deps = [
        ":comment_data",
        ":pos",
        ":scanner",
        ":token",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:error_test_utils",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "bindings",
    srcs = ["bindings.cc"],
    hdrs = ["bindings.h"],
    deps = [
        ":ast",
        ":pos",
        "//xls/common:visitor",
        "//xls/common/status:status_macros",
        "//xls/dslx:status_payload_cc_proto",
        "//xls/dslx:status_payload_utils",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:variant",
        "@re2",
    ],
)

cc_test(
    name = "bindings_test",
    srcs = ["bindings_test.cc"],
    deps = [
        ":ast",
        ":bindings",
        ":pos",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "builtins_metadata",
    srcs = ["builtins_metadata.cc"],
    hdrs = ["builtins_metadata.h"],
    deps = [
        ":ast",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
    ],
)

cc_library(
    name = "pos",
    srcs = ["pos.cc"],
    hdrs = ["pos.h"],
    deps = [
        ":pos_cc_proto",
        "//xls/common:strong_int",
        "//xls/dslx/type_system:type_info_cc_proto",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@re2",
    ],
)

proto_library(
    name = "pos_proto",
    srcs = ["pos.proto"],
)

cc_proto_library(
    name = "pos_cc_proto",
    deps = [":pos_proto"],
)

cc_test(
    name = "pos_test",
    srcs = ["pos_test.cc"],
    deps = [
        ":pos",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "ast_builtin_types",
    hdrs = ["ast_builtin_types.inc"],
)

cc_library(
    name = "ast_node",
    srcs = ["ast_node.cc"],
    hdrs = ["ast_node.h"],
    deps = [
        ":pos",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "aggregate_construction",
    srcs = ["aggregate_construction.cc"],
    hdrs = ["aggregate_construction.h"],
    deps = [
        ":ast",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "ast",
    srcs = ["ast.cc"],
    hdrs = ["ast.h"],
    deps = [
        ":ast_builtin_types",
        ":ast_node",
        ":pos",
        ":token_utils",
        "//xls/common:attribute_data",
        "//xls/common:indent",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:channel_direction",
        "//xls/ir:bits",
        "//xls/ir:bits_ops",
        "//xls/ir:channel",
        "//xls/ir:foreign_function_data_cc_proto",
        "//xls/ir:format_preference",
        "//xls/ir:format_strings",
        "//xls/ir:number_parser",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_library(
    name = "ast_node_visitor_with_default",
    hdrs = ["ast_node_visitor_with_default.h"],
    deps = [
        ":ast",
        ":ast_node",
        ":module",
        ":proc",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "proc",
    srcs = ["proc.cc"],
    hdrs = ["proc.h"],
    deps = [
        ":ast",
        ":ast_node",
        ":pos",
        "//xls/common:indent",
        "//xls/ir:channel",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "module",
    srcs = ["module.cc"],
    hdrs = ["module.h"],
    deps = [
        ":ast",
        ":pos",
        ":proc",
        "//xls/common:attribute_data",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_library(
    name = "ast_test_utils",
    testonly = True,
    srcs = ["ast_test_utils.cc"],
    hdrs = ["ast_test_utils.h"],
    deps = [
        ":ast",
        ":module",
        ":pos",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "ast_test",
    srcs = ["ast_test.cc"],
    deps = [
        ":ast",
        ":ast_test_utils",
        ":module",
        ":pos",
        "//xls/common:attribute_data",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "comment_data",
    hdrs = ["comment_data.h"],
    deps = [
        ":pos",
    ],
)

cc_test(
    name = "scanned_token_to_string_fuzz_test",
    srcs = ["scanned_token_to_string_fuzz_test.cc"],
    tags = ["componentid:1408685"],
    deps = [
        ":bindings",
        ":pos",
        ":scanner",
        ":token",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:ret_check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "proc_id",
    srcs = ["proc_id.cc"],
    hdrs = ["proc_id.h"],
    deps = [
        ":ast",
        ":proc",
        "//xls/common:visitor",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "proc_test_utils",
    testonly = True,
    srcs = ["proc_test_utils.cc"],
    hdrs = ["proc_test_utils.h"],
    deps = [
        ":ast",
        ":bindings",
        ":module",
        ":parser",
        ":pos",
        ":proc",
        ":scanner",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "proc_id_test",
    srcs = ["proc_id_test.cc"],
    deps = [
        ":ast",
        ":module",
        ":pos",
        ":proc",
        ":proc_id",
        ":proc_test_utils",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "zip_ast",
    srcs = ["zip_ast.cc"],
    hdrs = ["zip_ast.h"],
    deps = [
        ":ast",
        ":ast_node_visitor_with_default",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/functional:any_invocable",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "zip_ast_test",
    srcs = ["zip_ast_test.cc"],
    deps = [
        ":ast",
        ":ast_node_visitor_with_default",
        ":module",
        ":parser",
        ":pos",
        ":scanner",
        ":zip_ast",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "builtin_stubs_utils",
    srcs = ["builtin_stubs_utils.cc"],
    hdrs = [
        "builtin_stubs.h",
        "builtin_stubs_utils.h",
    ],
    deps = [
        ":ast",
        ":module",
        ":parser",
        ":pos",
        ":scanner",
        "//xls/dslx:channel_direction",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_library(
    name = "lambda_rewriter",
    srcs = ["lambda_rewriter.cc"],
    hdrs = ["lambda_rewriter.h"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":ast_node",
        ":ast_node_visitor_with_default",
        ":ast_utils",
        ":module",
        ":pos",
        ":token",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:errors",
        "//xls/dslx:import_data",
        "//xls/dslx/type_system_v2:import_utils",
        "//xls/dslx/type_system_v2:type_annotation_utils",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "domain_struct_rewriter",
    srcs = ["domain_struct_rewriter.cc"],
    hdrs = ["domain_struct_rewriter.h"],
    deps = [
        ":ast",
        ":ast_node",
        ":ast_node_visitor_with_default",
        ":module",
        ":pos",
        "//xls/common:attribute_data",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:import_data",
        "//xls/dslx/type_system_v2:import_utils",
        "//xls/dslx/type_system_v2:type_annotation_utils",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_library(
    name = "semantics_analysis",
    srcs = ["semantics_analysis.cc"],
    hdrs = ["semantics_analysis.h"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":ast_node",
        ":ast_node_visitor_with_default",
        ":ast_utils",
        ":bindings",
        ":builtin_stubs_utils",
        ":domain_struct_rewriter",
        ":lambda_rewriter",
        ":module",
        ":pos",
        ":tabulate_utils",
        ":token_utils",
        "//xls/codegen/vast:verilog_keywords",
        "//xls/common:attribute_data",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:errors",
        "//xls/dslx:import_data",
        "//xls/dslx:import_routines",
        "//xls/dslx:warning_collector",
        "//xls/dslx:warning_kind",
        "//xls/dslx/type_system:deduce_utils",
        "//xls/dslx/type_system:type",
        "//xls/dslx/type_system_v2:import_utils",
        "//xls/dslx/type_system_v2:type_annotation_utils",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "test_function_transformer",
    srcs = ["test_function_transformer.cc"],
    hdrs = ["test_function_transformer.h"],
    deps = [
        ":ast",
        ":ast_cloner",
        ":ast_node_visitor_with_default",
        ":ast_utils",
        ":module",
        ":pos",
        ":type_to_type_annotation",
        "//xls/common:attribute_data",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:channel_direction",
        "//xls/dslx/type_system:type",
        "//xls/dslx/type_system:type_info",
        "//xls/ir:name_uniquer",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "test_function_transformer_test",
    srcs = ["test_function_transformer_test.cc"],
    deps = [
        ":ast",
        ":module",
        ":test_function_transformer",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/dslx:create_import_data",
        "//xls/dslx:import_data",
        "//xls/dslx:parse_and_typecheck",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "type_to_type_annotation",
    srcs = ["type_to_type_annotation.cc"],
    hdrs = ["type_to_type_annotation.h"],
    deps = [
        ":ast",
        ":module",
        ":pos",
        "//xls/common/status:status_macros",
        "//xls/dslx/type_system:type",
        "//xls/dslx/type_system:type_info",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional_ref",
    ],
)

cc_test(
    name = "domain_struct_rewriter_test",
    srcs = ["domain_struct_rewriter_test.cc"],
    deps = [
        ":ast",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx:create_import_data",
        "//xls/dslx:parse_and_typecheck",
        "@abseil-cpp//absl/base",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "type_to_type_annotation_test",
    srcs = ["type_to_type_annotation_test.cc"],
    deps = [
        ":ast",
        ":module",
        ":type_to_type_annotation",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:channel_direction",
        "//xls/dslx:create_import_data",
        "//xls/dslx:import_data",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx/type_system:type",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

genrule(
    name = "builtin_stubs_gen",
    srcs = ["builtin_stubs.x"],
    outs = ["builtin_stubs.h"],
    cmd = """(
      echo "#pragma once"
      echo "#include <string_view>"
      echo 'inline constexpr std::string_view kBuiltinStubs = R"stubs('
      cat $<
      echo ')stubs";'
    ) > $@""",
)
