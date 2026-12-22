# Copyright 2020 The XLS Authors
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

load("@protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@protobuf//bazel:proto_library.bzl", "proto_library")
load("@protobuf//bazel:py_proto_library.bzl", "py_proto_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//xls:xls_internal"],
    features = [
        "layering_check",
        "parse_headers",
    ],
    licenses = ["notice"],  # Apache 2.0
)

# Optional runtime/diagnostics alwayslink deps for tool binaries (omitted under
# wasm32).
cc_library(
    name = "empty_dep",
    visibility = ["//visibility:private"],
)

cc_library(
    name = "binary_stacktrace_deps",
    visibility = ["//visibility:private"],
)

cc_library(
    name = "binary_heap_profiler_deps",
    visibility = ["//visibility:private"],
)

alias(
    name = "binary_transport_deps",
    actual = ":empty_dep",
    visibility = ["//visibility:private"],
)

proto_library(
    name = "node_coverage_stats_proto",
    srcs = ["node_coverage_stats.proto"],
    visibility = ["//xls:xls_users"],
    deps = ["//xls/ir:xls_value_proto"],
)

py_proto_library(
    name = "node_coverage_stats_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":node_coverage_stats_proto"],
)

cc_proto_library(
    name = "node_coverage_stats_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":node_coverage_stats_proto"],
)

cc_binary(
    name = "lec_main",
    srcs = ["lec_main.cc"],
    data = [
        "//xls/dslx/ir_convert:ir_converter_main",
    ],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common:subprocess",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/ir",
        "//xls/ir:ir_parser",
        "//xls/ir:op",
        "//xls/ir:type",
        "//xls/netlist",
        "//xls/netlist:cell_library",
        "//xls/netlist:function_extractor",
        "//xls/netlist:lib_parser",
        "//xls/netlist:netlist_cc_proto",
        "//xls/netlist:netlist_parser",
        "//xls/scheduling:pipeline_schedule",
        "//xls/scheduling:pipeline_schedule_cc_proto",
        "//xls/solvers:z3_lec",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/synchronization",
        "@z3//:api",
    ],
)

cc_library(
    name = "proto_to_dslx",
    srcs = ["proto_to_dslx.cc"],
    hdrs = ["proto_to_dslx.h"],
    deps = [
        "//xls/common:math_util",
        "//xls/common/file:filesystem",
        "//xls/common/file:temp_directory",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx/frontend:ast",
        "//xls/dslx/frontend:ast_utils",
        "//xls/dslx/frontend:module",
        "//xls/dslx/frontend:pos",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@protobuf",
        "@protobuf//src/google/protobuf/compiler:importer",
    ],
)

cc_binary(
    name = "proto_to_dslx_main",
    srcs = ["proto_to_dslx_main.cc"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":proto_to_dslx",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/dslx/frontend:module",
        "//xls/dslx/frontend:pos",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "proto_to_dslx_test",
    srcs = ["proto_to_dslx_test.cc"],
    deps = [
        ":proto_to_dslx",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:temp_directory",
        "//xls/common/file:temp_file",
        "//xls/common/status:matchers",
        "//xls/dslx/frontend:module",
        "//xls/dslx/frontend:pos",
        "@googletest//:gtest",
        "@protobuf",
    ],
)

cc_binary(
    name = "eval_dslx_main",
    srcs = ["eval_dslx_main.cc"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:create_import_data",
        "//xls/dslx:default_dslx_stdlib_path",
        "//xls/dslx:import_data",
        "//xls/dslx:interp_value",
        "//xls/dslx:interp_value_utils",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:virtualizable_file_system",
        "//xls/dslx:warning_kind",
        "//xls/dslx/bytecode",
        "//xls/dslx/bytecode:bytecode_emitter",
        "//xls/dslx/bytecode:bytecode_interpreter",
        "//xls/dslx/frontend:ast",
        "//xls/dslx/type_system:type",
        "//xls/dslx/type_system:type_info",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_binary(
    name = "eval_ir_main",
    srcs = ["eval_ir_main.cc"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":node_coverage_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dslx:create_import_data",
        "//xls/dslx:default_dslx_stdlib_path",
        "//xls/dslx:import_data",
        "//xls/dslx:mangle",
        "//xls/dslx:parse_and_typecheck",
        "//xls/dslx:virtualizable_file_system",
        "//xls/dslx:warning_kind",
        "//xls/dslx/ir_convert:conversion_info",
        "//xls/dslx/ir_convert:ir_converter",
        "//xls/estimators",
        "//xls/interpreter:evaluator_options",
        "//xls/interpreter:ir_interpreter",
        "//xls/interpreter:observer",
        "//xls/interpreter:random_value",
        "//xls/interpreter:tracing_observer",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:evaluator_result_cc_proto",
        "//xls/ir:events",
        "//xls/ir:format_preference",
        "//xls/ir:ir_parser",
        "//xls/ir:type",
        "//xls/ir:value",
        "//xls/ir:value_utils",
        "//xls/jit:function_jit",
        "//xls/jit:jit_buffer",
        "//xls/jit:jit_evaluator_options",
        "//xls/jit:observer",
        "//xls/jit:type_buffer_metadata",
        "//xls/passes",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_pipeline",
        "//xls/passes:pass_base",
        "//xls/tests:testvector_cc_proto",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/random:bit_gen_ref",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional_ref",
        "@abseil-cpp//absl/types:span",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:IRReader",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:Target",
        "@llvm-project//llvm:UBAwareInterpreter",
        "@llvm-project//llvm:ir_headers",
        "@protobuf",
        "@riegeli//riegeli/base:initializer",
        "@riegeli//riegeli/bytes:fd_writer",
        "@riegeli//riegeli/records:record_writer",
        "@riegeli//riegeli/zstd:zstd_writer",
    ],
)

cc_library(
    name = "eval_utils",
    srcs = ["eval_utils.cc"],
    hdrs = ["eval_utils.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":proc_channel_values_cc_proto",
        "//xls/common:indent",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/ir:format_preference",
        "//xls/ir:ir_parser",
        "//xls/ir:value",
        "//xls/ir:xls_value_cc_proto",
        "//xls/tests:testvector_cc_proto",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@re2",
    ],
)

cc_test(
    name = "eval_utils_test",
    srcs = ["eval_utils_test.cc"],
    deps = [
        ":eval_utils",
        ":proc_channel_values_cc_proto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/ir:bits",
        "//xls/ir:value",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
        "@protobuf",
    ],
)

cc_library(
    name = "memory_models",
    srcs = ["memory_models.cc"],
    hdrs = ["memory_models.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/interpreter:channel_queue",
        "//xls/ir:ram_rewrite_cc_proto",
        "//xls/ir:type",
        "//xls/ir:value",
        "//xls/ir:value_utils",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "memory_models_test",
    srcs = ["memory_models_test.cc"],
    deps = [
        ":memory_models",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/interpreter:channel_queue",
        "//xls/interpreter:interpreter_proc_runtime",
        "//xls/interpreter:serial_proc_runtime",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:channel",
        "//xls/ir:channel_ops",
        "//xls/ir:function_builder",
        "//xls/ir:ir_test_base",
        "//xls/ir:ram_rewrite_cc_proto",
        "//xls/ir:type",
        "//xls/ir:value",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_binary(
    name = "eval_proc_main",
    srcs = ["eval_proc_main.cc"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":eval_utils",
        ":memory_models",
        ":node_coverage_utils",
        "//xls/codegen:module_signature_cc_proto",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dev_tools:tool_timeout",
        "//xls/interpreter:block_evaluator",
        "//xls/interpreter:channel_queue",
        "//xls/interpreter:evaluator_options",
        "//xls/interpreter:interpreter_proc_runtime",
        "//xls/interpreter:ir_interpreter",
        "//xls/interpreter:observer",
        "//xls/interpreter:random_value",
        "//xls/interpreter:serial_proc_runtime",
        "//xls/interpreter:tracing_observer",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:block_elaboration",
        "//xls/ir:channel",
        "//xls/ir:events",
        "//xls/ir:function_builder",
        "//xls/ir:ir_parser",
        "//xls/ir:proc_elaboration",
        "//xls/ir:ram_rewrite_cc_proto",
        "//xls/ir:register",
        "//xls/ir:value",
        "//xls/ir:value_utils",
        "//xls/jit:block_jit",
        "//xls/jit:jit_proc_runtime",
        "//xls/jit:jit_runtime",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/random:bit_gen_ref",
        "@abseil-cpp//absl/random:distributions",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/time",
        "@abseil-cpp//absl/types:span",
        "@riegeli//riegeli/base:initializer",
        "@riegeli//riegeli/bytes:fd_writer",
        "@riegeli//riegeli/records:record_writer",
        "@riegeli//riegeli/zstd:zstd_writer",
    ],
)

cc_library(
    name = "pass_pipeline_config",
    srcs = ["pass_pipeline_config.cc"],
    hdrs = ["pass_pipeline_config.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/common/status:status_macros",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_pipeline",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_pipeline_cc_proto",
        "//xls/passes:query_engine_checker",
        "//xls/passes:verifier_checker",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:optional_ref",
    ],
)

cc_test(
    name = "pass_pipeline_config_test",
    srcs = ["pass_pipeline_config_test.cc"],
    deps = [
        ":pass_pipeline_config",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/estimators/delay_model/models",  # build_cleaner: keep
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:function_builder",
        "//xls/ir:op",
        "//xls/passes",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_base",
        "//xls/passes:pass_pipeline_cc_proto",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "pass_pipeline_flags",
    srcs = ["pass_pipeline_flags.cc"],
    hdrs = ["pass_pipeline_flags.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":pass_pipeline_config",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_pipeline_cc_proto",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_test(
    name = "pass_pipeline_flags_test",
    srcs = ["pass_pipeline_flags_test.cc"],
    deps = [
        ":pass_pipeline_config",
        ":pass_pipeline_flags",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:temp_directory",
        "//xls/common/status:matchers",
        "//xls/passes",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "//xls/passes:pass_pipeline_cc_proto",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "opt",
    srcs = ["opt.cc"],
    hdrs = ["opt.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":opt_flags_cc_proto",
        ":opt_flags_handler_registry",
        ":pass_pipeline_config",
        ":scheduling_options_flags_cc_proto",
        "//xls/common/status:status_macros",
        "//xls/estimators/area_model:area_estimator",
        "//xls/estimators/area_model:area_estimators",
        "//xls/estimators/delay_model:delay_estimator",
        "//xls/estimators/delay_model:delay_estimators",
        "//xls/ir",
        "//xls/ir:ir_parser",
        "//xls/ir:ram_rewrite_cc_proto",
        "//xls/ir:verifier",
        "//xls/passes",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_base",
        "//xls/passes:pass_metrics_cc_proto",
        "//xls/passes:pass_pipeline_cc_proto",
        "//xls/scheduling:scheduling_options",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional_ref",
    ],
)

cc_test(
    name = "opt_test",
    srcs = ["opt_test.cc"],
    deps = [
        ":opt",
        ":opt_flags_cc_proto",
        ":scheduling_options_flags_cc_proto",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:function_builder",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_base",
        "//xls/scheduling:io_constraint",
        "//xls/scheduling:scheduling_options",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "area_model_flags",
    srcs = ["area_model_flags.cc"],
    hdrs = ["area_model_flags.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/estimators/area_model:area_estimator",
        "//xls/estimators/area_model:area_estimators",
        "//xls/estimators/area_model/models",  # build_cleaner: keep
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_test(
    name = "area_model_flags_test",
    srcs = ["area_model_flags_test.cc"],
    deps = [
        ":area_model_flags",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/estimators/area_model:area_estimator",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "delay_model_flags",
    srcs = ["delay_model_flags.cc"],
    hdrs = ["delay_model_flags.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/estimators/delay_model:delay_estimator",
        "//xls/estimators/delay_model:delay_estimators",
        "//xls/estimators/delay_model/models",  # build_cleaner: keep
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_test(
    name = "delay_model_flags_test",
    srcs = ["delay_model_flags_test.cc"],
    deps = [
        ":delay_model_flags",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/estimators/delay_model:delay_estimator",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "common_flags",
    srcs = ["common_flags.cc"],
    hdrs = ["common_flags.h"],
    visibility = ["//xls:xls_internal"],
    deps = [
        "//xls/passes:optimization_pass",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "opt_flags",
    srcs = ["opt_flags.cc"],
    hdrs = ["opt_flags.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":area_model_flags",
        ":common_flags",
        ":delay_model_flags",
        ":opt_flags_cc_proto",
        ":opt_flags_handler_registry",
        ":pass_pipeline_config",
        ":pass_pipeline_flags",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_test(
    name = "opt_flags_test",
    srcs = ["opt_flags_test.cc"],
    deps = [
        ":opt_flags",
        ":opt_flags_cc_proto",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:temp_file",
        "//xls/common/status:matchers",
        "//xls/passes:optimization_pass",
        "@abseil-cpp//absl/flags:commandlineflag",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

cc_binary(
    name = "opt_main",
    srcs = ["opt_main.cc"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":opt",
        ":opt_flags",
        ":opt_flags_cc_proto",
        ":pass_pipeline_config",
        ":scheduling_options_flags",
        ":scheduling_options_flags_cc_proto",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dev_tools:tool_timeout",
        "//xls/dev_tools/dev_passes",
        "//xls/dev_tools/dev_passes:pass_overrides",
        "//xls/estimators",
        "//xls/ir",
        "//xls/passes",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_pipeline",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_base",
        "//xls/passes:pass_metrics_cc_proto",
        "@abseil-cpp//absl/cleanup",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:globals",
        "@abseil-cpp//absl/log:log_entry",
        "@abseil-cpp//absl/log:log_sink",
        "@abseil-cpp//absl/log:log_sink_registry",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional_ref",
        "@protobuf",
    ] + select({
        "@platforms//cpu:wasm32": [],
        "//conditions:default": [
            ":binary_heap_profiler_deps",
            ":binary_stacktrace_deps",
        ],
    }),
)

py_test(
    name = "opt_main_test",
    srcs = ["opt_main_test.py"],
    data = [
        ":opt_main",
        "//xls/dev_tools:pass_metrics_main",
        "//xls/modules/aes:aes_ctr.ir",
        "//xls/passes:default_optimization_pipeline_proto",
    ],
    shard_count = 3,
    deps = [
        "//xls/common:runfiles",
        "//xls/passes:optimization_pass_pipeline_py_pb2",
        "//xls/passes:pass_pipeline_py_pb2",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
    ],
)

py_test(
    name = "mul_folding_overlarge",
    srcs = ["run_opt_main.py"],
    args = ["xls/tools/testdata/mul_folding_overlarge.ir"],
    data = [
        ":opt_main",
        "//xls/tools/testdata:static_ir_files",
    ],
    main = "run_opt_main.py",
    deps = [
        "//xls/common:runfiles",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
    ],
)

py_test(
    name = "sub_folding_overlarge",
    srcs = ["run_opt_main.py"],
    args = ["xls/tools/testdata/sub_folding_overlarge.ir"],
    data = [
        ":opt_main",
        "//xls/tools/testdata:static_ir_files",
    ],
    main = "run_opt_main.py",
    deps = [
        "//xls/common:runfiles",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
    ],
)

py_test(
    name = "sub_add_folding_overlarge",
    srcs = ["run_opt_main.py"],
    args = ["xls/tools/testdata/sub_add_folding_overlarge.ir"],
    data = [
        ":opt_main",
        "//xls/tools/testdata:static_ir_files",
    ],
    main = "run_opt_main.py",
    deps = [
        "//xls/common:runfiles",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
    ],
)

py_test(
    name = "shll_folding_overlarge",
    srcs = ["run_opt_main.py"],
    args = ["xls/tools/testdata/shll_folding_overlarge.ir"],
    data = [
        ":opt_main",
        "//xls/tools/testdata:static_ir_files",
    ],
    main = "run_opt_main.py",
    deps = [
        "//xls/common:runfiles",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
    ],
)

py_test(
    name = "add_folding_overlarge",
    srcs = ["run_opt_main.py"],
    args = ["xls/tools/testdata/add_folding_overlarge.ir"],
    data = [
        ":opt_main",
        "//xls/tools/testdata:static_ir_files",
    ],
    main = "run_opt_main.py",
    deps = [
        "//xls/common:runfiles",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
    ],
)

proto_library(
    name = "proc_channel_values_proto",
    srcs = ["proc_channel_values.proto"],
    visibility = ["//xls:xls_users"],
    deps = ["//xls/ir:xls_value_proto"],
)

py_proto_library(
    name = "proc_channel_values_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":proc_channel_values_proto"],
)

cc_proto_library(
    name = "proc_channel_values_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":proc_channel_values_proto"],
)

proto_library(
    name = "scheduling_options_flags_proto",
    srcs = ["scheduling_options_flags.proto"],
    visibility = ["//xls:xls_users"],
    deps = [
        "@googleapis//google/api:field_behavior_proto",
        "@or-tools//ortools/math_opt:parameters_proto",
    ],
)

cc_proto_library(
    name = "scheduling_options_flags_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":scheduling_options_flags_proto"],
)

proto_library(
    name = "opt_flags_proto",
    srcs = ["opt_flags.proto"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/ir:ram_rewrite_proto",
        "//xls/passes:optimization_pass_pipeline_proto",
        "//xls/passes:pass_pipeline_proto",
    ],
)

py_proto_library(
    name = "opt_flags_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":opt_flags_proto"],
)

cc_proto_library(
    name = "opt_flags_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":opt_flags_proto"],
)

genrule(
    name = "default_codegen_and_scheduling_options",
    outs = [
        "default_codegen_options.textproto",
        "default_scheduling_options.textproto",
    ],
    cmd = """
    $(location :generate_options_protos_main) \\
          --codegen_options_used_textproto_file=$(location :default_codegen_options.textproto) \\
          --scheduling_options_used_textproto_file=$(location :default_scheduling_options.textproto)
    """,
    tools = [":generate_options_protos_main"],
    visibility = ["//xls:xls_users"],
)

cc_binary(
    name = "generate_options_protos_main",
    srcs = ["generate_options_protos_main.cc"],
    # Only for the genrule and xls-stuff to generate protos.
    visibility = ["//xls:xls_internal"],
    deps = [
        ":codegen_flags",
        ":scheduling_options_flags",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "scheduling_options_flags",
    srcs = ["scheduling_options_flags.cc"],
    hdrs = ["scheduling_options_flags.h"],
    deps = [
        ":common_flags",
        ":delay_model_flags",
        ":scheduling_options_flags_cc_proto",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/scheduling:scheduling_options",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@or-tools//ortools/math_opt:parameters_cc_proto",
        "@or-tools//ortools/math_opt/cpp:math_opt",
    ],
)

cc_test(
    name = "scheduling_options_flags_test",
    srcs = ["scheduling_options_flags_test.cc"],
    deps = [
        ":scheduling_options_flags",
        ":scheduling_options_flags_cc_proto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:temp_file",
        "//xls/common/status:matchers",
        "//xls/scheduling:scheduling_options",
        "@abseil-cpp//absl/flags:commandlineflag",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

proto_library(
    name = "codegen_flags_proto",
    srcs = ["codegen_flags.proto"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/codegen:codegen_residual_data_proto",
        "//xls/ir:xls_ir_interface_proto",
    ],
)

py_proto_library(
    name = "codegen_flags_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":codegen_flags_proto"],
)

cc_proto_library(
    name = "codegen_flags_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":codegen_flags_proto"],
)

cc_library(
    name = "codegen_flags",
    srcs = ["codegen_flags.cc"],
    hdrs = ["codegen_flags.h"],
    deps = [
        ":codegen_flags_cc_proto",
        ":codegen_flags_handler_registry",
        ":common_flags",
        "//xls/codegen:codegen_residual_data_cc_proto",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/ir:xls_ir_interface_cc_proto",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:marshalling",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "schedule",
    srcs = ["schedule.cc"],
    hdrs = ["schedule.h"],
    deps = [
        ":codegen_flags_cc_proto",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/estimators/delay_model:delay_estimator",
        "//xls/fdo:synthesizer",
        "//xls/ir",
        "//xls/passes:optimization_pass",
        "//xls/passes:pass_base",
        "//xls/scheduling:scheduling_options",
        "//xls/scheduling:scheduling_pass",
        "//xls/scheduling:scheduling_pass_pipeline",
        "//xls/scheduling:scheduling_result",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_builder",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "schedule_test",
    srcs = ["schedule_test.cc"],
    deps = [
        ":schedule",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/estimators/delay_model:delay_estimator",
        "//xls/estimators/delay_model:delay_estimators",
        "//xls/ir",
        "//xls/ir:function_builder",
        "//xls/ir:ir_test_base",
        "//xls/scheduling:scheduling_options",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "codegen_flags_handler_registry",
    srcs = ["codegen_flags_handler_registry.cc"],
    hdrs = ["codegen_flags_handler_registry.h"],
    deps = [
        ":codegen_flags_cc_proto",
        "//xls/codegen:codegen_options",
        "//xls/common:module_initializer",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "codegen_flags_handler_registry_test",
    srcs = ["codegen_flags_handler_registry_test.cc"],
    deps = [
        ":codegen",
        ":codegen_flags",
        ":codegen_flags_cc_proto",
        ":codegen_flags_handler_registry",
        "//xls/codegen:codegen_options",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/tools/test_utils:test_codegen_flag_handler",
        "//xls/tools/test_utils:test_codegen_flags_cc_proto",
        "@abseil-cpp//absl/cleanup",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "codegen",
    srcs = ["codegen.cc"],
    hdrs = ["codegen.h"],
    deps = [
        ":codegen_flags_cc_proto",
        ":codegen_flags_handler_registry",
        ":schedule",
        ":scheduling_options_flags_cc_proto",
        "//xls/codegen:block_conversion",
        "//xls/codegen:block_conversion_pass_pipeline",
        "//xls/codegen:block_metrics",
        "//xls/codegen:codegen_options",
        "//xls/codegen:codegen_pass",
        "//xls/codegen:codegen_residual_data_cc_proto",
        "//xls/codegen:codegen_result",
        "//xls/codegen:combinational_generator",
        "//xls/codegen:module_signature",
        "//xls/codegen:op_override",
        "//xls/codegen:pipeline_generator",
        "//xls/codegen:ram_configuration",
        "//xls/codegen:unified_generator",
        "//xls/codegen:verilog_conversion",
        "//xls/codegen:verilog_line_map_cc_proto",
        "//xls/codegen:xls_metrics_cc_proto",
        "//xls/codegen/passes_ng:stage_conversion_pass_pipeline",
        "//xls/codegen/vast",
        "//xls/codegen_v_1_5:block_conversion_pass",
        "//xls/codegen_v_1_5:codegen",
        "//xls/codegen_v_1_5:convert_to_block",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/estimators/delay_model:delay_estimator",
        "//xls/estimators/delay_model:ffi_delay_estimator",
        "//xls/ir",
        "//xls/ir:op",
        "//xls/ir:verifier",
        "//xls/passes:optimization_pass",
        "//xls/passes:pass_base",
        "//xls/passes:pass_metrics_cc_proto",
        "//xls/scheduling:pipeline_schedule",
        "//xls/scheduling:pipeline_schedule_cc_proto",
        "//xls/scheduling:scheduling_options",
        "//xls/scheduling:scheduling_result",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "codegen_test",
    srcs = ["codegen_test.cc"],
    deps = [
        ":codegen",
        ":codegen_flags_cc_proto",
        ":scheduling_options_flags_cc_proto",
        "//xls/codegen:codegen_options",
        "//xls/codegen:codegen_result",
        "//xls/codegen_v_1_5:passes",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/ir",
        "//xls/ir:function_builder",
        "//xls/ir:ir_test_base",
        "//xls/scheduling:scheduling_result",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "codegen_flags_test",
    srcs = ["codegen_flags_test.cc"],
    deps = [
        ":codegen_flags",
        ":codegen_flags_cc_proto",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:temp_file",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_binary(
    name = "codegen_main",
    srcs = ["codegen_main.cc"],
    visibility = ["//visibility:public"],
    deps = [
        ":codegen",
        ":codegen_flags",
        ":codegen_flags_cc_proto",
        ":scheduling_options_flags",
        ":scheduling_options_flags_cc_proto",
        "//xls/codegen:codegen_result",
        "//xls/codegen:module_signature",
        "//xls/codegen_v_1_5:passes",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/dev_tools:tool_timeout",
        "//xls/estimators",
        "//xls/ir:ir_parser",
        "//xls/ir:verifier",
        "//xls/scheduling:pipeline_schedule",
        "//xls/scheduling:scheduling_options",
        "//xls/scheduling:scheduling_result",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ] + select({
        "@platforms//cpu:wasm32": [],
        "//conditions:default": [
            ":binary_stacktrace_deps",
        ],
    }),
)

cc_binary(
    name = "block_to_verilog_main",
    srcs = ["block_to_verilog_main.cc"],
    visibility = ["//visibility:public"],
    deps = [
        ":codegen",
        ":codegen_flags",
        ":codegen_flags_cc_proto",
        "//xls/codegen:codegen_result",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/ir:ir_parser",
        "//xls/ir:verifier",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_binary(
    name = "simulate_module_main",
    srcs = ["simulate_module_main.cc"],
    deps = [
        ":eval_utils",
        "//xls/codegen:module_signature",
        "//xls/codegen:module_signature_cc_proto",
        "//xls/codegen/vast",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/ir:format_preference",
        "//xls/ir:ir_parser",
        "//xls/ir:value",
        "//xls/simulation:module_simulator",
        "//xls/simulation:verilog_simulator",
        "//xls/simulation:verilog_simulators",
        "//xls/tests:testvector_cc_proto",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

py_test(
    name = "simulate_module_main_test",
    srcs = ["simulate_module_main_test.py"],
    data = [
        ":codegen_main",
        ":simulate_module_main",
    ],
    # iverilog crashes with ASAN and MSAN.
    tags = [
        "noasan",
        "nomsan",
    ],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
    ],
)

py_test(
    name = "block_to_verilog_main_test",
    srcs = ["block_to_verilog_main_test.py"],
    data = [
        ":block_to_verilog_main",
    ],
    deps = [
        "//xls/codegen:codegen_residual_data_py_pb2",
        "//xls/codegen:module_signature_py_pb2",
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "@abseil-py//absl/testing:absltest",
        "@protobuf//:protobuf_python",
    ],
)

py_test(
    name = "codegen_main_test",
    srcs = ["codegen_main_test.py"],
    data = [
        ":codegen_main",
        "//xls/dev_tools:pass_metrics_main",
        "//xls/examples:sha256.opt.ir",
        "//xls/tools/testdata:static_vtxt_files",
    ],
    shard_count = 50,
    tags = ["optonly"],
    deps = [
        "//xls/codegen:codegen_residual_data_py_pb2",
        "//xls/codegen:module_signature_py_pb2",
        "//xls/common:golden_files_py",
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "@abseil-py//absl/flags",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "@protobuf//:protobuf_python",
    ],
)

py_test(
    name = "eval_dslx_main_test",
    srcs = ["eval_dslx_main_test.py"],
    data = [":eval_dslx_main"],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "@abseil-py//absl/testing:parameterized",
    ],
)

py_test(
    name = "eval_ir_main_test",
    srcs = ["eval_ir_main_test.py"],
    data = [
        ":eval_ir_main",
    ],
    deps = [
        ":node_coverage_stats_py_pb2",
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "//xls/interpreter:trace_py_pb2",
        "//xls/ir:evaluator_result_py_pb2",
        "//xls/ir:xls_value_py_pb2",
        "@abseil-py//absl/testing:parameterized",
        "@protobuf//:protobuf_python",
        "@riegeli//python/riegeli",
    ],
)

py_test(
    name = "eval_ir_main_llvm_test",
    srcs = ["eval_ir_main_llvm_test.py"],
    data = [
        ":eval_ir_main",
        "@llvm-project//llvm:lli",
        "@llvm-project//llvm:llvm-link",
    ],
    tags = ["nomsan"],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
    ],
)

py_test(
    name = "eval_proc_main_proc_scoped_test",
    srcs = ["eval_proc_main_proc_scoped_test.py"],
    data = [
        ":eval_proc_main",
        "//xls/examples:delay.block.ir",
        "//xls/examples:delay.sig.textproto",
        "//xls/examples/dslx_module:manual_chan_caps_streaming_configured_multiproc_proc_scoped.block.ir",
        "//xls/examples/dslx_module:manual_chan_caps_streaming_configured_multiproc_proc_scoped.sig.textproto",
        "//xls/examples/dslx_module:manual_chan_caps_streaming_configured_opt_ir_proc_scoped.opt.ir",
        "//xls/tools/testdata:eval_proc_main_conditional_test_proc_scoped.opt.ir",
        "//xls/tools/testdata:eval_proc_main_test_broken_proc_scoped.block.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory_proc_scoped.block.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory_proc_scoped.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory_proc_scoped.opt.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory_proc_scoped.ram_rewrites.textproto",
        "//xls/tools/testdata:eval_proc_main_test_memory_proc_scoped.sig.textproto",
        "//xls/tools/testdata:eval_proc_main_test_proc_scoped.opt.ir",
        "//xls/tools/testdata:eval_proc_main_test_proc_scoped.sig.textproto",
        "//xls/tools/testdata:eval_proc_main_test_with_trace_proc_scoped.block.ir",
        "//xls/tools/testdata:eval_proc_main_zero_size_test_proc_scoped.block.ir",
        "//xls/tools/testdata:eval_proc_main_zero_size_test_proc_scoped.opt.ir",
        "//xls/tools/testdata:eval_proc_main_zero_size_test_proc_scoped.sig.textproto",
    ],
    deps = [
        ":node_coverage_stats_py_pb2",
        ":proc_channel_values_py_pb2",
        "//xls/common:runfiles",
        "//xls/interpreter:trace_py_pb2",
        "//xls/ir:xls_value_py_pb2",
        "@abseil-py//absl/logging",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "@riegeli//python/riegeli",
    ],
)

py_test(
    name = "eval_proc_main_test",
    srcs = ["eval_proc_main_test.py"],
    data = [
        ":eval_proc_main",
        "//xls/examples:delay.block.ir",
        "//xls/examples:delay.sig.textproto",
        "//xls/examples/dslx_module:manual_chan_caps_streaming_configured_multiproc.block.ir",
        "//xls/examples/dslx_module:manual_chan_caps_streaming_configured_multiproc.sig.textproto",
        "//xls/examples/dslx_module:manual_chan_caps_streaming_configured_opt_ir.opt.ir",
        "//xls/tools/testdata:eval_proc_main_conditional_test.opt.ir",
        "//xls/tools/testdata:eval_proc_main_test.opt.ir",
        "//xls/tools/testdata:eval_proc_main_test.sig.textproto",
        "//xls/tools/testdata:eval_proc_main_test_broken.block.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory.block.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory.opt.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory.ram_rewrites.textproto",
        "//xls/tools/testdata:eval_proc_main_test_memory.sig.textproto",
        "//xls/tools/testdata:eval_proc_main_test_memory_collision.block.ir",
        "//xls/tools/testdata:eval_proc_main_test_memory_collision.ram_rewrites.textproto",
        "//xls/tools/testdata:eval_proc_main_test_memory_collision.sig.textproto",
        "//xls/tools/testdata:eval_proc_main_test_with_trace.block.ir",
        "//xls/tools/testdata:eval_proc_main_zero_size_test.block.ir",
        "//xls/tools/testdata:eval_proc_main_zero_size_test.opt.ir",
        "//xls/tools/testdata:eval_proc_main_zero_size_test.sig.textproto",
    ],
    deps = [
        ":node_coverage_stats_py_pb2",
        ":proc_channel_values_py_pb2",
        "//xls/common:runfiles",
        "//xls/interpreter:trace_py_pb2",
        "//xls/ir:xls_value_py_pb2",
        "@abseil-py//absl/logging",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "@riegeli//python/riegeli",
    ],
)

cc_library(
    name = "bom",
    srcs = ["bom.cc"],
    hdrs = ["bom.h"],
    deps = [
        "//xls/codegen:xls_metrics_cc_proto",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/ir:op",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "bom_test",
    srcs = ["bom_test.cc"],
    data = ["//xls/tools/testdata:bom.metrics.textproto"],
    deps = [
        ":bom",
        "//xls/codegen:xls_metrics_cc_proto",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/file:temp_directory",
        "//xls/common/status:matchers",
        "//xls/ir:op_cc_proto",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_binary(
    name = "print_bom",
    srcs = ["print_bom.cc"],
    deps = [
        ":bom",
        "//xls/codegen:xls_metrics_cc_proto",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
    ],
)

py_test(
    name = "print_bom_test",
    srcs = ["print_bom_test.py"],
    data = [
        ":print_bom",
        "//xls/tools/testdata:bom.metrics.textproto",
    ],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
    ],
)

proto_library(
    name = "delay_info_flags_proto",
    srcs = ["delay_info_flags.proto"],
    visibility = ["//xls:xls_users"],
    deps = [
    ],
)

cc_proto_library(
    name = "delay_info_flags_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":delay_info_flags_proto"],
)

cc_library(
    name = "delay_info_flags",
    srcs = ["delay_info_flags.cc"],
    hdrs = ["delay_info_flags.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":common_flags",
        ":delay_info_flags_cc_proto",
        "@abseil-cpp//absl/flags:flag",
    ],
)

cc_test(
    name = "delay_info_flags_test",
    srcs = ["delay_info_flags_test.cc"],
    deps = [
        ":delay_info_flags",
        ":delay_info_flags_cc_proto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "delay_info_printer",
    srcs = ["delay_info_printer.cc"],
    hdrs = ["delay_info_printer.h"],
    deps = [
        ":delay_info_flags_cc_proto",
        ":schedule",
        ":scheduling_options_flags",
        ":scheduling_options_flags_cc_proto",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/estimators/delay_model:analyze_critical_path",
        "//xls/estimators/delay_model:delay_estimator",
        "//xls/estimators/delay_model:delay_info_cc_proto",
        "//xls/fdo:synthesized_delay_diff_utils",
        "//xls/fdo:synthesizer",
        "//xls/ir",
        "//xls/ir:ir_parser",
        "//xls/ir:op",
        "//xls/ir:state_element",
        "//xls/scheduling:pipeline_schedule",
        "//xls/scheduling:pipeline_schedule_cc_proto",
        "//xls/scheduling:scheduling_options",
        "//xls/scheduling:scheduling_result",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ] + select({
        "@platforms//cpu:wasm32": [],
        "//conditions:default": [
            "//xls/fdo:grpc_synthesizer",
        ],
    }),
)

proto_library(
    name = "area_info_flags_proto",
    srcs = ["area_info_flags.proto"],
    visibility = ["//xls:xls_users"],
    deps = [
    ],
)

cc_proto_library(
    name = "area_info_flags_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":area_info_flags_proto"],
)

cc_library(
    name = "area_info_flags",
    srcs = ["area_info_flags.cc"],
    hdrs = ["area_info_flags.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":area_info_flags_cc_proto",
        ":common_flags",
        "@abseil-cpp//absl/flags:flag",
    ],
)

cc_test(
    name = "area_info_flags_test",
    srcs = ["area_info_flags_test.cc"],
    deps = [
        ":area_info_flags",
        ":area_info_flags_cc_proto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/flags:parse",
        "@abseil-cpp//absl/flags:reflection",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "area_info_printer",
    srcs = ["area_info_printer.cc"],
    hdrs = ["area_info_printer.h"],
    deps = [
        ":area_info_flags_cc_proto",
        ":area_model_flags",
        ":codegen",
        ":codegen_flags",
        ":codegen_flags_cc_proto",
        ":delay_model_flags",
        ":scheduling_options_flags",
        ":scheduling_options_flags_cc_proto",
        "//xls/codegen:codegen_result",
        "//xls/codegen:module_signature",
        "//xls/codegen_v_1_5:passes",
        "//xls/common/file:filesystem",
        "//xls/common/status:status_macros",
        "//xls/estimators/area_model:area_estimator",
        "//xls/estimators/area_model:area_info_cc_proto",
        "//xls/estimators/delay_model:delay_estimators",
        "//xls/ir",
        "//xls/ir:block_elaboration",
        "//xls/ir:ir_parser",
        "//xls/ir:op",
        "//xls/ir:register",
        "//xls/ir:source_location",
        "//xls/ir:type",
        "//xls/scheduling:scheduling_options",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_binary(
    name = "area_info_main",
    srcs = ["area_info_main.cc"],
    deps = [
        ":area_info_flags",
        ":area_info_printer",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/status:status_macros",
        "//xls/dev_tools:tool_timeout",
        "//xls/estimators",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

py_test(
    name = "area_info_main_test",
    srcs = ["area_info_main_test.py"],
    data = [":area_info_main"],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "//xls/estimators/area_model:area_info_py_pb2",
        "//xls/ir:op_py_pb2",
    ],
)

cc_binary(
    name = "delay_info_main",
    srcs = ["delay_info_main.cc"],
    deps = [
        ":binary_transport_deps",
        ":delay_info_flags",
        ":delay_info_printer",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/status:status_macros",
        "//xls/dev_tools:tool_timeout",
        "//xls/estimators/delay_model/models",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ] + select({
        "@platforms//cpu:wasm32": [],
        "//conditions:default": [
            "//xls/fdo:grpc_synthesizer",
        ],
    }),
)

cc_binary(
    name = "proto2bin",
    srcs = ["proto2bin_main.cc"],
    visibility = ["//xls:xls_users"],
    deps = [
        "//xls/codegen_v_1_5:codegen_pass_pipeline_cc_proto",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/common/logging:log_lines",
        "//xls/common/status:status_macros",
        "//xls/contrib/xlscc:hls_block_cc_proto",
        "//xls/estimators:estimator_model_cc_proto",
        "//xls/ir:ram_rewrite_cc_proto",
        "//xls/passes:optimization_pass_pipeline_cc_proto",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

py_test(
    name = "delay_info_main_test",
    srcs = ["delay_info_main_test.py"],
    data = [
        ":delay_info_main",
    ],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
    ],
)

proto_library(
    name = "design_stats_proto",
    srcs = ["design_stats.proto"],
)

cc_proto_library(
    name = "design_stats_cc_proto",
    deps = [":design_stats_proto"],
)

py_proto_library(
    name = "design_stats_py_pb2",
    visibility = ["//xls:xls_utility_users"],
    deps = [":design_stats_proto"],
)

py_binary(
    name = "gather_design_stats",
    srcs = ["gather_design_stats.py"],
    visibility = [
        "//xls:xls_users",
        "//xls:xls_utility_users",
    ],
    deps = [
        ":design_stats_py_pb2",
        "//xls/common:gfile",
        "@abseil-py//absl:app",
        "@abseil-py//absl/flags",
        "@protobuf//:protobuf_python",
    ],
)

py_test(
    name = "gather_design_stats_test",
    srcs = ["gather_design_stats_test.py"],
    data = [
        ":gather_design_stats",
        "//xls/tools/testdata:find_index_5ps_model_unit_expected.textproto",
        "//xls/tools/testdata:find_index_5ps_model_unit_verilog_sta_by_stage_sta.log",
        "//xls/tools/testdata:find_index_5ps_model_unit_verilog_synth_by_stage_yosys_output.log.gz",
    ],
    deps = [
        "//xls/common:runfiles",
        "//xls/common:test_base",
        "@abseil-py//absl/testing:absltest",
    ],
)

cc_library(
    name = "node_coverage_utils",
    srcs = ["node_coverage_utils.cc"],
    hdrs = ["node_coverage_utils.h"],
    deps = [
        ":node_coverage_stats_cc_proto",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:inline_bitmap",
        "//xls/data_structures:leaf_type_tree",
        "//xls/interpreter:observer",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:source_location",
        "//xls/ir:type",
        "//xls/ir:value",
        "//xls/ir:value_utils",
        "//xls/jit:jit_runtime",
        "//xls/jit:observer",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:optional_ref",
        "@abseil-cpp//absl/types:span",
        "@protobuf",
    ],
)

proto_library(
    name = "typecheck_flags_proto",
    srcs = ["typecheck_flags.proto"],
    visibility = ["//xls:xls_users"],
)

cc_proto_library(
    name = "typecheck_flags_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":typecheck_flags_proto"],
)

cc_library(
    name = "typecheck_flags",
    srcs = ["typecheck_flags.cc"],
    hdrs = ["typecheck_flags.h"],
    deps = [
        ":typecheck_flags_cc_proto",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
    ],
)

cc_test(
    name = "typecheck_flags_test",
    srcs = ["typecheck_flags_test.cc"],
    deps = [
        ":typecheck_flags",
        ":typecheck_flags_cc_proto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/flags:reflection",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "trace_to_perfetto",
    srcs = ["trace_to_perfetto.cc"],
    hdrs = ["trace_to_perfetto.h"],
    features = ["-layering_check"],
    deps = [
        "//xls/common/status:status_macros",
        "//xls/interpreter:trace_cc_proto",
        "//xls/ir:value",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/time",
        "@perfetto//:trace_cc_proto",
        "@protobuf//:timestamp_cc_proto",
        "@riegeli//riegeli/records:record_reader",
    ],
)

cc_binary(
    name = "trace_to_perfetto_main",
    srcs = ["trace_to_perfetto_main.cc"],
    features = ["-layering_check"],
    deps = [
        ":trace_to_perfetto",
        "//xls/common:init_xls",
        "//xls/common/file:filesystem",
        "//xls/interpreter:trace_cc_proto",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log:check",
        "@perfetto//:trace_cc_proto",
        "@riegeli//riegeli/bytes:fd_reader",
        "@riegeli//riegeli/records:record_reader",
    ],
)

cc_test(
    name = "trace_to_perfetto_test",
    srcs = ["trace_to_perfetto_test.cc"],
    data = ["//xls/tools/testdata:eval_proc_main_test_trace"],
    features = ["-layering_check"],
    deps = [
        ":trace_to_perfetto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/status:matchers",
        "//xls/interpreter:trace_cc_proto",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
        "@googletest//:gtest",
        "@perfetto//:trace_cc_proto",
        "@riegeli//riegeli/bytes:fd_reader",
        "@riegeli//riegeli/bytes:string_reader",
        "@riegeli//riegeli/bytes:string_writer",
        "@riegeli//riegeli/records:record_reader",
        "@riegeli//riegeli/records:record_writer",
    ],
)

cc_library(
    name = "opt_flags_handler_registry",
    srcs = ["opt_flags_handler_registry.cc"],
    hdrs = ["opt_flags_handler_registry.h"],
    deps = [
        ":opt_flags_cc_proto",
        "//xls/common:module_initializer",
        "//xls/common/status:status_macros",
        "//xls/passes:optimization_pass",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "opt_flags_handler_registry_test",
    srcs = ["opt_flags_handler_registry_test.cc"],
    deps = [
        ":opt",
        ":opt_flags",
        ":opt_flags_cc_proto",
        ":opt_flags_handler_registry",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "//xls/ir",
        "//xls/ir:bits",
        "//xls/ir:function_builder",
        "//xls/passes:optimization_pass",
        "//xls/passes:optimization_pass_registry",
        "//xls/passes:pass_base",
        "//xls/tools/test_utils:test_opt_flag_handler",
        "//xls/tools/test_utils:test_opt_flags_cc_proto",
        "@abseil-cpp//absl/cleanup",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:optional_ref",
        "@googletest//:gtest",
    ],
)
