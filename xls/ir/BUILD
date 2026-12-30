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

# Compiler data structures for converting high level algorithms into Hardware
# Description Language.

load("@protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@protobuf//bazel:proto_library.bzl", "proto_library")
load("@protobuf//bazel:py_proto_library.bzl", "py_proto_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//xls/build_rules:genrule_wrapper.bzl", "genrule_wrapper")

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = [
        "//xls:xls_best_effort_users",
        "//xls:xls_internal",
    ],
    features = [
        "layering_check",
        "parse_headers",
    ],
    licenses = ["notice"],  # Apache 2.0
)

cc_library(
    name = "bit_push_buffer",
    srcs = ["bit_push_buffer.cc"],
    hdrs = ["bit_push_buffer.h"],
    deps = [
        "//xls/common:math_util",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/container:inlined_vector",
    ],
)

cc_test(
    name = "bit_push_buffer_test",
    srcs = ["bit_push_buffer_test.cc"],
    deps = [
        ":bit_push_buffer",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "bits",
    srcs = ["bits.cc"],
    hdrs = ["bits.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":bit_push_buffer",
        "//xls/common:math_util",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "benchmark_support",
    testonly = True,
    srcs = ["benchmark_support.cc"],
    hdrs = ["benchmark_support.h"],
    deps = [
        ":bits",
        ":function_builder",
        ":ir",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "benchmark_support_test",
    srcs = ["benchmark_support_test.cc"],
    deps = [
        ":benchmark_support",
        ":bits",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "foreign_function",
    srcs = ["foreign_function.cc"],
    hdrs = ["foreign_function.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":code_template",
        ":foreign_function_data_cc_proto",
        ":format_preference",
        ":value",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "foreign_function_test",
    srcs = ["foreign_function_test.cc"],
    deps = [
        ":bits",
        ":foreign_function",
        ":foreign_function_data_cc_proto",
        ":value",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "code_template",
    srcs = ["code_template.cc"],
    hdrs = ["code_template.h"],
    deps = [
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@re2",
    ],
)

cc_test(
    name = "code_template_test",
    srcs = ["code_template_test.cc"],
    deps = [
        ":code_template",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

proto_library(
    name = "foreign_function_data_proto",
    srcs = ["foreign_function_data.proto"],
    option_deps = ["@protobuf//:cpp_features_proto"],
)

cc_proto_library(
    name = "foreign_function_data_cc_proto",
    deps = [":foreign_function_data_proto"],
)

cc_library(
    name = "caret",
    srcs = ["caret.cc"],
    hdrs = ["caret.h"],
    deps = [
        ":source_location",
        "//xls/common/file:filesystem",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "interval",
    srcs = ["interval.cc"],
    hdrs = ["interval.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":format_preference",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "interval_test",
    size = "small",
    srcs = [
        "interval_test.cc",
    ],
    shard_count = 5,
    deps = [
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        ":interval",
        ":interval_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "interval_ops",
    srcs = ["interval_ops.cc"],
    hdrs = ["interval_ops.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":interval",
        ":interval_set",
        ":ir",
        ":ternary",
        "//xls/common:iter_util",
        "//xls/common:iterator_range",
        "//xls/data_structures:inline_bitmap",
        "//xls/passes:ternary_evaluator",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:fixed_array",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/numeric:int128",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_test(
    name = "interval_ops_test",
    size = "small",
    srcs = [
        "interval_ops_test.cc",
    ],
    shard_count = 16,
    deps = [
        ":bits",
        ":bits_ops",
        ":function_builder",
        ":interval",
        ":interval_ops",
        ":interval_set",
        ":interval_test_utils",
        ":ir",
        ":ir_test_base",
        ":ternary",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/solvers:prover_matchers",
        "//xls/solvers:solver",
        "//xls/solvers:z3_ir_translator",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/time",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "interval_set",
    srcs = ["interval_set.cc"],
    hdrs = ["interval_set.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":interval",
        "//xls/common:iterator_range",
        "//xls/common/status:ret_check",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_library(
    name = "interval_test_utils",
    testonly = True,
    hdrs = ["interval_test_utils.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        ":interval",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/log:check",
    ],
)

cc_library(
    name = "interval_set_test_utils",
    testonly = True,
    srcs = ["interval_set_test_utils.cc"],
    hdrs = ["interval_set_test_utils.h"],
    deps = [
        ":bits",
        ":interval",
        ":interval_set",
        ":interval_test_utils",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "interval_set_test",
    size = "small",
    srcs = [
        "interval_set_test.cc",
    ],
    shard_count = 6,
    tags = ["xls_benchmark"],
    deps = [
        ":bits",
        ":interval",
        ":interval_set",
        ":interval_set_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@google_benchmark//:benchmark",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "ternary",
    srcs = ["ternary.cc"],
    hdrs = ["ternary.h"],
    deps = [
        ":bits",
        ":type",
        ":value",
        ":value_utils",
        "//xls/common:iter_util",
        "//xls/common:iterator_range",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:inline_bitmap",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_test(
    name = "ternary_test",
    size = "small",
    srcs = [
        "ternary_test.cc",
    ],
    deps = [
        ":bits",
        ":bits_ops",
        ":ir",
        ":ir_parser",
        ":ternary",
        ":type",
        ":value",
        "//xls/common:iterator_range",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "bits_test_utils",
    testonly = True,
    hdrs = ["bits_test_utils.h"],
    deps = [
        ":bits",
        "//xls/common/fuzzing:fuzztest",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/log:check",
    ],
)

cc_test(
    name = "bits_test",
    size = "small",
    srcs = [
        "bits_test.cc",
    ],
    shard_count = 6,
    tags = ["xls_benchmark"],
    deps = [
        ":bit_push_buffer",
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        ":format_preference",
        ":number_parser",
        ":value",
        "//xls/common:bits_util",
        "//xls/common:math_util",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@google_benchmark//:benchmark",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "type",
    srcs = ["type.cc"],
    hdrs = ["type.h"],
    deps = [
        ":xls_type_cc_proto",
        "//xls/common/status:ret_check",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/container:linked_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_library(
    name = "type_manager",
    srcs = ["type_manager.cc"],
    hdrs = ["type_manager.h"],
    deps = [
        ":type",
        ":value",
        ":xls_type_cc_proto",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/container:node_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "op",
    srcs = ["op.cc"],
    hdrs = ["op.h"],
    deps = [
        ":op_cc_proto",
        ":op_list",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_proto_library(
    name = "op_cc_proto",
    deps = [":op_proto"],
)

proto_library(
    name = "op_proto",
    srcs = ["op.proto"],
)

py_proto_library(
    name = "op_py_pb2",
    deps = [":op_proto"],
)

proto_library(
    name = "transform_metrics_proto",
    srcs = ["transform_metrics.proto"],
)

cc_proto_library(
    name = "transform_metrics_cc_proto",
    deps = [":transform_metrics_proto"],
)

cc_library(
    name = "state_element",
    srcs = [
        "state_element.cc",
    ],
    hdrs = ["state_element.h"],
    deps = [
        ":source_location",
        ":type",
        ":value",
        ":value_utils",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "register",
    srcs = [
        "register.cc",
    ],
    hdrs = ["register.h"],
    deps = [
        ":source_location",
        ":type",
        ":value",
        ":value_utils",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "events",
    srcs = ["events.cc"],
    hdrs = ["events.h"],
    deps = [
        ":evaluator_result_cc_proto",
        ":format_preference",
        ":source_location",
        ":value",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@protobuf//:protobuf_lite",
    ],
)

cc_test(
    name = "events_test",
    srcs = ["events_test.cc"],
    deps = [
        ":events",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "ir",
    srcs = [
        "block.cc",
        "call_graph.cc",
        "dfs_visitor.cc",
        "function.cc",
        "function_base.cc",
        "instantiation.cc",
        "ir_annotator.cc",
        "node.cc",
        "nodes.cc",
        "package.cc",
        "proc.cc",
        "proc_instantiation.cc",
        "topo_sort.cc",
        "verify_node.cc",
    ],
    hdrs = [
        "block.h",
        "call_graph.h",
        "dfs_visitor.h",
        "function.h",
        "function_base.h",
        "instantiation.h",
        "ir_annotator.h",
        "lsb_or_msb.h",
        "node.h",
        "nodes.h",
        "package.h",
        "proc.h",
        "proc_instantiation.h",
        "topo_sort.h",
        "verify_node.h",
    ],
    deps = [
        ":bits",
        ":change_listener",
        ":channel",
        ":channel_ops",
        ":foreign_function_data_cc_proto",
        ":format_strings",
        ":ir_scanner",
        ":name_uniquer",
        ":op",
        ":register",
        ":source_location",
        ":state_element",
        ":transform_metrics_cc_proto",
        ":type",
        ":type_manager",
        ":unwrapping_iterator",
        ":value",
        ":value_utils",
        ":xls_type_cc_proto",
        "//xls/codegen:module_signature_cc_proto",
        "//xls/common:attribute_data",
        "//xls/common:indent",
        "//xls/common:iterator_range",
        "//xls/common:math_util",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:algorithm",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/container:linked_hash_map",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:vlog_is_on",
        "@abseil-cpp//absl/random:bit_gen_ref",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:optional_ref",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
        "@cppitertools",
        "@protobuf",
        "@re2",
    ],
)

cc_test(
    name = "nodes_test",
    srcs = ["nodes_test.cc"],
    deps = [
        ":ir",
        ":op",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/algorithm:container",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "op_test",
    srcs = ["op_test.cc"],
    deps = [
        ":op",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "verifier",
    srcs = ["verifier.cc"],
    hdrs = ["verifier.h"],
    deps = [
        ":block_elaboration",
        ":channel",
        ":code_template",
        ":ir",
        ":ir_scanner",
        ":node_util",
        ":op",
        ":proc_elaboration",
        ":register",
        ":source_location",
        ":type",
        "//xls/common/logging:log_lines",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/passes:node_dependency_analysis",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
        "@re2",
    ],
)

cc_test(
    name = "topo_sort_test",
    srcs = ["topo_sort_test.cc"],
    tags = ["xls_benchmark"],
    deps = [
        ":benchmark_support",
        ":bits",
        ":function_builder",
        ":ir",
        ":ir_parser",
        ":ir_test_base",
        ":op",
        ":source_location",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
        "@google_benchmark//:benchmark",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "function_builder",
    srcs = [
        "function_builder.cc",
        "scheduled_builder.cc",
    ],
    hdrs = [
        "function_builder.h",
        "scheduled_builder.h",
    ],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":foreign_function_data_cc_proto",
        ":format_strings",
        ":ir",
        ":node_util",
        ":op",
        ":register",
        ":source_location",
        ":state_element",
        ":type",
        ":value",
        ":value_builder",
        ":verifier",
        "//xls/common:symbolized_stacktrace",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/memory",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "function_builder_test",
    srcs = [
        "function_builder_test.cc",
        "scheduled_builder_test.cc",
    ],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":format_preference",
        ":format_strings",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_test_base",
        ":node_util",
        ":op",
        ":register",
        ":source_location",
        ":type",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "source_location",
    hdrs = [
        "fileno.h",
        "source_location.h",
    ],
    deps = [
        "//xls/common:strong_int",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "ir_resource_limits",
    hdrs = ["ir_resource_limits.h"],
)

cc_test(
    name = "ir_resource_limits_test",
    size = "small",
    srcs = ["ir_resource_limits_test.cc"],
    deps = [
        ":ir_resource_limits",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "ir_scanner",
    srcs = ["ir_scanner.cc"],
    hdrs = ["ir_scanner.h"],
    deps = [
        ":bits",
        ":number_parser",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "ir_scanner_test",
    srcs = ["ir_scanner_test.cc"],
    deps = [
        ":ir_scanner",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "ir_parser",
    srcs = ["ir_parser.cc"],
    hdrs = ["ir_parser.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":channel",
        ":channel_ops",
        ":code_template",
        ":foreign_function_data_cc_proto",
        ":format_strings",
        ":function_builder",
        ":ir",
        ":ir_resource_limits",
        ":ir_scanner",
        ":number_parser",
        ":op",
        ":register",
        ":source_location",
        ":state_element",
        ":type",
        ":value",
        ":verifier",
        ":xls_ir_interface_cc_proto",
        "//xls/codegen:module_signature",
        "//xls/codegen:module_signature_cc_proto",
        "//xls/common:attribute_data",
        "//xls/common:math_util",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
        "@protobuf",
    ],
)

cc_test(
    name = "ir_parser_test",
    size = "small",
    srcs = ["ir_parser_test.cc"],
    deps = [
        ":bits",
        ":bits_ops",
        ":channel",
        ":channel_ops",
        ":ir",
        ":ir_parser",
        ":op",
        ":register",
        ":source_location",
        ":state_element",
        ":type",
        ":value",
        ":xls_ir_interface_cc_proto",
        "//xls/common:attribute_data",
        "//xls/common:source_location",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
        "@protobuf",
    ],
)

cc_test(
    name = "ir_parser_error_test",
    size = "small",
    srcs = ["ir_parser_error_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":ir",
        ":ir_parser",
        ":op",
        ":type",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "ir_parser_round_trip_test",
    size = "small",
    srcs = ["ir_parser_round_trip_test.cc"],
    data = glob([
        "testdata/ir_parser_round_trip_test_*.ir",
    ]),
    deps = [
        ":ir",
        ":ir_parser",
        ":verifier",
        "//xls/common:golden_files",
        "//xls/common:source_location",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/fuzzer/ir_fuzzer:ir_fuzz_domain",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "package_test",
    size = "small",
    srcs = ["package_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_test_base",
        ":name_uniquer",
        ":source_location",
        ":type",
        ":value",
        ":xls_type_cc_proto",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "node_util_test",
    size = "small",
    srcs = ["node_util_test.cc"],
    data = glob(["testdata/node_util_test_*.ir"]),
    deps = [
        ":bits",
        ":bits_ops",
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":fuzz_type_domain",
        ":ir",
        ":ir_matcher",
        ":ir_test_base",
        ":node_util",
        ":op",
        ":register",
        ":source_location",
        ":ternary",
        ":type_manager",
        ":value",
        ":value_builder",
        ":value_test_util",
        ":value_utils",
        ":xls_type_cc_proto",
        "//xls/common:golden_files",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "//xls/passes:optimization_pass",
        "//xls/passes:pass_base",
        "//xls/solvers:ir_equivalence_testutils",
        "//xls/solvers:prover_matchers",
        "//xls/solvers:solver",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "ir_test_base",
    testonly = True,
    srcs = ["ir_test_base.cc"],
    hdrs = ["ir_test_base.h"],
    deps = [
        ":bits",
        ":ir",
        ":ir_parser",
        ":op",
        ":ternary",
        ":type",
        ":value",
        ":verifier",
        "@googletest//:gtest",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "//xls/estimators/delay_model:delay_estimator",
        # Just pull in all the delay models for convenience.
        "//xls/estimators/delay_model/models",  # buildcleaner: keep
    ],
)

cc_test(
    name = "dfs_visitor_test",
    srcs = ["dfs_visitor_test.cc"],
    deps = [
        ":ir",
        ":ir_test_base",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "verifier_test",
    srcs = ["verifier_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":source_location",
        ":type",
        ":value",
        ":verifier",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "value",
    srcs = ["value.cc"],
    hdrs = ["value.h"],
    deps = [
        ":bit_push_buffer",
        ":bits",
        ":bits_ops",
        ":format_preference",
        ":xls_type_cc_proto",
        ":xls_value_cc_proto",
        "//xls/common:math_util",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "value_utils",
    srcs = ["value_utils.cc"],
    hdrs = ["value_utils.h"],
    deps = [
        ":bits",
        ":format_preference",
        ":type",
        ":value",
        "//xls/common:bits_util",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_test(
    name = "value_test",
    srcs = ["value_test.cc"],
    shard_count = 2,
    deps = [
        ":bit_push_buffer",
        ":bits",
        ":ir_parser",
        ":type",
        ":type_manager",
        ":value",
        ":value_utils",
        ":xls_value_cc_proto",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
        "@protobuf",
    ],
)

cc_test(
    name = "node_test",
    srcs = ["node_test.cc"],
    deps = [
        ":bits",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_test_base",
        ":op",
        ":source_location",
        ":state_element",
        ":value",
        ":verifier",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "function_test",
    srcs = ["function_test.cc"],
    deps = [
        ":bits",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":node_util",
        ":op",
        ":source_location",
        ":type",
        ":value",
        "//xls/common:attribute_data",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "ir_test_base_test",
    srcs = ["ir_test_base_test.cc"],
    deps = [
        ":ir",
        ":ir_test_base",
        ":ternary",
        ":type",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/data_structures:leaf_type_tree",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "value_test_util_test",
    srcs = ["value_test_util_test.cc"],
    deps = [
        ":bits",
        ":value",
        ":value_test_util",
        "//xls/common:proto_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "type_test",
    srcs = ["type_test.cc"],
    deps = [
        ":type",
        ":type_manager",
        ":xls_type_cc_proto",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "format_preference",
    srcs = ["format_preference.cc"],
    hdrs = ["format_preference.h"],
    deps = [
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "format_preference_test",
    srcs = ["format_preference_test.cc"],
    deps = [
        ":format_preference",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "format_strings",
    srcs = ["format_strings.cc"],
    hdrs = ["format_strings.h"],
    deps = [
        ":format_preference",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "format_strings_test",
    srcs = ["format_strings_test.cc"],
    deps = [
        ":format_preference",
        ":format_strings",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "value_test_util",
    testonly = True,
    srcs = ["value_test_util.cc"],
    hdrs = ["value_test_util.h"],
    deps = [
        ":bits",
        ":bits_test_utils",
        ":fuzz_type_domain",
        ":type",
        ":type_manager",
        ":value",
        ":value_flattening",
        ":xls_ir_interface_cc_proto",
        ":xls_type_cc_proto",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

filegroup(
    name = "templates",
    srcs = glob(["*.tmpl"]),
)

cc_library(
    name = "number_parser",
    srcs = ["number_parser.cc"],
    hdrs = ["number_parser.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":format_preference",
        "//xls/common:string_to_int",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_library(
    name = "bits_ops",
    srcs = ["bits_ops.cc"],
    hdrs = ["bits_ops.h"],
    visibility = ["//xls:xls_users"],
    deps = [
        ":big_int",
        ":bits",
        ":format_preference",
        ":op",
        "//xls/common:bits_util",
        "//xls/common:math_util",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "node_util",
    srcs = ["node_util.cc"],
    hdrs = ["node_util.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":channel",
        ":ir",
        ":op",
        ":register",
        ":source_location",
        ":ternary",
        ":type",
        ":type_manager",
        ":value",
        ":value_utils",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:inline_bitmap",
        "//xls/data_structures:leaf_type_tree",
        "//xls/passes:query_engine",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_library(
    name = "big_int",
    srcs = ["big_int.cc"],
    hdrs = ["big_int.h"],
    deps = [
        ":bits",
        "//xls/common:bits_util",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@boringssl//:crypto",
    ],
)

cc_test(
    name = "number_parser_test",
    srcs = ["number_parser_test.cc"],
    deps = [
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        ":format_preference",
        ":number_parser",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "big_int_test",
    srcs = ["big_int_test.cc"],
    deps = [
        ":big_int",
        ":bits",
        ":bits_ops",
        ":format_preference",
        ":number_parser",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "bits_ops_test",
    srcs = [
        "bits_ops_test.cc",
    ],
    shard_count = 2,
    tags = ["xls_benchmark"],
    deps = [
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        ":format_preference",
        ":number_parser",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/data_structures:inline_bitmap",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/strings",
        "@google_benchmark//:benchmark",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "caret_test",
    srcs = ["caret_test.cc"],
    deps = [
        ":caret",
        ":ir",
        ":source_location",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:temp_file",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/strings:str_format",
        "@googletest//:gtest",
    ],
)

proto_library(
    name = "xls_value_proto",
    srcs = ["xls_value.proto"],
    option_deps = ["@protobuf//:cpp_features_proto"],
    visibility = ["//xls:xls_users"],
)

cc_proto_library(
    name = "xls_value_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":xls_value_proto"],
)

py_proto_library(
    name = "xls_value_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":xls_value_proto"],
)

proto_library(
    name = "evaluator_result_proto",
    srcs = ["evaluator_result.proto"],
    option_deps = ["@protobuf//:cpp_features_proto"],
    deps = [":xls_value_proto"],
)

cc_proto_library(
    name = "evaluator_result_cc_proto",
    deps = [":evaluator_result_proto"],
)

py_proto_library(
    name = "evaluator_result_py_pb2",
    deps = [":evaluator_result_proto"],
)

proto_library(
    name = "xls_type_proto",
    srcs = ["xls_type.proto"],
    visibility = ["//xls:xls_users"],
)

cc_proto_library(
    name = "xls_type_cc_proto",
    visibility = ["//xls:xls_users"],
    deps = [":xls_type_proto"],
)

py_proto_library(
    name = "xls_type_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":xls_type_proto"],
)

proto_library(
    name = "xls_ir_interface_proto",
    srcs = ["xls_ir_interface.proto"],
    option_deps = ["@protobuf//:cpp_features_proto"],
    deps = [
        ":xls_type_proto",
        ":xls_value_proto",
    ],
)

cc_proto_library(
    name = "xls_ir_interface_cc_proto",
    deps = [":xls_ir_interface_proto"],
)

py_proto_library(
    name = "xls_ir_interface_py_pb2",
    deps = [":xls_ir_interface_proto"],
)

proto_library(
    name = "channel_proto",
    srcs = ["channel.proto"],
    option_deps = ["@protobuf//:cpp_features_proto"],
)

cc_proto_library(
    name = "channel_cc_proto",
    deps = [":channel_proto"],
)

py_proto_library(
    name = "channel_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":channel_proto"],
)

cc_library(
    name = "keyword_args",
    srcs = ["keyword_args.cc"],
    hdrs = ["keyword_args.h"],
    deps = [
        ":ir",
        ":value",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "unwrapping_iterator",
    hdrs = ["unwrapping_iterator.h"],
)

cc_library(
    name = "ir_matcher",
    testonly = True,
    srcs = ["ir_matcher.cc"],
    hdrs = ["ir_matcher.h"],
    deps = [
        ":bits",
        ":channel",
        ":format_preference",
        ":ir",
        ":ir_parser",
        ":op",
        ":state_element",
        ":type",
        ":value",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "abstract_evaluator",
    hdrs = ["abstract_evaluator.h"],
    deps = [
        ":bits",
        ":bits_ops",
        "//xls/common:math_util",
        "@abseil-cpp//absl/functional:function_ref",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "abstract_node_evaluator",
    hdrs = ["abstract_node_evaluator.h"],
    deps = [
        ":bits",
        ":ir",
        ":op",
        ":type",
        ":value",
        ":value_utils",
        "//xls/common:math_util",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_test(
    name = "abstract_node_evaluator_test",
    srcs = ["abstract_node_evaluator_test.cc"],
    deps = [
        ":abstract_evaluator",
        ":abstract_node_evaluator",
        ":bits",
        ":function_builder",
        ":ir_test_base",
        ":value",
        ":value_builder",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "value_view",
    hdrs = ["value_view.h"],
    deps = [
        ":ir",
        ":type",
        "//xls/common:bits_util",
        "//xls/common:math_util",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/numeric:int128",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "value_view_utils",
    hdrs = ["value_view_utils.h"],
    deps = [
        ":value_view",
        "@abseil-cpp//absl/base",
    ],
)

cc_library(
    name = "channel_ops",
    srcs = ["channel_ops.cc"],
    hdrs = ["channel_ops.h"],
    deps = [
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
    ],
)

cc_library(
    name = "channel",
    srcs = ["channel.cc"],
    hdrs = ["channel.h"],
    deps = [
        ":channel_cc_proto",
        ":channel_ops",
        ":type",
        ":value",
        ":value_utils",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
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
    name = "name_uniquer",
    srcs = ["name_uniquer.cc"],
    hdrs = ["name_uniquer.h"],
    deps = [
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "value_view_test",
    srcs = ["value_view_test.cc"],
    deps = [
        ":bits",
        ":bits_ops",
        ":value",
        ":value_utils",
        ":value_view",
        "//xls/common:bits_util",
        "//xls/common:math_util",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "abstract_evaluator_test",
    srcs = ["abstract_evaluator_test.cc"],
    shard_count = 16,
    deps = [
        ":abstract_evaluator",
        ":big_int",
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "ir_matcher_test",
    srcs = ["ir_matcher_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":register",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "value_utils_test",
    srcs = ["value_utils_test.cc"],
    deps = [
        ":bits",
        ":ir",
        ":ir_parser",
        ":type",
        ":value",
        ":value_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/data_structures:leaf_type_tree",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "proc_test",
    srcs = ["proc_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_parser",
        ":ir_test_base",
        ":op",
        ":source_location",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "channel_test",
    srcs = ["channel_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_cc_proto",
        ":channel_ops",
        ":ir",
        ":ir_matcher",
        ":ir_parser",
        ":type",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "name_uniquer_test",
    srcs = ["name_uniquer_test.cc"],
    deps = [
        ":name_uniquer",
        "//xls/common:xls_gunit_main",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "block_test",
    srcs = ["block_test.cc"],
    data = glob([
        "testdata/block_test_*.ir",
        "testdata/scheduled_block_test_*.ir",
    ]),
    deps = [
        ":bits",
        ":channel",
        ":foreign_function_data_cc_proto",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_test_base",
        ":register",
        ":source_location",
        ":type",
        ":value",
        "//xls/common:golden_files",
        "//xls/common:visitor",
        "//xls/common:xls_gunit_main",
        "//xls/common/logging:log_lines",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "value_conversion_utils",
    srcs = ["value_conversion_utils.cc"],
    hdrs = ["value_conversion_utils.h"],
    deps = [
        ":bits",
        ":type",
        ":value",
        ":value_utils",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "value_builder",
    srcs = ["value_builder.cc"],
    hdrs = ["value_builder.h"],
    deps = [
        ":bits",
        ":value",
        "//xls/common:visitor",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@abseil-cpp//absl/types:variant",
    ],
)

cc_test(
    name = "value_builder_test",
    srcs = ["value_builder_test.cc"],
    deps = [
        ":bits",
        ":value",
        ":value_builder",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "elaboration",
    srcs = ["elaboration.cc"],
    hdrs = ["elaboration.h"],
    deps = [
        ":ir",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:core_headers",
    ],
)

cc_library(
    name = "block_elaboration",
    srcs = [
        "block_elaboration.cc",
        "elaborated_block_dfs_visitor.cc",
    ],
    hdrs = [
        "block_elaboration.h",
        "elaborated_block_dfs_visitor.h",
    ],
    deps = [
        ":channel",
        ":elaboration",
        ":ir",
        ":op",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:nullability",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/log:vlog_is_on",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "elaborated_block_dfs_visitor_test",
    srcs = ["elaborated_block_dfs_visitor_test.cc"],
    deps = [
        ":bits",
        ":block_elaboration",
        ":function_builder",
        ":ir",
        ":ir_parser",
        ":ir_test_base",
        ":source_location",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "proc_elaboration",
    srcs = ["proc_elaboration.cc"],
    hdrs = ["proc_elaboration.h"],
    deps = [
        ":channel",
        ":channel_ops",
        ":elaboration",
        ":ir",
        ":value",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/common/status:status_or_ref",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@or-tools//ortools/graph",
    ],
)

cc_library(
    name = "proc_conversion",
    srcs = ["proc_conversion.cc"],
    hdrs = ["proc_conversion.h"],
    deps = [
        ":channel",
        ":channel_ops",
        ":ir",
        ":node_util",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/container:btree",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "proc_conversion_test",
    srcs = ["proc_conversion_test.cc"],
    deps = [
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":proc_conversion",
        ":proc_elaboration",
        ":type",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "block_elaboration_test",
    srcs = ["block_elaboration_test.cc"],
    deps = [
        ":bits",
        ":block_elaboration",
        ":channel",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_parser",
        ":ir_test_base",
        ":op",
        ":source_location",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "proc_elaboration_test",
    srcs = ["proc_elaboration_test.cc"],
    data = [
        "//xls/examples:proc_network.ir",
        "//xls/examples:proc_network_proc_scoped.ir",
    ],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":proc_elaboration",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
        "@or-tools//ortools/graph:io",
    ],
)

cc_test(
    name = "call_graph_test",
    srcs = ["call_graph_test.cc"],
    data = glob([
        "testdata/call_graph_test_*.ir",
    ]),
    deps = [
        ":bits",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":proc_conversion",
        "//xls/common:xls_gunit_main",
        "//xls/common/file:filesystem",
        "//xls/common/file:get_runfile_path",
        "//xls/common/status:matchers",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "value_conversion_utils_test",
    srcs = ["value_conversion_utils_test.cc"],
    deps = [
        ":bits",
        ":ir",
        ":type",
        ":value",
        ":value_conversion_utils",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

proto_library(
    name = "ram_rewrite_proto",
    srcs = ["ram_rewrite.proto"],
    option_deps = [
        "@protobuf//:cpp_features_proto",
    ],
    deps = [
        ":xls_value_proto",
    ],
)

cc_proto_library(
    name = "ram_rewrite_cc_proto",
    deps = [":ram_rewrite_proto"],
)

py_proto_library(
    name = "ram_rewrite_py_pb2",
    visibility = ["//xls:xls_users"],
    deps = [":ram_rewrite_proto"],
)

cc_library(
    name = "fuzz_type_domain",
    testonly = True,
    srcs = ["fuzz_type_domain.cc"],
    hdrs = ["fuzz_type_domain.h"],
    deps = [
        ":xls_type_cc_proto",
        "//xls/common:math_util",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/log:check",
    ],
)

cc_test(
    name = "fuzz_type_domain_test",
    srcs = ["fuzz_type_domain_test.cc"],
    deps = [
        ":fuzz_type_domain",
        ":xls_type_cc_proto",
        "//xls/common:xls_gunit_main",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "proc_testutils",
    srcs = ["proc_testutils.cc"],
    hdrs = ["proc_testutils.h"],
    deps = [
        ":bits",
        ":channel",
        ":function_builder",
        ":ir",
        ":name_uniquer",
        ":node_util",
        ":proc_elaboration",
        ":source_location",
        ":state_element",
        ":type",
        ":value",
        ":value_utils",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/interpreter:channel_queue",
        "//xls/interpreter:evaluator_options",
        "//xls/interpreter:observer",
        "//xls/interpreter:proc_evaluator",
        "//xls/interpreter:proc_interpreter",
        "//xls/passes:dce_pass",
        "//xls/passes:inlining_pass",
        "//xls/passes:optimization_pass",
        "//xls/passes:pass_base",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_test(
    name = "proc_testutils_test",
    srcs = ["proc_testutils_test.cc"],
    deps = [
        ":bits",
        ":channel_ops",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":proc_testutils",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/solvers:ir_equivalence",
        "//xls/solvers:ir_equivalence_testutils",
        "//xls/solvers:prover_matchers",
        "//xls/solvers:solver",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "clone_package",
    srcs = ["clone_package.cc"],
    hdrs = ["clone_package.h"],
    deps = [
        ":channel",
        ":ir",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:optional_ref",
    ],
)

cc_test(
    name = "clone_package_test",
    srcs = ["clone_package_test.cc"],
    deps = [
        ":bits",
        ":channel",
        ":channel_ops",
        ":clone_package",
        ":function_builder",
        ":ir",
        ":ir_matcher",
        ":ir_test_base",
        ":proc_testutils",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/solvers:ir_equivalence",
        "//xls/solvers:prover_matchers",
        "@abseil-cpp//absl/status:status_matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "op_list",
    hdrs = ["op_list.h"],
    visibility = ["//xls:xls_internal"],
)

cc_library(
    name = "change_listener",
    hdrs = ["change_listener.h"],
    deps = ["@abseil-cpp//absl/types:span"],
)

proto_library(
    name = "xls_op_name_proto",
    srcs = ["xls_op_name.proto"],
    option_deps = ["@protobuf//:cpp_features_proto"],
)

cc_proto_library(
    name = "xls_op_name_cc_proto",
    deps = [":xls_op_name_proto"],
)

py_proto_library(
    name = "xls_op_name_py_pb2",
    deps = [":xls_op_name_proto"],
)

cc_binary(
    name = "generate_op_name_proto_main",
    srcs = ["generate_op_name_proto_main.cc"],
    deps = [
        ":op_list",
        ":xls_op_name_cc_proto",
        "//xls/common:init_xls",
        "@protobuf",
        "@protobuf//src/google/protobuf/io",
    ],
)

genrule_wrapper(
    name = "generate_op_name_representations_proto",
    srcs = [],
    outs = ["op_name_representations.textproto"],
    cmd = "$(location :generate_op_name_proto_main) > $(OUTS)",
    tools = [
        ":generate_op_name_proto_main",
    ],
)

filegroup(
    name = "op_name_representations_proto",
    srcs = ["op_name_representations.textproto"],
    visibility = ["//xls/synthesis:__subpackages__"],
)

cc_library(
    name = "partial_info",
    srcs = ["partial_information.cc"],
    hdrs = ["partial_information.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":interval",
        ":interval_ops",
        ":interval_set",
        ":ternary",
        "//xls/passes:ternary_evaluator",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_library(
    name = "partial_information_test_utils",
    testonly = True,
    hdrs = ["partial_information_test_utils.h"],
    deps = [
        ":bits",
        ":bits_test_utils",
        ":interval_set",
        ":interval_set_test_utils",
        ":partial_info",
        ":ternary",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/log:check",
    ],
)

cc_test(
    name = "partial_information_test",
    srcs = ["partial_information_test.cc"],
    shard_count = 7,
    deps = [
        ":bits",
        ":bits_ops",
        ":interval",
        ":interval_ops",
        ":interval_set",
        ":interval_set_test_utils",
        ":number_parser",
        ":partial_info",
        ":partial_information_test_utils",
        ":ternary",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "partial_ops",
    srcs = ["partial_ops.cc"],
    hdrs = ["partial_ops.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":interval",
        ":interval_ops",
        ":interval_set",
        ":partial_info",
        ":ternary",
        "//xls/common:math_util",
        "//xls/passes:ternary_evaluator",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/types:span",
    ],
)

cc_test(
    name = "partial_ops_test",
    srcs = ["partial_ops_test.cc"],
    shard_count = 16,
    deps = [
        ":bits",
        ":bits_ops",
        ":bits_test_utils",
        ":interval_set",
        ":interval_set_test_utils",
        ":partial_info",
        ":partial_information_test_utils",
        ":partial_ops",
        ":ternary",
        "//xls/common:math_util",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "value_flattening",
    srcs = ["value_flattening.cc"],
    hdrs = ["value_flattening.h"],
    deps = [
        ":bits",
        ":bits_ops",
        ":ir",
        ":type",
        ":value",
        ":xls_type_cc_proto",
        "//xls/common/status:status_macros",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "value_flattening_test",
    srcs = ["value_flattening_test.cc"],
    deps = [
        ":bits",
        ":ir",
        ":ir_test_base",
        ":type",
        ":value",
        ":value_flattening",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@googletest//:gtest",
    ],
)

cc_library(
    name = "block_testutils",
    srcs = ["block_testutils.cc"],
    hdrs = ["block_testutils.h"],
    deps = [
        ":bits",
        ":channel",
        ":function_builder",
        ":ir",
        ":register",
        ":source_location",
        ":value",
        ":value_utils",
        "//xls/common/status:ret_check",
        "//xls/common/status:status_macros",
        "//xls/passes:dce_pass",
        "//xls/passes:optimization_pass",
        "//xls/passes:pass_base",
        "@abseil-cpp//absl/algorithm:container",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@cppitertools",
    ],
)

cc_test(
    name = "block_testutils_test",
    srcs = ["block_testutils_test.cc"],
    deps = [
        ":bits",
        ":block_testutils",
        ":function_builder",
        ":ir",
        ":ir_test_base",
        ":register",
        ":value",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/solvers:ir_equivalence",
        "//xls/solvers:prover_matchers",
        "//xls/solvers:solver",
        "//xls/solvers:z3_ir_translator",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/strings",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "ir_annotator_test",
    srcs = ["ir_annotator_test.cc"],
    deps = [
        ":ir",
        ":ir_test_base",
        ":op",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/container:flat_hash_set",
        "@googletest//:gtest",
    ],
)
