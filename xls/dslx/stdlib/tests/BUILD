# Copyright 2024 The XLS Authors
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

# Integration tests for the generated JIT wrapper being invoked from C++ code.

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load(
    "//xls/build_rules:xls_build_defs.bzl",
    "cc_xls_ir_wrapper",
    "xls_dslx_fmt_test",
    "xls_dslx_opt_ir",
    "xls_dslx_prove_quickcheck_test",
    "xls_dslx_test",
)

package(
    default_applicable_licenses = ["//:license"],
    default_visibility = ["//xls:xls_internal"],
    features = [
        "layering_check",
        "parse_headers",
    ],
    licenses = ["notice"],  # Apache 2.0
)

xls_dslx_opt_ir(
    name = "umul_with_overflow_21_21_18",
    srcs = ["umul_instances.x"],
    dslx_top = "umul_with_overflow_21_21_18",
    ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
)

xls_dslx_fmt_test(
    name = "umul_instances_dslx_fmt_test",
    src = "umul_instances.x",
)

cc_xls_ir_wrapper(
    name = "umul_with_overflow_21_21_18_jit_wrapper",
    src = ":umul_with_overflow_21_21_18",
    jit_wrapper_args = {
        "class_name": "UmulWithOverflow212118",
        "function": "umul_with_overflow_21_21_18",
        "namespace": "xls::test",
    },
)

xls_dslx_opt_ir(
    name = "umul_with_overflow_35_32_18",
    srcs = ["umul_instances.x"],
    dslx_top = "umul_with_overflow_35_32_18",
    ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
)

cc_xls_ir_wrapper(
    name = "umul_with_overflow_35_32_18_jit_wrapper",
    src = ":umul_with_overflow_35_32_18",
    jit_wrapper_args = {
        "class_name": "UmulWithOverflow353218",
        "function": "umul_with_overflow_35_32_18",
        "namespace": "xls::test",
    },
)

cc_test(
    name = "umul_with_overflow_test",
    srcs = ["umul_with_overflow_test.cc"],
    deps = [
        ":umul_with_overflow_21_21_18_jit_wrapper",
        ":umul_with_overflow_35_32_18_jit_wrapper",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "//xls/ir:value_view",
        "@googletest//:gtest",
    ],
)

# Run localy with
#  bazel test -c opt ///xls/tests/umul_with_overflow:umul_with_overflow_long_test --test_timeout=20000
# Takes ~2hr to complete.
cc_test(
    name = "umul_with_overflow_long_test",
    srcs = ["umul_with_overflow_long_test.cc"],
    shard_count = 50,
    tags = [
        "local",
        "manual",
        "optonly",
    ],
    deps = [
        ":umul_with_overflow_21_21_18_jit_wrapper",
        ":umul_with_overflow_35_32_18_jit_wrapper",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/ir:value_view",
        "@abseil-cpp//absl/strings:str_format",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "float32_add_jit_wrapper_test",
    srcs = ["float32_add_jit_wrapper_test.cc"],
    deps = [
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx/stdlib:float32_add_jit_wrapper",
        "//xls/ir:value",
        "//xls/ir:value_utils",
        "@googletest//:gtest",
    ],
)

cc_test(
    name = "float32_add_test_cc",
    srcs = ["float32_add_test.cc"],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_add_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "float32_mul_test_cc",
    srcs = ["float32_mul_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_mul.ir",
        "//xls/dslx/stdlib:float32_mul.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_mul_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "bfloat16_mul_test_cc",
    srcs = ["bfloat16_mul_test.cc"],
    data = [
        "//xls/dslx/stdlib:bfloat16_mul.ir",
        "//xls/dslx/stdlib:bfloat16_mul.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:bfloat16_mul_jit_wrapper",
        "//xls/ir:bits",
        "//xls/ir:value",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@eigen",
    ],
)

xls_dslx_test(
    name = "float32_downcast_test",
    srcs = ["float32_downcast_test.x"],
)

xls_dslx_opt_ir(
    name = "float32_downcast",
    srcs = ["float32_downcast_test.x"],
    dslx_top = "f64_to_f32",
    ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
    ir_file = "float32_downcast.ir",
    opt_ir_file = "float32_downcast.opt.ir",
)

cc_xls_ir_wrapper(
    name = "float32_downcast_jit_wrapper",
    src = ":float32_downcast",
    enable_llvm_coverage = True,
    jit_wrapper_args = {
        "class_name": "F64ToF32",
        "namespace": "xls::fp",
    },
)

cc_test(
    name = "float32_downcast_test_cc",
    srcs = ["float32_downcast_test.cc"],
    tags = ["optonly"],
    deps = [
        ":float32_downcast_jit_wrapper",
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "@abseil-cpp//absl/base",
        "@googletest//:gtest",
    ],
)

xls_dslx_test(
    name = "float32_upcast_test",
    srcs = ["float32_upcast_test.x"],
)

xls_dslx_opt_ir(
    name = "float32_upcast",
    srcs = ["float32_upcast_test.x"],
    dslx_top = "f32_to_f64",
    ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
    ir_file = "float32_upcast.ir",
    opt_ir_file = "float32_upcast.opt.ir",
)

cc_xls_ir_wrapper(
    name = "float32_upcast_jit_wrapper",
    src = ":float32_upcast",
    jit_wrapper_args = {
        "class_name": "F32ToF64",
        "namespace": "xls::fp",
    },
)

cc_test(
    name = "float32_upcast_test_cc",
    srcs = ["float32_upcast_test.cc"],
    data = [
        ":float32_upcast.ir",
        ":float32_upcast.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        ":float32_upcast_jit_wrapper",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

xls_dslx_test(
    name = "apfloat_dslx_test",
    srcs = ["apfloat_test.x"],
    dslx_test_args = {"compare": "jit"},
    deps = ["//xls/dslx/stdlib:apfloat_dslx"],
)

xls_dslx_prove_quickcheck_test(
    name = "apfloat_dslx_prove_quickcheck_test",
    srcs = ["apfloat_test.x"],
    deps = ["//xls/dslx/stdlib:apfloat_dslx"],
)

xls_dslx_fmt_test(
    name = "apfloat_test_dslx_fmt_test",
    src = "apfloat_test.x",
    opportunistic_postcondition = True,
)

xls_dslx_test(
    name = "round_dslx_test",
    srcs = ["round_tests.x"],
    dslx_test_args = {
        "lower_to_ir": "false",
    },
    deps = ["//xls/dslx/stdlib:round_dslx"],
)

cc_test(
    name = "float32_test",
    srcs = ["float32_test.cc"],
    tags = ["optonly"],
    deps = [
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/dslx/stdlib:float32_from_int32_wrapper",
        "//xls/dslx/stdlib:float32_to_int32_wrapper",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/random",
        "@googletest//:gtest",
    ],
)

# TODO(rspringer): Takes too long to run in normal testing.
cc_binary(
    name = "float32_add_bounds",
    srcs = ["float32_add_bounds.cc"],
    data = [
        "//xls/dslx/stdlib:float32_add.ir",
        "//xls/dslx/stdlib:float32_add.opt.ir",
    ],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/file:get_runfile_path",
        "//xls/common/status:status_macros",
        "//xls/dslx:virtualizable_file_system",
        "//xls/ir",
        "//xls/ir:ir_parser",
        "//xls/solvers:z3_ir_translator",
        "//xls/solvers:z3_utils",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/time",
        "@z3//:api",
    ],
)

cc_test(
    name = "float32_fma_test",
    srcs = ["float32_fma_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_fma.ir",
        "//xls/dslx/stdlib:float32_fma.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common/status:status_macros",
        "//xls/dslx/stdlib:float32_fma_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "float32_ldexp_test_cc",
    srcs = ["float32_ldexp_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_ldexp.ir",
        "//xls/dslx/stdlib:float32_ldexp.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_ldexp_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "float32_fast_rsqrt_test_cc",
    srcs = ["float32_fast_rsqrt_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_fast_rsqrt.ir",
        "//xls/dslx/stdlib:float32_fast_rsqrt.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_fast_rsqrt_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_library(
    name = "float32_test_utils",
    testonly = True,
    hdrs = ["float32_test_utils.h"],
    deps = [
        "@abseil-cpp//absl/base",
    ],
)

cc_test(
    name = "float64_add_test_cc",
    srcs = ["float64_add_test.cc"],
    data = [
        "//xls/dslx/stdlib:float64_add.ir",
        "//xls/dslx/stdlib:float64_add.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common:math_util",
        "//xls/dslx/stdlib:float64_add_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "float64_mul_test",
    srcs = ["float64_mul_test.cc"],
    data = [
        "//xls/dslx/stdlib:float64_mul.ir",
        "//xls/dslx/stdlib:float64_mul.opt.ir",
    ],
    # Flakes in fastbuild seen on 2021-06-04.
    tags = ["optonly"],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common:math_util",
        "//xls/dslx/stdlib:float64_mul_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "float64_fma_test",
    srcs = ["float64_fma_test.cc"],
    data = [
        "//xls/dslx/stdlib:float64_fma.ir",
        "//xls/dslx/stdlib:float64_fma.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/common:math_util",
        "//xls/common/status:status_macros",
        "//xls/dslx/stdlib:float64_fma_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:str_format",
    ],
)

cc_test(
    name = "float32_ceil_test_cc",
    srcs = ["float32_ceil_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_ceil.ir",
        "//xls/dslx/stdlib:float32_ceil.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_ceil_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "float32_floor_test_cc",
    srcs = ["float32_floor_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_floor.ir",
        "//xls/dslx/stdlib:float32_floor.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_floor_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

cc_test(
    name = "float32_trunc_test_cc",
    srcs = ["float32_trunc_test.cc"],
    data = [
        "//xls/dslx/stdlib:float32_trunc.ir",
        "//xls/dslx/stdlib:float32_trunc.opt.ir",
    ],
    tags = ["optonly"],
    deps = [
        ":float32_test_utils",
        "//xls/common:exit_status",
        "//xls/common:init_xls",
        "//xls/dslx/stdlib:float32_trunc_jit_wrapper",
        "//xls/tests:testbench",
        "//xls/tests:testbench_builder",
        "@abseil-cpp//absl/flags:flag",
        "@abseil-cpp//absl/status",
    ],
)

# bfloat16 comparison tests
BFLOAT16_CMP_TOPS = [
    "eq_2",
    "gt_2",
    "gte_2",
    "lt_2",
    "lte_2",
]

[
    [
        xls_dslx_opt_ir(
            name = "bfloat16_" + top,
            srcs = ["//xls/dslx/stdlib:bfloat16.x"],
            dslx_top = top,
            ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
        ),
        cc_xls_ir_wrapper(
            name = "bfloat16_" + top + "_jit_wrapper",
            src = ":bfloat16_" + top,
            jit_wrapper_args = {
                "class_name": "Bfloat16" + top.replace("_", " ").title().replace(" ", ""),
                "function": top,
                "namespace": "xls::dslx",
            },
        ),
    ]
    for top in BFLOAT16_CMP_TOPS
]

cc_test(
    name = "bfloat16_cmp_test",
    srcs = ["bfloat16_cmp_test.cc"],
    deps = [
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/ir:bits",
        "//xls/ir:value",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/status:statusor",
        "@eigen",
        "@googletest//:gtest",
    ] + [":bfloat16_" + top + "_jit_wrapper" for top in BFLOAT16_CMP_TOPS],
)

xls_dslx_opt_ir(
    name = "bfloat16_full_precision_mul",
    srcs = ["//xls/dslx/stdlib:bfloat16.x"],
    dslx_top = "full_precision_mul",
    ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
)

cc_xls_ir_wrapper(
    name = "bfloat16_full_precision_mul_jit_wrapper",
    src = ":bfloat16_full_precision_mul",
    jit_wrapper_args = {
        "class_name": "Bfloat16FullPrecisionMul",
        "function": "full_precision_mul",
        "namespace": "xls::dslx",
    },
)

cc_test(
    name = "bfloat16_full_precision_mul_test",
    srcs = ["bfloat16_full_precision_mul_test.cc"],
    deps = [
        ":bfloat16_full_precision_mul_jit_wrapper",
        "//xls/common:xls_gunit_main",
        "//xls/common/status:matchers",
        "//xls/ir:bits",
        "//xls/ir:bits_ops",
        "//xls/ir:value",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/random",
        "@abseil-cpp//absl/status:statusor",
        "@eigen",
        "@googletest//:gtest",
    ],
)

APFLOAT_FUZZ_TOPS = [
    ("e4m3_add", "E4M3Add"),
    ("e4m3_mul", "E4M3Mul"),
    ("e4m3_fma", "E4M3Fma"),
    ("e4m3_from_s64_rne", "E4M3FromS64Rne"),
    ("e4m3_from_s64_rz", "E4M3FromS64Rz"),
    ("bf16_add", "Bf16Add"),
    ("bf16_add_lza", "Bf16AddLza"),
    ("bf16_sub", "Bf16Sub"),
    ("bf16_mul", "Bf16Mul"),
    ("bf16_fma", "Bf16Fma"),
    ("bf16_ldexp", "Bf16Ldexp"),
    ("bf16_from_s32_rne", "Bf16FromS32Rne"),
    ("bf16_from_s32_rz", "Bf16FromS32Rz"),
    ("bf16_to_s32", "Bf16ToS32"),
    ("bf16_to_u32", "Bf16ToU32"),
    ("bf16_cmp", "Bf16Cmp"),
    ("bf16_ceil_with_denorms", "Bf16CeilWithDenorms"),
    ("bf16_ceil_daz", "Bf16CeilDaz"),
    ("bf16_floor_with_denorms", "Bf16FloorWithDenorms"),
    ("bf16_floor_daz", "Bf16FloorDaz"),
    ("bf16_trunc", "Bf16Trunc"),
    ("bf16_round_rne", "Bf16RoundRne"),
    ("bf16_round_rna", "Bf16RoundRna"),
    ("hf16_add", "Hf16Add"),
    ("hf16_mul", "Hf16Mul"),
    ("hf16_fma", "Hf16Fma"),
    ("hf16_from_s32_rne", "Hf16FromS32Rne"),
    ("hf16_from_s32_rz", "Hf16FromS32Rz"),
    ("f32_add", "F32Add"),
    ("f32_add_lza", "F32AddLza"),
    ("f32_mul", "F32Mul"),
    ("f32_fma", "F32Fma"),
    ("f32_ldexp", "F32Ldexp"),
    ("f32_from_s64_rne", "F32FromS64Rne"),
    ("f32_from_s64_rz", "F32FromS64Rz"),
    ("f32_to_s32", "F32ToS32"),
    ("f32_to_u32", "F32ToU32"),
    ("f32_cast_to_fixed_s32", "F32CastToFixedS32"),
    ("f32_from_int32", "F32FromInt32"),
    ("f32_from_uint32", "F32FromUint32"),
    ("f32_fast_rsqrt", "F32FastRsqrt"),
    ("f32_to_bf16_downcast_rne", "F32ToBf16DowncastRne"),
    ("f32_to_bf16_downcast_rna", "F32ToBf16DowncastRna"),
    ("f32_to_hf16_downcast_rne", "F32ToHf16DowncastRne"),
    ("f32_to_hf16_downcast", "F32ToHf16Downcast"),
    ("bf16_to_f32_upcast_denorms", "Bf16ToF32UpcastDenorms"),
    ("bf16_to_f32_upcast_daz", "Bf16ToF32UpcastDaz"),
    ("hf16_to_f32_upcast_denorms", "Hf16ToF32UpcastDenorms"),
    ("f64_add", "F64Add"),
    ("f64_mul", "F64Mul"),
    ("f64_fma", "F64Fma"),
]

[
    [
        xls_dslx_opt_ir(
            name = "apfloat_fuzz_" + top,
            srcs = ["apfloat_fuzz_exports.x"],
            dslx_top = top,
            ir_conv_args = {"lower_to_proc_scoped_channels": "true"},
        ),
        cc_xls_ir_wrapper(
            name = "apfloat_fuzz_" + top + "_jit_wrapper",
            src = ":apfloat_fuzz_" + top,
            enable_llvm_coverage = True,
            jit_wrapper_args = {
                "class_name": class_name,
                "function": top,
                "namespace": "xls::dslx::apfloat_fuzz",
            },
        ),
    ]
    for (top, class_name) in APFLOAT_FUZZ_TOPS
]

xls_dslx_fmt_test(
    name = "apfloat_fuzz_exports_dslx_fmt_test",
    src = "apfloat_fuzz_exports.x",
)

cc_test(
    name = "apfloat_fuzz_test",
    srcs = ["apfloat_fuzz_test.cc"],
    shard_count = 9,
    deps = [
        "//xls/common:xls_gunit_main",
        "//xls/common/fuzzing:fuzztest",
        "//xls/common/status:matchers",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/base:no_destructor",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/strings:str_format",
        "@eigen",
        "@googletest//:gtest",
        "@llvm-project//llvm:Support",
    ] + [":apfloat_fuzz_" + top + "_jit_wrapper" for (top, _) in APFLOAT_FUZZ_TOPS],
)
