# Copyright 2026 The XLS Authors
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

"""Unit and analysis tests for XLS benchmark build rules."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts", "unittest")
load("//xls/build_rules:xls_codegen_rules.bzl", "xls_benchmark_verilog")
load("//xls/build_rules:xls_common_rules.bzl", "append_cmd_line_args_to")
load("//xls/build_rules:xls_providers.bzl", "CodegenInfo", "IrFileInfo")

def _append_cmd_line_args_to_test_impl(ctx):
    env = unittest.begin(ctx)
    asserts.equals(
        env,
        'my_tool --flag=1 "$@"',
        append_cmd_line_args_to("my_tool --flag=1"),
    )
    return unittest.end(env)

append_cmd_line_args_to_test = unittest.make(_append_cmd_line_args_to_test_impl)

def _get_script_content(env):
    actions = analysistest.target_actions(env)
    script_actions = [
        a
        for a in actions
        if any([o.basename.endswith(".sh") for o in a.outputs.to_list()])
    ]
    asserts.equals(env, 1, len(script_actions), "Expected exactly one .sh FileWrite action")
    return script_actions[0].content

def _benchmark_ir_script_test_impl(ctx):
    env = analysistest.begin(ctx)
    content = _get_script_content(env)
    asserts.false(
        env,
        "$*" in content,
        "Expected benchmark_ir script not to contain unquoted $*:\n" + content,
    )
    asserts.equals(
        env,
        1,
        content.count('"$@"'),
        'Expected benchmark_ir script to forward "$@" exactly once:\n' + content,
    )
    asserts.equals(
        env,
        1,
        content.count("$@"),
        "Expected benchmark_ir script to contain $@ only once (quoted):\n" + content,
    )
    return analysistest.end(env)

benchmark_ir_script_test = analysistest.make(_benchmark_ir_script_test_impl)

def _benchmark_verilog_script_test_impl(ctx):
    env = analysistest.begin(ctx)
    target = analysistest.target_under_test(env)
    content = _get_script_content(env)
    runfiles_paths = [
        f.short_path
        for f in target[DefaultInfo].default_runfiles.files.to_list()
    ]

    for expected in ctx.attr.expected_substrings:
        asserts.true(
            env,
            expected in content,
            "Expected '{}' in script:\n{}".format(expected, content),
        )
    for forbidden in ctx.attr.forbidden_substrings:
        asserts.false(
            env,
            forbidden in content,
            "Did not expect '{}' in script:\n{}".format(forbidden, content),
        )
    for suffix in ctx.attr.expected_runfile_suffixes:
        asserts.true(
            env,
            any([p.endswith(suffix) for p in runfiles_paths]),
            "Expected runfile ending with '{}' in {}".format(suffix, runfiles_paths),
        )
    return analysistest.end(env)

benchmark_verilog_script_test = analysistest.make(
    _benchmark_verilog_script_test_impl,
    attrs = {
        "expected_substrings": attr.string_list(),
        "forbidden_substrings": attr.string_list(),
        "expected_runfile_suffixes": attr.string_list(),
    },
)

def _fake_codegen_target_impl(ctx):
    opt_ir = ctx.actions.declare_file(ctx.label.name + ".opt.ir")
    block_ir = ctx.actions.declare_file(ctx.label.name + ".block.ir")
    verilog = ctx.actions.declare_file(ctx.label.name + ".sv")
    for f in (opt_ir, block_ir, verilog):
        ctx.actions.write(output = f, content = "")
    return [
        CodegenInfo(
            input_ir = IrFileInfo(ir_file = opt_ir),
            block_ir_file = block_ir,
            verilog_file = verilog,
            top = None,
            delay_model = "unit",
            generator = "combinational",
        ),
        DefaultInfo(files = depset([opt_ir, block_ir, verilog])),
    ]

_fake_codegen_target_top_none = rule(
    implementation = _fake_codegen_target_impl,
)

def benchmark_rules_test_suite(
        name,
        benchmark_ir_target,
        benchmark_verilog_no_top_target,
        benchmark_verilog_named_target,
        benchmark_verilog_proto_target):
    """Creates unit and analysis tests for benchmark build rules.

    Args:
      name: Name of the test suite.
      benchmark_ir_target: Label of an xls_benchmark_ir target to inspect.
      benchmark_verilog_no_top_target: Label of an xls_benchmark_verilog target
        whose verilog_target omits top/module_name.
      benchmark_verilog_named_target: Label of an xls_benchmark_verilog target
        whose verilog_target specifies module_name.
      benchmark_verilog_proto_target: Label of an xls_benchmark_verilog target
        whose verilog_target uses codegen_options_proto and
        scheduling_options_proto.
    """
    _fake_codegen_target_top_none(
        name = name + "_fake_codegen_top_none",
        tags = ["manual"],
    )
    xls_benchmark_verilog(
        name = name + "_fake_benchmark_verilog_top_none",
        verilog_target = ":" + name + "_fake_codegen_top_none",
        tags = ["manual"],
    )

    append_cmd_line_args_to_test(
        name = name + "_append_cmd_line_args_to_test",
    )
    benchmark_ir_script_test(
        name = name + "_benchmark_ir_script_test",
        target_under_test = benchmark_ir_target,
    )
    benchmark_verilog_script_test(
        name = name + "_benchmark_verilog_top_none_test",
        target_under_test = ":" + name + "_fake_benchmark_verilog_top_none",
        expected_substrings = [
            "--delay_model=unit",
            "--generator=combinational",
            ' "$@"',
        ],
        forbidden_substrings = ["--top="],
    )
    benchmark_verilog_script_test(
        name = name + "_benchmark_verilog_no_top_test",
        target_under_test = benchmark_verilog_no_top_target,
        expected_substrings = [
            "--ir_interface_proto=",
            ' "$@"',
        ],
        forbidden_substrings = ["--top="],
        expected_runfile_suffixes = [".interface.binpb"],
    )
    benchmark_verilog_script_test(
        name = name + "_benchmark_verilog_named_test",
        target_under_test = benchmark_verilog_named_target,
        expected_substrings = [
            "--top=add_one_named_module",
            "--module_name=add_one_named_module",
            "--ir_interface_proto=",
            ' "$@"',
        ],
        expected_runfile_suffixes = [".interface.binpb"],
    )
    benchmark_verilog_script_test(
        name = name + "_benchmark_verilog_proto_test",
        target_under_test = benchmark_verilog_proto_target,
        expected_substrings = [
            "--codegen_options_proto=",
            "--scheduling_options_proto=",
            ' "$@"',
        ],
        forbidden_substrings = [
            "--top=",
            "--ir_interface_proto=",
        ],
        expected_runfile_suffixes = [
            "add_one_pipeline_rtl_codegen.txtproto",
            "add_one_pipeline_rtl_scheduling.txtproto",
        ],
    )

    native.test_suite(
        name = name,
        tests = [
            ":" + name + "_append_cmd_line_args_to_test",
            ":" + name + "_benchmark_ir_script_test",
            ":" + name + "_benchmark_verilog_top_none_test",
            ":" + name + "_benchmark_verilog_no_top_test",
            ":" + name + "_benchmark_verilog_named_test",
            ":" + name + "_benchmark_verilog_proto_test",
        ],
    )
