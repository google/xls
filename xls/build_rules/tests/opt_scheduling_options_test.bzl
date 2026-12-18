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

"""Analysis tests verifying scheduling options wiring into OptimizeIR."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")

def _opt_scheduling_options_action_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = analysistest.target_actions(env)
    opt_actions = [a for a in actions if a.mnemonic == "OptimizeIR"]
    asserts.equals(env, 1, len(opt_actions), "Expected exactly one OptimizeIR action")
    if opt_actions:
        action = opt_actions[0]
        argv = action.argv
        expected_proto = ctx.file.expected_scheduling_options_proto
        if expected_proto:
            asserts.true(
                env,
                "--scheduling_options_proto" in argv,
                "Expected --scheduling_options_proto in OptimizeIR argv: %s" % argv,
            )
            if "--scheduling_options_proto" in argv:
                idx = argv.index("--scheduling_options_proto")
                asserts.true(
                    env,
                    idx + 1 < len(argv),
                    "Expected path argument after --scheduling_options_proto",
                )
                if idx + 1 < len(argv):
                    asserts.equals(env, expected_proto.path, argv[idx + 1])
            input_paths = [f.path for f in action.inputs.to_list()]
            asserts.true(
                env,
                expected_proto.path in input_paths,
                "Expected %s in OptimizeIR inputs" % expected_proto.path,
            )
        for flag in ctx.attr.expected_flags:
            asserts.true(
                env,
                flag in argv,
                "Expected %s in OptimizeIR argv: %s" % (flag, argv),
            )
    return analysistest.end(env)

opt_scheduling_options_action_test = analysistest.make(
    _opt_scheduling_options_action_test_impl,
    attrs = {
        "expected_flags": attr.string_list(default = []),
        "expected_scheduling_options_proto": attr.label(
            allow_single_file = True,
            default = None,
        ),
    },
)
