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

"""Build macros shared by ZSTD module packages."""

load("@rules_hdl//synthesis:build_defs.bzl", "synthesize_rtl")
load("//xls/build_rules:xls_build_defs.bzl", "xls_benchmark_synth")

def zstd_synthesize_and_benchmark(
        name,
        benchmark_name,
        deps,
        top_module,
        standard_cells,
        tags = None,
        benchmark_tags = None):
    """Declares paired `synthesize_rtl` and `xls_benchmark_synth` targets.

    Args:
      name: Name of the `synthesize_rtl` target.
      benchmark_name: Name of the `xls_benchmark_synth` target.
      deps: Verilog library targets to synthesize.
      top_module: Name of the top-level module to synthesize.
      standard_cells: Standard-cell library target label.
      tags: Optional tags for `synthesize_rtl`. Defaults to `["manual"]`.
      benchmark_tags: Optional tags for `xls_benchmark_synth`. Defaults to
        `tags`.
    """
    synth_tags = tags if tags != None else ["manual"]
    synthesize_rtl(
        name = name,
        deps = deps,
        top_module = top_module,
        standard_cells = standard_cells,
        tags = synth_tags,
    )
    xls_benchmark_synth(
        name = benchmark_name,
        deps = deps,
        top_module = top_module,
        standard_cells = standard_cells,
        synth_target = ":" + name,
        tags = benchmark_tags if benchmark_tags != None else synth_tags,
    )
