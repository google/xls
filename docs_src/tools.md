# XLS Tools

An index of XLS command-line and developer tools.

## [`bdd_stats`](https://github.com/google/xls/tree/main/xls/dev_tools/bdd_stats.cc) {#bdd-stats}

Constructs a binary decision diagram (BDD) using a given XLS function and prints
various statistics about the BDD. BDD construction can be very slow in
pathological cases and this utility is useful for identifying the underlying
causes. Accepts arbitrary IR as input or a benchmark specified by name.

## [`benchmark_main`](https://github.com/google/xls/tree/main/xls/dev_tools/benchmark_main.cc) {#benchmark-main}

Prints numerous metrics and other information about an XLS IR file including:
total delay, critical path, codegen information, optimization time, etc. This
tool may be run against arbitrary IR not just the fixed set of XLS benchmarks.
The output of this tool is scraped by `run_benchmarks` to construct a table
comparing metrics against a mint CL across the benchmark suite.

## [`block_to_verilog_main`](https://github.com/google/xls/tree/main/xls/tools/block_to_verilog_main.cc) {#block-to-verilog-main}

Lowers a XLS IR file containing a block into Verilog. This the final step of
what `codegen_main` performs. This tool accepts the same codegen options as
`codegen_main`.

## [`booleanify_main`](https://github.com/google/xls/tree/main/xls/dev_tools/booleanify_main.cc) {#booleanify-main}

Rewrites an XLS IR function in terms of its ops' fundamental AND/OR/NOT
constituents, i.e., makes all operations boolean, thus it's "booleanifying" the
function.

## [`codegen_main`](https://github.com/google/xls/tree/main/xls/tools/codegen_main.cc) {#codegen-main}

Lowers an XLS IR file into Verilog. Options include emitting a feedforward
pipeline or a purely combinational block. Emits both a Verilog file and a module
signature which includes metadata about the block. The tool does not run any XLS
passes so unoptimized IR may fail if the IR contains constructs not expected by
the backend.

For a detailed list of codegen options including I/O configurations, please
visit the [codegen options](codegen_options.md) page.

## [`delay_info_main`](https://github.com/google/xls/tree/main/xls/tools/delay_info_main.cc) {#delay-info-main}

Dumps delay information about an XLS function including per-node delay
information and critical-path.

## [`lec_main`](https://github.com/google/xls/tree/main/xls/tools/lec_main.cc) {#lec-main}

Proves or disproves logical equivalence between an XLS IR function and a
gate-level netlist using Z3. See
[IR to netlist Logical Equivalence Checking](solvers.md#ir-to-netlist-logical-equivalence-checking-lec)
for background. The tool prints the result of the check; if the two are not
equivalent it also prints a dump of the IR and netlist values.

Required flags:

-   `--ir_path=PATH`: the XLS IR file to compare against.
-   `--netlist_path=PATH`: the netlist to check.
-   Exactly one of `--cell_lib_path=PATH` (a Liberty cell library) or
    `--cell_proto_path=PATH` (a preprocessed cell library proto). The proto is
    much faster to load and is preferred.

Optional flags:

-   `--entry_function_name=NAME`: the IR function to compare. If unset, the
    package's top function is used.
-   `--netlist_module_name=NAME`: the netlist module to compare. If unset, the
    name of the IR entry function is used.
-   `--schedule_path=PATH`: a `PackageScheduleProto` textproto with the pipeline
    schedule. It must be given if the netlist spans multiple pipeline stages,
    otherwise IR nodes cannot be mapped to netlist cells.
-   `--stage=N`: check only pipeline stage `N`. Requires `--schedule_path`. If a
    schedule is given without `--stage`, the whole module is checked.
-   `--auto_stage`: let the tool choose between a full check and a per-stage
    check. Requires `--schedule_path` and cannot be combined with `--stage`. At
    the moment the tool switches to per-stage checks only when the IR contains a
    multiply wider than 8 bits.
-   `--constraints_file=PATH`: a DSLX file with a function that restricts the
    inputs considered by the check. It must have the same signature as the
    function being compared and return 1 when all constraints hold and 0
    otherwise. It must be named `main`, be named like its package, or be the only
    function in the file. Constraints cannot be combined with checking a single
    stage other than stage 0, and `--auto_stage` does not apply them.
-   `--timeout_sec=N`: the time to allow for the check. The default, `-1`, sets no
    limit.

Example (a whole-module check, for a netlist produced from the same IR):

```sh
$ bazel run -c opt //xls/tools:lec_main -- \
    --ir_path=$PWD/my_design.opt.ir \
    --netlist_path=$PWD/my_design.netlist.v \
    --cell_proto_path=$PWD/my_cells.proto.bin
```

## Ir Evaluation {#ir-eval}

There are two different programs that can be used to simulate XLS designs
depending on the type of design. `eval_ir_main` is used to simulate `fn` designs
and `eval_proc_main` is used to simulate `proc` and `block` irs. Both binaries
support running using the JIT to simulate at high performance.

### [`eval_ir_main`](https://github.com/google/xls/tree/main/xls/tools/eval_ir_main.cc) {#eval-ir-main}

Evaluates an XLS IR file with user-specified or random inputs. Includes features
for evaluating the IR before and after optimizations which makes this tool very
useful for identifying optimization bugs.

This tool accepts two [mutually exclusive] optional args,
`--input_validator_expr` and `--input_validator_path`, which allow the user to
specify an expression to "filter" potential input values to discard invalid
ones. For both, the filter must be a function, named `validator`, and must take
params of the same layout as the function under test. This function should
return true if the inputs are valid for the function and false otherwise.
`--input_validator_expr` lists the function as an inline command-line argument,
whereas `--input_validator_path` holds the path to a .x file containing the
validation function.

### [`eval_proc_main`](https://github.com/google/xls/tree/main/xls/tools/eval_proc_main.cc) {#eval-proc-main}

Simulates an XLS IR `proc` network or `block`. The tool accepts a list of inputs
to provide to the channels of the proc/ports of the block and a list of expected
outputs. One can also specify how many cycles to simulate the block/proc for,
including simulating to input exhaustion. Port naming options like those of
[`codegen_main`](#codegen-main) are also present to encode how to translate
channel names into the block ready/valid/data ports.

### Node Coverage {#node-coverage}

`eval_ir_main` and `eval_proc_main` can generate data coverage reports using the
`--output_node_coverage_stats_[text]proto={file}` flag. This generates a
[`NodeCoverageStatsProto`](https://github.com/google/xls/tree/main/xls/tools/node_coverage_stats.proto)
with information about which bits of every node were observed set. This can be
used to validate transformations and gain insights into how the code performs.

### Execution Tracing {#execution-tracing}

`eval_ir_main` and `eval_proc_main` can record execution traces using the
`--trace_output={file}` flag. This generates a trace file in
[Riegeli](https://riegeli.org/) format containing
[`xls.TracePacketProto`](https://github.com/google/xls/tree/main/xls/interpreter/trace.proto)
messages, which record node evaluations over time. Tracing is incompatible with
node coverage collection and enabling both will result in an error.

The trace output can be compressed using zstd with
`--trace_zstd_compression_level` and `--trace_zstd_window_log` flags.

XLS execution traces can be converted to [Perfetto](https://perfetto.dev/)
format for visualization. The tool
[`trace_to_perfetto_main`](https://github.com/google/xls/tree/main/xls/tools/trace_to_perfetto_main.cc)
converts an XLS trace to a Perfetto trace:

```shell
$ bazel run -c opt //xls/tools:trace_to_perfetto_main -- \
    --input_trace=/tmp/my_trace.riegeli --output_trace=/tmp/my_trace.perfetto
```

The resulting `/tmp/my_trace.perfetto` file can be opened in the Perfetto web UI
at [ui.perfetto.dev](https://ui.perfetto.dev/) via the "Open trace file" link on
the left.

## Jit Inspection {#jit-inspection}

One can use the `jit:aot_compiler_main` to inspect the jit code produced by our
jits.

```sh
$ bazel run -c opt //xls/jit:aot_compiler_main -- \
    --input=code.ir \
    --output_asm code.asm \
    --output_llvm_ir code_llvm.ll \
    --output_llvm_opt_ir code_llvm.opt.ll \
    --output_object code.o \
    --llvm_opt_level=3 \
    --top=top
```

This produces files containing the assembly code, the LLVM IR, the LLVM IR after
optimization, and the object file. If the llvm optimizer is crashing try passing
`--llvm_op_level=0` to disable it.

Note: LLVM can change significantly and bytecode is not always compatible
between versions. If possible, LLVM tools built at the same commit as the JIT
should be used to interact with the generated llvm bytecode. This can be done by
building the LLVM tools using `bazel build` from the XLS repo.

## [`ir_minimizer_main`](https://github.com/google/xls/tree/main/xls/dev_tools/ir_minimizer_main.cc) {#ir-minimizer-main}

Tool for reducing IR to a minimal test case based on an external test.

Supports three modes of operation:

1.  Minimizing an example that shows a difference between interpreter and JIT
    output. For instance:

    ```shell
    $ bazel run -c opt //xls/dev_tools:ir_minimizer_main -- \
        --test_llvm_jit --use_optimization_pipeline \
        --input='bits[32]:42; bits[1]:0' IR_FILE
    ```

    will start with the given `IR_FILE`, check that the interpreter and JIT do
    not agree on the output for the given input, and then try to reduce the IR
    as far as possible while maintaining the disagreement.

2.  Minimizing an example that shows a difference between optimized and
    unoptimized output. For instance:

    ```shell
    $ bazel run -c opt //xls/dev_tools:ir_minimizer_main -- \
        --test_optimizer --use_optimization_pipeline \
        --input='bits[32]:42; bits[1]:0' IR_FILE
    ```

    will start with the given `IR_FILE`, check that the optimized & unoptimized
    output disagree, and then try to reduce the IR as far as possible while
    maintaining the disagreement between the optimized & unoptimized results.

3.  (the most general) Minimizing an example that causes an external test script
    to return 0. For instance, assuming `/foo/test.sh` is an executable taking
    one command-line parameter:

    ```shell
    $ bazel run -c opt //xls/dev_tools:ir_minimizer_main -- \
        --test_executable=/foo/test.sh IR_FILE
    ```

    will start with the given `IR_FILE`, check that `/foo/test.sh IR_FILE`
    returns 0, and then try to reduce the IR as far as possible while still
    ensuring that `/foo/test.sh REDUCED_IR_FILE` returns 0.

## [`ir_stats_main`](https://github.com/google/xls/tree/main/xls/dev_tools/ir_stats_main.cc) {#ir-stats-main}

Prints summary information/stats on an IR [Package] file. An example:

```
$ bazel run -c opt //xls/dev_tools:ir_stats_main -- \
    $PWD/bazel-genfiles/xls/modules/fp32_add_2.ir
Package "fp32_add_2"
  Function: "__float32__is_inf"
    Signature: ((bits[1], bits[8], bits[23])) -> bits[1]
    Nodes: 8

  Function: "__float32__is_nan"
    Signature: ((bits[1], bits[8], bits[23])) -> bits[1]
    Nodes: 8

  Function: "__fp32_add_2__fp32_add_2"
    Signature: ((bits[1], bits[8], bits[23]), (bits[1], bits[8], bits[23])) -> (bits[1], bits[8], bits[23])
    Nodes: 252
```

## [`check_ir_equivalence_main`](https://github.com/google/xls/tree/main/xls/dev_tools/check_ir_equivalence_main.cc) {#check-ir-equivalence-main}

Verifies that two IR files (for example, optimized and unoptimized IR from the
same source) are logically equivalent.

## [`opt_main`](https://github.com/google/xls/tree/main/xls/tools/opt_main.cc) {#opt-main}

Runs XLS IR through the optimization pipeline.

Standard flags include:

-   `--top=NAME`: Override/set the top function/proc. This is required if a
    function/proc is not already marked as `top` in the IR.
-   `--opt_level=NUMBER`: Change the optimization level. This should be used
    with care as the differences between optimization levels are less defined
    for xls than they are in tools such as `clang`. Defaults to `3`.

Several flags which control the behavior of individual optimizations are also
available. Care should be used when modifying the values of these flags.

-   `--rm_rewrites_pb=FILE`: Used to pass a proto describing the ram rewrites to
    be performed.
-   `--inline_procs=true|false`: Whether to enable or disable inlining all procs
    into a single mega-proc. Defaults to `false`.
-   `--convert_array_index_to_select=NUMBER`: Controls the maximum number of
    dimensions an array can have to allow xls to convert accesses to the array
    into select chains. This can have complicated impacts on the area and delay
    of the generated code.
-   `--split_next_value_selects=NUMBER`: Controls the maximum number of cases a
    `sel` assigned to a state parameter in a `next_value` node may have and
    still be split into separate predicated `next_value` nodes by
    [`next_value_opt`](passes_list.md#next_value_opt) (which codegen combines
    using a `one_hot_sel` mask). Defaults to `4`. Setting this to `0` preserves
    explicit multiplexers driving state registers, which can help downstream
    synthesis tools infer dedicated synchronous-reset or clock-enable
    flip-flops.
-   `--use_context_narrowing_analysis=true|false`: Controls whether to use
    contextual information to optimize range calculations. This can in some
    circumstances reveal additional optimization opportunities but it can be
    quite slow. Defaults to `false`.
-   `--optimize_for_best_case_throughput=true|false`: Controls whether to
    optimize aggressively for best case throughput, even at the cost of area.
    This will aggressively optimize to create opportunities for improved
    throughput, but at the cost of constraining the schedule and thus increasing
    area. Defaults to `false`.
-   `--decouple_state_access=true|false`: Controls whether proc `state_read` and
    `next_value` operations are treated as decoupled (allowing `state_read`
    predicates to be specialized strictly from data uses and always-false
    `state_read`s to be removed). Defaults to `false`.

### Debugging/Experimenting with Optimizations {#debugging-experimenting-with-optimizations}

There are also several flags which are used for debugging and understanding the
behavior of the standard optimization pipeline itself and the passes which make
up the pipeline. These flags should mostly be used for testing and debugging
purposes only.

-   `--passes=PIPELINE_SPEC`: Allows one to specify an explicit optimization
    pipeline to use instead of the standard one. The pipeline is specified by
    listing passes using their short-names. Different passes are space
    separated. Fixed-point combinations of passes are specified by surrounding
    them with square-brackets '`[]`'. For example, to run the pipeline
    'inlining' then 'arith_simp' and 'dce' to fixed-point then 'narrowing' and a
    final 'dce' the flag would be set to `inlining [ arith_simp dce ] narrowing
    dce`. This can be used to test odd interactions between specific or single
    passes.
-   `--passes_bisect_limit=NUMBER`: Tells `opt_main` to cease pipeline execution
    after running `NUMBER` passes. This can be used to narrow down misbehaving
    passes. This flag works with both custom `--passes` pipelines and the
    standard pipeline.
-   `--ir_dump_path=FOLDER`: Tells `opt_main` to dump files containing all the
    intermediate states of the optimizations IRs into files in that particular
    directory. Each file is named so they sort lexicographically in the order
    they were created. The names include the pass-number, the pass run and
    whether the pass made any changes to the output.
-   `--skip_passes=NAME1,NAME2,...`: Tells `opt_main` to skip execution of
    specific named passes (specified using the short-name of the pass). This
    does not otherwise modify the pipeline being used and the pass is considered
    to have finished successfully without making any changes. Multiple passes
    may be passed at once separated by commas.
-   `--enable_resource_sharing=true|false`: Controls whether to enable automatic
    resource sharing optimization to save area. This optimization saves area by
    re-using the same hardware resources (e.g., multiplier) for multiple
    mutually-exclusive operations. This transformation might increase the
    critical path latency. Defaults to `false`.
-   `--force_resource_sharing=true|false`: Controls whether to use the heuristic
    to decide when it is profitable to apply the resource sharing optimization.
    When set to true, the resource sharing optimization applies the
    transformation assuming it is always profitable. Finally, this option is
    only used when the resource sharing pass is enabled. Defaults to `false`.
-   `--area_model=MODEL`: Specify the area model to use during the IR
    optimizations. Defaults to `asap7`.

## [`print_bom`](https://github.com/google/xls/tree/main/xls/tools/print_bom.cc) {#print-bom}

Tool to calculate and print a combined BOM (bill of materials) summary across
one or more `XlsMetricsProto` protobuf files produced using the
`--block_metrics_path` `codegen_main` argument.

Key flags include:

-   `--root_path=PATH`: Directory at which to start searching recursively for
    metrics files to combine. Defaults to `.`.
-   `--file_pattern=REGEX`: Full-path regular expression matched against each
    file path under `--root_path` (include a leading `.*` when matching by
    filename, e.g. `.*metrics\.textproto`). Matched files must end in
    `.textproto` or `.proto`. Defaults to `.*\.metrics\.(text)?proto`.
-   `--output_as=table|csv`: Output format. `table` prints a human-readable
    ASCII table; `csv` prints machine-readable comma-separated values for
    loading into other tools (like Google Sheets). Defaults to `table`.
-   `--op_kind=KIND1,KIND2,...`: Filters output to a comma-separated list of
    `BomKind` values (for example, `BOM_KIND_COMPARISON` or `BOM_KIND_ADDER`).

!!! NOTE
    Positional file paths are not accepted; specify input files via
    `--root_path` and `--file_pattern`.

Running the following commands;

```
$ codegen_main --generator=pipeline --delay_model=asap7 \
    --clock_period_ps=4000 \
    --block_metrics_path=/tmp/varint_encode_u32.metrics.textproto \
    varint_encode.opt.ir > /tmp/varint_encode_u32.sv
$ print_bom --root_path=/tmp/
```

should produce the following output;

```
Found 1 protobuf files.
 * /tmp/varint_encode_u32.metrics.textproto

 +------------------------+----------------+-------------+--------------+-------+
 |                   Kind |             Op | Input Width | Output Width | Count |
 +------------------------+----------------+-------------+--------------+-------+
 |    BOM_KIND_COMPARISON |             ne |           4 |            1 |     1 |
 |                        |                |           7 |            1 |     2 |
 |                        |                |          11 |            1 |     1 |
 |                        |                |          18 |            1 |     1 |
 |                        |                |          25 |            1 |     1 |
 +------------------------+----------------+-------------+--------------+-------+
 | BOM_KIND_INSIGNIFICANT |          array |           8 |           40 |     1 |
 |                        |      bit_slice |          32 |            4 |     1 |
 |                        |                |          32 |            7 |     4 |
 |                        |                |          32 |           11 |     1 |
 |                        |                |          32 |           18 |     1 |
 |                        |                |          32 |           25 |     1 |
 |                        |         concat |           1 |            2 |     1 |
 |                        |                |           2 |            3 |     1 |
 |                        |                |           4 |            8 |     1 |
 |                        |                |           7 |            8 |     4 |
 |                        |        literal |           0 |            1 |     1 |
 |                        |                |           0 |            2 |     2 |
 |                        |                |           0 |            3 |     2 |
 |                        |                |           0 |            4 |     1 |
 |                        |                |           0 |            7 |     1 |
 |                        |                |           0 |           11 |     1 |
 |                        |                |           0 |           18 |     1 |
 |                        |                |           0 |           25 |     1 |
 |                        |          tuple |          40 |           43 |     1 |
 +------------------------+----------------+-------------+--------------+-------+
 |          BOM_KIND_MISC |     input_port |           0 |           32 |     1 |
 |                        |    output_port |          43 |            0 |     1 |
 |                        |  register_read |           0 |           32 |     1 |
 |                        |                |           0 |           43 |     1 |
 |                        | register_write |          32 |            0 |     1 |
 |                        |                |          43 |            0 |     1 |
 +------------------------+----------------+-------------+--------------+-------+
 |        BOM_KIND_SELECT |            sel |           2 |            2 |     2 |
 |                        |                |           3 |            3 |     2 |
 +------------------------+----------------+-------------+--------------+-------+
```

To save the details about the comparison operators to a machine readable CSV
file you can do;

```
$ print_bom --root_path=/tmp/ \
    --output_as=csv --op_kind=BOM_KIND_COMPARISON > my.csv
```

which will produce a CSV file which looks like the following;

```csv
Kind,Op,Input Width,Output Width,Count
BOM_KIND_COMPARISON,ne,4,1,1
BOM_KIND_COMPARISON,ne,7,1,2
BOM_KIND_COMPARISON,ne,11,1,1
BOM_KIND_COMPARISON,ne,18,1,1
BOM_KIND_COMPARISON,ne,25,1,1
```

## [`dslx/interpreter_main`](https://github.com/google/xls/tree/main/xls/dslx/interpreter_main.cc) {#interpreter-main}

Interpreter for DSLX code and test-runner.

The `--compare` flag allows to also cross-checks that the conversion to IR and
JIT compilation of the IR produces the same values.

```
$ interpreter_main $PWD/xls/dslx/stdlib/std.x
[ RUN UNITTEST  ] sizeof_signed_test
[            OK ]
...
```

Note that this binary takes a command line argument `--dslx_path` which
indicates where the binary should search for `.x` files on import (i.e. an
import resolution path). Try to use this sparingly, but it is useful for
pointing at installation locations where DSLX modules have been placed.

In a Bazel environment this binary is encapsulated in
[an `xls_dslx_test` target](https://google.github.io/xls/bazel_rules_macros/#xls_dslx_test)

## [`dslx/prove_quickcheck_main`](https://github.com/google/xls/tree/main/xls/dslx/prove_quickcheck_main.cc) {#prove-quickcheck-main}

Command line utility for attempting to prove a quickcheck property via SMT
translation. Invoke this tool as:

`prove_quickcheck_main [--test_filter=REGEXP] [--solver_num_threads=N] $ENTRY_FILE`

And it will attempt to prove the given quickcheck property over the entire input
domain. Example:

```
$ prove_quickcheck_main --test_filter=convert_to_from_bools $PWD/xls/dslx/stdlib/std.x
[ RUN QUICKCHECK        ] convert_to_from_bools
```

`--solver_num_threads` defaults to `1`. It is the maximum number of threads
available to one solver invocation. For example:

```
$ prove_quickcheck_main --solver_num_threads=8 --test_filter=prop_odd_mul_injective property.x
```

It does not run multiple properties or random QuickCheck examples in parallel.
The value must be greater than zero. A backend that cannot provide multiple
threads rejects a value greater than `1`.

!!! NOTE
    Currently an error code is returned if it cannot be proven, but it does
    not dump a counterexample to terminal. A temporary workaround is to use
    `--alsologtostderr --v=1` until that functionality is completed.

## [`dslx/dslx_fmt`](https://github.com/google/xls/tree/main/xls/dslx/dslx_fmt.cc) {#dslx-fmt}

Auto-formatter for DSLX code (i.e. `.x` files). This is analogous to rustfmt /
clang-format.

To format a file in-place, use the `-i` flag:

```
$ echo 'fn f(x:u32)->u32{x}' > /tmp/my_file.x
$ dslx_fmt -i /tmp/my_file.x
$ cat /tmp/my_file.x
fn f(x: u32) -> u32 { x }
```

Without the `-i` flag the formatted result is given in the standard output from
the tool and the input file path remains unchanged.

**Note:** there is also a Bazel build construct to ensure files remain
auto-formatted using the latest `dslx_fmt` results:

```
load("//xls/build_rules:xls_build_defs.bzl", "xls_dslx_fmt_test")

xls_dslx_fmt_test(
    name = "my_file_dslx_fmt_test",
    src = "my_file.x",
)
```

Also see the
[Bazel rule documentation for `xls_dslx_fmt_test`](https://google.github.io/xls/bazel_rules_macros/#xls_dslx_fmt_test).

## [`dslx/lsp/dslx_ls`](https://github.com/google/xls/tree/main/xls/dslx/lsp/dslx_ls.cc) {#dslx-ls}

[Language Server Protocol (LSP)](https://microsoft.github.io/language-server-protocol/)
server for DSLX, providing IDE and editor features. See the
[DSLX Language Server](dslx_language_server.md) page for details and editor
configuration.

```shell
$ dslx_ls --stdlib_path=$PWD/xls/dslx/stdlib --dslx_path=$PWD
```

## [`dslx/ir_convert/ir_converter_main`](https://github.com/google/xls/tree/main/xls/dslx/ir_convert/ir_converter_main.cc) {#ir-converter-main}

Tool for converting DSLX code (i.e. whole `.x` files or functions/procs inside
of `.x` files) into XLS IR.

```
$ echo 'fn f(x:u32)->u32{x}' > /tmp/my_file.x
$ ir_converter_main /tmp/my_file.x > /tmp/my_file.ir
$ cat /tmp/my_file.ir
package my_file

file_number 0 "/tmp/my_file.x"

fn __my_file__f(x: bits[32]) -> bits[32] {
  ret x: bits[32] = param(name=x)
}
```

## [`proto_to_dslx_main`](https://github.com/google/xls/tree/main/xls/tools/proto_to_dslx_main.cc) {#proto-to-dslx-main}

Takes in a proto schema and a textproto instance thereof and outputs a DSLX
module containing a DSLX type and constant matching both inputs, respectively.

Not all protocol buffer types map to DSLX types, so there are some restrictions
or other behaviors requiring explanation:

1.  Only scalar and repeated fields are supported (i.e., no maps or oneofs,
    etc.).

1.  Only recursively-integral messages are supported, that is to say, a message
    may contain submessages, as long as all non-Message fields are integral.

1.  Since DSLX doesn't support variable arrays and Protocol Buffers don't
    support fixed-length repeated fields. To unify this, all instances of
    repeated-field-containing Messages must have the same size of their repeated
    members (declared as arrays in DSLX). This size will be calculated as the
    maximum size of any instance of that repeated field across all instances in
    the input textproto. For example, if a message `Foo` has a repeated field
    `bar`, and this message is present multiple times in the input textproto,
    say as:

    ```
      foo: {
        bar: 1
      }
      foo: {
        bar: 1
        bar: 2
      }
      foo: {
        bar: 1
        bar: 2
        bar: 3
      }
    ```

    the DSLX version of `Foo` will declare `bar` has a 3-element array. An
    accessory field, `bar_count`, will also be created, which will contain the
    number of valid entries in an actual instance of `Foo::bar`.

    The "Fields" example in
    `./xls/tools/testdata/proto_to_dslx_main.*` demonstrates this
    behavior.

## [`repl`](https://github.com/google/xls/tree/main/xls/dev_tools/repl.cc) {#repl}

Allows you to interactively run various parts of the compiler, including
parsing/type checking (`:reload`), lowering/optimization (`:ir`), Verilog
codegen (`:verilog [identifier]`), and LLVM codegen (`:llvm`, not yet
implemented). You can also inspect the IR types of identifiers with `:type`, and
even imported identifiers can be accessed with `:type foo::bar`.

![animated GIF](./repl.gif)

## [`simulate_module_main`](https://github.com/google/xls/tree/main/xls/tools/simulate_module_main.cc) {#simulate-module-main}

Runs a Verilog block emitted by XLS through a Verilog simulator. Requires both
the Verilog text and the module signature which includes metadata about the
block.

## [`smtlib_emitter_main`](https://github.com/google/xls/tree/main/xls/solvers/smtlib_emitter_main.cc) {#smtlib-emitter-main}

Simple driver for Z3IrTranslator - converts a given IR function into its Z3
representation and outputs that translation as SMTLIB2.

First obtain an XLS IR file:

```
$ bazel build -c opt //xls/examples:tiny_adder.opt.ir
```

And then feed that XLS IR file into this binary:

```
$ bazel run -c opt //xls/solvers:smtlib_emitter_main -- --ir_path \
    $PWD/bazel-bin/xls/examples/tiny_adder.opt.ir
(bvadd (concat #b0 x) (concat #b0 y))
```

To turn it into "gate level" SMTLib, we can do a pre-pass through the
`booleanify_main` tool:

```
$ bazel run -c opt //xls/dev_tools:booleanify_main -- --ir_path \
   $PWD/bazel-bin/xls/examples/tiny_adder.opt.ir \
   > /tmp/tiny_adder.boolified.ir
$ bazel run -c opt //xls/solvers:smtlib_emitter_main -- \
    --ir_path /tmp/tiny_adder.boolified.ir
(let ((a!1 (bvand (bvor ((_ extract 0 0) x) ((_ extract 0 0) y))
                  (bvnot (bvand ((_ extract 0 0) x) ((_ extract 0 0) y))))))
(let ((a!2 (bvor (bvand (bvor #b0 #b0) (bvnot (bvand #b0 #b0)))
                 (bvor (bvand ((_ extract 0 0) x) ((_ extract 0 0) y))
                       (bvand a!1 #b0))))
      (a!3 (bvand (bvand (bvor #b0 #b0) (bvnot (bvand #b0 #b0)))
                  (bvor (bvand ((_ extract 0 0) x) ((_ extract 0 0) y))
                        (bvand a!1 #b0)))))
  (concat (bvand a!2 (bvnot a!3))
          (bvand (bvor a!1 #b0) (bvnot (bvand a!1 #b0))))))
```

## [`symex_main`](https://github.com/google/xls/tree/main/xls/dev_tools/symex_main.cc) {#symex-main}

Symbolically executes an XLS IR function, enumerating every feasible execution
path and solving for a concrete input that reaches each one. Prints
human-readable path summaries and can emit the generated inputs as a
`xls::testvector::SampleInputsProto` for reuse as test vectors. Supports
concolic execution by pinning selected parameters to concrete values.

See [symbolic execution](symbolic_execution.md) for details.

## [`cell_library_extract_formula`](https://github.com/google/xls/tree/main/xls/netlist/cell_library_extract_formula.cc) {#cell-library-extract-formula}

Parses a cell library ".lib" file and extracts boolean formulas from it that
determine the functionality of cells. This is useful for LEC of the XLS IR
against the post-synthesis netlist.

## [`dslx/highlight_main`](https://github.com/google/xls/tree/main/xls/dslx/highlight_main.cc) {#highlight-main}

Performs terminal-based color code highlighting of a DSL file.

## [`dslx/parse_and_typecheck_dslx_main`](https://github.com/google/xls/tree/main/xls/dslx/parse_and_typecheck_dslx_main.cc) {#parse-and-typecheck-dslx-main}

Parses and typechecks one or more DSLX (`.x`) source files, printing positional
error and warning diagnostics on failure and exiting `0` silently on success.

```
$ echo 'fn f(x: u32) -> u32 { x }' > /tmp/my_file.x
$ parse_and_typecheck_dslx_main /tmp/my_file.x
$ echo 'fn f(x: u32) -> u8 { x }' > /tmp/bad_file.x
$ parse_and_typecheck_dslx_main /tmp/bad_file.x
/tmp/bad_file.x:1:22-1:23
0001: fn f(x: u32) -> u8 { x }
~~~~~~~~~~~~~~~~~~~~~~~~~~~^ TypeInferenceError: TypeInferenceError: size mismatch: u32 vs. u8. The body of function `f` does not actually return the function's declared return type, which is `u8`
...
```

Key flags include:

-   `--dslx_path=PATHS`: Colon-delimited list of additional directories to
    search for `.x` modules on `import`.
-   `--dslx_stdlib_path=PATH`: Path to the DSLX standard library directory.
-   `--warnings_as_errors=true|false`: Whether to fail with a non-zero exit
    status when warnings are detected. Defaults to `true`.
-   `--enable_warnings=NAMES`: Comma-delimited list of warning kinds to enable
    beyond the default warning set.
-   `--disable_warnings=NAMES`: Comma-delimited list of warning kinds to disable
    from the default warning set.
-   `--configured_values=SPECS`: Comma-delimited list of `configured_value_or`
    overrides of the form `key:value` or `key@mod_1+...+mod_n:value`.

In a Bazel environment this binary is encapsulated in
[an `xls_dslx_library` target](https://google.github.io/xls/bazel_rules_macros/#xls_dslx_library).

## Development Tools {#development-tools}

### clang-tidy {#clang-tidy}

For C++ development, you might need a compilation database to have good support
in your IDE. You can create the `compile_flags.txt` by running this script.

```
$ xls/dev_tools/make-compilation-db.sh
```

To run clang-tidy and create a report of things that might be worthwhile fixing,
use the following script:

```
$ xls/dev_tools/run-clang-tidy-cached.sh
```

(Note, this will be pretty slow on the first run, but it caches results and will
only reprocess changed files in subsequent runs).

The output of the clang-tidy runs shows up in the `xls_clang-tidy.out` file
which is formatted just like an output from a compiler. So to quickly work with
these, you can use `cat xls_clang-tidy.out` as your 'compiler invocation' in
your IDE (e.g. `M-x compile` in emacs) and step through next-error locations as
usual.

### Build dependency cleaner {#build-dependency-cleaner}

For a well-defined build, it is necessary to have all implicit library
dependencies due to `#include`s explicitly defined in the `deps = [...]` in the
`BUILD` rules (and not unnecessarily keep superfluous ones).

To automatically check and repair these, there is the build cleaner. It takes a
bazel pattern, in the simplest case just `...`:

```
$ xls/dev_tools/run-build-cleaner.sh ...
```

If there are changes needed, it will emit a set of `buildozer` commands to edit
the necessary BUILD files. You can automatically apply these by just sourcing
the output of the script (assuming [buildozer] is installed):

```
$ source <(xls/dev_tools/run-build-cleaner.sh ...)
```

This also simplifies development: Just modify a library, include whatever
headers are necessary (You can use `clang-tidy` from above to find if there are
missing includes), and then use the build-cleaner to add all necessary
dependencies. Even if you start a new library, just specify the sources, and
build-cleaner will automagically add all the necessary `deps`.

The build cleaner will also remove unambiguously not needed dependencies.

#### build_cleaner keep {#build-cleaner-keep}

If you encounter a situation in which the build cleaner attempts to remove a
dependency that you know you need (but you don't need to include a header it
provides), then this is likely because that library provides features only
available by means of linking (e.g. some global registration of sorts).

In that case make sure that that library is marked with `alwayslink = True`; it
will then not be considered for dependency-removal.

In the rare case that this is not possible, you can annotate a dependency that
you don't want to see removed with a comment in the `deps` line: `#
build_cleaner: keep`.

This should rarely be needed. If you ever run into that situation, there are
examples for both cases in the codebase.

### Golden Comparison Files {#golden-comparison-files}

To re-generate golden reference files (for all test targets that use golden
reference file comparisons), run:

```
$ xls/dev_tools/rebuild_golden_files.sh
```

## [`extract_interface_main`](https://github.com/google/xls/tree/main/xls/dev_tools/extract_interface_main.cc) {#extract-interface-main}

Reads an `ir` file and prints a protobuf describing the interfaces of the
contained code. The interfaces consist of the names of the `procs`, `blocks`,
and `functions` and the names and types of all of their inputs and outputs.
Information about what `channels` are defined and other useful details is also
included. Take a look at
[`xls_ir_interface.proto`](https://github.com/google/xls/tree/main/xls/ir/xls_ir_interface.proto)
for what the interface contains.

[buildozer]: https://github.com/bazelbuild/buildtools/tree/main/buildozer
