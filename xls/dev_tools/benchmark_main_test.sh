#!/usr/bin/env bash

MY_BENCHMARK_FILE="./xls/examples/proc_network_opt_ir_benchmark.sh"

die () {
  echo "ERROR: $1"
  exit 1
}

# Run the benchmark and verify that block evaluation elaborates the top
# container block (ProcName) rather than blocks()[0].
BENCHMARK_LOG="${TEST_TMPDIR}/proc_network_benchmark.log"
${MY_BENCHMARK_FILE} --vmodule=benchmark_main=1 --stderrthreshold=0 2> "${BENCHMARK_LOG}" || die "Failed in ${MY_BENCHMARK_FILE}: $(cat "${BENCHMARK_LOG}")"
grep -E "Evaluating block: ProcName$" "${BENCHMARK_LOG}" || die "Expected benchmark_main to evaluate top block ProcName, got: $(cat "${BENCHMARK_LOG}")"

# Verify fractional square-micron area is preserved without integer truncation.
BENCHMARK_MAIN="./xls/dev_tools/benchmark_main"
FRACTIONAL_AREA_IR="${TEST_TMPDIR}/fractional_area.ir"
cat > "${FRACTIONAL_AREA_IR}" <<EOF
package fractional_area

top fn inv(x: bits[1]) -> bits[1] {
  ret result: bits[1] = not(x)
}
EOF

AREA_OUTPUT=$("${BENCHMARK_MAIN}" --area_model=asap7 --run_evaluators=false "${FRACTIONAL_AREA_IR}") || die "Failed running benchmark_main on ${FRACTIONAL_AREA_IR}"
echo "${AREA_OUTPUT}" | grep -F "Total area: 0.0437 um2" || die "Expected fractional Total area 0.0437 um2, got: ${AREA_OUTPUT}"

# Verify shared opt_flags (such as --skip_passes) are accepted by benchmark_main.
SKIP_OUTPUT=$("${BENCHMARK_MAIN}" --area_model=asap7 --skip_passes=dce --run_evaluators=false "${FRACTIONAL_AREA_IR}") || die "Failed running benchmark_main with --skip_passes"
echo "${SKIP_OUTPUT}" | grep -E "Dynamic pass count: [0-9]+" || die "Expected Dynamic pass count in output, got: ${SKIP_OUTPUT}"

# Verify --opt_options_proto selects top on multi-function DSLX-generated IR and
# conflicting top values between --opt_options_proto and --codegen_options_proto
# are rejected.
MULTI_FN_IR="./xls/dev_tools/testdata/benchmark_main_multi_fn.ir"
OPT_PROTO="${TEST_TMPDIR}/opt_options.txtpb"
CODEGEN_MATCH_PROTO="${TEST_TMPDIR}/codegen_match.txtpb"
CODEGEN_CONFLICT_PROTO="${TEST_TMPDIR}/codegen_conflict.txtpb"
echo -e 'top: "__benchmark_main_flags_test__inv"\narea_model: "asap7"' > "${OPT_PROTO}"
echo -e 'top: "__benchmark_main_flags_test__inv"\ngenerator: GENERATOR_KIND_COMBINATIONAL' > "${CODEGEN_MATCH_PROTO}"
echo -e 'top: "__benchmark_main_flags_test__add_with_inv"\ngenerator: GENERATOR_KIND_COMBINATIONAL' > "${CODEGEN_CONFLICT_PROTO}"

OPT_TOP_OUTPUT=$("${BENCHMARK_MAIN}" --opt_options_proto="${OPT_PROTO}" --run_evaluators=false "${MULTI_FN_IR}") || die "Failed running benchmark_main with --opt_options_proto"
echo "${OPT_TOP_OUTPUT}" | grep -F "Total area: 0.0437 um2" || die "Expected inv Total area 0.0437 um2 when --opt_options_proto sets top=__benchmark_main_flags_test__inv, got: ${OPT_TOP_OUTPUT}"

MATCH_TOP_OUTPUT=$("${BENCHMARK_MAIN}" --opt_options_proto="${OPT_PROTO}" --codegen_options_proto="${CODEGEN_MATCH_PROTO}" --run_evaluators=false "${MULTI_FN_IR}") || die "Failed running benchmark_main with matching top protos"
echo "${MATCH_TOP_OUTPUT}" | grep -F "Total area: 0.0437 um2" || die "Expected inv Total area 0.0437 um2 with matching top protos, got: ${MATCH_TOP_OUTPUT}"

if CONFLICT_OUTPUT=$("${BENCHMARK_MAIN}" --opt_options_proto="${OPT_PROTO}" --codegen_options_proto="${CODEGEN_CONFLICT_PROTO}" --run_evaluators=false "${MULTI_FN_IR}" 2>&1); then
  die "Expected benchmark_main to reject conflicting opt/codegen top protos, got: ${CONFLICT_OUTPUT}"
fi
echo "${CONFLICT_OUTPUT}" | grep -F "Conflicting top entities" || die "Expected conflicting top error message, got: ${CONFLICT_OUTPUT}"

# Verify delay_model and opt_level from --opt_options_proto backfill into
# scheduling/codegen when --scheduling_options_proto is omitted.
OPT_PIPELINE_PROTO="${TEST_TMPDIR}/opt_pipeline.txtpb"
echo -e 'top: "__benchmark_main_flags_test__inv"\narea_model: "asap7"\ndelay_model: "unit"\nopt_level: 1' > "${OPT_PIPELINE_PROTO}"
PIPELINE_OUTPUT=$("${BENCHMARK_MAIN}" --opt_options_proto="${OPT_PIPELINE_PROTO}" --pipeline_stages=2 --run_evaluators=false "${MULTI_FN_IR}") || die "Failed running pipeline benchmark_main with delay_model from --opt_options_proto"
echo "${PIPELINE_OUTPUT}" | grep -F "Total area: 0.0437 um2" || die "Expected inv Total area 0.0437 um2 for pipeline run, got: ${PIPELINE_OUTPUT}"
echo "${PIPELINE_OUTPUT}" | grep -E "Lines of Verilog: [0-9]+" || die "Expected Lines of Verilog in pipeline output, got: ${PIPELINE_OUTPUT}"

# Verify Codegen 1.0 multi-proc stitching also evaluates the stitched top block
# (where package->GetTop() remains a Proc) rather than blocks()[0]. Even with
# the top proc declared last, blocks()[0] is the top proc's leaf block (renamed
# to stitched_top__1), while the stitched container is appended last.
MULTI_PROC_V1_IR="${TEST_TMPDIR}/multi_proc_v1.ir"
cat > "${MULTI_PROC_V1_IR}" <<EOF
package multi_proc_v1

chan data_in(bits[8], id=0, kind=streaming, ops=receive_only, flow_control=ready_valid)
chan data_out(bits[8], id=1, kind=streaming, ops=send_only, flow_control=ready_valid)
chan mid(bits[8], id=2, kind=streaming, ops=send_receive, flow_control=ready_valid, fifo_depth=1, bypass=false, register_push_outputs=true, register_pop_outputs=false)

proc p1() {
  tok: token = literal(value=token)
  rcv: (token, bits[8]) = receive(tok, channel=mid)
  rcv_tok: token = tuple_index(rcv, index=0)
  data: bits[8] = tuple_index(rcv, index=1)
  snd: token = send(rcv_tok, data, channel=data_out)
}

top proc p0() {
  tok: token = literal(value=token)
  rcv: (token, bits[8]) = receive(tok, channel=data_in)
  rcv_tok: token = tuple_index(rcv, index=0)
  data: bits[8] = tuple_index(rcv, index=1)
  snd: token = send(rcv_tok, data, channel=mid)
}
EOF
V1_BENCHMARK_LOG="${TEST_TMPDIR}/multi_proc_v1_benchmark.log"
"${BENCHMARK_MAIN}" --codegen_version=1 --module_name=stitched_top --pipeline_stages=1 --delay_model=unit --reset=rst --vmodule=benchmark_main=1 --stderrthreshold=0 "${MULTI_PROC_V1_IR}" 2> "${V1_BENCHMARK_LOG}" || die "Failed running Codegen 1.0 multi-proc benchmark_main: $(cat "${V1_BENCHMARK_LOG}")"
grep -E "Evaluating block: stitched_top$" "${V1_BENCHMARK_LOG}" || die "Expected Codegen 1.0 benchmark_main to evaluate stitched_top, got: $(cat "${V1_BENCHMARK_LOG}")"

echo "PASS"
