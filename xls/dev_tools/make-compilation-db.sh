#!/usr/bin/env bash
# Copyright 2023 The XLS Authors.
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

set -u

# Which bazel and bant to use. If unset, defaults are used.
BAZEL=${BAZEL:-bazel}
BANT=$($(dirname $0)/get-bant-path.sh)

# Important to run with --remote_download_outputs=all to make sure generated
# files are actually visible locally in case a remote cache (that includes
# --disk_cache) is used ( https://github.com/hzeller/bazel-gen-file-issue )
BAZEL_OPTS="-c opt --remote_download_outputs=all"

# Picking a simple target that does not really have any other dependencies just
# to trigger toolchain resolution
SIMPLE_CPP_TARGET=//xls/ir:op_list

# Materialize hermetic LLVM C++ stdlib header directories (built via
# copy_to_directory) so standalone clang-tidy/clangd can read them.
TOOLCHAIN_TARGETS=("${SIMPLE_CPP_TARGET}")
if [ "$(uname -s)" = "Linux" ]; then
  TOOLCHAIN_TARGETS+=(
    @llvm//runtimes/cxxstdlib:headers_include_search_directory
    @llvm//runtimes/cxxstdlib:abi_headers_include_search_directory
  )
fi

# Tickle some build targets to fetch all dependencies and generate files,
# so that they can be seen by the users of the compilation db.
#
# Use bant to find some genrule-like targets (such as cc_proto_library)
# and execute all these, and choose a bunch of other targets specifically
# to provide a complete set of all generated files.
# If more targets are needed here, try to use the smallest set that covers
# the needed files to avoid triggering an unnecessarily large build.
"${BAZEL}" build -k ${BAZEL_OPTS} "${TOOLCHAIN_TARGETS[@]}" \
  @linenoise @nlohmann_json//:singleheader-json \
  @zstd @eigen//:all @at_clifford_yosys//:json11 \
  @verible//verible/common/lsp:lsp-protocol.h \
  @llvm-project//mlir:{{ControlFlow,Function,Cast,Vector}Interfaces,InferTypeOpInterface,{Arith,Func,SCF,Math,Shape}Dialect} \
  @llvm-project//clang:ast @llvm-project//clang:include/clang/StaticAnalyzer/Checkers/Checkers.inc \
  //xls/common:xls_gunit_main \
  //xls/solvers:z3_ir_translator \
  //xls/dslx/tests/trace_fmt_issue_651:trace_{u16,u21,s32,enum,u16_hex,u21_hex}_wrapper \
  //xls/dslx/stdlib/tests:bfloat16_{eq,gt,gte,lt,lte}_2_jit_wrapper.h \
  //xls/contrib/mlir:{math,arith}_to_xls \
  $("${BANT}" list-targets @or-tools//... -g "cc_proto_library" -c3) \
  $("${BANT}" list-targets ... -g "cc_proto_library|genrule|xls_dslx_cpp_type_library|cc_xls_ir_wrapper|cc_xls_ir_jit_wrapper|xls_ir_cc_library|gentbl_cc_library|cc_grpc_library" -c3)

# Create compilation DB. Command 'compilation-db' creates a huge *.json file,
# but compile_flags.txt is perfectly sufficient and easier for tools to use.
# Filter out xlscc/synth as they create shadow c++ standard headers that we are
# not interested in.
"${BANT}" compile-flags | grep -v xlscc/synth > compile_flags.txt

# Append the hermetic C++ toolchain's system include flags (--sysroot,
# -nostdlibinc, -isysroot, -isystem, -stdlib++-isystem, and -Xclang
# -internal-{externc-,}isystem) from aquery so standalone @llvm//tools:clang-tidy
# and clangd find libc++/glibc/SDK headers without relying on host /usr/include.
"${BAZEL}" aquery ${BAZEL_OPTS} --include_artifacts=false \
  "mnemonic(\"CppCompile\", "${SIMPLE_CPP_TARGET}")" | awk -v sq="'" '
function unquote(s) {
  sub(/^[[:space:]]+/, "", s)
  sub(/[[:space:]]*\\$/, "", s)
  sub(/\)$/, "", s)
  if (length(s) >= 2 && substr(s, 1, 1) == sq && substr(s, length(s), 1) == sq) {
    s = substr(s, 2, length(s) - 2)
  }
  return s
}
function realpath_of(p,    cmd, res) {
  cmd = "realpath " sq p sq " 2>/dev/null"
  if ((cmd | getline res) <= 0) {
    res = ""
  }
  close(cmd)
  return res
}
function emit_path(prefix, p,    rel, rp) {
  if (p ~ /^external\//) {
    rel = "bazel-out/../../../" p
    print prefix
    print rel
    # Also emit realpath: clangd has trouble with ../ paths across symlinks.
    rp = realpath_of(rel)
    if (rp != "" && rp != rel) {
      print prefix
      print rp
    }
  } else {
    # Use the configuration-independent bazel-bin/ symlink rather than a
    # config-specific bazel-out/<cfg>/bin/ path.
    sub(/^bazel-out\/[^\/]+\/bin\//, "bazel-bin/", p)
    print prefix
    print p
  }
}
/^[[:space:]]*Command Line:/ { in_cmd = 1; next; }
in_cmd {
  cmd_ended = ($0 ~ /\)$/)  # end of command with closing parenthesis
  tok = unquote($0)
  if (state == "isystem") {
    # Skip implicit cc_binary/runtime deps (rules_cc, bazel_tools, llvm); bant already emits them.
    if (tok !~ /(^|\/)external\/(rules_cc\+|bazel_tools|llvm\+)(\/|$)/) {
      emit_path("-isystem", tok)
    }
    state = ""
  } else if (state == "stdlibxx_isystem") {
    emit_path("-stdlib++-isystem", tok)
    state = ""
  } else if (state == "isysroot") {
    emit_path("-isysroot", tok)
    state = ""
  } else if (state == "xclang1") {
    if (tok == "-internal-isystem" || tok == "-internal-externc-isystem") {
      xclang_flag = tok
      state = "xclang2"
    } else {
      state = ""
    }
  } else if (state == "xclang2") {
    state = (tok == "-Xclang") ? "xclang3" : ""
  } else if (state == "xclang3") {
    emit_path("-Xclang\n" xclang_flag "\n-Xclang", tok)
    state = ""
  } else if (tok ~ /^--sysroot=/ || tok == "-nostdlibinc") {
    print tok
  } else if (tok ~ /^-stdlib\+\+-isystem.+/) {
    emit_path("-stdlib++-isystem", substr(tok, length("-stdlib++-isystem") + 1))
  } else if (tok == "-stdlib++-isystem") {
    state = "stdlibxx_isystem"
  } else if (tok == "-isystem") {
    state = "isystem"
  } else if (tok == "-isysroot") {
    state = "isysroot"
  } else if (tok == "-Xclang") {
    state = "xclang1"
  }
  if (cmd_ended) { in_cmd = 0; }
}
' >> compile_flags.txt

# If there are two styles of comp-dbs, tools might have issues. Warn user.
if [ -r compile_commands.json ]; then
  echo -e "\n\033[1;31mSuggest to remove old compile_commands.json to not interfere with compile_flags.txt\033[0m\n"
fi
