#!/usr/bin/env bash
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

# Runs a benchmark wrapper script and checks stdout against expected/forbidden
# extended regular expressions.
# Usage: run_benchmark.sh [--expect=<regex>]... [--forbid=<regex>]... [--] <script> [args...]

set -euo pipefail

expected_patterns=()
forbidden_patterns=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --expect=*)
      expected_patterns+=("${1#--expect=}")
      shift
      ;;
    --forbid=*)
      forbidden_patterns+=("${1#--forbid=}")
      shift
      ;;
    --)
      shift
      break
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 [--expect=<regex>]... [--forbid=<regex>]... [--] <script> [args...]" >&2
  exit 2
fi

output="$("$@")"

if [[ ${#expected_patterns[@]} -gt 0 ]]; then
  for pattern in "${expected_patterns[@]}"; do
    if ! grep -E -- "${pattern}" <<< "${output}"; then
      echo "Expected pattern not found: ${pattern}" >&2
      echo "Benchmark output:" >&2
      echo "${output}" >&2
      exit 1
    fi
  done
fi

if [[ ${#forbidden_patterns[@]} -gt 0 ]]; then
  for pattern in "${forbidden_patterns[@]}"; do
    if grep -E -- "${pattern}" <<< "${output}"; then
      echo "Unexpected match for forbidden pattern: ${pattern}" >&2
      echo "Benchmark output:" >&2
      echo "${output}" >&2
      exit 1
    fi
  done
fi
