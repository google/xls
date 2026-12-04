#!/usr/bin/env bash
# Copyright 2020 Google LLC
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

# Wrapper around vvp binary. Adds the path to the dependencies to
# the command line of vvp.

set -eu

# --- begin runfiles.bash initialization v2 ---
# Copy-pasted from the Bazel Bash runfiles library v2.
f=bazel_tools/tools/bash/runfiles/runfiles.bash
source "${RUNFILES_DIR:-/dev/null}/$f" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "${RUNFILES_MANIFEST_FILE:-/dev/null}" | cut -f2- -d' ')" 2>/dev/null || \
  source "$0.runfiles/$f" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "$0.runfiles_manifest" | cut -f2- -d' ')" 2>/dev/null || \
  source "$(grep -sm1 "^$f " "$0.exe.runfiles_manifest" | cut -f2- -d' ')" 2>/dev/null || \
  { echo>&2 "ERROR: cannot find $f"; exit 1; }; f=;
# --- end runfiles.bash initialization v2 ---

vvp_bin=$(rlocation "iverilog/vvp/vvp")
system_vpi=$(rlocation "iverilog/ivl_base")

if [[ -z "$vvp_bin" ]]; then
  echo >&2 "ERROR: cannot find vvp-bin in runfiles"
  exit 1
fi

if [[ -z "$system_vpi" ]]; then
  echo >&2 "ERROR: cannot find system_vpi in runfiles"
  exit 1
fi

abs_vvp_bin=$(readlink -f "$vvp_bin")
abs_system_vpi=$(readlink -f "$system_vpi")

exec "$abs_vvp_bin" -M"$abs_system_vpi" "$@"
