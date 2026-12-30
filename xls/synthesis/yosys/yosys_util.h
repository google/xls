// Copyright 2021 The XLS Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef XLS_SYNTHESIS_YOSYS_YOSYS_UTIL_H_
#define XLS_SYNTHESIS_YOSYS_YOSYS_UTIL_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"

namespace xls {
namespace synthesis {

// Parses the given string output of nextpnr and returns the maximum frequency
// in Hz.
// TODO(meheff): Extract more information from the nextpnr output.
absl::StatusOr<int64_t> ParseNextpnrOutput(std::string_view nextpnr_output);

// Parses the given string output of yosys and returns information about the
// synthesis results.
struct YosysSynthesisStatistics {
  // Could add other fields for things like wires / memory...
  absl::flat_hash_map<std::string, int64_t> cell_histogram;
  // `area` is the total area, which includes the sequential area.
  double area;
  double sequential_area;
  std::vector<std::string> cell_type_with_unknown_area;
};

// Parses the given JSON string output of yosys and returns information about
// the synthesis results.
absl::StatusOr<YosysSynthesisStatistics> ParseYosysJsonOutput(
    std::string_view json_content);

struct STAStatistics {
  float period_ps;
  int64_t max_frequency_hz;
  int64_t slack_ps;
};

// Returns std::nullopt for a complete OpenSTA report with no timing paths.
// Incomplete reports are errors.
absl::StatusOr<std::optional<STAStatistics>> ParseOpenSTAOutput(
    std::string_view sta_output);

}  // namespace synthesis
}  // namespace xls

#endif  // XLS_SYNTHESIS_YOSYS_YOSYS_UTIL_H_
