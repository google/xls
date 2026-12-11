// Copyright 2022 The XLS Authors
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

#include "xls/scheduling/io_constraint.h"

#include <cstdint>
#include <limits>
#include <string_view>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
#include "xls/common/status/status_macros.h"

namespace xls {

absl::StatusOr<IOConstraint> ParseIOConstraint(std::string_view str) {
  std::vector<std::string_view> components = absl::StrSplit(str, ':');
  if (components.size() != 6) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not parse IO constraint: `%s`", str));
  }
  auto parse_dir = [&](std::string_view dir) -> absl::StatusOr<IODirection> {
    if (dir == "send") {
      return IODirection::kSend;
    }
    if (dir == "recv") {
      return IODirection::kReceive;
    }
    return absl::InvalidArgumentError(absl::StrFormat(
        "Could not parse IO constraint: invalid channel direction in `%s`",
        str));
  };
  std::string_view source = components[0];
  XLS_ASSIGN_OR_RETURN(IODirection source_dir, parse_dir(components[1]));
  std::string_view target = components[2];
  XLS_ASSIGN_OR_RETURN(IODirection target_dir, parse_dir(components[3]));
  int64_t min_latency = 0;
  int64_t max_latency = 0;
  if (components[4] == "none") {
    min_latency = std::numeric_limits<int64_t>::min();
  } else if (!absl::SimpleAtoi(components[4], &min_latency)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not parse IO constraint: "
                        "invalid minimum latency in `%s`",
                        str));
  }
  if (components[5] == "none") {
    max_latency = std::numeric_limits<int64_t>::max();
  } else if (!absl::SimpleAtoi(components[5], &max_latency)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not parse IO constraint: "
                        "invalid maximum latency in `%s`",
                        str));
  }
  return IOConstraint(source, source_dir, target, target_dir, min_latency,
                      max_latency);
}

}  // namespace xls
