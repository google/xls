// Copyright 2020 The XLS Authors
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

#include "xls/data_structures/binary_search.h"

#include <cstdint>
#include <numeric>
#include <optional>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"

namespace xls {
namespace internal {

absl::StatusOr<int64_t> BinarySearchMaxTrueWithSnapAndStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<std::optional<int64_t>>(int64_t i)> f,
    BinarySearchAssumptions assumptions) {
  XLS_RET_CHECK_LE(start, end);
  if (assumptions == BinarySearchAssumptions::kEndKnownTrue ||
      (start == end &&
       assumptions == BinarySearchAssumptions::kStartKnownTrue)) {
    // We're already done.
    return end;
  }
  int64_t highest_true = start;
  if (assumptions != BinarySearchAssumptions::kStartKnownTrue) {
    XLS_ASSIGN_OR_RETURN(std::optional<int64_t> f_start, f(start));
    if (!f_start.has_value()) {
      return absl::InvalidArgumentError(
          "Lowest value in range fails condition of binary search.");
    }
    XLS_RET_CHECK_GE(*f_start, start)
        << "BinarySearchMaxTrue callback snapped below probed value.";
    if (*f_start >= end) {
      return end;
    }
    highest_true = *f_start;
  }
  XLS_ASSIGN_OR_RETURN(std::optional<int64_t> f_end, f(end));
  if (f_end.has_value()) {
    XLS_RET_CHECK_GE(*f_end, end)
        << "BinarySearchMaxTrue callback snapped below probed value.";
    return end;
  }
  int64_t lowest_false = end;
  while (highest_true < lowest_false - 1) {
    int64_t middle = std::midpoint(highest_true, lowest_false);
    XLS_ASSIGN_OR_RETURN(std::optional<int64_t> f_middle, f(middle));
    if (f_middle.has_value()) {
      XLS_RET_CHECK_GE(*f_middle, middle)
          << "BinarySearchMaxTrue callback snapped below probed value.";
      XLS_RET_CHECK_LT(*f_middle, lowest_false)
          << "BinarySearchMaxTrue callback snapped to or past a known-false "
             "value.";
      highest_true = *f_middle;
    } else {
      lowest_false = middle;
    }
  }
  return highest_true;
}

absl::StatusOr<int64_t> BinarySearchMinTrueWithSnapAndStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<std::optional<int64_t>>(int64_t i)> f,
    BinarySearchAssumptions assumptions) {
  XLS_RET_CHECK_LE(start, end);
  if (assumptions == BinarySearchAssumptions::kStartKnownTrue ||
      (start == end && assumptions == BinarySearchAssumptions::kEndKnownTrue)) {
    // We're already done.
    return start;
  }
  int64_t lowest_true = end;
  if (assumptions != BinarySearchAssumptions::kEndKnownTrue) {
    XLS_ASSIGN_OR_RETURN(std::optional<int64_t> f_end, f(end));
    if (!f_end.has_value()) {
      return absl::InvalidArgumentError(
          "Highest value in range fails condition of binary search.");
    }
    XLS_RET_CHECK_LE(*f_end, end)
        << "BinarySearchMinTrue callback snapped above probed value.";
    if (*f_end <= start) {
      return start;
    }
    lowest_true = *f_end;
  }
  XLS_ASSIGN_OR_RETURN(std::optional<int64_t> f_start, f(start));
  if (f_start.has_value()) {
    XLS_RET_CHECK_LE(*f_start, start)
        << "BinarySearchMinTrue callback snapped above probed value.";
    return start;
  }
  int64_t highest_false = start;
  while (highest_false < lowest_true - 1) {
    int64_t middle = std::midpoint(highest_false, lowest_true);
    XLS_ASSIGN_OR_RETURN(std::optional<int64_t> f_middle, f(middle));
    if (f_middle.has_value()) {
      XLS_RET_CHECK_LE(*f_middle, middle)
          << "BinarySearchMinTrue callback snapped above probed value.";
      XLS_RET_CHECK_GT(*f_middle, highest_false)
          << "BinarySearchMinTrue callback snapped to or past a known-false "
             "value.";
      lowest_true = *f_middle;
    } else {
      highest_false = middle;
    }
  }
  return lowest_true;
}

}  // namespace internal

int64_t BinarySearchMaxTrue(int64_t start, int64_t end,
                            absl::FunctionRef<bool(int64_t i)> f,
                            BinarySearchAssumptions assumptions) {
  return BinarySearchMaxTrueWithStatus(
             start, end,
             [&](int64_t i) -> absl::StatusOr<bool> { return f(i); },
             assumptions)
      .value();
}

int64_t BinarySearchMinTrue(int64_t start, int64_t end,
                            absl::FunctionRef<bool(int64_t i)> f,
                            BinarySearchAssumptions assumptions) {
  return BinarySearchMinTrueWithStatus(
             start, end,
             [&](int64_t i) -> absl::StatusOr<bool> { return f(i); },
             assumptions)
      .value();
}

absl::StatusOr<int64_t> BinarySearchMaxTrueWithStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<bool>(int64_t i)> f,
    BinarySearchAssumptions assumptions) {
  return internal::BinarySearchMaxTrueWithSnapAndStatus(
      start, end,
      [&](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
        XLS_ASSIGN_OR_RETURN(bool result, f(i));
        return result ? std::make_optional(i) : std::nullopt;
      },
      assumptions);
}

absl::StatusOr<int64_t> BinarySearchMinTrueWithStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<bool>(int64_t i)> f,
    BinarySearchAssumptions assumptions) {
  return internal::BinarySearchMinTrueWithSnapAndStatus(
      start, end,
      [&](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
        XLS_ASSIGN_OR_RETURN(bool result, f(i));
        return result ? std::make_optional(i) : std::nullopt;
      },
      assumptions);
}

}  // namespace xls
