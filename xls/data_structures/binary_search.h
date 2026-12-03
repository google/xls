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

#ifndef XLS_DATA_STRUCTURES_BINARY_SEARCH_H_
#define XLS_DATA_STRUCTURES_BINARY_SEARCH_H_

#include <concepts>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"

namespace xls {

enum class BinarySearchAssumptions {
  kNone,
  kStartKnownTrue,
  kEndKnownTrue,
};

namespace internal {

absl::StatusOr<int64_t> BinarySearchMaxTrueWithSnapAndStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<std::optional<int64_t>>(int64_t i)> f,
    BinarySearchAssumptions assumptions);

absl::StatusOr<int64_t> BinarySearchMinTrueWithSnapAndStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<std::optional<int64_t>>(int64_t i)> f,
    BinarySearchAssumptions assumptions);

}  // namespace internal

// Finds the maximum value in the inclusive range [start, end] for which the
// given function returns true. The given function must be monotonic over the
// range (range of zero or more true values followed by zero or more false
// values). CHECK fails if no such value exists.
//
// Overloads accepting a callback returning `std::optional<int64_t>` support
// snapping: returning `std::nullopt` indicates false, while returning a value
// `v` indicates that the condition holds at `i` and is known to hold at `v`
// (requiring `v >= i`), advancing the lower search bound directly to `v` (or
// terminating with `end` if `v >= end`).
int64_t BinarySearchMaxTrue(
    int64_t start, int64_t end, absl::FunctionRef<bool(int64_t i)> f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone);

template <typename F>
  requires std::invocable<F&, int64_t> &&
           std::same_as<std::remove_cvref_t<std::invoke_result_t<F&, int64_t>>,
                        std::optional<int64_t>>
int64_t BinarySearchMaxTrue(
    int64_t start, int64_t end, F&& f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone) {
  absl::FunctionRef<std::optional<int64_t>(int64_t)> fn(std::forward<F>(f));
  return internal::BinarySearchMaxTrueWithSnapAndStatus(
             start, end,
             [fn](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
               return fn(i);
             },
             assumptions)
      .value();
}

// Finds the minimum value in the inclusive range [start, end] for which the
// given function returns true. The given function must be monotonic over the
// range (range of zero or more false values followed by zero or more true
// values). CHECK fails if no such value exists.
//
// Overloads accepting a callback returning `std::optional<int64_t>` support
// snapping: returning `std::nullopt` indicates false, while returning a value
// `v` indicates that the condition holds at `i` and is known to hold at `v`
// (requiring `v <= i`), tightening the upper search bound directly to `v` (or
// terminating with `start` if `v <= start`).
int64_t BinarySearchMinTrue(
    int64_t start, int64_t end, absl::FunctionRef<bool(int64_t i)> f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone);

template <typename F>
  requires std::invocable<F&, int64_t> &&
           std::same_as<std::remove_cvref_t<std::invoke_result_t<F&, int64_t>>,
                        std::optional<int64_t>>
int64_t BinarySearchMinTrue(
    int64_t start, int64_t end, F&& f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone) {
  absl::FunctionRef<std::optional<int64_t>(int64_t)> fn(std::forward<F>(f));
  return internal::BinarySearchMinTrueWithSnapAndStatus(
             start, end,
             [fn](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
               return fn(i);
             },
             assumptions)
      .value();
}

// Overloads which accept a StatusOr function.
absl::StatusOr<int64_t> BinarySearchMaxTrueWithStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<bool>(int64_t i)> f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone);

template <typename F>
  requires std::invocable<F&, int64_t> &&
           std::same_as<std::remove_cvref_t<std::invoke_result_t<F&, int64_t>>,
                        absl::StatusOr<std::optional<int64_t>>>
absl::StatusOr<int64_t> BinarySearchMaxTrueWithStatus(
    int64_t start, int64_t end, F&& f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone) {
  return internal::BinarySearchMaxTrueWithSnapAndStatus(
      start, end,
      absl::FunctionRef<absl::StatusOr<std::optional<int64_t>>(int64_t)>(
          std::forward<F>(f)),
      assumptions);
}

absl::StatusOr<int64_t> BinarySearchMinTrueWithStatus(
    int64_t start, int64_t end,
    absl::FunctionRef<absl::StatusOr<bool>(int64_t i)> f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone);

template <typename F>
  requires std::invocable<F&, int64_t> &&
           std::same_as<std::remove_cvref_t<std::invoke_result_t<F&, int64_t>>,
                        absl::StatusOr<std::optional<int64_t>>>
absl::StatusOr<int64_t> BinarySearchMinTrueWithStatus(
    int64_t start, int64_t end, F&& f,
    BinarySearchAssumptions assumptions = BinarySearchAssumptions::kNone) {
  return internal::BinarySearchMinTrueWithSnapAndStatus(
      start, end,
      absl::FunctionRef<absl::StatusOr<std::optional<int64_t>>(int64_t)>(
          std::forward<F>(f)),
      assumptions);
}

}  // namespace xls

#endif  // XLS_DATA_STRUCTURES_BINARY_SEARCH_H_
