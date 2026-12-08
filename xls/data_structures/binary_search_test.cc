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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(BinarySearchTest, MaxTrue) {
  const int64_t kMaxSize = 10;
  for (int start = 0; start < kMaxSize; ++start) {
    for (int end = start; end < kMaxSize; ++end) {
      for (int target = start; target <= end; ++target) {
        auto got = BinarySearchMaxTrue(start, end,
                                       [&](int64_t i) { return i <= target; });
        EXPECT_EQ(got, target);
      }
    }
  }
}

TEST(BinarySearchTest, MinTrue) {
  const int64_t kMaxSize = 10;
  for (int start = 0; start < kMaxSize; ++start) {
    for (int end = start; end < kMaxSize; ++end) {
      for (int target = start; target <= end; ++target) {
        auto got = BinarySearchMinTrue(start, end,
                                       [&](int64_t i) { return i >= target; });
        EXPECT_EQ(got, target);
      }
    }
  }
}

TEST(BinarySearchTest, MaxTrueWithStatus) {
  const int64_t kMaxSize = 10;
  for (int start = 0; start < kMaxSize; ++start) {
    for (int end = start; end < kMaxSize; ++end) {
      for (int target = start; target <= end; ++target) {
        auto got = BinarySearchMaxTrueWithStatus(
            start, end,
            [&](int64_t i) -> absl::StatusOr<bool> { return i <= target; });
        EXPECT_THAT(got, IsOkAndHolds(target));
      }
    }
  }
}

TEST(BinarySearchTest, MinTrueWithStatus) {
  const int64_t kMaxSize = 10;
  for (int start = 0; start < kMaxSize; ++start) {
    for (int end = start; end < kMaxSize; ++end) {
      for (int target = start; target <= end; ++target) {
        auto got = BinarySearchMinTrueWithStatus(
            start, end,
            [&](int64_t i) -> absl::StatusOr<bool> { return i >= target; });
        EXPECT_THAT(got, IsOkAndHolds(target));
      }
    }
  }
}

TEST(BinarySearchTest, NumTimesFunctionCalled) {
  int64_t f_called = 0;
  // Note: some compilers dislike the lambda living inside the macro, so we
  // hoist the lambdas.
  auto f1 = [&](int64_t i) {
    f_called++;
    return i <= 555555;
  };
  EXPECT_EQ(BinarySearchMaxTrue(0, 1024 * 1024, f1), 555555);
  EXPECT_LT(f_called, 25);

  f_called = 0;
  auto f2 = [&](int64_t i) {
    f_called++;
    return i >= 123456;
  };
  EXPECT_EQ(BinarySearchMinTrue(0, 1024 * 1024, f2), 123456);
  EXPECT_LT(f_called, 25);
}

TEST(BinarySearchTest, ErrorConditions) {
  // Note: some compilers dislike the lambda living inside the macro, so we
  // hoist the compared-to values.
  auto a = BinarySearchMaxTrueWithStatus(
      123, 42, [&](int64_t i) -> absl::StatusOr<bool> { return true; });
  EXPECT_THAT(a,
              StatusIs(absl::StatusCode::kInternal, HasSubstr("start <= end")));
  auto b = BinarySearchMinTrueWithStatus(
      123, 42, [&](int64_t i) -> absl::StatusOr<bool> { return true; });
  EXPECT_THAT(b,
              StatusIs(absl::StatusCode::kInternal, HasSubstr("start <= end")));

  auto c = BinarySearchMaxTrueWithStatus(
      1, 42, [&](int64_t i) -> absl::StatusOr<bool> { return false; });
  EXPECT_THAT(c, StatusIs(absl::StatusCode::kInvalidArgument,
                          HasSubstr("Lowest value in range fails condition")));
  EXPECT_THAT(
      BinarySearchMinTrueWithStatus(
          1, 42, [&](int64_t i) -> absl::StatusOr<bool> { return false; }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Highest value in range fails condition")));

  auto d = BinarySearchMaxTrueWithStatus(
      1, 42, [&](int64_t i) -> absl::StatusOr<bool> {
        return absl::InvalidArgumentError("foobar");
      });
  EXPECT_THAT(
      d, StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("foobar")));

  auto e = BinarySearchMaxTrueWithStatus(
      1, 42, [&](int64_t i) -> absl::StatusOr<bool> {
        return absl::UnimplementedError("qux");
      });
  EXPECT_THAT(e, StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("qux")));
}

TEST(BinarySearchTest, SnappingMaxTrueExhaustive) {
  constexpr int64_t kMaxSize = 10;
  for (int64_t start = 0; start < kMaxSize; ++start) {
    for (int64_t end = start; end < kMaxSize; ++end) {
      for (int64_t target = start; target <= end; ++target) {
        // Snap halfway toward target.
        auto partial_snap = [&](int64_t i) -> std::optional<int64_t> {
          if (i > target) {
            return std::nullopt;
          }
          return i + (target - i) / 2;
        };
        EXPECT_EQ(BinarySearchMaxTrue(start, end, partial_snap), target);
        EXPECT_EQ(BinarySearchMaxTrue(start, end, partial_snap,
                                      BinarySearchAssumptions::kStartKnownTrue),
                  target);
        EXPECT_THAT(
            BinarySearchMaxTrueWithStatus(
                start, end,
                [&](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                  return partial_snap(i);
                }),
            IsOkAndHolds(target));

        // Snap directly to target.
        auto exact_snap = [&](int64_t i) -> std::optional<int64_t> {
          if (i > target) {
            return std::nullopt;
          }
          return target;
        };
        EXPECT_EQ(BinarySearchMaxTrue(start, end, exact_snap), target);
        EXPECT_EQ(BinarySearchMaxTrue(start, end, exact_snap,
                                      BinarySearchAssumptions::kStartKnownTrue),
                  target);

        // Non-snapping (returns probed value unchanged).
        auto no_snap = [&](int64_t i) -> std::optional<int64_t> {
          if (i > target) {
            return std::nullopt;
          }
          return i;
        };
        EXPECT_EQ(BinarySearchMaxTrue(start, end, no_snap), target);
      }
    }
  }
}

TEST(BinarySearchTest, SnappingMinTrueExhaustive) {
  constexpr int64_t kMaxSize = 10;
  for (int64_t start = 0; start < kMaxSize; ++start) {
    for (int64_t end = start; end < kMaxSize; ++end) {
      for (int64_t target = start; target <= end; ++target) {
        // Snap halfway toward target.
        auto partial_snap = [&](int64_t i) -> std::optional<int64_t> {
          if (i < target) {
            return std::nullopt;
          }
          return i - (i - target) / 2;
        };
        EXPECT_EQ(BinarySearchMinTrue(start, end, partial_snap), target);
        EXPECT_EQ(BinarySearchMinTrue(start, end, partial_snap,
                                      BinarySearchAssumptions::kEndKnownTrue),
                  target);
        EXPECT_THAT(
            BinarySearchMinTrueWithStatus(
                start, end,
                [&](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                  return partial_snap(i);
                }),
            IsOkAndHolds(target));

        // Snap directly to target.
        auto exact_snap = [&](int64_t i) -> std::optional<int64_t> {
          if (i < target) {
            return std::nullopt;
          }
          return target;
        };
        EXPECT_EQ(BinarySearchMinTrue(start, end, exact_snap), target);
        EXPECT_EQ(BinarySearchMinTrue(start, end, exact_snap,
                                      BinarySearchAssumptions::kEndKnownTrue),
                  target);

        // Non-snapping (returns probed value unchanged).
        auto no_snap = [&](int64_t i) -> std::optional<int64_t> {
          if (i < target) {
            return std::nullopt;
          }
          return i;
        };
        EXPECT_EQ(BinarySearchMinTrue(start, end, no_snap), target);
      }
    }
  }
}

TEST(BinarySearchTest, SnappingReducesProbes) {
  // With kEndKnownTrue, probing middle snaps straight to a tighter witness,
  // avoiding all probes between the witness and middle.
  std::vector<int64_t> probed;
  auto min_f = [&](int64_t i) -> std::optional<int64_t> {
    probed.push_back(i);
    if (i < 100) {
      return std::nullopt;
    }
    return 100;
  };
  EXPECT_EQ(BinarySearchMinTrue(0, 1024 * 1024, min_f,
                                BinarySearchAssumptions::kEndKnownTrue),
            100);
  // Probes 0 (false), 524288 (snaps to 100), then binary searches [0, 100]
  // instead of [0, 524288].
  EXPECT_LE(probed.size(), 10);
  for (int64_t p : probed) {
    EXPECT_TRUE(p == 524288 || p <= 100);
  }

  probed.clear();
  auto max_f = [&](int64_t i) -> std::optional<int64_t> {
    probed.push_back(i);
    if (i > 1024 * 1024 - 100) {
      return std::nullopt;
    }
    return 1024 * 1024 - 100;
  };
  EXPECT_EQ(BinarySearchMaxTrue(0, 1024 * 1024, max_f,
                                BinarySearchAssumptions::kStartKnownTrue),
            1024 * 1024 - 100);
  EXPECT_LE(probed.size(), 10);
  for (int64_t p : probed) {
    EXPECT_TRUE(p == 524288 || p >= 1024 * 1024 - 100 || p == 1024 * 1024);
  }
}

TEST(BinarySearchTest, SnappingPastRangeBounds) {
  // MinTrue: f(end) snapping below start terminates immediately with start
  // without probing start.
  int64_t calls = 0;
  EXPECT_EQ(BinarySearchMinTrue(10, 100,
                                [&](int64_t i) -> std::optional<int64_t> {
                                  ++calls;
                                  EXPECT_EQ(i, 100);
                                  return 0;
                                }),
            10);
  EXPECT_EQ(calls, 1);

  // MinTrue with kEndKnownTrue: f(start) snapping below start returns start.
  calls = 0;
  EXPECT_EQ(BinarySearchMinTrue(
                10, 100,
                [&](int64_t i) -> std::optional<int64_t> {
                  ++calls;
                  EXPECT_EQ(i, 10);
                  return -5;
                },
                BinarySearchAssumptions::kEndKnownTrue),
            10);
  EXPECT_EQ(calls, 1);

  // MaxTrue: f(start) snapping above end terminates immediately with end
  // without probing end.
  calls = 0;
  EXPECT_EQ(BinarySearchMaxTrue(10, 100,
                                [&](int64_t i) -> std::optional<int64_t> {
                                  ++calls;
                                  EXPECT_EQ(i, 10);
                                  return 200;
                                }),
            100);
  EXPECT_EQ(calls, 1);

  // MaxTrue with kStartKnownTrue: f(end) snapping above end returns end.
  calls = 0;
  EXPECT_EQ(BinarySearchMaxTrue(
                10, 100,
                [&](int64_t i) -> std::optional<int64_t> {
                  ++calls;
                  EXPECT_EQ(i, 100);
                  return 200;
                },
                BinarySearchAssumptions::kStartKnownTrue),
            100);
  EXPECT_EQ(calls, 1);
}

TEST(BinarySearchTest, SnappingAssumptionsShortCircuit) {
  auto never_called = [](int64_t) -> std::optional<int64_t> {
    ADD_FAILURE() << "Callback should not be invoked.";
    return std::nullopt;
  };
  EXPECT_EQ(BinarySearchMinTrue(5, 20, never_called,
                                BinarySearchAssumptions::kStartKnownTrue),
            5);
  EXPECT_EQ(BinarySearchMinTrue(5, 5, never_called,
                                BinarySearchAssumptions::kEndKnownTrue),
            5);
  EXPECT_EQ(BinarySearchMaxTrue(5, 20, never_called,
                                BinarySearchAssumptions::kEndKnownTrue),
            20);
  EXPECT_EQ(BinarySearchMaxTrue(5, 5, never_called,
                                BinarySearchAssumptions::kStartKnownTrue),
            5);
}

TEST(BinarySearchTest, SnappingCallableFormsAndExtremeRange) {
  // Mutable lambda and FunctionRef work with the snapping overloads.
  int64_t target = 7;
  auto mutable_lambda =
      [target, calls = 0](int64_t i) mutable -> std::optional<int64_t> {
    ++calls;
    if (i < target) {
      return std::nullopt;
    }
    return std::max(target, i - 1);
  };
  EXPECT_EQ(BinarySearchMinTrue(0, 20, mutable_lambda), target);

  absl::FunctionRef<std::optional<int64_t>(int64_t)> fn_ref(mutable_lambda);
  EXPECT_EQ(BinarySearchMinTrue(0, 20, fn_ref), target);

  // Full int64_t range does not overflow midpoint computation.
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
  EXPECT_EQ(BinarySearchMinTrue(kMin, kMax,
                                [](int64_t i) -> std::optional<int64_t> {
                                  if (i < -123456789) {
                                    return std::nullopt;
                                  }
                                  return i;
                                }),
            -123456789);
  EXPECT_EQ(BinarySearchMaxTrue(kMin, kMax,
                                [](int64_t i) -> std::optional<int64_t> {
                                  if (i > 123456789) {
                                    return std::nullopt;
                                  }
                                  return i;
                                }),
            123456789);
}

TEST(BinarySearchTest, SnappingErrorConditions) {
  // Invalid range.
  EXPECT_THAT(BinarySearchMinTrueWithStatus(
                  10, 5,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    return i;
                  }),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("start <= end")));
  EXPECT_THAT(BinarySearchMaxTrueWithStatus(
                  10, 5,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    return i;
                  }),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("start <= end")));

  // Endpoint fails condition.
  EXPECT_THAT(BinarySearchMinTrueWithStatus(
                  1, 42,
                  [](int64_t) -> absl::StatusOr<std::optional<int64_t>> {
                    return std::nullopt;
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Highest value in range fails condition")));
  EXPECT_THAT(BinarySearchMaxTrueWithStatus(
                  1, 42,
                  [](int64_t) -> absl::StatusOr<std::optional<int64_t>> {
                    return std::nullopt;
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Lowest value in range fails condition")));

  // Invalid out-of-direction snap on endpoints and midpoint for MinTrue.
  EXPECT_THAT(BinarySearchMinTrueWithStatus(
                  0, 10,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    return i + 1;
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("snapped above probed value")));
  EXPECT_THAT(BinarySearchMinTrueWithStatus(
                  0, 10,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    return i + 1;
                  },
                  BinarySearchAssumptions::kEndKnownTrue),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("snapped above probed value")));
  EXPECT_THAT(BinarySearchMinTrueWithStatus(
                  0, 10,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    if (i == 0) {
                      return std::nullopt;
                    }
                    if (i == 10) {
                      return 10;
                    }
                    return i + 1;
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("snapped above probed value")));

  // Invalid out-of-direction snap on endpoints and midpoint for MaxTrue.
  EXPECT_THAT(BinarySearchMaxTrueWithStatus(
                  0, 10,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    return i - 1;
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("snapped below probed value")));
  EXPECT_THAT(BinarySearchMaxTrueWithStatus(
                  0, 10,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    return i - 1;
                  },
                  BinarySearchAssumptions::kStartKnownTrue),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("snapped below probed value")));
  EXPECT_THAT(BinarySearchMaxTrueWithStatus(
                  0, 10,
                  [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
                    if (i == 10) {
                      return std::nullopt;
                    }
                    if (i == 0) {
                      return 0;
                    }
                    return i - 1;
                  }),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("snapped below probed value")));

  // Monotonicity violation: snapping to or past a known-false value.
  EXPECT_THAT(
      BinarySearchMinTrueWithStatus(
          0, 10,
          [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
            if (i == 0) {
              return std::nullopt;
            }
            if (i == 10) {
              return 10;
            }
            return 0;
          }),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("known-false value")));
  EXPECT_THAT(
      BinarySearchMaxTrueWithStatus(
          0, 10,
          [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
            if (i == 10) {
              return std::nullopt;
            }
            if (i == 0) {
              return 0;
            }
            return 10;
          }),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("known-false value")));

  // Status error propagation from callback at endpoint and midpoint.
  EXPECT_THAT(
      BinarySearchMinTrueWithStatus(
          0, 10,
          [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
            if (i == 5) {
              return absl::DeadlineExceededError("mid_err");
            }
            if (i == 0) {
              return std::nullopt;
            }
            return i;
          }),
      StatusIs(absl::StatusCode::kDeadlineExceeded, HasSubstr("mid_err")));
  EXPECT_THAT(
      BinarySearchMaxTrueWithStatus(
          0, 10,
          [](int64_t i) -> absl::StatusOr<std::optional<int64_t>> {
            if (i == 5) {
              return absl::UnimplementedError("mid_max_err");
            }
            if (i == 10) {
              return std::nullopt;
            }
            return i;
          }),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("mid_max_err")));
}

}  // namespace
}  // namespace xls
