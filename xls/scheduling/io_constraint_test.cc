// Copyright 2026 The XLS Authors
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
#include <sstream>
#include <string>
#include <string_view>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/hash/hash_testing.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "xls/common/status/matchers.h"

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(IOConstraintTest, ParseValidConstraints) {
  XLS_ASSERT_OK_AND_ASSIGN(IOConstraint c,
                           ParseIOConstraint("foo:send:bar:recv:1:5"));
  EXPECT_EQ(c.SourceChannel(), "foo");
  EXPECT_EQ(c.SourceDirection(), IODirection::kSend);
  EXPECT_EQ(c.TargetChannel(), "bar");
  EXPECT_EQ(c.TargetDirection(), IODirection::kReceive);
  EXPECT_TRUE(c.HasMinimumLatency());
  EXPECT_EQ(c.MinimumLatency(), 1);
  EXPECT_TRUE(c.HasMaximumLatency());
  EXPECT_EQ(c.MaximumLatency(), 5);

  XLS_ASSERT_OK_AND_ASSIGN(IOConstraint neg,
                           ParseIOConstraint("in:recv:out:send:-3:-1"));
  EXPECT_EQ(neg.SourceChannel(), "in");
  EXPECT_EQ(neg.SourceDirection(), IODirection::kReceive);
  EXPECT_EQ(neg.TargetChannel(), "out");
  EXPECT_EQ(neg.TargetDirection(), IODirection::kSend);
  EXPECT_TRUE(neg.HasMinimumLatency());
  EXPECT_EQ(neg.MinimumLatency(), -3);
  EXPECT_TRUE(neg.HasMaximumLatency());
  EXPECT_EQ(neg.MaximumLatency(), -1);
}

TEST(IOConstraintTest, ParseNoneBounds) {
  XLS_ASSERT_OK_AND_ASSIGN(IOConstraint no_min,
                           ParseIOConstraint("a:send:b:recv:none:4"));
  EXPECT_FALSE(no_min.HasMinimumLatency());
  EXPECT_EQ(no_min.MinimumLatency(), std::numeric_limits<int64_t>::min());
  EXPECT_TRUE(no_min.HasMaximumLatency());
  EXPECT_EQ(no_min.MaximumLatency(), 4);

  XLS_ASSERT_OK_AND_ASSIGN(IOConstraint no_max,
                           ParseIOConstraint("a:send:b:recv:-2:none"));
  EXPECT_TRUE(no_max.HasMinimumLatency());
  EXPECT_EQ(no_max.MinimumLatency(), -2);
  EXPECT_FALSE(no_max.HasMaximumLatency());
  EXPECT_EQ(no_max.MaximumLatency(), std::numeric_limits<int64_t>::max());

  XLS_ASSERT_OK_AND_ASSIGN(IOConstraint unbounded,
                           ParseIOConstraint("a:recv:b:send:none:none"));
  EXPECT_FALSE(unbounded.HasMinimumLatency());
  EXPECT_FALSE(unbounded.HasMaximumLatency());
}

TEST(IOConstraintTest, HasLatencyBoundaryValues) {
  constexpr int64_t kMin = std::numeric_limits<int64_t>::min();
  constexpr int64_t kMax = std::numeric_limits<int64_t>::max();

  IOConstraint bounded("a", IODirection::kSend, "b", IODirection::kReceive,
                       kMin + 1, kMax - 1);
  EXPECT_TRUE(bounded.HasMinimumLatency());
  EXPECT_TRUE(bounded.HasMaximumLatency());

  IOConstraint unbounded("a", IODirection::kSend, "b", IODirection::kReceive,
                         kMin, kMax);
  EXPECT_FALSE(unbounded.HasMinimumLatency());
  EXPECT_FALSE(unbounded.HasMaximumLatency());
}

TEST(IOConstraintTest, ParseInvalidConstraints) {
  EXPECT_THAT(ParseIOConstraint(""),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Could not parse IO constraint")));
  EXPECT_THAT(ParseIOConstraint("a:send:b:recv:1"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Could not parse IO constraint")));
  EXPECT_THAT(ParseIOConstraint("a:send:b:recv:1:2:extra"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Could not parse IO constraint")));
  EXPECT_THAT(ParseIOConstraint("a:bad:b:recv:1:2"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("invalid channel direction")));
  EXPECT_THAT(ParseIOConstraint("a:send:b:bad:1:2"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("invalid channel direction")));
  EXPECT_THAT(ParseIOConstraint("a:send:b:recv:bad:2"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("invalid minimum latency")));
  EXPECT_THAT(ParseIOConstraint("a:send:b:recv:1:bad"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("invalid maximum latency")));
}

TEST(IOConstraintTest, EqualityAndHashing) {
  IOConstraint base("a", IODirection::kSend, "b", IODirection::kReceive, 1, 2);
  IOConstraint same("a", IODirection::kSend, "b", IODirection::kReceive, 1, 2);
  IOConstraint diff_src("c", IODirection::kSend, "b", IODirection::kReceive, 1,
                        2);
  IOConstraint diff_src_dir("a", IODirection::kReceive, "b",
                            IODirection::kReceive, 1, 2);
  IOConstraint diff_tgt("a", IODirection::kSend, "c", IODirection::kReceive, 1,
                        2);
  IOConstraint diff_tgt_dir("a", IODirection::kSend, "b", IODirection::kSend, 1,
                            2);
  IOConstraint diff_min("a", IODirection::kSend, "b", IODirection::kReceive, 0,
                        2);
  IOConstraint diff_max("a", IODirection::kSend, "b", IODirection::kReceive, 1,
                        3);

  EXPECT_EQ(base, same);
  EXPECT_FALSE(base != same);
  EXPECT_NE(base, diff_src);
  EXPECT_NE(base, diff_src_dir);
  EXPECT_NE(base, diff_tgt);
  EXPECT_NE(base, diff_tgt_dir);
  EXPECT_NE(base, diff_min);
  EXPECT_NE(base, diff_max);

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      base,
      same,
      diff_src,
      diff_src_dir,
      diff_tgt,
      diff_tgt_dir,
      diff_min,
      diff_max,
  }));
}

TEST(IOConstraintTest, StringifyAndStreamRoundTrip) {
  constexpr std::string_view kCases[] = {
      "foo:send:bar:recv:0:0",   "in:recv:out:send:-5:10",
      "a:send:b:send:none:3",    "a:recv:b:recv:-1:none",
      "x:send:y:recv:none:none",
  };
  for (std::string_view spec : kCases) {
    XLS_ASSERT_OK_AND_ASSIGN(IOConstraint parsed, ParseIOConstraint(spec));
    std::string formatted = absl::StrFormat("%v", parsed);
    EXPECT_EQ(formatted, spec);

    std::ostringstream oss;
    oss << parsed;
    EXPECT_EQ(oss.str(), spec);

    XLS_ASSERT_OK_AND_ASSIGN(IOConstraint reparsed,
                             ParseIOConstraint(formatted));
    EXPECT_EQ(reparsed, parsed);
  }
}

}  // namespace
}  // namespace xls
