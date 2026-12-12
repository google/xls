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

#ifndef XLS_SCHEDULING_IO_CONSTRAINT_H_
#define XLS_SCHEDULING_IO_CONSTRAINT_H_

#include <cstdint>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "xls/ir/channel.h"

namespace xls {

using IODirection = ChannelDirection;

// This represents a constraint saying that interactions on the given
// `source_channel` of the type specified by the given `source_direction`
// must occur between `minimum_latency` and `maximum_latency` (inclusive) cycles
// before interactions on the given `target_channel` of the type specified by
// the given `target_direction`.
class IOConstraint {
 public:
  IOConstraint(std::string_view source_channel, IODirection source_direction,
               std::string_view target_channel, IODirection target_direction,
               int64_t minimum_latency, int64_t maximum_latency)
      : source_channel_(source_channel),
        source_direction_(source_direction),
        target_channel_(target_channel),
        target_direction_(target_direction),
        minimum_latency_(minimum_latency),
        maximum_latency_(maximum_latency) {}

  std::string SourceChannel() const { return source_channel_; }

  IODirection SourceDirection() const { return source_direction_; }

  std::string TargetChannel() const { return target_channel_; }

  IODirection TargetDirection() const { return target_direction_; }

  bool HasMinimumLatency() const {
    return minimum_latency_ != std::numeric_limits<int64_t>::min();
  }

  int64_t MinimumLatency() const { return minimum_latency_; }

  bool HasMaximumLatency() const {
    return maximum_latency_ != std::numeric_limits<int64_t>::max();
  }

  int64_t MaximumLatency() const { return maximum_latency_; }

  friend bool operator==(const IOConstraint& lhs, const IOConstraint& rhs) {
    return lhs.source_channel_ == rhs.source_channel_ &&
           lhs.source_direction_ == rhs.source_direction_ &&
           lhs.target_channel_ == rhs.target_channel_ &&
           lhs.target_direction_ == rhs.target_direction_ &&
           lhs.minimum_latency_ == rhs.minimum_latency_ &&
           lhs.maximum_latency_ == rhs.maximum_latency_;
  }
  friend bool operator!=(const IOConstraint& lhs, const IOConstraint& rhs) {
    return !(lhs == rhs);
  }

  template <typename H>
  friend H AbslHashValue(H h, const IOConstraint& s) {
    return H::combine(std::move(h), s.source_channel_, s.source_direction_,
                      s.target_channel_, s.target_direction_,
                      s.minimum_latency_, s.maximum_latency_);
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const IOConstraint& constraint) {
    auto dir_to_string = [](IODirection dir) {
      return dir == IODirection::kSend ? "send" : "recv";
    };
    auto min_limit_to_string = [&constraint]() -> std::string {
      if (!constraint.HasMinimumLatency()) {
        return "none";
      }
      return absl::StrCat(constraint.minimum_latency_);
    };
    auto max_limit_to_string = [&constraint]() -> std::string {
      if (!constraint.HasMaximumLatency()) {
        return "none";
      }
      return absl::StrCat(constraint.maximum_latency_);
    };
    absl::Format(&sink, "%s:%s:%s:%s:%s:%s", constraint.source_channel_,
                 dir_to_string(constraint.source_direction_),
                 constraint.target_channel_,
                 dir_to_string(constraint.target_direction_),
                 min_limit_to_string(), max_limit_to_string());
  }

  friend std::ostream& operator<<(std::ostream& os,
                                  const IOConstraint& constraint) {
    os << absl::StreamFormat("%v", constraint);
    return os;
  }

 private:
  std::string source_channel_;
  IODirection source_direction_ = IODirection::kReceive;
  std::string target_channel_;
  IODirection target_direction_ = IODirection::kSend;
  int64_t minimum_latency_ = 0;
  int64_t maximum_latency_ = 0;
};

// Parses an IOConstraint from the flag format
// `<source>:<send|recv>:<target>:<send|recv>:<min|none>:<max|none>`.
absl::StatusOr<IOConstraint> ParseIOConstraint(std::string_view str);

}  // namespace xls

#endif  // XLS_SCHEDULING_IO_CONSTRAINT_H_
