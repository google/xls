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

#include "xls/tools/area_info_flags.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "absl/flags/flag.h"
#include "xls/tools/area_info_flags.pb.h"
#include "xls/tools/common_flags.h"

ABSL_FLAG(int64_t, top_n, xls::AreaInfoFlagsProto::default_instance().top_n(),
          "The number of rows to print in each breakdown.");
ABSL_FLAG(bool, per_node,
          xls::AreaInfoFlagsProto::default_instance().per_node(),
          "If true, also list the largest individual IR nodes.");
ABSL_FLAG(std::optional<std::string>, proto_out, std::nullopt,
          "Path to write a binary xls.AreaInfoProto to.");

namespace xls {

AreaInfoFlagsProto GetAreaInfoFlagsProto(std::string_view input_path) {
#define POPULATE_FLAG(__x)                         \
  {                                                \
    if (FLAGS_##__x.IsSpecifiedOnCommandLine()) {  \
      proto.set_##__x(absl::GetFlag(FLAGS_##__x)); \
    }                                              \
  }
#define POPULATE_OPTIONAL_FLAG(__x)                       \
  {                                                       \
    if (auto optional_value = absl::GetFlag(FLAGS_##__x); \
        optional_value.has_value()) {                     \
      proto.set_##__x(*optional_value);                   \
    }                                                     \
  }

  AreaInfoFlagsProto proto;
  proto.set_input_path(input_path);
  POPULATE_FLAG(top)
  POPULATE_FLAG(top_n)
  POPULATE_FLAG(per_node)
  POPULATE_OPTIONAL_FLAG(proto_out)
  return proto;

#undef POPULATE_OPTIONAL_FLAG
#undef POPULATE_FLAG
}

}  // namespace xls
