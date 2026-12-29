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

#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/flags/parse.h"
#include "absl/flags/reflection.h"
#include "xls/common/proto_test_utils.h"
#include "xls/tools/area_info_flags.pb.h"

namespace xls {
namespace {

using ::xls::proto_testing::EqualsProto;

void ParseFlagsForTest(std::vector<std::string> args) {
  std::vector<char*> argv;
  argv.reserve(args.size() + 1);
  std::string prog = "area_info_flags_test";
  argv.push_back(prog.data());
  for (std::string& arg : args) {
    argv.push_back(arg.data());
  }
  absl::ParseCommandLine(static_cast<int>(argv.size()), argv.data());
}

TEST(AreaInfoFlagsTest, ProtoDefaultInstanceMatchesFlagDefaults) {
  const AreaInfoFlagsProto& defaults = AreaInfoFlagsProto::default_instance();
  EXPECT_EQ(defaults.top_n(), 20);

  AreaInfoFlagsProto empty_proto;
  EXPECT_EQ(empty_proto.top_n(), 20);

  AreaInfoFlagsProto from_flags = GetAreaInfoFlagsProto("input.ir");
  EXPECT_THAT(from_flags, EqualsProto(R"pb(input_path: "input.ir")pb"));
  EXPECT_EQ(from_flags.top_n(), defaults.top_n());
}

TEST(AreaInfoFlagsTest, FlagsOverrideFromCommandLine) {
  absl::FlagSaver flag_saver;
  ParseFlagsForTest({
      "--top=my_top",
      "--top_n=10",
      "--per_node",
      "--proto_out=/tmp/out.pb",
  });

  EXPECT_THAT(GetAreaInfoFlagsProto("input.ir"), EqualsProto(R"pb(
                input_path: "input.ir"
                top: "my_top"
                top_n: 10
                per_node: true
                proto_out: "/tmp/out.pb"
              )pb"));
}

}  // namespace
}  // namespace xls
