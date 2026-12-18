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

#include "xls/tools/scheduling_options_flags.h"

#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/flags/commandlineflag.h"
#include "absl/flags/declare.h"
#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/reflection.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xls/common/file/temp_file.h"
#include "xls/common/proto_test_utils.h"
#include "xls/common/status/matchers.h"
#include "xls/scheduling/scheduling_options.h"
#include "xls/tools/scheduling_options_flags.pb.h"

ABSL_DECLARE_FLAG(std::string, delay_model);

namespace xls {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::xls::proto_testing::EqualsProto;
using ::xls::proto_testing::Partially;

void ParseFlagsForTest(std::vector<std::string> args) {
  std::vector<char*> argv;
  std::string prog = "scheduling_options_flags_test";
  argv.push_back(prog.data());
  for (std::string& arg : args) {
    argv.push_back(arg.data());
  }
  absl::ParseCommandLine(static_cast<int>(argv.size()), argv.data());
}

TEST(SchedulingOptionsFlagsTest,
     ArcThroughputFlagsParsedFromCommandLineWithSpaces) {
  absl::CommandLineFlag* flag =
      absl::FindCommandLineFlag("arc_worst_case_throughput");
  ASSERT_NE(flag, nullptr);

  std::string error;
  ASSERT_TRUE(flag->ParseFrom("L_W1:L_R1=1, L_W2:L_R2=2", &error)) << error;

  absl::CommandLineFlag* default_flag =
      absl::FindCommandLineFlag("default_arc_worst_case_throughput");
  ASSERT_NE(default_flag, nullptr);
  ASSERT_TRUE(default_flag->ParseFrom("3", &error)) << error;

  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptionsFlagsProto proto,
                           GetSchedulingOptionsFlagsProto());

  EXPECT_THAT(proto, Partially(EqualsProto(R"pb(
                default_arc_worst_case_throughput: 3
                arc_worst_case_throughput {
                  key: "L_W1"
                  value { read_to_throughput { key: "L_R1" value: 1 } }
                }
                arc_worst_case_throughput {
                  key: "L_W2"
                  value { read_to_throughput { key: "L_R2" value: 2 } }
                }
              )pb")));
}

TEST(SchedulingOptionsFlagsTest, ArcThroughputFlagsParseInvalidFormat) {
  absl::CommandLineFlag* flag =
      absl::FindCommandLineFlag("arc_worst_case_throughput");
  ASSERT_NE(flag, nullptr);

  std::string error;

  // Missing '=T' (Single Entry)
  EXPECT_FALSE(flag->ParseFrom("L_W1:L_R1", &error));
  EXPECT_THAT(error, testing::HasSubstr(
                         "Expected L_W:L_R=T format, but found: L_W1:L_R1"));

  // Missing '=T' (Multi Entry)
  EXPECT_FALSE(flag->ParseFrom("L_W1:L_R1=1,L_W2", &error));
  EXPECT_THAT(error,
              testing::HasSubstr("Expected L_W:L_R=T format, but found: L_W2"));

  // Missing ':L_R'
  EXPECT_FALSE(flag->ParseFrom("L_W1=1", &error));
  EXPECT_THAT(error, testing::HasSubstr(
                         "Expected L_W:L_R format for arc, but found: L_W1"));

  // Too many '='
  EXPECT_FALSE(flag->ParseFrom("L_W1:L_R1=1=2", &error));
  EXPECT_THAT(error,
              testing::HasSubstr(
                  "Expected L_W:L_R=T format, but found: L_W1:L_R1=1=2"));

  // Too many ':'
  EXPECT_FALSE(flag->ParseFrom("L_W1:L_R1:L_R2=1", &error));
  EXPECT_THAT(
      error, testing::HasSubstr(
                 "Expected L_W:L_R format for arc, but found: L_W1:L_R1:L_R2"));
}

TEST(SchedulingOptionsFlagsTest,
     ArcThroughputFlagsParseErrorInvalidThroughput) {
  absl::CommandLineFlag* flag =
      absl::FindCommandLineFlag("arc_worst_case_throughput");
  ASSERT_NE(flag, nullptr);

  std::string error;
  EXPECT_FALSE(flag->ParseFrom("L_W1:L_R1=not_an_int", &error));
  EXPECT_THAT(error,
              testing::HasSubstr(
                  "Invalid throughput value for arc L_W1:L_R1: not_an_int"));
}

TEST(SchedulingOptionsFlagsTest, DelayModelSetFlagRoundTrip) {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_delay_model, "unit");

  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptionsFlagsProto proto,
                           GetSchedulingOptionsFlagsProto());
  EXPECT_EQ(proto.delay_model(), "unit");
}

TEST(SchedulingOptionsFlagsTest, FindBoundsStrategyDefaultsToAsap) {
  absl::FlagSaver saver;

  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptionsFlagsProto default_proto,
                           GetSchedulingOptionsFlagsProto());
  EXPECT_EQ(default_proto.scheduling_strategy(),
            ProtoSchedulingStrategy::SCHEDULER_TYPE_SDC);
  // Left unset so `SchedulingOptions` picks its default.
  EXPECT_FALSE(default_proto.has_find_bounds_strategy());
  XLS_ASSERT_OK_AND_ASSIGN(
      SchedulingOptions default_options,
      SetUpSchedulingOptions(default_proto, /*p=*/nullptr));
  EXPECT_EQ(default_options.find_bounds_strategy(), SchedulingStrategy::ASAP);

  absl::CommandLineFlag* flag =
      absl::FindCommandLineFlag("find_bounds_strategy");
  ASSERT_NE(flag, nullptr);
  std::string error;
  ASSERT_TRUE(flag->ParseFrom("sdc", &error)) << error;

  XLS_ASSERT_OK_AND_ASSIGN(SchedulingOptionsFlagsProto override_proto,
                           GetSchedulingOptionsFlagsProto());
  EXPECT_EQ(override_proto.find_bounds_strategy(),
            ProtoSchedulingStrategy::SCHEDULER_TYPE_SDC);
  XLS_ASSERT_OK_AND_ASSIGN(
      SchedulingOptions override_options,
      SetUpSchedulingOptions(override_proto, /*p=*/nullptr));
  EXPECT_EQ(override_options.find_bounds_strategy(), SchedulingStrategy::SDC);
}

TEST(SchedulingOptionsFlagsTest,
     RejectsSharedFlagsWithSchedulingOptionsProtoByDefault) {
  absl::FlagSaver saver;
  XLS_ASSERT_OK_AND_ASSIGN(
      TempFile sched_proto_file,
      TempFile::CreateWithContent("clock_period_ps: 500\n"));

  ParseFlagsForTest({"--delay_model=unit", "--opt_level=3",
                     absl::StrCat("--scheduling_options_proto=",
                                  sched_proto_file.path().string())});

  EXPECT_THAT(GetSchedulingOptionsFlagsProto(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot combine 'scheduling_options_proto'")));
}

TEST(SchedulingOptionsFlagsTest,
     AllowsSharedFlagsWithSchedulingOptionsProtoWhenEnabled) {
  absl::FlagSaver saver;
  XLS_ASSERT_OK_AND_ASSIGN(TempFile sched_proto_file,
                           TempFile::CreateWithContent(
                               "clock_period_ps: 500\npipeline_stages: 3\n"));

  ParseFlagsForTest({"--delay_model=unit", "--opt_level=3",
                     absl::StrCat("--scheduling_options_proto=",
                                  sched_proto_file.path().string())});

  XLS_ASSERT_OK_AND_ASSIGN(
      SchedulingOptionsFlagsProto proto,
      GetSchedulingOptionsFlagsProto({.allow_shared_flags_with_proto = true}));
  EXPECT_EQ(proto.clock_period_ps(), 500);
  EXPECT_EQ(proto.pipeline_stages(), 3);
}

TEST(SchedulingOptionsFlagsTest,
     RejectsSchedulingOnlyFlagsWithProtoEvenWhenSharedFlagsAllowed) {
  absl::FlagSaver saver;
  XLS_ASSERT_OK_AND_ASSIGN(
      TempFile sched_proto_file,
      TempFile::CreateWithContent("clock_period_ps: 500\n"));

  ParseFlagsForTest(
      {"--pipeline_stages=2", absl::StrCat("--scheduling_options_proto=",
                                           sched_proto_file.path().string())});

  EXPECT_THAT(
      GetSchedulingOptionsFlagsProto({.allow_shared_flags_with_proto = true}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Cannot combine 'scheduling_options_proto'")));
}

}  // namespace
}  // namespace xls
