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

#include "xls/common/subprocess.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "xls/common/file/get_runfile_path.h"
#include "xls/common/file/temp_directory.h"
#include "xls/common/status/matchers.h"

namespace xls {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::AllOf;
using ::testing::FieldsAre;
using ::testing::HasSubstr;

TEST(SubprocessTest, EmptyArgvFails) {
  auto result = InvokeSubprocess({}, std::nullopt);

  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

// TODO: the binaries we call in our tests (pwd, env, bash) make
// assumptions about the system. We should probably have our own little
// binary that we can invoke and test various aspects.

TEST(SubprocessTest, WorkingDirectoryDoesNotChangeParent) {
  XLS_ASSERT_OK_AND_ASSIGN(TempDirectory directory, TempDirectory::Create());
  const std::filesystem::path parent_directory =
      std::filesystem::current_path();

  XLS_ASSERT_OK_AND_ASSIGN(SubprocessResult result,
                           SubprocessErrorAsStatus(InvokeSubprocess(
                               {"pwd", "-P"}, directory.path())));

  EXPECT_EQ(result.stdout_content,
            std::filesystem::canonical(directory.path()).string() + "\n");
  EXPECT_EQ(std::filesystem::current_path(), parent_directory);
}

TEST(SubprocessTest, RelativeExecutableUsesChildWorkingDirectory) {
  if (!std::filesystem::exists("/bin/pwd")) {
    // Don't fail the test if this binary is not available on test platform.
    std::cerr << "No test binary /bin/pwd available; skipping\n";
    return;
  }
  XLS_ASSERT_OK_AND_ASSIGN(TempDirectory directory, TempDirectory::Create());

  // We symlink the /bin/pwd to our test directory, but with the same
  // name: often pwd itself is a symlink to coreutils which requires
  // argv[0] to be named exactly that.
  std::filesystem::create_symlink("/bin/pwd", directory.path() / "pwd");

  XLS_ASSERT_OK_AND_ASSIGN(SubprocessResult result,
                           SubprocessErrorAsStatus(InvokeSubprocess(
                               {"./pwd", "-P"}, directory.path())));

  EXPECT_EQ(result.stdout_content,
            std::filesystem::canonical(directory.path()).string() + "\n");
}

TEST(SubprocessTest, NonZeroExitWorks) {
  auto result =
      InvokeSubprocess({"/usr/bin/env", "bash", "-c",
                        "echo -n hey && echo -n hello >&2 && exit 10"},
                       std::nullopt);

  EXPECT_THAT(result, IsOkAndHolds(FieldsAre(
                          /*stdout_content=*/"hey",
                          /*stderr_content=*/"hello",
                          /*exit_status=*/10,
                          /*normal_termination=*/true,
                          /*timeout_expired=*/false)));
}

TEST(SubprocessTest, CrashingExitWorks) {
  auto result =
      InvokeSubprocess({"/usr/bin/env", "bash", "-c",
                        "echo -n hey && echo -n hello >&2 && kill -ABRT $$"},
                       std::nullopt);

  EXPECT_THAT(result, IsOkAndHolds(FieldsAre(
                          /*stdout_content=*/_,
                          /*stderr_content=*/"hello",
                          /*exit_status=*/_,
                          /*normal_termination=*/false,
                          /*timeout_expired=*/false)));
}

TEST(SubprocessTest, WatchdogFastExitWorks) {
  absl::Time start_time = absl::Now();
  auto result = InvokeSubprocess({"/usr/bin/env", "bash", "-c", "exit 0"},
                                 std::nullopt, absl::Milliseconds(60000));
  absl::Duration duration = absl::Now() - start_time;

  EXPECT_THAT(result, IsOkAndHolds(FieldsAre(
                          /*stdout_content=*/"",
                          /*stderr_content=*/"",
                          /*exit_status=*/0,
                          /*normal_termination=*/true,
                          /*timeout_expired=*/false)));
  EXPECT_LT(absl::ToInt64Milliseconds(duration), 10000);
}

TEST(SubprocessTest, WatchdogWorks) {
  auto result = InvokeSubprocess({"/usr/bin/env", "bash", "-c", "sleep 10"},
                                 std::nullopt, absl::Milliseconds(50));

  EXPECT_THAT(result, IsOkAndHolds(FieldsAre(
                          /*stdout_content=*/"",
                          /*stderr_content=*/"",
                          /*exit_status=*/_,
                          /*normal_termination=*/false,
                          /*timeout_expired=*/true)));
}

TEST(SubprocessTest, ErrorAsStatusFailingCommand) {
  auto result = SubprocessErrorAsStatus(
      InvokeSubprocess({"/usr/bin/env", "bash", "-c",
                        "echo hey && echo hello >&2 && /bin/false"},
                       std::nullopt));

  ASSERT_THAT(result, StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(result.status().ToString(), HasSubstr("hey"));
  EXPECT_THAT(result.status().ToString(), HasSubstr("hello"));
}

TEST(SubprocessTest, WorkingCommandWorks) {
  absl::StatusOr<SubprocessResult> result_or_status =
      SubprocessErrorAsStatus(InvokeSubprocess(
          {"/usr/bin/env", "bash", "-c", "echo hey && echo hello >&2"},
          std::nullopt));

  XLS_ASSERT_OK(result_or_status);
  EXPECT_EQ(result_or_status->stdout_content, "hey\n");
  EXPECT_EQ(result_or_status->stderr_content, "hello\n");
}

TEST(SubprocessTest, LargeOutputToStdoutFirstWorks) {
  absl::StatusOr<SubprocessResult> result_or_status = SubprocessErrorAsStatus(
      InvokeSubprocess({"/usr/bin/env", "bash", "-c",
                        "/usr/bin/env seq 10000 && echo hello >&2"},
                       std::nullopt));

  XLS_ASSERT_OK(result_or_status);
  EXPECT_THAT(result_or_status->stdout_content, HasSubstr("\n10000\n"));
  EXPECT_EQ(result_or_status->stderr_content, "hello\n");
}

TEST(SubprocessTest, LargeOutputToStderrFirstWorks) {
  absl::StatusOr<SubprocessResult> result_or_status = SubprocessErrorAsStatus(
      InvokeSubprocess({"/usr/bin/env", "bash", "-c",
                        "/usr/bin/env seq 10000 >&2 && echo hello"},
                       std::nullopt));

  XLS_ASSERT_OK(result_or_status);
  EXPECT_EQ(result_or_status->stdout_content, "hello\n");
  EXPECT_THAT(result_or_status->stderr_content, HasSubstr("\n10000\n"));
}

TEST(SubprocessTest, ErrorAsStatusWorks) {
  // Translates abnormal termination.
  SubprocessResult bad_exit{.stderr_content = "word_a",
                            .normal_termination = false};
  absl::StatusOr<SubprocessResult> exit_payload = bad_exit;
  absl::StatusOr<SubprocessResult> exit_result =
      SubprocessErrorAsStatus(exit_payload);
  EXPECT_THAT(exit_result,
              StatusIs(absl::StatusCode::kInternal, HasSubstr("word_a")));

  // Translates non-zero exit code.
  SubprocessResult bad_code{.stdout_content = "word_c",
                            .stderr_content = "word_d",
                            .exit_status = 4,
                            .normal_termination = true};
  absl::StatusOr<SubprocessResult> code_payload = bad_code;
  absl::StatusOr<SubprocessResult> code_result =
      SubprocessErrorAsStatus(code_payload);
  EXPECT_THAT(code_result,
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("word_c"), HasSubstr("word_d"))));

  // Passes status through intact.
  absl::StatusOr<SubprocessResult> status = absl::AbortedError("word_e");
  absl::StatusOr<SubprocessResult> same_status =
      SubprocessErrorAsStatus(status);
  EXPECT_THAT(same_status,
              StatusIs(absl::StatusCode::kAborted, HasSubstr("word_e")));
}

TEST(SubprocessTest, ResultsUnpackToStringPair) {
  SubprocessResult payload{.stdout_content = "hello",
                           .stderr_content = "there"};
  absl::StatusOr<SubprocessResult> result = payload;
  absl::StatusOr<std::pair<std::string, std::string>> transformed =
      SubprocessResultToStrings(result);
  EXPECT_THAT(transformed, IsOkAndHolds(testing::Pair("hello", "there")));

  absl::StatusOr<SubprocessResult> status = absl::InternalError("bad arg");
  absl::StatusOr<std::pair<std::string, std::string>> same_status =
      SubprocessResultToStrings(status);
  EXPECT_THAT(same_status,
              StatusIs(absl::StatusCode::kInternal, HasSubstr("bad arg")));
}

TEST(SubprocessTest, EnvironmentVariables) {
  auto result = InvokeSubprocess(
      {"/usr/bin/env", "bash", "-c", "echo ${FOO}"}, std::nullopt, std::nullopt,
      {EnvironmentVariable{.name = "FOO", .value = "BAR"}});

  EXPECT_THAT(result, IsOkAndHolds(FieldsAre(
                          /*stdout=*/"BAR\n",
                          /*stderr=*/"",
                          /*exit_status=*/0,
                          /*normal_termination=*/true,
                          /*timeout_expired=*/false)));
}

TEST(SubprocessTest, DoesNotInheritExtraFileDescriptors) {
  XLS_ASSERT_OK_AND_ASSIGN(TempDirectory directory, TempDirectory::Create());
  XLS_ASSERT_OK_AND_ASSIGN(std::filesystem::path helper_path,
                           GetXlsRunfilePath("xls/common/subprocess_helper"));
  int extra_fd = open(directory.path().c_str(), O_RDONLY);
  ASSERT_GE(extra_fd, 3);
  absl::Cleanup close_extra_fd = [extra_fd] { close(extra_fd); };
  ASSERT_EQ(fcntl(extra_fd, F_GETFD) & FD_CLOEXEC, 0);

  std::string fd_path = absl::StrCat("/dev/fd/", extra_fd);
  ASSERT_TRUE(std::filesystem::exists(fd_path));

  XLS_ASSERT_OK_AND_ASSIGN(
      SubprocessResult result,
      InvokeSubprocess({helper_path.string(), fd_path, helper_path.string()},
                       std::nullopt));

  EXPECT_TRUE(result.normal_termination);
  EXPECT_EQ(result.exit_status, ENOENT);
  EXPECT_THAT(result.stderr_content,
              HasSubstr("Subprocess helper failed to chdir to target"));
}

}  // namespace
}  // namespace xls
