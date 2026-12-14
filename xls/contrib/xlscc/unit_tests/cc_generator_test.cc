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

#include "xls/contrib/xlscc/unit_tests/cc_generator.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/strip.h"
#include "xls/common/file/get_runfile_path.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/contrib/xlscc/unit_tests/unit_test.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/ir/events.h"
#include "xls/ir/function.h"
#include "xls/ir/ir_parser.h"
#include "xls/ir/package.h"
#include "xls/ir/value.h"

namespace xlscc {
namespace {

class CcGeneratorTest : public XlsccTestBase {
 protected:
  absl::StatusOr<xls::Value> TranslateAndInterpret(std::string_view cpp_src) {
    XLS_ASSIGN_OR_RETURN(std::vector<std::string> base_args,
                         GetClangArgForIntTest());
    XLS_ASSIGN_OR_RETURN(
        std::string compat_path,
        xls::GetXlsRunfilePath(
            "xls/contrib/xlscc/synth_only/ac_compat/ac_int.h"));
    std::string_view compat_dir = compat_path;
    XLS_RET_CHECK(absl::ConsumeSuffix(&compat_dir, "/ac_int.h"));
    std::string compat_include = absl::StrCat("-I", compat_dir);

    std::vector<std::string_view> argv;
    argv.reserve(base_args.size() + 1);
    argv.push_back(compat_include);
    for (const std::string& arg : base_args) {
      argv.push_back(arg);
    }

    XLS_ASSIGN_OR_RETURN(std::string ir, SourceToIr(cpp_src, nullptr, argv));
    XLS_ASSIGN_OR_RETURN(std::unique_ptr<xls::Package> pkg,
                         xls::Parser::ParsePackage(ir));
    XLS_ASSIGN_OR_RETURN(xls::Function * top, pkg->GetTopAsFunction());
    absl::flat_hash_map<std::string, xls::Value> args;
    XLS_ASSIGN_OR_RETURN(xls::InterpreterResult<xls::Value> result,
                         xls::InterpretFunctionKwargs(top, args));
    XLS_RETURN_IF_ERROR(result.events.ToStatus());
    return result.value;
  }
};

class CcGeneratorSeedTest : public CcGeneratorTest,
                            public testing::WithParamInterface<uint32_t> {};

TEST_P(CcGeneratorSeedTest, GenerateGeneralTestTranslatesAndInterpretsCleanly) {
  std::string cpp_src = GenerateGeneralTest(GetParam());
  XLS_ASSERT_OK_AND_ASSIGN(xls::Value value, TranslateAndInterpret(cpp_src));
  EXPECT_GT(value.GetFlatBitCount(), 0);
}

TEST_P(CcGeneratorSeedTest, GenerateTestBuiltinIntTranslatesCleanly) {
  XLS_EXPECT_OK(
      TranslateAndInterpret(GenerateTest(GetParam(), VariableType::kInt)));
}

INSTANTIATE_TEST_SUITE_P(Seeds, CcGeneratorSeedTest,
                         testing::Range<uint32_t>(0, 25));

TEST_F(CcGeneratorTest, GenerateTestAcIntTranslatesCleanly) {
  for (uint32_t seed = 0; seed < 5; ++seed) {
    SCOPED_TRACE(absl::StrCat("seed=", seed));
    XLS_EXPECT_OK(
        TranslateAndInterpret(GenerateTest(seed, VariableType::kAcInt)));
  }
}

TEST_F(CcGeneratorTest, GenerateTestAcFixedTranslatesCleanly) {
  for (uint32_t seed = 0; seed < 5; ++seed) {
    SCOPED_TRACE(absl::StrCat("seed=", seed));
    XLS_EXPECT_OK(
        TranslateAndInterpret(GenerateTest(seed, VariableType::kAcFixed)));
  }
}

TEST(CcGeneratorBoundsTest,
     BuiltinIntGenerateTestAvoidsDivisionAndUnpromotedOverflow) {
  bool saw_unsigned_promotion = false;
  for (uint32_t seed = 0; seed < 200; ++seed) {
    SCOPED_TRACE(absl::StrCat("seed=", seed));
    std::string src = GenerateTest(seed, VariableType::kInt);
    std::string::size_type top_pos = src.find("#pragma hls_top");
    ASSERT_NE(top_pos, std::string::npos);
    std::string_view body = std::string_view(src).substr(top_pos);
    EXPECT_FALSE(absl::StrContains(body, " / "));
    EXPECT_FALSE(absl::StrContains(body, " /= "));
    EXPECT_FALSE(absl::StrContains(body, "++"));
    EXPECT_FALSE(absl::StrContains(body, "--"));
    if (absl::StrContains(body, "(unsigned int)(") ||
        absl::StrContains(body, "(unsigned long long)(")) {
      saw_unsigned_promotion = true;
    }
  }
  EXPECT_TRUE(saw_unsigned_promotion);
}

TEST(CcGeneratorBoundsTest, Unsigned63BitAcTypesEmitNonZeroUnsignedLiterals) {
  bool saw_nonzero_63bit_ac_int = false;
  bool saw_nonzero_63bit_ac_fixed = false;
  for (uint32_t seed = 0;
       seed < 5000 && !(saw_nonzero_63bit_ac_int && saw_nonzero_63bit_ac_fixed);
       ++seed) {
    std::string int_src = GenerateTest(seed, VariableType::kAcInt);
    if (absl::StrContains(int_src, "ac_int<63, false> result = ") &&
        !absl::StrContains(int_src, "ac_int<63, false> result = 0ULL;")) {
      saw_nonzero_63bit_ac_int = true;
    }
    std::string fixed_src = GenerateTest(seed, VariableType::kAcFixed);
    if (absl::StrContains(fixed_src, ", 63, false,") &&
        absl::StrContains(fixed_src, "ULL;") &&
        !absl::StrContains(fixed_src, "= 0ULL;")) {
      saw_nonzero_63bit_ac_fixed = true;
    }
  }
  EXPECT_TRUE(saw_nonzero_63bit_ac_int);
  EXPECT_TRUE(saw_nonzero_63bit_ac_fixed);
}

}  // namespace
}  // namespace xlscc
