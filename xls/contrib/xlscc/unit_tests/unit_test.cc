// Copyright 2021 The XLS Authors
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

#include "xls/contrib/xlscc/unit_tests/unit_test.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <list>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/log_severity.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/log_entry.h"
#include "absl/log/log_sink_registry.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "clang/include/clang/AST/Decl.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/codegen/module_signature.pb.h"
#include "xls/common/file/get_runfile_path.h"
#include "xls/common/file/temp_directory.h"
#include "xls/common/file/temp_file.h"
#include "xls/common/source_location.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/contrib/xlscc/cc_parser.h"
#include "xls/contrib/xlscc/hls_block.pb.h"
#include "xls/contrib/xlscc/metadata_output.pb.h"
#include "xls/contrib/xlscc/translator.h"
#include "xls/contrib/xlscc/translator_types.h"
#include "xls/contrib/xlscc/xlscc_logging.h"
#include "xls/interpreter/block_evaluator.h"
#include "xls/interpreter/block_interpreter.h"
#include "xls/interpreter/channel_queue.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/interpreter/interpreter_proc_runtime.h"
#include "xls/interpreter/serial_proc_runtime.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/events.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/public/ir_parser.h"
#include "xls/tools/codegen.h"
#include "xls/tools/codegen_flags.pb.h"
#include "xls/tools/opt.h"
#include "xls/tools/scheduling_options_flags.pb.h"

using ::testing::Optional;

const int determinism_test_repeat_count = 3;

CapturedLogEntry::CapturedLogEntry() = default;

CapturedLogEntry::CapturedLogEntry(const ::absl::LogEntry& entry)
    : text_message(entry.text_message()),
      log_severity(entry.log_severity()),
      verbosity(entry.verbosity()),
      source_filename(entry.source_filename()),
      source_basename(entry.source_basename()),
      source_line(entry.source_line()),
      prefix(entry.prefix()) {}

XlsccTestBase::XlsccTestBase() { ::absl::AddLogSink(this); }

XlsccTestBase::~XlsccTestBase() { ::absl::RemoveLogSink(this); }

void XlsccTestBase::Send(const ::absl::LogEntry& entry) {
  if (entry.log_severity() == absl::LogSeverity::kInfo) {
    return;
  }

  log_entries_.emplace_back(entry);
  LOG(INFO) << "LogEntry: " << entry.text_message();
}

void XlsccTestBase::Run(const absl::flat_hash_map<std::string, uint64_t>& args,
                        uint64_t expected, std::string_view cpp_source,
                        xabsl::SourceLocation loc,
                        std::vector<std::string_view> clang_argv,
                        int64_t max_unroll_iters) {
  if (VLOG_IS_ON(1)) {
    std::ostringstream input_str;
    for (const auto& [key, val] : args) {
      input_str << key << ":" << val << " ";
    }
    VLOG(1) << absl::StrFormat("Run test in (%s) out %i", input_str.str(),
                               expected)
            << std::endl;
  }
  testing::ScopedTrace trace(loc.file_name(), loc.line(), "Run failed");
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string ir, SourceToIr(cpp_source, nullptr, clang_argv,
                                 /*io_test_mode=*/false, max_unroll_iters));
  RunAndExpectEq(args, expected, ir, false, false, loc);
}

void XlsccTestBase::Run(
    const absl::flat_hash_map<std::string, xls::Value>& args,
    xls::Value expected, std::string_view cpp_source, xabsl::SourceLocation loc,
    std::vector<std::string_view> clang_argv, int64_t max_unroll_iters) {
  testing::ScopedTrace trace(loc.file_name(), loc.line(), "Run failed");
  XLS_ASSERT_OK_AND_ASSIGN(
      std::string ir, SourceToIr(cpp_source, nullptr, clang_argv,
                                 /*io_test_mode=*/false, max_unroll_iters));
  RunAndExpectEq(args, expected, ir, false, false, loc);
}

void XlsccTestBase::RunAcDatatypeTest(
    const absl::flat_hash_map<std::string, uint64_t>& args, uint64_t expected,
    std::string_view cpp_source, xabsl::SourceLocation loc) {
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<std::string> clang_args,
                           GetClangArgForIntTest());
  std::vector<std::string_view> clang_argv(clang_args.begin(),
                                           clang_args.end());
  Run(args, expected, cpp_source, loc, clang_argv);
}

absl::StatusOr<std::string> XlsccTestBase::CreateAcDatatypesIncludeDir() const {
  if (!temp_dir_.has_value()) {
    XLS_ASSIGN_OR_RETURN(xls::TempDirectory temp_dir,
                         xls::TempDirectory::Create());
    temp_dir_ = std::move(temp_dir);
  }

  XLS_ASSIGN_OR_RETURN(std::string ac_int_path,
                       xls::GetXlsRunfilePath("include/ac_int.h",
                                              /*package=*/"ac_datatypes"));

  std::filesystem::path ac_datatypes_src =
      std::filesystem::path(ac_int_path).parent_path().parent_path();

  std::filesystem::path include_dir = temp_dir_->path();
  std::filesystem::path ac_datatypes_symlink = include_dir / "ac_datatypes";

  if (!std::filesystem::exists(ac_datatypes_symlink)) {
    std::error_code ec;
    std::filesystem::create_directory_symlink(ac_datatypes_src,
                                              ac_datatypes_symlink, ec);
    if (ec) {
      return absl::InternalError(
          absl::StrCat("Failed to create symlink: ", ec.message()));
    }
  }

  return include_dir.string();
}

absl::StatusOr<std::vector<std::string>> XlsccTestBase::GetClangArgForIntTest()
    const {
  XLS_ASSIGN_OR_RETURN(
      std::string xls_int_path,
      xls::GetXlsRunfilePath("xls/contrib/xlscc/synth_only/xls_int.h"));

  auto xls_int_dir = std::filesystem::path(xls_int_path).parent_path();

  XLS_ASSIGN_OR_RETURN(std::string ac_include_dir,
                       CreateAcDatatypesIncludeDir());

  std::vector<std::string> argv;
  argv.push_back(std::string("-I") + xls_int_dir.string());
  argv.push_back(std::string("-isystem") + ac_include_dir);
  argv.push_back(std::string("-I") + (std::filesystem::path(ac_include_dir) /
                                      "ac_datatypes" / "include")
                                         .string());
  argv.push_back("-D__SYNTHESIS__");
  return argv;
}

void XlsccTestBase::RunWithStatics(
    const absl::flat_hash_map<std::string, xls::Value>& args,
    const absl::Span<xls::Value>& expected_outputs, std::string_view cpp_source,
    xabsl::SourceLocation loc) {
  testing::ScopedTrace trace(loc.file_name(), loc.line(),
                             "RunWithStatics failed");

  xlscc::GeneratedFunction* pfunc = nullptr;

  XLS_ASSERT_OK_AND_ASSIGN(std::string ir, SourceToIr(cpp_source, &pfunc));

  ASSERT_NE(pfunc, nullptr);

  ASSERT_GT(pfunc->static_values.size(), 0);

  ASSERT_EQ(pfunc->io_ops.size(), 0);

  XLS_ASSERT_OK_AND_ASSIGN(package_, ParsePackage(ir));

  XLS_ASSERT_OK_AND_ASSIGN(xls::Function * top_func,
                           package_->GetTopAsFunction());

  const absl::Span<xls::Param* const> params = top_func->params();

  ASSERT_GE(params.size(), pfunc->static_values.size());

  absl::flat_hash_map<const clang::NamedDecl*, std::string> static_param_names;
  absl::flat_hash_map<const clang::NamedDecl*, xls::Value> static_state;
  for (const xlscc::SideEffectingParameter& param :
       pfunc->side_effecting_parameters) {
    CHECK(param.type == xlscc::SideEffectingParameterType::kStatic);
    const xls::Value& init_value =
        pfunc->static_values.at(param.static_value).rvalue();
    static_param_names[param.static_value] = param.param_name;
    CHECK(!static_state.contains(param.static_value));
    static_state[param.static_value] = init_value;
  }

  for (const xls::Value& expected_output : expected_outputs) {
    absl::flat_hash_map<std::string, xls::Value> args_with_statics = args;

    for (const clang::NamedDecl* decl :
         pfunc->GetDeterministicallyOrderedStaticValues()) {
      args_with_statics[static_param_names.at(decl)] = static_state.at(decl);
    }

    XLS_ASSERT_OK_AND_ASSIGN(xls::Value actual,
                             DropInterpreterEvents(xls::InterpretFunctionKwargs(
                                 top_func, args_with_statics)));
    XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Value> returns,
                             actual.GetElements());
    ASSERT_EQ(returns.size(), pfunc->static_values.size() + 1);

    {
      int i = 0;
      for (const clang::NamedDecl* decl :
           pfunc->GetDeterministicallyOrderedStaticValues()) {
        CHECK(static_state.contains(decl));
        static_state[decl] = returns[i++];
      }
    }

    EXPECT_EQ(returns[pfunc->static_values.size()], expected_output);
  }
}

template <typename... Args>
std::string ErrorMessage(const xls::SourceInfo& loc,
                         const absl::FormatSpec<Args...>& format,
                         const Args&... args) {
  std::string result = absl::StrFormat(format, args...);
  for (const xls::SourceLocation& location : loc.locations) {
    absl::StrAppend(&result, "\n", location.ToString());
  }
  return result;
}

absl::Status XlsccTestBase::ScanFile(
    xls::TempFile& temp, std::vector<std::string_view> clang_argv,
    bool io_test_mode, bool error_on_init_interval, bool error_on_uninitialized,
    xls::SourceLocation loc, bool fail_xlscc_check, int64_t max_unroll_iters,
    const char* top_class_name) {
  auto parser = std::make_unique<xlscc::CCParser>();
  XLS_RETURN_IF_ERROR(ScanTempFileWithContent(
      temp, clang_argv, parser.get(), /*top_name=*/"my_package",
      /*top_class_name=*/top_class_name));
  // When loop unrolling is failing, it tends to run slowly.
  // Since there are several unit tests to check the failing case, the maximum
  // loop iterations is set lower than in the main tool interface to make
  // the test run in a reasonable time.
  translator_ = std::make_unique<xlscc::Translator>(
      error_on_init_interval,
      /*error_on_uninitialized=*/error_on_uninitialized,
      /*generate_new_fsm=*/generate_new_fsm_,
      /*merge_states=*/merge_states_,
      /*split_states_on_channel_ops=*/split_states_on_channel_ops_,
      /*debug_ir_trace_flags=*/
      xlscc::DebugIrTraceFlags(xlscc::DebugIrTraceFlags_FSMStates),
      /*max_unroll_iters=*/(max_unroll_iters > 0) ? max_unroll_iters : 100,
      /*warn_unroll_iters=*/100, /*z3_rlimit=*/-1,
      /*op_ordering=*/xlscc::IOOpOrdering::kLexical, std::move(parser),
      /*fsm_state_element_sharing_criterion=*/
      fsm_state_element_sharing_criterion_);
  if (io_test_mode) {
    translator_->SetIOTestMode();
  }
  if (fail_xlscc_check) {
    auto source_info = xls::SourceInfo(loc);
    XLSCC_CHECK(false, source_info);
  }
  return absl::OkStatus();
}

absl::Status XlsccTestBase::ScanFile(
    std::string_view cpp_src, std::vector<std::string_view> clang_argv,
    bool io_test_mode, bool error_on_init_interval, bool error_on_uninitialized,
    xls::SourceLocation loc, bool fail_xlscc_check, int64_t max_unroll_iters,
    const char* top_class_name) {
  XLS_ASSIGN_OR_RETURN(xls::TempFile temp,
                       xls::TempFile::CreateWithContent(cpp_src, ".cc"));
  return ScanFile(temp, clang_argv, io_test_mode, error_on_init_interval,
                  error_on_uninitialized, loc, fail_xlscc_check,
                  max_unroll_iters, top_class_name);
}

/* static */ absl::Status XlsccTestBase::ScanTempFileWithContent(
    std::string_view cpp_src, std::vector<std::string_view> argv,
    xlscc::CCParser* translator, const char* top_name,
    const char* top_class_name) {
  XLS_ASSIGN_OR_RETURN(xls::TempFile temp,
                       xls::TempFile::CreateWithContent(cpp_src, ".cc"));
  return ScanTempFileWithContent(temp, argv, translator, top_name,
                                 top_class_name);
}

/* static */ absl::Status XlsccTestBase::ScanTempFileWithContent(
    xls::TempFile& temp, std::vector<std::string_view> argv,
    xlscc::CCParser* translator, const char* top_name,
    const char* top_class_name) {

  absl::Status ret;
  argv.push_back("-Werror");
  argv.push_back("-Wall");
  argv.push_back("-Wno-unknown-pragmas");
  if (top_name != nullptr) {
    XLS_RETURN_IF_ERROR(translator->SelectTop(top_name, top_class_name));
  }
  XLS_RETURN_IF_ERROR(translator->ScanFile(
      temp.path().c_str(), argv.empty()
                               ? absl::Span<std::string_view>()
                               : absl::MakeSpan(&argv[0], argv.size())));
  return absl::OkStatus();
}

absl::StatusOr<std::string> XlsccTestBase::SourceToIr(
    std::string_view cpp_src, xlscc::GeneratedFunction** pfunc,
    const std::vector<std::string_view>& clang_argv, bool io_test_mode,
    int64_t max_unroll_iters) {
  XLS_ASSIGN_OR_RETURN(xls::TempFile temp,
                       xls::TempFile::CreateWithContent(cpp_src, ".cc"));
  XLS_ASSIGN_OR_RETURN(
      std::string ir,
      SourceToIr(temp, pfunc, clang_argv, io_test_mode, max_unroll_iters));
  return ir;
}

absl::StatusOr<std::string> XlsccTestBase::SourceToIr(
    xls::TempFile& temp, xlscc::GeneratedFunction** pfunc,
    const std::vector<std::string_view>& clang_argv, bool io_test_mode,
    int64_t max_unroll_iters) {
  std::list<std::string> ir_texts;
  std::string ret_text;

  for (size_t test_i = 0; test_i < determinism_test_repeat_count; ++test_i) {
    log_entries_.clear();
    XLS_RETURN_IF_ERROR(ScanFile(temp, clang_argv, io_test_mode,
                                 /*error_on_init_interval=*/false,
                                 /*error_on_uninitialized=*/false,
                                 /*loc=*/xls::SourceLocation(),
                                 /*fail_xlscc_check=*/false, max_unroll_iters));
    package_ = std::make_unique<xls::Package>("my_package");
    absl::flat_hash_map<const clang::NamedDecl*, xlscc::ChannelBundle>
        top_channel_injections = {};

    XLS_ASSIGN_OR_RETURN(xlscc::GeneratedFunction * func,
                         translator_->GenerateIR_Top_Function(
                             package_.get(), top_channel_injections));

    testing::Test::RecordProperty(
        "GraphViz file", Debug_GenerateSliceGraph(*func, package_.get()));

    XLS_RETURN_IF_ERROR(package_->SetTopByName(func->xls_func->name()));
    if (pfunc != nullptr) {
      *pfunc = func;
    }
    translator_->AddSourceInfoToPackage(*package_);
    ret_text = package_->DumpIr();
    ir_texts.push_back(ret_text);
  }

  // Determinism test
  for (const std::string& text : ir_texts) {
    EXPECT_EQ(text, ret_text) << "Failed determinism test";
  }
  return ret_text;
}

static absl::Status LogInterpreterEvents(std::string_view entity_name,
                                         const xls::InterpreterEvents& events) {
  for (const auto& tm : events.GetTraceMessages()) {
    std::string unescaped_msg;
    XLS_RET_CHECK(absl::CUnescape(tm.message(), &unescaped_msg));
    LOG(INFO) << "Proc " << entity_name << " trace: " << unescaped_msg;
  }
  for (const std::string& msg : events.GetAssertMessages()) {
    std::string unescaped_msg;
    XLS_RET_CHECK(absl::CUnescape(msg, &unescaped_msg));
    LOG(INFO) << "Proc " << entity_name << " assert: " << unescaped_msg;
  }
  return absl::OkStatus();
}

void XlsccTestBase::BuildTestIR(
    std::string_view content, std::optional<xlscc::HLSBlock> block_spec,
    int top_level_init_interval, const char* top_class_name,
    absl::flat_hash_set<std::string>& direct_in_channels_by_name) {
  std::list<std::string> ir_texts;
  std::string package_text;

  // file names are included in the package IR. Reuse same file name to
  // prevent non-determinism in IR text
  XLS_ASSERT_OK_AND_ASSIGN(xls::TempFile temp,
                           xls::TempFile::CreateWithContent(content, ".cc"));
  for (size_t test_i = 0; test_i < determinism_test_repeat_count; ++test_i) {
    log_entries_.clear();
    XLS_ASSERT_OK(ScanFile(temp,
                           /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false,
                           /*error_on_uninitialized=*/false,
                           xls::SourceLocation(),
                           /*fail_xlscc_check=*/false,
                           /*max_unroll_iters=*/0,
                           /*top_class_name=*/top_class_name));

    // Use RuntimeMutuallyExclusive for mutual exclusion tests.
    package_ = std::make_unique<xls::Package>("my_package");
    if (block_spec.has_value()) {
      block_spec_ = block_spec.value();
      XLS_ASSERT_OK(
          translator_
              ->GenerateIR_Block(
                  package_.get(), block_spec.value(), top_level_init_interval,
                  xlscc::ChannelOptions{
                      .default_strictness =
                          xls::ChannelStrictness::kRuntimeMutuallyExclusive})
              .status());
    } else {
      XLS_ASSERT_OK(
          translator_
              ->GenerateIR_BlockFromClass(
                  package_.get(), &block_spec_, top_level_init_interval,
                  xlscc::ChannelOptions{
                      .default_strictness =
                          xls::ChannelStrictness::kRuntimeMutuallyExclusive})
              .status());
    }
    package_text = package_->DumpIr();
    ir_texts.push_back(package_text);
  }

  // Determinism test
  for (const std::string& text : ir_texts) {
    EXPECT_EQ(package_text, text) << "Failed determinism test";
  }

  VLOG(1) << "Package IR: ";
  VLOG(1) << package_text;

  XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                           translator_->GetTopFunction());

  const xlscc::GeneratedFunction* top_func =
      translator_->GetGeneratedFunction(top_decl);

  testing::Test::RecordProperty(
      "GraphViz file", Debug_GenerateSliceGraph(*top_func, package_.get()));

  for (const xlscc::HLSChannel& ch : block_spec_.channels()) {
    if (ch.type() == xlscc::CHANNEL_TYPE_DIRECT_IN) {
      direct_in_channels_by_name.insert(ch.name());
    }
  }

  // Test serializing and parsing
  {
    std::string package_text = package_->DumpIr();
    absl::StatusOr<std::unique_ptr<xls::Package>> parsed_package =
        xls::ParsePackage(package_text, "test.ir");
    if (!parsed_package.ok()) {
      XLS_ASSERT_OK(parsed_package.status());
      return;
    }
    package_ = std::move(parsed_package.value());
  }
}

void XlsccTestBase::BlockTest(
    std::string_view content, std::string top_proc_name, const int64_t n_cycles,
    std::optional<xlscc::HLSBlock> block_spec,
    const absl::flat_hash_map<std::string, std::list<xls::Value>>&
        inputs_by_channel,
    const absl::flat_hash_map<std::string, std::list<xls::Value>>&
        outputs_by_channel,
    int min_clocks, int max_blocks, int top_level_init_interval,
    const char* top_class_name, absl::Status expected_tick_status,
    const absl::flat_hash_map<std::string, xls::InterpreterEvents>&
        expected_events_by_proc_name) {
  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, block_spec, top_level_init_interval, top_class_name,
              direct_in_channels_by_name);

  // Find direct-ins
  absl::flat_hash_set<std::string> direct_in_channel_names;
  for (const xlscc::HLSChannel& ch : block_spec_.channels()) {
    if (ch.type() != xlscc::CHANNEL_TYPE_DIRECT_IN) {
      continue;
    }
    direct_in_channel_names.insert(ch.name());
  }

  XLS_ASSERT_OK(
      xls::tools::OptimizeIrForTop(package_.get(), xls::tools::OptOptions{
                                                       .top = top_proc_name,
                                                   }));

  xls::SchedulingOptionsFlagsProto scheduling_options_flags_proto;
  scheduling_options_flags_proto.set_pipeline_stages(4);
  scheduling_options_flags_proto.set_delay_model("unit");
  scheduling_options_flags_proto.set_multi_proc(true);
  scheduling_options_flags_proto.set_merge_on_mutual_exclusion(true);

  const std::string reset_port_name = "rst";
  const std::string_view channel_ready_suffix = "_rdy";
  const std::string_view channel_valid_suffix = "_vld";

  xls::CodegenFlagsProto codegen_flags_proto;
  codegen_flags_proto.set_top(top_proc_name);
  codegen_flags_proto.set_reset(reset_port_name);
  codegen_flags_proto.set_generator(xls::GENERATOR_KIND_PIPELINE);
  codegen_flags_proto.set_streaming_channel_ready_suffix(channel_ready_suffix);
  codegen_flags_proto.set_streaming_channel_valid_suffix(channel_valid_suffix);

  XLS_ASSERT_OK(xls::ScheduleAndCodegen(package_.get(),
                                        scheduling_options_flags_proto,
                                        codegen_flags_proto,
                                        /*with_delay_model=*/false)
                    .status());

  XLS_ASSERT_OK_AND_ASSIGN(xls::Block * block,
                           package_->GetBlock(top_proc_name));

  xls::verilog::ResetProto reset_proto;
  reset_proto.set_name(reset_port_name);

  absl::flat_hash_map<std::string, xls::Value> default_inputs = {
      {reset_port_name, xls::Value(xls::UBits(0, 1))}};

  // Set direct-ins
  for (const std::string& ch_name : direct_in_channel_names) {
    EXPECT_EQ(inputs_by_channel.at(ch_name).size(), 1);
    default_inputs[ch_name] = inputs_by_channel.at(ch_name).front();
  }

  std::vector<absl::flat_hash_map<std::string, xls::Value>> inputs(
      n_cycles, default_inputs);

  inputs[0][reset_port_name] = xls::Value(xls::UBits(1, 1));

  std::vector<xls::ChannelSource> channel_sources;
  std::vector<xls::ChannelSink> channel_sinks;

  // Order doesn't matter
  for (const auto& [ch_name, values] : inputs_by_channel) {
    if (direct_in_channel_names.contains(ch_name)) {
      continue;
    }
    channel_sources.push_back(xls::ChannelSource(
        /*data_name=*/ch_name,
        /*valid_name=*/absl::StrCat(ch_name, channel_valid_suffix),
        /*ready_name=*/absl::StrCat(ch_name, channel_ready_suffix),
        /*lambda=*/1.0,
        /*block=*/block));
    std::vector<xls::Value> values_vector;
    for (const xls::Value& value : values) {
      values_vector.push_back(value);
    }
    XLS_ASSERT_OK(
        channel_sources.back().SetDataSequence(std::move(values_vector)));
  }

  // Save sink pointers for output check
  absl::flat_hash_map<std::string, xls::ChannelSink*> channel_sinks_by_name;

  // Order doesn't matter
  for (const auto& [ch_name, values] : outputs_by_channel) {
    channel_sinks.push_back(xls::ChannelSink(
        /*data_name=*/ch_name,
        /*valid_name=*/absl::StrCat(ch_name, channel_valid_suffix),
        /*ready_name=*/absl::StrCat(ch_name, channel_ready_suffix),
        /*lambda=*/1.0,
        /*block=*/block));
    channel_sinks_by_name[ch_name] = &channel_sinks.back();
  }

  XLS_ASSERT_OK(InterpretChannelizedSequentialBlock(
                    block, absl::MakeSpan(channel_sources),
                    absl::MakeSpan(channel_sinks), inputs, reset_proto,
                    /*seed=*/55)
                    .status());

  for (const auto& [ch_name, ref_values] : outputs_by_channel) {
    xls::ChannelSink* sink = channel_sinks_by_name.at(ch_name);
    const absl::Span<const xls::Value>& output_sequence =
        sink->GetOutputSequence();
    EXPECT_EQ(output_sequence.size(), ref_values.size());
    if (output_sequence.size() != ref_values.size()) {
      continue;
    }
    auto ref_value_it = ref_values.begin();
    for (int i = 0; i < ref_values.size(); ++i, ++ref_value_it) {
      EXPECT_EQ(output_sequence[i], *ref_value_it);
    }
  }
}

void XlsccTestBase::ProcTest(
    std::string_view content, std::optional<xlscc::HLSBlock> block_spec,
    const absl::flat_hash_map<std::string, std::list<xls::Value>>&
        inputs_by_channel,
    const absl::flat_hash_map<std::string, std::list<xls::Value>>&
        outputs_by_channel,
    const int min_ticks, const int max_ticks, int top_level_init_interval,
    const char* top_class_name, absl::Status expected_tick_status,
    const absl::flat_hash_map<std::string, xls::InterpreterEvents>&
        expected_events_by_proc_name) {
  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, block_spec, top_level_init_interval, top_class_name,
              direct_in_channels_by_name);

  std::vector<std::unique_ptr<xls::ChannelQueue>> queues;

  XLS_ASSERT_OK_AND_ASSIGN(
      auto interpreter,
      xls::CreateInterpreterSerialProcRuntime(package_.get()));

  auto print_list =
      [](const absl::flat_hash_map<std::string, std::list<xls::Value>>& l) {
        for (const auto& [name, values] : l) {
          std::ostringstream value_str;
          for (const xls::Value& value : values) {
            value_str << value.ToString() << " ";
          }
          LOG(INFO) << "-- " << name.c_str() << ": " << value_str.str();
        }
      };

  LOG(INFO) << "Inputs:";
  print_list(inputs_by_channel);
  LOG(INFO) << "Outputs:";
  print_list(outputs_by_channel);

  xls::ChannelQueueManager& queue_manager = interpreter->queue_manager();

  // Write all inputs.
  for (const auto& [ch_name, values] : inputs_by_channel) {
    XLS_ASSERT_OK_AND_ASSIGN(xls::ChannelQueue * queue,
                             queue_manager.GetQueueByName(ch_name));

    for (const xls::Value& value : values) {
      LOG(INFO) << absl::StrFormat("Writing %s on channel %s", value.ToString(),
                                   queue->channel()->name());
      XLS_ASSERT_OK(queue->Write(value));
    }
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>>
      mutable_outputs_by_channel = outputs_by_channel;

  auto print_state = [&]() {
    for (const auto& proc : package_->procs()) {
      std::vector<std::string> values_strs;
      std::vector<xls::Value> values = interpreter->ResolveState(proc.get());
      for (int64_t si = 0; si < proc->StateElements().size(); ++si) {
        values_strs.push_back(
            absl::StrFormat("%s: %s", proc->StateElements().at(si)->name(),
                            values.at(si).ToString()));
      }
      LOG(INFO) << absl::StrFormat("[%s]: {%s}", proc->name(),
                                   absl::StrJoin(values_strs, ", "));
    }
  };

  LOG(INFO) << "State at start ";
  print_state();

  absl::flat_hash_map<std::string, xls::InterpreterEvents> got_events_for_proc;

  int tick = 1;
  for (; tick <= max_ticks; ++tick) {
    LOG(INFO) << "Before tick " << tick;

    interpreter->ClearInterpreterEvents();
    ASSERT_EQ(interpreter->Tick(), expected_tick_status);

    LOG(INFO) << "Events during tick " << tick;

    for (const auto& proc : package_->procs()) {
      const xls::InterpreterEvents& events =
          interpreter->GetInterpreterEvents(proc.get());
      XLS_EXPECT_OK(LogInterpreterEvents(proc->name(), events));
      got_events_for_proc[proc->name()].AppendFrom(events);
    }

    LOG(INFO) << "State after tick " << tick;
    print_state();

    // Check as we go
    bool all_channels_empty = true;
    for (const auto& [ch_name, values] : inputs_by_channel) {
      if (direct_in_channels_by_name.contains(ch_name)) {
        continue;
      }
      XLS_ASSERT_OK_AND_ASSIGN(xls::ChannelQueue * queue,
                               queue_manager.GetQueueByName(ch_name));
      all_channels_empty = all_channels_empty && queue->IsEmpty();
    }
    for (auto& [ch_name, values] : mutable_outputs_by_channel) {
      XLS_ASSERT_OK_AND_ASSIGN(xls::Channel * ch_out,
                               package_->GetChannel(ch_name));
      xls::ChannelQueue& ch_out_queue = queue_manager.GetQueue(ch_out);

      while (!ch_out_queue.IsEmpty()) {
        const xls::Value& next_output = values.front();
        EXPECT_THAT(ch_out_queue.Read(), Optional(next_output));
        values.pop_front();
      }

      all_channels_empty = all_channels_empty && values.empty();
    }
    if (all_channels_empty) {
      break;
    }
  }

  for (const auto& [proc_name, ref_events] : expected_events_by_proc_name) {
    xls::InterpreterEvents got_events;
    if (got_events_for_proc.contains(proc_name)) {
      got_events = got_events_for_proc.at(proc_name);
    }
    EXPECT_EQ(ref_events.GetTraceMessages().size(),
              got_events.GetTraceMessages().size());
    EXPECT_EQ(ref_events.GetAssertMessages().size(),
              got_events.GetAssertMessages().size());
    EXPECT_EQ(ref_events, got_events);
  }

  for (const auto& [ch_name, values] : inputs_by_channel) {
    if (direct_in_channels_by_name.contains(ch_name)) {
      continue;
    }
    XLS_ASSERT_OK_AND_ASSIGN(xls::ChannelQueue * queue,
                             queue_manager.GetQueueByName(ch_name));
    EXPECT_EQ(queue->GetSize(), 0);
  }

  for (const auto& [ch_name, values] : mutable_outputs_by_channel) {
    XLS_ASSERT_OK_AND_ASSIGN(xls::Channel * ch_out,
                             package_->GetChannel(ch_name));
    xls::ChannelQueue& ch_out_queue = queue_manager.GetQueue(ch_out);

    EXPECT_EQ(ch_out_queue.GetSize(), 0);
    EXPECT_EQ(values.size(), 0);
  }

  EXPECT_GE(tick, min_ticks);
  EXPECT_LE(tick, max_ticks);
}

absl::StatusOr<uint64_t> XlsccTestBase::GetStateBitsForProcNameContains(
    std::string_view name_cont) {
  CHECK_NE(nullptr, package_.get());
  uint64_t ret = 0;
  xls::Proc* already_found = nullptr;
  for (std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    if (absl::StrContains(proc->name(), name_cont)) {
      if (already_found != nullptr) {
        return absl::NotFoundError(absl::StrFormat(
            "Proc with name containing %s already found, %s vs %s", name_cont,
            already_found->name(), proc->name()));
      }
      for (xls::StateElement* state_element : proc->StateElements()) {
        if (absl::StartsWith(state_element->name(), "__fsm")) {
          continue;
        }
        ret += state_element->type()->GetFlatBitCount();
      }
      already_found = proc.get();
    }
  }
  return ret;
}

absl::StatusOr<uint64_t> XlsccTestBase::GetBitsForChannelNameContains(
    std::string_view name_cont) {
  CHECK_NE(nullptr, package_.get());
  uint64_t ret = 0;

  const xls::Channel* already_found = nullptr;
  for (const xls::Channel* channel : package_->channels()) {
    if (absl::StrContains(channel->name(), name_cont)) {
      if (already_found != nullptr) {
        return absl::NotFoundError(absl::StrFormat(
            "Channel with name containing %s already found, %s vs %s",
            name_cont, already_found->name(), channel->name()));
      }

      ret = channel->type()->GetFlatBitCount();
      already_found = channel;
    }
  }
  return ret;
}

absl::StatusOr<xlscc_metadata::MetadataOutput>
XlsccTestBase::GenerateMetadata() {
  return translator_->GenerateMetadata();
}

absl::StatusOr<xlscc::HLSBlock> XlsccTestBase::GetBlockSpec() {
  return block_spec_;
}

absl::StatusOr<std::vector<xls::Node*>> XlsccTestBase::GetIOOpsForChannel(
    xls::FunctionBase* proc, std::string_view channel) {
  std::vector<xls::Node*> ret;
  for (xls::Node* node : proc->nodes()) {
    if (node->Is<xls::Send>()) {
      if (node->As<xls::Send>()->channel_name() == channel) {
        ret.push_back(node);
      }
    }
    if (node->Is<xls::Receive>()) {
      if (node->As<xls::Receive>()->channel_name() == channel) {
        ret.push_back(node);
      }
    }
  }
  return ret;
}

absl::Status XlsccTestBase::TokensForNode(
    xls::Node* node, absl::flat_hash_set<xls::Node*>& predecessors) {
  if (node->Is<xls::Send>()) {
    predecessors.insert(node->As<xls::Send>()->token());
    return absl::OkStatus();
  }
  if (node->Is<xls::Receive>()) {
    predecessors.insert(node->As<xls::Receive>()->token());
    return absl::OkStatus();
  }
  if (node->Is<xls::TupleIndex>()) {
    predecessors.insert(node->As<xls::TupleIndex>()->operand(0));
    return absl::OkStatus();
  }
  if (node->Is<xls::AfterAll>()) {
    for (xls::Node* operand : node->As<xls::AfterAll>()->operands()) {
      predecessors.insert(operand);
    }
    return absl::OkStatus();
  }
  return absl::UnimplementedError(absl::StrFormat(
      "Don't know how to get token for node %s", node->ToString()));
}

absl::StatusOr<bool> XlsccTestBase::NodeIsAfterTokenWise(xls::Proc* proc,
                                                         xls::Node* before,
                                                         xls::Node* after) {
  absl::flat_hash_set<xls::Node*> tokens_after = {after};

  while (true) {
    // Don't change the set while iterating through it
    absl::flat_hash_set<xls::Node*> next_tokens_after = {};
    for (xls::Node* node_after : tokens_after) {
      XLS_RETURN_IF_ERROR(TokensForNode(node_after, next_tokens_after));
    }

    if (tokens_after == next_tokens_after) {
      // We've found all the predecessors, and `before` isn't one of them.
      return false;
    }
    if (next_tokens_after.contains(before)) {
      return true;
    }
    tokens_after = std::move(next_tokens_after);
  }

  return false;
}

absl::StatusOr<std::vector<xls::Node*>>
XlsccTestBase::GetOpsForChannelNameContains(std::string_view channel) {
  std::vector<xls::Node*> ret;
  CHECK_NE(package_.get(), nullptr);
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (xls::Node* node : proc->nodes()) {
      if (node->Is<xls::Receive>() &&
          node->As<xls::Receive>()->channel_name().find(channel) !=
              std::string_view::npos) {
        ret.push_back(node);
      }
      if (node->Is<xls::Send>() && node->As<xls::Send>()->channel_name().find(
                                       channel) != std::string_view::npos) {
        ret.push_back(node);
      }
    }
  }
  return ret;
}

void XlsccTestBase::GetTokenOperandsDeeply(
    xls::Node* node, absl::flat_hash_set<xls::Node*>& operands) {
  for (xls::Node* operand : node->operands()) {
    if (operand->GetType()->IsToken()) {
      operands.insert(operand);
      GetTokenOperandsDeeply(operand, operands);
    }
  }
}

absl::StatusOr<absl::flat_hash_map<xls::Node*, int64_t>>
XlsccTestBase::GetStatesByIONodeForFSMProc(std::string_view func_name) {
  xls::Proc* found_proc_with_fsm = nullptr;
  xls::StateRead* fsm_state_read = nullptr;

  CHECK_EQ(package_->procs().size(), 1);
  std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  const std::string st_param_name =
      absl::StrFormat("__fsm_%s_state", func_name);
  XLS_ASSIGN_OR_RETURN(xls::StateElement * state_element,
                       proc->GetStateElementByName(st_param_name));

  CHECK_EQ(found_proc_with_fsm, nullptr);
  found_proc_with_fsm = proc.get();
  fsm_state_read = proc->GetStateReadByStateElement(state_element);

  CHECK_NE(found_proc_with_fsm, nullptr);
  CHECK_NE(fsm_state_read, nullptr);

  xls::Node* state_index_node = nullptr;

  for (xls::Node* node : fsm_state_read->users()) {
    if (!node->Is<xls::TupleIndex>()) {
      continue;
    }
    if (node->As<xls::TupleIndex>()->index() != 0) {
      continue;
    }
    CHECK_EQ(state_index_node, nullptr);
    state_index_node = node;
  }

  absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;

  auto has_token_operand = [](xls::Node* node) -> bool {
    for (xls::Node* operand : node->operands()) {
      if (operand->GetType()->IsToken()) {
        return true;
      }
    }
    return false;
  };

  for (xls::Node* node : state_index_node->users()) {
    if (!node->Is<xls::CompareOp>()) {
      continue;
    }
    if (node->As<xls::CompareOp>()->op() != xls::Op::kEq) {
      continue;
    }
    xls::Node* literal_op = node->operand(1);
    if (!literal_op->Is<xls::Literal>()) {
      continue;
    }
    const xls::Value& literal_value = literal_op->As<xls::Literal>()->value();
    CHECK(literal_value.IsBits());
    XLS_ASSIGN_OR_RETURN(const int64_t state_index,
                         literal_value.bits().ToUint64());

    absl::btree_set<xls::Node*, xls::Node::NodeIdLessThan> users(
        node->users().begin(), node->users().end());
    while (!users.empty()) {
      absl::btree_set<xls::Node*, xls::Node::NodeIdLessThan> next_users;

      for (xls::Node* user : users) {
        if (has_token_operand(user)) {
          state_by_io_node[user] = state_index;
          continue;
        }
        const auto& users_of_node = user->users();
        next_users.insert(users_of_node.begin(), users_of_node.end());
      }

      users = next_users;
    }
  }

  return state_by_io_node;
}

void XlsccTestBase::IOTest(std::string_view content, std::list<IOOpTest> inputs,
                           std::list<IOOpTest> outputs,
                           absl::flat_hash_map<std::string, xls::Value> args,
                           std::optional<int> total_io_ops) {
  xlscc::GeneratedFunction* func;
  XLS_ASSERT_OK_AND_ASSIGN(std::string ir_src,
                           SourceToIr(content, &func, /* clang_argv= */ {},
                                      /* io_test_mode= */ true));

  std::cerr << "Package IR: " << std::endl;
  std::cerr << ir_src << std::endl;

  XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                           translator_->GetTopFunction());

  const xlscc::GeneratedFunction* top_func =
      translator_->GetGeneratedFunction(top_decl);

  testing::Test::RecordProperty(
      "GraphViz file", Debug_GenerateSliceGraph(*top_func, package_.get()));

  XLS_ASSERT_OK_AND_ASSIGN(package_, ParsePackage(ir_src));

  XLS_ASSERT_OK_AND_ASSIGN(xls::Function * entry, package_->GetTopAsFunction());

  if (total_io_ops.has_value()) {
    EXPECT_EQ(func->io_ops.size(), total_io_ops.value());
  }

  int64_t io_ops_values = 0;
  for (const xlscc::IOOp& op : func->io_ops) {
    if (op.op == xlscc::OpType::kRead) {
      io_ops_values += 2;
    } else {
      ++io_ops_values;
    }
  }

  const int total_test_ops = inputs.size() + outputs.size();
  ASSERT_EQ(io_ops_values, total_test_ops);

  std::list<IOOpTest> input_ops_orig = inputs;
  for (const xlscc::IOOp& op : func->io_ops) {
    const std::string arg_name = op.final_param_name;

    std::optional<xls::Value> arg_val = std::nullopt;

    if (op.op == xlscc::OpType::kRecv || op.op == xlscc::OpType::kRead) {
      CHECK_NE(op.channel, nullptr);
      const IOOpTest test_op = inputs.front();
      inputs.pop_front();

      std::string expected_name = op.channel->unique_name;
      if (op.op == xlscc::OpType::kRead) {
        expected_name += "__read";
      }
      CHECK_EQ(expected_name, test_op.name);

      const xls::Value& new_val = test_op.value;

      if (!args.contains(arg_name)) {
        arg_val = new_val;
      } else if (args[arg_name].IsBits()) {
        arg_val = xls::Value::Tuple({args[arg_name], new_val});
      } else {
        CHECK(args[arg_name].IsTuple());
        const xls::Value prev_val = args[arg_name];
        XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Value> values,
                                 prev_val.GetElements());
        values.push_back(new_val);
        arg_val = xls::Value::Tuple(values);
      }
    }

    if (OpTakesParam(op)) {
      std::vector<xls::Value> args_tup = {xls::Value::Token()};
      if (arg_val.has_value()) {
        args_tup.push_back(arg_val.value());
      }
      const xls::Value new_arg_val = xls::Value::Tuple(args_tup);
      args[arg_name] = new_arg_val;
    }
  }

  XLS_ASSERT_OK_AND_ASSIGN(
      xls::Value actual,
      DropInterpreterEvents(xls::InterpretFunctionKwargs(entry, args)));

  std::vector<xls::Value> returns;

  if (total_test_ops > 1) {
    ASSERT_TRUE(actual.IsTuple());
    XLS_ASSERT_OK_AND_ASSIGN(returns, actual.GetElements());
  } else {
    returns.push_back(actual);
  }

  // Every op at least returns a condition
  ASSERT_EQ(returns.size(), func->io_ops.size());

  inputs = input_ops_orig;

  int64_t op_idx = 0;
  for (const xlscc::IOOp& op : func->io_ops) {
    const xls::Value& io_return = returns.at(op_idx);

    std::string ch_name;

    if (op.op == xlscc::OpType::kTrace) {
      ch_name = "__trace";
    } else {
      ch_name = op.channel->unique_name;
    }

    if (op.op == xlscc::OpType::kRecv || op.op == xlscc::OpType::kRead) {
      const IOOpTest test_op = inputs.front();
      inputs.pop_front();

      std::string expected_name = ch_name;
      if (op.op == xlscc::OpType::kRead) {
        expected_name += "__read";
      }
      CHECK_EQ(expected_name, test_op.name);

      xls::Value cond_val;

      if (op.op == xlscc::OpType::kRecv) {
        ASSERT_TRUE(io_return.IsTuple());
        cond_val = io_return.GetElements().value()[1];
        ASSERT_TRUE(cond_val.IsBits());
      } else {
        ASSERT_TRUE(io_return.IsTuple());
        XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Value> elements,
                                 io_return.GetElements());
        ASSERT_EQ(elements.size(), 2);
        cond_val = elements[1];
        // Check address value if condition is true
        XLS_ASSERT_OK_AND_ASSIGN(uint64_t cond_output,
                                 cond_val.bits().ToUint64());
        const IOOpTest addr_op = outputs.front();
        outputs.pop_front();
        EXPECT_EQ(addr_op.condition ? 1 : 0, cond_output);
        if (cond_output == 1u) {
          EXPECT_EQ(elements[0], addr_op.value);
        }
      }

      XLS_ASSERT_OK_AND_ASSIGN(uint64_t val, cond_val.bits().ToUint64());
      EXPECT_EQ(val, test_op.condition ? 1 : 0);

    } else if (op.op == xlscc::OpType::kSend ||
               op.op == xlscc::OpType::kWrite) {
      const IOOpTest test_op = outputs.front();
      outputs.pop_front();

      std::string expected_name = ch_name;
      if (op.op == xlscc::OpType::kWrite) {
        expected_name += "__write";
      }

      CHECK_EQ(expected_name, test_op.name);
      ASSERT_TRUE(io_return.IsTuple());
      XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Value> elements,
                               io_return.GetElements());
      ASSERT_GE(elements.size(), 2);
      ASSERT_TRUE(elements[1].IsBits());
      XLS_ASSERT_OK_AND_ASSIGN(uint64_t cond_output,
                               elements[1].bits().ToUint64());
      EXPECT_EQ(cond_output, test_op.condition ? 1 : 0);
      // Don't check data if it wasn't sent
      if (cond_output != 0u) {
        EXPECT_EQ(elements[0], test_op.value);
      }
    } else if (op.op == xlscc::OpType::kTrace) {
      const IOOpTest test_op = outputs.front();
      outputs.pop_front();

      CHECK_EQ(ch_name, test_op.name);
      EXPECT_EQ(test_op.message, op.trace_message_string);
      EXPECT_EQ(test_op.label, op.label_string);
      EXPECT_EQ(test_op.trace_type, op.trace_type);

      // No conditions for traces
      EXPECT_TRUE(test_op.condition);

      EXPECT_EQ(io_return, test_op.value);
    } else {
      FAIL() << "IOOp of unknown type: " << static_cast<int>(op.op);
    }
    ++op_idx;
  }

  ASSERT_EQ(inputs.size(), 0);
  ASSERT_EQ(outputs.size(), 0);
}
