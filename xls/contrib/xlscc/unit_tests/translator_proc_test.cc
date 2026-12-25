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

#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "clang/include/clang/AST/Decl.h"
#include "gmock/gmock.h"
#include "google/protobuf/message.h"
#include "google/protobuf/text_format.h"
#include "google/protobuf/util/message_differencer.h"
#include "gtest/gtest.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/contrib/xlscc/hls_block.pb.h"
#include "xls/contrib/xlscc/translator.h"
#include "xls/contrib/xlscc/translator_types.h"
#include "xls/contrib/xlscc/unit_tests/unit_test.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel.pb.h"
#include "xls/ir/events.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/state_element.h"
#include "xls/ir/value.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/optimization_pass_pipeline.h"
#include "xls/passes/pass_base.h"
#include "xls/scheduling/mutual_exclusion_pass.h"
#include "xls/scheduling/scheduling_pass.h"

namespace xlscc {
namespace {

using ::testing::AllOf;
using ::testing::Not;
using ::testing::Values;

struct TestParams {
  bool generate_new_fsm;
  bool merge_states;
  bool split_states_on_channel_ops;
  xlscc::StateElementSharingCriteria sharing_criterion;
};

// TODO(seanhaskell): Re-enable state bits checks for new FSM once it settles
#define ExpectStateBitsForProc(name, bits)                             \
  {                                                                    \
    if (!generate_new_fsm_) {                                          \
      XLS_ASSERT_OK_AND_ASSIGN(uint64_t top_proc_state_bits,           \
                               GetStateBitsForProcNameContains(name)); \
      EXPECT_EQ(top_proc_state_bits, bits);                            \
    }                                                                  \
  }

// TODO(seanhaskell): Switch to new FSM
class TranslatorProcTestWithoutFSMParam : public XlsccTestBase {
 public:
  TranslatorProcTestWithoutFSMParam() {
    generate_new_fsm_ = false;
    merge_states_ = false;
    split_states_on_channel_ops_ = false;
    fsm_state_element_sharing_criterion_ =
        xlscc::StateElementSharingCriteria::kByDecl;
  }
};

class TranslatorProcTest : public TranslatorProcTestWithoutFSMParam,
                           public ::testing::WithParamInterface<TestParams> {
 protected:
  TranslatorProcTest() {
    generate_new_fsm_ = GetParam().generate_new_fsm;
    merge_states_ = GetParam().merge_states;
    split_states_on_channel_ops_ = GetParam().split_states_on_channel_ops;
    fsm_state_element_sharing_criterion_ = GetParam().sharing_criterion;
  }
};

std::string GetTestInfo(const ::testing::TestParamInfo<TestParams>& info) {
  std::string ret = absl::StrFormat(
      "With%sFSM%s%s", info.param.generate_new_fsm ? "New" : "Old",
      info.param.split_states_on_channel_ops ? "_SplitOnChannelOps" : "",
      info.param.merge_states ? "" : "_BarrierBeforeLoop");
  if (info.param.generate_new_fsm) {
    absl::StrAppend(
        &ret, "_share_by_",
        FSMStateElementSharingCriteriaToString(info.param.sharing_criterion));
  }
  return ret;
}

INSTANTIATE_TEST_SUITE_P(
    TranslatorProcTest, TranslatorProcTest,
    Values(
        TestParams{.generate_new_fsm = false,
                   .merge_states = false,
                   .split_states_on_channel_ops = false},
        TestParams{.generate_new_fsm = false,
                   .merge_states = true,
                   .split_states_on_channel_ops = false},
        TestParams{.generate_new_fsm = false,
                   .merge_states = false,
                   .split_states_on_channel_ops = true},
        TestParams{.generate_new_fsm = false,
                   .merge_states = true,
                   .split_states_on_channel_ops = true},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType}),
    GetTestInfo);

// TODO(seanhaskell): Remove this once new FSM has all features
class TranslatorProcTest_OldFSMOnly
    : public TranslatorProcTestWithoutFSMParam,
      public ::testing::WithParamInterface<TestParams> {
 protected:
  TranslatorProcTest_OldFSMOnly() {
    generate_new_fsm_ = GetParam().generate_new_fsm;
    merge_states_ = GetParam().merge_states;
    split_states_on_channel_ops_ = GetParam().split_states_on_channel_ops;
    fsm_state_element_sharing_criterion_ = GetParam().sharing_criterion;
  }
};

INSTANTIATE_TEST_SUITE_P(
    TranslatorProcTest_OldFSMOnly, TranslatorProcTest_OldFSMOnly,
    Values(TestParams{.generate_new_fsm = false,
                      .merge_states = false,
                      .split_states_on_channel_ops = false},
           TestParams{.generate_new_fsm = false,
                      .merge_states = true,
                      .split_states_on_channel_ops = false},
           TestParams{.generate_new_fsm = false,
                      .merge_states = false,
                      .split_states_on_channel_ops = true},
           TestParams{.generate_new_fsm = false,
                      .merge_states = true,
                      .split_states_on_channel_ops = true}),
    GetTestInfo);

class TranslatorProcTest_NewFSMOnly
    : public TranslatorProcTestWithoutFSMParam,
      public ::testing::WithParamInterface<TestParams> {
 protected:
  TranslatorProcTest_NewFSMOnly() {
    generate_new_fsm_ = GetParam().generate_new_fsm;
    merge_states_ = GetParam().merge_states;
    split_states_on_channel_ops_ = GetParam().split_states_on_channel_ops;
    fsm_state_element_sharing_criterion_ = GetParam().sharing_criterion;
  }
};

absl::Status RunBasicOptimization(xls::Package* package) {
  xls::OptimizationPassOptions pass_options;
  pass_options.opt_level = xls::kMaxOptLevel;
  xls::OptimizationContext xls_opt_context;
  xls::PassResults pass_results;
  std::unique_ptr<xls::OptimizationCompoundPass> pipeline =
      xls::CreateOptimizationPassPipeline();
  XLS_RETURN_IF_ERROR(
      pipeline->Run(package, pass_options, &pass_results, xls_opt_context)
          .status());
  return absl::OkStatus();
}

INSTANTIATE_TEST_SUITE_P(
    TranslatorProcTest_NewFSMOnly, TranslatorProcTest_NewFSMOnly,
    Values(
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByDecl},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = false,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = false,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType},
        TestParams{
            .generate_new_fsm = true,
            .merge_states = true,
            .split_states_on_channel_ops = true,
            .sharing_criterion = xlscc::StateElementSharingCriteria::kByType}),
    GetTestInfo);

class TranslatorProcTest_NewFSM_Mutex : public XlsccTestBase {
 public:
  TranslatorProcTest_NewFSM_Mutex() {
    generate_new_fsm_ = true;
    merge_states_ = true;
    split_states_on_channel_ops_ = false;
    fsm_state_element_sharing_criterion_ =
        xlscc::StateElementSharingCriteria::kByDecl;
  }

  absl::Status RunMutualExclusion() {
    XLS_RETURN_IF_ERROR(RunBasicOptimization(package_.get()));

    auto scheduling_pipeline = std::make_unique<xls::SchedulingCompoundPass>(
        "scheduling", "Top level scheduling pass pipeline");
    scheduling_pipeline->Add<xls::MutualExclusionPass>();

    xls::SchedulingContext scheduling_context =
        xls::SchedulingContext::CreateForWholePackage(package_.get());

    xls::PassResults results;
    xls::SchedulingPassOptions sched_options;

    XLS_RETURN_IF_ERROR(
        scheduling_pipeline
            ->Run(package_.get(), sched_options, &results, scheduling_context)
            .status());

    return absl::OkStatus();
  }
};

class TranslatorProcTest_NewFSM_IO : public XlsccTestBase {
 public:
  TranslatorProcTest_NewFSM_IO() {
    generate_new_fsm_ = true;
    merge_states_ = true;
    split_states_on_channel_ops_ = false;
    fsm_state_element_sharing_criterion_ =
        xlscc::StateElementSharingCriteria::kByDecl;
  }

  absl::flat_hash_set<const xls::Node*> GetUpstreamNodes(
      const xls::Node* token_node) {
    absl::flat_hash_set<const xls::Node*> all_upstream_nodes;
    all_upstream_nodes.insert(token_node);
    while (true) {
      absl::InlinedVector<const xls::Node*, 2> nodes_to_add;

      for (const xls::Node* node : all_upstream_nodes) {
        for (const xls::Node* operand : node->operands()) {
          if (all_upstream_nodes.contains(operand)) {
            continue;
          }
          nodes_to_add.push_back(operand);
        }
      }

      if (nodes_to_add.empty()) {
        break;
      }

      all_upstream_nodes.insert(nodes_to_add.begin(), nodes_to_add.end());
    }
    return all_upstream_nodes;
  }
};

TEST_P(TranslatorProcTest, IOProcMux) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(const int& dir,
              __xls_channel<int>& in,
              __xls_channel<int>& out1,
              __xls_channel<int> &out2) {


      const int ctrl = in.read();

      if (dir == 0) {
        out1.write(ctrl);
      } else {
        out2.write(ctrl);
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out1");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out2");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(0, 32))};
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {xls::Value(xls::SBits(55, 32))};
    outputs["out2"] = {};

    ProcTest(content, block_spec, inputs, outputs);
  }

  {
    inputs["dir"] = {xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {};
    outputs["out2"] = {xls::Value(xls::SBits(55, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcMuxInSubroutine) {
  const std::string content = R"(
    void sub_mux(const int& dir,
              __xls_channel<int>& in,
              __xls_channel<int>& out1,
              __xls_channel<int> &out2) {
      const int ctrl = in.read();

      if (dir == 0) {
        out1.write(ctrl);
      } else {
        out2.write(ctrl);
      }
    }

    #pragma hls_top
    void foo(const int& dir,
              __xls_channel<int>& in,
              __xls_channel<int>& out1,
              __xls_channel<int> &out2) {

      sub_mux(dir, in, out1, out2);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out1");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out2");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(0, 32))};
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {xls::Value(xls::SBits(55, 32))};
    outputs["out2"] = {};

    ProcTest(content, block_spec, inputs, outputs);
  }

  {
    inputs["dir"] = {xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {};
    outputs["out2"] = {xls::Value(xls::SBits(55, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOMultipleOpsPerChannel) {
  const std::string content = R"(
    #pragma hls_top
    void foo( __xls_channel<int>& in,
              __xls_channel<int>& out) {
      const int x = in.read();
      const int y = in.read();
      out.write(x+y);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(55, 32)), xls::Value(xls::SBits(10, 32)),
      xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(5, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(65, 32)),
                    xls::Value(xls::SBits(25, 32))};

  ProcTest(content, block_spec, inputs, outputs,
           /*min_ticks=*/split_states_on_channel_ops_ ? 4 : 2,
           /*max_ticks=*/split_states_on_channel_ops_ ? 4 : 2);
}

// Multiple unused channels for determinism check
TEST_P(TranslatorProcTest, IOProcUnusedChannels) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(const int& dir,
              __xls_channel<int>& in,
              __xls_channel<int>& in_unused1,
              __xls_channel<int>& in_unused2,
              __xls_channel<int>& out1,
              __xls_channel<int> &out2) {


      const int ctrl = in.read();

      if (dir == 0) {
        out1.write(ctrl);
      } else {
        out2.write(ctrl);
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in_unused1 = block_spec.add_channels();
    ch_in_unused1->set_name("in_unused1");
    ch_in_unused1->set_is_input(true);
    ch_in_unused1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in_unused2 = block_spec.add_channels();
    ch_in_unused2->set_name("in_unused2");
    ch_in_unused2->set_is_input(true);
    ch_in_unused2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out1");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out2");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  // Check that dummy op is present
  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  XLS_ASSERT_OK(
      translator_->GenerateIR_Block(package_.get(), block_spec).status());

  {
    XLS_ASSERT_OK_AND_ASSIGN(xls::Channel * channel,
                             package_->GetChannel("in_unused1"));
    XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Node*> ops,
                             GetOpsForChannelNameContains(channel->name()));
    EXPECT_FALSE(ops.empty());
  }
  {
    XLS_ASSERT_OK_AND_ASSIGN(xls::Channel * channel,
                             package_->GetChannel("in_unused2"));
    XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Node*> ops,
                             GetOpsForChannelNameContains(channel->name()));
    EXPECT_FALSE(ops.empty());
  }

  // Check functionality
  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(0, 32))};
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {xls::Value(xls::SBits(55, 32))};
    outputs["out2"] = {};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcUnusedLocal) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = in.read();

          static __xls_channel<int> unused;
          unused.write(value);

          out.write(3*value);
        }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  XLS_ASSERT_OK(
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
          .status());

  {
    XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Node*> ops,
                             GetOpsForChannelNameContains("unused"));
    EXPECT_EQ(ops.size(), 2);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3L * 11L, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, IOProcUnusedDirectIn) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(const int& dir_unused,
              __xls_channel<int>& in,
              __xls_channel<int>& out) {
      (void)dir_unused;
      const int ctrl = in.read();
      out.write(ctrl);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir_unused");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  // Check that dummy op is present
  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  XLS_ASSERT_OK(
      translator_->GenerateIR_Block(package_.get(), block_spec).status());

  XLS_ASSERT_OK_AND_ASSIGN(xls::Channel * channel,
                           package_->GetChannel("dir_unused"));

  XLS_ASSERT_OK_AND_ASSIGN(std::vector<xls::Node*> ops,
                           GetOpsForChannelNameContains(channel->name()));

  EXPECT_FALSE(ops.empty());

  // Check functionality
  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir_unused"] = {xls::Value(xls::SBits(0, 32))};
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(55, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcMux2) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(int& dir,
              __xls_channel<int>& in1,
              __xls_channel<int>& in2,
              __xls_channel<int>& out) {


      int x;

      if (dir == 0) {
        x = in1.read();
      } else {
        x = in2.read();
      }

      out.write(x);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir"] = {xls::Value(xls::SBits(0, 32))};
    inputs["in1"] = {xls::Value(xls::SBits(55, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(55, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir"] = {xls::Value(xls::SBits(1, 32))};
    inputs["in2"] = {xls::Value(xls::SBits(77, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(77, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcOneOp) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(const int& dir,
             __xls_channel<int>& out) {

      out.write(dir+22);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(3, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(25, 32))};

  ProcTest(content, block_spec, inputs, outputs);
}

TEST_P(TranslatorProcTest, IOProcOneLine) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      out.write(2*in.read());
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(11, 32))};
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(22, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(23, 32))};
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(46, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcMuxMethod) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    class Foo {
      #pragma hls_top
      void foo(int& dir,
                __xls_channel<int>& in,
                __xls_channel<int>& out1,
                __xls_channel<int> &out2) {


        const int ctrl = in.read();

        if (dir == 0) {
          out1.write(ctrl);
        } else {
          out2.write(ctrl);
        }
      }
    };)";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out1");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out2");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(0, 32))};
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {xls::Value(xls::SBits(55, 32))};
    outputs["out2"] = {};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcMuxConstDir) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(const int dir,
              __xls_channel<int>& in,
              __xls_channel<int>& out1,
              __xls_channel<int> &out2) {


      const int ctrl = in.read();

      if (dir == 0) {
        out1.write(ctrl);
      } else {
        out2.write(ctrl);
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out1");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out2");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(0, 32))};
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {xls::Value(xls::SBits(55, 32))};
    outputs["out2"] = {};

    ProcTest(content, block_spec, inputs, outputs);
  }

  {
    inputs["dir"] = {xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out1"] = {};
    outputs["out2"] = {xls::Value(xls::SBits(55, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcChainedConditionalRead) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int x = in.read();

      out.write(x);

      if(x < 50) {
        x += in.read();
        if(x > 100) {
          out.write(x);
        }
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(55, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(55, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(40, 32)),
                    xls::Value(xls::SBits(10, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(40, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(40, 32)),
                    xls::Value(xls::SBits(65, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(40, 32)),
                      xls::Value(xls::SBits(105, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, IOProcStaticClassState) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    struct Test {
      int st = 5;

      int calc(const int r) {
        int a = r;
        a+=st;
        ++st;
        return a;
      }
    };

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int r = in.read();
      static Test test;
      out.write(test.calc(r));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(85, 32)),
                      xls::Value(xls::SBits(106, 32)),
                      xls::Value(xls::SBits(40, 32))};
    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 3);
  }

  ExpectStateBitsForProc("foo", 32);
}

TEST_P(TranslatorProcTest, ForPipelined) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(15, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(15 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedDirectIn) {
  const std::string content = R"(
    #pragma hls_top
    void foo(int& swreg,
             __xls_channel<int>& out) {
      int a = swreg;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_swreg = block_spec.add_channels();
    ch_swreg->set_name("swreg");
    ch_swreg->set_is_input(true);
    ch_swreg->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["swreg"] = {xls::Value(xls::SBits(2, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(2 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedOneBypass) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
                    __xls_channel<int>& out) {
      int r = in.read();
      int a = r;
      #pragma hls_pipeline_init_interval 1
      for(int i=1;i<=3;++i) {
        a += r * in.read();
      }
      out.write(r + a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(10, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(2 * 3 + 3 * (10 + 100 + 33), 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 1);
  }
}

TEST_P(TranslatorProcTest, ForPipelined1Iter) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      a += in.read();
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=3;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)),  xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(100, 32)), xls::Value(xls::SBits(10, 32)),
      xls::Value(xls::SBits(15, 32)),  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 5 + 1 + 1 * (2 + 3), 32)),
                      xls::Value(xls::SBits(100 + 10 + 1 + 1 * (2 + 3), 32)),
                      xls::Value(xls::SBits(15 + 20 + 1 + 1 * (2 + 3), 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 1);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedFSMInside) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        int a = in.read();
        __xlscc_trace("!! after read {:u}", a);
        for(int j=0;j<1;++j) {
          __xlscc_trace("!! inner loop {:u}", a);
          a += i;
        }
        __xlscc_trace("!! before write {:u}", a);
        out.write(a);
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(0, 32)),
      xls::Value(xls::SBits(3, 32)),  xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(11, 32)), xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(80 + 1, 32)), xls::Value(xls::SBits(100 + 2, 32)),
        xls::Value(xls::SBits(10 + 3, 32)), xls::Value(xls::SBits(0 + 4, 32)),
        xls::Value(xls::SBits(3 + 1, 32)),  xls::Value(xls::SBits(5 + 2, 32)),
        xls::Value(xls::SBits(11 + 3, 32)), xls::Value(xls::SBits(13 + 4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedFSMInside2) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        int a = in.read();
        for(int j=0;j<2;++j) {
          a += i;
        }
        out.write(a);
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)),  xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(11, 32)),  xls::Value(xls::SBits(14, 32)),
      xls::Value(xls::SBits(135, 32)), xls::Value(xls::SBits(22, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 2 * 1, 32)),
                      xls::Value(xls::SBits(100 + 2 * 2, 32)),
                      xls::Value(xls::SBits(11 + 2 * 1, 32)),
                      xls::Value(xls::SBits(14 + 2 * 2, 32)),
                      xls::Value(xls::SBits(135 + 2 * 1, 32)),
                      xls::Value(xls::SBits(22 + 2 * 2, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedFSMInside3) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        for(int j=0;j<1;++j) {
          int a = in.read();
          a += i;
          out.write(a);
        }
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(0, 32)),
      xls::Value(xls::SBits(13, 32)), xls::Value(xls::SBits(17, 32)),
      xls::Value(xls::SBits(3, 32)),  xls::Value(xls::SBits(1, 32)),
      xls::Value(xls::SBits(55, 32)), xls::Value(xls::SBits(35, 32)),
      xls::Value(xls::SBits(6, 32)),  xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(80 + 1, 32)), xls::Value(xls::SBits(100 + 2, 32)),
        xls::Value(xls::SBits(10 + 3, 32)), xls::Value(xls::SBits(0 + 4, 32)),
        xls::Value(xls::SBits(13 + 1, 32)), xls::Value(xls::SBits(17 + 2, 32)),
        xls::Value(xls::SBits(3 + 3, 32)),  xls::Value(xls::SBits(1 + 4, 32)),
        xls::Value(xls::SBits(55 + 1, 32)), xls::Value(xls::SBits(35 + 2, 32)),
        xls::Value(xls::SBits(6 + 3, 32)),  xls::Value(xls::SBits(11 + 4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedFSMInside4) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        for(int j=0;j<2;++j) {
          int a = in.read();
          a += i+j;
          out.write(a);
        }
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      // First activation
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(0, 32)),
      xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(6, 32)),
      xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(1, 32)),
      // Second activation
      xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(6, 32)), xls::Value(xls::SBits(11, 32)),
      xls::Value(xls::SBits(45, 32)), xls::Value(xls::SBits(32, 32)),
      xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(3, 32)),
      // Third activation
      xls::Value(xls::SBits(40, 32)), xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(60, 32)), xls::Value(xls::SBits(11, 32)),
      xls::Value(xls::SBits(450, 32)), xls::Value(xls::SBits(32, 32)),
      xls::Value(xls::SBits(30, 32)), xls::Value(xls::SBits(3, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {// First activation
                      xls::Value(xls::SBits(80 + 1 + 0, 32)),
                      xls::Value(xls::SBits(100 + 1 + 1, 32)),
                      xls::Value(xls::SBits(10 + 2 + 0, 32)),
                      xls::Value(xls::SBits(0 + 2 + 1, 32)),
                      xls::Value(xls::SBits(2 + 3 + 0, 32)),
                      xls::Value(xls::SBits(6 + 3 + 1, 32)),
                      xls::Value(xls::SBits(5 + 4 + 0, 32)),
                      xls::Value(xls::SBits(1 + 4 + 1, 32)),
                      // Second activation
                      xls::Value(xls::SBits(4 + 1 + 0, 32)),
                      xls::Value(xls::SBits(5 + 1 + 1, 32)),
                      xls::Value(xls::SBits(6 + 2 + 0, 32)),
                      xls::Value(xls::SBits(11 + 2 + 1, 32)),
                      xls::Value(xls::SBits(45 + 3 + 0, 32)),
                      xls::Value(xls::SBits(32 + 3 + 1, 32)),
                      xls::Value(xls::SBits(3 + 4 + 0, 32)),
                      xls::Value(xls::SBits(3 + 4 + 1, 32)),
                      // Third activation
                      xls::Value(xls::SBits(40 + 1 + 0, 32)),
                      xls::Value(xls::SBits(5 + 1 + 1, 32)),
                      xls::Value(xls::SBits(60 + 2 + 0, 32)),
                      xls::Value(xls::SBits(11 + 2 + 1, 32)),
                      xls::Value(xls::SBits(450 + 3 + 0, 32)),
                      xls::Value(xls::SBits(32 + 3 + 1, 32)),
                      xls::Value(xls::SBits(30 + 4 + 0, 32)),
                      xls::Value(xls::SBits(3 + 4 + 1, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedFSMInside5) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        int a = in.read();
        for(int j=0;j<1;++j) {
          a += i * in.read();
        }
        out.write(a);
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)),  xls::Value(xls::SBits(1, 32)),
      xls::Value(xls::SBits(100, 32)), xls::Value(xls::SBits(2, 32)),
      xls::Value(xls::SBits(10, 32)),  xls::Value(xls::SBits(3, 32)),
      xls::Value(xls::SBits(0, 32)),   xls::Value(xls::SBits(4, 32)),
      xls::Value(xls::SBits(3, 32)),   xls::Value(xls::SBits(2, 32)),
      xls::Value(xls::SBits(5, 32)),   xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(11, 32)),  xls::Value(xls::SBits(2, 32)),
      xls::Value(xls::SBits(13, 32)),  xls::Value(xls::SBits(1, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 1 * 1, 32)),
                      xls::Value(xls::SBits(100 + 2 * 2, 32)),
                      xls::Value(xls::SBits(10 + 3 * 3, 32)),
                      xls::Value(xls::SBits(0 + 4 * 4, 32)),
                      xls::Value(xls::SBits(3 + 1 * 2, 32)),
                      xls::Value(xls::SBits(5 + 2 * 5, 32)),
                      xls::Value(xls::SBits(11 + 3 * 2, 32)),
                      xls::Value(xls::SBits(13 + 4 * 1, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedFSMInside6) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in1,
             __xls_channel<int>& in2,
             __xls_channel<int>& in3,
             __xls_channel<int>& out) {

      int outer_r = in1.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        int a = in2.read();
        for(int j=0;j<2;++j) {
          int b = in3.read();
          for(int k=0;k<2;++k) {
            a += b + i * outer_r;
          }
          __xlscc_trace("Make another state");
        }
        out.write(a);
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in3 = block_spec.add_channels();
    ch_in3->set_name("in3");
    ch_in3->set_is_input(true);
    ch_in3->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in1"] = {
      xls::Value(xls::SBits(30, 32)),
      xls::Value(xls::SBits(75, 32)),
  };

  inputs["in2"] = {
      // First
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(0, 32)),

      // Second
      xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(11, 32)), xls::Value(xls::SBits(13, 32))};

  inputs["in3"] = {
      // First
      xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(3, 32)),
      // Second
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(11, 32)),
      // Third
      xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(6, 32)),
      // Fourth
      xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),

      // First
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(11, 32)),
      // Second
      xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(3, 32)),
      // Third
      xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(6, 32)),
      // Fourth
      xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(80 + 4 * 1 * 30 + 2 + 2 + 3 + 3, 32)),
        xls::Value(xls::SBits(100 + 4 * 2 * 30 + 10 + 10 + 11 + 11, 32)),
        xls::Value(xls::SBits(10 + 4 * 3 * 30 + 5 + 5 + 6 + 6, 32)),
        xls::Value(xls::SBits(0 + 4 * 4 * 30 + 1 + 1 + 1 + 1, 32)),

        xls::Value(xls::SBits(3 + 4 * 1 * 75 + 10 + 10 + 11 + 11, 32)),
        xls::Value(xls::SBits(5 + 4 * 2 * 75 + 2 + 2 + 3 + 3, 32)),
        xls::Value(xls::SBits(11 + 4 * 3 * 75 + 5 + 5 + 6 + 6, 32)),
        xls::Value(xls::SBits(13 + 4 * 4 * 75 + 1 + 1 + 1 + 1, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 16);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedJustAssign) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a = i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4, 32)),
                      xls::Value(xls::SBits(4, 32)),
                      xls::Value(xls::SBits(4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  int64_t loop_proc_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_proc_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedUseReceivedFromOldState) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      int off = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        off += i;
      }

      out.write(a + off);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(12, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(12 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int64_t loop_proc_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_proc_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedAttribute) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        int a = in.read();

        [[xlscc::hls_pipeline_init_interval(1)]]
        for(long i=1;i<=4;++i) {
          a += i;
        }

        out.write(a);
      }
    };
  )";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedAttributeIgnoreLabel) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        int a = in.read();

        foo:
        [[xlscc::hls_pipeline_init_interval(1)]]
        for(long i=1;i<=4;++i) {
          a += i;
        }

        out.write(a);
      }
    };
  )";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedDontPropagateAttribute) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        int a = in.read();

        [[xlscc::hls_pipeline_init_interval(1)]] for(long i=1;i<=4;++i) {
          a += i;
        }

        for(long j=1;j<=4;++j) {
          a += j*3;
        }

        out.write(a);
      }
    };
  )";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     testing::HasSubstr("missing")));
}

TEST_P(TranslatorProcTest, ForPipelinedII2) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 2
      for(long i=1;i<=4;++i) {
        a += i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedII2Error) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 2
      for(long i=1;i<=4;++i) {
        a += i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/true));
  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_->GenerateIR_Block(package_.get(), block_spec).status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("nly initiation interval 1")));
}

TEST_P(TranslatorProcTest, WhilePipelined) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      long i=1;

      #pragma hls_pipeline_init_interval 1
      while(i<=4) {
        a += i;
        ++i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(13 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, DoWhilePipelined) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& ac,
             __xls_channel<int>& bc,
             __xls_channel<int>& out) {
      int a = ac.read();
      int b = bc.read();

      long i=1;

      #pragma hls_pipeline_init_interval 1
      do {
        a += b;
        ++i;
      } while(i<=10 && a<10);

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ac_in = block_spec.add_channels();
    ac_in->set_name("ac");
    ac_in->set_is_input(true);
    ac_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* bc_in = block_spec.add_channels();
    bc_in->set_name("bc");
    bc_in->set_is_input(true);
    bc_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["ac"] = {xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(3, 32))};
  inputs["bc"] = {xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(2, 32)),
                  xls::Value(xls::SBits(0, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(120, 32)),
                      xls::Value(xls::SBits(11, 32)),
                      xls::Value(xls::SBits(3, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 3);
  }

  ExpectStateBitsForProc("foo", 1 + 64 + 32);
}

TEST_P(TranslatorProcTest, ForPipelinedSerial) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      #pragma hls_pipeline_init_interval 1
      for(short i=0;i<2;++i) {
        a += 10;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10 + 20, 32)),
                      xls::Value(xls::SBits(100 + 10 + 20, 32)),
                      xls::Value(xls::SBits(13 + 10 + 20, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 10);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 64 + 1 + 16 + 32);
}

TEST_P(TranslatorProcTest, ForPipelinedSerialInSubroutine) {
  const std::string content = R"(
    void sub(int& a) {
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      #pragma hls_pipeline_init_interval 1
      for(short i=0;i<2;++i) {
        a += 10;
      }
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      sub(a);

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10 + 20, 32)),
                      xls::Value(xls::SBits(100 + 10 + 20, 32)),
                      xls::Value(xls::SBits(13 + 10 + 20, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 10);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedNestedInSubroutine) {
  const std::string content = R"(
    void sub(int& a) {
      #pragma hls_pipeline_init_interval 1
      for(short i=0;i<2;++i) {
        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=3;++j) {
          a += 1;
        }
      }
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      sub(a);

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 6, 32)),
                      xls::Value(xls::SBits(100 + 6, 32)),
                      xls::Value(xls::SBits(13 + 6, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 6);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedPipelinedInSubroutineWithDynamicExit) {
  const std::string content = R"(
    void sub(int& a) {
      #pragma hls_pipeline_init_interval 1
      for(short i=0;i<100;++i) {
        a *= 3;
        if (a >= 10) {
          break;
        }
      }
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      sub(a);

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
                  xls::Value(xls::SBits(3, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(27, 32)),
                      xls::Value(xls::SBits(18, 32)),
                      xls::Value(xls::SBits(27, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 6);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedSerialPhasedAndNested) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      static int a = -1;
      static int phase = 0;

      switch (phase) {
        case 0: {
          a = in.read();
          break;
        }
        case 1: {
          #pragma hls_pipeline_init_interval 1
          for(long i=1;i<=5;++i) {
            #pragma hls_pipeline_init_interval 1
            for(long j=1;j<=2;++j) {
              a += 1;
            }
          }
          break;
        }
        case 2: {
          #pragma hls_pipeline_init_interval 1
          for(short i=0;i<2;++i) {
            a += 10;
          }
          break;
        }
        case 3: {
          out.write(a);
          break;
        }
      }

      if (phase == 3) {
        phase = 0;
      } else {
        ++phase;
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10 + 20, 32)),
                      xls::Value(xls::SBits(100 + 10 + 20, 32)),
                      xls::Value(xls::SBits(13 + 10 + 20, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 10);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedSerialIO) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += in.read();
      }

      #pragma hls_pipeline_init_interval 1
      for(short i=0;i<2;++i) {
        a += 3*in.read();
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(6, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(2, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32)),
      xls::Value(xls::SBits(4, 32)),  xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(6, 32)),  xls::Value(xls::SBits(7, 32)),
      xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(4, 32)),
      xls::Value(xls::SBits(40, 32)), xls::Value(xls::SBits(5, 32)),
      xls::Value(xls::SBits(60, 32)), xls::Value(xls::SBits(7, 32)),
      xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(4, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(2 + 6 + 10 + 2 + 3 * (10 + 20), 32)),
        xls::Value(xls::SBits(4 + 5 + 6 + 7 + 3 * (2 + 4), 32)),
        xls::Value(xls::SBits(40 + 5 + 60 + 7 + 3 * (2 + 4), 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 5);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 64 + 1 + 16 + 32);
}

TEST_P(TranslatorProcTest, ForPipelinedReturnInBody) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
        if(i == 2) {
          return;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content));
  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_->GenerateIR_Block(package_.get(), block_spec).status(),
      absl_testing::StatusIs(
          absl::StatusCode::kUnimplemented,
          testing::HasSubstr("eturns in pipelined loop body unimplemented")));
}

TEST_P(TranslatorProcTest, ForPipelinedMoreVars) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<short>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      static short st = 3;
      long b = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=2;i<=6;++i) {
        a += b;
      }

      out.write(st + a);
      ++st;
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(100, 16)), xls::Value(xls::SBits(5, 16)),
      xls::Value(xls::SBits(30, 16)),  xls::Value(xls::SBits(7, 16)),
      xls::Value(xls::SBits(1, 16)),   xls::Value(xls::SBits(2, 16))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(100 + 5 * 5 + 3, 32)),
                      xls::Value(xls::SBits(30 + 5 * 7 + 4, 32)),
                      xls::Value(xls::SBits(1 + 5 * 2 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 10);
  }

  ExpectStateBitsForProc("foo", 16 + 1 + 32 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedMoreVars2) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& out) {
      static short st = 3;
      ++st;
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=2;i<=6;++i) {
        a += st;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;

    outputs["out"] = {xls::Value(xls::SBits(5 * 4, 32)),
                      xls::Value(xls::SBits(5 * 5, 32)),
                      xls::Value(xls::SBits(5 * 6, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 10);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedMoreVarsClass) {
  const std::string content = R"(
    class Block {
    public:
      __xls_channel<int, __xls_channel_dir_Out>& out;

      short st = 3;

      #pragma hls_top
      void foo() {
        ++st;
        int a = 0;

        #pragma hls_pipeline_init_interval 1
        for(long i=2;i<=6;++i) {
          a += st;
        }

        out.write(a);
      }
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(5 * 4, 32)),
                      xls::Value(xls::SBits(5 * 5, 32)),
                      xls::Value(xls::SBits(5 * 6, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

// This test is checking the proper passing of parameters for statics
// and a top object at the same time.
TEST_P(TranslatorProcTest, ClassPlusStatics) {
  const std::string content = R"(
    class Block {
    public:
      __xls_channel<int, __xls_channel_dir_Out>& out;

      short st = 3;

      #pragma hls_top
      void foo() {
        static int reg_st = 10;
        static int reg_st2 = 7;

        out.write(100 + reg_st2);

        ++st;

        out.write(200 * reg_st);

        out.write(300);

        out.write(st + reg_st);

        reg_st += 10;
        reg_st2 += 2;
      }
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(100 + 7, 32)),
                      xls::Value(xls::SBits(200 * 10, 32)),
                      xls::Value(xls::SBits(300, 32)),
                      xls::Value(xls::SBits(4 + 10, 32)),

                      xls::Value(xls::SBits(100 + 9, 32)),
                      xls::Value(xls::SBits(200 * 20, 32)),
                      xls::Value(xls::SBits(300, 32)),
                      xls::Value(xls::SBits(5 + 20, 32)),

                      xls::Value(xls::SBits(100 + 11, 32)),
                      xls::Value(xls::SBits(200 * 30, 32)),
                      xls::Value(xls::SBits(300, 32)),
                      xls::Value(xls::SBits(6 + 30, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedBlank) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      long i=1;

      #pragma hls_pipeline_init_interval 1
      for(;;) {
        a += i;
        ++i;
        if(i==4) {
          break;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 6, 32)),
                      xls::Value(xls::SBits(100 + 6, 32)),
                      xls::Value(xls::SBits(13 + 6, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedPreCondBreak) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int r = in.read();
      int a = r;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=r;++i) {
        a += 2;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(-1, 32)),
                  xls::Value(xls::SBits(1, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(5 + 2 * 5, 32)),
                      xls::Value(xls::SBits(-1, 32)),
                      xls::Value(xls::SBits(1 + 2 * 1, 32))};

    // 2 ticks since messages must pass back and forth between procs
    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }

  // r shouldn't be in state
  ExpectStateBitsForProc("foo", 1 + 32 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedSaveAcrossLoop) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int x = in.read();
      int a = 1;
      __xlscc_trace("read {:u}", x);

      // the return from in.read() hasn't been saved because
      // there is only 1 state
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }

      __xlscc_trace("write x {:u} a {:u}", x, a);
      out.write(x + a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(2, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
                  xls::Value(xls::SBits(5, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(2 + 11, 32)),
                      xls::Value(xls::SBits(100 + 11, 32)),
                      xls::Value(xls::SBits(0 + 11, 32)),
                      xls::Value(xls::SBits(0 + 11, 32)),
                      xls::Value(xls::SBits(5 + 11, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedInIf) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      // a doesn't get saved in the false condition
      // and the return from in.read() hasn't been saved because
      // there is only 1 state
      if (a >= 10) {
        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          a += i;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(2, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
                  xls::Value(xls::SBits(5, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(100 + 10, 32)),
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedIfInBody) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        if(i!=4) {
          a += i;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10 - 4, 32)),
                      xls::Value(xls::SBits(100 + 10 - 4, 32)),
                      xls::Value(xls::SBits(33 + 10 - 4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedContinue) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        if(i == 3) {
          continue;
        }
        a += i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10 - 3, 32)),
                      xls::Value(xls::SBits(100 + 10 - 3, 32)),
                      xls::Value(xls::SBits(33 + 10 - 3, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedBreak) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out,
             __xls_channel<long>& out_i) {
      int a = in.read();
      long i = 0;

      #pragma hls_pipeline_init_interval 1
      for(i=1;i<=5;++i) {
        if(i == 3) {
          break;
        }
        a += i;
      }

      out.write(a);
      out_i.write(i);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out_i = block_spec.add_channels();
    ch_out_i->set_name("out_i");
    ch_out_i->set_is_input(false);
    ch_out_i->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(83, 32)),
                      xls::Value(xls::SBits(103, 32)),
                      xls::Value(xls::SBits(23, 32))};
    outputs["out_i"] = {xls::Value(xls::SBits(3, 64)),
                        xls::Value(xls::SBits(3, 64)),
                        xls::Value(xls::SBits(3, 64))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 6);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedInFunction) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int calc(const int r) {
      int a = r;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int r = in.read();
      const int o = calc(r);
      out.write(o);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(33 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  int64_t loop_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedInMethod) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    struct Test {
      int calc(const int r) {
        int a = r;
        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          a += i;
        }
        return a;
      }
    };

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int r = in.read();
      Test test;
      out.write(test.calc(r));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(33 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int64_t loop_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedInMethodWithMember) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    struct Test {
      int st = 5;

      int calc(const int r) {
        int a = r;
        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          a += i + st;
          ++st;
        }
        ++st;
        return a;
      }
    };

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int r = in.read();
      static Test test;
      out.write(test.calc(r));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(116, 32)),
                      xls::Value(xls::SBits(156, 32)),
                      xls::Value(xls::SBits(109, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int64_t loop_bits = 1 + 32 + 64 + 32;

  ExpectStateBitsForProc("foo", 32 + loop_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedInFunctionInIf) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int calc(const int r) {
      int a = r;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int r = in.read();
      int a = 0;
      if(r != 22) {
        a += calc(r);
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(33, 32)), xls::Value(xls::SBits(22, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(33 + 10, 32)),
                      xls::Value(xls::SBits(0, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  const int64_t loop_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_bits);
}

TEST_P(TranslatorProcTest_OldFSMOnly, ForPipelinedStaticInBody) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        static long st = 3;
        a += st;
        ++st;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }
  XLS_ASSERT_OK(ScanFile(content));
  package_ = std::make_unique<xls::Package>("my_package");

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(200, 32)),
                  xls::Value(xls::SBits(50, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(100 + 3 + 4 + 5 + 6, 32)),
                      xls::Value(xls::SBits(200 + 7 + 8 + 9 + 10, 32)),
                      xls::Value(xls::SBits(50 + 11 + 12 + 13 + 14, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }

  const int64_t loop_proc_bits = 1 + 16 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_proc_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedStaticOuter) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      static short st = 3;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += st;
      }

      out.write(a);
      ++st;
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(30, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 4 * 3, 32)),
                      xls::Value(xls::SBits(100 + 4 * 4, 32)),
                      xls::Value(xls::SBits(30 + 4 * 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  ExpectStateBitsForProc("foo", 16 + 1 + 32 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedStaticOuter2) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      static short st = 3;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += st;
        ++st;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(30, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 3 + 4 + 5 + 6, 32)),
                      xls::Value(xls::SBits(100 + 7 + 8 + 9 + 10, 32)),
                      xls::Value(xls::SBits(30 + 11 + 12 + 13 + 14, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8);
  }

  ExpectStateBitsForProc("foo", 32 + 16 + 1 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedStaticOuter3) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      static short st = 3;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=0;++i) {
        a += st;
        ++st;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(30, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80, 32)),
                      xls::Value(xls::SBits(100, 32)),
                      xls::Value(xls::SBits(30, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  ExpectStateBitsForProc("foo", 32 + 16 + 1 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedOneState) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      #pragma hls_pipeline_init_interval 1
      for(long j=1;j<=4;++j) {
        int a = in.read();
        a += j;
        out.write(a);
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(35, 32)),
      xls::Value(xls::SBits(5, 32)),  xls::Value(xls::SBits(15, 32)),
      xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(25, 32)),
      xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(4, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(12, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(80 + 1, 32)), xls::Value(xls::SBits(100 + 2, 32)),
        xls::Value(xls::SBits(20 + 3, 32)), xls::Value(xls::SBits(35 + 4, 32)),
        xls::Value(xls::SBits(5 + 1, 32)),  xls::Value(xls::SBits(15 + 2, 32)),
        xls::Value(xls::SBits(20 + 3, 32)), xls::Value(xls::SBits(25 + 4, 32)),
        xls::Value(xls::SBits(2 + 1, 32)),  xls::Value(xls::SBits(4 + 2, 32)),
        xls::Value(xls::SBits(10 + 3, 32)), xls::Value(xls::SBits(12 + 4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedNested) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=4;++j) {
          ++a;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(96, 32)),
                      xls::Value(xls::SBits(116, 32)),
                      xls::Value(xls::SBits(36, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 16);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 16 + 1 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedNestedBreak) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& inA,
             __xls_channel<int>& inB,
             __xls_channel<int>& out) {
      int a = inA.read();
      int b = inB.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=4;++j) {
          ++a;
        }
        if(i == b) {
          break;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* chA_in = block_spec.add_channels();
    chA_in->set_name("inA");
    chA_in->set_is_input(true);
    chA_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* chB_in = block_spec.add_channels();
    chB_in->set_name("inB");
    chB_in->set_is_input(true);
    chB_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["inA"] = {xls::Value(xls::SBits(80, 32)),
                   xls::Value(xls::SBits(100, 32)),
                   xls::Value(xls::SBits(20, 32))};

  inputs["inB"] = {xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(1, 32)),
                   xls::Value(xls::SBits(2, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 4 * 4, 32)),
                      xls::Value(xls::SBits(100 + 4 * 1, 32)),
                      xls::Value(xls::SBits(20 + 4 * 2, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 16);
  }
}

// Test that the FSM is generated
TEST_F(TranslatorProcTestWithoutFSMParam, ForPipelinedCheckFSM) {
  const std::string content = R"(
  class Block {
     public:
      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<long, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {
        int a = in.read();
        a += 3*in.read();

        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          a += i;
        }

        out.write(a);
      }
    };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  XLS_ASSERT_OK(
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
          .status());
  absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
  XLS_ASSERT_OK_AND_ASSIGN(
      state_by_io_node, GetStatesByIONodeForFSMProc(/*func_name=*/"foo_impl"));

  // Check that token network does not extend across states
  for (const auto& [node, state_index] : state_by_io_node) {
    absl::flat_hash_set<xls::Node*> deep_token_operands;
    GetTokenOperandsDeeply(node, deep_token_operands);

    for (xls::Node* token_operand : deep_token_operands) {
      if (!state_by_io_node.contains(token_operand)) {
        continue;
      }
      EXPECT_EQ(state_by_io_node.at(token_operand), state_index);
    }
  }
}

TEST_F(TranslatorProcTestWithoutFSMParam, ForPipelinedMergeCheckFSM) {
  const std::string content = R"(
  class Block {
     public:
      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<long, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {
        int a = in.read();
        a += 3*in.read();

        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          a += i;
        }

        out.write(a);
      }
    };)";

  merge_states_ = true;

  // Test full merging
  {
    split_states_on_channel_ops_ = false;

    XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false));
    package_ = std::make_unique<xls::Package>("my_package");
    HLSBlock block_spec;
    XLS_ASSERT_OK(
        translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
            .status());

    absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
    XLS_ASSERT_OK_AND_ASSIGN(state_by_io_node, GetStatesByIONodeForFSMProc(
                                                   /*func_name=*/"foo_impl"));

    for (const auto& [node, state_index] : state_by_io_node) {
      EXPECT_EQ(state_index, 0);
    }
  }
  // Test split on same channel IO ops
  {
    split_states_on_channel_ops_ = true;

    XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false));
    package_ = std::make_unique<xls::Package>("my_package");
    HLSBlock block_spec;
    XLS_ASSERT_OK(
        translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
            .status());

    absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
    XLS_ASSERT_OK_AND_ASSIGN(state_by_io_node, GetStatesByIONodeForFSMProc(
                                                   /*func_name=*/"foo_impl"));

    absl::flat_hash_set<int64_t> states_for_receives;

    for (const auto& [node, state_index] : state_by_io_node) {
      if (node->Is<xls::Receive>()) {
        states_for_receives.insert(state_index);
      } else {
        EXPECT_EQ(state_index, 1);
      }
    }

    EXPECT_EQ(states_for_receives.size(), 2);
  }
}

TEST_F(TranslatorProcTestWithoutFSMParam, ForPipelinedSplitSubProcCheckFSM) {
  const std::string content = R"(
  class Block {
     public:
      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<long, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {
        int a = in.read();
        a += 3*in.read();

        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          a += i & in.read();
        }

        out.write(a);
      }
    };)";

  merge_states_ = true;

  // Test full merging
  {
    split_states_on_channel_ops_ = false;

    XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false));
    package_ = std::make_unique<xls::Package>("my_package");
    HLSBlock block_spec;
    XLS_ASSERT_OK(
        translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
            .status());

    absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
    XLS_ASSERT_OK_AND_ASSIGN(state_by_io_node, GetStatesByIONodeForFSMProc(
                                                   /*func_name=*/"foo_impl"));

    for (const auto& [node, state_index] : state_by_io_node) {
      EXPECT_EQ(state_index, 0);
    }
  }
  // Test split on same channel IO ops
  {
    split_states_on_channel_ops_ = true;

    XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false));
    package_ = std::make_unique<xls::Package>("my_package");
    HLSBlock block_spec;
    XLS_ASSERT_OK(
        translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
            .status());

    absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
    XLS_ASSERT_OK_AND_ASSIGN(state_by_io_node, GetStatesByIONodeForFSMProc(
                                                   /*func_name=*/"foo_impl"));

    absl::flat_hash_set<int64_t> states_for_receives;

    for (const auto& [node, state_index] : state_by_io_node) {
      if (node->Is<xls::Receive>()) {
        states_for_receives.insert(state_index);
      } else {
        EXPECT_EQ(state_index, 2);
      }
    }

    EXPECT_EQ(states_for_receives.size(), 3);
  }
}

TEST_F(TranslatorProcTestWithoutFSMParam,
       ForPipelinedSplitNestedSubProcCheckFSM) {
  const std::string content = R"(
  class Block {
     public:
      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<long, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {
        int a = in.read();
        a += 3*in.read();

        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=4;++i) {
          #pragma hls_pipeline_init_interval 1
          for(long j=1;j<=4;++j) {
            a += i & in.read();
          }
        }

        out.write(a);
      }
    };)";

  merge_states_ = true;

  // Test full merging
  {
    split_states_on_channel_ops_ = false;

    XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false));
    package_ = std::make_unique<xls::Package>("my_package");
    HLSBlock block_spec;
    XLS_ASSERT_OK(
        translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
            .status());

    absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
    XLS_ASSERT_OK_AND_ASSIGN(state_by_io_node, GetStatesByIONodeForFSMProc(
                                                   /*func_name=*/"foo_impl"));

    for (const auto& [node, state_index] : state_by_io_node) {
      EXPECT_EQ(state_index, 0);
    }
  }
  // Test split on same channel IO ops
  {
    split_states_on_channel_ops_ = true;

    XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                           /*io_test_mode=*/false,
                           /*error_on_init_interval=*/false));
    package_ = std::make_unique<xls::Package>("my_package");
    HLSBlock block_spec;
    XLS_ASSERT_OK(
        translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec)
            .status());

    absl::flat_hash_map<xls::Node*, int64_t> state_by_io_node;
    XLS_ASSERT_OK_AND_ASSIGN(state_by_io_node, GetStatesByIONodeForFSMProc(
                                                   /*func_name=*/"foo_impl"));

    absl::flat_hash_set<int64_t> states_for_receives;

    for (const auto& [node, state_index] : state_by_io_node) {
      if (node->Is<xls::Receive>()) {
        states_for_receives.insert(state_index);
      } else {
        EXPECT_EQ(state_index, 2);
      }
    }

    EXPECT_EQ(states_for_receives.size(), 3);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedNested2) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();
      int c = 1;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=4;++j) {
          a += c;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(96, 32)),
                      xls::Value(xls::SBits(116, 32)),
                      xls::Value(xls::SBits(36, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 16);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 64 + 1 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedNestedInheritIIWithLabel) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      loop_label:
      #pragma hls_pipeline_init_interval 1
      for(long o=1;o<=1;++o) {
        for(long i=1;i<=4;++i) {
          for(long j=1;j<=4;++j) {
            ++a;
          }
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(96, 32)),
                      xls::Value(xls::SBits(116, 32)),
                      xls::Value(xls::SBits(36, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 16);
  }

  ExpectStateBitsForProc("foo", 32 + 3 * (1 + 64));
}

TEST_P(TranslatorProcTest, ForPipelinedNestedWithIO) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=2;++j) {
          a += in.read();
          out.write(a);
        }
      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {// First activation
                  xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(8, 32)),
                  xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(1, 32)),

                  // Second activation
                  xls::Value(xls::SBits(11, 32)),
                  xls::Value(xls::SBits(13, 32)), xls::Value(xls::SBits(6, 32)),
                  xls::Value(xls::SBits(7, 32)),

                  // Third activation
                  xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
                  xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(6, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        // First activation
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(4 + 8, 32)),
        xls::Value(xls::SBits(4 + 8 + 3, 32)),
        xls::Value(xls::SBits(4 + 8 + 3 + 1, 32)),
        // Second activation
        xls::Value(xls::SBits(11, 32)), xls::Value(xls::SBits(11 + 13, 32)),
        xls::Value(xls::SBits(11 + 13 + 6, 32)),
        xls::Value(xls::SBits(11 + 13 + 6 + 7, 32)),
        // Third activation
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1 + 2, 32)),
        xls::Value(xls::SBits(1 + 2 + 5, 32)),
        xls::Value(xls::SBits(1 + 2 + 5 + 6, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 64 + 1 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedNestedWithIO2) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& init,
             __xls_channel<int>& out) {
      const int n = init.read() - 5;
      __xlscc_trace("---- init.read()!");

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        __xlscc_trace("---- outer loop runs n={:u}", n);

        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=n;++j) {
          __xlscc_trace("---- extra loop runs n={:u}", n);
        }

        // using n instead of 2 breaks it
        // add i
        #pragma hls_pipeline_init_interval 1
        for(long j=1;j<=n;++j) {
          out.write(j);
          __xlscc_trace("---- out[{:u}].write()! n={:u}", j, n);
        }

      }

    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_init = block_spec.add_channels();
    ch_init->set_name("init");
    ch_init->set_is_input(true);
    ch_init->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  inputs["init"] = {xls::Value(xls::SBits(5 + 1, 32)),
                    xls::Value(xls::SBits(5 + 2, 32)),
                    xls::Value(xls::SBits(5 + 4, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        // First activation
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        // Second activation
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
        // Third activation
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(4, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 1);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBody) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += in.read();
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(6, 32)),  xls::Value(xls::SBits(12, 32)),
      xls::Value(xls::SBits(1, 32)),  xls::Value(xls::SBits(3, 32)),
      xls::Value(xls::SBits(11, 32)), xls::Value(xls::SBits(15, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12, 32)),
                      xls::Value(xls::SBits(1 + 3, 32)),
                      xls::Value(xls::SBits(11 + 15, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBody2) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=1;++i) {
        a += in.read() + i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 32)), xls::Value(xls::SBits(12, 32)),
                  xls::Value(xls::SBits(15, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 1, 32)),
                      xls::Value(xls::SBits(12 + 1, 32)),
                      xls::Value(xls::SBits(15 + 1, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBody3) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=0;++i) {
        a += in.read() + i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(0, 32)),
                      xls::Value(xls::SBits(0, 32)),
                      xls::Value(xls::SBits(0, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 3);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedNestedNoPragma) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        for(long j=1;j<=4;++j) {
          ++a;
        }
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(96, 32)),
                      xls::Value(xls::SBits(116, 32)),
                      xls::Value(xls::SBits(36, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 16);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 64 + 1 + 64);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubroutine) {
  const std::string content = R"(
    int sub_read(__xls_channel<int>& in_inner) {
      return in_inner.read();
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += sub_read(in);
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 32)), xls::Value(xls::SBits(12, 32)),
                  xls::Value(xls::SBits(15, 32)),
                  xls::Value(xls::SBits(3, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12, 32)),
                      xls::Value(xls::SBits(15 + 3, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubroutine2) {
  const std::string content = R"(
    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += in2.read();
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      out.write(sub_read(in));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 32)),
                  xls::Value(xls::SBits(12, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }
  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubroutineMultiCall) {
  const std::string content = R"(
    bool call_b(long arg1) {
      long ret = arg1;
      #pragma hls_pipeline_init_interval 1
      for (int i=0; i < 2; i++) {
        ret = (ret << 1);
      }
      return ret > 0;
    }

    bool call_top(long arg1) {
        bool has_rem;
        if ( arg1 > 1 ) {
          has_rem = call_b(arg1);
        } else {
          has_rem = call_b(arg1);
        }
        return has_rem;
      }

    #pragma hls_top
    void run_design(__xls_channel<long> &in, __xls_channel<long> &out) {
        long dNum = in.read();

        bool tmp2 = false;
        tmp2 = call_top(dNum);

        out.write((long)tmp2);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 64))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(1, 64))};

  ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubSubroutine) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int sub_sub_read(__xls_channel<int>& in3) {
      int a = in3.read();
      return a;
    }

    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += sub_sub_read(in2);
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      out.write(sub_read(in));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 32)),
                  xls::Value(xls::SBits(12, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubSubroutine2) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int sub_sub_read(__xls_channel<int>& in3) {
      short a = 0;
      #pragma hls_pipeline_init_interval 1
      for(char i=1;i<=3;++i) {
        a += in3.read();
      }
      return a;
    }

    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += sub_sub_read(in2);
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      out.write(sub_read(in));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(6, 32)),  xls::Value(xls::SBits(12, 32)),
      xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(30, 32)),
      xls::Value(xls::SBits(1, 32)),  xls::Value(xls::SBits(2, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12 + 20 + 30 + 1 + 2, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 6);
  }

  const int64_t innermost_loop_bits = 1 + 16 + 8;

  const int64_t loop_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_bits + innermost_loop_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubSubroutine3) {
  const std::string content = R"(
    struct ChannelContainer {
      __xls_channel<int> ch;
    };

    int sub_sub_read(ChannelContainer& in3) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=3;++i) {
        a += in3.ch.read();
      }
      return a;
    }

    int sub_read(ChannelContainer& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += sub_sub_read(in2);
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      ChannelContainer container = {.ch = in};
      out.write(sub_read(container));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content));
  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_->GenerateIR_Block(package_.get(), block_spec).status(),
      absl_testing::StatusIs(
          absl::StatusCode::kUnimplemented,
          testing::HasSubstr("parameters containing LValues")));
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubSubroutine4) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int sub_sub_sub_read(__xls_channel<int>& in4) {
      short a = 0;
      #pragma hls_pipeline_init_interval 1
      for(char i=1;i<=1;++i) {
        a += in4.read();
      }
      return a;
    }

    int sub_sub_read(__xls_channel<int>& in3) {
      short a = 0;
      #pragma hls_pipeline_init_interval 1
      for(char i=1;i<=3;++i) {
        a += sub_sub_sub_read(in3);
      }
      return a;
    }

    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += sub_sub_read(in2);
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      out.write(sub_read(in));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(6, 32)),  xls::Value(xls::SBits(12, 32)),
      xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(30, 32)),
      xls::Value(xls::SBits(1, 32)),  xls::Value(xls::SBits(2, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12 + 20 + 30 + 1 + 2, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 6);
  }

  const int64_t sub_sub_sub_bits = 1 + 16 + 8;

  const int64_t sub_sub_bits = 1 + 16 + 8;

  const int64_t sub_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", sub_bits + sub_sub_bits + sub_sub_sub_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubroutineDeclOrder) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int sub_read(__xls_channel<int>& in2);

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      out.write(sub_read(in));
    }
    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += in2.read();
      }
      return a;
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 32)),
                  xls::Value(xls::SBits(12, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(18, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubroutine3) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += in2.read();
      }
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in1,
             __xls_channel<int>& in2,
             __xls_channel<int>& out) {
      out.write(sub_read(in1) + sub_read(in2));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content));
  package_ = std::make_unique<xls::Package>("my_package");

  if (generate_new_fsm_) {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in1"] = {xls::Value(xls::SBits(10, 32)),
                     xls::Value(xls::SBits(20, 32))};
    inputs["in2"] = {xls::Value(xls::SBits(2, 32)),
                     xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(10 + 20 + 2 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  } else {
    ASSERT_THAT(
        translator_->GenerateIR_Block(package_.get(), block_spec).status(),
        absl_testing::StatusIs(
            absl::StatusCode::kUnimplemented,
            testing::HasSubstr("ops in pipelined loops in subroutines called "
                               "with multiple different channel arguments")));
  }
}

TEST_P(TranslatorProcTest, ForPipelinedIOInBodySubroutine4) {
  const std::string content = R"(
    int sub_read(__xls_channel<int>& in2) {
      int a = 0;
      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=2;++i) {
        a += in2.read();
      }
      __xlscc_trace("!! sub_read ret a {:u}", a);
      return a;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int ret = sub_read(in);
      __xlscc_trace("!! foo A {:u}", ret);
      const int b = sub_read(in);
      __xlscc_trace("!! foo B b {:u} ret {:u}", b, ret);
      ret += b;
      out.write(ret);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(6, 32)), xls::Value(xls::SBits(12, 32)),
                  xls::Value(xls::SBits(10, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(6 + 12 + 10 + 20, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 2);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 64 + 1 + 32);
}

TEST_P(TranslatorProcTest, ForPipelinedNoPragma) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      for(long i=1;i<=4;++i) {
        a += i;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 8,
             /*max_ticks=*/100,
             /*top_level_init_interval=*/1);
  }

  const int64_t loop_body_bits = 1 + 32 + 64;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, PipelinedLoopUsingMemberChannel) {
  const std::string content = R"(
       #include "/xls_builtin.h"
       struct Foo {
         __xls_channel<int>& out_;

         int sub_recv(__xls_channel<int>& in) {
           int ret = 0;
           #pragma hls_pipeline_init_interval 1
           for(int i=0;i<5;++i) {
            ret += in.read();
           }
           return ret;
         }
       };
       #pragma hls_top
       void my_package(__xls_channel<int>& in,
                       __xls_channel<int>& out) {
         Foo f = {.out_ = out};
        out.write(7 + f.sub_recv(in));
       })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(9, 32)), xls::Value(xls::SBits(13, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(7 + 5 + 7 + 9 + 13 + 20, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 5);
  }

  const int64_t loop_body_bits = 1 + 32 + 32;

  ExpectStateBitsForProc("foo", loop_body_bits);
}

TEST_P(TranslatorProcTest, PipelinedLoopUsingMemberChannelAndVariable) {
  const std::string content = R"(
       struct Foo {
         __xls_channel<int>& out_;
         long accum_ = 10;

         int sub_recv(__xls_channel<int>& in) {
           #pragma hls_pipeline_init_interval 1
           for(int i=0;i<2;++i) {
            accum_ += in.read();
           }
           return accum_;
         }
       };
       #pragma hls_top
       void my_package(__xls_channel<int>& in,
                       __xls_channel<int>& out) {
         Foo f = {.out_ = out};
         out.write(7 + f.sub_recv(in));
         out.write(3 + f.sub_recv(in));
       })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(9, 32)),
                  xls::Value(xls::SBits(13, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(7 + 10 + 5 + 7, 32)),
                      xls::Value(xls::SBits(3 + 10 + 5 + 7 + 9 + 13, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, PipelinedLoopWithOuterRef) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int result = 0;
          int& result_ref = result;
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<3;++i) {
            result_ref += in.read();
          }
          out.write(result);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(5 + 7 + 10, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 3);
}

TEST_P(TranslatorProcTest, PipelinedLoopWithOuterChannelRef) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          __xls_channel<int , __xls_channel_dir_In>& in_ref = in;
          int result = 0;
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<3;++i) {
            result += in_ref.read();
          }
          out.write(result);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(5 + 7 + 10, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 3);
}

TEST_P(TranslatorProcTest, IOProcClass) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          out.write(3*in.read());
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(15, 64)),
                    xls::Value(xls::SBits(21, 64)),
                    xls::Value(xls::SBits(30, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 3);

  XLS_ASSERT_OK_AND_ASSIGN(xlscc::HLSBlock meta, GetBlockSpec());

  const std::string ref_meta_str = R"(
    channels 	 {
      name: "in"
      is_input: true
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    channels {
      name: "out"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 64
    }
    name: "Block"
  )";

  xlscc::HLSBlock ref_meta;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(ref_meta_str, &ref_meta));

  std::string diff;
  google::protobuf::util::MessageDifferencer differencer;
  differencer.ReportDifferencesToString(&diff);
  ASSERT_TRUE(differencer.Compare(meta, ref_meta)) << diff;
}

TEST_P(TranslatorProcTest, IOProcClassStructData) {
  const std::string content = R"(
      struct Thing {
        long val;

        Thing(long val) : val(val) {
        }

        operator long()const {
          return val;
        }
      };

       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<Thing, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          out.write(3*in.read());
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value::Tuple({xls::Value(xls::SBits(15, 64))}),
                      xls::Value::Tuple({xls::Value(xls::SBits(21, 64))}),
                      xls::Value::Tuple({xls::Value(xls::SBits(30, 64))})};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassLocalStatic) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int st = 10;

          st += 3*in.read();

          out.write(st);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(10 + 15, 64)),
                      xls::Value(xls::SBits(10 + 15 + 21, 64)),
                      xls::Value(xls::SBits(10 + 15 + 21 + 30, 64))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassState) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         int st = 10;

         #pragma hls_top
         void Run() {

          st += 3*in.read();

          out.write(st);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(10 + 15, 64)),
                      xls::Value(xls::SBits(10 + 15 + 21, 64)),
                      xls::Value(xls::SBits(10 + 15 + 21 + 30, 64))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassNotInline) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         int st = 10;

         void Run();
      };

      #pragma hls_top
      void Block::Run() {
        st += 3*in.read();
        out.write(st);
      }
      )";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(10 + 15, 64)),
                      xls::Value(xls::SBits(10 + 15 + 21, 64)),
                      xls::Value(xls::SBits(10 + 15 + 21 + 30, 64))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassStateWithLocalStatic) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         int st = 10;

         #pragma hls_top
         void Run() {
          static short st_local = 7;

          st += 3*in.read();

          out.write(st + st_local);

          --st_local;
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(10 + 7 + 15, 64)),
                      xls::Value(xls::SBits(10 + 6 + 15 + 21, 64)),
                      xls::Value(xls::SBits(10 + 5 + 15 + 21 + 30, 64))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassConstTop) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run()const {
          out.write(3*in.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     testing::HasSubstr("Const top")));
}

TEST_P(TranslatorProcTest, IOProcClassConstructor) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in_;
         __xls_channel<long, __xls_channel_dir_Out>& out_;
         int x_;

         Block(
          __xls_channel<int , __xls_channel_dir_In>& in,
          __xls_channel<long, __xls_channel_dir_Out>& out,
          int x) : in_(in), out_(out), x_(x) { }

         #pragma hls_top
         void Run() {
          out_.write(3*in_.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(
      ret.status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("onstructors in top class")));
}

TEST_P(TranslatorProcTest, IOProcClassNonVoidReturn) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         int Run() {
          out.write(3*in.read());
          return 10;
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(
      ret.status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("Non-void top method return")));
}

TEST_P(TranslatorProcTest, IOProcClassParameters) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run(int a) {
          out.write(a*in.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr("method parameters unsupported")));
}

TEST_P(TranslatorProcTest, IOProcClassStaticMethod) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         static void Run() {
          out.write(in.read());
         }
      };)";

  auto ret = ScanFile(content, /*clang_argv=*/{},
                      /*io_test_mode=*/false,
                      /*error_on_init_interval=*/false);

  ASSERT_THAT(ret, absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition,
                                          testing::HasSubstr("static member")));
}

TEST_P(TranslatorProcTest, IOProcClassWithPipelinedLoop) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int val = 1;
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<3;++i) {
            val *= in.read();
          }
          out.write(val);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(5 * 7 * 10, 64))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassWithPipelinedLoopInSubroutine) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

        int Read3() {
          int val = 1;
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<3;++i) {
            val *= in.read();
          }
          return val;
        }

         #pragma hls_top
         void Run() {
          out.write(Read3());
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(5 * 7 * 10, 64))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 3);
  }
}

TEST_P(TranslatorProcTest, IOProcClassSubClass) {
  const std::string content = R"(
       class Sub {
        private:
         int val = 1;
        public:
         __xls_channel<long, __xls_channel_dir_Out>& out;

         Sub(__xls_channel<long, __xls_channel_dir_Out>& out) : out(out) {
         }

         void app(int x) {
          val *= x;
         }

        void wr() {
          out.write(val);
         }

       };

       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          Sub val(out);
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<3;++i)
          {
            int xx = in.read();
            val.app(xx);
          }
          val.wr();
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(5 * 7 * 10, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 3);

  XLS_ASSERT_OK_AND_ASSIGN(xlscc::HLSBlock meta, GetBlockSpec());
  const std::string ref_meta_str = R"(
    channels 	 {
      name: "in"
      is_input: true
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    channels {
      name: "out"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 64
    }
    name: "Block"
  )";

  xlscc::HLSBlock ref_meta;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(ref_meta_str, &ref_meta));

  std::string diff;
  google::protobuf::util::MessageDifferencer differencer;
  differencer.ReportDifferencesToString(&diff);
  ASSERT_TRUE(differencer.Compare(meta, ref_meta)) << diff;
}

TEST_P(TranslatorProcTest, IOProcClassSubClass2) {
  const std::string content = R"(
       class Sub {
        private:
         int val = 1;
        public:
         __xls_channel<long, __xls_channel_dir_Out>& out;

         Sub(__xls_channel<long, __xls_channel_dir_Out>& out) : out(out) {
         }

         void app(int x) {
          val *= x;
         }

        void wr() {
          out.write(val);
         }

       };

       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static Sub val(out);
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<3;++i) {
            int xx = in.read();
            val.app(xx);
          }
          val.wr();
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(5, 32)),  xls::Value(xls::SBits(7, 32)),
      xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(2, 32)),
      xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(3, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(5 * 7 * 10, 64)),
                    xls::Value(xls::SBits(5 * 7 * 10 * 2 * 2 * 3, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 6);
}

TEST_P(TranslatorProcTest, IOProcClassLValueMember) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         int st = 10;

         int *ptr;

         #pragma hls_top
         void Run() {

          st += 3*in.read();

          out.write(st);
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr(
                      "Don't know how to create LValue for member ptr")));
}

TEST_P(TranslatorProcTest, IOProcClassDirectIn) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out1;
         __xls_channel<long, __xls_channel_dir_Out>& out2;

         const int &dir;

         #pragma hls_top
         void Run() {
          const int val = in.read();

          if(dir) {
            out1.write(val);
          } else {
            out2.write(val);
          }
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr("direct-ins not implemented yet")));
}

TEST_P(TranslatorProcTest, IODefaultStrictness) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          out.write(3*in.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  XLS_ASSERT_OK(
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec));

  for (xls::Channel* channel : package_->channels()) {
    EXPECT_EQ(channel->kind(), xls::ChannelKind::kStreaming)
        << "Non-streaming channel: " << channel->name();
    if (channel->kind() != xls::ChannelKind::kStreaming) {
      continue;
    }
    EXPECT_EQ(absl::down_cast<xls::StreamingChannel*>(channel)->strictness(),
              xls::ChannelStrictness::kProvenMutuallyExclusive)
        << "Incorrect strictness for channel: " << channel->name();
  }
}
TEST_P(TranslatorProcTest, IOWithStrictnessSpecified) {
  const std::string content = R"(
       class Block {
        public:
         [[xlscc::hls_channel_strictness(proven_mutually_exclusive)]]
         __xls_channel<int , __xls_channel_dir_In>& in;
         [[xlscc::hls_channel_strictness(arbitrary_static_order)]]
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          out.write(3*in.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  XLS_ASSERT_OK(
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec));

  for (xls::Channel* channel : package_->channels()) {
    EXPECT_EQ(channel->kind(), xls::ChannelKind::kStreaming)
        << "Non-streaming channel: " << channel->name();
    if (channel->kind() != xls::ChannelKind::kStreaming) {
      continue;
    }
    EXPECT_THAT(channel->name(), testing::AnyOf("in", "out"));
    xls::ChannelStrictness expected_strictness =
        channel->name() == "in"
            ? xls::ChannelStrictness::kProvenMutuallyExclusive
            : xls::ChannelStrictness::kArbitraryStaticOrder;
    EXPECT_EQ(absl::down_cast<xls::StreamingChannel*>(channel)->strictness(),
              expected_strictness)
        << "Incorrect strictness for channel: " << channel->name();
  }
}

TEST_P(TranslatorProcTest, IOWithStrictnessSpecifiedOnCommandLine) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          out.write(3*in.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  XLS_ASSERT_OK(translator_->GenerateIR_BlockFromClass(
      package_.get(), &block_spec, /*top_level_init_interval=*/0,
      /*channel_options=*/
      {.strictness_map = {
           {"in", xls::ChannelStrictness::kProvenMutuallyExclusive},
           {"out", xls::ChannelStrictness::kArbitraryStaticOrder}}}));

  for (xls::Channel* channel : package_->channels()) {
    EXPECT_EQ(channel->kind(), xls::ChannelKind::kStreaming)
        << "Non-streaming channel: " << channel->name();
    if (channel->kind() != xls::ChannelKind::kStreaming) {
      continue;
    }
    EXPECT_THAT(channel->name(), testing::AnyOf("in", "out"));
    xls::ChannelStrictness expected_strictness =
        channel->name() == "in"
            ? xls::ChannelStrictness::kProvenMutuallyExclusive
            : xls::ChannelStrictness::kArbitraryStaticOrder;
    EXPECT_EQ(absl::down_cast<xls::StreamingChannel*>(channel)->strictness(),
              expected_strictness)
        << "Incorrect strictness for channel: " << channel->name();
  }
}

TEST_P(TranslatorProcTest, IOWithUnusedStrictnessesSpecifiedOnCommandLine) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         [[xlscc::hls_channel_strictness(arbitrary_static_order)]]
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          out.write(3*in.read());
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  ASSERT_THAT(
      translator_->GenerateIR_BlockFromClass(
          package_.get(), &block_spec, /*top_level_init_interval=*/0,
          /*channel_options=*/
          {.strictness_map =
               {{"in", xls::ChannelStrictness::kProvenMutuallyExclusive},
                {"in_unused", xls::ChannelStrictness::kProvenMutuallyExclusive},
                {"out", xls::ChannelStrictness::kArbitraryStaticOrder}}}),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          AllOf(testing::HasSubstr("Unused channel strictness"),
                testing::HasSubstr("in_unused:proven_mutually_exclusive"),
                Not(testing::HasSubstr("out")))));
}

TEST_P(TranslatorProcTest, IOProcClassPropagateVars) {
  const std::string content = R"(
    class Block {
    public:
      int count = 10;
      __xls_channel<int, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {

        out.write(count);
        count++;

        if(count >= 3) {
          count = 0;
        }
      }
    };)";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }

  ExpectStateBitsForProc("Block_proc", 32);
}

TEST_P(TranslatorProcTest, IOProcClassPropagateVars2) {
  const std::string content = R"(
    class Block {
    public:
      int count = 10;
      __xls_channel<int, __xls_channel_dir_Out>& out;

      void IncCount() {
        ++count;
      }

      #pragma hls_top
      void foo() {
        IncCount();
        out.write(count);
      }
    };)";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(11, 32)),
                      xls::Value(xls::SBits(12, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }

  ExpectStateBitsForProc("Block_proc", 32);
}

TEST_P(TranslatorProcTest, IOProcClassWithoutRef) {
  const std::string content = R"(
    class Block {
    public:
      int count = 10;
      __xls_channel<int, __xls_channel_dir_Out> out;

      void IncCount() {
        ++count;
      }

      #pragma hls_top
      void foo() {
        IncCount();
        out.write(count);
      }
    };)";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(11, 32)),
                      xls::Value(xls::SBits(12, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }

  ExpectStateBitsForProc("Block_proc", 32);
}

TEST_P(TranslatorProcTest, IOProcClassEnumMember) {
  const std::string content = R"(
       enum MyEnum {
         A = 3,
         B = 5,
       };

       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         MyEnum e = A;

         #pragma hls_top
         void Run() {
          out.write(3*in.read() + e);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(15 + 3, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 1);

  XLS_ASSERT_OK_AND_ASSIGN(xlscc::HLSBlock meta, GetBlockSpec());

  const std::string ref_meta_str = R"(
    channels 	 {
      name: "in"
      is_input: true
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    channels {
      name: "out"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 64
    }
    name: "Block"
  )";

  xlscc::HLSBlock ref_meta;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(ref_meta_str, &ref_meta));

  std::string diff;
  google::protobuf::util::MessageDifferencer differencer;
  differencer.ReportDifferencesToString(&diff);
  ASSERT_TRUE(differencer.Compare(meta, ref_meta)) << diff;
}

TEST_P(TranslatorProcTest, IOProcClassMemberSetConstruct) {
  const std::string content = R"(
      struct State {
        int val;
      };

      class Block {
      public:
        __xls_channel<int, __xls_channel_dir_In> in;
        __xls_channel<int, __xls_channel_dir_Out> out;

        State state;

        int Calculate() { return 11; }

        #pragma hls_top
        void Run() {
          state = State();
          auto x = in.read();
          int tmp = Calculate();
          out.write(tmp + x);
        }
      };
)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(11 + 5, 32))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 1);

  XLS_ASSERT_OK_AND_ASSIGN(xlscc::HLSBlock meta, GetBlockSpec());

  const std::string ref_meta_str = R"(
    channels 	 {
      name: "in"
      is_input: true
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    channels {
      name: "out"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    name: "Block"
  )";

  xlscc::HLSBlock ref_meta;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(ref_meta_str, &ref_meta));

  std::string diff;
  google::protobuf::util::MessageDifferencer differencer;
  differencer.ReportDifferencesToString(&diff);
  ASSERT_TRUE(differencer.Compare(meta, ref_meta)) << diff;
}

TEST_P(TranslatorProcTest, IOProcClassMemberSetConstruct2) {
  const std::string content = R"(
    struct Foo {
      int x;
    };
    struct Bar {
      __xls_channel<int, __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;

      Foo y;

      int Calculate() {
        return 10;
      }

      void Run() {
        y = Foo();
        y.x += Calculate();
      }
    };
    #pragma hls_top
    void my_package(__xls_channel<int, __xls_channel_dir_In>& in,
         __xls_channel<int, __xls_channel_dir_Out>& out) {
      Bar foo = {.in = in, .out = out};
      foo.y.x = in.read();
      foo.Run();
      out.write(foo.y.x);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(0 * 80 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 1);
  }
}

TEST_P(TranslatorProcTest, IOProcClassLValueInit) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;
         __xls_channel<long, __xls_channel_dir_Out>& out2 = out;

         #pragma hls_top
         void Run() {
          out2.write(3*in.read());
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(10, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(15, 64)),
                    xls::Value(xls::SBits(21, 64)),
                    xls::Value(xls::SBits(30, 64))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 3);

  XLS_ASSERT_OK_AND_ASSIGN(xlscc::HLSBlock meta, GetBlockSpec());

  const std::string ref_meta_str = R"(
    channels 	 {
      name: "in"
      is_input: true
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    channels {
      name: "out"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 64
    }
    name: "Block"
  )";

  xlscc::HLSBlock ref_meta;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(ref_meta_str, &ref_meta));

  std::string diff;
  google::protobuf::util::MessageDifferencer differencer;
  differencer.ReportDifferencesToString(&diff);
  ASSERT_TRUE(differencer.Compare(meta, ref_meta)) << diff;
}

TEST_P(TranslatorProcTest, IOProcClassHierarchicalLValue) {
  const std::string content = R"(
    struct LeafBlock {
      __xls_channel<int, __xls_channel_dir_Out> leaf_out1;
      __xls_channel<int, __xls_channel_dir_Out> leaf_out2;

      void Run() {
        leaf_out1.write(1);
        leaf_out2.write(1);
      }
    };

    struct HierBlock {
      __xls_channel<int, __xls_channel_dir_Out> out1;
      __xls_channel<int, __xls_channel_dir_Out> out2;

      LeafBlock x = {
        .leaf_out1 = out1,
        .leaf_out2 = out2,
      };

      #pragma hls_top
      void Run() {
        x.Run();
      }
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out1"] = {xls::Value(xls::SBits(1, 32))};
  outputs["out2"] = {xls::Value(xls::SBits(1, 32))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 1, /*max_ticks=*/100,
           /*top_level_init_interval=*/0,
           /*top_class_name=*/"");

  XLS_ASSERT_OK_AND_ASSIGN(xlscc::HLSBlock meta, GetBlockSpec());

  // TODO: LeafBlock should be in metadata
  const std::string ref_meta_str = R"(
    channels {
      name: "out1"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    channels {
      name: "out2"
      is_input: false
      type: CHANNEL_TYPE_FIFO
      width_in_bits: 32
    }
    name: "HierBlock"
  )";

  xlscc::HLSBlock ref_meta;
  ASSERT_TRUE(google::protobuf::TextFormat::ParseFromString(ref_meta_str, &ref_meta));

  std::string diff;
  google::protobuf::util::MessageDifferencer differencer;
  differencer.ReportDifferencesToString(&diff);
  ASSERT_TRUE(differencer.Compare(meta, ref_meta)) << diff;
}

TEST_P(TranslatorProcTest, ForPipelinedWithChannelTernary) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& dir_in,
             __xls_channel<int>& in1,
             __xls_channel<int>& in2,
             __xls_channel<int>& out) {
      const int dir = dir_in.read();

      __xls_channel<int>& in = dir ? in1 : in2;

      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += in.read();
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("dir_in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(1, 32))};
    inputs["in1"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};
    inputs["in2"] = {};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(0, 32))};
    inputs["in1"] = {};
    inputs["in2"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedWithChannelTernaryNested) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& dir_in,
             __xls_channel<int>& in1,
             __xls_channel<int>& in2,
             __xls_channel<int>& in3,
             __xls_channel<int>& out) {
      const int dir = dir_in.read();

      __xls_channel<int>& in =
        (dir == 0) ? in1 : ((dir == 1) ? in2 : in3);

      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += in.read();
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("dir_in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in3 = block_spec.add_channels();
    ch_in3->set_name("in3");
    ch_in3->set_is_input(true);
    ch_in3->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(0, 32))};
    inputs["in1"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};
    inputs["in2"] = {};
    inputs["in3"] = {};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(1, 32))};
    inputs["in1"] = {};
    inputs["in2"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};
    inputs["in3"] = {};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(2, 32))};
    inputs["in1"] = {};
    inputs["in2"] = {};
    inputs["in3"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedWithChannelTernaryMultiple) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& dirA_in,
             __xls_channel<int>& dirB_in,
             __xls_channel<int>& in1,
             __xls_channel<int>& in2,
             __xls_channel<int>& out) {
      const int dirA = dirA_in.read();
      const int dirB = dirB_in.read();

      __xls_channel<int>& inA = dirA ? in1 : in2;
      __xls_channel<int>& inB = dirB ? in2 : in1;

      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += inA.read();
        a -= inB.read();
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dirA_in = block_spec.add_channels();
    dirA_in->set_name("dirA_in");
    dirA_in->set_is_input(true);
    dirA_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* dirB_in = block_spec.add_channels();
    dirB_in->set_name("dirB_in");
    dirB_in->set_is_input(true);
    dirB_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dirA_in"] = {xls::Value(xls::SBits(1, 32))};
    inputs["dirB_in"] = {xls::Value(xls::SBits(1, 32))};
    inputs["in1"] = {
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(10, 32)),
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32))};
    inputs["in2"] = {
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(2, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(10 * 2 - 2 * 4, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dirA_in"] = {xls::Value(xls::SBits(0, 32))};
    inputs["dirB_in"] = {xls::Value(xls::SBits(0, 32))};
    inputs["in1"] = {
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(10, 32)),
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32))};
    inputs["in2"] = {
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(20, 32)),
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(20 * 4 - 10 * 2, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForPipelinedWithChannelInStructTernary) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    struct ChannelContainer {
      __xls_channel<int>& in;
    };

    #pragma hls_top
    void foo(__xls_channel<int>& dir_in,
             __xls_channel<int>& in1,
             __xls_channel<int>& in2,
             __xls_channel<int>& out) {
      const int dir = dir_in.read();

      ChannelContainer container = {.in = dir ? in1 : in2};

      int a = 0;

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += container.in.read();
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("dir_in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(1, 32))};
    inputs["in1"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};
    inputs["in2"] = {};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["dir_in"] = {xls::Value(xls::SBits(0, 32))};
    inputs["in1"] = {};
    inputs["in2"] = {
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4 + 6 + 5 + 5, 32))};

    ProcTest(content, block_spec, inputs, outputs, /* min_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, DebugAssert) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int r = in.read();
          if(r != 3) {
            __xlscc_assert("hello", r > 5, "this one");
          }
          out.write(r);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 1);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/1,
             /*max_ticks=*/100,
             /*top_level_init_interval=*/0,
             /*top_class_name=*/"",
             /*expected_tick_status=*/absl::AbortedError("hello"));
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(9, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(9, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 1);
  }
}

TEST_P(TranslatorProcTest, DebugAssertInSubroutine) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         void Subroutine(int r) {
           __xlscc_assert("hello", r > 5);
         }

         #pragma hls_top
         void Run() {
          int r = in.read();
          if(r != 3) {
            Subroutine(r);
          }
          out.write(r);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 1);
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/1,
             /*max_ticks=*/100,
             /*top_level_init_interval=*/0,
             /*top_class_name=*/"",
             /*expected_tick_status=*/absl::AbortedError("hello"));
  }
  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(9, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(9, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 1);
  }
}

TEST_P(TranslatorProcTest, DebugTrace) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int r = in.read();
          if(r != 3) {
            __xlscc_trace("Value is {:d}", r);
          }
          out.write(r);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 1,
             /*max_ticks=*/100,
             /*top_level_init_interval=*/0,
             /*top_class_name=*/"",
             /*expected_tick_status=*/absl::OkStatus(),
             /*expected_events_by_proc_name=*/
             {{"Block_proc", xls::InterpreterEvents()}});
  }
  {
    xls::InterpreterEvents expected_events;
    expected_events.AddTraceStatementMessage(/*verbosity=*/0, "Value is 9");

    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(9, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(9, 32))};
    ProcTest(
        content, /*block_spec=*/std::nullopt, inputs, outputs,
        /*min_ticks = */ 1,
        /*max_ticks=*/100,
        /*top_level_init_interval=*/0,
        /*top_class_name=*/"",
        /*expected_tick_status=*/absl::OkStatus(),
        /*expected_events_by_proc_name=*/{{"Block_proc", expected_events}});
  }
}

TEST_P(TranslatorProcTest, DebugTraceInPipelinedLoop) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int r = in.read();
          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<=r;++i) {
            if(i != 3) {
              __xlscc_trace("Value is {:d}", i);
            }
          }
          out.write(r);
         }
      };)";

  {
    xls::InterpreterEvents expected_events;
    expected_events.AddTraceStatementMessage(/*verbosity=*/0, "Value is 0");
    expected_events.AddTraceStatementMessage(/*verbosity=*/0, "Value is 1");
    expected_events.AddTraceStatementMessage(/*verbosity=*/0, "Value is 2");
    expected_events.AddTraceStatementMessage(/*verbosity=*/0, "Value is 4");

    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(4, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(4, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 1,
             /*max_ticks=*/100,
             /*top_level_init_interval=*/0,
             /*top_class_name=*/"",
             /*expected_tick_status=*/absl::OkStatus(),
             /*expected_events_by_proc_name=*/
             {{"Block_proc", expected_events}});
  }
}

TEST_P(TranslatorProcTest, NonblockingRead) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
            int value = 0;
            if(!in.nb_read(value)) {
              value = 100;
            }
            out.write(value);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                      xls::Value(xls::SBits(100, 32)),
                      xls::Value(xls::SBits(100, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 2, /*max_ticks=*/10);
  }
}

TEST_P(TranslatorProcTest, NonblockingReadInSubroutine) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         int ReadInSubroutine(__xls_channel<int, __xls_channel_dir_In>& in) {
          int value = 0;
          if(!in.nb_read(value)) {
            value = 100;
          }
          return value;
         }

         #pragma hls_top
         void Run() {
           const int v = ReadInSubroutine(in);
           out.write(v);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                      xls::Value(xls::SBits(100, 32)),
                      xls::Value(xls::SBits(100, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks = */ 2, /*max_ticks=*/10);
  }
}

TEST_P(TranslatorProcTest, LocalChannel) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        [[hls_fifo_depth(4)]]
        static __xls_channel<int> internal;

        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }

  absl::StatusOr<const xls::Channel*> internal_channel =
      package_->GetChannel("__internal_foo_internal");
  XLS_ASSERT_OK(internal_channel.status());
  const xls::Channel* channel = internal_channel.value();
  ASSERT_EQ(channel->kind(), xls::ChannelKind::kStreaming);
  const xls::StreamingChannel* streaming_channel =
      absl::down_cast<const xls::StreamingChannel*>(channel);
  const std::optional<xls::ChannelConfig>& channel_config =
      streaming_channel->channel_config();
  ASSERT_TRUE(channel_config.has_value());
  ASSERT_TRUE(channel_config.value().fifo_config().has_value());
  const xls::FifoConfig& fifo_config = channel_config->fifo_config().value();
  EXPECT_EQ(fifo_config.depth(), 4);
}

TEST_P(TranslatorProcTest, LocalChannelUsedInSubroutine) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      int Subroutine(__xls_channel<int>& ch, int x) {
        int xr = ch.read();
        return xr;
      }

      #pragma hls_top
      void foo() {
        static __xls_channel<int> internal;
        const int x = in.read();
        internal.write(x*2);
        const int xr = Subroutine(internal, x);
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInSubroutine) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      int Subroutine(int x) {
        static __xls_channel<int> internal;
        internal.write(x*2);
        int xr = internal.read();
        return xr;
      }

      #pragma hls_top
      void foo() {
        const int x = in.read();
        const int xr = Subroutine(x);
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelPipelinedLoop) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        static __xls_channel<int> internal;

        #pragma hls_pipeline_init_interval 1
        for(int i=0;i<1;++i) {
          const int x = in.read();
          internal.write(x*2);
        }

        #pragma hls_pipeline_init_interval 1
        for(int i=0;i<1;++i) {
          const int xr = internal.read();
          out.write(xr);
        }
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelPipelinedLoopDeclaredInSubroutine) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      int Subroutine(int x) {
        static __xls_channel<int> internal;

        #pragma hls_pipeline_init_interval 1
        for(int i=0;i<1;++i) {
          internal.write(x*2);
        }

        int xr = 0;

        #pragma hls_pipeline_init_interval 1
        for(int i=0;i<1;++i) {
          xr = internal.read();
        }

        return xr;
      }

      #pragma hls_top
      void foo() {
        const int x = in.read();
        const int xr = Subroutine(x);
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelPipelinedLoopUsedInSubroutine) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      int Subroutine(__xls_channel<int>& ch, int x) {
        #pragma hls_pipeline_init_interval 1
        for(int i=0;i<1;++i) {
          ch.write(x*2);
        }

        int xr = 0;

        #pragma hls_pipeline_init_interval 1
        for(int i=0;i<1;++i) {
          xr = ch.read();
        }

        return xr;
      }

      #pragma hls_top
      void foo() {
        static __xls_channel<int> internal;

        const int x = in.read();
        const int xr = Subroutine(internal, x);
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelSubBlock) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      void Ping(__xls_channel<int>& internal) {
        const int x = in.read();
        internal.write(x*2);
      }

      void Pong(__xls_channel<int>& internal) {
        const int xr = internal.read();
        out.write(xr);
      }

      #pragma hls_top
      void top_f() {
        static __xls_channel<int> internal_in_top;
        Ping(internal_in_top);
        Pong(internal_in_top);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelSubBlockNonStatic) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      void Ping(__xls_channel<int>& internal) {
        const int x = in.read();
        internal.write(x*2);
      }

      void Pong(__xls_channel<int>& internal) {
        const int xr = internal.read();
        out.write(xr);
      }

      #pragma hls_top
      void top_f() {
        __xls_channel<int> internal_in_top;
        Ping(internal_in_top);
        Pong(internal_in_top);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(
      ret.status(),
      absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                             testing::HasSubstr("declaration uninitialized")));
}

TEST_P(TranslatorProcTest, LocalChannelPassUpAndDown) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      __xls_channel<int>& SubroutineWrite(int x) {
        static __xls_channel<int> internal;
        internal.write(x*2);
        return internal;
      }

      int SubroutineRead(__xls_channel<int>& ch) {
        return ch.read();
      }

      #pragma hls_top
      void foo() {
        const int x = in.read();

        __xls_channel<int>& internal = SubroutineWrite(x);
        const int xr = SubroutineRead(internal);

        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInTopClassUnspecified) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;
      __xls_channel<int> internal;

      #pragma hls_top
      void foo() {
        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("unspecified")));
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInTopClass) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      __xls_channel<int, __xls_channel_dir_InOut> internal;

      #pragma hls_top
      void foo() {
        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(
      ret.status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("Internal (InOut) channels")));
}

TEST_P(TranslatorProcTest, ChannelDeclaredInClassInitialized) {
  const std::string content = R"(
    class Impl {
    private:

      __xls_channel<int> internal;

      __xls_channel<int, __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;

    public:
      Impl(__xls_channel<int> internal,
           __xls_channel<int, __xls_channel_dir_In>& in,
           __xls_channel<int, __xls_channel_dir_Out>& out) :
        internal(internal), in(in), out(out) {
      }

      void Run() {
        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };

    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        static __xls_channel<int> internal;

        Impl impl(internal, in, out);

        impl.Run();
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInClassUninitialized) {
  const std::string content = R"(
    class Impl {
    private:
      __xls_channel<int, __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;

      __xls_channel<int> internal;

    public:
      Impl(__xls_channel<int, __xls_channel_dir_In>& in,
           __xls_channel<int, __xls_channel_dir_Out>& out) :
        in(in), out(out) {
      }

      void Run() {
        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };

    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        static Impl impl(in, out);

        impl.Run();
      }
    };
  )";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("marked as InOut")));
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInClass) {
  const std::string content = R"(
    class Impl {
    private:
      __xls_channel<int, __xls_channel_dir_InOut> internal;

      __xls_channel<int, __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;
    public:
      Impl(__xls_channel<int, __xls_channel_dir_In>& in,
           __xls_channel<int, __xls_channel_dir_Out>& out) :
        in(in), out(out) {
      }

      void Run() {
        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };

    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        static Impl impl(in, out);

        impl.Run();
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInClassNonStatic) {
  const std::string content = R"(
    class Impl {
    private:
      __xls_channel<int, __xls_channel_dir_InOut> internal;

      __xls_channel<int, __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;
    public:
      Impl(__xls_channel<int, __xls_channel_dir_In>& in,
           __xls_channel<int, __xls_channel_dir_Out>& out) :
        in(in), out(out) {
      }

      void Run() {
        const int x = in.read();
        internal.write(x*2);

        const int xr = internal.read();
        out.write(xr);
      }
    };

    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        Impl impl(in, out);

        impl.Run();
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelAddCondition) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      void Ping(__xls_channel<int>& internal, int x) {
        internal.write(x*2);
      }

      #pragma hls_top
      void Run() {
        static __xls_channel<int> internal_in_top;

        const int x = in.read();

        if(x > 50) {
          Ping(internal_in_top, x);
        }

        int xr = 0;
        if(!internal_in_top.nb_read(xr)) {
          xr = 100;
        }

        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32)),
                      xls::Value(xls::SBits(100, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelAddCondition2) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      void Ping(__xls_channel<int>& internal, int x) {
        internal.write(x*2);
      }

      #pragma hls_top
      void Run() {
        static __xls_channel<int> internal_in_top;

        const int x = in.read();

        if(x > 50) {
          Ping(internal_in_top, x);
        }

        int xr = 0;
        if(!internal_in_top.nb_read(xr)) {
          xr = 100;
        }

        out.write(xr);
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32)),
                      xls::Value(xls::SBits(100, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, LocalChannelDeclaredInClassNonStaticAddCondition) {
  const std::string content = R"(
    class Impl {
    private:
      __xls_channel<int, __xls_channel_dir_InOut> internal;

      __xls_channel<int, __xls_channel_dir_Out>& out;
    public:
      Impl(__xls_channel<int, __xls_channel_dir_Out>& out) :
        out(out) {
      }

      void Ping(int x) {
        internal.write(x*2);
      }

      void Pong() {
        int xr = 0;
        if(!internal.nb_read(xr)) {
          xr = 100;
        }
        out.write(xr);
      }
    };

    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      #pragma hls_top
      void foo() {
        static Impl impl(out);

        const int x = in.read();
        if(x > 50) {
          impl.Ping(x);
        }
        impl.Pong();
      }
    };
  )";

  // Enforce ordering on internal
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32)),
                  xls::Value(xls::SBits(10, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(110, 32)),
                      xls::Value(xls::SBits(100, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

// Test serialization of loops via min ticks
TEST_P(TranslatorProcTest, PipelinedLoopSerial) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          for(int i=0;i<6;++i) {
            out.write(i);
          }
          for(int i=0;i<6;++i) {
            out.write(10+i);
          }
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(0, 32)),  xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(4, 32)),  xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(11, 32)),
        xls::Value(xls::SBits(12, 32)), xls::Value(xls::SBits(13, 32)),
        xls::Value(xls::SBits(14, 32)), xls::Value(xls::SBits(15, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 11,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_F(TranslatorProcTestWithoutFSMParam, ForPipelinedASAPTrivial) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      [[xlscc::asap]]
      for(long i=1;i<=4;++i) {
        int a = in.read();
        out.write(a + i);
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(80, 32)),
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(80, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(80 + 1, 32)), xls::Value(xls::SBits(80 + 2, 32)),
      xls::Value(xls::SBits(80 + 3, 32)), xls::Value(xls::SBits(80 + 4, 32))};

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));

  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_
          ->GenerateIR_Block(package_.get(), block_spec,
                             /*top_level_init_interval=*/1)
          .status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("IO ops with schedul")));
}

TEST_F(TranslatorProcTestWithoutFSMParam, ForPipelinedASAPOutsideScopeAccess) {
  const std::string content = R"(
    class Block {
    public:
      __xls_channel<int, __xls_channel_dir_Out>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {
        int a = in.read();

        [[xlscc::asap]]
        for(long i=1;i<=4;++i) {
          out.write(a + i);
        }
      }
    };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec,
                                             /*top_level_init_interval=*/1);

  ASSERT_THAT(
      ret.status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("variable in outside scope")));
}

// TODO(seanhaskell): Turn on once b/321114633 is resolved
TEST_P(TranslatorProcTest, DISABLED_PipelinedLoopASAP) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          // Use sync channel to enforce ordering
          static __xls_channel<int, __xls_channel_dir_InOut> sync;

          __xlscc_asap();
          for(int i=0;i<6;++i) {
            out.write(i);
            sync.write(0);
          }
          __xlscc_asap();
          for(int i=0;i<6;++i) {
            (void)sync.read();
            out.write(10+i);
          }
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec,
                                             /*top_level_init_interval=*/1);

  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr("loops with scheduling options")));
}
TEST_P(TranslatorProcTest, PipelinedLoopASAPDataDependency) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          // Use sync channel to enforce ordering
          static __xls_channel<int, __xls_channel_dir_InOut> sync;

          int value = 0;

          [[xlscc::asap]]
          for(int i=0;i<6;++i) {
            out.write(value++);
            sync.write(0);
          }

          [[xlscc::asap]]
          for(int i=0;i<6;++i) {
            (void)sync.read();
            out.write(10+value+i);
          }
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec,
                                             /*top_level_init_interval=*/1);

  if (generate_new_fsm_) {
    ASSERT_THAT(ret.status(), absl_testing::StatusIs(
                                  absl::StatusCode::kUnimplemented,
                                  testing::HasSubstr("scheduling options")));
  } else {
    ASSERT_THAT(ret.status(),
                absl_testing::StatusIs(
                    absl::StatusCode::kUnimplemented,
                    testing::HasSubstr("variable in outside scope")));
  }
}

// TODO(seanhaskell): Turn on once b/321114633 is resolved
TEST_P(TranslatorProcTest, DISABLED_PipelinedLoopASAPDataDependencyMethod) {
  const std::string content = R"(
       class Block {
        int value = 0;

        public:
         __xls_channel<int, __xls_channel_dir_Out> out;

        void write_it(int off)const {
          out.write(value + off);
        }

         #pragma hls_top
         void Run() {
          // Use sync channel to enforce ordering
          static __xls_channel<int, __xls_channel_dir_InOut> sync;

          #pragma hls_pipeline_init_interval 1
          __xlscc_asap();for(int i=0;i<6;++i) {
            write_it(i);
            sync.write(0);
          }

          #pragma hls_pipeline_init_interval 1
          __xlscc_asap();for(int i=0;i<6;++i) {
            (void)sync.read();
            out.write(10+value+i);
          }
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec,
                                             /*top_level_init_interval=*/1);

  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr("loops with scheduling options")));
}

TEST_P(TranslatorProcTest, PipelinedLoopSerialDataDependency) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = 0;

          for(int i=0;i<6;++i) {
            out.write(value++);
          }

          for(int i=0;i<6;++i) {
            out.write(10+value+i);
          }
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(0, 32)),  xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(4, 32)),  xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(16, 32)), xls::Value(xls::SBits(17, 32)),
        xls::Value(xls::SBits(18, 32)), xls::Value(xls::SBits(19, 32)),
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(21, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 11,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, PipelinedLoopConditionFalse) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = in.read();

          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<0;++i) {
            out.write(55);
          }

          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<6;++i) {
            out.write(value++);
          }
        }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(11 + 0, 32)), xls::Value(xls::SBits(11 + 1, 32)),
        xls::Value(xls::SBits(11 + 2, 32)), xls::Value(xls::SBits(11 + 3, 32)),
        xls::Value(xls::SBits(11 + 4, 32)), xls::Value(xls::SBits(11 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, PipelinedLoopConditional) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = in.read();

          if(0) {
            #pragma hls_pipeline_init_interval 1
            for(int i=0;i<0;++i) {
              out.write(55);
            }
          }

          if(1) {
            #pragma hls_pipeline_init_interval 1
            for(int i=0;i<6;++i) {
              out.write(value++);
            }
          }
        }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(11 + 0, 32)), xls::Value(xls::SBits(11 + 1, 32)),
        xls::Value(xls::SBits(11 + 2, 32)), xls::Value(xls::SBits(11 + 3, 32)),
        xls::Value(xls::SBits(11 + 4, 32)), xls::Value(xls::SBits(11 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, PipelinedLoopConditional2) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = in.read();

          if(0) {
            #pragma hls_pipeline_init_interval 1
            for(int i=0;i<1;++i) {
              ++value;
            }
          }

          if(1) {
            #pragma hls_pipeline_init_interval 1
            for(int i=0;i<6;++i) {
              out.write(value++);
            }
          }
        }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(11 + 0, 32)), xls::Value(xls::SBits(11 + 1, 32)),
        xls::Value(xls::SBits(11 + 2, 32)), xls::Value(xls::SBits(11 + 3, 32)),
        xls::Value(xls::SBits(11 + 4, 32)), xls::Value(xls::SBits(11 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, PipelinedLoopConditional3) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static bool done = false;
          static int st = 0;

          if(!done) {
            #pragma hls_pipeline_init_interval 1
            for(int i=0;i<4;++i) {
              ++st;
              done = true;
            }
          }
          out.write(st);
          st += 3;
        }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    if (generate_new_fsm_) {
      // Correct values
      outputs["out"] = {xls::Value(xls::SBits(4, 32)),
                        xls::Value(xls::SBits(7, 32))};
    } else {
      // Incorrect values with old FSM
      outputs["out"] = {xls::Value(xls::SBits(1, 32)),
                        xls::Value(xls::SBits(4, 32))};
    }
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, PipelinedLoopSerialAfterASAP) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = 0;

          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<6;++i) {
            out.write(10+value+i);
          }

          #pragma hls_pipeline_init_interval 1
          [[xlscc::asap]] for(int i=0;i<6;++i) {
            out.write(500);
          }
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  testing::HasSubstr("IO ops with scheduling options")));
}

TEST_F(TranslatorProcTestWithoutFSMParam, OpDuplicationAcrossIO) {
  const std::string content = R"(
    class Block {
    public:
      __xls_channel<int, __xls_channel_dir_In>& in1;
      __xls_channel<int, __xls_channel_dir_In>& in2;
      __xls_channel<int, __xls_channel_dir_Out>& out1;
      __xls_channel<int, __xls_channel_dir_Out>& out2;

#pragma hls_top
      void foo() {
        int x = in1.read();

        x *= 3;

        int y = in2.read();

        x += y;

        out1.write(x);
        out2.write(x);
      }
    };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(), absl_testing::IsOk());

  // Run inliner to expose the duplication
  // But don't run other passes that might eliminate it (cse etc)
  {
    // Don't do cse so that the duplication shows
    // bdd_cse pass wants a delay estimator
    std::unique_ptr<xls::OptimizationCompoundPass> pipeline =
        xls::GetOptimizationPipelineGenerator()
            .GeneratePipeline("inlining dce")
            .value();
    xls::OptimizationPassOptions options =
        xls::OptimizationPassOptions().WithOptLevel(3);
    xls::PassResults results;
    xls::OptimizationContext context;

    XLS_ASSERT_OK(
        pipeline->Run(package_.get(), options, &results, context).status());
  }

  int64_t multiply_op_count = 0;
  XLS_ASSERT_OK_AND_ASSIGN(xls::Proc * proc, package_->GetProc("Block_proc"));
  for (xls::Node* node : proc->nodes()) {
    if (node->op() == xls::Op::kSMul || node->op() == xls::Op::kUMul ||
        node->op() == xls::Op::kSMulp || node->op() == xls::Op::kUMulp) {
      ++multiply_op_count;
    }
  }

  // TODO(seanhaskell): Should be =1 when continuations are finished.
  EXPECT_GT(multiply_op_count, 1);
}

TEST_P(TranslatorProcTest, ForPipelinedWithDirectIn) {
  const std::string content = R"(
    #pragma hls_top
    void foo(const long& dir,
              __xls_channel<int>& in,
              __xls_channel<int>& out) {

      const int ctrl = in.read();

      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<3;++i) {
        out.write(ctrl*i + dir);
      }
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(100, 64))};
  inputs["in"] = {xls::Value(xls::SBits(5, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(100 + 0 * 5, 32)),
                      xls::Value(xls::SBits(100 + 1 * 5, 32)),
                      xls::Value(xls::SBits(100 + 2 * 5, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }

  ExpectStateBitsForProc("foo", 1 + 32);
}

// Different variables names i and j as the same name may or may not get merged
// by NamedDecl* (making the test harder to follow)
TEST_P(TranslatorProcTest, ForPipelinedSerialShared) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        a+=i;
      }
      #pragma hls_pipeline_init_interval 1
      for(short j=3;j<=4;++j) {
        a-=j;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 1 + 2 + 3 + 4 - 3 - 4, 32)),
                      xls::Value(xls::SBits(100 + 1 + 2 + 3 + 4 - 3 - 4, 32)),
                      xls::Value(xls::SBits(20 + 1 + 2 + 3 + 4 - 3 - 4, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ generate_new_fsm_ ? 1 : 6 * 3);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 16 + 1 + 16 + 32);
}

TEST_P(TranslatorProcTest, ForPipelinedNestedShared) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        #pragma hls_pipeline_init_interval 1
        for(short j=1;j<=2;++j) {
          a+=j;
        }
        --a;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + (1 + 2) * 4 - 4, 32)),
                      xls::Value(xls::SBits(100 + (1 + 2) * 4 - 4, 32)),
                      xls::Value(xls::SBits(20 + (1 + 2) * 4 - 4, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ 8);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 16 + 1 + 16);
}

TEST_P(TranslatorProcTest, ForPipelinedStaticShared) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      static int st = 10;
      st += in.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        #pragma hls_pipeline_init_interval 1
        for(short j=1;j<=2;++j) {
          st+=j;
        }
        --st;
      }
      #pragma hls_pipeline_init_interval 1
      for(short k=1;k<=2;++k) {
        st+=k;
      }

      out.write(st);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    int64_t accum = 10;

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    accum += 80;
    accum += (1 + 2) * 4 - 4;
    accum += 1 + 2;
    outputs["out"].push_back(xls::Value(xls::SBits(accum, 32)));

    accum += 100;
    accum += (1 + 2) * 4 - 4;
    accum += 1 + 2;
    outputs["out"].push_back(xls::Value(xls::SBits(accum, 32)));

    accum += 20;
    accum += (1 + 2) * 4 - 4;
    accum += 1 + 2;
    outputs["out"].push_back(xls::Value(xls::SBits(accum, 32)));

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ 8);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 16 + 1 + 16 + 1 + 16);
}

TEST_P(TranslatorProcTest_OldFSMOnly, ForPipelinedStaticSharedInBody) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(short i=1;i<=4;++i) {
        static int st = 10;
        #pragma hls_pipeline_init_interval 1
        for(short j=1;j<=2;++j) {
          st += j;
        }
        a += st;
      }

      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(20, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 13 + 16 + 19 + 22, 32)),
                      xls::Value(xls::SBits(100 + 25 + 28 + 31 + 34, 32)),
                      xls::Value(xls::SBits(20 + 37 + 40 + 43 + 46, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ 8);
  }

  ExpectStateBitsForProc("foo", 32 + 1 + 16 + 32 + 1 + 16);
}

TEST_F(TranslatorProcTestWithoutFSMParam, MergedStatesIOFeedThrough) {
  const std::string content = R"(
  class Block {
     public:
      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;

      #pragma hls_top
      void foo() {
        int a = in.read();
        int b = 100;
        #pragma hls_pipeline_init_interval 1
        for(long i=1;i<=3;++i) {
          out.write(a);
          b = a;
        }
        out.write(b);
      }
    };)";

  merge_states_ = true;
  split_states_on_channel_ops_ = true;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(11, 32)),
                  xls::Value(xls::SBits(33, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(11, 32)), xls::Value(xls::SBits(11, 32)),
        xls::Value(xls::SBits(11, 32)), xls::Value(xls::SBits(11, 32)),
        xls::Value(xls::SBits(33, 32)), xls::Value(xls::SBits(33, 32)),
        xls::Value(xls::SBits(33, 32)), xls::Value(xls::SBits(33, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, DirectInStoredInStatic) {
  const std::string content = R"(
    #pragma hls_top
    void foo(const int& dir,
              __xls_channel<int>& out) {
     static int x = dir;

      __xlscc_trace("foo() A: x {:d}", x);
      out.write(x*2);

      out.write(x*2 + 1);
      __xlscc_trace("foo() B: x {:d}", x);

      ++x;
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(22, 32)), xls::Value(xls::SBits(23, 32)),
        xls::Value(xls::SBits(24, 32)), xls::Value(xls::SBits(25, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ReadInStoredInStatic) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& dir,
              __xls_channel<int>& out) {
     static int x = dir.read();

      __xlscc_trace("foo() A: x {:d}", x);
      out.write(x*2);

      out.write(x*2 + 1);
      __xlscc_trace("foo() B: x {:d}", x);

      ++x;
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(22, 32)), xls::Value(xls::SBits(23, 32)),
        xls::Value(xls::SBits(24, 32)), xls::Value(xls::SBits(25, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ReadInStoredInStaticBetweenStates) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& dir,
              __xls_channel<int>& out) {
      static int x = 1;

      __xlscc_trace("foo() A: x {:d}", x);
      out.write(x*2);

      static int y = dir.read();

      out.write(x*2 + 1);
      __xlscc_trace("foo() B: x {:d}", x);

      x *= y;
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* dir_in = block_spec.add_channels();
    dir_in->set_name("dir");
    dir_in->set_is_input(true);
    dir_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out2 = block_spec.add_channels();
    ch_out2->set_name("out");
    ch_out2->set_is_input(false);
    ch_out2->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["dir"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(22, 32)), xls::Value(xls::SBits(23, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlock) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(b * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_a(in, xfer);
      block_b(out, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 1) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlock2) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(b * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(out, xfer);
      block_a(in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 1) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlock3) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<2;++i) {
        int a = in.read();
        xfer.write(a + 1 + i);
      }
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<2;++i) {
        int b = xfer.read();
        out.write(b * 10);
      }
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(out, xfer);
      block_a(in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(10, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 2) * 10, 32)),
                      xls::Value(xls::SBits((20 + 1) * 10, 32)),
                      xls::Value(xls::SBits((10 + 2) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlockSharedFunc) {
  const std::string content = R"(
    int shared(int x) {
      return x;
    }

    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(shared(a) + 1);
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(shared(b) * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_a(in, xfer);
      block_b(out, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 1) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);

    int64_t found = 0;
    for (const std::unique_ptr<xls::Function>& func : package_->functions()) {
      if (absl::StrContains(func->name(), "shared")) {
        ++found;
      }
    }
    EXPECT_EQ(found, 1) << " instances of shared function";
  }
}

TEST_P(TranslatorProcTest, MultiBlockSubSub) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a_sub(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      block_a_sub(in, xfer);
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(b * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_a(in, xfer);
      block_b(out, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 1) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlockDirectIn) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_b(const int& swreg,
                 __xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      (void)b;
      out.write(swreg + b * 10);
    }

    #pragma hls_top
    void foo(const int& swreg,
             __xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(swreg, out, xfer);
      block_a(in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* swreg_in = block_spec.add_channels();
    swreg_in->set_name("swreg");
    swreg_in->set_is_input(true);
    swreg_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};
    inputs["swreg"] = {xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(5 + (80 + 1) * 10, 32)),
                      xls::Value(xls::SBits(5 + (100 + 1) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlockDirectInWithStatic) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_b(const int& swreg,
                 __xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      static int c = 10;
      out.write(swreg + c + b * 10);
      c += 2;
    }

    #pragma hls_top
    void foo(const int& swreg,
             __xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(swreg, out, xfer);
      block_a(in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* swreg_in = block_spec.add_channels();
    swreg_in->set_name("swreg");
    swreg_in->set_is_input(true);
    swreg_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};
    inputs["swreg"] = {xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(5 + 10 + (80 + 1) * 10, 32)),
                      xls::Value(xls::SBits(5 + 12 + (100 + 1) * 10, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlockDirectInNonConst) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_b(int& swreg,
                 __xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      (void)b;
      out.write(swreg + b * 10);
    }

    #pragma hls_top
    void foo(int& swreg,
             __xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(swreg, out, xfer);
      block_a(in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* swreg_in = block_spec.add_channels();
    swreg_in->set_name("swreg");
    swreg_in->set_is_input(true);
    swreg_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_->GenerateIR_Block(package_.get(), block_spec).status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("non-const parameters")));
}

TEST_P(TranslatorProcTest, MultiBlockAsClass) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

        #pragma hls_design block
        void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                    __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
          int a = in.read();
          xfer.write(a + 1);
        }

        #pragma hls_design block
        void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                    __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
          int b = xfer.read();
          out.write(b * 10);
        }

         #pragma hls_top
         void Run() {
          static __xls_channel<int, __xls_channel_dir_InOut> xfer;
          block_a(in, xfer);
          block_b(out, xfer);
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(), absl_testing::StatusIs(
                                absl::StatusCode::kUnimplemented,
                                testing::HasSubstr("methods not supported")));
}

TEST_P(TranslatorProcTest, MultiBlockMultipleChannelCombos) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(b * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in1,
             __xls_channel<int, __xls_channel_dir_In>& in2,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_a(in1, xfer);
      block_a(in2, xfer);
      block_b(out, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in1");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_in2 = block_spec.add_channels();
    ch_in2->set_name("in2");
    ch_in2->set_is_input(true);
    ch_in2->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_->GenerateIR_Block(package_.get(), block_spec).status(),
      absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                             testing::HasSubstr("only 1 supported")));
}

TEST_P(TranslatorProcTest, MultiBlockIRSim) {
  const std::string content = R"(
    #pragma hls_design block
    [[hls_control_channel_depth(1)]]
    void block_a(const int& swreg,
                 __xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(swreg + a + 1);
    }

    #pragma hls_design block
    [[hls_control_channel_depth(1)]]
    void block_b(const int& swreg,
                 __xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(swreg + b * 10);
    }

    #pragma hls_top
    void foo(int& swreg,
             __xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(swreg, out, xfer);
      block_a(swreg, in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* swreg_in = block_spec.add_channels();
    swreg_in->set_name("swreg");
    swreg_in->set_is_input(true);
    swreg_in->set_type(CHANNEL_TYPE_DIRECT_IN);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                    xls::Value(xls::SBits(100, 32))};

    inputs["swreg"] = {xls::Value(xls::SBits(0, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 1) * 10, 32))};

    BlockTest(content,
              /*top_proc_name=*/"foo_proc",
              /*n_cycles=*/10, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlockReturn) {
  const std::string content = R"(
    #pragma hls_design block
    bool block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a = in.read();
      xfer.write(a + 1);
      return a == 1;
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int b = xfer.read();
      out.write(b * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      (void)block_a(in, xfer);
      block_b(out, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  ASSERT_THAT(
      translator_->GenerateIR_Block(package_.get(), block_spec).status(),
      absl_testing::StatusIs(
          absl::StatusCode::kUnimplemented,
          testing::HasSubstr("Returns from sub-block functions")));
}

TEST_F(TranslatorProcTestWithoutFSMParam, MultiBlockMultiStateSubBlock) {
  const std::string content = R"(
    #pragma hls_design block
    void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a[2];

      a[0] = in.read();
      a[1] = in.read();

      xfer.write(a[0] + 1 + 0);
      xfer.write(a[1] + 1 + 1);
    }

    #pragma hls_design block
    void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                 __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
      int a[2];

      a[0] = xfer.read();
      a[1] = xfer.read();

      out.write(a[0] * 10);
      out.write(a[1] * 10);
    }

    #pragma hls_top
    void foo(__xls_channel<int, __xls_channel_dir_In>& in,
             __xls_channel<int, __xls_channel_dir_Out>& out) {
      static __xls_channel<int, __xls_channel_dir_InOut> xfer;
      block_b(out, xfer);
      block_a(in, xfer);
    }
  )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(10, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 2) * 10, 32)),
                      xls::Value(xls::SBits((20 + 1) * 10, 32)),
                      xls::Value(xls::SBits((10 + 2) * 10, 32))};

    split_states_on_channel_ops_ = true;
    merge_states_ = false;

    BlockTest(content,
              /*top_proc_name=*/"foo_proc",
              /*n_cycles=*/64, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MultiBlockPipelinedLoopSubBlock) {
  const std::string content = R"(
      #pragma hls_design block
      void block_a(__xls_channel<int, __xls_channel_dir_In>& in,
                  __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
        int a[2];

        [[hls_pipeline_init_interval(1)]]
        for(int i=0;i<2;++i) {
          a[i] = in.read();
        }

        [[hls_pipeline_init_interval(1)]]
        for(int i=0;i<2;++i) {
          xfer.write(a[i] + 1 + i);
        }
      }

      #pragma hls_design block
      void block_b(__xls_channel<int, __xls_channel_dir_Out>& out,
                  __xls_channel<int, __xls_channel_dir_InOut>& xfer) {
        int a[2];

        [[hls_pipeline_init_interval(1)]]
        for(int i=0;i<2;++i) {
          a[i] = xfer.read();
        }

        [[hls_pipeline_init_interval(1)]]
        for(int i=0;i<2;++i) {
          out.write(a[i] * 10);
        }
      }

      #pragma hls_top
      void foo(__xls_channel<int, __xls_channel_dir_In>& in,
              __xls_channel<int, __xls_channel_dir_Out>& out) {
        static __xls_channel<int, __xls_channel_dir_InOut> xfer;
        block_b(out, xfer);
        block_a(in, xfer);
      }
    )";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in1 = block_spec.add_channels();
    ch_in1->set_name("in");
    ch_in1->set_is_input(true);
    ch_in1->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(10, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits((80 + 1) * 10, 32)),
                      xls::Value(xls::SBits((100 + 2) * 10, 32)),
                      xls::Value(xls::SBits((20 + 1) * 10, 32)),
                      xls::Value(xls::SBits((10 + 2) * 10, 32))};

    BlockTest(content,
              /*top_proc_name=*/"foo_proc",
              /*n_cycles=*/64, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ChannelFlopKindInIR) {
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {

      out.write(2*in.read());
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);
    ch_in->set_flop_kind(xls::FLOP_KIND_NONE);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  XLS_ASSERT_OK(
      translator_->GenerateIR_Block(package_.get(), block_spec, 1).status());
  EXPECT_THAT(package_->DumpIr(),
              testing::ContainsRegex("chan in[^\\)]+input_flop_kind=none"));
}

TEST_P(TranslatorProcTest, ForFullyUnrolled) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_unroll yes
      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  // 1 iteration on 4 inputs, single state
  int64_t min_ticks = 4, max_ticks = 4;

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(15 + 10, 32)),
                      xls::Value(xls::SBits(40 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ min_ticks,
             /* max_ticks = */ max_ticks);
  }
}

TEST_P(TranslatorProcTest, ForPartiallyUnrolled) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_unroll 2
      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  // 2 iterations on 4 inputs, single state
  int64_t min_ticks = 8, max_ticks = 8;

  if (generate_new_fsm_) {
    // New FSM just inserts one extra activation (barrier) before the loop.
    if (!merge_states_) {
      min_ticks += 4;
      max_ticks += 4;
    }
  } else {
    if (!merge_states_) {
      // 4 inputs/activations: 2 IO states, loop state iterates 2x
      min_ticks = 16;
      max_ticks = 16;
    }
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(15 + 10, 32)),
                      xls::Value(xls::SBits(40 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ min_ticks,
             /* max_ticks = */ max_ticks);
  }
}

TEST_P(TranslatorProcTest, ForPartiallyUnrolledNested) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_unroll 2
      for(long i=1;i<=4;++i) {
        #pragma hls_unroll 2
        for(long j=1;j<=8;++j) {
          a += i;
        }
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 80, 32)),
                      xls::Value(xls::SBits(100 + 80, 32)),
                      xls::Value(xls::SBits(15 + 80, 32)),
                      xls::Value(xls::SBits(40 + 80, 32))};

    ProcTest(content, block_spec, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, ForUnrolledNestedInferred) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_unroll yes
      for(long i=1;i<=4;++i) {
        for(long j=1;j<=8;++j) {
          a += i;
        }
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 80, 32)),
                      xls::Value(xls::SBits(100 + 80, 32)),
                      xls::Value(xls::SBits(15 + 80, 32)),
                      xls::Value(xls::SBits(40 + 80, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ 4,
             /* max_ticks = */ 4);
  }
}

TEST_P(TranslatorProcTest, ForFullyPipelined) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  // 4 iterations on 4 inputs, single state
  int64_t min_ticks = 16, max_ticks = 16;

  if (generate_new_fsm_) {
    if (!merge_states_) {
      // New FSM just inserts one extra activation (barrier) before the loop.
      min_ticks += 4;
      max_ticks += 4;
    }
  } else {
    if (!merge_states_) {
      // 4 inputs/activations: 2 IO states, loop state iterates 4x
      min_ticks = 24;
      max_ticks = 24;
    }
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(15 + 10, 32)),
                      xls::Value(xls::SBits(40 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ min_ticks,
             /* max_ticks = */ max_ticks);
  }
}

TEST_P(TranslatorProcTest, ForFullyPipelinedInferredByDefault) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  // 4 iterations on 4 inputs, single state
  int64_t min_ticks = 16, max_ticks = 16;

  if (generate_new_fsm_) {
    if (!merge_states_) {
      // New FSM just inserts one extra activation (barrier) before the loop.
      min_ticks += 4;
      max_ticks += 4;
    }
  } else {
    if (!merge_states_) {
      // 4 inputs/activations: 2 IO states, loop state iterates 4x
      min_ticks = 24;
      max_ticks = 24;
    }
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(15 + 10, 32)),
                      xls::Value(xls::SBits(40 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ min_ticks,
             /* max_ticks = */ max_ticks,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, ForFullyPipelinedNoDefault) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      for(long i=1;i<=4;++i) {
        a += i;
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  auto ret = translator_->GenerateIR_Block(package_.get(), block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     testing::HasSubstr("missing")));
}

TEST_P(TranslatorProcTest, ForFullyPipelinedInferredInner) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      int a = in.read();

      #pragma hls_pipeline_init_interval 1
      for(long i=0;i<=1;++i) {
        for(long j=1;j<=2;++j) {
          a += i*2 + j;
        }
      }
      out.write(a);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  // 4 iterations on 4 inputs, single state
  int64_t min_ticks = 16, max_ticks = 16;

  if (generate_new_fsm_) {
    if (!merge_states_) {
      // Account for barrier before the outer loop
      min_ticks += 4;
      max_ticks += 4;

      // Account for barrier before the inner loop
      min_ticks += 4 * 2;
      max_ticks += 4 * 2;
    }
  } else {
    if (!merge_states_) {
      // 4 inputs/activations: 2 IO states, loop state iterates 4x
      min_ticks = 24;
      max_ticks = 24;
    }
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(80, 32)), xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(40, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 10, 32)),
                      xls::Value(xls::SBits(15 + 10, 32)),
                      xls::Value(xls::SBits(40 + 10, 32))};

    ProcTest(content, block_spec, inputs, outputs,
             /* min_ticks = */ min_ticks,
             /* max_ticks = */ max_ticks);
  }
}

TEST_F(TranslatorProcTestWithoutFSMParam, StateElementReuseInLoopInCall) {
  const std::string content = R"(
    void DoSomething(long& foobar) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<10;++i) {
        ++foobar;
      }
    }

    class Block {
    public:

    #pragma hls_top
      void Run() {
        static long foo = 0;
        DoSomething(foo);
        int x = in.read();
        out.write(x + foo);
      }

      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 20, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();

  int64_t n_64_bit_elems = 0;

  for (xls::StateElement* state_element : proc->StateElements()) {
    if (state_element->type()->GetFlatBitCount() == 64) {
      ++n_64_bit_elems;
    }
  }

  EXPECT_EQ(n_64_bit_elems, 1);
}

TEST_F(TranslatorProcTestWithoutFSMParam, StateElementReuseInLoopInNestedCall) {
  const std::string content = R"(
    void DoSomethingNested(long& foobar) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<10;++i) {
        ++foobar;
      }
    }

    void DoSomething(long& foobar) {
      DoSomethingNested(foobar);
    }

    class Block {
    public:

    #pragma hls_top
      void Run() {
        static long foo = 0;
        DoSomething(foo);
        int x = in.read();
        out.write(x + foo);
      }

      __xls_channel<int , __xls_channel_dir_In>& in;
      __xls_channel<int, __xls_channel_dir_Out>& out;
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(80, 32)),
                  xls::Value(xls::SBits(100, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(80 + 10, 32)),
                      xls::Value(xls::SBits(100 + 20, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();

  int64_t n_64_bit_elems = 0;

  for (xls::StateElement* state_element : proc->StateElements()) {
    if (state_element->type()->GetFlatBitCount() == 64) {
      ++n_64_bit_elems;
    }
  }

  EXPECT_EQ(n_64_bit_elems, 1);
}

TEST_F(TranslatorProcTestWithoutFSMParam, StateElementReuseInLoopInMultiCall) {
  const std::string content = R"(
    void DoSomething(long& foobar) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<10;++i) {
        ++foobar;
      }
    }

    class Block {
    public:

    #pragma hls_top
      void Run() {
        static long foo = 0;
        static long bar = 15;
        DoSomething(foo);
        DoSomething(bar);
        out_foo.write(foo);
        out_bar.write(bar);
      }

      __xls_channel<int, __xls_channel_dir_Out>& out_foo;
      __xls_channel<int, __xls_channel_dir_Out>& out_bar;
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out_foo"] = {xls::Value(xls::SBits(10, 32)),
                          xls::Value(xls::SBits(20, 32))};
    outputs["out_bar"] = {xls::Value(xls::SBits(10 + 15, 32)),
                          xls::Value(xls::SBits(20 + 15, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();

  int64_t n_64_bit_elems = 0;

  for (xls::StateElement* state_element : proc->StateElements()) {
    if (state_element->type()->GetFlatBitCount() == 64) {
      ++n_64_bit_elems;
    }
  }

  // Currently, when there are multiple calls with different parameters,
  // state element sharing is skipped.
  EXPECT_EQ(n_64_bit_elems, 4);
}

TEST_F(TranslatorProcTestWithoutFSMParam,
       StateElementReuseInLoopInMultiCallSameParam) {
  const std::string content = R"(
    void DoSomething(long& foobar) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<10;++i) {
        ++foobar;
      }
    }

    class Block {
    public:

    #pragma hls_top
      void Run() {
        static long foo = 0;
        static long bar = 15;
        DoSomething(foo);
        DoSomething(foo);
        out_foo.write(foo);
        out_bar.write(bar);
      }

      __xls_channel<int, __xls_channel_dir_Out>& out_foo;
      __xls_channel<int, __xls_channel_dir_Out>& out_bar;
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out_foo"] = {xls::Value(xls::SBits(20, 32)),
                          xls::Value(xls::SBits(40, 32))};
    outputs["out_bar"] = {xls::Value(xls::SBits(15, 32)),
                          xls::Value(xls::SBits(15, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();

  int64_t n_64_bit_elems = 0;

  for (xls::StateElement* state_element : proc->StateElements()) {
    if (state_element->type()->GetFlatBitCount() == 64) {
      ++n_64_bit_elems;
    }
  }

  // State elements can be shared for multiple calls with the same parameters.
  EXPECT_EQ(n_64_bit_elems, 2);
}

TEST_F(TranslatorProcTestWithoutFSMParam,
       StateElementReuseInLoopInCallNestedLoop) {
  const std::string content = R"(
    void DoSomething(long& foobar) {
      #pragma hls_pipeline_init_interval 1
      for(int i=0;i<2;++i) {
        #pragma hls_pipeline_init_interval 1
        for(int j=0;j<6;++j) {
          ++foobar;
        }
      }
    }

    class Block {
    public:

    #pragma hls_top
      void Run() {
        static long foo = 0;
        DoSomething(foo);
        out_foo.write(foo);
      }

      __xls_channel<int, __xls_channel_dir_Out>& out_foo;
    };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out_foo"] = {xls::Value(xls::SBits(12, 32)),
                          xls::Value(xls::SBits(24, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();

  int64_t n_64_bit_elems = 0;

  for (xls::StateElement* state_element : proc->StateElements()) {
    if (state_element->type()->GetFlatBitCount() == 64) {
      ++n_64_bit_elems;
    }
  }

  // State elements can be shared for multiple calls with the same parameters.
  EXPECT_EQ(n_64_bit_elems, 1);
}

TEST_P(TranslatorProcTest, StaticInSubroutine) {
  const std::string content = R"(
    int read_it_with_offset(__xls_channel<int>& in) {
      static short ret = 0;
      ++ret;
      return in.read() + ret;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
              __xls_channel<int>& out) {
      const int ctrl = read_it_with_offset(in);

      out.write(ctrl);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(55, 32)),
                  xls::Value(xls::SBits(100, 32)),
                  xls::Value(xls::SBits(150, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(56, 32)),
                    xls::Value(xls::SBits(102, 32)),
                    xls::Value(xls::SBits(153, 32))};

  ProcTest(content, block_spec, inputs, outputs);
}

TEST_P(TranslatorProcTest, StaticInSubroutineMultiCall) {
  const std::string content = R"(
    int read_it_with_offset(__xls_channel<int>& in) {
      static short ret = 0;
      ret += in.read();
      ++ret;
      return ret;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
              __xls_channel<int>& out) {
      const int ctrl1 = read_it_with_offset(in);

      const int ctrl2 = read_it_with_offset(in);

      out.write(ctrl1 + ctrl2);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(55, 32)),  xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(150, 32)), xls::Value(xls::SBits(3, 32)),
      xls::Value(xls::SBits(4, 32)),   xls::Value(xls::SBits(5, 32)),
  };

  const int64_t call0 = 55 + 1;
  const int64_t call1 = 100 + 1;
  const int64_t call2 = 150 + 1;
  const int64_t call3 = 3 + 1;
  const int64_t call4 = 4 + 1;
  const int64_t call5 = 5 + 1;

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(call0 + (call0 + call1), 32)),
      xls::Value(xls::SBits(
          (call0 + call1 + call2) + (call0 + call1 + call2 + call3), 32)),
      xls::Value(xls::SBits((call0 + call1 + call2 + call3 + call4) +
                                (call0 + call1 + call2 + call3 + call4 + call5),
                            32)),
  };

  ProcTest(content, block_spec, inputs, outputs);
}

TEST_P(TranslatorProcTest, StaticCallByRefSubroutineMultiCall) {
  const std::string content = R"(
    int read_it_with_offset(__xls_channel<int>& in,
        short& ret) {
      ret += in.read();
      ++ret;
      return ret;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
              __xls_channel<int>& out) {
      static short ret = 0;

      const int ctrl1 = read_it_with_offset(in, ret);

      const int ctrl2 = read_it_with_offset(in, ret);

      out.write(ctrl1 + ctrl2);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out1 = block_spec.add_channels();
    ch_out1->set_name("out");
    ch_out1->set_is_input(false);
    ch_out1->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(55, 32)),  xls::Value(xls::SBits(100, 32)),
      xls::Value(xls::SBits(150, 32)), xls::Value(xls::SBits(3, 32)),
      xls::Value(xls::SBits(4, 32)),   xls::Value(xls::SBits(5, 32)),
  };

  const int64_t call0 = 55 + 1;
  const int64_t call1 = 100 + 1;
  const int64_t call2 = 150 + 1;
  const int64_t call3 = 3 + 1;
  const int64_t call4 = 4 + 1;
  const int64_t call5 = 5 + 1;

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(call0 + (call0 + call1), 32)),
      xls::Value(xls::SBits(
          (call0 + call1 + call2) + (call0 + call1 + call2 + call3), 32)),
      xls::Value(xls::SBits((call0 + call1 + call2 + call3 + call4) +
                                (call0 + call1 + call2 + call3 + call4 + call5),
                            32)),
  };

  ProcTest(content, block_spec, inputs, outputs);
}

TEST_P(TranslatorProcTest, MaskedIO) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int r = in.read();
          out.write(r);
          ++r;
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MaskedSubroutineWithIO) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         int Read() {
          return in.read();
         }

         #pragma hls_top
         void Run() {
          static int r = Read();
          out.write(r);
          ++r;
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, MaskedSubroutineWithIO2) {
  const std::string content = R"(
        #define on_reset(f)             \
        {                             \
          thread_local bool once = f; \
          (void)once;                 \
        }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         int Read(int& x) {
          [[hls_pipeline_init_interval(1)]]
          for (int i=0;i<1;++i) {
            x += in.read();
          }
          return true;
         }

         #pragma hls_top
         void Run() {
          static int r = 0;
          on_reset(Read(r));
          out.write(r);
          ++r;
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs);
  }
}

TEST_P(TranslatorProcTest, SubroutineNotDuplicated) {
  const std::string content = R"(
    class Block {
      __xls_channel<int, __xls_channel_dir_In> in;
      __xls_channel<int, __xls_channel_dir_Out> out;

      int read_it() {
          return in.read();
      }

      #pragma hls_top
      void Run() {
        int x = read_it();
        x += 3 * read_it();
        out.write(3 * x);
      }
    };
  )";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  XLS_ASSERT_OK(ret.status());

  absl::flat_hash_set<std::string> function_names;

  for (const std::unique_ptr<xls::Function>& func : package_->functions()) {
    EXPECT_FALSE(function_names.contains(func->name()));
    function_names.insert(func->name());
  }
}

TEST_P(TranslatorProcTest, PassthroughCrossingFeedback) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = in.read();

          #pragma hls_pipeline_init_interval 1
          for(short i=0;i<6;++i) {
            const int prev_value = value;
            value++;
            __xlscc_trace("Another A prev_value {:d}", prev_value);
            __xlscc_trace("Another B prev_value {:d}", prev_value);
            out.write(prev_value);
          }
        }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(11, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(11 + 0, 32)), xls::Value(xls::SBits(11 + 1, 32)),
        xls::Value(xls::SBits(11 + 2, 32)), xls::Value(xls::SBits(11 + 3, 32)),
        xls::Value(xls::SBits(11 + 4, 32)), xls::Value(xls::SBits(11 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest, PassthroughFeedbackOrder) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int value = in.read();
          int set_it = 10;

          #pragma hls_pipeline_init_interval 1
          for(int i=0;i<2;++i) {
            #pragma hls_pipeline_init_interval 1
            for(int j=0;j<3;++j) {
              out.write(value);
            }
            value = set_it;
          }
        }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(34, 32))};

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(34, 32)), xls::Value(xls::SBits(34, 32)),
        xls::Value(xls::SBits(34, 32)), xls::Value(xls::SBits(10, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(10, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /* min_ticks = */ 1,
             /* max_ticks = */ 100,
             /* top_level_init_interval = */ 1);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, ActivationBarrier) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int x = in.read();
          __xlscc_activation_barrier</*conditional=*/false>();
          out.write(3 * x);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(9, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, ActivationBarrierConditional) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int x = in.read();
          if (x == 42) {
            __xlscc_activation_barrier</*conditional=*/true>();
          }
          out.write(3 * x);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(9, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/1, /*max_ticks=*/1);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(42, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(42 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, TwoSequentialConditionalBarriers) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int x = in.read();
          int a = x + 1;
          __xlscc_activation_barrier</*conditional=*/true>();
          int b = a + 2;
          __xlscc_activation_barrier</*conditional=*/true>();
          int c = b + 3;
          out.write(c);
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(10, 32)),
                  xls::Value(xls::SBits(20, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(10 + 1 + 2 + 3, 32)),
                    xls::Value(xls::SBits(20 + 1 + 2 + 3, 32))};
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /*min_ticks=*/6, /*max_ticks=*/6);
}

TEST_P(TranslatorProcTest_NewFSMOnly, ActivationBarrierUnconditionalInIf) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int x = in.read();
          if (x == 42) {
            __xlscc_activation_barrier</*conditional=*/false>();
          }
          out.write(3 * x);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(9, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(42, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(42 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, ActivationBarrierInLoop) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          [[hls_pipeline_init_interval(1)]]
          for (int i=0;i<4;++i) {
            int x = in.read();
            if (i >= 2) {
              __xlscc_activation_barrier</*conditional=*/true>();
            }
            out.write(3 * x);
          }
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(4, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(6, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(9, 32)), xls::Value(xls::SBits(12, 32)),
        xls::Value(xls::SBits(15, 32)), xls::Value(xls::SBits(18, 32))};

    int64_t ticks = 6;
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/ticks, /*max_ticks=*/ticks);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, ActivationBarrierAtBeginning) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          __xlscc_activation_barrier</*conditional=*/false>();
          int x = in.read();
          out.write(3 * x);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(42, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(42 * 3, 32))};

    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2, /*max_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, ActivationBarrierAtEnd) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int x = in.read();
          out.write(3 * x);
          __xlscc_activation_barrier</*conditional=*/false>();
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(42, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(42 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/1, /*max_ticks=*/1);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex, MergeMutuallyExclusiveOps) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<bool, __xls_channel_dir_In>& control_in;
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
            const bool control = control_in.read();
            int x = 0;
            if (control) {
              x = data_in.read();
            } else {
              x = 3 * data_in.read();
            }
            data_out.write(x);
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);
}

TEST_F(TranslatorProcTest_NewFSM_Mutex, MergeMutuallyExclusiveOpsInLoop) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<bool, __xls_channel_dir_In>& control_in;
         __xls_channel<int, __xls_channel_dir_In>& data_in_a;
         __xls_channel<int, __xls_channel_dir_In>& data_in_b;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
            static int x = 0;
            const bool control = control_in.read();
            if (x == 0) {
              if (control) {
                x = data_in_a.read();
              }

              [[hls_pipeline_init_interval(1)]]
              for (int i = 0; i < 4; i++) {
              }

              if (!control) {
                x = data_in_a.read();
              }
            }
         }

        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in_a") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);
}

TEST_F(TranslatorProcTest_NewFSM_Mutex, MergeMutuallyExclusiveOpsInLoop2) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<bool, __xls_channel_dir_In>& control_in;
         __xls_channel<int, __xls_channel_dir_In>& data_in_a;
         __xls_channel<int, __xls_channel_dir_In>& data_in_b;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
            int x = 0;
            const bool control = control_in.read();
            if (x == 0) {
              if (control) {
                [[hls_pipeline_init_interval(1)]]
                for (int i=0;i<4;++i) {
                  x = data_in_a.read();
                }
              } else {
                x = data_in_a.read();
              }
            }
         }

        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in_a") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);
}

TEST_F(TranslatorProcTest_NewFSM_Mutex, MergeMutuallyExclusiveOpsInLoop3) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<bool, __xls_channel_dir_In>& control_in;
         __xls_channel<int, __xls_channel_dir_In>& data_in_a;
         __xls_channel<int, __xls_channel_dir_In>& data_in_b;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
            int x = 0;
            const bool control = control_in.read();
            if (x == 0) {
              if (control) {
                [[hls_pipeline_init_interval(1)]]
                for (int i=0;i<4;++i) {
                  [[hls_pipeline_init_interval(1)]]
                  for (int j=0;j<4;++j) {
                    // if (control)
                      x = data_in_a.read();
                  }
                }
              } else {
                x = data_in_a.read();
              }
            }
         }

        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in_a") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);
}

TEST_P(TranslatorProcTest, PipelinedLoopOuterExit) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int , __xls_channel_dir_In>& in;
         __xls_channel<long, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          bool exit_function = false;

          [[hls_pipeline_init_interval(1)]]
          for (int d = 0; d < 2; d++) {
            [[hls_pipeline_init_interval(1)]]
            for (int c = 0; c < 3; c++) {
              int x = in.read();
              out.write(d*100 + c);
              if (x > 10) {
                if (x == 55) {
                  exit_function = true;
                  break;
                }
                break;
              }
            }
            if (exit_function) {
              break;
            }
          }
         }
      };)";

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
                  xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(55, 32)),
                  xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(0, 64)), xls::Value(xls::SBits(1, 64)),
      xls::Value(xls::SBits(2, 64)), xls::Value(xls::SBits(100, 64)),
      xls::Value(xls::SBits(0, 64)), xls::Value(xls::SBits(1, 64)),
  };
  ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
           /* min_ticks = */ 3);
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependency) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             const int b = data_in.read();
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Check barrier scope
  {
    XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                             translator_->GetTopFunction());

    const xlscc::GeneratedFunction* top_func =
        translator_->GetGeneratedFunction(top_decl);

    const GeneratedFunctionSlice& last_slice = top_func->slices.back();
    ASSERT_NE(last_slice.after_op, nullptr);
    EXPECT_EQ(last_slice.after_op->op, OpType::kActivationBarrier);
    EXPECT_EQ(last_slice.after_op->activation_barrier_type,
              ActivationBarrierType::kConditionalEnd);
  }

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(1 + 3, 32)),
                           xls::Value(xls::SBits(1 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencyUsingSubroutine) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

        [[hls_propagate_barrier_scopes]]
         void subroutine() {
           __xlscc_activation_barrier</*conditional=*/true>();
         }

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           if (a == 1) {
             subroutine();
             const int b = data_in.read();
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Check barrier scope
  {
    XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                             translator_->GetTopFunction());

    const xlscc::GeneratedFunction* top_func =
        translator_->GetGeneratedFunction(top_decl);

    const GeneratedFunctionSlice& last_slice = top_func->slices.back();
    ASSERT_NE(last_slice.after_op, nullptr);
    EXPECT_EQ(last_slice.after_op->op, OpType::kActivationBarrier);
    EXPECT_EQ(last_slice.after_op->activation_barrier_type,
              ActivationBarrierType::kConditionalEnd);
  }

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(1 + 3, 32)),
                           xls::Value(xls::SBits(1 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencySubroutineNoProp) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         void subroutine() {
           __xlscc_activation_barrier</*conditional=*/true>();
         }

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           if (a == 1) {
             subroutine();
             const int b = data_in.read();
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Check barrier scope
  {
    XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                             translator_->GetTopFunction());

    const xlscc::GeneratedFunction* top_func =
        translator_->GetGeneratedFunction(top_decl);

    const GeneratedFunctionSlice& last_slice = top_func->slices.back();
    ASSERT_NE(last_slice.after_op, nullptr);
    EXPECT_NE(last_slice.after_op->op, OpType::kActivationBarrier);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencyInFunc) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         void Func(int a) {
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             const int b = data_in.read();
             data_out.write(a + b);
           }
         }

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           Func(a);
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(1 + 3, 32)),
                           xls::Value(xls::SBits(1 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencyAndDataOutOfScope) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           int b = 0;
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             b = data_in.read();
           }
           data_out.write(a + b);
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(4, 32)),
                           xls::Value(xls::SBits(1 + 3, 32)),
                           xls::Value(xls::SBits(1 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependency2) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           if (a <= 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             int b = 0;
             // Introduces data dependency
             if (a == 1) {
               b = data_in.read();
             }
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(1 + 3, 32)),
                           xls::Value(xls::SBits(1 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependency3) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           static int data = 0;
           static bool initialized = false;
           if (initialized) {
             data += data_in.read();
           } else {
             __xlscc_activation_barrier</*conditional=*/true>();
             data = 3 * data_in.read();
             initialized = true;
          }

          if (data > 10) {
            data_out.write(data);
          }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(10, 32)),
    };

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(3 * 1 + 3 + 10, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/4, /*max_ticks=*/4);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithNestedDependency) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           __xlscc_trace("A");
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             const int b = data_in.read();
             __xlscc_trace("B");
             if (b == 1) {
               __xlscc_activation_barrier</*conditional=*/true>();
               const int c = data_in.read();
               __xlscc_trace("C");
               data_out.write(a + b + c);
             }
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(3 + 1 + 1, 32)),
                           xls::Value(xls::SBits(5 + 1 + 1, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/9, /*max_ticks=*/9);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithNestedDependencyUsingSubroutine) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         int read_with_barrier() {
           __xlscc_activation_barrier</*conditional=*/true>();
           return data_in.read();
         }

         #pragma hls_top
         void Run() {
           const int a = data_in.read();
           __xlscc_trace("A");
           if (a == 1) {
             const int b = read_with_barrier();
             __xlscc_trace("B");
             if (b == 1) {
               const int c = read_with_barrier();
               __xlscc_trace("C");
               data_out.write(a + b + c);
             }
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(3 + 1 + 1, 32)),
                           xls::Value(xls::SBits(5 + 1 + 1, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/9, /*max_ticks=*/9);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencyInSharedFunction) {
  const std::string content = R"(
        [[hls_shared_function]]
        int read_it(__xls_channel<int, __xls_channel_dir_In>& data_in) {
          return data_in.read();
        }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = read_it(data_in);
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             const int b = read_it(data_in);
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Check barrier scope
  {
    XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                             translator_->GetTopFunction());

    const xlscc::GeneratedFunction* top_func =
        translator_->GetGeneratedFunction(top_decl);

    const GeneratedFunctionSlice& last_slice = top_func->slices.back();
    ASSERT_NE(last_slice.after_op, nullptr);
    EXPECT_EQ(last_slice.after_op->op, OpType::kActivationBarrier);
    EXPECT_EQ(last_slice.after_op->activation_barrier_type,
              ActivationBarrierType::kConditionalEnd);
  }

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        // Iteration
        xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(1 + 3, 32)),
                           xls::Value(xls::SBits(1 + 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencyInSharedFunction2) {
  const std::string content = R"(
        [[hls_shared_function]]
        int read_it(bool mult,
                    __xls_channel<int, __xls_channel_dir_In>& data_in) {
          int ret = 0;
          [[hls_pipeline_init_interval(1)]]
          for (int i=0;i<4;++i) {
            ret += (mult ? i : 1) * data_in.read();
          }
          return ret;
        }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = read_it(false, data_in);
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/true>();
             const int b = read_it(true, data_in);
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Check barrier scope
  {
    XLS_ASSERT_OK_AND_ASSIGN(const clang::FunctionDecl* top_decl,
                             translator_->GetTopFunction());

    const xlscc::GeneratedFunction* top_func =
        translator_->GetGeneratedFunction(top_decl);

    const GeneratedFunctionSlice& last_slice = top_func->slices.back();
    ASSERT_NE(last_slice.after_op, nullptr);
    EXPECT_EQ(last_slice.after_op->op, OpType::kActivationBarrier);
    EXPECT_EQ(last_slice.after_op->activation_barrier_type,
              ActivationBarrierType::kConditionalEnd);
  }

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(6, 32)),
        xls::Value(xls::SBits(7, 32)), xls::Value(xls::SBits(2, 32)),
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(4, 32)),
        // Iteration
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(8, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {
        xls::Value(xls::SBits(1 + 0 * 3 + 1 * 6 + 2 * 7 + 3 * 2, 32)),
        xls::Value(xls::SBits(1 + 0 * 5 + 1 * 8 + 2 * 1 + 3 * 1, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/8 + 4 + 8);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex,
       MergeMutuallyExclusiveOpsWithDependencyInSharedFunction3) {
  const std::string content = R"(
        [[hls_shared_function]]
        int read_it(bool mult,
                    __xls_channel<int, __xls_channel_dir_In>& data_in) {
          if (!mult) {
            if(data_in.read() == 1) {
              return 1;
            }
            __xlscc_activation_barrier</*conditional=*/false>();
            if(data_in.read() == 1) {
              return 1;
            }
            return 0;
          }

          __xlscc_activation_barrier</*conditional=*/false>();

          int ret = 0;
          [[hls_pipeline_init_interval(1)]]
          for (int i=0;i<4;++i) {
            ret += i * data_in.read();
          }
          return ret;
        }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           const int a = read_it(false, data_in);
           if (a == 1) {
             __xlscc_activation_barrier</*conditional=*/false>();
             const int b = read_it(true, data_in);
             data_out.write(a + b);
           }
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "data_in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(6, 32)), xls::Value(xls::SBits(7, 32)),
        xls::Value(xls::SBits(2, 32)),
        // Iteration
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        // Iteration
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(8, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {
        xls::Value(xls::SBits(1 + 0 * 3 + 1 * 6 + 2 * 7 + 3 * 2, 32)),
        xls::Value(xls::SBits(1 + 0 * 5 + 1 * 8 + 2 * 1 + 3 * 1, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5 + 2 + 6);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedFunction) {
  const std::string content = R"(
       [[hls_shared_function]]
       int fn(int a, int b) {
         return a * b;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          int x = in.read();
          s = fn(s, x);
          out.write(s);
          __xlscc_activation_barrier</*conditional=*/false>();
          x = in.read();
          s = fn(s, x);
          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(),
      [](const xls::Node* node) { return node->op() == xls::Op::kSMul; });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                      xls::Value(xls::SBits(3 * 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedFunctionCallInSubroutine) {
  const std::string content = R"(
       [[hls_shared_function]]
       int fn(int a, int b) {
         return a * b;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         void doit(int& s) {
           int x = in.read();
           s = fn(s, x);
           out.write(s);
         }

         #pragma hls_top
         void Run() {
          static int s = 1;

          doit(s);
          __xlscc_activation_barrier</*conditional=*/false>();
          doit(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(),
      [](const xls::Node* node) { return node->op() == xls::Op::kSMul; });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                      xls::Value(xls::SBits(3 * 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedFunctionWithCallByReference) {
  const std::string content = R"(
       [[hls_shared_function]]
       void fn(int& a, int b) {
         a *= b;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          int x = in.read();
          fn(s, x);
          out.write(s);
          __xlscc_activation_barrier</*conditional=*/false>();
          x = in.read();
          fn(s, x);
          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(),
      [](const xls::Node* node) { return node->op() == xls::Op::kSMul; });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                      xls::Value(xls::SBits(3 * 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedFunctionWithCallByReference2) {
  const std::string content = R"(
       [[hls_shared_function]]
       short fn(int& a, int b) {
         a *= b;
         return a;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          int x = in.read();
          (void)fn(s, x);
          out.write(s);
          __xlscc_activation_barrier</*conditional=*/false>();
          x = in.read();
          (void)fn(s, x);
          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(),
      [](const xls::Node* node) { return node->op() == xls::Op::kSMul; });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                      xls::Value(xls::SBits(3 * 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedFunctionWithNoReturn) {
  const std::string content = R"(
       [[hls_shared_function]]
       void fn(int a, int b) {
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          int x = in.read();
          (void)fn(s, x);
          out.write(s);
          __xlscc_activation_barrier</*conditional=*/false>();
          x = in.read();
          (void)fn(s, x);
          out.write(s);
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     testing::HasSubstr("no returns")));
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedFunctionCalledTwiceInActivation) {
  const std::string content = R"(
       [[hls_shared_function]]
       int fn(int a, int b) {
         return a * b;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          int x = in.read();
          s = fn(s, x);
          out.write(s);

          // No barrier

          x = in.read();
          s = fn(s, x);
          out.write(s);
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  if (split_states_on_channel_ops_) {
    XLS_ASSERT_OK(ret.status());
  } else {
    ASSERT_THAT(ret.status(),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       testing::HasSubstr("ycle detected")));
  }
}

TEST_F(TranslatorProcTest_NewFSM_IO, ExplicitTokenOrdering) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in1;
         __xls_channel<int, __xls_channel_dir_In>& data_in2;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
          // Don't introduce implicit token via data dependency
          __xls_token tok = data_in1.read_with_token().token();
          tok = data_out.write(3, tok);
          data_in2.read(tok);
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Send* send_node = nullptr;
  const xls::Receive* recv2_node = nullptr;
  const xls::Proc* proc = package_->procs().at(0).get();
  for (const xls::Node* node : proc->nodes()) {
    if (node->op() == xls::Op::kSend) {
      EXPECT_EQ(send_node, nullptr);
      send_node = node->As<xls::Send>();
    }
    if (node->op() == xls::Op::kReceive) {
      const xls::Receive* recv_node = node->As<xls::Receive>();
      if (recv_node->channel_name() == "data_in2") {
        EXPECT_EQ(recv2_node, nullptr);
        recv2_node = recv_node;
      }
    }
  }

  const xls::Node* send_token_node = send_node->token();
  ASSERT_NE(send_token_node, nullptr);
  ASSERT_EQ(send_token_node->op(), xls::Op::kTupleIndex);
  const xls::TupleIndex* token_index = send_token_node->As<xls::TupleIndex>();
  ASSERT_EQ(token_index->index(), 0);
  const xls::Node* recv_node = token_index->operand(0);
  ASSERT_EQ(recv_node->op(), xls::Op::kReceive);
  const xls::Node* recv_token_node = recv_node->As<xls::Receive>()->token();
  ASSERT_NE(recv_token_node, nullptr);
  ASSERT_EQ(recv_token_node->op(), xls::Op::kLiteral);

  const xls::Node* recv2_token_node = recv2_node->token();
  EXPECT_EQ(recv2_token_node, send_node);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in1"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)),
    };
    inputs["data_in2"] = {
        // Iteration
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(0, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(3, 32)),
                           xls::Value(xls::SBits(3, 32)),
                           xls::Value(xls::SBits(3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/1, /*max_ticks=*/5);
  }
}

TEST_F(TranslatorProcTest_NewFSM_IO,
       ExplicitTokenOrderingThroughContinuations) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in1;
         __xls_channel<int, __xls_channel_dir_In>& data_in2;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
          __xls_token token = data_out.write(5);

          (void)data_in1.read(token);
          (void)data_in2.read(token);
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Send* send_node = nullptr;
  const xls::Proc* proc = package_->procs().at(0).get();
  for (const xls::Node* node : proc->nodes()) {
    if (node->op() == xls::Op::kSend) {
      EXPECT_EQ(send_node, nullptr);
      send_node = node->As<xls::Send>();
    }
  }

  ASSERT_NE(send_node, nullptr);

  for (const xls::Node* node : proc->nodes()) {
    if (node->op() != xls::Op::kReceive) {
      continue;
    }
    const xls::Receive* recv_node = node->As<xls::Receive>();
    const xls::Node* token_node = recv_node->token();
    EXPECT_EQ(token_node, send_node);
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in1"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)),
    };
    inputs["data_in2"] = {
        // Iteration
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(0, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(5, 32)),
                           xls::Value(xls::SBits(5, 32)),
                           xls::Value(xls::SBits(5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/3, /*max_ticks=*/3);
  }
}

TEST_F(TranslatorProcTest_NewFSM_IO,
       ExplicitTokenOrderingThroughStateElements) {
  const std::string content = R"(

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in1;
         __xls_channel<int, __xls_channel_dir_In>& data_in2;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
          __xls_token token = data_out.write(5);

          (void)data_in1.read(token);
          __xlscc_activation_barrier</*conditional=*/false>();
          (void)data_in2.read(token);
         }
        };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Send* send_node = nullptr;
  const xls::Proc* proc = package_->procs().at(0).get();
  for (const xls::Node* node : proc->nodes()) {
    if (node->op() == xls::Op::kSend) {
      EXPECT_EQ(send_node, nullptr);
      send_node = node->As<xls::Send>();
    }
  }

  ASSERT_NE(send_node, nullptr);

  for (const xls::Node* node : proc->nodes()) {
    if (node->op() != xls::Op::kReceive) {
      continue;
    }
    const xls::Receive* recv_node = node->As<xls::Receive>();
    const xls::Node* token_node = recv_node->token();

    absl::flat_hash_set<const xls::Node*> all_upstream_nodes =
        GetUpstreamNodes(token_node);

    if (recv_node->channel_name() == "data_in1") {
      EXPECT_TRUE(all_upstream_nodes.contains(send_node));
    } else {
      EXPECT_TRUE(token_node->Is<xls::StateRead>());
      EXPECT_FALSE(all_upstream_nodes.contains(send_node));
    }
  }

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in1"] = {
        // Iteration
        xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)),
    };
    inputs["data_in2"] = {
        // Iteration
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(0, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {xls::Value(xls::SBits(5, 32)),
                           xls::Value(xls::SBits(5, 32)),
                           xls::Value(xls::SBits(5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/6, /*max_ticks=*/6);
  }
}

TEST_F(TranslatorProcTest_NewFSM_IO,
       MutexElseBranchNoDependencyFromLoopInThen) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           static int mode = 0;
           int acc = 0;
           if (mode == 0) {
             [[hls_pipeline_init_interval(1)]]
             for (int i = 0; i < 4; ++i) {
               int v = data_in.read();
               acc += v;
               if (v == 0) {
                 break;
               }
             }
             mode = 1;
           } else {
             acc = data_in.read() * 10;
             mode = 0;
           }
           data_out.write(acc);
         }
       };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();
  std::vector<const xls::Receive*> data_in_recvs;
  for (const xls::Node* node : proc->nodes()) {
    if (node->op() == xls::Op::kReceive &&
        node->As<xls::Receive>()->channel_name() == "data_in") {
      data_in_recvs.push_back(node->As<xls::Receive>());
    }
  }
  ASSERT_EQ(data_in_recvs.size(), 2);
  EXPECT_FALSE(GetUpstreamNodes(data_in_recvs[0]).contains(data_in_recvs[1]));
  EXPECT_FALSE(GetUpstreamNodes(data_in_recvs[1]).contains(data_in_recvs[0]));

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(7, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(4, 32)),
    };

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {
        xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(70, 32)),
        xls::Value(xls::SBits(4, 32)),
        xls::Value(xls::SBits(40, 32)),
    };
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/9, /*max_ticks=*/9);
  }
}

TEST_F(TranslatorProcTest_NewFSM_IO,
       MutexElseBranchNoDependencyFromConditionalBarrierInThen) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_In>& extra_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           static int mode = 0;
           int acc = 0;
           if (mode == 0) {
             int a = data_in.read();
             if (a != 0) {
               __xlscc_activation_barrier</*conditional=*/true>();
               acc = a + extra_in.read();
             }
             mode = 1;
           } else {
             acc = data_in.read() * 10;
             mode = 0;
           }
           data_out.write(acc);
         }
       };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  ASSERT_EQ(package_->procs().size(), 1);
  const xls::Proc* proc = package_->procs().at(0).get();
  std::vector<const xls::Receive*> data_in_recvs;
  for (const xls::Node* node : proc->nodes()) {
    if (node->op() == xls::Op::kReceive &&
        node->As<xls::Receive>()->channel_name() == "data_in") {
      data_in_recvs.push_back(node->As<xls::Receive>());
    }
  }
  ASSERT_EQ(data_in_recvs.size(), 2);
  EXPECT_FALSE(GetUpstreamNodes(data_in_recvs[0]).contains(data_in_recvs[1]));
  EXPECT_FALSE(GetUpstreamNodes(data_in_recvs[1]).contains(data_in_recvs[0]));

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["data_in"] = {
        xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(6, 32)),
    };
    inputs["extra_in"] = {
        xls::Value(xls::SBits(4, 32)),
    };

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {
        xls::Value(xls::SBits(7, 32)),
        xls::Value(xls::SBits(50, 32)),
        xls::Value(xls::SBits(0, 32)),
        xls::Value(xls::SBits(60, 32)),
    };
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/5, /*max_ticks=*/5);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedure) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + a * in.read();
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += fn(2, 0, in);
          // Avoid cycle (re-entry)
          __xlscc_activation_barrier</*conditional=*/false>();
          s += fn(5, 0, in);

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  // After optimization, the shared multiply may be either signed or unsigned.
  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(), [](const xls::Node* node) {
        return node->op() == xls::Op::kSMul || node->op() == xls::Op::kUMul;
      });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureMutex) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + a * in.read();
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          if (s == 1) {
            s += fn(2, 0, in);
            // __xlscc_activation_barrier</*conditional=*/true>();
          }
          else {
            s += fn(5, 0, in);
          }

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  // After optimization, the shared multiply may be either signed or unsigned.
  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(), [](const xls::Node* node) {
        return node->op() == xls::Op::kSMul || node->op() == xls::Op::kUMul;
      });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 10 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 10 * 5 + 20 * 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/4);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureMutexMultiCycle) {
  // The condition which selects the call is received in the call's first
  // activation. The shared procedure takes at least three activations, so the
  // caller waits for it in more than one of them, and in the later ones the
  // condition comes from state. Only the selected call should wait.
  const std::string content = R"(
       [[hls_shared_function]]
       int fn(int a, __xls_channel<int, __xls_channel_dir_In>& in) {
         const int x = in.read();
         __xlscc_activation_barrier</*conditional=*/false>();
         const int y = in.read();
         __xlscc_activation_barrier</*conditional=*/false>();
         const int z = in.read();
         return a * x + y - z;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& ctrl;
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          const int k = ctrl.read();
          int r = 0;

          if (k == 1) {
            r = fn(2, in);
          }
          else {
            r = fn(5, in);
          }

          out.write(r);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["ctrl"] = {xls::Value(xls::SBits(1, 32)),
                      xls::Value(xls::SBits(0, 32)),
                      xls::Value(xls::SBits(1, 32))};
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)),  xls::Value(xls::SBits(4, 32)),
        xls::Value(xls::SBits(1, 32)),  xls::Value(xls::SBits(10, 32)),
        xls::Value(xls::SBits(20, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(7, 32)),  xls::Value(xls::SBits(8, 32)),
        xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(2 * 3 + 4 - 1, 32)),
                      xls::Value(xls::SBits(5 * 10 + 20 - 2, 32)),
                      xls::Value(xls::SBits(2 * 7 + 8 - 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/9);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureMethod) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         int s = 1;

         [[hls_shared_function]]
         void fn(long a, long b) {
           s += b + a * in.read();
         }

         #pragma hls_top
         void Run() {
          fn(2, 0);
          // Avoid cycle (re-entry)
          __xlscc_activation_barrier</*conditional=*/false>();
          fn(5, 0);

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureBarrierPropagate) {
  const std::string content = R"(
       [[hls_propagate_barrier_scopes]]
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + a * in.read();
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += fn(2, 0, in);
          // Avoid cycle (re-entry)
          __xlscc_activation_barrier</*conditional=*/false>();
          s += fn(5, 0, in);

          out.write(s);
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     testing::HasSubstr("barrier")));
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureStoreInputs) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a) {
         long ret = 0;
         [[hls_pipeline_init_interval(1)]]
         for(int i=0;i<4;++i) {
           ret += a * i;
         }
         return ret;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          int s = 1;

          const int x = in.read();

          s += fn(x);

          out.write(s + x);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(5, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 3 + 0 * 3 + 1 * 3 + 2 * 3 + 3 * 3, 32)),
        xls::Value(xls::SBits(1 + 5 + 0 * 5 + 1 * 5 + 2 * 5 + 3 * 5, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/4);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureCallsSubroutine) {
  const std::string content = R"(
       long fn_inner(long a, __xls_channel<int, __xls_channel_dir_In>& in) {
         const int r = in.read();
         return a * r;
       }

       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + fn_inner(a, in);
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          out.write(s);

          if (s == 1) {
            const int f = fn(5, 0, in);
            s += f;
          }
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureConditionalBarrier) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + a * in.read();
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          int f0 = fn(2, 0, in);
          s += f0;

          if (f0 > 10) {
            // Avoid cycle (re-entry)
            __xlscc_activation_barrier</*conditional=*/true>();
            s += fn(5, 0, in);
          }

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(10, 32)),
                    xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1 + 2 * 3, 32)),
                      xls::Value(xls::SBits(1 + 2 * 3 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureConditional) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         const int r = in.read();
         return b + a * r;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          out.write(s);

          if (s == 1) {
            const int f = fn(5, 0, in);
            s += f;
          }
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureConditional2) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         __xlscc_activation_barrier</*conditional=*/false>();
         const int r = in.read();
         return b + a * r;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          out.write(s);

          if (s == 1) {
            const int f = fn(5, 0, in);
            s += f;
          }
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureConditionOnlyUsedByCall) {
  // The call's condition comes from a received value, and nothing after the
  // call uses it. It must still be saved while the call is in progress, as the
  // slice which receives the value is only active in the call's first
  // activation.
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, __xls_channel<int, __xls_channel_dir_Out>& out) {
         [[hls_pipeline_init_interval(1)]]
         for (int i=0;i<3;++i) {
           out.write(a + i);
         }
         return a;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          const int k = in.read();

          if (k == 1) {
            (void)fn(2, out);
          }
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(1, 32)),
                    xls::Value(xls::SBits(0, 32)),
                    xls::Value(xls::SBits(1, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(4, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(4, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/6);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureBarrierWithin) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         const int x = in.read();
          __xlscc_activation_barrier</*conditional=*/false>();
         return b + a * x;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += fn(2, 0, in);
          // Avoid cycle (re-entry)
          __xlscc_activation_barrier</*conditional=*/false>();
          s += fn(5, 0, in);

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/8);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedurePipelinedLoopWithin) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, __xls_channel<int, __xls_channel_dir_In>& in) {
         long ret = a;
         [[hls_pipeline_init_interval(1)]]
         for (int i=0;i<4;++i) {
            ret += in.read();
         }
         return ret;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += fn(2, in);

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)),  xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(2, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 + 3 + 1 + 10 + 5, 32)),
        xls::Value(xls::SBits(1 + 2 + 3 + 1 + 10 + 5 + 2 + 2 * 4, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedurePipelinedLoopWithout) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(__xls_channel<int, __xls_channel_dir_In>& in) {
         long ret = in.read();
         return ret;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += 2;

          [[hls_pipeline_init_interval(1)]]
          for (int i=0;i<4;++i) {
            s += fn(in);
          }

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)),  xls::Value(xls::SBits(1, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(2, 32)),  xls::Value(xls::SBits(2, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 + 3 + 1 + 10 + 5, 32)),
        xls::Value(xls::SBits(1 + 2 + 3 + 1 + 10 + 5 + 2 + 2 * 4, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureCallsSharedProcedure) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn_inner(long a, __xls_channel<int, __xls_channel_dir_In>& in) {
         const int r = in.read();
         return a * r;
       }

       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + fn_inner(a, in);
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          out.write(s);

          if (s == 1) {
            const int f = fn(5, 0, in);
            s += f;
          }
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureCallsSharedProcedure2) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn_inner(long a, __xls_channel<int, __xls_channel_dir_In>& in) {
         const int r = in.read();
         return a * r;
       }

       long fn_middle(long a, __xls_channel<int, __xls_channel_dir_In>& in) {
        return fn_inner(a, in);
       }

       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         return b + fn_inner(a, in);
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          out.write(s);

          if (s == 1) {
            const int f = fn(5, 0, in);
            s += f;
          }
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  // Detect cycles
  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {xls::Value(xls::SBits(3, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {xls::Value(xls::SBits(1, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32)),
                      xls::Value(xls::SBits(1 + 5 * 3, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureCompilationError) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         // Generate an error
         __xlscc_unimplemented();
         return b + a * in.read();
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;
          s += fn(5, 0, in);
          out.write(s);
         }
      };)";

  XLS_ASSERT_OK(ScanFile(content, /*clang_argv=*/{},
                         /*io_test_mode=*/false,
                         /*error_on_init_interval=*/false));
  package_ = std::make_unique<xls::Package>("my_package");
  HLSBlock block_spec;
  auto ret =
      translator_->GenerateIR_BlockFromClass(package_.get(), &block_spec);
  ASSERT_THAT(ret.status(),
              absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                     testing::HasSubstr("marker")));
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureInactive) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fn(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         long ret = b;
         [[hls_pipeline_init_interval(1)]]
         for (int i=0;i<10;++i) {
          if (i != 5) {
            continue;
          }
          ret += a * in.read();
         }
         return ret;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += fn(2, 0, in);
          // Avoid cycle (re-entry)
          __xlscc_activation_barrier</*conditional=*/false>();
          s += fn(5, 0, in);

          [[hls_pipeline_init_interval(1)]]
          for (int i=0;i<3;++i) {
            __xlscc_activation_barrier</*conditional=*/false>();
          }

          out.write(s);
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  ASSERT_EQ(package_->procs().size(), 1);
  const std::unique_ptr<xls::Proc>& proc = package_->procs().at(0);

  const int64_t num_mul_ops = std::count_if(
      proc->nodes().begin(), proc->nodes().end(),
      [](const xls::Node* node) { return node->op() == xls::Op::kSMul; });

  EXPECT_EQ(num_mul_ops, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_F(TranslatorProcTest_NewFSM_Mutex, SharedProcedureInactive2) {
  const std::string content = R"(
       [[hls_shared_function]]
       long fnA_proc(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         long ret = b;
         [[hls_pipeline_init_interval(1)]]
         for (int i=0;i<10;++i) {
          if (i != 5) {
            continue;
          }
          ret += a * in.read();
         }
         return ret;
       }

       long fnA(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
        long ret = fnA_proc(a, b, in);
        __xlscc_activation_barrier</*conditional=*/false>();
        return ret;
       }

       [[hls_shared_function]]
       long fnB_proc(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
         long ret = b;
         [[hls_pipeline_init_interval(1)]]
         for (int i=0;i<10;++i) {
          if (i != 5) {
            continue;
          }
          ret += a * in.read();
         }
         return ret;
       }

       long fnB(long a, long b, __xls_channel<int, __xls_channel_dir_In>& in) {
        long ret = fnB_proc(a, b, in);
        __xlscc_activation_barrier</*conditional=*/false>();
        return ret;
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int i = 0;
          static int s = 1;

          if (i == 0) {
            s += fnA(2, 0, in);
          }
          else if (i == 1) {
            s += fnB(5, 0, in);
          }
          else if (i == 2) {
            out.write(s);
          }

          i = (i+1)%3;
         }
      };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunMutualExclusion());

  // Actually check # of receives
  int64_t receive_count = 0;
  for (const std::unique_ptr<xls::Proc>& proc : package_->procs()) {
    for (const xls::Node* node : proc->nodes()) {
      if (node->op() == xls::Op::kReceive &&
          node->As<xls::Receive>()->channel_name() == "in") {
        ++receive_count;
      }
    }
  }
  EXPECT_EQ(receive_count, 1);

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest_NewFSMOnly, SharedProcedureTemplated) {
  const std::string content = R"(
       template<int N>
       [[hls_shared_function]]
       long fn(__xls_channel<int, __xls_channel_dir_In>& in) {
         return N * in.read();
       }

       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& in;
         __xls_channel<int, __xls_channel_dir_Out>& out;

         #pragma hls_top
         void Run() {
          static int s = 1;

          s += fn<2>(in);
          // Avoid cycle (re-entry)
          __xlscc_activation_barrier</*conditional=*/false>();
          s += fn<5>(in);

          out.write(s);
         }
      };)";

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["in"] = {
        xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(5, 32)),
        xls::Value(xls::SBits(10, 32)), xls::Value(xls::SBits(20, 32))};

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["out"] = {
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5, 32)),
        xls::Value(xls::SBits(1 + 2 * 3 + 5 * 5 + 2 * 10 + 5 * 20, 32))};
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/2);
  }
}

TEST_P(TranslatorProcTest, ConditionalBlockStaticWithChannelIO) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& cmd,
             __xls_channel<int>& data,
             __xls_channel<int>& out) {
      int cond = cmd.read();
      if (cond != 0) {
        static int s1 = 10;
        int d = data.read();
        static int s2 = 100;
        out.write(s1 + s2);
        s1 += d;
        s2 += d * 10;
      } else {
        out.write(-1);
      }
    })";

  HLSBlock block_spec;
  block_spec.set_name("foo");
  {
    HLSChannel* ch_cmd = block_spec.add_channels();
    ch_cmd->set_name("cmd");
    ch_cmd->set_is_input(true);
    ch_cmd->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_data = block_spec.add_channels();
    ch_data->set_name("data");
    ch_data->set_is_input(true);
    ch_data->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["cmd"] = {
      xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(1, 32)),
      xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(0, 32)),
      xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
      xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(1, 32))};
  inputs["data"] = {
      xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
      xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(9, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(-1, 32)),  xls::Value(xls::SBits(110, 32)),
      xls::Value(xls::SBits(-1, 32)),  xls::Value(xls::SBits(-1, 32)),
      xls::Value(xls::SBits(165, 32)), xls::Value(xls::SBits(242, 32)),
      xls::Value(xls::SBits(-1, 32)),  xls::Value(xls::SBits(275, 32))};

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/1,
           /*max_ticks=*/200);
}

TEST_P(TranslatorProcTest, ConditionalCalleeStaticPreservedAcrossUntakenCalls) {
  const std::string content = R"(
    #pragma hls_top
    void foo(__xls_channel<int>& in, __xls_channel<int>& out) {
      static int acc = 0;
      int en = in.read();
      int plane = in.read();
      int val = in.read();
      #pragma hls_unroll yes
      for (int c = 0; c < 2; ++c) {
        bool pre = (c == 0);
        if (pre) {
          out.write(-100 - c);
        } else {
          if (en != 0) {
            static int prev_plane = 3;
            static int need_clear = 0;

            if (prev_plane != plane) {
              need_clear = 1;
              acc = 0;
              prev_plane = plane;
            }
            int base = need_clear ? 0 : acc;
            need_clear = 0;
            acc = base + val;
            out.write(acc);
          }
        }
      }
    })";

  HLSBlock block_spec;
  block_spec.set_name("foo");
  {
    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  struct Cmd {
    int en;
    int plane;
    int val;
  };
  const Cmd kCmds[] = {
      {1, 0, 10}, {1, 0, 20}, {1, 1, 5},  {0, 2, 99},
      {1, 1, 7},  {1, 2, 3},  {0, 0, 88}, {1, 0, 4},
  };

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  int prev_plane = 3;
  int need_clear = 0;
  int acc = 0;
  for (const Cmd& cmd : kCmds) {
    inputs["in"].push_back(xls::Value(xls::SBits(cmd.en, 32)));
    inputs["in"].push_back(xls::Value(xls::SBits(cmd.plane, 32)));
    inputs["in"].push_back(xls::Value(xls::SBits(cmd.val, 32)));
    outputs["out"].push_back(xls::Value(xls::SBits(-100, 32)));
    if (cmd.en != 0) {
      if (prev_plane != cmd.plane) {
        need_clear = 1;
        acc = 0;
        prev_plane = cmd.plane;
      }
      int base = need_clear ? 0 : acc;
      need_clear = 0;
      acc = base + cmd.val;
      outputs["out"].push_back(xls::Value(xls::SBits(acc, 32)));
    }
  }

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/1,
           /*max_ticks=*/300);
}

TEST_P(TranslatorProcTest_OldFSMOnly,
       ConditionalCalleeWithPipelinedLoopAndStaticLocals) {
  const std::string content = R"(
    void correlate(int plane, int first, int last, int val,
                   int& auto_acc, int& cross_acc) {
      static int prev_plane = 3;
      static int init_cross = 0;
      static int delay_valid = 0;
      int init_acc = first && (prev_plane != plane);
      if (init_acc) {
        init_cross = 1;
        auto_acc = 0;
      }
      if (first) {
        prev_plane = plane;
      }
      if (last) {
        prev_plane = 3;
      }
      int valid = 1;
      #pragma hls_pipeline_init_interval 1
      while (valid || (last && delay_valid)) {
        int fire = delay_valid;
        delay_valid = valid;
        if (fire) {
          static int pipe_en = 0;
          pipe_en = 1;
          #pragma hls_pipeline_init_interval 1
          for (int k = 0; k < 2; ++k) {
            cross_acc = (init_cross ? 0 : cross_acc) + val;
            init_cross = 0;
            if (pipe_en) {
              auto_acc += val * 2;
            }
          }
        }
        valid = 0;
      }
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in, __xls_channel<int>& out) {
      static int auto_acc = 0;
      static int cross_acc = 0;
      int en = in.read();
      int plane = in.read();
      #pragma hls_pipeline_init_interval 1
      for (int x = 0; x < 3; ++x) {
        int val = in.read();
        #pragma hls_unroll yes
        for (int c = 0; c < 2; ++c) {
          if (c == 0) {
            (void)0;
          } else if (en != 0) {
            correlate(plane, x == 0, x == 2, val, auto_acc, cross_acc);
          }
        }
      }
      if (en != 0) {
        out.write(auto_acc * 1000 + cross_acc);
      }
    })";

  HLSBlock block_spec;
  block_spec.set_name("foo");
  {
    HLSChannel* ch_in = block_spec.add_channels();
    ch_in->set_name("in");
    ch_in->set_is_input(true);
    ch_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* ch_out = block_spec.add_channels();
    ch_out->set_name("out");
    ch_out->set_is_input(false);
    ch_out->set_type(CHANNEL_TYPE_FIFO);
  }

  struct PlaneRun {
    int en;
    int plane;
    int vals[3];
  };
  const PlaneRun kRuns[] = {
      {1, 0, {5, 6, 7}}, {1, 1, {1, 2, 3}}, {0, 1, {9, 9, 9}},
      {1, 2, {0, 0, 0}}, {1, 0, {4, 1, 2}},
  };

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  int auto_acc = 0;
  int cross_acc = 0;
  int prev_plane = 3;
  int init_cross = 0;
  int delay_valid = 0;
  int pipe_en = 0;
  for (const PlaneRun& run : kRuns) {
    inputs["in"].push_back(xls::Value(xls::SBits(run.en, 32)));
    inputs["in"].push_back(xls::Value(xls::SBits(run.plane, 32)));
    for (int x = 0; x < 3; ++x) {
      inputs["in"].push_back(xls::Value(xls::SBits(run.vals[x], 32)));
      if (run.en != 0) {
        int init_acc = (x == 0) && (prev_plane != run.plane);
        if (init_acc) {
          init_cross = 1;
          auto_acc = 0;
        }
        if (x == 0) {
          prev_plane = run.plane;
        }
        if (x == 2) {
          prev_plane = 3;
        }
        int valid = 1;
        while (valid || ((x == 2) && delay_valid)) {
          int fire = delay_valid;
          delay_valid = valid;
          if (fire) {
            pipe_en = 1;
            for (int k = 0; k < 2; ++k) {
              cross_acc = (init_cross ? 0 : cross_acc) + run.vals[x];
              init_cross = 0;
              if (pipe_en) {
                auto_acc += run.vals[x] * 2;
              }
            }
          }
          valid = 0;
        }
      }
    }
    if (run.en != 0) {
      outputs["out"].push_back(
          xls::Value(xls::SBits(auto_acc * 1000 + cross_acc, 32)));
    }
  }

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/1,
           /*max_ticks=*/400);
}

TEST_P(TranslatorProcTest, ShortCircuitNonblockingReadControlsLoopExit) {
  // The read in the exit check must not run once `count < limit` is false,
  // so the third value is left for the second activation. The check is in the
  // loop body so that the pipelined loop stays in a single slice.
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& limit_in,
             __xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int limit = limit_in.read();
      int count = 0;
      int sum = 0;
      int value = 0;
      #pragma hls_pipeline_init_interval 1
      for (;;) {
        if (!(count < limit && in.nb_read(value))) {
          break;
        }
        sum += value;
        ++count;
      }
      out.write(sum * 100 + count);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* limit_channel = block_spec.add_channels();
    limit_channel->set_name("limit_in");
    limit_channel->set_is_input(true);
    limit_channel->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_in = block_spec.add_channels();
    channel_in->set_name("in");
    channel_in->set_is_input(true);
    channel_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_out = block_spec.add_channels();
    channel_out->set_name("out");
    channel_out->set_is_input(false);
    channel_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["limit_in"] = {xls::Value(xls::SBits(2, 32)),
                        xls::Value(xls::SBits(1, 32))};
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(7, 32)),
                  xls::Value(xls::SBits(9, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits((5 + 7) * 100 + 2, 32)),
                    xls::Value(xls::SBits(9 * 100 + 1, 32))};

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/2);
}

TEST_P(TranslatorProcTest, ShortCircuitStaticUpdateInRightOperand) {
  // The static is only incremented in activations where the left operand of
  // && is true.
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out) {
      static int updates = 0;
      const int x = in.read();
      const bool updated = (x > 0) && (++updates > 0);
      out.write(updates * 10 + (updated ? 1 : 0));
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* channel_in = block_spec.add_channels();
    channel_in->set_name("in");
    channel_in->set_is_input(true);
    channel_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_out = block_spec.add_channels();
    channel_out->set_name("out");
    channel_out->set_is_input(false);
    channel_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(0, 32)),
                  xls::Value(xls::SBits(2, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(11, 32)),
                    xls::Value(xls::SBits(10, 32)),
                    xls::Value(xls::SBits(21, 32))};

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/3);
}

TEST_P(TranslatorProcTest, ShortCircuitBlockingWriteInRightOperand) {
  // The write in the right operand of && only happens when x > 0.
  const std::string content = R"(
    #include "/xls_builtin.h"

    static bool Forward(__xls_channel<int>& channel, int value) {
      channel.write(value);
      return true;
    }

    #pragma hls_top
    void foo(__xls_channel<int>& in,
             __xls_channel<int>& out,
             __xls_channel<int>& done) {
      const int x = in.read();
      const bool forwarded = (x > 0) && Forward(out, x);
      done.write(forwarded ? 1 : 0);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* channel_in = block_spec.add_channels();
    channel_in->set_name("in");
    channel_in->set_is_input(true);
    channel_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_out = block_spec.add_channels();
    channel_out->set_name("out");
    channel_out->set_is_input(false);
    channel_out->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* done_channel = block_spec.add_channels();
    done_channel->set_name("done");
    done_channel->set_is_input(false);
    done_channel->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {xls::Value(xls::SBits(3, 32)), xls::Value(xls::SBits(0, 32)),
                  xls::Value(xls::SBits(4, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {xls::Value(xls::SBits(3, 32)),
                    xls::Value(xls::SBits(4, 32))};
  outputs["done"] = {xls::Value(xls::SBits(1, 32)),
                     xls::Value(xls::SBits(0, 32)),
                     xls::Value(xls::SBits(1, 32))};

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/3);
}

TEST_P(TranslatorProcTest, ShortCircuitOrBlockingReadInRightOperand) {
  // When the left operand of || is true the blocking read is skipped, so
  // the single value on `in` is consumed by the second activation.
  const std::string content = R"(
    #include "/xls_builtin.h"

    #pragma hls_top
    void foo(__xls_channel<int>& select_in,
             __xls_channel<int>& in,
             __xls_channel<int>& out) {
      const int select = select_in.read();
      const bool accepted = (select != 0) || (in.read() == 5);
      out.write(accepted ? 1 : 0);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("foo");

    HLSChannel* select_channel = block_spec.add_channels();
    select_channel->set_name("select_in");
    select_channel->set_is_input(true);
    select_channel->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_in = block_spec.add_channels();
    channel_in->set_name("in");
    channel_in->set_is_input(true);
    channel_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_out = block_spec.add_channels();
    channel_out->set_name("out");
    channel_out->set_is_input(false);
    channel_out->set_type(CHANNEL_TYPE_FIFO);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["select_in"] = {
      xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(0, 32)),
      xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(1, 32))};
  inputs["in"] = {xls::Value(xls::SBits(5, 32)), xls::Value(xls::SBits(4, 32))};

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
      xls::Value(xls::SBits(0, 32)), xls::Value(xls::SBits(1, 32))};

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/4);
}

TEST_P(TranslatorProcTest,
       LoopValueProducedBeforeIntraLoopTransitionConsumedAfterLoop) {
  // Repro for b/592635524: `x` is produced inside the loop before an
  // intra-loop activation transition (the second `in.read()`) and only consumed
  // after the loop.
  const std::string content = R"(
    #include "/xls_builtin.h"

    template <typename T>
    using InCh = __xls_channel<T, __xls_channel_dir_In>;
    template <typename T>
    using OutCh = __xls_channel<T, __xls_channel_dir_Out>;

    #pragma hls_top
    void Run(InCh<int>& in, OutCh<int>& out) {
      int x = 0;

      #pragma hls_pipeline_init_interval 1
      for (int i = 0; i < 2; ++i) {
        x = in.read() + 1000;
        int dummy = in.read();
        out.write(dummy);
      }

      out.write(x);
    })";

  HLSBlock block_spec;
  {
    block_spec.set_name("Run");

    HLSChannel* channel_in = block_spec.add_channels();
    channel_in->set_name("in");
    channel_in->set_is_input(true);
    channel_in->set_type(CHANNEL_TYPE_FIFO);

    HLSChannel* channel_out = block_spec.add_channels();
    channel_out->set_name("out");
    channel_out->set_is_input(false);
    channel_out->set_type(CHANNEL_TYPE_FIFO);
    channel_out->set_depth(0);
  }

  absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
  inputs["in"] = {
      xls::Value(xls::SBits(5, 32)),  xls::Value(xls::SBits(3, 32)),
      xls::Value(xls::SBits(4, 32)),  xls::Value(xls::SBits(8, 32)),
      xls::Value(xls::SBits(9, 32)),  xls::Value(xls::SBits(10, 32)),
      xls::Value(xls::SBits(12, 32)), xls::Value(xls::SBits(7, 32)),
  };

  absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
  outputs["out"] = {
      xls::Value(xls::SBits(3, 32)),    xls::Value(xls::SBits(8, 32)),
      xls::Value(xls::SBits(1004, 32)), xls::Value(xls::SBits(10, 32)),
      xls::Value(xls::SBits(7, 32)),    xls::Value(xls::SBits(1012, 32)),
  };

  ProcTest(content, block_spec, inputs, outputs, /*min_ticks=*/2);
}

TEST_P(TranslatorProcTest_NewFSMOnly, MutexElseBranchAfterPriorLoopAndIfChain) {
  const std::string content = R"(
       class Block {
        public:
         __xls_channel<int, __xls_channel_dir_In>& prefix_in;
         __xls_channel<int, __xls_channel_dir_In>& data_in;
         __xls_channel<int, __xls_channel_dir_In>& extra_in;
         __xls_channel<int, __xls_channel_dir_Out>& data_out;

         #pragma hls_top
         void Run() {
           static int mode = 0;
           int prefix = 0;
           [[hls_pipeline_init_interval(1)]]
           for (int i = 0; i < 2; ++i) {
             prefix += prefix_in.read();
           }

           int acc = prefix;
           if (mode == 0) {
             [[hls_pipeline_init_interval(1)]]
             for (int i = 0; i < 3; ++i) {
               int v = data_in.read();
               acc += v;
               if (v == 0) {
                 break;
               }
             }
             mode = 1;
           } else if (mode == 1) {
             int a = data_in.read();
             if (a != 0) {
               __xlscc_activation_barrier</*conditional=*/true>();
               acc += a + extra_in.read();
             }
             mode = 2;
           } else {
             acc += data_in.read() * 10;
             mode = 0;
           }
           data_out.write(acc);
         }
       };)";

  absl::flat_hash_set<std::string> direct_in_channels_by_name;
  BuildTestIR(content, /*block_spec=*/std::nullopt,
              /* top_level_init_interval = */ 1,
              /*top_class_name=*/"", direct_in_channels_by_name);

  XLS_ASSERT_OK(RunBasicOptimization(package_.get()));

  {
    absl::flat_hash_map<std::string, std::list<xls::Value>> inputs;
    inputs["prefix_in"] = {
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(2, 32)),
        xls::Value(xls::SBits(2, 32)), xls::Value(xls::SBits(3, 32)),
        xls::Value(xls::SBits(1, 32)), xls::Value(xls::SBits(1, 32)),
    };
    inputs["data_in"] = {
        // mode == 0: loop reads 4, 0 -> acc = 3 + 4 = 7
        xls::Value(xls::SBits(4, 32)),
        xls::Value(xls::SBits(0, 32)),
        // mode == 1: reads a = 6 (!= 0), barrier, extra_in = 7 -> acc = 18
        xls::Value(xls::SBits(6, 32)),
        // mode == 2: reads 5 -> acc = 2 + 50 = 52
        xls::Value(xls::SBits(5, 32)),
    };
    inputs["extra_in"] = {
        xls::Value(xls::SBits(7, 32)),
    };

    absl::flat_hash_map<std::string, std::list<xls::Value>> outputs;
    outputs["data_out"] = {
        xls::Value(xls::SBits(7, 32)),
        xls::Value(xls::SBits(18, 32)),
        xls::Value(xls::SBits(52, 32)),
    };
    ProcTest(content, /*block_spec=*/std::nullopt, inputs, outputs,
             /*min_ticks=*/8);
  }
}

}  // namespace

}  // namespace xlscc
