// Copyright 2023 The XLS Authors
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

#include "xls/passes/ram_rewrite_pass.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/interpreter/channel_queue.h"
#include "xls/interpreter/interpreter_proc_runtime.h"
#include "xls/interpreter/serial_proc_runtime.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/optimization_pass_pipeline.h"
#include "xls/passes/pass_base.h"

namespace xls {
namespace {

namespace m = xls::op_matchers;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class RamRewritePassTest : public IrTestBase {
 protected:
  RamRewritePassTest() = default;

  absl::StatusOr<bool> Run(Package* p,
                           absl::Span<RamRewrite const> ram_rewrites) {
    PassResults results;
    OptimizationContext context;
    OptimizationPassOptions options;
    options.ram_rewrites = ram_rewrites;
    return CreateOptimizationPassPipeline()->Run(p, options, &results, context);
  }

  std::unique_ptr<TokenlessProcBuilder> MakeProcBuilder(Package* p,
                                                        std::string_view name) {
    return std::make_unique<TokenlessProcBuilder>(
        /*name=*/name, /*token_name=*/"tok",
        /*package=*/p, /*should_verify=*/true);
  }

  absl::StatusOr<SendChannelRef> CreateOutputToRam(
      std::string_view name, Type* type, ChannelStrictness strictness,
      Package* p, std::optional<Proc*> proc_scope) {
    if (proc_scope.has_value()) {
      return proc_scope.value()->AddOutputChannel(
          name, type, ChannelKind::kStreaming, FlowControl::kReadyValid,
          strictness);
    }
    return p->CreateStreamingChannel(
        name, ChannelOps::kSendOnly, type, /*initial_values=*/{},
        /*fifo_config=*/{}, FlowControl::kReadyValid, strictness);
  }

  absl::StatusOr<ReceiveChannelRef> CreateInputFromRam(
      std::string_view name, Type* type, ChannelStrictness strictness,
      Package* p, std::optional<Proc*> proc_scope) {
    if (proc_scope.has_value()) {
      return proc_scope.value()->AddInputChannel(
          name, type, ChannelKind::kStreaming, FlowControl::kReadyValid,
          strictness);
    }
    return p->CreateStreamingChannel(
        name, ChannelOps::kReceiveOnly, type, /*initial_values=*/{},
        /*fifo_config=*/{}, /*flow_control=*/FlowControl::kReadyValid,
        /*strictness=*/strictness);
  }

  struct RamChannels {
    SendChannelRef read_req;
    ReceiveChannelRef read_resp;
    SendChannelRef write_req;
    ReceiveChannelRef write_resp;
  };
  absl::StatusOr<RamChannels> MakeAbstractRam(
      Package* p, const RamConfig& config, std::string_view name_prefix,
      Type* data_type, ChannelStrictness strictness = kDefaultChannelStrictness,
      std::optional<Proc*> proc_scope = std::nullopt) {
    int64_t data_width = data_type->GetFlatBitCount();
    if (config.kind != RamKind::kAbstract) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "RAM must be abstract kind, got %s.", RamKindToString(config.kind)));
    }
    Type* addr_type = p->GetBitsType(config.addr_width());
    Type* mask_type = GetMaskType(p, config.mask_width(data_width));

    Type* read_req_type =
        p->GetTupleType(std::vector<Type*>{addr_type, mask_type});
    Type* read_resp_type = p->GetTupleType(std::vector<Type*>{data_type});
    Type* write_req_type =
        p->GetTupleType(std::vector<Type*>{addr_type, data_type, mask_type});
    Type* write_resp_type = p->GetTupleType(std::vector<Type*>{});

    XLS_ASSIGN_OR_RETURN(
        SendChannelRef read_req,
        CreateOutputToRam(absl::StrCat(name_prefix, "_read_req"), read_req_type,
                          strictness, p, proc_scope));
    XLS_ASSIGN_OR_RETURN(
        ReceiveChannelRef read_resp,
        CreateInputFromRam(absl::StrCat(name_prefix, "_read_resp"),
                           read_resp_type, strictness, p, proc_scope));
    XLS_ASSIGN_OR_RETURN(
        SendChannelRef write_req,
        CreateOutputToRam(absl::StrCat(name_prefix, "_write_req"),
                          write_req_type, strictness, p, proc_scope));
    XLS_ASSIGN_OR_RETURN(
        ReceiveChannelRef write_resp,
        CreateInputFromRam(absl::StrCat(name_prefix, "_write_resp"),
                           write_resp_type, strictness, p, proc_scope));
    return RamChannels{
        .read_req = read_req,
        .read_resp = read_resp,
        .write_req = write_req,
        .write_resp = write_resp,
    };
  }
};

TEST_F(RamRewritePassTest, NoRamRewrites) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config{.kind = RamKind::kAbstract,
                   .depth = 1024,
                   .word_partition_size = std::nullopt,
                   .initial_value = std::nullopt};
  XLS_ASSERT_OK_AND_ASSIGN(RamChannels channels,
                           MakeAbstractRam(p.get(), config, "ram",
                                           /*data_type=*/p->GetBitsType(32)));
  pb->Send(BSendChannelRef(channels.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));
  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  XLS_EXPECT_OK(Run(p.get(), {}));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 4);
  EXPECT_THAT(p->GetChannel("ram_read_req").value(),
              m::ChannelWithType("(bits[10], ())"));
  EXPECT_THAT(p->GetChannel("ram_read_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_write_req").value(),
              m::ChannelWithType("(bits[10], bits[32], ())"));
  EXPECT_THAT(p->GetChannel("ram_write_resp").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1RWRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32),
                      /*strictness=*/ChannelStrictness::kTotalOrder));

  pb->Send(BSendChannelRef(channels.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 3);
  EXPECT_THAT(
      p->GetChannel("ram_1rw_req").value(),
      m::ChannelWithType("(bits[10], bits[32], (), (), bits[1], bits[1])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1RWRewriteDataIsTuple) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/
                      p->GetTupleType({p->GetBitsType(32), p->GetBitsType(1)}),
                      ChannelStrictness::kTotalOrder));
  pb->Send(BSendChannelRef(channels.read_req), pb->Literal(Value::Tuple({
                                                   Value(UBits(0, 10)),  // addr
                                                   Value::Tuple({})      // mask
                                               })));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple({
               Value(UBits(0, 10)),                                      // addr
               Value::Tuple({Value(UBits(0, 32)), Value(UBits(0, 1))}),  // data
               Value::Tuple({}),                                         // mask
           })));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 3);
  EXPECT_THAT(p->GetChannel("ram_1rw_req").value(),
              m::ChannelWithType(
                  "(bits[10], (bits[32], bits[1]), (), (), bits[1], bits[1])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_resp").value(),
              m::ChannelWithType("((bits[32], bits[1]))"));
  EXPECT_THAT(p->GetChannel("ram_1rw_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1RWWithMaskRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = 8,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder));

  pb->Send(
      BSendChannelRef(channels.read_req),
      pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value(UBits(0xf, 4))})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value(UBits(0, 32)),
                                     Value(UBits(0xf, 4))})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 3);
  EXPECT_THAT(p->GetChannel("ram_1rw_req").value(),
              m::ChannelWithType(
                  "(bits[10], bits[32], bits[4], bits[4], bits[1], bits[1])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, MultipleAbstractTo1RWRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto abstract0_ram_channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract0",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder));
  auto& [ram_abstract0_read_req, ram_abstract0_read_resp,
         ram_abstract0_write_req, ram_abstract0_write_resp] =
      abstract0_ram_channels;
  XLS_ASSERT_OK_AND_ASSIGN(
      auto abstract1_ram_channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract1",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder));
  auto& [ram_abstract1_read_req, ram_abstract1_read_resp,
         ram_abstract1_write_req, ram_abstract1_write_resp] =
      abstract1_ram_channels;

  pb->Send(BSendChannelRef(ram_abstract0_read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(ram_abstract0_read_resp));
  pb->Send(BSendChannelRef(ram_abstract0_write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(ram_abstract0_write_resp));

  pb->Send(BSendChannelRef(ram_abstract1_read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(ram_abstract1_read_resp));
  pb->Send(BSendChannelRef(ram_abstract1_write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(ram_abstract1_write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical =
              absl::flat_hash_map<std::string, std::string>{
                  {"abstract_read_req", "ram_abstract0_read_req"},
                  {"abstract_read_resp", "ram_abstract0_read_resp"},
                  {"abstract_write_req", "ram_abstract0_write_req"},
                  {"write_completion", "ram_abstract0_write_resp"},
              },
          .to_config = config_1rw,
          .to_name_prefix = "ram_1rw_0",
          .proc_name = std::nullopt,
      },
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical =
              absl::flat_hash_map<std::string, std::string>{
                  {"abstract_read_req", "ram_abstract1_read_req"},
                  {"abstract_read_resp", "ram_abstract1_read_resp"},
                  {"abstract_write_req", "ram_abstract1_write_req"},
                  {"write_completion", "ram_abstract1_write_resp"},
              },
          .to_config = config_1rw,
          .to_name_prefix = "ram_1rw_1",
          .proc_name = std::nullopt,
      }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 6);
  EXPECT_THAT(
      p->GetChannel("ram_1rw_0_req").value(),
      m::ChannelWithType("(bits[10], bits[32], (), (), bits[1], bits[1])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_0_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_0_write_completion").value(),
              m::ChannelWithType("()"));
  EXPECT_THAT(
      p->GetChannel("ram_1rw_1_req").value(),
      m::ChannelWithType("(bits[10], bits[32], (), (), bits[1], bits[1])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_1_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_1_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1RWRewriteWithWidthMismatch) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32)));

  pb->Send(BSendChannelRef(channels.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  // Change depth, pass should fail because address field doesn't match
  // expectation.
  config_abstract.depth = 4096;
  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(
      Run(p.get(), ram_rewrites),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr(
                   "Expected addr (tuple read_req element 0 of 2) to have type "
                   "bits[12], got bits[10]")));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1R1WRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32)));

  pb->Send(BSendChannelRef(channels.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 4);
  EXPECT_THAT(p->GetChannel("ram_1r1w_read_req").value(),
              m::ChannelWithType("(bits[10], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_read_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_write_req").value(),
              m::ChannelWithType("(bits[10], bits[32], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1R1WRewriteDataIsTuple) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(
          p.get(), config_abstract, "ram_abstract",
          /*data_type=*/
          p->GetTupleType({p->GetBitsType(32), p->GetBitsType(32)})));

  pb->Send(BSendChannelRef(channels.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)),
                Value::Tuple({Value(UBits(0, 32)), Value(UBits(0, 32))}),
                Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 4);
  EXPECT_THAT(p->GetChannel("ram_1r1w_read_req").value(),
              m::ChannelWithType("(bits[10], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_read_resp").value(),
              m::ChannelWithType("((bits[32], bits[32]))"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_write_req").value(),
              m::ChannelWithType("(bits[10], (bits[32], bits[32]), ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1R1WWithMaskRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = 8,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32)));

  pb->Send(
      BSendChannelRef(channels.read_req),
      pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value(UBits(0xf, 4))})));
  pb->Receive(BReceiveChannelRef(channels.read_resp));
  pb->Send(BSendChannelRef(channels.write_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value(UBits(0, 32)),
                                     Value(UBits(0xf, 4))})));
  pb->Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 4);
  EXPECT_THAT(p->GetChannel("ram_1r1w_read_req").value(),
              m::ChannelWithType("(bits[10], bits[4])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_read_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_write_req").value(),
              m::ChannelWithType("(bits[10], bits[32], bits[4])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, MultipleAbstractTo1R1WRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels0,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract0",
                      /*data_type=*/p->GetBitsType(32)));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels1,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract1",
                      /*data_type=*/p->GetBitsType(32)));

  pb->Send(BSendChannelRef(channels0.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels0.read_resp));
  pb->Send(BSendChannelRef(channels0.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels0.write_resp));

  pb->Send(BSendChannelRef(channels1.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels1.read_resp));
  pb->Send(BSendChannelRef(channels1.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels1.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical =
              absl::flat_hash_map<std::string, std::string>{
                  {"abstract_read_req", "ram_abstract0_read_req"},
                  {"abstract_read_resp", "ram_abstract0_read_resp"},
                  {"abstract_write_req", "ram_abstract0_write_req"},
                  {"write_completion", "ram_abstract0_write_resp"},
              },
          .to_config = config_1r1w,
          .to_name_prefix = "ram_1r1w_0",
          .proc_name = std::nullopt,
      },
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical =
              absl::flat_hash_map<std::string, std::string>{
                  {"abstract_read_req", "ram_abstract1_read_req"},
                  {"abstract_read_resp", "ram_abstract1_read_resp"},
                  {"abstract_write_req", "ram_abstract1_write_req"},
                  {"write_completion", "ram_abstract1_write_resp"},
              },
          .to_config = config_1r1w,
          .to_name_prefix = "ram_1r1w_1",
          .proc_name = std::nullopt,
      }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 8);
  EXPECT_THAT(p->GetChannel("ram_1r1w_0_read_req").value(),
              m::ChannelWithType("(bits[10], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_0_read_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_0_write_req").value(),
              m::ChannelWithType("(bits[10], bits[32], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_0_write_completion").value(),
              m::ChannelWithType("()"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_read_req").value(),
              m::ChannelWithType("(bits[10], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_read_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_write_req").value(),
              m::ChannelWithType("(bits[10], bits[32], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, MultipleAbstractTo1RWAnd1R1WRewrite) {
  auto p = std::make_unique<Package>(TestName());
  auto pb = MakeProcBuilder(p.get(), "p");
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels0,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract0",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels1,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract1",
                      /*data_type=*/p->GetBitsType(32)));

  pb->Send(BSendChannelRef(channels0.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels0.read_resp));
  pb->Send(BSendChannelRef(channels0.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels0.write_resp));

  pb->Send(BSendChannelRef(channels1.read_req),
           pb->Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels1.read_resp));
  pb->Send(BSendChannelRef(channels1.write_req),
           pb->Literal(Value::Tuple(
               {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb->Receive(BReceiveChannelRef(channels1.write_resp));

  XLS_ASSERT_OK(pb->Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("p"));

  std::vector<RamRewrite> ram_rewrites{
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical =
              absl::flat_hash_map<std::string, std::string>{
                  {"abstract_read_req", "ram_abstract0_read_req"},
                  {"abstract_read_resp", "ram_abstract0_read_resp"},
                  {"abstract_write_req", "ram_abstract0_write_req"},
                  {"write_completion", "ram_abstract0_write_resp"},
              },
          .to_config = config_1rw,
          .to_name_prefix = "ram_1rw_0",
          .proc_name = std::nullopt,
      },
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical =
              absl::flat_hash_map<std::string, std::string>{
                  {"abstract_read_req", "ram_abstract1_read_req"},
                  {"abstract_read_resp", "ram_abstract1_read_resp"},
                  {"abstract_write_req", "ram_abstract1_write_req"},
                  {"write_completion", "ram_abstract1_write_resp"},
              },
          .to_config = config_1r1w,
          .to_name_prefix = "ram_1r1w_1",
          .proc_name = std::nullopt,
      }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(p->channels().size(), 7);
  EXPECT_THAT(
      p->GetChannel("ram_1rw_0_req").value(),
      m::ChannelWithType("(bits[10], bits[32], (), (), bits[1], bits[1])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_0_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1rw_0_write_completion").value(),
              m::ChannelWithType("()"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_read_req").value(),
              m::ChannelWithType("(bits[10], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_read_resp").value(),
              m::ChannelWithType("(bits[32])"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_write_req").value(),
              m::ChannelWithType("(bits[10], bits[32], ())"));
  EXPECT_THAT(p->GetChannel("ram_1r1w_1_write_completion").value(),
              m::ChannelWithType("()"));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1RWRewriteProcScoped) {
  auto p = std::make_unique<Package>(TestName());
  TokenlessProcBuilder pb(NewStyleProc(), TestName(), "tkn", p.get());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder, pb.proc()));

  pb.Send(BSendChannelRef(channels.read_req),
          pb.Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.read_resp));
  pb.Send(BSendChannelRef(channels.write_req),
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));
  XLS_ASSERT_OK(p->SetTopByName(TestName()));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = proc->name(),
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));

  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_THAT(proc->GetSendChannelInterface("ram_1rw_req"),
              IsOkAndHolds(m::ChannelWithType(
                  "(bits[10], bits[32], (), (), bits[1], bits[1])")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1rw_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[32])")));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1R1WRewriteProcScoped) {
  auto p = std::make_unique<Package>(TestName());
  TokenlessProcBuilder pb(NewStyleProc(), TestName(), "tkn", p.get());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder, pb.proc()));

  pb.Send(BSendChannelRef(channels.read_req),
          pb.Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.read_resp));
  pb.Send(BSendChannelRef(channels.write_req),
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));
  XLS_ASSERT_OK(p->SetTopByName(TestName()));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = proc->name(),
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));

  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_THAT(proc->GetSendChannelInterface("ram_1r1w_read_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[10], ())")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1r1w_read_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[32])")));

  EXPECT_THAT(proc->GetSendChannelInterface("ram_1r1w_write_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[10], bits[32], ())")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1r1w_write_completion"),
              IsOkAndHolds(m::ChannelWithType("()")));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1RWRewriteProcScopedDefaultTop) {
  auto p = std::make_unique<Package>(TestName());
  TokenlessProcBuilder pb(NewStyleProc(), TestName(), "tkn", p.get());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder, pb.proc()));

  pb.Send(BSendChannelRef(channels.read_req),
          pb.Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.read_resp));
  pb.Send(BSendChannelRef(channels.write_req),
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));
  XLS_ASSERT_OK(p->SetTopByName(TestName()));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyPackage(p.get()));

  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(proc->interface().size(), 3);
  EXPECT_THAT(proc->GetSendChannelInterface("ram_1rw_req"),
              IsOkAndHolds(m::ChannelWithType(
                  "(bits[10], bits[32], (), (), bits[1], bits[1])")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1rw_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[32])")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1rw_write_completion"),
              IsOkAndHolds(m::ChannelWithType("()")));
}

TEST_F(RamRewritePassTest, SingleAbstractTo1R1WRewriteProcScopedDefaultTop) {
  auto p = std::make_unique<Package>(TestName());
  TokenlessProcBuilder pb(NewStyleProc(), TestName(), "tkn", p.get());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 1024,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(32),
                      ChannelStrictness::kTotalOrder, pb.proc()));

  pb.Send(BSendChannelRef(channels.read_req),
          pb.Literal(Value::Tuple({Value(UBits(0, 10)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.read_resp));
  pb.Send(BSendChannelRef(channels.write_req),
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 10)), Value(UBits(0, 32)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.write_resp));

  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc, pb.Build({}));
  XLS_ASSERT_OK(p->SetTopByName(TestName()));

  // Empty string proc_name should also default to top.
  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = "",
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_EXPECT_OK(VerifyPackage(p.get()));

  EXPECT_EQ(p->procs().size(), 1);
  EXPECT_EQ(proc->interface().size(), 4);
  EXPECT_THAT(proc->GetSendChannelInterface("ram_1r1w_read_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[10], ())")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1r1w_read_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[32])")));
  EXPECT_THAT(proc->GetSendChannelInterface("ram_1r1w_write_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[10], bits[32], ())")));
  EXPECT_THAT(proc->GetReceiveChannelInterface("ram_1r1w_write_completion"),
              IsOkAndHolds(m::ChannelWithType("()")));
}

TEST_F(RamRewritePassTest, ProcScopedDefaultTopRequiresTopProc) {
  auto p = std::make_unique<Package>(TestName());
  TokenlessProcBuilder pb(NewStyleProc(), "p", "tkn", p.get());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, pb.proc()));
  pb.Send(BSendChannelRef(channels.read_req),
          pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.read_resp));
  pb.Send(BSendChannelRef(channels.write_req),
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 4)), Value(UBits(0, 8)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.write_resp));
  XLS_ASSERT_OK(pb.Build({}).status());

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  PassResults results;
  OptimizationContext context;
  OptimizationPassOptions options;
  options.ram_rewrites = ram_rewrites;
  RamRewritePass pass;
  EXPECT_THAT(pass.Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("requires top to be a proc")));
}

TEST_F(RamRewritePassTest, MultiProcForwardedAbstractTo1RWRewrite) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  // Child proc owns all Send/Receive operations on the forwarded RAM channels
  // plus non-RAM input/output channels.
  TokenlessProcBuilder child_pb(NewStyleProc(), "child", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * child_in,
      child_pb.proc()->AddInputChannel(
          "c_in", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels child_ram,
      MakeAbstractRam(p.get(), config_abstract, "c_ram",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, child_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * child_out,
      child_pb.proc()->AddOutputChannel(
          "c_out", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));

  // Child writes the incoming value to address 3, waits for write completion,
  // then reads back address 3 and sends it to `c_out`.
  BValue data = child_pb.Receive(BReceiveChannelRef(child_in));
  BValue addr = child_pb.Literal(UBits(3, 4));
  BValue empty_mask = child_pb.Literal(Value::Tuple({}));
  child_pb.Send(BSendChannelRef(child_ram.write_req),
                child_pb.Tuple({addr, data, empty_mask}));
  child_pb.Receive(BReceiveChannelRef(child_ram.write_resp));
  child_pb.Send(BSendChannelRef(child_ram.read_req),
                child_pb.Tuple({addr, empty_mask}));
  BValue resp = child_pb.Receive(BReceiveChannelRef(child_ram.read_resp));
  child_pb.Send(BSendChannelRef(child_out), child_pb.TupleIndex(resp, 0));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * child, child_pb.Build({}));

  // Top proc has no local RAM Send/Receive nodes; it only forwards the RAM
  // channels and non-RAM channels to `child`.
  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_in,
      top_pb.proc()->AddInputChannel(
          "in_ch", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * top_out,
      top_pb.proc()->AddOutputChannel(
          "out_ch", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));

  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "child_inst",
              {top_in, std::get<SendChannelInterface*>(top_ram.read_req),
               std::get<ReceiveChannelInterface*>(top_ram.read_resp),
               std::get<SendChannelInterface*>(top_ram.write_req),
               std::get<ReceiveChannelInterface*>(top_ram.write_resp), top_out},
              child)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical =
          absl::flat_hash_map<std::string, std::string>{
              {"abstract_read_req", "ram_abstract_read_req"},
              {"abstract_read_resp", "ram_abstract_read_resp"},
              {"abstract_write_req", "ram_abstract_write_req"},
              {"write_completion", "ram_abstract_write_resp"},
          },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get()));

  EXPECT_EQ(p->procs().size(), 2);
  EXPECT_EQ(top->interface().size(), 5);
  EXPECT_EQ(child->interface().size(), 5);
  EXPECT_THAT(top->GetSendChannelInterface("ram_1rw_req"),
              IsOkAndHolds(m::ChannelWithType(
                  "(bits[4], bits[8], (), (), bits[1], bits[1])")));
  EXPECT_THAT(top->GetReceiveChannelInterface("ram_1rw_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[8])")));
  EXPECT_THAT(top->GetReceiveChannelInterface("ram_1rw_write_completion"),
              IsOkAndHolds(m::ChannelWithType("()")));
  EXPECT_THAT(child->GetSendChannelInterface("ram_1rw_req"),
              IsOkAndHolds(m::ChannelWithType(
                  "(bits[4], bits[8], (), (), bits[1], bits[1])")));
  EXPECT_THAT(child->GetReceiveChannelInterface("ram_1rw_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[8])")));
  EXPECT_THAT(child->GetReceiveChannelInterface("ram_1rw_write_completion"),
              IsOkAndHolds(m::ChannelWithType("()")));

  // Functionally simulate the rewritten multi-proc network with a simple 1RW
  // backing array.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  ChannelQueueManager& qm = runtime->queue_manager();
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * in_q,
                           qm.GetBoundaryQueueByName("in_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * out_q,
                           qm.GetBoundaryQueueByName("out_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * req_q,
                           qm.GetBoundaryQueueByName("ram_1rw_req"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * resp_q,
                           qm.GetBoundaryQueueByName("ram_1rw_resp"));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelQueue * wc_q,
      qm.GetBoundaryQueueByName("ram_1rw_write_completion"));

  XLS_ASSERT_OK(in_q->Write(Value(UBits(0x5a, 8))));
  std::vector<Value> mem(16, Value(UBits(0, 8)));
  for (int i = 0; i < 6 && out_q->IsEmpty(); ++i) {
    XLS_ASSERT_OK(runtime->Tick());
    while (!req_q->IsEmpty()) {
      Value req = req_q->Read().value();
      XLS_ASSERT_OK_AND_ASSIGN(uint64_t a, req.element(0).bits().ToUint64());
      bool we = req.element(4).bits().IsAllOnes();
      bool re = req.element(5).bits().IsAllOnes();
      ASSERT_NE(we, re);
      if (we) {
        mem[a] = req.element(1);
        XLS_ASSERT_OK(wc_q->Write(Value::Tuple({})));
      } else {
        XLS_ASSERT_OK(resp_q->Write(Value::Tuple({mem[a]})));
      }
    }
  }
  EXPECT_EQ(out_q->Read(), Value(UBits(0x5a, 8)));
}

TEST_F(RamRewritePassTest, MultiProcMultiLevelForwarded1RWAndMultipleRams) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 8,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  // Leaf proc accesses two separate RAMs forwarded across Top -> Mid -> Leaf.
  TokenlessProcBuilder leaf_pb(NewStyleProc(), "leaf", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels leaf_ram0,
      MakeAbstractRam(p.get(), config_abstract, "l_ram0",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, leaf_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels leaf_ram1,
      MakeAbstractRam(p.get(), config_abstract, "l_ram1",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, leaf_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * leaf_out,
      leaf_pb.proc()->AddOutputChannel(
          "l_out", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));

  // Add a colliding interface channel name in leaf to verify NameUniquer avoids
  // collisions on child procs.
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * leaf_in,
      leaf_pb.proc()->AddInputChannel(
          "ram0_1rw_req", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));

  BValue val = leaf_pb.Receive(BReceiveChannelRef(leaf_in));
  BValue addr = leaf_pb.Literal(UBits(2, 3));
  BValue empty_mask = leaf_pb.Literal(Value::Tuple({}));
  leaf_pb.Send(BSendChannelRef(leaf_ram0.write_req),
               leaf_pb.Tuple({addr, val, empty_mask}));
  leaf_pb.Receive(BReceiveChannelRef(leaf_ram0.write_resp));
  leaf_pb.Send(BSendChannelRef(leaf_ram0.read_req),
               leaf_pb.Tuple({addr, empty_mask}));
  BValue r0 = leaf_pb.TupleIndex(
      leaf_pb.Receive(BReceiveChannelRef(leaf_ram0.read_resp)), 0);

  leaf_pb.Send(
      BSendChannelRef(leaf_ram1.write_req),
      leaf_pb.Tuple(
          {addr, leaf_pb.Add(r0, leaf_pb.Literal(UBits(1, 8))), empty_mask}));
  leaf_pb.Receive(BReceiveChannelRef(leaf_ram1.write_resp));
  leaf_pb.Send(BSendChannelRef(leaf_ram1.read_req),
               leaf_pb.Tuple({addr, empty_mask}));
  BValue r1 = leaf_pb.TupleIndex(
      leaf_pb.Receive(BReceiveChannelRef(leaf_ram1.read_resp)), 0);
  leaf_pb.Send(BSendChannelRef(leaf_out), r1);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * leaf, leaf_pb.Build({}));

  // Mid proc forwards both RAM bundles and the data channels to `leaf`.
  TokenlessProcBuilder mid_pb(NewStyleProc(), "mid", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels mid_ram0,
      MakeAbstractRam(p.get(), config_abstract, "m_ram0",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, mid_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels mid_ram1,
      MakeAbstractRam(p.get(), config_abstract, "m_ram1",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, mid_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * mid_out,
      mid_pb.proc()->AddOutputChannel(
          "m_out", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * mid_in,
      mid_pb.proc()->AddInputChannel(
          "m_in", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK(
      mid_pb.proc()
          ->AddProcInstantiation(
              "leaf_inst",
              {std::get<SendChannelInterface*>(mid_ram0.read_req),
               std::get<ReceiveChannelInterface*>(mid_ram0.read_resp),
               std::get<SendChannelInterface*>(mid_ram0.write_req),
               std::get<ReceiveChannelInterface*>(mid_ram0.write_resp),
               std::get<SendChannelInterface*>(mid_ram1.read_req),
               std::get<ReceiveChannelInterface*>(mid_ram1.read_resp),
               std::get<SendChannelInterface*>(mid_ram1.write_req),
               std::get<ReceiveChannelInterface*>(mid_ram1.write_resp), mid_out,
               mid_in},
              leaf)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * mid, mid_pb.Build({}));

  // Top proc forwards both RAM bundles to `mid`.
  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram0,
      MakeAbstractRam(p.get(), config_abstract, "top_ram0",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram1,
      MakeAbstractRam(p.get(), config_abstract, "top_ram1",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * top_out,
      top_pb.proc()->AddOutputChannel(
          "out_ch", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_in,
      top_pb.proc()->AddInputChannel(
          "in_ch", p->GetBitsType(8), ChannelKind::kStreaming,
          FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "mid_inst",
              {std::get<SendChannelInterface*>(top_ram0.read_req),
               std::get<ReceiveChannelInterface*>(top_ram0.read_resp),
               std::get<SendChannelInterface*>(top_ram0.write_req),
               std::get<ReceiveChannelInterface*>(top_ram0.write_resp),
               std::get<SendChannelInterface*>(top_ram1.read_req),
               std::get<ReceiveChannelInterface*>(top_ram1.read_resp),
               std::get<SendChannelInterface*>(top_ram1.write_req),
               std::get<ReceiveChannelInterface*>(top_ram1.write_resp), top_out,
               top_in},
              mid)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical = {
              {"abstract_read_req", "top_ram0_read_req"},
              {"abstract_read_resp", "top_ram0_read_resp"},
              {"abstract_write_req", "top_ram0_write_req"},
              {"write_completion", "top_ram0_write_resp"},
          },
          .to_config = config_1rw,
          .to_name_prefix = "ram0_1rw",
          .proc_name = std::nullopt,
      },
      RamRewrite{
          .from_config = config_abstract,
          .from_channels_logical_to_physical = {
              {"abstract_read_req", "top_ram1_read_req"},
              {"abstract_read_resp", "top_ram1_read_resp"},
              {"abstract_write_req", "top_ram1_write_req"},
              {"write_completion", "top_ram1_write_resp"},
          },
          .to_config = config_1rw,
          .to_name_prefix = "ram1_1rw",
          .proc_name = std::nullopt,
      },
  };
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get()));

  EXPECT_EQ(top->interface().size(), 8);
  EXPECT_EQ(mid->interface().size(), 8);
  EXPECT_EQ(leaf->interface().size(), 8);

  // Functionally simulate Top -> Mid -> Leaf with two 1RW memories.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  ChannelQueueManager& qm = runtime->queue_manager();
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * in_q,
                           qm.GetBoundaryQueueByName("in_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * out_q,
                           qm.GetBoundaryQueueByName("out_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * req0_q,
                           qm.GetBoundaryQueueByName("ram0_1rw_req"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * resp0_q,
                           qm.GetBoundaryQueueByName("ram0_1rw_resp"));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelQueue * wc0_q,
      qm.GetBoundaryQueueByName("ram0_1rw_write_completion"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * req1_q,
                           qm.GetBoundaryQueueByName("ram1_1rw_req"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * resp1_q,
                           qm.GetBoundaryQueueByName("ram1_1rw_resp"));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelQueue * wc1_q,
      qm.GetBoundaryQueueByName("ram1_1rw_write_completion"));

  auto service_1rw = [](ChannelQueue* req_q, ChannelQueue* resp_q,
                        ChannelQueue* wc_q,
                        std::vector<Value>& mem) -> absl::Status {
    while (!req_q->IsEmpty()) {
      Value req = req_q->Read().value();
      XLS_ASSIGN_OR_RETURN(uint64_t a, req.element(0).bits().ToUint64());
      if (req.element(4).bits().IsAllOnes()) {
        mem[a] = req.element(1);
        XLS_RETURN_IF_ERROR(wc_q->Write(Value::Tuple({})));
      } else {
        XLS_RETURN_IF_ERROR(resp_q->Write(Value::Tuple({mem[a]})));
      }
    }
    return absl::OkStatus();
  };

  XLS_ASSERT_OK(in_q->Write(Value(UBits(41, 8))));
  std::vector<Value> mem0(8, Value(UBits(0, 8)));
  std::vector<Value> mem1(8, Value(UBits(0, 8)));
  for (int i = 0; i < 10 && out_q->IsEmpty(); ++i) {
    XLS_ASSERT_OK(runtime->Tick());
    XLS_ASSERT_OK(service_1rw(req0_q, resp0_q, wc0_q, mem0));
    XLS_ASSERT_OK(service_1rw(req1_q, resp1_q, wc1_q, mem1));
  }
  EXPECT_EQ(out_q->Read(), Value(UBits(42, 8)));
}

TEST_F(RamRewritePassTest, MultiProcSplitReadWrite1R1WRewrite) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;

  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});

  // Reader child only receives read_req and read_resp.
  TokenlessProcBuilder reader_pb(NewStyleProc(), "reader", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveChannelInterface * r_addr_in,
                           reader_pb.proc()->AddInputChannel(
                               "addr_in", addr_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * r_req,
      reader_pb.proc()->AddOutputChannel(
          "r_read_req", p->GetTupleType({addr_type, mask_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * r_resp,
      reader_pb.proc()->AddInputChannel(
          "r_read_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * r_data_out,
                           reader_pb.proc()->AddOutputChannel(
                               "data_out", data_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  BValue r_addr = reader_pb.Receive(BReceiveChannelRef(r_addr_in));
  reader_pb.Send(
      BSendChannelRef(r_req),
      reader_pb.Tuple({r_addr, reader_pb.Literal(Value::Tuple({}))}));
  BValue r_val =
      reader_pb.TupleIndex(reader_pb.Receive(BReceiveChannelRef(r_resp)), 0);
  reader_pb.Send(BSendChannelRef(r_data_out), r_val);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * reader, reader_pb.Build({}));

  // Writer child only receives write_req and write_resp.
  TokenlessProcBuilder writer_pb(NewStyleProc(), "writer", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * w_in,
      writer_pb.proc()->AddInputChannel(
          "w_in", p->GetTupleType({addr_type, data_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * w_req,
      writer_pb.proc()->AddOutputChannel(
          "w_write_req", p->GetTupleType({addr_type, data_type, mask_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * w_resp,
      writer_pb.proc()->AddInputChannel(
          "w_write_resp", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * w_done,
                           writer_pb.proc()->AddOutputChannel(
                               "w_done", addr_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  BValue w_pair = writer_pb.Receive(BReceiveChannelRef(w_in));
  BValue w_addr = writer_pb.TupleIndex(w_pair, 0);
  BValue w_data = writer_pb.TupleIndex(w_pair, 1);
  writer_pb.Send(
      BSendChannelRef(w_req),
      writer_pb.Tuple({w_addr, w_data, writer_pb.Literal(Value::Tuple({}))}));
  writer_pb.Receive(BReceiveChannelRef(w_resp));
  writer_pb.Send(BSendChannelRef(w_done), w_addr);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * writer, writer_pb.Build({}));

  // Top proc connects writer -> reader via an internal channel and splits the
  // RAM channels across writer and reader.
  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_in,
      top_pb.proc()->AddInputChannel(
          "in_ch", p->GetTupleType({addr_type, data_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * top_out,
                           top_pb.proc()->AddOutputChannel(
                               "out_ch", data_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract", data_type,
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  BChannelWithInterfaces written_addr =
      top_pb.AddChannel("written_addr", addr_type);

  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "writer_inst",
              {top_in, std::get<SendChannelInterface*>(top_ram.write_req),
               std::get<ReceiveChannelInterface*>(top_ram.write_resp),
               written_addr.ToChannelWithInterfaces().send_interface},
              writer)
          .status());
  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "reader_inst",
              {written_addr.ToChannelWithInterfaces().receive_interface,
               std::get<SendChannelInterface*>(top_ram.read_req),
               std::get<ReceiveChannelInterface*>(top_ram.read_resp), top_out},
              reader)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get()));

  EXPECT_EQ(reader->interface().size(), 4);
  EXPECT_THAT(reader->GetSendChannelInterface("ram_1r1w_read_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[4], ())")));
  EXPECT_THAT(reader->GetReceiveChannelInterface("ram_1r1w_read_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[8])")));
  EXPECT_EQ(writer->interface().size(), 4);
  EXPECT_THAT(writer->GetSendChannelInterface("ram_1r1w_write_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[4], bits[8], ())")));
  EXPECT_THAT(writer->GetReceiveChannelInterface("ram_1r1w_write_completion"),
              IsOkAndHolds(m::ChannelWithType("()")));

  // Functionally simulate writer -> 1R1W RAM -> reader.
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  ChannelQueueManager& qm = runtime->queue_manager();
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * in_q,
                           qm.GetBoundaryQueueByName("in_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * out_q,
                           qm.GetBoundaryQueueByName("out_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * rreq_q,
                           qm.GetBoundaryQueueByName("ram_1r1w_read_req"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * rresp_q,
                           qm.GetBoundaryQueueByName("ram_1r1w_read_resp"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * wreq_q,
                           qm.GetBoundaryQueueByName("ram_1r1w_write_req"));
  XLS_ASSERT_OK_AND_ASSIGN(
      ChannelQueue * wc_q,
      qm.GetBoundaryQueueByName("ram_1r1w_write_completion"));

  XLS_ASSERT_OK(
      in_q->Write(Value::Tuple({Value(UBits(5, 4)), Value(UBits(0xab, 8))})));
  std::vector<Value> mem(16, Value(UBits(0, 8)));
  for (int i = 0; i < 8 && out_q->IsEmpty(); ++i) {
    XLS_ASSERT_OK(runtime->Tick());
    while (!wreq_q->IsEmpty()) {
      Value req = wreq_q->Read().value();
      XLS_ASSERT_OK_AND_ASSIGN(uint64_t a, req.element(0).bits().ToUint64());
      mem[a] = req.element(1);
      XLS_ASSERT_OK(wc_q->Write(Value::Tuple({})));
    }
    while (!rreq_q->IsEmpty()) {
      Value req = rreq_q->Read().value();
      XLS_ASSERT_OK_AND_ASSIGN(uint64_t a, req.element(0).bits().ToUint64());
      XLS_ASSERT_OK(rresp_q->Write(Value::Tuple({mem[a]})));
    }
  }
  EXPECT_EQ(out_q->Read(), Value(UBits(0xab, 8)));
}

TEST_F(RamRewritePassTest, MultiProcPreservesFlopKind) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  TokenlessProcBuilder child_pb(NewStyleProc(), "child", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels child_ram,
      MakeAbstractRam(p.get(), config_abstract, "c_ram",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, child_pb.proc()));
  std::get<SendChannelInterface*>(child_ram.read_req)
      ->SetFlopKind(FlopKind::kFlop);
  std::get<SendChannelInterface*>(child_ram.write_req)
      ->SetFlopKind(FlopKind::kFlop);
  std::get<ReceiveChannelInterface*>(child_ram.read_resp)
      ->SetFlopKind(FlopKind::kSkid);
  child_pb.Send(
      BSendChannelRef(child_ram.read_req),
      child_pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  child_pb.Receive(BReceiveChannelRef(child_ram.read_resp));
  child_pb.Send(
      BSendChannelRef(child_ram.write_req),
      child_pb.Literal(Value::Tuple(
          {Value(UBits(0, 4)), Value(UBits(0, 8)), Value::Tuple({})})));
  child_pb.Receive(BReceiveChannelRef(child_ram.write_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * child, child_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  std::get<SendChannelInterface*>(top_ram.read_req)
      ->SetFlopKind(FlopKind::kFlop);
  std::get<SendChannelInterface*>(top_ram.write_req)
      ->SetFlopKind(FlopKind::kFlop);
  std::get<ReceiveChannelInterface*>(top_ram.read_resp)
      ->SetFlopKind(FlopKind::kSkid);
  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "child_inst",
              {std::get<SendChannelInterface*>(top_ram.read_req),
               std::get<ReceiveChannelInterface*>(top_ram.read_resp),
               std::get<SendChannelInterface*>(top_ram.write_req),
               std::get<ReceiveChannelInterface*>(top_ram.write_resp)},
              child)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get()));

  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * top_req,
                           top->GetSendChannelInterface("ram_1rw_req"));
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveChannelInterface * top_resp,
                           top->GetReceiveChannelInterface("ram_1rw_resp"));
  EXPECT_EQ(top_req->flop_kind(), FlopKind::kFlop);
  EXPECT_EQ(top_resp->flop_kind(), FlopKind::kSkid);

  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * child_req,
                           child->GetSendChannelInterface("ram_1rw_req"));
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveChannelInterface * child_resp,
                           child->GetReceiveChannelInterface("ram_1rw_resp"));
  EXPECT_EQ(child_req->flop_kind(), FlopKind::kFlop);
  EXPECT_EQ(child_resp->flop_kind(), FlopKind::kSkid);
}

TEST_F(RamRewritePassTest, MultiProcConflictingChildInstantiationsRejected) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  TokenlessProcBuilder child_pb(NewStyleProc(), "child", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels child_ram,
      MakeAbstractRam(p.get(), config_abstract, "c_ram",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, child_pb.proc()));
  child_pb.Send(
      BSendChannelRef(child_ram.read_req),
      child_pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  child_pb.Receive(BReceiveChannelRef(child_ram.read_resp));
  child_pb.Send(
      BSendChannelRef(child_ram.write_req),
      child_pb.Literal(Value::Tuple(
          {Value(UBits(0, 4)), Value(UBits(0, 8)), Value::Tuple({})})));
  child_pb.Receive(BReceiveChannelRef(child_ram.write_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * child, child_pb.Build({}));

  // Top instantiates `child` twice: once with the rewritten RAM and once with a
  // different RAM not in this rewrite.
  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels ram0,
      MakeAbstractRam(p.get(), config_abstract, "ram0",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels ram1,
      MakeAbstractRam(p.get(), config_abstract, "ram1",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK(top_pb.proc()
                    ->AddProcInstantiation(
                        "inst0",
                        {std::get<SendChannelInterface*>(ram0.read_req),
                         std::get<ReceiveChannelInterface*>(ram0.read_resp),
                         std::get<SendChannelInterface*>(ram0.write_req),
                         std::get<ReceiveChannelInterface*>(ram0.write_resp)},
                        child)
                    .status());
  XLS_ASSERT_OK(top_pb.proc()
                    ->AddProcInstantiation(
                        "inst1",
                        {std::get<SendChannelInterface*>(ram1.read_req),
                         std::get<ReceiveChannelInterface*>(ram1.read_resp),
                         std::get<SendChannelInterface*>(ram1.write_req),
                         std::get<ReceiveChannelInterface*>(ram1.write_resp)},
                        child)
                    .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram0_read_req"},
          {"abstract_read_resp", "ram0_read_resp"},
          {"abstract_write_req", "ram0_write_req"},
          {"write_completion", "ram0_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram0_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("binds different channels")));
}

TEST_F(RamRewritePassTest, MultiProcParentAndChildUseSame1R1WRam) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;

  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});

  // Child proc owns only the read half; parent proc owns the write half and
  // forwards the read half to `child`.
  TokenlessProcBuilder child_pb(NewStyleProc(), "reader", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(ReceiveChannelInterface * r_addr_in,
                           child_pb.proc()->AddInputChannel(
                               "addr_in", addr_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * r_req,
      child_pb.proc()->AddOutputChannel(
          "r_read_req", p->GetTupleType({addr_type, mask_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * r_resp,
      child_pb.proc()->AddInputChannel(
          "r_read_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * r_data_out,
                           child_pb.proc()->AddOutputChannel(
                               "data_out", data_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  BValue r_addr = child_pb.Receive(BReceiveChannelRef(r_addr_in));
  child_pb.Send(BSendChannelRef(r_req),
                child_pb.Tuple({r_addr, child_pb.Literal(Value::Tuple({}))}));
  BValue r_val =
      child_pb.TupleIndex(child_pb.Receive(BReceiveChannelRef(r_resp)), 0);
  child_pb.Send(BSendChannelRef(r_data_out), r_val);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * reader, child_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_in,
      top_pb.proc()->AddInputChannel(
          "in_ch", p->GetTupleType({addr_type, data_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * top_out,
                           top_pb.proc()->AddOutputChannel(
                               "out_ch", data_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract", data_type,
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  BChannelWithInterfaces written_addr =
      top_pb.AddChannel("written_addr", addr_type);

  BValue in_pair = top_pb.Receive(BReceiveChannelRef(top_in));
  BValue addr = top_pb.TupleIndex(in_pair, 0);
  BValue data = top_pb.TupleIndex(in_pair, 1);
  top_pb.Send(BSendChannelRef(top_ram.write_req),
              top_pb.Tuple({addr, data, top_pb.Literal(Value::Tuple({}))}));
  top_pb.Receive(BReceiveChannelRef(top_ram.write_resp));
  top_pb.Send(
      BSendChannelRef(written_addr.ToChannelWithInterfaces().send_interface),
      addr);

  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "reader_inst",
              {written_addr.ToChannelWithInterfaces().receive_interface,
               std::get<SendChannelInterface*>(top_ram.read_req),
               std::get<ReceiveChannelInterface*>(top_ram.read_resp), top_out},
              reader)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites), IsOkAndHolds(true));
  XLS_ASSERT_OK(VerifyPackage(p.get()));

  EXPECT_EQ(top->interface().size(), 6);
  EXPECT_EQ(reader->interface().size(), 4);
  EXPECT_THAT(reader->GetSendChannelInterface("ram_1r1w_read_req"),
              IsOkAndHolds(m::ChannelWithType("(bits[4], ())")));
  EXPECT_THAT(reader->GetReceiveChannelInterface("ram_1r1w_read_resp"),
              IsOkAndHolds(m::ChannelWithType("(bits[8])")));
}

TEST_F(RamRewritePassTest, MismatchedFlopKindOnMerged1RWRequestRejected) {
  auto p = std::make_unique<Package>(TestName());
  TokenlessProcBuilder pb(NewStyleProc(), "top_proc", "tkn", p.get());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels channels,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, pb.proc()));
  std::get<SendChannelInterface*>(channels.read_req)
      ->SetFlopKind(FlopKind::kFlop);
  std::get<SendChannelInterface*>(channels.write_req)
      ->SetFlopKind(FlopKind::kSkid);
  pb.Send(BSendChannelRef(channels.read_req),
          pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.read_resp));
  pb.Send(BSendChannelRef(channels.write_req),
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 4)), Value(UBits(0, 8)), Value::Tuple({})})));
  pb.Receive(BReceiveChannelRef(channels.write_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("mismatched flop_kind")));
}

TEST_F(RamRewritePassTest, DownstreamCircularProcInstantiationRejected) {
  auto p = std::make_unique<Package>(TestName());
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  // Build `top -> a -> b -> a`, a cycle that does not involve `top`.
  TokenlessProcBuilder a_pb(NewStyleProc(), "proc_a", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels a_ram,
      MakeAbstractRam(p.get(), config_abstract, "a_ram",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, a_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc_a, a_pb.Build({}));

  TokenlessProcBuilder b_pb(NewStyleProc(), "proc_b", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels b_ram,
      MakeAbstractRam(p.get(), config_abstract, "b_ram",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, b_pb.proc()));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * proc_b, b_pb.Build({}));

  XLS_ASSERT_OK(proc_a
                    ->AddProcInstantiation(
                        "b_inst",
                        {std::get<SendChannelInterface*>(a_ram.read_req),
                         std::get<ReceiveChannelInterface*>(a_ram.read_resp),
                         std::get<SendChannelInterface*>(a_ram.write_req),
                         std::get<ReceiveChannelInterface*>(a_ram.write_resp)},
                        proc_b)
                    .status());
  XLS_ASSERT_OK(proc_b
                    ->AddProcInstantiation(
                        "a_inst",
                        {std::get<SendChannelInterface*>(b_ram.read_req),
                         std::get<ReceiveChannelInterface*>(b_ram.read_resp),
                         std::get<SendChannelInterface*>(b_ram.write_req),
                         std::get<ReceiveChannelInterface*>(b_ram.write_resp)},
                        proc_a)
                    .status());

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract",
                      /*data_type=*/p->GetBitsType(8),
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "a_inst",
              {std::get<SendChannelInterface*>(top_ram.read_req),
               std::get<ReceiveChannelInterface*>(top_ram.read_resp),
               std::get<SendChannelInterface*>(top_ram.write_req),
               std::get<ReceiveChannelInterface*>(top_ram.write_resp)},
              proc_a)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  PassResults results;
  OptimizationContext context;
  OptimizationPassOptions options;
  options.ram_rewrites = ram_rewrites;
  EXPECT_THAT(RamRewritePass().Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Circular proc instantiation")));
}

TEST_F(RamRewritePassTest, SplitReadWriteAbstractTo1RWRejected) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  TokenlessProcBuilder reader_pb(NewStyleProc(), "reader", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * reader_req,
      reader_pb.proc()->AddOutputChannel(
          "r_req", p->GetTupleType({addr_type, p->GetTupleType({})}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * reader_resp,
      reader_pb.proc()->AddInputChannel(
          "r_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  reader_pb.Send(
      BSendChannelRef(reader_req),
      reader_pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  reader_pb.Receive(BReceiveChannelRef(reader_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * reader, reader_pb.Build({}));

  TokenlessProcBuilder writer_pb(NewStyleProc(), "writer", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * writer_req,
      writer_pb.proc()->AddOutputChannel(
          "w_req", p->GetTupleType({addr_type, data_type, p->GetTupleType({})}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * writer_resp,
      writer_pb.proc()->AddInputChannel(
          "w_resp", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  writer_pb.Send(
      BSendChannelRef(writer_req),
      writer_pb.Literal(Value::Tuple(
          {Value(UBits(0, 4)), Value(UBits(1, 8)), Value::Tuple({})})));
  writer_pb.Receive(BReceiveChannelRef(writer_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * writer, writer_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract", data_type,
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  XLS_ASSERT_OK(top_pb.proc()
                    ->AddProcInstantiation(
                        "reader_inst",
                        {std::get<SendChannelInterface*>(top_ram.read_req),
                         std::get<ReceiveChannelInterface*>(top_ram.read_resp)},
                        reader)
                    .status());
  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "writer_inst",
              {std::get<SendChannelInterface*>(top_ram.write_req),
               std::get<ReceiveChannelInterface*>(top_ram.write_resp)},
              writer)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("shared across 2 endpoints")));
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

TEST_F(RamRewritePassTest, ParentAndChildAbstractTo1RWRejected) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  TokenlessProcBuilder reader_pb(NewStyleProc(), "reader", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * reader_req,
      reader_pb.proc()->AddOutputChannel(
          "r_req", p->GetTupleType({addr_type, p->GetTupleType({})}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * reader_resp,
      reader_pb.proc()->AddInputChannel(
          "r_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  reader_pb.Send(
      BSendChannelRef(reader_req),
      reader_pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  reader_pb.Receive(BReceiveChannelRef(reader_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * reader, reader_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract", data_type,
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  top_pb.Send(BSendChannelRef(top_ram.write_req),
              top_pb.Literal(Value::Tuple(
                  {Value(UBits(0, 4)), Value(UBits(1, 8)), Value::Tuple({})})));
  top_pb.Receive(BReceiveChannelRef(top_ram.write_resp));
  XLS_ASSERT_OK(top_pb.proc()
                    ->AddProcInstantiation(
                        "reader_inst",
                        {std::get<SendChannelInterface*>(top_ram.read_req),
                         std::get<ReceiveChannelInterface*>(top_ram.read_resp)},
                        reader)
                    .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("shared across 2 endpoints")));
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

TEST_F(RamRewritePassTest, DuplicateInstantiationSharingRamChannelsRejected) {
  auto p = std::make_unique<Package>(TestName());
  Type* data_type = p->GetBitsType(8);
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1r1w = config_abstract;
  config_1r1w.kind = RamKind::k1R1W;

  TokenlessProcBuilder worker_pb(NewStyleProc(), "worker", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels w_ram,
      MakeAbstractRam(p.get(), config_abstract, "w_ram", data_type,
                      ChannelStrictness::kTotalOrder, worker_pb.proc()));
  worker_pb.Send(
      BSendChannelRef(w_ram.read_req),
      worker_pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  worker_pb.Receive(BReceiveChannelRef(w_ram.read_resp));
  worker_pb.Send(
      BSendChannelRef(w_ram.write_req),
      worker_pb.Literal(Value::Tuple(
          {Value(UBits(0, 4)), Value(UBits(1, 8)), Value::Tuple({})})));
  worker_pb.Receive(BReceiveChannelRef(w_ram.write_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * worker, worker_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels top_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract", data_type,
                      ChannelStrictness::kTotalOrder, top_pb.proc()));
  std::vector<ChannelInterface*> ram_args = {
      std::get<SendChannelInterface*>(top_ram.read_req),
      std::get<ReceiveChannelInterface*>(top_ram.read_resp),
      std::get<SendChannelInterface*>(top_ram.write_req),
      std::get<ReceiveChannelInterface*>(top_ram.write_resp),
  };
  XLS_ASSERT_OK(
      top_pb.proc()->AddProcInstantiation("w0", ram_args, worker).status());
  XLS_ASSERT_OK(
      top_pb.proc()->AddProcInstantiation("w1", ram_args, worker).status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1r1w,
      .to_name_prefix = "ram_1r1w",
      .proc_name = std::nullopt,
  }};
  EXPECT_THAT(Run(p.get(), ram_rewrites),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("shared across 2 endpoints")));
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

TEST_F(RamRewritePassTest,
       ExplicitProcNameInstantiatedByCallerWithoutTopRejected) {
  auto p = std::make_unique<Package>(TestName());
  Type* data_type = p->GetBitsType(8);
  RamConfig config_abstract{.kind = RamKind::kAbstract,
                            .depth = 16,
                            .word_partition_size = std::nullopt,
                            .initial_value = std::nullopt};
  RamConfig config_1rw = config_abstract;
  config_1rw.kind = RamKind::k1RW;

  TokenlessProcBuilder target_pb(NewStyleProc(), "target", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels t_ram,
      MakeAbstractRam(p.get(), config_abstract, "ram_abstract", data_type,
                      ChannelStrictness::kTotalOrder, target_pb.proc()));
  target_pb.Send(
      BSendChannelRef(t_ram.read_req),
      target_pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  target_pb.Receive(BReceiveChannelRef(t_ram.read_resp));
  target_pb.Send(
      BSendChannelRef(t_ram.write_req),
      target_pb.Literal(Value::Tuple(
          {Value(UBits(0, 4)), Value(UBits(1, 8)), Value::Tuple({})})));
  target_pb.Receive(BReceiveChannelRef(t_ram.write_resp));
  XLS_ASSERT_OK_AND_ASSIGN(Proc * target, target_pb.Build({}));

  TokenlessProcBuilder caller_pb(NewStyleProc(), "caller", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      RamChannels c_ram,
      MakeAbstractRam(p.get(), config_abstract, "c_ram", data_type,
                      ChannelStrictness::kTotalOrder, caller_pb.proc()));
  XLS_ASSERT_OK(caller_pb.proc()
                    ->AddProcInstantiation(
                        "target_inst",
                        {std::get<SendChannelInterface*>(c_ram.read_req),
                         std::get<ReceiveChannelInterface*>(c_ram.read_resp),
                         std::get<SendChannelInterface*>(c_ram.write_req),
                         std::get<ReceiveChannelInterface*>(c_ram.write_resp)},
                        target)
                    .status());
  XLS_ASSERT_OK(caller_pb.Build({}).status());
  // Intentionally do NOT call p->SetTop(...) so `!p->HasTop()`.

  std::vector<RamRewrite> ram_rewrites{RamRewrite{
      .from_config = config_abstract,
      .from_channels_logical_to_physical = {
          {"abstract_read_req", "ram_abstract_read_req"},
          {"abstract_read_resp", "ram_abstract_read_resp"},
          {"abstract_write_req", "ram_abstract_write_req"},
          {"write_completion", "ram_abstract_write_resp"},
      },
      .to_config = config_1rw,
      .to_name_prefix = "ram_1rw",
      .proc_name = "target",
  }};
  PassResults results;
  OptimizationContext context;
  OptimizationPassOptions options;
  options.ram_rewrites = ram_rewrites;
  EXPECT_THAT(RamRewritePass().Run(p.get(), options, &results, context),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("instantiated by proc `caller`")));
  XLS_ASSERT_OK(VerifyPackage(p.get()));
}

void IrFuzzRamRewrite(FuzzPackageWithArgs fuzz_package_with_args) {
  RamRewritePass pass;
  OptimizationPassChangesOutputs(std::move(fuzz_package_with_args), pass);
}
FUZZ_TEST(IrFuzzTest, IrFuzzRamRewrite)
    .WithDomains(IrFuzzDomainWithArgs(/*arg_set_count=*/10));

}  // namespace
}  // namespace xls
