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

#include "xls/tools/memory_models.h"

#include <memory>
#include <optional>
#include <string_view>

#include "gtest/gtest.h"
#include "absl/status/statusor.h"
#include "xls/common/status/matchers.h"
#include "xls/interpreter/channel_queue.h"
#include "xls/interpreter/interpreter_proc_runtime.h"
#include "xls/interpreter/serial_proc_runtime.h"
#include "xls/ir/bits.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/ram_rewrite.pb.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"

namespace xls::memory_model {
namespace {

class MemoryModelsTest : public IrTestBase {
 protected:
  RamRewriteProto MakeRamRewriteProto(
      std::optional<std::string_view> proc_name) {
    RamRewriteProto proto;
    proto.mutable_from_config()->set_kind(RamKindProto::RAM_ABSTRACT);
    proto.mutable_from_config()->set_depth(16);
    (*proto.mutable_from_channels_logical_to_physical())["abstract_read_req"] =
        "ram_read_req";
    (*proto.mutable_from_channels_logical_to_physical())["abstract_read_resp"] =
        "ram_read_resp";
    (*proto.mutable_from_channels_logical_to_physical())["abstract_write_req"] =
        "ram_write_req";
    (*proto.mutable_from_channels_logical_to_physical())["write_completion"] =
        "ram_write_resp";
    proto.mutable_to_config()->set_kind(RamKindProto::RAM_1RW);
    proto.mutable_to_config()->set_depth(16);
    proto.set_to_name_prefix("mem");
    if (proc_name.has_value()) {
      proto.set_proc_name(*proc_name);
    }
    return proto;
  }
};

TEST_F(MemoryModelsTest, AbstractModelProcScopedEmptyProcName) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});

  TokenlessProcBuilder pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * in_ch,
      pb.proc()->AddInputChannel("in_ch", data_type, ChannelKind::kStreaming,
                                 FlowControl::kReadyValid,
                                 ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * out_ch,
      pb.proc()->AddOutputChannel("out_ch", data_type, ChannelKind::kStreaming,
                                  FlowControl::kReadyValid,
                                  ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * read_req,
      pb.proc()->AddOutputChannel(
          "ram_read_req", p->GetTupleType({addr_type, mask_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * read_resp,
      pb.proc()->AddInputChannel("ram_read_resp", p->GetTupleType({data_type}),
                                 ChannelKind::kStreaming,
                                 FlowControl::kReadyValid,
                                 ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * write_req,
      pb.proc()->AddOutputChannel(
          "ram_write_req", p->GetTupleType({addr_type, data_type, mask_type}),
          ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * write_resp,
      pb.proc()->AddInputChannel(
          "ram_write_resp", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));

  BValue val = pb.Receive(BReceiveChannelRef(in_ch));
  BValue addr = pb.Literal(UBits(2, 4));
  BValue empty_mask = pb.Literal(Value::Tuple({}));
  pb.Send(BSendChannelRef(write_req), pb.Tuple({addr, val, empty_mask}));
  pb.Receive(BReceiveChannelRef(write_resp));
  pb.Send(BSendChannelRef(read_req), pb.Tuple({addr, empty_mask}));
  BValue resp = pb.TupleIndex(pb.Receive(BReceiveChannelRef(read_resp)), 0);
  pb.Send(BSendChannelRef(out_ch), resp);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  ChannelQueueManager& qm = runtime->queue_manager();

  RamRewriteProto rewrite = MakeRamRewriteProto(/*proc_name=*/std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcMemoryModel> model,
                           CreateAbstractProcMemoryModel(rewrite, qm));

  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * in_q,
                           qm.GetBoundaryQueueByName("in_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * out_q,
                           qm.GetBoundaryQueueByName("out_ch"));
  XLS_ASSERT_OK(in_q->Write(Value(UBits(0x42, 8))));

  for (int i = 0; i < 6 && out_q->IsEmpty(); ++i) {
    XLS_ASSERT_OK(runtime->Tick());
    XLS_ASSERT_OK(model->Tick());
  }
  EXPECT_EQ(out_q->Read(), Value(UBits(0x42, 8)));
}

TEST_F(MemoryModelsTest, RewrittenModelProcScopedEmptyProcName) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});
  Type* bool_type = p->GetBitsType(1);
  Type* req_type = p->GetTupleType(
      {addr_type, data_type, mask_type, mask_type, bool_type, bool_type});

  TokenlessProcBuilder pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * in_ch,
      pb.proc()->AddInputChannel("in_ch", data_type, ChannelKind::kStreaming,
                                 FlowControl::kReadyValid,
                                 ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * out_ch,
      pb.proc()->AddOutputChannel("out_ch", data_type, ChannelKind::kStreaming,
                                  FlowControl::kReadyValid,
                                  ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * req_ch,
      pb.proc()->AddOutputChannel("mem_req", req_type, ChannelKind::kStreaming,
                                  FlowControl::kReadyValid,
                                  ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * resp_ch,
      pb.proc()->AddInputChannel(
          "mem_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * wc_ch,
      pb.proc()->AddInputChannel(
          "mem_write_completion", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));

  BValue val = pb.Receive(BReceiveChannelRef(in_ch));
  BValue addr = pb.Literal(UBits(7, 4));
  BValue empty_mask = pb.Literal(Value::Tuple({}));
  BValue zero = pb.Literal(UBits(0, 1));
  BValue one = pb.Literal(UBits(1, 1));
  pb.Send(BSendChannelRef(req_ch),
          pb.Tuple({addr, val, empty_mask, empty_mask, one, zero}));
  pb.Receive(BReceiveChannelRef(wc_ch));
  pb.Send(BSendChannelRef(req_ch),
          pb.Tuple({addr, pb.Literal(UBits(0, 8)), empty_mask, empty_mask, zero,
                    one}));
  BValue resp = pb.TupleIndex(pb.Receive(BReceiveChannelRef(resp_ch)), 0);
  pb.Send(BSendChannelRef(out_ch), resp);

  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  ChannelQueueManager& qm = runtime->queue_manager();

  RamRewriteProto rewrite = MakeRamRewriteProto(/*proc_name=*/std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcMemoryModel> model,
                           CreateRewrittenProcMemoryModel(rewrite, qm));

  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * in_q,
                           qm.GetBoundaryQueueByName("in_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * out_q,
                           qm.GetBoundaryQueueByName("out_ch"));
  XLS_ASSERT_OK(in_q->Write(Value(UBits(0x99, 8))));

  for (int i = 0; i < 6 && out_q->IsEmpty(); ++i) {
    XLS_ASSERT_OK(runtime->Tick());
    XLS_ASSERT_OK(model->Tick());
  }
  EXPECT_EQ(out_q->Read(), Value(UBits(0x99, 8)));
}

TEST_F(MemoryModelsTest, RewrittenModelProcScopedExplicitProcName) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});
  Type* bool_type = p->GetBitsType(1);
  Type* req_type = p->GetTupleType(
      {addr_type, data_type, mask_type, mask_type, bool_type, bool_type});

  TokenlessProcBuilder pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * req_ch,
      pb.proc()->AddOutputChannel("mem_req", req_type, ChannelKind::kStreaming,
                                  FlowControl::kReadyValid,
                                  ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * resp_ch,
      pb.proc()->AddInputChannel(
          "mem_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * wc_ch,
      pb.proc()->AddInputChannel(
          "mem_write_completion", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  pb.Send(BSendChannelRef(req_ch),
          pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value(UBits(0, 8)),
                                   Value::Tuple({}), Value::Tuple({}),
                                   Value(UBits(0, 1)), Value(UBits(1, 1))})));
  pb.Receive(BReceiveChannelRef(resp_ch));
  (void)wc_ch;

  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  RamRewriteProto rewrite = MakeRamRewriteProto(/*proc_name=*/"top_proc");
  XLS_EXPECT_OK(
      CreateRewrittenProcMemoryModel(rewrite, runtime->queue_manager()));
}

TEST_F(MemoryModelsTest, AbstractModelOldStyleEmptyProcName) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});

  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * read_req,
      p->CreateStreamingChannel("ram_read_req", ChannelOps::kSendOnly,
                                p->GetTupleType({addr_type, mask_type})));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * read_resp,
      p->CreateStreamingChannel("ram_read_resp", ChannelOps::kReceiveOnly,
                                p->GetTupleType({data_type})));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * write_req,
      p->CreateStreamingChannel(
          "ram_write_req", ChannelOps::kSendOnly,
          p->GetTupleType({addr_type, data_type, mask_type})));
  XLS_ASSERT_OK_AND_ASSIGN(
      Channel * write_resp,
      p->CreateStreamingChannel("ram_write_resp", ChannelOps::kReceiveOnly,
                                p->GetTupleType({})));

  TokenlessProcBuilder pb("top_proc", "tkn", p.get());
  pb.Send(read_req,
          pb.Literal(Value::Tuple({Value(UBits(0, 4)), Value::Tuple({})})));
  pb.Receive(read_resp);
  pb.Send(write_req,
          pb.Literal(Value::Tuple(
              {Value(UBits(0, 4)), Value(UBits(1, 8)), Value::Tuple({})})));
  pb.Receive(write_resp);
  XLS_ASSERT_OK(pb.Build({}).status());
  XLS_ASSERT_OK(p->SetTopByName("top_proc"));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(p.get()));
  RamRewriteProto rewrite = MakeRamRewriteProto(/*proc_name=*/std::nullopt);
  XLS_EXPECT_OK(
      CreateAbstractProcMemoryModel(rewrite, runtime->queue_manager()));
}

TEST_F(MemoryModelsTest, RewrittenModelMultiProcForwardedEmptyProcName) {
  auto p = std::make_unique<Package>(TestName());
  Type* addr_type = p->GetBitsType(4);
  Type* data_type = p->GetBitsType(8);
  Type* mask_type = p->GetTupleType({});
  Type* bool_type = p->GetBitsType(1);
  Type* req_type = p->GetTupleType(
      {addr_type, data_type, mask_type, mask_type, bool_type, bool_type});

  TokenlessProcBuilder child_pb(NewStyleProc(), "child_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * c_in,
      child_pb.proc()->AddInputChannel(
          "c_in", data_type, ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * c_out,
      child_pb.proc()->AddOutputChannel(
          "c_out", data_type, ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * c_req,
      child_pb.proc()->AddOutputChannel(
          "c_req", req_type, ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * c_resp,
      child_pb.proc()->AddInputChannel(
          "c_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * c_wc,
      child_pb.proc()->AddInputChannel(
          "c_wc", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));

  BValue val = child_pb.Receive(BReceiveChannelRef(c_in));
  BValue addr = child_pb.Literal(UBits(4, 4));
  BValue empty_mask = child_pb.Literal(Value::Tuple({}));
  BValue zero = child_pb.Literal(UBits(0, 1));
  BValue one = child_pb.Literal(UBits(1, 1));
  child_pb.Send(BSendChannelRef(c_req),
                child_pb.Tuple({addr, val, empty_mask, empty_mask, one, zero}));
  child_pb.Receive(BReceiveChannelRef(c_wc));
  child_pb.Send(BSendChannelRef(c_req),
                child_pb.Tuple({addr, child_pb.Literal(UBits(0, 8)), empty_mask,
                                empty_mask, zero, one}));
  BValue resp =
      child_pb.TupleIndex(child_pb.Receive(BReceiveChannelRef(c_resp)), 0);
  child_pb.Send(BSendChannelRef(c_out), resp);
  XLS_ASSERT_OK_AND_ASSIGN(Proc * child, child_pb.Build({}));

  TokenlessProcBuilder top_pb(NewStyleProc(), "top_proc", "tkn", p.get());
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_in,
      top_pb.proc()->AddInputChannel(
          "in_ch", data_type, ChannelKind::kStreaming, FlowControl::kReadyValid,
          ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(SendChannelInterface * top_out,
                           top_pb.proc()->AddOutputChannel(
                               "out_ch", data_type, ChannelKind::kStreaming,
                               FlowControl::kReadyValid,
                               ChannelStrictness::kProvenMutuallyExclusive));
  XLS_ASSERT_OK_AND_ASSIGN(
      SendChannelInterface * top_req,
      top_pb.proc()->AddOutputChannel(
          "mem_req", req_type, ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_resp,
      top_pb.proc()->AddInputChannel(
          "mem_resp", p->GetTupleType({data_type}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK_AND_ASSIGN(
      ReceiveChannelInterface * top_wc,
      top_pb.proc()->AddInputChannel(
          "mem_write_completion", p->GetTupleType({}), ChannelKind::kStreaming,
          FlowControl::kReadyValid, ChannelStrictness::kTotalOrder));
  XLS_ASSERT_OK(
      top_pb.proc()
          ->AddProcInstantiation(
              "child_inst", {top_in, top_out, top_req, top_resp, top_wc}, child)
          .status());
  XLS_ASSERT_OK_AND_ASSIGN(Proc * top, top_pb.Build({}));
  XLS_ASSERT_OK(p->SetTop(top));

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SerialProcRuntime> runtime,
                           CreateInterpreterSerialProcRuntime(top));
  ChannelQueueManager& qm = runtime->queue_manager();
  RamRewriteProto rewrite = MakeRamRewriteProto(/*proc_name=*/std::nullopt);
  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<ProcMemoryModel> model,
                           CreateRewrittenProcMemoryModel(rewrite, qm));

  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * in_q,
                           qm.GetBoundaryQueueByName("in_ch"));
  XLS_ASSERT_OK_AND_ASSIGN(ChannelQueue * out_q,
                           qm.GetBoundaryQueueByName("out_ch"));
  XLS_ASSERT_OK(in_q->Write(Value(UBits(0x7e, 8))));
  for (int i = 0; i < 6 && out_q->IsEmpty(); ++i) {
    XLS_ASSERT_OK(runtime->Tick());
    XLS_ASSERT_OK(model->Tick());
  }
  EXPECT_EQ(out_q->Read(), Value(UBits(0x7e, 8)));
}

}  // namespace
}  // namespace xls::memory_model
