// Copyright 2024 The XLS Authors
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

#include "xls/dev_tools/extract_interface.h"

#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "google/protobuf/text_format.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/function.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"
#include "xls/ir/register.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/xls_ir_interface.pb.h"
#include "xls/scheduling/pipeline_schedule.pb.h"

namespace xls {
namespace {

void AddTyped(PackageInterfaceProto::NamedValue* n, Node* node, Type* ty) {
  *n->mutable_type() = ty->ToProto();
  n->set_name(node->GetName());
}

void AddNamed(PackageInterfaceProto::NamedValue* n, Node* node) {
  AddTyped(n, node, node->GetType());
}

void AddNamed(PackageInterfaceProto::NamedValue* n, StateElement* st) {
  *n->mutable_type() = st->type()->ToProto();
  n->set_name(st->name());
}

void AddFunctionBase(PackageInterfaceProto::FunctionBase* f, FunctionBase* ir,
                     bool top) {
  f->set_name(ir->name());
  f->set_top(top);
}

}  // namespace

PackageInterfaceProto::Function ExtractFunctionInterface(Function* func) {
  PackageInterfaceProto::Function proto;
  AddFunctionBase(proto.mutable_base(), func,
                  /*top=*/func->package()->GetTop() == func);
  for (auto* param : func->params()) {
    AddNamed(proto.add_parameters(), param);
  }
  *proto.mutable_result_type() = func->GetType()->return_type()->ToProto();

  for (const auto& attr : func->attributes()) {
    if (attr.kind() == AttributeKind::kFuzzTest) {
      for (const auto& arg : attr.args()) {
        const auto* skv =
            std::get_if<AttributeData::StringKeyValueArgument>(&arg);
        CHECK(skv != nullptr);
        CHECK_EQ(skv->first, "domains")
            << "kFuzzTest only supports 'domains' argument";
        CHECK(skv->is_backticked)
            << "kFuzzTest domains argument must be backticked";

        PackageInterfaceProto::Function temp_func;
        CHECK(google::protobuf::TextFormat::ParseFromString(skv->second, &temp_func))
            << "Failed to parse fuzz test domains proto from attribute";
        proto.mutable_parameter_domains()->CopyFrom(
            temp_func.parameter_domains());
      }
      break;
    }
  }

  return proto;
}

PackageInterfaceProto::Proc ExtractProcInterface(Proc* proc) {
  PackageInterfaceProto::Proc proto;
  AddFunctionBase(proto.mutable_base(), proc,
                  /*top=*/proc->package()->GetTop() == proc);
  for (StateElement* state_element : proc->StateElements()) {
    AddNamed(proto.add_state(), state_element);
    PackageInterfaceProto::Proc::StateValue* state_value =
        proto.add_state_values();
    AddNamed(state_value->mutable_name(), state_element);
    state_value->set_non_synthesizable(state_element->non_synthesizable());
  }
  for (const auto& c : proc->channel_interfaces()) {
    if (c->direction() == ChannelDirection::kSend) {
      *proto.add_send_channels() = c->name();
    } else {
      *proto.add_recv_channels() = c->name();
    }
  }
  return proto;
}

PackageInterfaceProto::Block ExtractBlockInterface(Block* block) {
  PackageInterfaceProto::Block proto;
  AddFunctionBase(proto.mutable_base(), block,
                  /*top=*/block->package()->GetTop() == block);
  for (const Register* reg : block->GetRegisters()) {
    auto* named = proto.add_registers();
    named->set_name(reg->name());
    *named->mutable_type() = reg->type()->ToProto();
  }
  for (Node* port : block->GetInputPorts()) {
    AddNamed(proto.add_input_ports(), port);
  }
  for (OutputPort* port : block->GetOutputPorts()) {
    AddTyped(proto.add_output_ports(), port, port->port_type());
  }
  return proto;
}

PackageInterfaceProto ExtractPackageInterface(
    Package* package, std::optional<PackageScheduleProto> schedule) {
  auto res = TryExtractPackageInterface(package, schedule);
  CHECK_OK(res);
  return *std::move(res);
}
absl::StatusOr<PackageInterfaceProto> TryExtractPackageInterface(
    Package* package, std::optional<PackageScheduleProto> schedule) {
  PackageInterfaceProto proto;
  // Basic information
  proto.set_name(package->name());
  for (const auto& [_, f] : package->fileno_to_name()) {
    *proto.add_files() = f;
  }
  std::optional<PackageSchedule> sched;
  if (schedule.has_value()) {
    XLS_ASSIGN_OR_RETURN(sched, PackageSchedule::FromProto(package, *schedule));
  }
  // Fill in channels
  for (const Channel* c : package->channels()) {
    auto* chan = proto.add_channels();
    chan->set_name(c->name());
    *chan->mutable_type() = c->type()->ToProto();
    PackageInterfaceProto::Channel::Direction dir;
    if (c->CanSend()) {
      if (c->CanReceive()) {
        dir = PackageInterfaceProto::Channel::INOUT;
      } else {
        dir = PackageInterfaceProto::Channel::OUT;
      }
    } else if (c->CanReceive()) {
      dir = PackageInterfaceProto::Channel::IN;
    } else {
      dir = PackageInterfaceProto::Channel::INVALID;
    }
    chan->set_direction(dir);
  }

  // In the case of proc-scoped channels, the package interface is the top-level
  // proc channel interfaces.
  if (package->ChannelsAreProcScoped()) {
    absl::StatusOr<Proc*> proc = package->GetTopAsProc();
    CHECK_OK(proc);
    Proc* top = *proc;
    for (const auto& c : top->channel_interfaces()) {
      PackageInterfaceProto::Channel::Direction dir;
      if (c->direction() == ChannelDirection::kSend) {
        if (top->HasChannelInterface(c->name(), ChannelDirection::kReceive)) {
          dir = PackageInterfaceProto::Channel::INOUT;
        } else {
          dir = PackageInterfaceProto::Channel::OUT;
        }
      } else if (!top->HasChannelInterface(c->name(),
                                           ChannelDirection::kSend)) {
        dir = PackageInterfaceProto::Channel::IN;
      } else {
        // Already handled by send interfaces.
        continue;
      }
      auto* chan = proto.add_channels();
      chan->set_name(c->name());
      chan->set_proc_name(top->name());
      *chan->mutable_type() = c->type()->ToProto();
      chan->set_direction(dir);
    }
  }
  for (const auto& f : package->functions()) {
    auto func_proto = ExtractFunctionInterface(f.get());
    if (sched && sched->HasSchedule(f.get())) {
      XLS_ASSIGN_OR_RETURN(auto scheduled_fb, sched->ToScheduledInterfaceProto(
                                                  f.get(), func_proto));
      *proto.add_scheduled_functions() =
          std::move(scheduled_fb).scheduled_function();
    }
    *proto.add_functions() = std::move(func_proto);
  }
  for (const auto& p : package->procs()) {
    auto proc_proto = ExtractProcInterface(p.get());
    if (sched && sched->HasSchedule(p.get())) {
      XLS_ASSIGN_OR_RETURN(auto scheduled_fb, sched->ToScheduledInterfaceProto(
                                                  p.get(), proc_proto));
      *proto.add_scheduled_procs() = std::move(scheduled_fb).scheduled_proc();
    }
    *proto.add_procs() = std::move(proc_proto);
  }
  for (const auto& b : package->blocks()) {
    *proto.add_blocks() = ExtractBlockInterface(b.get());
  }
  return proto;
}

}  // namespace xls
