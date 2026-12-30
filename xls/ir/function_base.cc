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

#include "xls/ir/function_base.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/algorithm.h"
#include "xls/ir/block.h"
#include "xls/ir/change_listener.h"
#include "xls/ir/dfs_visitor.h"
#include "xls/ir/function.h"
#include "xls/ir/ir_annotator.h"
#include "xls/ir/ir_scanner.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/proc.h"

namespace xls {
namespace {

// Splits a scheduled FunctionBase into sections of staged and unstaged nodes in
// topological order, to prepare for conversion to text. There is a section
// reserved in the output for each stage and the stageless nodes preceding it,
// with an additional unstaged section at the end. Some of the reserved unstaged
// sections may be empty after it runs.
class StageSectioner : public DfsVisitorWithDefault {
 public:
  struct Section {
    std::optional<int64_t> stage_index = std::nullopt;
    std::list<Node*> nodes;

    bool IsStage() const { return stage_index.has_value(); }

    bool empty() const { return nodes.empty(); }

    auto begin() const { return nodes.begin(); }
    auto end() const { return nodes.end(); }

    auto cbegin() const { return nodes.cbegin(); }
    auto cend() const { return nodes.cend(); }

    void push_back(Node* node) { nodes.push_back(node); }
  };

  explicit StageSectioner(const FunctionBase* fb) : fb_(fb) {
    sections_.reserve(fb->stages().size() * 2 + 1);
    for (int i = 0; i < fb_->stages().size(); i++) {
      sections_.push_back(Section{.stage_index = std::nullopt});
      sections_.push_back(Section{.stage_index = i});
    }
    sections_.push_back(Section{.stage_index = std::nullopt});
  }

  absl::Status Run(std::optional<std::vector<Node*>> order = std::nullopt) {
    // Capture stages and their deps.
    for (int i = 0; i < fb_->stages().size(); i++) {
      const Stage& stage = fb_->stages()[i];
      current_stage_ = i;

      // Push active inputs valid and active outputs ready to the beginning of
      // the stage.
      if (stage.active_inputs_valid() != nullptr) {
        XLS_RETURN_IF_ERROR(stage.active_inputs_valid()->Accept(this));
      }
      if (stage.active_outputs_ready() != nullptr) {
        XLS_RETURN_IF_ERROR(stage.active_outputs_ready()->Accept(this));
      }

      for (Node* node : stage) {
        if (node != stage.outputs_valid() &&
            node != stage.active_inputs_valid() &&
            node != stage.active_outputs_ready()) {
          XLS_RETURN_IF_ERROR(node->Accept(this));
        }
      }

      // These 2 deps are in the "signature" of the stage and not included in
      // stage node iteration.
      if (stage.inputs_valid() != nullptr) {
        XLS_RETURN_IF_ERROR(stage.inputs_valid()->Accept(this));
      }
      if (stage.outputs_ready() != nullptr) {
        XLS_RETURN_IF_ERROR(stage.outputs_ready()->Accept(this));
      }

      // Push the stage ret value to the end of the stage.
      if (stage.outputs_valid() != nullptr) {
        XLS_RETURN_IF_ERROR(stage.outputs_valid()->Accept(this));
      }
    }

    // Capture stageless nodes that are not needed by any stage.
    current_stage_ = -1;
    for (Node* node : fb_->nodes()) {
      if (!fb_->IsStaged(node) && !handled_.contains(node)) {
        XLS_RETURN_IF_ERROR(node->Accept(this));
      }
    }

    // If provided, we use the given order to sort within each section.
    if (order.has_value()) {
      std::optional<absl::flat_hash_map<Node*, int>> node_to_index;
      node_to_index.emplace();
      node_to_index->reserve(order->size());
      for (int i = 0; i < order->size(); ++i) {
        node_to_index->emplace(order->at(i), i);
      }

      for (Section& section : sections_) {
        CHECK(absl::c_all_of(section.nodes, [&](Node* node) {
          return node_to_index->contains(node);
        })) << "Some nodes not found in order";
        SortByKey(section.nodes,
                  [&](Node* node) { return node_to_index->at(node); });
      }
    }

    return absl::OkStatus();
  }

  absl::Status DefaultHandler(Node* node) {
    if (!fb_->IsStaged(node)) {
      if (handled_.insert(node).second) {
        sections_[current_stage_ == -1 ? sections_.size() - 1
                                       : current_stage_ * 2]
            .push_back(node);
      }
    } else {
      XLS_ASSIGN_OR_RETURN(int stage, fb_->GetStageIndex(node));
      if (stage == current_stage_ && handled_.insert(node).second) {
        sections_[current_stage_ * 2 + 1].push_back(node);
      }
    }
    return absl::OkStatus();
  }

  const std::vector<Section>& sections() const { return sections_; }

 private:
  const FunctionBase* fb_;
  std::vector<Section> sections_;
  int64_t current_stage_;
  absl::flat_hash_set<Node*> handled_;
};

}  // namespace

bool Stage::contains(Node* node) const {
  switch (node->op()) {
    case Op::kReceive:
    case Op::kStateRead:
    case Op::kRegisterRead:
      return active_inputs_.contains(node);
    case Op::kSend:
    case Op::kNext:
    case Op::kRegisterWrite:
      return active_outputs_.contains(node);
    default:
      return logic_.contains(node);
  }
}

bool Stage::AddNode(Node* node) {
  switch (node->op()) {
    case Op::kReceive:
    case Op::kStateRead:
    case Op::kRegisterRead:
      return active_inputs_.insert(node).second;
    case Op::kSend:
    case Op::kNext:
    case Op::kRegisterWrite:
      return active_outputs_.insert(node).second;
    default:
      return logic_.insert(node).second;
  }
}

bool Stage::DependsOn(Node* node) const {
  if (inputs_valid_ == node || outputs_ready_ == node) {
    return true;
  }
  auto pred = [&](const Node* n) { return n->HasOperand(node); };
  return absl::c_any_of(logic_, pred) || absl::c_any_of(active_inputs_, pred) ||
         absl::c_any_of(active_outputs_, pred);
  return false;
}

absl::StatusOr<Stage> Stage::Clone(
    const absl::flat_hash_map<Node*, Node*>& node_mapping) const {
  auto map_node = [&](Node* node) -> absl::StatusOr<Node*> {
    auto it = node_mapping.find(node);
    if (it == node_mapping.end()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Node %s not found in node mapping.", node->GetName()));
    }
    return it->second;
  };

  Stage cloned_stage;
  for (Node* node : active_inputs_) {
    XLS_ASSIGN_OR_RETURN(Node * mapped_node, map_node(node));
    cloned_stage.active_inputs_.insert(mapped_node);
  }
  for (Node* node : logic_) {
    XLS_ASSIGN_OR_RETURN(Node * mapped_node, map_node(node));
    cloned_stage.logic_.insert(mapped_node);
  }
  for (Node* node : active_outputs_) {
    XLS_ASSIGN_OR_RETURN(Node * mapped_node, map_node(node));
    cloned_stage.active_outputs_.insert(mapped_node);
  }
  if (inputs_valid_ != nullptr) {
    XLS_ASSIGN_OR_RETURN(cloned_stage.inputs_valid_, map_node(inputs_valid_));
  }
  if (outputs_ready_ != nullptr) {
    XLS_ASSIGN_OR_RETURN(cloned_stage.outputs_ready_, map_node(outputs_ready_));
  }
  if (active_inputs_valid_ != nullptr) {
    XLS_ASSIGN_OR_RETURN(cloned_stage.active_inputs_valid_,
                         map_node(active_inputs_valid_));
  }
  if (active_outputs_ready_ != nullptr) {
    XLS_ASSIGN_OR_RETURN(cloned_stage.active_outputs_ready_,
                         map_node(active_outputs_ready_));
  }
  if (outputs_valid_ != nullptr) {
    XLS_ASSIGN_OR_RETURN(cloned_stage.outputs_valid_, map_node(outputs_valid_));
  }
  return cloned_stage;
}

std::ostream& operator<<(std::ostream& os, const FunctionBase::Kind& kind) {
  switch (kind) {
    case FunctionBase::Kind::kFunction:
      return os << "function";
    case FunctionBase::Kind::kProc:
      return os << "proc";
    case FunctionBase::Kind::kBlock:
      return os << "block";
  }
}

void FunctionBase::MoveFrom(FunctionBase& other,
                            std::function<bool(const Node*)> pred) {
  for (auto it = other.nodes_.begin(); it != other.nodes_.end();) {
    std::unique_ptr<Node>& node = *it;
    if (pred == nullptr || pred(node.get())) {
      TakeOwnershipOfNode(std::move(node));
      it = other.nodes_.erase(it);
    } else {
      ++it;
    }
  }
  if (pred == nullptr) {
    other.params_.clear();
    other.next_values_.clear();
    other.next_values_by_state_element_.clear();
    other.stages_.clear();
  } else {
    for (Stage& stage : other.stages_) {
      if (stage.inputs_valid() != nullptr &&
          stage.inputs_valid()->function_base() != &other) {
        stage.set_inputs_valid(nullptr);
      }
      if (stage.outputs_ready() != nullptr &&
          stage.outputs_ready()->function_base() != &other) {
        stage.set_outputs_ready(nullptr);
      }
      if (stage.active_inputs_valid() != nullptr &&
          stage.active_inputs_valid()->function_base() != &other) {
        stage.set_active_inputs_valid(nullptr);
      }
      if (stage.active_outputs_ready() != nullptr &&
          stage.active_outputs_ready()->function_base() != &other) {
        stage.set_active_outputs_ready(nullptr);
      }
      if (stage.outputs_valid() != nullptr &&
          stage.outputs_valid()->function_base() != &other) {
        stage.set_outputs_valid(nullptr);
      }
      if (stage.stage_done() != nullptr &&
          stage.stage_done()->function_base() != &other) {
        stage.set_stage_done(nullptr);
      }
    }
  }
}

void FunctionBase::TakeOwnershipOfNode(std::unique_ptr<Node>&& node) {
  FunctionBase* old_owner = node->function_base();

  old_owner->node_iterators_.erase(node.get());

  if (auto it = old_owner->node_to_stage_.find(node.get());
      it != old_owner->node_to_stage_.end()) {
    node_to_stage_[node.get()] = it->second;
    if (it->second >= 0 &&
        it->second < static_cast<int64_t>(old_owner->stages_.size())) {
      old_owner->stages_[it->second].erase(node.get());
    }
    old_owner->node_to_stage_.erase(it);
  }
  old_owner->OnNodeMovedOut(node.get());

  node->function_base_ = this;
  if (node->HasAssignedName()) {
    std::string unique_name = UniquifyNodeName(node->GetNameView());
    if (unique_name != node->GetName()) {
      node->SetNameDirectly(unique_name);
    }
  }
  AddNodeInternal(std::move(node));
}

std::string FunctionBase::DumpFunctionBaseNodes(
    const IrAnnotator& annotate) const {
  std::string res;
  if (IsScheduled()) {
    StageSectioner sectioner(this);
    // In a scheduled entity, we use the annotator's order to sort within each
    // section.
    CHECK(sectioner.Run(annotate.NodeOrder(const_cast<FunctionBase*>(this)))
              .ok());
    for (const StageSectioner::Section& section : sectioner.sections()) {
      struct ScheduledAnnotations : public IrAnnotator {
       public:
        ScheduledAnnotations(Node* outputs_valid, Node* active_inputs_valid,
                             Node* active_outputs_ready)
            : outputs_valid_(outputs_valid),
              active_inputs_valid_(active_inputs_valid),
              active_outputs_ready_(active_outputs_ready) {}
        Annotation NodeAnnotation(Node* node) const override {
          if (node == outputs_valid_) {
            return {.prefix = "ret"};
          } else if (node == active_inputs_valid_) {
            return {.prefix = "active_inputs_valid"};
          } else if (node == active_outputs_ready_) {
            return {.prefix = "active_outputs_ready"};
          }
          return {};
        }

       private:
        Node* outputs_valid_;
        Node* active_inputs_valid_;
        Node* active_outputs_ready_;
      };

      if (section.IsStage()) {
        const Stage& stage = stages()[*section.stage_index];
        IrAnnotatorJoiner joiner(
            ScheduledAnnotations(stage.outputs_valid(),
                                 stage.active_inputs_valid(),
                                 stage.active_outputs_ready()),
            IrAnnotatorRef(annotate));
        if (stage.IsControlled()) {
          absl::StrAppendFormat(&res, "  controlled_stage(%s, %s) {\n",
                                stage.inputs_valid()->GetName(),
                                stage.outputs_ready()->GetName());
        } else {
          absl::StrAppendFormat(&res, "  stage {\n");
        }

        for (Node* node : section) {
          auto annotation = joiner.NodeAnnotation(node);
          if (!annotation.filter) {
            absl::StrAppendFormat(&res, "    %s\n",
                                  annotation.Decorate(node->ToString()));
          }
        }

        absl::StrAppend(&res, "  }\n");
        continue;
      }

      // It's one of the stageless sections.
      for (Node* node : section) {
        auto annotation = annotate.NodeAnnotation(node);
        if (!annotation.filter) {
          absl::StrAppendFormat(&res, "  %s\n",
                                annotation.Decorate(node->ToString()));
        }
      }
    }
  } else {
    auto order = annotate.NodeOrder(const_cast<FunctionBase*>(this));
    if (order) {
      for (Node* node : *order) {
        auto annotation = annotate.NodeAnnotation(node);
        if (!annotation.filter) {
          absl::StrAppendFormat(&res, "  %s\n",
                                annotation.Decorate(node->ToString()));
        }
      }
    } else {
      for (Node* node : nodes()) {
        auto annotation = annotate.NodeAnnotation(node);
        if (!annotation.filter) {
          absl::StrAppendFormat(&res, "  %s\n",
                                annotation.Decorate(node->ToString()));
        }
      }
    }
  }
  return res;
}

std::vector<std::string> FunctionBase::AttributeIrStrings() const {
  std::vector<std::string> attribute_strings;
  if (ForeignFunctionData().has_value()) {
    std::string serialized;
    CHECK(
        google::protobuf::TextFormat::PrintToString(*ForeignFunctionData(), &serialized));
    // Triple-quoted attribute strings allow for newlines.
    attribute_strings.push_back(
        absl::StrCat("ffi_proto(\"\"\"", serialized, "\"\"\")"));
  }
  if (initiation_interval_.has_value()) {
    attribute_strings.push_back(
        absl::StrFormat("initiation_interval(%d)", *initiation_interval_));
  }

  return attribute_strings;
}

std::string FunctionBase::DumpAttributes() const {
  std::string res;
  for (const std::string& attr : AttributeIrStrings()) {
    absl::StrAppend(&res, "#[", attr, "]\n");
  }
  return res;
}

absl::StatusOr<Param*> FunctionBase::GetParamByName(
    std::string_view param_name) const {
  for (Param* param : params()) {
    if (param->name() == param_name) {
      return param;
    }
  }
  return absl::NotFoundError(
      absl::StrFormat("Function '%s' does not have a parameter named '%s'",
                      name(), param_name));
}

absl::StatusOr<int64_t> FunctionBase::GetParamIndex(Param* param) const {
  auto it = std::find(params_.begin(), params_.end(), param);
  if (it == params_.end()) {
    return absl::InvalidArgumentError(
        "Given param is not a member of this function: " + param->ToString());
  }
  return std::distance(params_.begin(), it);
}

std::string FunctionBase::debug_identifier() const {
  return absl::StrFormat("%v %s.%s", kind(), package_->name(), name_);
}

absl::Status FunctionBase::ReorderParams(absl::Span<Param* const> new_order) {
  XLS_RET_CHECK_EQ(new_order.size(), params_.size())
      << "different number of params";
  absl::flat_hash_set<Param*> new_order_set;
  for (Param* param : new_order) {
    new_order_set.insert(param);
  }
  XLS_RET_CHECK_EQ(new_order_set.size(), new_order.size())
      << "duplicate params in new order";
  for (Param* param : params()) {
    XLS_RET_CHECK(new_order_set.contains(param))
        << "Param " << param->ToString() << " is not in the new order.";
  }
  params_ = std::vector<Param*>(new_order.begin(), new_order.end());
  return absl::OkStatus();
}

absl::Status FunctionBase::MoveParamToIndex(Param* param, int64_t index) {
  XLS_RET_CHECK_LT(index, params_.size());
  auto it = std::find(params_.begin(), params_.end(), param);
  if (it == params_.end()) {
    return absl::InvalidArgumentError(
        "Given param is not a member of this function base: " +
        param->ToString());
  }
  params_.erase(it);
  params_.insert(params_.begin() + index, param);
  return absl::OkStatus();
}

absl::StatusOr<Node*> FunctionBase::GetNodeById(int64_t id) const {
  for (Node* node : nodes()) {
    if (node->id() == id) {
      return node;
    }
  }
  return absl::NotFoundError(absl::StrFormat("No node found with id %d.", id));
}

std::optional<Node*> FunctionBase::MaybeGetNode(
    std::string_view standard_node_name) const {
  for (Node* node : nodes()) {
    if (node->GetName() == standard_node_name) {
      return node;
    }
  }
  for (auto& param : params()) {
    if (param->As<Param>()->name() == standard_node_name) {
      return param;
    }
  }
  return std::nullopt;
}

absl::StatusOr<Node*> FunctionBase::GetNode(
    std::string_view standard_node_name) const {
  if (auto node = MaybeGetNode(standard_node_name); node.has_value()) {
    return *node;
  }
  return absl::NotFoundError(
      absl::StrFormat("GetNode(%s) failed.", standard_node_name));
}

absl::Status FunctionBase::RemoveNode(Node* node) {
  XLS_RET_CHECK(node->users().empty()) << node->GetName();
  XLS_RET_CHECK(!HasImplicitUse(node)) << node->GetName();
  VLOG(4) << absl::StrFormat("Removing node from FunctionBase %s: %s", name(),
                             node->ToString());
  ++package()->transform_metrics().nodes_removed;
  ForEachUnique(node->operands(),
                [&](Node* operand) { operand->RemoveUser(node); });
  if (node->Is<Param>()) {
    params_.erase(std::remove(params_.begin(), params_.end(), node),
                  params_.end());
  }

  if (node->Is<Next>()) {
    Next* next = node->As<Next>();
    next_values_by_state_element_.at(next->state_element()).erase(next);
    std::erase(next_values_, next);
  }
  for (ChangeListener* listener : change_listeners_) {
    listener->NodeDeleted(node);
  }
  // Clear the name.
  if (node->HasAssignedName()) {
    XLS_RETURN_IF_ERROR(node_name_uniquer_.ReleaseIdentifier(node->GetName()));
  }
  if (IsScheduled()) {
    auto it = node_to_stage_.find(node);
    if (it != node_to_stage_.end()) {
      stages_[it->second].erase(node);
      node_to_stage_.erase(it);
    }
  }
  auto node_it = node_iterators_.find(node);
  XLS_RET_CHECK(node_it != node_iterators_.end());
  nodes_.erase(node_it->second);
  node_iterators_.erase(node_it);
  return absl::OkStatus();
}

void FunctionBase::UpdateNodeIdOrderedSets(
    Node* node, absl::FunctionRef<void()> update_id) {
  bool reinsert_next_value = false;
  if (node->Is<Next>() && node_iterators_.contains(node)) {
    Next* next = node->As<Next>();
    auto it = next_values_by_state_element_.find(next->state_element());
    CHECK(it != next_values_by_state_element_.end())
        << "Invalid side table for next values. Missing "
        << next->state_element() << " in " << this;
    CHECK_EQ(it->second.erase(next), 1)
        << "Invalid side table for next values. Missing node "
        << next->GetName();
    reinsert_next_value = true;
  }

  std::optional<int64_t> stage_index;
  if (IsScheduled()) {
    if (auto it = node_to_stage_.find(node); it != node_to_stage_.end()) {
      stage_index = it->second;
      CHECK_GE(*stage_index, 0);
      CHECK_LT(*stage_index, stages_.size());
      CHECK(stages_[*stage_index].contains(node))
          << "Invalid stage side table for node " << node->GetName();
      stages_[*stage_index].erase(node);
    }
  }

  update_id();

  if (stage_index.has_value()) {
    CHECK(stages_[*stage_index].AddNode(node));
  }
  if (reinsert_next_value) {
    Next* next = node->As<Next>();
    CHECK(next_values_by_state_element_.at(next->state_element())
              .insert(next)
              .second);
  }
}

absl::Status FunctionBase::Accept(DfsVisitor* visitor) {
  for (Node* node : nodes()) {
    if (node->users().empty()) {
      XLS_RETURN_IF_ERROR(node->Accept(visitor));
    }
  }
  if (visitor->GetVisitedCount() < node_count()) {
    // Not all nodes were visited. This indicates a cycle. Create a separate
    // trivial DFS visitor to find the cycle.
    class CycleChecker : public DfsVisitorWithDefault {
      absl::Status DefaultHandler(Node* node) override {
        return absl::OkStatus();
      }
    };
    CycleChecker cycle_checker;
    for (Node* node : nodes()) {
      if (!cycle_checker.IsVisited(node)) {
        XLS_RETURN_IF_ERROR(node->Accept(&cycle_checker));
      }
    }
    return absl::InternalError(absl::StrFormat(
        "Expected to find cycle in function base %s, but none was found.",
        name()));
  }

  return absl::OkStatus();
}

const Function* FunctionBase::AsFunctionOrDie() const {
  CHECK(IsFunction());
  return absl::down_cast<const Function*>(this);
}

const Proc* FunctionBase::AsProcOrDie() const {
  CHECK(IsProc());
  return absl::down_cast<const Proc*>(this);
}

const Block* FunctionBase::AsBlockOrDie() const {
  CHECK(IsBlock());
  return absl::down_cast<const Block*>(this);
}
Function* FunctionBase::AsFunctionOrDie() {
  CHECK(IsFunction());
  return absl::down_cast<Function*>(this);
}

Proc* FunctionBase::AsProcOrDie() {
  CHECK(IsProc());
  return absl::down_cast<Proc*>(this);
}

Block* FunctionBase::AsBlockOrDie() {
  CHECK(IsBlock());
  return absl::down_cast<Block*>(this);
}

Node* FunctionBase::AddNodeInternal(std::unique_ptr<Node> node) {
  VLOG(4) << absl::StrFormat("Adding node to FunctionBase %s: %s", name(),
                             node->ToString());

  ++package()->transform_metrics().nodes_added;
  if (node->Is<Param>()) {
    params_.push_back(node->As<Param>());
  }

  if (node->Is<Next>()) {
    Next* next = node->As<Next>();
    next_values_.push_back(next);
    next_values_by_state_element_[next->state_element()].insert(next);
  }
  Node* ptr = node.get();
  node_iterators_[ptr] = nodes_.insert(nodes_.end(), std::move(node));
  for (ChangeListener* listener : change_listeners_) {
    listener->NodeAdded(ptr);
  }
  return ptr;
}

/* static */ std::vector<std::string> FunctionBase::GetIrReservedWords() {
  std::vector<std::string> words(Token::GetKeywords().begin(),
                                 Token::GetKeywords().end());
  // Sort to avoid nondeterminism because GetKeywords returns a flat hashmap.
  std::sort(words.begin(), words.end());
  return words;
}

std::ostream& operator<<(std::ostream& os, const FunctionBase& function) {
  os << function.DumpIr();
  return os;
}

absl::Span<const Stage> FunctionBase::stages() const {
  CHECK(IsScheduled());
  return stages_;
}

absl::Span<Stage> FunctionBase::stages() {
  CHECK(IsScheduled());
  return absl::MakeSpan(stages_);
}

void FunctionBase::AddStage(Stage stage) {
  CHECK(IsScheduled());
  int64_t stage_index = stages_.size();
  auto add_node_to_map = [&](Node* node) {
    CHECK(!node_to_stage_.contains(node))
        << "Node " << node->GetName() << " is already in a stage.";
    node_to_stage_[node] = stage_index;
  };
  for (Node* node : stage.active_inputs()) {
    add_node_to_map(node);
  }
  for (Node* node : stage.logic()) {
    add_node_to_map(node);
  }
  for (Node* node : stage.active_outputs()) {
    add_node_to_map(node);
  }
  stages_.push_back(std::move(stage));
}

void FunctionBase::AddEmptyStages(int64_t n) {
  CHECK(IsScheduled());
  stages_.resize(stages_.size() + n);
}

void FunctionBase::ClearStages() {
  CHECK(IsScheduled());
  stages_.clear();
  node_to_stage_.clear();
}

bool FunctionBase::IsStaged(Node* node) const {
  return node_to_stage_.contains(node);
}

absl::StatusOr<int64_t> FunctionBase::GetStageIndex(Node* node) const {
  XLS_RET_CHECK(IsScheduled());
  auto it = node_to_stage_.find(node);
  if (it == node_to_stage_.end()) {
    return absl::NotFoundError(
        absl::StrFormat("Node %s not found in any stage of FunctionBase %s",
                        node->GetName(), name()));
  }
  return it->second;
}

absl::StatusOr<bool> FunctionBase::AddNodeToStage(int64_t stage_index,
                                                  Node* node) {
  XLS_RET_CHECK(IsScheduled());
  XLS_RET_CHECK_LE(stage_index, stages_.size());
  if (stage_index == stages_.size()) {
    stages_.push_back({});
  }
  bool added = stages_[stage_index].AddNode(node);
  if (added) {
    XLS_RET_CHECK(!node_to_stage_.contains(node))
        << "Node " << node->GetName() << " is already in a stage.";
    node_to_stage_[node] = stage_index;
  }
  return added;
}

absl::Status FunctionBase::RebuildStageSideTables() {
  if (!IsScheduled()) {
    return absl::OkStatus();
  }
  node_to_stage_.clear();
  for (int64_t i = 0; i < stages_.size(); ++i) {
    for (Node* node : stages_[i].active_inputs()) {
      node_to_stage_[node] = i;
    }
    for (Node* node : stages_[i].logic()) {
      node_to_stage_[node] = i;
    }
    for (Node* node : stages_[i].active_outputs()) {
      node_to_stage_[node] = i;
    }
  }
  return absl::OkStatus();
}

absl::Status FunctionBase::RebuildSideTables() {
  // TODO(allight): The fact that there is so much crap in the function_base
  // itself is a problem. Having next's and params' in the function base doesn't
  // make a ton of sense.
  // NB Because of above the next-values/next_values_by_state_read_ and params
  // lists are updated in proc and function respectively.
  // NB We assume that node_iterators_ never gets invalidated.
  XLS_RETURN_IF_ERROR(InternalRebuildSideTables());
  XLS_RETURN_IF_ERROR(RebuildStageSideTables());
  return absl::OkStatus();
}

}  // namespace xls
