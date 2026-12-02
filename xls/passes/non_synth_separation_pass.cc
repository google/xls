// Copyright 2025 The XLS Authors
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

#include "xls/passes/non_synth_separation_pass.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "cppitertools/reversed.hpp"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/channel.h"
#include "xls/ir/dfs_visitor.h"
#include "xls/ir/fileno.h"
#include "xls/ir/function_base.h"
#include "xls/ir/name_uniquer.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"

namespace xls {
namespace {

// This visitor removes non-synthesizable nodes from a function base.
class RemoveNonSynthNodesVisitor : public DfsVisitorWithDefault {
 public:
  explicit RemoveNonSynthNodesVisitor(FunctionBase* function_base)
      : function_base_(function_base) {}

  absl::Status HandleAssert(Assert* assert) override {
    // Replace the assert with its token before deleting it so that nodes using
    // it as an operand are not left with empty operands.
    XLS_RETURN_IF_ERROR(assert->ReplaceUsesWith(assert->token()));
    XLS_RETURN_IF_ERROR(function_base_->RemoveNode(assert));
    return absl::OkStatus();
  }

  absl::Status HandleTrace(Trace* trace) override {
    XLS_RETURN_IF_ERROR(trace->ReplaceUsesWith(trace->token()));
    XLS_RETURN_IF_ERROR(function_base_->RemoveNode(trace));
    return absl::OkStatus();
  }

  absl::Status HandleCover(Cover* cover) override {
    XLS_RETURN_IF_ERROR(
        cover->ReplaceUsesWithNew<Tuple>(std::vector<Node*>()).status());
    XLS_RETURN_IF_ERROR(function_base_->RemoveNode(cover));
    return absl::OkStatus();
  }

  absl::Status DefaultHandler(Node* node) override { return absl::OkStatus(); }

 private:
  FunctionBase* function_base_;
};

// This visitor replaces gate nodes with equivalent select nodes in a function.
class ReplaceGatesWithSelectsVisitor : public DfsVisitorWithDefault {
 public:
  explicit ReplaceGatesWithSelectsVisitor(Function* f) : f_(f) {}

  absl::Status HandleGate(Gate* gate) override {
    XLS_ASSIGN_OR_RETURN(
        Node * zero_literal,
        f_->MakeNode<Literal>(gate->loc(), ZeroOfType(gate->GetType())));
    XLS_RETURN_IF_ERROR(
        gate->ReplaceUsesWithNew<Select>(
                gate->condition(),
                /*cases=*/std::vector<Node*>({zero_literal, gate->data()}),
                /*default_value=*/std::nullopt)
            .status());
    XLS_RETURN_IF_ERROR(f_->RemoveNode(gate));
    return absl::OkStatus();
  }

  absl::Status DefaultHandler(Node* node) override { return absl::OkStatus(); }

 private:
  Function* f_;
};

absl::Status InsertInvokeInProc(Proc* proc, Function* non_synth_function,
                                std::vector<Node*> non_synth_args) {
  XLS_RETURN_IF_ERROR(proc->MakeNode<Invoke>(proc->nodes().begin()->loc(),
                                             non_synth_args, non_synth_function)
                          .status());
  return absl::OkStatus();
}

absl::Status InsertInvokeInFunction(Function* f, Function* non_synth_function) {
  XLS_RETURN_IF_ERROR(
      f->MakeNode<Invoke>(
           f->nodes().begin()->loc(),
           std::vector<Node*>(f->params().begin(), f->params().end()),
           non_synth_function)
          .status());
  return absl::OkStatus();
}

absl::Status MakeFunctionReturnUseless(Function* f) {
  XLS_ASSIGN_OR_RETURN(
      Node * default_tuple,
      f->MakeNode<Tuple>(f->nodes().begin()->loc(), std::vector<Node*>()));
  XLS_RETURN_IF_ERROR(f->set_return_value(default_tuple));
  return absl::OkStatus();
}

// This visitor creates a new function from a proc with all of the same nodes
// except proc only nodes which get their values passed to the new function as
// parameters.
class CloneProcAsFunctionVisitor : public DfsVisitorWithDefault {
 public:
  CloneProcAsFunctionVisitor(Function* non_synth_function,
                             std::string_view loc_name)
      : non_synth_function_(non_synth_function),
        non_synth_loc_(non_synth_function_->package()->AddSourceLocation(
            loc_name, Lineno(0), Colno(0))) {}

  // Track the send token graph.
  //
  // TODO(allight): If we end up creating a 'try_send' as has been suggested
  // this will need to be updated to take the result of that send.
  absl::Status HandleSend(Send* send) override {
    node_map_[send] = node_map_[send->token()];
    return absl::OkStatus();
  }

  absl::Status HandlePeek(Peek* peek) override {
    return HandleReceiveOrPeek(peek);
  }

  absl::Status HandleReceive(Receive* receive) override {
    return HandleReceiveOrPeek(receive);
  }

  // Slice out any token.
  absl::Status HandleStateRead(StateRead* state_read) override {
    // Don't bother to create anything for pure token state elements.
    if (state_read->GetType()->IsToken()) {
      XLS_ASSIGN_OR_RETURN(
          node_map_[state_read],
          non_synth_function_->MakeNode<Literal>(
              state_read->loc().Extend(non_synth_loc_), Value::Token()));
      return absl::OkStatus();
    }
    std::string param_name = NodeNameFormat(
        "%v_param", NodeNameOr{state_read, absl::StrFormat("state_read_%d",
                                                           state_read->id())});
    StateRead* non_synth_read = state_read;
    if (!state_read->state_element()->non_synthesizable()) {
      std::string nonsynth_read_name = NodeNameFormat(
          "%v_non_synth_read",
          NodeNameOr{state_read,
                     absl::StrFormat("state_read_%d", state_read->id())});
      // Clone the state-read and state element to get a non-synth element.
      Proc* src_proc = state_read->function_base()->AsProcOrDie();
      XLS_ASSIGN_OR_RETURN(
          StateElement * non_synth_element,
          GetOrAddNonSynthStateElement(src_proc, state_read->state_element()));
      XLS_ASSIGN_OR_RETURN(
          non_synth_read,
          src_proc->MakeNodeWithName<StateRead>(
              state_read->loc(), non_synth_element, state_read->predicate(),
              state_read->label(), nonsynth_read_name));
      XLS_RET_CHECK(non_synth_element->non_synthesizable())
          << non_synth_element;
      VLOG(2) << "Created non-synth element: " << non_synth_element->ToString();
    }
    non_synth_reads_map_[state_read] = non_synth_read;
    if (!TypeHasToken(state_read->GetType())) {
      XLS_ASSIGN_OR_RETURN(
          Node * param, non_synth_function_->MakeNodeWithName<Param>(
                            state_read->loc().Extend(non_synth_loc_),
                            state_read->state_element()->type(), param_name));
      node_map_[state_read] = param;
      args_.push_back(non_synth_read);
      return absl::OkStatus();
    }
    // Assert/trace/cover ordering is not really observable at the proc/func
    // level and the scheduler has significant freedom to reorder them during
    // codegen. This means we can simply break all cross activation token edges
    // feeding the asserts/trace/covers and just give them all a new token to
    // order themselves with.
    //
    // TODO(allight): We should consider collapsing all tokens in state elements
    // together in some cases.
    Node* inp = non_synth_read;
    std::vector<std::vector<int64_t>> removed_tokens;
    while (true) {
      LeafTypeTree<std::monostate> ltt(inp->GetType(), std::monostate{});
      XLS_ASSIGN_OR_RETURN(
          std::optional<std::vector<int64_t>> token_indexes,
          leaf_type_tree::FindMatchingIndex<std::monostate>(
              ltt.AsView(),
              [](Type* t, auto& v, auto idx) -> absl::StatusOr<bool> {
                return t->IsToken();
              }));
      if (!token_indexes) {
        break;
      }
      XLS_ASSIGN_OR_RETURN(inp, RemoveFromTuple(inp, *token_indexes));
      removed_tokens.push_back(*std::move(token_indexes));
    }
    XLS_ASSIGN_OR_RETURN(Node * param,
                         non_synth_function_->MakeNodeWithName<Param>(
                             state_read->loc().Extend(non_synth_loc_),
                             inp->GetType(), param_name));
    // Restore the tokens. Just use literal token for all of them.
    XLS_ASSIGN_OR_RETURN(
        Node * token, non_synth_function_->MakeNode<Literal>(
                          param->loc().Extend(non_synth_loc_), Value::Token()));

    for (absl::Span<int64_t const> indices : iter::reversed(removed_tokens)) {
      XLS_ASSIGN_OR_RETURN(param, InsertIntoTuple(param, token, indices));
    }
    node_map_[state_read] = param;
    args_.push_back(inp);
    return absl::OkStatus();
  }

  // Do not transfer the next node to the new function. We hook up
  // the next_value for the non-synth state element however.
  absl::Status HandleNext(Next* next) override {
    if (next->state_element()->type()->IsToken() ||
        next->state_element()->non_synthesizable()) {
      // We didn't need to copy anything so can just ignore this.
      return absl::OkStatus();
    }
    Proc* src_proc = next->function_base()->AsProcOrDie();
    XLS_ASSIGN_OR_RETURN(
        StateElement * non_synth_element,
        GetOrAddNonSynthStateElement(src_proc, next->state_element()));

    std::string non_synth_name = NodeNameFormat("%s_non_synth", next);

    XLS_RETURN_IF_ERROR(
        src_proc
            ->MakeNodeWithName<Next>(next->loc(), non_synth_element,
                                     next->value(), next->predicate(),
                                     next->label(), non_synth_name)
            .status());
    return absl::OkStatus();
  }

  // Clone all other nodes to the new function.
  absl::Status DefaultHandler(Node* node) override {
    std::vector<Node*> new_operands;
    for (Node* operand : node->operands()) {
      new_operands.push_back(node_map_.at(operand));
    }
    XLS_ASSIGN_OR_RETURN(
        Node * new_node,
        node->CloneInNewFunction(new_operands, non_synth_function_));
    new_node->SetLoc(new_node->loc().Extend(non_synth_loc_));
    node_map_[node] = new_node;
    return absl::OkStatus();
  }

  Function* f() { return non_synth_function_; }
  std::vector<Node*> args() { return args_; }

 private:
  absl::Status HandleReceiveOrPeek(ChannelNode* node) {
    XLS_RET_CHECK(node->Is<Receive>() || node->Is<Peek>());
    // We don't need to hold the token itself.
    Type* inp_type = node->package()->GetTupleType(
        node->GetType()->AsTupleOrDie()->element_types().subspan(1));
    std::string_view prefix = node->Is<Receive>() ? "recv" : "peek";
    std::string param_name = NodeNameFormat(
        "%v_param",
        NodeNameOr{node, absl::StrFormat("%s_%d", prefix, node->id())});
    XLS_ASSIGN_OR_RETURN(Node * param,
                         non_synth_function_->MakeNodeWithName<Param>(
                             node->loc(), inp_type, param_name));
    // Splice in the token.
    XLS_ASSIGN_OR_RETURN(node_map_[node],
                         InsertIntoTuple(param, node_map_[node->token()], {0}));
    // Make the invoke arg.
    XLS_ASSIGN_OR_RETURN(Node * sliced_node, SliceTuple(node, 1));
    args_.push_back(sliced_node);
    return absl::OkStatus();
  }

  absl::StatusOr<StateElement*> GetOrAddNonSynthStateElement(
      Proc* proc, StateElement* state_element) {
    XLS_RET_CHECK(!state_element->non_synthesizable());
    if (auto it = non_synth_element_map_.find(state_element);
        it != non_synth_element_map_.end()) {
      return it->second;
    }
    std::string name = absl::StrCat(state_element->name(), "_non_synth");
    XLS_ASSIGN_OR_RETURN(StateElement * new_element,
                         proc->AppendUnreadStateElement(
                             name, state_element->initial_value(),
                             /*non_synthesizable=*/true, state_element->loc()));
    non_synth_element_map_[state_element] = new_element;
    return new_element;
  }

  Function* non_synth_function_;
  SourceLocation non_synth_loc_;
  absl::flat_hash_map<Node*, Node*> node_map_;
  std::vector<Node*> args_;
  absl::flat_hash_map<StateElement*, StateElement*> non_synth_element_map_;
  absl::flat_hash_map<StateRead*, StateRead*> non_synth_reads_map_;
};

absl::StatusOr<std::pair<Function*, std::vector<Node*>>> CloneProcAsFunction(
    Proc* proc, std::string_view non_synth_function_name, Package* p,
    OptimizationContext& context) {
  Function* f =
      p->AddFunction(std::make_unique<Function>(non_synth_function_name, p));
  CloneProcAsFunctionVisitor clone_function_visitor(
      f, /*loc_name=*/absl::StrFormat(
          "<Generated non-synthesizable function for %s>", proc->name()));
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes,
                       context.TopoSort(proc));
  for (Node* n : topo_sort_nodes) {
    XLS_RETURN_IF_ERROR(n->VisitSingleNode(&clone_function_visitor));
  }
  return std::make_pair(clone_function_visitor.f(),
                        clone_function_visitor.args());
}

bool IsNonSynthNode(Node* node) {
  return node->OpIn({Op::kAssert, Op::kTrace, Op::kCover});
}

}  // namespace

absl::StatusOr<bool> NonSynthSeparationPass::RunInternal(
    Package* p, const OptimizationPassOptions& options, PassResults* results,
    OptimizationContext& context) const {
  bool changed = false;
  NameUniquer name_uniquer(/*separator=*/"_", p->GetFunctionNames());
  for (FunctionBase* function_base : p->GetFunctionBases()) {
    // No need to create a new function for function bases that don't contain
    // non-synthesizable nodes.
    if (absl::c_none_of(function_base->nodes(), IsNonSynthNode)) {
      continue;
    }
    changed = true;
    // Use "non_synth_" as a prefix for the new non-synthesizable function. If
    // the function name is already taken, the name uniquer will modify the
    // prefix to make the name unique.
    std::string non_synth_function_name = name_uniquer.GetSanitizedUniqueName(
        absl::StrFormat("non_synth_%s", function_base->name()));
    Function* non_synth_function = nullptr;
    if (function_base->IsFunction()) {
      Function* f = function_base->AsFunctionOrDie();
      // Clone the function to act as its non-sythesizable version.
      XLS_ASSIGN_OR_RETURN(non_synth_function,
                           f->Clone(non_synth_function_name, p));
      // Remove the return value of the non-synthesizable function.
      XLS_RETURN_IF_ERROR(MakeFunctionReturnUseless(non_synth_function));
      // Insert an invoke to the non-synthesizable function so that the
      // non-sythesizing nodes are reachable from the top function while being
      // optimized separately.
      XLS_RETURN_IF_ERROR(InsertInvokeInFunction(f, non_synth_function));
    } else if (function_base->IsProc()) {
      Proc* proc = function_base->AsProcOrDie();
      std::vector<Node*> non_synth_args;
      // Clone the proc as a non-sythesizable function. Proc only nodes are
      // removed and any node that uses the proc only nodes retrieve their
      // values from new function parameters.
      XLS_ASSIGN_OR_RETURN(
          std::tie(non_synth_function, non_synth_args),
          CloneProcAsFunction(proc, non_synth_function_name, p, context));
      // Add a useless return type to the function.
      XLS_RETURN_IF_ERROR(MakeFunctionReturnUseless(non_synth_function));
      // Create an invoke in the proc to the non-synthesizable function. Pass
      // the proc only nodes as arguments.
      XLS_RETURN_IF_ERROR(
          InsertInvokeInProc(proc, non_synth_function, non_synth_args));
      XLS_RETURN_IF_ERROR(proc->RebuildSideTables());
    } else {
      return absl::InternalError(
          "Cannot perform non-synth separation on blocks");
    }
    // Annotate the non-synth function.
    non_synth_function->set_non_synth(true);
    // Replace gate nodes in the non-synthesizable function with equivalent
    // select nodes because gates are special power-optimization nodes that we
    // generally won't remove so we don't want to duplicate them.
    ReplaceGatesWithSelectsVisitor replace_gates_visitor(non_synth_function);
    XLS_ASSIGN_OR_RETURN(std::vector<Node*> non_synth_nodes,
                         context.TopoSort(non_synth_function));
    for (Node* node : non_synth_nodes) {
      XLS_RETURN_IF_ERROR(node->VisitSingleNode(&replace_gates_visitor));
    }
    // Remove the non-synthesizable nodes from the original function base.
    RemoveNonSynthNodesVisitor remove_visitor(function_base);
    XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes,
                         context.TopoSort(function_base));
    for (Node* node : topo_sort_nodes) {
      XLS_RETURN_IF_ERROR(node->VisitSingleNode(&remove_visitor));
    }
  }
  return changed;
}

}  // namespace xls
