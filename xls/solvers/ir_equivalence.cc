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

#include "xls/solvers/ir_equivalence.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/topo_sort.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/solver.h"

namespace xls::solvers {

namespace {

std::optional<std::string> GetAssertKey(const Assert* asrt) {
  if (asrt->label().has_value()) {
    return asrt->label();
  }
  if (asrt->original_label().has_value()) {
    return asrt->original_label();
  }
  return std::nullopt;
}

absl::StatusOr<std::vector<Node*>> BuildAssertChecks(
    Function* f, const absl::flat_hash_map<Node*, Node*>& cloned_from_b) {
  absl::flat_hash_map<std::string, Assert*> original_asserts;
  absl::flat_hash_map<std::string, Assert*> transformed_asserts;
  absl::flat_hash_set<Node*> b_nodes;
  b_nodes.reserve(cloned_from_b.size());
  for (const auto& [_, clone] : cloned_from_b) {
    b_nodes.insert(clone);
  }

  for (Node* node : f->nodes()) {
    if (!node->Is<Assert>()) {
      continue;
    }
    if (b_nodes.contains(node)) {
      continue;
    }
    std::optional<std::string> key = GetAssertKey(node->As<Assert>());
    if (!key.has_value()) {
      continue;
    }
    if (!original_asserts.emplace(*key, node->As<Assert>()).second) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Duplicate assert label `%s` in original function", *key));
    }
  }

  for (const auto& [original_node, clone_node] : cloned_from_b) {
    if (!original_node->Is<Assert>()) {
      continue;
    }
    std::optional<std::string> key = GetAssertKey(original_node->As<Assert>());
    if (!key.has_value()) {
      continue;
    }
    if (!transformed_asserts.emplace(*key, clone_node->As<Assert>()).second) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Duplicate assert label `%s` in transformed function", *key));
    }
  }

  std::vector<Node*> checks;
  checks.reserve(original_asserts.size() + transformed_asserts.size());
  for (const auto& [label, original_assert] : original_asserts) {
    auto transformed_it = transformed_asserts.find(label);
    if (transformed_it != transformed_asserts.end()) {
      XLS_ASSIGN_OR_RETURN(Node * equality,
                           f->MakeNodeWithName<CompareOp>(
                               SourceInfo(), original_assert->condition(),
                               transformed_it->second->condition(), Op::kEq,
                               absl::StrCat("assert_", label, "_match")));
      checks.push_back(equality);
      transformed_asserts.erase(transformed_it);
    } else {
      checks.push_back(original_assert->condition());
    }
  }
  for (const auto& [_, transformed_assert] : transformed_asserts) {
    checks.push_back(transformed_assert->condition());
  }
  return checks;
}

absl::StatusOr<Node*> CombineChecks(Function* f,
                                    absl::Span<Node* const> checks) {
  XLS_RET_CHECK(!checks.empty());
  if (checks.size() == 1) {
    return checks.front();
  }
  return f->MakeNodeWithName<NaryOp>(SourceInfo(), checks, Op::kAnd,
                                     "z3_equivalence_checks");
}

class RemoveAssertsPass : public OptimizationFunctionBasePass {
 public:
  RemoveAssertsPass()
      : OptimizationFunctionBasePass(
            "remove_asserts", "remove asserts for z3 equivalence checking") {}

  RedundancyGuard GetRedundancyGuard(
      const OptimizationPassOptions& options,
      OptimizationContext& context) const override {
    return RedundancyGuard::CanSkip();
  }

  bool IsIdempotent() const override { return true; }

 protected:
  absl::StatusOr<bool> RunOnFunctionBaseInternal(
      FunctionBase* f, const OptimizationPassOptions& options,
      PassResults* results, OptimizationContext& ctx) const override {
    bool changed = false;
    XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes, ctx.TopoSort(f));
    for (Node* n : topo_sort_nodes) {
      if (n->Is<Assert>()) {
        XLS_RETURN_IF_ERROR(n->ReplaceUsesWith(n->operand(0)));
        XLS_RETURN_IF_ERROR(f->RemoveNode(n));
        changed = true;
      }
    }
    return changed;
  }
};

struct ClonedFunction {
  std::unique_ptr<Package> package;
  Function* function;
};

absl::Status ValidateMatchingSignatures(Function* a, Function* b) {
  if (!a->return_value()->GetType()->IsEqualTo(b->return_value()->GetType())) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Cannot prove equivalence of functions with differing "
                        "return types: %s vs %s",
                        a->return_value()->GetType()->ToString(),
                        b->return_value()->GetType()->ToString()));
  }

  if (a->params().size() != b->params().size()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Cannot prove equivalence of functions with differing "
                        "numbers of parameters: %d vs %d",
                        a->params().size(), b->params().size()));
  }

  for (int64_t i = 0; i < a->params().size(); ++i) {
    if (!a->params()[i]->GetType()->IsEqualTo(b->params()[i]->GetType())) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Cannot prove equivalence of functions with differing "
          "parameter %d types: %s vs %s",
          i, a->params()[i]->GetType()->ToString(),
          b->params()[i]->GetType()->ToString()));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<ClonedFunction> RunPreJoinPass(
    Function* original, const OptimizationPass& pass,
    const OptimizationPassOptions& pass_options, bool ignore_asserts) {
  auto package = std::make_unique<Package>(
      absl::StrFormat("%s_pre_join", original->package()->name()));
  XLS_ASSIGN_OR_RETURN(
      Function * cloned,
      original->Clone(absl::StrFormat("%s_pre_join", original->name()),
                      package.get()));
  XLS_RETURN_IF_ERROR(package->SetTop(cloned));

  OptimizationContext ctx;
  PassResults res;
  if (ignore_asserts) {
    OptimizationCompoundPass cleanup(
        "pre_join_cleanup", "Remove asserts and dead code before pre-join");
    cleanup.Add<RemoveAssertsPass>();
    cleanup.Add<DeadCodeEliminationPass>();
    // Use separate results so cleanup does not consume the caller's
    // bisect_limit budget or leak state into the caller-supplied pass run.
    PassResults cleanup_res;
    XLS_RETURN_IF_ERROR(
        cleanup.Run(package.get(), {}, &cleanup_res, ctx).status())
        << "Unable to remove asserts and dead code prior to pre-join "
           "optimization!";
  }

  XLS_RETURN_IF_ERROR(pass.Run(package.get(), pass_options, &res, ctx).status())
      << "Pre-join optimization pass failed!";

  XLS_RET_CHECK(package->GetTop() == std::optional<FunctionBase*>(cloned))
      << "Pre-join optimization pass removed or replaced the top function";
  XLS_RET_CHECK(original->return_value()->GetType()->IsEqualTo(
      cloned->return_value()->GetType()))
      << "Pre-join optimization pass changed return type from "
      << original->return_value()->GetType()->ToString() << " to "
      << cloned->return_value()->GetType()->ToString();
  XLS_RET_CHECK_EQ(original->params().size(), cloned->params().size())
      << "Pre-join optimization pass changed parameter count";
  for (int64_t i = 0; i < original->params().size(); ++i) {
    XLS_RET_CHECK(
        original->param(i)->GetType()->IsEqualTo(cloned->param(i)->GetType()))
        << "Pre-join optimization pass changed parameter " << i << " type from "
        << original->param(i)->GetType()->ToString() << " to "
        << cloned->param(i)->GetType()->ToString();
  }
  return ClonedFunction{.package = std::move(package), .function = cloned};
}

}  // namespace

absl::StatusOr<ProverResult> TryProveEquivalence(
    Function* a, Function* b, const EquivalenceOptions& options) {
  XLS_RETURN_IF_ERROR(ValidateMatchingSignatures(a, b));

  Function* lhs = a;
  Function* rhs = b;
  std::unique_ptr<Package> lhs_package;
  std::unique_ptr<Package> rhs_package;
  if (options.pre_join_pass != nullptr) {
    XLS_ASSIGN_OR_RETURN(
        ClonedFunction opt_lhs,
        RunPreJoinPass(a, *options.pre_join_pass, options.pass_options,
                       options.ignore_asserts));
    XLS_ASSIGN_OR_RETURN(
        ClonedFunction opt_rhs,
        RunPreJoinPass(b, *options.pre_join_pass, options.pass_options,
                       options.ignore_asserts));
    lhs_package = std::move(opt_lhs.package);
    rhs_package = std::move(opt_rhs.package);
    lhs = opt_lhs.function;
    rhs = opt_rhs.function;
  }

  std::unique_ptr<Package> to_test = std::make_unique<Package>(
      absl::StrFormat("%s_tester", a->package()->name()));
  XLS_ASSIGN_OR_RETURN(
      Function * to_test_func,
      lhs->Clone(absl::StrFormat("%s_test", a->name()), to_test.get()));
  XLS_RETURN_IF_ERROR(to_test->SetTop(to_test_func));

  // Patch rhs into to_test. Wire up parameters to those at the same index in
  // to_test_func so we can test whether the two functions are semantically
  // equivalent by checking a single miter return value.
  absl::flat_hash_map<Node*, Node*> node_map;
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort_nodes, TopoSort(rhs));
  for (Node* n : topo_sort_nodes) {
    if (n->Is<Param>()) {
      XLS_ASSIGN_OR_RETURN(int64_t index, rhs->GetParamIndex(n->As<Param>()));
      node_map[n] = to_test_func->param(index);
      continue;
    }
    std::vector<Node*> new_ops;
    new_ops.reserve(n->operand_count());
    for (Node* op : n->operands()) {
      new_ops.push_back(node_map[op]);
    }
    XLS_ASSIGN_OR_RETURN(node_map[n],
                         n->CloneInNewFunction(new_ops, to_test_func));
  }

  // Add check.
  Node* original_result = to_test_func->return_value();
  Node* transformed_result = node_map[rhs->return_value()];
  std::vector<Node*> checks;
  XLS_ASSIGN_OR_RETURN(Node * result_compare,
                       to_test_func->MakeNodeWithName<CompareOp>(
                           SourceInfo(), original_result, transformed_result,
                           Op::kEq, "TestCheck"));
  checks.push_back(result_compare);
  if (!options.ignore_asserts) {
    XLS_ASSIGN_OR_RETURN(auto assert_checks,
                         BuildAssertChecks(to_test_func, node_map));
    checks.insert(checks.end(), assert_checks.begin(), assert_checks.end());
  }
  XLS_ASSIGN_OR_RETURN(Node * new_ret, CombineChecks(to_test_func, checks));
  XLS_RETURN_IF_ERROR(to_test_func->set_return_value(new_ret));

  // Remove asserts prior to optimization and translation (the solver does not
  // understand them yet). If assert semantics are being checked, those checks
  // have been encoded into the return value already. Run DCE afterward so dead
  // assert condition cones are not fed into the miter pass or solver.
  OptimizationCompoundPass cleanup("miter_cleanup",
                                   "Remove asserts and dead code from miter");
  cleanup.Add<RemoveAssertsPass>();
  cleanup.Add<DeadCodeEliminationPass>();
  OptimizationContext ctx;
  // Use separate results so cleanup does not consume the caller's
  // bisect_limit budget or leak state into the miter pass run.
  PassResults cleanup_res;
  XLS_RETURN_IF_ERROR(
      cleanup.Run(to_test.get(), {}, &cleanup_res, ctx).status())
      << "Unable to remove asserts and dead code from the miter!";
  PassResults res;

  if (options.miter_pass != nullptr) {
    XLS_RETURN_IF_ERROR(
        options.miter_pass->Run(to_test.get(), options.pass_options, &res, ctx)
            .status())
        << "Miter optimization pass failed!";
    XLS_RET_CHECK(to_test->GetTop() ==
                  std::optional<FunctionBase*>(to_test_func))
        << "Miter optimization pass removed or replaced the miter function";
    XLS_RET_CHECK_EQ(to_test_func->params().size(), a->params().size())
        << "Miter optimization pass changed parameter count";
    for (int64_t i = 0; i < a->params().size(); ++i) {
      XLS_RET_CHECK(
          to_test_func->param(i)->GetType()->IsEqualTo(a->param(i)->GetType()))
          << "Miter optimization pass changed parameter " << i << " type from "
          << a->param(i)->GetType()->ToString() << " to "
          << to_test_func->param(i)->GetType()->ToString();
    }
    XLS_RET_CHECK(to_test_func->return_value()->GetType()->IsBits() &&
                  to_test_func->return_value()->GetType()->GetFlatBitCount() ==
                      1)
        << "Miter optimization pass changed return type to "
        << to_test_func->return_value()->GetType()->ToString();
  }

  Node* miter_ret = to_test_func->return_value();
  if (miter_ret->Is<Literal>()) {
    const Bits& result_bits = miter_ret->As<Literal>()->value().bits();
    if (result_bits.IsOne()) {
      return ProvenTrue{};
    }
    if (result_bits.IsZero()) {
      // Constant 0 means every input assignment is a valid counterexample.
      absl::flat_hash_map<Node*, Value> mapped_counterexample;
      mapped_counterexample.reserve(a->params().size() * 2);
      for (int64_t i = 0; i < a->params().size(); ++i) {
        Value zero = ZeroOfType(a->param(i)->GetType());
        mapped_counterexample[a->param(i)] = zero;
        mapped_counterexample[b->param(i)] = std::move(zero);
      }
      return ProvenFalse{
          .counterexample = std::move(mapped_counterexample),
          .message = "Miter return value simplified to constant 0.",
      };
    }
  }

  // Run prover on the current return value (rather than a pre-pass Node*).
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<Solver> solver,
                       CreateSolver(options.solver));
  XLS_ASSIGN_OR_RETURN(
      ProverResult base_result,
      solver->TryProve(to_test_func, miter_ret, Predicate::NotEqualToZero(),
                       options.limit));
  // Remap miter parameters back to the original functions' parameters.
  return std::visit(
      Visitor{
          [](ProvenTrue t) -> absl::StatusOr<ProverResult> { return t; },
          [&](ProvenFalse f) -> absl::StatusOr<ProverResult> {
            if (f.counterexample.ok()) {
              absl::flat_hash_map<Node*, Value> mapped_counterexample;
              mapped_counterexample.reserve(a->params().size() * 2);
              for (const auto& [param, value] : *f.counterexample) {
                if (!param->Is<Param>()) {
                  continue;
                }
                XLS_ASSIGN_OR_RETURN(int64_t idx, to_test_func->GetParamIndex(
                                                      param->As<Param>()));
                mapped_counterexample[a->param(idx)] = value;
                mapped_counterexample[b->param(idx)] = value;
              }
              f.counterexample = std::move(mapped_counterexample);
            }
            return f;
          },
      },
      std::move(base_result));
}

absl::StatusOr<ProverResult> TryProveEquivalence(Function* a, Function* b,
                                                 bool ignore_asserts,
                                                 SolverKind kind,
                                                 SolverLimit limit) {
  return TryProveEquivalence(a, b,
                             EquivalenceOptions{
                                 .solver = kind,
                                 .limit = limit,
                                 .ignore_asserts = ignore_asserts,
                             });
}

absl::StatusOr<ProverResult> TryProveEquivalence(
    Function* original,
    absl::FunctionRef<absl::Status(Package*, Function*)> run_pass,
    const EquivalenceOptions& options) {
  std::unique_ptr<Package> to_transform = std::make_unique<Package>(
      absl::StrFormat("%s_copy", original->package()->name()));
  XLS_ASSIGN_OR_RETURN(
      Function * to_transform_func,
      original->Clone(absl::StrFormat("%s_copy", original->name()),
                      to_transform.get()));
  XLS_RETURN_IF_ERROR(to_transform->SetTop(to_transform_func));
  XLS_RETURN_IF_ERROR(run_pass(to_transform.get(), to_transform_func));

  return TryProveEquivalence(original, to_transform_func, options);
}

absl::StatusOr<ProverResult> TryProveEquivalence(
    Function* original,
    const std::function<absl::Status(Package*, Function*)>& run_pass,
    SolverKind kind, SolverLimit limit) {
  return TryProveEquivalence(
      original, absl::FunctionRef<absl::Status(Package*, Function*)>(run_pass),
      EquivalenceOptions{.solver = kind, .limit = limit});
}

}  // namespace xls::solvers
