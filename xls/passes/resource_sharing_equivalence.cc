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

#include "xls/passes/resource_sharing_equivalence.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/const_init.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional_ref.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/estimators/area_model/area_estimator.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/node.h"
#include "xls/ir/node_util.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/topo_sort.h"
#include "xls/ir/type.h"
#include "xls/ir/value_utils.h"

namespace xls {

namespace {

// Returns true if both nodes are bits-typed.
bool BothBitsTyped(Node* a, Node* b) {
  return a->GetType()->IsBits() && b->GetType()->IsBits();
}

// Returns true if `src` and `dst` are bit-typed and `src` is
// narrower or equal in width to `dst`.
bool LessThanOrEqualBitwidth(Node* src, Node* dst) {
  if (!BothBitsTyped(src, dst)) {
    return false;
  }
  if (src->BitCountOrDie() > dst->BitCountOrDie()) {
    return false;
  }
  for (int i = 0; i < src->operand_count(); ++i) {
    if (!BothBitsTyped(src->operand(i), dst->operand(i))) {
      return false;
    }
    if (src->operand(i)->BitCountOrDie() > dst->operand(i)->BitCountOrDie()) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<double> EstimateAreaForNodes(
    const AreaEstimator& area_estimator,
    std::function<absl::Status(Package* p, FunctionBuilder* fb)> build_fn) {
  Package p("area_check");
  FunctionBuilder fb("area_check", &p);
  XLS_RETURN_IF_ERROR(build_fn(&p, &fb));
  XLS_ASSIGN_OR_RETURN(Function * f, fb.Build());
  double area = 0.0;
  for (Node* node : f->nodes()) {
    if (node->Is<Param>()) {
      continue;
    }
    XLS_ASSIGN_OR_RETURN(double node_area,
                         area_estimator.GetOperationAreaInSquareMicrons(node));
    area += node_area;
  }
  return area;
}

using NodeToMappings =
    absl::flat_hash_map<Node*, std::unique_ptr<EquivalenceMapping>>;

absl::StatusOr<Node*> ExtendIf(FunctionBase* f, Node* node,
                               int64_t target_width, Op ext_op) {
  XLS_RET_CHECK_LE(node->BitCountOrDie(), target_width);
  if (node->BitCountOrDie() == target_width) {
    return node;
  }
  for (Node* user : node->users()) {
    if (user->function_base() == f && user->op() == ext_op &&
        user->BitCountOrDie() == target_width) {
      return user;
    }
  }
  return f->MakeNode<ExtendOp>(node->loc(), node, target_width, ext_op);
}

absl::StatusOr<Node*> FindOrMakeUnaryOp(FunctionBase* f, Node* operand, Op op) {
  for (Node* user : operand->users()) {
    if (user->function_base() == f && user->op() == op) {
      return user;
    }
  }
  return f->MakeNode<UnOp>(operand->loc(), operand, op);
}

// Applies self-inverse unary op `op` (`Op::kNeg` or `Op::kNot`) to `operand`,
// unwrapping `operand->operand(0)` if `operand` already has opcode `op`.
absl::StatusOr<Node*> ApplyOrUnwrapUnary(FunctionBase* f, Node* operand,
                                         Op op) {
  if (operand->op() == op) {
    return operand->operand(0);
  }
  return FindOrMakeUnaryOp(f, operand, op);
}

// `BitwidthExtendingEquivalenceMapping` handles nodes with identical ops where
// the src node and its operands are narrower than or equal to the dst
// node's bit widths.
class BitwidthExtendingEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::optional<NodeToMappings>> TryCreate(
      absl::Span<Node* const> sources, Node* dst) {
    for (Node* src : sources) {
      if (src->op() != dst->op()) {
        return std::nullopt;
      }
      if (src->operand_count() != dst->operand_count()) {
        return std::nullopt;
      }
      if (!LessThanOrEqualBitwidth(src, dst)) {
        return std::nullopt;
      }
    }
    return ComputeMappingsSourcesToDest<BitwidthExtendingEquivalenceMapping>(
        sources, dst);
  }

  using EquivalenceMapping::EquivalenceMapping;

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    return CloneEqMapping(this, map_node);
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    for (int i = 0; i < src_->operand_count(); ++i) {
      if (src_->operand(i)->BitCountOrDie() <
          dst_->operand(i)->BitCountOrDie()) {
        return true;
      }
    }
    return false;
  }

  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return src_->BitCountOrDie() < dst_->BitCountOrDie();
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), dst_->operand_count());
    std::vector<Node*> result;
    result.reserve(src_operands.size());
    for (int i = 0; i < src_operands.size(); ++i) {
      Node* op = src_operands[i];
      XLS_RET_CHECK(op->GetType()->IsBits());
      XLS_RET_CHECK(dst_->operand(i)->GetType()->IsBits());
      int64_t target_width = dst_->operand(i)->BitCountOrDie();
      bool is_shift_amt_node =
          dst_->OpIn({Op::kShll, Op::kShrl, Op::kShra}) && i == 1;
      // When extending a shift amount's bit width, always zero extend.
      Op ext_op = (IsSigned(const_cast<Node*>(dst_)) && !is_shift_amt_node)
                      ? Op::kSignExt
                      : Op::kZeroExt;
      XLS_ASSIGN_OR_RETURN(Node * ext, ExtendIf(f, op, target_width, ext_op));
      result.push_back(ext);
    }
    return result;
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    XLS_RET_CHECK(src_->GetType()->IsBits());
    XLS_RET_CHECK(dst_->GetType()->IsBits());
    if (src_->BitCountOrDie() < dst_->BitCountOrDie()) {
      return f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                                   /*start=*/0,
                                   /*width=*/src_->BitCountOrDie());
    }
    return dst_output;
  }
};

// `AddSubEquivalenceMapping` handles folding between `add` and `sub` nodes.
class AddSubEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::optional<NodeToMappings>> TryCreate(
      absl::Span<Node* const> sources, Node* dst) {
    if (!dst->OpIn({Op::kAdd, Op::kSub}) || dst->operand_count() != 2) {
      return std::nullopt;
    }
    for (Node* src : sources) {
      if (!src->OpIn({Op::kAdd, Op::kSub})) {
        return std::nullopt;
      }
      if (src->operand_count() != 2) {
        return std::nullopt;
      }
      if (!LessThanOrEqualBitwidth(src, dst)) {
        return std::nullopt;
      }
    }
    return ComputeMappingsSourcesToDest<AddSubEquivalenceMapping>(sources, dst);
  }

  using EquivalenceMapping::EquivalenceMapping;

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    return CloneEqMapping(this, map_node);
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    return true;
  }

  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return src_->BitCountOrDie() < dst_->BitCountOrDie();
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), 2);
    Node* op0 = src_operands[0];
    Node* op1 = src_operands[1];
    XLS_RET_CHECK(op0->GetType()->IsBits());
    XLS_RET_CHECK(op1->GetType()->IsBits());
    Node* dst_lhs = dst_->operand(0);
    Node* dst_rhs = dst_->operand(1);
    XLS_RET_CHECK(dst_lhs->GetType()->IsBits());
    XLS_RET_CHECK(dst_rhs->GetType()->IsBits());

    if (src_->op() != dst_->op()) {
      XLS_ASSIGN_OR_RETURN(op1, ApplyOrUnwrapUnary(f, op1, Op::kNeg));
    }

    XLS_ASSIGN_OR_RETURN(
        op0, ExtendIf(f, op0, dst_lhs->BitCountOrDie(), Op::kZeroExt));
    XLS_ASSIGN_OR_RETURN(
        op1, ExtendIf(f, op1, dst_rhs->BitCountOrDie(), Op::kZeroExt));

    return std::vector<Node*>{op0, op1};
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    XLS_RET_CHECK(src_->GetType()->IsBits());
    XLS_RET_CHECK(dst_->GetType()->IsBits());
    if (src_->BitCountOrDie() < dst_->BitCountOrDie()) {
      return f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                                   /*start=*/0,
                                   /*width=*/src_->BitCountOrDie());
    }
    return dst_output;
  }

  absl::StatusOr<double> EstimateAreaOverhead(
      const AreaEstimator& area_estimator, absl::Span<Node* const> operands,
      Node* output) const override {
    if (src_->op() != dst_->op()) {
      Node* op_to_negate = operands[1];
      if (op_to_negate->op() != Op::kNeg) {
        return EstimateAreaForNodes(
            area_estimator,
            [op_to_negate](Package* p, FunctionBuilder* fb) -> absl::Status {
              XLS_ASSIGN_OR_RETURN(
                  Type * input_type,
                  p->MapTypeFromOtherPackage(op_to_negate->GetType()));
              fb->Negate(fb->Param("value_to_negate", input_type));
              return absl::OkStatus();
            });
      }
    }
    return 0.0;
  }
};

// Returns true if `src` and `dst` belong to the same comparator grouping:
// equality (`eq`, `ne`) or inequality (`ult`, `ule`, `ugt`, `uge`, `slt`,
// `sle`, `sgt`, `sge`).
bool AreCompatibleComparators(Node* src, Node* dst) {
  if (!OpIsCompare(src->op()) || !OpIsCompare(dst->op())) {
    return false;
  }
  return src->OpIn({Op::kEq, Op::kNe}) == dst->OpIn({Op::kEq, Op::kNe});
}

absl::StatusOr<Node*> FindOrMakeConcat(FunctionBase* f, const SourceInfo& loc,
                                       absl::Span<Node* const> args) {
  if (!args.empty()) {
    for (Node* user : args[0]->users()) {
      if (user->Is<Concat>() && user->operands() == args) {
        return user;
      }
    }
  }
  return f->MakeNode<Concat>(loc, args);
}

// Swaps the most significant bits of `op0` and `op1`.
absl::StatusOr<std::pair<Node*, Node*>> SwapMsbs(FunctionBase* f, Node* op0,
                                                 Node* op1) {
  int64_t width = op0->BitCountOrDie();
  XLS_RET_CHECK_EQ(width, op1->BitCountOrDie());
  if (width <= 1) {
    return std::make_pair(op1, op0);
  }
  XLS_ASSIGN_OR_RETURN(
      Node * msb0, FindOrMakeBitSlice(op0, /*start=*/width - 1, /*width=*/1));
  XLS_ASSIGN_OR_RETURN(
      Node * msb1, FindOrMakeBitSlice(op1, /*start=*/width - 1, /*width=*/1));
  XLS_ASSIGN_OR_RETURN(
      Node * lsb0, FindOrMakeBitSlice(op0, /*start=*/0, /*width=*/width - 1));
  XLS_ASSIGN_OR_RETURN(
      Node * lsb1, FindOrMakeBitSlice(op1, /*start=*/0, /*width=*/width - 1));
  XLS_ASSIGN_OR_RETURN(
      Node * new_op0,
      FindOrMakeConcat(f, op0->loc(), std::vector<Node*>{msb1, lsb0}));
  XLS_ASSIGN_OR_RETURN(
      Node * new_op1,
      FindOrMakeConcat(f, op1->loc(), std::vector<Node*>{msb0, lsb1}));
  return std::make_pair(new_op0, new_op1);
}

// Returns the area of a single bit NOT gate, cached by AreaEstimator
absl::StatusOr<double> EstimateAreaForSingleBitInversion(
    const AreaEstimator& area_estimator) {
  static absl::Mutex mutex(absl::kConstInit);
  static absl::NoDestructor<absl::flat_hash_map<std::string, double>> cache
      ABSL_GUARDED_BY(mutex);
  std::string estimator_name = area_estimator.name();
  {
    absl::MutexLock lock(mutex);
    if (auto it = cache->find(estimator_name); it != cache->end()) {
      return it->second;
    }
  }
  XLS_ASSIGN_OR_RETURN(
      double area,
      EstimateAreaForNodes(
          area_estimator, [](Package* p, FunctionBuilder* fb) -> absl::Status {
            fb->Not(fb->Param("bit_to_invert", p->GetBitsType(1)));
            return absl::OkStatus();
          }));
  {
    absl::MutexLock lock(mutex);
    cache->emplace(estimator_name, area);
  }
  return area;
}

// `ComparatorEquivalenceMapping` handles folding within comparator operation
// groups: equalities and inequalities.
class ComparatorEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::optional<NodeToMappings>> TryCreate(
      absl::Span<Node* const> sources, Node* dst) {
    if (!OpIsCompare(dst->op()) || dst->operand_count() != 2) {
      return std::nullopt;
    }
    for (Node* src : sources) {
      if (!OpIsCompare(src->op()) || src->operand_count() != 2) {
        return std::nullopt;
      }
      if (!AreCompatibleComparators(src, dst)) {
        return std::nullopt;
      }
      if (!LessThanOrEqualBitwidth(src, dst)) {
        return std::nullopt;
      }
    }
    return ComputeMappingsSourcesToDest<ComparatorEquivalenceMapping>(sources,
                                                                      dst);
  }

  using EquivalenceMapping::EquivalenceMapping;

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    return CloneEqMapping(this, map_node);
  }

  bool RequiresMsbSwap() const {
    if (IsSignedCompare(src_) == IsSignedCompare(dst_)) {
      return false;
    }
    // If dst is wider and we map from unsigned to signed, skip MSB swap.
    if (IsUnsignedCompare(src_) && IsSignedCompare(dst_)) {
      return src_->operand(0)->BitCountOrDie() ==
             dst_->operand(0)->BitCountOrDie();
    }
    return true;
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    if (RequiresMsbSwap()) {
      return true;
    }
    XLS_ASSIGN_OR_RETURN(bool requires_swap,
                         RequiresOperandSwap(src_->op(), dst_->op()));
    if (requires_swap) {
      return true;
    }
    for (int i = 0; i < src_->operand_count(); ++i) {
      if (src_->operand(i)->BitCountOrDie() <
          dst_->operand(i)->BitCountOrDie()) {
        return true;
      }
    }
    return false;
  }

  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return RequiresOutputInversion(src_->op(), dst_->op());
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), 2);
    Node* op0 = src_operands[0];
    Node* op1 = src_operands[1];
    XLS_RET_CHECK(op0->GetType()->IsBits());
    XLS_RET_CHECK(op1->GetType()->IsBits());
    Node* dst_lhs = dst_->operand(0);
    Node* dst_rhs = dst_->operand(1);
    XLS_RET_CHECK(dst_lhs->GetType()->IsBits());
    XLS_RET_CHECK(dst_rhs->GetType()->IsBits());

    XLS_ASSIGN_OR_RETURN(bool requires_swap,
                         RequiresOperandSwap(src_->op(), dst_->op()));
    if (requires_swap) {
      std::swap(op0, op1);
    }

    if (RequiresMsbSwap()) {
      XLS_ASSIGN_OR_RETURN(std::tie(op0, op1), SwapMsbs(f, op0, op1));
    }

    Op ext_op = (!IsUnsignedCompare(src_) && !IsUnsignedCompare(dst_))
                    ? Op::kSignExt
                    : Op::kZeroExt;
    XLS_ASSIGN_OR_RETURN(op0,
                         ExtendIf(f, op0, dst_lhs->BitCountOrDie(), ext_op));
    XLS_ASSIGN_OR_RETURN(op1,
                         ExtendIf(f, op1, dst_rhs->BitCountOrDie(), ext_op));

    return std::vector<Node*>{op0, op1};
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    XLS_RET_CHECK(src_->GetType()->IsBits());
    XLS_RET_CHECK(dst_->GetType()->IsBits());
    XLS_ASSIGN_OR_RETURN(bool requires_inversion,
                         RequiresOutputInversion(src_->op(), dst_->op()));
    if (requires_inversion) {
      return f->MakeNode<UnOp>(dst_output->loc(), dst_output, Op::kNot);
    }
    return dst_output;
  }

  absl::StatusOr<double> EstimateAreaOverhead(
      const AreaEstimator& area_estimator, absl::Span<Node* const> operands,
      Node* output) const override {
    XLS_ASSIGN_OR_RETURN(bool result_inversion, RequiresOutputTransformation());
    if (result_inversion) {
      return EstimateAreaForSingleBitInversion(area_estimator);
    }
    return 0.0;
  }

  static absl::StatusOr<bool> RequiresOutputInversion(Op src_op, Op dst_op) {
    src_op = SignedCompareToUnsigned(src_op).value_or(src_op);
    dst_op = SignedCompareToUnsigned(dst_op).value_or(dst_op);
    XLS_ASSIGN_OR_RETURN(Op invert_dst_op, InvertComparisonOp(dst_op));
    XLS_ASSIGN_OR_RETURN(Op rev_dst_op, ReverseComparisonOp(dst_op));
    XLS_ASSIGN_OR_RETURN(Op invert_rev_dst_op, InvertComparisonOp(rev_dst_op));
    // Inverting the op, e.g. from ult to uge, requires not-ing the result
    return src_op == invert_dst_op || src_op == invert_rev_dst_op;
  }

  static absl::StatusOr<bool> RequiresOperandSwap(Op src_op, Op dst_op) {
    src_op = SignedCompareToUnsigned(src_op).value_or(src_op);
    dst_op = SignedCompareToUnsigned(dst_op).value_or(dst_op);
    XLS_ASSIGN_OR_RETURN(Op rev_dst_op, ReverseComparisonOp(dst_op));
    // If equality comparison, no operand swap is needed:
    if (rev_dst_op == dst_op) {
      return false;
    }
    XLS_ASSIGN_OR_RETURN(Op invert_rev_dst_op, InvertComparisonOp(rev_dst_op));
    // Reversing the op, e.g. from ult to ugt, requires swapping the operands.
    return src_op == rev_dst_op || src_op == invert_rev_dst_op;
  }
};

// Temporary `Package` holding synthetic equivalence-mapping destinations and
// decompositions. `EquivalenceMapping` auto-retains any `TempPackage`
// referenced by its nodes via `dynamic_cast` and `shared_from_this()`.
class TempPackage : public Package,
                    public std::enable_shared_from_this<TempPackage> {
 public:
  using Package::Package;
};

struct PackageAndNode {
  std::shared_ptr<TempPackage> package;
  Node* node;
};

template <typename BuilderFn>
absl::StatusOr<PackageAndNode> CreateModifiedDstAndPackage(BuilderFn builder) {
  auto tmp_package = std::make_shared<TempPackage>("tmp_package");
  FunctionBuilder fb("tmp_fn", tmp_package.get());
  BValue modified_dst = builder(tmp_package.get(), fb);
  XLS_RETURN_IF_ERROR(fb.Build().status());
  return PackageAndNode{std::move(tmp_package), modified_dst.node()};
}

absl::StatusOr<PackageAndNode> CreatePaddedAddOrSubPackage(
    Op op, int64_t target_width) {
  return CreateModifiedDstAndPackage(
      [op, target_width](Package* p, FunctionBuilder& fb) -> BValue {
        Type* bits_type = p->GetBitsType(target_width);
        return fb.AddBinOp(op, fb.Param("a", bits_type),
                           fb.Param("b", bits_type));
      });
}

absl::StatusOr<PackageAndNode> CreateModifiedShiftPackage(
    Node* original, int64_t target_val_width, int64_t target_shift_width) {
  return CreateModifiedDstAndPackage(
      [original, target_val_width, target_shift_width](
          Package* p, FunctionBuilder& fb) -> BValue {
        Type* val_ty = p->GetBitsType(target_val_width);
        Type* shift_amt_ty = p->GetBitsType(target_shift_width);
        return fb.AddBinOp(original->op(), fb.Param("a", val_ty),
                           fb.Param("b", shift_amt_ty));
      });
}

absl::StatusOr<PackageAndNode> CreateModifiedArithOpPackage(Op op,
                                                            int64_t lhs_width,
                                                            int64_t rhs_width,
                                                            int64_t out_width) {
  return CreateModifiedDstAndPackage(
      [op, lhs_width, rhs_width, out_width](Package* p,
                                            FunctionBuilder& fb) -> BValue {
        Type* lhs_ty = p->GetBitsType(lhs_width);
        Type* rhs_ty = p->GetBitsType(rhs_width);
        return fb.AddArithOp(op, fb.Param("a", lhs_ty), fb.Param("b", rhs_ty),
                             out_width);
      });
}

// `MulEquivalenceMapping` handles folding between multiplication operations
// (`umul` and `smul`), supporting:
// 1. Cross-sign multiplier sharing (`umul` <-> `smul`) by promoting the target
//    operation to `smul` and zero-extending any `umul` operand of width W to at
//    least W + 1 bits whenever the output width exceeds W (for output width
//    R <= W, signed and unsigned interpretations already agree modulo 2^R).
// 2. Commutative operand swapping (a * b == b * a) to align asymmetric operand
//    widths and minimize multiplier widening across N-ary folds.
class MulEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::optional<NodeToMappings>> TryCreate(
      absl::Span<Node* const> sources, Node* dst) {
    auto is_valid_mul = [](Node* n) {
      return n->OpIn({Op::kUMul, Op::kSMul}) && n->operand_count() == 2 &&
             n->GetType()->IsBits() &&
             BothBitsTyped(n->operand(0), n->operand(1)) &&
             n->BitCountOrDie() > 0 && n->operand(0)->BitCountOrDie() > 0 &&
             n->operand(1)->BitCountOrDie() > 0;
    };
    if (!is_valid_mul(dst)) {
      return std::nullopt;
    }

    const int64_t d_w0 = dst->operand(0)->BitCountOrDie();
    const int64_t d_w1 = dst->operand(1)->BitCountOrDie();
    bool has_signed = dst->op() == Op::kSMul;
    for (Node* src : sources) {
      if (!is_valid_mul(src)) {
        return std::nullopt;
      }
      const int64_t s_w0 = src->operand(0)->BitCountOrDie();
      const int64_t s_w1 = src->operand(1)->BitCountOrDie();
      // Like `LessThanOrEqualBitwidth`, only fold `src` into an equal-or-wider
      // `dst`: `src`'s output bitwidth and its sorted operand bitwidths (since
      // multiplication is commutative and operands may be swapped) must not
      // exceed `dst`'s.
      if (std::min(s_w0, s_w1) > std::min(d_w0, d_w1) ||
          std::max(s_w0, s_w1) > std::max(d_w0, d_w1) ||
          src->BitCountOrDie() > dst->BitCountOrDie()) {
        return std::nullopt;
      }
      if (src->op() == Op::kSMul) {
        has_signed = true;
      }
    }

    Op target_op = has_signed ? Op::kSMul : Op::kUMul;
    auto req_width = [target_op](Node* node, int idx) -> int64_t {
      int64_t w = node->operand(idx)->BitCountOrDie();
      if (target_op == Op::kSMul && node->op() == Op::kUMul &&
          node->BitCountOrDie() > w) {
        return w + 1;
      }
      return w;
    };

    const int64_t dst_req0 = req_width(dst, 0);
    const int64_t dst_req1 = req_width(dst, 1);
    const bool dst_0_le_1 = dst_req0 <= dst_req1;
    int64_t target_w0 = dst_req0;
    int64_t target_w1 = dst_req1;
    const int64_t target_out = dst->BitCountOrDie();
    std::vector<bool> swap_for_src;
    swap_for_src.reserve(sources.size());
    for (Node* src : sources) {
      int64_t r0 = req_width(src, 0);
      int64_t r1 = req_width(src, 1);
      bool swap_src = false;
      if (r0 != r1) {
        // Align each source's narrower and wider required operand bitwidths
        // with dst's to minimize the unified multiplier's operand bitwidths,
        // independent of source iteration order.
        swap_src = dst_0_le_1 ? (r0 > r1) : (r0 < r1);
      } else {
        int unswapped_matches = (src->operand(0) == dst->operand(0)) +
                                (src->operand(1) == dst->operand(1));
        int swapped_matches = (src->operand(0) == dst->operand(1)) +
                              (src->operand(1) == dst->operand(0));
        swap_src = swapped_matches > unswapped_matches;
      }
      swap_for_src.push_back(swap_src);
      target_w0 = std::max(target_w0, swap_src ? r1 : r0);
      target_w1 = std::max(target_w1, swap_src ? r0 : r1);
    }

    bool needs_modified_dst = target_op != dst->op() || target_w0 != d_w0 ||
                              target_w1 != d_w1 ||
                              target_out != dst->BitCountOrDie();
    Node* unified_dst = dst;
    std::shared_ptr<TempPackage> tmp_pkg_guard;
    if (needs_modified_dst) {
      XLS_ASSIGN_OR_RETURN((PackageAndNode p_and_mul),
                           CreateModifiedArithOpPackage(target_op, target_w0,
                                                        target_w1, target_out));
      unified_dst = p_and_mul.node;
      tmp_pkg_guard = std::move(p_and_mul.package);
    }

    NodeToMappings mappings;
    mappings.reserve(sources.size() + (needs_modified_dst ? 1 : 0));
    for (size_t i = 0; i < sources.size(); ++i) {
      mappings[sources[i]] = std::make_unique<MulEquivalenceMapping>(
          sources[i], unified_dst, dst, swap_for_src[i]);
    }
    if (needs_modified_dst) {
      mappings[dst] = std::make_unique<MulEquivalenceMapping>(
          dst, unified_dst, dst, /*swap_operands=*/false);
    }
    return mappings;
  }

  MulEquivalenceMapping(Node* src, Node* dst,
                        std::optional<Node*> orig_dst = std::nullopt,
                        bool swap_operands = false)
      : EquivalenceMapping(src, dst),
        orig_dst_(orig_dst.value_or(dst)),
        swap_operands_(swap_operands) {
    RetainPackageIfTemp(orig_dst_);
  }

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    XLS_ASSIGN_OR_RETURN(Node * new_src, map_node(src_));
    XLS_ASSIGN_OR_RETURN(Node * new_dst, map_node(dst_));
    XLS_ASSIGN_OR_RETURN(Node * new_orig_dst, map_node(orig_dst_));
    return std::make_unique<MulEquivalenceMapping>(
        new_src, new_dst, new_orig_dst, swap_operands_);
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    if (swap_operands_) {
      return true;
    }
    int64_t src_w0 = src_->operand(0)->BitCountOrDie();
    int64_t src_w1 = src_->operand(1)->BitCountOrDie();
    return src_w0 < dst_->operand(0)->BitCountOrDie() ||
           src_w1 < dst_->operand(1)->BitCountOrDie();
  }

  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return src_->BitCountOrDie() < dst_->BitCountOrDie();
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), 2);
    Node* op0 = src_operands[0];
    Node* op1 = src_operands[1];
    XLS_RET_CHECK(BothBitsTyped(op0, op1));
    if (swap_operands_) {
      std::swap(op0, op1);
    }
    Node* dst_lhs = dst_->operand(0);
    Node* dst_rhs = dst_->operand(1);
    XLS_RET_CHECK(BothBitsTyped(dst_lhs, dst_rhs));

    Op ext_op = src_->op() == Op::kSMul ? Op::kSignExt : Op::kZeroExt;
    XLS_ASSIGN_OR_RETURN(op0,
                         ExtendIf(f, op0, dst_lhs->BitCountOrDie(), ext_op));
    XLS_ASSIGN_OR_RETURN(op1,
                         ExtendIf(f, op1, dst_rhs->BitCountOrDie(), ext_op));
    return std::vector<Node*>{op0, op1};
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    XLS_RET_CHECK(src_->GetType()->IsBits());
    XLS_RET_CHECK(dst_output->GetType()->IsBits());
    if (src_->BitCountOrDie() < dst_output->BitCountOrDie()) {
      return f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                                   /*start=*/0,
                                   /*width=*/src_->BitCountOrDie());
    }
    return dst_output;
  }

  absl::StatusOr<double> EstimateAreaOverhead(
      const AreaEstimator& area_estimator, absl::Span<Node* const> operands,
      Node* output) const override {
    if (dst_ != orig_dst_) {
      XLS_ASSIGN_OR_RETURN(
          double dst_area,
          area_estimator.GetOperationAreaInSquareMicrons(dst_));
      XLS_ASSIGN_OR_RETURN(
          double orig_dst_area,
          area_estimator.GetOperationAreaInSquareMicrons(orig_dst_));
      return std::max(0.0, dst_area - orig_dst_area);
    }
    return 0.0;
  }

 private:
  Node* orig_dst_;
  bool swap_operands_;
};

// `CompareToArithEquivalenceMapping` handles folding comparison operations
// (`ult`..`sge`, `eq`, `ne`) and mixed arithmetic/comparison groups (`add`,
// `sub`, and comparisons) into `sub` or `add` destinations.
//
// Let `w` be the source comparison's operand bitwidth and `W` be the
// destination `add`/`sub` bitwidth (`w <= W`):
// - Into `sub`: ordering comparisons normalize to `ult(p, q)` / `slt(p, q)` and
//   take the MSB of `p - q` (selecting on `msb(p) ^ msb(q)` when `w == W` to
//   avoid overflow); `eq`/`ne` zero-extend and reduce the low `w` bits via
//   `or_reduce` (`p - q != 0` iff `p != q`).
// - Into `add`: uses the two's-complement duality
//   `q + ~p == q - p - 1 == ~(p - q)` so input adaptation uses bitwise `not`
//   instead of a second carry-chain `neg`:
//   * Unsigned `w < W`: `zero_ext(q, W) + zero_ext(~p, W)` places carry-out
//     `ult(p, q)` directly at bit `w`.
//   * Signed `w < W`: `msb(sign_ext(q, W) + sign_ext(~p, W)) == !slt(p, q)`.
//   * Same-width `w == W`: `~msb(q + ~p)`, combined with the `msb(p) ^ msb(q)`
//     overflow-avoidance mux.
//   * `eq`/`ne`: `and_reduce` over the low `w` bits of `~(p - q)` yields `1`
//     iff `p == q`.
// - Arithmetic sources (`add`, `sub`) in mixed N-ary groups delegate to
//   `BitwidthExtendingEquivalenceMapping` (same op) or
//   `AddSubEquivalenceMapping` (cross op).
class CompareToArithEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::optional<NodeToMappings>> TryCreate(
      absl::Span<Node* const> sources, Node* dst) {
    auto is_valid_add_or_sub = [](Node* node) {
      return node->OpIn({Op::kAdd, Op::kSub}) && node->operand_count() == 2 &&
             node->GetType()->IsBits() &&
             BothBitsTyped(node->operand(0), node->operand(1)) &&
             node->operand(0)->BitCountOrDie() == node->BitCountOrDie() &&
             node->operand(1)->BitCountOrDie() == node->BitCountOrDie();
    };
    auto is_valid_compare = [](Node* node) {
      return OpIsCompare(node->op()) && node->operand_count() == 2 &&
             node->GetType()->IsBits() &&
             BothBitsTyped(node->operand(0), node->operand(1)) &&
             node->BitCountOrDie() > 0 &&
             node->operand(0)->BitCountOrDie() > 0 &&
             node->operand(0)->BitCountOrDie() ==
                 node->operand(1)->BitCountOrDie();
    };
    if (!is_valid_add_or_sub(dst)) {
      return std::nullopt;
    }
    int64_t target_width = dst->BitCountOrDie();
    for (Node* src : sources) {
      if (is_valid_add_or_sub(src)) {
        if (!LessThanOrEqualBitwidth(src, dst)) {
          return std::nullopt;
        }
        continue;
      }
      if (!is_valid_compare(src)) {
        return std::nullopt;
      }
      target_width = std::max(target_width, src->operand(0)->BitCountOrDie());
    }

    if (target_width == dst->BitCountOrDie()) {
      return MapSourcesToDest(sources, dst, /*orig_dst=*/dst);
    }

    XLS_ASSIGN_OR_RETURN(PackageAndNode p_and_dst,
                         CreatePaddedAddOrSubPackage(dst->op(), target_width));
    NodeToMappings mappings =
        MapSourcesToDest(sources, p_and_dst.node, /*orig_dst=*/dst);
    mappings[dst] = std::make_unique<BitwidthExtendingEquivalenceMapping>(
        dst, p_and_dst.node);
    return mappings;
  }

  CompareToArithEquivalenceMapping(Node* src, Node* dst,
                                   std::optional<Node*> orig_dst = std::nullopt)
      : EquivalenceMapping(src, dst), orig_dst_(orig_dst.value_or(dst)) {
    RetainPackageIfTemp(orig_dst_);
  }

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    XLS_ASSIGN_OR_RETURN(Node * new_src, map_node(src_));
    XLS_ASSIGN_OR_RETURN(Node * new_dst, map_node(dst_));
    XLS_ASSIGN_OR_RETURN(Node * new_orig_dst, map_node(orig_dst_));
    return std::make_unique<CompareToArithEquivalenceMapping>(new_src, new_dst,
                                                              new_orig_dst);
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    if (dst_->op() == Op::kAdd) {
      return true;
    }
    for (int64_t i = 0; i < src_->operand_count(); ++i) {
      if (src_->operand(i)->BitCountOrDie() <
          dst_->operand(i)->BitCountOrDie()) {
        return true;
      }
    }
    if (IsEqualityCompare()) {
      return false;
    }
    return RequiresOperandSwap(src_->op());
  }

  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return true;
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), 2);
    Node* op0 = src_operands[0];
    Node* op1 = src_operands[1];
    XLS_RET_CHECK(BothBitsTyped(op0, op1));
    Node* dst_lhs = dst_->operand(0);
    Node* dst_rhs = dst_->operand(1);
    XLS_RET_CHECK(BothBitsTyped(dst_lhs, dst_rhs));

    if (IsEqualityCompare()) {
      // For `sub`, feed `(op0, op1)` directly (`op0 - op1 == 0` iff
      // `op0 == op1`). For `add`, inverting either operand (`op0 + ~op1` or
      // `~op0 + op1`) yields all-ones iff `op0 == op1`; if either operand is
      // already `not`, invert that one to unwrap its existing `not` instead of
      // adding a new inverter.
      if (dst_->op() == Op::kAdd) {
        if (op0->op() == Op::kNot && op1->op() != Op::kNot) {
          op0 = op0->operand(0);
        } else {
          XLS_ASSIGN_OR_RETURN(op1, ApplyOrUnwrapUnary(f, op1, Op::kNot));
        }
      }
      XLS_ASSIGN_OR_RETURN(
          op0, ExtendIf(f, op0, dst_lhs->BitCountOrDie(), Op::kZeroExt));
      XLS_ASSIGN_OR_RETURN(
          op1, ExtendIf(f, op1, dst_rhs->BitCountOrDie(), Op::kZeroExt));
      return std::vector<Node*>{op0, op1};
    }

    // Normalizing to ult/slt, e.g. for ule -> ult, we swap operands here, and
    // in ApplyToOutput, we will invert the result.
    XLS_ASSIGN_OR_RETURN(bool requires_swap, RequiresOperandSwap(src_->op()));
    if (requires_swap) {
      std::swap(op0, op1);
    }

    Op ext_op = IsSignedCompareOp(src_->op()) ? Op::kSignExt : Op::kZeroExt;
    if (dst_->op() == Op::kAdd) {
      // Feed (q, ~p) so q + ~p == ~(p - q).
      XLS_ASSIGN_OR_RETURN(Node * not_p, ApplyOrUnwrapUnary(f, op0, Op::kNot));
      XLS_ASSIGN_OR_RETURN(Node * lhs,
                           ExtendIf(f, op1, dst_lhs->BitCountOrDie(), ext_op));
      XLS_ASSIGN_OR_RETURN(
          Node * rhs, ExtendIf(f, not_p, dst_rhs->BitCountOrDie(), ext_op));
      return std::vector<Node*>{lhs, rhs};
    }

    XLS_ASSIGN_OR_RETURN(op0,
                         ExtendIf(f, op0, dst_lhs->BitCountOrDie(), ext_op));
    XLS_ASSIGN_OR_RETURN(op1,
                         ExtendIf(f, op1, dst_rhs->BitCountOrDie(), ext_op));
    return std::vector<Node*>{op0, op1};
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    XLS_RET_CHECK(src_->GetType()->IsBits());
    XLS_RET_CHECK(dst_->GetType()->IsBits());
    XLS_RET_CHECK(dst_output->GetType()->IsBits());
    const int64_t dst_width = dst_output->BitCountOrDie();
    XLS_RET_CHECK_EQ(dst_width, dst_->BitCountOrDie());

    if (IsEqualityCompare()) {
      return ApplyEqualityOutput(f, dst_output);
    }

    XLS_ASSIGN_OR_RETURN(bool requires_inversion,
                         RequiresOutputInversion(src_->op()));
    if (dst_->op() == Op::kAdd && !RequiresMsbSelect()) {
      return ApplyNarrowAddOrderingOutput(f, dst_output, requires_inversion);
    }

    XLS_ASSIGN_OR_RETURN(
        Node * result,
        f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                              /*start=*/dst_width - 1, /*width=*/1));
    if (RequiresMsbSelect()) {
      return ApplySameWidthMsbSelect(f, dst_output, result, requires_inversion);
    }
    if (requires_inversion) {
      return f->MakeNode<UnOp>(dst_output->loc(), result, Op::kNot);
    }
    return result;
  }

  absl::StatusOr<double> EstimateAreaOverhead(
      const AreaEstimator& area_estimator, absl::Span<Node* const> operands,
      Node* output) const override {
    absl::Span<Node* const> src_ops =
        operands.empty() ? src_->operands() : operands;
    XLS_RET_CHECK_EQ(src_ops.size(), 2);
    XLS_RET_CHECK(BothBitsTyped(src_ops[0], src_ops[1]));
    const int64_t src_width = src_ops[0]->BitCountOrDie();

    XLS_ASSIGN_OR_RETURN(double area,
                         EstimateDstWideningOverhead(area_estimator));
    if (dst_->op() == Op::kAdd) {
      XLS_ASSIGN_OR_RETURN(
          double input_inv_area,
          EstimateAddInputInversionOverhead(area_estimator, src_ops));
      area += input_inv_area;
    }
    if (IsEqualityCompare()) {
      XLS_ASSIGN_OR_RETURN(double eq_out_area, EstimateEqualityOutputOverhead(
                                                   area_estimator, src_width));
      return area + eq_out_area;
    }
    XLS_ASSIGN_OR_RETURN(double ord_out_area,
                         EstimateOrderingOutputOverhead(area_estimator));
    return area + ord_out_area;
  }

 private:
  absl::StatusOr<Node*> ApplyEqualityOutput(FunctionBase* f,
                                            Node* dst_output) const {
    const int64_t src_width = src_->operand(0)->BitCountOrDie();
    const int64_t dst_width = dst_output->BitCountOrDie();
    Node* low_bits = dst_output;
    if (src_width < dst_width) {
      XLS_ASSIGN_OR_RETURN(
          low_bits, f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                                          /*start=*/0, /*width=*/src_width));
    }
    if (dst_->op() == Op::kAdd) {
      // `low_bits` is `~(q - p)`, which is all-ones iff `p == q`.
      XLS_ASSIGN_OR_RETURN(Node * is_eq,
                           f->MakeNode<BitwiseReductionOp>(
                               dst_output->loc(), low_bits, Op::kAndReduce));
      if (src_->op() == Op::kNe) {
        return f->MakeNode<UnOp>(dst_output->loc(), is_eq, Op::kNot);
      }
      return is_eq;
    }
    // `low_bits` is `p - q`, which is non-zero iff `p != q`.
    XLS_ASSIGN_OR_RETURN(
        Node * is_ne, f->MakeNode<BitwiseReductionOp>(dst_output->loc(),
                                                      low_bits, Op::kOrReduce));
    if (src_->op() == Op::kEq) {
      return f->MakeNode<UnOp>(dst_output->loc(), is_ne, Op::kNot);
    }
    return is_ne;
  }

  absl::StatusOr<Node*> ApplyNarrowAddOrderingOutput(
      FunctionBase* f, Node* dst_output, bool requires_inversion) const {
    const int64_t src_width = src_->operand(0)->BitCountOrDie();
    const int64_t dst_width = dst_output->BitCountOrDie();
    if (!IsSignedCompareOp(src_->op())) {
      // Unsigned `w < W`: `zero_ext(q, W) + zero_ext(~p, W)` places carry-out
      // `ult(p, q)` at bit `w`.
      XLS_ASSIGN_OR_RETURN(Node * result,
                           f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                                                 /*start=*/src_width,
                                                 /*width=*/1));
      if (requires_inversion) {
        return f->MakeNode<UnOp>(dst_output->loc(), result, Op::kNot);
      }
      return result;
    }
    // Signed `w < W`: `msb(sign_ext(q, W) + sign_ext(~p, W)) == !slt(p, q)`, so
    // output inversion cancels with `!slt(p, q)` for `sle`/`sge`.
    XLS_ASSIGN_OR_RETURN(Node * result,
                         f->MakeNode<BitSlice>(dst_output->loc(), dst_output,
                                               /*start=*/dst_width - 1,
                                               /*width=*/1));
    if (!requires_inversion) {
      return f->MakeNode<UnOp>(dst_output->loc(), result, Op::kNot);
    }
    return result;
  }

  absl::StatusOr<Node*> ApplySameWidthMsbSelect(FunctionBase* f,
                                                Node* dst_output,
                                                Node* msb_result,
                                                bool requires_inversion) const {
    XLS_RET_CHECK_EQ(src_->function_base(), f);
    const int64_t src_width = src_->operand(0)->BitCountOrDie();
    Node* op0 = src_->operand(0);
    Node* op1 = src_->operand(1);
    XLS_ASSIGN_OR_RETURN(bool requires_swap, RequiresOperandSwap(src_->op()));
    if (requires_swap) {
      std::swap(op0, op1);
    }
    XLS_ASSIGN_OR_RETURN(
        Node * msb0,
        FindOrMakeBitSlice(op0, /*start=*/src_width - 1, /*width=*/1));
    XLS_ASSIGN_OR_RETURN(
        Node * msb1,
        FindOrMakeBitSlice(op1, /*start=*/src_width - 1, /*width=*/1));
    XLS_ASSIGN_OR_RETURN(
        Node * msb_diff,
        f->MakeNode<NaryOp>(dst_output->loc(), std::vector<Node*>{msb0, msb1},
                            Op::kXor));
    // Given normalization to `ult`/`slt`, when MSBs differ, `msb(q) == p ult q`
    // and `msb(p) == p slt q`.
    Node* msb_when_diff = IsSignedCompareOp(src_->op()) ? msb0 : msb1;
    if (dst_->op() == Op::kAdd) {
      // Push any outer `~` into `Select` (`~Select(diff, {~msb_s, m}) ==
      // Select(diff, {msb_s, ~m})`) to keep the post-adder path inverter-free.
      if (requires_inversion) {
        XLS_ASSIGN_OR_RETURN(msb_when_diff,
                             FindOrMakeUnaryOp(f, msb_when_diff, Op::kNot));
      } else {
        XLS_ASSIGN_OR_RETURN(
            msb_result,
            f->MakeNode<UnOp>(dst_output->loc(), msb_result, Op::kNot));
      }
      return f->MakeNode<Select>(dst_output->loc(), msb_diff,
                                 std::vector<Node*>{msb_result, msb_when_diff},
                                 /*default_value=*/std::nullopt);
    }
    XLS_ASSIGN_OR_RETURN(
        Node * selected,
        f->MakeNode<Select>(dst_output->loc(), msb_diff,
                            std::vector<Node*>{msb_result, msb_when_diff},
                            /*default_value=*/std::nullopt));
    if (requires_inversion) {
      return f->MakeNode<UnOp>(dst_output->loc(), selected, Op::kNot);
    }
    return selected;
  }

  absl::StatusOr<double> EstimateDstWideningOverhead(
      const AreaEstimator& area_estimator) const {
    if (dst_ == orig_dst_) {
      return 0.0;
    }
    XLS_ASSIGN_OR_RETURN(double dst_area,
                         area_estimator.GetOperationAreaInSquareMicrons(dst_));
    XLS_ASSIGN_OR_RETURN(
        double orig_dst_area,
        area_estimator.GetOperationAreaInSquareMicrons(orig_dst_));
    return std::max(0.0, dst_area - orig_dst_area);
  }

  absl::StatusOr<double> EstimateAddInputInversionOverhead(
      const AreaEstimator& area_estimator,
      absl::Span<Node* const> src_ops) const {
    bool needs_input_not = true;
    if (IsEqualityCompare()) {
      needs_input_not =
          src_ops[0]->op() != Op::kNot && src_ops[1]->op() != Op::kNot;
    } else {
      XLS_ASSIGN_OR_RETURN(bool requires_swap, RequiresOperandSwap(src_->op()));
      Node* op_to_invert = requires_swap ? src_ops[1] : src_ops[0];
      needs_input_not = op_to_invert->op() != Op::kNot;
    }
    if (!needs_input_not) {
      return 0.0;
    }
    const int64_t src_width = src_ops[0]->BitCountOrDie();
    return EstimateAreaForNodes(
        area_estimator,
        [src_width](Package* p, FunctionBuilder* fb) -> absl::Status {
          fb->Not(fb->Param("v", p->GetBitsType(src_width)));
          return absl::OkStatus();
        });
  }

  absl::StatusOr<double> EstimateEqualityOutputOverhead(
      const AreaEstimator& area_estimator, int64_t src_width) const {
    Op reduce_op = dst_->op() == Op::kAdd ? Op::kAndReduce : Op::kOrReduce;
    XLS_ASSIGN_OR_RETURN(
        double area, EstimateAreaForNodes(
                         area_estimator,
                         [src_width, reduce_op](
                             Package* p, FunctionBuilder* fb) -> absl::Status {
                           fb->AddBitwiseReductionOp(
                               reduce_op,
                               fb->Param("v", p->GetBitsType(src_width)));
                           return absl::OkStatus();
                         }));
    bool needs_out_inv = (dst_->op() == Op::kSub && src_->op() == Op::kEq) ||
                         (dst_->op() == Op::kAdd && src_->op() == Op::kNe);
    if (needs_out_inv) {
      XLS_ASSIGN_OR_RETURN(double inv_area,
                           EstimateAreaForSingleBitInversion(area_estimator));
      area += inv_area;
    }
    return area;
  }

  absl::StatusOr<double> EstimateOrderingOutputOverhead(
      const AreaEstimator& area_estimator) const {
    XLS_ASSIGN_OR_RETURN(bool requires_inversion,
                         RequiresOutputInversion(src_->op()));
    if (dst_->op() == Op::kAdd && !RequiresMsbSelect()) {
      bool needs_out_inv = IsSignedCompareOp(src_->op()) ? !requires_inversion
                                                         : requires_inversion;
      if (!needs_out_inv) {
        return 0.0;
      }
      return EstimateAreaForSingleBitInversion(area_estimator);
    }
    double area = 0.0;
    if (RequiresMsbSelect()) {
      XLS_ASSIGN_OR_RETURN(
          double msb_select_area,
          EstimateAreaForNodes(
              area_estimator,
              [](Package* p, FunctionBuilder* fb) -> absl::Status {
                Type* u1 = p->GetBitsType(1);
                fb->Select(fb->Xor(fb->Param("a", u1), fb->Param("b", u1)),
                           {fb->Param("sub_msb", u1), fb->Param("c", u1)});
                return absl::OkStatus();
              }));
      area += msb_select_area;
      if (dst_->op() == Op::kAdd) {
        // Both inverted and non-inverted same-width comparisons into `add` use
        // one 1-bit `Not` (`~msb(S)` or `~msb_when_diff`).
        XLS_ASSIGN_OR_RETURN(double inv_area,
                             EstimateAreaForSingleBitInversion(area_estimator));
        return area + inv_area;
      }
    }
    if (requires_inversion) {
      XLS_ASSIGN_OR_RETURN(double inv_area,
                           EstimateAreaForSingleBitInversion(area_estimator));
      area += inv_area;
    }
    return area;
  }
  bool IsEqualityCompare() const { return src_->OpIn({Op::kEq, Op::kNe}); }

  bool RequiresMsbSelect() const {
    return !IsEqualityCompare() &&
           src_->operand(0)->BitCountOrDie() == dst_->BitCountOrDie();
  }

  static bool IsSignedCompareOp(Op src_op) {
    return src_op == Op::kSLt || src_op == Op::kSGt || src_op == Op::kSLe ||
           src_op == Op::kSGe;
  }

  static absl::StatusOr<bool> RequiresOutputInversion(Op src_op) {
    Op base_lt = IsSignedCompareOp(src_op) ? Op::kSLt : Op::kULt;
    return ComparatorEquivalenceMapping::RequiresOutputInversion(src_op,
                                                                 base_lt);
  }

  static absl::StatusOr<bool> RequiresOperandSwap(Op src_op) {
    Op base_lt = IsSignedCompareOp(src_op) ? Op::kSLt : Op::kULt;
    return ComparatorEquivalenceMapping::RequiresOperandSwap(src_op, base_lt);
  }

  static NodeToMappings MapSourcesToDest(absl::Span<Node* const> sources,
                                         Node* dst, Node* orig_dst) {
    NodeToMappings mappings;
    mappings.reserve(sources.size() + (dst != orig_dst ? 1 : 0));
    for (Node* src : sources) {
      if (src->OpIn({Op::kAdd, Op::kSub})) {
        if (src->op() == dst->op()) {
          mappings[src] =
              std::make_unique<BitwidthExtendingEquivalenceMapping>(src, dst);
        } else {
          mappings[src] = std::make_unique<AddSubEquivalenceMapping>(src, dst);
        }
      } else {
        mappings[src] = std::make_unique<CompareToArithEquivalenceMapping>(
            src, dst, orig_dst);
      }
    }
    return mappings;
  }

  // Used to estimate area overhead if the destination add/sub is widened.
  Node* orig_dst_;
};

// Returns `target` XORed with a sign-extended mask created from the MSB of
// `msb_source`. Reuses existing BitSlice, SignExt, and Xor nodes if available.
absl::StatusOr<Node*> XorWithSignExtendedMsb(FunctionBase* f, Node* target,
                                             Node* msb_source) {
  int64_t target_width = target->BitCountOrDie();
  int64_t source_width = msb_source->BitCountOrDie();
  XLS_ASSIGN_OR_RETURN(
      Node * msb, FindOrMakeBitSlice(msb_source, /*start=*/source_width - 1,
                                     /*width=*/1));
  XLS_ASSIGN_OR_RETURN(Node * mask,
                       ExtendIf(f, msb, target_width, Op::kSignExt));
  for (Node* user : target->users()) {
    if (user->function_base() == f && user->op() == Op::kXor &&
        user->operands() == absl::Span<Node* const>{target, mask}) {
      return user;
    }
  }
  return f->MakeNode<NaryOp>(target->loc(), std::vector<Node*>{target, mask},
                             Op::kXor);
}

// Equivalence mapping between shift operations (shll, shrl, and shra).
//
// y = x << s is equivalent to y = reverse(reverse(x) >> s)
// y = x >> s is equivalent to y = reverse(reverse(x) << s)
// y = x >>> s is equivalent to y = ((x xor m) >> s) xor m
//    where m = sign_ext(msb(x)). If m = 0, then the XORs are no-ops. If m =
//    1s, then xors are no-ops on shifted bits, flipping those bits twice,
//    meanwhile converting all 0s shifted into the MSBs into 1s.
// y = x >> s is equivalent to y = slice(zero_ext(x, N) >>> s, 0, W) for W < N
//    where zero-extending (padding) ensures shra shifts in 0s.
class ShiftEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::optional<NodeToMappings>> TryCreate(
      absl::Span<Node* const> sources, Node* dst) {
    auto bit_typed_two_op_shift = [](Node* node) {
      return node->OpIn({Op::kShll, Op::kShrl, Op::kShra}) &&
             node->operand_count() == 2 && node->GetType()->IsBits() &&
             BothBitsTyped(node->operand(0), node->operand(1)) &&
             node->BitCountOrDie() > 0 &&
             node->operand(0)->BitCountOrDie() > 0 &&
             node->operand(1)->BitCountOrDie() > 0;
    };
    if (!bit_typed_two_op_shift(dst)) {
      return std::nullopt;
    }
    bool needs_msb_padding = false;
    int64_t target_shift_width = dst->operand(1)->BitCountOrDie();
    for (Node* src : sources) {
      if (!bit_typed_two_op_shift(src)) {
        return std::nullopt;
      }
      // Cannot shift a value that is a larger bit width.
      if (src->BitCountOrDie() > dst->BitCountOrDie() ||
          src->operand(0)->BitCountOrDie() > dst->operand(0)->BitCountOrDie()) {
        return std::nullopt;
      }
      // An shra destination must be 0-padded if a non-shra source has the same
      // value bit-width, since an arithmetic shift would otherwise fill in 1s.
      if (dst->op() == Op::kShra && src->op() != Op::kShra &&
          src->operand(0)->BitCountOrDie() ==
              dst->operand(0)->BitCountOrDie()) {
        needs_msb_padding = true;
      }
      target_shift_width =
          std::max(target_shift_width, src->operand(1)->BitCountOrDie());
    }

    bool needs_shift_amt_wider =
        target_shift_width > dst->operand(1)->BitCountOrDie();
    bool needs_dst_wider = needs_msb_padding || needs_shift_amt_wider;

    if (!needs_dst_wider) {
      return MapSourcesToDest(sources, dst);
    }

    int64_t target_val_width =
        dst->operand(0)->BitCountOrDie() + (needs_msb_padding ? 1 : 0);
    XLS_ASSIGN_OR_RETURN(
        (PackageAndNode p_and_dst),
        CreateModifiedShiftPackage(dst, target_val_width, target_shift_width));
    NodeToMappings mappings = MapSourcesToDest(sources, p_and_dst.node);
    mappings[dst] = std::make_unique<BitwidthExtendingEquivalenceMapping>(
        dst, p_and_dst.node);
    return mappings;
  }

  using EquivalenceMapping::EquivalenceMapping;

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    return CloneEqMapping(this, map_node);
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    return true;
  }
  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return true;
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), 2);
    Node* op0 = src_operands[0];
    Node* op1 = src_operands[1];
    XLS_RET_CHECK(op0->GetType()->IsBits());
    XLS_RET_CHECK(op1->GetType()->IsBits());

    // If coming from shra, xor with the sign-extended msb.
    if (src_->op() == Op::kShra) {
      XLS_ASSIGN_OR_RETURN(
          op0, XorWithSignExtendedMsb(f, /*target=*/op0, /*msb_source=*/op0));
    }

    // If going between left and right shifts, reverse bits.
    if (dst_->op() == Op::kShll || src_->op() == Op::kShll) {
      XLS_ASSIGN_OR_RETURN(op0, FindOrMakeUnaryOp(f, op0, Op::kReverse));
    }

    // Extend shifted value to target width if necessary.
    XLS_ASSIGN_OR_RETURN(op0,
                         ExtendIf(f, op0, dst_->BitCountOrDie(), Op::kZeroExt));

    // Extend shift amount to target width if necessary.
    XLS_ASSIGN_OR_RETURN(
        op1, ExtendIf(f, op1, dst_->operand(1)->BitCountOrDie(), Op::kZeroExt));

    return std::vector<Node*>{op0, op1};
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    Node* result = dst_output;
    int64_t orig_width = src_->BitCountOrDie();

    // If the src node is narrower, bit-slice to the src width.
    if (result->BitCountOrDie() > orig_width) {
      XLS_ASSIGN_OR_RETURN(
          result, f->MakeNode<BitSlice>(result->loc(), result, /*start=*/0,
                                        /*width=*/orig_width));
    }

    // If going between left and right shifts, reverse bits.
    if (dst_->op() == Op::kShll || src_->op() == Op::kShll) {
      XLS_ASSIGN_OR_RETURN(
          result, f->MakeNode<UnOp>(result->loc(), result, Op::kReverse));
    }

    // If coming from shra, xor once again with the sign-extended msb.
    if (src_->op() == Op::kShra) {
      XLS_ASSIGN_OR_RETURN(
          result, XorWithSignExtendedMsb(f, /*target=*/result,
                                         /*msb_source=*/src_->operand(0)));
    }

    return result;
  }

  absl::StatusOr<double> EstimateAreaOverhead(
      const AreaEstimator& area_estimator, absl::Span<Node* const> src_operands,
      Node* src_node) const override {
    if (src_->op() == Op::kShra) {
      int64_t orig_width = src_->BitCountOrDie();
      XLS_ASSIGN_OR_RETURN(
          double xor_area,
          EstimateAreaForNodes(
              area_estimator,
              [orig_width](Package* p, FunctionBuilder* fb) -> absl::Status {
                Type* input_type = p->GetBitsType(orig_width);
                fb->Xor(fb->Param("a", input_type), fb->Param("b", input_type));
                return absl::OkStatus();
              }));
      return 2.0 * xor_area;
    }
    // reverse, slice, and extend ops are pure wire operations.
    return 0.0;
  }

 private:
  static NodeToMappings MapSourcesToDest(absl::Span<Node* const> sources,
                                         Node* dst) {
    NodeToMappings mappings;
    mappings.reserve(sources.size());
    for (Node* src : sources) {
      if (src->op() == dst->op()) {
        mappings[src] =
            std::make_unique<BitwidthExtendingEquivalenceMapping>(src, dst);
      } else {
        mappings[src] = std::make_unique<ShiftEquivalenceMapping>(src, dst);
      }
    }
    return mappings;
  }
};

// Builds the 4 multiply and adder tree decomposition for a W bit multiply using
// four W/4 bit inputs a, b, c, d, where X = (a ++ b) and Y = (c ++ d).
// Returns 2^(2Q) * ac + 2^Q * (ad + bc) + bd.
BValue BuildDecomposedMulAdderTree(FunctionBuilder& fb, BValue a, BValue b,
                                   BValue c, BValue d, int64_t width,
                                   bool is_signed) {
  int64_t half_width = width / 2;
  int64_t quarter_width = width / 4;
  auto mul = [&](BValue lhs, BValue rhs) {
    return is_signed ? fb.SMul(lhs, rhs, half_width)
                     : fb.UMul(lhs, rhs, half_width);
  };
  auto ext = [&](BValue val, int64_t new_width) {
    return is_signed ? fb.SignExtend(val, new_width)
                     : fb.ZeroExtend(val, new_width);
  };
  BValue mul_bd = mul(b, d);
  BValue mul_ad = mul(a, d);
  BValue mul_bc = mul(b, c);
  BValue mul_ac = mul(a, c);

  BValue zero_q = fb.Literal(UBits(0, quarter_width));
  BValue zero_half = fb.Literal(UBits(0, half_width));
  BValue sh_ac = fb.Concat({mul_ac, zero_half});
  BValue sh_ad = fb.Concat({ext(mul_ad, width - quarter_width), zero_q});
  BValue sh_bc = fb.Concat({ext(mul_bc, width - quarter_width), zero_q});
  BValue add_middle = fb.Add(sh_ad, sh_bc);
  BValue add_ends = fb.Add(sh_ac, ext(mul_bd, width));
  return fb.Add(add_ends, add_middle);
}

// Returns a quarter width Q for a W bit node, where the following holds:
//   4Q >= W; 2Q >= max(op0_width, op1_width); 2Q < W
// The last condition 2Q < W ensures that the 4 smaller multiplies are actually
// smaller altogether than the original multiply.
std::optional<int64_t> DecomposedMulQuarterWidth(const Node* node) {
  if (node->operand_count() != 2 || !node->GetType()->IsBits()) {
    return std::nullopt;
  }
  if (!BothBitsTyped(node->operand(0), node->operand(1)) ||
      node->operand(0)->BitCountOrDie() <= 0 ||
      node->operand(1)->BitCountOrDie() <= 0) {
    return std::nullopt;
  }
  int64_t width = node->BitCountOrDie();
  int64_t max_operand_width = std::max(node->operand(0)->BitCountOrDie(),
                                       node->operand(1)->BitCountOrDie());
  int64_t min_half_width = std::max(max_operand_width, (width + 1) / 2);
  int64_t quarter_width = (min_half_width + 1) / 2;
  // Only split when each sub-multiply is strictly narrower than the result.
  if (quarter_width < 1 || 2 * quarter_width >= width) {
    return std::nullopt;
  }
  return quarter_width;
}

template <typename BuilderFn>
absl::StatusOr<PackageAndNode> CreateDecomposedMulPackage(int64_t quarter_width,
                                                          BuilderFn builder) {
  return CreateModifiedDstAndPackage(
      [quarter_width, builder = std::move(builder)](
          Package* p, FunctionBuilder& fb) -> BValue {
        Type* quarter_ty = p->GetBitsType(quarter_width);
        BValue a = fb.Param("a", quarter_ty);
        BValue b = fb.Param("b", quarter_ty);
        BValue c = fb.Param("c", quarter_ty);
        BValue d = fb.Param("d", quarter_ty);
        return builder(fb, a, b, c, d);
      });
}

BValue TruncateIfWider(FunctionBuilder& fb, BValue value,
                       int64_t target_width) {
  CHECK(value.GetType()->IsBits());
  return target_width < value.BitCountOrDie()
             ? fb.BitSlice(value, 0, target_width)
             : value;
}

BValue ExtendIfWider(FunctionBuilder& fb, BValue value, int64_t target_width,
                     bool is_signed) {
  CHECK(value.GetType()->IsBits());
  if (target_width <= value.BitCountOrDie()) {
    return value;
  }
  return is_signed ? fb.SignExtend(value, target_width)
                   : fb.ZeroExtend(value, target_width);
}

// Returns `(cond ? val : 0)`.
BValue GateValue(FunctionBuilder& fb, BValue val, BValue cond) {
  return fb.Select(cond,
                   /*cases=*/{fb.Literal(ZeroOfType(val.GetType())), val});
}

// Decomposes umul(X, Y) into four quarter_width x quarter_width ->
// (2 * quarter_width) unsigned multiplies:
//   Assuming X = 2^Q * a + b and Y = 2^Q * c + d
//   Result: (2^(2Q) * ac + 2^Q * (ad + bc) + bd)[0 : output_width]
absl::StatusOr<PackageAndNode> CreateDecomposedUMulPackage(
    int64_t quarter_width, int64_t output_width) {
  int64_t padded_width = 4 * quarter_width;
  return CreateDecomposedMulPackage(
      quarter_width,
      [&](FunctionBuilder& fb, BValue a, BValue b, BValue c, BValue d) {
        return TruncateIfWider(
            fb,
            BuildDecomposedMulAdderTree(fb, a, b, c, d, padded_width,
                                        /*is_signed=*/false),
            output_width);
      });
}

// Decomposes smul(X, Y) (output width W, with 2*Q < W <= 4*Q) into four QxQ
// unsigned multiplies with an upper-bits sign correction.
//
// Where Sx is a signed value and Ux is the same bits interpreted as unsigned,
// X = (a ++ b) and Y = (c ++ d) satisfy Ua = Sa + 2^Q * msb(a) (since the
// signed interpretation subtracted 2^(Q-1) * msb(a) instead of adding it):
//   X = 2^Q * Sa + Ub = 2^Q * (Ua - 2^Q * msb(a)) + Ub = UX - 2^(2Q) * msb(a)
//   Y = 2^Q * Sc + Ud = 2^Q * (Uc - 2^Q * msb(c)) + Ud = UY - 2^(2Q) * msb(c)
//
// Expanding X * Y with four unsigned multiplies (Uac, Uad, Ubc, Ubd):
//   X * Y = (UX - 2^(2Q) * msb(a)) * (UY - 2^(2Q) * msb(c))
//   = UX * UY - 2^(2Q) * (UY * msb(a) + UX * msb(c))
//     + 2^(4Q) * msb(a) * msb(c)
//   = 2^(2Q) * (Uac - (UY * msb(a) + UX * msb(c)))
//     + 2^Q * (Uad + Ubc) + Ubd + 2^(4Q) * msb(a) * msb(c)
//
// Truncation to W bits (mod 2^W) narrows each term to bits surviving [0 : W):
//   - 2^(4Q) * msb(a) * msb(c) drops out since W <= 4*Q.
//   - 2^(2Q) terms only need hi_width = W - 2*Q bits (carries/borrows drop at
//     bit W); unsigned Ubd has 0s in [2Q : W), so ac_hi and bd_hi concatenate
//     without an adder, and bd_lo = Ubd[0 : Q] passes straight to the output.
//   - 2^Q * (Uad + Ubc) only needs upper_width = W - Q bits, with sub-products
//     at min(2*Q, upper_width) and sum at min(2*Q + 1, upper_width).
absl::StatusOr<PackageAndNode> CreateDecomposedSMulToUMulPackage(
    int64_t quarter_width, int64_t output_width) {
  int64_t half_width = 2 * quarter_width;
  int64_t upper_width = output_width - quarter_width;
  int64_t hi_width = output_width - half_width;
  int64_t mid_mul_width = std::min(half_width, upper_width);
  return CreateDecomposedMulPackage(quarter_width, [&](FunctionBuilder& fb,
                                                       BValue a, BValue b,
                                                       BValue c, BValue d) {
    BValue x_lo = TruncateIfWider(fb, fb.Concat({a, b}), hi_width);
    BValue y_lo = TruncateIfWider(fb, fb.Concat({c, d}), hi_width);
    BValue msb_a = fb.Msb(a);
    BValue msb_c = fb.Msb(c);
    BValue corr_sum =
        fb.Add(GateValue(fb, x_lo, msb_c), GateValue(fb, y_lo, msb_a));

    BValue mul_bd = fb.UMul(b, d, half_width);
    BValue mul_ad = fb.UMul(a, d, mid_mul_width);
    BValue mul_bc = fb.UMul(b, c, mid_mul_width);
    BValue mul_ac = fb.UMul(a, c, hi_width);

    BValue ac_hi = fb.Subtract(mul_ac, corr_sum);
    BValue bd_hi = fb.BitSlice(mul_bd, quarter_width, quarter_width);
    BValue bd_lo = fb.BitSlice(mul_bd, 0, quarter_width);
    BValue ends_hi = fb.Concat({ac_hi, bd_hi});

    // Sums two middle products at the narrowest, carry preserving width.
    int64_t mid_add_width = std::min(mul_ad.BitCountOrDie() + 1, upper_width);
    BValue ext_ad =
        ExtendIfWider(fb, mul_ad, mid_add_width, /*is_signed=*/false);
    BValue ext_bc =
        ExtendIfWider(fb, mul_bc, mid_add_width, /*is_signed=*/false);
    BValue sum = fb.Add(ext_ad, ext_bc);
    BValue middle_shifted =
        ExtendIfWider(fb, sum, upper_width, /*is_signed=*/false);
    return fb.Concat({fb.Add(ends_hi, middle_shifted), bd_lo});
  });
}

// Decomposes smul(X, Y), output width 4*Q, into four half width smul:
//
// Leverage this identity, where Sx is a signed value, Ux is the same bits
// interpreted as an unsigned value:
//   X = 2^Q * Sa + Ub = 2^Q * Sa + Sb + 2^Q * msb(b)
//   which is a consequence of Ub = Sb + 2^Q * msb(b), i.e. the signed
//   interpretation subtracted 2^(Q-1) * msb(b) instead of adding it as Ub does.
//
// Expanding X * Y with four half width signed multiplies:
//   X * Y = (2^Q * Sa + Sb + 2^Q * msb(b)) * (2^Q * Sc + Sd + 2^Q * msb(d))
//   = 2^(2Q) * Sac + 2^Q * (Sad + Sbc) + Sbd + 2^Q * (
//       2^Q * Sa * msb(d) + 2^Q * Sc * msb(b)
//       + Sb * msb(d) + Sd * msb(b) + 2^Q * msb(b) * msb(d))
//   = 2^(2Q) * Sac + 2^Q * (Sad + Sbc) + Sbd + 2^Q * (
//       X * msb(d) + Y * msb(b) - 2^Q * msb(b) * msb(d))
absl::StatusOr<PackageAndNode> CreateDecomposedSMulPackage(
    int64_t quarter_width, int64_t output_width) {
  int64_t half_width = 2 * quarter_width;
  int64_t padded_width = 4 * quarter_width;
  return CreateDecomposedMulPackage(quarter_width, [&](FunctionBuilder& fb,
                                                       BValue a, BValue b,
                                                       BValue c, BValue d) {
    BValue x = fb.Concat({a, b});
    BValue y = fb.Concat({c, d});
    BValue main_part = BuildDecomposedMulAdderTree(fb, a, b, c, d, padded_width,
                                                   /*is_signed=*/true);

    // Correction for using Sb and Sd instead of Ub and Ud.
    BValue sh_x = fb.Concat({ExtendIfWider(fb, x, padded_width - quarter_width,
                                           /*is_signed=*/true),
                             fb.Literal(UBits(0, quarter_width))});
    BValue sh_y = fb.Concat({ExtendIfWider(fb, y, padded_width - quarter_width,
                                           /*is_signed=*/true),
                             fb.Literal(UBits(0, quarter_width))});
    BValue msb_b = fb.Msb(b);
    BValue msb_d = fb.Msb(d);
    BValue corr_xy =
        fb.Add(GateValue(fb, sh_x, msb_d), GateValue(fb, sh_y, msb_b));
    BValue corr_msb_b_and_d = fb.Concat(
        {ExtendIfWider(fb, fb.And(msb_b, msb_d), padded_width - half_width,
                       /*is_signed=*/false),
         fb.Literal(UBits(0, half_width))});
    BValue sum_corrs = fb.Subtract(corr_xy, corr_msb_b_and_d);
    return TruncateIfWider(fb, fb.Add(main_part, sum_corrs), output_width);
  });
}

// `MultiplySplitterEquivalenceMapping` decomposes a W-bit unsigned or signed
// multiply into four QxQ -> 2Q unsigned or signed multiplies (extending
// operands to 2Q and truncating the 4Q-bit result back to W when needed).
class MultiplySplitterEquivalenceMapping : public EquivalenceMapping {
 public:
  static absl::StatusOr<std::vector<std::shared_ptr<EquivalenceMapping>>>
  TryCreateDecomposition(Node* node) {
    if (!node->OpIn({Op::kUMul, Op::kSMul})) {
      return std::vector<std::shared_ptr<EquivalenceMapping>>{};
    }
    std::optional<int64_t> quarter_width = DecomposedMulQuarterWidth(node);
    if (!quarter_width.has_value()) {
      return std::vector<std::shared_ptr<EquivalenceMapping>>{};
    }
    auto make_mapping = [node](const PackageAndNode& p_and_dst) {
      return std::make_shared<MultiplySplitterEquivalenceMapping>(
          node, p_and_dst.node);
    };
    int64_t width = node->BitCountOrDie();
    if (node->op() == Op::kUMul) {
      XLS_ASSIGN_OR_RETURN(PackageAndNode umul_parts,
                           CreateDecomposedUMulPackage(*quarter_width, width));
      return std::vector<std::shared_ptr<EquivalenceMapping>>{
          make_mapping(umul_parts)};
    }
    XLS_ASSIGN_OR_RETURN(PackageAndNode smul_parts,
                         CreateDecomposedSMulPackage(*quarter_width, width));
    XLS_ASSIGN_OR_RETURN(
        PackageAndNode umul_parts,
        CreateDecomposedSMulToUMulPackage(*quarter_width, width));
    return std::vector<std::shared_ptr<EquivalenceMapping>>{
        make_mapping(smul_parts), make_mapping(umul_parts)};
  }

  using EquivalenceMapping::EquivalenceMapping;

  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> CloneWithMapper(
      absl::FunctionRef<absl::StatusOr<Node*>(Node*)> map_node) const override {
    return CloneEqMapping(this, map_node);
  }

  absl::StatusOr<bool> RequiresOperandTransformation() const override {
    return true;
  }

  absl::StatusOr<bool> RequiresOutputTransformation() const override {
    return false;
  }

  absl::StatusOr<std::vector<Node*>> ApplyToOperands(
      FunctionBase* f, absl::Span<Node* const> src_operands) const override {
    XLS_RET_CHECK_EQ(src_operands.size(), 2);
    Node* lhs = src_operands[0];
    Node* rhs = src_operands[1];
    XLS_RET_CHECK(BothBitsTyped(lhs, rhs));
    std::optional<int64_t> quarter_width = DecomposedMulQuarterWidth(src_);
    XLS_RET_CHECK(quarter_width.has_value());
    int64_t half_width = 2 * *quarter_width;

    Op ext_op = src_->op() == Op::kSMul ? Op::kSignExt : Op::kZeroExt;
    XLS_ASSIGN_OR_RETURN(lhs, ExtendIf(f, lhs, half_width, ext_op));
    XLS_ASSIGN_OR_RETURN(rhs, ExtendIf(f, rhs, half_width, ext_op));

    // Splits LHS=(a ++ b) and RHS=(c ++ d) into a, b, c, and d.
    XLS_ASSIGN_OR_RETURN(Node * a,
                         FindOrMakeBitSlice(lhs, /*start=*/*quarter_width,
                                            /*width=*/*quarter_width));
    XLS_ASSIGN_OR_RETURN(Node * b,
                         FindOrMakeBitSlice(lhs, /*start=*/0,
                                            /*width=*/*quarter_width));
    XLS_ASSIGN_OR_RETURN(Node * c,
                         FindOrMakeBitSlice(rhs, /*start=*/*quarter_width,
                                            /*width=*/*quarter_width));
    XLS_ASSIGN_OR_RETURN(Node * d,
                         FindOrMakeBitSlice(rhs, /*start=*/0,
                                            /*width=*/*quarter_width));
    return std::vector<Node*>{a, b, c, d};
  }

  absl::StatusOr<Node*> ApplyToOutput(FunctionBase* f,
                                      Node* dst_output) const override {
    return dst_output;
  }

  absl::StatusOr<double> EstimateAreaOverhead(
      const AreaEstimator& area_estimator, absl::Span<Node* const> operands,
      Node* output) const override {
    Node* orig = output != nullptr ? output : src_;
    XLS_ASSIGN_OR_RETURN(double orig_area,
                         area_estimator.GetOperationAreaInSquareMicrons(orig));
    XLS_ASSIGN_OR_RETURN(double decomp_area,
                         area_estimator.GetFunctionBaseAreaInSquareMicrons(
                             dst_->function_base()));
    return decomp_area - orig_area;
  }
};

}  // namespace

EquivalenceMapping::EquivalenceMapping(Node* src, Node* dst)
    : src_(src), dst_(dst) {
  RetainPackageIfTemp(src_);
  RetainPackageIfTemp(dst_);
}

void EquivalenceMapping::RetainPackageIfTemp(Node* node) {
  if (node == nullptr) {
    return;
  }
  if (auto* tmp = dynamic_cast<TempPackage*>(node->package())) {
    for (const std::shared_ptr<Package>& pkg : tmp_packages_) {
      if (pkg.get() == tmp) {
        return;
      }
    }
    tmp_packages_.push_back(tmp->shared_from_this());
  }
}

std::unique_ptr<EquivalenceMapping> EquivalenceMapping::Clone() const {
  absl::StatusOr<std::unique_ptr<EquivalenceMapping>> clone =
      CloneWithMapper([](Node* node) -> absl::StatusOr<Node*> { return node; });
  CHECK_OK(clone.status());
  return *std::move(clone);
}

absl::StatusOr<std::unique_ptr<EquivalenceMapping>> EquivalenceMapping::Clone(
    const absl::flat_hash_map<Node*, Node*>& original_node_to_clone) const {
  return CloneWithMapper([&](Node* node) -> absl::StatusOr<Node*> {
    XLS_RET_CHECK(node != nullptr);
    if (auto it = original_node_to_clone.find(node);
        it != original_node_to_clone.end()) {
      return it->second;
    }
    // Nodes owned by a temporary package are not cloned when remapping the main
    // function.
    XLS_RET_CHECK(dynamic_cast<TempPackage*>(node->package()) != nullptr)
        << "Node " << node->ToString()
        << " not found in original_node_to_clone map";
    return node;
  });
}

void NodeEquivalenceMapper::Register(Factory factory) {
  absl::MutexLock lock(mutex_);
  factories_.push_back(factory);
}

void NodeEquivalenceMapper::RegisterDecomposition(
    DecompositionFactory factory) {
  absl::MutexLock lock(mutex_);
  decomposition_factories_.push_back(factory);
}

absl::StatusOr<std::optional<NodeToMappings>>
NodeEquivalenceMapper::ComputeMappings(absl::Span<Node* const> sources,
                                       Node* dst) const {
  absl::MutexLock lock(mutex_);
  for (Factory factory : factories_) {
    XLS_ASSIGN_OR_RETURN((std::optional<NodeToMappings> mappings),
                         factory(sources, dst));
    if (mappings.has_value()) {
      return mappings;
    }
  }
  return std::nullopt;
}

absl::StatusOr<std::vector<std::shared_ptr<EquivalenceMapping>>>
NodeEquivalenceMapper::ComputeDecompositions(Node* node) const {
  absl::MutexLock lock(mutex_);
  std::vector<std::shared_ptr<EquivalenceMapping>> decompositions;
  for (DecompositionFactory factory : decomposition_factories_) {
    XLS_ASSIGN_OR_RETURN(
        std::vector<std::shared_ptr<EquivalenceMapping>> factory_decomps,
        factory(node));
    for (std::shared_ptr<EquivalenceMapping>& decomp : factory_decomps) {
      if (decomp != nullptr) {
        decompositions.push_back(std::move(decomp));
      }
    }
  }
  return decompositions;
}

NodeEquivalenceMapper& GetNodeEquivalenceMapper() {
  static absl::NoDestructor<NodeEquivalenceMapper> m;
  [[maybe_unused]] static const bool initialized = [&] {
    m->Register<IdentityEquivalenceMapping>();
    m->Register<BitwidthExtendingEquivalenceMapping>();
    m->Register<MulEquivalenceMapping>();
    m->Register<AddSubEquivalenceMapping>();
    m->Register<ComparatorEquivalenceMapping>();
    m->Register<CompareToArithEquivalenceMapping>();
    m->Register<ShiftEquivalenceMapping>();
    m->RegisterDecomposition<MultiplySplitterEquivalenceMapping>();
    return true;
  }();
  return *m;
}

absl::StatusOr<Node*> CloneWithMapping(
    Node* node, const EquivalenceMapping& mapping,
    absl::optional_ref<absl::flat_hash_map<Node*, Node*>>
        original_node_to_clone) {
  FunctionBase* f = node->function_base();
  XLS_ASSIGN_OR_RETURN(std::vector<Node*> converted_operands,
                       mapping.ApplyToOperands(f, node->operands()));
  FunctionBase* dst_fn = mapping.dst()->function_base();
  if (dst_fn == f) {
    XLS_ASSIGN_OR_RETURN(Node * unified_node, mapping.dst()->CloneInNewFunction(
                                                  converted_operands, f));
    if (original_node_to_clone.has_value()) {
      (*original_node_to_clone)[mapping.dst()] = unified_node;
    }
    return mapping.ApplyToOutput(f, unified_node);
  }

  // NOTE: The temporary function containing the destination node and its
  // dependencies has one parameter per converted operand.
  XLS_RET_CHECK_EQ(dst_fn->params().size(), converted_operands.size());
  absl::flat_hash_map<Node*, Node*> local_cloned_map;
  absl::flat_hash_map<Node*, Node*>& cloned_map =
      original_node_to_clone.has_value() ? *original_node_to_clone
                                         : local_cloned_map;
  for (int64_t i = 0; i < converted_operands.size(); ++i) {
    cloned_map[dst_fn->params()[i]] = converted_operands[i];
  }

  XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort, TopoSort(dst_fn));
  for (Node* part : topo_sort) {
    if (part->Is<Param>()) {
      continue;
    }
    std::vector<Node*> new_ops;
    new_ops.reserve(part->operand_count());
    for (Node* op : part->operands()) {
      auto it = cloned_map.find(op);
      XLS_RET_CHECK(it != cloned_map.end());
      new_ops.push_back(it->second);
    }
    XLS_ASSIGN_OR_RETURN(cloned_map[part],
                         part->CloneInNewFunction(new_ops, f));
  }

  auto it = cloned_map.find(mapping.dst());
  XLS_RET_CHECK(it != cloned_map.end());
  return mapping.ApplyToOutput(f, it->second);
}

}  // namespace xls
