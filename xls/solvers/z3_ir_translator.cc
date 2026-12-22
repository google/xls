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

#include "xls/solvers/z3_ir_translator.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/inline_bitmap.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/ir_annotator.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_utils.h"
#include "xls/passes/query_engine.h"
#include "xls/solvers/solver.h"
#include "xls/solvers/z3_op_translator.h"
#include "xls/solvers/z3_utils.h"
#include "z3/src/api/z3_api.h"
#include "z3/src/api/z3_fpa.h"

namespace xls {
namespace solvers {
namespace z3 {

namespace {

Z3_sort GetArrayIndexSort(Z3_context ctx, ArrayType* array_type) {
  uint32_t target_width = static_cast<uint32_t>(
      Bits::MinBitCountUnsigned(static_cast<uint64_t>(array_type->size())));
  CHECK_GT(target_width, 0);
  return Z3_mk_bv_sort(ctx, target_width);
}

Z3_ast GetAsFormattedArrayIndex(Z3_context ctx, int64_t index,
                                ArrayType* array_type,
                                Z3_ast* is_out_of_bounds = nullptr) {
  if (is_out_of_bounds != nullptr) {
    *is_out_of_bounds =
        (index >= array_type->size()) ? Z3_mk_true(ctx) : Z3_mk_false(ctx);
  }
  Z3_ast index_z3 = Z3_mk_int64(ctx, index, GetArrayIndexSort(ctx, array_type));
  return index_z3;
}

// Returns the index with the proper bitwidth for the given array_type.
Z3_ast GetAsFormattedArrayIndex(Z3_context ctx, Z3_ast index,
                                ArrayType* array_type,
                                Z3_ast* is_out_of_bounds = nullptr) {
  // In XLS, array indices can be of any sort, whereas in Z3, index types need
  // to be declared w/the array (the "domain" argument - we declare that to be
  // the smallest bit vector that covers all indices. Thus, we need to "cast"
  // appropriately here.
  Z3_sort target_sort = GetArrayIndexSort(ctx, array_type);
  uint32_t target_width = Z3_get_bv_sort_size(ctx, target_sort);
  int z3_width = Z3_get_bv_sort_size(ctx, Z3_get_sort(ctx, index));
  if (z3_width < target_width) {
    if (is_out_of_bounds != nullptr) {
      *is_out_of_bounds = Z3_mk_false(ctx);
    }
    return Z3_mk_zero_ext(ctx, target_width - z3_width, index);
  }

  if (is_out_of_bounds != nullptr) {
    // Record whether the index is out of bounds. We have to do this before
    // any extract, as otherwise the extract will throw away high bits that
    // might be needed for the comparison.
    Z3OpTranslator t(ctx);
    Z3_ast array_max_index =
        Z3_mk_int64(ctx, array_type->size() - 1, Z3_get_sort(ctx, index));
    *is_out_of_bounds = t.UGtBool(index, array_max_index);
  }

  if (z3_width > target_width) {
    return Z3_mk_extract(ctx, target_width - 1, /*low=*/0, index);
  }
  return index;
}

}  // namespace

absl::StatusOr<std::unique_ptr<IrTranslator>> IrTranslator::CreateAndTranslate(
    FunctionBase* source, bool allow_unsupported) {
  Z3_config config = Z3_mk_config();
  auto translator = absl::WrapUnique(new IrTranslator(config, source));
  translator->allow_unsupported_ = allow_unsupported;
  if (source != nullptr) {
    XLS_RET_CHECK(!source->IsBlock());
    XLS_RETURN_IF_ERROR(source->Accept(translator.get()));
  }
  return translator;
}

absl::StatusOr<std::unique_ptr<IrTranslator>> IrTranslator::CreateAndTranslate(
    Z3_context ctx, Node* source, bool allow_unsupported) {
  auto translator = absl::WrapUnique(new IrTranslator(
      ctx, nullptr, std::optional<absl::Span<const Z3_ast>>()));
  translator->allow_unsupported_ = allow_unsupported;
  if (source != nullptr) {
    XLS_RETURN_IF_ERROR(source->Accept(translator.get()));
  }
  return translator;
}

absl::StatusOr<std::unique_ptr<IrTranslator>> IrTranslator::CreateAndTranslate(
    Z3_context ctx, FunctionBase* function_base,
    absl::Span<const Z3_ast> imported_params, bool allow_unsupported) {
  auto translator =
      absl::WrapUnique(new IrTranslator(ctx, function_base, imported_params));
  translator->allow_unsupported_ = allow_unsupported;
  XLS_RET_CHECK(!function_base->IsBlock());
  XLS_RETURN_IF_ERROR(function_base->Accept(translator.get()));
  return translator;
}

absl::Status IrTranslator::Retranslate(
    const absl::flat_hash_map<const Node*, Z3_ast>& replacements) {
  ResetVisitedState();
  translations_ = replacements;
  return xls_function_->Accept(this);
}

IrTranslator::IrTranslator(Z3_config config, FunctionBase* source)
    : config_(config),
      ctx_(Z3_mk_context(config_)),
      borrowed_context_(false),
      xls_function_(source),
      current_symbol_(0) {}

IrTranslator::IrTranslator(
    Z3_context ctx, FunctionBase* source,
    std::optional<absl::Span<const Z3_ast>> imported_params)
    : ctx_(ctx),
      borrowed_context_(true),
      imported_params_(imported_params),
      xls_function_(source),
      current_symbol_(0) {}

IrTranslator::~IrTranslator() {
  if (!borrowed_context_) {
    Z3_del_context(ctx_);
    Z3_del_config(config_);
  }
}

Z3_ast IrTranslator::GetTranslation(const Node* source) {
  return translations_.at(source);
}

Z3_ast IrTranslator::GetReturnNode() {
  CHECK_NE(xls_function_, nullptr);
  CHECK(xls_function_->IsFunction());
  return GetTranslation(xls_function_->AsFunctionOrDie()->return_value());
}

Z3_sort_kind IrTranslator::GetValueKind(Z3_ast value) {
  Z3_sort sort = Z3_get_sort(ctx_, value);
  return Z3_get_sort_kind(ctx_, sort);
}

void IrTranslator::SetTimeout(std::optional<absl::Duration> timeout) {
  timeout_ = timeout;
}

void IrTranslator::SetRlimit(std::optional<int64_t> rlimit) {
  rlimit_ = rlimit;
}

absl::Status IrTranslator::SetNumThreads(int num_threads) {
  if (num_threads < 1) {
    return absl::InvalidArgumentError("num_threads must be greater than zero");
  }
  num_threads_ = num_threads;
  return absl::OkStatus();
}

Z3_ast IrTranslator::FloatZero(Z3_sort sort) {
  return Z3_mk_fpa_zero(ctx_, sort, /*negative=*/false);
}

absl::StatusOr<Z3_ast> IrTranslator::FloatFlushSubnormal(Z3_ast value) {
  Z3_sort sort = Z3_get_sort(ctx_, value);
  Z3_sort_kind sort_kind = Z3_get_sort_kind(ctx_, sort);
  if (sort_kind != Z3_FLOATING_POINT_SORT) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Wrong sort for floating-point operations: %d.",
                        static_cast<int>(sort_kind)));
  }
  Z3_ast is_subnormal(Z3_mk_fpa_is_subnormal(ctx_, value));
  return Z3_mk_ite(ctx_, is_subnormal, FloatZero(sort), value);
}

absl::StatusOr<Z3_ast> IrTranslator::ToFloat32(absl::Span<const Z3_ast> nodes) {
  if (nodes.size() != 3) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Incorrect number of arguments - need 3, got ", nodes.size()));
  }

  // Does some validation and returns the node of interest.
  auto get_fp_component =
      [this, nodes](int64_t index,
                    int64_t expected_width) -> absl::StatusOr<Z3_ast> {
    Z3_sort sort = Z3_get_sort(ctx_, nodes[index]);
    Z3_sort_kind sort_kind = Z3_get_sort_kind(ctx_, sort);
    if (sort_kind != Z3_BV_SORT) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Wrong sort for floating-point components: need Z3_BV_SORT, got ",
          static_cast<int>(sort_kind)));
    }

    int bit_width = Z3_get_bv_sort_size(ctx_, sort);
    if (bit_width != expected_width) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid width for FP component %d: got %d, need %d",
                          index, bit_width, expected_width));
    }
    return nodes[index];
  };

  XLS_ASSIGN_OR_RETURN(Z3_ast sign, get_fp_component(0, 1));
  XLS_ASSIGN_OR_RETURN(Z3_ast exponent, get_fp_component(1, 8));
  XLS_ASSIGN_OR_RETURN(Z3_ast fraction, get_fp_component(2, 23));

  return Z3_mk_fpa_fp(ctx_, sign, exponent, fraction);
}

absl::StatusOr<Z3_ast> IrTranslator::ToFloat32(Z3_ast tuple) {
  std::vector<Z3_ast> components;
  Z3_sort tuple_sort = Z3_get_sort(ctx_, tuple);
  for (int i = 0; i < 3; i++) {
    Z3_func_decl func_decl = Z3_get_tuple_sort_field_decl(ctx_, tuple_sort, i);
    components.push_back(Z3_mk_app(ctx_, func_decl, 1, &tuple));
  }

  return ToFloat32(components);
}

Z3_ast IrTranslator::CreateZeroBitsValue() {
  TupleType tuple_type({});
  return CreateTuple(&tuple_type, {});
}
namespace {
bool IsZeroLen(Node* n) {
  return n->GetType()->IsBits() && n->GetType()->GetFlatBitCount() == 0;
}
}  // namespace

template <typename FnT>
absl::Status IrTranslator::HandleBinaryCompare(CompareOp* op, FnT f,
                                               bool zero_len_result) {
  if (IsZeroLen(op->operand(0))) {
    XLS_ASSIGN_OR_RETURN(
        Z3_ast res,
        TranslateLiteralBits(zero_len_result ? UBits(1, 1) : UBits(0, 1)));
    NoteTranslation(op, res);
    return absl::OkStatus();
  }
  return HandleBinary(op, f);
}
template <typename OpT, typename FnT>
  requires(std::is_base_of_v<Node, OpT>)
absl::Status IrTranslator::HandleBinary(OpT* op, FnT f) {
  ScopedErrorHandler seh(ctx_);
  // Every binary operation with a zero-bits result is the same value.
  if (IsZeroLen(op)) {
    NoteTranslation(op, CreateZeroBitsValue());
    return seh.status();
  }
  Z3_ast result = f(ctx_, GetBitVec(op->operand(0)), GetBitVec(op->operand(1)));
  NoteTranslation(op, result);
  return seh.status();
}

absl::Status IrTranslator::HandleAdd(BinOp* add) {
  return HandleBinary(add, Z3_mk_bvadd);
}
absl::Status IrTranslator::HandleSub(BinOp* sub) {
  return HandleBinary(sub, Z3_mk_bvsub);
}

absl::Status IrTranslator::HandleULe(CompareOp* ule) {
  auto f = [](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    Z3OpTranslator op_translator(ctx);
    std::vector<Z3_ast> args;
    Z3_ast ult = op_translator.ULt(lhs, rhs);
    Z3_ast eq = op_translator.Eq(lhs, rhs);
    Z3_ast result = Z3_mk_bvor(ctx, ult, eq);
    return Z3_mk_bvredor(ctx, result);
  };
  return HandleBinaryCompare(ule, f, true);
}

absl::Status IrTranslator::HandleULt(CompareOp* lt) {
  auto f = [this](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    return Z3OpTranslator(ctx_).ULt(lhs, rhs);
  };
  return HandleBinaryCompare(lt, f, false);
}

absl::Status IrTranslator::HandleUDiv(BinOp* div) {
  auto f = [this](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    return Z3OpTranslator(ctx_).UDiv(lhs, rhs);
  };
  return HandleBinary(div, f);
}

absl::Status IrTranslator::HandleUMod(BinOp* mod) {
  auto f = [this](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    return Z3OpTranslator(ctx_).UMod(lhs, rhs);
  };
  return HandleBinary(mod, f);
}

absl::Status IrTranslator::HandleUGe(CompareOp* uge) {
  auto f = [](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    Z3OpTranslator t(ctx);
    return t.Not(t.ULt(lhs, rhs));
  };
  return HandleBinaryCompare(uge, f, true);
}

absl::Status IrTranslator::HandleUGt(CompareOp* gt) {
  auto f = [this](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    // If the msb of the subtraction result is set, that means we underflowed,
    // so RHS is > LHS (that is LHS < RHS)
    //
    // Since we're trying to determine whether LHS > RHS we ask whether:
    //    (LHS == RHS) => false
    //    (LHS < RHS) => false
    //    _ => true
    Z3OpTranslator t(ctx_);
    return t.Not(t.Or(t.Eq(lhs, rhs), t.ULt(lhs, rhs)));
  };
  return HandleBinaryCompare(gt, f, false);
}

absl::Status IrTranslator::HandleSGt(CompareOp* sgt) {
  auto f = [](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    Z3OpTranslator op_translator(ctx);
    Z3_ast slt = op_translator.SLt(lhs, rhs);
    Z3_ast eq = op_translator.Eq(lhs, rhs);

    Z3_ast result = Z3_mk_bvor(ctx, slt, eq);
    result = Z3_mk_bvredor(ctx, result);
    return Z3_mk_bvnot(ctx, result);
  };
  return HandleBinaryCompare(sgt, f, false);
}

absl::Status IrTranslator::HandleSLe(CompareOp* sle) {
  auto f = [](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    Z3OpTranslator op_translator(ctx);
    std::vector<Z3_ast> args;
    Z3_ast slt = op_translator.SLt(lhs, rhs);
    Z3_ast eq = op_translator.Eq(lhs, rhs);
    Z3_ast result = Z3_mk_bvor(ctx, slt, eq);
    return Z3_mk_bvredor(ctx, result);
  };
  return HandleBinaryCompare(sle, f, true);
}

absl::Status IrTranslator::HandleSLt(CompareOp* slt) {
  auto f = [](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    return Z3OpTranslator(ctx).SLt(lhs, rhs);
  };
  return HandleBinaryCompare(slt, f, false);
}

absl::Status IrTranslator::HandleSDiv(BinOp* div) {
  auto f = [this](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    return Z3OpTranslator(ctx_).SDiv(lhs, rhs);
  };
  return HandleBinary(div, f);
}

absl::Status IrTranslator::HandleSMod(BinOp* mod) {
  auto f = [this](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    return Z3OpTranslator(ctx_).SMod(lhs, rhs);
  };
  return HandleBinary(mod, f);
}

absl::Status IrTranslator::HandleSGe(CompareOp* sge) {
  auto f = [](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    Z3OpTranslator t(ctx);
    return t.Not(t.SLt(lhs, rhs));
  };
  return HandleBinaryCompare(sge, f, true);
}

namespace {
// Returns the Z3 value addressed by the given indices.
// If `indices` is not empty, it is expected that `type` (and the corresponding
// sort of `value`) is an aggregate (tuple or array). For each index in
// `indices`, this will check if the value is an array or tuple and perform the
// appropriate Z3 operations to resolve the value at that index. Returns an
// error if the value is not an array/or tuple and an index remains to resolve.
// Also returns an error if the Z3 sort and XLS type being indexed are not
// compatible (i.e. the type is a tuple but Z3 sort is a bitvector).
absl::StatusOr<Z3_ast> GetValueAtIndices(Type* type, Z3_context ctx,
                                         Z3_ast value,
                                         absl::Span<int64_t const> indices) {
  // Chase indices one at a time.
  while (!indices.empty()) {
    Z3_sort value_sort = Z3_get_sort(ctx, value);
    Z3_sort_kind value_kind = Z3_get_sort_kind(ctx, value_sort);
    switch (value_kind) {
      case Z3_ARRAY_SORT: {
        XLS_ASSIGN_OR_RETURN(ArrayType * array_type, type->AsArray());
        // Need to take care to get the right sort/width for Z3 array indexing.
        Z3_ast index_z3 =
            GetAsFormattedArrayIndex(ctx, indices.front(), array_type);
        value = Z3_mk_select(ctx, value, index_z3);
        type = array_type->element_type();
        break;
      }
      case Z3_DATATYPE_SORT: {
        XLS_ASSIGN_OR_RETURN(TupleType * tuple_type, type->AsTuple());
        Z3_func_decl proj_fn = Z3_get_tuple_sort_field_decl(
            ctx, value_sort, static_cast<unsigned int>(indices.front()));
        value = Z3_mk_app(ctx, proj_fn, 1, &value);
        type = tuple_type->element_type(indices.front());
        break;
      }
      default:
        return absl::InvalidArgumentError(
            absl::StrFormat("Z3 sort %s cannot be indexed",
                            Z3_sort_to_string(ctx, value_sort)));
    }
    indices.remove_prefix(1);
  }
  return value;
}

// Helper for computing Ne on potentially-aggregate-typed operands.
// Shared by both Eq and Ne handlers.
absl::StatusOr<Z3_ast> ComputeNe(Z3_context ctx, Z3_ast lhs, Z3_ast rhs,
                                 Type* operand_type, Z3OpTranslator& t) {
  XLS_ASSIGN_OR_RETURN(
      LeafTypeTree<Z3_ast> ltt,
      LeafTypeTree<Z3_ast>::CreateFromFunction(
          operand_type,
          [&](Type* leaf_type,
              absl::Span<int64_t const> indices) -> absl::StatusOr<Z3_ast> {
            if (leaf_type->IsToken() ||
                (leaf_type->IsBits() &&
                 leaf_type->AsBitsOrDie()->bit_count() == 0)) {
              // All tokens and 0-bit values are equal to one another.
              return Z3_mk_int(ctx, 0, Z3_mk_bv_sort(ctx, 1));
            }
            XLS_ASSIGN_OR_RETURN(
                Z3_ast lhs_at_indices,
                GetValueAtIndices(operand_type, ctx, lhs, indices));
            XLS_ASSIGN_OR_RETURN(
                Z3_ast rhs_at_indices,
                GetValueAtIndices(operand_type, ctx, rhs, indices));
            return t.Xor(lhs_at_indices, rhs_at_indices);
          }));
  if (ltt.elements().empty()) {
    // An empty type is a unit.
    return Z3_mk_int(ctx, 0, Z3_mk_bv_sort(ctx, 1));
  }
  Z3_ast concat = ltt.elements().front();
  for (Z3_ast element : ltt.elements().subspan(1)) {
    concat = Z3_mk_concat(ctx, concat, element);
  }
  return t.ReduceOr(concat);
}
}  // namespace

absl::Status IrTranslator::HandleEq(CompareOp* eq) {
  Z3OpTranslator t(ctx_);
  ScopedErrorHandler seh(ctx_);
  XLS_ASSIGN_OR_RETURN(Z3_ast result, ComputeNe(ctx_, GetValue(eq->operand(0)),
                                                GetValue(eq->operand(1)),
                                                eq->operand(0)->GetType(), t));
  result = t.Not(result);
  NoteTranslation(eq, result);
  return seh.status();
}

absl::Status IrTranslator::HandleNe(CompareOp* ne) {
  Z3OpTranslator t(ctx_);
  ScopedErrorHandler seh(ctx_);
  XLS_ASSIGN_OR_RETURN(Z3_ast result, ComputeNe(ctx_, GetValue(ne->operand(0)),
                                                GetValue(ne->operand(1)),
                                                ne->operand(0)->GetType(), t));
  NoteTranslation(ne, result);
  return seh.status();
}

absl::Status IrTranslator::HandleGate(Gate* gate) {
  Z3OpTranslator t(ctx_);
  ScopedErrorHandler seh(ctx_);
  XLS_ASSIGN_OR_RETURN(
      Z3_ast zero,
      TranslateLiteralValue(gate->GetType(), ZeroOfType(gate->GetType())));
  NoteTranslation(gate,
                  Z3_mk_ite(ctx_, t.NeZeroBool(GetValue(gate->condition())),
                            GetValue(gate->data()), zero));
  return seh.status();
}

template <typename FnT>
absl::Status IrTranslator::HandleShift(BinOp* shift, FnT fshift) {
  // A zero-width shift amount is always 0, leaving the value unchanged.
  if (IsZeroLen(shift->operand(1))) {
    NoteTranslation(shift, GetValue(shift->operand(0)));
    return absl::OkStatus();
  }
  auto f = [shift, fshift](Z3_context ctx, Z3_ast lhs, Z3_ast rhs) {
    int64_t lhs_bit_count = shift->operand(0)->BitCountOrDie();
    int64_t rhs_bit_count = shift->operand(1)->BitCountOrDie();
    auto extend = (fshift == Z3_mk_bvashr) ? Z3_mk_sign_ext : Z3_mk_zero_ext;
    if (rhs_bit_count < lhs_bit_count) {
      rhs = Z3_mk_zero_ext(ctx, lhs_bit_count - rhs_bit_count, rhs);
    } else if (rhs_bit_count > lhs_bit_count) {
      lhs = extend(ctx, rhs_bit_count - lhs_bit_count, lhs);
    }
    Z3_ast shifted = fshift(ctx, lhs, rhs);
    return Z3_mk_extract(ctx, lhs_bit_count - 1, 0, shifted);
  };
  return HandleBinary(shift, f);
}

absl::Status IrTranslator::HandleShra(BinOp* shra) {
  return HandleShift(shra, Z3_mk_bvashr);
}

absl::Status IrTranslator::HandleShrl(BinOp* shrl) {
  return HandleShift(shrl, Z3_mk_bvlshr);
}

absl::Status IrTranslator::HandleShll(BinOp* shll) {
  return HandleShift(shll, Z3_mk_bvshl);
}

template <typename OpT, typename FnT>
  requires(std::is_base_of_v<Node, OpT>)
absl::Status IrTranslator::HandleNary(OpT* op, FnT f, bool invert_result,
                                      bool skip_empty_operands) {
  ScopedErrorHandler seh(ctx_);
  if (IsZeroLen(op)) {
    NoteTranslation(op, CreateZeroBitsValue());
    return seh.status();
  }
  absl::Span<Node* const> operands = op->operands();
  XLS_RET_CHECK(!operands.empty()) << op->ToString();
  std::optional<Z3_ast> accum = std::nullopt;
  for (Node* operand : operands) {
    if (skip_empty_operands && IsZeroLen(operand)) {
      continue;
    }
    XLS_RET_CHECK(!IsZeroLen(operand))
        << operand << " is empty operand to: " << op->ToString();
    if (accum.has_value()) {
      accum = f(ctx_, *accum, GetBitVec(operand));
    } else {
      accum = GetBitVec(operand);
    }
  }
  XLS_RET_CHECK(accum.has_value()) << op->ToString();
  if (invert_result) {
    accum = Z3OpTranslator(ctx_).Not(*accum);
  }
  NoteTranslation(op, *accum);
  return seh.status();
}

absl::Status IrTranslator::HandleNaryAnd(NaryOp* and_op) {
  return HandleNary(and_op, Z3_mk_bvand, /*invert_result=*/false);
}

absl::Status IrTranslator::HandleNaryNand(NaryOp* nand_op) {
  return HandleNary(nand_op, Z3_mk_bvand, /*invert_result=*/true);
}

absl::Status IrTranslator::HandleNaryNor(NaryOp* nor_op) {
  return HandleNary(nor_op, Z3_mk_bvor, /*invert_result=*/true);
}

absl::Status IrTranslator::HandleNaryOr(NaryOp* or_op) {
  return HandleNary(or_op, Z3_mk_bvor, /*invert_result=*/false);
}

absl::Status IrTranslator::HandleNaryXor(NaryOp* op) {
  return HandleNary(op, Z3_mk_bvxor, /*invert_result=*/false);
}

absl::Status IrTranslator::HandleConcat(Concat* concat) {
  return HandleNary(concat, Z3_mk_concat, /*invert_result=*/false,
                    /*skip_empty_operands=*/true);
}

Z3_ast IrTranslator::CreateTuple(Z3_sort tuple_sort,
                                 absl::Span<const Z3_ast> elements) {
  Z3_func_decl mk_tuple_decl = Z3_get_tuple_sort_mk_decl(ctx_, tuple_sort);
  return Z3_mk_app(ctx_, mk_tuple_decl, elements.size(), elements.data());
}

Z3_ast IrTranslator::CreateTuple(Type* tuple_type,
                                 absl::Span<const Z3_ast> elements) {
  Z3_sort tuple_sort = TypeToSort(ctx_, *tuple_type);
  Z3_func_decl mk_tuple_decl = Z3_get_tuple_sort_mk_decl(ctx_, tuple_sort);
  return Z3_mk_app(ctx_, mk_tuple_decl, elements.size(), elements.data());
}

absl::StatusOr<Z3_ast> IrTranslator::CreateZ3Param(
    Type* type, std::string_view param_name) {
  return Z3_mk_const(ctx_,
                     Z3_mk_string_symbol(ctx_, std::string(param_name).c_str()),
                     TypeToSort(ctx_, *type));
}

absl::Status IrTranslator::HandleParam(Param* param) {
  ScopedErrorHandler seh(ctx_);
  Type* type = param->GetType();

  // If in "Use existing" mode, then all params must have been encountered
  // already - just copy them over.
  Z3_ast value;
  if (imported_params_) {
    // Find the index of this param in the function, and pull that one out of
    // the imported set.
    XLS_ASSIGN_OR_RETURN(int64_t param_index,
                         param->function_base()->GetParamIndex(param));
    value = imported_params_.value().at(param_index);
  } else {
    XLS_ASSIGN_OR_RETURN(value, CreateZ3Param(type, param->name()));
  }
  NoteTranslation(param, value);
  return seh.status();
}

Z3_ast IrTranslator::ZeroOfSort(Z3_sort sort) {
  // We represent tuples as bit vectors.
  Z3_sort_kind sort_kind = Z3_get_sort_kind(ctx_, sort);
  switch (sort_kind) {
    case Z3_BV_SORT:
      return Z3_mk_int(ctx_, 0, sort);
    case Z3_ARRAY_SORT: {
      // it's an array, so we need to create an array of zero-valued elements.
      Z3_sort index_sort = Z3_get_array_sort_domain(ctx_, sort);
      Z3_ast element = ZeroOfSort(Z3_get_array_sort_range(ctx_, sort));
      return Z3_mk_const_array(ctx_, index_sort, element);
    }
    case Z3_DATATYPE_SORT: {
      int num_elements = Z3_get_tuple_sort_num_fields(ctx_, sort);
      std::vector<Z3_ast> elements;
      elements.reserve(num_elements);
      for (int i = 0; i < num_elements; i++) {
        elements.push_back(ZeroOfSort(
            Z3_get_range(ctx_, Z3_get_tuple_sort_field_decl(ctx_, sort, i))));
      }
      return CreateTuple(sort, elements);
    }
    default:
      LOG(FATAL) << "Unknown/unsupported sort kind: "
                 << static_cast<int>(sort_kind);
  }
}

Z3_symbol IrTranslator::GetNewSymbol() {
  return Z3_mk_int_symbol(ctx_, current_symbol_++);
}

Z3_ast IrTranslator::CreateArray(ArrayType* type,
                                 absl::Span<const Z3_ast> elements) {
  Z3_sort element_sort = TypeToSort(ctx_, *type->element_type());

  // Zero-element arrays are A Thing, so we need to synthesize a Z3 zero value
  // for all our array element types.
  Z3_ast default_value = ZeroOfSort(element_sort);
  Z3_ast z3_array =
      Z3_mk_const_array(ctx_, GetArrayIndexSort(ctx_, type), default_value);
  Z3OpTranslator op_translator(ctx_);
  for (int i = 0; i < type->size(); i++) {
    Z3_ast index = GetAsFormattedArrayIndex(ctx_, i, type);
    z3_array = Z3_mk_store(ctx_, z3_array, index, elements[i]);
  }

  return z3_array;
}

absl::Status IrTranslator::HandleAfterAll(AfterAll* after_all) {
  ScopedErrorHandler seh(ctx_);
  // Token types don't contain any data. A 0-field tuple is a convenient
  // way to let (most of) the rest of the z3 infrastructure treat a
  // token like a normal data-type.
  NoteTranslation(after_all,
                  CreateTuple(TypeToSort(ctx_, *after_all->GetType()),
                              /*elements=*/{}));
  return seh.status();
}

absl::Status IrTranslator::HandleMinDelay(MinDelay* min_delay) {
  ScopedErrorHandler seh(ctx_);
  // Token types don't contain any data. A 0-field tuple is a convenient
  // way to let (most of) the rest of the z3 infrastructure treat a
  // token like a normal data-type.
  NoteTranslation(min_delay,
                  CreateTuple(TypeToSort(ctx_, *min_delay->GetType()),
                              /*elements=*/{}));
  return seh.status();
}

absl::Status IrTranslator::HandleArray(Array* array) {
  ScopedErrorHandler seh(ctx_);
  std::vector<Z3_ast> elements;
  elements.reserve(array->size());
  for (int i = 0; i < array->size(); i++) {
    elements.push_back(GetValue(array->operand(i)));
  }

  NoteTranslation(array,
                  CreateArray(array->GetType()->AsArrayOrDie(), elements));
  return seh.status();
}

absl::Status IrTranslator::HandleTuple(Tuple* tuple) {
  std::vector<Z3_ast> elements;
  elements.reserve(tuple->operand_count());
  for (int i = 0; i < tuple->operand_count(); i++) {
    elements.push_back(GetValue(tuple->operand(i)));
  }
  NoteTranslation(tuple, CreateTuple(tuple->GetType(), elements));

  return absl::OkStatus();
}

Z3_ast IrTranslator::GetArrayElement(ArrayType* array_type, Z3_ast array,
                                     Z3_ast index) {
  Z3_ast is_out_of_bounds = nullptr;
  index = GetAsFormattedArrayIndex(ctx_, index, array_type, &is_out_of_bounds);
  // To follow XLS semantics, if the index exceeds the array size, then return
  // the element at the max index.
  Z3_ast array_max_index =
      GetAsFormattedArrayIndex(ctx_, array_type->size() - 1, array_type);
  index = Z3_mk_ite(ctx_, is_out_of_bounds, array_max_index, index);
  return Z3_mk_select(ctx_, array, index);
}

Z3_ast IrTranslator::GetArrayIndexValue(Node* index, ArrayType* array_type) {
  if (index->BitCountOrDie() == 0) {
    return GetAsFormattedArrayIndex(ctx_, int64_t{0}, array_type);
  }
  return GetValue(index);
}

absl::Status IrTranslator::HandleArrayIndex(ArrayIndex* array_index) {
  ScopedErrorHandler seh(ctx_);
  Type* array_type = array_index->array()->GetType();
  Z3_ast element = GetValue(array_index->array());
  for (Node* index : array_index->indices()) {
    ArrayType* arr_type = array_type->AsArrayOrDie();
    element =
        GetArrayElement(arr_type, element, GetArrayIndexValue(index, arr_type));
    array_type = arr_type->element_type();
  }
  NoteTranslation(array_index, element);
  return seh.status();
}

Z3_ast IrTranslator::UpdateArrayElement(Type* type, Z3_ast array, Z3_ast value,
                                        Z3_ast cond,
                                        absl::Span<const Z3_ast> indices) {
  if (indices.empty()) {
    return Z3_mk_ite(ctx_, cond, value, array);
  }
  ArrayType* array_type = type->AsArrayOrDie();
  std::vector<Z3_ast> elements;
  Z3_ast is_out_of_bounds = nullptr;
  Z3_ast updated_index = GetAsFormattedArrayIndex(
      ctx_, indices.front(), array_type, &is_out_of_bounds);
  Z3_ast is_in_bounds = Z3_mk_not(ctx_, is_out_of_bounds);
  for (int64_t i = 0; i < array_type->size(); ++i) {
    Z3_ast this_index = GetAsFormattedArrayIndex(ctx_, i, array_type);
    // In the recursive call, the condition is updated by whether the current
    // index is in bounds and matches; following XLS semantics, if the index is
    // out of bounds, then no update is made.
    Z3_ast and_args[] = {cond, is_in_bounds,
                         Z3_mk_eq(ctx_, this_index, updated_index)};
    Z3_ast new_cond = Z3_mk_and(ctx_, 3, and_args);
    elements.push_back(UpdateArrayElement(
        /*type=*/array_type->element_type(),
        /*array=*/Z3_mk_select(ctx_, array, this_index),
        /*value=*/value, /*cond=*/new_cond, indices.subspan(1)));
  }
  return CreateArray(array_type, elements);
}

absl::Status IrTranslator::HandleArrayUpdate(ArrayUpdate* array_update) {
  ScopedErrorHandler seh(ctx_);

  std::vector<Z3_ast> indices;
  Type* current_type = array_update->GetType();
  for (Node* index : array_update->indices()) {
    ArrayType* arr_type = current_type->AsArrayOrDie();
    indices.push_back(GetArrayIndexValue(index, arr_type));
    current_type = arr_type->element_type();
  }
  Z3_ast new_array = UpdateArrayElement(
      /*type=*/array_update->GetType(),
      /*array=*/GetValue(array_update->array_to_update()),
      /*value=*/GetValue(array_update->update_value()),
      /*cond=*/Z3_mk_true(ctx_),
      /*indices=*/indices);
  NoteTranslation(array_update, new_array);
  return seh.status();
}

absl::Status IrTranslator::HandleArrayConcat(ArrayConcat* array_concat) {
  ScopedErrorHandler seh(ctx_);

  std::vector<Z3_ast> elements;
  for (Node* operand : array_concat->operands()) {
    // Get number of elements in this operand (which is an array)
    ArrayType* array_type = operand->GetType()->AsArrayOrDie();
    int64_t element_count = array_type->size();

    Z3_ast array = GetValue(operand);

    for (int64_t i = 0; i < element_count; ++i) {
      Z3_ast index = GetAsFormattedArrayIndex(ctx_, i, array_type);
      Z3_ast element = Z3_mk_select(ctx_, array, index);
      elements.push_back(element);
    }
  }

  NoteTranslation(
      array_concat,
      CreateArray(array_concat->GetType()->AsArrayOrDie(), elements));
  return seh.status();
}

absl::Status IrTranslator::HandleArraySlice(ArraySlice* array_slice) {
  ScopedErrorHandler seh(ctx_);
  Z3_ast array_ast = GetValue(array_slice->array());
  Z3_ast start_ast = GetValue(array_slice->start());
  ArrayType* input_type = array_slice->array()->GetType()->AsArrayOrDie();
  ArrayType result_type(array_slice->width(), input_type->element_type());
  int64_t start_width = array_slice->start()->BitCountOrDie();
  int64_t min_offset_bits = Bits::MinBitCountUnsigned(array_slice->width());
  // Make sure we don't overflow.
  int64_t offset_width = 1 + std::max<int64_t>(min_offset_bits, start_width);
  Z3_sort index_sort = Z3_mk_bv_sort(ctx_, offset_width);
  Z3_ast start_ext =
      start_width == 0
          ? Z3_mk_int64(ctx_, 0, index_sort)
          : Z3_mk_zero_ext(ctx_, offset_width - start_width, start_ast);
  std::vector<Z3_ast> elements;
  for (uint64_t i = 0; i < array_slice->width(); ++i) {
    Z3_ast i_ast = Z3_mk_int64(ctx_, i, index_sort);
    Z3_ast index_ast = Z3_mk_bvadd(ctx_, start_ext, i_ast);
    elements.push_back(GetArrayElement(input_type, array_ast, index_ast));
  }

  NoteTranslation(array_slice, CreateArray(&result_type, elements));
  return seh.status();
}

absl::Status IrTranslator::HandleTupleIndex(TupleIndex* tuple_index) {
  ScopedErrorHandler seh(ctx_);
  Z3_ast tuple = GetValue(tuple_index->operand(0));
  Z3_sort tuple_sort = Z3_get_sort(ctx_, tuple);
  Z3_func_decl proj_fn =
      Z3_get_tuple_sort_field_decl(ctx_, tuple_sort, tuple_index->index());
  Z3_ast result = Z3_mk_app(ctx_, proj_fn, 1, &tuple);

  NoteTranslation(tuple_index, result);
  return seh.status();
}

// Translates a unary `UnOp` or `BitwiseReductionOp` operator to a Z3 AST format
// by invoking `f`, the Z3 AST-node generator corresponding to the desired op.
template <typename FnT>
absl::Status IrTranslator::HandleUnary(Node* op, FnT f) {
  CHECK_EQ(op->operand_count(), 1);
  ScopedErrorHandler seh(ctx_);
  if (IsZeroLen(op)) {
    NoteTranslation(op, CreateZeroBitsValue());
    return seh.status();
  }
  Z3_ast result = f(ctx_, GetBitVec(op->operand(0)));
  NoteTranslation(op, result);
  return seh.status();
}

absl::Status IrTranslator::HandleDecode(Decode* decode) {
  ScopedErrorHandler seh(ctx_);
  int64_t input_width = decode->operand(0)->BitCountOrDie();
  int64_t output_width = decode->width();
  if (output_width == 0) {
    NoteTranslation(decode, CreateZeroBitsValue());
    return seh.status();
  }
  if (input_width == 0) {
    XLS_ASSIGN_OR_RETURN(Z3_ast res,
                         TranslateLiteralBits(UBits(1, output_width)));
    NoteTranslation(decode, res);
    return seh.status();
  }
  Z3_ast x = GetBitVec(decode->operand(0));

  // We represent the decode operation as (1 << x).
  // This avoids bit-blasting the decoder into O(2^N) individual bit operations,
  // reducing the translation complexity to O(1) symbolic operations.
  //
  // To handle potential overflow and mismatch in widths, we perform the shift
  // at max_width = max(input_width, output_width) and then truncate the result
  // to the output_width if necessary.

  int64_t max_width = std::max(input_width, output_width);
  Z3_sort max_sort = Z3_mk_bv_sort(ctx_, max_width);

  // 1. Create "1" of max_width.
  Z3_ast one = Z3_mk_unsigned_int64(ctx_, 1, max_sort);

  // 2. Zero-extend x to max_width so it matches the shift operand sort.
  Z3_ast x_ext = Z3_mk_zero_ext(ctx_, max_width - input_width, x);

  // 3. Shift left: 1 << x_ext.
  //
  // In Z3, shifting by a value >= width returns 0, matching XLS's out-of-bounds
  // decode semantics.
  Z3_ast shifted = Z3_mk_bvshl(ctx_, one, x_ext);

  // 4. Truncate to output_width if we padded it.
  Z3_ast result = shifted;
  if (max_width > output_width) {
    result = Z3_mk_extract(ctx_, output_width - 1, 0, shifted);
  }

  NoteTranslation(decode, result);
  return seh.status();
}

absl::Status IrTranslator::HandleEncode(Encode* encode) {
  ScopedErrorHandler seh(ctx_);
  int64_t input_width = encode->operand(0)->BitCountOrDie();
  int64_t output_width = encode->BitCountOrDie();
  if (input_width == 0 || output_width == 0) {
    NoteTranslation(encode, CreateZeroBitsValue());
    return seh.status();
  }
  Z3_ast x = GetBitVec(encode->operand(0));
  Z3_sort input_sort = Z3_get_sort(ctx_, x);

  // XLS Encode returns the bitwise OR of the indices of all set bits in x.
  //
  // For each bit j of the output index, index[j] is 1 if any set bit in x
  // has its j-th index bit set. This is equivalent to:
  //     index[j] = (x & mask_j) != 0
  // where mask_j has a 1 at position k if the j-th bit of k is 1.

  Z3_sort bit_sort = Z3_mk_bv_sort(ctx_, 1);
  Z3_ast zero = Z3_mk_unsigned_int64(ctx_, 0, input_sort);

  std::vector<Z3_ast> index_bits;
  index_bits.reserve(output_width);

  for (int64_t j = 0; j < output_width; ++j) {
    // Construct mask_j using XLS InlineBitmap as a builder.
    InlineBitmap bitmap(input_width);
    for (int64_t k = 0; k < input_width; ++k) {
      if ((k >> j) & 1) {
        bitmap.Set(k, true);
      }
    }
    Bits mask_bits = Bits::FromBitmap(std::move(bitmap));
    Z3_ast mask = BitsToZ3(ctx_, mask_bits);

    Z3_ast masked = Z3_mk_bvand(ctx_, x, mask);
    Z3_ast is_not_zero = Z3_mk_not(ctx_, Z3_mk_eq(ctx_, masked, zero));

    Z3_ast bit =
        Z3_mk_ite(ctx_, is_not_zero, Z3_mk_unsigned_int64(ctx_, 1, bit_sort),
                  Z3_mk_unsigned_int64(ctx_, 0, bit_sort));
    index_bits.push_back(bit);
  }

  // Concat all index bits (MSB first).
  std::reverse(index_bits.begin(), index_bits.end());

  Z3_ast result = index_bits.empty() ? CreateZeroBitsValue()
                                     : Z3OpTranslator(ctx_).ConcatN(index_bits);

  NoteTranslation(encode, result);
  return seh.status();
}

absl::Status IrTranslator::HandleOneHot(OneHot* one_hot) {
  ScopedErrorHandler seh(ctx_);
  int64_t width = one_hot->operand(0)->BitCountOrDie();
  if (width == 0) {
    NoteTranslation(one_hot,
                    Z3_mk_unsigned_int64(ctx_, 1, Z3_mk_bv_sort(ctx_, 1)));
    return absl::OkStatus();
  }
  Z3_ast x = GetBitVec(one_hot->operand(0));
  Z3_sort x_sort = Z3_get_sort(ctx_, x);

  if (width == 1) {
    // The output is 2 bits:
    //     10 if x == 0,
    //     01 if x == 1.
    Z3_ast result = Z3_mk_concat(ctx_, Z3_mk_bvnot(ctx_, x), x);
    NoteTranslation(one_hot, result);
    return seh.status();
  }

  Z3OpTranslator op_translator(ctx_);

  // For LSB priority, we can use the arithmetic trick for isolating the LSB:
  //     lsb(x) = x & -x.
  // For MSB priority, we convert into an LSB problem: we reverse the input,
  // use the trick, and then reverse the result.

  Z3_ast input =
      one_hot->priority() == LsbOrMsb::kLsb ? x : op_translator.Reverse(x);

  Z3_ast neg_input = Z3_mk_bvneg(ctx_, input);
  Z3_ast one_hot_input = Z3_mk_bvand(ctx_, input, neg_input);

  Z3_ast hot_bits = one_hot->priority() == LsbOrMsb::kLsb
                        ? one_hot_input
                        : op_translator.Reverse(one_hot_input);

  // The extra bit (MSB of the output) is 1 iff x == 0.
  Z3_ast zero = Z3_mk_unsigned_int64(ctx_, 0, x_sort);
  Z3_ast is_zero = Z3_mk_eq(ctx_, x, zero);
  Z3_ast result =
      Z3_mk_concat(ctx_, BooleanToBitVector(ctx_, is_zero), hot_bits);

  NoteTranslation(one_hot, result);
  return seh.status();
}

absl::Status IrTranslator::HandleNeg(UnOp* neg) {
  return HandleUnary(neg, Z3_mk_bvneg);
}

absl::Status IrTranslator::HandleNext(Next* next) {
  // We don't model inductive propagation of next values - so just handle the
  // empty-tuple placeholder value for this node.
  NoteTranslation(next, CreateTuple(next->GetType(), {}));
  return absl::OkStatus();
}

absl::Status IrTranslator::HandleNot(UnOp* not_op) {
  return HandleUnary(not_op, Z3_mk_bvnot);
}

absl::Status IrTranslator::HandleReverse(UnOp* reverse) {
  ScopedErrorHandler seh(ctx_);
  int64_t width = reverse->operand(0)->BitCountOrDie();
  if (width == 0) {
    NoteTranslation(reverse, CreateZeroBitsValue());
    return seh.status();
  }
  Z3_ast x = GetBitVec(reverse->operand(0));

  // We directly extract each bit and concatenate them in reverse order.
  //
  // ConcatN({bits[0], bits[1], ..., bits[width-1]}) puts bits[0] at the MSB and
  // bits[width-1] at the LSB.
  std::vector<Z3_ast> bits;
  bits.reserve(width);
  for (int64_t i = 0; i < width; ++i) {
    bits.push_back(Z3_mk_extract(ctx_, i, i, x));
  }

  Z3_ast result = Z3OpTranslator(ctx_).ConcatN(bits);
  NoteTranslation(reverse, result);
  return seh.status();
}

absl::Status IrTranslator::HandleIdentity(UnOp* identity) {
  NoteTranslation(identity, GetValue(identity->operand(0)));
  return absl::OkStatus();
}

absl::Status IrTranslator::HandleSignExtend(ExtendOp* sign_ext) {
  ScopedErrorHandler seh(ctx_);
  if (IsZeroLen(sign_ext->operand(0))) {
    XLS_ASSIGN_OR_RETURN(
        Z3_ast res, TranslateLiteralBits(UBits(0, sign_ext->new_bit_count())));
    NoteTranslation(sign_ext, res);
    return seh.status();
  }
  int64_t input_bit_count = sign_ext->operand(0)->BitCountOrDie();
  Z3_ast result =
      Z3_mk_sign_ext(ctx_, sign_ext->new_bit_count() - input_bit_count,
                     GetBitVec(sign_ext->operand(0)));
  NoteTranslation(sign_ext, result);
  return seh.status();
}

absl::Status IrTranslator::HandleZeroExtend(ExtendOp* zero_ext) {
  ScopedErrorHandler seh(ctx_);
  if (IsZeroLen(zero_ext->operand(0))) {
    XLS_ASSIGN_OR_RETURN(
        Z3_ast res, TranslateLiteralBits(UBits(0, zero_ext->new_bit_count())));
    NoteTranslation(zero_ext, res);
    return seh.status();
  }
  int64_t input_bit_count = zero_ext->operand(0)->BitCountOrDie();
  Z3_ast result =
      Z3_mk_zero_ext(ctx_, zero_ext->new_bit_count() - input_bit_count,
                     GetBitVec(zero_ext->operand(0)));
  NoteTranslation(zero_ext, result);
  return seh.status();
}

absl::Status IrTranslator::HandleBitSlice(BitSlice* bit_slice) {
  ScopedErrorHandler seh(ctx_);
  if (bit_slice->width() == 0) {
    NoteTranslation(bit_slice, CreateZeroBitsValue());
    return seh.status();
  }
  XLS_ASSIGN_OR_RETURN(Z3_ast res,
                       HandleBitSlice(GetBitVec(bit_slice->operand(0)),
                                      bit_slice->start(), bit_slice->width()));
  NoteTranslation(bit_slice, res);
  return seh.status();
}

absl::StatusOr<Z3_ast> IrTranslator::HandleBitSlice(Z3_ast value, int64_t start,
                                                    int64_t width) {
  ScopedErrorHandler seh(ctx_);
  // We translate zero length bitvectors to empty tuples.
  // This will cause errors if the bitvectors are used in any nontrivial way.
  if (width == 0) {
    TupleType tuple_type({});
    XLS_RETURN_IF_ERROR(seh.status());
    return CreateTuple(&tuple_type, {});
  }

  unsigned int low = static_cast<unsigned int>(start);
  unsigned int high = low + static_cast<unsigned int>(width) - 1;
  Z3_ast result = Z3_mk_extract(ctx_, high, low, value);
  XLS_RETURN_IF_ERROR(seh.status());
  return result;
}

absl::Status IrTranslator::HandleBitSliceUpdate(BitSliceUpdate* update) {
  ScopedErrorHandler seh(ctx_);
  if (IsZeroLen(update)) {
    NoteTranslation(update, CreateZeroBitsValue());
    return seh.status();
  }
  // An empty update value leaves `to_update` unchanged.
  if (IsZeroLen(update->update_value())) {
    NoteTranslation(update, GetValue(update->to_update()));
    return seh.status();
  }
  Z3OpTranslator op_translator(ctx_);
  Z3_ast to_update = GetBitVec(update->to_update());
  // Get a mask that hits all update bits at the start == 0 position.
  XLS_ASSIGN_OR_RETURN(
      Z3_ast mask,
      TranslateLiteralValue(
          update->GetType(),
          Value(bits_ops::ZeroExtend(
              Bits::AllOnes(std::min(update->BitCountOrDie(),
                                     update->update_value()->BitCountOrDie())),
              update->BitCountOrDie()))));
  // Coerce the update_val to the same size as to_update.
  Z3_ast ext_update_value;
  int64_t to_update_bit_count = update->to_update()->BitCountOrDie();
  int64_t update_value_bit_count = update->update_value()->BitCountOrDie();
  if (to_update_bit_count == update_value_bit_count) {
    ext_update_value = GetBitVec(update->update_value());
  } else if (to_update_bit_count < update_value_bit_count) {
    XLS_ASSIGN_OR_RETURN(ext_update_value,
                         HandleBitSlice(GetBitVec(update->update_value()), 0,
                                        update->to_update()->BitCountOrDie()));
  } else {
    ext_update_value = op_translator.ZeroExt(GetBitVec(update->update_value()),
                                             update->BitCountOrDie());
  }
  // Shift mask and update value over; a zero-width start is always 0.
  Z3_ast shift_mask = mask;
  Z3_ast shift_update_value = ext_update_value;
  if (!IsZeroLen(update->start())) {
    Z3_ast start = GetBitVec(update->start());
    shift_mask = op_translator.Shll(mask, start);
    shift_update_value = op_translator.Shll(ext_update_value, start);
  }
  // Invert mask
  Z3_ast inv_mask = op_translator.Not(shift_mask);
  // Zero updated part of to_update
  Z3_ast masked_to_update = op_translator.And(inv_mask, to_update);
  Z3_ast result = op_translator.Or(shift_update_value, masked_to_update);
  NoteTranslation(update, result);
  return seh.status();
}

absl::Status IrTranslator::HandleDynamicBitSlice(
    DynamicBitSlice* dynamic_bit_slice) {
  ScopedErrorHandler seh(ctx_);
  if (dynamic_bit_slice->BitCountOrDie() == 0) {
    NoteTranslation(dynamic_bit_slice, CreateZeroBitsValue());
    return seh.status();
  }
  Z3_ast value = GetBitVec(dynamic_bit_slice->operand(0));
  int64_t value_width = dynamic_bit_slice->operand(0)->BitCountOrDie();
  int64_t start_width = dynamic_bit_slice->operand(1)->BitCountOrDie();
  if (start_width == 0) {
    // A zero-width start index is always 0, and the IR verifier guarantees
    // value_width >= dynamic_bit_slice->width().
    Z3_ast truncated_value =
        Z3_mk_extract(ctx_, dynamic_bit_slice->width() - 1, 0, value);
    NoteTranslation(dynamic_bit_slice, truncated_value);
    return seh.status();
  }
  Z3_ast start = GetBitVec(dynamic_bit_slice->operand(1));

  int64_t max_width = std::max(value_width, start_width);
  Z3_ast value_ext = Z3_mk_zero_ext(ctx_, max_width - value_width, value);
  Z3_ast start_ext = Z3_mk_zero_ext(ctx_, max_width - start_width, start);

  Value operand_width(UBits(value_width, max_width));
  BitsType max_width_type(max_width);
  XLS_ASSIGN_OR_RETURN(Z3_ast bit_width,
                       TranslateLiteralValue(&max_width_type, operand_width));

  // Indicates whether slice is completely out of bounds.
  Z3_ast out_of_bounds = Z3_mk_bvuge(ctx_, start_ext, bit_width);
  BitsType return_type(dynamic_bit_slice->width());
  XLS_ASSIGN_OR_RETURN(
      Z3_ast zeros, TranslateLiteralValue(
                        &return_type, Value(Bits(dynamic_bit_slice->width()))));
  Z3_ast shifted_value = Z3_mk_bvlshr(ctx_, value_ext, start_ext);
  Z3_ast truncated_value =
      Z3_mk_extract(ctx_, dynamic_bit_slice->width() - 1, 0, shifted_value);
  Z3_ast result = Z3_mk_ite(ctx_, out_of_bounds, zeros, truncated_value);
  NoteTranslation(dynamic_bit_slice, result);
  return seh.status();
}

absl::StatusOr<Z3_ast> IrTranslator::TranslateLiteralBits(const Bits& bits) {
  ScopedErrorHandler seh(ctx_);
  if (bits.bit_count() == 0) {
    return CreateZeroBitsValue();
  }
  std::unique_ptr<bool[]> booleans(new bool[bits.bit_count()]);
  for (int64_t i = 0; i < bits.bit_count(); ++i) {
    booleans[i] = bits.Get(i);
  }
  return seh.StatusOr(Z3_mk_bv_numeral(
      ctx_, static_cast<unsigned int>(bits.bit_count()), &booleans[0]));
}

absl::StatusOr<Z3_ast> IrTranslator::TranslateLiteralValue(Type* value_type,
                                                           const Value& value) {
  ScopedErrorHandler seh(ctx_);

  if (value.IsBits()) {
    return TranslateLiteralBits(value.bits());
  }

  // Tokens are essentially opaque empty tuples.
  if (value.IsToken()) {
    TupleType tuple_type({});
    return seh.StatusOr(CreateTuple(&tuple_type, {}));
  }

  if (value.IsArray()) {
    ArrayType* array_type = value_type->AsArrayOrDie();
    int64_t num_elements = array_type->size();
    std::vector<Z3_ast> elements;
    elements.reserve(num_elements);

    for (int i = 0; i < value.elements().size(); i++) {
      XLS_ASSIGN_OR_RETURN(Z3_ast translated,
                           TranslateLiteralValue(array_type->element_type(),
                                                 value.elements()[i]));
      elements.push_back(translated);
    }

    return seh.StatusOr(CreateArray(array_type, elements));
  }

  // Tuples!
  TupleType* tuple_type = value_type->AsTupleOrDie();
  int num_elements = tuple_type->size();
  std::vector<Z3_ast> elements;
  elements.reserve(num_elements);
  for (int i = 0; i < num_elements; i++) {
    XLS_ASSIGN_OR_RETURN(Z3_ast translated,
                         TranslateLiteralValue(tuple_type->element_type(i),
                                               value.elements()[i]));
    elements.push_back(translated);
  }

  return CreateTuple(tuple_type, elements);
}

absl::Status IrTranslator::HandleLiteral(Literal* literal) {
  ScopedErrorHandler seh(ctx_);
  XLS_ASSIGN_OR_RETURN(
      Z3_ast result,
      TranslateLiteralValue(literal->GetType(), literal->value()),
      _ << "Value " << literal << " uses: "
        << absl::StrJoin(literal->users(), ", ", [](std::string* s, Node* n) {
             absl::StrAppend(s, n->ToString());
           }));
  NoteTranslation(literal, result);
  return seh.status();
}

std::vector<Z3_ast> IrTranslator::FlattenValue(Type* type, Z3_ast value,
                                               bool little_endian) {
  Z3OpTranslator op_translator(ctx_);

  absl::StatusOr<LeafTypeTree<Z3_ast>> ltt = ToLeafTypeTree(type, value);
  CHECK_OK(ltt);
  CHECK(
      absl::c_all_of(ltt->leaf_types(), [](Type* ty) { return ty->IsBits(); }))
      << "Unsupported type. Has non-bits leaf: " << ltt->type();
  std::vector<Z3_ast> bits;
  bits.reserve(type->GetFlatBitCount());
  leaf_type_tree::ForEach(ltt->AsView(), [&](Z3_ast bv) {
    std::vector<Z3_ast> boom = op_translator.ExplodeBits(bv);
    if (little_endian) {
      std::copy(boom.crbegin(), boom.crend(), std::back_inserter(bits));
    } else {
      absl::c_copy(boom, std::back_inserter(bits));
    }
  });
  return bits;
}

Z3_ast IrTranslator::UnflattenZ3Ast(Type* type, absl::Span<const Z3_ast> flat,
                                    bool little_endian) {
  Z3OpTranslator op_translator(ctx_);
  auto it = flat.cbegin();
  absl::StatusOr<LeafTypeTree<Z3_ast>> z3_tree =
      LeafTypeTree<Z3_ast>::CreateFromFunction(
          type, [&](Type* leaf) -> absl::StatusOr<Z3_ast> {
            int64_t bit_count = leaf->AsBitsOrDie()->bit_count();
            auto start = it;
            it += bit_count;
            if (!little_endian) {
              // Need to use little-endian to match what z3 expects.
              std::vector<Z3_ast> flat_vec(start, start + bit_count);
              absl::c_reverse(flat_vec);
              return op_translator.ConcatN(flat_vec);
            }
            return op_translator.ConcatN(
                absl::MakeConstSpan(&*start, bit_count));
          });
  CHECK_OK(z3_tree);
  CHECK(absl::c_all_of(z3_tree->leaf_types(),
                       [](Type* ty) { return ty->IsBits(); }))
      << "Unsupported type. Has non-bits leaf: " << z3_tree->type();
  return FromLeafTypeTree(z3_tree->AsView()).value();
}

template <typename NodeT, typename Handler>
  requires(std::is_invocable_r_v<absl::StatusOr<Z3_ast>, Handler, Z3_ast,
                                 absl::Span<Z3_ast const>,
                                 absl::Span<int64_t const>>)
absl::Status IrTranslator::HandleSelect(NodeT* node, Handler evaluator) {
  ScopedErrorHandler seh(ctx_);
  Z3OpTranslator op_translator(ctx_);
  Z3_ast sel = GetValue(node->selector());

  int64_t case_size = node->cases().size();
  LeafTypeTree<std::vector<Z3_ast>> case_elements(
      node->GetType(), ([case_size]() -> std::vector<Z3_ast> {
        std::vector<Z3_ast> vec;
        vec.reserve(case_size);
        return vec;
      })());
  for (Node* element : node->cases()) {
    XLS_ASSIGN_OR_RETURN(LeafTypeTree<Z3_ast> ltt, ToLeafTypeTree(element));
    XLS_RETURN_IF_ERROR(
        (leaf_type_tree::UpdateFrom<std::vector<Z3_ast>, Z3_ast>(
            case_elements.AsMutableView(), ltt.AsView(),
            [&](Type*, std::vector<Z3_ast>& cases, Z3_ast nv,
                absl::Span<const int64_t>) -> absl::Status {
              cases.push_back(nv);
              return absl::OkStatus();
            })));
  }

  XLS_ASSIGN_OR_RETURN(
      (LeafTypeTree<Z3_ast> result),
      (leaf_type_tree::MapIndex<Z3_ast, std::vector<Z3_ast>>(
          case_elements.AsView(),
          [&](Type* ty, const std::vector<Z3_ast>& cases,
              absl::Span<const int64_t> index) -> absl::StatusOr<Z3_ast> {
            return evaluator(sel, cases, index);
          })));

  XLS_ASSIGN_OR_RETURN(Z3_ast ast_result, FromLeafTypeTree(result.AsView()));

  NoteTranslation(node, ast_result);
  return seh.status();
}

absl::Status IrTranslator::HandleOneHotSel(OneHotSelect* one_hot) {
  Z3OpTranslator op_translator(ctx_);
  XLS_ASSIGN_OR_RETURN(
      LeafTypeTree<Value> ltt_base_val,
      ValueToLeafTypeTree(ZeroOfType(one_hot->GetType()), one_hot->GetType()));
  return HandleSelect(
      one_hot,
      [&](Z3_ast selector, absl::Span<Z3_ast const> cases,
          absl::Span<int64_t const> idx) -> absl::StatusOr<Z3_ast> {
        const Value& base_val = ltt_base_val.Get(idx);
        XLS_ASSIGN_OR_RETURN(
            Z3_ast base, TranslateLiteralValue(one_hot->GetType(), base_val));
        if (base_val.GetFlatBitCount() == 0) {
          return base;
        }
        std::vector<Z3_ast> sel_bits =
            FlattenValue(one_hot->selector()->GetType(), selector);
        if (sel_bits.empty()) {
          return base;
        }

        Z3_ast res = base;
        for (int64_t i = 0; i < sel_bits.size(); ++i) {
          res = op_translator.Or(res,
                                 op_translator.If(sel_bits[i], cases[i], base));
        }
        return res;
      });
}

absl::StatusOr<Z3_ast> IrTranslator::BuildBalancedPrioritySel(
    Z3OpTranslator& op_translator, Z3_ast selector,
    absl::Span<const Z3_ast> cases, Z3_ast default_val) {
  // Check for empty cases before calling GetBvBitCount(selector): zero-bit
  // values are represented as empty tuple sorts in Z3 rather than bit-vectors.
  if (cases.empty()) {
    return default_val;
  }
  int64_t bit_count = op_translator.GetBvBitCount(selector);
  CHECK_EQ(bit_count, cases.size());
  if (bit_count == 1) {
    return op_translator.If(selector, cases[0], default_val);
  }

  int64_t mid = bit_count / 2;
  Z3_ast sel_left = op_translator.Extract(selector, mid - 1, 0);
  Z3_ast sel_right = op_translator.Extract(selector, bit_count - 1, mid);
  auto cases_left = cases.subspan(0, mid);
  auto cases_right = cases.subspan(mid);

  // 1. Recurse on each half
  XLS_ASSIGN_OR_RETURN(Z3_ast right_val,
                       BuildBalancedPrioritySel(op_translator, sel_right,
                                                cases_right, default_val));
  XLS_ASSIGN_OR_RETURN(Z3_ast left_val,
                       BuildBalancedPrioritySel(op_translator, sel_left,
                                                cases_left, default_val));

  // 2. Determine if any bit in the left (higher-priority) half is active.
  Z3_ast left_active = op_translator.ReduceOr(sel_left);

  // 3. Combine; the left (less significant) half of the selector has priority.
  return op_translator.If(left_active, left_val, right_val);
}

absl::Status IrTranslator::HandlePrioritySel(PrioritySelect* sel) {
  Z3OpTranslator op_translator(ctx_);
  return HandleSelect(
      sel,
      [&](Z3_ast selector, absl::Span<Z3_ast const> cases,
          absl::Span<int64_t const> idx) -> absl::StatusOr<Z3_ast> {
        XLS_ASSIGN_OR_RETURN(
            Z3_ast otherwise,
            GetLttElement(sel->GetType(), GetValue(sel->default_value()), idx));
        return BuildBalancedPrioritySel(op_translator, selector, cases,
                                        otherwise);
      });
}

absl::Status IrTranslator::HandleSel(Select* sel) {
  Z3OpTranslator op_translator(ctx_);
  return HandleSelect(
      sel,
      [&](Z3_ast selector, absl::Span<Z3_ast const> cases,
          absl::Span<int64_t const> index) -> absl::StatusOr<Z3_ast> {
        Z3_ast otherwise;
        if (sel->default_value()) {
          XLS_ASSIGN_OR_RETURN(
              otherwise, GetLttElement(sel->GetType(),
                                       GetValue(*sel->default_value()), index));
        } else {
          otherwise = cases.back();
          cases = cases.subspan(0, cases.size() - 1);
        }
        for (int64_t i = 0; i < cases.size(); ++i) {
          XLS_ASSIGN_OR_RETURN(
              Z3_ast value,
              TranslateLiteralBits(UBits(i, sel->selector()->BitCountOrDie())));
          otherwise = op_translator.If(op_translator.Eq(selector, value),
                                       cases[i], otherwise);
        }
        return otherwise;
      });
}

absl::StatusOr<Z3_ast> IrTranslator::GetLttElement(
    Type* type, Z3_ast value, absl::Span<int64_t const> index) {
  if (index.empty()) {
    return value;
  }
  if (type->IsArray()) {
    ArrayType* arr_type = type->AsArrayOrDie();
    XLS_RET_CHECK_LT(index.front(), arr_type->size());
    XLS_ASSIGN_OR_RETURN(
        Z3_ast lit_index,
        TranslateLiteralValue(arr_type->element_type(),
                              Value(UBits(index.front(), 64))));
    return GetLttElement(arr_type->element_type(),
                         GetArrayElement(arr_type, value, lit_index),
                         index.subspan(1));
  }
  XLS_RET_CHECK(type->IsTuple());
  XLS_RET_CHECK_LT(index.front(), type->AsTupleOrDie()->size());
  Z3_sort tuple_sort = Z3_get_sort(ctx_, value);
  Z3_func_decl proj_fn = Z3_get_tuple_sort_field_decl(
      ctx_, tuple_sort, static_cast<unsigned int>(index.front()));
  Z3_ast result = Z3_mk_app(ctx_, proj_fn, 1, &value);
  return GetLttElement(type->AsTupleOrDie()->element_type(index.front()),
                       result, index.subspan(1));
}
absl::StatusOr<LeafTypeTree<Z3_ast>> IrTranslator::ToLeafTypeTree(Type* type,
                                                                  Z3_ast ast) {
  return LeafTypeTree<Z3_ast>::CreateFromFunction(
      type,
      [&](Type*, absl::Span<int64_t const> index) -> absl::StatusOr<Z3_ast> {
        return GetLttElement(type, ast, index);
      });
}

absl::StatusOr<Z3_ast> IrTranslator::FromLeafTypeTree(
    LeafTypeTreeView<Z3_ast> ast) {
  Type* ty = ast.type();
  switch (ty->kind()) {
    case TypeKind::kToken:
    case TypeKind::kBits:
      // Already a leaf value.
      return ast.Get({});
    case TypeKind::kTuple: {
      std::vector<Z3_ast> elements;
      elements.reserve(ty->AsTupleOrDie()->size());
      for (int64_t i = 0; i < ty->AsTupleOrDie()->size(); ++i) {
        XLS_ASSIGN_OR_RETURN(Z3_ast elem, FromLeafTypeTree(ast.AsView({i})));
        elements.push_back(elem);
      }
      return CreateTuple(ty->AsTupleOrDie(), elements);
    }
    case TypeKind::kArray: {
      std::vector<Z3_ast> elements;
      elements.reserve(ty->AsArrayOrDie()->size());
      for (int64_t i = 0; i < ty->AsArrayOrDie()->size(); ++i) {
        XLS_ASSIGN_OR_RETURN(Z3_ast elem, FromLeafTypeTree(ast.AsView({i})));
        elements.push_back(elem);
      }
      return CreateArray(ty->AsArrayOrDie(), elements);
    }
  }
}

absl::Status IrTranslator::HandleAndReduce(BitwiseReductionOp* and_reduce) {
  if (IsZeroLen(and_reduce->operand(0))) {
    // Empty AND reduction is the identity element (vacuously 1).
    XLS_ASSIGN_OR_RETURN(Z3_ast res, TranslateLiteralBits(UBits(1, 1)));
    NoteTranslation(and_reduce, res);
    return absl::OkStatus();
  }
  return HandleUnary(and_reduce, Z3_mk_bvredand);
}

absl::Status IrTranslator::HandleOrReduce(BitwiseReductionOp* or_reduce) {
  if (IsZeroLen(or_reduce->operand(0))) {
    // Empty OR reduction is the identity element (0).
    XLS_ASSIGN_OR_RETURN(Z3_ast res, TranslateLiteralBits(UBits(0, 1)));
    NoteTranslation(or_reduce, res);
    return absl::OkStatus();
  }
  return HandleUnary(or_reduce, Z3_mk_bvredor);
}

absl::Status IrTranslator::HandleXorReduce(BitwiseReductionOp* xor_reduce) {
  ScopedErrorHandler seh(ctx_);
  int64_t width = xor_reduce->operand(0)->BitCountOrDie();

  if (width == 0) {
    // Empty XOR reduction is the identity element (0).
    XLS_ASSIGN_OR_RETURN(Z3_ast res, TranslateLiteralBits(UBits(0, 1)));
    NoteTranslation(xor_reduce, res);
    return seh.status();
  }
  Z3_ast x = GetBitVec(xor_reduce->operand(0));

  // Extract all bits.
  std::vector<Z3_ast> bits;
  bits.reserve(width);
  for (int64_t i = 0; i < width; ++i) {
    bits.push_back(Z3_mk_extract(ctx_, i, i, x));
  }

  // Build a balanced binary tree of XORs to keep the AST depth O(log width).
  // The old abstract evaluator built a linear chain of depth O(width).
  auto build_xor_tree = [this](auto& self,
                               absl::Span<const Z3_ast> span) -> Z3_ast {
    if (span.size() == 1) {
      return span[0];
    }
    int64_t mid = span.size() / 2;
    Z3_ast left = self(self, span.subspan(0, mid));
    Z3_ast right = self(self, span.subspan(mid));
    return Z3_mk_bvxor(ctx_, left, right);
  };

  Z3_ast result = build_xor_tree(build_xor_tree, absl::MakeConstSpan(bits));
  NoteTranslation(xor_reduce, result);
  return seh.status();
}

static Z3_ast DoMul(Z3_context ctx, Z3_ast lhs, Z3_ast rhs, bool is_signed,
                    int result_size) {
  Z3_ast result;
  // Do the mul at maximum width, then truncate if necessary to the result
  // width.
  if (is_signed) {
    int lhs_size = Z3_get_bv_sort_size(ctx, Z3_get_sort(ctx, lhs));
    int rhs_size = Z3_get_bv_sort_size(ctx, Z3_get_sort(ctx, rhs));

    int operation_size = std::max({result_size, lhs_size, rhs_size});

    if (lhs_size < operation_size) {
      lhs = Z3_mk_sign_ext(ctx, operation_size - lhs_size, lhs);
    }
    if (rhs_size < operation_size) {
      rhs = Z3_mk_sign_ext(ctx, operation_size - rhs_size, rhs);
    }
    result = Z3_mk_bvmul(ctx, lhs, rhs);
    if (operation_size > result_size) {
      result = Z3_mk_extract(ctx, result_size - 1, 0, result);
    }
  } else {
    result = DoUnsignedMul(ctx, lhs, rhs, result_size);
  }
  return result;
}

absl::Status IrTranslator::HandleMul(ArithOp* mul, bool is_signed) {
  // In XLS IR, multiply operands can potentially be of different widths. In Z3,
  // they can't, so we need to zero-extend (for a umul) the operands to the size
  // of the result.
  if (IsZeroLen(mul) || IsZeroLen(mul->operand(0)) ||
      IsZeroLen(mul->operand(1))) {
    XLS_ASSIGN_OR_RETURN(Z3_ast res,
                         TranslateLiteralBits(UBits(0, mul->BitCountOrDie())));
    NoteTranslation(mul, res);
    return absl::OkStatus();
  }
  Z3_ast lhs = GetValue(mul->operand(0));
  Z3_ast rhs = GetValue(mul->operand(1));
  int result_size = mul->BitCountOrDie();

  Z3_ast result = DoMul(ctx_, lhs, rhs, is_signed, result_size);
  NoteTranslation(mul, result);
  return absl::OkStatus();
}

absl::Status IrTranslator::HandleSMul(ArithOp* mul) {
  ScopedErrorHandler seh(ctx_);
  XLS_RETURN_IF_ERROR(HandleMul(mul, /*is_signed=*/true));
  return seh.status();
}

absl::Status IrTranslator::HandleUMul(ArithOp* mul) {
  ScopedErrorHandler seh(ctx_);
  XLS_RETURN_IF_ERROR(HandleMul(mul, /*is_signed=*/false));
  return seh.status();
}

// Partial product ops are unusual in that the output of the operation isn't
// fully specified. The output is a 2-tuple with the property that the elements
// of the tuple sum to the product of the inputs. The outputs can take any
// values that satisfy this property. We model this in Z3 by creating a variable
// `offset` and returning `(prod - offset, offset)`.
absl::Status IrTranslator::HandleMulp(PartialProductOp* mul, bool is_signed) {
  // Only a single value for 0-len result is possible.
  if (mul->width() == 0) {
    XLS_ASSIGN_OR_RETURN(
        Z3_ast res,
        TranslateLiteralValue(
            mul->GetType(),
            Value::TupleOwned({Value(UBits(0, 0)), Value(UBits(0, 0))})));
    NoteTranslation(mul, res);
    return absl::OkStatus();
  }
  Z3_symbol offset_symbol = GetNewSymbol();
  // In XLS IR, multiply operands can potentially be of different widths. In Z3,
  // they can't, so we need to zero-extend (for a umul) the operands to the size
  // of the result.
  if (IsZeroLen(mul->operand(0)) || IsZeroLen(mul->operand(1))) {
    Z3_sort op_sort = Z3_mk_bv_sort(ctx_, mul->width());
    Z3_ast offset = Z3_mk_const(ctx_, offset_symbol, op_sort);
    Z3_ast neg_offset = Z3_mk_bvneg(ctx_, offset);
    NoteTranslation(mul, CreateTuple(mul->GetType(), {offset, neg_offset}));
    return absl::OkStatus();
  }
  Z3_ast lhs = GetValue(mul->operand(0));
  Z3_ast rhs = GetValue(mul->operand(1));
  int result_size = mul->width();
  Z3_sort op_sort = Z3_mk_bv_sort(ctx_, result_size);

  Z3_ast result = DoMul(ctx_, lhs, rhs, /*is_signed=*/is_signed, result_size);

  Z3_ast offset = Z3_mk_const(ctx_, offset_symbol, op_sort);

  Z3_ast diff = Z3_mk_bvsub(ctx_, result, offset);
  NoteTranslation(mul, CreateTuple(mul->GetType(), {offset, diff}));
  return absl::OkStatus();
}

absl::Status IrTranslator::HandleSMulp(PartialProductOp* mul) {
  ScopedErrorHandler seh(ctx_);
  XLS_RETURN_IF_ERROR(HandleMulp(mul, /*is_signed=*/true));
  return seh.status();
}

absl::Status IrTranslator::HandleUMulp(PartialProductOp* mul) {
  ScopedErrorHandler seh(ctx_);
  XLS_RETURN_IF_ERROR(HandleMulp(mul, /*is_signed=*/false));
  return seh.status();
}

absl::Status IrTranslator::DefaultHandler(Node* node) {
  if (allow_unsupported_) {
    XLS_ASSIGN_OR_RETURN(Z3_ast fresh,
                         CreateZ3Param(node->GetType(), node->GetName()));
    NoteTranslation(node, fresh);
    VLOG(2) << "Unhandled node for conversion from XLS IR to Z3, "
               "defaulting to variable: "
            << node->ToString();
    return absl::OkStatus();
  }
  return absl::UnimplementedError(
      "Unhandled node for conversion from XLS IR to Z3: " + node->ToString());
}

absl::Status IrTranslator::HandleInvoke(Invoke* invoke) {
  CHECK_EQ(invoke->operands().size(), invoke->to_apply()->params().size());

  std::vector<Z3_ast> z3_params;
  for (const Node* param_node : invoke->operands()) {
    z3_params.push_back(GetValue(param_node));
  }

  XLS_ASSIGN_OR_RETURN(
      std::unique_ptr<IrTranslator> sub_translator,
      CreateAndTranslate(ctx(), invoke->to_apply(),
                         /*imported_params=*/z3_params, allow_unsupported_));

  Z3_ast z3_ret = sub_translator->GetValue(invoke->to_apply()->return_value());

  NoteTranslation(invoke, z3_ret);

  return absl::OkStatus();
}

Z3_ast IrTranslator::GetValue(const Node* node) {
  auto it = translations_.find(node);
  CHECK(it != translations_.end()) << "Node not translated: " << node;
  return it->second;
}

// Wrapper around the above that verifies we're accessing a non-empty Bits
// value.
Z3_ast IrTranslator::GetBitVec(Node* node) {
  Z3_ast value = GetValue(node);
  Z3_sort value_sort = Z3_get_sort(ctx_, value);
  CHECK(node->GetType()->IsBits());
  CHECK_GT(node->BitCountOrDie(), 0);
  CHECK_EQ(Z3_get_sort_kind(ctx_, value_sort), Z3_BV_SORT);
  CHECK_EQ(node->GetType()->GetFlatBitCount(),
           Z3_get_bv_sort_size(ctx_, value_sort));
  return value;
}

void IrTranslator::NoteTranslation(Node* node, Z3_ast translated) {
  if (translations_.contains(node)) {
    VLOG(2) << "Skipping translation of " << node->GetName()
            << ", as it's already been recorded "
            << "(expected if we're retranslating).";
    return;
  }
  translations_[node] = translated;
}

// Converts the predicate into a boolean assumption that can be asserted in the
// Z3 solver.
//
// Args:
//  p: predicate that the user is asserting on the subject a_node
//  a_node: the node that is the subject of the predicate
//  a: the Z3 AST value that a_node resolves to
absl::StatusOr<Z3_ast> IrTranslator::PredicateToAssertion(const Predicate& p,
                                                          Node* a_node,
                                                          Z3_ast a) {
  Z3_ast assertion = nullptr;
  Z3OpTranslator t(ctx());

  auto validate_bv_sort = [&]() -> absl::Status {
    if (GetValueKind(a) != Z3_BV_SORT) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Cannot evaluate predicate %s vs non-bit-vector Z3 "
                          "value for %s with Z3 sort: %s",
                          p.ToString(), a_node->ToString(), t.GetSortName(a)));
    }
    return absl::OkStatus();
  };

  VLOG(3) << "predicate: " << p.ToString()
          << " Z3_ast sort kind: " << t.GetSortName(a);
  switch (p.kind()) {
    case PredicateKind::kEqualToZero: {
      XLS_RETURN_IF_ERROR(validate_bv_sort());
      ScopedErrorHandler seh(ctx());
      assertion = t.EqZeroBool(a);
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kNotEqualToZero: {
      XLS_RETURN_IF_ERROR(validate_bv_sort());
      ScopedErrorHandler seh(ctx());
      assertion = t.NeZeroBool(a);
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kEqualToNode: {
      ScopedErrorHandler seh(ctx());
      // Tokens always compare equal.
      if (p.node()->GetType()->IsToken() && a_node->GetType()->IsToken()) {
        XLS_RET_CHECK_EQ(t.GetSortName(a), "()");
        assertion = t.True();
        break;
      }

      XLS_RETURN_IF_ERROR(validate_bv_sort());

      // Validate that the node to compare is also bit-vector valued.
      Z3_ast value = GetTranslation(p.node());
      if (GetValueKind(value) != Z3_BV_SORT) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Cannot compare to non-bits-valued node: %s sort: %s",
            p.node()->ToString(), t.GetSortName(value)));
      }
      Z3_ast b = value;
      assertion = t.EqBool(a, b);
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kEqualToValue: {
      if (!ValueConformsToType(p.ir_value(), a_node->GetType())) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Value %s does not conform to type %s of node %s",
                            p.ir_value().ToString(),
                            a_node->GetType()->ToString(), a_node->ToString()));
      }
      ScopedErrorHandler seh(ctx());
      XLS_ASSIGN_OR_RETURN(
          Z3_ast b, TranslateLiteralValue(a_node->GetType(), p.ir_value()));
      XLS_ASSIGN_OR_RETURN(Z3_ast ne,
                           ComputeNe(ctx_, a, b, a_node->GetType(), t));
      assertion = t.EqZeroBool(ne);
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kExclusiveWithNode: {
      XLS_RETURN_IF_ERROR(validate_bv_sort());
      ScopedErrorHandler seh(ctx());

      // Validate that the node to compare is also bit-vector valued.
      Z3_ast b = GetTranslation(p.node());
      if (GetValueKind(b) != Z3_BV_SORT) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Cannot compare to non-bits-valued node: %s sort: %s",
            p.node()->ToString(), t.GetSortName(b)));
      }

      // Assert that `a` and `b` are not zero at the same time.
      assertion = t.NotBool(t.AndBool(t.NeZeroBool(a), t.NeZeroBool(b)));
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kUnsignedGreaterOrEqual: {
      XLS_RETURN_IF_ERROR(validate_bv_sort());
      ScopedErrorHandler seh(ctx());
      XLS_ASSIGN_OR_RETURN(Z3_ast b, TranslateLiteralBits(p.value()));
      assertion = t.NeZeroBool(t.UGe(a, b));
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kUnsignedLessOrEqual: {
      XLS_RETURN_IF_ERROR(validate_bv_sort());
      ScopedErrorHandler seh(ctx());
      XLS_ASSIGN_OR_RETURN(Z3_ast b, TranslateLiteralBits(p.value()));
      assertion = t.NeZeroBool(t.ULe(a, b));
      XLS_RETURN_IF_ERROR(seh.status());
      break;
    }
    case PredicateKind::kCompatibleWithTernary: {
      XLS_RET_CHECK_EQ(p.ternaries().type(), a_node->GetType());
      XLS_ASSIGN_OR_RETURN(LeafTypeTree<Z3_ast> leaves, ToLeafTypeTree(a_node));
      ScopedErrorHandler seh(ctx());
      assertion = t.True();
      XLS_RETURN_IF_ERROR(leaf_type_tree::ForEachIndex(
          p.ternaries().AsView(),
          [&](Type*, TernarySpan ternary,
              absl::Span<const int64_t> index) -> absl::Status {
            if (!ternary_ops::AllUnknown(ternary)) {
              XLS_ASSIGN_OR_RETURN(
                  Z3_ast constraint,
                  TernaryToZ3Constraint(ctx_, leaves.Get(index), ternary));
              assertion = t.AndBool(assertion, constraint);
              XLS_RETURN_IF_ERROR(seh.status());
            }
            return absl::OkStatus();
          }));
      break;
    }
    case PredicateKind::kCompatibleWithIntervalSet: {
      XLS_RET_CHECK_EQ(p.intervals().type(), a_node->GetType());
      XLS_ASSIGN_OR_RETURN(LeafTypeTree<Z3_ast> leaves, ToLeafTypeTree(a_node));
      ScopedErrorHandler seh(ctx());
      assertion = t.True();
      XLS_RETURN_IF_ERROR(leaf_type_tree::ForEachIndex(
          p.intervals().AsView(),
          [&](Type*, const IntervalSet& range,
              absl::Span<const int64_t> index) -> absl::Status {
            if (!range.IsMaximal()) {
              XLS_ASSIGN_OR_RETURN(
                  Z3_ast constraint,
                  IntervalSetToZ3Constraint(ctx_, leaves.Get(index), range));
              assertion = t.AndBool(assertion, constraint);
              XLS_RETURN_IF_ERROR(seh.status());
            }
            return absl::OkStatus();
          }));
      break;
    }
    default:
      return absl::UnimplementedError("Unhandled predicate.");
  }

  XLS_RET_CHECK(assertion != nullptr) << p.ToString();
  XLS_RET_CHECK_EQ(t.GetSortKind(assertion), Z3_BOOL_SORT);

  return assertion;
}

absl::StatusOr<Z3_ast> IrTranslator::PredicateToNegatedObjective(
    const Predicate& p, Node* a_node, Z3_ast a) {
  XLS_ASSIGN_OR_RETURN(Z3_ast objective, PredicateToAssertion(p, a_node, a));
  Z3OpTranslator t(ctx());
  ScopedErrorHandler seh(ctx());
  objective = t.NotBool(objective);
  XLS_RETURN_IF_ERROR(seh.status());
  return objective;
}

absl::StatusOr<ProverResult> IrTranslator::TryProveCombination(
    absl::Span<const PredicateOfNode> terms,
    PredicateCombination predicate_combination,
    absl::Span<const PredicateOfNode> assumptions) {
  Z3_context ctx = this->ctx();
  Z3OpTranslator t(ctx);
  std::optional<Z3_ast> objective;

  for (const PredicateOfNode& term : terms) {
    Z3_ast value = GetTranslation(term.subject);
    XLS_RET_CHECK(value != nullptr);

    // Translate the predicate to a term we can throw into the conjunction.
    XLS_ASSIGN_OR_RETURN(
        Z3_ast objective_term,
        PredicateToNegatedObjective(term.p, term.subject, value));
    XLS_RET_CHECK(objective_term != nullptr);

    if (objective.has_value()) {
      XLS_RET_CHECK(objective.value() != nullptr);
      switch (predicate_combination) {
        case PredicateCombination::kConjunction:
          objective = t.OrBool(objective.value(), objective_term);
          break;
        case PredicateCombination::kDisjunction:
          objective = t.AndBool(objective.value(), objective_term);
          break;
      }
      XLS_RET_CHECK(objective != nullptr);
    } else {
      objective = objective_term;
    }
  }

  CHECK(objective.has_value());
  CHECK(objective.value() != nullptr);

  VLOG(1) << "objective:\n" << Z3_ast_to_string(ctx, objective.value());
  Z3_solver solver = solvers::z3::CreateSolver(ctx, num_threads_);
  auto cleanup = absl::Cleanup([&] { Z3_solver_dec_ref(ctx, solver); });

  ScopedSolverParams solver_params(ctx, solver, timeout(), rlimit());

  // Assert all assumptions.
  for (const PredicateOfNode& assumption : assumptions) {
    Z3_ast value = GetTranslation(assumption.subject);
    XLS_RET_CHECK(value != nullptr);
    XLS_ASSIGN_OR_RETURN(
        Z3_ast assumption_term,
        PredicateToAssertion(assumption.p, assumption.subject, value));
    XLS_RET_CHECK(assumption_term != nullptr);
    Z3_solver_assert(ctx, solver, assumption_term);
  }

  Z3_solver_assert(ctx, solver, objective.value());
  Z3_lbool satisfiable = Z3_solver_check(ctx, solver);

  if (VLOG_IS_ON(1)) {
    Z3_stats solver_stats = Z3_solver_get_statistics(ctx, solver);
    Z3_stats_inc_ref(ctx, solver_stats);
    VLOG(1) << "Solver stats: " << Z3_stats_to_string(ctx, solver_stats);
    Z3_stats_dec_ref(ctx, solver_stats);
  }

  VLOG(1) << solvers::z3::SolverResultToString(ctx, solver, satisfiable);
  switch (satisfiable) {
    case Z3_L_FALSE:
      // Unsatisfiable; no value contradicts the claim, so the result is true.
      return ProvenTrue();
    case Z3_L_TRUE: {
      // Satisfiable; found a value that contradicts the claim.
      absl::StatusOr<absl::flat_hash_map<Node*, Value>> counterexample =
          absl::flat_hash_map<Node*, Value>();
      auto model = Z3_solver_get_model(ctx, solver);
      for (Node* node : xls_function()->nodes()) {
        if (!node->OpIn({Op::kParam, Op::kRegisterRead, Op::kStateRead,
                         Op::kReceive, Op::kInputPort,
                         Op::kInstantiationInput})) {
          continue;
        }

        absl::StatusOr<Value> value =
            NodeValue(ctx, model, GetTranslation(node), node->GetType());
        if (value.ok()) {
          counterexample->emplace(node, *std::move(value));
        } else {
          counterexample = std::move(value).status();
          break;
        }
      }
      return ProvenFalse{
          .counterexample = std::move(counterexample),
          .message =
              solvers::z3::SolverResultToString(ctx, solver, satisfiable),
      };
    }
    case Z3_L_UNDEF:
      // No result; timeout.
      return absl::DeadlineExceededError("Z3 solver timed out");
  }

  return absl::InternalError(absl::StrCat("Invalid Z3 result: ", satisfiable));
}

absl::StatusOr<ProverResult> TryProveConjunction(
    FunctionBase* f, absl::Span<const PredicateOfNode> terms,
    absl::Duration timeout, bool allow_unsupported,
    absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<IrTranslator> translator,
                       IrTranslator::CreateAndTranslate(f, allow_unsupported));
  translator->SetTimeout(timeout);
  return translator->TryProveCombination(
      terms, PredicateCombination::kConjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveConjunction(
    FunctionBase* f, absl::Span<const PredicateOfNode> terms, int64_t rlimit,
    bool allow_unsupported, absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<IrTranslator> translator,
                       IrTranslator::CreateAndTranslate(f, allow_unsupported));
  translator->SetRlimit(rlimit);
  return translator->TryProveCombination(
      terms, PredicateCombination::kConjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveConjunctionWithTranslator(
    IrTranslator* translator, absl::Span<const PredicateOfNode> terms,
    absl::Duration timeout, absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  std::optional<absl::Duration> old_timeout = translator->timeout();
  absl::Cleanup cleanup = [translator, old_timeout] {
    translator->SetTimeout(old_timeout);
  };
  translator->SetTimeout(timeout);
  return translator->TryProveCombination(
      terms, PredicateCombination::kConjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveConjunctionWithTranslator(
    IrTranslator* translator, absl::Span<const PredicateOfNode> terms,
    int64_t rlimit, absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  std::optional<int64_t> old_rlimit = translator->rlimit();
  absl::Cleanup cleanup = [translator, old_rlimit] {
    translator->SetRlimit(old_rlimit);
  };
  translator->SetRlimit(rlimit);
  return translator->TryProveCombination(
      terms, PredicateCombination::kConjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveDisjunction(
    FunctionBase* f, absl::Span<const PredicateOfNode> terms,
    absl::Duration timeout, bool allow_unsupported,
    absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<IrTranslator> translator,
                       IrTranslator::CreateAndTranslate(f, allow_unsupported));
  translator->SetTimeout(timeout);
  return translator->TryProveCombination(
      terms, PredicateCombination::kDisjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveDisjunction(
    FunctionBase* f, absl::Span<const PredicateOfNode> terms, int64_t rlimit,
    bool allow_unsupported, absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<IrTranslator> translator,
                       IrTranslator::CreateAndTranslate(f, allow_unsupported));
  translator->SetRlimit(rlimit);
  return translator->TryProveCombination(
      terms, PredicateCombination::kDisjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveDisjunctionWithTranslator(
    IrTranslator* translator, absl::Span<const PredicateOfNode> terms,
    absl::Duration timeout, absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  std::optional<absl::Duration> old_timeout = translator->timeout();
  absl::Cleanup cleanup = [translator, old_timeout] {
    translator->SetTimeout(old_timeout);
  };
  translator->SetTimeout(timeout);
  return translator->TryProveCombination(
      terms, PredicateCombination::kDisjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProveDisjunctionWithTranslator(
    IrTranslator* translator, absl::Span<const PredicateOfNode> terms,
    int64_t rlimit, absl::Span<const PredicateOfNode> assumptions) {
  XLS_RET_CHECK(!terms.empty());
  std::optional<int64_t> old_rlimit = translator->rlimit();
  absl::Cleanup cleanup = [translator, old_rlimit] {
    translator->SetRlimit(old_rlimit);
  };
  translator->SetRlimit(rlimit);
  return translator->TryProveCombination(
      terms, PredicateCombination::kDisjunction, assumptions);
}

absl::StatusOr<ProverResult> TryProve(
    FunctionBase* f, Node* subject, Predicate p, absl::Duration timeout,
    bool allow_unsupported, absl::Span<const PredicateOfNode> assumptions) {
  PredicateOfNode term = {.subject = subject, .p = std::move(p)};
  return TryProveConjunction(f, absl::MakeConstSpan(&term, 1), timeout,
                             allow_unsupported, assumptions);
}

absl::StatusOr<ProverResult> TryProve(
    FunctionBase* f, Node* subject, Predicate p, int64_t rlimit,
    bool allow_unsupported, absl::Span<const PredicateOfNode> assumptions) {
  PredicateOfNode term = {.subject = subject, .p = std::move(p)};
  return TryProveConjunction(f, absl::MakeConstSpan(&term, 1), rlimit,
                             allow_unsupported, assumptions);
}

absl::StatusOr<ProverResult> TryProveWithTranslator(
    IrTranslator* translator, Node* subject, Predicate p,
    absl::Duration timeout, absl::Span<const PredicateOfNode> assumptions) {
  PredicateOfNode term = {.subject = subject, .p = std::move(p)};

  std::optional<absl::Duration> old_timeout = translator->timeout();
  absl::Cleanup cleanup = [translator, old_timeout] {
    translator->SetTimeout(old_timeout);
  };
  translator->SetTimeout(timeout);

  return translator->TryProveCombination(absl::MakeConstSpan(&term, 1),
                                         PredicateCombination::kConjunction,
                                         assumptions);
}

absl::StatusOr<ProverResult> TryProveWithTranslator(
    IrTranslator* translator, Node* subject, Predicate p, int64_t rlimit,
    absl::Span<const PredicateOfNode> assumptions) {
  PredicateOfNode term = {.subject = subject, .p = std::move(p)};

  std::optional<int64_t> old_rlimit = translator->rlimit();
  absl::Cleanup cleanup = [translator, old_rlimit] {
    translator->SetRlimit(old_rlimit);
  };
  translator->SetRlimit(rlimit);

  return translator->TryProveCombination(absl::MakeConstSpan(&term, 1),
                                         PredicateCombination::kConjunction,
                                         assumptions);
}

absl::StatusOr<std::string> EmitFunctionAsSmtLib(Function* function) {
  XLS_RET_CHECK(function != nullptr);
  XLS_ASSIGN_OR_RETURN(auto translator,
                       IrTranslator::CreateAndTranslate(function));
  Z3_context ctx = translator->ctx();
  Z3_set_ast_print_mode(ctx, Z3_PRINT_SMTLIB2_COMPLIANT);

  // Collect Z3 constants corresponding to parameters in declaration order.
  std::vector<Z3_app> bound_params;
  bound_params.reserve(function->params().size());
  for (Param* p : function->params()) {
    Z3_ast v_ast = translator->GetTranslation(p);
    bound_params.push_back(reinterpret_cast<Z3_app>(v_ast));
  }

  Z3_ast body_ast = translator->GetReturnNode();

  // Build lambda expression binding the parameters.
  Z3_ast lambda_ast = Z3_mk_lambda_const(ctx, bound_params.size(),
                                         bound_params.data(), body_ast);

  // To emit a self-contained SMT-LIB2 translation, we use Z3_solver_to_string,
  // which will include necessary definitions.
  Z3_solver solver = solvers::z3::CreateSolver(ctx, /*num_threads=*/1);
  auto cleanup = absl::Cleanup([&] { Z3_solver_dec_ref(ctx, solver); });
  Z3_symbol fn_name =
      Z3_mk_string_symbol(ctx, std::string(function->name()).c_str());
  Z3_ast fn_const = Z3_mk_const(ctx, fn_name, Z3_get_sort(ctx, lambda_ast));
  Z3_solver_assert(ctx, solver, Z3_mk_eq(ctx, fn_const, lambda_ast));

  // Z3_solver_to_string returns a pointer to memory owned by the Z3 context.
  // It remains valid until any further Z3 pretty-printing call or until the
  // context is destroyed.  We immediately copy it into a std::string, so the
  // helper has no lifetime/ownership complications and does not leak.
  const char* smt_cstr = Z3_solver_to_string(ctx, solver);
  return std::string(smt_cstr);
}

void Z3SolverInstance::SetLimit(const SolverLimit& limit) {
  if (limit.timeout.has_value()) {
    translator_->SetTimeout(*limit.timeout);
  } else {
    translator_->SetTimeout(std::nullopt);
  }
  if (limit.deterministic_limit.has_value()) {
    translator_->SetRlimit(*limit.deterministic_limit);
  } else {
    translator_->SetRlimit(std::nullopt);
  }
}

absl::StatusOr<ProverResult> Z3SolverInstance::TryProve(
    Node* subject, const Predicate& p,
    absl::Span<const PredicateOfNode> assumptions) {
  if (translator_->timeout().has_value()) {
    return TryProveWithTranslator(translator_.get(), subject, p,
                                  *translator_->timeout(), assumptions);
  }
  if (translator_->rlimit().has_value()) {
    return TryProveWithTranslator(translator_.get(), subject, p,
                                  *translator_->rlimit(), assumptions);
  }
  return TryProveWithTranslator(translator_.get(), subject, p,
                                absl::InfiniteDuration(), assumptions);
}

absl::StatusOr<ProverResult> Z3SolverInstance::TryProveCombination(
    absl::Span<const PredicateOfNode> terms, PredicateCombination combination,
    absl::Span<const PredicateOfNode> assumptions) {
  if (translator_->timeout().has_value()) {
    return combination == PredicateCombination::kConjunction
               ? TryProveConjunctionWithTranslator(translator_.get(), terms,
                                                   *translator_->timeout(),
                                                   assumptions)
               : TryProveDisjunctionWithTranslator(translator_.get(), terms,
                                                   *translator_->timeout(),
                                                   assumptions);
  }
  if (translator_->rlimit().has_value()) {
    return combination == PredicateCombination::kConjunction
               ? TryProveConjunctionWithTranslator(translator_.get(), terms,
                                                   *translator_->rlimit(),
                                                   assumptions)
               : TryProveDisjunctionWithTranslator(translator_.get(), terms,
                                                   *translator_->rlimit(),
                                                   assumptions);
  }
  return combination == PredicateCombination::kConjunction
             ? TryProveConjunctionWithTranslator(translator_.get(), terms,
                                                 absl::InfiniteDuration(),
                                                 assumptions)
             : TryProveDisjunctionWithTranslator(translator_.get(), terms,
                                                 absl::InfiniteDuration(),
                                                 assumptions);
}

absl::StatusOr<std::unique_ptr<xls::solvers::SolverInstance>>
Z3Solver::CreateSolverInstance(FunctionBase* f, bool allow_unsupported) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<IrTranslator> translator,
                       IrTranslator::CreateAndTranslate(f, allow_unsupported));
  return std::make_unique<Z3SolverInstance>(std::move(translator));
}

absl::StatusOr<ProverResult> Z3Solver::TryProve(
    FunctionBase* f, Node* subject, const Predicate& p,
    const SolverLimit& limit, bool allow_unsupported,
    absl::Span<const PredicateOfNode> assumptions) {
  XLS_ASSIGN_OR_RETURN(auto instance,
                       CreateSolverInstance(f, allow_unsupported));
  instance->SetLimit(limit);
  return instance->TryProve(subject, p, assumptions);
}

absl::StatusOr<ProverResult> Z3Solver::TryProveCombination(
    FunctionBase* f, absl::Span<const PredicateOfNode> terms,
    PredicateCombination combination, const SolverLimit& limit,
    bool allow_unsupported, absl::Span<const PredicateOfNode> assumptions) {
  XLS_ASSIGN_OR_RETURN(auto instance,
                       CreateSolverInstance(f, allow_unsupported));
  instance->SetLimit(limit);
  return instance->TryProveCombination(terms, combination, assumptions);
}

// Static registration block
static bool RegisterZ3Solver() {
  xls::solvers::SolverFactoryRegistry::Get().Register(
      xls::solvers::SolverKind::kZ3,
      []() -> absl::StatusOr<std::unique_ptr<xls::solvers::Solver>> {
        return std::make_unique<Z3Solver>();
      });
  return true;
}
static bool z3_solver_registered = RegisterZ3Solver();

}  // namespace z3
}  // namespace solvers
}  // namespace xls
