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

#include "xls/public/c_api_ir_analysis.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "xls/common/status/status_macros.h"
#include "xls/data_structures/leaf_type_tree.h"
#include "xls/ir/bits.h"
#include "xls/ir/interval.h"
#include "xls/ir/interval_set.h"
#include "xls/ir/node.h"
#include "xls/ir/package.h"
#include "xls/ir/ternary.h"
#include "xls/ir/type.h"
#include "xls/passes/bdd_query_engine.h"
#include "xls/passes/bit_count_query_engine.h"
#include "xls/passes/context_sensitive_range_query_engine.h"
#include "xls/passes/partial_info_query_engine.h"
#include "xls/passes/proc_state_range_query_engine.h"
#include "xls/passes/query_engine.h"
#include "xls/passes/union_query_engine.h"
#include "xls/public/c_api_impl_helpers.h"

namespace xls {
namespace {

absl::Status EnsureTopIsSet(Package* package) {
  if (package->GetTop().has_value()) {
    return absl::OkStatus();
  }
  return absl::InvalidArgumentError(absl::StrFormat(
      "Package %s needs a top function/proc/block.", package->name()));
}

absl::StatusOr<FunctionBase*> GetTopFunctionBase(Package* package) {
  XLS_RETURN_IF_ERROR(EnsureTopIsSet(package));
  return package->GetTop().value();
}

absl::StatusOr<Node*> GetBitsNodeById(
    const absl::flat_hash_map<int64_t, Node*>& id_to_node, int64_t node_id) {
  auto it = id_to_node.find(node_id);
  if (it == id_to_node.end()) {
    return absl::NotFoundError(
        absl::StrFormat("Node id not found in analysis: %d", node_id));
  }
  Node* node = it->second;
  if (!node->GetType()->IsBits()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Node id %d is not bits-typed (type: %s); interval tree required.",
        node_id, node->GetType()->ToString()));
  }
  return node;
}

// The binary query C APIs expose QueryEngine's `TreeBitLocation` predicates
// through node ids plus bit indices.
absl::StatusOr<TreeBitLocation> GetTreeBitLocationByNodeIdAndBitIndex(
    const absl::flat_hash_map<int64_t, Node*>& id_to_node, int64_t node_id,
    int64_t bit_index) {
  XLS_ASSIGN_OR_RETURN(Node * node, GetBitsNodeById(id_to_node, node_id));
  if (bit_index < 0 || bit_index >= node->BitCountOrDie()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Node id %d has width %d; bit index %d is out of range.", node_id,
        node->BitCountOrDie(), bit_index));
  }
  return TreeBitLocation(node, bit_index);
}

absl::StatusOr<std::pair<Bits, Bits>> KnownBitsMaskAndValue(
    const QueryEngine& qe, Node* node) {
  CHECK(node->GetType()->IsBits());
  int64_t bit_count = node->BitCountOrDie();
  Bits mask(bit_count);
  Bits value(bit_count);

  if (!qe.IsTracked(node)) {
    return std::make_pair(std::move(mask), std::move(value));
  }

  std::optional<SharedLeafTypeTree<TernaryVector>> ternary_tree =
      qe.GetTernary(node);
  if (!ternary_tree.has_value()) {
    return std::make_pair(std::move(mask), std::move(value));
  }

  const TernaryVector& tvec = ternary_tree->Get({});
  CHECK_EQ(tvec.size(), bit_count);
  for (int64_t i = 0; i < bit_count; ++i) {
    switch (tvec[i]) {
      case TernaryValue::kKnownZero:
        mask.SetRange(i, i + 1, /*value=*/true);
        break;
      case TernaryValue::kKnownOne:
        mask.SetRange(i, i + 1, /*value=*/true);
        value.SetRange(i, i + 1, /*value=*/true);
        break;
      case TernaryValue::kUnknown:
        break;
    }
  }

  return std::make_pair(std::move(mask), std::move(value));
}

absl::StatusOr<xls::UnionQueryEngine> MakeQueryEngine(
    xls_ir_analysis_level level) {
  switch (level) {
    case xls_ir_analysis_level_fast:
      return xls::UnionQueryEngine::Of(
          xls::BddQueryEngine(xls::BddQueryEngine::kDefaultComplexityLimit),
          xls::PartialInfoQueryEngine(), xls::ProcStateRangeQueryEngine(),
          xls::BitCountQueryEngine());
    case xls_ir_analysis_level_range_with_context:
      return xls::UnionQueryEngine::Of(
          xls::BddQueryEngine(xls::BddQueryEngine::kDefaultComplexityLimit),
          xls::PartialInfoQueryEngine(), xls::ProcStateRangeQueryEngine(),
          xls::BitCountQueryEngine(), xls::ContextSensitiveRangeQueryEngine());
    default:
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid xls_ir_analysis_level value: %d", level));
  }
}

}  // namespace
}  // namespace xls

// The public C API uses "opaque" struct pointers but the concrete storage
// lives in C++ objects. These definitions are intentionally in the .cc file.
struct xls_ir_analysis {
  xls::Package* package = nullptr;
  xls::FunctionBase* top = nullptr;

  xls::UnionQueryEngine query_engine;
  absl::flat_hash_map<int64_t, xls::Node*> id_to_node;
};

struct xls_interval_set {
  explicit xls_interval_set(xls::IntervalSet s) : set(std::move(s)) {}
  xls::IntervalSet set;
};

extern "C" {

bool xls_ir_analysis_create_from_package(struct xls_package* p,
                                         char** error_out,
                                         struct xls_ir_analysis** out) {
  return xls_ir_analysis_create_from_package_with_options(
      p, /*options=*/nullptr, error_out, out);
}

bool xls_ir_analysis_create_from_package_with_options(
    struct xls_package* p, const struct xls_ir_analysis_options* options,
    char** error_out, struct xls_ir_analysis** out) {
  CHECK_NE(p, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(out, nullptr);

  auto* analysis = new xls_ir_analysis;
  analysis->package = reinterpret_cast<xls::Package*>(p);

  absl::StatusOr<xls::FunctionBase*> top_status =
      xls::GetTopFunctionBase(analysis->package);
  if (!top_status.ok()) {
    delete analysis;
    *out = nullptr;
    *error_out = xls::ToOwnedCString(top_status.status().ToString());
    return false;
  }
  analysis->top = top_status.value();

  xls_ir_analysis_level level = xls_ir_analysis_level_fast;
  if (options != nullptr) {
    level = options->level;
  }
  absl::StatusOr<xls::UnionQueryEngine> query_engine =
      xls::MakeQueryEngine(level);
  if (!query_engine.ok()) {
    delete analysis;
    *out = nullptr;
    *error_out = xls::ToOwnedCString(query_engine.status().ToString());
    return false;
  }
  analysis->query_engine = std::move(query_engine).value();

  if (absl::Status st = analysis->query_engine.Populate(analysis->top).status();
      !st.ok()) {
    delete analysis;
    *out = nullptr;
    *error_out = xls::ToOwnedCString(st.ToString());
    return false;
  }

  for (xls::Node* node : analysis->top->nodes()) {
    analysis->id_to_node[node->id()] = node;
  }

  *out = analysis;
  *error_out = nullptr;
  return true;
}

void xls_ir_analysis_free(struct xls_ir_analysis* a) { delete a; }

bool xls_ir_analysis_get_known_bits_for_node_id(
    const struct xls_ir_analysis* a, int64_t node_id, char** error_out,
    struct xls_bits** known_mask_out, struct xls_bits** known_value_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(known_mask_out, nullptr);
  CHECK_NE(known_value_out, nullptr);

  absl::StatusOr<xls::Node*> node =
      xls::GetBitsNodeById(a->id_to_node, node_id);
  if (!node.ok()) {
    *known_mask_out = nullptr;
    *known_value_out = nullptr;
    *error_out = xls::ToOwnedCString(node.status().ToString());
    return false;
  }

  absl::StatusOr<std::pair<xls::Bits, xls::Bits>> mask_value =
      xls::KnownBitsMaskAndValue(a->query_engine, node.value());
  if (!mask_value.ok()) {
    *known_mask_out = nullptr;
    *known_value_out = nullptr;
    *error_out = xls::ToOwnedCString(mask_value.status().ToString());
    return false;
  }

  *known_mask_out =
      reinterpret_cast<xls_bits*>(new xls::Bits(std::move(mask_value->first)));
  *known_value_out =
      reinterpret_cast<xls_bits*>(new xls::Bits(std::move(mask_value->second)));
  *error_out = nullptr;
  return true;
}

bool xls_ir_analysis_get_intervals_for_node_id(
    const struct xls_ir_analysis* a, int64_t node_id, char** error_out,
    struct xls_interval_set** intervals_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(intervals_out, nullptr);

  absl::StatusOr<xls::Node*> node =
      xls::GetBitsNodeById(a->id_to_node, node_id);
  if (!node.ok()) {
    *intervals_out = nullptr;
    *error_out = xls::ToOwnedCString(node.status().ToString());
    return false;
  }

  xls::IntervalSet intervals =
      a->query_engine.GetIntervals(node.value()).Get({});
  intervals.Normalize();
  *intervals_out = new xls_interval_set(std::move(intervals));
  *error_out = nullptr;
  return true;
}

bool xls_ir_analysis_at_most_one_bit_true(const struct xls_ir_analysis* a,
                                          int64_t node_id, char** error_out,
                                          bool* result_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(result_out, nullptr);

  absl::StatusOr<xls::Node*> node =
      xls::GetBitsNodeById(a->id_to_node, node_id);
  if (!node.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(node.status().ToString());
    return false;
  }

  *result_out = a->query_engine.AtMostOneBitTrue(node.value());
  *error_out = nullptr;
  return true;
}

bool xls_ir_analysis_at_least_one_bit_true(const struct xls_ir_analysis* a,
                                           int64_t node_id, char** error_out,
                                           bool* result_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(result_out, nullptr);

  absl::StatusOr<xls::Node*> node =
      xls::GetBitsNodeById(a->id_to_node, node_id);
  if (!node.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(node.status().ToString());
    return false;
  }

  *result_out = a->query_engine.AtLeastOneBitTrue(node.value());
  *error_out = nullptr;
  return true;
}

bool xls_ir_analysis_exactly_one_bit_true(const struct xls_ir_analysis* a,
                                          int64_t node_id, char** error_out,
                                          bool* result_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(result_out, nullptr);

  absl::StatusOr<xls::Node*> node =
      xls::GetBitsNodeById(a->id_to_node, node_id);
  if (!node.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(node.status().ToString());
    return false;
  }

  *result_out = a->query_engine.ExactlyOneBitTrue(node.value());
  *error_out = nullptr;
  return true;
}

bool xls_ir_analysis_known_not_equals(const struct xls_ir_analysis* a,
                                      int64_t lhs_node_id,
                                      int64_t lhs_bit_index,
                                      int64_t rhs_node_id,
                                      int64_t rhs_bit_index, char** error_out,
                                      bool* result_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(result_out, nullptr);

  absl::StatusOr<xls::TreeBitLocation> lhs =
      xls::GetTreeBitLocationByNodeIdAndBitIndex(a->id_to_node, lhs_node_id,
                                                 lhs_bit_index);
  if (!lhs.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(lhs.status().ToString());
    return false;
  }
  absl::StatusOr<xls::TreeBitLocation> rhs =
      xls::GetTreeBitLocationByNodeIdAndBitIndex(a->id_to_node, rhs_node_id,
                                                 rhs_bit_index);
  if (!rhs.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(rhs.status().ToString());
    return false;
  }

  *result_out = a->query_engine.KnownNotEquals(lhs.value(), rhs.value());
  *error_out = nullptr;
  return true;
}

bool xls_ir_analysis_implies(const struct xls_ir_analysis* a,
                             int64_t lhs_node_id, int64_t lhs_bit_index,
                             int64_t rhs_node_id, int64_t rhs_bit_index,
                             char** error_out, bool* result_out) {
  CHECK_NE(a, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(result_out, nullptr);

  absl::StatusOr<xls::TreeBitLocation> lhs =
      xls::GetTreeBitLocationByNodeIdAndBitIndex(a->id_to_node, lhs_node_id,
                                                 lhs_bit_index);
  if (!lhs.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(lhs.status().ToString());
    return false;
  }
  absl::StatusOr<xls::TreeBitLocation> rhs =
      xls::GetTreeBitLocationByNodeIdAndBitIndex(a->id_to_node, rhs_node_id,
                                                 rhs_bit_index);
  if (!rhs.ok()) {
    *result_out = false;
    *error_out = xls::ToOwnedCString(rhs.status().ToString());
    return false;
  }

  *result_out = a->query_engine.Implies(lhs.value(), rhs.value());
  *error_out = nullptr;
  return true;
}

int64_t xls_interval_set_get_interval_count(const struct xls_interval_set* s) {
  CHECK_NE(s, nullptr);
  return s->set.NumberOfIntervals();
}

bool xls_interval_set_get_interval_bounds(const struct xls_interval_set* s,
                                          int64_t i, char** error_out,
                                          struct xls_bits** lo_out,
                                          struct xls_bits** hi_out) {
  CHECK_NE(s, nullptr);
  CHECK_NE(error_out, nullptr);
  CHECK_NE(lo_out, nullptr);
  CHECK_NE(hi_out, nullptr);

  if (i < 0 || i >= s->set.NumberOfIntervals()) {
    *lo_out = nullptr;
    *hi_out = nullptr;
    *error_out = xls::ToOwnedCString(
        absl::InvalidArgumentError(
            absl::StrFormat("Interval index out of range: %d", i))
            .ToString());
    return false;
  }

  const xls::Interval& interval = s->set.Intervals()[i];
  *lo_out = reinterpret_cast<xls_bits*>(new xls::Bits(interval.LowerBound()));
  *hi_out = reinterpret_cast<xls_bits*>(new xls::Bits(interval.UpperBound()));
  *error_out = nullptr;
  return true;
}

void xls_interval_set_free(struct xls_interval_set* s) { delete s; }

}  // extern "C"
