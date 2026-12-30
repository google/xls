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

#ifndef XLS_IR_IR_RESOURCE_LIMITS_H_
#define XLS_IR_IR_RESOURCE_LIMITS_H_

#include <cstdint>
#include <optional>

namespace xls {

// Optional per-type structural resource limits for XLS IR (and matching nested
// literal values). Unset fields are unlimited; set fields are inclusive upper
// bounds. Callers processing untrusted IR should start from
// `UntrustedDefaults()`.
struct IrTypeLimits {
  // Composite type / literal value nesting depth (leaves have depth 0).
  std::optional<int64_t> max_depth;

  // Bit width for `BitsType` leaves (including inside zero-length arrays) and
  // bit-width-producing ops.
  std::optional<int64_t> max_bit_width;

  // Total flat bit count (`Type::GetFlatBitCount()`) for a single type.
  std::optional<int64_t> max_flat_bits;

  // Runtime `Value` nodes to materialize a type: 1 for a leaf,
  // `1 + sum(children)` for a tuple, `1 + size * elem` for an array (a
  // zero-length array counts as 1).
  std::optional<int64_t> max_value_nodes;

  // Unshared type-AST node count (including inside zero-length arrays): 1 for a
  // leaf, `1 + sum(children)` for a tuple, `1 + elem` for an array. Bounds
  // DAG-shared types during `Type::ToString()` and round-trip serialization.
  std::optional<int64_t> max_tree_nodes;

  static constexpr IrTypeLimits Unlimited() { return {}; }

  // Conservative per-type limits for untrusted IR.
  static constexpr IrTypeLimits UntrustedDefaults() {
    return IrTypeLimits{
        .max_depth = 64,
        .max_bit_width = int64_t{1} << 16,
        .max_flat_bits = int64_t{1} << 20,
        .max_value_nodes = int64_t{1} << 16,
        .max_tree_nodes = int64_t{1} << 14,
    };
  }

  friend bool operator==(const IrTypeLimits&, const IrTypeLimits&) = default;
};

// Optional package-level structural resource limits for XLS IR, composed
// alongside `IrTypeLimits`. Unset fields are unlimited; set fields are
// inclusive upper bounds. Callers processing untrusted IR should start from
// `UntrustedDefaults()`.
struct IrPackageLimits {
  // Total `FunctionBase` entities (functions, procs, and blocks).
  std::optional<int64_t> max_function_bases;

  // Longest call or instantiation path across entities (`Invoke`, `Map`,
  // `CountedFor`, proc/block instantiations; leaf entities have depth 0).
  std::optional<int64_t> max_hierarchy_depth;

  // Maximum explicit or assigned node ID; preserves
  // `next_node_id() <= *max_node_id + 1`.
  std::optional<int64_t> max_node_id;

  // Unmemoized elaborated instances per proc or block instantiation DAG.
  std::optional<int64_t> max_elaborated_instances;

  // Cumulative bits across materialized literals (`Op::kLiteral`, proc state
  // initial values, and channel `initial_values`).
  std::optional<int64_t> max_total_literal_bits;

  // Cumulative `Value` nodes across materialized literals (same sites as
  // `max_total_literal_bits`).
  std::optional<int64_t> max_total_literal_value_nodes;

  static constexpr IrPackageLimits Unlimited() { return {}; }

  // Conservative package-level limits for untrusted IR.
  static constexpr IrPackageLimits UntrustedDefaults() {
    return IrPackageLimits{
        .max_function_bases = 512,
        .max_hierarchy_depth = 64,
        .max_node_id = int64_t{1} << 20,
        .max_elaborated_instances = 1024,
        .max_total_literal_bits = int64_t{1} << 22,
        .max_total_literal_value_nodes = int64_t{1} << 17,
    };
  }

  friend bool operator==(const IrPackageLimits&,
                         const IrPackageLimits&) = default;
};

}  // namespace xls

#endif  // XLS_IR_IR_RESOURCE_LIMITS_H_
