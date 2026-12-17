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

#include "xls/ir/ir_parser.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "google/protobuf/text_format.h"
#include "xls/codegen/module_signature.h"
#include "xls/codegen/module_signature.pb.h"
#include "xls/common/attribute_data.h"
#include "xls/common/math_util.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/block.h"
#include "xls/ir/channel.h"
#include "xls/ir/channel_ops.h"
#include "xls/ir/code_template.h"
#include "xls/ir/fileno.h"
#include "xls/ir/foreign_function_data.pb.h"
#include "xls/ir/format_strings.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/instantiation.h"
#include "xls/ir/ir_scanner.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/number_parser.h"
#include "xls/ir/op.h"
#include "xls/ir/proc.h"
#include "xls/ir/proc_instantiation.h"
#include "xls/ir/register.h"
#include "xls/ir/scheduled_builder.h"
#include "xls/ir/source_location.h"
#include "xls/ir/state_element.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/verifier.h"
#include "xls/ir/xls_ir_interface.pb.h"

namespace xls {

namespace {

absl::Status AppendPos(absl::Status status, TokenPos pos) {
  if (status.ok()) {
    return status;
  }
  return absl::Status(
      status.code(),
      absl::StrFormat("%s @ %s", status.message(), pos.ToHumanString()));
}

struct ElaborationDagStats {
  int64_t instances = 1;
  int64_t max_depth = 0;
};

template <typename EntityT>
struct ElaborationDagFrame {
  const EntityT* entity;
  int64_t next_child = 0;
  ElaborationDagStats stats;
};

// Computes elaborated instance counts and nesting depth bottom-up over an
// instantiation DAG in O(V + E) time without recursion. `get_child` returns
// either a child entity to traverse or `std::nullopt` for a leaf instantiation
// that contributes a single instance (such as a non-block instantiation).
template <typename EntityT, typename GetChildCountFn, typename GetChildFn,
          typename GetNameFn>
absl::Status CheckElaborationDagLimits(
    absl::Span<const EntityT* const> roots,
    std::optional<int64_t> max_instances, std::optional<int64_t> max_depth,
    std::string_view entity_title, std::string_view entity_lower,
    GetChildCountFn get_child_count, GetChildFn get_child, GetNameFn get_name) {
  if (!max_instances.has_value() && !max_depth.has_value()) {
    return absl::OkStatus();
  }
  absl::flat_hash_map<const EntityT*, ElaborationDagStats> memo;
  absl::flat_hash_set<const EntityT*> visiting;
  for (const EntityT* root : roots) {
    if (memo.contains(root)) {
      continue;
    }
    std::vector<ElaborationDagFrame<EntityT>> stack;
    stack.push_back(ElaborationDagFrame<EntityT>{.entity = root});
    visiting.insert(root);
    while (!stack.empty()) {
      ElaborationDagFrame<EntityT>& frame = stack.back();
      if (max_instances.has_value() && frame.stats.instances > *max_instances) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s `%s` elaboration exceeds maximum %d instances", entity_title,
            get_name(frame.entity), *max_instances));
      }
      if (max_depth.has_value() && frame.stats.max_depth > *max_depth) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s `%s` elaboration nesting depth exceeds maximum %d",
            entity_title, get_name(frame.entity), *max_depth));
      }
      const int64_t child_count = get_child_count(frame.entity);
      if (frame.next_child < child_count) {
        std::optional<const EntityT*> child_opt =
            get_child(frame.entity, frame.next_child);
        ++frame.next_child;
        const int64_t next_depth = static_cast<int64_t>(stack.size());
        if (!child_opt.has_value()) {
          if (max_instances.has_value() &&
              1 > *max_instances - frame.stats.instances) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "%s `%s` elaboration exceeds maximum %d instances",
                entity_title, get_name(frame.entity), *max_instances));
          }
          if (max_depth.has_value() && next_depth > *max_depth) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "%s `%s` elaboration nesting depth exceeds maximum %d",
                entity_title, get_name(root), *max_depth));
          }
          frame.stats.instances =
              SaturatingAdd<int64_t>(frame.stats.instances, 1).result;
          frame.stats.max_depth = std::max<int64_t>(frame.stats.max_depth, 1);
          continue;
        }
        const EntityT* child = *child_opt;
        if (child == nullptr) {
          continue;
        }
        if (visiting.contains(child)) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Circular dependency in %s instantiations involving `%s`",
              entity_lower, get_name(child)));
        }
        if (auto it = memo.find(child); it != memo.end()) {
          if (max_instances.has_value() &&
              it->second.instances > *max_instances - frame.stats.instances) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "%s `%s` elaboration exceeds maximum %d instances",
                entity_title, get_name(frame.entity), *max_instances));
          }
          if (max_depth.has_value() &&
              (next_depth > *max_depth ||
               it->second.max_depth > *max_depth - next_depth)) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "%s `%s` elaboration nesting depth exceeds maximum %d",
                entity_title, get_name(root), *max_depth));
          }
          frame.stats.instances = SaturatingAdd<int64_t>(frame.stats.instances,
                                                         it->second.instances)
                                      .result;
          frame.stats.max_depth =
              std::max(frame.stats.max_depth,
                       SaturatingAdd<int64_t>(1, it->second.max_depth).result);
        } else {
          if (max_depth.has_value() && next_depth > *max_depth) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "%s `%s` elaboration nesting depth exceeds maximum %d",
                entity_title, get_name(root), *max_depth));
          }
          visiting.insert(child);
          stack.push_back(ElaborationDagFrame<EntityT>{.entity = child});
        }
        continue;
      }
      const EntityT* done_entity = frame.entity;
      const ElaborationDagStats done_stats = frame.stats;
      visiting.erase(done_entity);
      memo.emplace(done_entity, done_stats);
      stack.pop_back();
      if (!stack.empty()) {
        ElaborationDagFrame<EntityT>& parent = stack.back();
        const int64_t edge_depth = static_cast<int64_t>(stack.size());
        if (max_instances.has_value() &&
            done_stats.instances > *max_instances - parent.stats.instances) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "%s `%s` elaboration exceeds maximum %d instances", entity_title,
              get_name(parent.entity), *max_instances));
        }
        if (max_depth.has_value() &&
            (edge_depth > *max_depth ||
             done_stats.max_depth > *max_depth - edge_depth)) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "%s `%s` elaboration nesting depth exceeds maximum %d",
              entity_title, get_name(root), *max_depth));
        }
        parent.stats.instances =
            SaturatingAdd<int64_t>(parent.stats.instances, done_stats.instances)
                .result;
        parent.stats.max_depth =
            std::max(parent.stats.max_depth,
                     SaturatingAdd<int64_t>(1, done_stats.max_depth).result);
      }
    }
  }
  return absl::OkStatus();
}

enum class LiteralBase { kHex, kBinary, kDecimal };

int ParseLiteralDigit(char c, LiteralBase base) {
  switch (base) {
    case LiteralBase::kBinary:
      return (c == '0' || c == '1') ? (c - '0') : -1;
    case LiteralBase::kDecimal:
      return (c >= '0' && c <= '9') ? (c - '0') : -1;
    case LiteralBase::kHex:
      if (c >= '0' && c <= '9') {
        return c - '0';
      }
      if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
      }
      if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
      }
      return -1;
  }
}

struct ValueParseFrame {
  TypeKind kind;
  std::optional<Type*> expected_type;
  TokenPos start_pos;
  std::vector<Value> values;
};

}  // namespace

/* static */ absl::Status Parser::ValidateLimits(
    const ParseLimits& limits, std::string_view input_string) {
  auto check_non_negative = [](const std::optional<int64_t>& limit,
                               std::string_view name) -> absl::Status {
    if (limit.has_value() && *limit < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "ParseLimits::%s must be non-negative; got %d", name, *limit));
    }
    return absl::OkStatus();
  };
  XLS_RETURN_IF_ERROR(
      check_non_negative(limits.max_input_bytes, "max_input_bytes"));
  XLS_RETURN_IF_ERROR(check_non_negative(limits.type_limits.max_depth,
                                         "type_limits.max_depth"));
  XLS_RETURN_IF_ERROR(check_non_negative(limits.type_limits.max_bit_width,
                                         "type_limits.max_bit_width"));
  XLS_RETURN_IF_ERROR(check_non_negative(limits.type_limits.max_flat_bits,
                                         "type_limits.max_flat_bits"));
  XLS_RETURN_IF_ERROR(check_non_negative(limits.type_limits.max_value_nodes,
                                         "type_limits.max_value_nodes"));
  XLS_RETURN_IF_ERROR(check_non_negative(limits.type_limits.max_tree_nodes,
                                         "type_limits.max_tree_nodes"));
  XLS_RETURN_IF_ERROR(check_non_negative(limits.max_decimal_literal_digits,
                                         "max_decimal_literal_digits"));
  XLS_RETURN_IF_ERROR(
      check_non_negative(limits.package_limits.max_function_bases,
                         "package_limits.max_function_bases"));
  XLS_RETURN_IF_ERROR(
      check_non_negative(limits.package_limits.max_hierarchy_depth,
                         "package_limits.max_hierarchy_depth"));
  XLS_RETURN_IF_ERROR(
      check_non_negative(limits.package_limits.max_total_literal_bits,
                         "package_limits.max_total_literal_bits"));
  XLS_RETURN_IF_ERROR(
      check_non_negative(limits.package_limits.max_total_literal_value_nodes,
                         "package_limits.max_total_literal_value_nodes"));
  XLS_RETURN_IF_ERROR(
      check_non_negative(limits.package_limits.max_elaborated_instances,
                         "package_limits.max_elaborated_instances"));
  if (limits.package_limits.max_node_id.has_value() &&
      *limits.package_limits.max_node_id <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "ParseLimits::package_limits.max_node_id must be positive; got %d",
        *limits.package_limits.max_node_id));
  }
  if (limits.max_input_bytes.has_value() &&
      static_cast<int64_t>(input_string.size()) > *limits.max_input_bytes) {
    return absl::InvalidArgumentError(
        absl::StrFormat("IR input size %d exceeds maximum %d bytes",
                        input_string.size(), *limits.max_input_bytes));
  }
  return absl::OkStatus();
}

/* static */ absl::Status Parser::CheckElaborationLimits(
    const Package* package, const ParseLimits& limits) {
  const IrPackageLimits& pkg_limits = limits.package_limits;
  if (!pkg_limits.max_elaborated_instances.has_value() &&
      !pkg_limits.max_hierarchy_depth.has_value()) {
    return absl::OkStatus();
  }

  // Bound new-style proc instantiation DAGs before VerifyPackage invokes
  // ProcElaboration::Elaborate.
  const std::optional<FunctionBase*> top = package->GetTop();
  const Proc* top_proc =
      (top.has_value() && (*top)->IsProc()) ? (*top)->AsProcOrDie() : nullptr;
  std::vector<const Proc*> proc_roots;
  for (const std::unique_ptr<Proc>& proc_ptr : package->procs()) {
    const Proc* proc = proc_ptr.get();
    if (proc->is_new_style_proc() &&
        (proc == top_proc || !proc->proc_instantiations().empty())) {
      proc_roots.push_back(proc);
    }
  }
  XLS_RETURN_IF_ERROR(CheckElaborationDagLimits<Proc>(
      proc_roots, pkg_limits.max_elaborated_instances,
      pkg_limits.max_hierarchy_depth, "Proc", "proc",
      [](const Proc* p) {
        return static_cast<int64_t>(p->proc_instantiations().size());
      },
      [](const Proc* p, int64_t i) -> std::optional<const Proc*> {
        return p->proc_instantiations()[i]->proc();
      },
      [](const Proc* p) { return p->name(); }));

  // Bound block instantiation DAGs before VerifyBlock invokes
  // BlockElaboration::Elaborate.
  std::vector<const Block*> block_roots;
  for (const std::unique_ptr<Block>& block_ptr : package->blocks()) {
    const Block* block = block_ptr.get();
    if (!block->GetInstantiations().empty()) {
      block_roots.push_back(block);
    }
  }
  XLS_RETURN_IF_ERROR(CheckElaborationDagLimits<Block>(
      block_roots, pkg_limits.max_elaborated_instances,
      pkg_limits.max_hierarchy_depth, "Block", "block",
      [](const Block* b) {
        return static_cast<int64_t>(b->GetInstantiations().size());
      },
      [](const Block* b, int64_t i) -> std::optional<const Block*> {
        const Instantiation* inst = b->GetInstantiations()[i];
        if (inst->kind() == InstantiationKind::kBlock) {
          const Block* child = absl::down_cast<const BlockInstantiation*>(inst)
                                   ->instantiated_block();
          if (child != nullptr) {
            return child;
          }
        }
        return std::nullopt;
      },
      [](const Block* b) { return b->name(); }));

  // Bound call/instantiation hierarchy depth across all FunctionBases (function
  // calls via Invoke/Map/CountedFor plus proc/block instantiations) before
  // VerifyPackage invokes recursive FunctionsInPostOrder.
  if (pkg_limits.max_hierarchy_depth.has_value()) {
    std::vector<FunctionBase*> fbs = package->GetFunctionBases();
    std::vector<const FunctionBase*> roots(fbs.begin(), fbs.end());
    absl::flat_hash_map<const FunctionBase*, std::vector<const FunctionBase*>>
        targets;
    targets.reserve(fbs.size());
    for (const FunctionBase* fb : fbs) {
      std::vector<const FunctionBase*> edges;
      absl::flat_hash_set<const FunctionBase*> seen;
      for (const Node* node : fb->nodes()) {
        const FunctionBase* callee = nullptr;
        switch (node->op()) {
          case Op::kInvoke:
            callee = node->As<Invoke>()->to_apply();
            break;
          case Op::kMap:
            callee = node->As<Map>()->to_apply();
            break;
          case Op::kCountedFor:
            callee = node->As<CountedFor>()->body();
            break;
          default:
            break;
        }
        if (callee != nullptr && seen.insert(callee).second) {
          edges.push_back(callee);
        }
      }
      if (fb->IsProc()) {
        for (const std::unique_ptr<ProcInstantiation>& inst :
             fb->AsProcOrDie()->proc_instantiations()) {
          if (inst->proc() != nullptr && seen.insert(inst->proc()).second) {
            edges.push_back(inst->proc());
          }
        }
      } else if (fb->IsBlock()) {
        for (const Instantiation* inst :
             fb->AsBlockOrDie()->GetInstantiations()) {
          if (inst->kind() == InstantiationKind::kBlock) {
            const Block* child =
                absl::down_cast<const BlockInstantiation*>(inst)
                    ->instantiated_block();
            if (child != nullptr && seen.insert(child).second) {
              edges.push_back(child);
            }
          }
        }
      }
      targets.emplace(fb, std::move(edges));
    }
    XLS_RETURN_IF_ERROR(CheckElaborationDagLimits<FunctionBase>(
        roots, /*max_instances=*/std::nullopt, pkg_limits.max_hierarchy_depth,
        "FunctionBase", "call/instantiation",
        [&](const FunctionBase* fb) {
          return static_cast<int64_t>(targets.at(fb).size());
        },
        [&](const FunctionBase* fb, int64_t i)
            -> std::optional<const FunctionBase*> { return targets.at(fb)[i]; },
        [](const FunctionBase* fb) { return fb->name(); }));
  }
  return absl::OkStatus();
}

std::string Parser::CurrentPosString() const {
  return scanner_.AtEof() ? "EOF"
                          : scanner_.PeekTokenOrDie().pos().ToHumanString();
}

absl::StatusOr<std::optional<std::string>>
Parser::NormalizeAndCheckLiteralToken(
    const Token& token, int64_t target_bit_count,
    std::optional<int64_t> remaining_bit_budget) const {
  std::string_view s = token.value();
  if (s == "true" || s == "false") {
    return std::nullopt;
  }
  std::string_view sign_prefix;
  if (!s.empty() && (s.front() == '-' || s.front() == '+')) {
    sign_prefix = s.substr(0, 1);
    s.remove_prefix(1);
  }
  std::optional<int64_t> configured_bit_limit;
  auto tighten_bit_limit = [&](std::optional<int64_t> cap) {
    if (cap.has_value()) {
      configured_bit_limit = configured_bit_limit.has_value()
                                 ? std::min(*configured_bit_limit, *cap)
                                 : *cap;
    }
  };
  tighten_bit_limit(limits_.type_limits.max_bit_width);
  tighten_bit_limit(limits_.type_limits.max_flat_bits);
  tighten_bit_limit(remaining_bit_budget);

  LiteralBase base = LiteralBase::kDecimal;
  std::string_view base_prefix;
  std::string_view base_name = "decimal";
  if (s.size() >= 2 && s[0] == '0') {
    if (s[1] == 'x') {
      base = LiteralBase::kHex;
      base_prefix = "0x";
      base_name = "hexadecimal";
      s.remove_prefix(2);
    } else if (s[1] == 'b') {
      base = LiteralBase::kBinary;
      base_prefix = "0b";
      base_name = "binary";
      s.remove_prefix(2);
    } else {
      // Invalid numeric base (e.g., `0X`, `0B`, or leading zero on a
      // multi-digit decimal token); let `ParseNumber` report it in O(1).
      return std::nullopt;
    }
  }

  // A decimal integer with d >= 1 significant digits has magnitude >= 10^(d-1)
  // >= 2^(3*(d-1)), requiring at least 3*(d-1) + 1 bits (and two's-complement
  // width for negative numbers is always >= the unsigned magnitude width).
  auto decimal_digit_bound = [](int64_t max_bits) -> int64_t {
    return max_bits == 0 ? 0 : (max_bits - 1) / 3 + 1;
  };
  std::optional<int64_t> configured_digit_limit =
      limits_.max_decimal_literal_digits;
  if (base == LiteralBase::kDecimal && configured_bit_limit.has_value()) {
    int64_t bound = decimal_digit_bound(*configured_bit_limit);
    configured_digit_limit = configured_digit_limit.has_value()
                                 ? std::min(*configured_digit_limit, bound)
                                 : bound;
  }
  const int64_t target_digit_bound = decimal_digit_bound(target_bit_count);

  std::string normalized = absl::StrCat(sign_prefix, base_prefix);
  bool saw_zero = false;
  int64_t sig_digits = 0;
  int first_bits = 0;
  bool exceeded_target = false;
  for (char c : s) {
    if (c == '_') {
      continue;
    }
    if (sig_digits == 0 && c == '0') {
      saw_zero = true;
      continue;
    }
    const int digit = ParseLiteralDigit(c, base);
    if (digit < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Could not convert %s to %s number: invalid digit '%c' @ %s",
          token.value(), base_name, c, token.pos().ToHumanString()));
    }
    if (sig_digits == 0 && base == LiteralBase::kHex) {
      first_bits = digit >= 8 ? 4 : (digit >= 4 ? 3 : (digit >= 2 ? 2 : 1));
    }
    ++sig_digits;

    auto exceeds_bit_limit = [&](int64_t limit) {
      if (base == LiteralBase::kHex) {
        return first_bits > limit || sig_digits - 1 > (limit - first_bits) / 4;
      }
      return sig_digits > limit;
    };
    if (base == LiteralBase::kDecimal) {
      if (configured_digit_limit.has_value() &&
          sig_digits > *configured_digit_limit) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Decimal literal exceeds maximum digit count %d @ %s",
            *configured_digit_limit, token.pos().ToHumanString()));
      }
      if (sig_digits > target_digit_bound) {
        exceeded_target = true;
      }
    } else {
      if (configured_bit_limit.has_value() &&
          exceeds_bit_limit(*configured_bit_limit)) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s literal exceeds maximum bit width %d @ %s",
            base == LiteralBase::kHex ? "Hex" : "Binary", *configured_bit_limit,
            token.pos().ToHumanString()));
      }
      if (exceeds_bit_limit(target_bit_count)) {
        exceeded_target = true;
      }
    }
    if (!exceeded_target) {
      normalized.push_back(c);
    }
  }
  if (exceeded_target) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Value %s is not representable in %d bits @ %s", token.value(),
        target_bit_count, token.pos().ToHumanString()));
  }
  if (sig_digits == 0) {
    if (!saw_zero) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Could not convert %s to a number @ %s",
                          token.value(), token.pos().ToHumanString()));
    }
    normalized.push_back('0');
  }
  return normalized;
}

absl::StatusOr<Parser::ParsedTokenBits> Parser::ParseTokenBits(
    const Token& token, int64_t target_bit_count,
    std::optional<int64_t> remaining_bit_budget) const {
  XLS_ASSIGN_OR_RETURN(std::optional<std::string> normalized,
                       NormalizeAndCheckLiteralToken(token, target_bit_count,
                                                     remaining_bit_budget));
  XLS_ASSIGN_OR_RETURN(Bits bits, normalized.has_value()
                                      ? ParseNumber(*normalized)
                                      : token.GetValueBits());
  const bool is_negative =
      !token.value().empty() && token.value().front() == '-';
  return ParsedTokenBits{.bits = std::move(bits), .is_negative = is_negative};
}

absl::Status Parser::CheckBitWidthLimit(int64_t bit_count, TokenPos pos) const {
  if (bit_count < 0) {
    // Let ParseBitsTypeAndReturnWidth / BuilderBase report negative-width
    // errors consistently regardless of which ParseLimits fields are set.
    return absl::OkStatus();
  }
  if (limits_.type_limits.max_bit_width.has_value() &&
      bit_count > *limits_.type_limits.max_bit_width) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Bit width %d is outside allowed range [0, %d] @ %s", bit_count,
        *limits_.type_limits.max_bit_width, pos.ToHumanString()));
  }
  if (limits_.type_limits.max_flat_bits.has_value() &&
      bit_count > *limits_.type_limits.max_flat_bits) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Bit width %d exceeds maximum flat bits %d @ %s", bit_count,
        *limits_.type_limits.max_flat_bits, pos.ToHumanString()));
  }
  return absl::OkStatus();
}

absl::Status Parser::ValidateNodeId(int64_t id, TokenPos pos,
                                    bool allow_zero) const {
  if (id < 0 || (!allow_zero && id == 0)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid node id %d, must be %s @ %s", id,
                        allow_zero ? "non-negative" : "greater than zero",
                        pos.ToHumanString()));
  }
  if (id == std::numeric_limits<int64_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid node id %d, must be less than INT64_MAX @ %s",
                        id, pos.ToHumanString()));
  }
  if (limits_.package_limits.max_node_id.has_value() &&
      id > *limits_.package_limits.max_node_id) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Node id %d exceeds maximum %d @ %s", id,
        *limits_.package_limits.max_node_id, pos.ToHumanString()));
  }
  return absl::OkStatus();
}

Parser::TypeMetrics Parser::GetTypeMetrics(const Type* type) {
  if (type == nullptr || type->IsBits() || type->IsToken()) {
    return TypeMetrics{.value_nodes = 1, .tree_nodes = 1, .depth = 0};
  }
  if (auto it = type_metrics_.find(type); it != type_metrics_.end()) {
    return it->second;
  }
  // Iterative post-order traversal to avoid deep recursion on pre-existing
  // types owned by Package (e.g., interned types encountered via
  // Parser::ParseType or composite-type ops in ParseNode).
  struct Frame {
    const Type* type;
    int64_t next_child = 0;
    int64_t value_nodes = 1;
    int64_t tree_nodes = 1;
    int64_t max_child_depth = 0;
    bool has_children = false;
  };
  std::vector<Frame> stack;
  stack.push_back(Frame{.type = type});
  while (!stack.empty()) {
    Frame& top = stack.back();
    const Type* cur = top.type;
    if (cur->IsBits() || cur->IsToken()) {
      type_metrics_.emplace(
          cur, TypeMetrics{.value_nodes = 1, .tree_nodes = 1, .depth = 0});
      stack.pop_back();
      continue;
    }
    if (cur->IsArray()) {
      const ArrayType* arr = cur->AsArrayOrDie();
      const Type* elem = arr->element_type();
      auto it = type_metrics_.find(elem);
      if (it == type_metrics_.end()) {
        stack.push_back(Frame{.type = elem});
        continue;
      }
      int64_t elem_nodes = it->second.value_nodes;
      int64_t total_nodes =
          arr->size() <= 0
              ? 1
              : SaturatingAdd<int64_t>(
                    1, SaturatingMul<int64_t>(arr->size(), elem_nodes).result)
                    .result;
      type_metrics_.emplace(
          cur,
          TypeMetrics{
              .value_nodes = total_nodes,
              .tree_nodes =
                  SaturatingAdd<int64_t>(1, it->second.tree_nodes).result,
              .depth = SaturatingAdd<int64_t>(1, it->second.depth).result});
      stack.pop_back();
      continue;
    }
    if (cur->IsTuple()) {
      const TupleType* tup = cur->AsTupleOrDie();
      bool pushed = false;
      while (top.next_child < tup->size()) {
        const Type* elem = tup->element_type(top.next_child);
        auto it = type_metrics_.find(elem);
        if (it == type_metrics_.end()) {
          stack.push_back(Frame{.type = elem});
          pushed = true;
          break;
        }
        top.has_children = true;
        top.value_nodes =
            SaturatingAdd<int64_t>(top.value_nodes, it->second.value_nodes)
                .result;
        top.tree_nodes =
            SaturatingAdd<int64_t>(top.tree_nodes, it->second.tree_nodes)
                .result;
        top.max_child_depth = std::max(top.max_child_depth, it->second.depth);
        ++top.next_child;
      }
      if (pushed) {
        continue;
      }
      type_metrics_.emplace(
          cur,
          TypeMetrics{
              .value_nodes = top.value_nodes,
              .tree_nodes = top.tree_nodes,
              .depth =
                  top.has_children
                      ? SaturatingAdd<int64_t>(1, top.max_child_depth).result
                      : 0});
      stack.pop_back();
      continue;
    }
    type_metrics_.emplace(
        cur, TypeMetrics{.value_nodes = 1, .tree_nodes = 1, .depth = 0});
    stack.pop_back();
  }
  return type_metrics_.at(type);
}

absl::Status Parser::CheckArrayTypeLimits(int64_t size,
                                          const Type* element_type,
                                          TokenPos pos, int64_t base_depth) {
  XLS_RETURN_IF_ERROR(
      AppendPos(ValidateArrayTypeLimits(size, element_type), pos));
  if (limits_.type_limits.max_flat_bits.has_value() &&
      element_type != nullptr && size > 0) {
    int64_t elem_bits = element_type->GetFlatBitCount();
    if (elem_bits > 0 &&
        size > *limits_.type_limits.max_flat_bits / elem_bits) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Array type exceeds maximum flat bits %d @ %s",
          *limits_.type_limits.max_flat_bits, pos.ToHumanString()));
    }
  }
  if (!limits_.type_limits.max_depth.has_value() &&
      !limits_.type_limits.max_value_nodes.has_value() &&
      !limits_.type_limits.max_tree_nodes.has_value()) {
    return absl::OkStatus();
  }
  const TypeMetrics elem = GetTypeMetrics(element_type);
  if (limits_.type_limits.max_depth.has_value() &&
      (base_depth >= *limits_.type_limits.max_depth ||
       elem.depth > *limits_.type_limits.max_depth - base_depth - 1)) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Type nesting depth exceeds maximum %d @ %s",
                        *limits_.type_limits.max_depth, pos.ToHumanString()));
  }
  if (limits_.type_limits.max_value_nodes.has_value()) {
    const int64_t cap = *limits_.type_limits.max_value_nodes;
    if (cap < 1 || (size > 0 && size > (cap - 1) / elem.value_nodes)) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Array type exceeds maximum value nodes %d @ %s", cap,
                          pos.ToHumanString()));
    }
  }
  if (limits_.type_limits.max_tree_nodes.has_value()) {
    const int64_t cap = *limits_.type_limits.max_tree_nodes;
    if (base_depth >= cap || elem.tree_nodes > cap - base_depth - 1) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Array type exceeds maximum type tree nodes %d @ %s",
                          cap, pos.ToHumanString()));
    }
  }
  return absl::OkStatus();
}

class Parser::TupleTypeLimitChecker {
 public:
  TupleTypeLimitChecker(Parser* parser, TokenPos pos, int64_t base_depth)
      : parser_(parser), pos_(pos), base_depth_(base_depth) {}

  absl::Status CheckStart() const {
    const ParseLimits& limits = parser_->limits_;
    if (limits.type_limits.max_value_nodes.has_value() &&
        total_value_nodes_ > *limits.type_limits.max_value_nodes) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Tuple type exceeds maximum value nodes %d @ %s",
          *limits.type_limits.max_value_nodes, pos_.ToHumanString()));
    }
    if (limits.type_limits.max_tree_nodes.has_value() &&
        base_depth_ >= *limits.type_limits.max_tree_nodes) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Tuple type exceeds maximum type tree nodes %d @ %s",
          *limits.type_limits.max_tree_nodes, pos_.ToHumanString()));
    }
    return absl::OkStatus();
  }

  absl::Status CheckNonEmpty() const {
    const ParseLimits& limits = parser_->limits_;
    if (limits.type_limits.max_depth.has_value() &&
        base_depth_ >= *limits.type_limits.max_depth) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Type nesting depth exceeds maximum %d @ %s",
                          *limits.type_limits.max_depth, pos_.ToHumanString()));
    }
    if (limits.type_limits.max_tree_nodes.has_value() &&
        base_depth_ >= *limits.type_limits.max_tree_nodes - 1) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Tuple type exceeds maximum type tree nodes %d @ %s",
          *limits.type_limits.max_tree_nodes, pos_.ToHumanString()));
    }
    return absl::OkStatus();
  }

  absl::Status AddElement(const Type* elem_type) {
    const ParseLimits& limits = parser_->limits_;
    if (limits.type_limits.max_flat_bits.has_value()) {
      int64_t elem_bits = elem_type->GetFlatBitCount();
      if (elem_bits > *limits.type_limits.max_flat_bits - total_flat_bits_) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Tuple type exceeds maximum flat bits %d @ %s",
            *limits.type_limits.max_flat_bits, pos_.ToHumanString()));
      }
      total_flat_bits_ += elem_bits;
    }
    if (!limits.type_limits.max_depth.has_value() &&
        !limits.type_limits.max_value_nodes.has_value() &&
        !limits.type_limits.max_tree_nodes.has_value()) {
      return absl::OkStatus();
    }
    const TypeMetrics elem = parser_->GetTypeMetrics(elem_type);
    if (limits.type_limits.max_depth.has_value() &&
        (base_depth_ >= *limits.type_limits.max_depth ||
         elem.depth > *limits.type_limits.max_depth - base_depth_ - 1)) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Type nesting depth exceeds maximum %d @ %s",
                          *limits.type_limits.max_depth, pos_.ToHumanString()));
    }
    if (limits.type_limits.max_value_nodes.has_value()) {
      if (elem.value_nodes >
          *limits.type_limits.max_value_nodes - total_value_nodes_) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Tuple type exceeds maximum value nodes %d @ %s",
            *limits.type_limits.max_value_nodes, pos_.ToHumanString()));
      }
      total_value_nodes_ += elem.value_nodes;
    }
    if (limits.type_limits.max_tree_nodes.has_value()) {
      if (elem.tree_nodes > (*limits.type_limits.max_tree_nodes - base_depth_) -
                                total_tree_nodes_) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Tuple type exceeds maximum type tree nodes %d @ %s",
            *limits.type_limits.max_tree_nodes, pos_.ToHumanString()));
      }
      total_tree_nodes_ += elem.tree_nodes;
    }
    return absl::OkStatus();
  }

 private:
  Parser* parser_;
  TokenPos pos_;
  int64_t base_depth_;
  int64_t total_flat_bits_ = 0;
  int64_t total_value_nodes_ = 1;
  int64_t total_tree_nodes_ = 1;
};

struct Parser::TupleTypeFrame {
  TokenPos open_pos;
  std::vector<Type*> elements;
  TupleTypeLimitChecker checker;
};

absl::Status Parser::CheckTupleTypeLimits(absl::Span<Type* const> element_types,
                                          TokenPos pos, int64_t base_depth) {
  XLS_RETURN_IF_ERROR(AppendPos(ValidateTupleTypeLimits(element_types), pos));
  TupleTypeLimitChecker checker(this, pos, base_depth);
  XLS_RETURN_IF_ERROR(checker.CheckStart());
  for (const Type* elem_type : element_types) {
    XLS_RETURN_IF_ERROR(checker.AddElement(elem_type));
  }
  return absl::OkStatus();
}
absl::Status Parser::ParseKeywordArguments(
    const absl::flat_hash_map<std::string, std::function<absl::Status()>>&
        handlers,
    absl::Span<const std::string> mandatory_keywords) {
  absl::flat_hash_set<std::string> seen_keywords;
  while (scanner_.PeekTokenIs(LexicalTokenType::kIdent) ||
         scanner_.PeekTokenIs(LexicalTokenType::kKeyword)) {
    XLS_ASSIGN_OR_RETURN(Token name,
                         scanner_.PopKeywordOrIdentToken("argument"));
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kEquals));
    if (!seen_keywords.insert(name.value()).second) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Duplicate keyword argument `%s` @ %s", name.value(),
                          name.pos().ToHumanString()));
    }
    if (!handlers.contains(name.value())) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid keyword argument `%s` @ %s", name.value(),
                          name.pos().ToHumanString()));
    }
    XLS_RETURN_IF_ERROR(handlers.at(name.value())());
    if (!scanner_.TryDropToken(LexicalTokenType::kComma)) {
      break;
    }
  }

  // Verify all mandatory keywords are present.
  for (const std::string& keyword : mandatory_keywords) {
    if (!seen_keywords.contains(keyword)) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Mandatory keyword argument `%s` not found @ %s",
                          keyword, CurrentPosString()));
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::vector<Parser::TypedArgument>> Parser::ParseTypedArguments(
    Package* package) {
  std::vector<Parser::TypedArgument> args;
  if (scanner_.PeekTokenIs(LexicalTokenType::kIdent)) {
    do {
      if (scanner_.PeekNthTokenIs(1, LexicalTokenType::kEquals)) {
        // Found `XXXX=...` which means that typed arguments are complete and
        // keyword arguments have begun.
        break;
      }
      XLS_ASSIGN_OR_RETURN(Token name,
                           scanner_.PopTokenOrError(LexicalTokenType::kIdent));
      XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kColon));
      XLS_ASSIGN_OR_RETURN(Type * type, ParseType(package));
      // The typed argument can include optional keyword arguments such as
      // `id=XX` and `pos=[...]` following the type.
      std::optional<int64_t> id;
      SourceInfo loc;
      while (scanner_.PeekTokenIs(LexicalTokenType::kIdent)) {
        Token keyword = scanner_.PopToken();
        if (keyword.value() == "id") {
          if (id.has_value()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Duplicate parameter keyword argument `id` @ %s",
                name.pos().ToHumanString()));
          }
          XLS_RETURN_IF_ERROR(
              scanner_.DropTokenOrError(LexicalTokenType::kEquals));
          XLS_ASSIGN_OR_RETURN(Token literal, scanner_.PopTokenOrError(
                                                  LexicalTokenType::kLiteral));
          XLS_ASSIGN_OR_RETURN(id, literal.GetValueInt64());
          XLS_RETURN_IF_ERROR(ValidateNodeId(id.value(), name.pos()));
        } else if (keyword.value() == "pos") {
          if (!loc.Empty()) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Duplicate parameter keyword argument `pos` @ %s",
                name.pos().ToHumanString()));
          }
          XLS_RETURN_IF_ERROR(
              scanner_.DropTokenOrError(LexicalTokenType::kEquals));
          XLS_ASSIGN_OR_RETURN(loc, ParseSourceInfo());
        } else {
          return absl::InvalidArgumentError(
              absl::StrFormat("Invalid parameter keyword argument `%s` @ %s",
                              keyword.value(), name.pos().ToHumanString()));
        }
      }
      args.push_back(TypedArgument{.name = name.value(),
                                   .type = type,
                                   .id = id,
                                   .loc = loc,
                                   .token = name});
    } while (scanner_.TryDropToken(LexicalTokenType::kComma));
  }
  return args;
}

absl::StatusOr<int64_t> Parser::ParseBitsTypeAndReturnWidth() {
  XLS_ASSIGN_OR_RETURN(Token peek, scanner_.PeekToken());
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("bits"));
  XLS_RETURN_IF_ERROR(
      scanner_.DropTokenOrError(LexicalTokenType::kBracketOpen));
  XLS_ASSIGN_OR_RETURN(int64_t bit_count, ParseInt64());
  if (bit_count < 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Only positive bit counts are permitted for bits types; found %d @ %s",
        bit_count, peek.pos().ToHumanString()));
  }
  XLS_RETURN_IF_ERROR(CheckBitWidthLimit(bit_count, peek.pos()));
  XLS_RETURN_IF_ERROR(
      scanner_.DropTokenOrError(LexicalTokenType::kBracketClose));
  return bit_count;
}

absl::StatusOr<Type*> Parser::ParseBitsType(Package* package) {
  XLS_ASSIGN_OR_RETURN(int64_t bit_count, ParseBitsTypeAndReturnWidth());
  return package->GetBitsType(bit_count);
}

absl::StatusOr<Type*> Parser::ParseType(Package* package) {
  std::vector<TupleTypeFrame> stack;
  Type* completed = nullptr;
  bool allow_array_suffix = true;

  while (true) {
    if (completed == nullptr) {
      const int64_t depth = static_cast<int64_t>(stack.size());
      if (limits_.type_limits.max_tree_nodes.has_value() &&
          depth >= *limits_.type_limits.max_tree_nodes) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Type exceeds maximum type tree nodes %d @ %s",
            *limits_.type_limits.max_tree_nodes, CurrentPosString()));
      }
      if (limits_.type_limits.max_value_nodes.has_value() &&
          *limits_.type_limits.max_value_nodes < 1) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Type exceeds maximum value nodes %d @ %s",
            *limits_.type_limits.max_value_nodes, CurrentPosString()));
      }
      allow_array_suffix = true;
      if (scanner_.PeekTokenIs(LexicalTokenType::kParenOpen)) {
        XLS_ASSIGN_OR_RETURN(
            Token open_paren,
            scanner_.PopTokenOrError(LexicalTokenType::kParenOpen));
        TupleTypeLimitChecker checker(this, open_paren.pos(), depth);
        XLS_RETURN_IF_ERROR(checker.CheckStart());
        if (scanner_.TryDropToken(LexicalTokenType::kParenClose)) {
          XLS_RETURN_IF_ERROR(
              AppendPos(ValidateTupleTypeLimits({}), open_paren.pos()));
          completed = package->GetTupleType({});
        } else {
          XLS_RETURN_IF_ERROR(checker.CheckNonEmpty());
          stack.push_back(TupleTypeFrame{
              .open_pos = open_paren.pos(),
              .checker = std::move(checker),
          });
          continue;
        }
      } else if (scanner_.TryDropKeyword("token")) {
        completed = package->GetTokenType();
        allow_array_suffix = false;
      } else {
        XLS_ASSIGN_OR_RETURN(completed, ParseBitsType(package));
      }
    }

    if (allow_array_suffix) {
      while (scanner_.PeekTokenIs(LexicalTokenType::kBracketOpen)) {
        Token open_bracket = scanner_.PopToken();
        // Array type.
        XLS_ASSIGN_OR_RETURN(int64_t size, ParseInt64());
        XLS_RETURN_IF_ERROR(
            scanner_.DropTokenOrError(LexicalTokenType::kBracketClose));
        XLS_RETURN_IF_ERROR(
            CheckArrayTypeLimits(size, completed, open_bracket.pos(),
                                 static_cast<int64_t>(stack.size())));
        completed = package->GetArrayType(size, completed);
      }
    }

    if (stack.empty()) {
      return completed;
    }

    TupleTypeFrame& parent = stack.back();
    XLS_RETURN_IF_ERROR(parent.checker.AddElement(completed));
    parent.elements.push_back(completed);
    completed = nullptr;

    if (scanner_.TryDropToken(LexicalTokenType::kComma)) {
      continue;
    }
    if (!scanner_.PeekTokenIs(LexicalTokenType::kParenClose)) {
      std::string found =
          scanner_.AtEof() ? "EOF" : scanner_.PopToken().value();
      return absl::InvalidArgumentError(absl::StrFormat(
          "Expected ')' to terminate tuple type; found %s", found));
    }
    scanner_.PopToken();
    XLS_RETURN_IF_ERROR(
        AppendPos(ValidateTupleTypeLimits(parent.elements), parent.open_pos));
    completed = package->GetTupleType(parent.elements);
    allow_array_suffix = true;
    stack.pop_back();
  }
}

// Abstraction holding the value of a keyword argument.
template <typename T>
struct KeywordValue {
  bool is_optional;
  T value;
  std::optional<T> optional_value;

  // Sets the value of this object to the value contains in 'value_status' or
  // returns an error if value_status is an error value.
  absl::Status SetOrReturn(absl::StatusOr<T> value_status) {
    if (is_optional) {
      XLS_ASSIGN_OR_RETURN(optional_value, value_status);
    } else {
      XLS_ASSIGN_OR_RETURN(value, value_status);
    }
    return absl::OkStatus();
  }
};

// Structs used in argument parsing for capturing string attributes. Example
// uses:
//
//   arg_parser.AddKeywordArg<IdentifierString>("to_apply");
//   arg_parser.AddKeywordArg<QuotedString>("message");
//
// These structs are necessary to differentiate between various attribute types
// which all are represented as std::string.
struct IdentifierString {
  std::string value;
};
struct QuotedString {
  std::string value;
};

// Variant which gathers all the possible keyword argument types. New
// keywords arguments which require a new type should be added here.
using KeywordVariant =
    std::variant<KeywordValue<int64_t>, KeywordValue<IdentifierString>,
                 KeywordValue<QuotedString>, KeywordValue<BValue>,
                 KeywordValue<std::vector<BValue>>, KeywordValue<Value>,
                 KeywordValue<SourceInfo>, KeywordValue<bool>>;

// Abstraction for parsing the arguments of a node. The arguments include
// positional and keyword arguments. The positional arguments are exclusively
// the operands of the node. The keyword argument are the attributes such as
// counted_for loop stride, map function name, etc. Like python, the positional
// arguments are ordered and must be listed first. The keyword arguments may be
// listed in any order. Example:
//
//   operation.1: bits[32] = operation(x, y, z, foo=bar, baz=7)
//
// Here, x, y, and z are the positional arguments. foo and baz are the keyword
// arguments.
class ArgParser {
 public:
  ArgParser(const absl::flat_hash_map<std::string, BValue>& name_to_bvalue,
            Type* node_type, Parser* parser)
      : name_to_bvalue_(name_to_bvalue),
        node_type_(node_type),
        parser_(parser) {}

  // Adds a mandatory keyword to the parser. After calling ArgParser::Run the
  // value pointed to by the returned pointer is the keyword argument value.
  template <typename T>
  T* AddKeywordArg(std::string key) {
    mandatory_keywords_.push_back(key);
    auto pair = keywords_.emplace(
        key, std::make_unique<KeywordVariant>(KeywordValue<T>()));
    CHECK(pair.second);
    auto& keyword_value = std::get<KeywordValue<T>>(*pair.first->second);
    keyword_value.is_optional = false;
    // Return a pointer into the KeywordValue which will be filled in when Run
    // is called.
    return &keyword_value.value;
  }

  // Adds an optional keyword to the parser. After calling ArgParser::Run the
  // std::optional pointed to by the returned pointer will (optionally) contain
  // the keyword argument value.
  template <typename T>
  std::optional<T>* AddOptionalKeywordArg(std::string_view key) {
    auto pair = keywords_.emplace(
        key, std::make_unique<KeywordVariant>(KeywordValue<T>()));
    CHECK(pair.second);
    auto& keyword_value = std::get<KeywordValue<T>>(*keywords_.at(key));
    keyword_value.is_optional = true;
    // Return a pointer into the KeywordValue which will be filled in when Run
    // is called.
    return &keyword_value.optional_value;
  }

  template <typename T>
  T* AddOptionalKeywordArg(std::string_view key, T default_value) {
    auto pair = keywords_.emplace(
        key, std::make_unique<KeywordVariant>(KeywordValue<T>()));
    CHECK(pair.second);
    auto& keyword_value = std::get<KeywordValue<T>>(*keywords_.at(key));
    keyword_value.optional_value = default_value;
    keyword_value.is_optional = true;
    // Return a pointer into the KeywordValue which may be filled in when Run is
    // called; however, if it is not filled, will remain the default value
    // provided.
    return &keyword_value.optional_value.value();
  }

  // Runs the argument parser. 'arity' is the expected number of operands
  // (positional arguments). Returns the BValues of the operands.
  static constexpr int64_t kVariadic = -1;
  absl::StatusOr<std::vector<BValue>> Run(int64_t arity) {
    std::vector<BValue> operands;
    XLS_ASSIGN_OR_RETURN(Token open_paren, parser_->scanner_.PopTokenOrError(
                                               LexicalTokenType::kParenOpen));
    if (!parser_->scanner_.PeekTokenIs(LexicalTokenType::kParenClose)) {
      // Variable indicating whether we are parsing the keywords or still
      // parsing the positional arguments.
      do {
        if (parser_->scanner_.PeekNthTokenIs(1, LexicalTokenType::kEquals)) {
          // Found `XXXX=...` which means that operands are complete and keyword
          // arguments have begun.
          break;
        }
        XLS_ASSIGN_OR_RETURN(
            Token name, parser_->scanner_.PopKeywordOrIdentToken("argument"));
        if (!name_to_bvalue_.contains(name.value())) {
          return absl::InvalidArgumentError(
              absl::StrFormat("Referred to a name @ %s that was not previously "
                              "defined: \"%s\"",
                              name.pos().ToHumanString(), name.value()));
        }
        operands.push_back(name_to_bvalue_.at(name.value()));
      } while (parser_->scanner_.TryDropToken(LexicalTokenType::kComma));
    }

    // Parse comma-separated list of keyword arguments (e.g., `foo=bar`, if any.
    absl::flat_hash_map<std::string, std::function<absl::Status()>>
        keyword_handlers;
    for (const auto& pair : keywords_) {
      const std::string& keyword = pair.first;
      keyword_handlers[keyword] = [this, keyword] {
        return ParseKeywordArg(keyword);
      };
    }
    XLS_RETURN_IF_ERROR(
        parser_->ParseKeywordArguments(keyword_handlers, mandatory_keywords_));

    XLS_RETURN_IF_ERROR(
        parser_->scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

    // Verify the arity is as expected.
    if (arity != kVariadic && operands.size() != arity) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Expected %d operands, got %d @ %s", arity,
                          operands.size(), open_paren.pos().ToHumanString()));
    }
    return operands;
  }

 private:
  // Parses the keyword argument with the given key. The expected type of the
  // keyword argument value is determined by the template parameter type T used
  // when Add(Optional)KeywordArgument<T> was called.
  absl::Status ParseKeywordArg(std::string_view key) {
    KeywordVariant& keyword_variant = *keywords_.at(key);
    return absl::visit(
        Visitor{[&](KeywordValue<bool>& v) {
                  return v.SetOrReturn(parser_->ParseBool());
                },
                [&](KeywordValue<int64_t>& v) {
                  return v.SetOrReturn(parser_->ParseInt64());
                },
                [&](KeywordValue<IdentifierString>& v) -> absl::Status {
                  XLS_ASSIGN_OR_RETURN(std::string identifier,
                                       parser_->ParseIdentifier());
                  return v.SetOrReturn(IdentifierString{identifier});
                },
                [&](KeywordValue<QuotedString>& v) -> absl::Status {
                  XLS_ASSIGN_OR_RETURN(std::string quoted_string,
                                       parser_->ParseQuotedString());
                  return v.SetOrReturn(QuotedString{quoted_string});
                },
                [&](KeywordValue<Value>& v) {
                  return v.SetOrReturn(parser_->ParseValueInternal(node_type_));
                },
                [&](KeywordValue<BValue>& v) {
                  return v.SetOrReturn(
                      parser_->ParseAndResolveIdentifier(name_to_bvalue_));
                },
                [&](KeywordValue<std::vector<BValue>>& v) {
                  return v.SetOrReturn(parser_->ParseNameList(name_to_bvalue_));
                },
                [&](KeywordValue<SourceInfo>& v) {
                  return v.SetOrReturn(parser_->ParseSourceInfo());
                }},
        keyword_variant);
    return absl::OkStatus();
  }

  const absl::flat_hash_map<std::string, BValue>& name_to_bvalue_;
  Type* node_type_;
  Parser* parser_;

  std::vector<std::string> mandatory_keywords_;
  absl::flat_hash_map<std::string, std::unique_ptr<KeywordVariant>> keywords_;
};

absl::StatusOr<int64_t> Parser::ParseInt64() {
  XLS_ASSIGN_OR_RETURN(Token literal,
                       scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
  return literal.GetValueInt64();
}

absl::StatusOr<bool> Parser::ParseBool() {
  XLS_ASSIGN_OR_RETURN(Token literal,
                       scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
  return literal.GetValueBool();
}

absl::StatusOr<std::string> Parser::ParseIdentifier(TokenPos* pos) {
  XLS_ASSIGN_OR_RETURN(Token token,
                       scanner_.PopTokenOrError(LexicalTokenType::kIdent));
  if (pos != nullptr) {
    *pos = token.pos();
  }
  return token.value();
}

absl::StatusOr<std::string> Parser::ParseQuotedString(TokenPos* pos) {
  XLS_ASSIGN_OR_RETURN(
      Token token, scanner_.PopTokenOrError(LexicalTokenType::kQuotedString));
  if (pos != nullptr) {
    *pos = token.pos();
  }
  std::string unescaped;
  if (!absl::CUnescape(token.value(), &unescaped)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid escaped string @ %s", token.pos().ToHumanString()));
  }
  return unescaped;
}

absl::StatusOr<BValue> Parser::ParseAndResolveIdentifier(
    const absl::flat_hash_map<std::string, BValue>& name_to_value) {
  TokenPos start_pos;
  XLS_ASSIGN_OR_RETURN(std::string identifier, ParseIdentifier(&start_pos));
  auto it = name_to_value.find(identifier);
  if (it == name_to_value.end()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Referred to a name @ %s that was not previously defined: \"%s\"",
        start_pos.ToHumanString(), identifier));
  }
  return it->second;
}

absl::StatusOr<Value> Parser::ParseValueInternal(
    std::optional<Type*> expected_type) {
  int64_t value_nodes = 0;
  int64_t value_flat_bits = 0;
  std::vector<ValueParseFrame> stack;
  std::optional<Type*> next_type = expected_type;
  bool parsing_next = true;
  std::optional<Value> completed;

  while (true) {
    if (parsing_next) {
      XLS_ASSIGN_OR_RETURN(Token peek, scanner_.PeekToken());
      const TokenPos start_pos = peek.pos();
      if (limits_.type_limits.max_value_nodes.has_value()) {
        ++value_nodes;
        if (value_nodes > *limits_.type_limits.max_value_nodes) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Literal value exceeds maximum value nodes %d @ %s",
              *limits_.type_limits.max_value_nodes, start_pos.ToHumanString()));
        }
      }
      if (limits_.package_limits.max_total_literal_value_nodes.has_value()) {
        if (total_literal_value_nodes_ >=
            *limits_.package_limits.max_total_literal_value_nodes) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Total literal value nodes exceeds maximum %d @ %s",
              *limits_.package_limits.max_total_literal_value_nodes,
              start_pos.ToHumanString()));
        }
        ++total_literal_value_nodes_;
      }

      TypeKind type_kind;
      int64_t bit_count = 0;
      if (next_type.has_value()) {
        type_kind = next_type.value()->kind();
        bit_count = next_type.value()->IsBits()
                        ? next_type.value()->AsBitsOrDie()->bit_count()
                        : 0;
      } else if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword)) {
        if (scanner_.TryDropKeyword("token")) {
          // A "typed" value of type token is just "token", the same as an
          // "untyped" value so produce the Value directly.
          completed = Value::Token();
          parsing_next = false;
          continue;
        }
        type_kind = TypeKind::kBits;
        XLS_ASSIGN_OR_RETURN(bit_count, ParseBitsTypeAndReturnWidth());
        XLS_RETURN_IF_ERROR(
            scanner_.DropTokenOrError(LexicalTokenType::kColon));
      } else if (scanner_.PeekTokenIs(LexicalTokenType::kBracketOpen)) {
        type_kind = TypeKind::kArray;
      } else {
        type_kind = TypeKind::kTuple;
      }

      if (bit_count < 0) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Invalid bit count: %d @ %s", bit_count,
                            start_pos.ToHumanString()));
      }

      if (type_kind == TypeKind::kBits) {
        XLS_RETURN_IF_ERROR(CheckBitWidthLimit(bit_count, start_pos));
        std::optional<int64_t> remaining_bit_budget;
        auto tighten_budget = [&](int64_t budget) {
          remaining_bit_budget = remaining_bit_budget.has_value()
                                     ? std::min(*remaining_bit_budget, budget)
                                     : budget;
        };
        if (limits_.type_limits.max_flat_bits.has_value()) {
          int64_t remaining_flat_bits =
              *limits_.type_limits.max_flat_bits - value_flat_bits;
          if (bit_count > remaining_flat_bits) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Literal value exceeds maximum flat bits %d @ %s",
                *limits_.type_limits.max_flat_bits, start_pos.ToHumanString()));
          }
          tighten_budget(remaining_flat_bits);
          value_flat_bits += bit_count;
        }
        if (limits_.package_limits.max_total_literal_bits.has_value()) {
          int64_t remaining_literal_bits =
              *limits_.package_limits.max_total_literal_bits -
              total_literal_bits_;
          if (bit_count > remaining_literal_bits) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Total literal bit count exceeds maximum %d @ %s",
                *limits_.package_limits.max_total_literal_bits,
                start_pos.ToHumanString()));
          }
          tighten_budget(remaining_literal_bits);
          total_literal_bits_ += bit_count;
        }
        XLS_ASSIGN_OR_RETURN(Token literal, scanner_.PopTokenOrError(
                                                LexicalTokenType::kLiteral));
        XLS_ASSIGN_OR_RETURN(
            ParsedTokenBits parsed,
            ParseTokenBits(literal, bit_count, remaining_bit_budget));
        if (parsed.bits.bit_count() > bit_count) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Value %s is not representable in %d bits @ %s", literal.value(),
              bit_count, literal.pos().ToHumanString()));
        }
        completed = parsed.is_negative
                        ? Value(bits_ops::SignExtend(parsed.bits, bit_count))
                        : Value(bits_ops::ZeroExtend(parsed.bits, bit_count));
        parsing_next = false;
        continue;
      }

      if (type_kind == TypeKind::kToken) {
        XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("token"));
        completed = Value::Token();
        parsing_next = false;
        continue;
      }

      if (type_kind == TypeKind::kArray || type_kind == TypeKind::kTuple) {
        XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
            type_kind == TypeKind::kArray ? LexicalTokenType::kBracketOpen
                                          : LexicalTokenType::kParenOpen));
        stack.push_back(ValueParseFrame{
            .kind = type_kind,
            .expected_type = next_type,
            .start_pos = start_pos,
        });
        parsing_next = false;
        continue;
      }

      return absl::InvalidArgumentError(
          absl::StrFormat("Unsupported type %s", TypeKindToString(type_kind)));
    }

    if (completed.has_value()) {
      if (stack.empty()) {
        return std::move(*completed);
      }
      stack.back().values.push_back(std::move(*completed));
      completed.reset();
    }

    ValueParseFrame& frame = stack.back();
    const bool is_array = frame.kind == TypeKind::kArray;
    if (scanner_.TryDropToken(is_array ? LexicalTokenType::kBracketClose
                                       : LexicalTokenType::kParenClose)) {
      if (is_array) {
        XLS_ASSIGN_OR_RETURN(completed, Value::Array(frame.values));
      } else {
        completed = Value::Tuple(frame.values);
      }
      stack.pop_back();
      continue;
    }

    const int64_t next_depth = static_cast<int64_t>(stack.size());
    if (limits_.type_limits.max_depth.has_value() &&
        next_depth > *limits_.type_limits.max_depth) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Literal nesting depth exceeds maximum %d @ %s",
          *limits_.type_limits.max_depth, frame.start_pos.ToHumanString()));
    }
    if (!frame.values.empty()) {
      XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
          LexicalTokenType::kComma,
          is_array ? "',' in array literal" : "',' in tuple literal"));
    }
    std::optional<Type*> element_type = std::nullopt;
    if (frame.expected_type.has_value()) {
      if (is_array) {
        ArrayType* array_type = frame.expected_type.value()->AsArrayOrDie();
        if (static_cast<int64_t>(frame.values.size()) >= array_type->size()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Too many elements in array literal; expected %d @ %s",
              array_type->size(), frame.start_pos.ToHumanString()));
        }
        element_type = array_type->element_type();
      } else {
        TupleType* tuple_type = frame.expected_type.value()->AsTupleOrDie();
        if (static_cast<int64_t>(frame.values.size()) >= tuple_type->size()) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Too many elements in tuple literal; expected %d @ %s",
              tuple_type->size(), frame.start_pos.ToHumanString()));
        }
        element_type = tuple_type->element_type(frame.values.size());
      }
    }
    next_type = element_type;
    parsing_next = true;
  }
}

absl::StatusOr<std::vector<Value>> Parser::ParseCommaSeparatedValues(
    Type* type) {
  std::vector<Value> values;
  do {
    XLS_ASSIGN_OR_RETURN(Value value, ParseValueInternal(type));
    values.push_back(value);
  } while (scanner_.TryDropToken(LexicalTokenType::kComma));
  return values;
}

absl::StatusOr<std::vector<BValue>> Parser::ParseNameList(
    const absl::flat_hash_map<std::string, BValue>& name_to_value) {
  XLS_RETURN_IF_ERROR(
      scanner_.DropTokenOrError(LexicalTokenType::kBracketOpen));
  std::vector<BValue> result;
  bool must_end = false;
  while (true) {
    if (must_end) {
      XLS_RETURN_IF_ERROR(
          scanner_.DropTokenOrError(LexicalTokenType::kBracketClose));
      break;
    }
    if (scanner_.TryDropToken(LexicalTokenType::kBracketClose)) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(BValue value,
                         ParseAndResolveIdentifier(name_to_value));
    result.push_back(value);
    must_end = !scanner_.TryDropToken(LexicalTokenType::kComma);
  }
  return result;
}

absl::StatusOr<SourceInfo> Parser::ParseSourceInfo() {
  XLS_RETURN_IF_ERROR(
      scanner_.DropTokenOrError(LexicalTokenType::kBracketOpen));
  SourceInfo result;
  bool must_end = false;
  while (true) {
    if (must_end) {
      XLS_RETURN_IF_ERROR(
          scanner_.DropTokenOrError(LexicalTokenType::kBracketClose));
      break;
    }
    if (scanner_.TryDropToken(LexicalTokenType::kBracketClose)) {
      break;
    }

    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    XLS_ASSIGN_OR_RETURN(Token fileno,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kComma));
    XLS_ASSIGN_OR_RETURN(Token lineno,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kComma));
    XLS_ASSIGN_OR_RETURN(Token colno,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

    XLS_ASSIGN_OR_RETURN(int64_t fileno_value, fileno.GetValueInt64());
    XLS_ASSIGN_OR_RETURN(int64_t lineno_value, lineno.GetValueInt64());
    XLS_ASSIGN_OR_RETURN(int64_t colno_value, colno.GetValueInt64());
    result.locations.push_back(SourceLocation(
        Fileno(fileno_value), Lineno(lineno_value), Colno(colno_value)));
    must_end = !scanner_.TryDropToken(LexicalTokenType::kComma);
  }
  SourceInfo copied = result;
  return result;
}

absl::StatusOr<BValue> Parser::BuildBinaryOrUnaryOp(Op op, BuilderBase* fb,
                                                    SourceInfo* loc,
                                                    std::string_view node_name,
                                                    ArgParser* arg_parser) {
  std::vector<BValue> operands;

  if (IsOpClass<BinOp>(op)) {
    XLS_ASSIGN_OR_RETURN(operands, arg_parser->Run(2));
    return fb->AddBinOp(op, operands[0], operands[1], *loc, node_name);
  }

  if (IsOpClass<UnOp>(op)) {
    XLS_ASSIGN_OR_RETURN(operands, arg_parser->Run(1));
    return fb->AddUnOp(op, operands[0], *loc, node_name);
  }

  if (IsOpClass<CompareOp>(op)) {
    XLS_ASSIGN_OR_RETURN(operands, arg_parser->Run(2));
    return fb->AddCompareOp(op, operands[0], operands[1], *loc, node_name);
  }

  if (IsOpClass<NaryOp>(op)) {
    XLS_ASSIGN_OR_RETURN(operands, arg_parser->Run(ArgParser::kVariadic));
    return fb->AddNaryOp(op, operands, *loc, node_name);
  }

  if (IsOpClass<BitwiseReductionOp>(op)) {
    XLS_ASSIGN_OR_RETURN(operands, arg_parser->Run(1));
    return fb->AddBitwiseReductionOp(op, operands[0], *loc, node_name);
  }

  return absl::InvalidArgumentError(absl::StrFormat(
      "Invalid operation name for IR parsing: \"%s\"", OpToString(op)));
}

namespace {

// Splits node names of the form (.*)\.([0-9]+) into the string and integer
// components and returns them. For example, "add.42" will be returned
// as {"add", 42}. If the name does not match the pattern then nullopt is
// returned.
struct SplitName {
  std::string op_name;
  int64_t node_id;
};
std::optional<SplitName> SplitNodeName(std::string_view name) {
  std::vector<std::string_view> pieces = absl::StrSplit(name, '.');
  if (pieces.empty()) {
    return std::nullopt;
  }
  int64_t result;
  if (!absl::SimpleAtoi(pieces.back(), &result)) {
    return std::nullopt;
  }
  pieces.pop_back();
  return SplitName{.op_name = absl::StrJoin(pieces, "."), .node_id = result};
}

absl::StatusOr<BlockBuilder*> CastToBlockBuilderOrError(
    BuilderBase* base_builder, std::string_view error_message, TokenPos pos) {
  if (BlockBuilder* bb = dynamic_cast<BlockBuilder*>(base_builder)) {
    return bb;
  }
  return absl::InvalidArgumentError(
      absl::StrFormat("%s @ %s", error_message, pos.ToHumanString()));
}

absl::StatusOr<Proc*> GetEffectiveProcOrError(BuilderBase* builder,
                                              std::string_view error_message,
                                              TokenPos pos) {
  if (auto* pb = dynamic_cast<ProcBuilder*>(builder)) {
    return pb->proc();
  }
  if (auto* sbb = dynamic_cast<ScheduledBlockBuilder*>(builder)) {
    FunctionBase* source =
        absl::down_cast<ScheduledBlock*>(sbb->block())->source();
    if (source != nullptr && source->IsProc()) {
      return absl::down_cast<Proc*>(source);
    }
  }
  return absl::InvalidArgumentError(
      absl::StrFormat("%s @ %s", error_message, pos.ToHumanString()));
}

bool HasSendChannelRef(const Proc* proc, std::string_view name) {
  if (proc->is_new_style_proc()) {
    return proc->HasChannelInterface(name, ChannelDirection::kSend);
  }
  return proc->package()->HasChannelWithName(name);
}

bool HasReceiveChannelRef(const Proc* proc, std::string_view name) {
  if (proc->is_new_style_proc()) {
    return proc->HasChannelInterface(name, ChannelDirection::kReceive);
  }
  return proc->package()->HasChannelWithName(name);
}

}  // namespace

// Reassign IDs of nodes which were *not* explicitly assigned in the IR (e.g.,
// `id=42`).
/* static */ absl::Status Parser::SetUnassignedNodeIds(
    Package* package, std::optional<FunctionBase*> scope,
    std::optional<int64_t> max_node_id) {
  auto assign_functionbase_node_ids = [&](FunctionBase* f) -> absl::Status {
    for (Node* node : f->nodes()) {
      if (node->id() == kUnassignedNodeId) {
        int64_t next_id = package->next_node_id();
        if (next_id == std::numeric_limits<int64_t>::max()) {
          return absl::InvalidArgumentError(
              "Package next_node_id overflowed INT64_MAX while assigning "
              "unassigned node IDs");
        }
        if (max_node_id.has_value() && next_id > *max_node_id) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Assigned node id %d exceeds maximum %d", next_id, *max_node_id));
        }
        // SetId increments the package's next_node_id under the hood.
        node->SetId(next_id);
      }
    }
    return absl::OkStatus();
  };
  if (scope.has_value()) {
    return assign_functionbase_node_ids(scope.value());
  }
  for (FunctionBase* f : package->GetFunctionBases()) {
    XLS_RETURN_IF_ERROR(assign_functionbase_node_ids(f));
  }
  return absl::OkStatus();
}

absl::StatusOr<BValue> Parser::ParseNode(
    BuilderBase* fb, absl::flat_hash_map<std::string, BValue>* name_to_value) {
  // <output_name>: <type> = op(...)
  XLS_ASSIGN_OR_RETURN(
      Token output_name,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "node output name"));

  Package* package = fb->function()->package();
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kColon));
  XLS_ASSIGN_OR_RETURN(Type * type, ParseType(package));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kEquals));
  XLS_ASSIGN_OR_RETURN(
      Token op_token,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "operator"));

  XLS_ASSIGN_OR_RETURN(Op op, StringToOp(op_token.value()));
  if (op != Op::kParam &&
      package->next_node_id() == std::numeric_limits<int64_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Package next_node_id overflowed INT64_MAX @ %s",
                        output_name.pos().ToHumanString()));
  }

  ArgParser arg_parser(*name_to_value, type, this);
  SourceInfo* loc =
      arg_parser.AddOptionalKeywordArg<SourceInfo>("pos", SourceInfo());
  std::optional<int64_t>* id_attribute =
      arg_parser.AddOptionalKeywordArg<int64_t>("id");
  BValue bvalue;

  std::optional<SplitName> split_name = SplitNodeName(output_name.value());
  // If output_name has the form <op>.<id> (e.g, "add.42"), then no name
  // should be given when constructing the node as the name is autogenerated
  // (the node has no meaningful given name). Otherwise, output_name is the
  // name of the node.
  std::string node_name = split_name.has_value() ? "" : output_name.value();

  std::vector<BValue> operands;
  switch (op) {
    case Op::kBitSlice: {
      int64_t* start = arg_parser.AddKeywordArg<int64_t>("start");
      int64_t* width = arg_parser.AddKeywordArg<int64_t>("width");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      XLS_RETURN_IF_ERROR(CheckBitWidthLimit(*width, op_token.pos()));
      bvalue = fb->BitSlice(operands[0], *start, *width, *loc, node_name);
      break;
    }
    case Op::kDynamicBitSlice: {
      int64_t* width = arg_parser.AddKeywordArg<int64_t>("width");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      XLS_RETURN_IF_ERROR(CheckBitWidthLimit(*width, op_token.pos()));
      bvalue = fb->DynamicBitSlice(operands[0], operands[1], *width, *loc,
                                   node_name);
      break;
    }
    case Op::kConcat: {
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(ArgParser::kVariadic));
      if (limits_.type_limits.max_bit_width.has_value() ||
          limits_.type_limits.max_flat_bits.has_value()) {
        int64_t total_bits = 0;
        for (const BValue& operand : operands) {
          if (operand.valid() && operand.GetType()->IsBits()) {
            int64_t w = operand.GetType()->AsBitsOrDie()->bit_count();
            if (limits_.type_limits.max_bit_width.has_value() &&
                (w < 0 ||
                 w > *limits_.type_limits.max_bit_width - total_bits)) {
              return absl::InvalidArgumentError(absl::StrFormat(
                  "Concat output bit width exceeds maximum %d @ %s",
                  *limits_.type_limits.max_bit_width,
                  op_token.pos().ToHumanString()));
            }
            if (limits_.type_limits.max_flat_bits.has_value() &&
                (w < 0 ||
                 w > *limits_.type_limits.max_flat_bits - total_bits)) {
              return absl::InvalidArgumentError(absl::StrFormat(
                  "Concat output bit width exceeds maximum flat bits %d @ %s",
                  *limits_.type_limits.max_flat_bits,
                  op_token.pos().ToHumanString()));
            }
            total_bits += w;
          }
        }
      }
      bvalue = fb->Concat(operands, *loc, node_name);
      break;
    }
    case Op::kLiteral: {
      Value* value = arg_parser.AddKeywordArg<Value>("value");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      bvalue = fb->Literal(*value, *loc, node_name);
      break;
    }
    case Op::kMap: {
      IdentifierString* to_apply_name =
          arg_parser.AddKeywordArg<IdentifierString>("to_apply");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      XLS_ASSIGN_OR_RETURN(Function * to_apply,
                           package->GetFunction(to_apply_name->value));
      if (operands[0].GetType()->IsArray() &&
          to_apply->return_value() != nullptr) {
        XLS_RETURN_IF_ERROR(CheckArrayTypeLimits(
            operands[0].GetType()->AsArrayOrDie()->size(),
            to_apply->return_value()->GetType(), op_token.pos()));
      }
      bvalue = fb->Map(operands[0], to_apply, *loc, node_name);
      break;
    }
    case Op::kParam: {
      // TODO(meheff): Params should not appear in the body of the
      // function. This is currently required because we have no way of
      // returning a param value otherwise.
      IdentifierString* param_name =
          arg_parser.AddKeywordArg<IdentifierString>("name");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      auto it = name_to_value->find(param_name->value);
      if (it == name_to_value->end()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Referred to parameter name that hadn't yet been "
                            "defined: %s @ %s",
                            param_name->value, op_token.pos().ToHumanString()));
      }
      bvalue = it->second;
      break;
    }
    case Op::kStateRead: {
      IdentifierString* state_element_name =
          arg_parser.AddKeywordArg<IdentifierString>("state_element");
      std::optional<BValue>* predicate =
          arg_parser.AddOptionalKeywordArg<BValue>("predicate");
      std::optional<QuotedString>* label =
          arg_parser.AddOptionalKeywordArg<QuotedString>("label");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      XLS_ASSIGN_OR_RETURN(
          Proc * proc, GetEffectiveProcOrError(
                           fb, "state_read operations only supported in procs",
                           op_token.pos()));
      std::optional<StateElement*> state_element =
          proc->MaybeGetStateElementByName(state_element_name->value);
      if (!state_element.has_value()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Referred to state_element name that hadn't yet been "
            "defined: %s @ %s",
            state_element_name->value, op_token.pos().ToHumanString()));
      }

      // If an implicit state read already exists, delete it.
      auto it = name_to_value->find(state_element_name->value);
      if (it != name_to_value->end()) {
        Node* old_read = it->second.node();
        name_to_value->erase(it);
        XLS_RETURN_IF_ERROR(old_read->function_base()->RemoveNode(old_read));
      }

      if (auto* pb = dynamic_cast<ProcBuilder*>(fb)) {
        bvalue = pb->StateRead(BStateElement(*state_element, pb), *predicate,
                               label->has_value()
                                   ? std::make_optional(label->value().value)
                                   : std::nullopt,
                               *loc);
      } else if (auto* sbb = dynamic_cast<ScheduledBlockBuilder*>(fb)) {
        bvalue = sbb->StateRead(BStateElement(*state_element), *predicate,
                                label->has_value()
                                    ? std::make_optional(label->value().value)
                                    : std::nullopt,
                                *loc);
      }

      if (!node_name.empty()) {
        bvalue.SetName(node_name);
      }
      break;
    }
    case Op::kNext: {
      XLS_ASSIGN_OR_RETURN(
          Proc * proc,
          GetEffectiveProcOrError(fb, "next operations only supported in procs",
                                  op_token.pos()));
      std::optional<BValue>* state_read =
          arg_parser.AddOptionalKeywordArg<BValue>("param");
      std::optional<IdentifierString>* state_element =
          arg_parser.AddOptionalKeywordArg<IdentifierString>("state_element");
      BValue* value = arg_parser.AddKeywordArg<BValue>("value");
      std::optional<BValue>* predicate =
          arg_parser.AddOptionalKeywordArg<BValue>("predicate");
      std::optional<QuotedString>* label =
          arg_parser.AddOptionalKeywordArg<QuotedString>("label");
      std::optional<std::string> label_string;
      if (label->has_value()) {
        label_string = label->value().value;
      }
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      if (state_read->has_value() && state_element->has_value()) {
        return absl::InvalidArgumentError(
            "next_value cannot specify both 'param' (StateRead) and "
            "'state_element'");
      }
      if (!state_read->has_value() && !state_element->has_value()) {
        return absl::InvalidArgumentError(
            "next_value must specify either 'param' (StateRead) or "
            "'state_element'");
      }
      if (state_read->has_value()) {
        bvalue = fb->Next(state_read->value(), *value, *predicate, label_string,
                          *loc, node_name);
      } else {
        if (!proc->HasStateElement(state_element->value().value)) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "State element '%s' not found for next_value @ %s",
              state_element->value().value, op_token.pos().ToHumanString()));
        }
        XLS_ASSIGN_OR_RETURN(
            StateElement * state_element,
            proc->GetStateElementByName(state_element->value().value));
        bvalue = fb->Next(
            BStateElement(state_element, dynamic_cast<ProcBuilder*>(fb)),
            *value, *predicate, label_string, *loc, node_name);
      }
      break;
    }
    case Op::kCountedFor: {
      int64_t* trip_count = arg_parser.AddKeywordArg<int64_t>("trip_count");
      int64_t* stride = arg_parser.AddOptionalKeywordArg<int64_t>("stride", 1);
      IdentifierString* body_name =
          arg_parser.AddKeywordArg<IdentifierString>("body");
      std::vector<BValue>* invariant_args =
          arg_parser.AddOptionalKeywordArg<std::vector<BValue>>(
              "invariant_args", /*default_value=*/{});
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      XLS_ASSIGN_OR_RETURN(Function * body,
                           package->GetFunction(body_name->value));
      bvalue = fb->CountedFor(operands[0], *trip_count, *stride, body,
                              *invariant_args, *loc, node_name);
      break;
    }
    case Op::kOneHot: {
      bool* lsb_prio = arg_parser.AddKeywordArg<bool>("lsb_prio");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      if (operands[0].GetType()->IsBits()) {
        int64_t arg_bits = operands[0].GetType()->AsBitsOrDie()->bit_count();
        if (limits_.type_limits.max_bit_width.has_value() &&
            arg_bits >= *limits_.type_limits.max_bit_width) {
          return absl::InvalidArgumentError(
              absl::StrFormat("OneHot output bit width exceeds maximum %d @ %s",
                              *limits_.type_limits.max_bit_width,
                              op_token.pos().ToHumanString()));
        }
        if (limits_.type_limits.max_flat_bits.has_value() &&
            arg_bits >= *limits_.type_limits.max_flat_bits) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "OneHot output bit width exceeds maximum flat bits %d @ %s",
              *limits_.type_limits.max_flat_bits,
              op_token.pos().ToHumanString()));
        }
      }
      bvalue =
          fb->OneHot(operands[0], *lsb_prio ? LsbOrMsb::kLsb : LsbOrMsb::kMsb,
                     *loc, node_name);
      break;
    }
    case Op::kOneHotSel: {
      std::vector<BValue>* case_args =
          arg_parser.AddKeywordArg<std::vector<BValue>>("cases");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      if (case_args->empty()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Expected at least 1 case @ %s", op_token.pos().ToHumanString()));
      }
      bvalue = fb->OneHotSelect(operands[0], *case_args, *loc, node_name);
      break;
    }
    case Op::kPrioritySel: {
      std::vector<BValue>* case_args =
          arg_parser.AddKeywordArg<std::vector<BValue>>("cases");
      BValue* default_value = arg_parser.AddKeywordArg<BValue>("default");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      bvalue = fb->PrioritySelect(operands[0], *case_args, *default_value, *loc,
                                  node_name);
      break;
    }
    case Op::kSel: {
      std::vector<BValue>* case_args =
          arg_parser.AddKeywordArg<std::vector<BValue>>("cases");
      std::optional<BValue>* default_value =
          arg_parser.AddOptionalKeywordArg<BValue>("default");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      if (case_args->empty() && !default_value->has_value()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Expected at least 1 case or a default value @ %s",
                            op_token.pos().ToHumanString()));
      }
      bvalue =
          fb->Select(operands[0], *case_args, *default_value, *loc, node_name);
      break;
    }
    case Op::kTuple: {
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(ArgParser::kVariadic));
      std::vector<Type*> operand_types;
      operand_types.reserve(operands.size());
      for (const BValue& operand : operands) {
        operand_types.push_back(operand.GetType());
      }
      XLS_RETURN_IF_ERROR(CheckTupleTypeLimits(operand_types, op_token.pos()));
      bvalue = fb->Tuple(operands, *loc, node_name);
      break;
    }
    case Op::kAfterAll: {
      if (!type->IsToken()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Expected token type @ %s", op_token.pos().ToHumanString()));
      }
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(ArgParser::kVariadic));
      bvalue = fb->AfterAll(operands, *loc, node_name);
      break;
    }
    case Op::kMinDelay: {
      if (!type->IsToken()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Expected token type @ %s", op_token.pos().ToHumanString()));
      }
      int64_t* delay = arg_parser.AddKeywordArg<int64_t>("delay");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      bvalue = fb->MinDelay(operands[0], *delay, *loc, node_name);
      break;
    }
    case Op::kArray: {
      if (!type->IsArray()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Expected array type @ %s", op_token.pos().ToHumanString()));
      }
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(ArgParser::kVariadic));
      XLS_RETURN_IF_ERROR(CheckArrayTypeLimits(
          static_cast<int64_t>(operands.size()),
          type->AsArrayOrDie()->element_type(), op_token.pos()));
      bvalue = fb->Array(operands, type->AsArrayOrDie()->element_type(), *loc,
                         node_name);
      break;
    }
    case Op::kTupleIndex: {
      int64_t* index = arg_parser.AddKeywordArg<int64_t>("index");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      if (!operands[0].GetType()->IsTuple()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "tuple_index operand is not a tuple; got %s @ %s",
            operands[0].GetType()->ToString(), op_token.pos().ToHumanString()));
      }
      bvalue = fb->TupleIndex(operands[0], *index, *loc, node_name);
      break;
    }
    case Op::kArrayIndex: {
      std::vector<BValue>* index_args =
          arg_parser.AddKeywordArg<std::vector<BValue>>("indices");
      std::optional<bool>* assumed_in_bounds =
          arg_parser.AddOptionalKeywordArg<bool>("assumed_in_bounds");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      bvalue =
          fb->ArrayIndex(operands[0], *index_args,
                         assumed_in_bounds->value_or(false), *loc, node_name);
      break;
    }
    case Op::kArrayUpdate: {
      std::vector<BValue>* index_args =
          arg_parser.AddKeywordArg<std::vector<BValue>>("indices");
      std::optional<bool>* assumed_in_bounds =
          arg_parser.AddOptionalKeywordArg<bool>("assumed_in_bounds");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      bvalue =
          fb->ArrayUpdate(operands[0], operands[1], *index_args,
                          assumed_in_bounds->value_or(false), *loc, node_name);
      break;
    }
    case Op::kArrayConcat: {
      // fb->ArrayConcat will check that all operands are of an array
      // type and that all concat'ed arrays have the same element type.
      //
      // for now, just check that type is an Array
      if (!type->IsArray()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Expected array type @ %s, got %s",
                            op_token.pos().ToHumanString(), type->ToString()));
      }

      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(ArgParser::kVariadic));
      Type* elem_type = nullptr;
      int64_t total_size = 0;
      bool all_matching_arrays = !operands.empty();
      for (const BValue& operand : operands) {
        if (!operand.GetType()->IsArray()) {
          all_matching_arrays = false;
          break;
        }
        ArrayType* arr_type = operand.GetType()->AsArrayOrDie();
        if (elem_type == nullptr) {
          elem_type = arr_type->element_type();
        } else if (elem_type != arr_type->element_type()) {
          all_matching_arrays = false;
          break;
        }
        if (arr_type->size() >
            std::numeric_limits<int64_t>::max() - total_size) {
          return absl::InvalidArgumentError(
              absl::StrFormat("Array concat size overflows int64_t @ %s",
                              op_token.pos().ToHumanString()));
        }
        total_size += arr_type->size();
      }
      if (all_matching_arrays && elem_type != nullptr) {
        XLS_RETURN_IF_ERROR(
            CheckArrayTypeLimits(total_size, elem_type, op_token.pos()));
      }
      bvalue = fb->ArrayConcat(operands, *loc, node_name);
      break;
    }
    case Op::kArraySlice: {
      int64_t* width = arg_parser.AddKeywordArg<int64_t>("width");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      if (*width > 0 && operands[0].GetType()->IsArray()) {
        XLS_RETURN_IF_ERROR(CheckArrayTypeLimits(
            *width, operands[0].GetType()->AsArrayOrDie()->element_type(),
            op_token.pos()));
      }
      bvalue =
          fb->ArraySlice(operands[0], operands[1], *width, *loc, node_name);
      break;
    }
    case Op::kInvoke: {
      IdentifierString* to_apply_name =
          arg_parser.AddKeywordArg<IdentifierString>("to_apply");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(ArgParser::kVariadic));
      XLS_ASSIGN_OR_RETURN(Function * to_apply,
                           package->GetFunction(to_apply_name->value));
      bvalue = fb->Invoke(operands, to_apply, *loc, node_name);
      break;
    }
    case Op::kZeroExt:
    case Op::kSignExt: {
      int64_t* new_bit_count =
          arg_parser.AddKeywordArg<int64_t>("new_bit_count");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      if (type->IsBits() &&
          type->AsBitsOrDie()->bit_count() != *new_bit_count) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Extend op has an annotated type %s that differs "
                            "from its new_bit_count annotation %d.",
                            type->ToString(), *new_bit_count));
      }
      XLS_RETURN_IF_ERROR(CheckBitWidthLimit(*new_bit_count, op_token.pos()));
      bvalue =
          op == Op::kZeroExt
              ? fb->ZeroExtend(operands[0], *new_bit_count, *loc, node_name)
              : fb->SignExtend(operands[0], *new_bit_count, *loc, node_name);
      break;
    }
    case Op::kEncode: {
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      bvalue = fb->Encode(operands[0], *loc, node_name);
      break;
    }
    case Op::kDecode: {
      int64_t* width = arg_parser.AddKeywordArg<int64_t>("width");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      if (type->IsBits() && type->AsBitsOrDie()->bit_count() != *width) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Decode op has an annotated type %s that differs "
                            "from its width annotation %d.",
                            type->ToString(), *width));
      }
      XLS_RETURN_IF_ERROR(CheckBitWidthLimit(*width, op_token.pos()));
      bvalue = fb->Decode(operands[0], *width, *loc, node_name);
      break;
    }
    case Op::kSMul:
    case Op::kUMul: {
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      if (!type->IsBits()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s op has annotated type %s, but it should be a bits type.",
            OpToString(op), type->ToString()));
      }
      bvalue =
          fb->AddArithOp(op, operands[0], operands[1],
                         type->AsBitsOrDie()->bit_count(), *loc, node_name);
      break;
    }
    case Op::kSMulp:
    case Op::kUMulp: {
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      if (!type->IsTuple()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s op has annotated type %s, but it should be a tuple.",
            OpToString(op), type->ToString()));
      }
      auto element_types = type->AsTupleOrDie()->element_types();
      if (element_types.size() != 2) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "%s op has annotated type with %d elements, should be 2.",
            OpToString(op), element_types.size()));
      }
      if (!element_types.at(0)->IsBits()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("%s op has tuple type with element %s, but it "
                            "should be a bits type.",
                            OpToString(op), element_types.at(0)->ToString()));
      }
      if (!element_types.at(1)->IsBits()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("%s op has tuple type with element %s, but it "
                            "should be a bits type.",
                            OpToString(op), element_types.at(1)->ToString()));
      }
      if (!element_types.at(0)->AsBitsOrDie()->IsEqualTo(
              element_types.at(1)->AsBitsOrDie())) {
        return absl::InvalidArgumentError(
            absl::StrFormat("%s op has a tuple type with elements (%s, %s) "
                            "that do not have the same type.",
                            OpToString(op), element_types.at(0)->ToString(),
                            element_types.at(1)->ToString()));
      }

      bvalue = fb->AddPartialProductOp(op, operands[0], operands[1],
                                       element_types.at(0)->GetFlatBitCount(),
                                       *loc, node_name);
      break;
    }
    case Op::kReceive: {
      XLS_ASSIGN_OR_RETURN(Proc * proc,
                           GetEffectiveProcOrError(
                               fb, "receive operations only supported in procs",
                               op_token.pos()));
      std::optional<BValue>* predicate =
          arg_parser.AddOptionalKeywordArg<BValue>("predicate");
      IdentifierString* channel_name =
          arg_parser.AddKeywordArg<IdentifierString>("channel");
      bool* is_blocking = arg_parser.AddOptionalKeywordArg<bool>(
          "blocking", /*default_value=*/true);
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      // Get the channel from the package.
      if (!HasReceiveChannelRef(proc, channel_name->value)) {
        if (!HasSendChannelRef(proc, channel_name->value)) {
          return absl::InvalidArgumentError(
              absl::StrFormat("No such channel `%s`", channel_name->value));
        }
        return absl::InvalidArgumentError(absl::StrFormat(
            "Cannot receive on channel `%s`", channel_name->value));
      }
      ReceiveChannelRef channel_ref;
      Type* channel_type;
      if (proc->is_new_style_proc()) {
        XLS_ASSIGN_OR_RETURN(
            channel_ref, proc->GetReceiveChannelInterface(channel_name->value));
        channel_type = std::get<ReceiveChannelInterface*>(channel_ref)->type();
      } else {
        XLS_ASSIGN_OR_RETURN(channel_ref,
                             package->GetChannel(channel_name->value));
        channel_type = std::get<Channel*>(channel_ref)->type();
      }

      bool type_matches = false;
      if (type->IsTuple()) {
        const TupleType* tuple_type = type->AsTupleOrDie();
        if (*is_blocking) {
          type_matches =
              tuple_type->size() == 2 &&
              tuple_type->element_type(0) == package->GetTokenType() &&
              tuple_type->element_type(1) == channel_type;
        } else {
          type_matches =
              tuple_type->size() == 3 &&
              tuple_type->element_type(0) == package->GetTokenType() &&
              tuple_type->element_type(1) == channel_type &&
              tuple_type->element_type(2) == package->GetBitsType(1);
        }
      }
      if (!type_matches) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Receive op type is type: %s. Expected: (%s, %s%s)",
            type->ToString(), package->GetTokenType()->ToString(),
            channel_type->ToString(), *is_blocking ? "" : ", bits[1]"));
      }
      if (predicate->has_value()) {
        if (*is_blocking) {
          bvalue = fb->ReceiveIf(BReceiveChannelRef(channel_ref), operands[0],
                                 predicate->value(), *loc, node_name);
        } else {
          bvalue = fb->ReceiveIfNonBlocking(BReceiveChannelRef(channel_ref),
                                            operands[0], predicate->value(),
                                            *loc, node_name);
        }
      } else {
        if (*is_blocking) {
          bvalue = fb->Receive(BReceiveChannelRef(channel_ref), operands[0],
                               *loc, node_name);
        } else {
          bvalue = fb->ReceiveNonBlocking(BReceiveChannelRef(channel_ref),
                                          operands[0], *loc, node_name);
        }
      }
      break;
    }
    case Op::kSend: {
      XLS_ASSIGN_OR_RETURN(
          Proc * proc,
          GetEffectiveProcOrError(fb, "send operations only supported in procs",
                                  op_token.pos()));
      std::optional<BValue>* predicate =
          arg_parser.AddOptionalKeywordArg<BValue>("predicate");
      IdentifierString* channel_name =
          arg_parser.AddKeywordArg<IdentifierString>("channel");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      // Get the channel from the package.
      if (!HasSendChannelRef(proc, channel_name->value)) {
        if (!HasReceiveChannelRef(proc, channel_name->value)) {
          return absl::InvalidArgumentError(
              absl::StrFormat("No such channel `%s`", channel_name->value));
        }
        return absl::InvalidArgumentError(absl::StrFormat(
            "Cannot send on channel `%s`", channel_name->value));
      }
      SendChannelRef channel_ref;
      if (proc->is_new_style_proc()) {
        XLS_ASSIGN_OR_RETURN(
            channel_ref, proc->GetSendChannelInterface(channel_name->value));
      } else {
        XLS_ASSIGN_OR_RETURN(channel_ref,
                             package->GetChannel(channel_name->value));
      }
      if (predicate->has_value()) {
        bvalue = fb->SendIf(BSendChannelRef(channel_ref), operands[0],
                            predicate->value(), operands[1], *loc, node_name);
      } else {
        bvalue = fb->Send(BSendChannelRef(channel_ref), operands[0],
                          operands[1], *loc, node_name);
      }
      break;
    }
    case Op::kAssert: {
      QuotedString* message = arg_parser.AddKeywordArg<QuotedString>("message");
      std::optional<QuotedString>* label =
          arg_parser.AddOptionalKeywordArg<QuotedString>("label");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      std::optional<std::string> label_string;
      if (label->has_value()) {
        label_string = label->value().value;
      }
      bvalue = fb->Assert(operands[0], operands[1], message->value,
                          label_string, *loc, node_name);
      break;
    }
    case Op::kTrace: {
      QuotedString* format_string =
          arg_parser.AddKeywordArg<QuotedString>("format");
      std::vector<BValue>* data_operands =
          arg_parser.AddKeywordArg<std::vector<BValue>>("data_operands");
      std::optional<int64_t>* verbosity =
          arg_parser.AddOptionalKeywordArg<int64_t>("verbosity");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      XLS_ASSIGN_OR_RETURN(std::vector<FormatStep> format,
                           ParseFormatString(format_string->value));
      if (verbosity->has_value() && verbosity->value() < 0) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Verbosity must be >= 0: got %d", verbosity->value()));
      }
      bvalue = fb->Trace(operands[0], operands[1], *data_operands, format,
                         verbosity->value_or(0), *loc, node_name);
      break;
    }
    case Op::kCover: {
      QuotedString* label = arg_parser.AddKeywordArg<QuotedString>("label");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      bvalue = fb->Cover(operands[0], label->value, *loc, node_name);
      break;
    }
    case Op::kBitSliceUpdate: {
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/3));
      bvalue = fb->BitSliceUpdate(operands[0], operands[1], operands[2], *loc,
                                  node_name);
      break;
    }
    case Op::kInputPort: {
      XLS_ASSIGN_OR_RETURN(
          BlockBuilder * bb,
          CastToBlockBuilderOrError(
              fb, "input_port operations only supported in blocks",
              op_token.pos()));
      IdentifierString* name =
          arg_parser.AddKeywordArg<IdentifierString>("name");
      std::optional<QuotedString>* sv_type =
          arg_parser.AddOptionalKeywordArg<QuotedString>("sv_type");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      bvalue = bb->InputPort(name->value, type, *loc);
      if (!bvalue.valid()) {
        XLS_RETURN_IF_ERROR(fb->GetError());
        return absl::InvalidArgumentError(absl::StrFormat(
            "Failed to build input_port @ %s", op_token.pos().ToHumanString()));
      }

      std::optional<std::string> sv_type_string;
      if (sv_type->has_value()) {
        sv_type_string = sv_type->value().value;
      }
      bvalue.node()->As<InputPort>()->set_system_verilog_type(sv_type_string);
      break;
    }
    case Op::kOutputPort: {
      XLS_ASSIGN_OR_RETURN(
          BlockBuilder * bb,
          CastToBlockBuilderOrError(
              fb, "output_port operations only supported in blocks",
              op_token.pos()));
      IdentifierString* name =
          arg_parser.AddKeywordArg<IdentifierString>("name");
      std::optional<QuotedString>* sv_type =
          arg_parser.AddOptionalKeywordArg<QuotedString>("sv_type");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      bvalue = bb->OutputPort(name->value, operands[0], *loc);
      if (!bvalue.valid()) {
        XLS_RETURN_IF_ERROR(fb->GetError());
        return absl::InvalidArgumentError(
            absl::StrFormat("Failed to build output_port @ %s",
                            op_token.pos().ToHumanString()));
      }

      std::optional<std::string> sv_type_string;
      if (sv_type->has_value()) {
        sv_type_string = sv_type->value().value;
      }
      bvalue.node()->As<OutputPort>()->set_system_verilog_type(sv_type_string);
      break;
    }
    case Op::kRegisterRead: {
      XLS_ASSIGN_OR_RETURN(
          BlockBuilder * bb,
          CastToBlockBuilderOrError(
              fb, "register_read operations only supported in blocks",
              op_token.pos()));
      IdentifierString* register_name =
          arg_parser.AddKeywordArg<IdentifierString>("register");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      absl::StatusOr<Register*> register_status =
          bb->block()->GetRegister(register_name->value);
      if (!register_status.ok()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("No such register named %s", register_name->value));
      }
      bvalue = bb->RegisterRead(register_status.value(), *loc, node_name);
      break;
    }
    case Op::kRegisterWrite: {
      XLS_ASSIGN_OR_RETURN(
          BlockBuilder * bb,
          CastToBlockBuilderOrError(
              fb, "register_write operations only supported in blocks",
              op_token.pos()));
      IdentifierString* register_name =
          arg_parser.AddKeywordArg<IdentifierString>("register");
      std::optional<BValue>* load_enable =
          arg_parser.AddOptionalKeywordArg<BValue>("load_enable");
      std::optional<BValue>* reset =
          arg_parser.AddOptionalKeywordArg<BValue>("reset");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      absl::StatusOr<Register*> register_status =
          bb->block()->GetRegister(register_name->value);
      if (!register_status.ok()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("No such register named %s", register_name->value));
      }
      bvalue = bb->RegisterWrite(register_status.value(), operands[0],
                                 *load_enable, *reset, *loc, node_name);
      break;
    }
    case Op::kGate: {
      std::optional<IdentifierString>* gate_type_str =
          arg_parser.AddOptionalKeywordArg<IdentifierString>("gate_type");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/2));
      if (gate_type_str->has_value()) {
        XLS_ASSIGN_OR_RETURN(GateType gate_type,
                             ParseGateType(gate_type_str->value().value));
        bvalue = fb->Gate(operands[0], operands[1], gate_type, *loc, node_name);
      } else {
        bvalue = fb->Gate(operands[0], operands[1], *loc, node_name);
      }
      break;
    }
    case Op::kInstantiationInput: {
      XLS_ASSIGN_OR_RETURN(
          BlockBuilder * bb,
          CastToBlockBuilderOrError(
              fb, "instantiation_input operations only supported in blocks",
              op_token.pos()));
      IdentifierString* instantiation_name =
          arg_parser.AddKeywordArg<IdentifierString>("instantiation");
      IdentifierString* port_name =
          arg_parser.AddKeywordArg<IdentifierString>("port_name");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/1));
      absl::StatusOr<Instantiation*> instantiation_status =
          bb->block()->GetInstantiation(instantiation_name->value);
      if (!instantiation_status.ok()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "No instantiation named `%s`", instantiation_name->value));
      }
      bvalue =
          bb->InstantiationInput(instantiation_status.value(), port_name->value,
                                 operands[0], *loc, node_name);
      break;
    }
    case Op::kInstantiationOutput: {
      XLS_ASSIGN_OR_RETURN(
          BlockBuilder * bb,
          CastToBlockBuilderOrError(
              fb, "instantiation_output operations only supported in blocks",
              op_token.pos()));
      IdentifierString* instantiation_name =
          arg_parser.AddKeywordArg<IdentifierString>("instantiation");
      IdentifierString* port_name =
          arg_parser.AddKeywordArg<IdentifierString>("port_name");
      XLS_ASSIGN_OR_RETURN(operands, arg_parser.Run(/*arity=*/0));
      absl::StatusOr<Instantiation*> instantiation_status =
          bb->block()->GetInstantiation(instantiation_name->value);
      if (!instantiation_status.ok()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "No instantiation named `%s`", instantiation_name->value));
      }
      bvalue = bb->InstantiationOutput(instantiation_status.value(),
                                       port_name->value, *loc, node_name);
      break;
    }
    default:
      XLS_ASSIGN_OR_RETURN(
          bvalue, BuildBinaryOrUnaryOp(op, fb, loc, node_name, &arg_parser));
  }

  if (!bvalue.valid()) {
    XLS_RETURN_IF_ERROR(fb->GetError());
    return absl::InvalidArgumentError(
        absl::StrFormat("Failed to build %s node @ %s", OpToString(op),
                        op_token.pos().ToHumanString()));
  }

  // Verify name is unique. Skip Params & StateReads because these nodes are
  // already added to the name_to_value map during function signature parsing.
  if (name_to_value->contains(output_name.value()) &&
      !bvalue.node()->OpIn({Op::kParam, Op::kStateRead})) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Name '%s' has already been defined @ %s",
                        output_name.value(), op_token.pos().ToHumanString()));
  }

  (*name_to_value)[output_name.value()] = bvalue;

  Node* node = bvalue.node();

  // Verify that the type of the newly constructed node matches the parsed
  // type.
  if (type != node->GetType()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Declared type %s does not match expected type %s @ %s",
                        type->ToString(), node->GetType()->ToString(),
                        op_token.pos().ToHumanString()));
  }

  if (id_attribute->has_value()) {
    XLS_RETURN_IF_ERROR(ValidateNodeId(id_attribute->value(), op_token.pos()));
  } else {
    node->SetId(kUnassignedNodeId);
  }

  if (split_name.has_value()) {
    // If the name is a generated from opcode and id (e.g., "add.42") then
    // verify the opcode and id attribute (if given) match then set the id.
    XLS_RETURN_IF_ERROR(ValidateNodeId(split_name->node_id, op_token.pos(),
                                       /*allow_zero=*/true));
    if (id_attribute->has_value() &&
        id_attribute->value() != split_name->node_id) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "The id '%d' in node name %s does not match the id '%d' "
          "specified as an attribute @ %s",
          split_name->node_id, output_name.value(), id_attribute->value(),
          op_token.pos().ToHumanString()));
    }
    node->SetId(split_name->node_id);
    if (split_name->op_name != OpToString(node->op())) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "The substring '%s' in node name %s does not match the node op "
          "'%s' @ %s",
          split_name->op_name, output_name.value(), OpToString(node->op()),
          op_token.pos().ToHumanString()));
    }
  } else {
    // Otherwise, the output_name is a non-generated name. Verify a name
    // was assigned to the op. OK to XLS_RET_CHECK as a mismatch here is an
    // error in the parser not in the input file.
    XLS_RET_CHECK(node->HasAssignedName()) << node->ToString();
    // Also set the ID to the attribute ID (if given).
    if (id_attribute->has_value()) {
      node->SetId(id_attribute->value());
    }
  }
  return bvalue;
}

absl::StatusOr<Register*> Parser::ParseRegister(Block* block) {
  // A register declaration has the following form, for example (without reset):
  //
  //   reg foo(bits[32])
  //
  // With reset:
  //
  //   reg foo(bits[32], reset_value=42)
  XLS_ASSIGN_OR_RETURN(
      Token reg_name,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "register name"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
  XLS_ASSIGN_OR_RETURN(Type * reg_type, ParseType(block->package()));
  // Parse optional reset attributes and pos.
  std::optional<Value> reset_value;
  SourceInfo loc;
  if (scanner_.TryDropToken(LexicalTokenType::kComma)) {
    absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
    handlers["reset_value"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(reset_value, ParseValueInternal(reg_type));
      return absl::OkStatus();
    };
    handlers["pos"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(loc, ParseSourceInfo());
      return absl::OkStatus();
    };
    XLS_RETURN_IF_ERROR(ParseKeywordArguments(handlers));
  }
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

  XLS_ASSIGN_OR_RETURN(
      Register * reg,
      block->AddRegister(reg_name.value(), reg_type, reset_value, loc));
  if (reg->name() != reg_name.value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Register already exists with name %s", reg_name.value()));
  }
  return reg;
}

absl::StatusOr<ProcInstantiation*> Parser::ParseProcInstantiation(Proc* proc) {
  // A proc instantiation declaration has the following forms:
  //
  //   proc_instantiation foo(ch0, ch1, proc=my_proc);
  //
  // When this function is called, the token `proc_instantiation` should already
  // have been popped.
  XLS_ASSIGN_OR_RETURN(
      Token instantiation_name,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "instantiation name"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));

  std::vector<std::string> channel_arg_names;
  // Parse channels arguments first.
  do {
    if (scanner_.PeekNthTokenIs(1, LexicalTokenType::kEquals)) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(Token channel_name,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent,
                                                  "channel reference name"));
    channel_arg_names.push_back(channel_name.value());
  } while (scanner_.TryDropToken(LexicalTokenType::kComma));

  // Then parse keyword arguments.
  absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;

  std::optional<Proc*> instantiated_proc;
  handlers["proc"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token instantiated_proc_name,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    instantiated_proc =
        proc->package()->TryGetProc(instantiated_proc_name.value());
    if (!instantiated_proc.has_value()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "No such proc '%s' @ %s", instantiated_proc_name.value(),
          instantiated_proc_name.pos().ToHumanString()));
    }
    if (!(*instantiated_proc)->is_new_style_proc()) {
      instantiated_proc = std::nullopt;
      return absl::InvalidArgumentError(absl::StrFormat(
          "Proc `%s` is not a new style proc and cannot be instantiated @ %s",
          instantiated_proc_name.value(),
          instantiated_proc_name.pos().ToHumanString()));
    }
    return absl::OkStatus();
  };
  XLS_RETURN_IF_ERROR(ParseKeywordArguments(handlers,
                                            /*mandatory_keywords=*/{"proc"}));

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

  // Convert channel names to ChannelInterfaces and create the instantiation.
  if (channel_arg_names.size() !=
      instantiated_proc.value()->interface().size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Proc `%s` expects %d channel arguments, got %d @ %s",
        instantiated_proc.value()->name(),
        instantiated_proc.value()->interface().size(), channel_arg_names.size(),
        instantiation_name.pos().ToHumanString()));
  }

  std::vector<ChannelInterface*> channel_args;
  for (int64_t i = 0; i < channel_arg_names.size(); ++i) {
    ChannelInterface* interface_channel =
        instantiated_proc.value()->interface()[i];
    if (!proc->HasChannelInterface(channel_arg_names[i],
                                   interface_channel->direction())) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "No such %s channel `%s` for proc instantiation arg "
          "%d in proc instantiation `%s` @ %s",
          ChannelDirectionToString(interface_channel->direction()),
          channel_arg_names[i], i, instantiation_name.value(),
          instantiation_name.pos().ToHumanString()));
    }
    XLS_ASSIGN_OR_RETURN(
        ChannelInterface * channel_arg,
        proc->GetChannelInterface(channel_arg_names[i],
                                  interface_channel->direction()));
    channel_args.push_back(channel_arg);
  }

  return proc->AddProcInstantiation(instantiation_name.value(), channel_args,
                                    instantiated_proc.value());
};

absl::StatusOr<Instantiation*> Parser::ParseInstantiation(Block* block) {
  // A instantiation declaration has the following forms:
  //
  //   instantiation foo(kind=block, block=bar)
  XLS_ASSIGN_OR_RETURN(
      Token instantiation_name,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "instantiation name"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));

  absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;

  std::optional<InstantiationKind> kind;
  handlers["kind"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token kind_token,
                         scanner_.PopKeywordOrIdentToken("instantiation kind"));
    absl::StatusOr<InstantiationKind> kind_status =
        StringToInstantiationKind(kind_token.value());
    if (!kind_status.ok()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid instantiation kind `%s` @ %s", kind_token.value(),
          kind_token.pos().ToHumanString()));
    }
    kind = kind_status.value();
    return absl::OkStatus();
  };

  std::optional<Block*> instantiated_block;
  handlers["block"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token instantiated_block_name,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    instantiated_block =
        block->package()->TryGetBlock(instantiated_block_name.value());
    if (!instantiated_block.has_value()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "No such block '%s' @ %s", instantiated_block_name.value(),
          instantiated_block_name.pos().ToHumanString()));
    }
    return absl::OkStatus();
  };

  std::optional<Type*> data_type;
  handlers["data_type"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(data_type, ParseType(block->package()));
    return absl::OkStatus();
  };

  std::optional<int64_t> depth;
  handlers["depth"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token depth_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(depth, depth_token.GetValueInt64());
    return absl::OkStatus();
  };

  std::optional<bool> bypass;
  handlers["bypass"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token bypass_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(bypass, bypass_token.GetValueBool());
    return absl::OkStatus();
  };

  std::optional<bool> register_push_outputs;
  handlers["register_push_outputs"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token register_push_outputs_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(register_push_outputs,
                         register_push_outputs_token.GetValueBool());
    return absl::OkStatus();
  };

  std::optional<bool> register_pop_outputs;
  handlers["register_pop_outputs"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token register_pop_outputs_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(register_pop_outputs,
                         register_pop_outputs_token.GetValueBool());
    return absl::OkStatus();
  };

  std::optional<std::string> channel;
  handlers["channel"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token channel_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    channel = channel_token.value();
    return absl::OkStatus();
  };

  std::optional<std::string> fifo_wrapper;
  handlers["fifo_wrapper"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token wrapper_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    fifo_wrapper = wrapper_token.value();
    return absl::OkStatus();
  };

  XLS_RETURN_IF_ERROR(ParseKeywordArguments(handlers,
                                            /*mandatory_keywords=*/{"kind"}));

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

  struct Field {
    bool should_have = false;
    bool does_have = false;
    std::string name;
    static Field MustHave(bool has_value, std::string field_name) {
      return Field{.should_have = true,
                   .does_have = has_value,
                   .name = std::move(field_name)};
    }

    static Field MustNotHave(bool has_value, std::string field_name) {
      return Field{.should_have = false,
                   .does_have = has_value,
                   .name = std::move(field_name)};
    }
  };
  auto check_fields = [&instantiation_name](
                          absl::Span<Field const> fields,
                          std::string_view instantiation) -> absl::Status {
    for (const auto& field : fields) {
      if (!field.should_have && field.does_have) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Instantiated %s must not specify %s @ %s.", instantiation,
            field.name, instantiation_name.pos().ToHumanString()));
      }
      if (field.should_have && !field.does_have) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Instantiated %s must specify %s @ %s.", instantiation, field.name,
            instantiation_name.pos().ToHumanString()));
      }
    }
    return absl::OkStatus();
  };

  if (kind.value() == InstantiationKind::kBlock) {
    XLS_RETURN_IF_ERROR(check_fields(
        {
            Field::MustNotHave(data_type.has_value(), "data_type"),
            Field::MustNotHave(depth.has_value(), "depth"),
            Field::MustNotHave(bypass.has_value(), "bypass"),
            Field::MustNotHave(register_push_outputs.has_value(),
                               "register_push_outputs"),
            Field::MustNotHave(register_pop_outputs.has_value(),
                               "register_pop_outputs"),
            Field::MustNotHave(channel.has_value(), "channel"),
            Field::MustHave(instantiated_block.has_value(),
                            "instantiated_block"),
        },
        "block"));
    return block->AddBlockInstantiation(instantiation_name.value(),
                                        instantiated_block.value());
  }

  if (kind.value() == InstantiationKind::kFifo) {
    XLS_RETURN_IF_ERROR(check_fields(
        {
            Field::MustNotHave(instantiated_block.has_value(), "block"),
            Field::MustHave(data_type.has_value(), "data_type"),
            Field::MustHave(depth.has_value(), "depth"),
            Field::MustHave(bypass.has_value(), "bypass"),
            Field::MustHave(register_push_outputs.has_value(),
                            "register_push_outputs"),
            Field::MustHave(register_pop_outputs.has_value(),
                            "register_pop_outputs"),
        },
        "fifo"));
    return block->AddFifoInstantiation(
        instantiation_name.value(),
        FifoConfig(/*depth=*/*depth,
                   /*bypass=*/*bypass,
                   /*register_push_outputs=*/*register_push_outputs,
                   /*register_pop_outputs=*/*register_pop_outputs,
                   /*fifo_wrapper=*/fifo_wrapper),
        *data_type, channel);
  }

  return absl::InvalidArgumentError(
      absl::StrFormat("Unsupported instantiation kind `%s` @ %s",
                      InstantiationKindToString(kind.value()),
                      instantiation_name.pos().ToHumanString()));
}

absl::StatusOr<Parser::BodyResult> Parser::ParseBody(
    BuilderBase* fb, absl::flat_hash_map<std::string, BValue>* name_to_value,
    Package* package, bool scheduled) {
  std::optional<BValue> return_value;
  std::optional<std::vector<BValue>> next_state;
  std::vector<ChannelInterface*> channel_interfaces;
  while (!scanner_.PeekTokenIs(LexicalTokenType::kCurlClose)) {
    XLS_ASSIGN_OR_RETURN(Token peek, scanner_.PeekToken());

    // Handle register, instantiation and channel constructs.
    if (scanner_.TryDropKeyword("reg")) {
      if (!fb->function()->IsBlock()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("reg keyword only supported in blocks @ %s",
                            peek.pos().ToHumanString()));
      }
      XLS_RETURN_IF_ERROR(
          ParseRegister(fb->function()->AsBlockOrDie()).status());
      continue;
    }
    if (scanner_.TryDropKeyword("instantiation")) {
      if (!fb->function()->IsBlock()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "instantiation keyword only supported in blocks @ %s",
            peek.pos().ToHumanString()));
      }
      XLS_RETURN_IF_ERROR(
          ParseInstantiation(fb->function()->AsBlockOrDie()).status());
      continue;
    }
    if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword) &&
        scanner_.PeekToken()->value() == "chan") {
      if (!fb->function()->IsProc()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("chan keyword only supported in procs @ %s",
                            peek.pos().ToHumanString()));
      }
      Proc* proc = fb->function()->AsProcOrDie();
      if (!proc->is_new_style_proc()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Channels can only be declared in new-style procs @ %s",
            peek.pos().ToHumanString()));
      }
      XLS_RETURN_IF_ERROR(
          ParseChannel(package, /*outer_attributes=*/{}, proc).status());
      continue;
    }
    if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword) &&
        scanner_.PeekToken()->value() == "chan_interface") {
      if (!fb->function()->IsProc()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "chan_interface keyword only supported in procs @ %s",
            peek.pos().ToHumanString()));
      }
      Proc* proc = fb->function()->AsProcOrDie();
      if (!proc->is_new_style_proc()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Channel interfaces can only be declared in new-style procs @ %s",
            peek.pos().ToHumanString()));
      }
      XLS_ASSIGN_OR_RETURN(ChannelInterface * interface,
                           ParseChannelInterface(package, proc));
      channel_interfaces.push_back(interface);
      continue;
    }
    if (scanner_.TryDropKeyword("proc_instantiation")) {
      if (!fb->function()->IsProc()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "proc_instantiation keyword only supported in procs @ %s",
            peek.pos().ToHumanString()));
      }
      Proc* proc = fb->function()->AsProcOrDie();
      if (!proc->is_new_style_proc()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Proc instantiations can only be declared in new-style procs @ %s",
            peek.pos().ToHumanString()));
      }
      XLS_RETURN_IF_ERROR(ParseProcInstantiation(proc).status());
      continue;
    }
    if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword) &&
        scanner_.PeekToken()->value() == "stage") {
      if (!scheduled) {
        return absl::InvalidArgumentError(
            "stage keyword not supported in unscheduled entities");
      }

      XLS_ASSIGN_OR_RETURN(
          Stage stage, ParseScheduledStage(fb, name_to_value, &return_value));

      if (auto* scheduled_pb = dynamic_cast<ScheduledProcBuilder*>(fb)) {
        absl::down_cast<ScheduledProc*>(scheduled_pb->proc())->AddStage(stage);
      } else {
        // Note that blocks use `controlled_stage` rather than `stage`.
        XLS_RET_CHECK(dynamic_cast<ScheduledFunctionBuilder*>(fb) != nullptr);
        absl::down_cast<ScheduledFunction*>(fb->function())->AddStage(stage);
      }
      continue;
    }
    if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword) &&
        scanner_.PeekToken()->value() == "controlled_stage") {
      ScheduledBlockBuilder* bb = dynamic_cast<ScheduledBlockBuilder*>(fb);
      if (bb == nullptr) {
        return absl::InvalidArgumentError(
            "controlled_stage keyword is only allowed in scheduled blocks");
      }
      XLS_RETURN_IF_ERROR(ParseControlledStage(bb, name_to_value, package));
      continue;
    }
    if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword) &&
        scanner_.PeekToken()->value() == "source") {
      ScheduledBlockBuilder* bb = dynamic_cast<ScheduledBlockBuilder*>(fb);
      if (bb == nullptr) {
        return absl::InvalidArgumentError(
            "source keyword is only allowed in scheduled blocks");
      }
      std::unique_ptr<FunctionBase> source;
      scanner_.PopToken();
      XLS_ASSIGN_OR_RETURN(peek, scanner_.PeekToken());
      if (peek.type() == LexicalTokenType::kKeyword && peek.value() == "fn") {
        XLS_ASSIGN_OR_RETURN(
            Function * source_fn,
            ParseFunction(package, /*outer_attributes=*/{}, &source));
        XLS_RET_CHECK(source_fn->return_value() == nullptr);
        for (Param* param : source_fn->params()) {
          name_to_value->emplace(param->name(), bb->SourceNode(param));
        }
      } else if (peek.type() == LexicalTokenType::kKeyword &&
                 peek.value() == "proc") {
        XLS_ASSIGN_OR_RETURN(
            Proc * source_proc,
            ParseProc(package, /*outer_attributes=*/{}, &source));
        // TODO: Clean this up once we require explicit StateRead
        // nodes, since they'll added to name_to_value when the IR is parsed.
        for (Node* node : source_proc->nodes()) {
          if (node->Is<StateRead>()) {
            StateRead* read = node->As<StateRead>();
            name_to_value->emplace(read->GetName(), bb->SourceNode(read));
          }
        }
      } else {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Invalid source for scheduled_block: %s", peek.value()));
      }
      bb->SetSource(std::move(source));
      continue;
    }
    if (scanner_.PeekTokenIs(LexicalTokenType::kKeyword) &&
        scanner_.PeekToken()->value() == "ret" &&
        dynamic_cast<ScheduledBlockBuilder*>(fb) != nullptr) {
      scanner_.PopToken();
      ScheduledBlockBuilder* bb = dynamic_cast<ScheduledBlockBuilder*>(fb);
      XLS_ASSIGN_OR_RETURN(Token source_ret_name,
                           scanner_.PopTokenOrError(LexicalTokenType::kIdent,
                                                    "return value name"));
      if (bb->block()->source() == nullptr ||
          !bb->block()->source()->IsFunction()) {
        return absl::InvalidArgumentError(
            "ret in scheduled_block is only valid with a function source");
      }
      const auto it = name_to_value->find(source_ret_name.value());
      if (it == name_to_value->end()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Source return value was undefined: ", source_ret_name.value()));
      }
      bb->SetSourceReturnValue(it->second.node());
      continue;
    }

    // Handle "ret" or "next" depending on whether this is a Function or a Proc.
    bool saw_ret = scanner_.TryDropKeyword("ret");
    bool saw_next = !saw_ret && scanner_.TryDropKeyword("next");
    if ((saw_ret && return_value.has_value()) ||
        (saw_next && next_state.has_value())) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "More than one ret/next found @ %s", peek.pos().ToHumanString()));
    }

    if (saw_next) {
      if (!fb->function()->IsProc()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("next keyword only supported in procs @ %s",
                            peek.pos().ToHumanString()));
      }

      // Parse 'next' statement:
      //  next (next_state0, next_state1, ...)
      XLS_RETURN_IF_ERROR(
          scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));

      next_state = std::vector<BValue>();

      // TODO: Remove this once fully transitioned over to `next_value` nodes.
      if (!scanner_.PeekTokenIs(LexicalTokenType::kParenClose)) {
        do {
          XLS_ASSIGN_OR_RETURN(
              Token next_state_name,
              scanner_.PopTokenOrError(LexicalTokenType::kIdent,
                                       "proc next state name"));
          if (!name_to_value->contains(next_state_name.value())) {
            return absl::InvalidArgumentError(absl::StrFormat(
                "Proc next state name @ %s  was not previously defined: \"%s\"",
                next_state_name.pos().ToHumanString(),
                next_state_name.value()));
          }
          next_state->push_back(name_to_value->at(next_state_name.value()));
        } while (scanner_.TryDropToken(LexicalTokenType::kComma));
      }
      if (Proc* proc = fb->function()->AsProcOrDie();
          !next_state->empty() && !proc->next_values().empty()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Proc includes both next_value nodes (e.g., %s) and next-state "
            "values on its 'next' line; both cannot be used at the same time.",
            proc->next_values().front()->GetName()));
      }

      XLS_RETURN_IF_ERROR(
          scanner_.DropTokenOrError(LexicalTokenType::kParenClose));
      continue;
    }

    XLS_ASSIGN_OR_RETURN(BValue bvalue, ParseNode(fb, name_to_value));

    if (saw_ret) {
      if (!fb->function()->IsFunction()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("ret keyword only supported in functions @ %s",
                            peek.pos().ToHumanString()));
      }
      return_value = bvalue;
    }
  }

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlClose,
                                                "'}' at end of function body"));
  if (fb->function()->IsFunction()) {
    if (!return_value.has_value()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Expected 'ret' in function."));
    }
    return FunctionBodyResult{.return_value = return_value.value()};
  }

  if (fb->function()->IsProc()) {
    return ProcBodyResult{
        .next_state = next_state.value_or(std::vector<BValue>()),
        .declared_channel_interfaces = channel_interfaces};
  }

  XLS_RET_CHECK(fb->function()->IsBlock());
  return BlockBodyResult();
}

absl::StatusOr<std::pair<std::unique_ptr<FunctionBuilder>, Type*>>
Parser::ParseFunctionSignature(
    absl::flat_hash_map<std::string, BValue>* name_to_value, Package* package,
    bool scheduled) {
  XLS_ASSIGN_OR_RETURN(
      Token name,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "function name"));
  // The parser does its own verification so pass should_verify=false. This
  // enables the parser to parse and construct malformed IR for tests.
  std::unique_ptr<FunctionBuilder> fb;
  if (scheduled) {
    fb = std::make_unique<ScheduledFunctionBuilder>(name.value(), package,
                                                    /*should_verify=*/false);
  } else {
    fb = std::make_unique<FunctionBuilder>(name.value(), package,
                                           /*should_verify=*/false);
  }
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen,
                                                "'(' in function parameters"));
  XLS_ASSIGN_OR_RETURN(std::vector<TypedArgument> params,
                       Parser::ParseTypedArguments(package));
  for (const TypedArgument& param : params) {
    if (package->next_node_id() == std::numeric_limits<int64_t>::max()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Package next_node_id overflowed INT64_MAX @ %s",
                          param.token.pos().ToHumanString()));
    }
    BValue param_bvalue = fb->Param(param.name, param.type, param.loc);
    if (!param_bvalue.valid()) {
      return fb->GetError();
    }
    (*name_to_value)[param.name] = param_bvalue;
    param_bvalue.node()->SetId(param.id.value_or(kUnassignedNodeId));
  }
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenClose,
                                                "')' in function parameters"));

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kRightArrow,
                                                "'->' in function signature"));
  XLS_ASSIGN_OR_RETURN(Type * return_type, ParseType(package));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen,
                                                "start of function body"));
  return std::pair<std::unique_ptr<FunctionBuilder>, Type*>{std::move(fb),
                                                            return_type};
}

absl::StatusOr<std::unique_ptr<ProcBuilder>> Parser::ParseProcSignature(
    absl::flat_hash_map<std::string, BValue>* name_to_value, Package* package,
    bool scheduled) {
  // Proc definition begins with something like:
  //
  //   proc foo(tok: token, state0: bits[32], state1: bits[42], init={42, 33},
  //            non_synth={state1}) {
  //     ...
  //
  // OR for "new-style" procs with proc-scoped channels:
  //
  //   proc foo<in_ch: bits[32] in kind=streaming strictness=total_order,
  //            out_ch: bits[8] out kind=streaming strictness=total_order>
  //           (tok: token, state0: bits[32], state1: bits[42], init={42, 33}) {
  //     ...
  //
  // The signature being parsed by this method starts at the proc name and ends
  // with the open brace.
  XLS_ASSIGN_OR_RETURN(Token name, scanner_.PopTokenOrError(
                                       LexicalTokenType::kIdent, "proc name"));
  bool is_new_style_proc = false;
  struct ChannelInterfaceArg {
    std::string name;
    Type* type;
    ChannelDirection direction;
  };
  std::vector<ChannelInterfaceArg> channel_interfaces;
  if (scanner_.TryDropToken(LexicalTokenType::kLt)) {
    is_new_style_proc = true;
    if (!scanner_.TryDropToken(LexicalTokenType::kGt)) {
      do {
        XLS_ASSIGN_OR_RETURN(
            Token channel_name,
            scanner_.PopTokenOrError(LexicalTokenType::kIdent, "channel name"));
        XLS_RETURN_IF_ERROR(
            scanner_.DropTokenOrError(LexicalTokenType::kColon));
        XLS_ASSIGN_OR_RETURN(Type * type, ParseType(package));

        XLS_ASSIGN_OR_RETURN(Token direction_token,
                             scanner_.PopTokenOrError(LexicalTokenType::kIdent,
                                                      "channel direction"));
        ChannelDirection direction;
        if (direction_token.value() == "in") {
          direction = ChannelDirection::kReceive;
        } else if (direction_token.value() == "out") {
          direction = ChannelDirection::kSend;
        } else {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Invalid direction string `%s`, expected `in` or `out`",
              direction_token.value()));
        }

        channel_interfaces.push_back(
            ChannelInterfaceArg{.name = channel_name.value(),
                                .type = type,
                                .direction = direction});
      } while (scanner_.TryDropToken(LexicalTokenType::kComma));
      XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kGt));
    }
  }

  XLS_ASSIGN_OR_RETURN(Token open_paren,
                       scanner_.PopTokenOrError(LexicalTokenType::kParenOpen,
                                                "'(' in proc parameters"));

  XLS_ASSIGN_OR_RETURN(std::vector<TypedArgument> state_params,
                       Parser::ParseTypedArguments(package));

  absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
  std::vector<Value> init_values;
  handlers["init"] = [&]() -> absl::Status {
    // Parse "{VALUE, VALUE, ...}".
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen,
                                                  "start of init_values"));
    while (!scanner_.TryDropToken(LexicalTokenType::kCurlClose)) {
      if (!init_values.empty()) {
        XLS_RETURN_IF_ERROR(
            scanner_.DropTokenOrError(LexicalTokenType::kComma));
      }
      if (init_values.size() >= state_params.size()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Too many initial values given @ %s", name.pos().ToHumanString()));
      }
      XLS_ASSIGN_OR_RETURN(
          Value value,
          ParseValueInternal(state_params.at(init_values.size()).type));
      init_values.push_back(value);
    }
    return absl::OkStatus();
  };
  absl::flat_hash_set<std::string> non_synthesizable_states;
  handlers["non_synth"] = [&]() -> absl::Status {
    // Parse "{state1, state2, ...}"
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen,
                                                  "start of non_synth_states"));
    while (!scanner_.TryDropToken(LexicalTokenType::kCurlClose)) {
      if (!non_synthesizable_states.empty()) {
        XLS_RETURN_IF_ERROR(
            scanner_.DropTokenOrError(LexicalTokenType::kComma));
      }
      XLS_ASSIGN_OR_RETURN(
          Token state_name,
          scanner_.PopTokenOrError(LexicalTokenType::kIdent, "state name"));
      XLS_RET_CHECK(!non_synthesizable_states.contains(state_name.value()))
          << "multiple instances of state name: " << state_name.value();
      non_synthesizable_states.insert(state_name.value());
    }
    return absl::OkStatus();
  };

  std::vector<std::string> mandatory_keywords;
  if (!state_params.empty()) {
    // If the proc has a state element then an init field is required.
    mandatory_keywords.push_back("init");
  }
  XLS_RETURN_IF_ERROR(ParseKeywordArguments(handlers, mandatory_keywords));

  if (init_values.size() != state_params.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Too few initial values given, expected %d, got %d @ %s",
        state_params.size(), init_values.size(), name.pos().ToHumanString()));
  }

  XLS_ASSIGN_OR_RETURN(Token paren_close,
                       scanner_.PopTokenOrError(LexicalTokenType::kParenClose,
                                                "')' in proc parameters"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen,
                                                "start of proc body"));

  // The parser does its own verification so pass should_verify=false. This
  // enables the parser to parse and construct malformed IR for tests.
  std::unique_ptr<ProcBuilder> builder;
  if (is_new_style_proc) {
    if (scheduled) {
      builder = std::make_unique<ScheduledProcBuilder>(NewStyleProc(),
                                                       name.value(), package,
                                                       /*should_verify=*/false);
    } else {
      builder =
          std::make_unique<ProcBuilder>(NewStyleProc(), name.value(), package,
                                        /*should_verify=*/false);
    }
    for (const ChannelInterfaceArg& channel_interface : channel_interfaces) {
      if (channel_interface.direction == ChannelDirection::kReceive) {
        builder->AddInputChannel(channel_interface.name,
                                 channel_interface.type);
      } else {
        builder->AddOutputChannel(channel_interface.name,
                                  channel_interface.type);
      }
      XLS_RETURN_IF_ERROR(builder->GetError());
    }
  } else if (scheduled) {
    builder = std::make_unique<ScheduledProcBuilder>(name.value(), package,
                                                     /*should_verify=*/false);
  } else {
    builder = std::make_unique<ProcBuilder>(name.value(), package,
                                            /*should_verify=*/false);
  }
  for (int64_t i = 0; i < state_params.size(); ++i) {
    if (package->next_node_id() == std::numeric_limits<int64_t>::max()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Package next_node_id overflowed INT64_MAX @ %s",
                          state_params[i].token.pos().ToHumanString()));
    }
    bool non_synthesizable =
        non_synthesizable_states.contains(state_params[i].name);
    BValue param_bvalue =
        builder->ReadStateElement(state_params[i].name, init_values[i],
                                  non_synthesizable, state_params[i].loc);
    if (!param_bvalue.valid()) {
      return builder->GetError();
    }
    (*name_to_value)[state_params[i].name] = param_bvalue;
    param_bvalue.node()->SetId(state_params[i].id.value_or(kUnassignedNodeId));
  }

  return std::move(builder);
}

absl::StatusOr<Parser::BlockSignature> Parser::ParseBlockSignature(
    Package* package) {
  // A Block definition looks like:
  //
  //   block foo(clk: clock, a: bits[32], b: bits[32]) {
  //     ...
  //
  // The elements inside the parentheses are the ports and determine the order
  // of the ports in the emitted Verilog. These ports must have a corresponding
  // input_port or output_port node defined in the body of the block. A special
  // type `clock` defines the optional clock for the block.
  //
  // The signature being parsed by this method starts at the block name and ends
  // with the open brace.
  BlockSignature signature;
  XLS_ASSIGN_OR_RETURN(Token name, scanner_.PopTokenOrError(
                                       LexicalTokenType::kIdent, "block name"));
  signature.block_name = name.value();

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen,
                                                "'(' in block signature"));
  bool must_end = false;
  while (true) {
    if (must_end || scanner_.PeekTokenIs(LexicalTokenType::kParenClose)) {
      XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
          LexicalTokenType::kParenClose, "')' in block ports"));
      break;
    }
    XLS_ASSIGN_OR_RETURN(Token port_name,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kColon));
    Type* type = nullptr;
    if (!scanner_.TryDropKeyword("clock")) {
      XLS_ASSIGN_OR_RETURN(type, ParseType(package));
    }
    signature.ports.push_back(Port{port_name.value(), type});
    must_end = !scanner_.TryDropToken(LexicalTokenType::kComma);
  }

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen,
                                                "start of block body"));

  return std::move(signature);
}

absl::StatusOr<std::string> Parser::ParsePackageName() {
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("package"));
  // Package names are identifier-like tokens in IR text. All keywords are
  // contextual in this position and permitted as package names.
  XLS_ASSIGN_OR_RETURN(Token name_token,
                       scanner_.PopKeywordOrIdentToken("package name"));
  return name_token.value();
}

absl::Status Parser::ParseFileNumber(
    Package* package, absl::Span<const IrAttribute> outer_attributes) {
  if (!outer_attributes.empty()) {
    return absl::InvalidArgumentError(
        "Attributes are not supported on file number declarations.");
  }

  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse function; at EOF.");
  }
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("file_number"));
  XLS_ASSIGN_OR_RETURN(
      Token file_number_token,
      scanner_.PopTokenOrError(LexicalTokenType::kLiteral, "file number"));
  XLS_ASSIGN_OR_RETURN(
      Token file_path_token,
      scanner_.PopTokenOrError(LexicalTokenType::kQuotedString, "file path"));
  XLS_ASSIGN_OR_RETURN(int64_t file_number, file_number_token.GetValueInt64());
  if (file_number > std::numeric_limits<int32_t>::max()) {
    return absl::InternalError("file_number declaration might overflow");
  }
  package->SetFileno(Fileno(static_cast<int32_t>(file_number)),
                     file_path_token.value());
  return absl::OkStatus();
}

absl::StatusOr<Function*> Parser::ParseFunction(
    Package* package, absl::Span<const IrAttribute> outer_attributes,
    std::unique_ptr<FunctionBase>* overridden_dest) {
  return ParseFunctionInternal(package, outer_attributes, /*scheduled=*/false,
                               overridden_dest);
}

absl::StatusOr<Function*> Parser::ParseFunctionInternal(
    Package* package, absl::Span<const IrAttribute> outer_attributes,
    bool scheduled, std::unique_ptr<FunctionBase>* overridden_dest) {
  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse function; at EOF.");
  }

  XLS_RETURN_IF_ERROR(
      scanner_.DropKeywordOrError(scheduled ? "scheduled_fn" : "fn"));

  absl::flat_hash_map<std::string, BValue> name_to_value;
  XLS_ASSIGN_OR_RETURN(
      auto function_data,
      ParseFunctionSignature(&name_to_value, package, scheduled));
  FunctionBuilder* fb = function_data.first.get();
  if (overridden_dest != nullptr) {
    fb->OverrideDestination(overridden_dest);
  }

  Function* result = nullptr;
  if (overridden_dest == nullptr) {
    XLS_ASSIGN_OR_RETURN(BodyResult body_result,
                         ParseBody(fb, &name_to_value, package, scheduled));

    XLS_RET_CHECK(std::holds_alternative<FunctionBodyResult>(body_result));
    BValue return_value =
        std::get<FunctionBodyResult>(body_result).return_value;

    if (return_value.valid() &&
        return_value.node()->GetType() != function_data.second) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Type of return value %s does not match declared "
                          "function return type "
                          "%s",
                          return_value.node()->GetType()->ToString(),
                          function_data.second->ToString()));
    }

    // TODO(leary): 2019-02-19 Could be an empty function body, need to decide
    // what to do for those. Accept that the return value can be null and handle
    // everywhere?
    XLS_ASSIGN_OR_RETURN(result, fb->BuildWithReturnValue(return_value));
  } else {
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
        LexicalTokenType::kCurlClose, "'}' at end of function body"));
    XLS_ASSIGN_OR_RETURN(result, fb->BuildWithNoReturnValue());
  }

  for (const IrAttribute& attribute : outer_attributes) {
    XLS_RETURN_IF_ERROR(absl::visit(
        Visitor{[&](const InitiationInterval& ii) -> absl::Status {
                  result->SetInitiationInterval(ii.value);
                  return absl::OkStatus();
                },
                [&](const ForeignFunctionData& ffi) -> absl::Status {
                  // Dummy parse to make sure it is a valid template.
                  XLS_RETURN_IF_ERROR(
                      CodeTemplate::Create(ffi.code_template()).status());
                  result->SetForeignFunctionData(ffi);
                  return absl::OkStatus();
                },
                [&](const NonSynthMarker&) -> absl::Status {
                  result->set_non_synth(true);
                  return absl::OkStatus();
                },
                [&](const FuzzTestAttribute& fuzz_test_attr) -> absl::Status {
                  std::vector<AttributeData::Argument> args;
                  if (fuzz_test_attr.domains_proto_str.has_value()) {
                    xls::PackageInterfaceProto::Function function_proto;
                    if (!google::protobuf::TextFormat::ParseFromString(
                            *fuzz_test_attr.domains_proto_str,
                            &function_proto)) {
                      return absl::InvalidArgumentError(absl::StrFormat(
                          "Invalid FuzzTestDomain proto string: %s",
                          *fuzz_test_attr.domains_proto_str));
                    }
                    // TODO: davidplass - Typecheck against the function
                    // signature (at least for the correct # of parameters.)
                    args.push_back(AttributeData::StringKeyValueArgument{
                        .first = "domains",
                        .second = *fuzz_test_attr.domains_proto_str,
                        .is_backticked = true});
                  }
                  result->AddAttribute(
                      AttributeData(AttributeKind::kFuzzTest, std::move(args)));
                  return absl::OkStatus();
                },
                [&](const auto&) -> absl::Status {
                  return absl::InvalidArgumentError(absl::StrFormat(
                      "Invalid attribute for function: %s", attribute.name));
                }},
        attribute.payload));
  }

  return result;
}

absl::StatusOr<Proc*> Parser::ParseProc(
    Package* package, absl::Span<const IrAttribute> outer_attributes,
    std::unique_ptr<FunctionBase>* overridden_dest) {
  return ParseProcInternal(package, outer_attributes, /*scheduled=*/false,
                           overridden_dest);
}

absl::StatusOr<Proc*> Parser::ParseProcInternal(
    Package* package, absl::Span<const IrAttribute> outer_attributes,
    bool scheduled, std::unique_ptr<FunctionBase>* overridden_dest) {
  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse proc; at EOF.");
  }
  XLS_RETURN_IF_ERROR(
      scanner_.DropKeywordOrError(scheduled ? "scheduled_proc" : "proc"));

  absl::flat_hash_map<std::string, BValue> name_to_value;
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<ProcBuilder> pb,
                       ParseProcSignature(&name_to_value, package, scheduled));
  if (overridden_dest != nullptr) {
    pb->OverrideDestination(overridden_dest);
  }

  XLS_ASSIGN_OR_RETURN(BodyResult body_result,
                       ParseBody(pb.get(), &name_to_value, package, scheduled));

  XLS_RET_CHECK(std::holds_alternative<ProcBodyResult>(body_result));
  ProcBodyResult proc_body_result = std::get<ProcBodyResult>(body_result);

  if (!proc_body_result.next_state.empty()) {
    const int64_t next_count =
        static_cast<int64_t>(proc_body_result.next_state.size());
    const int64_t next_id = package->next_node_id();
    if (next_count > std::numeric_limits<int64_t>::max() - next_id) {
      return absl::InvalidArgumentError(
          "Package next_node_id overflowed INT64_MAX while building proc "
          "next-state nodes");
    }
    if (limits_.package_limits.max_node_id.has_value() &&
        (next_id > *limits_.package_limits.max_node_id ||
         next_count - 1 > *limits_.package_limits.max_node_id - next_id)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Assigned node id exceeds maximum %d while building proc next-state "
          "nodes",
          *limits_.package_limits.max_node_id));
    }
  }
  XLS_ASSIGN_OR_RETURN(Proc * proc, pb->Build(proc_body_result.next_state));

  for (const IrAttribute& attribute : outer_attributes) {
    if (std::holds_alternative<InitiationInterval>(attribute.payload)) {
      proc->SetInitiationInterval(
          std::get<InitiationInterval>(attribute.payload).value);
    } else {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid attribute for proc: %s", attribute.name));
    }
  }

  if (proc->is_new_style_proc()) {
    absl::flat_hash_set<std::pair<std::string_view, ChannelDirection>>
        declared_interface_set;
    for (ChannelInterface* interface :
         proc_body_result.declared_channel_interfaces) {
      auto [_, inserted] = declared_interface_set.insert(
          {interface->name(), interface->direction()});
      if (!inserted) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Multiple channel interfaces named `%s` with direction `%s` in "
            "proc "
            "`%s`",
            interface->name(), ChannelDirectionToString(interface->direction()),
            proc->name()));
      }
    }
    for (ChannelInterface* interface : proc->interface()) {
      if (!declared_interface_set.contains(
              {interface->name(), interface->direction()})) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Missing channel interface declaration named `%s` with direction "
            "`%s` in proc "
            "`%s`",
            interface->name(), ChannelDirectionToString(interface->direction()),
            proc->name()));
      }
    }
    for (Channel* channel : proc->channels()) {
      for (ChannelDirection direction :
           {ChannelDirection::kSend, ChannelDirection::kReceive}) {
        if (!declared_interface_set.contains({channel->name(), direction})) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Missing channel interface declaration named `%s` with direction "
              "`%s` in proc `%s`",
              channel->name(), ChannelDirectionToString(direction),
              proc->name()));
        }
      }
    }
  }
  return proc;
}

absl::StatusOr<Block*> Parser::ParseBlock(
    Package* package, absl::Span<const IrAttribute> outer_attributes) {
  return ParseBlockInternal(package, outer_attributes, /*scheduled=*/false);
}

absl::StatusOr<Block*> Parser::ParseBlockInternal(
    Package* package, absl::Span<const IrAttribute> outer_attributes,
    bool scheduled) {
  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse block; at EOF.");
  }
  XLS_RETURN_IF_ERROR(
      scanner_.DropKeywordOrError(scheduled ? "scheduled_block" : "block"));

  XLS_ASSIGN_OR_RETURN(BlockSignature signature, ParseBlockSignature(package));

  // Parse the inner attributes. These are handled below after the block is
  // constructed.
  XLS_ASSIGN_OR_RETURN(std::vector<IrAttribute> inner_attributes,
                       MaybeParseInnerAttributes(package));

  // The parser does its own verification so pass should_verify=false. This
  // enables the parser to parse and construct malformed IR for tests.
  std::unique_ptr<BlockBuilder> bb;
  if (scheduled) {
    bb = std::make_unique<ScheduledBlockBuilder>(signature.block_name, package,
                                                 /*should_verify=*/false);
  } else {
    bb = std::make_unique<BlockBuilder>(signature.block_name, package,
                                        /*should_verify=*/false);
  }

  absl::flat_hash_map<std::string, BValue> name_to_value;
  XLS_ASSIGN_OR_RETURN(BodyResult body_result,
                       ParseBody(bb.get(), &name_to_value, package, scheduled));
  XLS_RET_CHECK(std::holds_alternative<BlockBodyResult>(body_result));

  XLS_ASSIGN_OR_RETURN(Block * block, bb->Build());

  // Verify the ports in the signature match one-to-one to input_ports and
  // output_ports.
  absl::flat_hash_map<std::string, Port> ports_by_name;
  std::vector<std::string> port_names;
  for (const Port& port : signature.ports) {
    if (ports_by_name.contains(port.name)) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Duplicate port name \"%s\"", port.name));
    }
    ports_by_name[port.name] = port;
    port_names.push_back(port.name);
  }
  absl::flat_hash_map<std::string, Node*> port_nodes;
  for (Node* node : block->nodes()) {
    if (node->Is<InputPort>() || node->Is<OutputPort>()) {
      if (!ports_by_name.contains(node->GetName())) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Block signature does not contain port \"%s\"", node->GetName()));
      }
      if (node->Is<InputPort>() &&
          node->GetType() != ports_by_name.at(node->GetName()).type) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Type of input port \"%s\" in block signature %s does not match "
            "type of input_port operation: %s",
            node->GetName(), node->GetType()->ToString(),
            ports_by_name.at(node->GetName()).type->ToString()));
      }
      if (node->Is<OutputPort>() &&
          node->As<OutputPort>()->operand(0)->GetType() !=
              ports_by_name.at(node->GetName()).type) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Type of output port \"%s\" in block signature %s does not match "
            "type of output_port operation: %s",
            node->GetName(),
            node->As<OutputPort>()->operand(0)->GetType()->ToString(),
            ports_by_name.at(node->GetName()).type->ToString()));
      }
      port_nodes[node->GetName()] = node;
    }
  }

  for (const Port& port : signature.ports) {
    if (port.type == nullptr) {
      if (block->GetClockPort().has_value()) {
        return absl::InvalidArgumentError("Block has multiple clocks");
      }
      XLS_RETURN_IF_ERROR(block->AddClockPort(port.name));
      continue;
    }
    if (!port_nodes.contains(port.name)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Block port %s has no corresponding input_port or output_port node",
          port.name));
    }
  }

  XLS_RETURN_IF_ERROR(block->ReorderPorts(port_names));

  for (const IrAttribute& attribute : inner_attributes) {
    if (std::holds_alternative<ChannelPortMetadata>(attribute.payload)) {
      XLS_RETURN_IF_ERROR(block->AddChannelPortMetadata(
          std::get<ChannelPortMetadata>(attribute.payload)));
    }
    if (std::holds_alternative<ResetAttribute>(attribute.payload)) {
      const ResetAttribute& reset = std::get<ResetAttribute>(attribute.payload);
      absl::StatusOr<InputPort*> reset_port =
          block->GetInputPort(reset.port_name);
      if (!reset_port.ok()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Block `%s` has no input port named `%s` for reset signal",
            block->name(), reset.port_name));
      }
      XLS_RETURN_IF_ERROR(
          block->SetResetPort(reset_port.value(), reset.behavior));
    }
    if (std::holds_alternative<BlockProvenance>(attribute.payload)) {
      block->SetProvenance(std::get<BlockProvenance>(attribute.payload));
    }
  }

  for (const IrAttribute& attribute : outer_attributes) {
    if (std::holds_alternative<InitiationInterval>(attribute.payload)) {
      block->SetInitiationInterval(
          std::get<InitiationInterval>(attribute.payload).value);
    } else if (std::holds_alternative<verilog::ModuleSignatureProto>(
                   attribute.payload)) {
      // Verify the signature is properly formed by creating a ModuleSignature
      // object from it.
      absl::StatusOr<verilog::ModuleSignature> signature =
          verilog::ModuleSignature::FromProto(
              std::get<verilog::ModuleSignatureProto>(attribute.payload));
      if (!signature.ok()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("Block `%s` has an invalid signature: %s",
                            block->name(), signature.status().message()));
      }
      block->SetSignature(
          std::get<verilog::ModuleSignatureProto>(attribute.payload));
    } else {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid attribute for block: %s", attribute.name));
    }
  }

  return block;
}

absl::StatusOr<Channel*> Parser::ParseChannel(
    Package* package, absl::Span<const IrAttribute> outer_attributes,
    Proc* proc) {
  if (!outer_attributes.empty()) {
    return absl::InvalidArgumentError(
        "Attributes are not supported on channel declarations.");
  }

  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse channel; at EOF.");
  }
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("chan"));
  XLS_ASSIGN_OR_RETURN(
      Token channel_name,
      scanner_.PopTokenOrError(LexicalTokenType::kIdent, "channel name"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen,
                                                "'(' in channel definition"));
  std::optional<int64_t> id;
  std::optional<ChannelOps> supported_ops;
  std::vector<Value> initial_values;
  std::optional<ChannelKind> kind;
  std::optional<FlowControl> flow_control;
  std::optional<ChannelStrictness> strictness;
  std::optional<int64_t> fifo_depth;
  std::optional<bool> bypass;
  std::optional<bool> register_push_outputs;
  std::optional<bool> register_pop_outputs;
  std::optional<FlopKind> input_flop_kind;
  std::optional<FlopKind> output_flop_kind;

  // Iterate through the comma-separated elements in the channel definition.
  // Examples:
  //
  //  // No initial values.
  //  chan my_channel(bits[32], id=42, ...)
  //
  //  // Initial values.
  //  chan my_channel(bits[32], initial_values={1, 2, 3}, id=42, ...)
  //
  // First parse type.
  XLS_ASSIGN_OR_RETURN(Type * type, ParseType(package));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kComma));

  absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
  handlers["initial_values"] = [&]() -> absl::Status {
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen));
    if (!scanner_.PeekTokenIs(LexicalTokenType::kCurlClose)) {
      XLS_ASSIGN_OR_RETURN(initial_values, ParseCommaSeparatedValues(type));
    }
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kCurlClose));
    return absl::OkStatus();
  };
  handlers["id"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token id_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(id, id_token.GetValueInt64());
    return absl::OkStatus();
  };
  handlers["kind"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token kind_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    absl::StatusOr<ChannelKind> kind_status =
        StringToChannelKind(kind_token.value());
    if (!kind_status.ok()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid channel kind \"%s\" @ %s", kind_token.value(),
          kind_token.pos().ToHumanString()));
    }
    kind = kind_status.value();
    return absl::OkStatus();
  };
  handlers["ops"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token supported_ops_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    if (supported_ops_token.value() == "send_only") {
      supported_ops = ChannelOps::kSendOnly;
    } else if (supported_ops_token.value() == "receive_only") {
      supported_ops = ChannelOps::kReceiveOnly;
    } else if (supported_ops_token.value() == "send_receive") {
      supported_ops = ChannelOps::kSendReceive;
    } else {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid channel attribute ops \"%s\" @ %s. Expected: send_only,"
          "receive_only, or send_receive",
          supported_ops_token.value(),
          supported_ops_token.pos().ToHumanString()));
    }
    return absl::OkStatus();
  };
  handlers["flow_control"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token flow_control_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    absl::StatusOr<FlowControl> flow_control_status =
        StringToFlowControl(flow_control_token.value());
    if (!flow_control_status.ok()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid flow control value \"%s\" @ %s", flow_control_token.value(),
          flow_control_token.pos().ToHumanString()));
    }
    flow_control = flow_control_status.value();
    return absl::OkStatus();
  };
  handlers["fifo_depth"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(fifo_depth, token.GetValueInt64());
    return absl::OkStatus();
  };
  handlers["strictness"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    absl::StatusOr<ChannelStrictness> strictness_status =
        ChannelStrictnessFromString(token.value());
    if (!strictness_status.ok()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid strictness value \"%s\" @ %s", token.value(),
                          token.pos().ToHumanString()));
    }
    strictness = strictness_status.value();
    return absl::OkStatus();
  };
  auto token_to_bool = [](const Token& token) -> absl::StatusOr<bool> {
    absl::StatusOr<bool> bool_status = token.GetValueBool();
    if (!bool_status.ok()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid bool value \"%s\" @ %s", token.value(),
                          token.pos().ToHumanString()));
    }
    return bool_status.value();
  };
  handlers["bypass"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(bypass, token_to_bool(token));
    return absl::OkStatus();
  };
  handlers["register_push_outputs"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(register_push_outputs, token_to_bool(token));
    return absl::OkStatus();
  };
  handlers["input_flop_kind"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    XLS_ASSIGN_OR_RETURN(input_flop_kind, StringToFlopKind(token.value()));
    return absl::OkStatus();
  };
  handlers["output_flop_kind"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    XLS_ASSIGN_OR_RETURN(output_flop_kind, StringToFlopKind(token.value()));
    return absl::OkStatus();
  };
  handlers["register_pop_outputs"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kLiteral));
    XLS_ASSIGN_OR_RETURN(register_pop_outputs, token_to_bool(token));
    return absl::OkStatus();
  };
  std::optional<std::string> fifo_wrapper;
  handlers["fifo_wrapper"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    fifo_wrapper = token.value();
    return absl::OkStatus();
  };

  XLS_RETURN_IF_ERROR(ParseKeywordArguments(
      handlers, /*mandatory_keywords=*/{"id", "ops", "kind"}));

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenClose,
                                                "')' in channel definition"));

  for (const auto& [option_has_value, option_name] :
       std::initializer_list<std::tuple<bool, std::string_view>>{
           {flow_control.has_value(), "flow control"},
           {fifo_depth.has_value(), "fifo_depth"},
           {strictness.has_value(), "strictness"},
           {bypass.has_value(), "bypass"},
       }) {
    if (option_has_value && kind != ChannelKind::kStreaming) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Only streaming channels can have %s @ %s",
                          option_name, channel_name.pos().ToHumanString()));
    }
  }
  if (bypass.has_value() && !fifo_depth.has_value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "fifo_depth must be specified if bypass is specified @ %s",
        channel_name.pos().ToHumanString()));
  }

  switch (kind.value()) {
    case ChannelKind::kStreaming: {
      std::optional<FifoConfig> fifo_config;
      if (fifo_depth.has_value()) {
        fifo_config = FifoConfig(
            /*depth=*/*fifo_depth, /*bypass=*/bypass.value_or(true),
            /*register_push_outputs=*/register_push_outputs.value_or(false),
            /*register_pop_outputs=*/register_pop_outputs.value_or(false),
            /*fifo_wrapper=*/fifo_wrapper);
      }
      ChannelConfig channel_config(fifo_config, input_flop_kind,
                                   output_flop_kind);
      if (proc == nullptr) {
        return package->CreateStreamingChannel(
            channel_name.value(), *supported_ops, type, initial_values,
            channel_config, flow_control.value_or(FlowControl::kNone),
            strictness.value_or(ChannelStrictness::kProvenMutuallyExclusive),
            id);
      }
      return package->CreateStreamingChannelInProc(
          channel_name.value(), *supported_ops, type, proc, initial_values,
          channel_config, flow_control.value_or(FlowControl::kNone),
          strictness.value_or(ChannelStrictness::kProvenMutuallyExclusive), id);
    }
    case ChannelKind::kSingleValue: {
      if (proc == nullptr) {
        return package->CreateSingleValueChannel(channel_name.value(),
                                                 *supported_ops, type, id);
      }
      return package->CreateSingleValueChannelInProc(
          channel_name.value(), *supported_ops, type, proc, id);
    }
  }

  return absl::InvalidArgumentError(
      absl::StrCat("Unknown channel kind: ", static_cast<int>(kind.value())));
}

absl::StatusOr<ChannelInterface*> Parser::ParseChannelInterface(
    Package* package, Proc* proc) {
  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse channel; at EOF.");
  }
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("chan_interface"));
  XLS_ASSIGN_OR_RETURN(Token name,
                       scanner_.PopTokenOrError(LexicalTokenType::kIdent,
                                                "channel interface name"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
      LexicalTokenType::kParenOpen, "'(' in channel interface definition"));
  std::optional<ChannelDirection> direction;
  std::optional<ChannelKind> kind;
  std::optional<ChannelStrictness> strictness;
  std::optional<FlowControl> flow_control;
  std::optional<FlopKind> flop_kind;
  absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
  handlers["direction"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(std::string direction_string, ParseIdentifier());
    if (direction_string == "receive") {
      direction = ChannelDirection::kReceive;
    } else if (direction_string == "send") {
      direction = ChannelDirection::kSend;
    } else {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid direction `%s`", direction_string));
    }
    return absl::OkStatus();
  };
  handlers["kind"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token kind_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    absl::StatusOr<ChannelKind> kind_status =
        StringToChannelKind(kind_token.value());
    if (!kind_status.ok()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid channel kind \"%s\" @ %s", kind_token.value(),
          kind_token.pos().ToHumanString()));
    }
    kind = kind_status.value();
    return absl::OkStatus();
  };
  handlers["flow_control"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token flow_control_token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    absl::StatusOr<FlowControl> flow_control_status =
        StringToFlowControl(flow_control_token.value());
    if (!flow_control_status.ok()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid flow control value \"%s\" @ %s", flow_control_token.value(),
          flow_control_token.pos().ToHumanString()));
    }
    flow_control = flow_control_status.value();
    return absl::OkStatus();
  };
  handlers["strictness"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    absl::StatusOr<ChannelStrictness> strictness_status =
        ChannelStrictnessFromString(token.value());
    if (!strictness_status.ok()) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid strictness value \"%s\" @ %s", token.value(),
                          token.pos().ToHumanString()));
    }
    strictness = strictness_status.value();
    return absl::OkStatus();
  };
  handlers["flop_kind"] = [&]() -> absl::Status {
    XLS_ASSIGN_OR_RETURN(Token token,
                         scanner_.PopTokenOrError(LexicalTokenType::kIdent));
    XLS_ASSIGN_OR_RETURN(flop_kind, StringToFlopKind(token.value()));
    return absl::OkStatus();
  };

  XLS_RETURN_IF_ERROR(ParseKeywordArguments(
      handlers, /*mandatory_keywords=*/{"direction", "kind"}));

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
      LexicalTokenType::kParenClose, "')' in channel interface declaration"));

  // ChannelInterfaces are added to the proc as part of parsing of the signature
  // and when a channel is declared. This function merely sets the attributes so
  // grab the existing ChannelInterface of this name.
  if (!proc->HasChannelInterface(name.value(), direction.value())) {
    return absl::InvalidArgumentError(
        absl::StrFormat("No declared channel or channel interface with "
                        "direction `%s` with name `%s` in proc `%s`",
                        ChannelDirectionToString(direction.value()),
                        name.value(), proc->name()));
  }

  XLS_ASSIGN_OR_RETURN(
      ChannelInterface * interface,
      proc->GetChannelInterface(name.value(), direction.value()));
  interface->SetKind(kind.value());
  interface->SetStrictness(strictness);
  if (flow_control.has_value()) {
    interface->SetFlowControl(flow_control.value());
  }
  interface->SetFlopKind(flop_kind);
  return interface;
}

absl::StatusOr<FunctionType*> Parser::ParseFunctionType(Package* package) {
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
  std::vector<Type*> parameter_types;
  bool must_end = false;
  while (true) {
    if (must_end) {
      XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(
          LexicalTokenType::kParenClose,
          "expected end of function-type parameter list"));
      break;
    }
    if (scanner_.TryDropToken(LexicalTokenType::kParenClose)) {
      break;
    }
    XLS_ASSIGN_OR_RETURN(Type * type, ParseType(package));
    parameter_types.push_back(type);
    must_end = !scanner_.TryDropToken(LexicalTokenType::kComma);
  }

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kRightArrow));
  XLS_ASSIGN_OR_RETURN(Type * return_type, ParseType(package));

  return package->GetFunctionType(parameter_types, return_type);
}

absl::StatusOr<IrAttribute> Parser::ParseAttribute(Package* package) {
  XLS_ASSIGN_OR_RETURN(Token attribute_name,
                       scanner_.PopTokenOrError(LexicalTokenType::kIdent));
  if (attribute_name.value() == "non_synth") {
    return IrAttribute{.name = attribute_name.value(),
                       .payload = NonSynthMarker{}};
  }
  if (attribute_name.value() == "initiation_interval") {
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    XLS_ASSIGN_OR_RETURN(int64_t value, ParseInt64());
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));
    return IrAttribute{.name = attribute_name.value(),
                       .payload = InitiationInterval{.value = value}};
  }
  if (attribute_name.value() == "ffi_proto") {
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    XLS_ASSIGN_OR_RETURN(Token serialized_proto,
                         scanner_.PopLiteralOrStringToken("ffi proto"));
    ForeignFunctionData ffi;
    if (!google::protobuf::TextFormat::ParseFromString(serialized_proto.value(), &ffi)) {
      return absl::InvalidArgumentError("Non-parseable FFI metadata proto.");
    }
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));
    return IrAttribute{.name = attribute_name.value(), .payload = ffi};
  }
  if (attribute_name.value() == "fuzz_test") {
    std::optional<std::string> domains_proto_str;

    if (scanner_.TryDropToken(LexicalTokenType::kParenOpen)) {
      absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
      handlers["domains"] = [&]() -> absl::Status {
        XLS_ASSIGN_OR_RETURN(
            Token token,
            scanner_.PopTokenOrError(LexicalTokenType::kBacktickedString,
                                     "backticked string"));
        domains_proto_str = token.value();
        return absl::OkStatus();
      };
      XLS_RETURN_IF_ERROR(ParseKeywordArguments(handlers));
      XLS_RETURN_IF_ERROR(
          scanner_.DropTokenOrError(LexicalTokenType::kParenClose));
    }

    return IrAttribute{
        .name = attribute_name.value(),
        .payload = FuzzTestAttribute{.domains_proto_str = domains_proto_str}};
  }
  if (attribute_name.value() == "channel_ports") {
    std::optional<std::string> channel_name;
    std::optional<Type*> type;
    std::optional<ChannelDirection> direction;
    std::optional<ChannelKind> channel_kind;
    std::optional<FlopKind> flop_kind;
    std::optional<std::string> data_port;
    std::optional<std::string> ready_port;
    std::optional<std::string> valid_port;
    std::optional<int64_t> stage;

    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
    handlers["name"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(channel_name, ParseIdentifier());
      return absl::OkStatus();
    };
    handlers["type"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(type, ParseType(package));
      return absl::OkStatus();
    };
    handlers["direction"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(std::string direction_string, ParseIdentifier());
      if (direction_string == "receive") {
        direction = ChannelDirection::kReceive;
      } else if (direction_string == "send") {
        direction = ChannelDirection::kSend;
      } else {
        return absl::InvalidArgumentError(
            absl::StrFormat("Invalid direction `%s`", direction_string));
      }
      return absl::OkStatus();
    };
    handlers["kind"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(std::string kind_string, ParseIdentifier());
      XLS_ASSIGN_OR_RETURN(channel_kind, StringToChannelKind(kind_string));
      return absl::OkStatus();
    };
    handlers["flop"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(std::string flop_string, ParseIdentifier());
      XLS_ASSIGN_OR_RETURN(flop_kind, StringToFlopKind(flop_string));
      return absl::OkStatus();
    };
    handlers["data_port"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(data_port, ParseIdentifier());
      return absl::OkStatus();
    };
    handlers["valid_port"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(valid_port, ParseIdentifier());
      return absl::OkStatus();
    };
    handlers["ready_port"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(ready_port, ParseIdentifier());
      return absl::OkStatus();
    };
    handlers["stage"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(stage, ParseInt64());
      return absl::OkStatus();
    };
    XLS_RETURN_IF_ERROR(
        ParseKeywordArguments(handlers, {"name", "type", "direction", "kind"}));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

    return IrAttribute{.name = attribute_name.value(),
                       .payload = ChannelPortMetadata{
                           .channel_name = channel_name.value(),
                           .type = type.value(),
                           .direction = direction.value(),
                           .channel_kind = channel_kind.value(),
                           .flop_kind = flop_kind.value_or(FlopKind::kNone),
                           .data_port = data_port,
                           .valid_port = valid_port,
                           .ready_port = ready_port,
                           .stage = stage}};
  }
  if (attribute_name.value() == "reset") {
    std::optional<std::string> port;
    std::optional<bool> asynchronous;
    std::optional<bool> active_low;

    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
    handlers["port"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(port, ParseQuotedString());
      return absl::OkStatus();
    };
    handlers["asynchronous"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(asynchronous, ParseBool());
      return absl::OkStatus();
    };
    handlers["active_low"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(active_low, ParseBool());
      return absl::OkStatus();
    };
    XLS_RETURN_IF_ERROR(ParseKeywordArguments(
        handlers, {"port", "asynchronous", "active_low"}));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

    return IrAttribute{
        .name = attribute_name.value(),
        .payload = ResetAttribute{
            .port_name = port.value(),
            .behavior = ResetBehavior{.asynchronous = asynchronous.value(),
                                      .active_low = active_low.value()}}};
  }
  if (attribute_name.value() == "provenance") {
    std::optional<std::string> name;
    std::optional<BlockProvenanceKind> kind;

    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    absl::flat_hash_map<std::string, std::function<absl::Status()>> handlers;
    handlers["name"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(name, ParseQuotedString());
      return absl::OkStatus();
    };
    handlers["kind"] = [&]() -> absl::Status {
      XLS_ASSIGN_OR_RETURN(std::string kind_string, ParseQuotedString());
      if (kind_string == "proc") {
        kind = BlockProvenanceKind::kProc;
      } else if (kind_string == "function") {
        kind = BlockProvenanceKind::kFunction;
      } else {
        return absl::InvalidArgumentError(
            absl::StrFormat("Invalid block provenance kind `%s`", kind_string));
      }
      return absl::OkStatus();
    };
    XLS_RETURN_IF_ERROR(ParseKeywordArguments(handlers, {"name", "kind"}));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));

    return IrAttribute{
        .name = attribute_name.value(),
        .payload = BlockProvenance{.name = name.value(), .kind = kind.value()}};
  }
  if (attribute_name.value() == "signature") {
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
    XLS_ASSIGN_OR_RETURN(std::string proto_string, ParseQuotedString());
    verilog::ModuleSignatureProto proto;
    bool success = google::protobuf::TextFormat::ParseFromString(proto_string, &proto);
    if (!success) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid module signature @ %s",
                          attribute_name.pos().ToHumanString()));
    }
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kParenClose));
    return IrAttribute{.name = attribute_name.value(), .payload = proto};
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown attribute: ", attribute_name.value()));
}

absl::StatusOr<std::vector<IrAttribute>> Parser::MaybeParseOuterAttributes(
    Package* package) {
  std::vector<IrAttribute> attributes;
  while (!AtEof() && scanner_.PeekTokenIs(LexicalTokenType::kHash)) {
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kHash));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kBracketOpen));
    XLS_ASSIGN_OR_RETURN(IrAttribute attribute, ParseAttribute(package));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kBracketClose));
    attributes.push_back(attribute);
  }
  if (AtEof()) {
    return absl::InvalidArgumentError("Illegal attribute at end of file");
  }
  return attributes;
}

absl::StatusOr<std::vector<IrAttribute>> Parser::MaybeParseInnerAttributes(
    Package* package) {
  std::vector<IrAttribute> attributes;
  while (!AtEof() && scanner_.PeekTokenIs(LexicalTokenType::kHash)) {
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kHash));
    XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kBang));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kBracketOpen));
    XLS_ASSIGN_OR_RETURN(IrAttribute attribute, ParseAttribute(package));
    XLS_RETURN_IF_ERROR(
        scanner_.DropTokenOrError(LexicalTokenType::kBracketClose));
    attributes.push_back(attribute);
  }
  if (AtEof()) {
    return absl::InvalidArgumentError("Illegal attribute at end of file");
  }
  return attributes;
}

/* static */ absl::StatusOr<FunctionType*> Parser::ParseFunctionType(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  return p.ParseFunctionType(package);
}

/* static */ absl::StatusOr<Type*> Parser::ParseType(
    std::string_view input_string, Package* package,
    const ParseLimits& limits) {
  XLS_RETURN_IF_ERROR(ValidateLimits(limits, input_string));
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner), limits);
  return p.ParseType(package);
}

// Verifies the given package. Replaces InternalError status codes with
// InvalidArgument status code which is more appropriate for the parser.
static absl::Status VerifyAndSwapError(Package* package) {
  absl::Status status = VerifyPackage(package);
  if (!status.ok() && status.code() == absl::StatusCode::kInternal) {
    return absl::InvalidArgumentError(status.message());
  }
  return status;
}

/* static */ absl::StatusOr<Function*> Parser::ParseFunction(
    std::string_view input_string, Package* package,
    bool verify_function_only) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  XLS_ASSIGN_OR_RETURN(auto more_attributes,
                       p.MaybeParseOuterAttributes(package));
  XLS_ASSIGN_OR_RETURN(Function * function,
                       p.ParseFunction(package, more_attributes));
  XLS_RETURN_IF_ERROR(SetUnassignedNodeIds(package, function));

  if (verify_function_only) {
    XLS_RETURN_IF_ERROR(VerifyFunction(function));
  } else {
    // Verify the whole package because the addition of the function may break
    // package-scoped invariants (eg, duplicate function name).
    XLS_RETURN_IF_ERROR(VerifyAndSwapError(package));
  }
  return function;
}

/* static */ absl::StatusOr<Proc*> Parser::ParseProc(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  XLS_ASSIGN_OR_RETURN(Proc * proc, p.ParseProc(package));
  XLS_RETURN_IF_ERROR(SetUnassignedNodeIds(package, proc));

  // Verify the whole package because the addition of the proc may break
  // package-scoped invariants (eg, duplicate proc name).
  XLS_RETURN_IF_ERROR(VerifyAndSwapError(package));
  return proc;
}

/* static */ absl::StatusOr<Block*> Parser::ParseBlock(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  XLS_ASSIGN_OR_RETURN(Block * block, p.ParseBlock(package));
  XLS_RETURN_IF_ERROR(SetUnassignedNodeIds(package, block));

  // Verify the whole package because the addition of the block may break
  // package-scoped invariants (eg, duplicate block name).
  XLS_RETURN_IF_ERROR(VerifyAndSwapError(package));
  return block;
}

/* static */ absl::StatusOr<Channel*> Parser::ParseChannel(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  return p.ParseChannel(package);
}

/* static */ absl::StatusOr<std::unique_ptr<Package>> Parser::ParsePackage(
    std::string_view input_string, std::optional<std::string_view> filename,
    const ParseLimits& limits) {
  XLS_ASSIGN_OR_RETURN(
      std::unique_ptr<Package> package,
      ParsePackageNoVerify(input_string, filename, std::nullopt, limits));
  XLS_RETURN_IF_ERROR(VerifyAndSwapError(package.get()));
  return package;
}

/* static */ absl::StatusOr<std::unique_ptr<Package>>
Parser::ParsePackageWithEntry(std::string_view input_string,
                              std::string_view entry,
                              std::optional<std::string_view> filename,
                              const ParseLimits& limits) {
  XLS_ASSIGN_OR_RETURN(
      std::unique_ptr<Package> package,
      ParsePackageNoVerify(input_string, filename, entry, limits));
  XLS_RETURN_IF_ERROR(VerifyPackage(package.get()));
  return package;
}

/* static */ absl::StatusOr<std::unique_ptr<Package>>
Parser::ParsePackageNoVerify(std::string_view input_string,
                             std::optional<std::string_view> filename,
                             std::optional<std::string_view> entry,
                             const ParseLimits& limits) {
  return ParseDerivedPackageNoVerify<Package>(input_string, filename, entry,
                                              limits);
}

/* static */ absl::StatusOr<Value> Parser::ParseValue(
    std::string_view input_string, Type* expected_type,
    const ParseLimits& limits) {
  XLS_RETURN_IF_ERROR(ValidateLimits(limits, input_string));
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner), limits);
  return p.ParseValueInternal(expected_type);
}

/* static */ absl::StatusOr<Value> Parser::ParseTypedValue(
    std::string_view input_string, const ParseLimits& limits) {
  XLS_RETURN_IF_ERROR(ValidateLimits(limits, input_string));
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner), limits);
  return p.ParseValueInternal(/*expected_type=*/std::nullopt);
}

absl::StatusOr<Stage> Parser::ParseScheduledStage(
    BuilderBase* fb, absl::flat_hash_map<std::string, BValue>* name_to_value,
    std::optional<BValue>* func_ret_val) {
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("stage"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen));
  Stage stage;
  while (!scanner_.TryDropToken(LexicalTokenType::kCurlClose)) {
    bool is_ret = scanner_.TryDropKeyword("ret");
    XLS_ASSIGN_OR_RETURN(BValue bvalue, ParseNode(fb, name_to_value));
    if (is_ret) {
      if (!fb->function()->IsFunction()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("ret keyword only supported in functions"));
      }
      if (func_ret_val->has_value()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("More than one ret found"));
      }
      *func_ret_val = bvalue;
    }
    XLS_RET_CHECK(stage.AddNode(bvalue.node()));
  }
  return stage;
}

/* static */ absl::StatusOr<ScheduledFunction*> Parser::ParseScheduledFunction(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  XLS_ASSIGN_OR_RETURN(ScheduledFunction * function,
                       p.ParseScheduledFunction(package));
  XLS_RETURN_IF_ERROR(SetUnassignedNodeIds(package, function));

  // Verify the whole package because the addition of the function may break
  // package-scoped invariants (eg, duplicate function name).
  XLS_RETURN_IF_ERROR(VerifyAndSwapError(package));
  return function;
}

/* static */ absl::StatusOr<ScheduledProc*> Parser::ParseScheduledProc(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  XLS_ASSIGN_OR_RETURN(ScheduledProc * proc, p.ParseScheduledProc(package));
  XLS_RETURN_IF_ERROR(SetUnassignedNodeIds(package, proc));

  // Verify the whole package because the addition of the proc may break
  // package-scoped invariants (eg, duplicate proc name).
  XLS_RETURN_IF_ERROR(VerifyAndSwapError(package));
  return proc;
}

/* static */ absl::StatusOr<ScheduledBlock*> Parser::ParseScheduledBlock(
    std::string_view input_string, Package* package) {
  XLS_ASSIGN_OR_RETURN(auto scanner, Scanner::Create(input_string));
  Parser p(std::move(scanner));
  XLS_ASSIGN_OR_RETURN(ScheduledBlock * block, p.ParseScheduledBlock(package));
  XLS_RETURN_IF_ERROR(SetUnassignedNodeIds(package, block));

  // Verify the whole package because the addition of the block may break
  // package-scoped invariants (eg, duplicate block name).
  XLS_RETURN_IF_ERROR(VerifyAndSwapError(package));
  return block;
}

absl::StatusOr<ScheduledFunction*> Parser::ParseScheduledFunction(
    Package* package, absl::Span<const IrAttribute> outer_attributes) {
  XLS_ASSIGN_OR_RETURN(
      Function * fn,
      ParseFunctionInternal(package, outer_attributes, /*scheduled=*/true,
                            /*overridden_dest=*/nullptr));
  return absl::down_cast<ScheduledFunction*>(fn);
}

absl::StatusOr<ScheduledProc*> Parser::ParseScheduledProc(
    Package* package, absl::Span<const IrAttribute> outer_attributes) {
  if (AtEof()) {
    return absl::InvalidArgumentError("Could not parse proc; at EOF.");
  }

  XLS_ASSIGN_OR_RETURN(
      Proc * proc,
      ParseProcInternal(package, outer_attributes,
                        /*scheduled=*/true, /*overridden_dest=*/nullptr));
  return absl::down_cast<ScheduledProc*>(proc);
}

absl::StatusOr<ScheduledBlock*> Parser::ParseScheduledBlock(
    Package* package, absl::Span<const IrAttribute> outer_attributes) {
  XLS_ASSIGN_OR_RETURN(
      Block * block,
      ParseBlockInternal(package, outer_attributes, /*scheduled=*/true));
  return absl::down_cast<ScheduledBlock*>(block);
}

absl::Status Parser::ParseControlledStage(
    ScheduledBlockBuilder* builder,
    absl::flat_hash_map<std::string, BValue>* name_to_value, Package* package) {
  XLS_RETURN_IF_ERROR(scanner_.DropKeywordOrError("controlled_stage"));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenOpen));
  XLS_ASSIGN_OR_RETURN(BValue inputs_valid,
                       ParseAndResolveIdentifier(*name_to_value));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kComma));
  XLS_ASSIGN_OR_RETURN(BValue outputs_ready,
                       ParseAndResolveIdentifier(*name_to_value));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kParenClose));
  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlOpen));

  builder->StartStage(inputs_valid, outputs_ready);

  std::optional<BValue> active_inputs_valid;
  std::optional<BValue> active_outputs_ready;
  std::optional<BValue> outputs_valid;
  while (!scanner_.PeekTokenIs(LexicalTokenType::kCurlClose)) {
    bool is_active_inputs_valid =
        scanner_.TryDropKeyword("active_inputs_valid");
    bool is_active_outputs_ready =
        scanner_.TryDropKeyword("active_outputs_ready");
    bool is_ret = scanner_.TryDropKeyword("ret");
    if (is_ret && !is_active_inputs_valid && !is_active_outputs_ready) {
      is_active_inputs_valid = scanner_.TryDropKeyword("active_inputs_valid");
      if (!is_active_inputs_valid) {
        is_active_outputs_ready =
            scanner_.TryDropKeyword("active_outputs_ready");
      }
    }
    XLS_ASSIGN_OR_RETURN(BValue result, ParseNode(builder, name_to_value));
    (*name_to_value)[result.node()->GetName()] = result;

    if (is_active_inputs_valid) {
      if (active_inputs_valid.has_value()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "More than one active_inputs_valid found in controlled_stage @ %s",
            result.node()->loc().ToString()));
      }
      active_inputs_valid = result;
    }
    if (is_active_outputs_ready) {
      if (active_outputs_ready.has_value()) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "More than one active_outputs_ready found in controlled_stage @ %s",
            result.node()->loc().ToString()));
      }
      active_outputs_ready = result;
    }
    if (is_ret) {
      if (outputs_valid.has_value()) {
        return absl::InvalidArgumentError(
            absl::StrFormat("More than one ret found in controlled_stage @ %s",
                            result.node()->loc().ToString()));
      }
      outputs_valid = result;
    }
  }

  if (!active_inputs_valid.has_value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "No 'active_inputs_valid' node found in controlled_stage @ %s",
        CurrentPosString()));
  }
  if (!active_outputs_ready.has_value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "No 'active_outputs_ready' node found in controlled_stage @ %s",
        CurrentPosString()));
  }
  if (!outputs_valid.has_value()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "No 'ret' node found in controlled_stage @ %s", CurrentPosString()));
  }

  builder->EndStage(*active_inputs_valid, *active_outputs_ready,
                    *outputs_valid);

  XLS_RETURN_IF_ERROR(scanner_.DropTokenOrError(LexicalTokenType::kCurlClose));
  return absl::OkStatus();
}

}  // namespace xls
