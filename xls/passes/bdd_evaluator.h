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

#ifndef XLS_PASSES_BDD_EVALUATOR_H_
#define XLS_PASSES_BDD_EVALUATOR_H_

#include <cstdint>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "xls/data_structures/binary_decision_diagram.h"
#include "xls/ir/abstract_evaluator.h"

namespace xls {

// Construct a BDD-based abstract evaluator. The expressions in the BDD
// saturate at a particular complexity. When the complexity limit is
// met, a new BDD variable is created in its place, effectively forgetting any
// information about the value. This avoids exponential blowup problems when
// constructing the BDD at the cost of precision. The primitive bit element of
// the abstract evaluator is a sum type consisting of a BDD node and a sentinel
// value BddSaturated. The BddSaturated value is produced if the complexity of
// the computed expression exceeds the limit. Any logical operation performed
// with a BddSaturated value produces a BddSaturated value.
struct BddSaturated : public std::monostate {};
using SaturatingBddNodeIndex = std::variant<BddNodeIndex, BddSaturated>;
using SaturatingBddNodeVector = std::vector<SaturatingBddNodeIndex>;

inline bool IsBddSaturated(const SaturatingBddNodeIndex& input) {
  return std::holds_alternative<BddSaturated>(input) ||
         std::get<BddNodeIndex>(input) == BinaryDecisionDiagram::kInfeasible;
}

inline bool IsBddSaturated(const SaturatingBddNodeVector& input) {
  return absl::c_any_of(
      input, [](const SaturatingBddNodeIndex& x) { return IsBddSaturated(x); });
}

inline BddNodeIndex ToBddNode(const SaturatingBddNodeIndex& input) {
  CHECK(!IsBddSaturated(input));
  return std::get<BddNodeIndex>(input);
}

// Converts the given saturating BDD vector to a normal vector of BDD nodes. The
// input vector must not contain any BddSaturated values.
inline std::vector<BddNodeIndex> ToBddNodeVector(
    const SaturatingBddNodeVector& input) {
  std::vector<BddNodeIndex> result(input.size());
  for (int64_t i = 0; i < input.size(); ++i) {
    CHECK(!IsBddSaturated(input[i]));
    result[i] = std::get<BddNodeIndex>(input[i]);
  }
  return result;
}

class SaturatingBddEvaluator;

// BDD evaluator is built on ITE so we want to use ITE implementations of the
// operations.
struct BddAbstractEvaluatorOptions
    : public AbstractEvaluatorOptions<SaturatingBddEvaluator> {
  static constexpr bool kIsITEFundamental = true;
};

// The abstract evaluator based on a BDD with complexity-saturating logic.
class SaturatingBddEvaluator
    : public AbstractEvaluator<SaturatingBddNodeIndex, SaturatingBddEvaluator,
                               BddAbstractEvaluatorOptions> {
 public:
  SaturatingBddEvaluator(int64_t complexity_limit, BinaryDecisionDiagram* bdd)
      : complexity_limit_(complexity_limit), bdd_(bdd) {}

  SaturatingBddNodeIndex One() const { return bdd_->one(); }

  SaturatingBddNodeIndex Zero() const { return bdd_->zero(); }

  SaturatingBddNodeIndex Not(const SaturatingBddNodeIndex& input) const {
    if (IsBddSaturated(input)) {
      return BddSaturated();
    }
    BddNodeIndex result = bdd_->Not(std::get<BddNodeIndex>(input));
    if (result == BinaryDecisionDiagram::kInfeasible ||
        (complexity_limit_ > 0 &&
         bdd_->complexity(result) > complexity_limit_)) {
      return BddSaturated();
    }
    return result;
  }

  SaturatingBddNodeIndex And(const SaturatingBddNodeIndex& a,
                             const SaturatingBddNodeIndex& b) const {
    if (IsBddSaturated(a) || IsBddSaturated(b)) {
      return BddSaturated();
    }
    BddNodeIndex result =
        bdd_->And(std::get<BddNodeIndex>(a), std::get<BddNodeIndex>(b));
    if (result == BinaryDecisionDiagram::kInfeasible ||
        (complexity_limit_ > 0 &&
         bdd_->complexity(result) > complexity_limit_)) {
      return BddSaturated();
    }
    return result;
  }

  SaturatingBddNodeIndex Or(const SaturatingBddNodeIndex& a,
                            const SaturatingBddNodeIndex& b) const {
    if (IsBddSaturated(a) || IsBddSaturated(b)) {
      return BddSaturated();
    }
    BddNodeIndex result =
        bdd_->Or(std::get<BddNodeIndex>(a), std::get<BddNodeIndex>(b));
    if (result == BinaryDecisionDiagram::kInfeasible ||
        (complexity_limit_ > 0 &&
         bdd_->complexity(result) > complexity_limit_)) {
      return BddSaturated();
    }
    return result;
  }

  SaturatingBddNodeIndex If(const SaturatingBddNodeIndex& sel,
                            const SaturatingBddNodeIndex& consequent,
                            const SaturatingBddNodeIndex& alternate) const {
    if (IsBddSaturated(sel) || IsBddSaturated(consequent) ||
        IsBddSaturated(alternate)) {
      return BddSaturated();
    }
    BddNodeIndex result = bdd_->IfThenElse(std::get<BddNodeIndex>(sel),
                                           std::get<BddNodeIndex>(consequent),
                                           std::get<BddNodeIndex>(alternate));
    if (result == BinaryDecisionDiagram::kInfeasible ||
        (complexity_limit_ > 0 &&
         bdd_->complexity(result) > complexity_limit_)) {
      return BddSaturated();
    }
    return result;
  }

  BinaryDecisionDiagram* bdd() const { return bdd_; }

 private:
  int64_t complexity_limit_;
  BinaryDecisionDiagram* bdd_;
};

}  // namespace xls

#endif  // XLS_PASSES_BDD_EVALUATOR_H_
