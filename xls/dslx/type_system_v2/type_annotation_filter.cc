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

#include "xls/dslx/type_system_v2/type_annotation_filter.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/strings/substitute.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/dslx/type_system_v2/inference_table.h"

namespace xls::dslx {
namespace {

using FilterClosure = std::function<bool(const TypeAnnotation*)>;

enum class TypeAnnotationFilterKind : uint8_t {
  kNone,
  kParamType,
  kSingleAny,
  kMultiAny,
  kBlockRecursion,
  kCaptureVariables,
  kCaptureRejectCount,
  kUnknownParametrics,
  kStructRef,
  kFormalMemberType
};

std::string KindToString(TypeAnnotationFilterKind kind) {
  switch (kind) {
    case TypeAnnotationFilterKind::kNone:
      return "none";
    case TypeAnnotationFilterKind::kParamType:
      return "param";
    case TypeAnnotationFilterKind::kSingleAny:
      return "single-any";
    case TypeAnnotationFilterKind::kMultiAny:
      return "multi-any";
    case TypeAnnotationFilterKind::kBlockRecursion:
      return "block-recursion";
    case TypeAnnotationFilterKind::kCaptureVariables:
      return "capture-vars";
    case TypeAnnotationFilterKind::kCaptureRejectCount:
      return "capture-reject-count";
    case TypeAnnotationFilterKind::kUnknownParametrics:
      return "refs-to-unknown-parametrics";
    case TypeAnnotationFilterKind::kStructRef:
      return "refs-to-struct";
    case TypeAnnotationFilterKind::kFormalMemberType:
      return "formal-member-type";
  }
}

// Returns true if `annotation` contains any `NameRef` to a parametric binding
// whose type info has not (yet) been generated. The effective `TypeInfo` is
// either `default_ti`; or, for invocation-scoped annotations, the `TypeInfo`
// for the relevant parametric invocation.
bool HasAnyReferencesToUnknownParametrics(const TypeInfo* ti,
                                          const TypeAnnotation* annotation) {
  FreeVariables vars =
      GetFreeVariablesByLambda(annotation, [&](const NameRef& ref) {
        if (!std::holds_alternative<const NameDef*>(ref.name_def())) {
          return false;
        }
        const NameDef* name_def = std::get<const NameDef*>(ref.name_def());
        bool result =
            name_def->parent() != nullptr &&
            name_def->parent()->kind() == AstNodeKind::kParametricBinding &&
            !ti->GetItem(name_def).has_value() &&
            !ti->IsKnownConstExpr(name_def);
        if (result) {
          VLOG(6) << "Found free var " << name_def->ToString()
                  << " in annotation " << annotation->ToString();
        }
        return result;
      });
  return vars.GetFreeVariableCount() > 0;
}

class FilterElement {
 public:
  FilterElement(TypeAnnotationFilterKind kind, FilterClosure filter,
                std::string_view custom_string = "")
      : kind_(kind),
        filter_(std::move(filter)),
        count_(nullptr),
        custom_string_(custom_string) {}

  FilterElement(TypeAnnotationFilterKind kind, int* count,
                std::string_view custom_string = "")
      : kind_(kind),
        filter_([](const TypeAnnotation*) { return false; }),
        count_(count),
        custom_string_(custom_string) {}

  TypeAnnotationFilterKind kind() const { return kind_; }

  void IncrementCount() const { ++*count_; }

  bool Filter(const TypeAnnotation* annotation) const {
    return filter_(annotation);
  }

  std::string ToString() const {
    return custom_string_.empty()
               ? KindToString(kind_)
               : absl::Substitute("$0 ($1)", KindToString(kind_),
                                  custom_string_);
  }

 private:
  const TypeAnnotationFilterKind kind_;
  FilterClosure filter_;
  int* const count_;
  std::string custom_string_;
};

}  // namespace

class TypeAnnotationFilter::Impl {
 public:
  using Chain = absl::InlinedVector<FilterElement, 1>;

  explicit Impl(FilterElement element) { chain_.push_back(std::move(element)); }

  Impl(const Impl& first, const Impl& second) {
    chain_.reserve(first.chain_.size() + second.chain_.size());
    absl::c_copy(first.chain_, std::back_inserter(chain_));
    absl::c_copy(second.chain_, std::back_inserter(chain_));
  }

  const Chain& chain() const { return chain_; }

 private:
  Chain chain_;
};

TypeAnnotationFilter::TypeAnnotationFilter(std::shared_ptr<const Impl> impl)
    : impl_(std::move(impl)) {}

TypeAnnotationFilter TypeAnnotationFilter::None() {
  return TypeAnnotationFilter(std::make_shared<Impl>(
      FilterElement(TypeAnnotationFilterKind::kNone,
                    [](const TypeAnnotation*) { return false; })));
}

TypeAnnotationFilter TypeAnnotationFilter::FilterSingleAny() {
  return TypeAnnotationFilter(std::make_shared<Impl>(FilterElement(
      TypeAnnotationFilterKind::kSingleAny,
      [](const TypeAnnotation* annotation) {
        return annotation->IsAnnotation<AnyTypeAnnotation>() &&
               !annotation->AsAnnotation<AnyTypeAnnotation>()->multiple();
      })));
}

TypeAnnotationFilter TypeAnnotationFilter::FilterMultiAny() {
  return TypeAnnotationFilter(std::make_shared<Impl>(FilterElement(
      TypeAnnotationFilterKind::kMultiAny,
      [](const TypeAnnotation* annotation) {
        return annotation->IsAnnotation<AnyTypeAnnotation>() &&
               annotation->AsAnnotation<AnyTypeAnnotation>()->multiple();
      })));
}

TypeAnnotationFilter TypeAnnotationFilter::FilterParamTypes() {
  return TypeAnnotationFilter(std::make_shared<Impl>(
      FilterElement(TypeAnnotationFilterKind::kMultiAny,
                    [](const TypeAnnotation* annotation) {
                      return annotation->IsAnnotation<ParamTypeAnnotation>();
                    })));
}

TypeAnnotationFilter TypeAnnotationFilter::FilterRefsToUnknownParametrics(
    const TypeInfo* ti) {
  return TypeAnnotationFilter(std::make_shared<Impl>(FilterElement(
      TypeAnnotationFilterKind::kUnknownParametrics,
      [ti](const TypeAnnotation* candidate) {
        return HasAnyReferencesToUnknownParametrics(ti, candidate);
      })));
}

TypeAnnotationFilter TypeAnnotationFilter::FilterFormalMemberTypes(
    const InferenceTable* table) {
  return TypeAnnotationFilter(std::make_shared<Impl>(FilterElement(
      TypeAnnotationFilterKind::kFormalMemberType,
      [table](const TypeAnnotation* candidate) {
        absl::StatusOr<std::vector<const AstNode*>> nodes =
            CollectUnder(candidate, true);
        CHECK_OK(nodes);
        for (const AstNode* node : *nodes) {
          if (node->kind() == AstNodeKind::kTypeAnnotation &&
              table
                  ->GetAnnotationFlag(
                      absl::down_cast<const TypeAnnotation*>(node))
                  .HasFlag(TypeInferenceFlag::kFormalMemberType)) {
            return true;
          }
        }
        return false;
      })));
}

TypeAnnotationFilter TypeAnnotationFilter::BlockRecursion(
    const TypeAnnotation* annotation) {
  return TypeAnnotationFilter(std::make_shared<Impl>(FilterElement(
      TypeAnnotationFilterKind::kBlockRecursion,
      [annotation](const TypeAnnotation* candidate) {
        return candidate == annotation;
      },
      /*custom_string=*/annotation->ToString())));
}

TypeAnnotationFilter TypeAnnotationFilter::CaptureVariables(
    absl::flat_hash_set<const NameRef*>* container) {
  return TypeAnnotationFilter(std::make_shared<Impl>(FilterElement(
      TypeAnnotationFilterKind::kCaptureVariables,
      [container](const TypeAnnotation* candidate) {
        if (candidate->IsAnnotation<TypeVariableTypeAnnotation>()) {
          container->insert(
              candidate->AsAnnotation<TypeVariableTypeAnnotation>()
                  ->type_variable());
        }
        return false;
      })));
}

TypeAnnotationFilter TypeAnnotationFilter::CaptureRejectCount(int* count) {
  *count = 0;
  return TypeAnnotationFilter(std::make_shared<Impl>(
      FilterElement(TypeAnnotationFilterKind::kCaptureRejectCount, count)));
}

bool TypeAnnotationFilter::IsNone() const {
  return absl::c_all_of(impl_->chain(), [](const FilterElement& element) {
    return element.kind() == TypeAnnotationFilterKind::kNone;
  });
}

TypeAnnotationFilter TypeAnnotationFilter::Chain(TypeAnnotationFilter other) {
  return TypeAnnotationFilter(std::make_shared<Impl>(*impl_, *other.impl_));
}

bool TypeAnnotationFilter::Filter(const TypeAnnotation* annotation) {
  const Impl::Chain& chain = impl_->chain();
  // Filters can capture variables, so stop at the first rejection.
  auto rejected = chain.begin();
  while (rejected != chain.end() && !rejected->Filter(annotation)) {
    ++rejected;
  }
  if (rejected == chain.end()) {
    return false;
  }
  // Only counters preceding the first rejecting filter observe the rejection.
  for (auto it = chain.begin(); it != rejected; ++it) {
    if (it->kind() == TypeAnnotationFilterKind::kCaptureRejectCount) {
      it->IncrementCount();
    }
  }
  return true;
}

std::string TypeAnnotationFilter::ToString() const {
  if (impl_->chain().size() == 1) {
    return impl_->chain().begin()->ToString();
  }
  std::vector<std::string> chain_strings;
  for (const FilterElement& element : impl_->chain()) {
    chain_strings.push_back(element.ToString());
  }
  return absl::Substitute("chain: [$0]", absl::StrJoin(chain_strings, ", "));
}

void FilterAnnotations(std::vector<const TypeAnnotation*>& annotations,
                       TypeAnnotationFilter filter) {
  annotations.erase(std::remove_if(annotations.begin(), annotations.end(),
                                   [&](const TypeAnnotation* annotation) {
                                     return filter.Filter(annotation);
                                   }),
                    annotations.end());
}

}  // namespace xls::dslx
