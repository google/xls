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

#include "xls/dslx/type_system_v2/type_annotation_filter.h"

#include <optional>

#include "gtest/gtest.h"
#include "absl/container/flat_hash_set.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/type_system_v2/type_annotation_utils.h"

namespace xls::dslx {
namespace {

TEST(TypeAnnotationFilterTest, CountsRejectionsOnlyForPrecedingCounters) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  int before_single;
  int before_multi;
  TypeAnnotationFilter first =
      TypeAnnotationFilter::CaptureRejectCount(&before_single)
          .Chain(TypeAnnotationFilter::FilterSingleAny());
  TypeAnnotationFilter both =
      first.Chain(TypeAnnotationFilter::CaptureRejectCount(&before_multi))
          .Chain(TypeAnnotationFilter::FilterMultiAny());
  TypeAnnotationFilter copy = both;
  EXPECT_TRUE(copy.Filter(module.Make<AnyTypeAnnotation>()));
  EXPECT_EQ(before_single, 1);
  EXPECT_EQ(before_multi, 0);

  AnyTypeAnnotation* multi = module.Make<AnyTypeAnnotation>(/*multiple=*/true);
  EXPECT_FALSE(first.Filter(multi));
  EXPECT_TRUE(both.Filter(multi));
  EXPECT_FALSE(copy.Filter(CreateU32Annotation(module, Span::Fake())));
  EXPECT_EQ(before_single, 2);
  EXPECT_EQ(before_multi, 1);
}

TEST(TypeAnnotationFilterTest, StopsCapturingVariablesAfterRejection) {
  FileTable file_table;
  Module module("test", /*fs_path=*/std::nullopt, file_table);
  NameDef* def = module.Make<NameDef>(Span::Fake(), "T", /*definer=*/nullptr);
  NameRef* ref = module.Make<NameRef>(Span::Fake(), "T", def);
  TypeAnnotation* annotation = module.Make<TypeVariableTypeAnnotation>(ref);
  absl::flat_hash_set<const NameRef*> before;
  absl::flat_hash_set<const NameRef*> after;
  TypeAnnotationFilter filter =
      TypeAnnotationFilter::CaptureVariables(&before)
          .Chain(TypeAnnotationFilter::BlockRecursion(annotation))
          .Chain(TypeAnnotationFilter::CaptureVariables(&after));

  EXPECT_TRUE(filter.Filter(annotation));
  EXPECT_TRUE(before.contains(ref));
  EXPECT_TRUE(after.empty());
}

}  // namespace
}  // namespace xls::dslx
