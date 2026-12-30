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

#include "xls/ir/ir_resource_limits.h"

#include <optional>

#include "gtest/gtest.h"

namespace xls {
namespace {

TEST(IrResourceLimitsTest, TypeLimitsDefaultsAreUnlimited) {
  constexpr IrTypeLimits limits;
  EXPECT_EQ(limits.max_depth, std::nullopt);
  EXPECT_EQ(limits.max_bit_width, std::nullopt);
  EXPECT_EQ(limits.max_flat_bits, std::nullopt);
  EXPECT_EQ(limits.max_value_nodes, std::nullopt);
  EXPECT_EQ(limits.max_tree_nodes, std::nullopt);
  EXPECT_EQ(limits, IrTypeLimits::Unlimited());
}

TEST(IrResourceLimitsTest, PackageLimitsDefaultsAreUnlimited) {
  constexpr IrPackageLimits limits;
  EXPECT_EQ(limits.max_function_bases, std::nullopt);
  EXPECT_EQ(limits.max_hierarchy_depth, std::nullopt);
  EXPECT_EQ(limits.max_node_id, std::nullopt);
  EXPECT_EQ(limits.max_elaborated_instances, std::nullopt);
  EXPECT_EQ(limits.max_total_literal_bits, std::nullopt);
  EXPECT_EQ(limits.max_total_literal_value_nodes, std::nullopt);
  EXPECT_EQ(limits, IrPackageLimits::Unlimited());
}

TEST(IrResourceLimitsTest, TypeLimitsUntrustedDefaultsPopulatesAllBounds) {
  constexpr IrTypeLimits limits = IrTypeLimits::UntrustedDefaults();
  ASSERT_TRUE(limits.max_depth.has_value());
  ASSERT_TRUE(limits.max_bit_width.has_value());
  ASSERT_TRUE(limits.max_flat_bits.has_value());
  ASSERT_TRUE(limits.max_value_nodes.has_value());
  ASSERT_TRUE(limits.max_tree_nodes.has_value());
  EXPECT_GT(*limits.max_depth, 0);
  EXPECT_GT(*limits.max_bit_width, 0);
  EXPECT_GT(*limits.max_flat_bits, 0);
  EXPECT_GT(*limits.max_value_nodes, 0);
  EXPECT_GT(*limits.max_tree_nodes, 0);
  EXPECT_NE(limits, IrTypeLimits::Unlimited());
}

TEST(IrResourceLimitsTest, PackageLimitsUntrustedDefaultsPopulatesAllBounds) {
  constexpr IrPackageLimits limits = IrPackageLimits::UntrustedDefaults();
  ASSERT_TRUE(limits.max_function_bases.has_value());
  ASSERT_TRUE(limits.max_hierarchy_depth.has_value());
  ASSERT_TRUE(limits.max_node_id.has_value());
  ASSERT_TRUE(limits.max_elaborated_instances.has_value());
  ASSERT_TRUE(limits.max_total_literal_bits.has_value());
  ASSERT_TRUE(limits.max_total_literal_value_nodes.has_value());
  EXPECT_GT(*limits.max_function_bases, 0);
  EXPECT_GT(*limits.max_hierarchy_depth, 0);
  EXPECT_GT(*limits.max_node_id, 0);
  EXPECT_GT(*limits.max_elaborated_instances, 0);
  EXPECT_GT(*limits.max_total_literal_bits, 0);
  EXPECT_GT(*limits.max_total_literal_value_nodes, 0);
  EXPECT_NE(limits, IrPackageLimits::Unlimited());
}

TEST(IrResourceLimitsTest, NarrowingTypeLimitsLeavesOtherFieldsUnlimited) {
  constexpr IrTypeLimits limits{
      .max_depth = 16,
      .max_bit_width = 64,
  };
  EXPECT_EQ(limits.max_depth, 16);
  EXPECT_EQ(limits.max_bit_width, 64);
  EXPECT_EQ(limits.max_flat_bits, std::nullopt);
  EXPECT_EQ(limits.max_value_nodes, std::nullopt);
  EXPECT_EQ(limits.max_tree_nodes, std::nullopt);
  EXPECT_NE(limits, IrTypeLimits{});
}

TEST(IrResourceLimitsTest, NarrowingPackageLimitsLeavesOtherFieldsUnlimited) {
  constexpr IrPackageLimits limits{
      .max_hierarchy_depth = 32,
      .max_node_id = 1024,
  };
  EXPECT_EQ(limits.max_function_bases, std::nullopt);
  EXPECT_EQ(limits.max_hierarchy_depth, 32);
  EXPECT_EQ(limits.max_node_id, 1024);
  EXPECT_EQ(limits.max_elaborated_instances, std::nullopt);
  EXPECT_EQ(limits.max_total_literal_bits, std::nullopt);
  EXPECT_EQ(limits.max_total_literal_value_nodes, std::nullopt);
  EXPECT_NE(limits, IrPackageLimits{});
}

}  // namespace
}  // namespace xls
