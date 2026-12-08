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
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest-spi.h"
#include "gtest/gtest.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xls/common/status/matchers.h"
#include "xls/common/status/status_macros.h"
#include "xls/ir/bits.h"
#include "xls/ir/function.h"
#include "xls/ir/function_base.h"
#include "xls/ir/function_builder.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/ir_test_base.h"
#include "xls/ir/node.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"
#include "xls/ir/topo_sort.h"
#include "xls/ir/value.h"
#include "xls/passes/basic_simplification_pass.h"
#include "xls/passes/constant_folding_pass.h"
#include "xls/passes/cse_pass.h"
#include "xls/passes/dce_pass.h"
#include "xls/passes/dfe_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/ir_equivalence_testutils.h"
#include "xls/solvers/prover_matchers.h"
#include "xls/solvers/solver.h"

namespace m = xls::op_matchers;
namespace xls::solvers {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

using ::testing::AllOf;
using ::testing::AnyOf;
using ::testing::Not;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;
using ::xls::solvers::IsProvenFalse;
using ::xls::solvers::IsProvenTrue;

static constexpr bool kHasMsan =
#if defined(ABSL_HAVE_MEMORY_SANITIZER)
    true;
#else
    false;
#endif

class EquivalenceTest : public IrTestBase {};

TEST_F(EquivalenceTest, NoOpIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.Add(x, y), fb.Subtract(x, y), fb.Subtract(y, x), fb.UMul(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(
      TryProveEquivalence(f, [](auto p, auto f) { return absl::OkStatus(); }),
      IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, ScopedNoOpIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.Add(x, y), fb.Subtract(x, y), fb.Subtract(y, x), fb.UMul(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalence(f);
}

TEST_F(EquivalenceTest, EquivalentTransformIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.Add(x, y), fb.UMul(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(
      TryProveEquivalence(f,
                          [](Package* p, Function* f) -> absl::Status {
                            // Reverse all the binary operations
                            XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort,
                                                 TopoSort(f));
                            for (Node* n : topo_sort) {
                              if (n->Is<BinOp>()) {
                                XLS_RETURN_IF_ERROR(
                                    n->ReplaceUsesWithNew<BinOp>(
                                         n->operand(1), n->operand(0), n->op())
                                        .status());
                              }
                            }
                            return absl::OkStatus();
                          }),
      IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, ScopedEquivalentTransformIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.Add(x, y), fb.UMul(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalence(f);
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<Node*> topo_sort, TopoSort(f));
  for (Node* n : topo_sort) {
    if (n->Is<BinOp>()) {
      XLS_ASSERT_OK(
          n->ReplaceUsesWithNew<BinOp>(n->operand(1), n->operand(0), n->op())
              .status());
    }
  }
}

TEST_F(EquivalenceTest, EquivalentArrayTransformIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Array({fb.Add(x, y), fb.UMul(x, y)}, p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(
      TryProveEquivalence(f,
                          [](Package* p, Function* f) -> absl::Status {
                            // Reverse all the binary operations
                            XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort,
                                                 TopoSort(f));
                            for (Node* n : topo_sort) {
                              if (n->Is<BinOp>()) {
                                XLS_RETURN_IF_ERROR(
                                    n->ReplaceUsesWithNew<BinOp>(
                                         n->operand(1), n->operand(0), n->op())
                                        .status());
                              }
                            }
                            return absl::OkStatus();
                          }),
      IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, ScopedEquivalentArrayTransformIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Array({fb.Add(x, y), fb.UMul(x, y)}, p->GetBitsType(32));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalence(f);
  // Reverse all the binary operations
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<Node*> topo_sort, TopoSort(f));
  for (Node* n : topo_sort) {
    if (n->Is<BinOp>()) {
      XLS_ASSERT_OK(
          n->ReplaceUsesWithNew<BinOp>(n->operand(1), n->operand(0), n->op())
              .status());
    }
  }
}

TEST_F(EquivalenceTest, EquivalentBitsTransformIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Add(x, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(
      TryProveEquivalence(f,
                          [](Package* p, Function* f) -> absl::Status {
                            // Reverse all the binary operations
                            XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort,
                                                 TopoSort(f));
                            for (Node* n : topo_sort) {
                              if (n->Is<BinOp>()) {
                                XLS_RETURN_IF_ERROR(
                                    n->ReplaceUsesWithNew<BinOp>(
                                         n->operand(1), n->operand(0), n->op())
                                        .status());
                              }
                            }
                            return absl::OkStatus();
                          }),
      IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, ScopedEquivalentBitsTransformIsEquivalent) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Add(x, y);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  ScopedVerifyEquivalence check_equivalence(f);
  // Reverse all the binary operations
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<Node*> topo_sort, TopoSort(f));
  for (Node* n : topo_sort) {
    if (n->Is<BinOp>()) {
      XLS_ASSERT_OK(
          n->ReplaceUsesWithNew<BinOp>(n->operand(1), n->operand(0), n->op())
              .status());
    }
  }
}

TEST_F(EquivalenceTest, DetectsNonEquivalentTransform) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.UDiv(x, y), fb.Subtract(x, y), fb.UMod(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(
      TryProveEquivalence(f,
                          [](Package* p, Function* f) -> absl::Status {
                            // Reverse all the binary operations
                            XLS_ASSIGN_OR_RETURN(std::vector<Node*> topo_sort,
                                                 TopoSort(f));
                            for (Node* n : topo_sort) {
                              if (n->Is<BinOp>()) {
                                XLS_RETURN_IF_ERROR(
                                    n->ReplaceUsesWithNew<BinOp>(
                                         n->operand(1), n->operand(0), n->op())
                                        .status());
                              }
                            }
                            return absl::OkStatus();
                          }),
      IsOkAndHolds(IsProvenFalse()));
}

constexpr int64_t kScopedNonEquivalentTransformCheckLine = __LINE__ + 2;
void ScopedNonEquivalentTransform(Function* f) {
  ScopedVerifyEquivalence check_equivalence(f);
  // Reverse all the binary operations
  XLS_ASSERT_OK_AND_ASSIGN(std::vector<Node*> topo_sort, TopoSort(f));
  for (Node* n : topo_sort) {
    if (n->Is<BinOp>()) {
      XLS_EXPECT_OK(
          n->ReplaceUsesWithNew<BinOp>(n->operand(1), n->operand(0), n->op())
              .status())
          << "Transform failed";
    }
  }
}

TEST_F(EquivalenceTest, ScopedDetectsNonEquivalentTransform) {
  if (kHasMsan) {
    GTEST_SKIP() << "Skipping ScopedVerifyEquivalence test; MSAN is enabled.";
  }
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(absl::StrCat(TestName(), "_test_function"), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.UDiv(x, y), fb.Subtract(x, y), fb.UMod(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_NONFATAL_FAILURE(
      ScopedNonEquivalentTransform(f),
      absl::StrCat(__FILE__, ":", kScopedNonEquivalentTransformCheckLine,
                   ": ScopedVerifyEquivalence failed to prove equivalence of "
                   "function ",
                   f->name(), " before & after changes"));
}

TEST_F(EquivalenceTest, DetectsReturnTypeChange) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.UDiv(x, y), fb.Subtract(x, y), fb.UMod(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(TryProveEquivalence(f,
                                  [](Package* p, Function* f) -> absl::Status {
                                    return f->set_return_value(f->param(0));
                                  }),
              Not(IsOk()));
}

void ScopedReturnTypeChange(Function* f) {
  ScopedVerifyEquivalence check_equivalence(f);
  XLS_ASSERT_OK(f->set_return_value(f->param(0)));
}

TEST_F(EquivalenceTest, ScopedDetectsReturnTypeChange) {
  if (kHasMsan) {
    GTEST_SKIP() << "Skipping ScopedVerifyEquivalence test; MSAN is enabled.";
  }
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(32));
  BValue y = fb.Param("y", p->GetBitsType(32));
  fb.Tuple({fb.UDiv(x, y), fb.Subtract(x, y), fb.UMod(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_NONFATAL_FAILURE(ScopedReturnTypeChange(f), "differing return types");
}

TEST_F(EquivalenceTest, CounterexampleIsValidPointers) {
  std::unique_ptr<Package> p = CreatePackage();
  Function* f1;
  Function* f2;
  BValue f1_x1;
  BValue f1_x2;
  BValue f2_x1;
  BValue f2_x2;
  {
    FunctionBuilder fb(absl::StrCat(TestName(), "_1"), p.get());
    f1_x1 = fb.Param("x1", p->GetBitsType(1));
    f1_x2 = fb.Param("x2", p->GetBitsType(1));
    fb.Concat({f1_x1, f1_x2});
    XLS_ASSERT_OK_AND_ASSIGN(f1, fb.Build());
  }
  {
    FunctionBuilder fb(absl::StrCat(TestName(), "_2"), p.get());
    f2_x1 = fb.Param("x1", p->GetBitsType(1));
    f2_x2 = fb.Param("x2", p->GetBitsType(1));
    fb.Concat({fb.Literal(UBits(0, 1)), f2_x2});

    XLS_ASSERT_OK_AND_ASSIGN(f2, fb.Build());
  }
  XLS_ASSERT_OK_AND_ASSIGN(ProverResult r, TryProveEquivalence(f1, f2));
  ASSERT_THAT(r, IsProvenFalse());
  ProvenFalse f = std::get<ProvenFalse>(r);
  EXPECT_THAT(
      f.counterexample,
      IsOkAndHolds(AnyOf(
          UnorderedElementsAre(
              Pair(AllOf(f1_x1.node(), m::Param("x1")), Value(UBits(1, 1))),
              Pair(AllOf(f2_x1.node(), m::Param("x1")), Value(UBits(1, 1))),
              Pair(AllOf(f1_x2.node(), m::Param("x2")), Value(UBits(0, 1))),
              Pair(AllOf(f2_x2.node(), m::Param("x2")), Value(UBits(0, 1)))),
          UnorderedElementsAre(
              Pair(AllOf(f1_x1.node(), m::Param("x1")), Value(UBits(1, 1))),
              Pair(AllOf(f2_x1.node(), m::Param("x1")), Value(UBits(1, 1))),
              Pair(AllOf(f1_x2.node(), m::Param("x2")), Value(UBits(1, 1))),
              Pair(AllOf(f2_x2.node(), m::Param("x2")), Value(UBits(1, 1)))))));
}

TEST_F(EquivalenceTest, DetectsParamShift) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x1 = fb.Param("x1", p->GetBitsType(16));
  BValue x2 = fb.Param("x2", p->GetBitsType(16));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue x = fb.Concat({x1, x2});
  fb.Tuple({fb.UDiv(x, y), fb.Subtract(x, y), fb.UMod(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());
  EXPECT_THAT(TryProveEquivalence(f,
                                  [](Package* p, Function* f) -> absl::Status {
                                    return f->MoveParamToIndex(f->param(2), 0);
                                  }),
              Not(IsOk()));
}

void ScopedParamShift(Function* f) {
  ScopedVerifyEquivalence check_equivalence(f);
  XLS_ASSERT_OK(f->MoveParamToIndex(f->param(2), 0));
}

TEST_F(EquivalenceTest, ScopedDetectsParamShift) {
  if (kHasMsan) {
    GTEST_SKIP() << "Skipping ScopedVerifyEquivalence test; MSAN is enabled.";
  }

  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x1 = fb.Param("x1", p->GetBitsType(16));
  BValue x2 = fb.Param("x2", p->GetBitsType(16));
  BValue y = fb.Param("y", p->GetBitsType(32));
  BValue x = fb.Concat({x1, x2});
  fb.Tuple({fb.UDiv(x, y), fb.Subtract(x, y), fb.UMod(x, y)});
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.Build());

  EXPECT_NONFATAL_FAILURE(ScopedParamShift(f), "differing parameter 0 types");
}

TEST_F(EquivalenceTest, MultiFunctionDetectsSame) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  fb1.Add(fb1.Param("x", p1->GetBitsType(32)),
          fb1.Param("y", p1->GetBitsType(32)));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  fb2.Add(fb2.Param("x", p2->GetBitsType(32)),
          fb2.Param("y", p2->GetBitsType(32)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.Build());

  EXPECT_THAT(TryProveEquivalence(f1, f2), IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, MultiFunctionDetectsDifference) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  fb1.Add(fb1.Param("x", p1->GetBitsType(32)),
          fb1.Param("y", p1->GetBitsType(32)));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  fb2.Add(
      fb2.Add(fb2.Literal(UBits(1, 32)), fb2.Param("x", p2->GetBitsType(32))),
      fb2.Param("y", p2->GetBitsType(32)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.Build());

  EXPECT_THAT(TryProveEquivalence(f1, f2), IsOkAndHolds(IsProvenFalse()));
}

TEST_F(EquivalenceTest, MultiFunctionIgnoresAssert) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue y1 = fb1.Param("y", p1->GetBitsType(32));
  fb1.Assert(fb1.Literal(Value::Token()), fb1.Eq(y1, y1), "foobar");
  fb1.Add(fb1.Param("x", p1->GetBitsType(32)), y1);

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue y2 = fb2.Param("y", p2->GetBitsType(32));
  fb2.Assert(fb2.Literal(Value::Token()), fb2.Eq(y2, y2), "foobar");
  fb2.Add(y2, fb2.Param("x", p2->GetBitsType(32)));

  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.Build());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.Build());

  EXPECT_THAT(TryProveEquivalence(f1, f2, /*ignore_asserts=*/true),
              IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, DetectsMismatchedAssertCondition) {
  std::unique_ptr<Package> original_pkg = CreatePackage();
  FunctionBuilder fb1(TestName(), original_pkg.get());
  BValue x1 = fb1.Param("x", original_pkg->GetBitsType(1));
  fb1.Assert(fb1.Literal(Value::Token()), x1, "x must be one", "label_a");
  fb1.Identity(x1);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.Build());

  std::unique_ptr<Package> transformed_pkg = CreatePackage();
  FunctionBuilder fb2(TestName(), transformed_pkg.get());
  BValue x2 = fb2.Param("x", transformed_pkg->GetBitsType(1));
  fb2.Assert(fb2.Literal(Value::Token()), fb2.Not(x2), "x must be one",
             "label_a");
  fb2.Identity(x2);
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.Build());

  EXPECT_THAT(TryProveEquivalence(f1, f2), IsOkAndHolds(IsProvenFalse()));
}

TEST_F(EquivalenceTest, ExtraAssertThatCanFireFails) {
  std::unique_ptr<Package> pkg_base = CreatePackage();
  FunctionBuilder fb_base(TestName(), pkg_base.get());
  BValue x_base = fb_base.Param("x", pkg_base->GetBitsType(1));
  fb_base.Identity(x_base);
  XLS_ASSERT_OK_AND_ASSIGN(Function * base, fb_base.Build());

  std::unique_ptr<Package> pkg_extra = CreatePackage();
  FunctionBuilder fb_extra(TestName(), pkg_extra.get());
  BValue x_extra = fb_extra.Param("x", pkg_extra->GetBitsType(1));
  fb_extra.Assert(fb_extra.Literal(Value::Token()), x_extra, "added",
                  "new_label");
  fb_extra.Identity(x_extra);
  XLS_ASSERT_OK_AND_ASSIGN(Function * with_assert, fb_extra.Build());

  EXPECT_THAT(TryProveEquivalence(base, with_assert),
              IsOkAndHolds(IsProvenFalse()));
}

TEST_F(EquivalenceTest, ExtraAssertThatIsTautologyPasses) {
  std::unique_ptr<Package> pkg_base = CreatePackage();
  FunctionBuilder fb_base(TestName(), pkg_base.get());
  BValue x_base = fb_base.Param("x", pkg_base->GetBitsType(1));
  fb_base.Identity(x_base);
  XLS_ASSERT_OK_AND_ASSIGN(Function * base, fb_base.Build());

  std::unique_ptr<Package> pkg_extra = CreatePackage();
  FunctionBuilder fb_extra(TestName(), pkg_extra.get());
  BValue x_extra = fb_extra.Param("x", pkg_extra->GetBitsType(1));
  fb_extra.Assert(fb_extra.Literal(Value::Token()),
                  fb_extra.Literal(Value(UBits(1, 1))), "added", "new_label");
  fb_extra.Identity(x_extra);
  XLS_ASSERT_OK_AND_ASSIGN(Function * with_assert, fb_extra.Build());

  EXPECT_THAT(TryProveEquivalence(base, with_assert),
              IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, IgnoredAssertWithConditionConeBothSolvers) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue x1 = fb1.Param("x", p1->GetBitsType(8));
  BValue y1 = fb1.Param("y", p1->GetBitsType(8));
  BValue cond = fb1.UGt(fb1.Add(x1, y1), fb1.Literal(UBits(10, 8)));
  fb1.Assert(fb1.Literal(Value::Token()), cond, "ignored assert", "lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1,
                           fb1.BuildWithReturnValue(fb1.Add(x1, y1)));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue x2 = fb2.Param("x", p2->GetBitsType(8));
  BValue y2 = fb2.Param("y", p2->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2,
                           fb2.BuildWithReturnValue(fb2.Add(y2, x2)));

  EXPECT_THAT(
      TryProveEquivalence(f1, f2, /*ignore_asserts=*/true, SolverKind::kZ3),
      IsOkAndHolds(IsProvenTrue()));
  EXPECT_THAT(TryProveEquivalence(f1, f2, /*ignore_asserts=*/true,
                                  SolverKind::kBitwuzla),
              IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, CounterexampleIsValidPointersBitwuzla) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb1(absl::StrCat(TestName(), "_1"), p.get());
  BValue f1_x = fb1.Param("x", p->GetBitsType(1));
  BValue f1_y = fb1.Param("y", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1,
                           fb1.BuildWithReturnValue(fb1.Concat({f1_x, f1_y})));

  FunctionBuilder fb2(absl::StrCat(TestName(), "_2"), p.get());
  BValue f2_x = fb2.Param("x", p->GetBitsType(1));
  BValue f2_y = fb2.Param("y", p->GetBitsType(1));
  XLS_ASSERT_OK_AND_ASSIGN(
      Function * f2,
      fb2.BuildWithReturnValue(fb2.Concat({fb2.Literal(UBits(0, 1)), f2_y})));

  XLS_ASSERT_OK_AND_ASSIGN(ProverResult result,
                           TryProveEquivalence(f1, f2, SolverKind::kBitwuzla));
  ASSERT_THAT(result, IsProvenFalse());
  const ProvenFalse& fail = std::get<ProvenFalse>(result);
  EXPECT_THAT(
      fail.counterexample,
      IsOkAndHolds(
          AnyOf(UnorderedElementsAre(Pair(f1_x.node(), Value(UBits(1, 1))),
                                     Pair(f2_x.node(), Value(UBits(1, 1))),
                                     Pair(f1_y.node(), Value(UBits(0, 1))),
                                     Pair(f2_y.node(), Value(UBits(0, 1)))),
                UnorderedElementsAre(Pair(f1_x.node(), Value(UBits(1, 1))),
                                     Pair(f2_x.node(), Value(UBits(1, 1))),
                                     Pair(f1_y.node(), Value(UBits(1, 1))),
                                     Pair(f2_y.node(), Value(UBits(1, 1)))))));
}

class CallbackFunctionPass final : public OptimizationFunctionBasePass {
 public:
  explicit CallbackFunctionPass(
      absl::AnyInvocable<absl::StatusOr<bool>(Function*) const> callback)
      : OptimizationFunctionBasePass("callback_pass", "Test callback pass"),
        callback_(std::move(callback)) {}

 protected:
  absl::StatusOr<bool> RunOnFunctionBaseInternal(
      FunctionBase* f, const OptimizationPassOptions& options,
      PassResults* results, OptimizationContext& context) const override {
    return callback_(f->AsFunctionOrDie());
  }

 private:
  absl::AnyInvocable<absl::StatusOr<bool>(Function*) const> callback_;
};

TEST_F(EquivalenceTest, MiterPassReceivesCleanMiterWithoutDeadAssertCones) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue x1 = fb1.Param("x", p1->GetBitsType(8));
  BValue dead_cmp = fb1.UGt(x1, fb1.Literal(UBits(7, 8)));
  fb1.Assert(fb1.Literal(Value::Token()), dead_cmp, "dead assert");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.BuildWithReturnValue(x1));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue x2 = fb2.Param("x", p2->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.BuildWithReturnValue(x2));

  bool spy_ran = false;
  CallbackFunctionPass spy([&](Function* miter) -> absl::StatusOr<bool> {
    spy_ran = true;
    for (Node* n : miter->nodes()) {
      EXPECT_FALSE(n->Is<Assert>()) << n->ToString();
      EXPECT_NE(n->op(), Op::kUGt) << n->ToString();
    }
    return false;
  });

  EquivalenceOptions options{
      .ignore_asserts = true,
      .miter_pass = &spy,
  };
  EXPECT_THAT(TryProveEquivalence(f1, f2, options),
              IsOkAndHolds(IsProvenTrue()));
  EXPECT_TRUE(spy_ran);
}

TEST_F(EquivalenceTest, MiterPassReplacingReturnValueDoesNotDangle) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue x1 = fb1.Param("x", p1->GetBitsType(8));
  BValue y1 = fb1.Param("y", p1->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1,
                           fb1.BuildWithReturnValue(fb1.Add(x1, y1)));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue x2 = fb2.Param("x", p2->GetBitsType(8));
  BValue y2 = fb2.Param("y", p2->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2,
                           fb2.BuildWithReturnValue(fb2.Add(y2, x2)));

  // Replace the miter root and delete the original TestCheck node so any stale
  // pre-pass pointer to `new_ret` would dangle.
  CallbackFunctionPass replace_root(
      [](Function* miter) -> absl::StatusOr<bool> {
        Node* old_ret = miter->return_value();
        XLS_ASSIGN_OR_RETURN(
            Node * replacement,
            miter->MakeNode<CompareOp>(SourceInfo(), old_ret->operand(0),
                                       old_ret->operand(1), Op::kEq));
        XLS_RETURN_IF_ERROR(miter->set_return_value(replacement));
        XLS_RETURN_IF_ERROR(miter->RemoveNode(old_ret));
        return true;
      });

  EquivalenceOptions options{
      .miter_pass = &replace_root,
  };
  EXPECT_THAT(TryProveEquivalence(f1, f2, options),
              IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest, MiterPassShortCircuitsConstantOneWithoutSolver) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue x1 = fb1.Param("x", p1->GetBitsType(16));
  BValue y1 = fb1.Param("y", p1->GetBitsType(16));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1,
                           fb1.BuildWithReturnValue(fb1.Add(x1, y1)));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue x2 = fb2.Param("x", p2->GetBitsType(16));
  BValue y2 = fb2.Param("y", p2->GetBitsType(16));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2,
                           fb2.BuildWithReturnValue(fb2.Add(x2, y2)));

  OptimizationCompoundPass miter_pipeline("miter", "Miter simplify");
  miter_pipeline.Add<CsePass>();
  miter_pipeline.Add<BasicSimplificationPass>();
  miter_pipeline.Add<DeadCodeEliminationPass>();

  // SolverKind::kUnspecified fails if CreateSolver is invoked, proving the
  // constant-1 short-circuit bypassed the solver.
  EquivalenceOptions options{
      .solver = SolverKind::kUnspecified,
      .miter_pass = &miter_pipeline,
  };
  EXPECT_THAT(TryProveEquivalence(f1, f2, options),
              IsOkAndHolds(IsProvenTrue()));
}

TEST_F(EquivalenceTest,
       MiterPassShortCircuitsConstantZeroWithCompleteCounterexample) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue b1 = fb1.Param("b", p1->GetBitsType(4));
  BValue t1 = fb1.Param(
      "t", p1->GetTupleType({p1->GetBitsType(2), p1->GetBitsType(3)}));
  BValue a1 = fb1.Param("arr", p1->GetArrayType(2, p1->GetBitsType(2)));
  BValue tok1 = fb1.Param("tok", p1->GetTokenType());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1,
                           fb1.BuildWithReturnValue(fb1.Literal(UBits(0, 4))));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue b2 = fb2.Param("b", p2->GetBitsType(4));
  BValue t2 = fb2.Param(
      "t", p2->GetTupleType({p2->GetBitsType(2), p2->GetBitsType(3)}));
  BValue a2 = fb2.Param("arr", p2->GetArrayType(2, p2->GetBitsType(2)));
  BValue tok2 = fb2.Param("tok", p2->GetTokenType());
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2,
                           fb2.BuildWithReturnValue(fb2.Literal(UBits(1, 4))));

  OptimizationCompoundPass miter_pipeline("miter", "Miter simplify");
  miter_pipeline.Add<ConstantFoldingPass>();
  miter_pipeline.Add<DeadCodeEliminationPass>();

  EquivalenceOptions options{
      .solver = SolverKind::kUnspecified,
      .miter_pass = &miter_pipeline,
  };
  XLS_ASSERT_OK_AND_ASSIGN(ProverResult result,
                           TryProveEquivalence(f1, f2, options));
  ASSERT_THAT(result, IsProvenFalse());
  const ProvenFalse& fail = std::get<ProvenFalse>(result);
  Value zero_tuple = Value::Tuple({Value(UBits(0, 2)), Value(UBits(0, 3))});
  XLS_ASSERT_OK_AND_ASSIGN(Value zero_array, Value::UBitsArray({0, 0}, 2));
  EXPECT_THAT(
      fail.counterexample,
      IsOkAndHolds(UnorderedElementsAre(
          Pair(b1.node(), Value(UBits(0, 4))),
          Pair(b2.node(), Value(UBits(0, 4))), Pair(t1.node(), zero_tuple),
          Pair(t2.node(), zero_tuple), Pair(a1.node(), zero_array),
          Pair(a2.node(), zero_array), Pair(tok1.node(), Value::Token()),
          Pair(tok2.node(), Value::Token()))));
}

TEST_F(EquivalenceTest, PreJoinPassDoesNotMutateInputsAndSetsTop) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue x1 = fb1.Param("x", p1->GetBitsType(8));
  BValue const_add =
      fb1.Add(fb1.Literal(UBits(1, 8)), fb1.Literal(UBits(2, 8)));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1,
                           fb1.BuildWithReturnValue(fb1.Add(x1, const_add)));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue x2 = fb2.Param("x", p2->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.BuildWithReturnValue(fb2.Add(
                                              x2, fb2.Literal(UBits(3, 8)))));

  // Include DFE to verify each isolated pre-join package has its top set.
  OptimizationCompoundPass pre_join("pre_join", "Pre-join simplify");
  pre_join.Add<DeadFunctionEliminationPass>();
  pre_join.Add<ConstantFoldingPass>();
  pre_join.Add<DeadCodeEliminationPass>();

  OptimizationCompoundPass miter("miter", "Miter simplify");
  miter.Add<CsePass>();
  miter.Add<BasicSimplificationPass>();
  miter.Add<DeadCodeEliminationPass>();

  EquivalenceOptions options{
      .solver = SolverKind::kUnspecified,
      .pre_join_pass = &pre_join,
      .miter_pass = &miter,
  };
  EXPECT_THAT(TryProveEquivalence(f1, f2, options),
              IsOkAndHolds(IsProvenTrue()));
  // Verify original function f1 was not mutated by pre_join_pass.
  EXPECT_THAT(f1->return_value(),
              m::Add(m::Param("x"), m::Add(m::Literal(1), m::Literal(2))));
}

TEST_F(EquivalenceTest, PreJoinPassRespectsIgnoreAssertsPolicy) {
  std::unique_ptr<Package> p1 = CreatePackage();
  FunctionBuilder fb1(TestName(), p1.get());
  BValue x1 = fb1.Param("x", p1->GetBitsType(1));
  fb1.Assert(fb1.Literal(Value::Token()), x1, "must be one", "lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f1, fb1.BuildWithReturnValue(x1));

  std::unique_ptr<Package> p2 = CreatePackage();
  FunctionBuilder fb2(TestName(), p2.get());
  BValue x2 = fb2.Param("x", p2->GetBitsType(1));
  fb2.Assert(fb2.Literal(Value::Token()), fb2.Not(x2), "must be one", "lbl");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f2, fb2.BuildWithReturnValue(x2));

  // With ignore_asserts=false, asserts remain visible and mismatch is detected
  // with counterexample pointers mapped back to the original inputs.
  ConstantFoldingPass cf;
  EquivalenceOptions strict_options{
      .ignore_asserts = false,
      .pre_join_pass = &cf,
  };
  XLS_ASSERT_OK_AND_ASSIGN(ProverResult strict_result,
                           TryProveEquivalence(f1, f2, strict_options));
  ASSERT_THAT(strict_result, IsProvenFalse());
  EXPECT_THAT(std::get<ProvenFalse>(strict_result).counterexample,
              IsOkAndHolds(AnyOf(
                  UnorderedElementsAre(Pair(x1.node(), Value(UBits(0, 1))),
                                       Pair(x2.node(), Value(UBits(0, 1)))),
                  UnorderedElementsAre(Pair(x1.node(), Value(UBits(1, 1))),
                                       Pair(x2.node(), Value(UBits(1, 1)))))));

  // With ignore_asserts=true, asserts are stripped prior to pre_join_pass.
  int64_t spy_calls = 0;
  CallbackFunctionPass spy([&](Function* fn) -> absl::StatusOr<bool> {
    ++spy_calls;
    for (Node* n : fn->nodes()) {
      EXPECT_FALSE(n->Is<Assert>()) << n->ToString();
    }
    return false;
  });
  EquivalenceOptions ignore_options{
      .ignore_asserts = true,
      .pre_join_pass = &spy,
  };
  EXPECT_THAT(TryProveEquivalence(f1, f2, ignore_options),
              IsOkAndHolds(IsProvenTrue()));
  EXPECT_EQ(spy_calls, 2);
}

TEST_F(EquivalenceTest, InternalCleanupDoesNotConsumeCallerBisectLimit) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  fb.Assert(fb.Literal(Value::Token()), fb.UGt(x, fb.Literal(UBits(7, 8))),
            "assert");
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(x));

  int64_t pre_join_calls = 0;
  CallbackFunctionPass pre_join([&](Function*) -> absl::StatusOr<bool> {
    ++pre_join_calls;
    return false;
  });
  int64_t miter_calls = 0;
  CallbackFunctionPass miter([&](Function*) -> absl::StatusOr<bool> {
    ++miter_calls;
    return false;
  });
  // A bisect limit of 1 lets exactly one caller-supplied pass invocation run
  // per pass run; the internal assert/DCE cleanup must not use it up.
  OptimizationPassOptions pass_options;
  pass_options.bisect_limit = 1;
  EquivalenceOptions options{
      .ignore_asserts = true,
      .pre_join_pass = &pre_join,
      .miter_pass = &miter,
      .pass_options = pass_options,
  };
  EXPECT_THAT(TryProveEquivalence(f, f, options), IsOkAndHolds(IsProvenTrue()));
  EXPECT_EQ(pre_join_calls, 2);
  EXPECT_EQ(miter_calls, 1);
}

TEST_F(EquivalenceTest, PassFailuresAndIllegalSignatureMutationsReturnError) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(x));

  CallbackFunctionPass failing_pass([](Function*) -> absl::StatusOr<bool> {
    return absl::FailedPreconditionError("injected pass failure");
  });
  EXPECT_THAT(TryProveEquivalence(
                  f, f, EquivalenceOptions{.pre_join_pass = &failing_pass}),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(TryProveEquivalence(
                  f, f, EquivalenceOptions{.miter_pass = &failing_pass}),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  CallbackFunctionPass bad_return_type(
      [](Function* fn) -> absl::StatusOr<bool> {
        XLS_ASSIGN_OR_RETURN(
            Literal * lit,
            fn->MakeNode<Literal>(SourceInfo(), Value(UBits(0, 16))));
        XLS_RETURN_IF_ERROR(fn->set_return_value(lit));
        return true;
      });
  EXPECT_THAT(TryProveEquivalence(
                  f, f, EquivalenceOptions{.pre_join_pass = &bad_return_type}),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(TryProveEquivalence(
                  f, f, EquivalenceOptions{.miter_pass = &bad_return_type}),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(EquivalenceTest, RunPassOverloadAcceptsEquivalenceOptions) {
  std::unique_ptr<Package> p = CreatePackage();
  FunctionBuilder fb(TestName(), p.get());
  BValue x = fb.Param("x", p->GetBitsType(8));
  BValue y = fb.Param("y", p->GetBitsType(8));
  XLS_ASSERT_OK_AND_ASSIGN(Function * f, fb.BuildWithReturnValue(fb.Add(x, y)));

  OptimizationCompoundPass miter("miter", "Miter simplify");
  miter.Add<CsePass>();
  miter.Add<BasicSimplificationPass>();
  miter.Add<DeadCodeEliminationPass>();

  EquivalenceOptions options{
      .solver = SolverKind::kUnspecified,
      .miter_pass = &miter,
  };
  EXPECT_THAT(
      TryProveEquivalence(
          f, [](Package*, Function*) { return absl::OkStatus(); }, options),
      IsOkAndHolds(IsProvenTrue()));
}

}  // namespace
}  // namespace xls::solvers
