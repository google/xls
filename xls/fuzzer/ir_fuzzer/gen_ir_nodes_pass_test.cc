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

#include <cstdint>
#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/fuzz_program.pb.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_test_library.h"
#include "xls/ir/bits.h"
#include "xls/ir/ir_matcher.h"
#include "xls/ir/lsb_or_msb.h"
#include "xls/ir/node.h"

namespace m = ::xls::op_matchers;

namespace xls {
namespace {

TEST(GenIrNodesPassTest, AddTwoLiterals) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 64
              }
            }
            value_bytes: "\x%x"
          }
        }
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 64
              }
            }
            value_bytes: "\x%x"
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 64
            }
          }
        }
      )",
      10, 20);
  auto expected_ir_node =
      m::Add(m::Literal(UBits(10, 64)), m::Literal(UBits(20, 64)));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AddTwoParams) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 64
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 64
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 64
            }
          }
        }
      )");
  auto expected_ir_node = m::Add(m::Param("p0"), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AddLiteralsAndParamsAndAdds) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 64
              }
            }
            value_bytes: "\x%x"
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 64
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 64
            }
          }
        }
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 64
              }
            }
            value_bytes: "\x%x"
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 64
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 3
            }
            rhs_idx {
              list_idx: 4
            }
            operands_type {
              bit_width: 64
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 2
            }
            rhs_idx {
              list_idx: 5
            }
            operands_type {
              bit_width: 64
            }
          }
        }
      )",
      10, 20);
  auto expected_ir_node =
      m::Add(m::Add(m::Literal(UBits(10, 64)), m::Param("p1")),
             m::Add(m::Literal(UBits(20, 64)), m::Param("p4")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AddOutOfBoundsIdxs) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 64
              }
            }
            value_bytes: "\x%x"
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 64
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 2
            }
            rhs_idx {
              list_idx: -1
            }
            operands_type {
              bit_width: 64
            }
          }
        }
      )",
      10);
  auto expected_ir_node = m::Add(m::Literal(UBits(10, 64)), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, LiteralValueOverBoundsOfSmallWidth) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 1
              }
            }
            value_bytes: "\x%x"
          }
        }
      )",
      1000000);
  auto expected_ir_node = m::Literal(UBits(0, 1));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AddDifferentWidthsWithExtensions) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 40
              coercion_method {
                change_bit_width_method {
                  increase_width_method: ZERO_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 40
              coercion_method {
                change_bit_width_method {
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Concat(m::Add(m::ZeroExt(m::Param("p0")), m::ZeroExt(m::Param("p0"))),
                m::Add(m::SignExt(m::Param("p0")), m::SignExt(m::Param("p0"))));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AddWithSliceAndExtension) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 50
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 25
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: ZERO_EXTEND_METHOD
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Add(m::ZeroExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 25));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AddWithLargeWidths) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 800
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 500
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 1000
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Add(m::ZeroExt(m::Param("p0")), m::ZeroExt(m::Param("p1")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleParam) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                tuple_elements {
                  tuple {
                    tuple_elements {
                      bits {
                        bit_width: 20
                      }
                    }
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::Param("p0");
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayParam) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  tuple {
                    tuple_elements {
                      bits {
                        bit_width: 10
                      }
                    }
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::Param("p0");
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleLiteral) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                tuple_elements {
                  tuple {
                    tuple_elements {
                      bits {
                        bit_width: 20
                      }
                    }
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::Literal();
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayLiteral) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              array {
                array_size: 3
                array_element {
                  tuple {
                    tuple_elements {
                      bits {
                        bit_width: 10
                      }
                    }
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::Literal();
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleExpandCoercion) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                coercion_method {
                  change_tuple_size_method {
                    increase_size_method: EXPAND_TUPLE_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expanded_tuple =
      m::Tuple(m::TupleIndex(m::Param("p1"), 0), m::Literal(0, 64));
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"),
      {m::Tuple(m::TupleIndex(expanded_tuple, 0),
                m::BitSlice(m::TupleIndex(expanded_tuple, 1)))});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayExpandCoercion) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              array {
                array_size: 1
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
                coercion_method {
                  change_array_size_method {
                    increase_size_method: EXPAND_ARRAY_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"),
      {m::Array(m::ArrayIndex(m::Param("p1"), {m::Literal(UBits(0, 64))},
                              op_matchers::AssumedInBounds()),
                m::Literal(0, 10))});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleShrinkCoercion) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                coercion_method {
                  change_tuple_size_method {
                    decrease_size_method: SHRINK_TUPLE_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto shrunk_tuple = m::Tuple(m::TupleIndex(m::Param("p1"), 0));
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"), {m::Tuple(m::TupleIndex(shrunk_tuple, 0))});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayShrinkCoercion) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              array {
                array_size: 1
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
                coercion_method {
                  change_array_size_method {
                    decrease_size_method: SHRINK_ARRAY_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"),
      {m::Array(m::ArrayIndex(m::Param("p1"), {m::Literal(UBits(0, 64))},
                              op_matchers::AssumedInBounds()))});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArraySliceCoercion) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              array {
                array_size: 1
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
                coercion_method {
                  change_array_size_method {
                    decrease_size_method: ARRAY_SLICE_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"),
      {m::ArraySlice(m::Param("p1"), m::Literal(UBits(0, 64)), 1)});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, CategoricalTypeMismatchCoercion) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::OneHotSelect(m::Param("p0"), {m::Tuple(m::Literal(UBits(0, 10)))});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleList) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: TUPLE_LIST_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::Tuple(m::Param("p0"), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ConcatOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Concat(m::Param("p0"), m::Param("p1"), m::Param("p2"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, EmptyConcat) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          concat {
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 100
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: ZERO_EXTEND_METHOD
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Add(m::ZeroExt(m::Concat()), m::ZeroExt(m::Concat()));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, EmptyConcatConsumedByOps) {
  std::string proto_string = R"(
    combine_list_method: TUPLE_LIST_METHOD
    fuzz_ops {
      concat {
      }
    }
    fuzz_ops {
      sign_extend {
        operand_idx { list_idx: 0 }
        bit_width: 4
      }
    }
    fuzz_ops {
      bit_slice {
        operand_idx { list_idx: 0 }
        start: 5
        bit_width: 3
      }
    }
    fuzz_ops {
      select {
        selector_idx { list_idx: 0 }
        cases_and_default_type {
          bits { bit_width: 4 }
        }
      }
    }
    fuzz_ops {
      one_hot_select {
        selector_idx { list_idx: 0 }
        case_idxs { list_idx: 1 }
        cases_type {
          bits { bit_width: 4 }
        }
      }
    }
    fuzz_ops {
      priority_select {
        selector_idx { list_idx: 0 }
        case_idxs { list_idx: 1 }
        default_value_idx { list_idx: 1 }
        cases_and_default_type {
          bits { bit_width: 4 }
        }
      }
    }
    fuzz_ops {
      add {
        lhs_idx { list_idx: 0 }
        rhs_idx { list_idx: 0 }
        operands_type {
          bit_width: 4
          coercion_method {
            change_bit_width_method {
              increase_width_method: SIGN_EXTEND_METHOD
            }
          }
        }
      }
    }
  )";
  auto empty_concat = m::Concat();
  auto expected_ir_node = m::Tuple(
      empty_concat, m::ZeroExt(empty_concat),
      m::BitSlice(empty_concat, /*start=*/0, /*width=*/0),
      m::Select(empty_concat, {m::Literal(UBits(0, 4))}),
      m::OneHotSelect(m::ZeroExt(empty_concat), {m::ZeroExt(empty_concat)}),
      m::PrioritySelect(empty_concat, /*cases=*/{}, m::ZeroExt(empty_concat)),
      m::Add(m::ZeroExt(empty_concat), m::ZeroExt(empty_concat)));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ConcatExceedsWidthLimit) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 500
              }
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 0
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(m::Param("p0"), m::Param("p0"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ShiftOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          shra {
            operand_idx {
              list_idx: 0
            }
            amount_idx {
              list_idx: 1
            }
          }
        }
        fuzz_ops {
          shrl {
            operand_idx {
              list_idx: 0
            }
            amount_idx {
              list_idx: 1
            }
          }
        }
        fuzz_ops {
          shll {
            operand_idx {
              list_idx: 0
            }
            amount_idx {
              list_idx: 1
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 4
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(m::Shra(m::Param("p0"), m::Param("p1")),
                                    m::Shrl(m::Param("p0"), m::Param("p1")),
                                    m::Shll(m::Param("p0"), m::Param("p1")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, NaryOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          or_op {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 1
            }
            operands_type {
              bit_width: 20
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          nor {
          }
        }
        fuzz_ops {
          xor_op {
            operand_idxs {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          and_op {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          nand {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 4
            }
            operand_idxs {
              list_idx: 5
            }
            operand_idxs {
              list_idx: 6
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(
      m::Or(m::SignExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 20)),
      m::Nor(m::Literal(UBits(0, 0))), m::Xor(m::Param("p0")),
      m::And(m::Param("p0"), m::Param("p0")),
      m::Nand(m::Param("p0"), m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ReduceOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          and_reduce {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          or_reduce {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          xor_reduce {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Concat(m::AndReduce(m::Param("p0")), m::OrReduce(m::Param("p0")),
                m::XorReduce(m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, MulOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          umul {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            bit_width: 30
          }
        }
        fuzz_ops {
          umul {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            bit_width: 500
          }
        }
        fuzz_ops {
          smul {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            bit_width: 5
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 4
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(m::UMul(m::Param("p0"), m::Param("p1")),
                                    m::UMul(m::Param("p0"), m::Param("p1")),
                                    m::SMul(m::Param("p0"), m::Param("p1")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, MulpOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          umulp {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            bit_width: 30
          }
        }
        fuzz_ops {
          umulp {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            bit_width: 500
          }
        }
        fuzz_ops {
          smulp {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            bit_width: 5
          }
        }
        fuzz_ops {
          tuple {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 4
            }
          }
        }
      )");
  auto expected_ir_node = m::Tuple(m::UMulp(m::Param("p0"), m::Param("p1")),
                                   m::UMulp(m::Param("p0"), m::Param("p1")),
                                   m::SMulp(m::Param("p0"), m::Param("p1")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, DivOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          udiv {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 20
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          sdiv {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(
      m::UDiv(m::SignExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 20)),
      m::SDiv(m::Param("p0"), m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ModOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          umod {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 20
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          smod {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(
      m::UMod(m::SignExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 20)),
      m::SMod(m::Param("p0"), m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, AssociativeOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 20
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          subtract {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(
      m::Add(m::SignExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 20)),
      m::Sub(m::Param("p0"), m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ComparisonOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          ule {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 20
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          ult {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          uge {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          ugt {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          sle {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          slt {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          sge {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          sgt {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          eq {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          ne {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 10
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 4
            }
            operand_idxs {
              list_idx: 5
            }
            operand_idxs {
              list_idx: 6
            }
            operand_idxs {
              list_idx: 7
            }
            operand_idxs {
              list_idx: 8
            }
            operand_idxs {
              list_idx: 9
            }
            operand_idxs {
              list_idx: 10
            }
            operand_idxs {
              list_idx: 11
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(
      m::ULe(m::SignExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 20)),
      m::ULt(m::Param("p0"), m::Param("p0")),
      m::UGe(m::Param("p0"), m::Param("p0")),
      m::UGt(m::Param("p0"), m::Param("p0")),
      m::SLe(m::Param("p0"), m::Param("p0")),
      m::SLt(m::Param("p0"), m::Param("p0")),
      m::SGe(m::Param("p0"), m::Param("p0")),
      m::SGt(m::Param("p0"), m::Param("p0")),
      m::Eq(m::Param("p0"), m::Param("p0")),
      m::Ne(m::Param("p0"), m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, InvertOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          negate {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          not_op {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Concat(m::Neg(m::Param("p0")), m::Not(m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, SelectOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 2
            }
            cases_and_default_type {
              bits {
                bit_width: 20
                coercion_method {
                  change_bit_width_method {
                    decrease_width_method: BIT_SLICE_METHOD
                    increase_width_method: SIGN_EXTEND_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::Select(
      m::Param("p0"),
      {m::SignExt(m::Param("p1")), m::BitSlice(m::Param("p2"), 0, 20)});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, SelectWithLargeSelectorWidth) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1000
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            default_value_idx {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Select(m::Param("p0"), {m::Param("p1")}, m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, SelectWithSmallSelectorWidth) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Select(m::Param("p0"), {m::Param("p1"), m::Param("p1")});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, SelectWithUselessDefault) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            default_value_idx {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Select(m::Param("p0"), {m::Param("p1"), m::Param("p1")});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, SelectNeedingDefault) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Select(m::Param("p0"), {m::Param("p1")}, m::ZeroExt(m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, SelectWith64BitSelectorAndManyCases) {
  // 64 cases can never cover a 64-bit selector, so a default is required.
  std::string case_idxs;
  for (int64_t i = 0; i < 64; ++i) {
    absl::StrAppend(&case_idxs, "case_idxs { list_idx: 1 }\n");
  }
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 64
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          select {
            selector_idx {
              list_idx: 0
            }
            %s
            default_value_idx {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )",
      case_idxs);
  std::vector<testing::Matcher<const Node*>> expected_cases(64, m::Param("p1"));
  auto expected_ir_node =
      m::Select(m::Param("p0"), expected_cases, m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, OneHotOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1000
              }
            }
          }
        }
        fuzz_ops {
          one_hot {
            operand_idx {
              list_idx: 0
            }
            priority: LSB_PRIORITY
          }
        }
        fuzz_ops {
          one_hot {
            operand_idx {
              list_idx: 0
            }
            priority: MSB_PRIORITY
          }
        }
        fuzz_ops {
          one_hot {
            operand_idx {
              list_idx: 1
            }
          }
        }
        fuzz_ops {
          sign_extend {
            operand_idx {
              list_idx: 4
            }
            bit_width: 1000
          }
        }
        fuzz_ops {
          tuple {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 5
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Tuple(m::OneHot(m::Param("p0"), LsbOrMsb::kLsb),
               m::OneHot(m::Param("p0"), LsbOrMsb::kMsb),
               m::SignExt(m::OneHot(m::BitSlice(m::Param("p1"), 0, 999))));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, OneHotSelectOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 2
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 100
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 2
            }
            cases_type {
              bits {
                bit_width: 40
                coercion_method {
                  change_bit_width_method {
                    decrease_width_method: BIT_SLICE_METHOD
                    increase_width_method: SIGN_EXTEND_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"),
      {m::SignExt(m::Param("p1")), m::BitSlice(m::Param("p2"), 0, 40)});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, OneHotSelectWithLargeSelectorWidth) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 100
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              bits {
                bit_width: 20
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::OneHotSelect(m::BitSlice(m::Param("p0"), 0, 1), {m::Param("p1")});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, OneHotSelectWithNoCases) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 4
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            cases_type {
              bits {
                bit_width: 8
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::OneHotSelect(m::BitSlice(m::Param("p0"), 0, 1), {m::Literal(0, 8)});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, OneHotSelectWithExtraCases) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 3
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          one_hot_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            cases_type {
              bits {
                bit_width: 20
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::OneHotSelect(
      m::Param("p0"), {m::Param("p1"), m::Param("p1"), m::Param("p1")});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, PrioritySelectOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 2
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          priority_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 3
            }
            default_value_idx {
              list_idx: 2
            }
            cases_and_default_type {
              bits {
                bit_width: 20
                coercion_method {
                  change_bit_width_method {
                    decrease_width_method: BIT_SLICE_METHOD
                    increase_width_method: SIGN_EXTEND_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::PrioritySelect(
      m::Param("p0"),
      {m::SignExt(m::Param("p1")), m::BitSlice(m::Param("p3"), 0, 20)},
      m::Param("p2"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, PrioritySelectWithLargeSelectorWidth) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 100
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          priority_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            default_value_idx {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 20
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::PrioritySelect(m::BitSlice(m::Param("p0"), 0, 1),
                                            {m::Param("p1")}, m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, PrioritySelectWithExtraCases) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 3
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          priority_select {
            selector_idx {
              list_idx: 0
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            case_idxs {
              list_idx: 1
            }
            cases_and_default_type {
              bits {
                bit_width: 20
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::PrioritySelect(
      m::Param("p0"), {m::Param("p1"), m::Param("p1"), m::Param("p1")},
      m::ZeroExt(m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, CountOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          clz {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          ctz {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(
      m::ZeroExt(
          m::Encode(m::OneHot(m::Reverse(m::Param("p0")), LsbOrMsb::kLsb))),
      m::ZeroExt(m::Encode(m::OneHot(m::Param("p0"), LsbOrMsb::kLsb))));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, MatchOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 40
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 50
              }
            }
          }
        }
        fuzz_ops {
          match {
            condition_idx {
              list_idx: 2
            }
            case_protos {
              clause_idx {
                list_idx: 0
              }
              value_idx {
                list_idx: 1
              }
            }
            case_protos {
              clause_idx {
                list_idx: 2
              }
              value_idx {
                list_idx: 3
              }
            }
            default_value_idx {
              list_idx: 3
            }
            operands_type {
              bit_width: 40
              coercion_method {
                change_bit_width_method {
                  decrease_width_method: BIT_SLICE_METHOD
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::PrioritySelect(
      m::Concat(m::Eq(m::Param("p2"), m::Param("p2")),
                m::Eq(m::Param("p2"), m::SignExt(m::Param("p0")))),
      {m::SignExt(m::Param("p1")), m::BitSlice(m::Param("p3"), 0, 40)},
      m::BitSlice(m::Param("p3"), 0, 40));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, MatchTrueOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 40
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 50
              }
            }
          }
        }
        fuzz_ops {
          match_true {
            case_protos {
              clause_idx {
                list_idx: 0
              }
              value_idx {
                list_idx: 1
              }
            }
            case_protos {
              clause_idx {
                list_idx: 2
              }
              value_idx {
                list_idx: 3
              }
            }
            default_value_idx {
              list_idx: 3
            }
            operands_coercion_method {
              change_bit_width_method {
                decrease_width_method: BIT_SLICE_METHOD
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::PrioritySelect(
      m::Concat(m::BitSlice(m::Param("p2"), 0, 1),
                m::BitSlice(m::Param("p0"), 0, 1)),
      {m::BitSlice(m::Param("p1"), 0, 1), m::BitSlice(m::Param("p3"), 0, 1)},
      m::BitSlice(m::Param("p3"), 0, 1));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          tuple {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 1
            }
          }
        }
      )");
  auto expected_ir_node = m::Tuple(m::Param("p0"), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          array {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 1
            }
            operands_type {
              bits {
                bit_width: 20
                coercion_method {
                  change_bit_width_method {
                    increase_width_method: SIGN_EXTEND_METHOD
                    decrease_width_method: BIT_SLICE_METHOD
                  }
                }
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Array(m::SignExt(m::Param("p0")), m::BitSlice(m::Param("p1"), 0, 20));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, TupleIndexOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 10
                  }
                }
                tuple_elements {
                  bits {
                    bit_width: 20
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          tuple_index {
            operand_idx {
              list_idx: 0
            }
            index: 0
          }
        }
      )");
  auto expected_ir_node = m::TupleIndex(m::Param("p0"), 0);
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayIndexOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          array_index {
            operand_idx {
              list_idx: 0
            }
            indices_idx {
              list_idx: 1
            }
          }
        }
      )");
  auto expected_ir_node = m::ArrayIndex(m::Param("p0"), {m::Param("p1")});
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArraySliceOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          array_slice {
            operand_idx {
              list_idx: 0
            }
            start_idx {
              list_idx: 1
            }
            width: 10
          }
        }
      )");
  // There doesn't appear to be a ArraySlice matcher.
  XLS_ASSERT_OK(BuildPackageFromProtoString(proto_string));
}

TEST(GenIrNodesPassTest, ArrayUpdateOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 5
              }
            }
          }
        }
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 10
              }
            }
            value_bytes: "\x%x"
          }
        }
        fuzz_ops {
          array_update {
            operand_idx {
              list_idx: 0
            }
            update_value_idx {
              list_idx: 1
            }
            indices_idx {
              list_idx: 2
            }
          }
        }
        fuzz_ops {
          array_update {
            operand_idx {
              list_idx: 0
            }
            update_value_idx {
              list_idx: 2
            }
            indices_idx {
              list_idx: 2
            }
            update_value_coercion_method {
              bits {
                change_bit_width_method {
                  increase_width_method: SIGN_EXTEND_METHOD
                }
              }
            }
          }
        }
        fuzz_ops {
          tuple {
            operand_idxs {
              list_idx: 4
            }
            operand_idxs {
              list_idx: 5
            }
          }
        }
      )",
      0);
  auto expected_ir_node = m::Tuple(
      m::ArrayUpdate(m::Param("p0"), m::Param("p1"), {m::Literal(0, 10)},
                     op_matchers::NotAssumedInBounds()),
      m::ArrayUpdate(m::Param("p0"), m::SignExt(m::Param("p2")),
                     {m::Literal(0, 10)}, op_matchers::NotAssumedInBounds()));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayConcatOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              array {
                array_size: 1
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          array_concat {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 1
            }
            element_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::ArrayConcat(m::Param("p0"), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ArrayConcatExceedsSizeLimit) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              array {
                array_size: 50
                array_element {
                  bits {
                    bit_width: 10
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          array_concat {
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 0
            }
            operand_idxs {
              list_idx: 0
            }
            element_type {
              bits {
                bit_width: 10
              }
            }
          }
        }
      )");
  auto expected_ir_node = m::ArrayConcat(m::Param("p0"), m::Param("p0"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ReverseOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          reverse {
            operand_idx {
              list_idx: 0
            }
          }
        }
      )");
  auto expected_ir_node = m::Reverse(m::Param("p0"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, IdentityOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          identity {
            operand_idx {
              list_idx: 0
            }
          }
        }
      )");
  auto expected_ir_node = m::Identity(m::Param("p0"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ExtendOps) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          sign_extend {
            operand_idx {
              list_idx: 0
            }
            bit_width: 20
          }
        }
        fuzz_ops {
          zero_extend {
            operand_idx {
              list_idx: 0
            }
            bit_width: 5
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Concat(m::SignExt(m::Param("p0")), m::ZeroExt(m::Param("p0")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, BitSliceOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          bit_slice {
            operand_idx {
              list_idx: 0
            }
            start: 0
            bit_width: 10
          }
        }
        fuzz_ops {
          bit_slice {
            operand_idx {
              list_idx: 0
            }
            start: 100
            bit_width: 10
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 1
            }
            operand_idxs {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node = m::Concat(m::BitSlice(m::Param("p0"), 0, 10),
                                    m::BitSlice(m::Param("p0"), 19, 1));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, BitSliceUpdateOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 30
              }
            }
          }
        }
        fuzz_ops {
          bit_slice_update {
            operand_idx {
              list_idx: 0
            }
            start_idx {
              list_idx: 1
            }
            update_value_idx {
              list_idx: 2
            }
          }
        }
      )");
  auto expected_ir_node =
      m::BitSliceUpdate(m::Param("p0"), m::Param("p1"), m::Param("p2"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, DynamicBitSliceOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          dynamic_bit_slice {
            operand_idx {
              list_idx: 0
            }
            start_idx {
              list_idx: 1
            }
            bit_width: 30
            operand_coercion_method {
              change_bit_width_method {
                increase_width_method: SIGN_EXTEND_METHOD
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::DynamicBitSlice(m::SignExt(m::Param("p0")), m::Param("p1"), 30);
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, EncodeOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          encode {
            operand_idx {
              list_idx: 0
            }
          }
        }
      )");
  auto expected_ir_node = m::Encode(m::Param("p0"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, DecodeOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          decode {
            operand_idx {
              list_idx: 0
            }
          }
        }
        fuzz_ops {
          decode {
            operand_idx {
              list_idx: 0
            }
            bit_width: 20
          }
        }
        fuzz_ops {
          decode {
            operand_idx {
              list_idx: 1
            }
            bit_width: 10
          }
        }
        fuzz_ops {
          concat {
            operand_idxs {
              list_idx: 2
            }
            operand_idxs {
              list_idx: 3
            }
            operand_idxs {
              list_idx: 4
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Concat(m::Decode(m::Param("p0")), m::Decode(m::Param("p0")),
                m::Decode(m::Param("p1")));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, GateOp) {
  std::string proto_string = absl::StrFormat(
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 10
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 20
              }
            }
          }
        }
        fuzz_ops {
          gate {
            condition_idx {
              list_idx: 0
            }
            data_idx {
              list_idx: 1
            }
            condition_coercion_method {
              change_bit_width_method {
                decrease_width_method: BIT_SLICE_METHOD
              }
            }
          }
        }
      )");
  auto expected_ir_node =
      m::Gate(m::BitSlice(m::Param("p0"), 0, 1), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, GateOpWithTupleData) {
  std::string proto_string =
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              tuple {
                tuple_elements {
                  bits {
                    bit_width: 8
                  }
                }
                tuple_elements {
                  bits {
                    bit_width: 4
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          gate {
            condition_idx {
              list_idx: 0
            }
            data_idx {
              list_idx: 1
            }
          }
        }
      )";
  auto expected_ir_node = m::Gate(m::Param("p0"), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, GateOpWithArrayData) {
  std::string proto_string =
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 1
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              array {
                array_size: 2
                array_element {
                  bits {
                    bit_width: 8
                  }
                }
              }
            }
          }
        }
        fuzz_ops {
          gate {
            condition_idx {
              list_idx: 0
            }
            data_idx {
              list_idx: 1
            }
          }
        }
      )";
  auto expected_ir_node = m::Gate(m::Param("p0"), m::Param("p1"));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, InvokeOp) {
  std::string proto_string =
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 32
              }
            }
            value_bytes: "\x0a"
          }
        }
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 32
              }
            }
            value_bytes: "\x14"
          }
        }
        fuzz_ops {
          define_function {
            combine_list_method: LAST_ELEMENT_METHOD
            next_nodes_consumed: 3
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 32
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 32
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 32
            }
          }
        }
        fuzz_ops {
          invoke {
            function_index: 0
            args_idxs {
              list_idx: 0
            }
            args_idxs {
              list_idx: 1
            }
          }
        }
      )";
  auto expected_ir_node =
      m::Invoke(m::Literal(UBits(10, 32)), m::Literal(UBits(20, 32)));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, InvokeOpWithCoercion) {
  std::string proto_string =
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 10
              }
            }
            value_bytes: "\x0a"
          }
        }
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 20
              }
            }
            value_bytes: "\x14"
          }
        }
        fuzz_ops {
          define_function {
            combine_list_method: LAST_ELEMENT_METHOD
            next_nodes_consumed: 3
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 32
              }
            }
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 32
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 1
            }
            operands_type {
              bit_width: 32
            }
          }
        }
        fuzz_ops {
          invoke {
            function_index: 0
            args_idxs {
              list_idx: 0
            }
            args_idxs {
              list_idx: 1
            }
          }
        }
      )";
  auto expected_ir_node = m::Invoke(m::ZeroExt(m::Literal(UBits(10, 10))),
                                    m::ZeroExt(m::Literal(UBits(20, 20))));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, InvokeOpByIndex) {
  std::string proto_string =
      R"(
        combine_list_method: LAST_ELEMENT_METHOD
        fuzz_ops {
          literal {
            type {
              bits {
                bit_width: 32
              }
            }
            value_bytes: "\x0a"
          }
        }
        fuzz_ops {
          define_function {
            combine_list_method: LAST_ELEMENT_METHOD
            next_nodes_consumed: 2
          }
        }
        fuzz_ops {
          param {
            type {
              bits {
                bit_width: 32
              }
            }
          }
        }
        fuzz_ops {
          add {
            lhs_idx {
              list_idx: 0
            }
            rhs_idx {
              list_idx: 0
            }
            operands_type {
              bit_width: 32
            }
          }
        }
        fuzz_ops {
          invoke {
            function_index: 0
            args_idxs {
              list_idx: 0
            }
          }
        }
      )";
  auto expected_ir_node = m::Invoke(m::Literal(UBits(10, 32)));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

TEST(GenIrNodesPassTest, ZeroBitTypes) {
  std::string proto_string = R"(
    combine_list_method: TUPLE_LIST_METHOD
    fuzz_ops {
      param {
        type {
          bits { bit_width: 0 }
        }
      }
    }
    fuzz_ops {
      literal {
        type {
          bits { bit_width: 0 }
        }
      }
    }
    fuzz_ops {
      param {
        type {
          bits { bit_width: 1 }
        }
      }
    }
    fuzz_ops {
      encode {
        operand_idx { list_idx: 2 }
      }
    }
    fuzz_ops {
      decode {
        operand_idx { list_idx: 0 }
        bit_width: 0
      }
    }
    fuzz_ops {
      bit_slice {
        operand_idx { list_idx: 2 }
        start: 0
        bit_width: 0
      }
    }
    fuzz_ops {
      bit_slice {
        operand_idx { list_idx: 0 }
        start: 3
        bit_width: 2
      }
    }
    fuzz_ops {
      umul {
        lhs_idx { list_idx: 0 }
        rhs_idx { list_idx: 1 }
        bit_width: 0
      }
    }
    fuzz_ops {
      sign_extend {
        operand_idx { list_idx: 0 }
        bit_width: 4
      }
    }
    fuzz_ops {
      select {
        selector_idx { list_idx: 0 }
        cases_and_default_type {
          bits { bit_width: 4 }
        }
      }
    }
    fuzz_ops {
      one_hot_select {
        selector_idx { list_idx: 0 }
        case_idxs { list_idx: 8 }
        cases_type {
          bits { bit_width: 4 }
        }
      }
    }
    fuzz_ops {
      priority_select {
        selector_idx { list_idx: 0 }
        case_idxs { list_idx: 8 }
        default_value_idx { list_idx: 8 }
        cases_and_default_type {
          bits { bit_width: 4 }
        }
      }
    }
    fuzz_ops {
      add {
        lhs_idx { list_idx: 0 }
        rhs_idx { list_idx: 1 }
        operands_type {
          bit_width: 4
          coercion_method {
            change_bit_width_method {
              increase_width_method: SIGN_EXTEND_METHOD
            }
          }
        }
      }
    }
  )";
  auto p0 = m::Param("p0");
  auto zero_lit = m::Literal(UBits(0, 0));
  auto p2 = m::Param("p2");
  auto expected_ir_node =
      m::Tuple(p0, zero_lit, p2, m::Encode(p2), m::Decode(p0),
               m::BitSlice(p2, /*start=*/0, /*width=*/0),
               m::BitSlice(p0, /*start=*/0, /*width=*/0), m::UMul(p0, zero_lit),
               m::ZeroExt(p0), m::Select(p0, {m::Literal(UBits(0, 4))}),
               m::OneHotSelect(m::ZeroExt(p0), {m::ZeroExt(p0)}),
               m::PrioritySelect(p0, /*cases=*/{}, m::ZeroExt(p0)),
               m::Add(m::ZeroExt(p0), m::ZeroExt(zero_lit)));
  XLS_ASSERT_OK(EquateProtoToIrTest(proto_string, expected_ir_node));
}

}  // namespace
}  // namespace xls
