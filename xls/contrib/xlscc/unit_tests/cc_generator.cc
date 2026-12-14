// Copyright 2023 The XLS Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "xls/contrib/xlscc/unit_tests/cc_generator.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "absl/random/bit_gen_ref.h"
#include "absl/random/distributions.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xls/common/random_util.h"

namespace xlscc {
namespace {

class Function {
 public:
  std::string return_type;
  std::string name;
  std::vector<std::string> parameters;

  static Function Generate(absl::BitGenRef bit_gen) {
    std::vector<Function> functions{
        {"ac_int", "leading_sign", {}}, {"ac_fixed", "bit_complement", {}},
        {"int", "to_int", {}},          {"unsigned int", "to_uint", {}},
        {"long", "to_long", {}},        {"unsigned long", "to_ulong", {}},
        {"long long", "to_int64", {}},  {"unsigned long long", "to_uint64", {}},
    };
    return xls::RandomChoice(functions, bit_gen);
  }
};

class BuiltInIntegerTypes {
 public:
  std::string name;
  bool is_signed;
  char bit_width;
};

class Variable {
 public:
  std::string name;
  std::string type;
  std::string value;
  int64_t bit_width;
  std::vector<std::string> templated_parameters;
  VariableType var_type = VariableType::kInt;

  static Variable GenerateInt(const std::string& variable_name,
                              absl::BitGenRef bit_gen) {
    std::vector<BuiltInIntegerTypes> int_types{
        {"bool", false, 1},
        {"char", false, 8},
        {"signed char", true, 8},
        {"unsigned char", false, 8},
        {"signed short", true, 16},
        {"unsigned short", false, 16},
        {"signed int", true, 32},
        {"unsigned int", false, 32},
        {"signed long", true, 64},
        {"unsigned long", false, 64},
        {"signed long long", true, 64},
        {"unsigned long long", false, 64},
    };
    BuiltInIntegerTypes int_metadata = xls::RandomChoice(int_types, bit_gen);
    std::string value_str;
    if (int_metadata.bit_width < 64) {
      int64_t min_value = int_metadata.is_signed
                              ? -(int64_t{1} << (int_metadata.bit_width - 1))
                              : 0;
      int64_t max_value = int_metadata.is_signed
                              ? (int64_t{1} << (int_metadata.bit_width - 1)) - 1
                              : (int64_t{1} << int_metadata.bit_width) - 1;
      value_str = std::to_string(
          absl::Uniform(absl::IntervalClosed, bit_gen, min_value, max_value));
    } else if (int_metadata.is_signed) {
      int64_t min_value = std::numeric_limits<int64_t>::min() + 1;
      int64_t max_value = std::numeric_limits<int64_t>::max();
      value_str =
          absl::StrCat(absl::Uniform(bit_gen, min_value, max_value), "LL");
    } else {
      uint64_t min_value = std::numeric_limits<uint64_t>::min();
      uint64_t max_value = std::numeric_limits<uint64_t>::max();
      value_str =
          absl::StrCat(absl::Uniform(bit_gen, min_value, max_value), "ULL");
    }
    return {variable_name,
            int_metadata.name,
            value_str,
            int_metadata.bit_width,
            {}};
  }

  static Variable GenerateXlsInt(const std::string& variable_name,
                                 absl::BitGenRef bit_gen) {
    bool is_signed = absl::Bernoulli(bit_gen, 0.5);
    int64_t bit_width = absl::Uniform(absl::IntervalClosed, bit_gen, 1, 100);
    std::string value_str;
    if (is_signed) {
      int64_t min_value = std::numeric_limits<int64_t>::min() + 1;
      int64_t max_value = std::numeric_limits<int64_t>::max();
      if (bit_width < 63) {
        int64_t half_range = (int64_t{1} << (bit_width - 1)) + 5;
        min_value = -half_range;
        max_value = half_range;
      }
      value_str = absl::StrCat(
          absl::Uniform(absl::IntervalClosed, bit_gen, min_value, max_value),
          "LL");
    } else {
      uint64_t max_value = std::numeric_limits<uint64_t>::max();
      if (bit_width < 64) {
        uint64_t upper = uint64_t{1} << bit_width;
        max_value = upper <= std::numeric_limits<uint64_t>::max() - 10
                        ? upper + 10
                        : std::numeric_limits<uint64_t>::max();
      }
      value_str = absl::StrCat(
          absl::Uniform(absl::IntervalClosed, bit_gen, uint64_t{0}, max_value),
          "ULL");
    }
    return {variable_name,
            "ac_int",
            value_str,
            bit_width,
            {std::to_string(bit_width), is_signed ? "true" : "false"}};
  }

  static Variable GenerateXlsFixed(const std::string& variable_name,
                                   absl::BitGenRef bit_gen) {
    std::vector<std::string> ac_q_mode{
        "AC_TRN",     "AC_RND",         "AC_TRN_ZERO", "AC_RND_ZERO",
        "AC_RND_INF", "AC_RND_MIN_INF", "AC_RND_CONV", "AC_RND_CONV_ODD"};
    std::vector<std::string> ac_o_mode{"AC_WRAP", "AC_SAT", "AC_SAT_ZERO",
                                       "AC_SAT_SYM"};

    bool is_float = absl::Bernoulli(bit_gen, 0.5);
    bool is_signed = absl::Bernoulli(bit_gen, 0.5);
    std::string quantization = xls::RandomChoice(ac_q_mode, bit_gen);
    std::string overflow = xls::RandomChoice(ac_o_mode, bit_gen);
    int64_t bit_width = absl::Uniform(absl::IntervalClosed, bit_gen, 1, 100);
    int64_t integer_width =
        absl::Uniform(absl::IntervalClosed, bit_gen, 1, bit_width);

    std::string value;
    if (is_float) {
      // doubles are 32 bit integers with 32 bits of decimal precision.
      double max_value =
          static_cast<double>(std::numeric_limits<int32_t>::max());
      double min_value =
          is_signed ? static_cast<double>(std::numeric_limits<int32_t>::min())
                    : 0.0;
      value =
          std::to_string(absl::Uniform<double>(bit_gen, min_value, max_value));
    } else if (is_signed) {
      int64_t min_value = std::numeric_limits<int64_t>::min() + 1;
      int64_t max_value = std::numeric_limits<int64_t>::max();
      if (integer_width < 63) {
        int64_t half_range = int64_t{1} << (integer_width - 1);
        min_value = -half_range;
        max_value = half_range;
      }
      value = absl::StrCat(
          absl::Uniform(absl::IntervalClosed, bit_gen, min_value, max_value),
          "LL");
    } else {
      uint64_t max_value = integer_width < 64
                               ? (uint64_t{1} << integer_width)
                               : std::numeric_limits<uint64_t>::max();
      value = absl::StrCat(
          absl::Uniform(absl::IntervalClosed, bit_gen, uint64_t{0}, max_value),
          "ULL");
    }

    return {
        variable_name,
        "ac_fixed",
        value,
        bit_width,
        {std::to_string(bit_width), std::to_string(integer_width),
         is_signed ? "true" : "false", quantization, overflow},
    };
  }

  static Variable GenerateVariable(const std::string& variable_name,
                                   absl::BitGenRef bit_gen, VariableType type) {
    Variable variable;
    switch (type) {
      case VariableType::kAcInt:
        variable = GenerateXlsInt(variable_name, bit_gen);
        break;
      case VariableType::kAcFixed:
        variable = GenerateXlsFixed(variable_name, bit_gen);
        break;
      default:
        variable = GenerateInt(variable_name, bit_gen);
        break;
    }
    variable.var_type = type;
    return variable;
  }

  std::string Type() const {
    std::stringstream content;
    content << type;
    if (!templated_parameters.empty()) {
      content << "<" << templated_parameters[0];
      for (int i = 1; i < templated_parameters.size(); i++) {
        content << ", " << templated_parameters[i];
      }
      content << ">";
    }
    return content.str();
  }
  std::string Declaration() const {
    std::stringstream content;
    content << Type() << " " << name;
    return content.str();
  }
};

std::string_view UnsignedPromotedType(int64_t bit_width) {
  return bit_width > 32 ? "unsigned long long" : "unsigned int";
}

void EmitCastAssignment(std::stringstream& content, const Variable& target,
                        std::string_view expr) {
  if (target.Type() == "bool") {
    content << target.name << " = (" << expr << ") != 0;\n";
  } else {
    content << target.name << " = (" << target.Type() << ")(" << expr << ");\n";
  }
}

void EmitTestPreamble(std::stringstream& content) {
  content << "#ifndef __SYNTHESIS__\n";
  content << "extern \"C\" long write(int fd, const void* buf, unsigned long "
             "count);\n";
  content << "#endif\n";

  content << "#include \"ac_int.h\"\n";
  content << "#include \"ac_fixed.h\"\n";

  content << "#ifndef __SYNTHESIS__\n";
  content << "template<int W, bool S>\n";
  content << "void print_binary(const ac_int<W, S>& val) {\n";
  content << "  for (int i = W - 1; i >= 0; --i) {\n";
  content << "    char c = val[i] ? '1' : '0';\n";
  content << "    write(1, &c, 1);\n";
  content << "  }\n";
  content << "}\n";
  content << "template<int W, int I, bool S, ac_q_mode Q, ac_o_mode O>\n";
  content << "void print_binary(const ac_fixed<W, I, S, Q, O>& val) {\n";
  content << "  for (int i = W - 1; i >= 0; --i) {\n";
  content << "    char c = val[i] ? '1' : '0';\n";
  content << "    write(1, &c, 1);\n";
  content << "  }\n";
  content << "}\n";
  content << "inline void print_binary(bool val) {\n";
  content << "  char c = val ? '1' : '0';\n";
  content << "  write(1, &c, 1);\n";
  content << "}\n";
  content << "template<typename T>\n";
  content << "void print_binary(T val) {\n";
  content << "  ac_int<8 * sizeof(T), true> temp = val;\n";
  content << "  print_binary(temp);\n";
  content << "}\n";
  content << "#endif\n";
}

std::vector<Variable> GenerateGeneralVariables(absl::BitGenRef bit_gen) {
  int num_vars = absl::Uniform(bit_gen, 3, 6);
  std::vector<Variable> vars;
  vars.reserve(num_vars);

  for (int i = 0; i < num_vars; ++i) {
    std::string var_name = absl::StrCat("v", i);
    double pick = absl::Uniform(bit_gen, 0.0, 1.0);
    VariableType var_type;
    if (pick < 0.75) {
      var_type = VariableType::kInt;
    } else if (pick < 0.90) {
      var_type = VariableType::kAcInt;
    } else {
      var_type = VariableType::kAcFixed;
    }
    vars.push_back(Variable::GenerateVariable(var_name, bit_gen, var_type));
  }
  return vars;
}

void EmitGeneralBinaryOps(absl::Span<const Variable> vars,
                          absl::BitGenRef bit_gen, std::stringstream& content) {
  int num_vars = static_cast<int>(vars.size());
  int num_ops = absl::Uniform(bit_gen, 2, 5);
  for (int op_idx = 0; op_idx < num_ops; ++op_idx) {
    int target = absl::Uniform(bit_gen, 0, num_vars);
    std::vector<int> compatible_indices;
    for (int i = 0; i < num_vars; ++i) {
      if (vars[target].var_type == vars[i].var_type) {
        compatible_indices.push_back(i);
      }
    }

    int op1 = xls::RandomChoice(compatible_indices, bit_gen);
    int op2 = xls::RandomChoice(compatible_indices, bit_gen);

    std::vector<std::string> ops = {"+", "-", "*"};
    if (vars[target].var_type == VariableType::kInt ||
        vars[target].var_type == VariableType::kAcInt) {
      ops = {"+", "-", "*", "&", "|", "^"};
    }
    std::string op = xls::RandomChoice(ops, bit_gen);

    std::string expr;
    if (vars[target].var_type == VariableType::kInt) {
      // Perform built-in integer arithmetic in an unsigned promoted type so
      // host execution follows two's-complement wrapping without signed UB.
      int64_t promoted_width = std::max(
          {vars[target].bit_width, vars[op1].bit_width, vars[op2].bit_width});
      std::string_view unsigned_type = UnsignedPromotedType(promoted_width);
      expr = absl::StrCat("(", unsigned_type, ")(", vars[op1].name, ") ", op,
                          " (", unsigned_type, ")(", vars[op2].name, ")");
    } else {
      expr = absl::StrCat(vars[op1].name, " ", op, " ", vars[op2].name);
    }

    content << "  ";
    EmitCastAssignment(content, vars[target], expr);
  }
}

void EmitGeneralUnrolledLoop(absl::Span<const Variable> vars,
                             absl::BitGenRef bit_gen,
                             std::stringstream& content) {
  int num_vars = static_cast<int>(vars.size());
  int loop_var_idx = absl::Uniform(bit_gen, 0, num_vars);
  int loop_max = absl::Uniform(bit_gen, 2, 6);
  const Variable& loop_var = vars[loop_var_idx];
  content << "  #pragma hls_unroll yes\n";
  content << "  for (int i = 0; i < " << loop_max << "; ++i) {\n";
  std::string update_op = "+=";
  if (loop_var.type != "ac_fixed") {
    if (absl::Uniform(bit_gen, 0.0, 1.0) < 0.5) {
      update_op = (loop_var.Type() == "bool") ? "|=" : "^=";
    }
  }
  if (loop_var.Type() == "bool") {
    content << "    " << loop_var.name << " " << update_op << " (i != 0);\n";
  } else if (loop_var.var_type == VariableType::kInt) {
    std::string_view unsigned_type = UnsignedPromotedType(loop_var.bit_width);
    std::string_view binary_op = (update_op == "^=") ? "^" : "+";
    content << "    " << loop_var.name << " = (" << loop_var.Type() << ")(("
            << unsigned_type << ")(" << loop_var.name << ") " << binary_op
            << " (" << unsigned_type << ")(i));\n";
  } else {
    content << "    " << loop_var.name << " " << update_op << " ("
            << loop_var.Type() << ")(i);\n";
  }
  content << "  }\n";
}

void EmitGeneralConditionalBranch(absl::Span<const Variable> vars,
                                  absl::BitGenRef bit_gen,
                                  std::stringstream& content) {
  int num_vars = static_cast<int>(vars.size());
  int cond_var1 = absl::Uniform(bit_gen, 0, num_vars);
  const bool cond_is_bool = vars[cond_var1].Type() == "bool";
  std::vector<int> compatible_cond_indices;
  for (int i = 0; i < num_vars; ++i) {
    if (i != cond_var1 && vars[cond_var1].var_type == vars[i].var_type &&
        (vars[i].Type() == "bool") == cond_is_bool) {
      compatible_cond_indices.push_back(i);
    }
  }

  std::vector<std::string> comp_ops =
      cond_is_bool ? std::vector<std::string>{"==", "!="}
                   : std::vector<std::string>{">", "<", "==", "!="};
  std::string cmp = xls::RandomChoice(comp_ops, bit_gen);
  int true_target = absl::Uniform(bit_gen, 0, num_vars);
  int false_target = absl::Uniform(bit_gen, 0, num_vars);
  if (compatible_cond_indices.empty()) {
    if (cond_is_bool) {
      content << "  if (" << (cmp == "!=" ? "!" : "") << vars[cond_var1].name
              << ") {\n";
    } else {
      std::string eq_cmp = (cmp == "!=" || cmp == "<") ? "!=" : "==";
      content << "  if (" << vars[cond_var1].name << " " << eq_cmp << " ("
              << vars[cond_var1].Type() << ")(" << vars[cond_var1].value
              << ")) {\n";
    }
  } else {
    int cond_var2 = xls::RandomChoice(compatible_cond_indices, bit_gen);
    if (vars[cond_var1].var_type == VariableType::kInt && !cond_is_bool) {
      content << "  if (" << vars[cond_var1].name << " " << cmp << " ("
              << vars[cond_var1].Type() << ")(" << vars[cond_var2].name
              << ")) {\n";
    } else {
      content << "  if (" << vars[cond_var1].name << " " << cmp << " "
              << vars[cond_var2].name << ") {\n";
    }
  }

  content << "    ";
  EmitCastAssignment(content, vars[true_target], vars[true_target].value);
  content << "  } else {\n";
  content << "    ";
  EmitCastAssignment(content, vars[false_target], vars[false_target].value);
  content << "  }\n";
}

}  // namespace

void GenerateFixedBinaryOp(std::stringstream& content, const Variable& output,
                           const Variable& v1, const Variable& v2,
                           std::mt19937_64& bit_gen) {
  if (v1.var_type == VariableType::kInt) {
    std::vector<std::string> binary_ops = {"+", "-", "*", "|", "&", "^"};
    std::string operation1 = xls::RandomChoice(binary_ops, bit_gen);
    int64_t promoted_width =
        std::max({output.bit_width, v1.bit_width, v2.bit_width});
    std::string_view unsigned_type = UnsignedPromotedType(promoted_width);
    std::string expr =
        absl::StrCat("(", unsigned_type, ")(", v1.name, ") ", operation1, " (",
                     unsigned_type, ")(", v2.name, ")");
    EmitCastAssignment(content, output, expr);
    return;
  }
  std::vector<std::string> binary_ops = {"+", "-", "*", "/", "|", "&", "^"};
  std::vector<std::string> binary_ops_with_ac_int = {"+", "-", "*",  "/", "|",
                                                     "&", "^", "<<", ">>"};
  std::string operation1 = xls::RandomChoice(
      v2.type == "ac_int" ? binary_ops_with_ac_int : binary_ops, bit_gen);
  content << output.name << " = " << v1.name << " " << operation1 << " "
          << v2.name << ";\n";
}

void GenerateFixedBinaryAssignOp(std::stringstream& content,
                                 const Variable& output, const Variable& v1,
                                 const Variable& v2, std::mt19937_64& bit_gen) {
  if (v1.var_type == VariableType::kInt) {
    std::vector<std::string> binary_ops = {"+", "-", "*", "|", "&", "^"};
    std::string operation1 = xls::RandomChoice(binary_ops, bit_gen);
    int64_t promoted_width = std::max(v1.bit_width, v2.bit_width);
    std::string_view unsigned_type = UnsignedPromotedType(promoted_width);
    std::string expr =
        absl::StrCat("(", unsigned_type, ")(", v1.name, ") ", operation1, " (",
                     unsigned_type, ")(", v2.name, ")");
    EmitCastAssignment(content, v1, expr);
    EmitCastAssignment(content, output, v1.name);
    return;
  }
  std::vector<std::string> assign_ops = {
      "+=", "-=", "*=", "/=", "|=", "&=", "^="};
  std::vector<std::string> assign_ops_with_ac_int = {
      "+=", "-=", "*=", "/=", "|=", "&=", "^=", "<<=", ">>="};
  std::string operation1 = xls::RandomChoice(
      v2.type == "ac_int" ? assign_ops_with_ac_int : assign_ops, bit_gen);
  content << v1.name << " " << operation1 << " " << v2.name << ";\n";
  content << output.name << " = " << v1.name << ";\n";
}

void GenerateUnaryOp(std::stringstream& content, const Variable& output,
                     const Variable& v1, std::mt19937_64& bit_gen) {
  if (v1.Type() == "bool") {
    content << output.name << " = !" << v1.name << ";\n";
    return;
  }
  std::vector<std::string> postfix_unary_operations = {"++", "--"};
  std::vector<std::string> prefix_unary_operations = {"!", "+",  "-",
                                                      "~", "++", "--"};
  bool use_prefix = absl::Uniform<char>(bit_gen, 0, 2) == 0;
  std::string op = xls::RandomChoice(
      use_prefix ? prefix_unary_operations : postfix_unary_operations, bit_gen);
  if (v1.var_type == VariableType::kInt) {
    if (op == "++" || op == "--") {
      std::string_view unsigned_type = UnsignedPromotedType(v1.bit_width);
      std::string_view delta = (op == "++") ? " + 1" : " - 1";
      EmitCastAssignment(
          content, v1,
          absl::StrCat("(", unsigned_type, ")(", v1.name, ")", delta));
      EmitCastAssignment(content, output, v1.name);
    } else if (op == "!") {
      EmitCastAssignment(content, output, absl::StrCat("!", v1.name));
    } else {
      std::string_view unsigned_type =
          UnsignedPromotedType(std::max(output.bit_width, v1.bit_width));
      EmitCastAssignment(
          content, output,
          absl::StrCat(op, "(", unsigned_type, ")(", v1.name, ")"));
    }
    return;
  }
  if (use_prefix) {
    content << output.name << " = " << op << v1.name << ";\n";
  } else {
    content << v1.name << op << ";\n";
    content << output.name << " = " << v1.name << ";\n";
  }
}
void GenerateComparisonOp(std::stringstream& content, Variable& v1,
                          Variable& v2, std::mt19937_64& bit_gen) {
  std::vector<std::string> operations = {">", "<", ">=", "<=", "==", "!="};
  std::string op = xls::RandomChoice(operations, bit_gen);
  content << "result = (" << v1.name << " " << op << " " << v2.name
          << ") ? 1 : 0;\n";
}

std::string GenerateTest(uint32_t seed, VariableType type) {
  std::mt19937_64 bit_gen(seed);

  Variable var = Variable::GenerateVariable("result", bit_gen, type);
  std::stringstream content;
  EmitTestPreamble(content);
  content << "#pragma hls_top\n";
  content << var.Type() << " FuzzTestFixed" << seed << "() {\n";
  content << var.Declaration() << " = " << var.value << ";\n";
  char op_type = absl::Uniform<char>(bit_gen, 0, 5);
  Variable input = Variable::GenerateVariable("input", bit_gen, type);
  content << input.Declaration() << " = " << input.value << ";\n";
  if (op_type == 0) {
    Variable v2 = Variable::GenerateVariable("v2", bit_gen, type);
    content << v2.Declaration() << " = " << v2.value << ";\n";
    GenerateFixedBinaryOp(content, var, input, v2, bit_gen);
  } else if (op_type == 1) {
    Variable v2 = Variable::GenerateVariable("v2", bit_gen, type);
    content << v2.Declaration() << " = " << v2.value << ";\n";
    GenerateFixedBinaryAssignOp(content, var, v2, input, bit_gen);
  } else if (op_type == 2) {
    GenerateUnaryOp(content, var, input, bit_gen);
  } else if (op_type == 3) {
    GenerateComparisonOp(content, var, input, bit_gen);
  } else {
    Function selected = Function::Generate(bit_gen);
    if (input.var_type != VariableType::kInt && input.bit_width <= 64) {
      content << var.name << " = (" << var.Type() << ")(" << input.name << "."
              << selected.name << "());\n";
    } else if (input.var_type == VariableType::kInt) {
      EmitCastAssignment(content, var, input.name);
    } else {
      content << var.name << " = (" << var.Type() << ")(" << input.name
              << ");\n";
    }
  }

  content << "return " << var.name << ";\n";
  content << "}\n";

  content << "int main() {\n";
  content << "#ifndef __SYNTHESIS__\n";
  content << "  print_binary(FuzzTestFixed" << seed << "());\n";
  content << "#endif\n";
  content << "  return 0;\n";
  content << "}\n";
  return content.str();
}

std::string GenerateGeneralTest(uint32_t seed) {
  std::mt19937_64 bit_gen(seed);

  std::stringstream content;
  EmitTestPreamble(content);

  content << "#pragma hls_top\n";

  std::vector<Variable> vars = GenerateGeneralVariables(bit_gen);
  const Variable& result_var = vars[0];

  content << result_var.Type() << " FuzzTestGeneral" << seed << "() {\n";

  for (const Variable& var : vars) {
    content << "  [[maybe_unused]] " << var.Declaration() << " = " << var.value
            << ";\n";
  }

  EmitGeneralBinaryOps(vars, bit_gen, content);
  EmitGeneralUnrolledLoop(vars, bit_gen, content);
  EmitGeneralConditionalBranch(vars, bit_gen, content);

  content << "  return " << result_var.name << ";\n";
  content << "}\n";

  content << "int main() {\n";
  content << "#ifndef __SYNTHESIS__\n";
  content << "  print_binary(FuzzTestGeneral" << seed << "());\n";
  content << "#endif\n";
  content << "  return 0;\n";
  content << "}\n";

  return content.str();
}

}  // namespace xlscc
