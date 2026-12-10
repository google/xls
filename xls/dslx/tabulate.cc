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

#include "xls/dslx/tabulate.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/bytecode/bytecode.h"
#include "xls/dslx/bytecode/bytecode_emitter.h"
#include "xls/dslx/bytecode/bytecode_interpreter.h"
#include "xls/dslx/bytecode/bytecode_interpreter_options.h"
#include "xls/dslx/domain_utils.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/tabulate_utils.h"
#include "xls/dslx/import_data.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/parse_and_typecheck.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/ir/format_preference.h"

namespace xls::dslx {
namespace {

constexpr int64_t kMaxDomainPoints = 2000;
constexpr size_t kMinColumnWidth = 3;

struct ColumnSpec {
  std::string name;
  const Type* type = nullptr;
};

std::optional<Function*> FindFunctionByName(Module* module,
                                            std::string_view fn_name) {
  if (std::optional<Function*> fn = module->GetFunction(fn_name);
      fn.has_value()) {
    return *fn;
  }
  if (std::optional<FuzzTestFunction*> ftf =
          module->GetMember<FuzzTestFunction>(fn_name);
      ftf.has_value()) {
    return &(*ftf)->fn();
  }
  if (std::optional<QuickCheck*> qc = module->GetMember<QuickCheck>(fn_name);
      qc.has_value()) {
    return (*qc)->fn();
  }
  if (std::optional<TestFunction*> tf =
          module->GetMember<TestFunction>(fn_name);
      tf.has_value()) {
    return &(*tf)->fn();
  }
  return std::nullopt;
}

absl::StatusOr<Function*> GetTabulatedFunction(Module* module,
                                               std::string_view fn_name) {
  if (fn_name.empty()) {
    return absl::InvalidArgumentError(
        "Function name must be specified for tabulation");
  }
  std::optional<Function*> fn_opt = FindFunctionByName(module, fn_name);
  if (!fn_opt.has_value()) {
    return absl::NotFoundError(absl::StrFormat(
        "Function `%s` not found in module `%s`", fn_name, module->name()));
  }
  Function* fn = *fn_opt;
  if (fn->IsParametric()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Function `%s` is parametric; #[tabulate] only supports non-parametric "
        "functions",
        fn->identifier()));
  }

  for (const Attribute* attr : fn->attributes()) {
    if (attr->attribute_kind() == AttributeKind::kTabulate) {
      return fn;
    }
  }
  return absl::InvalidArgumentError(absl::StrFormat(
      "Function `%s` does not have a #[tabulate] attribute", fn->identifier()));
}

absl::StatusOr<std::vector<ColumnSpec>> BuildColumns(
    const Function& fn, const FunctionType& fn_type) {
  if (fn.params().empty()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Function `%s` has no parameters; #[tabulate] requires at least one "
        "parameter",
        fn.identifier()));
  }

  const Type& return_type = fn_type.return_type();
  size_t output_cols = 1;
  if (return_type.IsStruct()) {
    output_cols = return_type.AsStruct().size();
  } else if (return_type.IsTuple()) {
    output_cols = return_type.AsTuple().size();
  }
  if (output_cols == 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Function `%s` has an empty return type `%s`; #[tabulate] requires at "
        "least one return value",
        fn.identifier(), return_type.ToString()));
  }

  std::vector<ColumnSpec> columns;
  columns.reserve(fn.params().size() + output_cols);
  for (size_t i = 0; i < fn.params().size(); ++i) {
    columns.push_back(ColumnSpec{
        .name = fn.params()[i]->identifier(),
        .type = fn_type.params()[i].get(),
    });
  }

  if (return_type.IsStruct()) {
    const StructType& struct_type = return_type.AsStruct();
    for (size_t i = 0; i < struct_type.size(); ++i) {
      columns.push_back(ColumnSpec{
          .name = std::string(struct_type.GetMemberName(i)),
          .type = &struct_type.GetMemberType(i),
      });
    }
  } else if (return_type.IsTuple()) {
    const TupleType& tuple_type = return_type.AsTuple();
    for (size_t i = 0; i < tuple_type.size(); ++i) {
      columns.push_back(ColumnSpec{
          .name = absl::StrFormat("result_%d", i),
          .type = &tuple_type.GetMemberType(i),
      });
    }
  } else {
    columns.push_back(ColumnSpec{
        .name = "result",
        .type = &return_type,
    });
  }
  return columns;
}

absl::StatusOr<std::vector<std::string>> ParseTabulateHeaders(
    std::string_view headers) {
  // Non-empty `headers` is enforced during semantics analysis.
  XLS_RET_CHECK(!absl::StripAsciiWhitespace(headers).empty());
  return SplitPipeDelimitedRow(headers);
}

// Evaluates `fn` on each input row and appends the unpacked return value(s)
// to the row in-place.
absl::Status EvaluateAndAppendOutputs(
    ImportData* import_data, TypeInfo* type_info, const Function& fn,
    const Type& return_type, size_t expected_total_cols,
    std::vector<std::vector<InterpValue>>& rows) {
  XLS_ASSIGN_OR_RETURN(std::unique_ptr<BytecodeFunction> bf,
                       BytecodeEmitter::Emit(import_data, type_info, fn,
                                             /*caller_bindings=*/std::nullopt));
  for (std::vector<InterpValue>& row : rows) {
    XLS_ASSIGN_OR_RETURN(InterpValue result, BytecodeInterpreter::Interpret(
                                                 import_data, bf.get(), row));

    if (return_type.IsStruct() || return_type.IsTuple()) {
      const std::vector<InterpValue>& outputs = result.GetValuesOrDie();
      row.insert(row.end(), outputs.begin(), outputs.end());
    } else {
      row.push_back(std::move(result));
    }
    XLS_RET_CHECK_EQ(row.size(), expected_total_cols);
  }
  return absl::OkStatus();
}

std::string FormatValue(const InterpValue& val, const Type& type) {
  if (type.IsEnum()) {
    const EnumType& enum_type = type.AsEnum();
    const EnumDef& enum_def = enum_type.nominal_type();
    const std::vector<InterpValue>& members = enum_type.members();
    for (size_t i = 0; i < members.size(); ++i) {
      if (members[i] == val) {
        return enum_def.GetMemberName(i);
      }
    }
    return val.ToString(/*humanize=*/true);
  }
  if (IsBool(type)) {
    return val.IsTrue() ? "true" : "false";
  }
  if (type.IsStruct()) {
    const StructType& struct_type = type.AsStruct();
    std::string_view struct_name = struct_type.nominal_type().identifier();
    if (struct_type.size() == 0) {
      return absl::StrFormat("%s {}", struct_name);
    }
    const std::vector<InterpValue>& fields = val.GetValuesOrDie();
    std::vector<std::string> formatted_fields;
    formatted_fields.reserve(struct_type.size());
    for (size_t i = 0; i < struct_type.size(); ++i) {
      formatted_fields.push_back(absl::StrFormat(
          "%s: %s", struct_type.GetMemberName(i),
          FormatValue(fields[i], struct_type.GetMemberType(i))));
    }
    return absl::StrFormat("%s { %s }", struct_name,
                           absl::StrJoin(formatted_fields, ", "));
  }
  if (type.IsTuple()) {
    const TupleType& tuple_type = type.AsTuple();
    const std::vector<InterpValue>& elems = val.GetValuesOrDie();
    std::vector<std::string> formatted_elems;
    formatted_elems.reserve(tuple_type.size());
    for (size_t i = 0; i < tuple_type.size(); ++i) {
      formatted_elems.push_back(
          FormatValue(elems[i], tuple_type.GetMemberType(i)));
    }
    return absl::StrFormat("(%s)", absl::StrJoin(formatted_elems, ", "));
  }
  if (type.IsArray()) {
    const ArrayType& array_type = type.AsArray();
    const std::vector<InterpValue>& elems = val.GetValuesOrDie();
    std::vector<std::string> formatted_elems;
    formatted_elems.reserve(elems.size());
    for (const InterpValue& elem : elems) {
      formatted_elems.push_back(FormatValue(elem, array_type.element_type()));
    }
    return absl::StrFormat("[%s]", absl::StrJoin(formatted_elems, ", "));
  }
  return val.ToString(/*humanize=*/true, FormatPreference::kDefault);
}

std::string RenderMarkdownTableFromCells(
    absl::Span<const std::string> headers,
    absl::Span<const std::vector<std::string>> formatted_rows) {
  size_t max_cols = headers.size();
  for (const std::vector<std::string>& row : formatted_rows) {
    max_cols = std::max(max_cols, row.size());
  }
  std::vector<size_t> widths(max_cols, kMinColumnWidth);
  for (size_t c = 0; c < headers.size(); ++c) {
    widths[c] = std::max(widths[c], headers[c].size());
  }
  for (const std::vector<std::string>& row : formatted_rows) {
    for (size_t c = 0; c < row.size(); ++c) {
      widths[c] = std::max(widths[c], row[c].size());
    }
  }

  std::string out;
  absl::StrAppend(&out, "|");
  for (size_t c = 0; c < headers.size(); ++c) {
    absl::StrAppendFormat(&out, " %-*s |", static_cast<int>(widths[c]),
                          headers[c]);
  }
  absl::StrAppend(&out, "\n|");
  for (size_t c = 0; c < headers.size(); ++c) {
    absl::StrAppend(&out, " ", std::string(widths[c], '-'), " |");
  }
  absl::StrAppend(&out, "\n");
  for (const std::vector<std::string>& row : formatted_rows) {
    absl::StrAppend(&out, "|");
    for (size_t c = 0; c < row.size(); ++c) {
      absl::StrAppendFormat(&out, " %-*s |", static_cast<int>(widths[c]),
                            row[c]);
    }
    absl::StrAppend(&out, "\n");
  }
  return out;
}

std::string RenderMarkdownTable(
    absl::Span<const ColumnSpec> columns,
    absl::Span<const std::vector<InterpValue>> rows) {
  const size_t total_cols = columns.size();
  std::vector<std::string> headers;
  headers.reserve(total_cols);
  for (const ColumnSpec& col : columns) {
    headers.push_back(col.name);
  }

  std::vector<std::vector<std::string>> formatted_rows;
  formatted_rows.reserve(rows.size());
  for (const std::vector<InterpValue>& row : rows) {
    std::vector<std::string> cells;
    cells.reserve(total_cols);
    for (size_t c = 0; c < total_cols; ++c) {
      cells.push_back(FormatValue(row[c], *columns[c].type));
    }
    formatted_rows.push_back(std::move(cells));
  }
  return RenderMarkdownTableFromCells(headers, formatted_rows);
}

absl::StatusOr<Function*> ResolveAndValidateRowMdFn(
    Module* module, TypeInfo* type_info, const Function& fn,
    const FunctionType& fn_type, std::string_view row_md_fn_name) {
  std::optional<Function*> row_md_fn_opt = module->GetFunction(row_md_fn_name);
  if (!row_md_fn_opt.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("tabulate attribute references unknown row_md_fn `%s`",
                        row_md_fn_name));
  }
  Function* row_md_fn = *row_md_fn_opt;
  if (row_md_fn->IsParametric()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "tabulate row_md_fn `%s` cannot be parametric", row_md_fn_name));
  }
  std::optional<Type*> row_md_fn_type_opt = type_info->GetItem(row_md_fn);
  if (!row_md_fn_type_opt.has_value() || !(*row_md_fn_type_opt)->IsFunction()) {
    return absl::InternalError(absl::StrFormat(
        "Could not resolve FunctionType for row_md_fn `%s`", row_md_fn_name));
  }
  const FunctionType& row_md_fn_type = (*row_md_fn_type_opt)->AsFunction();

  std::string expected_args_name = TabulateArgsStructName(fn.identifier());
  std::optional<StructDef*> args_struct =
      module->GetMember<StructDef>(expected_args_name);
  if (row_md_fn_type.params().size() != 2) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "tabulate row_md_fn `%s` must take 2 parameters: `(%s, %s)`",
        row_md_fn_name, expected_args_name, fn_type.return_type().ToString()));
  }
  const Type& first_param = *row_md_fn_type.params()[0];
  if (!args_struct.has_value() || !first_param.IsStruct() ||
      &first_param.AsStruct().nominal_type() != *args_struct) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "First parameter of tabulate row_md_fn `%s` must have type `%s`; got "
        "`%s`",
        row_md_fn_name, expected_args_name, first_param.ToString()));
  }
  const Type& second_param = *row_md_fn_type.params()[1];
  if (second_param != fn_type.return_type()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Second parameter of tabulate row_md_fn `%s` must match return type "
        "`%s` of `%s`; got `%s`",
        row_md_fn_name, fn_type.return_type().ToString(), fn.identifier(),
        second_param.ToString()));
  }
  if (!row_md_fn_type.return_type().IsUnit()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "tabulate row_md_fn `%s` must have unit return type `()`; got `%s`",
        row_md_fn_name, row_md_fn_type.return_type().ToString()));
  }
  return row_md_fn;
}

absl::StatusOr<std::string> TabulateWithRowMdFn(
    ImportData* import_data, const TypecheckedModule& tm, const Function& fn,
    const FunctionType& fn_type, std::string_view row_md_fn_name) {
  if (fn.params().empty()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Function `%s` has no parameters; #[tabulate] requires at least one "
        "parameter",
        fn.identifier()));
  }

  XLS_ASSIGN_OR_RETURN(Function * row_md_fn,
                       ResolveAndValidateRowMdFn(tm.module, tm.type_info, fn,
                                                 fn_type, row_md_fn_name));

  std::vector<std::string> header_names;
  if (std::optional<std::string_view> headers = GetTabulateHeaders(fn);
      headers.has_value()) {
    XLS_ASSIGN_OR_RETURN(header_names, ParseTabulateHeaders(*headers));
  } else {
    XLS_ASSIGN_OR_RETURN(std::vector<ColumnSpec> columns,
                         BuildColumns(fn, fn_type));
    header_names.reserve(columns.size());
    for (ColumnSpec& col : columns) {
      header_names.push_back(std::move(col.name));
    }
  }

  XLS_ASSIGN_OR_RETURN(
      std::vector<std::vector<InterpValue>> input_rows,
      EnumerateFunctionDomains(import_data, tm.type_info, fn, fn_type,
                               fn.tabulate_domains(), kMaxDomainPoints));

  XLS_ASSIGN_OR_RETURN(std::unique_ptr<BytecodeFunction> fn_bf,
                       BytecodeEmitter::Emit(import_data, tm.type_info, fn,
                                             /*caller_bindings=*/std::nullopt));
  XLS_ASSIGN_OR_RETURN(
      std::unique_ptr<BytecodeFunction> row_md_bf,
      BytecodeEmitter::Emit(import_data, tm.type_info, *row_md_fn,
                            /*caller_bindings=*/std::nullopt));

  std::vector<std::vector<std::string>> formatted_rows;
  formatted_rows.reserve(input_rows.size());
  for (size_t row_idx = 0; row_idx < input_rows.size(); ++row_idx) {
    const std::vector<InterpValue>& input_row = input_rows[row_idx];
    XLS_ASSIGN_OR_RETURN(
        InterpValue result,
        BytecodeInterpreter::Interpret(import_data, fn_bf.get(), input_row));

    InterpValue args_struct_val = InterpValue::MakeTuple(input_row);
    DslxInterpreterEvents events;
    XLS_RETURN_IF_ERROR(BytecodeInterpreter::Interpret(
                            import_data, row_md_bf.get(),
                            std::vector<InterpValue>{std::move(args_struct_val),
                                                     std::move(result)},
                            /*channel_manager=*/std::nullopt,
                            BytecodeInterpreterOptions(), &events)
                            .status());

    std::string emitted = absl::StrJoin(events.GetEmittedStrings(), "");
    if (events.GetEmittedStrings().empty() || emitted.empty()) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "tabulate row_md_fn `%s` did not emit any markdown output for row %d",
          row_md_fn->identifier(), row_idx));
    }
    formatted_rows.push_back(SplitPipeDelimitedRow(emitted));
  }

  return RenderMarkdownTableFromCells(header_names, formatted_rows);
}

}  // namespace

absl::StatusOr<std::string> TabulateFunction(ImportData* import_data,
                                             const TypecheckedModule& tm,
                                             std::string_view fn_name) {
  XLS_RET_CHECK(import_data != nullptr);
  XLS_RET_CHECK(tm.module != nullptr);
  XLS_RET_CHECK(tm.type_info != nullptr);

  XLS_ASSIGN_OR_RETURN(Function * fn, GetTabulatedFunction(tm.module, fn_name));

  std::optional<Type*> fn_type_opt = tm.type_info->GetItem(fn);
  if (!fn_type_opt.has_value() || !(*fn_type_opt)->IsFunction()) {
    return absl::InternalError(absl::StrFormat(
        "Could not resolve FunctionType for `%s`", fn->identifier()));
  }
  const FunctionType& fn_type = (*fn_type_opt)->AsFunction();

  if (std::optional<std::string_view> row_md_fn_name = GetTabulateRowMdFn(*fn);
      row_md_fn_name.has_value()) {
    return TabulateWithRowMdFn(import_data, tm, *fn, fn_type, *row_md_fn_name);
  }

  XLS_ASSIGN_OR_RETURN(std::vector<ColumnSpec> columns,
                       BuildColumns(*fn, fn_type));
  if (std::optional<std::string_view> headers = GetTabulateHeaders(*fn);
      headers.has_value()) {
    XLS_ASSIGN_OR_RETURN(std::vector<std::string> parsed_headers,
                         ParseTabulateHeaders(*headers));
    // Header count is validated against the column count during type checking.
    XLS_RET_CHECK_EQ(parsed_headers.size(), columns.size());
    for (size_t i = 0; i < columns.size(); ++i) {
      columns[i].name = std::move(parsed_headers[i]);
    }
  }
  XLS_ASSIGN_OR_RETURN(
      std::vector<std::vector<InterpValue>> rows,
      EnumerateFunctionDomains(import_data, tm.type_info, *fn, fn_type,
                               fn->tabulate_domains(), kMaxDomainPoints));
  XLS_RETURN_IF_ERROR(EvaluateAndAppendOutputs(import_data, tm.type_info, *fn,
                                               fn_type.return_type(),
                                               columns.size(), rows));
  return RenderMarkdownTable(columns, rows);
}

}  // namespace xls::dslx
