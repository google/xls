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

#include "xls/dslx/type_system_v2/validate_module_members.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "absl/strings/substitute.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/errors.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/tabulate_utils.h"
#include "xls/dslx/type_system/type.h"
#include "xls/dslx/type_system/type_info.h"

namespace xls::dslx {
namespace {

const Function* ExtractTopLevelFunction(const ModuleMember& member) {
  if (std::holds_alternative<Function*>(member)) {
    const Function* fn = std::get<Function*>(member);
    // Legacy proc `config`/`init`/`next` functions also appear in
    // `module.top()`, but their types live in per-proc `TypeInfo`.
    return fn->IsInProc() ? nullptr : fn;
  }
  if (std::holds_alternative<FuzzTestFunction*>(member)) {
    return &std::get<FuzzTestFunction*>(member)->fn();
  }
  if (std::holds_alternative<QuickCheck*>(member)) {
    return std::get<QuickCheck*>(member)->fn();
  }
  if (std::holds_alternative<TestFunction*>(member)) {
    return &std::get<TestFunction*>(member)->fn();
  }
  return nullptr;
}

// Validates the signature of the function referenced by `row_md_fn` in the
// `#[tabulate]` attribute of `fn`, if applicable.
absl::Status ValidateTabulateRowMdFunction(const Module& module,
                                           const Function& fn,
                                           const TypeInfo& type_info,
                                           const FileTable& file_table) {
  if (fn.IsParametric() || fn.params().empty()) {
    return absl::OkStatus();
  }
  std::optional<std::string_view> row_md_fn_name = GetTabulateRowMdFn(fn);
  std::optional<std::string_view> headers = GetTabulateHeaders(fn);
  if (!row_md_fn_name.has_value() && !headers.has_value()) {
    return absl::OkStatus();
  }

  XLS_ASSIGN_OR_RETURN(FunctionType * fn_type,
                       type_info.GetItemAs<FunctionType>(&fn));

  if (row_md_fn_name.has_value()) {
    std::optional<Function*> row_md_fn = module.GetFunction(*row_md_fn_name);
    if (!row_md_fn.has_value()) {
      return TypeInferenceErrorStatus(
          fn.span(), fn_type,
          absl::StrFormat("tabulate attribute references unknown row_md_fn "
                          "`%s`",
                          *row_md_fn_name),
          file_table);
    }
    XLS_ASSIGN_OR_RETURN(FunctionType * row_md_fn_type,
                         type_info.GetItemAs<FunctionType>(*row_md_fn));

    std::string expected_args_name = TabulateArgsStructName(fn.identifier());
    std::optional<StructDef*> args_struct =
        module.GetMember<StructDef>(expected_args_name);

    if (row_md_fn_type->params().size() != 2) {
      return TypeInferenceErrorStatus(
          (*row_md_fn)->span(), row_md_fn_type,
          absl::StrFormat(
              "tabulate row_md_fn `%s` must take 2 parameters: `(%s, %s)`",
              (*row_md_fn)->identifier(), expected_args_name,
              fn_type->return_type().ToString()),
          file_table);
    }
    const Type& first_param = *row_md_fn_type->params()[0];
    if (!args_struct.has_value() || !first_param.IsStruct() ||
        &first_param.AsStruct().nominal_type() != *args_struct) {
      return TypeInferenceErrorStatus(
          (*row_md_fn)->params()[0]->span(), &first_param,
          absl::StrFormat(
              "First parameter of tabulate row_md_fn `%s` must have type "
              "`%s`; got `%s`",
              (*row_md_fn)->identifier(), expected_args_name,
              first_param.ToString()),
          file_table);
    }
    const Type& second_param = *row_md_fn_type->params()[1];
    if (second_param != fn_type->return_type()) {
      return TypeInferenceErrorStatus(
          (*row_md_fn)->params()[1]->span(), &second_param,
          absl::StrFormat(
              "Second parameter of tabulate row_md_fn `%s` must match return "
              "type `%s` of `%s`; got `%s`",
              (*row_md_fn)->identifier(), fn_type->return_type().ToString(),
              fn.identifier(), second_param.ToString()),
          file_table);
    }
    if (!row_md_fn_type->return_type().IsUnit()) {
      return TypeInferenceErrorStatus(
          (*row_md_fn)->span(), row_md_fn_type,
          absl::StrFormat(
              "tabulate row_md_fn `%s` must have unit return type `()`; got "
              "`%s`",
              (*row_md_fn)->identifier(),
              row_md_fn_type->return_type().ToString()),
          file_table);
    }
    return absl::OkStatus();
  }

  // `headers` without `row_md_fn`: validate column count if the return type is
  // non-empty (empty return types are rejected during tabulation).
  const Type& return_type = fn_type->return_type();
  size_t output_cols = 1;
  if (return_type.IsStruct()) {
    output_cols = return_type.AsStruct().size();
  } else if (return_type.IsTuple()) {
    output_cols = return_type.AsTuple().size();
  }
  if (output_cols > 0) {
    std::vector<std::string> parsed_headers = SplitPipeDelimitedRow(*headers);
    size_t expected_cols = fn.params().size() + output_cols;
    if (parsed_headers.size() != expected_cols) {
      return TypeInferenceErrorStatus(
          fn.span(), fn_type,
          absl::Substitute(
              "tabulate attribute header count ($0) does not match column "
              "count ($1) for function `$2`",
              parsed_headers.size(), expected_cols, fn.identifier()),
          file_table);
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ValidateModuleMembers(const Module& module,
                                   const TypeInfo& type_info,
                                   const FileTable& file_table) {
  // Enforce `#[test]` function signature `() -> ()`.
  for (const ModuleMember& member : module.top()) {
    if (std::holds_alternative<TestFunction*>(member)) {
      TestFunction* tf = std::get<TestFunction*>(member);
      if (tf->fn().IsParametric()) {
        return TypeInferenceErrorStatus(tf->fn().span(), /*type=*/nullptr,
                                        "Test functions cannot be parametric.",
                                        file_table);
      }
      XLS_ASSIGN_OR_RETURN(FunctionType * fn_type,
                           type_info.GetItemAs<FunctionType>(&tf->fn()));
      if (!fn_type->params().empty() || !fn_type->return_type().IsUnit()) {
        return TypeInferenceErrorStatus(
            tf->fn().span(), fn_type,
            "Test functions must have function type `() -> ()`", file_table);
      }
    }
    if (const Function* fn = ExtractTopLevelFunction(member); fn != nullptr) {
      XLS_RETURN_IF_ERROR(
          ValidateTabulateRowMdFunction(module, *fn, type_info, file_table));
    }
  }
  return absl::OkStatus();
}

}  // namespace xls::dslx
