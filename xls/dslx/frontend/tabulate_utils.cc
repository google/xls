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

#include "xls/dslx/frontend/tabulate_utils.h"

#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "xls/common/attribute_data.h"
#include "xls/dslx/frontend/ast.h"

namespace xls::dslx {
namespace {

std::optional<std::string_view> GetTabulateStringArg(const Function& fn,
                                                     std::string_view key,
                                                     bool expect_identifier) {
  std::optional<Attribute*> tabulate_attr =
      GetAttribute(&fn, AttributeKind::kTabulate);
  if (!tabulate_attr.has_value()) {
    return std::nullopt;
  }
  for (const AttributeData::Argument& arg : (*tabulate_attr)->args()) {
    if (const auto* kv =
            std::get_if<AttributeData::StringKeyValueArgument>(&arg);
        kv != nullptr && kv->first == key && !kv->is_backticked &&
        kv->is_identifier == expect_identifier) {
      return kv->second;
    }
  }
  return std::nullopt;
}

}  // namespace

std::optional<std::string_view> GetTabulateRowMdFn(const Function& fn) {
  return GetTabulateStringArg(fn, "row_md_fn", /*expect_identifier=*/true);
}

std::optional<std::string_view> GetTabulateHeaders(const Function& fn) {
  return GetTabulateStringArg(fn, "headers", /*expect_identifier=*/false);
}

std::string TabulateArgsStructName(std::string_view fn_name) {
  std::string result;
  for (std::string_view piece :
       absl::StrSplit(fn_name, '_', absl::SkipEmpty())) {
    result.push_back(absl::ascii_toupper(static_cast<unsigned char>(piece[0])));
    absl::StrAppend(&result, piece.substr(1));
  }
  if (result.empty()) {
    absl::StrAppend(&result, fn_name);
  }
  absl::StrAppend(&result, "Args");
  return result;
}

std::vector<std::string> SplitPipeDelimitedRow(std::string_view row) {
  std::string_view trimmed = absl::StripAsciiWhitespace(row);
  if (trimmed.size() >= 2 && trimmed.front() == '|' && trimmed.back() == '|') {
    trimmed.remove_prefix(1);
    trimmed.remove_suffix(1);
  }
  std::vector<std::string> cells;
  for (std::string_view part : absl::StrSplit(trimmed, '|')) {
    cells.emplace_back(absl::StripAsciiWhitespace(part));
  }
  return cells;
}

}  // namespace xls::dslx
