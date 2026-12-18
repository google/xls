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

#ifndef XLS_DSLX_FRONTEND_TABULATE_UTILS_H_
#define XLS_DSLX_FRONTEND_TABULATE_UTILS_H_

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "xls/dslx/frontend/ast.h"

namespace xls::dslx {

// Returns the `row_md_fn` identifier from `fn`'s `#[tabulate(row_md_fn=...)]`
// attribute, if present.
std::optional<std::string_view> GetTabulateRowMdFn(const Function& fn);

// Returns the `headers` string from `fn`'s `#[tabulate(headers="...")]`
// attribute, if present.
std::optional<std::string_view> GetTabulateHeaders(const Function& fn);

// Returns the compiler-generated args struct name for a `#[tabulate]` function
// with `row_md_fn`, e.g. `add` -> `AddArgs`, `gen_routing` -> `GenRoutingArgs`.
std::string TabulateArgsStructName(std::string_view fn_name);

// Parses a pipe-delimited `headers="..."` string (or emitted row string) into
// trimmed cells. Strips optional outer `|` delimiters only when both leading
// and trailing non-whitespace characters are `|`.
std::vector<std::string> SplitPipeDelimitedRow(std::string_view row);

}  // namespace xls::dslx

#endif  // XLS_DSLX_FRONTEND_TABULATE_UTILS_H_
