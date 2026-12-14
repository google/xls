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

#ifndef XLS_DSLX_FRONTEND_BUILTIN_STUBS_UTILS_H_
#define XLS_DSLX_FRONTEND_BUILTIN_STUBS_UTILS_H_

#include <filesystem>
#include <memory>
#include <optional>
#include <string_view>

#include "absl/status/statusor.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/pos.h"

namespace xls::dslx {

inline constexpr std::string_view kBuiltinStubsModuleName = "<builtin_stubs>";
inline constexpr std::string_view kBuiltinProcStateStructName =
    "BuiltinProcState";
inline constexpr std::string_view kBuiltinSourceStructName = "Source";
inline constexpr std::string_view kBuiltinSinkStructName = "Sink";
inline constexpr std::string_view kBuiltinIoResultStructName = "IOResult";
inline constexpr std::string_view kBuiltinChannelConfigStructName =
    "ChannelConfig";
absl::StatusOr<std::filesystem::path> BuiltinStubsPath();

// Load the (empty) functions in the builtin_stubs.x file into a Module.
absl::StatusOr<std::unique_ptr<Module>> LoadBuiltinStubs(FileTable& file_table);

// Returns true if the given function is a builtin.
bool IsBuiltin(const Function* node);

// Returns true if `node` is the builtin `ChannelConfig::new` constructor stub.
bool IsChannelConfigNew(const Function* node);

// Returns whether `def` is the builtin `Source` or `Sink` definition.
bool IsBuiltinIoObjectDef(const StructDefBase* def);

// Returns whether `f` is a builtin `Source`/`Sink` method that sets up a
// channel in `new()`: `bind`, `forward`, or `set_name`.
bool IsChannelSetupMethod(const Function* f);

// Returns the channel direction implied by `def` (`kIn` for `Source`, `kOut`
// for `Sink`), or `std::nullopt` if `def` is not a builtin io object.
std::optional<ChannelDirection> GetBuiltinIoObjectDirection(
    const StructDefBase* def);

// Returns whether the given span is the builtin stubs module.
bool IsSpanInBuiltinStubs(const Span& span, const FileTable& file_table);

// Returns the DSLX content of the builtin stubs module.
std::string_view GetBuiltinStubsContent();

}  // namespace xls::dslx

#endif  // XLS_DSLX_FRONTEND_BUILTIN_STUBS_UTILS_H_
