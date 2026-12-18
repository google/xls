// Copyright 2021 The XLS Authors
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

#ifndef XLS_DSLX_FRONTEND_AST_UTILS_H_
#define XLS_DSLX_FRONTEND_AST_UTILS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/interp_value.h"

namespace xls::dslx {

// Returns a span covering only the attribute identifier of an attribute-access
// node (e.g. Attr or ColonRef).
// E.g. Given struct Params {
//   x: u32,
// }
//
// fn main() -> u32 {
//   let p = Params { x: 1 };
//   p.invalid_field
// }
// For the expression `p.invalid_field`, this helper function would return a
// span covering only "invalid_field".
template <typename NodeT>
Span AttrSpan(const NodeT* node) {
  return Span(Pos(node->span().limit().fileno(), node->span().limit().lineno(),
                  node->span().limit().colno() - node->attr().size()),
              node->span().limit());
}

// Returns true if `node` has a `#[cfg(test)]` attribute.
bool HasTestCfgAttribute(const AstNode* node);

// Returns true if `p` is a test proc (marked with `#[test]` or `#[cfg(test)]`).
bool IsTestProcDef(const ProcDef* p);

// Returns true if `fn` is a test function or part of a test proc.
bool IsTestFn(const Function* fn);

// Returns true if `node` is a string emission format macro (`emit_fmt!` or
// `emit_cells!`).
bool IsEmitMacro(const FormatMacro& node);

// Returns whether an expression in the subtree of `node` may have side
// effects. `callee_may_have_side_effects` classifies the call itself. Even
// when the callee is pure, its receiver and arguments are checked. If
// `count_channel_decls` is false, only the children of a channel declaration
// are checked.
bool MayHaveSideEffects(
    const AstNode* node,
    absl::FunctionRef<bool(const Invocation*)> callee_may_have_side_effects,
    bool count_channel_decls = true);

// Returns true if `callee` refers to a builtin function. If `callee` isn't a
// NameRef, then this always returns false.
//
// If "target" is provided, only returns true iff it is a builtin function with
// the given "target" name.
bool IsBuiltinFn(Expr* callee,
                 std::optional<std::string_view> target = std::nullopt);

// Returns the name of the builtin function referred to by `callee` if it is a
// builtin function. If `callee` isn't a builtin function, returns std::nullopt.
std::optional<std::string_view> GetBuiltinFnName(Expr* callee);

// Returns true if `callee` refers to a builtin function that requires an
// implicit token parameter.
//
// Precondition: `IsBuiltinFn(callee)`.
bool GetBuiltinFnRequiresImplicitToken(Expr* callee);

// Resolves the given TypeDefinition to a struct definition node local to the
// module.
//
// If the definition is ultimately not a struct definition (e.g. after
// traversing aliases) or is a colon-ref implying a definition outside of the
// current module, returns a status error.
absl::StatusOr<StructDef*> ResolveLocalStructDef(TypeDefinition td);

// Verifies that every node's child thinks that that node is its parent.
absl::Status VerifyParentage(const Module* module);
absl::Status VerifyParentage(const AstNode* root);

// Returns the set consisting of all transitive children of the given node (as
// well as that node itself).
absl::flat_hash_set<const AstNode*> FlattenToSet(const AstNode* node);

// Returns whether the given attribute is a known colon-ref attribute of a
// builtin bits type.
bool IsBuiltinBitsTypeAttr(std::string_view attr);

// Returns whether node n is a parametric function.
//
// "n" may be null.
bool IsParametricFunction(const AstNode* n);

// Returns whether node n is a `NameRef` to a parametric function.
//
// "n" may be null.
bool IsNameRefToParametricFunction(const AstNode* n);

// Returns whether the parent of "n" is an invocation where "n" is the callee.
//
// "n" should not be null.
bool ParentIsInvocationWithCallee(const NameRef* n);

// Returns whether `n` is a reference to an imported module (the module itself).
bool IsImportedModuleReference(const NameRef* n);

// Returns the result of accessing a colon-ref member of a builtin type; e.g.
// `s7::MAX`.
absl::StatusOr<InterpValue> GetBuiltinNameDefColonAttr(
    const BuiltinNameDef* builtin_name_def, std::string_view attr);

absl::StatusOr<InterpValue> GetArrayTypeColonAttr(
    const ArrayTypeAnnotation* type, uint64_t constexpr_dim,
    std::string_view attr);

// Converts an `InterpValue` into an unannotated literal if it is bits-like;
// otherwise returns `nullopt`.
std::optional<Number*> ConvertToNumberIfBitsLike(Module& module,
                                                 const Span& span,
                                                 const InterpValue& value);

// Returns a non-nullopt value if `name_ref` is bound by a `use` statement.
std::optional<const UseTreeEntry*> IsExternNameRef(const NameRef& name_ref);

// -- Template Metaprogramming helpers for dealing with AST node variants

// TMP helper that gets the Nth type from a parameter pack.
template <int N, typename... Ts>
struct GetNth {
  using type = typename std::tuple_element<N, std::tuple<Ts...>>::type;
};

// Recursive helper for WidenVariant below.
//
// * Attempts to get the Nth type from the narrower parameter pack and place it
//   into a variant for ToTypes.
// * If it doesn't hold that alternative, recurses to try to get the `N-1`th
//   type.
//
// Example invocation:
//
//    std::variant<uint64_t, double> v = uint64_t{42};
//    using ToVariantType = std::variant<uint64_t, double, int64_t>;
//    ToVariantType widened = TryWidenVariant<1, ToVariantType>(v);
template <int N, typename ToVariantType, typename... FromTypes>
inline ToVariantType TryWidenVariant(const std::variant<FromTypes...>& v) {
  using TryT = typename GetNth<N, FromTypes...>::type;
  if (std::holds_alternative<TryT>(v)) {
    return std::get<TryT>(v);
  }
  if constexpr (N == 0) {
    LOG(FATAL) << "Could not find variant in FromTypes.";
  } else {
    return TryWidenVariant<N - 1, ToVariantType>(v);
  }
}

// Type trait for detecting a `std::variant`.
template <typename T>
struct is_variant : std::false_type {};
template <typename... Args>
struct is_variant<std::variant<Args...>> : std::true_type {};

// "Widens" a variant from a smaller set of types to a larger set of types; e.g.
//
// `variant<int, double>` can be widened to `variant<int, double, std::string>`
// where `int, double` would be FromTypes and `int, double, std::string` would
// be ToTypes.
template <typename T, typename... FromTypes,
          typename = std::enable_if_t<is_variant<T>::value>>
inline T WidenVariantTo(const std::variant<FromTypes...>& v) {
  return TryWidenVariant<sizeof...(FromTypes) - 1, T>(v);
}

// Enumeration of the different kinds of DSLX types whose underlying data
// representation is a bitvector.
enum BitVectorKind : uint8_t {
  // A native bit type. Examples: u32, s16, bits[3], uN[42], sN[2], bool.
  kBitType,

  // An alias of a bit type., or an alias of an alias of a bit type, etc.
  // Example: `type Foo = u32;.
  kBitTypeAlias,

  // An enum type.
  kEnumType,

  // An alias of an enum type, or an alias of an alias of a enum type, etc.
  // Example: `type MyEnumAlias = MyEnum;`
  kEnumTypeAlias,
};

// Metadata about a DSLX type whose underlying data representation is a
// bitvector.
struct BitVectorMetadata {
  std::variant<int64_t, Expr*> bit_count;
  bool is_signed;
  BitVectorKind kind;
};

// Returns metadata about the bit-vector type if `type_annotation` refers to a
// type whose underlying representation is a bit-vector. Returns std::nullopt
// otherwise.
//
// Examples include `u32`, `s10`, `uN[42]`, `bits[11]`, enums, etc, and
// aliases of these types.
std::optional<BitVectorMetadata> ExtractBitVectorMetadata(
    const TypeAnnotation* type_annotation);

// Collects all nodes under the given root.
absl::StatusOr<std::vector<AstNode*>> CollectUnder(AstNode* root,
                                                   bool want_types);

// Collects all NameRefs under the given root. If `to` is provided, only
// collects NameRefs that refer to the given NameDef.
absl::StatusOr<std::vector<const NameRef*>> CollectNameRefsUnder(
    const AstNode* root, const NameDef* to = nullptr);

// Collects all NameDefs under the given root.
absl::StatusOr<absl::flat_hash_set<const NameDef*>> CollectNameDefsUnder(
    const AstNode* root);

absl::StatusOr<std::vector<const AstNode*>> CollectUnder(const AstNode* root,
                                                         bool want_types);

// Collects NameDefs referred to by NameRefs under "root".
absl::StatusOr<std::vector<std::pair<const NameRef*, const NameDef*>>>
CollectReferencedUnder(const AstNode* root, bool want_types = false);

// Wrapper around GetUnaryParametricBuiltinNames() that checks whether name_ref
// refers to a builtin name def and whether that builtin name is a parametric
// function.
bool IsBuiltinParametricNameRef(const NameRef* name_ref);

// Returns whether "node" is a "bare" number (without an explicit type
// annotation on it).
const Number* IsBareNumber(const AstNode* node, bool* is_boolean = nullptr);

// Returns whether the given "invocation" is contained within the function
// "caller".
//
// Precondition: invocation should be contained within /some/ function (i.e. not
// at module scope). Note that this could be relaxed but it's the only use case
// we need today and it makes for stronger invariant checking.
//
// Implementation note: this traverses parent links from the invocation node to
// see if we arrive at the caller node as the immediately containing function.
bool ContainedWithinFunction(const Invocation& invocation,
                             const Function& caller);

// Retrieves the containing function of `node`, if any.
std::optional<const Function*> GetContainingFunction(const AstNode* node);

// Returns true if `f` is a test entity (test utility, test function, or inside
// a test proc).
bool IsInTestEntity(const Function* f);

// Retrieves the containing `for`, `const for` or `unroll_for!` of `node`, if
// any.
std::optional<const Expr*> GetContainingLoop(const AstNode* node);

// Retrieves the nearest parent that is a top-level module member.
std::optional<ModuleMember> GetContainingModuleMember(const AstNode* node);

// Organizes a group of ParametricBinding pointers by their identifiers.
class ParametricBindings {
 public:
  template <typename Container>
  explicit ParametricBindings(const Container& bindings) {
    for (const ParametricBinding* binding : bindings) {
      bindings_[binding->identifier()] = binding;
    }
  }

  const ParametricBinding* at(std::string identifier) const {
    return bindings_.at(identifier);
  }

 private:
  absl::flat_hash_map<std::string, const ParametricBinding*> bindings_;
};

// Returns the bindings from `bindings` that do not have a default value.
std::vector<ParametricBinding*> GetRequiredParametricBindings(
    const std::vector<ParametricBinding*>& bindings);

// Returns the identifier (name) of the given definition, if it has one.
std::optional<std::string_view> GetIdentifier(TypeDefinition td);

// Returns the `next` function of the given proc, if it has one.
std::optional<Function*> GetProcNextFunction(const ProcDef* proc);

// Returns the proc-level parametric binding referenced by `ref`, or `nullopt`
// if `ref` does not refer to a proc-level parametric binding.
std::optional<const ParametricBinding*> GetProcParametricBinding(
    const NameRef* ref);

// Returns true if any `NameDef` in `defs` is referenced (directly or
// transitively via type aliases, constants, or `Self`) in `type_annotations`.
bool AreAnyNameDefsReferencedInTypes(
    const std::vector<const NameDef*>& defs,
    const std::vector<const TypeAnnotation*>& type_annotations);

}  // namespace xls::dslx

#endif  // XLS_DSLX_FRONTEND_AST_UTILS_H_
