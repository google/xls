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

#include "xls/dslx/frontend/ast_utils.h"

#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/variant.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_node_visitor_with_default.h"
#include "xls/dslx/frontend/builtins_metadata.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/proc.h"
#include "xls/dslx/frontend/token_utils.h"
#include "xls/dslx/interp_value.h"
#include "xls/ir/bits.h"
#include "xls/ir/format_preference.h"
#include "xls/ir/number_parser.h"

namespace xls::dslx {
namespace {

enum class ExprEffect {
  // The expression can have effects only through its children.
  kChildrenOnly,
  // Both the callee and the expressions passed to it can have effects.
  kInvocation,
  // Creates a channel, which is useless if both endpoints are discarded.
  kChannelDecl,
  // The expression itself can have effects even if its children are pure.
  kIntrinsic,
  // A non-expression node, such as a match arm, can still contain expressions.
  kNotAnExpr,
};

constexpr ExprEffect ClassifyExprEffect(AstNodeKind kind) {
  switch (kind) {
    case AstNodeKind::kChannelDecl:
      return ExprEffect::kChannelDecl;
    case AstNodeKind::kFormatMacro:
    case AstNodeKind::kSpawn:
      return ExprEffect::kIntrinsic;
    case AstNodeKind::kInvocation:
      return ExprEffect::kInvocation;

    // keep-sorted start
    case AstNodeKind::kAllOnesMacro:
    case AstNodeKind::kArray:
    case AstNodeKind::kAttr:
    case AstNodeKind::kBinop:
    case AstNodeKind::kCast:
    case AstNodeKind::kColonRef:
    case AstNodeKind::kConditional:
    case AstNodeKind::kConstFor:
    case AstNodeKind::kFor:
    case AstNodeKind::kFunctionRef:
    case AstNodeKind::kIndex:
    case AstNodeKind::kLambda:
    case AstNodeKind::kMatch:
    case AstNodeKind::kNameRef:
    case AstNodeKind::kNumber:
    case AstNodeKind::kRange:
    case AstNodeKind::kSplatStructInstance:
    case AstNodeKind::kStatementBlock:
    case AstNodeKind::kString:
    case AstNodeKind::kStructInstance:
    case AstNodeKind::kSumInstance:
    case AstNodeKind::kTupleIndex:
    case AstNodeKind::kUnop:
    case AstNodeKind::kVerbatimNode:
    case AstNodeKind::kXlsTuple:
    case AstNodeKind::kZeroMacro:
      // keep-sorted end
      return ExprEffect::kChildrenOnly;
    default:
      return ExprEffect::kNotAnExpr;
  }
}

// Require an explicit decision for every expression handled by ExprVisitor.
#define CHECK_EXPR_EFFECT(T)                                           \
  static_assert(                                                       \
      ClassifyExprEffect(AstNodeKind::k##T) != ExprEffect::kNotAnExpr, \
      "Classify side effects for " #T);
XLS_DSLX_EXPR_NODE_EACH(CHECK_EXPR_EFFECT)
#undef CHECK_EXPR_EFFECT

void FlattenToSetInternal(const AstNode* node,
                          absl::flat_hash_set<const AstNode*>* the_set) {
  the_set->insert(node);
  for (const AstNode* child : node->GetChildren(/*want_types=*/true)) {
    FlattenToSetInternal(child, the_set);
  }
}

BuiltinNameDef* GetBuiltinNameDef(Expr* callee) {
  NameRef* name_ref = dynamic_cast<NameRef*>(callee);
  if (name_ref == nullptr) {
    return nullptr;
  }
  if (!std::holds_alternative<BuiltinNameDef*>(name_ref->name_def())) {
    return nullptr;
  }
  return std::get<BuiltinNameDef*>(name_ref->name_def());
}

class NameDefFinder : public AstNodeRecursiveVisitor {
 public:
  NameDefFinder(bool want_types = true) : AstNodeRecursiveVisitor(want_types) {}

  absl::Status HandleNameDef(const NameDef* node) override {
    name_defs_.insert(node);
    return DefaultHandler(node);
  }

  const absl::flat_hash_set<const NameDef*>& name_defs() const {
    return name_defs_;
  }

 private:
  absl::flat_hash_set<const NameDef*> name_defs_;
};

class NameRefFinder : public AstNodeRecursiveVisitor {
 public:
  NameRefFinder(bool want_types = true, const NameDef* to = nullptr)
      : AstNodeRecursiveVisitor(want_types), to_(to) {}

  absl::Status HandleNameRef(const NameRef* node) override {
    if (!node->IsBuiltin()) {
      if (to_ == nullptr ||
          (std::holds_alternative<const NameDef*>(node->name_def()) &&
           std::get<const NameDef*>(node->name_def()) == to_)) {
        name_refs_.push_back(node);
      }
    }

    return DefaultHandler(node);
  }

  const std::vector<const NameRef*>& name_refs() const { return name_refs_; }

 private:
  std::vector<const NameRef*> name_refs_;
  const NameDef* to_;
};

// A visitor that determines if any visited type annotations depend on any of a
// set of name defs which are supplied to its constructor.
class TypeAnnotationDependencyChecker : public AstNodeRecursiveVisitor {
 public:
  explicit TypeAnnotationDependencyChecker(
      const absl::flat_hash_set<const NameDef*>& target_defs)
      : AstNodeRecursiveVisitor(/*want_types=*/true),
        target_defs_(target_defs) {}

  absl::Status HandleNameRef(const NameRef* n) override {
    CheckNameRef(n);
    return AstNodeRecursiveVisitor::HandleNameRef(n);
  }

  absl::Status HandleTypeVariableTypeAnnotation(
      const TypeVariableTypeAnnotation* n) override {
    CheckNameRef(n->type_variable());
    return AstNodeRecursiveVisitor::HandleTypeVariableTypeAnnotation(n);
  }

  absl::Status HandleTypeRef(const TypeRef* n) override {
    if (std::holds_alternative<ColonRef*>(n->type_definition())) {
      XLS_RETURN_IF_ERROR(
          std::get<ColonRef*>(n->type_definition())->Accept(this));
    } else if (std::holds_alternative<TypeAlias*>(n->type_definition())) {
      TypeAlias* alias = std::get<TypeAlias*>(n->type_definition());
      if (visited_.insert(alias).second) {
        XLS_RETURN_IF_ERROR(alias->type_annotation().Accept(this));
      }
    }
    return AstNodeRecursiveVisitor::HandleTypeRef(n);
  }

  absl::Status HandleSelfTypeAnnotation(const SelfTypeAnnotation* n) override {
    if (n->struct_ref() != nullptr &&
        n->struct_ref()->IsAnnotation<TypeRefTypeAnnotation>()) {
      const auto* tr = n->struct_ref()->AsAnnotation<TypeRefTypeAnnotation>();
      if (tr->type_ref() != nullptr) {
        if (std::optional<StructDefBase*> struct_def =
                TypeDefinitionToStructDefBase(
                    tr->type_ref()->type_definition());
            struct_def.has_value()) {
          for (const ParametricBinding* binding :
               (*struct_def)->parametric_bindings()) {
            if (target_defs_.contains(binding->name_def())) {
              found_ = true;
              return absl::OkStatus();
            }
          }
        }
      }
    }
    return AstNodeRecursiveVisitor::HandleSelfTypeAnnotation(n);
  }

  bool found() const { return found_; }

 private:
  void CheckNameRef(const NameRef* ref) {
    if (ref == nullptr ||
        !std::holds_alternative<const NameDef*>(ref->name_def())) {
      return;
    }
    const NameDef* def = std::get<const NameDef*>(ref->name_def());
    if (target_defs_.contains(def)) {
      found_ = true;
      return;
    }
    if (def->definer() != nullptr &&
        def->definer()->kind() == AstNodeKind::kConstantDef) {
      const auto* cd = absl::down_cast<const ConstantDef*>(def->definer());
      if (cd->value() != nullptr && visited_.insert(cd).second) {
        (void)cd->value()->Accept(this);
      }
    }
  }

  const absl::flat_hash_set<const NameDef*>& target_defs_;
  absl::flat_hash_set<const AstNode*> visited_;
  bool found_ = false;
};
}  // namespace

bool IsParametricFunction(const AstNode* n) {
  // Convenience so we can check things like "definer" when the definer may be
  // unspecified in the AST. This generally only happens with programmatically
  // built ASTs.
  if (n == nullptr) {
    return false;
  }

  const auto* f = dynamic_cast<const Function*>(n);
  return f != nullptr && f->IsParametric();
}

bool IsNameRefToParametricFunction(const AstNode* n) {
  const auto* ref = dynamic_cast<const NameRef*>(n);
  if (ref == nullptr) {
    return false;
  }
  if (IsBuiltinParametricNameRef(ref)) {
    return true;
  }
  if (std::holds_alternative<const NameDef*>(ref->name_def())) {
    return IsParametricFunction(
        std::get<const NameDef*>(ref->name_def())->definer());
  }
  return false;
}

bool ParentIsInvocationWithCallee(const NameRef* n) {
  CHECK(n != nullptr);
  const AstNode* parent = n->parent();
  CHECK(parent != nullptr);
  const auto* invocation = dynamic_cast<const Invocation*>(parent);
  return invocation != nullptr && invocation->callee() == n;
}

bool IsImportedModuleReference(const NameRef* n) {
  const AstNode* parent = ToAstNode(n->name_def())->parent();
  return parent != nullptr && parent->kind() == AstNodeKind::kImport;
}

bool HasTestCfgAttribute(const AstNode* node) {
  std::optional<Attribute*> cfg = GetAttribute(node, AttributeKind::kCfg);
  if (!cfg.has_value()) {
    return false;
  }
  CHECK_EQ((*cfg)->args().size(), 1);
  CHECK(std::holds_alternative<std::string>((*cfg)->args()[0]));
  return std::get<std::string>((*cfg)->args()[0]) == "test";
}

bool IsTestProcDef(const ProcDef* p) {
  return GetAttribute(p, AttributeKind::kTest).has_value() ||
         HasTestCfgAttribute(p);
}

bool IsTestFn(const Function* f) {
  if (f == nullptr) {
    return false;
  }

  Module* module = f->owner();
  for (const auto& test_func : module->GetTestNames()) {
    if (test_func == f->name_def()->identifier()) {
      return true;
    }
  }

  if (f->proc().has_value()) {
    const Proc* p = f->proc().value();
    for (const auto& test_proc : module->GetTestProcs()) {
      if (test_proc->proc() == p) {
        return true;
      }
    }
  }

  std::optional<const StructDefBase*> target_struct = f->GetTargetStruct();
  if (target_struct.has_value() &&
      (GetAttribute(*target_struct, AttributeKind::kTest).has_value() ||
       HasTestCfgAttribute(*target_struct))) {
    return true;
  }

  return false;
}

bool IsEmitMacro(const FormatMacro& node) {
  return node.macro() == "emit_fmt!" || node.macro() == "emit_cells!";
}

bool MayHaveSideEffects(
    const AstNode* node,
    absl::FunctionRef<bool(const Invocation*)> callee_may_have_side_effects,
    bool count_channel_decls) {
  switch (ClassifyExprEffect(node->kind())) {
    case ExprEffect::kIntrinsic:
      return true;
    case ExprEffect::kChannelDecl:
      if (count_channel_decls) {
        return true;
      }
      break;
    case ExprEffect::kInvocation:
      if (callee_may_have_side_effects(
              absl::down_cast<const Invocation*>(node))) {
        return true;
      }
      break;
    case ExprEffect::kChildrenOnly:
    case ExprEffect::kNotAnExpr:
      break;
  }
  return absl::c_any_of(
      node->GetChildren(/*want_types=*/false), [&](const AstNode* child) {
        return MayHaveSideEffects(child, callee_may_have_side_effects,
                                  count_channel_decls);
      });
}

bool IsBuiltinFn(Expr* callee, std::optional<std::string_view> target) {
  BuiltinNameDef* bnd = GetBuiltinNameDef(callee);
  if (bnd == nullptr) {
    return false;
  }

  if (target.has_value()) {
    return bnd->identifier() == target.value();
  }

  return true;
}

std::optional<std::string_view> GetBuiltinFnName(Expr* callee) {
  BuiltinNameDef* bnd = GetBuiltinNameDef(callee);
  if (bnd == nullptr) {
    return std::nullopt;
  }
  return bnd->identifier();
}

bool GetBuiltinFnRequiresImplicitToken(Expr* callee) {
  BuiltinNameDef* bnd = GetBuiltinNameDef(callee);
  CHECK(bnd != nullptr) << "Callee is not a builtin function reference: "
                        << callee->ToString();
  const absl::flat_hash_map<std::string, BuiltinsData>& builtins =
      GetParametricBuiltins();
  auto it = builtins.find(bnd->identifier());
  CHECK(it != builtins.end())
      << "Builtin function " << bnd->identifier() << " not found";
  return it->second.requires_implicit_token;
}

static absl::StatusOr<StructDef*> ResolveLocalStructDef(
    TypeAnnotation* type_annotation, const TypeDefinition& td) {
  auto error = [&](const AstNode* latest) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not resolve local struct definition from %s -- "
                        "%s was not a struct definition",
                        ToAstNode(td)->ToString(), latest->ToString()));
  };

  TypeRefTypeAnnotation* type_ref_type_annotation =
      dynamic_cast<TypeRefTypeAnnotation*>(type_annotation);
  if (type_ref_type_annotation == nullptr) {
    return error(type_annotation);
  }

  return ResolveLocalStructDef(
      type_ref_type_annotation->type_ref()->type_definition());
}

absl::StatusOr<StructDef*> ResolveLocalStructDef(TypeDefinition td) {
  auto error = [&](const AstNode* latest) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Could not resolve local struct definition from %s -- "
                        "%s was not a struct definition",
                        ToAstNode(td)->ToString(), latest->ToString()));
  };

  return absl::visit(
      Visitor{
          [&](TypeAlias* n) -> absl::StatusOr<StructDef*> {
            return ResolveLocalStructDef(&n->type_annotation(), td);
          },
          [&](StructDef* n) -> absl::StatusOr<StructDef*> { return n; },
          [&](auto* n) -> absl::StatusOr<StructDef*> { return error(n); },
      },
      td);
}

absl::Status VerifyParentage(const Module* module) {
  for (const ModuleMember member : module->top()) {
    if (std::holds_alternative<Function*>(member)) {
      return VerifyParentage(std::get<Function*>(member));
    }
    if (std::holds_alternative<Proc*>(member)) {
      return VerifyParentage(std::get<Proc*>(member));
    }
    if (std::holds_alternative<TestFunction*>(member)) {
      return VerifyParentage(std::get<TestFunction*>(member));
    }
    if (std::holds_alternative<TestProc*>(member)) {
      return VerifyParentage(std::get<TestProc*>(member));
    }
    if (std::holds_alternative<QuickCheck*>(member)) {
      return VerifyParentage(std::get<QuickCheck*>(member));
    }
    if (std::holds_alternative<TypeAlias*>(member)) {
      return VerifyParentage(std::get<TypeAlias*>(member));
    }
    if (std::holds_alternative<StructDef*>(member)) {
      return VerifyParentage(std::get<StructDef*>(member));
    }
    if (std::holds_alternative<ConstantDef*>(member)) {
      return VerifyParentage(std::get<ConstantDef*>(member));
    }
    if (std::holds_alternative<EnumDef*>(member)) {
      return VerifyParentage(std::get<EnumDef*>(member));
    }
    if (std::holds_alternative<SumDef*>(member)) {
      return VerifyParentage(std::get<SumDef*>(member));
    }
    if (std::holds_alternative<Import*>(member)) {
      return VerifyParentage(std::get<Import*>(member));
    }
  }

  return absl::OkStatus();
}

absl::Status VerifyParentage(const AstNode* root) {
  CHECK(root != nullptr);

  if (const Module* module = dynamic_cast<const Module*>(root);
      module != nullptr) {
    return VerifyParentage(module);
  }

  for (const auto* child : root->GetChildren(/*want_types=*/true)) {
    CHECK(child != nullptr);
    XLS_RETURN_IF_ERROR(VerifyParentage(child));

    if (child->parent() == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Child \"%s\" (%s) of node \"%s\" (%s) had "
                          "no parent.",
                          child->ToString(), child->GetNodeTypeName(),
                          root->ToString(), root->GetNodeTypeName()));
    }

    if (child->parent() != root) {
      FileTable& file_table = *root->owner()->file_table();
      return absl::InvalidArgumentError(absl::StrFormat(
          "Child \"%s\" (%s, %s) of node \"%s\" (%s, %s) had "
          "node \"%s\" (%s, %s) as its parent.",
          child->ToString(), child->GetNodeTypeName(),
          child->GetSpan()->ToString(file_table), root->ToString(),
          root->GetNodeTypeName(), root->GetSpan()->ToString(file_table),
          child->parent()->ToString(), child->parent()->GetNodeTypeName(),
          child->parent()->GetSpan()->ToString(file_table)));
    }
  }

  return absl::OkStatus();
}

absl::flat_hash_set<const AstNode*> FlattenToSet(const AstNode* node) {
  absl::flat_hash_set<const AstNode*> the_set;
  FlattenToSetInternal(node, &the_set);
  return the_set;
}

bool IsBuiltinBitsTypeAttr(std::string_view attr) {
  return attr == "ZERO" || attr == "MAX" || attr == "MIN";
}

static absl::StatusOr<InterpValue> GetBuiltinBitsTypeAttr(
    bool is_signed, uint64_t width, std::string_view attr,
    const std::function<std::string_view()>& get_subject) {
  if (attr == "ZERO") {
    return InterpValue::MakeZeroValue(is_signed, width);
  }
  if (attr == "MAX") {
    return InterpValue::MakeMaxValue(is_signed, width);
  }
  if (attr == "MIN") {
    return InterpValue::MakeMinValue(is_signed, width);
  }
  // We only support the above attributes on builtin types at the moment --
  // this is checked during typechecking.
  return absl::InvalidArgumentError(absl::StrFormat(
      "Invalid attribute of builtin %s: %s", get_subject(), attr));
}

absl::StatusOr<InterpValue> GetBuiltinNameDefColonAttr(
    const BuiltinNameDef* builtin_name_def, std::string_view attr) {
  const auto& sized_type_keywords = GetSizedTypeKeywordsMetadata();
  auto it = sized_type_keywords.find(builtin_name_def->identifier());
  // We should have checked this was a valid type keyword in typechecking.
  XLS_RET_CHECK(it != sized_type_keywords.end());
  auto [is_signed, width] = it->second;
  return GetBuiltinBitsTypeAttr(is_signed, width, attr,
                                [&] { return builtin_name_def->identifier(); });
}

absl::StatusOr<InterpValue> GetArrayTypeColonAttr(
    const ArrayTypeAnnotation* array_type, uint64_t constexpr_dim,
    std::string_view attr) {
  auto* builtin_type =
      dynamic_cast<BuiltinTypeAnnotation*>(array_type->element_type());
  if (builtin_type == nullptr) {
    return absl::InvalidArgumentError(
        "Can only take '::' attributes of uN/sN/bits array types.");
  }
  bool is_signed;
  switch (builtin_type->builtin_type()) {
    case BuiltinType::kUN:
    case BuiltinType::kBits:
      is_signed = false;
      break;
    case BuiltinType::kSN:
      is_signed = true;
      break;
    default:
      return absl::InvalidArgumentError(
          "Can only take '::' attributes of uN/sN/bits array types.");
  }

  return GetBuiltinBitsTypeAttr(is_signed, constexpr_dim, attr,
                                [&] { return array_type->ToString(); });
}

std::optional<Number*> ConvertToNumberIfBitsLike(Module& module,
                                                 const Span& span,
                                                 const InterpValue& value) {
  if (!value.IsBits() && !value.IsEnum()) {
    return std::nullopt;
  }
  // Use decimal for nonnegative bit values so a wide value's default hex
  // spelling cannot supply the sign bit of a signed type. Negative values
  // already have an explicit sign in the default format.
  const FormatPreference format = value.IsBits() && !value.IsNegative()
                                      ? FormatPreference::kUnsignedDecimal
                                      : FormatPreference::kDefault;
  return module.Make<Number>(span, value.ToHumanString(format),
                             NumberKind::kOther, nullptr);
}

std::optional<const UseTreeEntry*> IsExternNameRef(const NameRef& name_ref) {
  const AstNode* definer = name_ref.GetDefiner();
  if (definer == nullptr) {
    return std::nullopt;
  }
  auto* use_tree_entry = dynamic_cast<const UseTreeEntry*>(definer);
  if (use_tree_entry == nullptr) {
    return std::nullopt;
  }
  return use_tree_entry;
}

// Attempts to evaluate an expression as a literal boolean.
//
// This has a few simple forms:
// - `true` / `false`
// - `bool:0x0` / `bool:0x1`
static std::optional<bool> TryEvaluateAsBool(const Expr* expr) {
  const Number* number = dynamic_cast<const Number*>(expr);
  if (number == nullptr) {
    return std::nullopt;
  }
  if (number->number_kind() == NumberKind::kBool) {
    CHECK(number->text() == "true" || number->text() == "false");
    return number->text() == "true";
  }
  if (number->number_kind() == NumberKind::kOther) {
    absl::StatusOr<std::pair<Sign, Bits>> sm =
        GetSignAndMagnitude(number->text());
    if (sm.ok() && sm->second.bit_count() <= 1) {
      // Note: the zero value is given as a bit count of zero.
      bool value = sm->second.bit_count() == 0 ? false : sm->second.Get(0);
      return std::optional<bool>(value);
    }
  }
  return std::nullopt;
}

std::optional<BitVectorMetadata> ExtractBitVectorMetadata(
    const TypeAnnotation* type_annotation) {
  bool is_enum = false;
  bool is_alias = false;
  const TypeAnnotation* type = type_annotation;
  while (dynamic_cast<const TypeRefTypeAnnotation*>(type) != nullptr) {
    auto type_ref = dynamic_cast<const TypeRefTypeAnnotation*>(type);
    if (std::holds_alternative<TypeAlias*>(
            type_ref->type_ref()->type_definition())) {
      is_alias = true;
      type = &std::get<TypeAlias*>(type_ref->type_ref()->type_definition())
                  ->type_annotation();
    } else if (std::holds_alternative<EnumDef*>(
                   type_ref->type_ref()->type_definition())) {
      is_enum = true;
      type = std::get<EnumDef*>(type_ref->type_ref()->type_definition())
                 ->type_annotation();
    } else {
      break;
    }
  }

  BitVectorKind kind;
  if (is_enum && is_alias) {
    kind = BitVectorKind::kEnumTypeAlias;
  } else if (is_enum && !is_alias) {
    kind = BitVectorKind::kEnumType;
  } else if (!is_enum && is_alias) {
    kind = BitVectorKind::kBitTypeAlias;
  } else {
    kind = BitVectorKind::kBitType;
  }

  if (const BuiltinTypeAnnotation* builtin =
          dynamic_cast<const BuiltinTypeAnnotation*>(type);
      builtin != nullptr) {
    switch (builtin->builtin_type()) {
      case BuiltinType::kToken:
      case BuiltinType::kChannelIn:
      case BuiltinType::kChannelOut:
        return std::nullopt;
      default:
        break;
    }

    absl::StatusOr<bool> is_signed = builtin->GetSignedness();
    CHECK_OK(is_signed.status());

    int64_t bit_count = builtin->GetBitCount();
    return BitVectorMetadata{
        .bit_count = bit_count, .is_signed = is_signed.value(), .kind = kind};
  }

  if (const ArrayTypeAnnotation* array_type =
          dynamic_cast<const ArrayTypeAnnotation*>(type);
      array_type != nullptr) {
    // xN[..] has yet another level of array that annotates the signedness.
    if (const ArrayTypeAnnotation* inner_array_type =
            dynamic_cast<const ArrayTypeAnnotation*>(
                array_type->element_type());
        inner_array_type != nullptr) {
      const BuiltinTypeAnnotation* maybe_xn =
          dynamic_cast<const BuiltinTypeAnnotation*>(
              inner_array_type->element_type());
      if (maybe_xn != nullptr && maybe_xn->builtin_type() == BuiltinType::kXN) {
        // We can only extract the signedness from the inner array dimension if
        // it's a bare number.
        std::optional<bool> is_signed =
            TryEvaluateAsBool(inner_array_type->dim());

        // If we can't determine signedness we bail, as it's required metadata
        // for us to return.
        if (!is_signed.has_value()) {
          return std::nullopt;
        }

        return BitVectorMetadata{.bit_count = array_type->dim(),
                                 .is_signed = is_signed.value(),
                                 .kind = kind};
      }
    }

    // bits[..], uN[..], and sN[..] are bit-vector types but a represented with
    // ArrayTypeAnnotations.
    const BuiltinTypeAnnotation* builtin_element_type =
        dynamic_cast<const BuiltinTypeAnnotation*>(array_type->element_type());
    if (builtin_element_type == nullptr) {
      return std::nullopt;
    }
    if (builtin_element_type->builtin_type() == BuiltinType::kBits ||
        builtin_element_type->builtin_type() == BuiltinType::kUN ||
        builtin_element_type->builtin_type() == BuiltinType::kSN) {
      return BitVectorMetadata{
          .bit_count = array_type->dim(),
          .is_signed = builtin_element_type->builtin_type() == BuiltinType::kSN,
          .kind = kind};
    }
  }
  return std::nullopt;
}

absl::StatusOr<std::vector<AstNode*>> CollectUnder(AstNode* root,
                                                   bool want_types) {
  std::vector<AstNode*> nodes;

  class CollectVisitor : public AstNodeVisitor {
   public:
    explicit CollectVisitor(std::vector<AstNode*>& nodes) : nodes_(nodes) {}

#define DECLARE_HANDLER(__type)                           \
  absl::Status Handle##__type(const __type* n) override { \
    nodes_.push_back(const_cast<__type*>(n));             \
    return absl::OkStatus();                              \
  }
    XLS_DSLX_AST_NODE_EACH(DECLARE_HANDLER)
#undef DECLARE_HANDLER

   private:
    std::vector<AstNode*>& nodes_;
  } collect_visitor(nodes);

  XLS_RETURN_IF_ERROR(WalkPostOrder(root, &collect_visitor, want_types));
  return nodes;
}

absl::StatusOr<std::vector<const NameRef*>> CollectNameRefsUnder(
    const AstNode* root, const NameDef* to) {
  NameRefFinder ref_finder(/*want_types=*/true, to);
  XLS_RETURN_IF_ERROR(root->Accept(&ref_finder));
  return ref_finder.name_refs();
}

absl::StatusOr<std::vector<const AstNode*>> CollectUnder(const AstNode* root,
                                                         bool want_types) {
  // Implementation note: delegate to non-const version and turn result values
  // back to const.
  XLS_ASSIGN_OR_RETURN(std::vector<AstNode*> got,
                       CollectUnder(const_cast<AstNode*>(root), want_types));

  std::vector<const AstNode*> result;
  result.reserve(got.size());
  for (AstNode* n : got) {
    result.push_back(n);
  }
  return result;
}

absl::StatusOr<std::vector<std::pair<const NameRef*, const NameDef*>>>
CollectReferencedUnder(const AstNode* root, bool want_types) {
  XLS_ASSIGN_OR_RETURN(std::vector<const AstNode*> nodes,
                       CollectUnder(root, want_types));
  std::vector<std::pair<const NameRef*, const NameDef*>> result;
  for (const AstNode* n : nodes) {
    if (n->kind() == AstNodeKind::kNameRef) {
      const auto* nr = absl::down_cast<const NameRef*>(n);
      if (std::holds_alternative<const NameDef*>(nr->name_def())) {
        result.emplace_back(nr, std::get<const NameDef*>(nr->name_def()));
      }
    }
  }
  return result;
}

bool IsBuiltinParametricNameRef(const NameRef* name_ref) {
  // Implementation note: we also check IsNameParametricBuiltin() as future
  // proofing -- we may add a built-in name that is not a type or parametric
  // function.
  return std::holds_alternative<BuiltinNameDef*>(name_ref->name_def()) &&
         IsNameParametricBuiltin(name_ref->identifier());
}

const Number* IsBareNumber(const AstNode* node, bool* is_boolean) {
  if (const Number* number = dynamic_cast<const Number*>(node)) {
    if (is_boolean != nullptr) {
      *is_boolean = number->number_kind() == NumberKind::kBool;
    }
    if (number->type_annotation() == nullptr) {
      return number;
    }
    return nullptr;
  }

  return nullptr;
}

bool ContainedWithinFunction(const Invocation& invocation,
                             const Function& caller) {
  const FileTable& file_table = *caller.owner()->file_table();
  VLOG(10) << absl::StreamFormat(
      "Checking whether invocation `%s` @ %s is contained within caller `%s` @ "
      "%s",
      invocation.ToString(), invocation.span().ToString(file_table),
      caller.identifier(), caller.span().ToString(file_table));
  const AstNode* parent = invocation.parent();
  CHECK(parent != nullptr) << absl::StreamFormat(
      "invocation node had no parent set: `%s` @ %s", invocation.ToString(),
      invocation.span().ToString(file_table));
  VLOG(10) << absl::StreamFormat("node `%s` has parent: `%s`",
                                 invocation.ToString(), parent->ToString());

  while (parent->kind() != AstNodeKind::kFunction) {
    const AstNode* new_parent = parent->parent();
    CHECK(new_parent != nullptr) << absl::StreamFormat(
        "node `%s` had no function parent (`%s` was the last node)",
        invocation.parent()->ToString(), parent->ToString());
    VLOG(10) << absl::StreamFormat("transitive; node `%s` has parent: `%s`",
                                   parent->ToString(), new_parent->ToString());
    parent = new_parent;
  }

  bool contained = &caller == parent;
  VLOG(10) << absl::StreamFormat(
      "caller: %p vs found parent: %p; invocation contained? %s", &caller,
      parent, contained ? "true" : "false");

  // Here we check that, if the parent links indicate the node is contained, it
  // is also lexically/positionally contained.
  CHECK_EQ(contained, caller.span().Contains(invocation.span()));

  return contained;
}

std::optional<const Function*> GetContainingFunction(const AstNode* node) {
  const AstNode* current = node->parent();
  while (current != nullptr) {
    if (current->kind() == AstNodeKind::kFunction) {
      return dynamic_cast<const Function*>(current);
    }
    current = current->parent();
  }
  return std::nullopt;
}

bool IsInTestEntity(const Function* f) {
  if (f == nullptr) {
    return false;
  }
  if (f->is_test_utility() || IsTestFn(f)) {
    return true;
  }
  if (f->parent() != nullptr &&
      (f->parent()->kind() == AstNodeKind::kTestFunction ||
       f->parent()->kind() == AstNodeKind::kFuzzTestFunction)) {
    return true;
  }
  if (f->IsInProc() && f->proc().has_value()) {
    const Proc* proc = *f->proc();
    if (proc->parent() != nullptr &&
        proc->parent()->kind() == AstNodeKind::kTestProc) {
      return true;
    }
  }
  return false;
}

std::optional<const Expr*> GetContainingLoop(const AstNode* node) {
  const AstNode* current = node->parent();
  while (current != nullptr) {
    if (current->kind() == AstNodeKind::kConstFor ||
        current->kind() == AstNodeKind::kFor) {
      return absl::down_cast<const Expr*>(current);
    }
    current = current->parent();
  }
  return std::nullopt;
}

std::optional<ModuleMember> GetContainingModuleMember(const AstNode* node) {
  AstNode* parent = node->parent();
  while (parent != nullptr) {
    for (ModuleMember module_member : node->owner()->top()) {
      if (ToAstNode(module_member) == parent) {
        return module_member;
      }
    }
    parent = parent->parent();
  }
  return std::nullopt;
}

std::vector<ParametricBinding*> GetRequiredParametricBindings(
    const std::vector<ParametricBinding*>& bindings) {
  std::vector<ParametricBinding*> result;
  absl::c_copy_if(bindings, std::back_inserter(result),
                  [&](const ParametricBinding* binding) {
                    return !binding->default_expr_or_type().has_value();
                  });
  return result;
}

std::optional<std::string_view> GetIdentifier(TypeDefinition td) {
  return absl::visit(
      Visitor{
          [](const ColonRef* n) -> std::optional<std::string_view> {
            return n->attr();
          },
          [](const UseTreeEntry* n) -> std::optional<std::string_view> {
            if (auto leaf = n->GetLeafNameDef(); leaf.has_value()) {
              return leaf.value()->identifier();
            }
            return std::nullopt;
          },
          [](const auto* n) -> std::optional<std::string_view> {
            return n->identifier();
          },
      },
      td);
}

std::optional<Function*> GetProcNextFunction(const ProcDef* proc) {
  if (!proc->impl().has_value()) {
    return std::nullopt;
  }

  for (ImplMember member : (*proc->impl())->members()) {
    if (!std::holds_alternative<Function*>(member)) {
      continue;
    }

    Function* fn = std::get<Function*>(member);
    if (fn->identifier() == "next") {
      return fn;
    }
  }

  return std::nullopt;
}

absl::StatusOr<absl::flat_hash_set<const NameDef*>> CollectNameDefsUnder(
    const AstNode* root) {
  NameDefFinder def_finder;
  XLS_RETURN_IF_ERROR(root->Accept(&def_finder));
  return def_finder.name_defs();
}

std::optional<const ParametricBinding*> GetProcParametricBinding(
    const NameRef* ref) {
  if (!std::holds_alternative<const NameDef*>(ref->name_def())) {
    return std::nullopt;
  }
  const NameDef* def = std::get<const NameDef*>(ref->name_def());
  if (def->parent() == nullptr ||
      def->parent()->kind() != AstNodeKind::kParametricBinding) {
    return std::nullopt;
  }
  const ParametricBinding* binding =
      absl::down_cast<ParametricBinding*>(def->parent());
  if (binding->parent() == nullptr ||
      (binding->parent()->kind() != AstNodeKind::kProc &&
       binding->parent()->kind() != AstNodeKind::kProcDef)) {
    return std::nullopt;
  }
  return binding;
}

bool AreAnyNameDefsReferencedInTypes(
    const std::vector<const NameDef*>& defs,
    const std::vector<const TypeAnnotation*>& type_annotations) {
  if (defs.empty() || type_annotations.empty()) {
    return false;
  }
  absl::flat_hash_set<const NameDef*> target_defs;
  for (const NameDef* def : defs) {
    if (def != nullptr) {
      target_defs.insert(def);
    }
  }
  if (target_defs.empty()) {
    return false;
  }

  TypeAnnotationDependencyChecker checker(target_defs);
  for (const TypeAnnotation* ta : type_annotations) {
    if (ta != nullptr) {
      (void)ta->Accept(&checker);
      if (checker.found()) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace xls::dslx
