// Copyright 2020 The XLS Authors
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

#include "xls/dslx/frontend/ast.h"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/no_destructor.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "absl/types/variant.h"
#include "xls/common/attribute_data.h"
#include "xls/common/indent.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/common/visitor.h"
#include "xls/dslx/channel_direction.h"
#include "xls/dslx/frontend/ast_builtin_types.inc"
#include "xls/dslx/frontend/ast_node.h"
#include "xls/dslx/frontend/pos.h"
#include "xls/dslx/frontend/token_utils.h"
#include "xls/ir/bits.h"
#include "xls/ir/bits_ops.h"
#include "xls/ir/channel.h"
#include "xls/ir/format_preference.h"
#include "xls/ir/format_strings.h"
#include "xls/ir/number_parser.h"

namespace xls::dslx {
namespace {

constexpr std::string_view kRustOneIndent = "    ";

class DfsIteratorNoTypes {
 public:
  explicit DfsIteratorNoTypes(const AstNode* start) : to_visit_({start}) {}

  bool HasNext() const { return !to_visit_.empty(); }

  const AstNode* Next() {
    const AstNode* result = to_visit_.front();
    to_visit_.pop_front();
    std::vector<AstNode*> children = result->GetChildren(/*want_types=*/false);
    std::reverse(children.begin(), children.end());
    for (AstNode* c : children) {
      to_visit_.push_front(c);
    }
    return result;
  }

 private:
  std::deque<const AstNode*> to_visit_;
};

static AnyNameDef GetSubjectNameDef(const ColonRef::Subject& subject) {
  return absl::visit(
      Visitor{[](NameRef* n) { return n->name_def(); },
              [](ColonRef* n) { return GetSubjectNameDef(n->subject()); },
              [](TypeVariableTypeAnnotation* n) {
                return n->type_variable()->name_def();
              },
              [](TypeRefTypeAnnotation* n) {
                return TypeDefinitionGetNameDef(
                    n->type_ref()->type_definition());
              },
              [](SelfTypeAnnotation* n) {
                return GetSubjectNameDef(
                    absl::down_cast<TypeRefTypeAnnotation*>(n->struct_ref()));
              }},
      subject);
}

void Parenthesize(std::string* s) { *s = absl::StrCat("(", *s, ")"); }

std::string MakeExternTypeAttr(const std::optional<std::string>& name) {
  if (name) {
    return absl::StrFormat("#[sv_type(\"%s\")]\n", *name);
  }
  return "";
}
}  // namespace

std::string_view FunctionTagToString(FunctionTag tag) {
  switch (tag) {
    case FunctionTag::kNormal:
      return "normal";
    case FunctionTag::kProcConfig:
      return "proc config";
    case FunctionTag::kProcNext:
      return "proc next";
    case FunctionTag::kProcInit:
      return "proc init";
    case FunctionTag::kGeneratedFromLambda:
      return "generated from lambda";
  }
  LOG(FATAL) << "Out-of-range function tag: " << static_cast<int>(tag);
}

std::string_view PrecedenceToString(Precedence p) {
  switch (p) {
    case Precedence::kStrongest:
      return "strongest";
    case Precedence::kPaths:
      return "paths";
    case Precedence::kMethodCall:
      return "method-call";

    case Precedence::kFieldExpression:
      return "field-expression";
    case Precedence::kFunctionCallOrArrayIndex:
      return "function-call-or-array-index";
    case Precedence::kQuestionMark:
      return "question-mark";
    case Precedence::kUnaryOp:
      return "unary";
    case Precedence::kAs:
      return "as";
    case Precedence::kStrongArithmetic:
      return "strong-arithmetic";
    case Precedence::kWeakArithmetic:
      return "weak-arithmetic";
    case Precedence::kShift:
      return "shift";

    case Precedence::kConcat:
      return "concat";

    case Precedence::kBitwiseAnd:
      return "bitwise-and";
    case Precedence::kBitwiseXor:
      return "bitwise-xor";
    case Precedence::kBitwiseOr:
      return "bitwise-or";
    case Precedence::kComparison:
      return "comparison";
    case Precedence::kLogicalAnd:
      return "logical-and";
    case Precedence::kLogicalOr:
      return "logical-or";
    case Precedence::kRange:
      return "range";
    case Precedence::kEquals:
      return "equals";
    case Precedence::kReturn:
      return "return";

    case Precedence::kWeakest:
      return "weakest";
  }

  LOG(FATAL) << "Invalid precedence value: " << static_cast<int>(p);
}

constexpr int64_t kTargetLineChars = 80;

ExprOrType ToExprOrType(AstNode* n) {
  if (Expr* e = dynamic_cast<Expr*>(n)) {
    return e;
  }
  auto* type = absl::down_cast<TypeAnnotation*>(n);
  CHECK_NE(type, nullptr);
  return type;
}

std::string_view TypeAnnotationKindToString(TypeAnnotationKind kind) {
  switch (kind) {
    case TypeAnnotationKind::kAny:
      return "any";
    case TypeAnnotationKind::kArray:
      return "array";
    case TypeAnnotationKind::kBuiltin:
      return "builtin";
    case TypeAnnotationKind::kChannel:
      return "channel";
    case TypeAnnotationKind::kConstConditional:
      return "const conditional";
    case TypeAnnotationKind::kConstMatch:
      return "const match";
    case TypeAnnotationKind::kElement:
      return "element";
    case TypeAnnotationKind::kFunction:
      return "function";
    case TypeAnnotationKind::kGeneric:
      return "generic";
    case TypeAnnotationKind::kMember:
      return "member";
    case TypeAnnotationKind::kParam:
      return "param";
    case TypeAnnotationKind::kReturn:
      return "return";
    case TypeAnnotationKind::kSelf:
      return "self";
    case TypeAnnotationKind::kSlice:
      return "slice";
    case TypeAnnotationKind::kTuple:
      return "tuple";
    case TypeAnnotationKind::kTypeRef:
      return "type ref";
    case TypeAnnotationKind::kTypeVariable:
      return "type variable";
  }
}

std::string_view AstNodeKindToString(AstNodeKind kind) {
  switch (kind) {
    case AstNodeKind::kAttribute:
      return "attribute";
    case AstNodeKind::kConstAssert:
      return "const assert";
    case AstNodeKind::kStatement:
      return "statement";
    case AstNodeKind::kTypeAnnotation:
      return "type annotation";
    case AstNodeKind::kModule:
      return "module";
    case AstNodeKind::kNameDef:
      return "name definition";
    case AstNodeKind::kBuiltinNameDef:
      return "builtin name definition";
    case AstNodeKind::kConditional:
      return "conditional";
    case AstNodeKind::kTypeAlias:
      return "type alias";
    case AstNodeKind::kNumber:
      return "number";
    case AstNodeKind::kTypeRef:
      return "type reference";
    case AstNodeKind::kImport:
      return "import";
    case AstNodeKind::kImpl:
      return "impl";
    case AstNodeKind::kUnop:
      return "unary op";
    case AstNodeKind::kBinop:
      return "binary op";
    case AstNodeKind::kColonRef:
      return "colon reference";
    case AstNodeKind::kParam:
      return "parameter";
    case AstNodeKind::kFunction:
      return "function";
    case AstNodeKind::kProc:
      return "proc";
    case AstNodeKind::kProcAlias:
      return "proc alias";
    case AstNodeKind::kProcMember:
      return "proc member";
    case AstNodeKind::kNameRef:
      return "name reference";
    case AstNodeKind::kArray:
      return "array";
    case AstNodeKind::kString:
      return "string";
    case AstNodeKind::kStructInstance:
      return "struct instance";
    case AstNodeKind::kSumInstance:
      return "sum instance";
    case AstNodeKind::kSplatStructInstance:
      return "splat struct instance";
    case AstNodeKind::kTuplePattern:
      return "tuple pattern";
    case AstNodeKind::kIndex:
      return "index";
    case AstNodeKind::kRange:
      return "range";
    case AstNodeKind::kRecv:
      return "receive";
    case AstNodeKind::kRecvNonBlocking:
      return "receive-non-blocking";
    case AstNodeKind::kRecvIf:
      return "receive-if";
    case AstNodeKind::kRecvIfNonBlocking:
      return "receive-if-non-blocking";
    case AstNodeKind::kSend:
      return "send";
    case AstNodeKind::kSendIf:
      return "send-if";
    case AstNodeKind::kJoin:
      return "join";
    case AstNodeKind::kTestFunction:
      return "test function";
    case AstNodeKind::kTestProc:
      return "test proc";
    case AstNodeKind::kWidthSlice:
      return "width slice";
    case AstNodeKind::kWildcardPattern:
      return "wildcard pattern";
    case AstNodeKind::kMatchArm:
      return "match arm";
    case AstNodeKind::kMatch:
      return "match";
    case AstNodeKind::kAttr:
      return "attribute";
    case AstNodeKind::kInstantiation:
      return "instantiation";
    case AstNodeKind::kInvocation:
      return "invocation";
    case AstNodeKind::kSpawn:
      return "spawn";
    case AstNodeKind::kFormatMacro:
      return "format macro";
    case AstNodeKind::kZeroMacro:
      return "zero macro";
    case AstNodeKind::kAllOnesMacro:
      return "all-ones macro";
    case AstNodeKind::kSlice:
      return "slice";
    case AstNodeKind::kSumVariantPayloadPattern:
      return "constructor-pattern";
    case AstNodeKind::kEnumDef:
      return "enum definition";
    case AstNodeKind::kStructDef:
      return "struct definition";
    case AstNodeKind::kStructMember:
      return "struct member";
    case AstNodeKind::kStructPattern:
      return "struct pattern";
    case AstNodeKind::kSumDef:
      return "sum definition";
    case AstNodeKind::kSumVariant:
      return "sum variant";
    case AstNodeKind::kProcDef:
      return "proc definition";
    case AstNodeKind::kQuickCheck:
      return "quick-check";
    case AstNodeKind::kXlsTuple:
      return "tuple";
    case AstNodeKind::kRestOfTuple:
      return "rest of tuple";
    case AstNodeKind::kFor:
      return "for";
    case AstNodeKind::kFunctionRef:
      return "function-ref";
    case AstNodeKind::kFuzzTestFunction:
      return "fuzz test function";
    case AstNodeKind::kStatementBlock:
      return "statement-block";
    case AstNodeKind::kTrait:
      return "trait";
    case AstNodeKind::kCast:
      return "cast";
    case AstNodeKind::kConstantDef:
      return "constant definition";
    case AstNodeKind::kLambda:
      return "lambda";
    case AstNodeKind::kLet:
      return "let";
    case AstNodeKind::kChannelDecl:
      return "channel declaration";
    case AstNodeKind::kParametricBinding:
      return "parametric binding";
    case AstNodeKind::kTupleIndex:
      return "tuple index";
    case AstNodeKind::kConstFor:
      return "const for";
    case AstNodeKind::kUse:
      return "use";
    case AstNodeKind::kUseTreeEntry:
      return "use-tree-entry";
    case AstNodeKind::kVerbatimNode:
      return "verbatim-node";
  }
  LOG(FATAL) << "Out-of-range AstNodeKind: " << static_cast<int>(kind);
}

AnyNameDef TypeDefinitionGetNameDef(const TypeDefinition& td) {
  return absl::visit(
      Visitor{
          [](TypeAlias* n) -> AnyNameDef { return &n->name_def(); },
          [](StructDef* n) -> AnyNameDef { return n->name_def(); },
          [](ProcDef* n) -> AnyNameDef { return n->name_def(); },
          [](EnumDef* n) -> AnyNameDef { return n->name_def(); },
          [](SumDef* n) -> AnyNameDef { return n->name_def(); },
          [](ColonRef* n) -> AnyNameDef {
            return GetSubjectNameDef(n->subject());
          },
          [](UseTreeEntry* n) -> AnyNameDef {
            return n->GetLeafNameDef().value();
          },
      },
      td);
}

AstNode* TypeDefinitionToAstNode(const TypeDefinition& td) {
  return absl::visit(Visitor{[](auto* n) -> AstNode* { return n; }}, td);
}

absl::StatusOr<TypeDefinition> ToTypeDefinition(AstNode* node) {
  if (node->kind() == AstNodeKind::kTypeAlias) {
    return absl::down_cast<TypeAlias*>(node);
  }
  if (node->kind() == AstNodeKind::kProcDef) {
    return absl::down_cast<ProcDef*>(node);
  }
  if (node->kind() == AstNodeKind::kStructDef) {
    return absl::down_cast<StructDef*>(node);
  }
  if (node->kind() == AstNodeKind::kEnumDef) {
    return absl::down_cast<EnumDef*>(node);
  }
  if (node->kind() == AstNodeKind::kSumDef) {
    return absl::down_cast<SumDef*>(node);
  }
  if (node->kind() == AstNodeKind::kColonRef) {
    return absl::down_cast<ColonRef*>(node);
  }
  return absl::InvalidArgumentError(
      absl::StrCat("AST node is not a type definition: ", node->kind()));
}

const Span& FreeVariables::GetFirstNameRefSpan(
    std::string_view identifier) const {
  std::vector<const NameRef*> name_refs = values_.at(identifier);
  CHECK(!name_refs.empty());
  return name_refs.at(0)->span();
}

FreeVariables FreeVariables::DropBuiltinDefs() const {
  FreeVariables result;
  for (const auto& [identifier, name_refs] : values_) {
    for (const NameRef* ref : name_refs) {
      auto def = ref->name_def();
      if (std::holds_alternative<BuiltinNameDef*>(def)) {
        continue;
      }
      result.Add(identifier, ref);
    }
  }
  return result;
}

std::vector<std::pair<std::string, AnyNameDef>>
FreeVariables::GetNameDefTuples() const {
  std::vector<std::pair<std::string, AnyNameDef>> result;
  for (const auto& item : values_) {
    const NameRef* ref = item.second[0];
    result.push_back({item.first, ref->name_def()});
  }
  std::sort(result.begin(), result.end(), [](const auto& lhs, const auto& rhs) {
    return lhs.first < rhs.first;
  });
  return result;
}

std::vector<AnyNameDef> FreeVariables::GetNameDefs() const {
  std::vector<AnyNameDef> result;
  for (auto& pair : GetNameDefTuples()) {
    result.push_back(pair.second);
  }
  return result;
}

void FreeVariables::Add(std::string identifier, const NameRef* name_ref) {
  name_refs_.insert(name_ref);
  auto it = values_.insert({identifier, {name_ref}});
  if (!it.second) {
    it.first->second.push_back(name_ref);
  }
}

absl::flat_hash_set<std::string> FreeVariables::Keys() const {
  absl::flat_hash_set<std::string> result;
  for (const auto& item : values_) {
    result.insert(item.first);
  }
  return result;
}

std::string FreeVariables::ToString() const {
  auto name_ref_appender = [](std::string* out, const NameRef* ref) {
    absl::StrAppendFormat(out, "NameRef(%p)", ref);
  };
  auto item_appender =
      [&](std::string* out,
          const std::pair<std::string, std::vector<const NameRef*>>& item) {
        absl::StrAppend(out, item.first, ": [",
                        absl::StrJoin(item.second, ", ", name_ref_appender),
                        "]");
      };
  return absl::StrFormat("{%s}", absl::StrJoin(values_, ", ", item_appender));
}

FreeVariables GetFreeVariablesByLambda(
    const AstNode* node,
    const std::function<bool(const NameRef&)>& consider_free) {
  DfsIteratorNoTypes it(node);
  FreeVariables freevars;
  while (it.HasNext()) {
    const AstNode* n = it.Next();
    if (n->kind() == AstNodeKind::kNameRef) {
      const auto* name_ref = absl::down_cast<const NameRef*>(n);
      if (consider_free == nullptr || consider_free(*name_ref)) {
        freevars.Add(name_ref->identifier(), name_ref);
      }
    }
  }
  return freevars;
}

FreeVariables GetFreeVariablesByPos(const AstNode* node, const Pos* start_pos) {
  std::function<bool(const NameRef&)> consider_free = nullptr;
  if (start_pos != nullptr) {
    consider_free = [start_pos](const NameRef& name_ref) {
      std::optional<Pos> name_def_start = name_ref.GetNameDefStart();
      return !name_def_start.has_value() || name_def_start.value() < *start_pos;
    };
  }
  return GetFreeVariablesByLambda(node, consider_free);
}

std::string BuiltinTypeToString(BuiltinType t) {
  switch (t) {
#define CASE(__enum, B, __str, ...) \
  case BuiltinType::__enum:         \
    return __str;
    XLS_DSLX_BUILTIN_TYPE_EACH(CASE)
#undef CASE
  }
  return absl::StrFormat("<invalid BuiltinType(%d)>", static_cast<int>(t));
}

absl::StatusOr<BuiltinType> GetBuiltinType(bool is_signed, int64_t width) {
#define TEST(__enum, __name, __str, __signedness, __width)           \
  {                                                                  \
    std::optional<bool> signedness = __signedness;                   \
    if (signedness.has_value() && signedness.value() == is_signed && \
        __width == width) {                                          \
      return BuiltinType::__enum;                                    \
    }                                                                \
  }
  XLS_DSLX_BUILTIN_TYPE_EACH(TEST)
#undef TEST
  return absl::NotFoundError(
      absl::StrFormat("Cannot find built in type with signedness: %d width: %d",
                      is_signed, width));
}

absl::StatusOr<bool> GetBuiltinTypeSignedness(BuiltinType type) {
  switch (type) {
#define CASE(__enum, _unused1, __str, __signedness, _unused3)           \
  case BuiltinType::__enum: {                                           \
    std::optional<bool> signedness = __signedness;                      \
    if (!signedness.has_value()) {                                      \
      return absl::InvalidArgumentError("Type " #__str                  \
                                        " has no defined signedness."); \
    }                                                                   \
    return signedness.value();                                          \
  }
    XLS_DSLX_BUILTIN_TYPE_EACH(CASE)
#undef CASE
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Unknown builtin type: ", static_cast<int64_t>(type)));
}

int64_t GetBuiltinTypeBitCount(BuiltinType type) {
  switch (type) {
#define CASE(__enum, _unused1, _unused2, _unused3, __width) \
  case BuiltinType::__enum:                                 \
    return __width;
    XLS_DSLX_BUILTIN_TYPE_EACH(CASE)
#undef CASE
  }
  LOG(FATAL) << "Impossible builtin type: " << static_cast<int64_t>(type);
}

absl::StatusOr<BuiltinType> BuiltinTypeFromString(std::string_view s) {
#define CASE(__enum, __unused, __str, ...) \
  if (s == __str) {                        \
    return BuiltinType::__enum;            \
  }
  XLS_DSLX_BUILTIN_TYPE_EACH(CASE)
#undef CASE
  return absl::InvalidArgumentError(
      absl::StrFormat("String is not a BuiltinType: \"%s\"", s));
}

const absl::btree_set<BinopKind>& GetBinopSameTypeKinds() {
  static const absl::NoDestructor<absl::btree_set<BinopKind>> singleton({
      BinopKind::kAdd,
      BinopKind::kSub,
      BinopKind::kMul,
      BinopKind::kAnd,
      BinopKind::kOr,
      BinopKind::kXor,
      BinopKind::kDiv,
      BinopKind::kMod,
  });
  return *singleton;
}

const absl::btree_set<BinopKind>& GetBinopComparisonKinds() {
  static const absl::NoDestructor<absl::btree_set<BinopKind>> singleton({
      BinopKind::kGe,
      BinopKind::kGt,
      BinopKind::kLe,
      BinopKind::kLt,
      BinopKind::kEq,
      BinopKind::kNe,
  });
  return *singleton;
}

const absl::btree_set<BinopKind>& GetBinopLogicalKinds() {
  static const absl::NoDestructor<absl::btree_set<BinopKind>> singleton({
      BinopKind::kLogicalOr,
      BinopKind::kLogicalAnd,
  });
  return *singleton;
}

const absl::btree_set<BinopKind>& GetBinopShifts() {
  static const absl::NoDestructor<absl::btree_set<BinopKind>> singleton({
      BinopKind::kShl,
      BinopKind::kShr,
  });
  return *singleton;
}

std::string BinopKindFormat(BinopKind kind) {
  switch (kind) {
      // clang-format off
    // Shifts.
    case BinopKind::kShl:       return "<<";
    case BinopKind::kShr:       return ">>";
    // Comparisons.
    case BinopKind::kGe:         return ">=";
    case BinopKind::kGt:         return ">";
    case BinopKind::kLe:         return "<=";
    case BinopKind::kLt:         return "<";
    case BinopKind::kEq:         return "==";
    case BinopKind::kNe:         return "!=";

    case BinopKind::kAdd:        return "+";
    case BinopKind::kSub:        return "-";
    case BinopKind::kMul:        return "*";
    case BinopKind::kAnd:        return "&";
    case BinopKind::kOr:         return "|";
    case BinopKind::kXor:        return "^";
    case BinopKind::kDiv:        return "/";
    case BinopKind::kMod:        return "%";
    case BinopKind::kLogicalAnd: return "&&";
    case BinopKind::kLogicalOr:  return "||";
    case BinopKind::kConcat:     return "++";
      // clang-format on
  }
  return absl::StrFormat("<invalid BinopKind(%d)>", static_cast<int>(kind));
}

std::string BinopKindToString(BinopKind kind) {
  switch (kind) {
#define CASIFY(__enum, __str, ...) \
  case BinopKind::__enum:          \
    return __str;
    XLS_DSLX_BINOP_KIND_EACH(CASIFY)
#undef CASIFY
  }
  return absl::StrFormat("<invalid BinopKind(%d)>", static_cast<int>(kind));
}

// -- class Attribute

std::string Attribute::ToString() const {
  std::string args;
  if (!attribute_data_.args().empty()) {
    absl::StrAppend(&args, "(");
    std::vector<std::string> pieces;
    for (const AttributeData::Argument& next : attribute_data_.args()) {
      pieces.push_back(absl::visit(
          Visitor{
              [&](const AttributeData::StringKeyValueArgument& arg) {
                if (arg.is_backticked) {
                  return absl::Substitute("$0 = `$1`", arg.first, arg.second);
                }
                return absl::Substitute("$0 = \"$1\"", arg.first, arg.second);
              },
              [](const AttributeData::IntKeyValueArgument& arg) {
                return absl::Substitute("$0 = $1", arg.first, arg.second);
              },
              [](const AttributeData::StringLiteralArgument& arg) {
                return absl::Substitute("\"$0\"", arg.text);
              },
              [](const std::string& arg) { return arg; },
          },
          next));
    }
    absl::StrAppend(&args, absl::StrJoin(pieces, ", "), ")");
  }
  return absl::Substitute("#[$0$1]",
                          AttributeKindToString(attribute_data_.kind()), args);
}

// -- class NameDef

NameDef::NameDef(Module* owner, Span span, std::string identifier,
                 AstNode* definer)
    : AstNode(owner),
      span_(std::move(span)),
      identifier_(std::move(identifier)),
      definer_(definer) {}

NameDef::~NameDef() = default;

// -- class Conditional

Conditional::Conditional(Module* owner, Span span, Expr* test,
                         StatementBlock* consequent,
                         std::variant<StatementBlock*, Conditional*> alternate,
                         bool in_parens, bool has_else, bool is_const)
    : Expr(owner, std::move(span), in_parens),
      test_(test),
      consequent_(consequent),
      alternate_(alternate),
      has_else_(has_else),
      is_const_(is_const) {}

Conditional::~Conditional() = default;

std::vector<StatementBlock*> Conditional::GatherBlocks() {
  std::vector<StatementBlock*> blocks;
  blocks.push_back(consequent_);
  absl::visit(Visitor{
                  [&](StatementBlock* block) { blocks.push_back(block); },
                  [&](Conditional* elseif) {
                    for (StatementBlock* block : elseif->GatherBlocks()) {
                      blocks.push_back(block);
                    }
                  },
              },
              alternate_);
  return blocks;
}

bool Conditional::IsElseIf() const {
  if (parent() == nullptr) {
    return false;
  }

  if (parent()->kind() == AstNodeKind::kConditional) {
    AstNode* parent_node = parent();
    Conditional* parent = absl::down_cast<Conditional*>(parent_node);
    return ToAstNode(parent->alternate()) == this;
  }

  return false;
}

std::string Conditional::ToStringInternal() const {
  const std::string_view const_prefix =
      (is_const_ && !IsElseIf()) ? "const " : "";

  auto make_string = [&](std::string (AstNode::*to_str_fn)()
                             const) -> std::string {
    std::string test_str = (test_->*to_str_fn)();
    std::string then_str = (consequent_->*to_str_fn)();
    std::string else_str = "";
    if (has_else_) {
      else_str =
          absl::StrFormat(" else %s", (ToAstNode(alternate_)->*to_str_fn)());
    }

    return absl::StrFormat("%sif %s %s%s", const_prefix, test_str, then_str,
                           else_str);
  };

  std::string inline_str = make_string(&AstNode::ToInlineString);
  if (inline_str.size() <= kTargetLineChars) {
    return inline_str;
  }

  return make_string(&AstNode::ToString);
}

bool Conditional::HasMultiStatementBlocks() const {
  if (consequent_->size() > 1) {
    return true;
  }
  return absl::visit(
      Visitor{
          [](const StatementBlock* block) { return block->size() > 1; },
          [](const Conditional* elseif) {
            return elseif->HasMultiStatementBlocks();
          },
      },
      alternate_);
}

// -- class Attr

Attr::~Attr() = default;

// -- class ParametricBinding

ParametricBinding::ParametricBinding(
    Module* owner, NameDef* name_def, TypeAnnotation* type_annotation,
    std::optional<ExprOrType> default_expr_or_type)
    : AstNode(owner),
      name_def_(name_def),
      type_annotation_(type_annotation),
      default_expr_or_type_(default_expr_or_type) {
  CHECK_EQ(name_def_->owner(), owner);
  CHECK_EQ(type_annotation_->owner(), owner);
}

ParametricBinding::~ParametricBinding() = default;

std::string ParametricBinding::ToString() const {
  std::string suffix;
  if (default_expr_or_type_.has_value()) {
    std::string expr_str = ToAstNode(*default_expr_or_type_)->ToString();
    if (type_annotation_->IsAnnotation<GenericTypeAnnotation>()) {
      suffix = absl::StrFormat(" = %s", expr_str);
    } else {
      suffix = absl::StrFormat(" = {%s}", expr_str);
    }
  }
  return absl::StrFormat("%s: %s%s", name_def_->ToString(),
                         type_annotation_->ToString(), suffix);
}

std::vector<AstNode*> ParametricBinding::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {name_def_};
  if (want_types) {
    results.push_back(type_annotation_);
  }
  if (default_expr_or_type_.has_value()) {
    results.push_back(ToAstNode(*default_expr_or_type_));
  }
  return results;
}

std::string MatchArm::ToString() const {
  std::string patterns_or = absl::StrJoin(
      patterns_, " | ", [](std::string* out, const PatternTree& pattern) {
        absl::StrAppend(out, PatternToString(pattern));
      });
  return absl::StrFormat("%s => %s", patterns_or, expr_->ToString());
}

For::~For() = default;

ConstFor::ConstFor(Module* owner, Span span, PatternTree pattern,
                   TypeAnnotation* type_annotation, Expr* iterable,
                   StatementBlock* body, Expr* init, bool is_unroll_for,
                   bool in_parens)
    : ForLoopBase(owner, span, pattern, type_annotation, iterable, body, init,
                  in_parens),
      is_unroll_for_(is_unroll_for) {}

ConstFor::~ConstFor() = default;

ConstantDef::ConstantDef(Module* owner, Span span, NameDef* name_def,
                         TypeAnnotation* type_annotation, Expr* value,
                         bool is_public)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      type_annotation_(type_annotation),
      value_(value),
      is_public_(is_public) {}

ConstantDef::~ConstantDef() = default;

std::string ConstantDef::ToString() const {
  std::string privacy;
  if (is_public_) {
    privacy = "pub ";
  }
  std::string type_annotation_str;
  if (type_annotation_ != nullptr) {
    type_annotation_str = absl::StrCat(": ", type_annotation_->ToString());
  }
  return absl::StrFormat("%sconst %s%s = %s;", privacy, name_def_->ToString(),
                         type_annotation_str, value_->ToString());
}

Array::Array(Module* owner, Span span, std::vector<Expr*> members,
             bool has_ellipsis, bool in_parens)
    : Expr(owner, std::move(span), in_parens),
      members_(std::move(members)),
      has_ellipsis_(has_ellipsis) {}

// -- class TypeRef

TypeRef::TypeRef(Module* owner, Span span, TypeDefinition type_definition)
    : AstNode(owner),
      span_(std::move(span)),
      type_definition_(type_definition) {}

TypeRef::TypeRef(Module* owner, Span span, StructDefBase* struct_def_base)
    : AstNode(owner),
      span_(std::move(span)),
      type_definition_(StructDefBaseToTypeDefinition(struct_def_base)) {}

std::string TypeRef::ToString() const {
  return absl::visit(Visitor{
                         [&](ColonRef* n) { return n->ToString(); },
                         [&](UseTreeEntry* n) {
                           return n->GetLeafNameDef().value()->identifier();
                         },
                         [&](auto* n) { return n->identifier(); },
                     },
                     type_definition_);
}

TypeRef::~TypeRef() = default;

// -- class Import

Import::Import(Module* owner, Span span, std::vector<std::string> subject,
               NameDef& name_def, std::optional<std::string> alias)
    : AstNode(owner),
      span_(std::move(span)),
      subject_(std::move(subject)),
      name_def_(name_def),
      alias_(std::move(alias)) {
  CHECK(!subject_.empty());
}

Import::~Import() = default;

std::string Import::ToString() const {
  if (alias_.has_value()) {
    return absl::StrFormat("import %s as %s;", absl::StrJoin(subject_, "."),
                           *alias_);
  }
  return absl::StrFormat("import %s;", absl::StrJoin(subject_, "."));
}

// -- class Use

UseInteriorEntry::UseInteriorEntry(std::string identifier,
                                   std::vector<UseTreeEntry*> subtrees)
    : identifier_(std::move(identifier)), subtrees_(std::move(subtrees)) {
  CHECK(!subtrees_.empty());
  for (const auto& subtree : subtrees_) {
    DCHECK(subtree != nullptr);
  }
}

std::vector<NameDef*> UseInteriorEntry::GetLeafNameDefs() const {
  std::vector<NameDef*> result;
  for (const auto& subtree : subtrees_) {
    std::vector<NameDef*> subtree_leaf_name_defs = subtree->GetLeafNameDefs();
    result.insert(result.end(), subtree_leaf_name_defs.begin(),
                  subtree_leaf_name_defs.end());
  }
  return result;
}

std::string UseInteriorEntry::ToString() const {
  std::string subtrees_str;
  if (subtrees_.size() == 1) {
    subtrees_str = subtrees_.front()->ToString();
  } else {
    subtrees_str =
        absl::StrCat("{",
                     absl::StrJoin(subtrees_, ", ",
                                   [](std::string* out, const auto& subtree) {
                                     absl::StrAppend(out, subtree->ToString());
                                   }),
                     "}");
  }
  return absl::StrCat(identifier_, "::", subtrees_str);
}

void UseTreeEntry::LinearizeToSubjects(std::vector<std::string>& prefix,
                                       std::vector<UseSubject>& results) {
  return absl::visit(
      Visitor{
          [&](const UseInteriorEntry& interior) {
            prefix.push_back(std::string{interior.identifier()});
            for (UseTreeEntry* subtree : interior.subtrees()) {
              subtree->LinearizeToSubjects(prefix, results);
            }
            prefix.pop_back();
          },
          [&](NameDef* name_def) {
            CHECK(name_def != nullptr);
            UseSubject result(prefix, *name_def, *this);
            result.mutable_identifiers().push_back(name_def->identifier());
            results.push_back(std::move(result));
          },
      },
      payload_);
}

std::string UseTreeEntry::ToString() const {
  return absl::visit(
      Visitor{
          [](const NameDef* leaf) { return leaf->identifier(); },
          [](const UseInteriorEntry& interior) { return interior.ToString(); }},
      payload_);
}

std::vector<AstNode*> UseTreeEntry::GetChildren(bool want_types) const {
  return absl::visit(
      Visitor{[](NameDef* leaf) { return std::vector<AstNode*>{leaf}; },
              [](const UseInteriorEntry& interior) {
                std::vector<AstNode*> results;
                results.reserve(interior.subtrees().size());
                for (UseTreeEntry* subtree : interior.subtrees()) {
                  results.push_back(subtree);
                }
                return results;
              }},
      payload_);
}

std::vector<NameDef*> UseTreeEntry::GetLeafNameDefs() const {
  return absl::visit(
      Visitor{[](NameDef* leaf) { return std::vector<NameDef*>{leaf}; },
              [](const UseInteriorEntry& interior) {
                return interior.GetLeafNameDefs();
              }},
      payload_);
}

std::vector<std::string> UseTreeEntry::GetLeafIdentifiers() const {
  std::vector<NameDef*> leaf_name_defs = GetLeafNameDefs();
  std::vector<std::string> result;
  result.reserve(leaf_name_defs.size());
  for (const NameDef* name_def : leaf_name_defs) {
    result.push_back(name_def->identifier());
  }
  return result;
}

UseSubject::UseSubject(std::vector<std::string> identifiers, NameDef& name_def,
                       UseTreeEntry& use_tree_entry)
    : identifiers_(std::move(identifiers)),
      name_def_(&name_def),
      use_tree_entry_(&use_tree_entry) {}

std::string UseSubject::ToErrorString() const {
  return absl::StrCat("`", absl::StrJoin(identifiers_, "::"), "`");
}

absl::Status UseTreeEntry::Accept(AstNodeVisitor* v) const {
  return v->HandleUseTreeEntry(this);
}

Use::Use(Module* owner, Span span, UseTreeEntry& root)
    : AstNode(owner), span_(std::move(span)), root_(&root) {}

Use::~Use() = default;

std::string Use::ToString() const {
  return absl::StrCat("use ", root_->ToString(), ";");
}

std::vector<AstNode*> Use::GetChildren(bool want_types) const {
  return {root_};
}

// -- class ColonRef

ColonRef::ColonRef(Module* owner, Span span, Subject subject, std::string attr,
                   bool in_parens)
    : Expr(owner, std::move(span), in_parens),
      subject_(subject),
      attr_(std::move(attr)) {}

ColonRef::~ColonRef() = default;

std::optional<ImportSubject> ColonRef::ResolveImportSubject() const {
  if (!std::holds_alternative<NameRef*>(subject_)) {
    return std::nullopt;
  }
  auto* name_ref = std::get<NameRef*>(subject_);
  AnyNameDef any_name_def = name_ref->name_def();
  if (!std::holds_alternative<const NameDef*>(any_name_def)) {
    return std::nullopt;
  }
  const auto* name_def = std::get<const NameDef*>(any_name_def);
  AstNode* definer = name_def->definer();

  if (auto* use_tree_entry = dynamic_cast<UseTreeEntry*>(definer)) {
    return use_tree_entry;
  }

  Import* import = dynamic_cast<Import*>(definer);
  if (import == nullptr) {
    return std::nullopt;
  }
  return import;
}

// -- class Param

Param::Param(Module* owner, NameDef* name_def, TypeAnnotation* type_annotation)
    : AstNode(owner),
      name_def_(name_def),
      type_annotation_(type_annotation),
      span_(name_def_->span().start(), type_annotation_->span().limit()) {}

Param::~Param() = default;

// -- class ChannelDecl

ChannelDecl::~ChannelDecl() = default;

std::string ChannelDecl::ToStringInternal() const {
  std::vector<std::string> dims;
  if (dims_.has_value()) {
    for (const Expr* dim : dims_.value()) {
      dims.push_back(absl::StrCat("[", dim->ToString(), "]"));
    }
  }

  std::string fifo_depth_str;
  if (fifo_depth().has_value()) {
    fifo_depth_str = absl::StrCat(", ", (*fifo_depth())->ToString());
  }
  std::string channel_attribute_str;
  if (channel_config().has_value()) {
    channel_attribute_str =
        absl::StrCat("\n#[channel(",
                     absl::StrJoin(channel_config()->GetDslxKwargs(), ", ",
                                   absl::PairFormatter("=")),
                     ")]\n");
  }
  return absl::StrFormat(
      "%schan<%s%s>%s(%s)", channel_attribute_str, type_->ToString(),
      fifo_depth_str, absl::StrJoin(dims, ""), channel_name_expr_.ToString());
}

TypeAnnotation::~TypeAnnotation() = default;

// -- class TypeRefTypeAnnotation

TypeRefTypeAnnotation::TypeRefTypeAnnotation(
    Module* owner, Span span, TypeRef* type_ref,
    std::vector<ExprOrType> parametrics,
    std::optional<const StructInstanceBase*> instantiator)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      type_ref_(type_ref),
      parametrics_(std::move(parametrics)),
      instantiator_(instantiator) {}

TypeRefTypeAnnotation::~TypeRefTypeAnnotation() = default;

std::vector<AstNode*> TypeRefTypeAnnotation::GetChildren(
    bool want_types) const {
  std::vector<AstNode*> results = {type_ref_};
  for (const ExprOrType& e : parametrics_) {
    if (std::holds_alternative<TypeAnnotation*>(e)) {
      if (want_types) {
        results.push_back(std::get<TypeAnnotation*>(e));
      }
    } else {
      results.push_back(std::get<Expr*>(e));
    }
  }
  return results;
}

std::string TypeRefTypeAnnotation::ToString() const {
  std::string parametric_str;
  if (!parametrics_.empty()) {
    std::vector<std::string> pieces;
    pieces.reserve(parametrics_.size());
    for (const ExprOrType& e : parametrics_) {
      pieces.push_back(ToAstNode(e)->ToString());
    }
    parametric_str = absl::StrCat("<", absl::StrJoin(pieces, ", "), ">");
  }
  return absl::StrCat(type_ref_->ToString(), parametric_str);
}

// -- class TypeVariableTypeAnnotation

TypeVariableTypeAnnotation::TypeVariableTypeAnnotation(
    Module* owner, const NameRef* type_variable, bool internal)
    : TypeAnnotation(owner, type_variable->span(), kAnnotationKind),
      type_variable_(type_variable),
      internal_(internal) {}

std::string TypeVariableTypeAnnotation::ToString() const {
  if (!internal_) {
    return type_variable_->ToString();
  }

  return absl::StrCat("TypeVariableTypeAnnotation: ",
                      type_variable_->ToString());
}

bool TypeVariableTypeAnnotation::IsGeneric() const {
  if (type_variable()->GetDefiner() == nullptr) {
    return false;
  }
  if (type_variable()->GetDefiner()->kind() != AstNodeKind::kTypeAnnotation) {
    return false;
  }
  return absl::down_cast<const TypeAnnotation*>(type_variable()->GetDefiner())
      ->IsAnnotation<GenericTypeAnnotation>();
}

// -- class MemberTypeAnnotation

MemberTypeAnnotation::MemberTypeAnnotation(Module* owner, Span span,
                                           const TypeAnnotation* struct_type,
                                           std::string_view member_name,
                                           bool use_wrapped_type_if_proc_state)
    : TypeAnnotation(owner, span, kAnnotationKind),
      struct_type_(struct_type),
      member_name_(member_name),
      use_wrapped_type_if_proc_state_(use_wrapped_type_if_proc_state) {}

std::string MemberTypeAnnotation::ToString() const {
  return absl::Substitute("MemberTypeAnnotation: $0.$1",
                          struct_type_->ToString(), member_name_);
}

// -- class ElementTypeAnnotation

ElementTypeAnnotation::ElementTypeAnnotation(
    Module* owner, const TypeAnnotation* container_type,
    std::optional<const Expr*> tuple_index, bool allow_bit_vector_destructuring)
    : TypeAnnotation(owner, container_type->span(), kAnnotationKind),
      container_type_(container_type),
      tuple_index_(tuple_index),
      allow_bit_vector_destructuring_(allow_bit_vector_destructuring) {
  CHECK(!(allow_bit_vector_destructuring_ && tuple_index_.has_value()));
}

std::string ElementTypeAnnotation::ToString() const {
  return absl::StrCat(
      "ElementTypeAnnotation: ",
      tuple_index_.has_value()
          ? absl::Substitute("$0.$1", container_type_->ToString(),
                             (*tuple_index_)->ToString())
          : container_type_->ToString());
}

// -- class SliceTypeAnnotation

SliceTypeAnnotation::SliceTypeAnnotation(
    Module* owner, Span span, TypeAnnotation* source_type,
    std::variant<Slice*, WidthSlice*> slice)
    : TypeAnnotation(owner, span, kAnnotationKind),
      source_type_(source_type),
      slice_(slice) {}

std::vector<AstNode*> SliceTypeAnnotation::GetChildren(bool want_types) const {
  return std::vector<AstNode*>{source_type_, ToAstNode(slice_)};
}

std::string SliceTypeAnnotation::ToString() const {
  return absl::Substitute("Slice ($0, $1)", source_type_->ToString(),
                          ToAstNode(slice_)->ToString());
}

// -- class FunctionTypeAnnotation

FunctionTypeAnnotation::FunctionTypeAnnotation(
    Module* owner, Span span, std::vector<const TypeAnnotation*> param_types,
    TypeAnnotation* return_type, bool explicit_return)
    : TypeAnnotation(owner, span, kAnnotationKind),
      param_types_(std::move(param_types)),
      return_type_(return_type) {}

std::string FunctionTypeAnnotation::ToString() const {
  std::vector<std::string> param_strings;
  param_strings.reserve(param_types_.size());
  for (const TypeAnnotation* param : param_types_) {
    param_strings.push_back(param->ToString());
  }
  std::string prefix = "";
  if (parent() != nullptr && parent()->kind() == AstNodeKind::kParam) {
    prefix = "fn";
  }
  std::string suffix = "";
  if (return_type_ != nullptr) {
    suffix = absl::StrCat(" -> ", return_type_->ToString());
  }
  return absl::Substitute("$0($1)$2", prefix,
                          absl::StrJoin(param_strings, ", "), suffix);
}

std::vector<AstNode*> FunctionTypeAnnotation::GetChildren(
    bool /*want_types*/) const {
  // Note that, like in other TypeAnnotation subclasses, type children are
  // returned regardless of the `want_types` flag.
  std::vector<AstNode*> result;
  uint64_t size = param_types_.size() + (return_type_ != nullptr ? 1 : 0);
  result.reserve(size);
  for (const TypeAnnotation* param : param_types_) {
    result.push_back(const_cast<TypeAnnotation*>(param));
  }
  if (return_type_ != nullptr) {
    result.push_back(return_type_);
  }
  return result;
}

// -- class ReturnTypeAnnotation

ReturnTypeAnnotation::ReturnTypeAnnotation(Module* owner,
                                           TypeAnnotation* function_type)
    : TypeAnnotation(owner, function_type->span(), kAnnotationKind),
      function_type_(function_type) {}

std::string ReturnTypeAnnotation::ToString() const {
  return absl::StrCat("Return type of: ", function_type_->ToString());
}

// -- class ParamTypeAnnotation

ParamTypeAnnotation::ParamTypeAnnotation(Module* owner,
                                         TypeAnnotation* function_type,
                                         int param_index)
    : TypeAnnotation(owner, function_type->span(), kAnnotationKind),
      function_type_(function_type),
      param_index_(param_index) {}

std::string ParamTypeAnnotation::ToString() const {
  return absl::Substitute("Param type $0 of: $1", param_index_,
                          function_type_->ToString());
}

// -- class ArrayTypeAnnotation

ArrayTypeAnnotation::ArrayTypeAnnotation(Module* owner, Span span,
                                         TypeAnnotation* element_type,
                                         Expr* dim, bool dim_is_min)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      element_type_(element_type),
      dim_(dim),
      dim_is_min_(dim_is_min) {}

ArrayTypeAnnotation::~ArrayTypeAnnotation() = default;

std::vector<AstNode*> ArrayTypeAnnotation::GetChildren(bool want_types) const {
  return {element_type_, dim_};
}

std::string ArrayTypeAnnotation::ToString() const {
  std::string dim_str = dim_->ToString();
  if (dim_->kind() == AstNodeKind::kNumber) {
    const Number* num_dim = absl::down_cast<const Number*>(dim_);
    if (num_dim->IsU32Type()) {
      dim_str = num_dim->ToStringNoType();
    }
  }
  return dim_is_min_
             ? absl::StrFormat("%s[>= %s]", element_type_->ToString(), dim_str)
             : absl::StrFormat("%s[%s]", element_type_->ToString(), dim_str);
}

// -- class SelfTypeAnnotation

SelfTypeAnnotation::SelfTypeAnnotation(Module* owner, Span span,
                                       bool explicit_type,
                                       TypeAnnotation* struct_ref)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      explicit_type_(explicit_type),
      struct_ref_(struct_ref) {}

SelfTypeAnnotation::~SelfTypeAnnotation() = default;

// -- class ConstConditionalTypeAnnotation

ConstConditionalTypeAnnotation::ConstConditionalTypeAnnotation(
    Module* owner, Span span, const Expr* test, TypeAnnotation* consequent_type,
    TypeAnnotation* alternate_type)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      test_(test),
      consequent_type_(consequent_type),
      alternate_type_(alternate_type) {}

// -- class BuiltinNameDef

BuiltinNameDef::~BuiltinNameDef() = default;

bool IsConstant(AstNode* node) {
  if (IsOneOf<Number, ColonRef>(node)) {
    return true;
  }
  if (IsOneOf<NameRef>(node)) {
    return false;
  }
  if (Cast* n = dynamic_cast<Cast*>(node)) {
    return IsConstant(n->expr());
  }
  if (StructInstance* n = dynamic_cast<StructInstance*>(node)) {
    for (const auto& [name, expr] : n->GetUnorderedMembers()) {
      if (!IsConstant(expr)) {
        return false;
      }
    }
    return true;
  }
  if (XlsTuple* n = dynamic_cast<XlsTuple*>(node)) {
    return std::all_of(n->members().begin(), n->members().end(), IsConstant);
  }
  if (Expr* e = dynamic_cast<Expr*>(node)) {
    auto children = e->GetChildren(/*want_types=*/false);
    return std::all_of(children.begin(), children.end(), IsConstant);
  }
  return false;
}

std::vector<AstNode*> MatchArm::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  results.reserve(patterns_.size());
  for (const PatternTree& pattern : patterns_) {
    results.push_back(ToAstNode(pattern));
  }
  results.push_back(expr_);
  return results;
}

// -- class Match

Match::Match(Module* owner, Span span, Expr* matched,
             std::vector<MatchArm*> arms, bool in_parens, bool is_const)
    : Expr(owner, std::move(span), in_parens),
      matched_(matched),
      arms_(std::move(arms)),
      is_const_(is_const) {}

Match::~Match() = default;

std::vector<AstNode*> Match::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {matched_};
  for (MatchArm* arm : arms_) {
    results.push_back(arm);
  }
  return results;
}

std::string Match::ToStringInternal() const {
  std::string result = absl::StrFormat(
      "%smatch %s {\n", IsConst() ? "const " : "", matched_->ToString());
  for (MatchArm* arm : arms_) {
    absl::StrAppend(&result, Indent(absl::StrCat(arm->ToString(), ",\n"),
                                    kRustSpacesPerIndent));
  }
  absl::StrAppend(&result, "}");
  return result;
}

// -- class Index

Index::~Index() = default;

std::string Index::ToStringInternal() const {
  std::string lhs = lhs_->ToString();
  if (WeakerThan(lhs_->GetPrecedence(), GetPrecedenceWithoutParens())) {
    Parenthesize(&lhs);
  }
  return absl::StrFormat("%s[%s]", lhs, ToAstNode(rhs_)->ToString());
}

// -- class WidthSlice

WidthSlice::~WidthSlice() = default;

std::string WidthSlice::ToString() const {
  return absl::StrFormat("%s+:%s", start_->ToString(), width_->ToString());
}

// -- class Slice

Slice::~Slice() = default;

std::vector<AstNode*> Slice::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  if (start_ != nullptr) {
    results.push_back(start_);
  }
  if (limit_ != nullptr) {
    results.push_back(limit_);
  }
  return results;
}

std::string Slice::ToString() const {
  if (start_ != nullptr && limit_ != nullptr) {
    return absl::StrFormat("%s:%s", start_->ToString(), limit_->ToString());
  }
  if (start_ != nullptr) {
    return absl::StrFormat("%s:", start_->ToString());
  }
  if (limit_ != nullptr) {
    return absl::StrFormat(":%s", limit_->ToString());
  }
  return ":";
}

// -- class EnumDef

EnumDef::EnumDef(Module* owner, Span span, NameDef* name_def,
                 TypeAnnotation* type_annotation,
                 std::vector<EnumMember> values, bool is_public)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      type_annotation_(type_annotation),
      values_(std::move(values)),
      is_public_(is_public) {}

EnumDef::~EnumDef() = default;

NameDef* EnumDef::GetNameDef(std::string_view target) {
  for (const EnumMember& member : values_) {
    if (member.name_def->identifier() == target) {
      return member.name_def;
    }
  }
  LOG(FATAL) << "EnumDef::GetNameDef; no member: " << target;
}

bool EnumDef::HasValue(std::string_view name) const {
  for (const auto& item : values_) {
    if (item.name_def->identifier() == name) {
      return true;
    }
  }
  return false;
}

absl::StatusOr<Expr*> EnumDef::GetValue(std::string_view name) const {
  for (const EnumMember& item : values_) {
    if (item.name_def->identifier() == name) {
      return item.value;
    }
  }
  return absl::NotFoundError(absl::StrFormat(
      "Enum %s has no value with name \"%s\"", identifier(), name));
}

std::string EnumDef::ToString() const {
  std::string type_str;
  std::string extern_attr = MakeExternTypeAttr(extern_type_name_);
  if (type_annotation_ != nullptr) {
    type_str = absl::StrCat(" : " + type_annotation_->ToString());
  }
  std::string result =
      absl::StrFormat("%s%senum %s%s {\n", extern_attr,
                      is_public_ ? "pub " : "", identifier(), type_str);

  auto value_to_string = [](Expr* value) -> std::string {
    if (Number* number = dynamic_cast<Number*>(value)) {
      return number->ToStringNoType();
    }
    return value->ToString();
  };

  for (const auto& item : values_) {
    absl::StrAppendFormat(&result, "%s%s = %s,\n", kRustOneIndent,
                          item.name_def->identifier(),
                          value_to_string(item.value));
  }
  absl::StrAppend(&result, "}");
  return result;
}

// -- class NamedFields

NamedFields::NamedFields(std::vector<StructMemberNode*> members)
    : members_(std::move(members)) {
  for (int64_t i = 0; i < members_.size(); ++i) {
    member_indices_.try_emplace(members_[i]->name(), i);
  }
}

void NamedFields::AddMember(StructMemberNode* member) {
  member_indices_.insert_or_assign(member->name(), members_.size());
  members_.push_back(member);
}

std::optional<int64_t> NamedFields::GetMemberIndex(
    std::string_view name) const {
  auto it = member_indices_.find(name);
  if (it == member_indices_.end()) {
    return std::nullopt;
  } else {
    return it->second;
  }
}

std::optional<StructMemberNode*> NamedFields::GetMemberByName(
    std::string_view name) const {
  if (std::optional<int64_t> index = GetMemberIndex(name)) {
    return members_[*index];
  } else {
    return std::nullopt;
  }
}

std::vector<std::string> NamedFields::GetMemberNames() const {
  std::vector<std::string> names;
  names.reserve(members_.size());
  for (const StructMemberNode* member : members_) {
    names.push_back(member->name());
  }
  return names;
}

// -- class SumVariant

SumVariant::SumVariant(Module* owner, Span span, NameDef* name_def,
                       Payload payload, std::optional<Expr*> discriminant,
                       std::optional<Span> payload_span,
                       std::optional<Span> discriminant_equals_span)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      payload_(std::move(payload)),
      discriminant_(discriminant),
      payload_span_(std::move(payload_span)),
      discriminant_equals_span_(std::move(discriminant_equals_span)) {
  if (is_tuple()) {
    CHECK_NE(tuple_payload(), nullptr);
  }
  CHECK(!discriminant_.has_value() || *discriminant_ != nullptr);
  CHECK(!discriminant_equals_span_.has_value() || discriminant_.has_value());
}

SumVariant::~SumVariant() = default;

SumVariant::PayloadShape SumVariant::payload_shape() const {
  if (is_unit()) {
    return PayloadShape::kUnit;
  } else if (is_tuple()) {
    return PayloadShape::kTuple;
  } else {
    return PayloadShape::kStruct;
  }
}

std::vector<AstNode*> SumVariant::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {name_def_};
  if (discriminant_.has_value()) {
    results.push_back(*discriminant_);
  }
  if (!want_types) {
    return results;
  }
  if (is_tuple()) {
    results.push_back(tuple_payload());
  } else if (is_struct()) {
    for (StructMemberNode* member : struct_members()) {
      results.push_back(member);
    }
  }
  return results;
}

std::string SumVariant::ToString() const {
  if (is_unit()) {
    return discriminant_.has_value()
               ? absl::StrCat(identifier(), " = ", (*discriminant_)->ToString())
               : identifier();
  }
  if (is_tuple()) {
    std::string result = absl::StrCat(
        identifier(), "(",
        absl::StrJoin(tuple_members(), ", ",
                      [](std::string* out, TypeAnnotation* member) {
                        absl::StrAppend(out, member->ToString());
                      }),
        ")");
    if (discriminant_.has_value()) {
      absl::StrAppend(&result, " = ", (*discriminant_)->ToString());
    }
    return result;
  }
  if (struct_members().empty()) {
    return discriminant_.has_value()
               ? absl::StrCat(identifier(),
                              " {} = ", (*discriminant_)->ToString())
               : absl::StrCat(identifier(), " {}");
  }
  std::string result = absl::StrCat(
      identifier(), " { ",
      absl::StrJoin(struct_members(), ", ",
                    [](std::string* out, StructMemberNode* member) {
                      absl::StrAppend(out, member->ToString());
                    }),
      " }");
  if (discriminant_.has_value()) {
    absl::StrAppend(&result, " = ", (*discriminant_)->ToString());
  }
  return result;
}

// -- class SumDef

SumDef::SumDef(Module* owner, Span span, NameDef* name_def,
               std::vector<ParametricBinding*> parametric_bindings,
               std::vector<SumVariant*> variants, bool is_public,
               TypeAnnotation* tag_type_annotation)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      tag_type_annotation_(tag_type_annotation),
      parametric_bindings_(std::move(parametric_bindings)),
      variants_(std::move(variants)),
      is_public_(is_public) {
  for (int64_t i = 0; i < variants_.size(); ++i) {
    variant_indices_.try_emplace(variants_[i]->identifier(), i);
  }
}

SumDef::~SumDef() = default;

std::vector<AstNode*> SumDef::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {name_def_};
  if (want_types && tag_type_annotation_ != nullptr) {
    results.push_back(tag_type_annotation_);
  }
  for (ParametricBinding* binding : parametric_bindings_) {
    results.push_back(binding);
  }
  for (SumVariant* variant : variants_) {
    results.push_back(variant);
  }
  return results;
}

bool SumDef::HasVariant(std::string_view target) const {
  return variant_indices_.contains(target);
}

std::optional<int64_t> SumDef::GetVariantIndex(std::string_view target) const {
  auto it = variant_indices_.find(target);
  if (it == variant_indices_.end()) {
    return std::nullopt;
  } else {
    return it->second;
  }
}

std::optional<SumVariant*> SumDef::GetVariant(std::string_view target) {
  if (std::optional<int64_t> index = GetVariantIndex(target);
      index.has_value()) {
    return variants_[*index];
  } else {
    return std::nullopt;
  }
}

std::optional<const SumVariant*> SumDef::GetVariant(
    std::string_view target) const {
  if (std::optional<int64_t> index = GetVariantIndex(target);
      index.has_value()) {
    return variants_[*index];
  } else {
    return std::nullopt;
  }
}

std::string SumDef::ToString() const {
  std::string parametric_str;
  if (!parametric_bindings_.empty()) {
    parametric_str = absl::StrCat(
        "<",
        absl::StrJoin(parametric_bindings_, ", ",
                      [](std::string* out, ParametricBinding* binding) {
                        absl::StrAppend(out, binding->ToString());
                      }),
        ">");
  }
  const std::string tag_type =
      tag_type_annotation_ == nullptr
          ? ""
          : absl::StrCat(" : ", tag_type_annotation_->ToString());
  std::string result = absl::StrFormat(
      "%s%senum %s%s%s {\n", MakeExternTypeAttr(extern_type_name_),
      is_public_ ? "pub " : "", identifier(), parametric_str, tag_type);
  for (const SumVariant* variant : variants_) {
    absl::StrAppendFormat(&result, "%s%s,\n", kRustOneIndent,
                          variant->ToString());
  }
  absl::StrAppend(&result, "}");
  return result;
}

// -- class Instantiation

Instantiation::Instantiation(Module* owner, Span span, Expr* callee,
                             std::vector<ExprOrType> explicit_parametrics,
                             bool in_parens)
    : Expr(owner, std::move(span), in_parens),
      callee_(callee),
      explicit_parametrics_(std::move(explicit_parametrics)) {}

Instantiation::~Instantiation() = default;

std::string Instantiation::FormatParametrics() const {
  if (explicit_parametrics_.empty()) {
    return "";
  }

  return absl::StrCat("<",
                      absl::StrJoin(explicit_parametrics_, ", ",
                                    [](std::string* out, ExprOrType e) {
                                      absl::StrAppend(out,
                                                      ToAstNode(e)->ToString());
                                    }),
                      ">");
}

// -- class FunctionRef

FunctionRef::FunctionRef(Module* owner, Span span, Expr* callee,
                         std::vector<ExprOrType> explicit_parametrics)
    : Instantiation(owner, std::move(span), callee,
                    std::move(explicit_parametrics)) {}

FunctionRef::~FunctionRef() = default;

std::vector<AstNode*> FunctionRef::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {callee()};
  for (const ExprOrType& eot : explicit_parametrics()) {
    results.push_back(ToAstNode(eot));
  }
  return results;
}

// -- class Invocation

Invocation::Invocation(Module* owner, Span span, Expr* callee,
                       std::vector<Expr*> args,
                       std::vector<ExprOrType> explicit_parametrics,
                       bool in_parens,
                       std::optional<const Invocation*> originating_invocation)
    : Instantiation(owner, std::move(span), callee,
                    std::move(explicit_parametrics), in_parens),
      args_(std::move(args)),
      originating_invocation_(originating_invocation) {}

Invocation::~Invocation() = default;

std::vector<AstNode*> Invocation::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {callee()};
  for (const ExprOrType& eot : explicit_parametrics()) {
    results.push_back(ToAstNode(eot));
  }
  for (Expr* arg : args_) {
    results.push_back(arg);
  }
  return results;
}

std::string Invocation::FormatArgs() const {
  return absl::StrJoin(args_, ", ", [](std::string* out, Expr* e) {
    absl::StrAppend(out, e->ToString());
  });
}

// -- class Spawn

Spawn::Spawn(Module* owner, Span span, Expr* callee, Invocation* config,
             Invocation* next, std::vector<ExprOrType> explicit_parametrics)
    : Instantiation(owner, std::move(span), callee,
                    std::move(explicit_parametrics)),
      config_(config),
      next_(next) {}

Spawn::~Spawn() = default;

std::vector<AstNode*> Spawn::GetChildren(bool want_types) const {
  return {config_, next_};
}

std::string Spawn::ToStringInternal() const {
  std::string param_str;
  if (!explicit_parametrics().empty()) {
    param_str = FormatParametrics();
  }

  std::string config_args = absl::StrJoin(
      config_->args(), ", ",
      [](std::string* out, Expr* e) { absl::StrAppend(out, e->ToString()); });

  return absl::StrFormat("spawn %s%s(%s)", callee()->ToString(), param_str,
                         config_args);
}

// -- class ConstAssert

ConstAssert::ConstAssert(Module* owner, Span span, Expr* arg)
    : AstNode(owner), span_(std::move(span)), arg_(arg) {}

ConstAssert::~ConstAssert() = default;

std::vector<AstNode*> ConstAssert::GetChildren(bool want_types) const {
  return std::vector<AstNode*>{arg()};
}

std::string ConstAssert::ToString() const {
  return absl::StrFormat("const_assert!(%s);", arg()->ToString());
}

// -- class ZeroMacro

ZeroMacro::ZeroMacro(Module* owner, Span span, ExprOrType type, bool in_parens)
    : Expr(owner, std::move(span), in_parens), type_(type) {}

ZeroMacro::~ZeroMacro() = default;

std::vector<AstNode*> ZeroMacro::GetChildren(bool want_types) const {
  if (want_types) {
    return {ToAstNode(type_)};
  }
  return {};
}

std::string ZeroMacro::ToStringInternal() const {
  return absl::StrFormat("zero!<%s>()", ToAstNode(type_)->ToString());
}

// -- class AllOnesMacro

AllOnesMacro::AllOnesMacro(Module* owner, Span span, ExprOrType type,
                           bool in_parens)
    : Expr(owner, std::move(span), in_parens), type_(type) {}

AllOnesMacro::~AllOnesMacro() = default;

std::vector<AstNode*> AllOnesMacro::GetChildren(bool want_types) const {
  if (want_types) {
    return {ToAstNode(type_)};
  }
  return {};
}

std::string AllOnesMacro::ToStringInternal() const {
  return absl::StrFormat("all_ones!<%s>()", ToAstNode(type_)->ToString());
}

// -- class FormatMacro

FormatMacro::FormatMacro(Module* owner, Span span, std::string macro,
                         std::vector<FormatStep> format,
                         std::vector<Expr*> args,
                         std::optional<Expr*> condition,
                         std::optional<Expr*> verbosity)
    : Expr(owner, std::move(span)),
      macro_(std::move(macro)),
      format_(std::move(format)),
      args_(std::move(args)),
      condition_(condition),
      verbosity_(std::move(verbosity)) {}

FormatMacro::~FormatMacro() = default;

std::vector<AstNode*> FormatMacro::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  results.reserve(args_.size());
  if (condition_.has_value()) {
    results.push_back(*condition_);
  }
  for (Expr* arg : args_) {
    results.push_back(arg);
  }
  if (verbosity_.has_value()) {
    results.push_back(*verbosity_);
  }
  return results;
}

std::string FormatMacro::ToStringInternal() const {
  std::string result = absl::StrCat(macro_, "(");
  if (condition_.has_value()) {
    absl::StrAppendFormat(&result, "%s, ", (*condition_)->ToString());
  }
  if (verbosity_.has_value()) {
    absl::StrAppendFormat(&result, "%s, ", (*verbosity_)->ToString());
  }
  absl::StrAppend(&result, "\"");
  for (const auto& step : format_) {
    if (std::holds_alternative<std::string>(step)) {
      absl::StrAppend(&result, std::get<std::string>(step));
    } else {
      absl::StrAppend(&result, std::string(FormatPreferenceToXlsSpecifier(
                                   std::get<FormatPreference>(step))));
    }
  }
  absl::StrAppend(&result, "\"");
  const std::string args = FormatArgs();
  if (!args.empty()) {
    absl::StrAppendFormat(&result, ", %s", args);
  }
  absl::StrAppend(&result, ")");
  return result;
}

std::string FormatMacro::FormatArgs() const {
  return absl::StrJoin(args_, ", ", [](std::string* out, Expr* e) {
    absl::StrAppend(out, e->ToString());
  });
}

// -- class StructMemberNode

std::optional<ChannelStrictness> StructMemberNode::GetChannelStrictness()
    const {
  std::optional<Attribute*> attr =
      GetAttribute(this, AttributeKind::kChannelStrictness);
  if (!attr.has_value()) {
    return std::nullopt;
  }
  absl::StatusOr<ChannelStrictness> strictness =
      ChannelStrictnessFromString((*attr)->GetSingleLiteralText());
  CHECK(strictness.ok());
  return *strictness;
}

std::optional<FlowControl> StructMemberNode::GetChannelFlowControl() const {
  std::optional<Attribute*> attr =
      GetAttribute(this, AttributeKind::kChannelFlowControl);
  if (!attr.has_value()) {
    return std::nullopt;
  }
  absl::StatusOr<FlowControl> flow_control =
      StringToFlowControl((*attr)->GetSingleLiteralText());
  CHECK(flow_control.ok());
  return *flow_control;
}

// -- class StructDefBase

StructDefBase::StructDefBase(
    Module* owner, Span span, NameDef* name_def,
    std::vector<ParametricBinding*> parametric_bindings,
    std::vector<StructMemberNode*> members, bool is_public)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      parametric_bindings_(std::move(parametric_bindings)),
      named_fields_(std::move(members)),
      public_(is_public) {}

StructDefBase::~StructDefBase() = default;

std::vector<AstNode*> StructDefBase::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {name_def_};
  for (auto* pb : parametric_bindings_) {
    results.push_back(pb);
  }
  if (want_types) {
    for (const auto* member : members()) {
      results.push_back(member->type());
    }
  }
  return results;
}

std::string StructDefBase::ToStringWithEntityKeywordAndAttribute(
    std::string_view keyword, std::string_view attribute) const {
  std::string parametric_str;
  if (!parametric_bindings_.empty()) {
    std::string guts =
        absl::StrJoin(parametric_bindings_, ", ",
                      [](std::string* out, ParametricBinding* binding) {
                        absl::StrAppend(out, binding->ToString());
                      });
    parametric_str = absl::StrFormat("<%s>", guts);
  }
  std::string result =
      absl::StrFormat("%s%s%s %s%s {\n", attribute, public_ ? "pub " : "",
                      keyword, identifier(), parametric_str);
  for (const auto* item : members()) {
    for (const auto& attr : item->attributes()) {
      absl::StrAppendFormat(&result, "%s%s\n", kRustOneIndent,
                            attr->ToString());
    }
    absl::StrAppendFormat(&result, "%s%s: %s,\n", kRustOneIndent, item->name(),
                          item->type()->ToString());
  }
  absl::StrAppend(&result, "}");
  return result;
}

std::optional<ConstantDef*> StructDefBase::GetImplConstant(
    std::string_view constant_name) const {
  if (!impl_.has_value()) {
    return std::nullopt;
  }
  return impl_.value()->GetConstant(constant_name);
}

std::optional<Function*> StructDefBase::GetImplFunction(
    std::string_view function_name) const {
  if (!impl_.has_value()) {
    return std::nullopt;
  }
  return (*impl_)->GetFunction(function_name);
}

// -- class StructDef

std::string StructDef::ToString() const {
  return ToStringWithEntityKeywordAndAttribute(
      "struct", MakeExternTypeAttr(extern_type_name_));
}

// -- class ProcDef

std::string ProcDef::ToString() const {
  return ToStringWithEntityKeywordAndAttribute(
      "proc",
      GetAttribute(this, AttributeKind::kTest).has_value() ? "#[test]\n" : "");
}

// -- class Impl

Impl::Impl(Module* owner, Span span, TypeAnnotation* struct_ref,
           const std::vector<ImplMember> members, bool is_public,
           std::optional<Expr*> trait_name, std::optional<Trait*> trait_ref)
    : AstNode(owner),
      span_(std::move(span)),
      struct_ref_(struct_ref),
      members_(members),
      public_(is_public),
      trait_name_(trait_name),
      trait_ref_(trait_ref) {}

Impl::~Impl() = default;

std::string Impl::ToString() const {
  std::string type_name = ToAstNode(struct_ref_)->ToString();
  std::string trait_string =
      trait_name_.has_value()
          ? absl::StrFormat("%s for ", (*trait_name_)->ToString())
          : "";
  std::string result = absl::StrFormat("%simpl %s%s {\n", public_ ? "pub " : "",
                                       trait_string, type_name);
  for (const auto& member : members_) {
    if (std::holds_alternative<Function*>(member)) {
      Function* func = std::get<Function*>(member);
      if (func->IsCompilerDerived()) {
        // Do not print compiler-derived functions.
        continue;
      }
    }
    absl::StrAppendFormat(
        &result, "%s\n",
        Indent(ToAstNode(member)->ToString(), kRustSpacesPerIndent));
  }
  absl::StrAppend(&result, "}");
  return result;
}

std::vector<AstNode*> Impl::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  results.reserve(members_.size());
  for (auto& member : members_) {
    results.push_back(ToAstNode(member));
  }
  return results;
}

template <typename T>
std::vector<T> Impl::GetMembersOfType() const {
  std::vector<T> results;
  for (const auto& member : members_) {
    if (std::holds_alternative<T>(member)) {
      results.push_back(std::get<T>(member));
    }
  }
  return results;
}

std::vector<ConstantDef*> Impl::GetConstants() const {
  return GetMembersOfType<ConstantDef*>();
}

std::vector<Function*> Impl::GetFunctions() const {
  return GetMembersOfType<Function*>();
}

std::vector<TypeAlias*> Impl::GetTypeAliases() const {
  return GetMembersOfType<TypeAlias*>();
}

static std::string ImplMemberIdentifier(const ImplMember member) {
  return absl::visit(
      Visitor{
          [](const ConstantDef* n) { return n->name_def()->identifier(); },
          [](const Function* n) { return n->name_def()->identifier(); },
          [](const TypeAlias* n) { return n->identifier(); },
          [](const VerbatimNode* n) { return std::string("Verbatim"); },
      },
      member);
}

std::optional<ImplMember> Impl::GetMember(std::string_view name) const {
  for (const auto& member : members_) {
    if (ImplMemberIdentifier(member) == name) {
      return member;
    }
  }
  return std::nullopt;
}

template <typename T>
std::optional<T> Impl::GetMemberOfType(std::string_view name) const {
  std::optional<ImplMember> result = GetMember(name);
  if (result.has_value() && std::holds_alternative<T>(*result)) {
    return std::get<T>(*result);
  }
  return std::nullopt;
}

std::optional<ConstantDef*> Impl::GetConstant(std::string_view name) const {
  return GetMemberOfType<ConstantDef*>(name);
}

std::optional<Function*> Impl::GetFunction(std::string_view name) const {
  return GetMemberOfType<Function*>(name);
}

// -- class Trait

Trait::Trait(Module* owner, Span span, NameDef* name_def,
             std::vector<TraitMember> members, bool is_public)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      members_(std::move(members)),
      public_(is_public) {}

Trait::~Trait() = default;

template <typename T>
std::vector<T> Trait::GetMembersOfType() const {
  std::vector<T> results;
  for (const TraitMember& member : members_) {
    if (std::holds_alternative<T>(member)) {
      results.push_back(std::get<T>(member));
    }
  }
  return results;
}

std::vector<Function*> Trait::GetFunctions() const {
  return GetMembersOfType<Function*>();
}

std::vector<ConstantDef*> Trait::GetConstants() const {
  return GetMembersOfType<ConstantDef*>();
}

std::optional<ConstantDef*> Trait::GetConstant(std::string_view name) const {
  return GetMemberOfType<ConstantDef*>(name);
}

template <typename T>
std::optional<T> Trait::GetMemberOfType(std::string_view name) const {
  std::optional<TraitMember> result = GetMember(name);
  if (result.has_value() && std::holds_alternative<T>(*result)) {
    return std::get<T>(*result);
  }
  return std::nullopt;
}

static std::string TraitMemberIdentifier(const TraitMember member) {
  return absl::visit(
      Visitor{
          [](const ConstantDef* n) { return n->name_def()->identifier(); },
          [](const Function* n) { return n->name_def()->identifier(); },
      },
      member);
}

std::optional<TraitMember> Trait::GetMember(std::string_view name) const {
  for (const auto& member : members_) {
    if (TraitMemberIdentifier(member) == name) {
      return member;
    }
  }
  return std::nullopt;
}

std::string Trait::ToString() const {
  std::string result =
      absl::Substitute("$0trait $1 {\n", public_ ? "pub " : "", identifier());
  for (const auto& member : members_) {
    absl::StrAppendFormat(
        &result, "%s\n",
        Indent(ToAstNode(member)->ToString(), kRustSpacesPerIndent));
  }
  absl::StrAppend(&result, "}");
  return result;
}

std::vector<AstNode*> Trait::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {name_def_};
  results.reserve(members_.size() + 1);
  for (auto& member : members_) {
    results.push_back(ToAstNode(member));
  }
  return results;
}

// -- class StructInstanceBase

StructInstanceBase::StructInstanceBase(
    Module* owner, Span span, TypeAnnotation* struct_ref,
    std::vector<std::pair<std::string, Expr*>> members, bool in_parens)
    : Expr(owner, std::move(span), in_parens),
      struct_ref_(struct_ref),
      members_(std::move(members)) {}

std::vector<std::pair<std::string, Expr*>>
StructInstanceBase::GetOrderedMembers(
    const StructDefBase* struct_or_proc_def) const {
  std::vector<std::pair<std::string, Expr*>> result;
  for (const std::string& name : struct_or_proc_def->GetMemberNames()) {
    absl::StatusOr<Expr*> expr = GetExpr(name);
    if (absl::IsNotFound(expr.status()) && !requires_all_members()) {
      continue;
    }
    result.push_back({name, *expr});
  }
  return result;
}

absl::StatusOr<Expr*> StructInstanceBase::GetExpr(std::string_view name) const {
  for (const auto& item : members_) {
    if (item.first == name) {
      return item.second;
    }
  }
  return absl::NotFoundError(
      absl::StrFormat("Name is not present in struct instance: \"%s\"", name));
}

absl::Status StructInstanceBase::AddMember(std::string name, Expr* expr) {
  for (const auto& [existing_name, _] : members_) {
    if (existing_name == name) {
      return absl::InvalidArgumentError(
          absl::Substitute("Duplicate member added: \"$0\"", name));
    }
  }
  members_.push_back({std::move(name), expr});
  expr->SetParentNonLexical(this);
  return absl::OkStatus();
}

// -- class StructInstance

StructInstance::~StructInstance() = default;

std::vector<AstNode*> StructInstance::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  absl::Span<const std::pair<std::string, Expr*>> members =
      GetUnorderedMembers();
  uint64_t size = members.size();
  if (want_types) {
    size++;
  }
  results.reserve(size);
  for (auto& [_, member] : members) {
    results.push_back(member);
  }
  if (want_types) {
    results.push_back(struct_ref());
  }
  return results;
}

std::string StructInstance::ToStringInternal() const {
  std::string type_name = ToAstNode(struct_ref())->ToString();

  if (GetUnorderedMembers().empty()) {
    return absl::StrFormat("%s { }", type_name);
  }

  std::string members_str = absl::StrJoin(
      GetUnorderedMembers(), ", ",
      [](std::string* out, const std::pair<std::string, Expr*>& member) {
        absl::StrAppendFormat(out, "%s: %s", member.first,
                              member.second->ToString());
      });
  return absl::StrFormat("%s { %s }", type_name, members_str);
}

// -- class SumInstance

SumInstance::SumInstance(
    Module* owner, Span span, ColonRef* constructor_ref,
    PayloadShape payload_shape, std::vector<Expr*> tuple_payload_args,
    std::vector<StructPayloadFieldArg> struct_payload_field_args,
    bool in_parens)
    : Expr(owner, std::move(span), in_parens),
      constructor_ref_(constructor_ref),
      payload_shape_(payload_shape),
      tuple_payload_args_(std::move(tuple_payload_args)),
      struct_payload_field_args_(std::move(struct_payload_field_args)) {
  if (payload_shape_ == PayloadShape::kUnit) {
    CHECK(tuple_payload_args_.empty());
    CHECK(struct_payload_field_args_.empty());
  } else if (payload_shape_ == PayloadShape::kTuple) {
    CHECK(struct_payload_field_args_.empty());
  } else {
    CHECK_EQ(payload_shape_, PayloadShape::kStruct);
    CHECK(tuple_payload_args_.empty());
  }
}

SumInstance::~SumInstance() = default;

std::vector<AstNode*> SumInstance::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {constructor_ref_};
  for (Expr* arg : tuple_payload_args_) {
    results.push_back(arg);
  }
  for (const auto& [_, arg] : struct_payload_field_args_) {
    results.push_back(arg);
  }
  return results;
}

std::string SumInstance::ToStringInternal() const {
  if (is_unit()) {
    return constructor_ref_->ToString();
  } else if (is_tuple()) {
    return absl::StrCat(constructor_ref_->ToString(), "(",
                        absl::StrJoin(tuple_payload_args_, ", ",
                                      [](std::string* out, Expr* arg) {
                                        absl::StrAppend(out, arg->ToString());
                                      }),
                        ")");
  } else if (struct_payload_field_args_.empty()) {
    return absl::StrCat(constructor_ref_->ToString(), " {}");
  } else {
    return absl::StrCat(
        constructor_ref_->ToString(), " { ",
        absl::StrJoin(struct_payload_field_args_, ", ",
                      [](std::string* out, const StructPayloadFieldArg& arg) {
                        absl::StrAppendFormat(out, "%s: %s", arg.first,
                                              arg.second->ToString());
                      }),
        " }");
  }
}

// -- class SplatStructInstance

SplatStructInstance::SplatStructInstance(
    Module* owner, Span span, TypeAnnotation* struct_ref,
    std::vector<std::pair<std::string, Expr*>> members, Expr* splatted,
    bool in_parens)
    : StructInstanceBase(owner, std::move(span), struct_ref, std::move(members),
                         in_parens),
      splatted_(splatted) {}

SplatStructInstance::~SplatStructInstance() = default;

std::vector<AstNode*> SplatStructInstance::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  absl::Span<const std::pair<std::string, Expr*>> members =
      GetUnorderedMembers();
  results.reserve(members.size() + 1);
  for (auto& item : members) {
    results.push_back(item.second);
  }
  results.push_back(splatted_);
  return results;
}

std::string SplatStructInstance::ToStringInternal() const {
  std::string type_name = ToAstNode(struct_ref())->ToString();

  std::string members_str = absl::StrJoin(
      GetUnorderedMembers(), ", ",
      [](std::string* out, const std::pair<std::string, Expr*>& member) {
        absl::StrAppendFormat(out, "%s: %s", member.first,
                              member.second->ToString());
      });
  return absl::StrFormat("%s { %s, ..%s }", type_name, members_str,
                         splatted_->ToString());
}

// -- class Unop

Unop::~Unop() = default;

std::string Unop::ToStringInternal() const {
  std::string operand = operand_->ToString();
  if (WeakerThan(operand_->GetPrecedence(), GetPrecedenceWithoutParens())) {
    Parenthesize(&operand);
  }
  return absl::StrFormat("%s%s", UnopKindFormat(unop_kind_), operand);
}

std::string UnopKindFormat(UnopKind k) {
  switch (k) {
    case UnopKind::kInvert:
      return "!";
    case UnopKind::kNegate:
      return "-";
  }
  return absl::StrFormat("<invalid UnopKind(%d)>", static_cast<int>(k));
}

// -- class Binop

Binop::~Binop() = default;

Precedence Binop::GetPrecedenceWithoutParens() const {
  switch (binop_kind_) {
    case BinopKind::kShl:
      return Precedence::kShift;
    case BinopKind::kShr:
      return Precedence::kShift;
    case BinopKind::kLogicalAnd:
      return Precedence::kLogicalAnd;
    case BinopKind::kLogicalOr:
      return Precedence::kLogicalOr;
    // bitwise
    case BinopKind::kXor:
      return Precedence::kBitwiseXor;
    case BinopKind::kOr:
      return Precedence::kBitwiseOr;
    case BinopKind::kAnd:
      return Precedence::kBitwiseAnd;
    // comparisons
    case BinopKind::kEq:
    case BinopKind::kNe:
    case BinopKind::kGe:
    case BinopKind::kGt:
    case BinopKind::kLt:
    case BinopKind::kLe:
      return Precedence::kComparison;
    // weak arithmetic
    case BinopKind::kAdd:
    case BinopKind::kSub:
      return Precedence::kWeakArithmetic;
    // strong arithmetic
    case BinopKind::kMul:
    case BinopKind::kDiv:
    case BinopKind::kMod:
      return Precedence::kStrongArithmetic;
    case BinopKind::kConcat:
      return Precedence::kConcat;
  }
  LOG(FATAL) << "Invalid binop kind: " << static_cast<int>(binop_kind_);
}

absl::StatusOr<BinopKind> BinopKindFromString(std::string_view s) {
#define HANDLE(__enum, __unused, __operator) \
  if (s == __operator) {                     \
    return BinopKind::__enum;                \
  }
  XLS_DSLX_BINOP_KIND_EACH(HANDLE)
#undef HANDLE
  return absl::InvalidArgumentError(
      absl::StrFormat("Invalid BinopKind string: \"%s\"", s));
}

Binop::Binop(Module* owner, Span span, BinopKind binop_kind, Expr* lhs,
             Expr* rhs, Span op_span, bool in_parens)
    : Expr(owner, std::move(span), in_parens),
      binop_kind_(binop_kind),
      op_span_(op_span),
      lhs_(lhs),
      rhs_(rhs) {}

std::string Binop::ToStringInternal() const {
  Precedence op_precedence = GetPrecedenceWithoutParens();
  std::string lhs = lhs_->ToString();
  {
    Precedence lhs_precedence = lhs_->GetPrecedence();
    VLOG(10) << "lhs_expr: `" << lhs << "` precedence: " << lhs_precedence
             << " op_precedence: " << op_precedence;
    if (WeakerThan(lhs_precedence, op_precedence)) {
      Parenthesize(&lhs);
    } else if (binop_kind_ == BinopKind::kLt &&
               lhs_->kind() == AstNodeKind::kCast && !lhs_->in_parens()) {
      // If there is an open angle bracket, and the LHS is suffixed with a type,
      // we parenthesize it to avoid ambiguity; e.g.
      //
      //    foo as bar < baz
      //           ^~~~~~~~^
      //
      // We don't know whether `bar<baz` is the start of a parametric type
      // instantiation, so we force conservative parenthesization:
      //
      //    (foo as bar) < baz
      Parenthesize(&lhs);
    }
  }

  std::string rhs = rhs_->ToString();
  {
    if (WeakerThan(rhs_->GetPrecedence(), op_precedence)) {
      Parenthesize(&rhs);
    }
  }
  return absl::StrFormat("%s %s %s", lhs, BinopKindFormat(binop_kind_), rhs);
}

// -- class StatementBlock

StatementBlock::StatementBlock(Module* owner, Span span,
                               std::vector<Statement*> statements,
                               bool trailing_semi, bool has_braces)
    : Expr(owner, std::move(span)),
      statements_(std::move(statements)),
      trailing_semi_(trailing_semi),
      has_braces_(has_braces) {
  if (statements_.empty()) {
    CHECK(trailing_semi) << "empty block but trailing_semi is false";
  }
}

StatementBlock::~StatementBlock() = default;

std::string StatementBlock::ToInlineString() const {
  // A formatting special case: if there are no statements (and implicitly a
  // trailing semi since an empty block gives unit type) we just give back
  // braces without any semicolon inside.
  if (statements_.empty()) {
    CHECK(trailing_semi_);
    return "{}";
  }

  std::string s = absl::StrCat(
      has_braces_ ? "{ " : "",
      absl::StrJoin(statements_, "; ", [](std::string* out, Statement* stmt) {
        absl::StrAppend(out, stmt->ToString());
      }));
  if (trailing_semi_) {
    absl::StrAppend(&s, ";");
  }
  if (has_braces_) {
    absl::StrAppend(&s, " }");
  }
  return s;
}

std::string StatementBlock::ToStringInternal() const {
  // A formatting special case: if there are no statements (and implicitly a
  // trailing semi since an empty block gives unit type) we just give back
  // braces without any semicolon inside.
  if (statements_.empty()) {
    CHECK(trailing_semi_);
    return "{}";
  }

  std::vector<std::string> stmts;
  for (size_t i = 0; i < statements_.size(); ++i) {
    Statement* stmt = statements_[i];
    if (std::holds_alternative<Expr*>(stmt->wrapped())) {
      if (i + 1 == statements_.size() && !trailing_semi_) {
        stmts.push_back(stmt->ToString());
      } else {
        stmts.push_back(stmt->ToString() + ";");
      }
    } else {
      stmts.push_back(stmt->ToString());
    }
  }
  return absl::StrFormat(
      "{\n%s\n}", Indent(absl::StrJoin(stmts, "\n"), kRustSpacesPerIndent));
}

// -- class ForLoopBase

ForLoopBase::ForLoopBase(Module* owner, Span span, PatternTree pattern,
                         TypeAnnotation* type_annotation, Expr* iterable,
                         StatementBlock* body, Expr* init, bool in_parens)
    : Expr(owner, span, in_parens),
      pattern_(pattern),
      type_annotation_(type_annotation),
      iterable_(iterable),
      body_(body),
      init_(init) {}

std::vector<AstNode*> ForLoopBase::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {ToAstNode(pattern_)};
  if (want_types && type_annotation_ != nullptr) {
    results.push_back(type_annotation_);
  }
  results.push_back(iterable_);
  results.push_back(body_);
  results.push_back(init_);
  return results;
}

std::string ForLoopBase::ToStringInternal() const {
  std::string type_str;
  if (type_annotation_ != nullptr) {
    type_str = absl::StrCat(": ", type_annotation_->ToString());
  }
  return absl::StrFormat(
      "%s %s%s in %s %s(%s)", keyword(), PatternToString(pattern_), type_str,
      iterable_->ToString(), body_->ToString(), init_->ToString());
}

// -- class Function

Function::Function(Module* owner, Span span, NameDef* name_def,
                   std::vector<ParametricBinding*> parametric_bindings,
                   std::vector<Param*> params, TypeAnnotation* return_type,
                   StatementBlock* body, FunctionTag tag, bool is_public,
                   bool is_stub)
    : AstNode(owner),
      span_(std::move(span)),
      name_def_(name_def),
      parametric_bindings_(std::move(parametric_bindings)),
      params_(std::move(params)),
      return_type_(return_type),
      body_(body),
      tag_(tag),
      is_public_(is_public),
      is_stub_(is_stub) {
  for (const ParametricBinding* pb : parametric_bindings_) {
    CHECK(parametric_keys_.insert(pb->identifier()).second)
        << "Duplicate parametric binding: " << pb->identifier();
  }
}

Function::~Function() = default;

absl::StatusOr<Param*> Function::GetParamByName(
    std::string_view param_name) const {
  auto i = std::find_if(params_.begin(), params_.end(), [=](Param* p) -> bool {
    return (p != nullptr) && (p->name_def()->identifier() == param_name);
  });

  if (i == params_.end()) {
    return absl::NotFoundError(absl::StrFormat(
        "Param '%s' not a parameter of function %s", param_name, ToString()));
  }

  return *i;
}

bool Function::IsMethod() const {
  if (params_.empty()) {
    return false;
  }
  const Param* first_arg = params_.at(0);
  return dynamic_cast<SelfTypeAnnotation*>(first_arg->type_annotation()) !=
         nullptr;
}

std::optional<const StructDefBase*> Function::GetTargetStruct() const {
  if (!impl().has_value()) {
    return std::nullopt;
  }
  const auto* struct_ref =
      absl::down_cast<const TypeRefTypeAnnotation*>((*impl())->struct_ref());
  return absl::ConvertVariantTo<StructDefBase*>(
      struct_ref->type_ref()->type_definition());
}

bool Function::IsMethodOnParametricStruct() const {
  std::optional<const StructDefBase*> target_struct = GetTargetStruct();
  return target_struct.has_value() && IsMethod() &&
         !(*target_struct)->parametric_bindings().empty();
}

bool Function::IsFunctionOnParametricStruct() const {
  std::optional<const StructDefBase*> target_struct = GetTargetStruct();
  return target_struct.has_value() && (*target_struct)->IsParametric();
}

std::vector<AstNode*> Function::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  results.push_back(name_def());
  if (tag_ == FunctionTag::kNormal) {
    // The parametric bindings of a proc are shared between the proc itself and
    // the two functions it contains. Thus, they should have a single owner, the
    // proc, and the other two functions "borrow" them.
    for (ParametricBinding* binding : parametric_bindings()) {
      results.push_back(binding);
    }
  }
  for (Param* p : params_) {
    results.push_back(p);
  }
  if (return_type_ != nullptr && want_types) {
    results.push_back(return_type_);
  }
  results.push_back(body());
  return results;
}

std::string Function::ToString() const {
  std::string parametric_str;
  if (!parametric_bindings().empty()) {
    parametric_str = absl::StrFormat(
        "<%s>",
        absl::StrJoin(
            parametric_bindings(), ", ",
            [](std::string* out, ParametricBinding* parametric_binding) {
              absl::StrAppend(out, parametric_binding->ToString());
            }));
  }
  std::string params_str =
      absl::StrJoin(params(), ", ", [](std::string* out, Param* param) {
        absl::StrAppend(out, param->ToString());
      });
  std::string return_type_str = " ";
  if (return_type_ != nullptr) {
    return_type_str = " -> " + return_type_->ToString() + (is_stub_ ? "" : " ");
  }
  std::string pub_str = is_public() && !is_stub_ ? "pub " : "";
  std::string annotation_str;

  if (is_test_utility()) {
    annotation_str = absl::StrFormat("#[%s]\n", kCfgTestAttr);
  } else if (extern_verilog_module_.has_value()) {
    annotation_str = absl::StrFormat("#[extern_verilog(\"%s\")]\n",
                                     extern_verilog_module_->code_template());
  }
  if (std::optional<const Attribute*> tabulate_attr =
          GetAttribute(this, AttributeKind::kTabulate);
      tabulate_attr.has_value()) {
    absl::StrAppend(&annotation_str, (*tabulate_attr)->ToString(), "\n");
  }
  return absl::StrFormat("%s%sfn %s%s(%s)%s%s", annotation_str, pub_str,
                         name_def_->ToString(), parametric_str, params_str,
                         return_type_str, is_stub_ ? ";" : body_->ToString());
}

std::string Function::ToUndecoratedString(std::string_view identifier) const {
  std::string params_str =
      absl::StrJoin(params(), ", ", [](std::string* out, Param* param) {
        absl::StrAppend(out, param->ToString());
      });
  return absl::StrFormat("%s(%s) %s", identifier, params_str,
                         body_->ToString());
}

absl::btree_set<std::string> Function::GetFreeParametricKeySet() const {
  std::vector<std::string> keys = GetFreeParametricKeys();
  return absl::btree_set<std::string>(keys.begin(), keys.end());
}

std::vector<std::string> Function::GetFreeParametricKeys() const {
  std::vector<std::string> results;
  for (ParametricBinding* b : parametric_bindings_) {
    if (!b->default_expr_or_type().has_value()) {
      results.push_back(b->name_def()->identifier());
    }
  }
  return results;
}

absl::flat_hash_set<const ParametricBinding*>
Function::LambdaReturnTypeParametrics() const {
  if (tag() != FunctionTag::kGeneratedFromLambda) {
    return {};
  }
  auto parametric_for_return = [&](const ParametricBinding* binding) {
    if (return_type()->IsAnnotation<TypeVariableTypeAnnotation>()) {
      const auto* tvta =
          return_type()->AsAnnotation<TypeVariableTypeAnnotation>();
      return tvta->type_variable()->identifier() ==
             binding->name_def()->identifier();
    }
    return false;
  };
  absl::flat_hash_set<const ParametricBinding*> return_parametrics = {};
  for (const ParametricBinding* binding : parametric_bindings()) {
    if (parametric_for_return(binding)) {
      return_parametrics.insert(binding);
    }
  }
  return return_parametrics;
}

// -- class TestFunction

TestFunction::~TestFunction() = default;

// -- class FuzzTestFunction

FuzzTestFunction::~FuzzTestFunction() = default;

std::string FuzzTestFunction::ToString() const {
  if (domains_.has_value()) {
    return absl::StrFormat("#[fuzz_test(domains=`%s`)]\n%s",
                           (*domains_)->ToString(), fn_.ToString());
  }
  return absl::StrFormat("#[fuzz_test]\n%s", fn_.ToString());
}

std::vector<AstNode*> FuzzTestFunction::GetChildren(bool want_types) const {
  if (domains_.has_value()) {
    return {*domains_, &fn_};
  }
  return {&fn_};
}

// -- class Lambda

Lambda::Lambda(Module* owner, Span span, Function* function, bool in_parens)
    : Expr(owner, std::move(span), in_parens), function_(function) {}

Lambda::~Lambda() = default;

std::string Lambda::ToStringInternal() const {
  std::string params_str =
      absl::StrJoin(params(), ", ", [](std::string* out, Param* param) {
        absl::StrAppend(out, param->ToString());
      });

  std::string return_str =
      ExplicitReturn() ? absl::StrCat(" -> ", return_type()->ToString()) : "";
  std::string body_str =
      body()->size() > 1 ? body()->ToString() : body()->ToInlineString();

  return absl::StrFormat("|%s|%s %s", params_str, return_str, body_str);
}

// -- class MatchArm

MatchArm::MatchArm(Module* owner, Span span, std::vector<PatternTree> patterns,
                   Expr* expr)
    : AstNode(owner),
      span_(std::move(span)),
      patterns_(std::move(patterns)),
      expr_(expr) {
  CHECK(!patterns_.empty());
}

MatchArm::~MatchArm() = default;

Span MatchArm::GetPatternSpan() const {
  return Span(xls::dslx::GetPatternSpan(patterns_[0]).start(),
              xls::dslx::GetPatternSpan(patterns_.back()).limit());
}

// -- class NameRef

NameRef::~NameRef() = default;

// -- class Range

Range::Range(Module* owner, Span span, Expr* start, bool inclusive_end,
             Expr* end, bool in_parens, bool pattern_semantics)
    : Expr(owner, std::move(span), in_parens),
      start_(start),
      end_(end),
      inclusive_end_(inclusive_end),
      pattern_semantics_(pattern_semantics) {}

Range::~Range() = default;

std::string Range::ToStringInternal() const {
  return absl::StrFormat("%s..%s%s", start_->ToString(),
                         inclusive_end_ ? "=" : "", end_->ToString());
}

// -- class Cast

Cast::~Cast() = default;

std::string Cast::ToStringInternal() const {
  std::string lhs = expr_->ToString();
  Precedence arg_precedence = expr_->GetPrecedence();
  if (WeakerThan(arg_precedence, Precedence::kAs)) {
    VLOG(10) << absl::StreamFormat("expr `%s` precedence: %s weaker than 'as'",
                                   lhs, PrecedenceToString(arg_precedence));
    Parenthesize(&lhs);
  }
  return absl::StrFormat("%s as %s", lhs, type_annotation_->ToString());
}

// -- class BuiltinTypeAnnotation

BuiltinTypeAnnotation::BuiltinTypeAnnotation(Module* owner, Span span,
                                             BuiltinType builtin_type,
                                             BuiltinNameDef* builtin_name_def)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      builtin_type_(builtin_type),
      builtin_name_def_(builtin_name_def) {}

BuiltinTypeAnnotation::~BuiltinTypeAnnotation() = default;

std::vector<AstNode*> BuiltinTypeAnnotation::GetChildren(
    bool want_types) const {
  return std::vector<AstNode*>{};
}

int64_t BuiltinTypeAnnotation::GetBitCount() const {
  return GetBuiltinTypeBitCount(builtin_type_);
}

absl::StatusOr<bool> BuiltinTypeAnnotation::GetSignedness() const {
  return GetBuiltinTypeSignedness(builtin_type_);
}

// -- class ChannelTypeAnnotation

ChannelTypeAnnotation::ChannelTypeAnnotation(
    Module* owner, Span span, ChannelDirection direction,
    TypeAnnotation* payload, std::optional<std::vector<Expr*>> dims)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      direction_(direction),
      payload_(payload),
      dims_(std::move(dims)) {}

ChannelTypeAnnotation::~ChannelTypeAnnotation() = default;

std::string ChannelTypeAnnotation::ToString() const {
  std::vector<std::string> dims;
  if (dims_.has_value()) {
    for (const Expr* dim : dims_.value()) {
      std::string dim_str = dim->ToString();
      if (dim->kind() == AstNodeKind::kNumber) {
        const Number* num_dim = absl::down_cast<const Number*>(dim);
        if (num_dim->IsU32Type()) {
          dim_str = num_dim->ToStringNoType();
        }
      }
      dims.push_back(absl::StrCat("[", dim_str, "]"));
    }
  }
  return absl::StrFormat("chan<%s>%s %s", payload_->ToString(),
                         absl::StrJoin(dims, ""),
                         direction_ == ChannelDirection::kIn ? "in" : "out");
}

// -- class ConstMatchTypeAnnotation

ConstMatchTypeAnnotation::ConstMatchTypeAnnotation(
    Module* owner, Span span, std::vector<TypeAnnotation*> members)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      members_(members) {}

std::string ConstMatchTypeAnnotation::ToString() const {
  std::string arms_types =
      absl::StrJoin(members_, " / ", [](std::string* out, TypeAnnotation* t) {
        absl::StrAppend(out, t->ToString());
      });
  return absl::StrFormat("ConstMatchTypeAnnotation: %s", arms_types);
}

// -- class TupleTypeAnnotation

TupleTypeAnnotation::TupleTypeAnnotation(Module* owner, Span span,
                                         std::vector<TypeAnnotation*> members)
    : TypeAnnotation(owner, std::move(span), kAnnotationKind),
      members_(std::move(members)) {}

TupleTypeAnnotation::~TupleTypeAnnotation() = default;

std::string TupleTypeAnnotation::ToString() const {
  std::string guts =
      absl::StrJoin(members_, ", ", [](std::string* out, TypeAnnotation* t) {
        absl::StrAppend(out, t->ToString());
      });
  return absl::StrFormat("(%s%s)", guts, members_.size() == 1 ? "," : "");
}

bool TupleTypeAnnotation::HasMultipleAny() const {
  return absl::c_any_of(members_, [](const TypeAnnotation* annotation) {
    const auto* any = dynamic_cast<const AnyTypeAnnotation*>(annotation);
    return any != nullptr && any->multiple();
  });
}

// -- class Statement

/* static */ absl::StatusOr<Statement::Wrapped> Statement::NodeToWrapped(
    AstNode* n) {
  if (auto* e = dynamic_cast<Expr*>(n)) {
    return e;
  }
  if (auto* t = dynamic_cast<TypeAlias*>(n)) {
    return t;
  }
  if (auto* l = dynamic_cast<Let*>(n)) {
    return l;
  }
  if (auto* d = dynamic_cast<ConstAssert*>(n)) {
    return d;
  }
  if (auto* v = dynamic_cast<VerbatimNode*>(n)) {
    return v;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "AST node could not be wrapped in a statement: ", n->GetNodeTypeName()));
}

Statement::Statement(Module* owner, Statement::Wrapped wrapped)
    : AstNode(owner), wrapped_(wrapped) {
  CHECK_NE(ToAstNode(wrapped_), this);
}

std::optional<Span> Statement::GetSpan() const {
  AstNode* wrapped = ToAstNode(wrapped_);
  CHECK_NE(wrapped, nullptr);
  CHECK_NE(wrapped, this);
  return wrapped->GetSpan();
}

// -- class WildcardPattern

WildcardPattern::~WildcardPattern() = default;

// -- class RestOfTuple

RestOfTuple::~RestOfTuple() = default;

// -- class VerbatimNode

VerbatimNode::~VerbatimNode() = default;

// -- class QuickCheck

std::string QuickCheckTestCases::ToString() const {
  switch (tag()) {
    case QuickCheckTestCasesTag::kExhaustive:
      return "exhaustive";
    case QuickCheckTestCasesTag::kCounted:
      if (count().has_value()) {
        return absl::StrFormat("test_count=%d", count().value());
      }
      return absl::StrFormat("test_count=default=%d", kDefaultTestCount);
  }
}

QuickCheck::QuickCheck(Module* owner, Span span, Function* fn,
                       QuickCheckTestCases test_cases)
    : AstNode(owner),
      span_(std::move(span)),
      fn_(fn),
      test_cases_(test_cases) {}

QuickCheck::~QuickCheck() = default;

std::string QuickCheck::ToString() const {
  std::string spec_str;
  switch (test_cases_.tag()) {
    case QuickCheckTestCasesTag::kExhaustive:
      spec_str = "(exhaustive)";
      break;
    case QuickCheckTestCasesTag::kCounted:
      if (test_cases_.count().has_value()) {
        spec_str = absl::StrFormat("(test_count=%d)", *test_cases_.count());
      }
      break;
  }
  return absl::StrFormat("#[quickcheck%s]\n%s", spec_str, fn_->ToString());
}

// -- class TupleIndex

TupleIndex::~TupleIndex() = default;

TupleIndex::TupleIndex(Module* owner, Span span, Expr* lhs, Number* index,
                       bool in_parens)
    : Expr(owner, std::move(span), in_parens), lhs_(lhs), index_(index) {}

absl::Status TupleIndex::Accept(AstNodeVisitor* v) const {
  return v->HandleTupleIndex(this);
}

absl::Status TupleIndex::AcceptExpr(ExprVisitor* v) const {
  return v->HandleTupleIndex(this);
}

std::string TupleIndex::ToStringInternal() const {
  return absl::StrCat(lhs_->ToString(), ".", index_->ToString());
}

std::vector<AstNode*> TupleIndex::GetChildren(bool want_types) const {
  return {lhs_, index_};
}

// -- class XlsTuple

XlsTuple::~XlsTuple() = default;

std::string XlsTuple::ToStringInternal() const {
  std::string result = "(";
  for (int64_t i = 0; i < members_.size(); ++i) {
    absl::StrAppend(&result, members_[i]->ToString());
    if (i != members_.size() - 1) {
      absl::StrAppend(&result, ", ");
    }
  }
  if (members_.size() == 1 || has_trailing_comma()) {
    // Singleton tuple requires a trailing comma to avoid being parsed as a
    // parenthesized expression.
    absl::StrAppend(&result, ",");
  }
  absl::StrAppend(&result, ")");
  return result;
}

// -- class SumVariantPayloadPattern

SumVariantPayloadPattern::SumVariantPayloadPattern(Module* owner, Span span,
                                                   ColonRef* constructor_ref,
                                                   PatternTree payload)
    : AstNode(owner),
      span_(std::move(span)),
      constructor_ref_(constructor_ref),
      payload_(std::move(payload)) {
  CHECK(std::holds_alternative<TuplePattern*>(payload_) ||
        std::holds_alternative<StructPattern*>(payload_));
}

SumVariantPayloadPattern::~SumVariantPayloadPattern() = default;

std::vector<AstNode*> SumVariantPayloadPattern::GetChildren(
    bool want_types) const {
  return {constructor_ref_, ToAstNode(payload_)};
}

std::string SumVariantPayloadPattern::ToString() const {
  return absl::StrCat(
      constructor_ref_->ToString(),
      std::holds_alternative<StructPattern*>(payload_) ? " " : "",
      PatternToString(payload_));
}

// -- class TuplePattern

TuplePattern::~TuplePattern() = default;

std::vector<AstNode*> TuplePattern::GetChildren(bool want_types) const {
  std::vector<AstNode*> result;
  result.reserve(members_.size());
  for (const PatternTree& member : members_) {
    result.push_back(ToAstNode(member));
  }
  return result;
}

std::string TuplePattern::ToString() const {
  std::string guts = absl::StrJoin(
      members_, ", ", [](std::string* out, const PatternTree& member) {
        absl::StrAppend(out, PatternToString(member));
      });
  return absl::StrFormat("(%s)", guts);
}

// -- class StructPattern

StructPattern::~StructPattern() = default;

std::vector<AstNode*> StructPattern::GetChildren(bool want_types) const {
  std::vector<AstNode*> result;
  result.reserve(fields_.size());
  for (const auto& [name, pattern] : fields_) {
    result.push_back(ToAstNode(pattern));
  }
  return result;
}

std::string StructPattern::ToString() const {
  if (fields_.empty()) {
    return "{}";
  }
  return absl::StrCat("{ ",
                      absl::StrJoin(fields_, ", ",
                                    [](std::string* out, const Field& field) {
                                      absl::StrAppendFormat(
                                          out, "%s: %s", field.first,
                                          PatternToString(field.second));
                                    }),
                      " }");
}

namespace {

PatternLeaf PatternTreeToLeaf(const PatternTree& pattern) {
  return absl::visit(
      Visitor{[](NameDef* node) -> PatternLeaf { return node; },
              [](NameRef* node) -> PatternLeaf { return node; },
              [](WildcardPattern* node) -> PatternLeaf { return node; },
              [](Number* node) -> PatternLeaf { return node; },
              [](ColonRef* node) -> PatternLeaf { return node; },
              [](Range* node) -> PatternLeaf { return node; },
              [](RestOfTuple* node) -> PatternLeaf { return node; },
              [](TuplePattern* /*node*/) -> PatternLeaf {
                LOG(FATAL) << "Tuple pattern is not a pattern leaf";
                return static_cast<NameDef*>(nullptr);
              },
              [](StructPattern* /*node*/) -> PatternLeaf {
                LOG(FATAL) << "Struct pattern is not a pattern leaf";
                return static_cast<NameDef*>(nullptr);
              },
              [](SumVariantPayloadPattern* /*node*/) -> PatternLeaf {
                LOG(FATAL) << "Constructor pattern is not a pattern leaf";
                return static_cast<NameDef*>(nullptr);
              }},
      pattern);
}

ConstPatternLeaf PatternTreeToLeaf(const ConstPatternTree& pattern) {
  return absl::visit(
      Visitor{
          [](const NameDef* node) -> ConstPatternLeaf { return node; },
          [](const NameRef* node) -> ConstPatternLeaf { return node; },
          [](const WildcardPattern* node) -> ConstPatternLeaf { return node; },
          [](const Number* node) -> ConstPatternLeaf { return node; },
          [](const ColonRef* node) -> ConstPatternLeaf { return node; },
          [](const Range* node) -> ConstPatternLeaf { return node; },
          [](const RestOfTuple* node) -> ConstPatternLeaf { return node; },
          [](const TuplePattern* /*node*/) -> ConstPatternLeaf {
            LOG(FATAL) << "Tuple pattern is not a pattern leaf";
            return static_cast<const NameDef*>(nullptr);
          },
          [](const StructPattern* /*node*/) -> ConstPatternLeaf {
            LOG(FATAL) << "Struct pattern is not a pattern leaf";
            return static_cast<const NameDef*>(nullptr);
          },
          [](const SumVariantPayloadPattern* /*node*/) -> ConstPatternLeaf {
            LOG(FATAL) << "Constructor pattern is not a pattern leaf";
            return static_cast<const NameDef*>(nullptr);
          }},
      pattern);
}

}  // namespace

AstNode* ToAstNode(const PatternTree& pattern) {
  return absl::visit([](auto* node) -> AstNode* { return node; }, pattern);
}

const AstNode* ToAstNode(const ConstPatternTree& pattern) {
  return absl::visit([](const auto* node) -> const AstNode* { return node; },
                     pattern);
}

ConstPatternTree ToConstPatternTree(const PatternTree& pattern) {
  return absl::visit([](auto* node) -> ConstPatternTree { return node; },
                     pattern);
}

const Span& GetPatternSpan(const PatternTree& pattern) {
  return absl::visit([](auto* node) -> const Span& { return node->span(); },
                     pattern);
}

const Span& GetPatternSpan(const ConstPatternTree& pattern) {
  return absl::visit(
      [](const auto* node) -> const Span& { return node->span(); }, pattern);
}

std::string PatternToString(const PatternTree& pattern) {
  return ToAstNode(pattern)->ToString();
}

std::string PatternToString(const ConstPatternTree& pattern) {
  return ToAstNode(pattern)->ToString();
}

std::vector<PatternLeaf> FlattenPattern(const PatternTree& pattern) {
  std::vector<PatternLeaf> result;
  if (const auto* tuple = std::get_if<TuplePattern*>(&pattern)) {
    for (const PatternTree& member : (*tuple)->members()) {
      std::vector<PatternLeaf> member_leaves = FlattenPattern(member);
      result.insert(result.end(), member_leaves.begin(), member_leaves.end());
    }
  } else if (const auto* fields = std::get_if<StructPattern*>(&pattern)) {
    for (const auto& [name, member] : (*fields)->fields()) {
      std::vector<PatternLeaf> member_leaves = FlattenPattern(member);
      result.insert(result.end(), member_leaves.begin(), member_leaves.end());
    }
  } else if (const auto* constructor =
                 std::get_if<SumVariantPayloadPattern*>(&pattern)) {
    result.push_back((*constructor)->constructor_ref());
    std::vector<PatternLeaf> payload_leaves =
        FlattenPattern((*constructor)->payload());
    result.insert(result.end(), payload_leaves.begin(), payload_leaves.end());
  } else {
    result.push_back(PatternTreeToLeaf(pattern));
  }
  return result;
}

std::vector<ConstPatternLeaf> FlattenPattern(const ConstPatternTree& pattern) {
  std::vector<ConstPatternLeaf> result;
  if (const auto* tuple = std::get_if<const TuplePattern*>(&pattern)) {
    for (const PatternTree& member : (*tuple)->members()) {
      std::vector<ConstPatternLeaf> member_leaves =
          FlattenPattern(ToConstPatternTree(member));
      result.insert(result.end(), member_leaves.begin(), member_leaves.end());
    }
  } else if (const auto* fields = std::get_if<const StructPattern*>(&pattern)) {
    for (const auto& [name, member] : (*fields)->fields()) {
      std::vector<ConstPatternLeaf> member_leaves =
          FlattenPattern(ToConstPatternTree(member));
      result.insert(result.end(), member_leaves.begin(), member_leaves.end());
    }
  } else if (const auto* constructor =
                 std::get_if<const SumVariantPayloadPattern*>(&pattern)) {
    result.push_back((*constructor)->constructor_ref());
    std::vector<ConstPatternLeaf> payload_leaves =
        FlattenPattern(ToConstPatternTree((*constructor)->payload()));
    result.insert(result.end(), payload_leaves.begin(), payload_leaves.end());
  } else {
    result.push_back(PatternTreeToLeaf(pattern));
  }
  return result;
}

std::vector<PatternTree> FlattenPattern1(const PatternTree& pattern) {
  if (!std::holds_alternative<TuplePattern*>(pattern)) {
    return {pattern};
  }
  return std::get<TuplePattern*>(pattern)->members();
}

std::vector<ConstPatternTree> FlattenPattern1(const ConstPatternTree& pattern) {
  if (!std::holds_alternative<const TuplePattern*>(pattern)) {
    return {pattern};
  }
  std::vector<ConstPatternTree> result;
  for (const PatternTree& member :
       std::get<const TuplePattern*>(pattern)->members()) {
    result.push_back(ToConstPatternTree(member));
  }
  return result;
}

std::vector<NameDef*> GetPatternNameDefs(const PatternTree& pattern) {
  std::vector<NameDef*> result;
  for (const PatternLeaf& leaf : FlattenPattern(pattern)) {
    if (std::holds_alternative<NameDef*>(leaf)) {
      result.push_back(std::get<NameDef*>(leaf));
    }
  }
  return result;
}

std::vector<const NameDef*> GetPatternNameDefs(
    const ConstPatternTree& pattern) {
  std::vector<const NameDef*> result;
  for (const ConstPatternLeaf& leaf : FlattenPattern(pattern)) {
    if (std::holds_alternative<const NameDef*>(leaf)) {
      result.push_back(std::get<const NameDef*>(leaf));
    }
  }
  return result;
}

bool IsIrrefutablePattern(const PatternTree& pattern) {
  std::vector<PatternLeaf> leaves = FlattenPattern(pattern);
  return std::all_of(leaves.begin(), leaves.end(), [](PatternLeaf leaf) {
    return std::holds_alternative<NameDef*>(leaf) ||
           std::holds_alternative<WildcardPattern*>(leaf) ||
           std::holds_alternative<RestOfTuple*>(leaf);
  });
}

bool IsIrrefutablePattern(const ConstPatternTree& pattern) {
  std::vector<ConstPatternLeaf> leaves = FlattenPattern(pattern);
  return std::all_of(leaves.begin(), leaves.end(), [](ConstPatternLeaf leaf) {
    return std::holds_alternative<const NameDef*>(leaf) ||
           std::holds_alternative<const WildcardPattern*>(leaf) ||
           std::holds_alternative<const RestOfTuple*>(leaf);
  });
}

bool IsWildcardLeaf(const PatternTree& pattern) {
  return std::holds_alternative<WildcardPattern*>(pattern);
}

bool IsWildcardLeaf(const ConstPatternTree& pattern) {
  return std::holds_alternative<const WildcardPattern*>(pattern);
}

bool IsRestOfTupleLeaf(const PatternTree& pattern) {
  return std::holds_alternative<RestOfTuple*>(pattern);
}

bool IsRestOfTupleLeaf(const ConstPatternTree& pattern) {
  return std::holds_alternative<const RestOfTuple*>(pattern);
}

absl::Status DoPatternPreorder(
    const PatternTree& pattern,
    const std::function<absl::Status(const PatternTree&, int64_t, int64_t)>& f,
    int64_t level) {
  if (!std::holds_alternative<TuplePattern*>(pattern)) {
    return absl::OkStatus();
  }
  const std::vector<PatternTree>& members =
      std::get<TuplePattern*>(pattern)->members();
  for (int64_t i = 0; i < members.size(); ++i) {
    XLS_RETURN_IF_ERROR(f(members[i], level, i));
    XLS_RETURN_IF_ERROR(DoPatternPreorder(members[i], f, level + 1));
  }
  return absl::OkStatus();
}

absl::Status DoPatternPreorder(
    const ConstPatternTree& pattern,
    const std::function<absl::Status(const ConstPatternTree&, int64_t,
                                     int64_t)>& f,
    int64_t level) {
  if (!std::holds_alternative<const TuplePattern*>(pattern)) {
    return absl::OkStatus();
  }
  const std::vector<PatternTree>& members =
      std::get<const TuplePattern*>(pattern)->members();
  for (int64_t i = 0; i < members.size(); ++i) {
    ConstPatternTree member = ToConstPatternTree(members[i]);
    XLS_RETURN_IF_ERROR(f(member, level, i));
    XLS_RETURN_IF_ERROR(DoPatternPreorder(member, f, level + 1));
  }
  return absl::OkStatus();
}

// -- class Let

Let::Let(Module* owner, Span span, PatternTree pattern,
         TypeAnnotation* type_annotation, Expr* rhs, bool is_const)
    : AstNode(owner),
      span_(std::move(span)),
      pattern_(pattern),
      type_annotation_(type_annotation),
      rhs_(rhs),
      is_const_(is_const) {}

Let::~Let() = default;

std::vector<AstNode*> Let::GetChildren(bool want_types) const {
  std::vector<AstNode*> results = {ToAstNode(pattern_)};
  if (type_annotation_ != nullptr && want_types) {
    results.push_back(type_annotation_);
  }
  results.push_back(rhs_);
  return results;
}

std::string Let::ToString() const {
  const std::string rhs_str = rhs_->ToString();
  const bool rhs_starts_with_newline =
      !rhs_str.empty() && rhs_str.front() == '\n';
  const std::string type_str = type_annotation_ == nullptr
                                   ? std::string()
                                   : ": " + type_annotation_->ToString();
  const std::string eq_and_rhs = rhs_starts_with_newline
                                     ? absl::StrCat(" =", rhs_str)
                                     : absl::StrCat(" = ", rhs_str);
  return absl::StrFormat("%s %s%s%s;", is_const_ ? "const" : "let",
                         PatternToString(pattern_), type_str, eq_and_rhs);
}

// -- class Expr

Expr::~Expr() = default;

std::string Expr::ToString() const {
  std::string s = ToStringInternal();
  if (in_parens()) {
    Parenthesize(&s);
  }
  return s;
}

// -- class String

String::~String() = default;

std::string String::ToStringInternal() const {
  return absl::StrCat("\"", Escape(text_), "\"");
}

// -- class Number

static Span MakeNumberSpan(Span expr_span,
                           const TypeAnnotation* type_annotation) {
  if (type_annotation == nullptr) {
    return expr_span;
  }
  return Span(type_annotation->span().start(), expr_span.limit());
}

Number::Number(Module* owner, Span span, std::string text,
               NumberKind number_kind, TypeAnnotation* type_annotation,
               bool in_parens, bool leave_span_intact)
    : Expr(owner,
           leave_span_intact ? span
                             : MakeNumberSpan(std::move(span), type_annotation),
           in_parens),
      text_(std::move(text)),
      number_kind_(number_kind),
      type_annotation_(type_annotation) {}

Number::~Number() = default;

void Number::SetTypeAnnotation(TypeAnnotation* type_annotation,
                               bool update_span) {
  type_annotation_ = type_annotation;
  if (update_span) {
    UpdateSpan(MakeNumberSpan(span(), type_annotation));
  }
}

std::vector<AstNode*> Number::GetChildren(bool want_types) const {
  if (type_annotation_ == nullptr) {
    return {};
  }
  return {type_annotation_};
}

std::string Number::ToStringInternal() const {
  std::string formatted_text = text_;
  if (number_kind_ == NumberKind::kCharacter) {
    if (text_[0] == '\'' || text_[0] == '\\') {
      formatted_text = absl::StrCat(R"(\)", formatted_text);
    }
    formatted_text = absl::StrCat("'", formatted_text, "'");
  }
  if (type_annotation_ != nullptr) {
    return absl::StrFormat("%s:%s", type_annotation_->ToString(),
                           formatted_text);
  }
  return formatted_text;
}

std::string Number::ToStringNoType() const { return text_; }

absl::StatusOr<bool> Number::FitsInType(int64_t bit_count,
                                        bool is_signed) const {
  XLS_RET_CHECK_GE(bit_count, 0);
  switch (number_kind_) {
    case NumberKind::kBool:
      return bit_count >= 1;
    case NumberKind::kCharacter:
      return bit_count >= CHAR_BIT;
    case NumberKind::kOther: {
      XLS_ASSIGN_OR_RETURN((auto [sign, bits]), GetSignAndMagnitude(text_));
      if (is_signed && bits.msb() && sign == Sign::kPositive) {
        return bit_count > bits.bit_count();
      }
      return bit_count >= bits.bit_count();
    }
  }
  return absl::InternalError(
      absl::StrFormat("Unreachable; invalid number kind: %d", number_kind_));
}

absl::StatusOr<Bits> Number::GetBits(int64_t bit_count,
                                     const FileTable& file_table) const {
  XLS_RET_CHECK_GE(bit_count, 0);
  switch (number_kind_) {
    case NumberKind::kBool: {
      Bits result(bit_count);
      return result.UpdateWithSet(0, text_ == "true");
    }
    case NumberKind::kCharacter: {
      XLS_RET_CHECK_EQ(text_.size(), 1);
      Bits result = Bits::FromBytes(/*bytes=*/{static_cast<uint8_t>(text_[0])},
                                    /*bit_count=*/CHAR_BIT);
      return bits_ops::ZeroExtend(result, bit_count);
    }
    case NumberKind::kOther: {
      XLS_ASSIGN_OR_RETURN((auto [sign, bits]), GetSignAndMagnitude(text_));
      XLS_RET_CHECK_GE(bits.bit_count(), 0);
      XLS_RET_CHECK(bit_count >= bits.bit_count()) << absl::StreamFormat(
          "Internal error: %s Cannot fit number value %s in %d bits; %d "
          "required: `%s`",
          span().ToString(file_table), text_, bit_count, bits.bit_count(),
          ToString());
      bits = bits_ops::ZeroExtend(bits, bit_count);
      if (sign == Sign::kNegative) {
        bits = bits_ops::Negate(bits);
      }
      return bits;
    }
  }
  return absl::InternalError(absl::StrFormat(
      "Invalid NumberKind: %d", static_cast<int64_t>(number_kind_)));
}

// -- class TypeAlias

TypeAlias::TypeAlias(Module* owner, Span span, NameDef& name_def,
                     TypeAnnotation& type, bool is_public)
    : AstNode(owner),
      span_(span),
      name_def_(name_def),
      type_annotation_(type),
      is_public_(is_public) {}

TypeAlias::~TypeAlias() = default;

std::string TypeAlias::ToString() const {
  return absl::StrFormat(
      "%s%stype %s = %s;", MakeExternTypeAttr(extern_type_name_),
      is_public_ ? "pub " : "", identifier(), type_annotation_.ToString());
}

// -- class ProcAlias

ProcAlias::ProcAlias(Module* owner, Span span, NameDef* name_def, Target target,
                     bool is_public, const std::vector<ExprOrType>& parametrics)
    : AstNode(owner),
      span_(span),
      name_def_(name_def),
      target_(target),
      is_public_(is_public),
      parametrics_(parametrics) {}

ProcAlias::~ProcAlias() = default;

std::vector<AstNode*> ProcAlias::GetChildren(bool want_types) const {
  std::vector<AstNode*> result{name_def_, ToAstNode(target_)};
  result.reserve(result.size() + parametrics_.size());
  for (ExprOrType next : parametrics_) {
    result.push_back(ToAstNode(next));
  }
  return result;
}

std::string ProcAlias::ToString() const {
  std::string str = absl::Substitute("proc $0 = $1", identifier(),
                                     ToAstNode(target_)->ToString());
  if (is_public_) {
    str = absl::StrCat("pub ", str);
  }
  if (parametrics_.empty()) {
    return absl::StrCat(str, ";");
  }
  std::vector<std::string> parametrics;
  parametrics.reserve(parametrics_.size());
  for (ExprOrType next : parametrics_) {
    parametrics.push_back(ToAstNode(next)->ToString());
  }
  return absl::Substitute("$0<$1>;", str, absl::StrJoin(parametrics, ", "));
}

// -- class Array

Array::~Array() = default;

std::string Array::ToStringInternal() const {
  std::string type_prefix;
  if (type_annotation_ != nullptr) {
    type_prefix = absl::StrCat(type_annotation_->ToString(), ":");
  }
  return absl::StrFormat("%s[%s%s]", type_prefix,
                         absl::StrJoin(members_, ", ",
                                       [](std::string* out, Expr* expr) {
                                         absl::StrAppend(out, expr->ToString());
                                       }),
                         has_ellipsis_ ? ", ..." : "");
}

std::vector<AstNode*> Array::GetChildren(bool want_types) const {
  std::vector<AstNode*> results;
  if (want_types && type_annotation_ != nullptr) {
    results.push_back(type_annotation_);
  }
  for (Expr* member : members_) {
    CHECK(member != nullptr);
    results.push_back(member);
  }
  return results;
}

std::vector<AstNode*> Statement::GetChildren(bool want_types) const {
  return {ToAstNode(wrapped_)};
}

Span ExprOrTypeSpan(const ExprOrType& expr_or_type) {
  return absl::visit(
      Visitor{
          [](auto* n) { return n->span(); },
      },
      expr_or_type);
}

// class GenericTypeAnnotation

GenericTypeAnnotation::~GenericTypeAnnotation() = default;

std::optional<Attribute*> GetAttribute(const AstNode* node,
                                       AttributeKind kind) {
  for (Attribute* next : node->attributes()) {
    if (next->attribute_kind() == kind) {
      return next;
    }
  }
  return std::nullopt;
}

}  // namespace xls::dslx
