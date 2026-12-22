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

#include "xls/contrib/xlscc/cc_parser.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/types/span.h"
#include "clang/include/clang/AST/ASTConsumer.h"
#include "clang/include/clang/AST/Attr.h"
#include "clang/include/clang/AST/Decl.h"
#include "clang/include/clang/AST/DeclBase.h"
#include "clang/include/clang/AST/Expr.h"
#include "clang/include/clang/AST/RecursiveASTVisitor.h"
#include "clang/include/clang/AST/Stmt.h"
#include "clang/include/clang/AST/StmtCXX.h"
#include "clang/include/clang/AST/Type.h"
#include "clang/include/clang/Basic/Diagnostic.h"
#include "clang/include/clang/Basic/DiagnosticIDs.h"
#include "clang/include/clang/Basic/DiagnosticLex.h"
#include "clang/include/clang/Basic/DiagnosticSema.h"
#include "clang/include/clang/Basic/FileSystemOptions.h"
#include "clang/include/clang/Basic/IdentifierTable.h"
#include "clang/include/clang/Basic/LLVM.h"
#include "clang/include/clang/Basic/ParsedAttrInfo.h"
#include "clang/include/clang/Basic/SourceLocation.h"
#include "clang/include/clang/Basic/SourceManager.h"
#include "clang/include/clang/Basic/TokenKinds.h"
#include "clang/include/clang/Frontend/CompilerInstance.h"
#include "clang/include/clang/Frontend/FrontendAction.h"
#include "clang/include/clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/include/clang/Lex/Lexer.h"
#include "clang/include/clang/Lex/PPCallbacks.h"
#include "clang/include/clang/Lex/Pragma.h"
#include "clang/include/clang/Lex/Preprocessor.h"
#include "clang/include/clang/Lex/PreprocessorLexer.h"
#include "clang/include/clang/Lex/Token.h"
#include "clang/include/clang/Sema/ParsedAttr.h"
#include "clang/include/clang/Sema/Sema.h"
#include "clang/include/clang/Tooling/Tooling.h"
#include "llvm/include/llvm/ADT/APInt.h"
#include "llvm/include/llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/include/llvm/ADT/StringRef.h"
#include "llvm/include/llvm/Support/Casting.h"
#include "llvm/include/llvm/Support/MemoryBuffer.h"
#include "llvm/include/llvm/Support/VirtualFileSystem.h"
#include "llvm/include/llvm/Support/raw_ostream.h"
#include "xls/common/file/filesystem.h"
#include "xls/common/file/get_runfile_path.h"
#include "xls/contrib/xlscc/metadata_output.pb.h"
#include "xls/ir/channel.h"
#include "xls/ir/fileno.h"
#include "xls/ir/package.h"
#include "xls/ir/source_location.h"

namespace xlscc {
namespace {

constexpr std::string_view kBuiltinHeaderLoc =
    "xls/contrib/xlscc/synth_only/xls_builtin.h";

// Returns true if `token` is the raw (not yet looked up) identifier `name`.
bool IsRawIdentifier(const clang::Token& token, std::string_view name) {
  return token.is(clang::tok::raw_identifier) &&
         std::string_view(token.getRawIdentifier()) == name;
}

// Returns true for pragmas that annotate the loop statement after them.
bool IsLoopPragma(std::string_view name) {
  return name == "hls_unroll" || name == "hls_pipeline_init_interval";
}

// Returns the tokens of the attribute `[[name(arguments...)]]`, located at
// `after`.
std::vector<clang::Token> MakeAttributeTokens(
    clang::Preprocessor& PP, std::string_view name, const clang::Token& after,
    absl::Span<const clang::Token> arguments) {
  auto make_token = [&](clang::tok::TokenKind kind, unsigned length,
                        clang::SourceLocation location,
                        std::string_view identifier = "") {
    clang::Token token;
    token.startToken();
    token.setKind(kind);
    token.setLength(length);
    token.setLocation(location);
    if (!identifier.empty()) {
      token.setIdentifierInfo(PP.getIdentifierInfo(identifier));
    }
    return token;
  };

  std::vector<clang::Token> tokens;
  // Adds tokens for [[<ident>(arguments...)]]
  // Tokens are:
  // '[', '[', <ident> (cnt: 3)
  // if non-empty:
  //   '(' + arguments + ')' (cnt: 2 + arguments.size())
  // 2 after ']', ']' (cnt: 2)
  int64_t num_tokens = 3 + (arguments.empty() ? 0 : (2 + arguments.size())) + 2;
  tokens.reserve(num_tokens);
  tokens.push_back(
      make_token(clang::tok::l_square, /*length=*/0, after.getLocation()));
  tokens.push_back(
      make_token(clang::tok::l_square, /*length=*/0, after.getLocation()));
  tokens.push_back(make_token(clang::tok::identifier, after.getLength(),
                              after.getLocation(), /*identifier=*/name));
  if (!arguments.empty()) {
    tokens.push_back(
        make_token(clang::tok::l_paren, /*length=*/0, after.getEndLoc()));
    tokens.insert(tokens.end(), arguments.begin(), arguments.end());
    tokens.push_back(make_token(clang::tok::r_paren, /*length=*/0,
                                arguments.back().getEndLoc()));
  }
  tokens.push_back(
      make_token(clang::tok::r_square, /*length=*/0, after.getEndLoc()));
  tokens.push_back(
      make_token(clang::tok::r_square, /*length=*/0, after.getEndLoc()));
  return tokens;
}

// Makes `tokens` the next tokens returned by the preprocessor.
void EnterTokens(clang::Preprocessor& PP,
                 absl::Span<const clang::Token> tokens) {
  if (tokens.empty()) {
    return;
  }
  auto buffer = std::make_unique<clang::Token[]>(tokens.size());
  std::copy(tokens.begin(), tokens.end(), buffer.get());
  PP.EnterTokenStream(std::move(buffer), tokens.size(),
                      clang::TokenStreamMode::AllowMacroExpansion);
}

// The most pragmas `LexPastPragmas()` skips. This bounds the lookahead done
// for each pragma.
constexpr int64_t kMaxPragmasToSkip = 16;

// The most calls to `EnterAttributeAfterTemplateHeads()` that can be active at
// once for one pragma handler, which bounds its recursion through `PP.Lex()`.
// This is enough for a pragma and the `kMaxPragmasToSkip` pragmas after it to
// all move their attributes after the same template head.
constexpr int64_t kMaxNestedTemplateHeads = kMaxPragmasToSkip + 1;

// Raw-lexes past up to `kMaxPragmasToSkip` `#pragma` lines and
// `HLS_PRAGMA(...)` or `_Pragma(...)` uses, and returns the first token after
// them (the start of the next pragma if there are more). Other preprocessor
// directives are not skipped; for those, the `#` is returned.
clang::Token LexPastPragmas(clang::Lexer& lexer) {
  clang::Token token;
  lexer.LexFromRawLexer(token);
  for (int64_t skipped = 0;
       token.isNot(clang::tok::eof) && skipped < kMaxPragmasToSkip; ++skipped) {
    if (token.is(clang::tok::hash) && token.isAtStartOfLine()) {
      clang::Token directive;
      lexer.LexFromRawLexer(directive);
      if (directive.isAtStartOfLine() ||
          !IsRawIdentifier(directive, "pragma")) {
        return token;
      }
      // Skip to the end of the (possibly continued) line.
      do {
        lexer.LexFromRawLexer(token);
      } while (token.isNot(clang::tok::eof) && !token.isAtStartOfLine());
      continue;
    }
    if (IsRawIdentifier(token, "HLS_PRAGMA") ||
        IsRawIdentifier(token, "_Pragma")) {
      clang::Token l_paren;
      lexer.LexFromRawLexer(l_paren);
      if (l_paren.isNot(clang::tok::l_paren)) {
        return token;
      }
      // Skip to just after the matching `)`.
      int64_t paren_depth = 1;
      while (paren_depth > 0) {
        lexer.LexFromRawLexer(token);
        if (token.is(clang::tok::eof)) {
          return token;
        }
        if (token.is(clang::tok::l_paren)) {
          ++paren_depth;
        } else if (token.is(clang::tok::r_paren)) {
          --paren_depth;
        }
      }
      lexer.LexFromRawLexer(token);
      continue;
    }
    return token;
  }
  return token;
}

// Returns true if the pragma containing `pragma_token` came from a
// `_Pragma(...)` in a macro expansion that has more tokens after it, as in
// `#define UNROLLED(s) _Pragma("hls_unroll yes") for (...) s`.
bool IsInMacroWithMoreTokens(const clang::Preprocessor& PP,
                             const clang::Token& pragma_token) {
  if (pragma_token.getLocation().isFileID()) {
    // `pragma_token` is in a `#pragma` directive.
    return false;
  }
  // Tokens from `_Pragma(...)` are expanded from the `_Pragma` to the `)`.
  const clang::SourceManager& sm = PP.getSourceManager();
  const clang::SourceLocation r_paren =
      sm.getImmediateExpansionRange(pragma_token.getLocation()).getEnd();
  return r_paren.isMacroID() &&
         !clang::Lexer::isAtEndOfMacroExpansion(r_paren, sm, PP.getLangOpts());
}

// Where `GenerateAnnotation()` puts the attribute for a pragma.
enum class AnnotationPlacement {
  // Where the pragma is, so it applies to the declaration or statement after
  // it.
  kInPlace,
  // After the template head(s) of the template declaration after the pragma,
  // as attributes cannot appear before `template`.
  kAfterTemplateHeads,
  // Nowhere: the pragma is ignored.
  // TODO(allight): Make misplaced pragmas errors instead of ignoring them.
  kNone,
};

// Decides where to put the attribute for the pragma `name`, one of whose tokens
// is `after`, by peeking at the source code after the pragma.
//
// To accept code written for other HLS tools, non-loop pragmas before template
// declarations are moved after the template head(s), and loop pragmas with no
// loop after them (for example, before a commented-out loop at the end of a
// block) are ignored.
AnnotationPlacement GetAnnotationPlacement(clang::Preprocessor& PP,
                                           std::string_view name,
                                           const clang::Token& after) {
  // Peek with a separate raw lexer rather than `PP.Lex()`, which would run any
  // pragma handlers and could pop the current lexer at the end of the file.
  // The raw lexer only sees the source file, which for a `_Pragma` in a macro
  // is the code after the macro use, so it cannot see the rest of the macro.
  if (IsInMacroWithMoreTokens(PP, after)) {
    return AnnotationPlacement::kInPlace;
  }
  const clang::PreprocessorLexer* pp_lexer = PP.getCurrentFileLexer();
  if (pp_lexer == nullptr) {
    return AnnotationPlacement::kInPlace;
  }
  // File lexers are always `clang::Lexer`s.
  const auto* file_lexer = static_cast<const clang::Lexer*>(pp_lexer);
  const llvm::StringRef buffer = file_lexer->getBuffer();
  const char* position = file_lexer->getBufferLocation();
  if (position < buffer.begin() || position > buffer.end()) {
    return AnnotationPlacement::kInPlace;
  }
  clang::Lexer raw_lexer(file_lexer->getFileLoc(), PP.getLangOpts(),
                         buffer.begin(), position, buffer.end());
  const clang::Token next = LexPastPragmas(raw_lexer);

  if (!IsLoopPragma(name) && IsRawIdentifier(next, "template")) {
    return AnnotationPlacement::kAfterTemplateHeads;
  }
  if (IsLoopPragma(name) &&
      next.isOneOf(clang::tok::eof, clang::tok::r_brace)) {
    // TODO(allight): Make a loop pragma with no loop after it (before `}`, or
    // at the end of a file, including a header) an error instead of ignoring
    // it.
    return AnnotationPlacement::kNone;
  }
  return AnnotationPlacement::kInPlace;
}

// Lexes the rest of a template parameter list, after its `<`, appending the
// tokens to `tokens`. Returns false if it reached the end of the input.
//
// `<` and `>` only nest outside of brackets. A `<` comparison in a default
// template argument must be parenthesized, e.g. `template <bool B = (1 < 2)>`;
// otherwise it is taken to open a nested template argument list.
bool LexTemplateParameterList(clang::Preprocessor& PP,
                              std::vector<clang::Token>& tokens) {
  int64_t angle_depth = 1;
  int64_t bracket_depth = 0;
  while (angle_depth > 0) {
    clang::Token token;
    PP.Lex(token);
    tokens.push_back(token);
    if (token.is(clang::tok::eof)) {
      return false;
    }
    if (token.isOneOf(clang::tok::l_paren, clang::tok::l_square,
                      clang::tok::l_brace)) {
      ++bracket_depth;
    } else if (token.isOneOf(clang::tok::r_paren, clang::tok::r_square,
                             clang::tok::r_brace)) {
      bracket_depth = std::max<int64_t>(bracket_depth - 1, 0);
    } else if (bracket_depth == 0) {
      if (token.is(clang::tok::less)) {
        ++angle_depth;
      } else if (token.is(clang::tok::greater)) {
        --angle_depth;
      } else if (token.is(clang::tok::greatergreater)) {
        angle_depth = std::max<int64_t>(angle_depth - 2, 0);
      }
    }
  }
  return true;
}

// Lexes the template head(s) of the template declaration that is next, and
// makes them the next tokens again with `attribute` inserted after them, where
// it applies to the templated entity:
//
//   template <typename T> [[attr]] T f(T x);
//   template <typename T> template <typename U> [[attr]] U S<T>::f(U x);
//
// None of these attributes apply to classes, so for a class template the
// attribute stays before the class key, where the parser diagnoses it.
//
// This recurses through `PP.Lex()` when the tokens it lexes contain more
// pragmas before template declarations, e.g. for several pragmas before a
// template, or pragmas in nested template heads. `active_calls` counts the
// calls in progress for the calling pragma handler; past
// `kMaxNestedTemplateHeads`, the attribute is left where the pragma was, for
// the parser to diagnose.
void EnterAttributeAfterTemplateHeads(clang::Preprocessor& PP,
                                      absl::Span<const clang::Token> attribute,
                                      int64_t& active_calls) {
  if (active_calls >= kMaxNestedTemplateHeads) {
    EnterTokens(PP, attribute);
    return;
  }
  ++active_calls;

  // All tokens lexed here, to be entered again with `attribute` inserted at
  // `attribute_index`.
  std::vector<clang::Token> tokens;
  int64_t attribute_index = 0;
  auto lex = [&]() {
    clang::Token token;
    PP.Lex(token);
    tokens.push_back(token);
    return token;
  };

  clang::Token token = lex();
  while (token.is(clang::tok::kw_template)) {
    if (lex().isNot(clang::tok::less) ||
        !LexTemplateParameterList(PP, tokens)) {
      // Not a template head (e.g. an explicit instantiation
      // `template int f<int>(int);`), or the input ended. Leave the attribute
      // where the pragma was, for the parser to diagnose. Lexing stops here, as
      // the preprocessor must not be lexed past the end of the input.
      attribute_index = 0;
      break;
    }
    attribute_index = static_cast<int64_t>(tokens.size());
    token = lex();
  }
  --active_calls;

  tokens.insert(tokens.begin() + attribute_index, attribute.begin(),
                attribute.end());
  EnterTokens(PP, tokens);
}

// Makes the attribute `[[name(arguments...)]]` the next tokens returned by the
// preprocessor (or after the template heads that are next), so that the pragma
// applies to the declaration or statement after it. `after` is a token of the
// pragma (its name or argument), which gives the attribute its location.
// `active_template_head_lookaheads` is the calling pragma handler's count of
// `EnterAttributeAfterTemplateHeads()` calls in progress.
void GenerateAnnotation(clang::Preprocessor& PP, std::string_view name,
                        const clang::Token& after,
                        absl::Span<const clang::Token> arguments,
                        int64_t& active_template_head_lookaheads) {
  const std::vector<clang::Token> attribute =
      MakeAttributeTokens(PP, name, after, arguments);
  switch (GetAnnotationPlacement(PP, name, after)) {
    case AnnotationPlacement::kInPlace:
      EnterTokens(PP, attribute);
      return;
    case AnnotationPlacement::kAfterTemplateHeads:
      EnterAttributeAfterTemplateHeads(PP, attribute,
                                       active_template_head_lookaheads);
      return;
    case AnnotationPlacement::kNone:
      return;
  }
}

// Lexes the remaining tokens on the current pragma directive line (stopping at
// `tok::eod` or `tok::eof`), expanding macros.
std::vector<clang::Token> LexPragmaTokensUntilEOD(clang::Preprocessor& PP) {
  std::vector<clang::Token> toks;
  while (true) {
    clang::Token tok;
    PP.Lex(tok);
    if (tok.isOneOf(clang::tok::eod, clang::tok::eof)) {
      break;
    }
    toks.push_back(tok);
  }
  return toks;
}

std::optional<std::vector<clang::Token>> LexPragmaArgs(
    clang::Preprocessor& PP, clang::Token& firstToken,
    int64_t num_token_arguments, std::string_view pragma_name) {
  const clang::PresumedLoc presumed_loc =
      PP.getSourceManager().getPresumedLoc(firstToken.getLocation());

  std::vector<clang::Token> toks = LexPragmaTokensUntilEOD(PP);

  if (toks.size() != num_token_arguments) {
    PP.Diag(firstToken.getLocation(), clang::diag::err_pragma_message)
        << absl::StrFormat("#pragma %s must have %i arguments. At %s:%i",
                           pragma_name, num_token_arguments,
                           presumed_loc.getFilename(), presumed_loc.getLine());
    return std::nullopt;
  }

  return toks;
}

}  // namespace

class LibToolVisitor : public clang::RecursiveASTVisitor<LibToolVisitor> {
 public:
  explicit LibToolVisitor(clang::CompilerInstance& CI, CCParser& parser)
      : ast_context_(&(CI.getASTContext())), parser_(parser) {}
  virtual ~LibToolVisitor() = default;
  virtual bool VisitVarDecl(clang::VarDecl* decl) {
    return parser_.LibToolVisitVarDecl(decl);
    return true;
  }
  virtual bool VisitFunctionDecl(clang::FunctionDecl* func) {
    return parser_.LibToolVisitFunction(func);
  }

 private:
  clang::ASTContext* ast_context_;
  CCParser& parser_;
};

struct XlsTopAttrInfo : public clang::ParsedAttrInfo {
  XlsTopAttrInfo() {
    // GNU-style __attribute__(("hls_top")) and C++/C23-style [[hls_top]] and
    // [[xlscc::hls_top]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_top"},
        {clang::ParsedAttr::AS_C23, "hls_top"},
        {clang::ParsedAttr::AS_CXX11, "hls_top"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_top"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to functions only.
    if (!isa<clang::FunctionDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "functions";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_top", nullptr, 0,
                                           Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsTopAttrInfo> hls_top(
    "hls_top", "Marks a function as the top function of an HLS block.");

struct XlsAllowDefaultPadAttrInfo : public clang::ParsedAttrInfo {
  XlsAllowDefaultPadAttrInfo() {
    // GNU-style __attribute__(("hls_array_allow_default_pad")) and
    // C++/C23-style [[hls_array_allow_default_pad]] and
    // [[xlscc::hls_array_allow_default_pad]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_array_allow_default_pad"},
        {clang::ParsedAttr::AS_C23, "hls_array_allow_default_pad"},
        {clang::ParsedAttr::AS_CXX11, "hls_array_allow_default_pad"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_array_allow_default_pad"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to variables only.
    if (!isa<clang::VarDecl>(D) && !isa<clang::FieldDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "variables";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(
        S.Context, "hls_array_allow_default_pad", nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsAllowDefaultPadAttrInfo>
    hls_array_allow_default_pad("hls_array_allow_default_pad",
                                "Marks a variable declaration as allowing "
                                "default zero padding to full size.");

struct XlsSyntheticIntAttrInfo : public clang::ParsedAttrInfo {
  XlsSyntheticIntAttrInfo() {
    // GNU-style __attribute__(("hls_synthetic_int")) and
    // C++/C23-style [[hls_synthetic_int]] and
    // [[xlscc::hls_synthetic_int]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_synthetic_int"},
        {clang::ParsedAttr::AS_C23, "hls_synthetic_int"},
        {clang::ParsedAttr::AS_CXX11, "hls_synthetic_int"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_synthetic_int"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to structs only.
    if (!clang::isa<clang::RecordDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "structs/classes";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_synthetic_int",
                                           nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsSyntheticIntAttrInfo>
    hls_synthetic_int(
        "hls_synthetic_int",
        "Marks a struct or class declaration as implementing an integer type.");

struct XlsNoTupleAttrInfo : public clang::ParsedAttrInfo {
  XlsNoTupleAttrInfo() {
    // GNU-style __attribute__(("hls_synthetic_int")) and
    // C++/C23-style [[hls_synthetic_int]] and
    // [[xlscc::hls_synthetic_int]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_no_tuple"},
        {clang::ParsedAttr::AS_C23, "hls_no_tuple"},
        {clang::ParsedAttr::AS_CXX11, "hls_no_tuple"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_no_tuple"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to structs only.
    if (!clang::isa<clang::RecordDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "structs/classes";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_no_tuple", nullptr,
                                           0, Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsNoTupleAttrInfo> hls_no_tuple(
    "hls_no_tuple",
    "Marks a struct or class as represented as the type of its first, and "
    "only, member.");

struct XlsPipelineInitIntervalAttrInfo : public clang::ParsedAttrInfo {
  XlsPipelineInitIntervalAttrInfo() {
    // GNU-style __attribute__(("hls_pipeline_init_interval")) and C++/C23-style
    // [[hls_pipeline_init_interval]] and [[xlscc::hls_pipeline_init_interval]]
    // supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_pipeline_init_interval"},
        {clang::ParsedAttr::AS_C23, "hls_pipeline_init_interval"},
        {clang::ParsedAttr::AS_CXX11, "hls_pipeline_init_interval"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_pipeline_init_interval"}};
    Spellings = S;
    NumArgs = 1;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    if (isa<clang::LabelDecl>(D)) {
      // Allow application to labels; enables pass-through to the following
      // statement.
      return true;
    }
    S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
        << Attr << Attr.isRegularKeywordAttribute() << "loop statements";
    return false;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    if (!isa<clang::LabelDecl>(D)) {
      return NotHandled;
    }

    clang::Attr* Result;
    if (!CreateAttr(S, Attr, Result)) {
      return AttributeNotApplied;
    }
    D->addAttr(Result);
    return AttributeApplied;
  }

  bool diagAppertainsToStmt(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Stmt* St) const override {
    if (!isa<clang::ForStmt>(St) && !isa<clang::CXXForRangeStmt>(St) &&
        !isa<clang::WhileStmt>(St) && !isa<clang::DoStmt>(St)) {
      // This attribute appertains to loop statements only.
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "loop statements";
      return false;
    }
    return true;
  }

  AttrHandling handleStmtAttribute(clang::Sema& S, clang::Stmt* St,
                                   const clang::ParsedAttr& Attr,
                                   class clang::Attr*& Result) const override {
    return CreateAttr(S, Attr, Result) ? AttributeApplied : AttributeNotApplied;
  }

 private:
  bool CreateAttr(clang::Sema& S, const clang::ParsedAttr& Attr,
                  clang::Attr*& Result) const {
    CHECK_EQ(Attr.getNumArgs(), 1);

    auto invalid_argument = [&]() {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          clang::DiagnosticsEngine::Error,
          "the argument to the 'hls_pipeline_init_interval' attribute must be "
          "an integer >= 1");
      S.Diag(Attr.getLoc(), ID);
      return false;
    };

    clang::Expr* args[1];
    if (!Attr.isArgExpr(0)) {
      return invalid_argument();
    }
    args[0] = Attr.getArgAsExpr(0);
    if (!args[0]->isIntegerConstantExpr(S.Context) ||
        !args[0]->EvaluateKnownConstInt(S.Context).isStrictlyPositive()) {
      return invalid_argument();
    }
    Result =
        clang::AnnotateAttr::Create(S.Context, "hls_pipeline_init_interval",
                                    args, /*ArgsSize=*/1, Attr.getRange());
    return true;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsPipelineInitIntervalAttrInfo>
    hls_pipeline_init_interval("hls_pipeline_init_interval",
                               "Marks a loop to be pipelined, and how.");

struct XlsUnrollAttrInfo : public clang::ParsedAttrInfo {
  XlsUnrollAttrInfo() {
    // GNU-style __attribute__(("hls_unroll")) and C++/C23-style [[hls_unroll]]
    // and [[xlscc::hls_unroll]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_unroll"},
        {clang::ParsedAttr::AS_C23, "hls_unroll"},
        {clang::ParsedAttr::AS_CXX11, "hls_unroll"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_unroll"}};
    Spellings = S;
    OptArgs = 1;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    if (isa<clang::LabelDecl>(D)) {
      // Allow application to labels; enables pass-through to the following
      // statement.
      return true;
    }
    S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
        << Attr << Attr.isRegularKeywordAttribute() << "loop statements";
    return false;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    if (!isa<clang::LabelDecl>(D)) {
      return NotHandled;
    }

    clang::Attr* Result;
    if (!CreateAttr(S, Attr, Result)) {
      return AttributeNotApplied;
    }
    D->addAttr(Result);
    return AttributeApplied;
  }

  bool diagAppertainsToStmt(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Stmt* St) const override {
    if (!isa<clang::ForStmt>(St) && !isa<clang::CXXForRangeStmt>(St) &&
        !isa<clang::WhileStmt>(St) && !isa<clang::DoStmt>(St)) {
      // This attribute appertains to loop statements only.
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "loop statements";
      return false;
    }
    return true;
  }

  AttrHandling handleStmtAttribute(clang::Sema& S, clang::Stmt* St,
                                   const clang::ParsedAttr& Attr,
                                   clang::Attr*& Result) const override {
    return CreateAttr(S, Attr, Result) ? AttributeApplied : AttributeNotApplied;
  }

 private:
  bool CreateAttr(clang::Sema& S, const clang::ParsedAttr& Attr,
                  clang::Attr*& Result) const {
    if (Attr.getNumArgs() > 1) {
      S.Diag(Attr.getLoc(), clang::diag::err_attribute_too_many_arguments)
          << Attr << 1;
      return false;
    }

    clang::Expr* args[1];
    int64_t num_args = Attr.getNumArgs();
    if (Attr.getNumArgs() > 0) {
      if (Attr.isArgExpr(0)) {
        args[0] = Attr.getArgAsExpr(0);
      } else {
        std::string_view arg_name =
            Attr.getArgAsIdent(0)->getIdentifierInfo()->getName();
        if (absl::EqualsIgnoreCase(arg_name, "no")) {
          const clang::PresumedLoc presumed_loc =
              S.getSourceManager().getPresumedLoc(Attr.getLoc());
          LOG(WARNING) << "Ignoring [[xlscc::hls_unroll(no)]] (at "
                       << presumed_loc.getFilename() << ":"
                       << presumed_loc.getLine()
                       << "). Attribute is not needed and has no effect.";
          return true;
        } else if (absl::EqualsIgnoreCase(arg_name, "yes")) {
          // Ignore the argument; the default is unbounded.
          num_args = 0;
        } else {
          unsigned ID = S.getDiagnostics().getCustomDiagID(
              clang::DiagnosticsEngine::Error,
              "%0 attribute argument must be 'yes', 'no', or an integer.");
          S.Diag(Attr.getLoc(), ID) << Attr;
          return false;
        }
      }
    }
    Result = clang::AnnotateAttr::Create(S.Context, "hls_unroll", args,
                                         num_args, Attr.getRange());
    return true;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsUnrollAttrInfo> hls_unroll(
    "hls_unroll", "Marks a loop to be unrolled, and how.");

struct XlsChannelStrictnessAttrInfo : public clang::ParsedAttrInfo {
  XlsChannelStrictnessAttrInfo() {
    // GNU-style __attribute__(("hls_channel_strictness")) and C++/C23-style
    // [[hls_channel_strictness]] and [[xlscc::hls_channel_strictness]]
    // supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_channel_strictness"},
        {clang::ParsedAttr::AS_C23, "hls_channel_strictness"},
        {clang::ParsedAttr::AS_CXX11, "hls_channel_strictness"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_channel_strictness"}};
    Spellings = S;
    NumArgs = 1;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to channel declarations only.
    if (!isa<clang::VarDecl>(D) && !isa<clang::FieldDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "channel declarations";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    if (Attr.getNumArgs() != 1) {
      S.Diag(Attr.getLoc(), clang::diag::err_attribute_wrong_number_arguments)
          << Attr << 1;
      return AttributeNotApplied;
    }

    clang::Expr* args[1];
    std::string strictness_str;
    clang::SourceLocation arg_loc;
    if (Attr.isArgIdent(0)) {
      strictness_str = Attr.getArgAsIdent(0)->getIdentifierInfo()->getName();
      arg_loc = Attr.getArgAsIdent(0)->getLoc();
    } else {
      args[0] = Attr.getArgAsExpr(0);
      arg_loc = args[0]->getExprLoc();
      if (clang::StringLiteral* literal =
              dyn_cast<clang::StringLiteral>(args[0]);
          literal != nullptr && !literal->isUnevaluated() &&
          !literal->isOrdinary()) {
        strictness_str = literal->getString();
      } else if (std::optional<std::string> maybe_strictness =
                     args[0]->tryEvaluateString(S.Context);
                 maybe_strictness.has_value()) {
        strictness_str = *maybe_strictness;
      } else if (clang::Expr::EvalResult result;
                 args[0]->EvaluateAsInt(result, S.Context) &&
                 result.Val.getInt().isRepresentableByInt64()) {
        // Accept values that evaluate to a constant integer, since they might
        // be xls::ChannelStrictness enum values - but translate them to a
        // string (we'll translate it back later) to give us a chance to report
        // that the value is invalid.
        int64_t strictness_val = result.Val.getInt().getExtValue();
        if (strictness_val >
            static_cast<int64_t>(
                std::numeric_limits<xls::ChannelStrictness>::max())) {
          strictness_str = "unknown";
        } else {
          strictness_str = xls::ChannelStrictnessToString(
              static_cast<xls::ChannelStrictness>(strictness_val));
        }
      } else {
        S.Diag(Attr.getLoc(), clang::diag::err_attribute_argument_type)
            << Attr << clang::AANT_ArgumentString;
        return AttributeNotApplied;
      }
    }

    absl::StatusOr<xls::ChannelStrictness> strictness =
        xls::ChannelStrictnessFromString(strictness_str);
    if (!strictness.ok()) {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          clang::DiagnosticsEngine::Error,
          "%0 attribute argument not a recognized channel strictness: %1");
      S.Diag(Attr.getLoc(), ID) << Attr << strictness.status().message();
    }

    unsigned strictness_size = 8 * sizeof(xls::ChannelStrictness);
    clang::QualType literal_type =
        S.Context.getIntTypeForBitwidth(strictness_size,
                                        /*Signed=*/false);
    clang::Expr* strictness_expr = clang::IntegerLiteral::Create(
        S.Context,
        llvm::APInt(strictness_size, static_cast<uint64_t>(*strictness)),
        literal_type, arg_loc);
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_channel_strictness",
                                           &strictness_expr, /*ArgsSize=*/1,
                                           Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsChannelStrictnessAttrInfo>
    hls_channel_strictness("hls_channel_strictness",
                           "Specifies the strictness of the defined channel.");

struct XlsFifoDepthAttrInfo : public clang::ParsedAttrInfo {
  XlsFifoDepthAttrInfo() {
    // GNU-style __attribute__(("hls_fifo_depth")) and C++/C23-style
    // [[hls_fifo_depth]] and [[xlscc::hls_fifo_depth]]
    // supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_fifo_depth"},
        {clang::ParsedAttr::AS_C23, "hls_fifo_depth"},
        {clang::ParsedAttr::AS_CXX11, "hls_fifo_depth"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_fifo_depth"}};
    Spellings = S;
    NumArgs = 1;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to channel declarations only.
    if (!isa<clang::VarDecl>(D) && !isa<clang::FieldDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "channel declarations";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    if (Attr.getNumArgs() != 1) {
      S.Diag(Attr.getLoc(), clang::diag::err_attribute_wrong_number_arguments)
          << Attr << 1;
      return AttributeNotApplied;
    }

    clang::Expr* arg = Attr.getArgAsExpr(0);
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_fifo_depth", &arg,
                                           /*ArgsSize=*/1, Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsFifoDepthAttrInfo> hls_fifo_depth(
    "hls_fifo_depth", "Specifies the FIFO depth of a channel.");

struct XlsAsapAttrInfo : public clang::ParsedAttrInfo {
  XlsAsapAttrInfo() {
    // GNU-style __attribute__(("xlscc_asap")) and C++/C23-style
    // [[xlscc_asap]] and [[xlscc::asap]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "xlscc_asap"},
        {clang::ParsedAttr::AS_C23, "xlscc_asap"},
        {clang::ParsedAttr::AS_CXX11, "xlscc_asap"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::asap"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::xlscc_asap"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    if (isa<clang::LabelDecl>(D)) {
      // Allow application to labels; enables pass-through to the following
      // statement.
      return true;
    }
    S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
        << Attr << Attr.isRegularKeywordAttribute() << "loop statements";
    return false;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    if (!isa<clang::LabelDecl>(D)) {
      return NotHandled;
    }

    clang::Attr* Result;
    if (!CreateAttr(S, Attr, Result)) {
      return AttributeNotApplied;
    }
    D->addAttr(Result);
    return AttributeApplied;
  }

  bool diagAppertainsToStmt(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Stmt* St) const override {
    if (!isa<clang::ForStmt>(St) && !isa<clang::CXXForRangeStmt>(St) &&
        !isa<clang::WhileStmt>(St) && !isa<clang::DoStmt>(St)) {
      // This attribute appertains to loop statements only.
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "loop statements";
      return false;
    }
    return true;
  }

  AttrHandling handleStmtAttribute(clang::Sema& S, clang::Stmt* St,
                                   const clang::ParsedAttr& Attr,
                                   class clang::Attr*& Result) const override {
    return CreateAttr(S, Attr, Result) ? AttributeApplied : AttributeNotApplied;
  }

 private:
  bool CreateAttr(clang::Sema& S, const clang::ParsedAttr& Attr,
                  clang::Attr*& Result) const {
    Result = clang::AnnotateAttr::Create(S.Context, "xlscc_asap", nullptr,
                                         /*ArgsSize=*/0, Attr.getRange());
    return true;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsAsapAttrInfo> xlscc_asap(
    "xlscc_asap",
    "Marks a loop to be scheduled ASAP; declares that there are no "
    "cross-iteration dependencies.");

struct XlsBlockAttrInfo : public clang::ParsedAttrInfo {
  XlsBlockAttrInfo() {
    // GNU-style __attribute__(("hls_block")) and C++/C23-style [[hls_block]]
    // and [[xlscc::hls_block]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_block"},
        {clang::ParsedAttr::AS_C23, "hls_block"},
        {clang::ParsedAttr::AS_CXX11, "hls_block"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_block"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to functions only.
    if (!isa<clang::FunctionDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "functions";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_block", nullptr, 0,
                                           Attr.getRange()));
    return AttributeApplied;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsBlockAttrInfo> hls_block(
    "hls_block",
    "Marks a function its own HLS block, below the top in the hierarchy.");

struct XlsControlChannelDepthAttrInfo : public clang::ParsedAttrInfo {
  XlsControlChannelDepthAttrInfo() {
    // GNU-style __attribute__(("hls_control_channel_depth")) and C++/C23-style
    // [[hls_control_channel_depth]] and [[xlscc::hls_control_channel_depth]]
    // supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_control_channel_depth"},
        {clang::ParsedAttr::AS_C23, "hls_control_channel_depth"},
        {clang::ParsedAttr::AS_CXX11, "hls_control_channel_depth"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_control_channel_depth"}};
    Spellings = S;
    NumArgs = 1;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to functions only.
    if (!isa<clang::FunctionDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "functions";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    clang::Attr* Result;
    if (!CreateAttr(S, Attr, Result)) {
      return AttributeNotApplied;
    }
    D->addAttr(Result);
    return AttributeApplied;
  }

 private:
  bool CreateAttr(clang::Sema& S, const clang::ParsedAttr& Attr,
                  clang::Attr*& Result) const {
    CHECK_EQ(Attr.getNumArgs(), 1);

    auto invalid_argument = [&]() {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          clang::DiagnosticsEngine::Error,
          "the argument to the 'hls_control_channel_depth' attribute must be "
          "an integer >= 1");
      S.Diag(Attr.getLoc(), ID);
      return false;
    };

    clang::Expr* args[1];
    if (!Attr.isArgExpr(0)) {
      return invalid_argument();
    }
    args[0] = Attr.getArgAsExpr(0);
    if (!args[0]->isIntegerConstantExpr(S.Context) ||
        !args[0]->EvaluateKnownConstInt(S.Context).isStrictlyPositive()) {
      return invalid_argument();
    }
    Result = clang::AnnotateAttr::Create(S.Context, "hls_control_channel_depth",
                                         args, /*ArgsSize=*/1, Attr.getRange());
    return true;
  }
};
static clang::ParsedAttrInfoRegistry::Add<XlsControlChannelDepthAttrInfo>
    hls_control_channel_depth("hls_control_channel_depth",
                              "Sets the depth of the control channel FIFO for "
                              "a sub-block. Default is 0.");

// Base for the XLS[cc] pragma handlers.
class HlsPragmaHandler : public clang::PragmaHandler {
 public:
  explicit HlsPragmaHandler(const std::string& pragma_name)
      : clang::PragmaHandler(pragma_name) {}

 protected:
  // Annotates the declaration or statement after the pragma, see
  // `GenerateAnnotation()`.
  void Annotate(clang::Preprocessor& PP, std::string_view name,
                const clang::Token& after,
                absl::Span<const clang::Token> arguments) {
    GenerateAnnotation(PP, name, after, arguments,
                       active_template_head_lookaheads_);
  }

 private:
  // The `EnterAttributeAfterTemplateHeads()` calls in progress for this
  // handler. Clang creates the pragma handlers for each preprocessor, so this
  // only counts calls for one parse. With one count per handler, the recursion
  // is bounded by `kMaxNestedTemplateHeads` times the number of handlers.
  int64_t active_template_head_lookaheads_ = 0;
};

class HlsArgsPragmaHandler : public HlsPragmaHandler {
 public:
  explicit HlsArgsPragmaHandler(const std::string& pragma_name,
                                int64_t num_args)
      : HlsPragmaHandler(pragma_name), num_args_(num_args) {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken) final {
    std::optional<std::vector<clang::Token>> lexed_args_opt = LexPragmaArgs(
        PP, firstToken, num_args_, clang::PragmaHandler::getName());

    if (!lexed_args_opt.has_value()) {
      return;
    }

    HandlePragma(PP, Introducer, firstToken, lexed_args_opt.value());
  }

  virtual void HandlePragma(clang::Preprocessor& PP,
                            clang::PragmaIntroducer Introducer,
                            clang::Token& firstToken,
                            const std::vector<clang::Token>& toks) = 0;

 private:
  int64_t num_args_ = 0;
};

class HlsNoTuplePragmaHandler : public HlsArgsPragmaHandler {
 public:
  explicit HlsNoTuplePragmaHandler()
      : HlsArgsPragmaHandler("hls_no_tuple", /*num_args=*/0) {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken,
                    const std::vector<clang::Token>& toks) override {
    const clang::PresumedLoc presumed_loc =
        PP.getSourceManager().getPresumedLoc(Introducer.Loc);

    PP.Diag(Introducer.Loc, clang::diag::err_pragma_message) << absl::StrFormat(
        "%s cannot be used as a pragma, use an attribute instead. At "
        "%s:%i",
        clang::PragmaHandler::getName(), presumed_loc.getFilename(),
        presumed_loc.getLine());
  }
};

static clang::PragmaHandlerRegistry::Add<HlsNoTuplePragmaHandler>
    hls_no_tuple_pragma("hls_no_tuple",
                        "Pragma to mark a class or struct as represented in "
                        "the IR by its first, and only, field.");

class HlsSyntheticIntPragmaHandler : public HlsArgsPragmaHandler {
 public:
  explicit HlsSyntheticIntPragmaHandler()
      : HlsArgsPragmaHandler("hls_synthetic_int", /*num_args=*/0) {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken,
                    const std::vector<clang::Token>& toks) override {
    const clang::PresumedLoc presumed_loc =
        PP.getSourceManager().getPresumedLoc(Introducer.Loc);

    PP.Diag(Introducer.Loc, clang::diag::err_pragma_message) << absl::StrFormat(
        "%s cannot be used as a pragma, use an attribute instead. At "
        "%s:%i",
        clang::PragmaHandler::getName(), presumed_loc.getFilename(),
        presumed_loc.getLine());
  }
};

static clang::PragmaHandlerRegistry::Add<HlsSyntheticIntPragmaHandler>
    hls_synthetic_int_pragma(
        "hls_synthetic_int",
        "Pragma to mark a class or struct as representing a custom integer "
        "implementation in the generated metadata.");

class HlsTopPragmaHandler : public HlsArgsPragmaHandler {
 public:
  explicit HlsTopPragmaHandler()
      : HlsArgsPragmaHandler("hls_top", /*num_args=*/0) {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken,
                    const std::vector<clang::Token>& toks) override {
    Annotate(PP, clang::PragmaHandler::getName(), firstToken,
             /*arguments=*/{});
  }
};

static clang::PragmaHandlerRegistry::Add<HlsTopPragmaHandler> hls_top_pragma(
    "hls_top",
    "Pragma to mark a function or method as the entrypoint for translation.");

class HlsAllowDefaultPadPragmaHandler : public HlsArgsPragmaHandler {
 public:
  explicit HlsAllowDefaultPadPragmaHandler()
      : HlsArgsPragmaHandler("hls_array_allow_default_pad", /*num_args=*/0) {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken,
                    const std::vector<clang::Token>& toks) override {
    Annotate(PP, "hls_array_allow_default_pad", firstToken,
             /*arguments=*/{});
  }
};

static clang::PragmaHandlerRegistry::Add<HlsAllowDefaultPadPragmaHandler>
    hls_array_allow_default_pad_pragma(
        "hls_array_allow_default_pad",
        "Pragma to mark a declaration as allowing default initialization to "
        "zero for missing elements in the initializer list.");

class HlsDesignPragmaHandler : public HlsArgsPragmaHandler {
 public:
  explicit HlsDesignPragmaHandler()
      : HlsArgsPragmaHandler("hls_design", /*num_args=*/1) {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken,
                    const std::vector<clang::Token>& toks) override {
    const clang::Token& tok = toks.at(0);

    if (tok.is(clang::tok::identifier)) {
      const clang::IdentifierInfo* identifier = tok.getIdentifierInfo();
      if (identifier->isStr("top")) {
        Annotate(PP, "hls_top", tok, /*arguments=*/{});
      } else if (identifier->isStr("block")) {
        Annotate(PP, "hls_block", tok, /*arguments=*/{});
      } else {
        LOG(WARNING) << "Ignoring unknown #pragma hls_design: "
                     << identifier->getName().str();
      }
    }
  }
};

static clang::PragmaHandlerRegistry::Add<HlsDesignPragmaHandler>
    hls_design_pragma("hls_design",
                      "Pragma of the form hls_design [top], equivalent to "
                      "other pragmas such as hls_top");

class HlsPipelineInitIntervalPragmaHandler : public HlsPragmaHandler {
 public:
  HlsPipelineInitIntervalPragmaHandler()
      : HlsPragmaHandler("hls_pipeline_init_interval") {}

  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken) override {
    std::vector<clang::Token> toks = LexPragmaTokensUntilEOD(PP);
    Annotate(PP, "hls_pipeline_init_interval", firstToken, toks);
  }
};
static clang::PragmaHandlerRegistry::Add<HlsPipelineInitIntervalPragmaHandler>
    hls_pipeline_init_interval_pragma(
        "hls_pipeline_init_interval",
        "Pragma specifying that a loop should be pipelined, and how.");

class HlsUnrollPragmaHandler : public HlsPragmaHandler {
 public:
  explicit HlsUnrollPragmaHandler() : HlsPragmaHandler("hls_unroll") {}
  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken) override {
    std::vector<clang::Token> toks = LexPragmaTokensUntilEOD(PP);
    Annotate(PP, "hls_unroll", firstToken, toks);
  }
};
static clang::PragmaHandlerRegistry::Add<HlsUnrollPragmaHandler>
    hls_unroll_pragma(
        "hls_unroll",
        "Pragma specifying that a loop should be unrolled, and how.");

class UnknownPragmaHandler : public clang::PragmaHandler {
 public:
  void HandlePragma(clang::Preprocessor& PP, clang::PragmaIntroducer Introducer,
                    clang::Token& firstToken) override {
    const std::string& name = firstToken.getIdentifierInfo()->getName().str();
    static const auto* non_hls_names = new absl::flat_hash_set<std::string>(
        {"top", "design", "pipeline_init_interval", "array_allow_default_pad",
         "no_tuple", "synthetic_int", "unroll"});
    if (non_hls_names->contains(name)) {
      LOG(WARNING) << "WARNING: #pragma '" << name
                   << "' requires 'hls_' prefix";
      return;
    }
    static const auto* names_upper = new absl::flat_hash_set<std::string>(
        {"TOP", "HLS_TOP", "DESIGN", "HLS_DESIGN", "PIPELINE_INIT_INTERVAL",
         "HLS_PIPELINE_INIT_INTERVAL", "ARRAY_ALLOW_DEFAULT_PAD",
         "HLS_ARRAY_ALLOW_DEFAULT_PAD", "NO_TUPLE", "HLS_NO_TUPLE",
         "SYNTHETIC_INT", "HLS_SYNTHETIC_INT", "UNROLL", "HLS_UNROLL"});
    if (names_upper->contains(name)) {
      LOG(WARNING) << "#pragma must be lowercase: " << name;
      return;
    }
  };
};

struct XlsSharedFunctionAttrInfo : public clang::ParsedAttrInfo {
  XlsSharedFunctionAttrInfo() {
    // GNU-style __attribute__(("hls_top")) and C++/C23-style [[hls_top]] and
    // [[xlscc::hls_top]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_shared_function"},
        {clang::ParsedAttr::AS_C23, "hls_shared_function"},
        {clang::ParsedAttr::AS_CXX11, "hls_shared_function"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_shared_function"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to functions only.
    if (!isa<clang::FunctionDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "functions";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(S.Context, "hls_shared_function",
                                           nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};

static clang::ParsedAttrInfoRegistry::Add<XlsSharedFunctionAttrInfo>
    hls_shared_function("hls_shared_function",
                        "Marks a function as using one shared instance/invoke "
                        "across all calls.");

struct XlsPropagateBarrierScopesAttrInfo : public clang::ParsedAttrInfo {
  XlsPropagateBarrierScopesAttrInfo() {
    // GNU-style __attribute__(("hls_top")) and C++/C23-style [[hls_top]] and
    // [[xlscc::hls_top]] supported.
    static constexpr Spelling S[] = {
        {clang::ParsedAttr::AS_GNU, "hls_propagate_barrier_scopes"},
        {clang::ParsedAttr::AS_C23, "hls_propagate_barrier_scopes"},
        {clang::ParsedAttr::AS_CXX11, "hls_propagate_barrier_scopes"},
        {clang::ParsedAttr::AS_CXX11, "xlscc::hls_propagate_barrier_scopes"}};
    Spellings = S;
  }

  bool diagAppertainsToDecl(clang::Sema& S, const clang::ParsedAttr& Attr,
                            const clang::Decl* D) const override {
    // This attribute appertains to functions only.
    if (!isa<clang::FunctionDecl>(D)) {
      S.Diag(Attr.getLoc(), clang::diag::warn_attribute_wrong_decl_type_str)
          << Attr << Attr.isRegularKeywordAttribute() << "functions";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(
      clang::Sema& S, clang::Decl* D,
      const clang::ParsedAttr& Attr) const override {
    // Attach an annotate attribute to the Decl.
    D->addAttr(clang::AnnotateAttr::Create(S.Context,
                                           "hls_propagate_barrier_scopes",
                                           nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};

static clang::ParsedAttrInfoRegistry::Add<XlsPropagateBarrierScopesAttrInfo>
    hls_propagate_barrier_scopes(
        "hls_propagate_barrier_scopes",
        "Marks a function as propagating the scopes of any barriers in its "
        "outer scope to the caller.");

class LibToolASTConsumer : public clang::ASTConsumer {
 public:
  explicit LibToolASTConsumer(clang::CompilerInstance& CI, CCParser& parser)
      : visitor_(new LibToolVisitor(CI, parser)) {}

  void HandleTranslationUnit(clang::ASTContext& Context) override {
    visitor_->TraverseDecl(Context.getTranslationUnitDecl());
  }

 private:
  std::unique_ptr<LibToolVisitor> visitor_;
};
class LibToolFrontendAction : public clang::ASTFrontendAction {
 public:
  explicit LibToolFrontendAction(CCParser& parser) : parser_(parser) {}
  void EndSourceFileAction() override;
  std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(
      clang::CompilerInstance& CI, clang::StringRef /*file*/) override {
    compiler_instance_ = &CI;
    return std::unique_ptr<clang::ASTConsumer>(
        new LibToolASTConsumer(CI, parser_));
  }
  void ExecuteAction() override { clang::ASTFrontendAction::ExecuteAction(); }

 private:
  CCParser& parser_;
  clang::CompilerInstance* compiler_instance_;
};
class DiagnosticInterceptor : public clang::TextDiagnosticPrinter {
 public:
  DiagnosticInterceptor(CCParser& translator, llvm::raw_ostream& os,
                        clang::DiagnosticOptions* diags,
                        bool OwnsOutputStream = false)
      : clang::TextDiagnosticPrinter(os, *diags, OwnsOutputStream),
        parser_(translator) {}
  void HandleDiagnostic(clang::DiagnosticsEngine::Level level,
                        const clang::Diagnostic& info) override {
    // Print the message
    clang::TextDiagnosticPrinter::HandleDiagnostic(level, info);

    if (level >= clang::DiagnosticsEngine::Level::Error) {
      llvm::SmallString<1024> str;
      info.FormatDiagnostic(str);
      parser_.libtool_visit_status_ = absl::FailedPreconditionError(str.str());
      return;
    }
  }

 private:
  CCParser& parser_;
};

CCParser::~CCParser() {
  // Allow parser and its thread to be destroyed
  if (libtool_wait_for_destruct_ != nullptr) {
    libtool_wait_for_destruct_->DecrementCount();
  }
  // Wait for it to be gone
  if (libtool_thread_ != nullptr) {
    libtool_thread_->Join();
  }
}

absl::Status CCParser::ScanFile(
    std::string_view source_filename,
    absl::Span<std::string_view> command_line_args) {
  // This function may only be called once in the lifetime of a CCParser.
  CHECK_EQ(libtool_thread_.get(), nullptr);
  CHECK_EQ(libtool_wait_for_destruct_.get(), nullptr);

  // The AST is destroyed after ToolInvocation::run() returns
  //
  // However, we want to preserve it to access it across multiple passes and
  //  various subsequent calls, such as GenerateIR().
  //
  // Therefore, ToolInvocation::Run() is executed on another thread,
  //  and the ASTFrontendAction::EndSourceFileAction() blocks it
  //  until ~CCParser(), preserving the AST.
  libtool_thread_ = std::make_unique<LibToolThread>(
      source_filename, top_class_name_, command_line_args, *this);
  libtool_wait_for_parse_ = std::make_unique<absl::BlockingCounter>(1);
  libtool_wait_for_destruct_ = std::make_unique<absl::BlockingCounter>(1);
  libtool_visit_status_ = absl::OkStatus();
  libtool_thread_->Start();
  libtool_wait_for_parse_->Wait();
  return libtool_visit_status_;
}

void CCParser::AddSourceInfoToMetadata(xlscc_metadata::MetadataOutput& output) {
  for (const auto& [path, number] : file_numbers_) {
    xlscc_metadata::SourceName* source = output.add_sources();
    source->set_path(path);
    source->set_number(number);
  }
}

void CCParser::AddSourceInfoToPackage(xls::Package& package) {
  for (const auto& [path, number] : file_numbers_) {
    package.SetFileno(xls::Fileno(number), path);
  }
}

clang::PresumedLoc CCParser::GetPresumedLoc(const clang::Stmt& stmt) {
  return sm_->getPresumedLoc(stmt.getSourceRange().getBegin());
}

xls::SourceInfo CCParser::GetLoc(const clang::Stmt& stmt) {
  return GetLoc(GetPresumedLoc(stmt));
}

clang::PresumedLoc CCParser::GetPresumedLoc(const clang::Decl& decl) {
  return sm_->getPresumedLoc(decl.getSourceRange().getBegin());
}

xls::SourceInfo CCParser::GetLoc(const clang::Decl& decl) {
  return GetLoc(GetPresumedLoc(decl));
}

xls::SourceInfo CCParser::GetLoc(const clang::Expr& expr) {
  return GetLoc(sm_->getPresumedLoc(expr.getExprLoc()));
}

xls::SourceInfo CCParser::GetLoc(const clang::PresumedLoc& loc) {
  if (!loc.isValid()) {
    return xls::SourceInfo();
  }

  const char* filename = loc.getFilename();
  if (filename == nullptr) {
    return xls::SourceInfo();
  }
  const std::string_view raw_filename(filename);

  int id = 0;
  if (auto cached = raw_filename_to_fileno_.find(raw_filename);
      cached != raw_filename_to_fileno_.end()) {
    id = cached->second;
  } else {
    if (cached_cwd_.empty()) {
      cached_cwd_ = xls::GetCurrentDirectory().value_or("__UNKNOWN_CWD__/");
    }

    const std::filesystem::path path =
        std::filesystem::path(raw_filename).lexically_proximate(cached_cwd_);
    auto [it, inserted] =
        file_numbers_.try_emplace(path.string(), next_file_number_);
    if (inserted) {
      ++next_file_number_;
    }
    id = it->second;
    raw_filename_to_fileno_.emplace(raw_filename, id);
  }

  return xls::SourceInfo(xls::SourceLocation(xls::Fileno(id),
                                             xls::Lineno(loc.getLine()),
                                             xls::Colno(loc.getColumn())));
}

std::string CCParser::LocString(const xls::SourceInfo& loc) {
  std::vector<std::string> strings;
  for (const xls::SourceLocation& location : loc.locations) {
    std::string found_str = "Unknown";
    for (const auto& it : file_numbers_) {
      if (it.second == static_cast<int>(location.fileno())) {
        found_str = it.first;
        break;
      }
    }
    strings.push_back(absl::StrFormat("%s:%i:%i", found_str,
                                      static_cast<int>(location.lineno()),
                                      static_cast<int>(location.fileno())));
  }
  return absl::StrFormat("[%s]", absl::StrJoin(strings, ", "));
}

bool CCParser::LibToolVisitFunction(clang::FunctionDecl* func) {
  if (libtool_visit_status_.ok()) {
    libtool_visit_status_ = VisitFunction(func);
  }
  return libtool_visit_status_.ok();
}

bool CCParser::LibToolVisitVarDecl(clang::VarDecl* func) {
  if (libtool_visit_status_.ok()) {
    libtool_visit_status_ = VisitVarDecl(func);
  }
  return libtool_visit_status_.ok();
}

// Scans for top-level function candidates
absl::Status CCParser::VisitFunction(const clang::FunctionDecl* funcdecl) {
  if (sm_ == nullptr) {
    sm_ = &funcdecl->getASTContext().getSourceManager();
  }

  const std::string fname = funcdecl->getNameAsString();

  // Top can't be a template function
  if (funcdecl->getTemplatedKind() !=
      clang::FunctionDecl::TemplatedKind::TK_NonTemplate) {
    return absl::OkStatus();
  }

  // Top can't be a forward declarations
  if (!funcdecl->doesThisDeclarationHaveABody()) {
    return absl::OkStatus();
  }

  const clang::AnnotateAttr* attr = funcdecl->getAttr<clang::AnnotateAttr>();

  std::string annotation;

  if (attr != nullptr) {
    annotation = attr->getAnnotation().str();
  }

  if ((annotation == "hls_top") || fname == top_function_name_) {
    if (top_function_ == nullptr) {
      top_function_ = funcdecl;
    } else if (fname == top_function_name_) {
      // Already found a function with the top name
      if (top_function_->getNameAsString() == top_function_name_) {
        return absl::AlreadyExistsError(absl::StrFormat(
            "Two top functions defined by name, at %s, previously at %s",
            LocString(GetLoc(*top_function_)), LocString(GetLoc(*funcdecl))));
      }
      // Name takes precedence over annotation
      top_function_ = funcdecl;
    } else if (annotation == "hls_top") {
      // If the name doesn't match the top, then it was annotation specified
      if (top_function_->getNameAsString() != top_function_name_) {
        return absl::AlreadyExistsError(absl::StrFormat(
            "Two top functions defined by annotation, at %s, previously at %s",
            LocString(GetLoc(*top_function_)), LocString(GetLoc(*funcdecl))));
      }
    }
  }

  return absl::OkStatus();
}

absl::Status CCParser::VisitVarDecl(const clang::VarDecl* decl) {
  const std::string name = decl->getNameAsString();

  if (name == "__xlscc_on_reset") {
    CHECK(xlscc_on_reset_ == nullptr || xlscc_on_reset_ == decl);
    xlscc_on_reset_ = decl;
  }

  return absl::OkStatus();
}

absl::StatusOr<const clang::VarDecl*> CCParser::GetXlsccOnReset() const {
  if (xlscc_on_reset_ == nullptr) {
    return absl::NotFoundError(
        "__xlscc_on_reset not found. Missing /xls_builtin.h?");
  }
  return xlscc_on_reset_;
}

LibToolThread::LibToolThread(std::string_view source_filename,
                             std::string_view top_class_name,
                             absl::Span<std::string_view> command_line_args,
                             CCParser& parser)
    : source_filename_(source_filename),
      top_class_name_(top_class_name),
      command_line_args_(command_line_args),
      parser_(parser) {}

void LibToolThread::Start() {
  thread_.emplace([this] { Run(); });
}

void LibToolThread::Join() { thread_->Join(); }

void LibToolThread::Run() {
  std::filesystem::path builtin_header_path;
  if (std::filesystem::exists(kBuiltinHeaderLoc)) {
    builtin_header_path = kBuiltinHeaderLoc;
  } else if (absl::StatusOr<std::filesystem::path> runfile =
                 xls::GetXlsRunfilePath(
                     "xls/contrib/xlscc/synth_only/xls_builtin.h");
             runfile.ok() && std::filesystem::exists(*runfile)) {
    builtin_header_path = *runfile;
  }

  std::vector<std::string> argv;
  argv.emplace_back("binary");
  argv.emplace_back("/xls_top.cc");
  bool has_synth_only_include = false;
  for (const auto& view : command_line_args_) {
    if (absl::StrContains(view, "xls/contrib/xlscc/synth_only")) {
      has_synth_only_include = true;
    }
    argv.emplace_back(view);
  }
  if (!has_synth_only_include && !builtin_header_path.empty()) {
    std::filesystem::path synth_only_dir = builtin_header_path.parent_path();
    argv.emplace_back("-isystem");
    argv.emplace_back(synth_only_dir.string());
    std::filesystem::path ac_compat_dir = synth_only_dir / "ac_compat";
    if (std::filesystem::exists(ac_compat_dir)) {
      argv.emplace_back("-isystem");
      argv.emplace_back(ac_compat_dir.string());
    }
    std::filesystem::path g3_root = synth_only_dir.parent_path()
                                        .parent_path()
                                        .parent_path()
                                        .parent_path()
                                        .parent_path();
    if (!g3_root.empty()) {
      argv.emplace_back("-isystem");
      argv.emplace_back(g3_root.string());
    }
  }
  // For xls_top.cc to include the source file
  argv.emplace_back("-I.");
  argv.emplace_back("-fsyntax-only");
  argv.emplace_back("-std=c++17");
  argv.emplace_back("-nostdinc");
  argv.emplace_back("-Wno-unused-label");
  argv.emplace_back("-Wno-constant-logical-operand");
  argv.emplace_back("-Wno-unused-but-set-variable");
  argv.emplace_back("-Wno-c++11-narrowing");
  argv.emplace_back("-Wno-conversion");
  argv.emplace_back("-Wno-missing-template-arg-list-after-template-kw");
  // Needed for ASM to work properly on ARM
  argv.emplace_back("--target=x86_64-linux-android");

  llvm::IntrusiveRefCntPtr<clang::FileManager> libtool_files;

  std::unique_ptr<LibToolFrontendAction> libtool_action(
      new LibToolFrontendAction(parser_));

  llvm::IntrusiveRefCntPtr<llvm::vfs::InMemoryFileSystem> mem_fs(
      new llvm::vfs::InMemoryFileSystem);
  if (llvm::ErrorOr<std::string> cwd =
          llvm::vfs::getRealFileSystem()->getCurrentWorkingDirectory()) {
    mem_fs->setCurrentWorkingDirectory(*cwd);
  }
  CHECK(!builtin_header_path.empty())
      << "Could not locate xls_builtin.h on disk or in runfiles; ensure "
         ":synth_only_headers is in data deps";
  absl::StatusOr<std::string> builtin_content =
      xls::GetFileContents(builtin_header_path);
  CHECK_OK(builtin_content.status());
  mem_fs->addFile("/xls_builtin.h", 0,
                  llvm::MemoryBuffer::getMemBufferCopy(*builtin_content));

  // Inject an instantiation to make Clang parse the constructor bodies
  std::string top_class_inst_injection = top_class_name_.empty()
                                             ? ""
                                             : absl::StrFormat(R"(
namespace {
// Avoid unused variable warnings
void __xlscc_top_class_instance_ref2();
void __xlscc_top_class_instance_ref() {
  %s inst;
  (void)inst;
  __xlscc_top_class_instance_ref2();
}
void __xlscc_top_class_instance_ref2() {
  __xlscc_top_class_instance_ref();
}
}  // namespace
)",
                                                               top_class_name_);

  const std::string top_src =
      absl::StrFormat(R"(
#include "/xls_builtin.h"
#include "%s"
%s
          )",
                      source_filename_, top_class_inst_injection);

  mem_fs->addFile("/xls_top.cc", 0, llvm::MemoryBuffer::getMemBuffer(top_src));

  llvm::IntrusiveRefCntPtr<llvm::vfs::OverlayFileSystem> overlay_fs(
      new llvm::vfs::OverlayFileSystem(llvm::vfs::getRealFileSystem()));

  overlay_fs->pushOverlay(mem_fs);

  libtool_files =
      new clang::FileManager(clang::FileSystemOptions(), overlay_fs);

  std::unique_ptr<clang::tooling::ToolInvocation> libtool_inv(
      new clang::tooling::ToolInvocation(argv, std::move(libtool_action),
                                         libtool_files.get()));

  clang::DiagnosticOptions diag_opts;
  DiagnosticInterceptor diag_print(parser_, llvm::errs(), &diag_opts);
  libtool_inv->setDiagnosticConsumer(&diag_print);

  // Errors are extracted via DiagnosticInterceptor,
  //  since we block in run() until ~CCParser()
  (void)libtool_inv->run();
}

void LibToolFrontendAction::EndSourceFileAction() {
  // ToolInvocation::run() from returning until ~CCParser()
  parser_.libtool_wait_for_parse_->DecrementCount();
  parser_.libtool_wait_for_destruct_->Wait();
}

absl::StatusOr<std::string> CCParser::GetEntryFunctionName() const {
  if (top_function_ == nullptr) {
    return absl::NotFoundError("No top function found");
  }
  return top_function_->getNameAsString();
}

absl::Status CCParser::SelectTop(std::string_view top_function_name,
                                 std::string_view top_class_name) {
  top_function_name_ = top_function_name;
  top_class_name_ = top_class_name;
  return absl::OkStatus();
}

absl::StatusOr<const clang::FunctionDecl*> CCParser::GetTopFunction() const {
  if (top_function_ == nullptr) {
    return absl::NotFoundError("No top function found");
  }
  return top_function_;
}

}  // namespace xlscc
