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

#include "xls/dslx/get_conversion_records.h"

#include <cstdint>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/optional_ref.h"
#include "xls/common/attribute_data.h"
#include "xls/common/status/ret_check.h"
#include "xls/common/status/status_macros.h"
#include "xls/dslx/conversion_record.h"
#include "xls/dslx/frontend/ast.h"
#include "xls/dslx/frontend/ast_node_visitor_with_default.h"
#include "xls/dslx/frontend/ast_utils.h"
#include "xls/dslx/frontend/builtin_stubs_utils.h"
#include "xls/dslx/frontend/module.h"
#include "xls/dslx/frontend/proc_id.h"
#include "xls/dslx/interp_value.h"
#include "xls/dslx/type_system/parametric_env.h"
#include "xls/dslx/type_system/type_info.h"
#include "xls/public/status_macros.h"

namespace xls::dslx {

namespace {

// Makes the conversion record from the pieces.
absl::StatusOr<ConversionRecord> MakeConversionRecord(
    Function* f, Module* m, TypeInfo* type_info, const ParametricEnv& bindings,
    std::optional<ProcId> proc_id, bool is_top,
    std::unique_ptr<ConversionRecord> config_record = nullptr,
    std::optional<InterpValue> init_value = std::nullopt) {
  return ConversionRecord::Make(f, m, type_info, bindings, proc_id, is_top,
                                std::move(config_record),
                                std::move(init_value));
}

// Variant for a `ProcDef` as opposed to a legacy `Proc`.
absl::StatusOr<ConversionRecord> MakeConversionRecord(
    const ProcDef* p, ProcId proc_id, bool top,
    const ProcInitializerWithTypeInfo& canonical_initializer) {
  std::optional<Function*> next_fn = GetProcNextFunction(p);
  XLS_RET_CHECK(next_fn.has_value());

  // TODO: https://github.com/google/xls/issues/4125 - We are only using the
  // "config record" here as a place to store the TypeInfo for the constructor.
  // Legacy procs need more of the record. We should get rid of the separate
  // config record concept once we get rid of legacy procs.
  XLS_ASSIGN_OR_RETURN(
      ConversionRecord config_record,
      ConversionRecord::Make(*next_fn, p->owner(),
                             canonical_initializer.constructor_type_info,
                             canonical_initializer.constructor_env, proc_id,
                             false, nullptr, std::nullopt, p));

  return ConversionRecord::Make(
      *next_fn, p->owner(), canonical_initializer.next_type_info,
      canonical_initializer.constructor_env, proc_id, top,
      std::make_unique<ConversionRecord>(std::move(config_record)),
      /*init_value=*/canonical_initializer.initializer, p);
}

// An AstNodeVisitor that creates ConversionRecords from appropriate AstNodes
// like Function, QuickCheck, Proc, etc.
class ConversionRecordVisitor : public AstNodeRecursiveVisitor {
 public:
  ConversionRecordVisitor(
      Module* module, TypeInfo* type_info, bool include_tests,
      ProcIdFactory* proc_id_factory, AstNode* top,
      std::optional<ResolvedProcAlias> resolved_proc_alias,
      std::vector<ConversionRecord>& records,
      absl::flat_hash_set<const Invocation*>& processed_invocations)
      : module_(module),
        type_info_(type_info),
        include_tests_(include_tests),
        proc_id_factory_(proc_id_factory),
        top_(top),
        resolved_proc_alias_(resolved_proc_alias),
        records_(records),
        processed_invocations_(processed_invocations) {}

  absl::Status VisitProcFunctionsWithSeparateTypeInfos(
      Module* owner, const Function* config_function,
      TypeInfo* config_type_info, const Function* next_function,
      TypeInfo* next_type_info) {
    // Get conversion records from invocations in this proc's "config"
    // "next" functions and add to our list of records. Don't use Accept
    // because that will run HandleFunction, which ignores "config" and
    // "next" functions.
    ConversionRecordVisitor config_visitor(
        owner, config_type_info, include_tests_, proc_id_factory_, top_,
        resolved_proc_alias_, records_, processed_invocations_);
    XLS_RETURN_IF_ERROR(config_visitor.DefaultHandler(config_function));

    ConversionRecordVisitor next_visitor(
        owner, next_type_info, include_tests_, proc_id_factory_, top_,
        resolved_proc_alias_, records_, processed_invocations_);
    return next_visitor.DefaultHandler(next_function);
  }

  absl::StatusOr<ConversionRecord> SpawnDataToConversionRecord(
      const SpawnData& spawn, ProcId proc_id) {
    VLOG(5) << "Making conversion record for SpawnData with proc: "
            << spawn.proc->identifier() << "; env: " << spawn.env.ToString()
            << "; init: " << spawn.init_value.ToHumanString()
            << "; config TI: " << std::hex << spawn.config_type_info
            << "; next TI: " << spawn.next_type_info;

    XLS_RETURN_IF_ERROR(VisitProcFunctionsWithSeparateTypeInfos(
        spawn.proc->owner(), &spawn.proc->config(), spawn.config_type_info,
        &spawn.proc->next(), spawn.next_type_info));

    XLS_ASSIGN_OR_RETURN(
        ConversionRecord config_record,
        MakeConversionRecord(&spawn.proc->config(), spawn.proc->owner(),
                             spawn.config_type_info, spawn.env, proc_id,
                             /*is_top=*/false));
    XLS_ASSIGN_OR_RETURN(
        ConversionRecord next_record,
        MakeConversionRecord(
            &spawn.proc->next(), spawn.proc->owner(), spawn.next_type_info,
            spawn.env, proc_id,
            /*is_top=*/&spawn.proc->next() == top_,
            std::make_unique<ConversionRecord>(std::move(config_record)),
            spawn.init_value));
    return next_record;
  }

  TypeInfo* GetTypeInfo(const AstNode* node) { return type_info_; }

  absl::Status HandleConditional(const Conditional* expr) override {
    if (expr->IsConst()) {
      XLS_ASSIGN_OR_RETURN(InterpValue test_value,
                           GetTypeInfo(expr)->GetConstExpr(expr->test()));
      if (test_value.IsTrue()) {
        XLS_RETURN_IF_ERROR(DefaultHandler(expr->consequent()));
      } else {
        XLS_RETURN_IF_ERROR(DefaultHandler(ToExprNode(expr->alternate())));
      }
      return absl::OkStatus();
    }

    return DefaultHandler(expr);
  }

  // Generates a conversion record for the given function if it is a real
  // function (not parametric or compiler-derived) that has no incoming calls
  // known to `type_info_`. Also traverses such functions to ensure that
  // outgoing calls are processed. The point is not to exclude real functions
  // with no DSLX calls from IR conversion. The ones that do have DSLX calls are
  // dealt with in `HandleInvocation`.
  absl::Status HandleFunction(const Function* f) override {
    VLOG(5) << "HandleFunction " << f->ToString();
    if (f->IsParametric() || f->IsInProc() ||
        f->IsFunctionOnParametricStruct()) {
      // TODO: https://github.com/google/xls/issues/1029 - remove module-level
      // proc functions.
      VLOG(5) << "Skipping function " << f->identifier()
              << " during AST traversal because it needs to be processed in an "
                 "invocation context.";
      return absl::OkStatus();
    }

    if (!include_tests_ && IsTestFn(f)) {
      VLOG(5) << "include_tests_ is false; skipping test function "
              << f->identifier();
      return absl::OkStatus();
    }

    if (GetAttribute(f, AttributeKind::kTabulateRowMdFn).has_value()) {
      VLOG(5) << "Skipping #[tabulate] row_md_fn function " << f->identifier();
      return absl::OkStatus();
    }

    // `ProcDef` functions are traversed by `HandleProcDef` without invoking
    // `HandleFunction` on them. If we were to traverse them here (e.g. in the
    // context of the traversal of the Impl), we would generate duplicates that
    // even `RemoveDuplicates` would not correctly rectify (it de-dups procs at
    // the proc level).
    if (std::optional<const StructDefBase*> target_struct =
            f->GetTargetStruct();
        target_struct.has_value() &&
        (*target_struct)->kind() == AstNodeKind::kProcDef) {
      VLOG(5) << "Skipping proc function: " << f->ToString();
      return absl::OkStatus();
    }

    return HandleFunctionInternal(f, ParametricEnv{},
                                  /*handle_for_invocation=*/false);
  }

  // Handles all non-proc functions. For parametric functions, we only get here
  // via `HandleInvocation`, the visitor must have a `type_info_` from the
  // invocation, and the `env` passed in must also be from the invocation. For
  // non-parametric, standalone functions, the `env` should be empty and the
  // `type_info_` on the visitor can be the root one.
  absl::Status HandleFunctionInternal(const Function* f,
                                      const ParametricEnv& env,
                                      bool handle_for_invocation) {
    XLS_RET_CHECK(module_ == f->owner());
    XLS_RET_CHECK(!f->IsInProc());
    if (f->IsParametric() || f->IsFunctionOnParametricStruct()) {
      XLS_RET_CHECK(!env.empty());
      XLS_RET_CHECK_NE(type_info_->GetRoot(), type_info_);
    } else {
      XLS_RET_CHECK(env.empty());
    }

    std::vector<InvocationCalleeData> calls =
        type_info_->GetUniqueInvocationCalleeData(f);
    if (f->IsCompilerDerived() && calls.empty() && !handle_for_invocation) {
      std::string f_name = f->identifier();
      if (f->impl().has_value()) {
        f_name =
            absl::StrCat((*f->impl())->struct_ref()->ToString(), "::", f_name);
      }
      VLOG(5) << "No calls to derived function " << f_name << " in TI "
              << type_info_->name() << "; not traversing for dependencies.";
      return absl::OkStatus();
    }

    // Process the child nodes first, so that function invocations or proc
    // spawns that _we_ make are added to the list _before us_. This only
    // matters to invocations to functions outside our module; functions inside
    // our module should have already been added to the list.
    XLS_RETURN_IF_ERROR(DefaultHandler(f));

    if (f->IsParametric() && !include_tests_) {
      absl::Status only_test = CheckIfCalledOnlyFromTestCode(
          type_info_, calls, /*is_proc=*/false, f->identifier());
      if (!only_test.ok()) {
        // Just skip it if this parametric function is only called from within
        // tests and tests were not requested.
        VLOG(4) << only_test.message();
        return absl::OkStatus();
      }
    }
    if (!f->IsParametric() && calls.empty()) {
      // We can still convert this function even though it's never been called.
      // Make sure we are using the right type info for imported functions.
      TypeInfo* invocation_ti = GetTypeInfo(f);
      VLOG(5) << "Processing fn " << f->ToString() << " with TI "
              << invocation_ti->name();
      XLS_ASSIGN_OR_RETURN(ConversionRecord cr,
                           MakeConversionRecord(const_cast<Function*>(f),
                                                f->owner(), invocation_ti,
                                                /*bindings=*/env,
                                                /*proc_id=*/std::nullopt,
                                                /*is_top=*/f == top_));
      records_.push_back(std::move(cr));
    }
    return absl::OkStatus();
  }

  absl::Status HandleInvocation(const Invocation* invocation) override {
    TypeInfo* invocation_owner_ti = GetTypeInfo(invocation);
    if (!processed_invocations_.insert(invocation).second) {
      return absl::OkStatus();
    }
    if (invocation_owner_ti->IsSumConstructor(invocation)) {
      // Constructors have no function call record, but calls inside their
      // payloads still contribute conversion dependencies.
      return DefaultHandler(invocation);
    }
    VLOG(5) << "HandleInvocation " << invocation->ToString();
    std::vector<InvocationCalleeData> calls =
        invocation_owner_ti->GetUniqueInvocationCalleeData(invocation);
    XLS_RET_CHECK(!calls.empty())
        << " no root invocation data for " << invocation->ToString() << " in "
        << module_->name();

    for (const InvocationCalleeData& call : calls) {
      VLOG(5) << "Processing call to " << call.callee->identifier()
              << " with bindings: " << call.callee_bindings.ToString();
      if (call.callee == nullptr || IsBuiltin(call.callee)) {
        return DefaultHandler(invocation);
      }

      // Use a visitor for the callee's module and with the specific TypeInfo
      // for the call. Even if the function is in the same module, the TypeInfo
      // may be different than the one the current visitor has.
      ConversionRecordVisitor visitor(
          call.callee->owner(), call.derived_type_info, include_tests_,
          proc_id_factory_, top_, resolved_proc_alias_, records_,
          processed_invocations_);

      XLS_RETURN_IF_ERROR(visitor.HandleFunctionInternal(
          call.callee, call.callee_bindings, /*handle_for_invocation=*/true));

      VLOG(5) << "Processing invocation " << invocation->ToString();
      XLS_ASSIGN_OR_RETURN(
          ConversionRecord cr,
          MakeConversionRecord(
              const_cast<Function*>(call.callee), call.callee->owner(),
              call.derived_type_info, call.callee_bindings,
              /*proc_id=*/std::nullopt,
              // Parametric functions can never be top.
              /*is_top=*/!call.callee->IsParametric() && call.callee == top_));
      records_.push_back(std::move(cr));
    }
    // Process the children, specifically, to find invocations in parameters.
    return DefaultHandler(invocation);
  }

  absl::Status HandleMatch(const Match* expr) override {
    if (expr->IsConst()) {
      XLS_ASSIGN_OR_RETURN(uint32_t arm_id,
                           type_info_->GetArmSelectionResult(expr));
      MatchArm* arm = expr->arms()[arm_id];
      return arm->expr()->Accept(this);
    }

    return DefaultHandler(expr);
  }

  absl::Status HandleSpawn(const Spawn* spawn) override {
    VLOG(5) << "HandleSpawn " << spawn->ToString();
    Invocation* invocation = spawn->config();

    TypeInfo* spawn_owner_ti = GetTypeInfo(spawn);
    auto invocation_data = spawn_owner_ti->GetInvocationData(invocation);
    XLS_RET_CHECK(invocation_data.has_value())
        << " no invocation data for " << invocation->ToString();

    const Function* config_fn = invocation_data->callee();
    XLS_RET_CHECK(config_fn->proc().has_value());
    Proc* proc = config_fn->proc().value();
    if (config_fn->owner() == module_) {
      return proc->Accept(this);
    }

    // Proc is outside this module; get additional conversion records from
    // its spawning and add to our list of records.
    ConversionRecordVisitor visitor(config_fn->owner(), GetTypeInfo(config_fn),
                                    include_tests_, proc_id_factory_, top_,
                                    resolved_proc_alias_, records_,
                                    processed_invocations_);
    XLS_RETURN_IF_ERROR(proc->Accept(&visitor));
    return absl::OkStatus();
  }

  absl::Status HandleConstFor(const ConstFor* expr) override {
    VLOG(5) << "HandleConstFor " << expr->ToString();

    std::vector<Expr*> unrolled = type_info_->GetAllUnrolledLoops(expr);
    for (const auto& expr : unrolled) {
      XLS_RETURN_IF_ERROR(expr->Accept(this));
    }
    return absl::OkStatus();
  }

  absl::Status HandleTestFunction(const TestFunction* tf) override {
    if (!include_tests_) {
      VLOG(5) << "include_tests_ is false; skipping HandleTestFunction "
              << tf->ToString();
      return absl::OkStatus();
    }
    VLOG(5) << "HandleTestFunction " << tf->ToString();
    return DefaultHandler(tf);
  }

  absl::Status HandleQuickCheck(const QuickCheck* qc) override {
    VLOG(5) << "HandleQuickCheck " << qc->ToString();
    Function* f = qc->fn();
    XLS_RET_CHECK(!f->IsParametric()) << f->ToString();
    return DefaultHandler(qc);
  }

  absl::Status HandleProcDef(const ProcDef* p) override {
    VLOG(5) << "HandleProcDef " << p->ToString();

    std::optional<Function*> next_fn = GetProcNextFunction(p);
    XLS_RET_CHECK(next_fn.has_value());

    if (!include_tests_ && IsTestProcDef(p)) {
      VLOG(5) << "include_tests_ is false; skipping test ProcDef "
              << p->identifier();
      return absl::OkStatus();
    }

    TypeInfo* proc_owner_ti = GetTypeInfo(p);
    XLS_ASSIGN_OR_RETURN(
        std::vector<ProcInitializerWithTypeInfo> canonical_initializers,
        proc_owner_ti->GetCanonicalProcInitializers(p));
    if (p->IsParametric() && canonical_initializers.empty()) {
      VLOG(5) << "No calls to parametric proc " << p->name_def()->ToString();
      return absl::OkStatus();
    }

    for (const ProcInitializerWithTypeInfo& canonical_initializer :
         canonical_initializers) {
      if (!include_tests_ && top_ != *next_fn &&
          canonical_initializer.test_only) {
        continue;
      }

      XLS_ASSIGN_OR_RETURN(
          std::vector<InterpValue> spawns,
          canonical_initializer.constructor_type_info->GetProcDefSpawnsFrom(p));
      for (const InterpValue& external_initializer : spawns) {
        const ProcDef* spawnee =
            external_initializer.GetProcInitializerOrDie().proc_def();

        // Get additional conversion records from the spawned proc and add to
        // our list of records.
        XLS_ASSIGN_OR_RETURN(
            ProcInitializerWithTypeInfo spawnee_canonical_initializer,
            proc_owner_ti->GetCanonicalProcInitializer(external_initializer));
        ConversionRecordVisitor visitor(
            spawnee->owner(), spawnee_canonical_initializer.next_type_info,
            include_tests_, proc_id_factory_, top_, resolved_proc_alias_,
            records_, processed_invocations_);
        XLS_RETURN_IF_ERROR(spawnee->Accept(&visitor));
      }

      VLOG(5)
          << "Making conversion record for canonical initializer of ProcDef: "
          << canonical_initializer.initializer.ToString()
          << " with constructor TI "
          << canonical_initializer.constructor_type_info->name()
          << " and next() TI " << canonical_initializer.next_type_info->name();

      ConversionRecordVisitor next_visitor(
          p->owner(), canonical_initializer.next_type_info, include_tests_,
          proc_id_factory_, top_, resolved_proc_alias_, records_,
          processed_invocations_);
      XLS_RETURN_IF_ERROR(next_visitor.DefaultHandler(*next_fn));

      XLS_ASSIGN_OR_RETURN(
          ConversionRecord cr,
          MakeConversionRecord(p, proc_id_factory_->CreateProcId(p),
                               /*top=*/top_ == *next_fn,
                               canonical_initializer));
      records_.push_back(std::move(cr));
    }

    return absl::OkStatus();
  }

  absl::Status HandleProc(const Proc* p) override {
    VLOG(5) << "HandleProc " << p->ToString();
    const Function* next_fn = &p->next();
    // Traversing parametric procs is done later with proper
    // type infos for proc's "config" and "next" functions separately.
    if (!p->IsParametric()) {
      // Handle any calls inside function bodies.
      XLS_RETURN_IF_ERROR(DefaultHandler(next_fn));
      // This is required in order to process cross-module spawns; otherwise it
      // will never add procs from imported modules to the list of functions to
      // convert.
      XLS_RETURN_IF_ERROR(DefaultHandler(&p->config()));
    }

    ProcId proc_id = proc_id_factory_->CreateProcId(
        /*parent=*/std::nullopt, const_cast<Proc*>(p),
        /*count_as_new_instance=*/false);
    if (top_ == next_fn && resolved_proc_alias_.has_value()) {
      XLS_RETURN_IF_ERROR(VisitProcFunctionsWithSeparateTypeInfos(
          top_->owner(), &p->config(), resolved_proc_alias_->config_type_info,
          &p->next(), resolved_proc_alias_->next_type_info));

      proc_id.alias_name = resolved_proc_alias_->name;
      XLS_ASSIGN_OR_RETURN(
          ConversionRecord config_record,
          MakeConversionRecord(
              const_cast<Function*>(&p->config()), top_->owner(),
              resolved_proc_alias_->config_type_info, resolved_proc_alias_->env,
              proc_id, /*is_top=*/false));
      // TODO: Set up the initial value
      XLS_ASSIGN_OR_RETURN(
          ConversionRecord next_record,
          MakeConversionRecord(
              const_cast<Function*>(&p->next()), top_->owner(),
              resolved_proc_alias_->next_type_info, resolved_proc_alias_->env,
              proc_id, /*is_top=*/true,
              std::make_unique<ConversionRecord>(std::move(config_record))));
      records_.push_back(std::move(next_record));
      return absl::OkStatus();
    }

    TypeInfo* proc_owner_ti = GetTypeInfo(p);
    XLS_ASSIGN_OR_RETURN(std::vector<SpawnData> spawn_data,
                         proc_owner_ti->GetUniqueSpawns(p));
    if (p->IsParametric() && spawn_data.empty()) {
      VLOG(5) << "No calls to parametric proc " << p->name_def()->ToString();
      return absl::OkStatus();
    }
    for (const SpawnData& spawn : spawn_data) {
      if (!include_tests_ && (spawn.test || spawn.proc->is_test_utility())) {
        VLOG(4) << "Parametric proc `" << p->identifier()
                << "` is only called from test code, but test conversion is "
                   "disabled.";
        continue;
      }

      XLS_ASSIGN_OR_RETURN(ConversionRecord cr,
                           SpawnDataToConversionRecord(spawn, proc_id));
      records_.push_back(std::move(cr));
    }
    if (spawn_data.empty() && (top_ == next_fn || !p->IsParametric())) {
      // "top" procs won't have spawns referencing them so they won't
      // otherwise be added to the list, so we have to manually do it here.

      // Similarly, if a proc is not parametric, while it might not have any
      // spawns, we still want to convert it.

      // Get the initial value for this proc; since there might not be a spawn,
      // there isn't SpawnData for it.
      Expr* init_body = p->init().body();

      XLS_ASSIGN_OR_RETURN(InterpValue initial_value,
                           proc_owner_ti->GetConstExpr(init_body));

      VLOG(5) << "HandleProc: initial element "
              << initial_value.ToHumanString();
      if (top_ == nullptr) {
        // Pick this proc/function as top if there isn't one already.
        top_ = const_cast<Function*>(next_fn);
      }
      // TODO: Get config record, because it may be needed for function
      // converter.
      XLS_ASSIGN_OR_RETURN(
          ConversionRecord cr,
          MakeConversionRecord(const_cast<Function*>(next_fn), p->owner(),
                               proc_owner_ti,
                               /*bindings=*/ParametricEnv(), proc_id,
                               /*is_top=*/top_ == next_fn,
                               /*config_record=*/nullptr, initial_value));
      records_.push_back(std::move(cr));
      return absl::OkStatus();
    }
    return DefaultHandler(p);
  }

  absl::Status HandleTestProc(const TestProc* tp) override {
    if (!include_tests_) {
      VLOG(5) << "include_tests_ is false; skipping HandleTestProc "
              << tp->ToString();
      return absl::OkStatus();
    }
    VLOG(5) << "HandleTestProc " << tp->ToString();
    return DefaultHandler(tp);
  }

#define OK_HANDLER(TYPE) \
  absl::Status Handle##TYPE(const TYPE*) override { return absl::OkStatus(); }

  // These may have (built-in) function invocations in parametric expressions,
  // but they shouldn't be added to the list of functions to convert, since
  // they are required to be constexprs. So instead of calling DefaultHandler,
  // which would process the invocations, just return OK.

  // keep-sorted start
  OK_HANDLER(ConstAssert)
  OK_HANDLER(EnumDef)
  OK_HANDLER(ParametricBinding)
  OK_HANDLER(StructDef)
  OK_HANDLER(TypeAlias)
  // keep-sorted end
#undef DEFAULT_HANDLE

 private:
  absl::Status CheckIfCalledOnlyFromTestCode(
      TypeInfo* type_info, const std::vector<InvocationCalleeData>& calls,
      bool is_proc, std::string_view identifier) {
    bool called_from_outside_test = false;
    for (auto& callee_data : calls) {
      absl::optional_ref<const InvocationData> invocation_data =
          type_info->GetInvocationData(callee_data.invocation);
      XLS_RET_CHECK(invocation_data.has_value())
          << " no root invocation data for "
          << callee_data.invocation->ToString();
      if (!IsTestFn(invocation_data->caller())) {
        called_from_outside_test = true;
        break;
      }
    }
    if (!called_from_outside_test) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Parametric %s `%s` is only called from test code, but "
          "test conversion is disabled.",
          is_proc ? "proc" : "function", identifier));
    }
    return absl::OkStatus();
  }
  Module* const module_;
  TypeInfo* const type_info_;
  const bool include_tests_;
  ProcIdFactory* const proc_id_factory_;
  AstNode* top_;

  // The proc alias that was used to specify the top proc, if any.
  std::optional<ResolvedProcAlias> resolved_proc_alias_;

  std::vector<ConversionRecord>& records_;
  absl::flat_hash_set<const Invocation*>& processed_invocations_;
};

}  // namespace

// Filters duplicate conversion records from the given vector and returns a new
// vector without duplicates.
std::vector<ConversionRecord> RemoveDuplicates(
    std::vector<ConversionRecord>& ready) {
  absl::flat_hash_set<std::pair<Function*, ParametricEnv>> fn_records;
  absl::btree_set<InterpValue> proc_def_records;
  std::vector<ConversionRecord> result;
  for (auto& record : ready) {
    if (record.proc_def().has_value() && record.init_value().has_value()) {
      // Note that the init value of the `ConversionRecord` for a `ProcDef` is a
      // `ProcInitializer`, which encapsulates both which proc it is and what
      // it's initialized with.
      CHECK(record.init_value()->IsProcInitializer());
      if (proc_def_records.insert(*record.init_value()).second) {
        result.push_back(std::move(record));
      }
    } else if (fn_records.emplace(record.f(), record.parametric_env()).second) {
      result.push_back(std::move(record));
    }
  }
  return result;
}

absl::StatusOr<std::vector<ConversionRecord>> GetConversionRecords(
    Module* module, TypeInfo* type_info, bool include_tests) {
  ProcIdFactory proc_id_factory;
  std::vector<ConversionRecord> records;
  absl::flat_hash_set<const Invocation*> processed_invocations;
  ConversionRecordVisitor visitor(
      module, type_info, include_tests, &proc_id_factory, /*top=*/nullptr,
      /*resolved_proc_alias=*/std::nullopt, records, processed_invocations);
  XLS_RETURN_IF_ERROR(module->Accept(&visitor));

  return RemoveDuplicates(records);
}

absl::StatusOr<std::vector<ConversionRecord>> GetConversionRecordsForEntry(
    std::variant<Proc*, Function*, ProcDef*> entry, TypeInfo* type_info,
    std::optional<ResolvedProcAlias> resolved_proc_alias) {
  ProcIdFactory proc_id_factory;
  std::vector<ConversionRecord> records;
  absl::flat_hash_set<const Invocation*> processed_invocations;
  AstNode* visit_target = ToAstNode(entry);
  Module* m = visit_target->owner();
  Function* top_fn = nullptr;
  TypeInfo* visitor_ti = type_info;

  if (std::holds_alternative<Function*>(entry)) {
    XLS_RET_CHECK(!resolved_proc_alias.has_value());
    top_fn = std::get<Function*>(entry);
  } else if (std::holds_alternative<Proc*>(entry)) {
    Proc* p = std::get<Proc*>(entry);
    XLS_ASSIGN_OR_RETURN(TypeInfo * new_ti,
                         type_info->GetTopLevelProcTypeInfo(p));
    visitor_ti = new_ti;
    top_fn = &p->next();
    visit_target = p;
  } else {
    XLS_RET_CHECK(!resolved_proc_alias.has_value());
    ProcDef* p = std::get<ProcDef*>(entry);
    std::optional<Function*> next_fn = GetProcNextFunction(p);
    XLS_RET_CHECK(next_fn.has_value())
        << "There should be either a user-written next function or a trivial "
           "one generated within the compiler.";
    top_fn = *next_fn;
    visit_target = p;
  }

  // We are only ever called for tests, so we set include_tests to true,
  // and make sure that this proc's next function is top.
  ConversionRecordVisitor visitor(m, visitor_ti, /*include_tests=*/true,
                                  &proc_id_factory, top_fn, resolved_proc_alias,
                                  records, processed_invocations);
  XLS_RETURN_IF_ERROR(visit_target->Accept(&visitor));
  return RemoveDuplicates(records);
}
}  // namespace xls::dslx
