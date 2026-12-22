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

#include "xls/solvers/ir_translator_fuzz_testutils.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xls/common/fuzzing/fuzztest.h"
#include "xls/common/status/matchers.h"
#include "xls/fuzzer/ir_fuzzer/fuzz_program.pb.h"
#include "xls/fuzzer/ir_fuzzer/ir_fuzz_domain.h"
#include "xls/interpreter/function_interpreter.h"
#include "xls/ir/bits.h"
#include "xls/ir/events.h"
#include "xls/ir/function.h"
#include "xls/ir/nodes.h"
#include "xls/ir/op.h"
#include "xls/ir/package.h"
#include "xls/ir/type.h"
#include "xls/ir/value.h"
#include "xls/ir/value_flattening.h"
#include "xls/passes/dfe_pass.h"
#include "xls/passes/inlining_pass.h"
#include "xls/passes/optimization_pass.h"
#include "xls/passes/pass_base.h"
#include "xls/solvers/prover_matchers.h"
#include "xls/solvers/solver.h"

namespace xls::solvers {

fuzztest::Domain<std::shared_ptr<Package>> SolverTranslationFuzzDomain(
    int64_t max_param_bits) {
  return PackageDomainBuilder()
      .WithParamBits(max_param_bits)
      .WithoutOperations({// Mulp partial products are nondeterministic.
                          Op::kSMulp, Op::kUMulp,
                          // Side-effect ops are not translated.
                          Op::kCover, Op::kAssert, Op::kTrace})
      .WithCombineListMethod(CombineListMethod::TUPLE_LIST_METHOD)
      .Build();
}

void CheckSolverTranslationMatchesInterpreter(std::shared_ptr<Package> package,
                                              Solver& solver,
                                              int64_t max_param_bits) {
  OptimizationCompoundPass pass("inline_pass", "inline_pass");
  pass.Add<InliningPass>();
  pass.Add<DeadFunctionEliminationPass>();
  PassResults pass_res;
  OptimizationContext ctx;
  XLS_ASSERT_OK(pass.Run(package.get(), {}, &pass_res, ctx).status());

  XLS_ASSERT_OK_AND_ASSIGN(Function * func, package->GetTopAsFunction());
  int64_t num_inputs = 0;
  for (Param* param : func->params()) {
    num_inputs += param->GetType()->GetFlatBitCount();
  }
  ASSERT_LE(num_inputs, max_param_bits) << func->DumpIr();

  XLS_ASSERT_OK_AND_ASSIGN(std::unique_ptr<SolverInstance> instance,
                           solver.CreateSolverInstance(func));

  for (int64_t i = 0; i < (int64_t{1} << num_inputs); ++i) {
    Bits all_input_bits = UBits(i, num_inputs);
    int64_t bit_offset = 0;
    std::vector<Value> arg_values;
    arg_values.reserve(func->params().size());
    std::vector<PredicateOfNode> assumptions;
    assumptions.reserve(func->params().size());
    for (Param* param : func->params()) {
      Type* param_type = param->GetType();
      int64_t width = param_type->GetFlatBitCount();
      Bits param_bits = all_input_bits.Slice(bit_offset, width);
      bit_offset += width;
      XLS_ASSERT_OK_AND_ASSIGN(Value val,
                               UnflattenBitsToValue(param_bits, param_type));
      assumptions.push_back({param, Predicate::IsEqualTo(val)});
      arg_values.push_back(std::move(val));
    }
    XLS_ASSERT_OK_AND_ASSIGN(InterpreterResult<Value> interp_res,
                             InterpretFunction(func, arg_values));
    XLS_ASSERT_OK_AND_ASSIGN(
        ProverResult prove_res,
        instance->TryProve(func->return_value(),
                           Predicate::IsEqualTo(std::move(interp_res.value)),
                           assumptions));
    if (std::holds_alternative<ProvenFalse>(prove_res)) {
      EXPECT_THAT(prove_res, IsProvenTrue()) << func->DumpIr(
          CounterExampleAnnotator(std::get<ProvenFalse>(prove_res)));
      return;
    }
    ASSERT_THAT(prove_res, IsProvenTrue()) << func->DumpIr();
  }
}

}  // namespace xls::solvers
