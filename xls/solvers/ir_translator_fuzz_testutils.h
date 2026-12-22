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

#ifndef XLS_SOLVERS_IR_TRANSLATOR_FUZZ_TESTUTILS_H_
#define XLS_SOLVERS_IR_TRANSLATOR_FUZZ_TESTUTILS_H_

#include <cstdint>
#include <memory>

#include "xls/common/fuzzing/fuzztest.h"
#include "xls/ir/package.h"
#include "xls/solvers/solver.h"

namespace xls::solvers {

// Returns a FuzzTest domain producing packages suitable for solver IR
// translation equivalence fuzzing (excluding nondeterministic mulp ops and
// side-effect ops not translated by SMT solvers).
fuzztest::Domain<std::shared_ptr<Package>> SolverTranslationFuzzDomain(
    int64_t max_param_bits = 8);

// Exhaustively evaluates the top function of `package` with `InterpretFunction`
// over all `2^num_inputs` input assignments (requiring `num_inputs <=
// max_param_bits`), inlines any callees, and asserts that `solver` proves exact
// input-output equivalence against the interpreter.
void CheckSolverTranslationMatchesInterpreter(std::shared_ptr<Package> package,
                                              Solver& solver,
                                              int64_t max_param_bits = 8);

}  // namespace xls::solvers

#endif  // XLS_SOLVERS_IR_TRANSLATOR_FUZZ_TESTUTILS_H_
