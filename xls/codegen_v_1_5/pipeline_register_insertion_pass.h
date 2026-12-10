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

#ifndef XLS_CODEGEN_V_1_5_PIPELINE_REGISTER_INSERTION_PASS_H_
#define XLS_CODEGEN_V_1_5_PIPELINE_REGISTER_INSERTION_PASS_H_

#include <string_view>

#include "absl/status/statusor.h"
#include "xls/codegen/concurrent_stage_groups.h"
#include "xls/codegen_v_1_5/block_conversion_pass.h"
#include "xls/ir/block.h"
#include "xls/ir/package.h"
#include "xls/passes/pass_base.h"

namespace xls::codegen {

class PipelineRegisterInsertionPass : public BlockConversionPass {
 public:
  static constexpr std::string_view kName = "pipeline_register_insertion";

  PipelineRegisterInsertionPass()
      : BlockConversionPass(kName, "Pipeline register insertion pass") {}

  // Determines which pipeline stages in `block` may execute concurrently vs.
  // are mutually exclusive due to unconditional state feedback.
  static absl::StatusOr<ConcurrentStageGroups> CalculateConcurrentStages(
      ScheduledBlock* block);

 protected:
  absl::StatusOr<bool> RunInternal(
      Package* package, const BlockConversionPassOptions& options,
      PassResults* results, BlockConversionContext& context) const override;

 private:
  absl::StatusOr<bool> InsertPipelineRegisters(
      ScheduledBlock* block, const BlockConversionPassOptions& options) const;
};

}  // namespace xls::codegen

#endif  // XLS_CODEGEN_V_1_5_PIPELINE_REGISTER_INSERTION_PASS_H_
