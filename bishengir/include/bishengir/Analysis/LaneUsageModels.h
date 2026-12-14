//===- LaneUsageModels.h - Lane usage external models ----------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Initial standard-dialect external models for the lane-usage analysis.
// These models describe value dependencies only; they do not assert that an
// operation is safe to erase. Clients register them explicitly; nothing is
// attached implicitly.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_ANALYSIS_LANEUSAGEMODELS_H
#define BISHENGIR_ANALYSIS_LANEUSAGEMODELS_H

#include "bishengir/Analysis/LaneUsageAnalysis.h"

#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"

namespace bishengir {

/// Attaches the initial elementwise `arith`/`math` lane-dependency models and
/// the `vector.*` dependency and usage models to the dialects of `registry`
/// via dialect extensions. Call before loading the dialects, e.g.
/// `MLIRContext ctx(registry)` or `ctx.appendDialectRegistry(registry)`.
void registerLaneUsageModels(mlir::DialectRegistry &registry);

namespace lane_usage {

/// Marks the lanes of a `vector.transfer_read` result that are disabled by a
/// statically constant mask as inactive in `inactive` (pre-sized, all zero).
/// A dynamic or missing mask, `in_bounds`, or a mask whose lane count does
/// not match the result carries no per-lane information and is left alone.
void markLanesDisabledByConstantMask(mlir::vector::TransferReadOp read,
                                     llvm::BitVector &inactive);

} // namespace lane_usage

/// Producer callback for `vector.transfer_read`: lanes disabled by a constant
/// mask hold the padding value, not memory contents, and are reported as
/// inactive. Not built into the analysis core.
LaneProducerFn makeTransferReadProducer();

/// Producer callback that reports no lane as inactive: every lane of the
/// result is meaningful. Use for value-level (bit-pattern) deadness queries,
/// where the client analyzes the produced vector values rather than the work
/// an operation had to do, e.g. plain DCE of vector computation chains.
LaneProducerFn makeAllLanesMeaningfulProducer();

} // namespace bishengir

#endif // BISHENGIR_ANALYSIS_LANEUSAGEMODELS_H
