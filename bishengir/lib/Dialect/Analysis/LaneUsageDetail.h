//===- LaneUsageDetail.h - Shared helpers for lane usage        -*- C++ -*-===//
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
// Internal helpers shared between the analysis core and the standard
// dialect models. The trackable-vector predicate is the contract between
// the two: both must agree on which values carry lanes, or a model could
// build lane maps for values the analysis does not track.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_ANALYSIS_LANEUSAGEDETAIL_H
#define BISHENGIR_ANALYSIS_LANEUSAGEDETAIL_H

#include "mlir/IR/BuiltinTypes.h"

#include <optional>

namespace bishengir::detail {

/// Returns the vector type of `t` if it is a statically shaped,
/// non-scalable `VectorType`, and std::nullopt otherwise.
inline std::optional<mlir::VectorType> getTrackableVecType(mlir::Type t) {
  if (auto vec = mlir::dyn_cast<mlir::VectorType>(t);
      vec && vec.hasStaticShape() && !vec.isScalable())
    return vec;
  return std::nullopt;
}

/// Number of lanes of a trackable vector: its element count, one for rank-0.
inline unsigned getNumLanes(mlir::VectorType t) {
  int64_t num = t.getNumElements();
  assert(num >= 0 && num <= ~0u && "lane count out of range");
  return static_cast<unsigned>(num);
}

} // namespace bishengir::detail

#endif // BISHENGIR_ANALYSIS_LANEUSAGEDETAIL_H
