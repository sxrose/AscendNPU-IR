//===- LaneUsageInterfaces.h - Lane usage op interface wrappers -*- C++ -*-===//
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

#ifndef BISHENGIR_INTERFACES_LANEUSAGEINTERFACES_H
#define BISHENGIR_INTERFACES_LANEUSAGEINTERFACES_H

#include "mlir/IR/OpDefinition.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <vector>

namespace bishengir {

/// Library data structure passed to
/// `LaneDependencyOpInterface::getLaneDependencies`. Not an MLIR attribute.
/// For each covered vector operand it stores one source-lane set per result
/// lane, using row-major lane linearization.
///
/// Coverage is explicit: a covered empty lane set means "this operand
/// contributes no lanes to that result lane", whereas an uncovered
/// result-lane/operand pair means unknown and receives conservative demand
/// from the analysis.
class LaneDependencyMap {
public:
  explicit LaneDependencyMap(unsigned numResultLanes)
      : numResultLanes(numResultLanes) {}

  unsigned getNumResultLanes() const { return numResultLanes; }

  /// Declares that result lane `resultLane` may depend on `operandLanes` of
  /// the operand at index `operandIndex`. An empty set is a legal, covered
  /// value. Lanes beyond `maxOperandLanes` are ignored so a broken model
  /// never demands non-existent lanes, but the analysis treats lanes
  /// outside the operand's own lane count as an uncovered pair.
  void setDependency(unsigned operandIndex, unsigned resultLane,
                     llvm::ArrayRef<unsigned> operandLanes) {
    assert(resultLane < numResultLanes && "result lane out of range");
    if (resultLane >= numResultLanes)
      return;
    OperandCoverage &coverage = operands[operandIndex];
    coverage.ensureSize(numResultLanes);
    coverage.lanes[resultLane].clear();
    for (unsigned lane : operandLanes)
      if (lane < maxOperandLanes)
        coverage.lanes[resultLane].push_back(lane);
    coverage.covered[resultLane] = true;
  }

  /// Covers a (operand, result lane) pair with no contributing lanes.
  void setNoDependency(unsigned operandIndex, unsigned resultLane) {
    setDependency(operandIndex, resultLane, llvm::ArrayRef<unsigned>());
  }

  /// Returns true if the (operand, result lane) contribution is covered.
  bool isCovered(unsigned operandIndex, unsigned resultLane) const {
    auto it = operands.find(operandIndex);
    if (it == operands.end())
      return false;
    if (resultLane >= numResultLanes)
      return false;
    return it->second.covered[resultLane];
  }

  /// Returns the covered operand lanes for a result lane. Only valid when
  /// `isCovered` is true.
  llvm::ArrayRef<unsigned> getLanes(unsigned operandIndex,
                                    unsigned resultLane) const {
    auto it = operands.find(operandIndex);
    assert(it != operands.end() && resultLane < numResultLanes &&
           it->second.covered[resultLane] && "uncovered entry");
    return it->second.lanes[resultLane];
  }

  /// Operand indices with any coverage entry.
  llvm::SmallVector<unsigned> getCoveredOperandIndices() const {
    llvm::SmallVector<unsigned> result;
    for (const auto &kv : operands)
      result.push_back(kv.first);
    llvm::sort(result);
    return result;
  }

  /// Upper bound for operand lanes accepted from models. The analysis is
  /// lane-count-conservative: lanes of an operand are counted from its own
  /// type, so this guard only rejects absurd values.
  static constexpr unsigned maxOperandLanes = 1u << 24;

private:
  struct OperandCoverage {
    std::vector<bool> covered;
    std::vector<llvm::SmallVector<unsigned>> lanes;

    void ensureSize(unsigned numLanes) {
      if (covered.size() != numLanes) {
        covered.assign(numLanes, false);
        lanes.assign(numLanes, {});
      }
    }
  };

  unsigned numResultLanes;
  // Keyed by operand index within the modeled op.
  llvm::DenseMap<unsigned, OperandCoverage> operands;
};

} // namespace bishengir

// Include the generated interface declarations, which reference
// bishengir::LaneDependencyMap defined above.
#include "bishengir/Interfaces/LaneUsageInterfaces.h.inc"

#endif // BISHENGIR_INTERFACES_LANEUSAGEINTERFACES_H
