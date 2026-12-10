//===- LaneUsageInterfaces.td - Lane usage op interfaces ---*- tablegen -*-===//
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
// Interfaces for the generic vector lane-usage analysis. Terminal consumer
// demand is described by LaneUsageOpInterface; result-to-operand lane
// provenance is described by LaneDependencyOpInterface.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_INTERFACES_LANEUSAGEINTERFACES_TD
#define BISHENGIR_INTERFACES_LANEUSAGEINTERFACES_TD

include "mlir/IR/OpBase.td"

def LaneUsageOpInterface : OpInterface<"LaneUsageOpInterface"> {
  let description = [{
    Describes the lanes of a fixed-width vector operand that a terminal use of
    the op may observe. This interface models demand at a use that is not
    represented as result-to-operand provenance; observations represented by
    a LaneDependencyOpInterface model do not have to be repeated here.

    Implementations must never under-report: every lane whose meaningful
    value the op may observe must be set in `used`. For an op whose results
    derive from operands, that includes every operand lane that may flow
    into any result — a usage model is trusted as a complete description of
    the op's observation and no separate provenance is attempted. Result-less
    ops (stores, reductions) are the natural fit; for pure derivations
    prefer LaneDependencyOpInterface, whose coverage the caller checks.

    Returning `failure()` is always legal and makes the caller assume all
    lanes.
  }];
  let cppNamespace = "::bishengir";

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Sets the lanes of `operand` this op may read into `used`, which is
        passed pre-sized with one bit per lane of the operand and all zero.
        Failure means unknown; the caller assumes all lanes.
      }],
      /*retType=*/"::mlir::LogicalResult",
      /*methodName=*/"getUsedLanes",
      /*args=*/(ins
          "::mlir::OpOperand &":$operand,
          "::llvm::BitVector &":$used)
    >,
  ];
}

def LaneDependencyOpInterface : OpInterface<"LaneDependencyOpInterface"> {
  let description = [{
    Describes the operand lanes on which each lane of a fixed-width vector
    result may depend. The op must be side-effect-free with respect to the
    modeled value derivation; any observation of operand lanes that is
    independent of the result dependencies must be reported through
    LaneUsageOpInterface or make this model fail.

    Dependencies must over-approximate every operand lane that may contribute
    to each result lane; under-reporting is invalid. Coverage is explicit: a
    covered empty lane set means the operand contributes no lanes to that
    result lane, whereas an uncovered result-lane/operand pair is unknown and
    receives conservative all-lanes demand from the caller. Dynamic or
    unrepresentable mappings return `failure()`, which is always legal.

    Models are attempted independently for every vector result of a
    multi-result op; a successful model for one result neither covers nor
    suppresses fallback for another result.
  }];
  let cppNamespace = "::bishengir";

  let methods = [
    InterfaceMethod<
      /*desc=*/[{
        Populates `dependencies` with the lanes of each vector operand on
        which each lane of `result` may depend, keyed by operand number and
        result lane using row-major linearization. Both the result and the
        covered operands must have statically known, non-scalable shapes.
        Failure means unknown; every vector operand then demands all lanes.
      }],
      /*retType=*/"::mlir::LogicalResult",
      /*methodName=*/"getLaneDependencies",
      /*args=*/(ins
          "::mlir::OpResult":$result,
          "::bishengir::LaneDependencyMap &":$dependencies)
    >,
  ];
}

#endif // BISHENGIR_INTERFACES_LANEUSAGEINTERFACES_TD
