//===- LaneUsageModels.cpp - Initial lane usage external models -----------===//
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

#include "bishengir/Analysis/LaneUsageModels.h"

#include "LaneUsageDetail.h"

#include "bishengir/Interfaces/LaneUsageInterfaces.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Operation.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

using namespace mlir;
using namespace bishengir;

using bishengir::detail::getNumLanes;
using bishengir::detail::getTrackableVecType;

//===----------------------------------------------------------------------===//
// Row-major lane helpers
//===----------------------------------------------------------------------===//

namespace {

/// Row-major linear offset of `coords` within `shape`, or std::nullopt
/// when a coordinate is negative or reaches past its dimension: unchecked
/// folding would alias out-of-range coordinates into a valid lane.
std::optional<int64_t> rowMajorOffset(ArrayRef<int64_t> shape,
                                      ArrayRef<int64_t> coords) {
  assert(shape.size() == coords.size());
  int64_t offset = 0;
  for (unsigned d = 0, e = shape.size(); d != e; ++d) {
    if (coords[d] < 0 || coords[d] >= shape[d])
      return std::nullopt;
    offset = offset * shape[d] + coords[d];
  }
  return offset;
}

/// Row-major coordinates of `lane` within `shape`.
llvm::SmallVector<int64_t> rowMajorCoords(ArrayRef<int64_t> shape,
                                          int64_t lane) {
  llvm::SmallVector<int64_t> coords(shape.size());
  for (int d = shape.size() - 1; d >= 0; --d) {
    coords[d] = lane % shape[d];
    lane /= shape[d];
  }
  return coords;
}

/// I64ArrayAttr-typed op attributes arrive as ArrayAttr of IntegerAttr.
llvm::SmallVector<int64_t> toInt64Array(ArrayAttr attr) {
  llvm::SmallVector<int64_t> result;
  result.reserve(attr.size());
  for (Attribute element : attr.getValue())
    result.push_back(cast<IntegerAttr>(element).getInt());
  return result;
}

//===----------------------------------------------------------------------===//
// Elementwise arith/math model
//===----------------------------------------------------------------------===//

// Result lane i depends on lane i of each vector operand with the same
// shape. Other operand/result shape combinations have no model here and use
// the conservative fallback.
struct ElementwiseLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<ElementwiseLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *op, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto vec = getTrackableVecType(result.getType());
    if (!vec)
      return failure();
    unsigned lanes = getNumLanes(*vec);
    for (OpOperand &operand : op->getOpOperands()) {
      auto operandVec = getTrackableVecType(operand.get().getType());
      if (!operandVec)
        continue; // Scalar operands contribute no lanes.
      if (operandVec->getShape() != vec->getShape())
        return failure();
      for (unsigned j = 0; j != lanes; ++j)
        deps.setDependency(operand.getOperandNumber(), j, j);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.extract models
//===----------------------------------------------------------------------===//

// Extracts the static position of a vector.extract, or std::nullopt when any
// position index is dynamic.
std::optional<llvm::SmallVector<int64_t>>
getStaticExtractPosition(vector::ExtractOp extract) {
  if (extract.hasDynamicPosition())
    return std::nullopt;
  llvm::SmallVector<int64_t> position(extract.getStaticPosition().begin(),
                                      extract.getStaticPosition().end());
  return position;
}

// Terminal demand for a scalar-result extract selects the single source
// lane at the static position; a dynamic position demands all lanes. A
// vector-result extract is pure derivation: its observation is represented
// by the dependency model, so this interface reports no direct lanes.
struct ExtractLaneUsageModel
    : LaneUsageOpInterface::FallbackModel<ExtractLaneUsageModel> {
  LogicalResult getUsedLanes(Operation *base, OpOperand &operand,
                             llvm::BitVector &used) const {
    auto extract = cast<vector::ExtractOp>(base);
    if (getTrackableVecType(base->getResult(0).getType()))
      return success(); // Covered by the dependency provenance.

    auto sourceVec = getTrackableVecType(operand.get().getType());
    if (!sourceVec)
      return failure();
    std::optional<llvm::SmallVector<int64_t>> position =
        getStaticExtractPosition(extract);
    if (!position)
      return failure();
    if (position->size() != sourceVec->getShape().size())
      return failure();
    std::optional<int64_t> lane =
        rowMajorOffset(sourceVec->getShape(), *position);
    if (!lane)
      return failure();
    used.set(*lane);
    return success();
  }
};

// A static-position, vector-result extract: each result lane depends on the
// source lane at (position ++ result coords).
struct ExtractLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<ExtractLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *base, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto extract = cast<vector::ExtractOp>(base);
    auto resultVec = getTrackableVecType(result.getType());
    auto sourceVec = getTrackableVecType(extract.getVector().getType());
    if (!resultVec || !sourceVec)
      return failure();
    std::optional<llvm::SmallVector<int64_t>> position =
        getStaticExtractPosition(extract);
    if (!position)
      return failure();
    if (position->size() + resultVec->getShape().size() !=
        sourceVec->getShape().size())
      return failure();

    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
      llvm::SmallVector<int64_t> sourceCoords = *position;
      llvm::SmallVector<int64_t> resultCoords =
          rowMajorCoords(resultVec->getShape(), j);
      sourceCoords.append(resultCoords.begin(), resultCoords.end());
      std::optional<int64_t> lane =
          rowMajorOffset(sourceVec->getShape(), sourceCoords);
      if (!lane || *lane >= (int64_t)getNumLanes(*sourceVec))
        return failure();
      deps.setDependency(/*operandIdx=*/0, j, (unsigned)*lane);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.extract_strided_slice model
//===----------------------------------------------------------------------===//

struct ExtractStridedSliceLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<
          ExtractStridedSliceLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *base, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto slice = cast<vector::ExtractStridedSliceOp>(base);
    auto resultVec = getTrackableVecType(result.getType());
    auto sourceVec = getTrackableVecType(slice.getVector().getType());
    if (!resultVec || !sourceVec)
      return failure();
    // The slice may describe fewer dims than the source rank (k <= n):
    // offsets/sizes/strides have length k and the trailing n-k source dims
    // pass through unchanged.
    unsigned sourceRank = sourceVec->getShape().size();
    llvm::SmallVector<int64_t> offsets;
    slice.getOffsets(offsets);
    llvm::SmallVector<int64_t> sizes = toInt64Array(slice.getSizes());
    llvm::SmallVector<int64_t> strides = toInt64Array(slice.getStrides());
    if (offsets.size() > sourceRank || strides.size() != offsets.size() ||
        sizes.size() != offsets.size())
      return failure();
    unsigned sliceRank = offsets.size();
    llvm::SmallVector<int64_t, 4> expectedShape(sizes.begin(), sizes.end());
    expectedShape.append(sourceVec->getShape().begin() + sliceRank,
                         sourceVec->getShape().end());
    if (llvm::to_vector<4>(resultVec->getShape()) != expectedShape)
      return failure();

    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
      llvm::SmallVector<int64_t> resultCoords =
          rowMajorCoords(resultVec->getShape(), j);
      llvm::SmallVector<int64_t> sourceCoords;
      for (unsigned d = 0, rank = resultCoords.size(); d != rank; ++d) {
        if (d < sliceRank)
          sourceCoords.push_back(offsets[d] + resultCoords[d] * strides[d]);
        else
          sourceCoords.push_back(resultCoords[d]);
      }
      std::optional<int64_t> lane =
          rowMajorOffset(sourceVec->getShape(), sourceCoords);
      if (!lane || *lane >= (int64_t)getNumLanes(*sourceVec))
        return failure();
      deps.setDependency(/*operandIdx=*/0, j, (unsigned)*lane);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.shuffle model
//===----------------------------------------------------------------------===//

// Result lane j selects the mask element at its leading coordinate; the mask
// indexes the concatenated leading dimensions of the two operands, and the
// trailing coordinates are taken unchanged.
struct ShuffleLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<ShuffleLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *base, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto shuffle = cast<vector::ShuffleOp>(base);
    auto resultVec = getTrackableVecType(result.getType());
    auto v1Vec = getTrackableVecType(shuffle.getV1().getType());
    auto v2Vec = getTrackableVecType(shuffle.getV2().getType());
    if (!resultVec || !v1Vec || !v2Vec)
      return failure();
    llvm::SmallVector<int64_t> mask = toInt64Array(shuffle.getMask());
    int64_t lead1 = v1Vec->getShape().empty() ? 1 : v1Vec->getShape()[0];
    int64_t lead2 = v2Vec->getShape().empty() ? 1 : v2Vec->getShape()[0];
    if (!resultVec->getShape().empty() &&
        (int64_t)mask.size() != resultVec->getShape()[0])
      return failure();

    unsigned v1Idx = 0, v2Idx = 1;
    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
      llvm::SmallVector<int64_t> resultCoords =
          rowMajorCoords(resultVec->getShape(), j);
      if (resultCoords.empty())
        resultCoords.push_back(j); // 0-D sources shuffle into a 1-D result.
      // A 0-D result skips the mask-size check above; an empty mask
      // would read out of bounds here.
      if (resultCoords[0] >= (int64_t)mask.size())
        return failure();
      int64_t m = mask[resultCoords[0]];
      if (m < 0 || m >= lead1 + lead2)
        return failure();
      bool fromV1 = m < lead1;
      VectorType sourceVec = fromV1 ? *v1Vec : *v2Vec;
      llvm::SmallVector<int64_t> sourceCoords;
      sourceCoords.push_back(fromV1 ? m : m - lead1);
      for (unsigned d = 1, rank = resultCoords.size(); d != rank; ++d)
        sourceCoords.push_back(resultCoords[d]);
      if (fromV1) {
        // For 0-D sources the single coordinate is the lane itself.
        if (v1Vec->getShape().empty())
          sourceCoords.clear();
      } else if (v2Vec->getShape().empty()) {
        sourceCoords.clear();
      }
      if (sourceCoords.size() != sourceVec.getShape().size())
        return failure();
      std::optional<int64_t> lane =
          rowMajorOffset(sourceVec.getShape(), sourceCoords);
      if (!lane || *lane >= (int64_t)getNumLanes(sourceVec))
        return failure();
      // The non-selected operand must be covered empty: an uncovered
      // (operand, result lane) pair would receive conservative demand.
      deps.setDependency(fromV1 ? v1Idx : v2Idx, j, (unsigned)*lane);
      deps.setNoDependency(fromV1 ? v2Idx : v1Idx, j);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.transpose model
//===----------------------------------------------------------------------===//

// result coords rc map to source coords sc with sc[permutation[d]] = rc[d].
struct TransposeLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<TransposeLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *base, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto transpose = cast<vector::TransposeOp>(base);
    auto resultVec = getTrackableVecType(result.getType());
    auto sourceVec = getTrackableVecType(transpose.getVector().getType());
    if (!resultVec || !sourceVec)
      return failure();
    ArrayRef<int64_t> permutation = transpose.getPermutation();
    unsigned rank = resultVec->getShape().size();
    if (permutation.size() != rank || sourceVec->getShape().size() != rank)
      return failure();
    for (unsigned d = 0; d != rank; ++d)
      if (permutation[d] < 0 || permutation[d] >= (int64_t)rank)
        return failure();
    // A duplicate entry overwrites one source coordinate and leaves
    // another stale, mapping demand to wrong lanes.
    llvm::SmallVector<bool, 4> seen(rank, false);
    for (unsigned d = 0; d != rank; ++d) {
      if (seen[permutation[d]])
        return failure();
      seen[permutation[d]] = true;
    }
    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
      llvm::SmallVector<int64_t> resultCoords =
          rowMajorCoords(resultVec->getShape(), j);
      llvm::SmallVector<int64_t> sourceCoords(rank);
      for (unsigned d = 0; d != rank; ++d)
        sourceCoords[permutation[d]] = resultCoords[d];
      std::optional<int64_t> lane =
          rowMajorOffset(sourceVec->getShape(), sourceCoords);
      if (!lane || *lane >= (int64_t)getNumLanes(*sourceVec))
        return failure();
      deps.setDependency(/*operandIdx=*/0, j, (unsigned)*lane);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.shape_cast model
//===----------------------------------------------------------------------===//

// shape_cast preserves the row-major linear order, so the map is identity
// whenever the lane counts match.
struct ShapeCastLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<ShapeCastLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *base, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto shapeCast = cast<vector::ShapeCastOp>(base);
    auto resultVec = getTrackableVecType(result.getType());
    auto sourceVec = getTrackableVecType(shapeCast.getSource().getType());
    if (!resultVec || !sourceVec)
      return failure();
    if (getNumLanes(*resultVec) != getNumLanes(*sourceVec))
      return failure();

    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j)
      deps.setDependency(/*operandIdx=*/0, j, j);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.broadcast model (vector source)
//===----------------------------------------------------------------------===//

// The source shape is a trailing-aligned suffix of the result shape with
// each source dim equal to the result dim or 1.
struct BroadcastLaneDependencyModel
    : LaneDependencyOpInterface::FallbackModel<BroadcastLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *base, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto broadcast = cast<vector::BroadcastOp>(base);
    auto resultVec = getTrackableVecType(result.getType());
    auto sourceVec = getTrackableVecType(broadcast.getSource().getType());
    if (!resultVec || !sourceVec)
      return failure();
    unsigned resultRank = resultVec->getShape().size();
    unsigned sourceRank = sourceVec->getShape().size();
    if (sourceRank > resultRank)
      return failure();
    for (unsigned d = 0; d != sourceRank; ++d) {
      int64_t srcDim = sourceVec->getShape()[d];
      int64_t dstDim = resultVec->getShape()[resultRank - sourceRank + d];
      if (srcDim != dstDim && srcDim != 1)
        return failure();
    }

    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
      llvm::SmallVector<int64_t> resultCoords =
          rowMajorCoords(resultVec->getShape(), j);
      llvm::SmallVector<int64_t> sourceCoords;
      for (unsigned d = 0; d != sourceRank; ++d) {
        int64_t coord = resultCoords[resultRank - sourceRank + d];
        if (sourceVec->getShape()[d] == 1)
          coord = 0;
        sourceCoords.push_back(coord);
      }
      std::optional<int64_t> lane =
          rowMajorOffset(sourceVec->getShape(), sourceCoords);
      if (!lane || *lane >= (int64_t)getNumLanes(*sourceVec))
        return failure();
      deps.setDependency(/*operandIdx=*/0, j, (unsigned)*lane);
    }
    return success();
  }
};

//===----------------------------------------------------------------------===//
// vector.transfer_write model
//===----------------------------------------------------------------------===//

// A masked rank-one tensor write consumes only the lanes its constant mask
// enables. The write's result is a tensor, not a lane-indexed vector, so
// this is a terminal use: only operand 0 (the data vector) is modeled, and
// every unsupported case conservatively demands all lanes.
struct TransferWriteLaneUsageModel
    : LaneUsageOpInterface::FallbackModel<TransferWriteLaneUsageModel> {
  LogicalResult getUsedLanes(Operation *base, OpOperand &operand,
                             llvm::BitVector &used) const {
    auto write = cast<vector::TransferWriteOp>(base);
    if (operand.getOperandNumber() != 0)
      return failure();
    auto vec = getTrackableVecType(write.getVector().getType());
    if (!vec || vec->getShape().size() != 1)
      return failure();
    if (!write.getPermutationMap().isMinorIdentity())
      return failure();
    auto dest = dyn_cast<RankedTensorType>(write.getSource().getType());
    if (!dest || dest.getRank() != 1 ||
        dest.getElementType() != vec->getElementType())
      return failure();
    Value mask = write.getMask();
    auto constantMask =
        mask ? mask.getDefiningOp<vector::ConstantMaskOp>() : nullptr;
    if (!constantMask)
      return failure();
    auto maskVec = getTrackableVecType(constantMask.getType());
    if (!maskVec || maskVec->getShape() != vec->getShape())
      return failure();
    llvm::SmallVector<int64_t> dimSizes =
        toInt64Array(constantMask.getMaskDimSizes());
    if (dimSizes.size() != 1)
      return failure();
    int64_t numEnabled = dimSizes[0];
    if (numEnabled < 0 || numEnabled > static_cast<int64_t>(used.size()))
      return failure();
    // Masked-off lanes cannot contribute; [0, K) is a conservative upper
    // bound because out-of-bounds enabled lanes also write nothing.
    // Dest extent and in_bounds are intentionally unchecked; over-demand
    // stays sound.
    for (int64_t lane = 0; lane < numEnabled; ++lane)
      used.set(lane);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

template <typename ModelT, typename... OpTs> void attach(MLIRContext *ctx) {
  (OpTs::template attachInterface<ModelT>(*ctx), ...);
}

} // namespace

//===----------------------------------------------------------------------===//
// vector.transfer_read producer helper
//===----------------------------------------------------------------------===//

void lane_usage::markLanesDisabledByConstantMask(vector::TransferReadOp read,
                                                 llvm::BitVector &inactive) {
  Value mask = read.getMask();
  if (!mask)
    return;
  auto resultVec = getTrackableVecType(read.getVector().getType());
  if (!resultVec)
    return;
  ArrayRef<int64_t> resultShape = resultVec->getShape();
  unsigned resultRank = resultShape.size();
  AffineMap permutationMap = read.getPermutationMap();
  if (permutationMap.getNumResults() != resultRank)
    return; // Unexpected shape: no per-lane information.

  // The mask indexes elements as read from the source, before any
  // permutation or broadcasting. A result dim whose permutation expression
  // is a source dim reads along that dim and owns one mask coordinate; a
  // constant expression broadcasts and has no mask coordinate.
  llvm::SmallVector<int64_t> resultToMaskDim(resultRank, -1);
  llvm::SmallVector<int64_t, 4> usedDims;
  for (unsigned d = 0; d != resultRank; ++d) {
    auto dimExpr = dyn_cast<AffineDimExpr>(permutationMap.getResult(d));
    if (!dimExpr)
      continue;
    if (!llvm::is_contained(usedDims, dimExpr.getPosition()))
      usedDims.push_back(dimExpr.getPosition());
  }
  llvm::sort(usedDims);
  for (unsigned d = 0; d != resultRank; ++d) {
    auto dimExpr = dyn_cast<AffineDimExpr>(permutationMap.getResult(d));
    if (dimExpr)
      resultToMaskDim[d] =
          llvm::find(usedDims, dimExpr.getPosition()) - usedDims.begin();
  }

  // Expected mask shape: for each used source dim (ascending), the extent
  // read along it, i.e. the size of the result dim mapped to it. This
  // matches vector::inferTransferOpMaskType.
  llvm::SmallVector<int64_t, 4> maskShape(usedDims.size(), 0);
  for (unsigned d = 0; d != resultRank; ++d)
    if (resultToMaskDim[d] >= 0)
      maskShape[resultToMaskDim[d]] = resultShape[d];

  if (auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>()) {
    // Lanes inside the hyper-rectangle [0, dimSize) per mask dim are
    // enabled; everything else is masked off.
    llvm::SmallVector<int64_t> dimSizes =
        toInt64Array(constantMask.getMaskDimSizes());
    auto maskVec = getTrackableVecType(mask.getType());
    if (!maskVec || dimSizes.size() != maskShape.size() ||
        maskVec->getShape() != ArrayRef<int64_t>(maskShape))
      return;
    for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
      llvm::SmallVector<int64_t> resultCoords = rowMajorCoords(resultShape, j);
      for (unsigned d = 0; d != resultRank; ++d) {
        if (resultToMaskDim[d] < 0)
          continue; // Broadcast dim: never masked off.
        if (resultCoords[d] >= dimSizes[resultToMaskDim[d]]) {
          inactive.set(j);
          break;
        }
      }
    }
    return;
  }

  auto maskDef = mask.getDefiningOp<arith::ConstantOp>();
  if (!maskDef)
    return; // Dynamic mask: no per-lane information.
  auto dense = dyn_cast<DenseElementsAttr>(maskDef.getValue());
  if (!dense)
    return;
  auto maskVec = getTrackableVecType(mask.getType());
  if (!maskVec || maskVec->getShape() != ArrayRef<int64_t>(maskShape))
    return;
  auto values = dense.getValues<bool>();
  for (unsigned j = 0, e = getNumLanes(*resultVec); j != e; ++j) {
    llvm::SmallVector<int64_t> resultCoords = rowMajorCoords(resultShape, j);
    llvm::SmallVector<int64_t> maskCoords(maskShape.size(), 0);
    for (unsigned d = 0; d != resultRank; ++d)
      if (resultToMaskDim[d] >= 0)
        maskCoords[resultToMaskDim[d]] = resultCoords[d];
    std::optional<int64_t> maskLane = rowMajorOffset(maskShape, maskCoords);
    if (!maskLane)
      continue;
    if (!values[*maskLane])
      inactive.set(j);
  }
}

LaneProducerFn bishengir::makeTransferReadProducer() {
  return [](OpResult result, llvm::BitVector &inactive) -> LogicalResult {
    auto read = dyn_cast<vector::TransferReadOp>(result.getDefiningOp());
    if (!read)
      return failure();
    auto vec = getTrackableVecType(result.getType());
    if (!vec)
      return failure();
    lane_usage::markLanesDisabledByConstantMask(read, inactive);
    return success();
  };
}

LaneProducerFn bishengir::makeAllLanesMeaningfulProducer() {
  // `inactive` arrives pre-sized and all zero: nothing to report.
  return [](OpResult, llvm::BitVector &) -> LogicalResult { return success(); };
}

//===----------------------------------------------------------------------===//
// registerLaneUsageModels
//===----------------------------------------------------------------------===//

void bishengir::registerLaneUsageModels(DialectRegistry &registry) {
  using Model = ElementwiseLaneDependencyModel;
  registry.addExtension(+[](MLIRContext *ctx, arith::ArithDialect *) {
    attach<Model, arith::AddFOp, arith::AddIOp, arith::AddUIExtendedOp,
           arith::AndIOp, arith::BitcastOp, arith::CeilDivSIOp,
           arith::CeilDivUIOp, arith::CmpFOp, arith::CmpIOp, arith::DivFOp,
           arith::DivSIOp, arith::DivUIOp, arith::ExtFOp, arith::ExtSIOp,
           arith::ExtUIOp, arith::FPToSIOp, arith::FPToUIOp,
           arith::FloorDivSIOp, arith::IndexCastOp, arith::IndexCastUIOp,
           arith::MaxNumFOp, arith::MaximumFOp, arith::MaxSIOp, arith::MaxUIOp,
           arith::MinNumFOp, arith::MinimumFOp, arith::MinSIOp, arith::MinUIOp,
           arith::MulFOp, arith::MulIOp, arith::MulSIExtendedOp,
           arith::MulUIExtendedOp, arith::NegFOp, arith::OrIOp, arith::RemFOp,
           arith::RemSIOp, arith::RemUIOp, arith::SelectOp, arith::ShLIOp,
           arith::ShRSIOp, arith::ShRUIOp, arith::SIToFPOp, arith::SubFOp,
           arith::SubIOp, arith::TruncFOp, arith::TruncIOp, arith::UIToFPOp,
           arith::XOrIOp>(ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, math::MathDialect *) {
    attach<Model, math::AbsFOp, math::AbsIOp, math::AcosOp, math::AcoshOp,
           math::AsinOp, math::AsinhOp, math::Atan2Op, math::AtanOp,
           math::AtanhOp, math::CbrtOp, math::CeilOp, math::CopySignOp,
           math::CosOp, math::CoshOp, math::CountLeadingZerosOp,
           math::CountTrailingZerosOp, math::CtPopOp, math::ErfOp, math::Exp2Op,
           math::ExpM1Op, math::ExpOp, math::FloorOp, math::FmaOp,
           math::FPowIOp, math::IPowIOp, math::Log10Op, math::Log1pOp,
           math::Log2Op, math::LogOp, math::PowFOp, math::RsqrtOp,
           math::RoundOp, math::RoundEvenOp, math::SinOp, math::SinhOp,
           math::SqrtOp, math::TanOp, math::TanhOp, math::TruncOp>(ctx);
  });
  registry.addExtension(+[](MLIRContext *ctx, vector::VectorDialect *) {
    vector::ExtractOp::attachInterface<ExtractLaneUsageModel>(*ctx);
    vector::TransferWriteOp::attachInterface<TransferWriteLaneUsageModel>(*ctx);
    vector::ExtractOp::attachInterface<ExtractLaneDependencyModel>(*ctx);
    vector::ExtractStridedSliceOp::attachInterface<
        ExtractStridedSliceLaneDependencyModel>(*ctx);
    vector::ShuffleOp::attachInterface<ShuffleLaneDependencyModel>(*ctx);
    vector::TransposeOp::attachInterface<TransposeLaneDependencyModel>(*ctx);
    vector::ShapeCastOp::attachInterface<ShapeCastLaneDependencyModel>(*ctx);
    vector::BroadcastOp::attachInterface<BroadcastLaneDependencyModel>(*ctx);
  });
}
