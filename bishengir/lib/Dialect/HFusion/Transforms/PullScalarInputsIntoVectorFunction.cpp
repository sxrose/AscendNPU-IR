//===- PullScalarInputsIntoVectorFunction.cpp - Pull scalar inputs into VF ===//
//
// Part of the BiShengIR Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass pulls scalar-backed inputs into SIMD Vector Functions (VFs) when
// the VF has exactly one direct caller:
//
//   * Constant 0-rank tensor linalg.fill seeds are rematerialized at VF
//     entry, preserving the caller-provided accumulator destination.
//   * A tensor<1xT> argument whose caller-side value carries one scalar is
//     passed as that scalar directly, and every VF-internal read of the
//     singleton is folded into a broadcast of the scalar. Padded reads fold
//     only when LaneUsageAnalysis proves no padding lane is observed, so no
//     input store or vector load survives.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/LaneUsageAnalysis.h"
#include "bishengir/Analysis/LaneUsageModels.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DEF_PULLSCALARINPUTSINTOVECTORFUNCTION
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

//===----------------------------------------------------------------------===//
// Singleton read classification
//===----------------------------------------------------------------------===//

enum class ReadKind { Fold, Padded, Reject };

static bool isSupportedScalarType(Type elementType) {
  return elementType.isF16() || elementType.isBF16() || elementType.isF32();
}

static bool isConstantMaskPrefix(vector::ConstantMaskOp constantMask,
                                 int64_t numEnabled) {
  ArrayAttr dimSizes = constantMask.getMaskDimSizes();
  return dimSizes.size() == 1 &&
         cast<IntegerAttr>(dimSizes[0]).getInt() == numEnabled;
}

static bool isSingleLaneMask(Value mask) {
  auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>();
  return constantMask && isConstantMaskPrefix(constantMask, 1);
}

static ReadKind classifySingletonRead(vector::TransferReadOp read,
                                      Type scalarType) {
  auto vec = dyn_cast<VectorType>(read.getVector().getType());
  if (!vec || !vec.hasStaticShape() || vec.isScalable() ||
      vec.getShape().empty())
    return ReadKind::Reject;
  if (vec.getElementType() != scalarType)
    return ReadKind::Reject;
  // One register: the read must lower to a single broadcast.
  if (vec.getNumElements() * vec.getElementTypeBitWidth() >
      static_cast<int64_t>(hfusion::util::VL) * 8)
    return ReadKind::Reject;
  if (read.getIndices().size() != 1 ||
      !matchPattern(read.getIndices().front(), m_Zero()))
    return ReadKind::Reject;
  if (read->getParentOfType<vector::MaskOp>())
    return ReadKind::Reject;
  AffineMap map = read.getPermutationMap();
  if (map.getNumDims() != 1)
    return ReadKind::Reject;

  Value mask = read.getMask();
  if (vec.getShape().size() == 1 && map.isMinorIdentity()) {
    if (vec.getShape().front() == 1) {
      if (!mask || isSingleLaneMask(mask))
        return ReadKind::Fold;
      return ReadKind::Reject;
    }
    if (!mask) {
      // An overwide identity claiming in-bounds on a one-element source
      // is malformed; reject instead of preserving it.
      if (read.isDimInBounds(0))
        return ReadKind::Reject;
      return ReadKind::Padded;
    }
    if (isSingleLaneMask(mask))
      return ReadKind::Padded;
    return ReadKind::Reject;
  }

  // All-zero broadcast map; at most one non-unit dimension, matching the
  // VectorToHIVMAVE broadcast lowering.
  if (mask)
    return ReadKind::Reject;
  if (llvm::any_of(map.getResults(), [](AffineExpr expr) {
        auto constant = dyn_cast<AffineConstantExpr>(expr);
        return !constant || constant.getValue() != 0;
      }))
    return ReadKind::Reject;
  if (llvm::count_if(vec.getShape(), [](int64_t dim) { return dim > 1; }) > 1)
    return ReadKind::Reject;
  return ReadKind::Fold;
}

//===----------------------------------------------------------------------===//
// Padded-lane proof
//===----------------------------------------------------------------------===//

static bool containsVectorIntDivRem(func::FuncOp callee) {
  bool found = false;
  callee.walk([&](Operation *op) {
    if (!isa<arith::DivSIOp, arith::DivUIOp, arith::CeilDivSIOp,
             arith::CeilDivUIOp, arith::FloorDivSIOp, arith::RemSIOp,
             arith::RemUIOp>(op))
      return WalkResult::advance();
    // shortcut: any vector-typed integer div/rem vetoes the padded fold,
    // upgrade when a div/rem is otherwise provably divisor-safe.
    if (op->getNumResults() == 1 && isa<VectorType>(op->getResult(0).getType()))
      found = true;
    return found ? WalkResult::interrupt() : WalkResult::advance();
  });
  return found;
}

// Never kept across mutations; rebuild on the next greedy match.
class LaneProof {
public:
  explicit LaneProof(func::FuncOp callee) : callee(callee) {}

  bool paddingUnobservable(vector::TransferReadOp read) {
    if (!checkedIntDivRem) {
      hasIntDivRem = containsVectorIntDivRem(callee);
      checkedIntDivRem = true;
    }
    if (hasIntDivRem)
      return false;
    if (!analysis) {
      bishengir::LaneUsageAnalysis::Options options;
      options.addProducer<vector::TransferReadOp>(
          bishengir::makeAllLanesMeaningfulProducer());
      analysis = std::make_unique<bishengir::LaneUsageAnalysis>(
          callee.getOperation(), options);
    }
    auto vec = cast<VectorType>(read.getVector().getType());
    unsigned width = vec.getShape().front();
    const llvm::BitVector *used = analysis->getLaneUsage(read.getResult());
    if (!used || used->size() != width)
      return false;
    for (unsigned lane = 1; lane < width; ++lane)
      if (used->test(lane))
        return false;
    return true;
  }

private:
  func::FuncOp callee;
  bool checkedIntDivRem = false;
  bool hasIntDivRem = false;
  std::unique_ptr<bishengir::LaneUsageAnalysis> analysis;
};

//===----------------------------------------------------------------------===//
// Singleton producer
//===----------------------------------------------------------------------===//

// The caller's exact-type check keeps every extracted scalar cast-free; a
// cast would silently reinterpret the scalar argument.
static Value matchSingletonProducer(Value operand) {
  Operation *def = operand.getDefiningOp();
  if (!def)
    return nullptr;
  if (auto insert = dyn_cast<tensor::InsertOp>(def)) {
    // The only element is overwritten; the destination does not matter.
    if (insert.getIndices().size() != 1 ||
        !matchPattern(insert.getIndices().front(), m_Zero()))
      return nullptr;
    return insert.getScalar();
  }
  if (auto fromElements = dyn_cast<tensor::FromElementsOp>(def))
    return fromElements.getElements().front();
  if (auto splat = dyn_cast<tensor::SplatOp>(def))
    return splat.getInput();
  if (auto fill = dyn_cast<linalg::FillOp>(def))
    return fill.getInputs().front();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// The greedy call pattern
//===----------------------------------------------------------------------===//

struct PullScalarInputsPattern : public OpRewritePattern<func::CallOp> {
  PullScalarInputsPattern(MLIRContext *ctx, ModuleOp module)
      : OpRewritePattern<func::CallOp>(ctx), module(module) {}

  LogicalResult matchAndRewrite(func::CallOp call,
                                PatternRewriter &rewriter) const override {
    if (!hfusion::util::isSIMDVectorFunction(call))
      return failure();
    auto callee = utils::getCalledFunction<func::FuncOp, func::CallOp>(call);
    if (!callee || callee.isExternal() ||
        !hfusion::util::isSIMDVectorFunction(callee) ||
        callee->isAncestor(call))
      return failure();

    // Masked reads through tensor reshapes are skipped: the canonicalizer
    // can replace such a read with a shape-cast result and lose the
    // masked padding semantics.
    if (hasMaskedReshapedTransferRead(callee))
      return failure();

    auto uses = callee.getSymbolUses(module);
    // Outlined VFs are compiler-internal even when their symbol visibility
    // is public; specializing a shared or address-taken VF would change
    // other invocations.
    if (!uses.has_value() || !llvm::hasSingleElement(*uses) ||
        uses->begin()->getUser() != call.getOperation())
      return failure();

    // All lane-usage queries finish before the first edit of this match.
    LaneProof proof(callee);

    for (auto [argIdx, operand] : llvm::enumerate(call.getOperands())) {
      auto tensorType = dyn_cast<RankedTensorType>(operand.getType());
      if (!tensorType || tensorType.getEncoding() ||
          !isSupportedScalarType(tensorType.getElementType()))
        continue;

      BlockArgument arg = callee.getArgument(argIdx);
      if (arg.use_empty())
        continue;

      if (tensorType.getRank() == 0) {
        if (rewriteConstantFillSeed(call, callee, argIdx, arg, operand,
                                    tensorType, rewriter))
          return success();
        continue;
      }
      if (tensorType.getRank() == 1 && tensorType.getShape()[0] == 1 &&
          rewriteSingletonInput(call, callee, argIdx, arg, operand, tensorType,
                                rewriter, proof))
        return success();
    }
    return failure();
  }

private:
  bool rewriteConstantFillSeed(func::CallOp call, func::FuncOp callee,
                               unsigned argIdx, BlockArgument arg,
                               Value operand, RankedTensorType tensorType,
                               PatternRewriter &rewriter) const {
    auto fill = operand.getDefiningOp<linalg::FillOp>();
    if (!fill)
      return false;

    Attribute seed;
    if (!matchFillSeed(fill, tensorType.getElementType(), seed))
      return false;

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&callee.getBody().front());
    auto initialized =
        buildVectorInitializer(rewriter, fill.getLoc(), arg, tensorType, seed);
    rewriter.replaceAllUsesExcept(arg, initialized.getResult(), initialized);
    rewriter.modifyOpInPlace(call, [&, argIdx = argIdx]() {
      call.setOperand(argIdx, fill.getDpsInits().front());
    });
    if (fill->use_empty())
      rewriter.eraseOp(fill);
    return true;
  }

  static bool matchFillSeed(linalg::FillOp fill, Type elementType,
                            Attribute &seed) {
    if (!matchPattern(fill.getInputs().front(), m_Constant(&seed)))
      return false;
    auto typedSeed = dyn_cast<TypedAttr>(seed);
    if (!typedSeed || typedSeed.getType() != elementType)
      return false;
    return isa<FloatAttr>(seed);
  }

  static vector::TransferWriteOp
  buildVectorInitializer(PatternRewriter &rewriter, Location loc,
                         Value destination, RankedTensorType tensorType,
                         Attribute seed) {
    auto vectorType = VectorType::get({}, tensorType.getElementType());
    auto constant = rewriter.create<arith::ConstantOp>(
        loc, vectorType, DenseElementsAttr::get(vectorType, seed));
    return rewriter.create<vector::TransferWriteOp>(loc, constant, destination,
                                                    ValueRange{});
  }

  bool rewriteSingletonInput(func::CallOp call, func::FuncOp callee,
                             unsigned argIdx, BlockArgument arg, Value operand,
                             RankedTensorType tensorType,
                             PatternRewriter &rewriter,
                             LaneProof &proof) const {
    // Tensor-specific metadata on this position would be reinterpreted by
    // the scalar substitution.
    if (auto argAttrs = callee.getArgAttrDict(argIdx);
        argAttrs && !argAttrs.empty())
      return false;
    if (auto callAttrs = call.getArgAttrs()) {
      if (argIdx < callAttrs->size()) {
        auto dict = dyn_cast<DictionaryAttr>((*callAttrs)[argIdx]);
        if (dict && !dict.empty())
          return false;
      }
    }

    Value scalar = matchSingletonProducer(operand);
    if (!scalar || scalar.getType() != tensorType.getElementType())
      return false;

    llvm::SmallVector<vector::TransferReadOp> reads;
    for (OpOperand &use : arg.getUses()) {
      auto read = dyn_cast<vector::TransferReadOp>(use.getOwner());
      if (!read || read.getSource() != arg)
        return false;
      ReadKind kind = classifySingletonRead(read, tensorType.getElementType());
      if (kind == ReadKind::Reject)
        return false;
      if (kind == ReadKind::Padded && !proof.paddingUnobservable(read))
        return false;
      reads.push_back(read);
    }

    Type scalarType = tensorType.getElementType();

    rewriter.modifyOpInPlace(callee, [&]() {
      arg.setType(scalarType);
      llvm::SmallVector<Type> inputs(callee.getFunctionType().getInputs());
      inputs[argIdx] = scalarType;
      callee.setFunctionType(
          FunctionType::get(rewriter.getContext(), inputs,
                            callee.getFunctionType().getResults()));
    });
    rewriter.modifyOpInPlace(call, [&]() { call.setOperand(argIdx, scalar); });

    // The formal is already scalar; this tensor temp keeps the reads valid
    // until each folds.
    tensor::FromElementsOp local;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&callee.getBody().front());
      local = rewriter.create<tensor::FromElementsOp>(arg.getLoc(), tensorType,
                                                      ValueRange{arg});
      rewriter.replaceAllUsesExcept(arg, local, local);
    }

    for (vector::TransferReadOp read : reads) {
      rewriter.setInsertionPoint(read);
      auto broadcast = rewriter.create<vector::BroadcastOp>(
          read.getLoc(), read.getVector().getType(), arg);
      rewriter.replaceAllUsesWith(read.getResult(), broadcast);
      rewriter.eraseOp(read);
    }
    if (local->use_empty())
      rewriter.eraseOp(local);

    if (Operation *producer = operand.getDefiningOp();
        producer && producer->use_empty())
      rewriter.eraseOp(producer);
    return true;
  }

  static bool hasReshapeOrigin(Value value) {
    if (value.getDefiningOp<tensor::ExpandShapeOp>() ||
        value.getDefiningOp<tensor::CollapseShapeOp>())
      return true;

    auto arg = dyn_cast<BlockArgument>(value);
    auto forOp = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())
                     : value.getDefiningOp<scf::ForOp>();
    if (!forOp || (arg && arg.getArgNumber() == 0))
      return false;

    auto tripCount = constantTripCount(forOp.getLowerBound(),
                                       forOp.getUpperBound(), forOp.getStep());
    if (!tripCount || *tripCount != 1)
      return false;

    if (arg)
      return hasReshapeOrigin(forOp.getInitArgs()[arg.getArgNumber() - 1]);
    return hasReshapeOrigin(
        forOp.getYieldedValues()[cast<OpResult>(value).getResultNumber()]);
  }

  static bool hasMaskedReshapedTransferRead(func::FuncOp callee) {
    bool affected = false;
    callee.walk([&](vector::TransferReadOp read) {
      if (affected || !read.getMask())
        return;
      affected = hasReshapeOrigin(read.getSource());
    });
    return affected;
  }

  ModuleOp module;
};

struct PullScalarInputsIntoVectorFunction
    : public impl::PullScalarInputsIntoVectorFunctionBase<
          PullScalarInputsIntoVectorFunction> {
  using Base = impl::PullScalarInputsIntoVectorFunctionBase<
      PullScalarInputsIntoVectorFunction>;

  // The models travel with the pass so both bishengir-opt and
  // bishengir-compile receive them through the dependent-dialect registry.
  void getDependentDialects(DialectRegistry &registry) const override {
    Base::getDependentDialects(registry);
    bishengir::registerLaneUsageModels(registry);
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<PullScalarInputsPattern>(patterns.getContext(),
                                          getOperation());

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass>
mlir::hfusion::createPullScalarInputsIntoVectorFunctionPass() {
  return std::make_unique<PullScalarInputsIntoVectorFunction>();
}
