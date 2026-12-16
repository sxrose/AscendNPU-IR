//===- LaneUsageAnalysisTest.cpp - Lane usage analysis unit tests ---------===//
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
// C++ GTest coverage for the generic vector lane-usage analysis. No lit
// tests, no IR-attribute output: every case asserts query results through
// the C++ API.
//
// Mask strings are written left to right as lane 0 .. lane N-1, so "0100" on
// a four-lane vector means only lane 1 may be used.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/LaneUsageAnalysis.h"
#include "bishengir/Analysis/LaneUsageModels.h"
#include "bishengir/Interfaces/LaneUsageInterfaces.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/StringRef.h"

#include "gtest/gtest.h"

#include <functional>
#include <memory>
#include <optional>
#include <signal.h>
#include <string>

using namespace mlir;
using bishengir::LaneDependencyMap;
using bishengir::LaneProducerFn;
using bishengir::LaneUsageAnalysis;

namespace {

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

DialectRegistry makeRegistry(bool withModels) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                  vector::VectorDialect, scf::SCFDialect,
                  cf::ControlFlowDialect, tensor::TensorDialect>();
  if (withModels)
    bishengir::registerLaneUsageModels(registry);
  return registry;
}

LaneUsageAnalysis::Options transferReadOptions() {
  LaneUsageAnalysis::Options options;
  options.addProducer<vector::TransferReadOp>(
      bishengir::makeTransferReadProducer());
  return options;
}

// Every lane meaningful: the bit-pattern view used by clients that reason
// about observed padding values, e.g. the pull-scalar-args lane proof.
LaneUsageAnalysis::Options allLanesMeaningfulOptions() {
  LaneUsageAnalysis::Options options;
  options.addProducer<vector::TransferReadOp>(
      bishengir::makeAllLanesMeaningfulProducer());
  return options;
}

// Producers from two dialects: vector.transfer_read and arith.constant.
LaneUsageAnalysis::Options transferReadAndConstantOptions() {
  LaneUsageAnalysis::Options options;
  options.addProducer<vector::TransferReadOp>(
      bishengir::makeTransferReadProducer());
  options.addProducer<arith::ConstantOp>(
      [](OpResult, llvm::BitVector &) { return success(); });
  return options;
}

// arith.constant as the only producer, for C++-built defensive IR.
LaneUsageAnalysis::Options constantProducerOptions() {
  LaneUsageAnalysis::Options options;
  options.addProducer<arith::ConstantOp>(
      [](OpResult, llvm::BitVector &) { return success(); });
  return options;
}

LaneUsageAnalysis::Options emptyOptions() {
  return LaneUsageAnalysis::Options();
}

struct AnalysisHolder {
  std::unique_ptr<MLIRContext> ctx;
  OwningOpRef<ModuleOp> module;
  func::FuncOp func;
  std::unique_ptr<LaneUsageAnalysis> analysis;
};

AnalysisHolder analyze(llvm::StringRef ir, LaneUsageAnalysis::Options options,
                       bool withModels = true,
                       std::function<void(MLIRContext &)> attach = nullptr) {
  AnalysisHolder holder;
  holder.ctx = std::make_unique<MLIRContext>(makeRegistry(withModels));
  holder.module = parseSourceString<ModuleOp>(ir, holder.ctx.get());
  assert(holder.module && "failed to parse test IR");
  if (attach)
    attach(*holder.ctx);
  holder.func = holder.module->lookupSymbol<func::FuncOp>("test");
  assert(holder.func && "test IR must contain @test");
  holder.analysis = std::make_unique<LaneUsageAnalysis>(holder.func, options);
  return holder;
}

template <typename OpT> OpT findOp(Operation *func, unsigned index = 0) {
  OpT found;
  unsigned seen = 0;
  func->walk<WalkOrder::PreOrder>([&](OpT op) {
    if (seen++ == index)
      found = op;
  });
  return found;
}

Value findTransferRead(Operation *func, unsigned index = 0) {
  return findOp<vector::TransferReadOp>(func, index).getVector();
}

// Mask string, lane 0 first.
std::string maskString(const llvm::BitVector &mask) {
  std::string result;
  for (unsigned i = 0; i < mask.size(); ++i)
    result.push_back(mask.test(i) ? '1' : '0');
  return result;
}

void expectMask(const LaneUsageAnalysis &analysis, Value v,
                llvm::StringRef expected) {
  const llvm::BitVector *mask = analysis.getLaneUsage(v);
  ASSERT_NE(mask, nullptr) << "value unexpectedly untracked";
  EXPECT_EQ(maskString(*mask), expected.str());
}

void expectUntracked(const LaneUsageAnalysis &analysis, Value v) {
  EXPECT_FALSE(analysis.isTracked(v));
  EXPECT_EQ(analysis.getLaneUsage(v), nullptr);
  EXPECT_TRUE(analysis.mayBeUsed(v, 0));
  EXPECT_FALSE(analysis.isCompletelyUnused(v));
}

void expectSubset(const llvm::BitVector &subset, const llvm::BitVector &set) {
  ASSERT_EQ(subset.size(), set.size());
  for (unsigned i = 0; i < subset.size(); ++i)
    EXPECT_FALSE(subset.test(i) && !set.test(i))
        << "bit " << i << " set in baseline but not in extended mask";
}

Block *nthBlock(func::FuncOp func, unsigned index) {
  Region &body = func.getBody();
  auto it = body.begin();
  std::advance(it, index);
  return &*it;
}

std::optional<VectorType> trackable(Type t) {
  if (auto vec = dyn_cast<VectorType>(t);
      vec && vec.hasStaticShape() && !vec.isScalable())
    return vec;
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// Simple values, scalar operations, full versus partial use
//===----------------------------------------------------------------------===//

TEST(LaneUsageSimpleValues, ScalarOnlyFunctionHasNoTrackedValues) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%a: f32, %b: f32) -> f32 {
    %c = arith.constant 1.0 : f32
    %d = arith.addf %a, %b : f32
    %e = arith.mulf %d, %c : f32
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value add = findOp<arith::AddFOp>(holder.func).getResult();
  expectUntracked(*holder.analysis, add);
}

TEST(LaneUsageSimpleValues, RootWithNoUsersIsCompletelyUnused) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    return %pad : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  expectMask(*holder.analysis, v, "0000");
  EXPECT_TRUE(holder.analysis->isCompletelyUnused(v));
  EXPECT_FALSE(holder.analysis->mayBeUsed(v, 0));
}

TEST(LaneUsageSimpleValues, RootReturnedDemandsAllLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    return %v : vector<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

TEST(LaneUsageSimpleValues, TerminalOpsDemandAllLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %mem2: memref<4xf32>,
                  %mem3: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v0 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %v1 = vector.transfer_read %mem2[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %v2 = vector.transfer_read %mem3[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    vector.transfer_write %v0, %mem[%c0] : vector<4xf32>, memref<4xf32>
    vector.store %v1, %mem2[%c0] : memref<4xf32>, vector<4xf32>
    %r = vector.reduction <add>, %v2 : vector<4xf32> into f32
    return %r : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func, 0), "1111");
  expectMask(*holder.analysis, findTransferRead(holder.func, 1), "1111");
  expectMask(*holder.analysis, findTransferRead(holder.func, 2), "1111");
}

TEST(LaneUsageSimpleValues, MultipleUsesUnion) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e0 = vector.extract %v[0] : f32 from vector<4xf32>
    %e3 = vector.extract %v[3] : f32 from vector<4xf32>
    %s = arith.addf %e0, %e3 : f32
    return %s : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1001");
}

TEST(LaneUsageSimpleValues, ElementwiseDerivedDemand) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d = arith.addf %v, %v : vector<4xf32>
    %e = vector.extract %d[2] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  expectMask(*holder.analysis, v, "0010");
  expectMask(*holder.analysis, d, "0010");
}

TEST(LaneUsageSimpleValues, ElementwiseDerivedNoUsers) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d = arith.addf %v, %v : vector<4xf32>
    return %pad : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  expectMask(*holder.analysis, v, "0000");
  expectMask(*holder.analysis, d, "0000");
  EXPECT_TRUE(holder.analysis->isCompletelyUnused(d));
}

TEST(LaneUsageSimpleValues, RowMajorLinearization) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<2x2xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0, %c0], %pad
        : memref<2x2xf32>, vector<2x2xf32>
    %e = vector.extract %v[1, 0] : f32 from vector<2x2xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Row-major lane of [1, 0] in 2x2 is 2.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
}

TEST(LaneUsageSimpleValues, Rank0VectorHasOneLane) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test() -> vector<f32> {
    %v = arith.constant dense<1.0> : vector<f32>
    return %v : vector<f32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadAndConstantOptions());
  Value v = findOp<arith::ConstantOp>(holder.func).getResult();
  expectMask(*holder.analysis, v, "1");
}

TEST(LaneUsageSimpleValues, ElementTypeDoesNotAffectTracking) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xi32>) -> vector<4xi32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0 : i32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xi32>, vector<4xi32>
    return %v : vector<4xi32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

//===----------------------------------------------------------------------===//
// Producer registration
//===----------------------------------------------------------------------===//

TEST(LaneUsageProducerRegistration, EmptyRegistryIsConservative) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    return %v : vector<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, emptyOptions());
  expectUntracked(*holder.analysis, findTransferRead(holder.func));
}

TEST(LaneUsageProducerRegistration, TwoDialectsInOneRegistry) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %c = arith.constant dense<1.0> : vector<4xf32>
    %s = arith.addf %v, %c : vector<4xf32>
    return %s : vector<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadAndConstantOptions());
  Value v = findTransferRead(holder.func);
  Value c = findOp<arith::ConstantOp>(holder.func, 2).getResult();
  Value s = findOp<arith::AddFOp>(holder.func).getResult();
  EXPECT_TRUE(holder.analysis->isTracked(v));
  EXPECT_TRUE(holder.analysis->isTracked(c));
  expectMask(*holder.analysis, v, "1111");
  expectMask(*holder.analysis, c, "1111");
  expectMask(*holder.analysis, s, "1111");
}

TEST(LaneUsageProducerRegistration, CallbackFailureLeavesResultUntracked) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    return %v : vector<4xf32>
  }
}
)mlir";
  LaneUsageAnalysis::Options options;
  options.addProducer<vector::TransferReadOp>(
      [](OpResult, llvm::BitVector &) { return failure(); });
  AnalysisHolder holder = analyze(kIR, options);
  expectUntracked(*holder.analysis, findTransferRead(holder.func));
}

TEST(LaneUsageProducerRegistration, CallbackSuccessOnNonVectorIsUntracked) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test() -> f32 {
    %c = arith.constant 1.0 : f32
    return %c : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, constantProducerOptions());
  expectUntracked(*holder.analysis,
                  findOp<arith::ConstantOp>(holder.func).getResult());
}

#if GTEST_HAS_DEATH_TEST
TEST(LaneUsageProducerRegistration, DuplicateRegistrationIsFatal) {
  EXPECT_EXIT(
      {
        LaneUsageAnalysis::Options options;
        options.addProducer<vector::TransferReadOp>(
            bishengir::makeTransferReadProducer());
        options.addProducer<vector::TransferReadOp>(
            bishengir::makeTransferReadProducer());
      },
      ::testing::KilledBySignal(SIGABRT), "already registered");
}
#endif

//===----------------------------------------------------------------------===//
// Inactive lanes
//===----------------------------------------------------------------------===//

TEST(LaneUsageInactiveLanes, ConstantMaskFiltersExposedMask) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %mask
        : memref<4xf32>, vector<4xf32>
    return %v : vector<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Internal class demand is 1111; exposed root mask is 1010.
  expectMask(*holder.analysis, findTransferRead(holder.func), "1010");
}

TEST(LaneUsageInactiveLanes, DynamicMaskCarriesNoInactiveInfo) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %mask: vector<4xi1>)
      -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad, %mask
        : memref<4xf32>, vector<4xf32>
    return %v : vector<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

TEST(LaneUsageInactiveLanes, InBoundsDoesNotCreateInactiveLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> vector<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %mask {in_bounds = [true]}
        : memref<4xf32>, vector<4xf32>
    return %v : vector<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // in_bounds is independent of the execution mask: the exposed mask still
  // shows only the lanes enabled by the constant mask.
  expectMask(*holder.analysis, findTransferRead(holder.func), "1010");
}

TEST(LaneUsageInactiveLanes, ExtractedInactiveLaneReportsUnused) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %mask
        : memref<4xf32>, vector<4xf32>
    %e = vector.extract %v[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  // Demand on lane 1 was recorded internally, but lane 1 is inactive: the
  // meaningful produced value is unused. Observation of the padding value is
  // deliberately out of scope for the filtered root query.
  expectMask(*holder.analysis, v, "0000");
  EXPECT_TRUE(holder.analysis->isCompletelyUnused(v));
  EXPECT_FALSE(holder.analysis->mayBeUsed(v, 1));
}

TEST(LaneUsageInactiveLanes, AllLanesMeaningfulTracksPaddingValue) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %mask
        : memref<4xf32>, vector<4xf32>
    %e = vector.extract %v[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  LaneUsageAnalysis::Options options;
  options.addProducer<vector::TransferReadOp>(
      bishengir::makeAllLanesMeaningfulProducer());
  AnalysisHolder holder = analyze(kIR, options);
  Value v = findTransferRead(holder.func);
  // The bit-pattern view: no lane is a placeholder, so the masked-off lane
  // is an ordinary tracked lane and the extract demands it.
  expectMask(*holder.analysis, v, "0100");
  EXPECT_TRUE(holder.analysis->mayBeUsed(v, 1));
  EXPECT_FALSE(holder.analysis->isCompletelyUnused(v));
}

//===----------------------------------------------------------------------===//
// Masked tensor writes
//===----------------------------------------------------------------------===//

// The transfer_write usage model reports the lanes its constant mask
// enables; demand then propagates back through the elementwise multiply.
TEST(LaneUsageMaskedTensorWrite, ConstantMaskPrefixIsUsed) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> tensor<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %rmask = vector.constant_mask [1] : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %rmask {in_bounds = [true]}
        : memref<4xf32>, vector<4xf32>
    %x = arith.mulf %v, %v : vector<4xf32>
    %wmask = vector.constant_mask [1] : vector<4xi1>
    %dst = tensor.empty() : tensor<4xf32>
    %w = vector.transfer_write %x, %dst[%c0], %wmask {in_bounds = [true]}
        : vector<4xf32>, tensor<4xf32>
    return %w : tensor<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, allLanesMeaningfulOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1000");
}

TEST(LaneUsageMaskedTensorWrite, TwoLaneWriteDemandsTwoLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> tensor<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %rmask = vector.constant_mask [1] : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %rmask {in_bounds = [true]}
        : memref<4xf32>, vector<4xf32>
    %x = arith.mulf %v, %v : vector<4xf32>
    %wmask = vector.constant_mask [2] : vector<4xi1>
    %dst = tensor.empty() : tensor<4xf32>
    %w = vector.transfer_write %x, %dst[%c0], %wmask {in_bounds = [true]}
        : vector<4xf32>, tensor<4xf32>
    return %w : tensor<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, allLanesMeaningfulOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1100");
}

TEST(LaneUsageMaskedTensorWrite, DynamicWriteMaskDemandsAllLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %wmask: vector<4xi1>) -> tensor<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %rmask = vector.constant_mask [1] : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %rmask {in_bounds = [true]}
        : memref<4xf32>, vector<4xf32>
    %x = arith.mulf %v, %v : vector<4xf32>
    %dst = tensor.empty() : tensor<4xf32>
    %w = vector.transfer_write %x, %dst[%c0], %wmask {in_bounds = [true]}
        : vector<4xf32>, tensor<4xf32>
    return %w : tensor<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, allLanesMeaningfulOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

TEST(LaneUsageMaskedTensorWrite, UnmaskedWriteDemandsAllLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> tensor<4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %rmask = vector.constant_mask [1] : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %rmask {in_bounds = [true]}
        : memref<4xf32>, vector<4xf32>
    %x = arith.mulf %v, %v : vector<4xf32>
    %dst = tensor.empty() : tensor<4xf32>
    %w = vector.transfer_write %x, %dst[%c0] {in_bounds = [true]}
        : vector<4xf32>, tensor<4xf32>
    return %w : tensor<4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, allLanesMeaningfulOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

// A lane-1 extract alongside the one-lane write unions its own demand.
TEST(LaneUsageMaskedTensorWrite, ExtractAddsToWriteDemand) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %rmask = vector.constant_mask [1] : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %rmask {in_bounds = [true]}
        : memref<4xf32>, vector<4xf32>
    %x = arith.mulf %v, %v : vector<4xf32>
    %e = vector.extract %x[1] : f32 from vector<4xf32>
    %wmask = vector.constant_mask [1] : vector<4xi1>
    %dst = tensor.empty() : tensor<4xf32>
    %w = vector.transfer_write %x, %dst[%c0], %wmask {in_bounds = [true]}
        : vector<4xf32>, tensor<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, allLanesMeaningfulOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1100");
}

// The motivating two-read VF shape: two masked 64-lane reads, an elementwise
// multiply chain, and a one-lane masked tensor write. With the write model
// active, the write demands only lane 0 of each read (baseline without the
// model: all 64 lanes).
TEST(LaneUsageMaskedTensorWrite, MotivatingTwoReadVF) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%a: tensor<1xf32>, %b: tensor<1xf32>, %out: tensor<1xf32>)
      -> tensor<1xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.000000e+00 : f32
    %minus_one = arith.constant dense<-1.000000e+00> : vector<64xf32>
    %mask = vector.constant_mask [1] : vector<64xi1>
    %va = vector.transfer_read %a[%c0], %pad, %mask {in_bounds = [true]}
        : tensor<1xf32>, vector<64xf32>
    %vb = vector.transfer_read %b[%c0], %pad, %mask {in_bounds = [true]}
        : tensor<1xf32>, vector<64xf32>
    %p0 = arith.mulf %va, %vb : vector<64xf32>
    %p1 = arith.mulf %p0, %minus_one : vector<64xf32>
    %w = vector.transfer_write %p1, %out[%c0], %mask {in_bounds = [true]}
        : vector<64xf32>, tensor<1xf32>
    return %w : tensor<1xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, allLanesMeaningfulOptions());
  expectMask(
      *holder.analysis, findTransferRead(holder.func, 0),
      "1000000000000000000000000000000000000000000000000000000000000000");
  expectMask(
      *holder.analysis, findTransferRead(holder.func, 1),
      "1000000000000000000000000000000000000000000000000000000000000000");
  // The claimed baseline: the same VF without the registered write model
  // falls back to demanding all 64 lanes of both reads.
  AnalysisHolder baseline = analyze(kIR, allLanesMeaningfulOptions(),
                                    /*withModels=*/false);
  expectMask(
      *baseline.analysis, findTransferRead(baseline.func, 0),
      "1111111111111111111111111111111111111111111111111111111111111111");
  expectMask(
      *baseline.analysis, findTransferRead(baseline.func, 1),
      "1111111111111111111111111111111111111111111111111111111111111111");
}

//===----------------------------------------------------------------------===//
// Control flow, loops, nested regions
//===----------------------------------------------------------------------===//

TEST(LaneUsageControlFlow, CondBrBothEdgesShareClass) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    cf.cond_br %cond, ^bb1(%v : vector<4xf32>), ^bb2(%v : vector<4xf32>)
  ^bb1(%a : vector<4xf32>):
    %x = vector.extract %a[1] : f32 from vector<4xf32>
    return %x : f32
  ^bb2(%b : vector<4xf32>):
    %y = vector.extract %b[3] : f32 from vector<4xf32>
    return %y : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value a = nthBlock(holder.func, 1)->getArgument(0);
  Value b = nthBlock(holder.func, 2)->getArgument(0);
  expectMask(*holder.analysis, findTransferRead(holder.func), "0101");
  expectMask(*holder.analysis, a, "0101");
  expectMask(*holder.analysis, b, "0101");
}

TEST(LaneUsageControlFlow, CfBrIdentityForwarding) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    cf.br ^bb1(%v : vector<4xf32>)
  ^bb1(%a : vector<4xf32>):
    %x = vector.extract %a[2] : f32 from vector<4xf32>
    return %x : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value a = nthBlock(holder.func, 1)->getArgument(0);
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
  expectMask(*holder.analysis, a, "0010");
}

TEST(LaneUsageControlFlow, ScfIfRegionResultsUnify) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.if %cond -> (vector<4xf32>) {
      scf.yield %v : vector<4xf32>
    } else {
      scf.yield %v : vector<4xf32>
    }
    %e = vector.extract %r[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value r = findOp<scf::IfOp>(holder.func).getResult(0);
  expectMask(*holder.analysis, findTransferRead(holder.func), "0100");
  expectMask(*holder.analysis, r, "0100");
}

TEST(LaneUsageControlFlow, TwoRootsInOneClassFilterPerRoot) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %m1 = arith.constant dense<[true, false, false, false]> : vector<4xi1>
    %v1 = vector.transfer_read %mem[%c0], %pad, %m1
        : memref<4xf32>, vector<4xf32>
    %v2 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.if %cond -> (vector<4xf32>) {
      scf.yield %v1 : vector<4xf32>
    } else {
      scf.yield %v2 : vector<4xf32>
    }
    %e0 = vector.extract %r[0] : f32 from vector<4xf32>
    %e1 = vector.extract %r[1] : f32 from vector<4xf32>
    return %e1 : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Shared internal demand is 1100; v1 filters its inactive lanes 1..3.
  expectMask(*holder.analysis, findTransferRead(holder.func, 0), "1000");
  expectMask(*holder.analysis, findTransferRead(holder.func, 1), "1100");
}

TEST(LaneUsageControlFlow, UseVisitedBeforeForwardingEdge) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %w = arith.constant dense<0.0> : vector<4xf32>
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    cf.br ^use(%w : vector<4xf32>)
  ^use(%a : vector<4xf32>):
    %e = vector.extract %a[1] : f32 from vector<4xf32>
    return %e : f32
  ^late:
    cf.br ^use(%v : vector<4xf32>)
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // The use block is walked before the block holding the %v forwarding
  // edge; the late merge must still expose the recorded demand to the root.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0100");
}

TEST(LaneUsageControlFlow, LoopCarriedShuffleCycleReachesFixpoint) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.for %iv = %c0 to %n step %c1
        iter_args(%acc = %v) -> (vector<4xf32>) {
      %next = vector.shuffle %acc, %acc [3, 0, 1, 2]
          : vector<4xf32>, vector<4xf32>
      scf.yield %next : vector<4xf32>
    }
    %e = vector.extract %r[0] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // The shuffle map rotates lanes; demanding lane 0 pulls in 3, 2, 1 in
  // turn. The local fixpoint must terminate and reach all lanes.
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

// A worklist item enqueued by the first forwarding edge of a branch must
// still find the dependency records after the second edge of the same
// branch re-parents its class and moves those records elsewhere.
TEST(LaneUsageControlFlow, PendingDemandSurvivesClassReparenting) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %u = arith.constant dense<0.0> : vector<4xf32>
    %w = arith.constant dense<1.0> : vector<4xf32>
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %s = vector.shuffle %v, %v [0, 1, 2, 3]
        : vector<4xf32>, vector<4xf32>
    cf.br ^bb1(%u, %s : vector<4xf32>, vector<4xf32>)
  ^bb1(%p : vector<4xf32>, %q : vector<4xf32>):
    %e1 = vector.extract %p[0] : f32 from vector<4xf32>
    %e2 = vector.extract %w[0] : f32 from vector<4xf32>
    cf.br ^bb1(%q, %w : vector<4xf32>, vector<4xf32>)
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Lane 0 of %v feeds %e1 through the shuffle; dropping the pending
  // demand here would report the live read as completely unused.
  Value v = findTransferRead(holder.func);
  expectMask(*holder.analysis, v, "1000");
  EXPECT_FALSE(holder.analysis->isCompletelyUnused(v));
}

TEST(LaneUsageControlFlow, ScfForIdentityForwarding) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.for %iv = %c0 to %n step %c1
        iter_args(%acc = %v) -> (vector<4xf32>) {
      scf.yield %acc : vector<4xf32>
    }
    %e = vector.extract %r[2] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value acc = findOp<scf::ForOp>(holder.func).getRegionIterArgs()[0];
  Value r = findOp<scf::ForOp>(holder.func).getResult(0);
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
  expectMask(*holder.analysis, acc, "0010");
  expectMask(*holder.analysis, r, "0010");
}

TEST(LaneUsageControlFlow, DerivedValueCarriedByLoop) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %pad = arith.constant 0.0 : f32
    %cst = arith.constant dense<1.0> : vector<4xf32>
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.for %iv = %c0 to %n step %c1
        iter_args(%acc = %v) -> (vector<4xf32>) {
      %d = arith.addf %acc, %cst : vector<4xf32>
      scf.yield %d : vector<4xf32>
    }
    %e = vector.extract %r[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  // Walk order: %c0, %c1, %pad, %cst; the vector constant is fourth.
  Value cst = findOp<arith::ConstantOp>(holder.func, 3).getResult();
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  expectMask(*holder.analysis, v, "0100");
  expectMask(*holder.analysis, d, "0100");
  // %cst has no registered producer: it is not exposed as tracked.
  expectUntracked(*holder.analysis, cst);
}

TEST(LaneUsageControlFlow, MutuallyDependentLoopCarriedClasses) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %pad = arith.constant 0.0 : f32
    %v0 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %v1 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r:2 = scf.for %iv = %c0 to %n step %c1
        iter_args(%a = %v0, %b = %v1)
        -> (vector<4xf32>, vector<4xf32>) {
      %x = vector.shuffle %a, %b [0, 4, 1, 5]
          : vector<4xf32>, vector<4xf32>
      %y = vector.shuffle %b, %a [0, 4, 1, 5]
          : vector<4xf32>, vector<4xf32>
      scf.yield %y, %x : vector<4xf32>, vector<4xf32>
    }
    %e = vector.extract %r#0[0] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // %r#0 lane 0 flows through %y into %b lane 0 and back through %x into
  // %a lane 0: the two classes cross-propagate and must terminate.
  expectMask(*holder.analysis, findTransferRead(holder.func, 0), "1000");
  expectMask(*holder.analysis, findTransferRead(holder.func, 1), "1000");
}

TEST(LaneUsageControlFlow, ScfWhileConditionForwardsArgs) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.while (%acc = %v) : (vector<4xf32>) -> (vector<4xf32>) {
      scf.condition(%cond) %acc : vector<4xf32>
    } do {
    ^bb0(%arg : vector<4xf32>):
      scf.yield %arg : vector<4xf32>
    }
    %e = vector.extract %r[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // scf.condition forwards its args (the i1 condition itself is operand 0
  // and is not forwarded): the while entry, both condition successors, and
  // the do-region yield all unify %v with the result.
  Value r = findOp<scf::WhileOp>(holder.func).getResult(0);
  expectMask(*holder.analysis, findTransferRead(holder.func), "0100");
  expectMask(*holder.analysis, r, "0100");
}

TEST(LaneUsageControlFlow, NestedRegionUseIsOrdinaryUse) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %s = scf.if %cond -> (f32) {
      %e = vector.extract %v[2] : f32 from vector<4xf32>
      scf.yield %e : f32
    } else {
      scf.yield %pad : f32
    }
    return %s : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // The extract sits inside the scf.if region and %v is not a region
  // result; the nested use still demands lane 2.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
}

TEST(LaneUsageControlFlow, DerivedValueThroughRegionKeepsProvenance) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %cond: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %v2 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %r = scf.if %cond -> (vector<4xf32>) {
      %d = arith.addf %v, %v : vector<4xf32>
      scf.yield %d : vector<4xf32>
    } else {
      scf.yield %v2 : vector<4xf32>
    }
    %e = vector.extract %r[0] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func, 0);
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  // Demand on %r lane 0 reaches %v through %d's dependency map forwarded
  // out of the region; %v itself never crosses a control-flow edge.
  expectMask(*holder.analysis, v, "1000");
  expectMask(*holder.analysis, d, "1000");
}

TEST(LaneUsageControlFlow, UnreachableUseStillContributesDemand) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    cf.br ^end
  ^dead:
    %e = vector.extract %v[2] : f32 from vector<4xf32>
    return %e : f32
  ^end:
    return %pad : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // No reachability refinement: the syntactic use still demands lane 2.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
}

TEST(LaneUsageControlFlow, SharedValueIsIdempotent) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    cf.br ^bb1(%v, %v : vector<4xf32>, vector<4xf32>)
  ^bb1(%a : vector<4xf32>, %b : vector<4xf32>):
    %x = vector.extract %a[1] : f32 from vector<4xf32>
    %y = vector.extract %b[2] : f32 from vector<4xf32>
    %s = arith.addf %x, %y : f32
    return %s : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Forwarding the same value to two block arguments is idempotent; the
  // mask is the union with no double-count-dependent behavior.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0110");
}

//===----------------------------------------------------------------------===//
// Defensive control flow, built through C++ without verification
//===----------------------------------------------------------------------===//

struct Built {
  std::unique_ptr<MLIRContext> ctx;
  OwningOpRef<ModuleOp> module;
  func::FuncOp func;
};

Built buildFunction(bool withModels) {
  Built built;
  built.ctx = std::make_unique<MLIRContext>(makeRegistry(withModels));
  built.ctx->getOrLoadDialect<func::FuncDialect>();
  built.ctx->getOrLoadDialect<arith::ArithDialect>();
  built.ctx->getOrLoadDialect<vector::VectorDialect>();
  built.ctx->getOrLoadDialect<cf::ControlFlowDialect>();
  OpBuilder b(built.ctx.get());
  built.module = b.create<ModuleOp>(b.getUnknownLoc());
  b.setInsertionPointToStart(&built.module->getBodyRegion().front());
  built.func = b.create<func::FuncOp>(
      b.getUnknownLoc(), "test", FunctionType::get(built.ctx.get(), {}, {}));
  built.func.addEntryBlock();
  return built;
}

// Creates `cf.br ^dest(operands)` through a generic OperationState, so
// operand/argument type mismatches and exotic target types stay
// constructible without verifier interference.
Operation *createBranch(OpBuilder &b, Block *dest, ValueRange operands) {
  OperationState state(b.getUnknownLoc(), cf::BranchOp::getOperationName());
  state.addOperands(operands);
  state.addSuccessors(dest);
  return b.create(state);
}

TEST(LaneUsageDefensiveControlFlow, TypeChangingEdgeFallsBack) {
  Built built = buildFunction(/*withModels=*/false);
  OpBuilder b(&built.func.getBody());
  Location loc = b.getUnknownLoc();
  VectorType f32Vec = VectorType::get({4}, b.getF32Type());
  Value v = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(0.0f)));
  Block *mismatch = b.createBlock(&built.func.getBody());
  // Equal lane counts, different element types: not identity forwarding.
  mismatch->addArgument(VectorType::get({4}, b.getI32Type()), loc);
  b.create<func::ReturnOp>(loc, ValueRange{v});
  b.setInsertionPointToEnd(&built.func.getBody().front());
  createBranch(b, mismatch, v);
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  expectMask(analysis, v, "1111");
}

TEST(LaneUsageDefensiveControlFlow, ScalarTargetEdgeFallsBack) {
  Built built = buildFunction(/*withModels=*/false);
  OpBuilder b(&built.func.getBody());
  Location loc = b.getUnknownLoc();
  VectorType f32Vec = VectorType::get({4}, b.getF32Type());
  Value v = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(0.0f)));
  Block *scalarTarget = b.createBlock(&built.func.getBody());
  scalarTarget->addArgument(b.getF32Type(), loc);
  b.create<func::ReturnOp>(loc, ValueRange{v});
  b.setInsertionPointToEnd(&built.func.getBody().front());
  createBranch(b, scalarTarget, v);
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  expectMask(analysis, v, "1111");
}

TEST(LaneUsageDefensiveControlFlow, ScalableTargetHasNoClass) {
  Built built = buildFunction(/*withModels=*/false);
  OpBuilder b(&built.func.getBody());
  Location loc = b.getUnknownLoc();
  VectorType f32Vec = VectorType::get({4}, b.getF32Type());
  Value v = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(0.0f)));
  VectorType scalable = VectorType::get({4}, b.getF32Type(), {true});
  Block *scalableTarget = b.createBlock(&built.func.getBody());
  scalableTarget->addArgument(scalable, loc);
  b.create<func::ReturnOp>(loc, ValueRange{v});
  b.setInsertionPointToEnd(&built.func.getBody().front());
  createBranch(b, scalableTarget, v);
  // Must not crash and must not create a class for the scalable target.
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  expectMask(analysis, v, "1111");
  EXPECT_FALSE(analysis.isTracked(scalableTarget->getArgument(0)));
}

// Branch interface model that forwards only operand 0 of the attached op.
struct ForwardFirstOperandBranchModel
    : public BranchOpInterface::FallbackModel<ForwardFirstOperandBranchModel> {
  ::mlir::SuccessorOperands getSuccessorOperands(Operation *op,
                                                 unsigned) const {
    return ::mlir::SuccessorOperands(::mlir::MutableOperandRange(op, 0, 1));
  }
  ::std::optional<::mlir::BlockArgument>
  getSuccessorBlockArgument(Operation *op, unsigned operandIndex) const {
    auto branch = ::mlir::cast<BranchOpInterface>(op);
    for (unsigned i = 0, e = op->getNumSuccessors(); i != e; ++i)
      if (::std::optional<::mlir::BlockArgument> arg =
              ::mlir::detail::getBranchSuccessorArgument(
                  branch.getSuccessorOperands(i), operandIndex,
                  op->getSuccessor(i)))
        return arg;
    return ::std::nullopt;
  }
  ::mlir::Block *
  getSuccessorForOperands(Operation *,
                          ::llvm::ArrayRef<::mlir::Attribute>) const {
    return nullptr;
  }
  bool areTypesCompatible(Operation *, ::mlir::Type lhs,
                          ::mlir::Type rhs) const {
    return lhs == rhs;
  }
};

// Branch interface model that fails to enumerate any edge.
struct EmptyBranchModel
    : public BranchOpInterface::FallbackModel<EmptyBranchModel> {
  ::mlir::SuccessorOperands getSuccessorOperands(Operation *op,
                                                 unsigned) const {
    return ::mlir::SuccessorOperands(::mlir::MutableOperandRange(op, 0, 0));
  }
  ::std::optional<::mlir::BlockArgument>
  getSuccessorBlockArgument(Operation *op, unsigned operandIndex) const {
    auto branch = ::mlir::cast<BranchOpInterface>(op);
    for (unsigned i = 0, e = op->getNumSuccessors(); i != e; ++i)
      if (::std::optional<::mlir::BlockArgument> arg =
              ::mlir::detail::getBranchSuccessorArgument(
                  branch.getSuccessorOperands(i), operandIndex,
                  op->getSuccessor(i)))
        return arg;
    return ::std::nullopt;
  }
  ::mlir::Block *
  getSuccessorForOperands(Operation *,
                          ::llvm::ArrayRef<::mlir::Attribute>) const {
    return nullptr;
  }
  bool areTypesCompatible(Operation *, ::mlir::Type lhs,
                          ::mlir::Type rhs) const {
    return lhs == rhs;
  }
};

// vector.yield given a successor block; the forwarding behavior comes from
// an attached external BranchOpInterface model. The IR is deliberately not
// verifier-clean (a yield with a function-level block successor), so it is
// built in C++.
struct BranchOpCase {
  std::unique_ptr<MLIRContext> ctx;
  OwningOpRef<ModuleOp> module;
  func::FuncOp func;
  Value v0;
  Value v1;
};

BranchOpCase buildAddfBranchOp(bool forwardFirst,
                               bool withSuccessorArg = true) {
  BranchOpCase built;
  // Keep the standard models attached: the successor's extract must stay
  // lane-precise for the forwarded operand to keep its precision.
  built.ctx = std::make_unique<MLIRContext>(makeRegistry(/*withModels=*/true));
  built.ctx->getOrLoadDialect<arith::ArithDialect>();
  built.ctx->getOrLoadDialect<vector::VectorDialect>();
  built.ctx->getOrLoadDialect<func::FuncDialect>();
  if (forwardFirst)
    vector::YieldOp::attachInterface<ForwardFirstOperandBranchModel>(
        *built.ctx);
  else
    vector::YieldOp::attachInterface<EmptyBranchModel>(*built.ctx);

  OpBuilder b(built.ctx.get());
  built.module = b.create<ModuleOp>(b.getUnknownLoc());
  b.setInsertionPointToStart(&built.module->getBodyRegion().front());
  built.func = b.create<func::FuncOp>(
      b.getUnknownLoc(), "test",
      FunctionType::get(built.ctx.get(), {},
                        {VectorType::get({4}, b.getF32Type())}));
  Block *entry = built.func.addEntryBlock();
  b.setInsertionPointToEnd(entry);
  Location loc = b.getUnknownLoc();
  VectorType f32Vec = VectorType::get({4}, b.getF32Type());

  built.v0 = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(0.0f)));
  built.v1 = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(1.0f)));

  Block *succ = b.createBlock(&built.func.getBody());
  if (withSuccessorArg) {
    succ->addArgument(f32Vec, loc);
    b.create<vector::ExtractOp>(loc, succ->getArgument(0),
                                ArrayRef<int64_t>{2});
  }
  Value out = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(2.0f)));
  b.create<func::ReturnOp>(loc, ValueRange{out});

  b.setInsertionPointToEnd(entry);
  OperationState state(loc, vector::YieldOp::getOperationName());
  state.addOperands({built.v0, built.v1});
  state.addSuccessors(succ);
  b.create(state);
  return built;
}

TEST(LaneUsageDefensiveControlFlow, NonForwardedOperandGetsFallback) {
  BranchOpCase built = buildAddfBranchOp(/*forwardFirst=*/true);
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  // Operand 0 is forwarded through the branch interface to the successor
  // arg, whose extract demands lane 2 only.
  expectMask(analysis, built.v0, "0010");
  // Operand 1 is not forwarded: conservative all-lanes demand.
  expectMask(analysis, built.v1, "1111");
}

TEST(LaneUsageDefensiveControlFlow, UnenumeratedEdgeGetsFallback) {
  BranchOpCase built = buildAddfBranchOp(/*forwardFirst=*/false);
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  // The interface fails to enumerate the edge: both operands fall back.
  expectMask(analysis, built.v0, "1111");
  expectMask(analysis, built.v1, "1111");
}

//===----------------------------------------------------------------------===//
// Derived values and lane-dependency maps (parsed IR)
//===----------------------------------------------------------------------===//

TEST(LaneUsageDerived, ElementwiseTwoTrackedOperands) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %mem2: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v0 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %v1 = vector.transfer_read %mem2[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d = arith.addf %v0, %v1 : vector<4xf32>
    %e = vector.extract %d[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  expectMask(*holder.analysis, findTransferRead(holder.func, 0), "0100");
  expectMask(*holder.analysis, findTransferRead(holder.func, 1), "0100");
  expectMask(*holder.analysis, d, "0100");
}

TEST(LaneUsageDerived, ThreeStageElementwiseChain) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d1 = arith.addf %v, %v : vector<4xf32>
    %d2 = arith.mulf %d1, %d1 : vector<4xf32>
    %d3 = arith.addf %d2, %d2 : vector<4xf32>
    %e = vector.extract %d3[3] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  expectMask(*holder.analysis, v, "0001");
  expectMask(*holder.analysis, findOp<arith::AddFOp>(holder.func).getResult(),
             "0001");
  expectMask(*holder.analysis, findOp<arith::MulFOp>(holder.func).getResult(),
             "0001");
  // The third addf is the second AddFOp in walk order.
  expectMask(*holder.analysis,
             findOp<arith::AddFOp>(holder.func, 1).getResult(), "0001");
}

TEST(LaneUsageDerived, TwoDerivedBranchesFromOneRoot) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d1 = arith.addf %v, %v : vector<4xf32>
    %d2 = arith.mulf %v, %v : vector<4xf32>
    %e1 = vector.extract %d1[0] : f32 from vector<4xf32>
    %e2 = vector.extract %d2[2] : f32 from vector<4xf32>
    %s = arith.addf %e1, %e2 : f32
    return %s : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Lanes 0 and 2: bit string is lane 0 first.
  expectMask(*holder.analysis, findTransferRead(holder.func), "1010");
  expectMask(*holder.analysis,
             findOp<arith::AddFOp>(holder.func, 0).getResult(), "1000");
  expectMask(*holder.analysis, findOp<arith::MulFOp>(holder.func).getResult(),
             "0010");
}

TEST(LaneUsageDerived, StaticVectorResultExtract) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<2x2xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0, %c0], %pad
        : memref<2x2xf32>, vector<2x2xf32>
    %row = vector.extract %v[1] : vector<2xf32> from vector<2x2xf32>
    %e = vector.extract %row[1] : f32 from vector<2xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value row = findOp<vector::ExtractOp>(holder.func, 0).getResult();
  // Extracting row 1 and then subvector lane 1 hits source lane 3.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0001");
  expectMask(*holder.analysis, row, "01");
}

TEST(LaneUsageDerived, ExtractStridedSlice) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %sl = vector.extract_strided_slice %v
        {offsets = [1], sizes = [2], strides = [1]}
        : vector<4xf32> to vector<2xf32>
    %e = vector.extract %sl[1] : f32 from vector<2xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Slice lane 1 at offset 1 hits source lane 2.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
}

TEST(LaneUsageDerived, ShuffleTwoSources) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %mem2: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v0 = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %v1 = vector.transfer_read %mem2[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %s = vector.shuffle %v0, %v1 [0, 4, 1, 5]
        : vector<4xf32>, vector<4xf32>
    %e = vector.extract %s[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Result lane 1 selects operand-1 lane 0; operand 0 remains unused.
  expectMask(*holder.analysis, findTransferRead(holder.func, 0), "0000");
  expectMask(*holder.analysis, findTransferRead(holder.func, 1), "1000");
}

TEST(LaneUsageDerived, Transpose) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<2x2xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0, %c0], %pad
        : memref<2x2xf32>, vector<2x2xf32>
    %t = vector.transpose %v, [1, 0] : vector<2x2xf32> to vector<2x2xf32>
    %e = vector.extract %t[0, 1] : f32 from vector<2x2xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // result [0,1] depends on source [1,0], row-major lane 2.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
}

TEST(LaneUsageDerived, ShapeCast) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<2x2xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0, %c0], %pad
        : memref<2x2xf32>, vector<2x2xf32>
    %f = vector.shape_cast %v : vector<2x2xf32> to vector<4xf32>
    %e = vector.extract %f[2] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Row-major identity mapping: result lane 2 is source lane 2.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0010");
}

TEST(LaneUsageDerived, BroadcastVectorSource) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<2xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<2xf32>, vector<2xf32>
    %b = vector.broadcast %v : vector<2xf32> to vector<2x2xf32>
    %e = vector.extract %b[1, 0] : f32 from vector<2x2xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // result [1,0] depends on source lane 0.
  expectMask(*holder.analysis, findTransferRead(holder.func), "10");
}

TEST(LaneUsageDerived, DynamicExtractDemandsAllLanes) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>, %i: index) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e = vector.extract %v[%i] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

//===----------------------------------------------------------------------===//
// Exhaustive single-lane mapping checks against independent tables
//===----------------------------------------------------------------------===//

AnalysisHolder analyzeExtractOf(llvm::StringRef ir) {
  return analyze(ir, transferReadOptions());
}

TEST(LaneUsageModelTables, TransposeEveryLane) {
  // Independent table: result lane j of transpose [1,0] on 2x2 comes from
  // source lane {0, 2, 1, 3}[j].
  static const unsigned kTable[4] = {0, 2, 1, 3};
  for (unsigned j = 0; j < 4; ++j) {
    std::string ir;
    ir += "module { func.func @test(%mem: memref<2x2xf32>) -> f32 {\n";
    ir += "  %c0 = arith.constant 0 : index\n";
    ir += "  %pad = arith.constant 0.0 : f32\n";
    ir += "  %v = vector.transfer_read %mem[%c0, %c0], %pad"
          " : memref<2x2xf32>, vector<2x2xf32>\n";
    ir += "  %t = vector.transpose %v, [1, 0]"
          " : vector<2x2xf32> to vector<2x2xf32>\n";
    ir += "  %e = vector.extract %t[" + std::to_string(j / 2) + ", " +
          std::to_string(j % 2) + "] : f32 from vector<2x2xf32>\n";
    ir += "  return %e : f32\n";
    ir += "} }\n";
    AnalysisHolder holder = analyzeExtractOf(ir);
    std::string expected(4, '0');
    expected[kTable[j]] = '1';
    expectMask(*holder.analysis, findTransferRead(holder.func), expected);
  }
}

TEST(LaneUsageModelTables, ShuffleEveryLane) {
  // Independent table for mask [0,4,1,5] over two 4-lane operands:
  // even result lanes come from operand 0, odd ones from operand 1, and
  // the operand lane index is j / 2.
  for (unsigned j = 0; j < 4; ++j) {
    std::string ir;
    ir += "module { func.func @test(%mem: memref<4xf32>, %mem2: memref<4xf32>)"
          " -> f32 {\n";
    ir += "  %c0 = arith.constant 0 : index\n";
    ir += "  %pad = arith.constant 0.0 : f32\n";
    ir += "  %v0 = vector.transfer_read %mem[%c0], %pad"
          " : memref<4xf32>, vector<4xf32>\n";
    ir += "  %v1 = vector.transfer_read %mem2[%c0], %pad"
          " : memref<4xf32>, vector<4xf32>\n";
    ir += "  %s = vector.shuffle %v0, %v1 [0, 4, 1, 5]"
          " : vector<4xf32>, vector<4xf32>\n";
    ir += "  %e = vector.extract %s[" + std::to_string(j) +
          "] : f32 from vector<4xf32>\n";
    ir += "  return %e : f32\n";
    ir += "} }\n";
    AnalysisHolder holder = analyzeExtractOf(ir);
    std::string expectedOperand0(4, '0');
    std::string expectedOperand1(4, '0');
    if (j % 2 == 0)
      expectedOperand0[j / 2] = '1';
    else
      expectedOperand1[j / 2] = '1';
    expectMask(*holder.analysis, findTransferRead(holder.func, 0),
               expectedOperand0);
    expectMask(*holder.analysis, findTransferRead(holder.func, 1),
               expectedOperand1);
  }
}

TEST(LaneUsageModelTables, ShuffleEmptyMaskZeroDResultIsConservative) {
  // Built through C++ without verification: a 0-D shuffle result skips the
  // mask-size check, and an empty mask would read out of bounds. The model
  // must fail conservatively instead of crashing.
  Built built = buildFunction(/*withModels=*/true);
  OpBuilder b(&built.func.getBody());
  Location loc = b.getUnknownLoc();
  VectorType f32Vec = VectorType::get({}, b.getF32Type()); // 0-D, one lane.
  Value v1 = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(0.0f)));
  Value v2 = b.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(f32Vec, APFloat(1.0f)));
  OperationState state(loc, vector::ShuffleOp::getOperationName());
  state.addOperands({v1, v2});
  state.addTypes({f32Vec});
  state.addAttribute("mask", ArrayAttr::get(b.getContext(), {}));
  Operation *shuffle = b.create(state);
  b.create<func::ReturnOp>(loc, shuffle->getResults());
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  // The model fails on the empty mask and every operand lane is demanded.
  expectMask(analysis, v1, "1");
  expectMask(analysis, v2, "1");
}

TEST(LaneUsageModelTables, ExtractSubvectorEveryLane) {
  // Independent table: subvector lane j of row 1 in 2x2 hits source lane
  // 2 + j.
  static const unsigned kTable[2] = {2, 3};
  for (unsigned j = 0; j < 2; ++j) {
    std::string ir;
    ir += "module { func.func @test(%mem: memref<2x2xf32>) -> f32 {\n";
    ir += "  %c0 = arith.constant 0 : index\n";
    ir += "  %pad = arith.constant 0.0 : f32\n";
    ir += "  %v = vector.transfer_read %mem[%c0, %c0], %pad"
          " : memref<2x2xf32>, vector<2x2xf32>\n";
    ir += "  %row = vector.extract %v[1] : vector<2xf32> from"
          " vector<2x2xf32>\n";
    ir += "  %e = vector.extract %row[" + std::to_string(j) +
          "] : f32 from vector<2xf32>\n";
    ir += "  return %e : f32\n";
    ir += "} }\n";
    AnalysisHolder holder = analyzeExtractOf(ir);
    std::string expected(4, '0');
    expected[kTable[j]] = '1';
    expectMask(*holder.analysis, findTransferRead(holder.func), expected);
  }
}

TEST(LaneUsageModelTables, StridedSliceEveryLane) {
  // Independent table: slice lane j at offset 1 hits source lane 1 + j.
  for (unsigned j = 0; j < 2; ++j) {
    std::string ir;
    ir += "module { func.func @test(%mem: memref<4xf32>) -> f32 {\n";
    ir += "  %c0 = arith.constant 0 : index\n";
    ir += "  %pad = arith.constant 0.0 : f32\n";
    ir += "  %v = vector.transfer_read %mem[%c0], %pad"
          " : memref<4xf32>, vector<4xf32>\n";
    ir += "  %sl = vector.extract_strided_slice %v"
          " {offsets = [1], sizes = [2], strides = [1]}"
          " : vector<4xf32> to vector<2xf32>\n";
    ir += "  %e = vector.extract %sl[" + std::to_string(j) +
          "] : f32 from vector<2xf32>\n";
    ir += "  return %e : f32\n";
    ir += "} }\n";
    AnalysisHolder holder = analyzeExtractOf(ir);
    std::string expected(4, '0');
    expected[1 + j] = '1';
    expectMask(*holder.analysis, findTransferRead(holder.func), expected);
  }
}

TEST(LaneUsageModelTables, BroadcastEveryLane) {
  // Independent table: broadcast 2xf32 -> 2x2, result lane j has
  // coordinates (j/2, j%2) and depends on source lane j%2.
  static const unsigned kTable[4] = {0, 1, 0, 1};
  for (unsigned j = 0; j < 4; ++j) {
    std::string ir;
    ir += "module { func.func @test(%mem: memref<2xf32>) -> f32 {\n";
    ir += "  %c0 = arith.constant 0 : index\n";
    ir += "  %pad = arith.constant 0.0 : f32\n";
    ir += "  %v = vector.transfer_read %mem[%c0], %pad"
          " : memref<2xf32>, vector<2xf32>\n";
    ir += "  %b = vector.broadcast %v : vector<2xf32> to vector<2x2xf32>\n";
    ir += "  %e = vector.extract %b[" + std::to_string(j / 2) + ", " +
          std::to_string(j % 2) + "] : f32 from vector<2x2xf32>\n";
    ir += "  return %e : f32\n";
    ir += "} }\n";
    AnalysisHolder holder = analyzeExtractOf(ir);
    std::string expected(2, '0');
    expected[kTable[j]] = '1';
    expectMask(*holder.analysis, findTransferRead(holder.func), expected);
  }
}

TEST(LaneUsageDerived, StridedSliceWithTrailingDims) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4x4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0, %c0], %pad
        : memref<4x4xf32>, vector<4x4xf32>
    %sl = vector.extract_strided_slice %v
        {offsets = [1], sizes = [2], strides = [1]}
        : vector<4x4xf32> to vector<2x4xf32>
    %e = vector.extract %sl[1, 2] : f32 from vector<2x4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // k=1 slice on a rank-2 source: dim 0 shifted by offset 1, dim 1 passed
  // through. Result [1, 2] hits source (1 + 1, 2), row-major lane 10.
  expectMask(*holder.analysis, findTransferRead(holder.func),
             "0000000000100000");
}

TEST(LaneUsageModelTables, ShapeCastEveryLane) {
  // Independent table: row-major identity, result lane j hits source lane
  // j when flattening 2x2 to 4.
  for (unsigned j = 0; j < 4; ++j) {
    std::string ir;
    ir += "module { func.func @test(%mem: memref<2x2xf32>) -> f32 {\n";
    ir += "  %c0 = arith.constant 0 : index\n";
    ir += "  %pad = arith.constant 0.0 : f32\n";
    ir += "  %v = vector.transfer_read %mem[%c0, %c0], %pad"
          " : memref<2x2xf32>, vector<2x2xf32>\n";
    ir += "  %f = vector.shape_cast %v : vector<2x2xf32> to vector<4xf32>\n";
    ir += "  %e = vector.extract %f[" + std::to_string(j) +
          "] : f32 from vector<4xf32>\n";
    ir += "  return %e : f32\n";
    ir += "} }\n";
    AnalysisHolder holder = analyzeExtractOf(ir);
    std::string expected(4, '0');
    expected[j] = '1';
    expectMask(*holder.analysis, findTransferRead(holder.func), expected);
  }
}

//===----------------------------------------------------------------------===//
// Interface contracts through external models on standard ops
//===----------------------------------------------------------------------===//

// result 0 identity from every same-shaped vector operand; result 1 fails.
struct Result0OnlyDependencyModel
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          Result0OnlyDependencyModel> {
  LogicalResult getLaneDependencies(Operation *op, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto vec = trackable(result.getType());
    if (!vec)
      return failure();
    if (result.getResultNumber() != 0)
      return failure();
    unsigned lanes = vec->getNumElements();
    for (OpOperand &operand : op->getOpOperands()) {
      auto operandVec = trackable(operand.get().getType());
      if (!operandVec)
        continue;
      if (operandVec->getShape() != vec->getShape())
        return failure();
      for (unsigned j = 0; j != lanes; ++j)
        deps.setDependency(operand.getOperandNumber(), j, j);
    }
    return success();
  }
};

// every result succeeds, each one identity from its own operand number.
struct PerResultOperandDependencyModel
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          PerResultOperandDependencyModel> {
  LogicalResult getLaneDependencies(Operation *op, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto vec = trackable(result.getType());
    if (!vec)
      return failure();
    unsigned lanes = vec->getNumElements();
    for (OpOperand &operand : op->getOpOperands()) {
      auto operandVec = trackable(operand.get().getType());
      if (!operandVec)
        continue;
      if (operandVec->getShape() != vec->getShape())
        return failure();
      bool selected = operand.getOperandNumber() == result.getResultNumber();
      for (unsigned j = 0; j != lanes; ++j) {
        if (selected)
          deps.setDependency(operand.getOperandNumber(), j, j);
        else
          deps.setNoDependency(operand.getOperandNumber(), j);
      }
    }
    return success();
  }
};

// result lanes are covered, but the source lane for result lane 0 is outside
// the four-lane operand: a model bug the analysis must not silently accept.
struct OutOfRangeLaneDependencyModel
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          OutOfRangeLaneDependencyModel> {
  LogicalResult getLaneDependencies(Operation *, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto vec = trackable(result.getType());
    if (!vec || vec->getNumElements() != 4)
      return failure();
    for (unsigned j = 0; j != 4; ++j) {
      deps.setDependency(0, j, j);
      deps.setNoDependency(1, j);
    }
    // Overwrite the valid entry for result lane 0 with an out-of-range lane.
    deps.setDependency(0, 0, 4);
    return success();
  }
};

// identity from operand 0 only; other vector operands stay uncovered.
struct FirstOperandDependencyModel
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          FirstOperandDependencyModel> {
  LogicalResult getLaneDependencies(Operation *op, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto vec = trackable(result.getType());
    if (!vec || vec->getNumElements() != 4)
      return failure();
    for (unsigned j = 0; j != 4; ++j)
      deps.setDependency(0, j, j);
    return success();
  }
};

// direct terminal observation of operand lane 2.
struct Lane2UsageModel
    : public bishengir::LaneUsageOpInterface::FallbackModel<Lane2UsageModel> {
  LogicalResult getUsedLanes(Operation *, OpOperand &operand,
                             llvm::BitVector &used) const {
    auto vec = trackable(operand.get().getType());
    if (!vec || used.size() < 3)
      return failure();
    used.set(2);
    return success();
  }
};

// result lane j of operand 0 depends on source lane 3 - j.
struct ReverseDependencyModel
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          ReverseDependencyModel> {
  LogicalResult getLaneDependencies(Operation *, OpResult result,
                                    LaneDependencyMap &deps) const {
    auto vec = trackable(result.getType());
    if (!vec || vec->getNumElements() != 4)
      return failure();
    for (unsigned j = 0; j != 4; ++j) {
      deps.setDependency(0, j, 3 - j);
      deps.setNoDependency(1, j);
    }
    return success();
  }
};

TEST(LaneUsageDefensiveControlFlow, MalformedBranchEdgeDemandsDirectly) {
  BranchOpCase built = buildAddfBranchOp(/*forwardFirst=*/true,
                                         /*withSuccessorArg=*/false);
  // The branch forwards an operand, but the successor block has no
  // argument to receive it. Attach a usage interface as well: the generic
  // fallback would then be skipped, so the malformed edge must demand all
  // lanes directly or the operand would be under-demanded.
  vector::YieldOp::attachInterface<Lane2UsageModel>(*built.ctx);
  LaneUsageAnalysis analysis(built.func, constantProducerOptions());
  // v0: malformed-edge all-lanes demand OR-joined with the usage model's
  // lane 2; v1: usage-model lane 2 only.
  expectMask(analysis, built.v0, "1111");
  expectMask(analysis, built.v1, "0010");
}
struct FailingDependencyModel
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          FailingDependencyModel> {
  LogicalResult getLaneDependencies(Operation *, OpResult,
                                    LaneDependencyMap &) const {
    return failure();
  }
};

struct FailingUsageModel
    : public bishengir::LaneUsageOpInterface::FallbackModel<FailingUsageModel> {
  LogicalResult getUsedLanes(Operation *, OpOperand &,
                             llvm::BitVector &) const {
    return failure();
  }
};

constexpr llvm::StringLiteral kCallIR = R"mlir(
module {
  func.func private @callee(vector<4xf32>, vector<4xf32>)
      -> (vector<4xf32>, vector<4xf32>)
  func.func @test() -> f32 {
    %v0 = arith.constant dense<0.0> : vector<4xf32>
    %v1 = arith.constant dense<1.0> : vector<4xf32>
    %r:2 = func.call @callee(%v0, %v1)
        : (vector<4xf32>, vector<4xf32>)
        -> (vector<4xf32>, vector<4xf32>)
    %e = vector.extract %r#0[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";

TEST(LaneUsageInterfaceContracts, MultiResultFailureDemandsConservatively) {
  AnalysisHolder holder =
      analyze(kCallIR, constantProducerOptions(), /*withModels=*/true,
              [](MLIRContext &ctx) {
                func::CallOp::attachInterface<Result0OnlyDependencyModel>(ctx);
              });
  Value v0 = findOp<arith::ConstantOp>(holder.func, 0).getResult();
  Value v1 = findOp<arith::ConstantOp>(holder.func, 1).getResult();
  Value r0 = findOp<func::CallOp>(holder.func).getResult(0);
  Value r1 = findOp<func::CallOp>(holder.func).getResult(1);
  // Result 1's model fails: every vector operand demands all lanes,
  // regardless of result 0's coverage.
  expectMask(*holder.analysis, v0, "1111");
  expectMask(*holder.analysis, v1, "1111");
  // Result 0 retains its successful provenance; result 1 gets none.
  EXPECT_TRUE(holder.analysis->isTracked(r0));
  expectUntracked(*holder.analysis, r1);
}

TEST(LaneUsageInterfaceContracts, MultiResultDifferentMapsCompose) {
  AnalysisHolder holder = analyze(
      kCallIR, constantProducerOptions(), /*withModels=*/true,
      [](MLIRContext &ctx) {
        func::CallOp::attachInterface<PerResultOperandDependencyModel>(ctx);
      });
  Value v0 = findOp<arith::ConstantOp>(holder.func, 0).getResult();
  Value v1 = findOp<arith::ConstantOp>(holder.func, 1).getResult();
  // Only result 0 lane 1 is demanded (result 1 is unused): demand follows
  // result 0's own map to operand 0, with no cross-result coverage.
  expectMask(*holder.analysis, v0, "0100");
  expectMask(*holder.analysis, v1, "0000");
}

constexpr llvm::StringLiteral kUnusedCallIR = R"mlir(
module {
  func.func private @callee(vector<4xf32>) -> (vector<4xf32>)
  func.func @test() -> f32 {
    %v = arith.constant dense<0.0> : vector<4xf32>
    %r = func.call @callee(%v) : (vector<4xf32>) -> (vector<4xf32>)
    %pad = arith.constant 0.0 : f32
    return %pad : f32
  }
}
)mlir";

TEST(LaneUsageInterfaceContracts, DirectObservationIsAdditive) {
  AnalysisHolder holder =
      analyze(kUnusedCallIR, constantProducerOptions(), /*withModels=*/false,
              [](MLIRContext &ctx) {
                func::CallOp::attachInterface<Result0OnlyDependencyModel>(ctx);
                func::CallOp::attachInterface<Lane2UsageModel>(ctx);
              });
  Value v = findOp<arith::ConstantOp>(holder.func).getResult();
  Value r = findOp<func::CallOp>(holder.func).getResult(0);
  // No result is otherwise used: the source demand comes from the direct
  // terminal observation alone, and the derived result mask stays empty.
  expectMask(*holder.analysis, v, "0010");
  expectMask(*holder.analysis, r, "0000");
}

constexpr llvm::StringLiteral kTwoOperandUnusedCallIR = R"mlir(
module {
  func.func private @callee(vector<4xf32>, vector<4xf32>) -> (vector<4xf32>)
  func.func @test() -> f32 {
    %v0 = arith.constant dense<0.0> : vector<4xf32>
    %v1 = arith.constant dense<1.0> : vector<4xf32>
    %r = func.call @callee(%v0, %v1)
        : (vector<4xf32>, vector<4xf32>) -> (vector<4xf32>)
    %pad = arith.constant 0.0 : f32
    return %pad : f32
  }
}
)mlir";

TEST(LaneUsageInterfaceContracts, UncoveredOperandGetsFallback) {
  AnalysisHolder holder =
      analyze(kTwoOperandUnusedCallIR, constantProducerOptions(),
              /*withModels=*/false, [](MLIRContext &ctx) {
                func::CallOp::attachInterface<FirstOperandDependencyModel>(ctx);
              });
  Value v0 = findOp<arith::ConstantOp>(holder.func, 0).getResult();
  Value v1 = findOp<arith::ConstantOp>(holder.func, 1).getResult();
  // One modeled operand, one unmodeled vector operand: the modeled
  // operand follows the map (result unused, so no demand), while the
  // unmodeled operand receives all-lanes consumer demand.
  expectMask(*holder.analysis, v0, "0000");
  expectMask(*holder.analysis, v1, "1111");
}

constexpr llvm::StringLiteral kAddfIR = R"mlir(
module {
  func.func @test() -> f32 {
    %v = arith.constant dense<0.0> : vector<4xf32>
    %d = arith.addf %v, %v : vector<4xf32>
    %e = vector.extract %d[0] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";

// Call-based derivation op: func.call carries no standard lane models, so
// external dependency models can be attached in isolation while the
// standard extract model keeps terminal demand precise.
constexpr llvm::StringLiteral kCallExtractIR = R"mlir(
module {
  func.func private @callee(vector<4xf32>, vector<4xf32>)
      -> (vector<4xf32>)
  func.func @test() -> f32 {
    %v = arith.constant dense<0.0> : vector<4xf32>
    %d = func.call @callee(%v, %v)
        : (vector<4xf32>, vector<4xf32>) -> (vector<4xf32>)
    %e = vector.extract %d[0] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";

TEST(LaneUsageInterfaceContracts, UsageInterfaceSuccess) {
  // A usage model alone does not describe how a trackable vector result
  // derives from the operands: addf produces vector<4xf32>, whose demand
  // the analysis can see, so the model cannot suppress the fallback and
  // every operand lane stays demanded, on top of the model's lane 2.
  AnalysisHolder noUse =
      analyze(kAddfIR, constantProducerOptions(), /*withModels=*/false,
              [](MLIRContext &ctx) {
                arith::AddFOp::attachInterface<Lane2UsageModel>(ctx);
              });
  Value v = findOp<arith::ConstantOp>(noUse.func).getResult();
  expectMask(*noUse.analysis, v, "1111");
}

TEST(LaneUsageInterfaceContracts, UsageInterfaceOnResultlessOpIsPrecise) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %v = arith.constant dense<0.0> : vector<4xf32>
    vector.store %v, %mem[%c0] : memref<4xf32>, vector<4xf32>
    return
  }
}
)mlir";
  // A result-less op is fully described by its usage model alone: the
  // fallback is skipped and only the modeled lanes are demanded.
  AnalysisHolder holder =
      analyze(kIR, constantProducerOptions(), /*withModels=*/false,
              [](MLIRContext &ctx) {
                vector::StoreOp::attachInterface<Lane2UsageModel>(ctx);
              });
  Value v = findOp<arith::ConstantOp>(holder.func, 1).getResult();
  expectMask(*holder.analysis, v, "0010");
}

TEST(LaneUsageInterfaceContracts, UsageInterfaceFailure) {
  AnalysisHolder noUse =
      analyze(kAddfIR, constantProducerOptions(), /*withModels=*/false,
              [](MLIRContext &ctx) {
                arith::AddFOp::attachInterface<FailingUsageModel>(ctx);
              });
  Value v = findOp<arith::ConstantOp>(noUse.func).getResult();
  expectMask(*noUse.analysis, v, "1111");
}

TEST(LaneUsageInterfaceContracts, ExternalDependencyModelPropagates) {
  AnalysisHolder holder =
      analyze(kCallExtractIR, constantProducerOptions(), /*withModels=*/true,
              [](MLIRContext &ctx) {
                func::CallOp::attachInterface<ReverseDependencyModel>(ctx);
              });
  Value v = findOp<arith::ConstantOp>(holder.func).getResult();
  Value d = findOp<func::CallOp>(holder.func).getResult(0);
  // Result lane 0 depends on source lane 3.
  expectMask(*holder.analysis, v, "0001");
  expectMask(*holder.analysis, d, "1000");
}

TEST(LaneUsageInterfaceContracts, OutOfRangeModelLaneIsConservative) {
  // The model clears every other pair, but its bogus source lane for result
  // lane 0 makes that pair uncovered: the operand conservatively demands
  // all lanes instead of silently dropping the invalid lane.
  AnalysisHolder holder = analyze(
      kCallExtractIR, constantProducerOptions(), /*withModels=*/true,
      [](MLIRContext &ctx) {
        func::CallOp::attachInterface<OutOfRangeLaneDependencyModel>(ctx);
      });
  Value v = findOp<arith::ConstantOp>(holder.func).getResult();
  Value d = findOp<func::CallOp>(holder.func).getResult(0);
  expectMask(*holder.analysis, v, "1111");
  expectMask(*holder.analysis, d, "1000");
}

TEST(LaneUsageInterfaceContracts, FailingDependencyModelIsConservative) {
  // A deliberately failing external model must behave exactly like an
  // unknown op: all operand lanes demanded, no result provenance.
  AnalysisHolder failing =
      analyze(kCallExtractIR, constantProducerOptions(), /*withModels=*/true,
              [](MLIRContext &ctx) {
                func::CallOp::attachInterface<FailingDependencyModel>(ctx);
              });
  Value failingV = findOp<arith::ConstantOp>(failing.func).getResult();
  Value failingD = findOp<func::CallOp>(failing.func).getResult(0);
  expectMask(*failing.analysis, failingV, "1111");
  expectUntracked(*failing.analysis, failingD);

  // No dependency model at all gives the same conservative result.
  AnalysisHolder unknown = analyze(kCallExtractIR, constantProducerOptions(),
                                   /*withModels=*/true);
  Value unknownV = findOp<arith::ConstantOp>(unknown.func).getResult();
  Value unknownD = findOp<func::CallOp>(unknown.func).getResult(0);
  expectMask(*unknown.analysis, unknownV, "1111");
  expectUntracked(*unknown.analysis, unknownD);
}

constexpr llvm::StringLiteral kMixedResultCallIR = R"mlir(
module {
  func.func private @callee(vector<4xf32>) -> (vector<4xf32>, i32)
  func.func @test() -> i32 {
    %v = arith.constant dense<0.0> : vector<4xf32>
    %r:2 = func.call @callee(%v)
        : (vector<4xf32>) -> (vector<4xf32>, i32)
    %e = vector.extract %r#0[0] : f32 from vector<4xf32>
    return %r#1 : i32
  }
}
)mlir";

TEST(LaneUsageInterfaceContracts, UnmodeledScalarResultKeepsFallback) {
  // The dependency model covers the vector result, but the scalar result's
  // derivation is never asked about: without full result coverage the
  // conservative fallback still demands every operand lane, regardless of
  // the map's precision.
  AnalysisHolder holder =
      analyze(kMixedResultCallIR, constantProducerOptions(),
              /*withModels=*/true, [](MLIRContext &ctx) {
                func::CallOp::attachInterface<ReverseDependencyModel>(ctx);
              });
  Value v = findOp<arith::ConstantOp>(holder.func).getResult();
  Value r0 = findOp<func::CallOp>(holder.func).getResult(0);
  // With only the vector result the map would give "0001"; the scalar
  // sibling result forfeits that precision.
  expectMask(*holder.analysis, v, "1111");
  expectMask(*holder.analysis, r0, "1000");
}

TEST(LaneUsageInterfaceContracts, InactiveRootThroughDerivedAndAlias) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %mask
        : memref<4xf32>, vector<4xf32>
    %d = arith.addf %v, %v : vector<4xf32>
    %e = vector.extract %d[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  // Internal demand propagates through the derived op normally; the
  // root's exposed inactive bits remain zero.
  expectMask(*holder.analysis, d, "0100");
  expectMask(*holder.analysis, v, "0000");
}

TEST(LaneUsageInterfaceContracts, InactiveRootThroughControlFlowAlias) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant dense<[true, false, true, false]> : vector<4xi1>
    %v = vector.transfer_read %mem[%c0], %pad, %mask
        : memref<4xf32>, vector<4xf32>
    cf.br ^bb1(%v : vector<4xf32>)
  ^bb1(%a : vector<4xf32>):
    %e = vector.extract %a[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  Value a = nthBlock(holder.func, 1)->getArgument(0);
  // Internal demand on the shared class is 0100; the alias shows it, and
  // the root's exposed inactive bits remain zero.
  expectMask(*holder.analysis, a, "0100");
  expectMask(*holder.analysis, v, "0000");
}

//===----------------------------------------------------------------------===//
// Edge cases and conservative behavior
//===----------------------------------------------------------------------===//

TEST(LaneUsageInactiveLanes, MaskThroughPermutationMap) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<3x2xf32>) -> vector<2x3xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = arith.constant
        dense<[[true, false], [true, true], [true, true]]> : vector<3x2xi1>
    %v = vector.transfer_read %mem[%c0, %c0], %pad, %mask
        {permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
        : memref<3x2xf32>, vector<2x3xf32>
    return %v : vector<2x3xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // The mask indexes the source before permutation: result (r0, r1) reads
  // at source (r1, r0), so only mask lane 1 (= source (0, 1)) is disabled,
  // which is result lane 3, not lane 1 as a naive row-major copy would
  // report.
  expectMask(*holder.analysis, findTransferRead(holder.func), "111011");
}

TEST(LaneUsageInactiveLanes, ConstantMaskOp) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4x4xf32>) -> vector<4x4xf32> {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %mask = vector.constant_mask [2, 4] : vector<4x4xi1>
    %v = vector.transfer_read %mem[%c0, %c0], %pad, %mask
        : memref<4x4xf32>, vector<4x4xf32>
    return %v : vector<4x4xf32>
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  // Rows 0-1 are inside the hyper-rectangle and stay active; rows 2-3 are
  // masked off and report no meaningful produced value.
  expectMask(*holder.analysis, findTransferRead(holder.func),
             "1111111100000000");
}

TEST(LaneUsageEdgeCases, EmptyFunction) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test() {
    return
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  EXPECT_TRUE(succeeded(holder.module->verify()));
}

TEST(LaneUsageEdgeCases, UnknownCustomOp) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    return %pad : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  func::ReturnOp returnOp = findOp<func::ReturnOp>(holder.func);
  // Insert an unregistered custom op consuming %v before the return.
  holder.ctx->allowUnregisteredDialects();
  OpBuilder b(returnOp);
  OperationState state(b.getUnknownLoc(), "test.unknown");
  state.addOperands({v});
  state.addTypes({cast<VectorType>(v.getType())});
  Operation *unknown = b.create(state);
  LaneUsageAnalysis fresh(holder.func, transferReadOptions());
  expectMask(fresh, v, "1111");
  // The unmodeled vector result has no derived provenance.
  expectUntracked(fresh, unknown->getResult(0));
}

TEST(LaneUsageEdgeCases, UnknownConsumerOfDerivedValue) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d = arith.addf %v, %v : vector<4xf32>
    return %pad : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  Value v = findTransferRead(holder.func);
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  holder.ctx->allowUnregisteredDialects();
  OpBuilder b(findOp<func::ReturnOp>(holder.func));
  OperationState state(b.getUnknownLoc(), "test.unknown");
  state.addOperands({d});
  state.addTypes({cast<VectorType>(d.getType())});
  b.create(state);
  LaneUsageAnalysis fresh(holder.func, transferReadOptions());
  // The unknown consumer demands the derived value and every source lane
  // reachable through its dependency map.
  expectMask(fresh, d, "1111");
  expectMask(fresh, v, "1111");
}

// Zero-result ops keep conservative behavior even when they implement
// LaneDependencyOpInterface: no result model is ever attempted.
struct IdentityDependencyModelOnWrite
    : public bishengir::LaneDependencyOpInterface::FallbackModel<
          IdentityDependencyModelOnWrite> {
  LogicalResult getLaneDependencies(Operation *, OpResult,
                                    LaneDependencyMap &) const {
    return success();
  }
};

TEST(LaneUsageEdgeCases, ZeroResultDependencyInterfaceStillConservative) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    vector.transfer_write %v, %mem[%c0] : vector<4xf32>, memref<4xf32>
    return %pad : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions(),
                                  /*withModels=*/true, [](MLIRContext &ctx) {
                                    vector::TransferWriteOp::attachInterface<
                                        IdentityDependencyModelOnWrite>(ctx);
                                  });
  expectMask(*holder.analysis, findTransferRead(holder.func), "1111");
}

TEST(LaneUsageEdgeCases, ScalableProducerResultIsUntracked) {
  Built built = buildFunction(/*withModels=*/false);
  built.ctx->allowUnregisteredDialects();
  OpBuilder b(&built.func.getBody());
  Location loc = b.getUnknownLoc();
  OperationState state(loc, "test.scalable_producer");
  state.addTypes({VectorType::get({4}, b.getF32Type(), {true})});
  Value scalable = b.create(state)->getResult(0);
  b.create<func::ReturnOp>(loc, ValueRange{scalable});
  // A callback that succeeds on a scalable result still leaves the value
  // untracked.
  LaneUsageAnalysis::Options options;
  options.addProducer("test.scalable_producer",
                      [](OpResult, llvm::BitVector &) { return success(); });
  LaneUsageAnalysis analysis(built.func, options);
  expectUntracked(analysis, scalable);
}

TEST(LaneUsageEdgeCases, DynamicNonVectorShapesAreUntracked) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%t: tensor<?xf32>, %mem: memref<?xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<?xf32>, vector<4xf32>
    %e = vector.extract %v[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  expectUntracked(*holder.analysis, holder.func.getArgument(0));
  // The vector result is static even though the source memref is not.
  expectMask(*holder.analysis, findTransferRead(holder.func), "0100");
}

//===----------------------------------------------------------------------===//
// Correctness invariants and analysis lifetime
//===----------------------------------------------------------------------===//

TEST(LaneUsageInvariants, MonotoneUnderAddedUses) {
  constexpr llvm::StringLiteral kBaseline = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e = vector.extract %v[0] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  constexpr llvm::StringLiteral kExtended = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e0 = vector.extract %v[0] : f32 from vector<4xf32>
    %e2 = vector.extract %v[2] : f32 from vector<4xf32>
    %s = arith.addf %e0, %e2 : f32
    return %s : f32
  }
}
)mlir";
  AnalysisHolder baseline = analyze(kBaseline, transferReadOptions());
  AnalysisHolder extended = analyze(kExtended, transferReadOptions());
  const llvm::BitVector *baselineMask =
      baseline.analysis->getLaneUsage(findTransferRead(baseline.func));
  const llvm::BitVector *extendedMask =
      extended.analysis->getLaneUsage(findTransferRead(extended.func));
  ASSERT_NE(baselineMask, nullptr);
  ASSERT_NE(extendedMask, nullptr);
  expectSubset(*baselineMask, *extendedMask);
}

TEST(LaneUsageInvariants, InsertionOrderIndependent) {
  constexpr llvm::StringLiteral kFirst = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e3 = vector.extract %v[3] : f32 from vector<4xf32>
    %e0 = vector.extract %v[0] : f32 from vector<4xf32>
    %s = arith.addf %e3, %e0 : f32
    return %s : f32
  }
}
)mlir";
  constexpr llvm::StringLiteral kSecond = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e0 = vector.extract %v[0] : f32 from vector<4xf32>
    %e3 = vector.extract %v[3] : f32 from vector<4xf32>
    %s = arith.addf %e0, %e3 : f32
    return %s : f32
  }
}
)mlir";
  AnalysisHolder first = analyze(kFirst, transferReadOptions());
  AnalysisHolder second = analyze(kSecond, transferReadOptions());
  expectMask(*first.analysis, findTransferRead(first.func), "1001");
  expectMask(*second.analysis, findTransferRead(second.func), "1001");
}

TEST(LaneUsageInvariants, DeterministicReRun) {
  constexpr llvm::StringLiteral kIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %d = arith.addf %v, %v : vector<4xf32>
    %e = vector.extract %d[2] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";
  AnalysisHolder holder = analyze(kIR, transferReadOptions());
  LaneUsageAnalysis rerun(holder.func, transferReadOptions());
  Value v = findTransferRead(holder.func);
  Value d = findOp<arith::AddFOp>(holder.func).getResult();
  expectMask(*holder.analysis, v, "0010");
  expectMask(*holder.analysis, d, "0010");
  expectMask(rerun, v, "0010");
  expectMask(rerun, d, "0010");
}

//===----------------------------------------------------------------------===//
// Analysis lifetime (AnalysisManager)
//===----------------------------------------------------------------------===//

constexpr llvm::StringLiteral kLifetimeIR = R"mlir(
module {
  func.func @test(%mem: memref<4xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %v = vector.transfer_read %mem[%c0], %pad
        : memref<4xf32>, vector<4xf32>
    %e = vector.extract %v[1] : f32 from vector<4xf32>
    return %e : f32
  }
}
)mlir";

// Configured analysis with a construction counter.
// Everything here lives in an anonymous namespace, so explicit MLIR
// TypeIDs are defined in-class for the passes and cached analyses.
struct CountingAnalysis : public LaneUsageAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CountingAnalysis)

  static int count;
  CountingAnalysis(Operation *op)
      : LaneUsageAnalysis(op, transferReadOptions()) {
    ++count;
  }
};
int CountingAnalysis::count = 0;

struct ReadOnlyPass
    : public PassWrapper<ReadOnlyPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReadOnlyPass)

  static CountingAnalysis *seen;
  void runOnOperation() override {
    seen = &getAnalysis<CountingAnalysis>();
    EXPECT_TRUE(seen->isTracked(
        findOp<vector::TransferReadOp>(getOperation()).getVector()));
    markAllAnalysesPreserved();
  }
};
CountingAnalysis *ReadOnlyPass::seen = nullptr;

struct MutatingPass
    : public PassWrapper<MutatingPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MutatingPass)

  void runOnOperation() override {
    // A genuine IR change and no preservation: the analysis is invalidated.
    OpBuilder b(getOperation().getBody());
    b.create<arith::ConstantOp>(b.getUnknownLoc(),
                                b.getFloatAttr(b.getF32Type(), 0.0));
  }
};

struct CachedLookupPass
    : public PassWrapper<CachedLookupPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CachedLookupPass)

  static bool foundCached;
  void runOnOperation() override {
    foundCached = getCachedAnalysis<CountingAnalysis>().has_value();
    (void)getAnalysis<CountingAnalysis>();
    markAllAnalysesPreserved();
  }
};
bool CachedLookupPass::foundCached = false;

TEST(LaneUsageLifetime, TwoReadOnlyPassesReuseOneInstance) {
  CountingAnalysis::count = 0;
  AnalysisHolder holder = analyze(kLifetimeIR, transferReadOptions());
  PassManager pm(holder.ctx.get());
  OpPassManager &funcPM = pm.nest<func::FuncOp>();
  funcPM.addPass(std::make_unique<ReadOnlyPass>());
  funcPM.addPass(std::make_unique<ReadOnlyPass>());
  EXPECT_TRUE(succeeded(pm.run(holder.module.get())));
  EXPECT_EQ(CountingAnalysis::count, 1);
  // The second pass observed the same instance.
  EXPECT_NE(ReadOnlyPass::seen, nullptr);
}

TEST(LaneUsageLifetime, MutatingPassForcesReconstruction) {
  CountingAnalysis::count = 0;
  AnalysisHolder holder = analyze(kLifetimeIR, transferReadOptions());
  PassManager pm(holder.ctx.get());
  OpPassManager &funcPM = pm.nest<func::FuncOp>();
  funcPM.addPass(std::make_unique<ReadOnlyPass>());
  funcPM.addPass(std::make_unique<MutatingPass>());
  funcPM.addPass(std::make_unique<ReadOnlyPass>());
  EXPECT_TRUE(succeeded(pm.run(holder.module.get())));
  EXPECT_EQ(CountingAnalysis::count, 2);
}

TEST(LaneUsageLifetime, DirectConstructionNotCached) {
  CountingAnalysis::count = 0;
  AnalysisHolder holder = analyze(kLifetimeIR, transferReadOptions());
  // Directly constructed analysis, outside the AnalysisManager cache.
  LaneUsageAnalysis direct(holder.func, transferReadOptions());
  EXPECT_EQ(CountingAnalysis::count, 0);
  PassManager pm(holder.ctx.get());
  pm.nest<func::FuncOp>().addPass(std::make_unique<CachedLookupPass>());
  EXPECT_TRUE(succeeded(pm.run(holder.module.get())));
  // The cached lookup did not find the directly constructed instance and
  // constructed a fresh one.
  EXPECT_FALSE(CachedLookupPass::foundCached);
  EXPECT_EQ(CountingAnalysis::count, 1);
}

// Two configured analysis types with different producer registries.
struct ConfiguredWithProducer : public LaneUsageAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConfiguredWithProducer)

  static int count;
  ConfiguredWithProducer(Operation *op)
      : LaneUsageAnalysis(op, transferReadOptions()) {
    ++count;
  }
};
int ConfiguredWithProducer::count = 0;

struct ConfiguredEmpty : public LaneUsageAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConfiguredEmpty)

  static int count;
  ConfiguredEmpty(Operation *op) : LaneUsageAnalysis(op, emptyOptions()) {
    ++count;
  }
};
int ConfiguredEmpty::count = 0;

struct ObservingProducerPass
    : public PassWrapper<ObservingProducerPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ObservingProducerPass)

  static bool sawTracked;
  void runOnOperation() override {
    ConfiguredWithProducer &analysis = getAnalysis<ConfiguredWithProducer>();
    sawTracked = analysis.isTracked(
        findOp<vector::TransferReadOp>(getOperation()).getVector());
    markAllAnalysesPreserved();
  }
};
bool ObservingProducerPass::sawTracked = false;

struct ObservingEmptyPass
    : public PassWrapper<ObservingEmptyPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ObservingEmptyPass)

  static bool sawTracked;
  void runOnOperation() override {
    ConfiguredEmpty &analysis = getAnalysis<ConfiguredEmpty>();
    sawTracked = analysis.isTracked(
        findOp<vector::TransferReadOp>(getOperation()).getVector());
    markAllAnalysesPreserved();
  }
};
bool ObservingEmptyPass::sawTracked = false;

TEST(LaneUsageLifetime, DistinctConfiguredTypesCoexist) {
  ConfiguredWithProducer::count = 0;
  ConfiguredEmpty::count = 0;
  AnalysisHolder holder = analyze(kLifetimeIR, emptyOptions());
  PassManager pm(holder.ctx.get());
  OpPassManager &funcPM = pm.nest<func::FuncOp>();
  funcPM.addPass(std::make_unique<ObservingProducerPass>());
  funcPM.addPass(std::make_unique<ObservingEmptyPass>());
  funcPM.addPass(std::make_unique<ObservingProducerPass>());
  EXPECT_TRUE(succeeded(pm.run(holder.module.get())));
  // Each configured type is constructed once, and the producer registries
  // do not contaminate each other's results.
  EXPECT_EQ(ConfiguredWithProducer::count, 1);
  EXPECT_EQ(ConfiguredEmpty::count, 1);
  EXPECT_TRUE(ObservingProducerPass::sawTracked);
  EXPECT_FALSE(ObservingEmptyPass::sawTracked);
}

} // namespace

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
