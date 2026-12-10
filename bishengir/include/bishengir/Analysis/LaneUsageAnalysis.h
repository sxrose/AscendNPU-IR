//===- LaneUsageAnalysis.h - Vector lane usage analysis --------*- C++ -*-===//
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
// Flow-insensitive, function-anchored analysis that computes a lane-usage
// `BitVector` for tracked fixed-width vector values: bit 0 means the lane's
// meaningful produced value is certainly not used, bit 1 means it may be used.
//
// The core is dialect- and architecture-neutral. Producers are registered by
// the client through `Options`; consumer demand and derivation semantics come
// from `LaneUsageOpInterface` / `LaneDependencyOpInterface` external models.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_ANALYSIS_LANEUSAGEANALYSIS_H
#define BISHENGIR_ANALYSIS_LANEUSAGEANALYSIS_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LogicalResult.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"

#include <functional>
#include <memory>

namespace bishengir {

/// Producer callback. `inactive` is passed pre-sized with one bit per lane of
/// the result and all zero; the callback sets the lanes known to hold no
/// meaningful value and returns success. Failure means the result is not a
/// tracked root. Leaving `inactive` all zero is always legal and makes the
/// analysis track the produced value of every lane itself (the bit-pattern
/// view); a callback reporting placeholders defines the opposite view, e.g.
/// the memory-read view for masked reads.
///
/// The callback is only consulted for results of ops registered through
/// `LaneUsageAnalysis::Options::addProducer`. Success on a result that is not
/// a statically shaped, non-scalable `VectorType` is treated as untracked.
using LaneProducerFn = std::function<mlir::LogicalResult(
    mlir::OpResult result, llvm::BitVector &inactive)>;

/// Flow-insensitive vector lane-usage analysis over one function-like
/// operation. Results live in analysis-owned side tables only; the analysis
/// never mutates the IR.
class LaneUsageAnalysis {
public:
  /// Immutable producer registry. The client decides which ops produce
  /// tracked roots; the analysis itself has no built-in producer.
  struct Options {
    /// Registers a producer by op name. Registering the same op name twice is
    /// a fatal configuration error.
    Options &addProducer(mlir::OperationName name, LaneProducerFn fn);

    /// Registers a producer for the given op type.
    template <typename OpT> Options &addProducer(LaneProducerFn fn) {
      return addProducer(llvm::StringRef(OpT::getOperationName()),
                         std::move(fn));
    }

    /// Returns the producer registered for `name`, or nullptr.
    const LaneProducerFn *findProducer(llvm::StringRef name) const {
      auto it = producers.find(name);
      return it == producers.end() ? nullptr : &it->second;
    }

    /// Returns true when no producer is registered.
    bool hasProducers() const { return !producers.empty(); }

    /// Registers a producer by op name string, the primitive used by the
    /// overloads above.
    Options &addProducer(llvm::StringRef name, LaneProducerFn fn);

  private:
    llvm::StringMap<LaneProducerFn> producers;
  };

  /// Runs one ordered walk over the regions of `funcOp` and computes the
  /// lane-usage side tables. `options` is copied and must outlive nothing.
  LaneUsageAnalysis(mlir::Operation *funcOp, const Options &options);
  LaneUsageAnalysis(LaneUsageAnalysis &&);
  ~LaneUsageAnalysis();

  /// Returns true if `v` is a tracked value: a tracked root, a derived
  /// value, or a value aliased with one of these across control flow.
  /// Untracked values always answer conservatively.
  bool isTracked(mlir::Value v) const;

  /// Returns the exposed lane-usage mask of `v`, or nullptr if untracked.
  /// A tracked root's mask excludes its producer-reported inactive lanes;
  /// derived values and aliases return their shared class demand.
  const llvm::BitVector *getLaneUsage(mlir::Value v) const;

  /// Returns true if the meaningful produced value of lane `lane` of `v`
  /// may be used. A producer-reported inactive lane answers false even
  /// when its padding value is observed downstream: the query certifies
  /// that the produced value is unused, not that no bit from the lane
  /// flows anywhere. A client erasing a producer must still account for
  /// uses of the lane's actual (padding) value. Untracked -> true.
  bool mayBeUsed(mlir::Value v, unsigned lane) const;

  /// Returns true if `v` is tracked and no meaningful produced lane value is
  /// used. Untracked -> false.
  bool isCompletelyUnused(mlir::Value v) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};

} // namespace bishengir

#endif // BISHENGIR_ANALYSIS_LANEUSAGEANALYSIS_H
