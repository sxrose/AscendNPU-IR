//===- LaneUsageAnalysis.cpp - Generic vector lane-usage analysis ---------===//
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
// One def-before-use walk over the function body plus local monotone demand
// propagation over alias classes and lane-dependency records. The walk
// consults only the producer registry and the two lane interfaces; every
// unknown, failed, or undescribed case demands all lanes.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Analysis/LaneUsageAnalysis.h"

#include "bishengir/Interfaces/LaneUsageInterfaces.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"

#include <optional>

using namespace mlir;

namespace bishengir {

//===----------------------------------------------------------------------===//
// Options
//===----------------------------------------------------------------------===//

LaneUsageAnalysis::Options &
LaneUsageAnalysis::Options::addProducer(StringRef name, LaneProducerFn fn) {
  if (!producers.insert({name, std::move(fn)}).second)
    llvm::report_fatal_error("LaneUsageAnalysis: producer already "
                             "registered for op '" +
                             Twine(name) + "'");
  return *this;
}

//===----------------------------------------------------------------------===//
// Analysis state
//===----------------------------------------------------------------------===//

namespace {

/// Returns the vector type of `t` if it is a statically shaped,
/// non-scalable `VectorType`, and std::nullopt otherwise.
std::optional<VectorType> getTrackableVecType(Type t) {
  if (auto vec = dyn_cast<VectorType>(t);
      vec && vec.hasStaticShape() && !vec.isScalable())
    return vec;
  return std::nullopt;
}

unsigned getNumLanes(VectorType t) {
  int64_t num = t.getNumElements();
  assert(num >= 0 && num <= ~0u && "lane count out of range");
  return static_cast<unsigned>(num);
}

llvm::BitVector allLanes(VectorType t) {
  llvm::BitVector mask(getNumLanes(t));
  mask.set();
  return mask;
}

} // namespace

struct LaneUsageAnalysis::Impl {
  // A lane-dependency record: demand reaching the destination class maps
  // backward to lanes of `source`. `covered[j]` is only valid for result
  // lanes the model explicitly covered; `lanes[j]` holds the source lanes
  // that result lane j may depend on.
  struct DependencyRecord {
    Value source;
    std::vector<bool> covered;
    std::vector<llvm::SmallVector<unsigned>> lanes;
  };

  // One alias class per union-find representative. All members share one
  // lane count (forwarding requires complete type equality) and one demand
  // mask. Lattice: bottom all-zero, join bitwise OR, bits never cleared.
  struct ClassInfo {
    llvm::BitVector demand;
    llvm::SmallVector<DependencyRecord> deps;
    llvm::SmallVector<Value> roots;
  };

  struct RootInfo {
    llvm::BitVector inactive;
    llvm::BitVector exposed;
  };

  struct WorkItem {
    unsigned classId;
    llvm::BitVector newBits;
  };

  explicit Impl(Operation *funcOp, const LaneUsageAnalysis::Options &opts)
      : options(opts) {
    for (Region &region : funcOp->getRegions())
      walkRegion(region);
    finalizeTracking();
  }

  LaneUsageAnalysis::Options options;

  llvm::SmallVector<ClassInfo> classes;
  llvm::SmallVector<unsigned> parent;
  llvm::DenseMap<Value, unsigned> classOf;
  llvm::DenseMap<Value, RootInfo> roots;
  // Computed once after the walk: which classes are exposed as tracked.
  std::unique_ptr<llvm::BitVector> trackedClasses;
  llvm::SmallVector<WorkItem> work;

  // ---- union-find --------------------------------------------------------

  // Compressing find for mutation paths.
  unsigned find(unsigned c) {
    while (parent[c] != c) {
      parent[c] = parent[parent[c]];
      c = parent[c];
    }
    return c;
  }

  // Non-mutating find for queries.
  unsigned find(unsigned c) const {
    while (parent[c] != c)
      c = parent[c];
    return c;
  }

  unsigned ensureClass(Value v) {
    assert(getTrackableVecType(v.getType()) &&
           "cannot create a class for an untracked-value type");
    auto it = classOf.find(v);
    if (it != classOf.end())
      return it->second;
    unsigned id = classes.size();
    classes.emplace_back();
    classes.back().demand.resize(
        getNumLanes(*getTrackableVecType(v.getType())));
    parent.push_back(id);
    classOf[v] = id;
    return id;
  }

  // ---- demand ------------------------------------------------------------

  void updateExposed(unsigned rep, const llvm::BitVector &newBits) {
    for (Value root : classes[rep].roots) {
      RootInfo &info = roots[root];
      llvm::BitVector add = newBits;
      add.reset(info.inactive);
      info.exposed |= add;
    }
  }

  // Records new demand on the class of `v` and enqueues propagation.
  // The caller is responsible for draining the worklist.
  void addDemand(Value v, llvm::BitVector lanes) {
    unsigned rep = find(ensureClass(v));
    lanes.reset(classes[rep].demand);
    if (lanes.none())
      return;
    classes[rep].demand |= lanes;
    updateExposed(rep, lanes);
    work.push_back({rep, std::move(lanes)});
  }

  // Maps `bits` (demand on the destination class) backward through one
  // dependency record into demand on the record's source.
  llvm::BitVector mapBackward(const DependencyRecord &dep,
                              const llvm::BitVector &bits) const {
    llvm::BitVector out(
        getNumLanes(*getTrackableVecType(dep.source.getType())));
    for (unsigned j : bits.set_bits()) {
      if (j >= dep.covered.size() || !dep.covered[j])
        continue;
      for (unsigned lane : dep.lanes[j])
        if (lane < out.size())
          out.set(lane);
    }
    return out;
  }

  // Propagates queued newly-set bits through dependency records until no
  // new bit appears. Cycles terminate because bits are only ever set.
  void drainWorklist() {
    while (!work.empty()) {
      WorkItem item = work.pop_back_val();
      // The item was enqueued with the representative known at push time;
      // a later forwarding merge may since have re-parented that class and
      // moved its dependency records, so resolve the current representative
      // or the bits would be dropped against an emptied record list.
      unsigned rep = find(item.classId);
      // Re-read each record instead of holding a reference: inserting a
      // source class below can reallocate `classes`.
      for (unsigned k = 0, e = classes[rep].deps.size(); k != e; ++k) {
        const DependencyRecord &dep = classes[rep].deps[k];
        llvm::BitVector mapped = mapBackward(dep, item.newBits);
        if (mapped.none())
          continue;
        unsigned srcRep = find(ensureClass(dep.source));
        mapped.reset(classes[srcRep].demand);
        if (mapped.none())
          continue;
        classes[srcRep].demand |= mapped;
        updateExposed(srcRep, mapped);
        work.push_back({srcRep, std::move(mapped)});
      }
    }
  }

  // ---- control-flow forwarding -------------------------------------------

  // Unifies `src` and `dst` when the edge is identity forwarding with
  // complete type equality. Otherwise the source operand falls back to
  // conservative all-lanes demand.
  void mergeForwardingEdge(Value src, Value dst) {
    if (src.getType() != dst.getType()) {
      // Equal shapes and lane counts alone do not prove identity
      // forwarding: element type and any type encoding must match too.
      if (auto vec = getTrackableVecType(src.getType()))
        addDemand(src, allLanes(*vec));
      return;
    }
    auto vec = getTrackableVecType(src.getType());
    if (!vec)
      return; // Scalars and scalable vectors have no lanes to unify.
    unsigned a = find(ensureClass(src));
    unsigned b = find(ensureClass(dst));
    if (a == b)
      return;

    llvm::BitVector demandA = classes[a].demand;
    llvm::BitVector demandB = classes[b].demand;

    // Make `a` the representative; the representative owns the OR of both
    // demand masks and all dependency records and roots of both classes.
    parent[b] = a;
    classes[a].demand |= demandB;
    classes[a].deps.append(classes[b].deps.begin(), classes[b].deps.end());
    classes[a].roots.append(classes[b].roots.begin(), classes[b].roots.end());
    classes[b].deps.clear();
    classes[b].roots.clear();

    // Bits each side has not seen yet must reach the newly combined
    // dependency records; OR-joining keeps re-scanning a side's own
    // records harmless.
    llvm::BitVector newToA = demandB;
    newToA.reset(demandA);
    llvm::BitVector newToB = demandA;
    newToB.reset(demandB);
    if (newToA.any()) {
      updateExposed(a, newToA);
      work.push_back({a, std::move(newToA)});
    }
    if (newToB.any()) {
      updateExposed(a, newToB);
      work.push_back({a, std::move(newToB)});
    }
  }

  // Demands all lanes of `v` when it is a trackable vector value.
  void demandAllLanes(Value v) {
    if (auto vec = getTrackableVecType(v.getType()))
      addDemand(v, allLanes(*vec));
  }

  void handleBranchSuccessors(Operation *op, BranchOpInterface branch,
                              llvm::SmallVector<bool> &forwarded) {
    for (unsigned i = 0, e = op->getNumSuccessors(); i != e; ++i) {
      SuccessorOperands succOperands = branch.getSuccessorOperands(i);
      Block *successor = op->getSuccessor(i);
      if (!successor)
        continue;
      unsigned produced = succOperands.getProducedOperandCount();
      OperandRange forwardedRange = succOperands.getForwardedOperands();
      if (forwardedRange.empty())
        continue;
      unsigned begin = forwardedRange.getBeginOperandIndex();
      for (unsigned j = 0, n = forwardedRange.size(); j != n; ++j) {
        unsigned successorInput = produced + j;
        if (successorInput >= successor->getNumArguments()) {
          // Malformed edge: no receiving argument, so the source operand
          // falls back to conservative demand right here. Interface-bearing
          // ops would otherwise skip the generic fallback path.
          demandAllLanes(forwardedRange[j]);
          continue;
        }
        unsigned operandIdx = begin + j;
        if (operandIdx >= forwarded.size())
          continue;
        forwarded[operandIdx] = true;
        mergeForwardingEdge(forwardedRange[j],
                            successor->getArgument(successorInput));
      }
    }
  }

  // Merges one forwarded operand range against the receiving inputs. The
  // interface contract guarantees an operand subrange of the op; asking the
  // range for its begin index avoids any value-matching ambiguity when the
  // same SSA value is used by several operands. Forwarded operands without a
  // receiving input are malformed: demand them conservatively instead of
  // leaving them unhandled.
  void mergeForwardedRange(OperandRange forwardedRange, ValueRange inputs,
                           llvm::SmallVector<bool> &forwarded) {
    if (forwardedRange.empty())
      return;
    unsigned begin = forwardedRange.getBeginOperandIndex();
    unsigned n = std::min<unsigned>(forwardedRange.size(), inputs.size());
    for (unsigned i = 0; i != n; ++i) {
      if (begin + i >= forwarded.size())
        continue;
      forwarded[begin + i] = true;
      mergeForwardingEdge(forwardedRange[i], inputs[i]);
    }
    for (unsigned i = n, e = forwardedRange.size(); i != e; ++i)
      demandAllLanes(forwardedRange[i]);
  }

  void handleRegionEntryEdges(Operation *op, RegionBranchOpInterface regionOp,
                              llvm::SmallVector<bool> &forwarded) {
    llvm::SmallVector<RegionSuccessor, 2> successors;
    regionOp.getSuccessorRegions(RegionBranchPoint::parent(), successors);
    for (RegionSuccessor &successor : successors)
      mergeForwardedRange(
          regionOp.getEntrySuccessorOperands(RegionBranchPoint(successor)),
          successor.getSuccessorInputs(), forwarded);
  }

  void handleRegionTerminator(Operation *op,
                              RegionBranchTerminatorOpInterface terminator,
                              llvm::SmallVector<bool> &forwarded) {
    llvm::SmallVector<Attribute, 4> constantOperands(op->getNumOperands(),
                                                     Attribute());
    llvm::SmallVector<RegionSuccessor, 2> successors;
    terminator.getSuccessorRegions(constantOperands, successors);
    for (RegionSuccessor &successor : successors)
      mergeForwardedRange(
          terminator.getMutableSuccessorOperands(RegionBranchPoint(successor)),
          successor.getSuccessorInputs(), forwarded);
  }

  // ---- producers ---------------------------------------------------------

  void registerProducerResults(Operation *op) {
    if (!options.hasProducers())
      return;
    const LaneProducerFn *producer =
        options.findProducer(op->getName().getStringRef());
    if (!producer)
      return;
    for (OpResult result : op->getResults()) {
      auto vec = getTrackableVecType(result.getType());
      llvm::BitVector inactive(vec ? getNumLanes(*vec) : 0);
      if (failed((*producer)(result, inactive)))
        continue;
      // Callback success on a non-vector or scalable result still leaves
      // the result untracked.
      if (!vec)
        continue;
      unsigned rep = find(ensureClass(result));
      classes[rep].roots.push_back(result);
      RootInfo &info = roots[result];
      info.inactive = std::move(inactive);
      info.inactive.resize(getNumLanes(*vec));
      // Demand recorded on the class before the root was registered is
      // still exposed to this root.
      info.exposed = classes[rep].demand;
      info.exposed.reset(info.inactive);
    }
  }

  // ---- dependency models -------------------------------------------------

  void handleDependencyModels(Operation *op) {
    auto depOp = cast<LaneDependencyOpInterface>(op);
    for (OpResult result : op->getResults()) {
      auto vec = getTrackableVecType(result.getType());
      if (!vec)
        continue;
      unsigned numResultLanes = getNumLanes(*vec);

      LaneDependencyMap map(numResultLanes);
      if (failed(depOp.getLaneDependencies(result, map))) {
        // Without a model for this result, every vector operand's
        // contribution is unknown. A successful model for another result
        // cannot prove which operands this result observes.
        for (Value operand : op->getOperands())
          if (auto operandVec = getTrackableVecType(operand.getType()))
            addDemand(operand, allLanes(*operandVec));
        continue;
      }

      unsigned rep = find(ensureClass(result));
      // Pre-create operand classes so the demand insertions below cannot
      // reallocate `classes` while records are being installed.
      for (Value operand : op->getOperands())
        if (getTrackableVecType(operand.getType()))
          ensureClass(operand);

      ClassInfo &info = classes[rep];
      llvm::SmallVector<Value, 4> uncovered;
      for (unsigned operandIdx = 0, e = op->getNumOperands(); operandIdx != e;
           ++operandIdx) {
        Value operand = op->getOperand(operandIdx);
        if (!getTrackableVecType(operand.getType()))
          continue;
        DependencyRecord record;
        record.source = operand;
        record.covered.assign(numResultLanes, false);
        record.lanes.resize(numResultLanes);
        bool fullyCovered = true;
        for (unsigned j = 0; j != numResultLanes; ++j) {
          if (!map.isCovered(operandIdx, j)) {
            fullyCovered = false;
            continue;
          }
          record.covered[j] = true;
          llvm::ArrayRef<unsigned> sourceLanes = map.getLanes(operandIdx, j);
          record.lanes[j].append(sourceLanes.begin(), sourceLanes.end());
        }
        info.deps.push_back(std::move(record));
        // A successful model never suppresses the conservative path for
        // an uncovered contribution.
        if (!fullyCovered)
          uncovered.push_back(operand);
      }
      for (Value operand : uncovered)
        addDemand(operand, allLanes(*getTrackableVecType(operand.getType())));
      // Demand the result class already accumulated (e.g. recorded before
      // this op was visited) propagates through the new records.
      if (info.demand.any())
        work.push_back({rep, llvm::BitVector(info.demand)});
    }
  }

  // ---- direct terminal observations ---------------------------------------

  void handleDirectObservations(Operation *op) {
    auto usageOp = cast<LaneUsageOpInterface>(op);
    for (OpOperand &operand : op->getOpOperands()) {
      auto vec = getTrackableVecType(operand.get().getType());
      if (!vec)
        continue;
      llvm::BitVector used(getNumLanes(*vec));
      if (failed(usageOp.getUsedLanes(operand, used)))
        used.set(); // Unknown: assume all lanes.
      addDemand(operand.get(), std::move(used));
    }
  }

  // ---- the walk ------------------------------------------------------------

  void processOp(Operation *op) {
    registerProducerResults(op);

    llvm::SmallVector<bool> forwarded(op->getNumOperands(), false);

    // Identity-forwarding control-flow edges. A successfully forwarded
    // operand is not also treated as a generic use of the op.
    if (auto branch = dyn_cast<BranchOpInterface>(op))
      handleBranchSuccessors(op, branch, forwarded);
    if (auto regionOp = dyn_cast<RegionBranchOpInterface>(op))
      handleRegionEntryEdges(op, regionOp, forwarded);
    if (auto terminator = dyn_cast<RegionBranchTerminatorOpInterface>(op)) {
      // Return-like terminators whose parent does not describe region
      // branching (e.g. func.return) fall through to the conservative
      // path and demand all lanes.
      if (isa<RegionBranchOpInterface>(op->getParentOp()))
        handleRegionTerminator(op, terminator, forwarded);
    }

    // One dependency model attempt per vector result.
    bool hasDependencyIface = isa<LaneDependencyOpInterface>(op);
    if (hasDependencyIface)
      handleDependencyModels(op);

    // Direct terminal observations, independent of result models.
    bool hasUsageIface = isa<LaneUsageOpInterface>(op);
    if (hasUsageIface)
      handleDirectObservations(op);

    // Everything left is an unknown use. A usage model fully describes the
    // op's observation only while no result is a trackable vector: a
    // trackable result is a value the analysis itself sees demand on, and
    // a usage model says nothing about how such demand flows back to the
    // operands. A dependency model describes exactly that provenance, so
    // it suppresses the path when it was attempted for every result (a
    // failed attempt is conservative by itself).
    bool skipFallback =
        (hasUsageIface &&
         llvm::none_of(
             op->getResultTypes(),
             [](Type t) { return getTrackableVecType(t).has_value(); })) ||
        (hasDependencyIface && op->getNumResults() != 0 &&
         llvm::all_of(op->getResultTypes(), [](Type t) {
           return getTrackableVecType(t).has_value();
         }));
    if (!skipFallback) {
      for (unsigned i = 0, e = op->getNumOperands(); i != e; ++i) {
        if (forwarded[i])
          continue;
        if (auto vec = getTrackableVecType(op->getOperand(i).getType()))
          addDemand(op->getOperand(i), allLanes(*vec));
      }
    }

    drainWorklist();

    // Def-before-use: the op is processed before its nested regions.
    if (!isa<func::FuncOp>(op))
      for (Region &region : op->getRegions())
        walkRegion(region);
  }

  void walkRegion(Region &region) {
    for (Block &block : region.getBlocks())
      for (Operation &op : block.getOperations())
        processOp(&op);
  }

  // ---- tracking closure ----------------------------------------------------

  // A class is tracked when it contains a root, or when a dependency
  // record of the class has a source in a tracked class (the result is
  // derived from a tracked value). Propagate trackedness from the roots
  // along a source-to-owner adjacency: linear in classes + records, even
  // for chains whose class indices run against the propagation order.
  void finalizeTracking() {
    auto tracked = std::make_unique<llvm::BitVector>(classes.size());
    // ownersBySource[s]: classes holding a record whose source resolves
    // to representative s.
    llvm::DenseMap<unsigned, llvm::SmallVector<unsigned>> ownersBySource;
    for (unsigned c = 0, e = classes.size(); c != e; ++c)
      for (const DependencyRecord &dep : classes[c].deps) {
        auto it = classOf.find(dep.source);
        if (it == classOf.end())
          continue;
        ownersBySource[find(it->second)].push_back(c);
      }
    // Only representatives hold records (merges clear the losing side), so
    // queueing class ids is consistent with `tracked`.
    llvm::SmallVector<unsigned, 4> queue;
    for (const auto &kv : roots) {
      unsigned rep = find(classOf[kv.first]);
      if (!tracked->test(rep)) {
        tracked->set(rep);
        queue.push_back(rep);
      }
    }
    while (!queue.empty()) {
      unsigned rep = queue.pop_back_val();
      auto it = ownersBySource.find(rep);
      if (it == ownersBySource.end())
        continue;
      for (unsigned owner : it->second)
        if (!tracked->test(owner)) {
          tracked->set(owner);
          queue.push_back(owner);
        }
    }
    trackedClasses = std::move(tracked);
  }

  // ---- queries ----------------------------------------------------------

  bool isTracked(Value v) const {
    if (!getTrackableVecType(v.getType()))
      return false;
    auto it = classOf.find(v);
    if (it == classOf.end())
      return false;
    return trackedClasses->test(find(it->second));
  }

  const llvm::BitVector *getLaneUsage(Value v) const {
    if (!isTracked(v))
      return nullptr;
    auto rootIt = roots.find(v);
    if (rootIt != roots.end())
      return &rootIt->second.exposed;
    return &classes[find(classOf.find(v)->second)].demand;
  }
};

//===----------------------------------------------------------------------===//
// LaneUsageAnalysis
//===----------------------------------------------------------------------===//

LaneUsageAnalysis::LaneUsageAnalysis(Operation *funcOp, const Options &options)
    : impl(std::make_unique<Impl>(funcOp, options)) {}

LaneUsageAnalysis::LaneUsageAnalysis(LaneUsageAnalysis &&) = default;

LaneUsageAnalysis::~LaneUsageAnalysis() = default;

bool LaneUsageAnalysis::isTracked(Value v) const { return impl->isTracked(v); }

const llvm::BitVector *LaneUsageAnalysis::getLaneUsage(Value v) const {
  return impl->getLaneUsage(v);
}

bool LaneUsageAnalysis::mayBeUsed(Value v, unsigned lane) const {
  const llvm::BitVector *mask = getLaneUsage(v);
  if (!mask)
    return true; // Untracked: conservative.
  if (lane >= mask->size())
    return true;
  return mask->test(lane);
}

bool LaneUsageAnalysis::isCompletelyUnused(Value v) const {
  const llvm::BitVector *mask = getLaneUsage(v);
  return mask && mask->none();
}

} // namespace bishengir
