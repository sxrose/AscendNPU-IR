# Vector Lane Usage Analysis

This document introduces the generic vector lane-usage analysis (`LaneUsageAnalysis`) in BiShengIR: what it computes, the algorithm, the extension points for dialect-specific clients, the models shipped for the standard dialects, and how to use it from a pass.

The analysis answers one question per vector value: **which lanes of this value are ever used in a meaningful way?** Typical consumers are dead-lane elimination (dropping compute whose result lanes are all unused), load narrowing, and dead-code elimination of masked reads.

## What the Analysis Computes

`LaneUsageAnalysis` is anchored at a function-like operation and computes, for each *tracked* vector value, a lane-usage mask: one bit per lane of the vector type.

| Bit value | Meaning |
|-----|-----|
| 0 | The lane's meaningful produced value is certainly not used. |
| 1 | The lane's meaningful produced value may be used. |

**"Meaningful produced value" is defined by the client.** The analysis itself only propagates and queries demand per lane; what counts as "meaningful" is whatever the registered producer callback declares. The same op can therefore be analyzed under different definitions, and which one is right depends on what the client wants to do with the answer:

- **The memory-read view** (shipped as `makeTransferReadProducer()`): a masked `vector.transfer_read` exists to produce memory elements, and a lane disabled by the mask reads nothing — its result is the op's `padding` argument, a placeholder the program already holds. The producer reports such lanes as *inactive*, and the analysis certifies that the memory read for them is unneeded.
- **The bit-pattern view** (shipped as `makeAllLanesMeaningfulProducer()`, or any callback that leaves the inactive set empty): every produced lane is meaningful, and the analysis answers plain value-level deadness — "is any produced bit of this vector observed at all" — for clients analyzing vector values rather than the work an operation had to do.

The same mechanism covers any producer-defined placeholder (garbage, undefined values): the analysis only ever certifies that the op's declared real production for the lane is unobserved — uses of the placeholder bits themselves are the client's responsibility (see the erasure rule under Usage Constraints).

A value is *tracked* when it is reachable from a *tracked root* — a value whose producing operation was registered by the client as a producer (for example, a masked `vector.transfer_read` under the memory-read view). Values derived from tracked values (elementwise results, subvectors, shuffles, transposes) and values forwarding tracked values across control flow are tracked as well. Every other value answers conservatively: `mayBeUsed` returns true for every lane and `isCompletelyUnused` returns false.

The analysis is **flow-insensitive** and computes a *may-be-used* approximation: a lane bit is set when any use in the function, through any control-flow path, may observe that lane. It never claims a lane is unused merely because one particular path ignores it.

The analysis lives in side tables only; it never mutates the IR.

## Algorithm Principle

The analysis performs one ordered walk over the function plus a local monotone propagation, reaching a fixed point in time near-linear in the number of operations **for a fixed lane width**: demand moves per bit through the dependency records, so the propagation cost scales with the lane count, and each worklist drain allocates a bit vector per record. It is deliberately not a sparse data-flow analysis: the per-value state is small (one bit-vector per value class) and the walk order suffices.

The state model has three parts:

1. **Alias classes.** Values that forward a tracked value across control flow (block arguments at branch targets, region entry arguments, loop-carried values) are grouped into union-find alias classes. A class requires complete type equality, so all members share one lane count and one demand mask. The class mask is the bitwise OR of all demand seen by any member; bits are only ever set, never cleared. Call boundaries are not aliased: without a client-supplied dependency model, a call conservatively demands all lanes of its vector operands and gives its results no provenance.

2. **Lane-demand propagation.** Demand originates at terminal uses (operations that consume a vector lane, such as `vector.store`, `vector.transfer_write`, or any op with a usage model) and flows backward. A *lane-dependency record* maps demand on a derived value back to demand on its source: for example, demand on lane `j` of a `vector.shuffle` result maps to lane `mask[j]` of the selected operand. Demand is propagated through a worklist until no new bit appears; cycles (loop-carried dependencies) terminate because the lattice is monotone — bits only turn on.

3. **Tracking closure.** After the walk, a class is tracked when it contains a root, or when one of its dependency records has a source in a tracked class. Reaching a fixed point over this relation covers derivation chains of any length.

**Conservatism rules.** Anything the analysis cannot describe demands all lanes: unknown operations, unregistered producers, failed or missing models, dependency-map pairs a model left uncovered, control-flow forwarding edges that change the type or do not line up (malformed IR), and return-like terminators at function boundaries. The fallback is always "every lane may be used", so the analysis is sound on any IR, including IR the models do not know about.

## Extension Points

The core is dialect- and architecture-neutral: it knows nothing about Ascend hardware or any specific dialect. All knowledge is supplied by the client through three mechanisms.

### Producer Registry (`LaneUsageAnalysis::Options`)

The client decides which operations produce tracked roots:

```cpp
LaneUsageAnalysis::Options options;
options.addProducer(vector::TransferReadOp::getOperationName(),
                    makeTransferReadProducer());
LaneUsageAnalysis analysis(funcOp, options);
```

A producer is a callback (`LaneProducerFn`) invoked for each result of the registered op. It receives a pre-sized all-zero bit-vector and sets the lanes known to hold no meaningful value (for `vector.transfer_read`: lanes disabled by a statically constant mask). Returning failure leaves the result untracked. Registering the same op name twice is a fatal configuration error.

As described under "What the Analysis Computes", the callback defines which lanes are meaningful, so the memory-read and bit-pattern views of the same op are both one `addProducer` call away. Differently-configured analyses can coexist in one pass as separate subclasses; each `Options` configuration gets its own analysis-manager cache.

### Terminal Demand (`LaneUsageOpInterface`)

Implemented by operations that consume vector lanes without producing a derived vector (stores, scalar reductions, or dialect-specific consumers). `getUsedLanes(OpOperand&, BitVector&)` sets the lanes of that operand which may be observed. Returning failure falls back to demanding all lanes of the operand.

A usage model suppresses the conservative fallback only while the op has **no trackable fixed-width vector result**. Result-less ops (stores) and ops whose results are outside the analysis's lane domain (a scalar `vector.extract` result, a scalable vector) are then fully described by the model — it must still never under-report, including lanes flowing into those results. But a trackable vector result is a value the analysis itself sees demand on, and a usage model says nothing about how that demand flows back to the operands: unless dependency models attempt **every** result (all results trackable; a failed attempt is already conservative, and an op with a scalar or scalable sibling result keeps the fallback), the analysis conservatively demands all lanes of the op's vector operands.

### Derivations (`LaneDependencyOpInterface`)

Implemented by operations that produce a vector derived from vector operands (elementwise ops, shuffles, transposes). For each result, `getLaneDependencies(OpResult, LaneDependencyMap&)` fills a `LaneDependencyMap` that records, per operand, which result lanes are covered and which source lanes each covered result lane depends on. The map is *coverage-explicit*: an operand not mentioned, or a result lane pair left uncovered, conservatively demands all lanes of that operand. This matters for ops like `vector.shuffle`, where the non-selected operand contributes nothing — the model must mark it covered-and-empty rather than leave it unmentioned.

All interfaces use external models (`FallbackModel`), so ops need not change their TableGen definitions; models are attached through `DialectRegistry` extensions by the client, never implicitly.

## Provided Standard-Dialect Models

`registerLaneUsageModels(DialectRegistry&)` attaches the following models. Clients opt in explicitly by passing the registry before loading the dialects.

| Operation | Model |
|-----|-----|
| Elementwise `arith`/`math` ops (add, mul, cmp-family, trigonometry, and so on) | Result lane `i` depends on lane `i` of each same-shape vector operand. Shape-mismatched combinations have no model and use the conservative fallback. |
| `vector.extract` (scalar result) | Terminal demand of the single source lane at the static position; a dynamic position demands all lanes. |
| `vector.extract` (vector result) | Each result lane depends on the source lane at `position ++ result coords`. |
| `vector.extract_strided_slice` | Result lane at slice coords `c` depends on source lane at `offsets + c * strides`; trailing source dims beyond the slice rank pass through unchanged. |
| `vector.shuffle` | Result lane `j` depends on lane `mask[j]` of the concatenated operands; the non-selected operand is covered-empty. |
| `vector.transpose` | Result coords `rc` depend on source coords `sc` with `sc[permutation[d]] = rc[d]`. |
| `vector.shape_cast` | Identity: `shape_cast` preserves row-major linear order, so the map is identity when lane counts match. |
| `vector.broadcast` | The source shape is a trailing-aligned suffix of the result shape; source dims of extent 1 broadcast and always contribute coord 0. |
| `vector.transfer_read` (via `makeTransferReadProducer`) | Lanes disabled by a constant mask are inactive. Constant masks are recognized as `arith.constant` dense i1 values and `vector.constant_mask` hyper-rectangles; the result lanes are mapped back through the op's `permutation_map`, matching the mask shape inferred by `vector::inferTransferOpMaskType`. Dynamic masks carry no per-lane information. |
| `vector.transfer_write` | Terminal demand for the data operand of a rank-one identity write to a rank-one ranked tensor of the same element type, masked by a matching rank-one `vector.constant_mask [K]`: lanes `[0, K)` may be observed. `[0, K)` is an upper bound — enabled lanes past the destination extent write nothing. Every other case (other operands including the mask, other ranks or maps, dynamic masks, memref destinations) conservatively demands all lanes. |

The models describe value dependencies only. They do not assert that an operation is safe to erase — an op with side effects may still need to run even when all its result lanes are unused.

## Usage

### From a Pass (AnalysisManager)

`LaneUsageAnalysis` is configured through its constructor, so a pass subclasses it once with the desired `Options` and requests it from the analysis manager. Different configured types get independent caches; a pass that only observes marks all analyses preserved:

```cpp
struct MyLaneUsageAnalysis : public LaneUsageAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MyLaneUsageAnalysis)
  MyLaneUsageAnalysis(Operation *op)
      : LaneUsageAnalysis(op, myOptions()) {}
};

struct MyOptimizationPass
    : public PassWrapper<MyOptimizationPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MyOptimizationPass)
  void runOnOperation() override {
    MyLaneUsageAnalysis &analysis = getAnalysis<MyLaneUsageAnalysis>();
    getOperation()->walk([&](vector::TransferReadOp read) {
      if (analysis.isCompletelyUnused(read))
        /* every meaningful lane is unused: candidate for elimination */;
    });
    markAllAnalysesPreserved();
  }
};
```

The pass must be scheduled on `func::FuncOp` (nested under the module pass manager); the analysis is function-anchored.

### Direct Construction

```cpp
LaneUsageAnalysis::Options options;
options.addProducer(vector::TransferReadOp::getOperationName(),
                    makeTransferReadProducer());
LaneUsageAnalysis analysis(funcOp, options);
```

### Query API

| Method | Tracked value | Untracked value |
|-----|-----|-----|
| `isTracked(v)` | true | false |
| `getLaneUsage(v)` | Pointer to the exposed mask (a root's mask excludes its producer-reported inactive lanes) | nullptr |
| `mayBeUsed(v, lane)` | The lane bit | true |
| `isCompletelyUnused(v)` | true when no meaningful produced lane is used | false |

## Building and Testing

The lane-usage sources in `BiShengIRAnalysis` depend only on MLIR IR, the control-flow interfaces, and the lane interfaces; the target's `MLIRFuncDialect`/`MLIRTensorDialect`/`MLIRTensorUtils` links serve the pre-existing analyses in the same directory. The standard-dialect models live in `BiShengIRLaneUsageModels`. Both are built by the normal `cmake --build build`.

Coverage is a C++ GTest suite with no lit tests and no IR-attribute output — every case asserts query results through the C++ API:

```bash
ninja -C build \
  tools/bishengir/bishengir/unittests/Analysis/BiShengIRLaneUsageAnalysisTests
./build/tools/bishengir/bishengir/unittests/Analysis/BiShengIRLaneUsageAnalysisTests
```

The suite covers: masks for simple values; producer registration; inactive-lane handling including masks through `permutation_map`; control flow (branches, `scf.if`, `scf.for`, `scf.while`); deliberately malformed edges; derived-value precision; per-op model tables checked lane by lane; interface contract tests; edge cases (unregistered dialects, scalable types, dynamic shapes); invariants (monotone, deterministic); and analysis lifetime under the pass manager.

## Usage Constraints

- Only statically shaped, non-scalable `VectorType` values are tracked; everything else answers conservatively.
- The analysis has no built-in producers. Without a registered producer nothing is tracked and every query is conservative.
- The mask is a may-be-used approximation, relative to the client's definition of *meaningful produced value* (see "What the Analysis Computes"). "Lane unused" certifies that the producer-declared real production of the lane is unobserved; for the memory-read view that means the producer must report lanes holding padding, garbage, or undefined values as inactive. Observation of an inactive lane's placeholder value does **not** count as use — so a client eliminating a producer must still account for downstream uses of the placeholder itself, for example by replacing the producer with that value, or by proving those uses dead separately.
- Demand is per function. Cross-function information (callee behavior) is not inferred; call boundaries without matching models fall back to conservative demand.
- The analysis is sound on any IR, but its precision depends on the registered models. An op with no usage model and no dependency model demands all lanes of its vector operands.
