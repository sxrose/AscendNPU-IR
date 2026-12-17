// RUN: bishengir-opt %s --hfusion-pull-scalar-inputs-into-vector-function --split-input-file --verify-each | FileCheck %s
// RUN: bishengir-opt %s --hfusion-pull-scalar-inputs-into-vector-function --hfusion-simplify-vf-arg --split-input-file --verify-each | FileCheck %s --check-prefix=SIMP

// The label-logit branch of the cross-entropy kernel: both singleton inputs
// become scalars, both reads fold into broadcasts, and only the output write
// keeps its mask.
// CHECK-LABEL: func.func @cross_entropy_fwd_kernel_fused_0_outlined_vf_0(
// CHECK-SAME: %[[X:.*]]: f32, %[[SCALE:.*]]: f32
// CHECK-SAME: %{{.*}}: index, %{{.*}}: index, %{{.*}}: index
// CHECK-SAME: %[[OUT:.*]]: tensor<1xf32>) -> tensor<1xf32>
// CHECK-SAME: attributes {hivm.vector_function, no_inline}
// CHECK: %[[MASK:.*]] = vector.constant_mask [1] : vector<64xi1>
// CHECK: %[[A:.*]] = vector.broadcast %[[X]] : f32 to vector<64xf32>
// CHECK: %[[B:.*]] = vector.broadcast %[[SCALE]] : f32 to vector<64xf32>
// CHECK: %[[P0:.*]] = arith.mulf %[[A]], %[[B]] : vector<64xf32>
// CHECK: %[[P1:.*]] = arith.mulf %[[P0]], %{{.*}} : vector<64xf32>
// CHECK-NOT: vector.transfer_read
// CHECK: %[[W:.*]] = vector.transfer_write %[[P1]], %[[OUT]][%{{.*}}], %[[MASK]] {in_bounds = [true]} : vector<64xf32>, tensor<1xf32>
// CHECK: return %[[W]] : tensor<1xf32>

// SIMP-LABEL: func.func @cross_entropy_fwd_kernel_fused_0_outlined_vf_0(
// SIMP-SAME: %{{.*}}: f32, %{{.*}}: f32, %{{.*}}: tensor<1xf32>) -> tensor<1xf32>
// SIMP: vector.broadcast
func.func @cross_entropy_fwd_kernel_fused_0_outlined_vf_0(
    %x: tensor<1xf32>, %scale: tensor<1xf32>, %unused0: index,
    %unused1: index, %unused2: index, %out: tensor<1xf32>) -> tensor<1xf32>
    attributes {hivm.vector_function, no_inline} {
  %cst = arith.constant dense<-1.000000e+00> : vector<64xf32>
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [1] : vector<64xi1>
  %a = vector.transfer_read %x[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<64xf32>
  %b = vector.transfer_read %scale[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<64xf32>
  %p0 = arith.mulf %a, %b : vector<64xf32>
  %p1 = arith.mulf %p0, %cst : vector<64xf32>
  %w = vector.transfer_write %p1, %out[%c0], %mask {in_bounds = [true]}
      : vector<64xf32>, tensor<1xf32>
  return %w : tensor<1xf32>
}

// CHECK-LABEL: func.func @cross_entropy_caller(
// CHECK-SAME: %[[PTR:.*]]: memref<1xf32, strided<[1], offset: ?>>
// CHECK-SAME: %[[SCALE:.*]]: f32
// CHECK-NOT: tensor.insert
// CHECK: %[[X:.*]] = memref.load %[[PTR]][%{{.*}}] : memref<1xf32, strided<[1], offset: ?>>
// CHECK-NOT: tensor.insert
// CHECK: %[[R:.*]] = call @cross_entropy_fwd_kernel_fused_0_outlined_vf_0(%[[X]], %[[SCALE]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) {hivm.vector_function, no_inline}
// CHECK-NOT: tensor.insert
// CHECK: return %[[R]] : tensor<1xf32>

// SIMP-LABEL: func.func @cross_entropy_caller(
// SIMP: call @cross_entropy_fwd_kernel_fused_0_outlined_vf_0(%{{.*}}, %{{.*}}, %{{.*}}) {hivm.vector_function, no_inline}
// SIMP-NEXT: return
func.func @cross_entropy_caller(
    %ptr: memref<1xf32, strided<[1], offset: ?>>, %scale: f32) -> tensor<1xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %empty = tensor.empty() : tensor<1xf32>
  %x = memref.load %ptr[%c0] : memref<1xf32, strided<[1], offset: ?>>
  %a = tensor.insert %x into %empty[%c0] : tensor<1xf32>
  %b = tensor.insert %scale into %empty[%c0] : tensor<1xf32>
  %out = tensor.empty() : tensor<1xf32>
  %r = func.call @cross_entropy_fwd_kernel_fused_0_outlined_vf_0(%a, %b, %c0, %c1, %c64, %out)
      {hivm.vector_function, no_inline}
      : (tensor<1xf32>, tensor<1xf32>, index, index, index, tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// Unrelated function, argument, call and result attributes survive.
// CHECK-LABEL: func.func @attr_vf(
// CHECK-SAME: %[[X:.*]]: f32, %[[SCALE:.*]]: f32
// CHECK-SAME: %{{.*}}: index {test.arg}
// CHECK-SAME: %[[OUT:.*]]: tensor<1xf32> {test.arg})
// CHECK-SAME: -> (tensor<1xf32> {test.result})
// CHECK-SAME: attributes {hivm.vector_function, no_inline, test.func}
// CHECK: vector.broadcast %[[X]] : f32 to vector<64xf32>
// CHECK: vector.broadcast %[[SCALE]] : f32 to vector<64xf32>
// CHECK: vector.transfer_write %{{.*}}, %[[OUT]]
// CHECK: return
func.func @attr_vf(%x: tensor<1xf32>, %scale: tensor<1xf32>,
                   %n: index {test.arg}, %out: tensor<1xf32> {test.arg})
    -> (tensor<1xf32> {test.result})
    attributes {hivm.vector_function, no_inline, test.func} {
  %cst = arith.constant dense<-1.000000e+00> : vector<64xf32>
  %pad = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [1] : vector<64xi1>
  %a = vector.transfer_read %x[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<64xf32>
  %b = vector.transfer_read %scale[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<64xf32>
  %p0 = arith.mulf %a, %b : vector<64xf32>
  %p1 = arith.mulf %p0, %cst : vector<64xf32>
  %w = vector.transfer_write %p1, %out[%n], %mask {in_bounds = [true]}
      : vector<64xf32>, tensor<1xf32>
  return %w : tensor<1xf32>
}

// CHECK-LABEL: func.func @attr_caller(
// CHECK-SAME: %[[X:.*]]: f32
// CHECK-NOT: tensor.insert
// CHECK: %[[R:.*]] = call @attr_vf(%[[X]], %[[X]], %{{.*}}, %{{.*}}) {hivm.vector_function, no_inline, test.call}
// CHECK: return %[[R]]
func.func @attr_caller(%x: f32, %out: tensor<1xf32>) -> tensor<1xf32> {
  %c0 = arith.constant 0 : index
  %empty = tensor.empty() : tensor<1xf32>
  %a = tensor.insert %x into %empty[%c0] : tensor<1xf32>
  %r = func.call @attr_vf(%a, %a, %c0, %out) {hivm.vector_function, no_inline, test.call}
      : (tensor<1xf32>, tensor<1xf32>, index, tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// One-element tensor.from_elements, f16 sqrt and extension to f32: the lane
// proof runs through math.sqrt and arith.extf back to the read.
// CHECK-LABEL: func.func @sqrt_vf(
// CHECK-SAME: %[[S:.*]]: f16
// CHECK: %[[V:.*]] = vector.broadcast %[[S]] : f16 to vector<8xf16>
// CHECK: %[[R:.*]] = math.sqrt %[[V]] : vector<8xf16>
// CHECK: %[[E:.*]] = arith.extf %[[R]] : vector<8xf16> to vector<8xf32>
// CHECK: vector.transfer_write %[[E]], %{{.*}}
// CHECK-NOT: vector.transfer_read
func.func @sqrt_vf(%s: tensor<1xf16>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f16
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf16>, vector<8xf16>
  %r = math.sqrt %v : vector<8xf16>
  %e = arith.extf %r : vector<8xf16> to vector<8xf32>
  %w = vector.transfer_write %e, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @sqrt_caller(
// CHECK-SAME: %[[HALF:.*]]: f16
// CHECK-NOT: tensor.from_elements
// CHECK: %[[R:.*]] = call @sqrt_vf(%[[HALF]], %{{.*}}) {hivm.vector_function}
// CHECK: return %[[R]]
func.func @sqrt_caller(%half: f16, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %half : tensor<1xf16>
  %r = func.call @sqrt_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf16>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// Dynamic and constant singleton linalg.fill inputs pass their scalars.
// CHECK-LABEL: func.func @dynfill_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: vector.broadcast %[[S]] : f32 to vector<8xf32>
func.func @dynfill_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @dynfill_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: linalg.fill
// CHECK: call @dynfill_vf(%[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @dynfill_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %empty = tensor.empty() : tensor<1xf32>
  %t = linalg.fill ins(%seed : f32) outs(%empty : tensor<1xf32>) -> tensor<1xf32>
  %r = func.call @dynfill_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A constant singleton fill passes the constant scalar.
// CHECK-LABEL: func.func @constfill_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: vector.broadcast %[[S]] : f32 to vector<8xf32>
func.func @constfill_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @constfill_caller(
// CHECK-SAME: %[[DST:.*]]: tensor<8xf32>
// CHECK: %[[C:.*]] = arith.constant 3.000000e+00 : f32
// CHECK-NOT: linalg.fill
// CHECK: call @constfill_vf(%[[C]], %[[DST]]) {hivm.vector_function}
func.func @constfill_caller(%dst: tensor<8xf32>) -> tensor<8xf32> {
  %c = arith.constant 3.0 : f32
  %empty = tensor.empty() : tensor<1xf32>
  %t = linalg.fill ins(%c : f32) outs(%empty : tensor<1xf32>) -> tensor<1xf32>
  %r = func.call @constfill_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A constant tensor.insert packages a scalar at a constant zero index.
// CHECK-LABEL: func.func @constinsert_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: vector.broadcast %[[S]] : f32 to vector<8xf32>
func.func @constinsert_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @constinsert_caller(
// CHECK-SAME: %[[DST:.*]]: tensor<8xf32>
// CHECK: %[[C:.*]] = arith.constant 5.000000e+00 : f32
// CHECK-NOT: tensor.insert
// CHECK: call @constinsert_vf(%[[C]], %[[DST]]) {hivm.vector_function}
func.func @constinsert_caller(%dst: tensor<8xf32>) -> tensor<8xf32> {
  %c0 = arith.constant 0 : index
  %c = arith.constant 5.0 : f32
  %empty = tensor.empty() : tensor<1xf32>
  %t = tensor.insert %c into %empty[%c0] : tensor<1xf32>
  %r = func.call @constinsert_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A dynamic bf16 splat passes its scalar input.
// CHECK-LABEL: func.func @splat_vf(
// CHECK-SAME: %[[S:.*]]: bf16
// CHECK: vector.broadcast %[[S]] : bf16 to vector<8xbf16>
func.func @splat_vf(%s: tensor<1xbf16>, %dst: tensor<8xbf16>) -> tensor<8xbf16>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : bf16
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xbf16>, vector<8xbf16>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xbf16>, tensor<8xbf16>
  return %w : tensor<8xbf16>
}

// CHECK-LABEL: func.func @splat_caller(
// CHECK-SAME: %[[SEED:.*]]: bf16
// CHECK-NOT: tensor.splat
// CHECK: call @splat_vf(%[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @splat_caller(%seed: bf16, %dst: tensor<8xbf16>) -> tensor<8xbf16> {
  %t = tensor.splat %seed : tensor<1xbf16>
  %r = func.call @splat_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xbf16>, tensor<8xbf16>) -> tensor<8xbf16>
  return %r : tensor<8xbf16>
}

// -----

// A width-one identity read folds without a lane proof.
// CHECK-LABEL: func.func @w1_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: %[[V:.*]] = vector.broadcast %[[S]] : f32 to vector<1xf32>
// CHECK: vector.transfer_write %[[V]], %{{.*}} : vector<1xf32>, tensor<1xf32>
// CHECK-NOT: vector.transfer_read
func.func @w1_vf(%s: tensor<1xf32>, %dst: tensor<1xf32>) -> tensor<1xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad : tensor<1xf32>, vector<1xf32>
  %w = vector.transfer_write %v, %dst[%c0] : vector<1xf32>, tensor<1xf32>
  return %w : tensor<1xf32>
}

// CHECK-LABEL: func.func @w1_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @w1_vf(%[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @w1_caller(%seed: f32, %dst: tensor<1xf32>) -> tensor<1xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @w1_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// An unmasked all-zero broadcast map reads element zero in every lane.
// CHECK-LABEL: func.func @zeromap_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: %[[V:.*]] = vector.broadcast %[[S]] : f32 to vector<3x1xf32>
// CHECK: vector.transfer_write %[[V]], %{{.*}} : vector<3x1xf32>, tensor<3x1xf32>
// CHECK-NOT: vector.transfer_read
func.func @zeromap_vf(%s: tensor<1xf32>, %dst: tensor<3x1xf32>) -> tensor<3x1xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad
      {permutation_map = affine_map<(d0) -> (0, 0)>, in_bounds = [true, true]}
      : tensor<1xf32>, vector<3x1xf32>
  %w = vector.transfer_write %v, %dst[%c0, %c0]
      : vector<3x1xf32>, tensor<3x1xf32>
  return %w : tensor<3x1xf32>
}

// CHECK-LABEL: func.func @zeromap_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @zeromap_vf(%[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @zeromap_caller(%seed: f32, %dst: tensor<3x1xf32>) -> tensor<3x1xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @zeromap_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<3x1xf32>) -> tensor<3x1xf32>
  return %r : tensor<3x1xf32>
}

// -----

// Two legal reads of one formal both fold.
// CHECK-LABEL: func.func @tworead_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: %[[V0:.*]] = vector.broadcast %[[S]] : f32 to vector<8xf32>
// CHECK: %[[V1:.*]] = vector.broadcast %[[S]] : f32 to vector<8xf32>
// CHECK: arith.addf %[[V0]], %[[V1]] : vector<8xf32>
// CHECK-NOT: vector.transfer_read
func.func @tworead_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v0 = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %v1 = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %sum = arith.addf %v0, %v1 : vector<8xf32>
  %w = vector.transfer_write %sum, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @tworead_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @tworead_vf(%[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @tworead_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @tworead_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// One constructor passed to two positions: both become the scalar and the
// constructor disappears only after its last use.
// CHECK-LABEL: func.func @dup_vf(
// CHECK-SAME: %[[A:.*]]: f32, %[[B:.*]]: f32
// CHECK: vector.broadcast %[[A]] : f32 to vector<8xf32>
// CHECK: vector.broadcast %[[B]] : f32 to vector<8xf32>
func.func @dup_vf(%a: tensor<1xf32>, %b: tensor<1xf32>, %dst: tensor<8xf32>)
    -> tensor<8xf32> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %va = vector.transfer_read %a[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %vb = vector.transfer_read %b[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %p = arith.mulf %va, %vb : vector<8xf32>
  %w = vector.transfer_write %p, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @dup_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @dup_vf(%[[SEED]], %[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @dup_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @dup_vf(%t, %t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A caller use keeps the constructor alive; the VF input still becomes a
// scalar.
// CHECK-LABEL: func.func @live_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: vector.broadcast %[[S]] : f32 to vector<8xf32>
func.func @live_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @live_constructor_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK: %[[T:.*]] = tensor.from_elements %[[SEED]] : tensor<1xf32>
// CHECK: call @live_vf(%[[SEED]], %{{.*}}) {hivm.vector_function}
// CHECK: return %{{.*}}, %[[T]]
func.func @live_constructor_caller(%seed: f32, %dst: tensor<8xf32>)
    -> (tensor<8xf32>, tensor<1xf32>) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @live_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r, %t : tensor<8xf32>, tensor<1xf32>
}

// -----

// A rank-zero seed and a singleton input on the same call take both arms.
// CHECK-LABEL: func.func @mixed_vf(
// CHECK-SAME: %[[ACC:.*]]: tensor<f32>
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: %[[SEEDV:.*]] = arith.constant dense<3.000000e+00> : vector<f32>
// CHECK: %[[INIT:.*]] = vector.transfer_write %[[SEEDV]], %[[ACC]][] : vector<f32>, tensor<f32>
// CHECK: vector.broadcast %[[S]] : f32 to vector<8xf32>
// CHECK: arith.addf
// CHECK: return %[[INIT]], %{{.*}}
func.func @mixed_vf(%acc: tensor<f32>, %s: tensor<1xf32>, %dst: tensor<8xf32>)
    -> (tensor<f32>, tensor<8xf32>) attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %e = tensor.extract %acc[] : tensor<f32>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %s0 = vector.broadcast %e : f32 to vector<8xf32>
  %sum = arith.addf %v, %s0 : vector<8xf32>
  %w = vector.transfer_write %sum, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %acc, %w : tensor<f32>, tensor<8xf32>
}

// CHECK-LABEL: func.func @mixed_caller(
// CHECK-SAME: %[[ACCDST:.*]]: tensor<f32>
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: linalg.fill
// CHECK-NOT: tensor.from_elements
// CHECK: call @mixed_vf(%[[ACCDST]], %[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @mixed_caller(%accdst: tensor<f32>, %seed: f32, %dst: tensor<8xf32>)
    -> (tensor<f32>, tensor<8xf32>) {
  %c = arith.constant 3.0 : f32
  %f = linalg.fill ins(%c : f32) outs(%accdst : tensor<f32>) -> tensor<f32>
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @mixed_vf(%f, %t, %dst) {hivm.vector_function}
      : (tensor<f32>, tensor<1xf32>, tensor<8xf32>) -> (tensor<f32>, tensor<8xf32>)
  return %r#0, %r#1 : tensor<f32>, tensor<8xf32>
}

// -----

// One read observes padding (lane 1): the whole first position stays a
// tensor, while the second eligible position still becomes a scalar.
// CHECK-LABEL: func.func @padpos_vf(
// CHECK-SAME: %[[A:[a-z0-9_]+]]: tensor<1xf32>
// CHECK-SAME: %[[B:[a-z0-9_]+]]: f32
// CHECK: vector.transfer_read %[[A]]
// CHECK: vector.extract {{.*}}[1] : f32 from vector<64xf32>
// CHECK: vector.broadcast %[[B]] : f32 to vector<64xf32>
func.func @padpos_vf(%a: tensor<1xf32>, %b: tensor<1xf32>, %out: tensor<1xf32>)
    -> (f32, tensor<1xf32>) attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<64xi1>
  %va = vector.transfer_read %a[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<64xf32>
  %e = vector.extract %va[1] : f32 from vector<64xf32>
  %vb = vector.transfer_read %b[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<64xf32>
  %p = arith.mulf %va, %vb : vector<64xf32>
  %w = vector.transfer_write %p, %out[%c0], %mask {in_bounds = [true]}
      : vector<64xf32>, tensor<1xf32>
  return %e, %w : f32, tensor<1xf32>
}

// CHECK-LABEL: func.func @padpos_caller(
// CHECK-SAME: %{{.*}}: f32, %[[SEED:[a-z0-9_]+]]: f32
// CHECK: tensor.insert %{{.*}} into %{{.*}}[%{{.*}}] : tensor<1xf32>
// CHECK-NOT: tensor.from_elements
// CHECK: call @padpos_vf(%{{.*}}, %[[SEED]], %{{.*}}) {hivm.vector_function}
func.func @padpos_caller(%x: f32, %seed: f32, %out: tensor<1xf32>)
    -> (f32, tensor<1xf32>) {
  %c0 = arith.constant 0 : index
  %empty = tensor.empty() : tensor<1xf32>
  %ta = tensor.insert %x into %empty[%c0] : tensor<1xf32>
  %tb = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @padpos_vf(%ta, %tb, %out) {hivm.vector_function}
      : (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> (f32, tensor<1xf32>)
  return %r#0, %r#1 : f32, tensor<1xf32>
}

// -----

// Masked wide read with a lane-0 extract: the padding proof passes and the
// broadcast folds away entirely.
// CHECK-LABEL: func.func @lane0_vf(
// CHECK-SAME: %[[S:[a-z0-9_]+]]: f32
// CHECK-NOT: vector.transfer_read
// CHECK-NOT: vector.broadcast
// CHECK: return %[[S]] : f32
func.func @lane0_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @lane0_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @lane0_vf(%[[SEED]]) {hivm.vector_function}
func.func @lane0_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @lane0_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// Masked wide read with a lane-1 extract: the padding is observed, keep the
// tensor boundary.
// CHECK-LABEL: func.func @lane1_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: vector.extract {{.*}}[1] : f32 from vector<8xf32>
// CHECK-NOT: vector.broadcast
func.func @lane1_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[1] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @lane1_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK: tensor.from_elements %[[SEED]] : tensor<1xf32>
// CHECK: call @lane1_vf(%{{.*}}) {hivm.vector_function}
func.func @lane1_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @lane1_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// Unmasked potentially out-of-bounds wide read: lane 0 only is used, fold.
// CHECK-LABEL: func.func @oob_lane0_vf(
// CHECK-SAME: %[[S:[a-z0-9_]+]]: f32
// CHECK-NOT: vector.transfer_read
// CHECK-NOT: vector.broadcast
// CHECK: return %[[S]] : f32
func.func @oob_lane0_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @oob_lane0_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @oob_lane0_vf(%[[SEED]]) {hivm.vector_function}
func.func @oob_lane0_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @oob_lane0_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// Unmasked potentially out-of-bounds wide read with a lane-1 extract: keep
// the tensor boundary.
// CHECK-LABEL: func.func @oob_lane1_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: vector.extract {{.*}}[1] : f32 from vector<8xf32>
// CHECK-NOT: vector.broadcast
func.func @oob_lane1_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[1] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @oob_lane1_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK: tensor.from_elements %[[SEED]] : tensor<1xf32>
// CHECK: call @oob_lane1_vf(%{{.*}}) {hivm.vector_function}
func.func @oob_lane1_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @oob_lane1_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// An unmasked overwide identity claiming full in-bounds on a one-element
// source is not a form to preserve.
// CHECK-LABEL: func.func @oob_claimed_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @oob_claimed_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @oob_claimed_caller(
// CHECK: tensor.from_elements
// CHECK: call @oob_claimed_vf(%{{.*}}) {hivm.vector_function}
func.func @oob_claimed_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @oob_claimed_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// An unmodeled consumer (vector.reduction) demands all lanes conservatively.
// CHECK-LABEL: func.func @unmodeled_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: vector.reduction
// CHECK-NOT: vector.broadcast
func.func @unmodeled_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %r = vector.reduction <add>, %v : vector<8xf32> into f32
  return %r : f32
}

// CHECK-LABEL: func.func @unmodeled_caller(
// CHECK: tensor.from_elements
// CHECK: call @unmodeled_vf(%{{.*}}) {hivm.vector_function}
func.func @unmodeled_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @unmodeled_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// A dynamic write mask is unmodeled: the read's padding may be observed.
// CHECK-LABEL: func.func @dynmask_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK-SAME: %[[WMASK:.*]]: vector<8xi1>
// CHECK: vector.transfer_read %[[S]]
// CHECK: vector.transfer_write %{{.*}}, %{{.*}}, %[[WMASK]]
// CHECK-NOT: vector.broadcast
func.func @dynmask_vf(%s: tensor<1xf32>, %wmask: vector<8xi1>, %dst: tensor<8xf32>)
    -> tensor<8xf32> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %wmask
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @dynmask_caller(
// CHECK: tensor.from_elements
// CHECK: call @dynmask_vf
func.func @dynmask_caller(%seed: f32, %wmask: vector<8xi1>, %dst: tensor<8xf32>)
    -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @dynmask_vf(%t, %wmask, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi1>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A vector-typed integer division anywhere in the VF vetoes the padded fold:
// broadcast padding could become a zero divisor.
// CHECK-LABEL: func.func @divisor_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.divsi
// CHECK-NOT: vector.broadcast
func.func @divisor_vf(%s: tensor<1xf32>, %num: vector<8xi32>, %den: vector<8xi32>,
                      %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.divsi %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @divisor_caller(
// CHECK: tensor.from_elements
// CHECK: call @divisor_vf
func.func @divisor_caller(%seed: f32, %num: vector<8xi32>, %den: vector<8xi32>,
                          %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @divisor_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// One case per remaining veto op: each VF contains exactly one div/rem, so
// narrowing the isa-pack to any subset folds that VF and fails its check.
// CHECK-LABEL: func.func @divui_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.divui
// CHECK-NOT: vector.broadcast
func.func @divui_vf(%s: tensor<1xf32>, %num: vector<8xi32>, %den: vector<8xi32>,
                    %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.divui %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @divui_caller(
// CHECK: tensor.from_elements
// CHECK: call @divui_vf
func.func @divui_caller(%seed: f32, %num: vector<8xi32>, %den: vector<8xi32>,
                        %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @divui_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// CHECK-LABEL: func.func @ceildivsi_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.ceildivsi
// CHECK-NOT: vector.broadcast
func.func @ceildivsi_vf(%s: tensor<1xf32>, %num: vector<8xi32>,
                        %den: vector<8xi32>,
                        %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.ceildivsi %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @ceildivsi_caller(
// CHECK: tensor.from_elements
// CHECK: call @ceildivsi_vf
func.func @ceildivsi_caller(%seed: f32, %num: vector<8xi32>,
                            %den: vector<8xi32>,
                            %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @ceildivsi_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// CHECK-LABEL: func.func @ceildivui_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.ceildivui
// CHECK-NOT: vector.broadcast
func.func @ceildivui_vf(%s: tensor<1xf32>, %num: vector<8xi32>,
                        %den: vector<8xi32>,
                        %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.ceildivui %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @ceildivui_caller(
// CHECK: tensor.from_elements
// CHECK: call @ceildivui_vf
func.func @ceildivui_caller(%seed: f32, %num: vector<8xi32>,
                            %den: vector<8xi32>,
                            %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @ceildivui_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// CHECK-LABEL: func.func @floordivsi_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.floordivsi
// CHECK-NOT: vector.broadcast
func.func @floordivsi_vf(%s: tensor<1xf32>, %num: vector<8xi32>,
                         %den: vector<8xi32>,
                         %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.floordivsi %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @floordivsi_caller(
// CHECK: tensor.from_elements
// CHECK: call @floordivsi_vf
func.func @floordivsi_caller(%seed: f32, %num: vector<8xi32>,
                             %den: vector<8xi32>,
                             %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @floordivsi_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// CHECK-LABEL: func.func @remsi_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.remsi
// CHECK-NOT: vector.broadcast
func.func @remsi_vf(%s: tensor<1xf32>, %num: vector<8xi32>, %den: vector<8xi32>,
                    %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.remsi %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @remsi_caller(
// CHECK: tensor.from_elements
// CHECK: call @remsi_vf
func.func @remsi_caller(%seed: f32, %num: vector<8xi32>, %den: vector<8xi32>,
                        %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @remsi_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// CHECK-LABEL: func.func @remui_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: arith.remui
// CHECK-NOT: vector.broadcast
func.func @remui_vf(%s: tensor<1xf32>, %num: vector<8xi32>, %den: vector<8xi32>,
                    %dst: tensor<8xf32>) -> (tensor<8xf32>, i32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %q = arith.remui %num, %den : vector<8xi32>
  %e = vector.extract %q[0] : i32 from vector<8xi32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w, %e : tensor<8xf32>, i32
}

// CHECK-LABEL: func.func @remui_caller(
// CHECK: tensor.from_elements
// CHECK: call @remui_vf
func.func @remui_caller(%seed: f32, %num: vector<8xi32>, %den: vector<8xi32>,
                        %dst: tensor<8xf32>) -> (tensor<8xf32>, i32) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r:2 = func.call @remui_vf(%t, %num, %den, %dst) {hivm.vector_function}
      : (tensor<1xf32>, vector<8xi32>, vector<8xi32>, tensor<8xf32>)
      -> (tensor<8xf32>, i32)
  return %r#0, %r#1 : tensor<8xf32>, i32
}

// -----

// A dynamic source index cannot prove which element is read.
// CHECK-LABEL: func.func @dynindex_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]][%{{.*}}]
// CHECK-NOT: vector.broadcast
func.func @dynindex_vf(%s: tensor<1xf32>, %i: index) -> f32
    attributes {hivm.vector_function} {
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%i], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @dynindex_caller(
// CHECK: tensor.from_elements
// CHECK: call @dynindex_vf
func.func @dynindex_caller(%seed: f32, %i: index) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @dynindex_vf(%t, %i) {hivm.vector_function}
      : (tensor<1xf32>, index) -> f32
  return %r : f32
}

// -----

// A nonzero constant index reads outside the singleton.
// CHECK-LABEL: func.func @offsetindex_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]][%{{.*}}]
// CHECK-NOT: vector.broadcast
func.func @offsetindex_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c1 = arith.constant 1 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c1], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @offsetindex_caller(
// CHECK: tensor.from_elements
// CHECK: call @offsetindex_vf
func.func @offsetindex_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @offsetindex_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// A tensor.insert at a nonzero constant index is not a singleton producer:
// the only element is not the inserted scalar, so the argument stays a
// tensor. Mirrors offsetindex_vf for the producer side.
// CHECK-LABEL: func.func @insertoffset_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]][%{{.*}}]
// CHECK-NOT: vector.broadcast
func.func @insertoffset_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @insertoffset_caller(
// CHECK: tensor.insert
// CHECK: call @insertoffset_vf
func.func @insertoffset_caller(%seed: f32, %empty: tensor<1xf32>) -> f32 {
  %c1 = arith.constant 1 : index
  %t = tensor.insert %seed into %empty[%c1] : tensor<1xf32>
  %r = func.call @insertoffset_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// A dynamic tensor.insert index likewise stays packaged.
// CHECK-LABEL: func.func @insertdyn_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]][%{{.*}}]
// CHECK-NOT: vector.broadcast
func.func @insertdyn_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @insertdyn_caller(
// CHECK: tensor.insert
// CHECK: call @insertdyn_vf
func.func @insertdyn_caller(%seed: f32, %i: index, %empty: tensor<1xf32>) -> f32 {
  %t = tensor.insert %seed into %empty[%i] : tensor<1xf32>
  %r = func.call @insertdyn_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// Masks other than the one-lane prefix: [2] enables a second lane and [0]
// disables lane zero itself, so neither read folds.
// CHECK-LABEL: func.func @mask2_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: vector.extract {{.*}}[0] : f32 from vector<8xf32>
// CHECK-NOT: vector.broadcast
func.func @mask2_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [2] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @mask2_caller(
// CHECK: tensor.from_elements
// CHECK: call @mask2_vf
func.func @mask2_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @mask2_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// A read inside a vector.mask region is never folded: the region mask, not
// the classifier's forms, decides the enabled lanes. The all-false region
// mask keeps vector.mask alive through greedy folding.
// CHECK-LABEL: func.func @maskregion_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.mask
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @maskregion_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %cmask = vector.constant_mask [0] : vector<1xi1>
  %v = vector.mask %cmask { vector.transfer_read %s[%c0], %pad : tensor<1xf32>, vector<1xf32> } : vector<1xi1> -> vector<1xf32>
  %e = vector.extract %v[0] : f32 from vector<1xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @maskregion_caller(
// CHECK: tensor.from_elements
// CHECK: call @maskregion_vf
func.func @maskregion_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @maskregion_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// CHECK-LABEL: func.func @mask0_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK: vector.extract {{.*}}[0] : f32 from vector<8xf32>
// CHECK-NOT: vector.broadcast
func.func @mask0_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [0] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %e = vector.extract %v[0] : f32 from vector<8xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @mask0_caller(
// CHECK: tensor.from_elements
// CHECK: call @mask0_vf
func.func @mask0_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @mask0_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// Partially identity map: lanes along the identity dimension read past the
// singleton.
// CHECK-LABEL: func.func @badmap_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @badmap_vf(%s: tensor<1xf32>, %dst: tensor<2x4xf32>) -> tensor<2x4xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad
      {permutation_map = affine_map<(d0) -> (0, d0)>, in_bounds = [true, false]}
      : tensor<1xf32>, vector<2x4xf32>
  %w = vector.transfer_write %v, %dst[%c0, %c0]
      : vector<2x4xf32>, tensor<2x4xf32>
  return %w : tensor<2x4xf32>
}

// CHECK-LABEL: func.func @badmap_caller(
// CHECK: tensor.from_elements
// CHECK: call @badmap_vf
func.func @badmap_caller(%seed: f32, %dst: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @badmap_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
  return %r : tensor<2x4xf32>
}

// -----

// Wider than one register and two non-unit broadcast dims are both outside
// the supported fold shapes.
// CHECK-LABEL: func.func @toowide_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @toowide_vf(%s: tensor<1xf32>) -> f32 attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad
      {permutation_map = affine_map<(d0) -> (0)>, in_bounds = [true]}
      : tensor<1xf32>, vector<1024xf32>
  %e = vector.extract %v[0] : f32 from vector<1024xf32>
  return %e : f32
}

// CHECK-LABEL: func.func @toowide_caller(
// CHECK: tensor.from_elements
// CHECK: call @toowide_vf
func.func @toowide_caller(%seed: f32) -> f32 {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @toowide_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> f32
  return %r : f32
}

// -----

// CHECK-LABEL: func.func @twodim_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @twodim_vf(%s: tensor<1xf32>, %dst: tensor<2x2xf32>) -> tensor<2x2xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad
      {permutation_map = affine_map<(d0) -> (0, 0)>, in_bounds = [true, true]}
      : tensor<1xf32>, vector<2x2xf32>
  %w = vector.transfer_write %v, %dst[%c0, %c0]
      : vector<2x2xf32>, tensor<2x2xf32>
  return %w : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @twodim_caller(
// CHECK: tensor.from_elements
// CHECK: call @twodim_vf
func.func @twodim_caller(%seed: f32, %dst: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @twodim_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  return %r : tensor<2x2xf32>
}

// -----

// A linalg.fill input that would need a cast cannot be passed on.
func.func @castfill_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}
// CHECK-LABEL: func.func @castfill_caller(
// CHECK: %[[F:.*]] = linalg.fill
// CHECK: call @castfill_vf(%[[F]], %{{.*}})
func.func @castfill_caller(%seed: f64, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %empty = tensor.empty() : tensor<1xf32>
  %t = linalg.fill ins(%seed : f64) outs(%empty : tensor<1xf32>) -> tensor<1xf32>
  %r = func.call @castfill_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A two-element tensor is not a singleton.
// CHECK-LABEL: func.func @twotwo_caller(
// CHECK: tensor.splat
// CHECK: call @twotwo_vf(%{{.*}}, %{{.*}})
func.func @twotwo_vf(%s: tensor<2xf32>, %dst: tensor<2xf32>) -> tensor<2xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %v = vector.transfer_read %s[%c0], %pad : tensor<2xf32>, vector<2xf32>
  %w = vector.transfer_write %v, %dst[%c0] : vector<2xf32>, tensor<2xf32>
  return %w : tensor<2xf32>
}
func.func @twotwo_caller(%seed: f32, %dst: tensor<2xf32>) -> tensor<2xf32> {
  %t = tensor.splat %seed : tensor<2xf32>
  %r = func.call @twotwo_vf(%t, %dst) {hivm.vector_function}
      : (tensor<2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %r : tensor<2xf32>
}

// -----

// A singleton returned rather than read keeps packaging the caller's value.
// CHECK-LABEL: func.func @passthrough_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: return %[[S]]
func.func @passthrough_vf(%s: tensor<1xf32>) -> tensor<1xf32>
    attributes {hivm.vector_function} {
  return %s : tensor<1xf32>
}
// CHECK-LABEL: func.func @passthrough_caller(
// CHECK: tensor.from_elements
// CHECK: call @passthrough_vf(%{{.*}})
func.func @passthrough_caller(%seed: f32) -> tensor<1xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @passthrough_vf(%t) {hivm.vector_function}
      : (tensor<1xf32>) -> tensor<1xf32>
  return %r : tensor<1xf32>
}

// -----

// Tensor-specific metadata on the formal or the call is not reinterpreted.
// CHECK-LABEL: func.func @argattr_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32> {test.arg}
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @argattr_vf(%s: tensor<1xf32> {test.arg}, %dst: tensor<8xf32>)
    -> tensor<8xf32> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @argattr_caller(
// CHECK: tensor.from_elements
// CHECK: call @argattr_vf
func.func @argattr_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @argattr_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// Empty arg_attrs dicts carry no metadata: the fold still happens and the
// call keeps its attributes.
// CHECK-LABEL: func.func @callattr_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: %[[V:.*]] = vector.broadcast %[[S]] : f32 to vector<8xf32>
// CHECK-NOT: vector.transfer_read
func.func @callattr_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @callattr_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @callattr_vf(%[[SEED]], %{{.*}}) {arg_attrs = [{}, {}], hivm.vector_function}
// CHECK: (f32, tensor<8xf32>) -> tensor<8xf32>
func.func @callattr_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @callattr_vf(%t, %dst) {arg_attrs = [{}, {}], hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// Metadata on this position's dict blocks the substitution.
// CHECK-LABEL: func.func @callmeta_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @callmeta_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @callmeta_caller(
// CHECK: tensor.from_elements
// CHECK: call @callmeta_vf
func.func @callmeta_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @callmeta_vf(%t, %dst)
      {arg_attrs = [{test.arg}, {}], hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// Attrs on an unrelated position do not block this one.
// CHECK-LABEL: func.func @callunrel_vf(
// CHECK-SAME: %[[S:.*]]: f32
// CHECK: %[[V:.*]] = vector.broadcast %[[S]] : f32 to vector<8xf32>
// CHECK-NOT: vector.transfer_read
func.func @callunrel_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @callunrel_caller(
// CHECK-SAME: %[[SEED:.*]]: f32
// CHECK-NOT: tensor.from_elements
// CHECK: call @callunrel_vf(%[[SEED]], %{{.*}}) {arg_attrs = [{}, {test.other}], hivm.vector_function}
// CHECK: (f32, tensor<8xf32>) -> tensor<8xf32>
func.func @callunrel_caller(%seed: f32, %dst: tensor<8xf32>) -> tensor<8xf32> {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r = func.call @callunrel_vf(%t, %dst)
      {arg_attrs = [{}, {test.other}], hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A second symbol use vetoes the whole call, even a compatible one.
// CHECK-LABEL: func.func @reuse_vf(
// CHECK-SAME: %[[S:.*]]: tensor<1xf32>
// CHECK: vector.transfer_read %[[S]]
// CHECK-NOT: vector.broadcast
func.func @reuse_vf(%s: tensor<1xf32>, %dst: tensor<8xf32>) -> tensor<8xf32>
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %pad = arith.constant 0.0 : f32
  %mask = vector.constant_mask [1] : vector<8xi1>
  %v = vector.transfer_read %s[%c0], %pad, %mask {in_bounds = [true]}
      : tensor<1xf32>, vector<8xf32>
  %w = vector.transfer_write %v, %dst[%c0], %mask {in_bounds = [true]}
      : vector<8xf32>, tensor<8xf32>
  return %w : tensor<8xf32>
}

// CHECK-LABEL: func.func @reuse_caller(
// CHECK: tensor.from_elements
// CHECK: call @reuse_vf
// CHECK: call @reuse_vf
func.func @reuse_caller(%seed: f32, %dst: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %t = tensor.from_elements %seed : tensor<1xf32>
  %r0 = func.call @reuse_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  %r1 = func.call @reuse_vf(%t, %dst) {hivm.vector_function}
      : (tensor<1xf32>, tensor<8xf32>) -> tensor<8xf32>
  return %r0, %r1 : tensor<8xf32>, tensor<8xf32>
}
