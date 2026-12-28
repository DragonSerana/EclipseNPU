// RUN: %not %eclipse-opt %s > %t 2>&1
// RUN: %FileCheck %s < %t
// CHECK: error: 'eclipse.cast' op CastOp src and dst element types must differ

module {
  func.func @bad(%src: memref<4x4xf16, 0>, %dst: memref<4x4xf16, 0>) {
    eclipse.cast %src, %dst : memref<4x4xf16, 0>, memref<4x4xf16, 0>
    return
  }
}
