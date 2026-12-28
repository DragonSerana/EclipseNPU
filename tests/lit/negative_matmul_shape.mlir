// RUN: %not %eclipse-opt %s > %t 2>&1
// RUN: %FileCheck %s < %t
// CHECK: error: 'eclipse.matmul' op MatmulOp lhs K must match rhs K

module {
  func.func @bad(%a: memref<4x8xf16, 2>, %b: memref<4x4xf16, 3>,
                 %c: memref<4x4xf32, 4>) {
    eclipse.matmul %a, %b, %c {accumulate = true}
      : memref<4x8xf16, 2>, memref<4x4xf16, 3>, memref<4x4xf32, 4>
    return
  }
}
