// RUN: %eclipse-opt %s | %FileCheck %s

// v0.3 一元操作已拆分为 4 条独立指令：relu / exp / rsqrt / rcp。
// CHECK: eclipse.relu
// CHECK: eclipse.exp
// CHECK: eclipse.rsqrt
// CHECK: eclipse.rcp

module {
  func.func @unary_ops(%src: memref<4x4xf16, 0>, %dst: memref<4x4xf16, 0>) {
    eclipse.relu %src, %dst : memref<4x4xf16, 0>, memref<4x4xf16, 0>
    eclipse.exp %src, %dst : memref<4x4xf16, 0>, memref<4x4xf16, 0>
    eclipse.rsqrt %src, %dst : memref<4x4xf16, 0>, memref<4x4xf16, 0>
    eclipse.rcp %src, %dst : memref<4x4xf16, 0>, memref<4x4xf16, 0>
    return
  }
}
