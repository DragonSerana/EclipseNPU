// RUN: %eclipse-opt %s | %FileCheck %s

// CHECK-LABEL: func.func @all_ops
// CHECK: eclipse.dma_load
// CHECK: eclipse.dma_store
// CHECK: eclipse.mte_load
// CHECK: eclipse.matmul
// CHECK: eclipse.fixpipe_store
// CHECK: eclipse.elementwise_add
// CHECK: eclipse.elementwise_sub
// CHECK: eclipse.elementwise_mul
// CHECK: eclipse.elementwise_div
// CHECK: eclipse.relu
// CHECK: eclipse.exp
// CHECK: eclipse.rsqrt
// CHECK: eclipse.rcp
// CHECK: eclipse.cast
// CHECK: eclipse.set_event
// CHECK: eclipse.wait_event
// CHECK: eclipse.sync
module {
  func.func @all_ops(
      %a: memref<128x16xf16, 0>,
      %b: memref<16x128xf16, 0>,
      %l0a: memref<128x16xf16, 2>,
      %l0b: memref<16x128xf16, 3>,
      %l0c: memref<128x128xf32, 4>,
      %c: memref<128x128xf16, 0>,
      %cf32: memref<128x128xf32, 0>,
      %tmp: memref<128x128xf16, 0>,
      %a_ddr: memref<128x16xf16, strided<[128, 1]>, 1>,
      %b_ddr: memref<16x128xf16, strided<[128, 1]>, 1>,
      %c_ddr: memref<128x128xf16, 1>) {
    eclipse.dma_load %a, %a_ddr : memref<128x16xf16, 0>, memref<128x16xf16, strided<[128, 1]>, 1>
    eclipse.dma_load %b, %b_ddr : memref<16x128xf16, 0>, memref<16x128xf16, strided<[128, 1]>, 1>
    eclipse.dma_store %c_ddr, %c : memref<128x128xf16, 1>, memref<128x128xf16, 0>
    eclipse.mte_load %l0a, %a : memref<128x16xf16, 2>, memref<128x16xf16, 0>
    eclipse.mte_load %l0b, %b : memref<16x128xf16, 3>, memref<16x128xf16, 0>
    eclipse.matmul %l0a, %l0b, %l0c {accumulate = true} : memref<128x16xf16, 2>, memref<16x128xf16, 3>, memref<128x128xf32, 4>
    eclipse.fixpipe_store %c, %l0c : memref<128x128xf16, 0>, memref<128x128xf32, 4>
    eclipse.elementwise_add %c, %tmp, %tmp : memref<128x128xf16, 0>, memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.elementwise_sub %c, %tmp, %tmp : memref<128x128xf16, 0>, memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.elementwise_mul %c, %tmp, %tmp : memref<128x128xf16, 0>, memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.elementwise_div %c, %tmp, %tmp : memref<128x128xf16, 0>, memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.relu %tmp, %c : memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.exp %tmp, %c : memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.rsqrt %tmp, %c : memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.rcp %tmp, %c : memref<128x128xf16, 0>, memref<128x128xf16, 0>
    eclipse.cast %tmp, %cf32 : memref<128x128xf16, 0>, memref<128x128xf32, 0>
    eclipse.set_event engine = dma, event = 0
    eclipse.wait_event engine = mte, event = 0
    eclipse.sync
    return
  }
}
