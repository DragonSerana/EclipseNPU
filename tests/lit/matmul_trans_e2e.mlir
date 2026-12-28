// RUN: %eclipse-opt %s --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s

// v0.3 中矩阵转置唯一归属 MTE_LOAD（trans=1），MATMUL 不含 ta/tb。
// CHECK: MTE_LOAD {{.*}}dst=0x10080000 src=0x10000000 rows=8 cols=4 srcStride=8 trans=1
// CHECK: MATMUL {{.*}}M=4 N=16 K=8 acc=0
// CHECK: MTE_LOAD {{.*}}dst=0x10090000 src=0x10001000 rows=16 cols=8 srcStride=16 trans=1
// CHECK: MATMUL {{.*}}M=4 N=16 K=8 acc=0

func.func @trans_a() {
  %a_ub = eclipse.buf 0x10000000 : memref<8x4xf16, 0>
  %a = eclipse.buf 0x10080000 : memref<4x8xf16, 2>
  %b = eclipse.buf 0x10090000 : memref<8x16xf16, 3>
  %c = eclipse.buf 0x100a0000 : memref<4x16xf32, 4>
  eclipse.mte_load %a, %a_ub {transpose = true} : memref<4x8xf16, 2>, memref<8x4xf16, 0>
  eclipse.matmul %a, %b, %c {accumulate = false} : memref<4x8xf16, 2>, memref<8x16xf16, 3>, memref<4x16xf32, 4>
  return
}

func.func @trans_b() {
  %a = eclipse.buf 0x10080000 : memref<4x8xf16, 2>
  %b_ub = eclipse.buf 0x10001000 : memref<16x8xf16, 0>
  %b = eclipse.buf 0x10090000 : memref<8x16xf16, 3>
  %c = eclipse.buf 0x100a0000 : memref<4x16xf32, 4>
  eclipse.mte_load %b, %b_ub {transpose = true} : memref<8x16xf16, 3>, memref<16x8xf16, 0>
  eclipse.matmul %a, %b, %c {accumulate = false} : memref<4x8xf16, 2>, memref<8x16xf16, 3>, memref<4x16xf32, 4>
  return
}
