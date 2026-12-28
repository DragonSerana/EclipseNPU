// RUN: %eclipse-opt %s --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s

// argmax 的双输出要一路带到 .easm：REDUCE 行带 idx= 且 kind=ARGMAX。
// CHECK: REDUCE {{.*}}idx=0x10002000 src=0x10000000 rows=8 cols=16 kind=ARGMAX

func.func @argmax_emit() {
  %src = eclipse.buf 0x10000000 : memref<8x16xf16>
  %dst = eclipse.buf 0x10001000 : memref<8x1xf16>
  %idx = eclipse.buf 0x10002000 : memref<8x1xi32>
  eclipse.reduce %src, %dst, %idx {kind = argmax} : memref<8x16xf16>, memref<8x1xf16>, memref<8x1xi32>
  return
}

// 其余 kind 不许带 idx：指令行里不能出现 idx=。
// CHECK: REDUCE
// CHECK-NOT: idx=
// CHECK: kind=SUM
func.func @sum_emit_no_idx() {
  %src = eclipse.buf 0x10000000 : memref<8x16xf16>
  %dst = eclipse.buf 0x10001000 : memref<8x1xf16>
  eclipse.reduce %src, %dst {kind = sum} : memref<8x16xf16>, memref<8x1xf16>
  return
}
