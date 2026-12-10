// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse | %FileCheck %s --check-prefix=IR
// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// linalg.batch_matmul：ISA 没有 batch，lowering 里就是一个 scf.for + 每 batch 一条 MATMUL。
// batch 维的 3D DDR 视图按 batch 切成 2D rank-reduced subview，地址靠 packed stride 推。
// IR: scf.for
// IR: eclipse.matmul
// 4 个 batch → 4 条 MATMUL；最后一个 batch 的 store 落在 0x40030000 + 3*2048 上。
// EASM-COUNT-4: MATMUL {{.*}}M=32 N=32 K=16
// EASM: DMA_STORE {{.*}}ddr=0x40031800

func.func @batch_matmul_4x32(%A: tensor<4x32x16xf16>, %B: tensor<4x16x32xf16>)
    -> tensor<4x32x32xf16> {
  %init = tensor.empty() : tensor<4x32x32xf16>
  %r = linalg.batch_matmul ins(%A, %B : tensor<4x32x16xf16>, tensor<4x16x32xf16>)
       outs(%init : tensor<4x32x32xf16>) -> tensor<4x32x32xf16>
  return %r : tensor<4x32x32xf16>
}
