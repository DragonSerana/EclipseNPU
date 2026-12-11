// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// up_proj 全形状 A[128,896] × B[896,4864]：dst 1.19MB 放不进 SRAM，必须 N 分块。
// 预算 384KB 下 tileN=1344、tileK=16 → 4 个 N tile（1344/1344/1344/832）。
// EASM: MATMUL {{.*}}M=128 N=1344 K=16
// EASM: DMA_STORE {{.*}}rows=128 cols=1344
// EASM: DMA_STORE {{.*}}rows=128 cols=832
func.func @up_proj_128(%A: tensor<128x896xf16>, %B: tensor<896x4864xf16>)
    -> tensor<128x4864xf16> {
  %init = tensor.empty() : tensor<128x4864xf16>
  %r = linalg.matmul ins(%A, %B : tensor<128x896xf16>, tensor<896x4864xf16>)
                     outs(%init : tensor<128x4864xf16>) -> tensor<128x4864xf16>
  return %r : tensor<128x4864xf16>
}
