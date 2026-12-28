// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// up_proj 全形状 A[128,896] × B[896,4864]：v0.3 下 L0C 64KB (fp32) 限 tileN=128，
// L0A/L0B 64KB 下最大化整除 K=896 的 tileK=224（56KB <= 64KB，896 = 4 × 224），
// 切为 38 个 N tile（4864 = 38 × 128）。
// EASM: MATMUL {{.*}}M=128 N=128 K=224
// EASM: DMA_STORE {{.*}}rows=128 rowBytes=256
func.func @up_proj_128(%A: tensor<128x896xf16>, %B: tensor<896x4864xf16>)
    -> tensor<128x4864xf16> {
  %init = tensor.empty() : tensor<128x4864xf16>
  %r = linalg.matmul ins(%A, %B : tensor<128x896xf16>, tensor<896x4864xf16>)
                     outs(%init : tensor<128x4864xf16>) -> tensor<128x4864xf16>
  return %r : tensor<128x4864xf16>
}
