// RUN: %eclipse-opt %S/../e2e/layer_mlp.mlir --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// H3.5 SwiGLU MLP 的 v0.3 编译链：L0C 64KB fp32 下 M=16 的 up/gate 投影 tileN=1024, tileK=32；
// SILU 在 UB 内 CAST fp32 拆解并按行分块；down 投影 tileN=896, tileK=32。
// EASM: MATMUL {{.*}}M=16 N=1024 K=32 acc=0
// EASM: CAST {{.*}}srcDtype=fp16 dstDtype=fp32
// EASM: EXP {{.*}}dtype=fp32
// EASM: CAST {{.*}}srcDtype=fp32 dstDtype=fp16
// EASM: DMA_STORE {{.*}}rows=16 rowBytes=9728
// EASM: MATMUL {{.*}}M=16 N=896 K=32 acc=0
// EASM: DMA_STORE {{.*}}rows=16 rowBytes=1792
