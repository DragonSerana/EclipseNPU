// RUN: %eclipse-opt %S/../e2e/layer_mlp.mlir --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// H3.5 SwiGLU MLP 的整条编译链（含 elide-copies 的 dealloc 移动 + SRAM 空闲区间合并）：
// 这条链上 SRAM 峰值 456KB / 512KB，之前的 bug 会让 up 投影的 152KB dst 分配失败。
// 检查三个 matmul 的 tile 形状、SILU 的 ACT、以及乘完的 prod 落 DDR。
// EASM: MATMUL {{.*}}M=16 N=4864 K=16 acc=0
// EASM: ACT {{.*}}n=77824 kind=3
// EASM: DMA_STORE {{.*}}rows=16 cols=4864
// EASM: MATMUL {{.*}}M=16 N=896 K=128 acc=0
// EASM: DMA_STORE {{.*}}rows=16 cols=896
