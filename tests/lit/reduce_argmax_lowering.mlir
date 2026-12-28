// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse | %FileCheck %s --check-prefix=IR
// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// linalg 的双输出 argmax generic 要认成 REDUCE kind=argmax，并把索引缓冲接上 SRAM。
// IR: eclipse.reduce {{.*}}kind = argmax
// IR: memref<8x1xi32>
// 索引数组走 DMA 时纯按字节表达：rowBytes=4、stride=4。
// EASM: REDUCE {{.*}}idx={{.*}}rows=8 cols=16 kind=ARGMAX
// EASM: DMA_STORE {{.*}}rows=8 rowBytes=4 srcStride=4 dstStride=4

func.func @argmax_8x16(%A: tensor<8x16xf16>) -> (tensor<8x1xf16>, tensor<8x1xi32>) {
  %initv = tensor.empty() : tensor<8x1xf16>
  %initi = tensor.empty() : tensor<8x1xi32>
  %v, %i = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, 0)>,
                       affine_map<(d0, d1) -> (d0, 0)>],
      iterator_types = ["parallel", "reduction"]}
      ins(%A : tensor<8x16xf16>)
      outs(%initv, %initi : tensor<8x1xf16>, tensor<8x1xi32>) {
  ^bb0(%in: f16, %val: f16, %idx: i32):
    %pos = linalg.index 1 : index
    %pos32 = arith.index_cast %pos : index to i32
    %gt = arith.cmpf ogt, %in, %val : f16
    %v = arith.select %gt, %in, %val : f16
    %i = arith.select %gt, %pos32, %idx : i32
    linalg.yield %v, %i : f16, i32
  } -> (tensor<8x1xf16>, tensor<8x1xi32>)
  return %v, %i : tensor<8x1xf16>, tensor<8x1xi32>
}
