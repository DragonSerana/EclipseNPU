// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse | %FileCheck %s --check-prefix=IR
// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// 多头 + GQA 的 3D 链：每个 head 走一遍 8-op 链（QK^T 用 transB，kv = head floordiv 2）。
// 2 个 head × 3 条 MATMUL（QK 1 块 + PV 2 块）= 6 条。
// IR: eclipse.matmul {{.*}}transB = true
// IR: eclipse.reduce {{.*}}kind = max
// IR: eclipse.act {{.*}}kind = exp
// IR: eclipse.reduce {{.*}}kind = sum
// IR: eclipse.matmul {{.*}}accumulate = false} : memref<32x16xf16>, memref<16x16xf16>
// EASM-COUNT-6: MATMUL
// EASM: DMA_STORE {{.*}}rows=32 cols=16

#in3d   = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#redcol = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#q      = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#kt     = affine_map<(d0, d1, d2, d3) -> (d0 floordiv 2, d2, d3)>
#v      = affine_map<(d0, d1, d2, d3) -> (d0 floordiv 2, d3, d2)>
#mmout  = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

func.func @attention_multihead_32x16(%Q: tensor<2x32x16xf16>,
                                    %K: tensor<1x32x16xf16>,
                                    %V: tensor<1x32x16xf16>,
                                    %Mask: tensor<2x32x32xf16>)
    -> tensor<2x32x16xf16> {
  %e_qk = tensor.empty() : tensor<2x32x32xf16>
  %e_sm = tensor.empty() : tensor<2x32x32xf16>
  %e_m  = tensor.empty() : tensor<2x32x1xf16>
  %e_d  = tensor.empty() : tensor<2x32x32xf16>
  %e_p  = tensor.empty() : tensor<2x32x32xf16>
  %e_s2 = tensor.empty() : tensor<2x32x1xf16>
  %e_pn = tensor.empty() : tensor<2x32x32xf16>
  %e_o  = tensor.empty() : tensor<2x32x16xf16>

  %qk = linalg.generic {indexing_maps = [#q, #kt, #mmout],
                        iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%Q, %K : tensor<2x32x16xf16>, tensor<1x32x16xf16>)
      outs(%e_qk : tensor<2x32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  } -> tensor<2x32x32xf16>

  %sm = linalg.generic {indexing_maps = [#in3d, #in3d, #in3d],
                        iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%qk, %Mask : tensor<2x32x32xf16>, tensor<2x32x32xf16>)
      outs(%e_sm : tensor<2x32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<2x32x32xf16>

  %m = linalg.generic {indexing_maps = [#in3d, #redcol],
                       iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%sm : tensor<2x32x32xf16>) outs(%e_m : tensor<2x32x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.maximumf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<2x32x1xf16>

  %d = linalg.generic {indexing_maps = [#in3d, #redcol, #in3d],
                       iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%sm, %m : tensor<2x32x32xf16>, tensor<2x32x1xf16>)
      outs(%e_d : tensor<2x32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<2x32x32xf16>

  %p = linalg.exp ins(%d : tensor<2x32x32xf16>)
                   outs(%e_p : tensor<2x32x32xf16>) -> tensor<2x32x32xf16>

  %s2 = linalg.generic {indexing_maps = [#in3d, #redcol],
                        iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%p : tensor<2x32x32xf16>) outs(%e_s2 : tensor<2x32x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.addf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<2x32x1xf16>

  %pn = linalg.generic {indexing_maps = [#in3d, #redcol, #in3d],
                        iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%p, %s2 : tensor<2x32x32xf16>, tensor<2x32x1xf16>)
      outs(%e_pn : tensor<2x32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.divf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<2x32x32xf16>

  %o = linalg.generic {indexing_maps = [#q, #v, #mmout],
                       iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%pn, %V : tensor<2x32x32xf16>, tensor<1x32x16xf16>)
      outs(%e_o : tensor<2x32x16xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p2 = arith.mulf %a, %b : f16
    %r = arith.addf %p2, %c : f16
    linalg.yield %r : f16
  } -> tensor<2x32x16xf16>
  return %o : tensor<2x32x16xf16>
}
