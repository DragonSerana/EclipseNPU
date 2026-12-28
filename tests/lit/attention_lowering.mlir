// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse | %FileCheck %s --check-prefix=IR
// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// attention v0.3 链路：QK^T (mte_load transpose) -> matmul(L0) -> fixpipe_store -> +mask -> softmax -> PV。
// IR: eclipse.mte_load {{.*}}transpose = true
// IR: eclipse.matmul {{.*}}accumulate = false}
// IR: eclipse.fixpipe_store
// IR: eclipse.elementwise_add
// IR: eclipse.reduce {{.*}}kind = max
// IR: eclipse.elementwise_sub
// IR: eclipse.exp
// IR: eclipse.reduce {{.*}}kind = sum
// IR: eclipse.elementwise_div
// IR: eclipse.matmul {{.*}}accumulate = false}
// EASM: MTE_LOAD {{.*}}trans=1
// EASM: MATMUL {{.*}}M=32 N=32 K=16 acc=0
// EASM: FIXPIPE_STORE
// EASM: ELEMENTWISE_ADD {{.*}}blk=32 stride=32
// EASM: REDUCE {{.*}}kind=MAX
// EASM: ELEMENTWISE_SUB {{.*}}blk=1 stride=1
// EASM: EXP
// EASM: REDUCE {{.*}}kind=SUM
// EASM: ELEMENTWISE_DIV {{.*}}blk=1 stride=1
// EASM: MATMUL {{.*}}M=32 N=16 K=32 acc=0
// EASM: DMA_STORE {{.*}}rows=32 rowBytes=32

#in2d     = affine_map<(d0, d1) -> (d0, d1)>
#redcol   = affine_map<(d0, d1) -> (d0, 0)>
#mm_lhs   = affine_map<(d0, d1, d2) -> (d0, d1)>
#mm_rhs_t = affine_map<(d0, d1, d2) -> (d2, d1)>
#mm_out   = affine_map<(d0, d1, d2) -> (d0, d2)>

func.func @attention_32x16(%Q: tensor<32x16xf16>, %K: tensor<32x16xf16>,
                           %V: tensor<32x16xf16>, %Mask: tensor<32x32xf16>)
    -> tensor<32x16xf16> {
  %e_qk = tensor.empty() : tensor<32x32xf16>
  %e_sm = tensor.empty() : tensor<32x32xf16>
  %e_m  = tensor.empty() : tensor<32x1xf16>
  %e_d  = tensor.empty() : tensor<32x32xf16>
  %e_p  = tensor.empty() : tensor<32x32xf16>
  %e_s2 = tensor.empty() : tensor<32x1xf16>
  %e_pn = tensor.empty() : tensor<32x32xf16>
  %e_o  = tensor.empty() : tensor<32x16xf16>

  %qk = linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs_t, #mm_out],
                        iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%Q, %K : tensor<32x16xf16>, tensor<32x16xf16>)
      outs(%e_qk : tensor<32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  } -> tensor<32x32xf16>

  %sm = linalg.add ins(%qk, %Mask : tensor<32x32xf16>, tensor<32x32xf16>)
                    outs(%e_sm : tensor<32x32xf16>) -> tensor<32x32xf16>

  %m = linalg.generic {indexing_maps = [#in2d, #redcol],
                       iterator_types = ["parallel", "reduction"]}
      ins(%sm : tensor<32x32xf16>) outs(%e_m : tensor<32x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.maximumf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<32x1xf16>

  %d = linalg.generic {indexing_maps = [#in2d, #redcol, #in2d],
                       iterator_types = ["parallel", "parallel"]}
      ins(%sm, %m : tensor<32x32xf16>, tensor<32x1xf16>)
      outs(%e_d : tensor<32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<32x32xf16>

  %p = linalg.exp ins(%d : tensor<32x32xf16>)
                   outs(%e_p : tensor<32x32xf16>) -> tensor<32x32xf16>

  %s2 = linalg.generic {indexing_maps = [#in2d, #redcol],
                        iterator_types = ["parallel", "reduction"]}
      ins(%p : tensor<32x32xf16>) outs(%e_s2 : tensor<32x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.addf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<32x1xf16>

  %pn = linalg.generic {indexing_maps = [#in2d, #redcol, #in2d],
                        iterator_types = ["parallel", "parallel"]}
      ins(%p, %s2 : tensor<32x32xf16>, tensor<32x1xf16>)
      outs(%e_pn : tensor<32x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.divf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<32x32xf16>

  %o = linalg.matmul ins(%pn, %V : tensor<32x32xf16>, tensor<32x16xf16>)
                     outs(%e_o : tensor<32x16xf16>) -> tensor<32x16xf16>
  return %o : tensor<32x16xf16>
}
