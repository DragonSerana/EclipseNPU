// 单头 attention（seq=128, head_dim=64, scale=0.125 折进 Q，带 causal mask）。
// 链：QK^T -> +mask -> rowmax -> 减 -> exp -> rowsum -> 除 -> PV，全部是既有 ISA 指令。
#in2d     = affine_map<(d0, d1) -> (d0, d1)>
#redcol   = affine_map<(d0, d1) -> (d0, 0)>
#mm_lhs   = affine_map<(d0, d1, d2) -> (d0, d1)>
#mm_rhs_t = affine_map<(d0, d1, d2) -> (d2, d1)>
#mm_out   = affine_map<(d0, d1, d2) -> (d0, d2)>

func.func @attention_128(%Q: tensor<128x64xf16>, %K: tensor<128x64xf16>,
                         %V: tensor<128x64xf16>, %Mask: tensor<128x128xf16>)
    -> tensor<128x64xf16> {
  %e_qk = tensor.empty() : tensor<128x128xf16>
  %e_sm = tensor.empty() : tensor<128x128xf16>
  %e_m  = tensor.empty() : tensor<128x1xf16>
  %e_d  = tensor.empty() : tensor<128x128xf16>
  %e_p  = tensor.empty() : tensor<128x128xf16>
  %e_s2 = tensor.empty() : tensor<128x1xf16>
  %e_pn = tensor.empty() : tensor<128x128xf16>
  %e_o  = tensor.empty() : tensor<128x64xf16>

  // S = Q @ K^T（K 按 [seq,d] 存，用 MATMUL 的 transB，不物理转置）
  %qk = linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs_t, #mm_out],
                        iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%Q, %K : tensor<128x64xf16>, tensor<128x64xf16>)
      outs(%e_qk : tensor<128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  } -> tensor<128x128xf16>

  // S += mask（causal：上三角 -inf）
  %sm = linalg.add ins(%qk, %Mask : tensor<128x128xf16>, tensor<128x128xf16>)
                    outs(%e_sm : tensor<128x128xf16>) -> tensor<128x128xf16>

  // m = rowmax(S + mask)
  %m = linalg.generic {indexing_maps = [#in2d, #redcol],
                       iterator_types = ["parallel", "reduction"]}
      ins(%sm : tensor<128x128xf16>) outs(%e_m : tensor<128x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.maximumf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<128x1xf16>

  // S -= m（列广播）
  %d = linalg.generic {indexing_maps = [#in2d, #redcol, #in2d],
                       iterator_types = ["parallel", "parallel"]}
      ins(%sm, %m : tensor<128x128xf16>, tensor<128x1xf16>)
      outs(%e_d : tensor<128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<128x128xf16>

  // P = exp(S)
  %p = linalg.exp ins(%d : tensor<128x128xf16>)
                   outs(%e_p : tensor<128x128xf16>) -> tensor<128x128xf16>

  // s = rowsum(P)
  %s2 = linalg.generic {indexing_maps = [#in2d, #redcol],
                        iterator_types = ["parallel", "reduction"]}
      ins(%p : tensor<128x128xf16>) outs(%e_s2 : tensor<128x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.addf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<128x1xf16>

  // P /= s（列广播）
  %pn = linalg.generic {indexing_maps = [#in2d, #redcol, #in2d],
                        iterator_types = ["parallel", "parallel"]}
      ins(%p, %s2 : tensor<128x128xf16>, tensor<128x1xf16>)
      outs(%e_pn : tensor<128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.divf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<128x128xf16>

  // O = P @ V
  %o = linalg.matmul ins(%pn, %V : tensor<128x128xf16>, tensor<128x64xf16>)
                     outs(%e_o : tensor<128x64xf16>) -> tensor<128x64xf16>
  return %o : tensor<128x64xf16>
}
