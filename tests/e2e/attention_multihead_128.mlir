// 多头 attention（14 个 Q 头 / 2 个 KV 头 = 真 Qwen 的 GQA，seq=128, d=64，scale 折进 Q，causal mask）。
// GQA 的 head 映射写在 rhs 的 affine map 里：K/V 的 batch 下标 = d0 floordiv 7。
// 整条链全部 3D，lowering 逐 batch 展开（每个 head 一个 [128,*] tile，SRAM 只放得下一头）。
#in3d   = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#redcol = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#q      = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#kt     = affine_map<(d0, d1, d2, d3) -> (d0 floordiv 7, d2, d3)>
#v      = affine_map<(d0, d1, d2, d3) -> (d0 floordiv 7, d3, d2)>
#mmout  = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>

func.func @attention_multihead_128(%Q: tensor<14x128x64xf16>,
                                   %K: tensor<2x128x64xf16>,
                                   %V: tensor<2x128x64xf16>,
                                   %Mask: tensor<14x128x128xf16>)
    -> tensor<14x128x64xf16> {
  %e_qk = tensor.empty() : tensor<14x128x128xf16>
  %e_sm = tensor.empty() : tensor<14x128x128xf16>
  %e_m  = tensor.empty() : tensor<14x128x1xf16>
  %e_d  = tensor.empty() : tensor<14x128x128xf16>
  %e_p  = tensor.empty() : tensor<14x128x128xf16>
  %e_s2 = tensor.empty() : tensor<14x128x1xf16>
  %e_pn = tensor.empty() : tensor<14x128x128xf16>
  %e_o  = tensor.empty() : tensor<14x128x64xf16>

  // S = Q @ K^T（K 按 [kv, seq, d] 存，transB + kv = q floordiv 2）
  %qk = linalg.generic {indexing_maps = [#q, #kt, #mmout],
                        iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%Q, %K : tensor<14x128x64xf16>, tensor<2x128x64xf16>)
      outs(%e_qk : tensor<14x128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  } -> tensor<14x128x128xf16>

  // S += mask（causal，上三角 -inf；mask 已按 head 展开）
  %sm = linalg.generic {indexing_maps = [#in3d, #in3d, #in3d],
                        iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%qk, %Mask : tensor<14x128x128xf16>, tensor<14x128x128xf16>)
      outs(%e_sm : tensor<14x128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<14x128x128xf16>

  // m = rowmax(S + mask)
  %m = linalg.generic {indexing_maps = [#in3d, #redcol],
                       iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%sm : tensor<14x128x128xf16>) outs(%e_m : tensor<14x128x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.maximumf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<14x128x1xf16>

  // S -= m（列广播）
  %d = linalg.generic {indexing_maps = [#in3d, #redcol, #in3d],
                       iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%sm, %m : tensor<14x128x128xf16>, tensor<14x128x1xf16>)
      outs(%e_d : tensor<14x128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<14x128x128xf16>

  // P = exp(S)
  %p = linalg.exp ins(%d : tensor<14x128x128xf16>)
                   outs(%e_p : tensor<14x128x128xf16>) -> tensor<14x128x128xf16>

  // s = rowsum(P)
  %s2 = linalg.generic {indexing_maps = [#in3d, #redcol],
                        iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%p : tensor<14x128x128xf16>) outs(%e_s2 : tensor<14x128x1xf16>) {
  ^bb0(%in: f16, %out: f16):
    %r = arith.addf %in, %out : f16
    linalg.yield %r : f16
  } -> tensor<14x128x1xf16>

  // P /= s（列广播）
  %pn = linalg.generic {indexing_maps = [#in3d, #redcol, #in3d],
                        iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%p, %s2 : tensor<14x128x128xf16>, tensor<14x128x1xf16>)
      outs(%e_pn : tensor<14x128x128xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.divf %a, %b : f16
    linalg.yield %r : f16
  } -> tensor<14x128x128xf16>

  // O = P @ V（V 按 [kv, seq, d] 存，kv = q floordiv 2）
  %o = linalg.generic {indexing_maps = [#q, #v, #mmout],
                       iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%pn, %V : tensor<14x128x128xf16>, tensor<2x128x64xf16>)
      outs(%e_o : tensor<14x128x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p2 = arith.mulf %a, %b : f16
    %r = arith.addf %p2, %c : f16
    linalg.yield %r : f16
  } -> tensor<14x128x64xf16>
  return %o : tensor<14x128x64xf16>
}
