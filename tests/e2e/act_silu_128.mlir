// ACT SILU：SwiGLU 的 x/(1+exp(-x)) 写成 linalg.generic，lowering 认成 eclipse.act kind=silu。
func.func @act_silu_128(%A: tensor<128x128xf16>) -> tensor<128x128xf16> {
  %init = tensor.empty() : tensor<128x128xf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                                        affine_map<(d0, d1) -> (d0, d1)>],
                       iterator_types = ["parallel", "parallel"]}
      ins(%A : tensor<128x128xf16>) outs(%init : tensor<128x128xf16>) {
  ^bb0(%in: f16, %out: f16):
    %neg = arith.negf %in : f16
    %e = math.exp %neg : f16
    %one = arith.constant 1.0 : f16
    %den = arith.addf %one, %e : f16
    %r = arith.divf %in, %den : f16
    linalg.yield %r : f16
  } -> tensor<128x128xf16>
  return %r : tensor<128x128xf16>
}
