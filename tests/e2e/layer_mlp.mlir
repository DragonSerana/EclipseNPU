// 单层 MLP 块（memref 形态）：RMSNorm -> gate/up 投影 -> SILU -> 逐元素乘 -> down 投影 -> 残差。
// Qwen2.5-0.5B SwiGLU：hidden=896, intermediate=4864。
// matmul 的 K（896 / 4864）都整除 16；N=4864 在 M=16 时整块放得进 SRAM 预算。
#id2  = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d0, 0)>
#row2 = affine_map<(d0, d1) -> (0, d1)>
#scr2 = affine_map<(d0, d1) -> (0, 0)>

func.func @layer_mlp(%X: memref<16x896xf16>, %gamma_s: memref<1x896xf16>, %c_eps: memref<1x1xf16>,
                     %c_scale: memref<1x1xf16>,
                     %Wg: memref<896x4864xf16>, %Wu: memref<896x4864xf16>,
                     %Wd: memref<4864x896xf16>) -> memref<16x896xf16> {
  %xs = memref.alloc() : memref<16x896xf16>
  %sumsq = memref.alloc() : memref<16x1xf16>
  %t = memref.alloc() : memref<16x1xf16>
  %inv = memref.alloc() : memref<16x1xf16>
  %xn1 = memref.alloc() : memref<16x896xf16>
  %xn = memref.alloc() : memref<16x896xf16>
  %gate = memref.alloc() : memref<16x4864xf16>
  %up = memref.alloc() : memref<16x4864xf16>
  %sg = memref.alloc() : memref<16x4864xf16>
  %prod = memref.alloc() : memref<16x4864xf16>
  %down = memref.alloc() : memref<16x896xf16>
  %Y = memref.alloc() : memref<16x896xf16>

  // RMSNorm: xs = X * (1/16) 防 sumsq 溢出 fp16，v0.3 VU fp32 后移除
  linalg.generic {indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%X, %c_scale : memref<16x896xf16>, memref<1x1xf16>) outs(%xs : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id2, #col2], iterator_types = ["parallel", "reduction"]}
      ins(%xs : memref<16x896xf16>) outs(%sumsq : memref<16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %sq = arith.mulf %in, %in : f16
    %r = arith.addf %acc, %sq : f16
    linalg.yield %r : f16
  }
  // t = sumsq + 896*eps/256
  linalg.generic {indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%sumsq, %c_eps : memref<16x1xf16>, memref<1x1xf16>) outs(%t : memref<16x1xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  // inv = rsqrt(t)
  linalg.rsqrt ins(%t : memref<16x1xf16>) outs(%inv : memref<16x1xf16>)
  // xn1 = xs * inv
  linalg.generic {indexing_maps = [#id2, #col2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%xs, %inv : memref<16x896xf16>, memref<16x1xf16>) outs(%xn1 : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  // xn = xn1 * (gamma * sqrt(896))   ← gamma_s 已由权重转换乘过 sqrt(896)
  linalg.generic {indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%xn1, %gamma_s : memref<16x896xf16>, memref<1x896xf16>) outs(%xn : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }

  // gate = xn @ Wg，up = xn @ Wu
  linalg.matmul ins(%xn, %Wg : memref<16x896xf16>, memref<896x4864xf16>) outs(%gate : memref<16x4864xf16>)
  linalg.matmul ins(%xn, %Wu : memref<16x896xf16>, memref<896x4864xf16>) outs(%up : memref<16x4864xf16>)

  // sg = SILU(gate) = gate / (1 + exp(-gate))
  linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%gate : memref<16x4864xf16>) outs(%sg : memref<16x4864xf16>) {
  ^bb0(%in: f16, %out: f16):
    %neg = arith.negf %in : f16
    %e = math.exp %neg : f16
    %one = arith.constant 1.0 : f16
    %den = arith.addf %one, %e : f16
    %r = arith.divf %in, %den : f16
    linalg.yield %r : f16
  }
  // prod = SILU(gate) * up
  linalg.mul ins(%sg, %up : memref<16x4864xf16>, memref<16x4864xf16>) outs(%prod : memref<16x4864xf16>)
  // down = prod @ Wd
  linalg.matmul ins(%prod, %Wd : memref<16x4864xf16>, memref<4864x896xf16>) outs(%down : memref<16x896xf16>)
  // Y = down + X（残差）
  linalg.add ins(%down, %X : memref<16x896xf16>, memref<16x896xf16>) outs(%Y : memref<16x896xf16>)
  return %Y : memref<16x896xf16>
}
