// 单层 attention 块（memref 形态）：RMSNorm -> QKV 投影 -> RoPE -> GQA attention
// -> 输出投影 -> 残差。decode 第 1 步（pos=8）：K/V 写进 cache 的第 8 行；query 也 pad 到 16（行 0 是真实 token，行 1..15 是零）。
//
// 形状：hidden 896 / 14 Q 头 / 2 KV 头 / head_dim 64；scale 0.125 折进 Wq 的权重。
// RoPE 用「W_swap = W @ P」把 rotate_half 折进投影：q_swap = xn @ (Wq @ P) = rotate_half(q)。
#id2  = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d0, 0)>
#row2 = affine_map<(d0, d1) -> (0, d1)>
#scr2 = affine_map<(d0, d1) -> (0, 0)>
#id3  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#col3 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#mm_lhs = affine_map<(d0, d1, d2, d3) -> (d1, d3)>
#mm_rhs = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#mm_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#qk_lhs = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#qk_rhs = affine_map<(d0, d1, d2, d3) -> (d0 floordiv 7, d2, d3)>
#qk_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#pv_lhs = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#pv_rhs = affine_map<(d0, d1, d2, d3) -> (d0 floordiv 7, d3, d2)>
#pv_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#sum_lhs = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#sum_rhs = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#sum_out = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
func.func @layer_attn_decode1(
    %X: memref<16x896xf16>, %gamma_s: memref<1x896xf16>, %c_eps: memref<1x1xf16>,
    %Wq: memref<14x896x64xf16>, %Wqs: memref<14x896x64xf16>,
    %Wk: memref<2x896x64xf16>, %Wks: memref<2x896x64xf16>, %Wv: memref<2x896x64xf16>,
    %Wo: memref<14x64x896xf16>,
    %cosQ: memref<14x16x64xf16>, %sinQ: memref<14x16x64xf16>,
    %cosK: memref<2x1x64xf16>, %sinK: memref<2x1x64xf16>,
    %mask: memref<14x16x16xf16>,
    %cacheK: memref<2x16x64xf16>, %cacheV: memref<2x16x64xf16>)
    -> memref<16x896xf16> {
  %sumsq = memref.alloc() : memref<16x1xf16>
  %t = memref.alloc() : memref<16x1xf16>
  %inv = memref.alloc() : memref<16x1xf16>
  %xn1 = memref.alloc() : memref<16x896xf16>
  %xn = memref.alloc() : memref<16x896xf16>
  %Q = memref.alloc() : memref<14x16x64xf16>
  %Qs = memref.alloc() : memref<14x16x64xf16>
  %QR = memref.alloc() : memref<14x16x64xf16>
  %qmul = memref.alloc() : memref<14x16x64xf16>
  %qmul2 = memref.alloc() : memref<14x16x64xf16>
  %K = memref.alloc() : memref<2x1x64xf16>
  %Ks = memref.alloc() : memref<2x1x64xf16>
  %kmul = memref.alloc() : memref<2x1x64xf16>
  %kmul2 = memref.alloc() : memref<2x1x64xf16>
  %S = memref.alloc() : memref<14x16x16xf16>
  %Sm = memref.alloc() : memref<14x16x16xf16>
  %mx = memref.alloc() : memref<14x16x1xf16>
  %D = memref.alloc() : memref<14x16x16xf16>
  %P = memref.alloc() : memref<14x16x16xf16>
  %s = memref.alloc() : memref<14x16x1xf16>
  %Pn = memref.alloc() : memref<14x16x16xf16>
  %O = memref.alloc() : memref<14x16x64xf16>
  %Y0 = memref.alloc() : memref<16x896xf16>
  %Y = memref.alloc() : memref<16x896xf16>
  %kslice = memref.subview %cacheK[0, 8, 0] [2, 1, 64] [1, 1, 1] : memref<2x16x64xf16> to memref<2x1x64xf16, strided<[1024, 64, 1], offset: 512>>
  %vslice = memref.subview %cacheV[0, 8, 0] [2, 1, 64] [1, 1, 1] : memref<2x16x64xf16> to memref<2x1x64xf16, strided<[1024, 64, 1], offset: 512>>
  %xnrow = memref.subview %xn[0, 0] [1, 896] [1, 1] : memref<16x896xf16> to memref<1x896xf16, strided<[896, 1]>>

  // RMSNorm: sumsq = Σ x²
  linalg.generic {indexing_maps = [#id2, #col2], iterator_types = ["parallel", "reduction"]}
      ins(%X : memref<16x896xf16>) outs(%sumsq : memref<16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %sq = arith.mulf %in, %in : f16
    %r = arith.addf %acc, %sq : f16
    linalg.yield %r : f16
  }
  // t = sumsq + 896*eps
  linalg.generic {indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%sumsq, %c_eps : memref<16x1xf16>, memref<1x1xf16>) outs(%t : memref<16x1xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  // inv = rsqrt(t)
  linalg.rsqrt ins(%t : memref<16x1xf16>) outs(%inv : memref<16x1xf16>)
  // xn1 = x * inv
  linalg.generic {indexing_maps = [#id2, #col2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%X, %inv : memref<16x896xf16>, memref<16x1xf16>) outs(%xn1 : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  // xn = xn1 * (gamma / sqrt(896))
  linalg.generic {indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%xn1, %gamma_s : memref<16x896xf16>, memref<1x896xf16>) outs(%xn : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  // Q = xn @ Wq（head-major）+ Qs = xn @ Wqs（= rotate_half(Q)）
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xn, %Wq : memref<16x896xf16>, memref<14x896x64xf16>) outs(%Q : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xn, %Wqs : memref<16x896xf16>, memref<14x896x64xf16>) outs(%Qs : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  // K / Ks / V（decode 用 xn 的第 0 行：KV 只写 cache 的第 pos 行）
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xnrow, %Wk : memref<1x896xf16, strided<[896, 1]>>, memref<2x896x64xf16>) outs(%K : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xnrow, %Wks : memref<1x896xf16, strided<[896, 1]>>, memref<2x896x64xf16>) outs(%Ks : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xnrow, %Wv : memref<1x896xf16, strided<[896, 1]>>, memref<2x896x64xf16>) outs(%vslice : memref<2x1x64xf16, strided<[1024, 64, 1], offset: 512>>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  // RoPE Q: QR = Q*cos + Qs*sin
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Q, %cosQ : memref<14x16x64xf16>, memref<14x16x64xf16>) outs(%qmul : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Qs, %sinQ : memref<14x16x64xf16>, memref<14x16x64xf16>) outs(%qmul2 : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%qmul, %qmul2 : memref<14x16x64xf16>, memref<14x16x64xf16>) outs(%QR : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  // RoPE K: 结果直接写进 cacheK（decode 是第 pos 行）
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%K, %cosK : memref<2x1x64xf16>, memref<2x1x64xf16>) outs(%kmul : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Ks, %sinK : memref<2x1x64xf16>, memref<2x1x64xf16>) outs(%kmul2 : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%kmul, %kmul2 : memref<2x1x64xf16>, memref<2x1x64xf16>) outs(%kslice : memref<2x1x64xf16, strided<[1024, 64, 1], offset: 512>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }

  // S = QR @ cacheK^T（GQA: kv = q floordiv 7，transB）
  linalg.generic {indexing_maps = [#qk_lhs, #qk_rhs, #qk_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%QR, %cacheK : memref<14x16x64xf16>, memref<2x16x64xf16>) outs(%S : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  // Sm = S + mask
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%S, %mask : memref<14x16x16xf16>, memref<14x16x16xf16>) outs(%Sm : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  // mx = rowmax(Sm)
  linalg.generic {indexing_maps = [#id3, #col3], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%Sm : memref<14x16x16xf16>) outs(%mx : memref<14x16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %r = arith.maximumf %in, %acc : f16
    linalg.yield %r : f16
  }
  // D = Sm - mx
  linalg.generic {indexing_maps = [#id3, #col3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Sm, %mx : memref<14x16x16xf16>, memref<14x16x1xf16>) outs(%D : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  }
  // P = exp(D)
  linalg.exp ins(%D : memref<14x16x16xf16>) outs(%P : memref<14x16x16xf16>)
  // s = rowsum(P)
  linalg.generic {indexing_maps = [#id3, #col3], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%P : memref<14x16x16xf16>) outs(%s : memref<14x16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %r = arith.addf %in, %acc : f16
    linalg.yield %r : f16
  }
  // Pn = P / s
  linalg.generic {indexing_maps = [#id3, #col3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%P, %s : memref<14x16x16xf16>, memref<14x16x1xf16>) outs(%Pn : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.divf %a, %b : f16
    linalg.yield %r : f16
  }
  // O = Pn @ cacheV（kv = q floordiv 7）
  linalg.generic {indexing_maps = [#pv_lhs, #pv_rhs, #pv_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%Pn, %cacheV : memref<14x16x16xf16>, memref<2x16x64xf16>) outs(%O : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  // Y0 = Σ_h O[h] @ Wo[h]
  linalg.generic {indexing_maps = [#sum_lhs, #sum_rhs, #sum_out],
                  iterator_types = ["reduction", "parallel", "parallel", "reduction"]}
      ins(%O, %Wo : memref<14x16x64xf16>, memref<14x64x896xf16>) outs(%Y0 : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  // Y = Y0 + X（残差）
  linalg.add ins(%Y0, %X : memref<16x896xf16>, memref<16x896xf16>) outs(%Y : memref<16x896xf16>)
  return %Y : memref<16x896xf16>
}
