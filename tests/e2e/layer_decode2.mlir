// 单 decoder layer 融合 kernel（decode2, pos=9）
#id2  = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d0, 0)>
#row2 = affine_map<(d0, d1) -> (0, d1)>
#scr2 = affine_map<(d0, d1) -> (0, 0)>
#id3  = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#col3 = affine_map<(d0, d1, d2) -> (d0, d1, 0)>
#row3 = affine_map<(d0, d1, d2) -> (d0, 0, d2)>
#brd3 = affine_map<(d0, d1, d2) -> (0, d1, d2)>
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
func.func @layer_decode2(
    %X: memref<16x896xf16>,
    %gamma_attn: memref<1x896xf16>, %gamma_mlp: memref<1x896xf16>,
    %c_eps: memref<1x1xf16>, %c_scale: memref<1x1xf16>,
    %Wq: memref<14x896x64xf16>, %Wk: memref<2x896x64xf16>, %Wv: memref<2x896x64xf16>,
    %Wo: memref<14x64x896xf16>,
    %bq: memref<14x1x64xf16>, %bk: memref<2x1x64xf16>, %bv: memref<2x1x64xf16>,
    %cosQ: memref<1x16x32xf16>, %sinQ: memref<1x16x32xf16>,
    %cosK: memref<1x1x32xf16>, %sinK: memref<1x1x32xf16>,
    %mask: memref<14x16x16xf16>,
    %cacheK: memref<2x16x64xf16>, %cacheV: memref<2x16x64xf16>,
    %Wg: memref<896x4864xf16>, %Wu: memref<896x4864xf16>, %Wd: memref<4864x896xf16>)
    -> memref<16x896xf16> {
  %xs = memref.alloc() : memref<16x896xf16>
  %sumsq = memref.alloc() : memref<16x1xf16>
  %t = memref.alloc() : memref<16x1xf16>
  %inv = memref.alloc() : memref<16x1xf16>
  %xn1 = memref.alloc() : memref<16x896xf16>
  %xn = memref.alloc() : memref<16x896xf16>
  %Q0 = memref.alloc() : memref<14x16x64xf16>
  %Q = memref.alloc() : memref<14x16x64xf16>
  %QR = memref.alloc() : memref<14x16x64xf16>
  %q1c = memref.alloc() : memref<14x16x32xf16>
  %q2s = memref.alloc() : memref<14x16x32xf16>
  %q2c = memref.alloc() : memref<14x16x32xf16>
  %q1s = memref.alloc() : memref<14x16x32xf16>
  %K0 = memref.alloc() : memref<2x1x64xf16>
  %K = memref.alloc() : memref<2x1x64xf16>
  %V0 = memref.alloc() : memref<2x1x64xf16>
  %k1c = memref.alloc() : memref<2x1x32xf16>
  %k2s = memref.alloc() : memref<2x1x32xf16>
  %k2c = memref.alloc() : memref<2x1x32xf16>
  %k1s = memref.alloc() : memref<2x1x32xf16>
  %S = memref.alloc() : memref<14x16x16xf16>
  %Sm = memref.alloc() : memref<14x16x16xf16>
  %mx = memref.alloc() : memref<14x16x1xf16>
  %D = memref.alloc() : memref<14x16x16xf16>
  %P = memref.alloc() : memref<14x16x16xf16>
  %s = memref.alloc() : memref<14x16x1xf16>
  %Pn = memref.alloc() : memref<14x16x16xf16>
  %O = memref.alloc() : memref<14x16x64xf16>
  %Y0 = memref.alloc() : memref<16x896xf16>
  %YA = memref.alloc() : memref<16x896xf16>
  %mxs = memref.alloc() : memref<16x896xf16>
  %msumsq = memref.alloc() : memref<16x1xf16>
  %mt = memref.alloc() : memref<16x1xf16>
  %minv = memref.alloc() : memref<16x1xf16>
  %mxn1 = memref.alloc() : memref<16x896xf16>
  %mxn = memref.alloc() : memref<16x896xf16>
  %gate = memref.alloc() : memref<16x4864xf16>
  %up = memref.alloc() : memref<16x4864xf16>
  %sg = memref.alloc() : memref<16x4864xf16>
  %prod = memref.alloc() : memref<16x4864xf16>
  %down = memref.alloc() : memref<16x896xf16>
  %Y = memref.alloc() : memref<16x896xf16>
  %kslice1 = memref.subview %cacheK[0, 9, 0] [2, 1, 32] [1, 1, 1] : memref<2x16x64xf16> to memref<2x1x32xf16, strided<[1024, 64, 1], offset: 576>>
  %kslice2 = memref.subview %cacheK[0, 9, 32] [2, 1, 32] [1, 1, 1] : memref<2x16x64xf16> to memref<2x1x32xf16, strided<[1024, 64, 1], offset: 608>>
  %vslice = memref.subview %cacheV[0, 9, 0] [2, 1, 64] [1, 1, 1] : memref<2x16x64xf16> to memref<2x1x64xf16, strided<[1024, 64, 1], offset: 576>>
  %xnrow = memref.subview %xn[0, 0] [1, 896] [1, 1] : memref<16x896xf16> to memref<1x896xf16, strided<[896, 1]>>

  // ---------- Attention RMSNorm ----------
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
  linalg.generic {indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%sumsq, %c_eps : memref<16x1xf16>, memref<1x1xf16>) outs(%t : memref<16x1xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.rsqrt ins(%t : memref<16x1xf16>) outs(%inv : memref<16x1xf16>)
  linalg.generic {indexing_maps = [#id2, #col2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%xs, %inv : memref<16x896xf16>, memref<16x1xf16>) outs(%xn1 : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%xn1, %gamma_attn : memref<16x896xf16>, memref<1x896xf16>) outs(%xn : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }

  // ---------- QKV 投影 + bias ----------
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xn, %Wq : memref<16x896xf16>, memref<14x896x64xf16>) outs(%Q0 : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Q0, %bq : memref<14x16x64xf16>, memref<14x1x64xf16>) outs(%Q : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xnrow, %Wk : memref<1x896xf16, strided<[896, 1]>>, memref<2x896x64xf16>) outs(%K0 : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%K0, %bk : memref<2x1x64xf16>, memref<2x1x64xf16>) outs(%K : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#mm_lhs, #mm_rhs, #mm_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%xnrow, %Wv : memref<1x896xf16, strided<[896, 1]>>, memref<2x896x64xf16>) outs(%V0 : memref<2x1x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%V0, %bv : memref<2x1x64xf16>, memref<2x1x64xf16>) outs(%vslice : memref<2x1x64xf16, strided<[1024, 64, 1], offset: 576>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }

  // ---------- RoPE Q / K ----------
  %Q1 = memref.subview %Q[0, 0, 0] [14, 16, 32] [1, 1, 1] : memref<14x16x64xf16> to memref<14x16x32xf16, strided<[1024, 64, 1]>>
  %Q2 = memref.subview %Q[0, 0, 32] [14, 16, 32] [1, 1, 1] : memref<14x16x64xf16> to memref<14x16x32xf16, strided<[1024, 64, 1], offset: 32>>
  %QR1 = memref.subview %QR[0, 0, 0] [14, 16, 32] [1, 1, 1] : memref<14x16x64xf16> to memref<14x16x32xf16, strided<[1024, 64, 1]>>
  %QR2 = memref.subview %QR[0, 0, 32] [14, 16, 32] [1, 1, 1] : memref<14x16x64xf16> to memref<14x16x32xf16, strided<[1024, 64, 1], offset: 32>>

  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Q1, %cosQ : memref<14x16x32xf16, strided<[1024, 64, 1]>>, memref<1x16x32xf16>) outs(%q1c : memref<14x16x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Q2, %sinQ : memref<14x16x32xf16, strided<[1024, 64, 1], offset: 32>>, memref<1x16x32xf16>) outs(%q2s : memref<14x16x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q1c, %q2s : memref<14x16x32xf16>, memref<14x16x32xf16>) outs(%QR1 : memref<14x16x32xf16, strided<[1024, 64, 1]>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Q2, %cosQ : memref<14x16x32xf16, strided<[1024, 64, 1], offset: 32>>, memref<1x16x32xf16>) outs(%q2c : memref<14x16x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Q1, %sinQ : memref<14x16x32xf16, strided<[1024, 64, 1]>>, memref<1x16x32xf16>) outs(%q1s : memref<14x16x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%q2c, %q1s : memref<14x16x32xf16>, memref<14x16x32xf16>) outs(%QR2 : memref<14x16x32xf16, strided<[1024, 64, 1], offset: 32>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }

  %K1 = memref.subview %K[0, 0, 0] [2, 1, 32] [1, 1, 1] : memref<2x1x64xf16> to memref<2x1x32xf16, strided<[64, 64, 1]>>
  %K2 = memref.subview %K[0, 0, 32] [2, 1, 32] [1, 1, 1] : memref<2x1x64xf16> to memref<2x1x32xf16, strided<[64, 64, 1], offset: 32>>

  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%K1, %cosK : memref<2x1x32xf16, strided<[64, 64, 1]>>, memref<1x1x32xf16>) outs(%k1c : memref<2x1x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%K2, %sinK : memref<2x1x32xf16, strided<[64, 64, 1], offset: 32>>, memref<1x1x32xf16>) outs(%k2s : memref<2x1x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%k1c, %k2s : memref<2x1x32xf16>, memref<2x1x32xf16>) outs(%kslice1 : memref<2x1x32xf16, strided<[1024, 64, 1], offset: 576>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%K2, %cosK : memref<2x1x32xf16, strided<[64, 64, 1], offset: 32>>, memref<1x1x32xf16>) outs(%k2c : memref<2x1x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%K1, %sinK : memref<2x1x32xf16, strided<[64, 64, 1]>>, memref<1x1x32xf16>) outs(%k1s : memref<2x1x32xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%k2c, %k1s : memref<2x1x32xf16>, memref<2x1x32xf16>) outs(%kslice2 : memref<2x1x32xf16, strided<[1024, 64, 1], offset: 608>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }

  // ---------- GQA Attention + o_proj + 残差 ----------
  linalg.generic {indexing_maps = [#qk_lhs, #qk_rhs, #qk_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%QR, %cacheK : memref<14x16x64xf16>, memref<2x16x64xf16>) outs(%S : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%S, %mask : memref<14x16x16xf16>, memref<14x16x16xf16>) outs(%Sm : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #col3], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%Sm : memref<14x16x16xf16>) outs(%mx : memref<14x16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %r = arith.maximumf %in, %acc : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #col3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%Sm, %mx : memref<14x16x16xf16>, memref<14x16x1xf16>) outs(%D : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.subf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.exp ins(%D : memref<14x16x16xf16>) outs(%P : memref<14x16x16xf16>)
  linalg.generic {indexing_maps = [#id3, #col3], iterator_types = ["parallel", "parallel", "reduction"]}
      ins(%P : memref<14x16x16xf16>) outs(%s : memref<14x16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %r = arith.addf %in, %acc : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id3, #col3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%P, %s : memref<14x16x16xf16>, memref<14x16x1xf16>) outs(%Pn : memref<14x16x16xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.divf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#pv_lhs, #pv_rhs, #pv_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%Pn, %cacheV : memref<14x16x16xf16>, memref<2x16x64xf16>) outs(%O : memref<14x16x64xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#sum_lhs, #sum_rhs, #sum_out],
                  iterator_types = ["reduction", "parallel", "parallel", "reduction"]}
      ins(%O, %Wo : memref<14x16x64xf16>, memref<14x64x896xf16>) outs(%Y0 : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  linalg.add ins(%Y0, %X : memref<16x896xf16>, memref<16x896xf16>) outs(%YA : memref<16x896xf16>)

  // ---------- MLP RMSNorm ----------
  linalg.generic {indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%YA, %c_scale : memref<16x896xf16>, memref<1x1xf16>) outs(%mxs : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id2, #col2], iterator_types = ["parallel", "reduction"]}
      ins(%mxs : memref<16x896xf16>) outs(%msumsq : memref<16x1xf16>) {
  ^bb0(%in: f16, %acc: f16):
    %sq = arith.mulf %in, %in : f16
    %r = arith.addf %acc, %sq : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%msumsq, %c_eps : memref<16x1xf16>, memref<1x1xf16>) outs(%mt : memref<16x1xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.rsqrt ins(%mt : memref<16x1xf16>) outs(%minv : memref<16x1xf16>)
  linalg.generic {indexing_maps = [#id2, #col2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%mxs, %minv : memref<16x896xf16>, memref<16x1xf16>) outs(%mxn1 : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }
  linalg.generic {indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}
      ins(%mxn1, %gamma_mlp : memref<16x896xf16>, memref<1x896xf16>) outs(%mxn : memref<16x896xf16>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16
  }

  // ---------- SwiGLU MLP + 残差 ----------
  linalg.matmul ins(%mxn, %Wg : memref<16x896xf16>, memref<896x4864xf16>) outs(%gate : memref<16x4864xf16>)
  linalg.matmul ins(%mxn, %Wu : memref<16x896xf16>, memref<896x4864xf16>) outs(%up : memref<16x4864xf16>)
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
  linalg.mul ins(%sg, %up : memref<16x4864xf16>, memref<16x4864xf16>) outs(%prod : memref<16x4864xf16>)
  linalg.matmul ins(%prod, %Wd : memref<16x4864xf16>, memref<4864x896xf16>) outs(%down : memref<16x896xf16>)
  linalg.add ins(%down, %YA : memref<16x896xf16>, memref<16x896xf16>) outs(%Y : memref<16x896xf16>)
  return %Y : memref<16x896xf16>
}
