// RUN: %eclipse-opt %s --one-shot-bufferize="bufferize-function-boundaries" --convert-linalg-to-eclipse --eclipse-elide-copies --canonicalize --eclipse-allocate=layout=bump --eclipse-to-easm=output-easm=%t.easm
// RUN: cat %t.easm | %FileCheck %s --check-prefix=EASM

// H3.5 单层 attention 用到的三个新 lowering（memref 形态的 kernel）：
//  1) 投影：batched matmul 的 lhs 不带 batch（所有 head 共用同一份 x）
//  2) o_proj：跨 batch 求和的 matmul（Σ_h O_h @ Wo_h），dst 留在 SRAM 里累加
//  3) 写进 KV cache 切片：dst 是 memref.subview（第 pos 行），地址按 subview 链算

#m_lhs = affine_map<(d0, d1, d2, d3) -> (d1, d3)>
#m_rhs = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#m_out = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#s_lhs = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>
#s_rhs = affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>
#s_out = affine_map<(d0, d1, d2, d3) -> (d1, d2)>
#id3   = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

func.func @proj(%x: memref<4x16xf16>, %w: memref<2x16x8xf16>) -> memref<2x4x8xf16> {
  %q = memref.alloc() : memref<2x4x8xf16>
  linalg.generic {indexing_maps = [#m_lhs, #m_rhs, #m_out],
                  iterator_types = ["parallel", "parallel", "parallel", "reduction"]}
      ins(%x, %w : memref<4x16xf16>, memref<2x16x8xf16>) outs(%q : memref<2x4x8xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  return %q : memref<2x4x8xf16>
}

func.func @o_proj(%o: memref<2x4x16xf16>, %wo: memref<2x16x8xf16>) -> memref<4x8xf16> {
  %y = memref.alloc() : memref<4x8xf16>
  linalg.generic {indexing_maps = [#s_lhs, #s_rhs, #s_out],
                  iterator_types = ["reduction", "parallel", "parallel", "reduction"]}
      ins(%o, %wo : memref<2x4x16xf16>, memref<2x16x8xf16>) outs(%y : memref<4x8xf16>) {
  ^bb0(%a: f16, %b: f16, %c: f16):
    %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16
  }
  return %y : memref<4x8xf16>
}

func.func @cache_slice(%src: memref<2x1x8xf16>, %cache: memref<2x4x8xf16>) {
  // 写进 cache 的第 3 行
  %slice = memref.subview %cache[0, 3, 0] [2, 1, 8] [1, 1, 1] : memref<2x4x8xf16> to memref<2x1x8xf16, strided<[32, 8, 1], offset: 24>>
  linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}
      ins(%src, %src : memref<2x1x8xf16>, memref<2x1x8xf16>) outs(%slice : memref<2x1x8xf16, strided<[32, 8, 1], offset: 24>>) {
  ^bb0(%a: f16, %b: f16, %o: f16):
    %r = arith.addf %a, %b : f16
    linalg.yield %r : f16
  }
  return
}

// 投影：2 个 batch 各一条 MATMUL，lhs 地址在 UB 中复用
// EASM: MATMUL {{.*}}lhs=[[L:0x[0-9a-f]+]] {{.*}}M=4 N=8 K=16 acc=0
// EASM: MATMUL {{.*}}lhs=[[L]] {{.*}}M=4 N=8 K=16 acc=0
// o_proj：跨 batch 累加 → 第一条 acc=0、第二条 acc=1 且 dst(L0C) 相同
// EASM: MATMUL {{.*}}dst=[[D:0x[0-9a-f]+]] {{.*}}M=4 N=8 K=16 acc=0
// EASM: MATMUL {{.*}}dst=[[D]] {{.*}}M=4 N=8 K=16 acc=1
// cache 切片：写进第 3 行（0x80005030 = base + 3*8*2），第二个 batch +0x40
// EASM: DMA_STORE {{.*}}ddr=0x80005030 rows=1 rowBytes=16
// EASM: DMA_STORE {{.*}}ddr=0x80005070 rows=1 rowBytes=16
