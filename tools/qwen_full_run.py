#!/usr/bin/env python3
"""完整 24 层 Qwen2.5-0.5B 端到端推理与 PyTorch 对拍（embedding + 24 层融合 + final_norm + lm_head + argmax）。

流程：
1. 读取 model/Qwen2.5-0.5B-eclipse/layout.json（统一 DDR 静态布局，weights.bin 一次 --load 常驻 0x41000000）。
2. 用真实 eclipse-opt 分别编译 1 份 layer_prefill / layer_decode / final_lm_head 模板（带显式 eclipse.ddr_addr）。
3. 实例化 24 层（替换权重/KV 槽位、hidden_a <-> hidden_b 乒乓、decode pos 偏移），拼接 embedding DMA 和 final_lm_head，
   产出 prefill.easm / decode_step_{k}.easm，并用 eclipse-run-o3 执行。
4. 与 PyTorch（直接读取原始 HuggingFace BF16 model.safetensors）对比 logits cos/err、top-1/top-5 token 和生成文本，
   同时统计分算子周期报告。

用法:
  # 快速端到端验证（prefill 8 + decode 4）
  python3 tools/qwen_full_run.py --prefill-len 8 --decode-steps 4
  # 阶段 1 完整验收（prefill 128 + decode 16）
  python3 tools/qwen_full_run.py --prefill-len 128 --decode-steps 16 --report docs/notes/cycle-report-qwen-full.md
"""
import argparse
import collections
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_weights as cw  # noqa: E402
import layer_attn_check as la  # noqa: E402
import qwen_layer_parity as qp  # noqa: E402

ROOT = la.ROOT
EOPT = os.path.join(ROOT, "build", "bin", "eclipse-opt")
ERUN_FAST = os.path.join(ROOT, "build", "bin", "eclipse-run-o3")
ERUN = ERUN_FAST if os.path.isfile(ERUN_FAST) else os.path.join(ROOT, "build", "bin", "eclipse-run")
WORK = os.path.join(ROOT, "build", "tests-data", "qwen-full")

IO_BASE = 0x85000000
CMD_START = 0x40000100
CMD_STRIDE = 0x40
CMD_END = 0x41000000
RMS_SCALE = 1.0 / 16.0


def align_up(n, align=4096):
    return (n + align - 1) // align * align


def make_layer_mlir(name, q_seq, cache_seq, arg_addrs, scratch_base, decode_row=False):
    """生成单层融合 MLIR（参数带显式 eclipse.ddr_addr，模块带 eclipse.ddr_scratch_base）。"""
    hidden, heads, kv_heads, head_dim, half_dim, inter = 896, 14, 2, 64, 32, 4864
    k_seq = 1 if decode_row else q_seq
    c_stride_b = cache_seq * head_dim
    k_stride_b = k_seq * head_dim
    q_stride_b = q_seq * head_dim

    def aa(idx):
        return f"{{eclipse.ddr_addr = {arg_addrs[idx]} : i64}}"

    if decode_row:
        k_bias_map = "#id3"
        k_in_x = "%xnrow"
        k_in_x_t = "memref<1x896xf16, strided<[896, 1]>>"
        v_dst = "%vslice"
        v_dst_t = f"memref<2x1x64xf16, strided<[{c_stride_b}, 64, 1]>>"
        k_out1 = "%kslice1"
        k_out2 = "%kslice2"
        k_out1_t = f"memref<2x1x32xf16, strided<[{c_stride_b}, 64, 1]>>"
        k_out2_t = f"memref<2x1x32xf16, strided<[{c_stride_b}, 64, 1], offset: 32>>"
        extra_views = f"""  %kslice1 = memref.subview %cacheK[0, 0, 0] [2, 1, 32] [1, 1, 1] : memref<2x{cache_seq}x64xf16> to {k_out1_t}
  %kslice2 = memref.subview %cacheK[0, 0, 32] [2, 1, 32] [1, 1, 1] : memref<2x{cache_seq}x64xf16> to {k_out2_t}
  %vslice = memref.subview %cacheV[0, 0, 0] [2, 1, 64] [1, 1, 1] : memref<2x{cache_seq}x64xf16> to {v_dst_t}
  %xnrow = memref.subview %xn[0, 0] [1, 896] [1, 1] : memref<{q_seq}x896xf16> to {k_in_x_t}"""
    else:
        k_bias_map = "#row3"
        k_in_x = "%xn"
        k_in_x_t = f"memref<{q_seq}x896xf16>"
        v_dst = f"%vslice"
        v_dst_t = f"memref<2x{q_seq}x64xf16, strided<[{c_stride_b}, 64, 1]>>"
        k_out1 = "%kslice1"
        k_out2 = "%kslice2"
        k_out1_t = f"memref<2x{q_seq}x32xf16, strided<[{c_stride_b}, 64, 1]>>"
        k_out2_t = f"memref<2x{q_seq}x32xf16, strided<[{c_stride_b}, 64, 1], offset: 32>>"
        extra_views = f"""  %kslice1 = memref.subview %cacheK[0, 0, 0] [2, {q_seq}, 32] [1, 1, 1] : memref<2x{cache_seq}x64xf16> to {k_out1_t}
  %kslice2 = memref.subview %cacheK[0, 0, 32] [2, {q_seq}, 32] [1, 1, 1] : memref<2x{cache_seq}x64xf16> to {k_out2_t}
  %vslice = memref.subview %cacheV[0, 0, 0] [2, {q_seq}, 64] [1, 1, 1] : memref<2x{cache_seq}x64xf16> to {v_dst_t}"""

    return f"""#id2  = affine_map<(d0, d1) -> (d0, d1)>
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
module attributes {{eclipse.ddr_scratch_base = {scratch_base} : i64}} {{
func.func @{name}(
    %X: memref<{q_seq}x896xf16> {aa(0)},
    %Y: memref<{q_seq}x896xf16> {aa(1)},
    %gamma_attn: memref<1x896xf16> {aa(2)}, %gamma_mlp: memref<1x896xf16> {aa(3)},
    %c_eps: memref<1x1xf16> {aa(4)}, %c_scale: memref<1x1xf16> {aa(5)},
    %Wq: memref<14x896x64xf16> {aa(6)}, %Wk: memref<2x896x64xf16> {aa(7)}, %Wv: memref<2x896x64xf16> {aa(8)},
    %Wo: memref<14x64x896xf16> {aa(9)},
    %bq: memref<14x1x64xf16> {aa(10)}, %bk: memref<2x1x64xf16> {aa(11)}, %bv: memref<2x1x64xf16> {aa(12)},
    %cosQ: memref<1x{q_seq}x32xf16> {aa(13)}, %sinQ: memref<1x{q_seq}x32xf16> {aa(14)},
    %cosK: memref<1x{k_seq}x32xf16> {aa(15)}, %sinK: memref<1x{k_seq}x32xf16> {aa(16)},
    %mask: memref<14x{q_seq}x{cache_seq}xf16> {aa(17)},
    %cacheK: memref<2x{cache_seq}x64xf16> {aa(18)}, %cacheV: memref<2x{cache_seq}x64xf16> {aa(19)},
    %Wg: memref<896x4864xf16> {aa(20)}, %Wu: memref<896x4864xf16> {aa(21)}, %Wd: memref<4864x896xf16> {aa(22)}) {{
  %xs = memref.alloc() : memref<{q_seq}x896xf16>
  %sumsq = memref.alloc() : memref<{q_seq}x1xf16>
  %t = memref.alloc() : memref<{q_seq}x1xf16>
  %inv = memref.alloc() : memref<{q_seq}x1xf16>
  %xn1 = memref.alloc() : memref<{q_seq}x896xf16>
  %xn = memref.alloc() : memref<{q_seq}x896xf16>
  %Q0 = memref.alloc() : memref<14x{q_seq}x64xf16>
  %Q = memref.alloc() : memref<14x{q_seq}x64xf16>
  %QR = memref.alloc() : memref<14x{q_seq}x64xf16>
  %q1c = memref.alloc() : memref<14x{q_seq}x32xf16>
  %q2s = memref.alloc() : memref<14x{q_seq}x32xf16>
  %q2c = memref.alloc() : memref<14x{q_seq}x32xf16>
  %q1s = memref.alloc() : memref<14x{q_seq}x32xf16>
  %K0 = memref.alloc() : memref<2x{k_seq}x64xf16>
  %K = memref.alloc() : memref<2x{k_seq}x64xf16>
  %V0 = memref.alloc() : memref<2x{k_seq}x64xf16>
  %k1c = memref.alloc() : memref<2x{k_seq}x32xf16>
  %k2s = memref.alloc() : memref<2x{k_seq}x32xf16>
  %k2c = memref.alloc() : memref<2x{k_seq}x32xf16>
  %k1s = memref.alloc() : memref<2x{k_seq}x32xf16>
  %S = memref.alloc() : memref<14x{q_seq}x{cache_seq}xf16>
  %Sm = memref.alloc() : memref<14x{q_seq}x{cache_seq}xf16>
  %mx = memref.alloc() : memref<14x{q_seq}x1xf16>
  %D = memref.alloc() : memref<14x{q_seq}x{cache_seq}xf16>
  %P = memref.alloc() : memref<14x{q_seq}x{cache_seq}xf16>
  %s = memref.alloc() : memref<14x{q_seq}x1xf16>
  %Pn = memref.alloc() : memref<14x{q_seq}x{cache_seq}xf16>
  %O = memref.alloc() : memref<14x{q_seq}x64xf16>
  %Y0 = memref.alloc() : memref<{q_seq}x896xf16>
  %YA = memref.alloc() : memref<{q_seq}x896xf16>
  %mxs = memref.alloc() : memref<{q_seq}x896xf16>
  %msumsq = memref.alloc() : memref<{q_seq}x1xf16>
  %mt = memref.alloc() : memref<{q_seq}x1xf16>
  %minv = memref.alloc() : memref<{q_seq}x1xf16>
  %mxn1 = memref.alloc() : memref<{q_seq}x896xf16>
  %mxn = memref.alloc() : memref<{q_seq}x896xf16>
  %gate = memref.alloc() : memref<{q_seq}x4864xf16>
  %up = memref.alloc() : memref<{q_seq}x4864xf16>
  %sg = memref.alloc() : memref<{q_seq}x4864xf16>
  %prod = memref.alloc() : memref<{q_seq}x4864xf16>
  %down = memref.alloc() : memref<{q_seq}x896xf16>
{extra_views}

  // Attention RMSNorm
  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%X, %c_scale : memref<{q_seq}x896xf16>, memref<1x1xf16>) outs(%xs : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #col2], iterator_types = ["parallel", "reduction"]}}
      ins(%xs : memref<{q_seq}x896xf16>) outs(%sumsq : memref<{q_seq}x1xf16>) {{
  ^bb0(%in: f16, %acc: f16): %sq = arith.mulf %in, %in : f16
    %r = arith.addf %acc, %sq : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%sumsq, %c_eps : memref<{q_seq}x1xf16>, memref<1x1xf16>) outs(%t : memref<{q_seq}x1xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.rsqrt ins(%t : memref<{q_seq}x1xf16>) outs(%inv : memref<{q_seq}x1xf16>)
  linalg.generic {{indexing_maps = [#id2, #col2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%xs, %inv : memref<{q_seq}x896xf16>, memref<{q_seq}x1xf16>) outs(%xn1 : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%xn1, %gamma_attn : memref<{q_seq}x896xf16>, memref<1x896xf16>) outs(%xn : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}

  // QKV + bias
  linalg.generic {{indexing_maps = [#mm_lhs, #mm_rhs, #mm_out], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
      ins(%xn, %Wq : memref<{q_seq}x896xf16>, memref<14x896x64xf16>) outs(%Q0 : memref<14x{q_seq}x64xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #row3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%Q0, %bq : memref<14x{q_seq}x64xf16>, memref<14x1x64xf16>) outs(%Q : memref<14x{q_seq}x64xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#mm_lhs, #mm_rhs, #mm_out], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
      ins({k_in_x}, %Wk : {k_in_x_t}, memref<2x896x64xf16>) outs(%K0 : memref<2x{k_seq}x64xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, {k_bias_map}, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%K0, %bk : memref<2x{k_seq}x64xf16>, memref<2x1x64xf16>) outs(%K : memref<2x{k_seq}x64xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#mm_lhs, #mm_rhs, #mm_out], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
      ins({k_in_x}, %Wv : {k_in_x_t}, memref<2x896x64xf16>) outs(%V0 : memref<2x{k_seq}x64xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, {k_bias_map}, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%V0, %bv : memref<2x{k_seq}x64xf16>, memref<2x1x64xf16>) outs({v_dst} : {v_dst_t}) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}

  // RoPE Q
  %Q1 = memref.subview %Q[0, 0, 0] [14, {q_seq}, 32] [1, 1, 1] : memref<14x{q_seq}x64xf16> to memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1]>>
  %Q2 = memref.subview %Q[0, 0, 32] [14, {q_seq}, 32] [1, 1, 1] : memref<14x{q_seq}x64xf16> to memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1], offset: 32>>
  %QR1 = memref.subview %QR[0, 0, 0] [14, {q_seq}, 32] [1, 1, 1] : memref<14x{q_seq}x64xf16> to memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1]>>
  %QR2 = memref.subview %QR[0, 0, 32] [14, {q_seq}, 32] [1, 1, 1] : memref<14x{q_seq}x64xf16> to memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1], offset: 32>>
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%Q1, %cosQ : memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1]>>, memref<1x{q_seq}x32xf16>) outs(%q1c : memref<14x{q_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%Q2, %sinQ : memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1], offset: 32>>, memref<1x{q_seq}x32xf16>) outs(%q2s : memref<14x{q_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%q1c, %q2s : memref<14x{q_seq}x32xf16>, memref<14x{q_seq}x32xf16>) outs(%QR1 : memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1]>>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.subf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%Q2, %cosQ : memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1], offset: 32>>, memref<1x{q_seq}x32xf16>) outs(%q2c : memref<14x{q_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%Q1, %sinQ : memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1]>>, memref<1x{q_seq}x32xf16>) outs(%q1s : memref<14x{q_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%q2c, %q1s : memref<14x{q_seq}x32xf16>, memref<14x{q_seq}x32xf16>) outs(%QR2 : memref<14x{q_seq}x32xf16, strided<[{q_stride_b}, 64, 1], offset: 32>>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}

  // RoPE K -> cacheK
  %K1 = memref.subview %K[0, 0, 0] [2, {k_seq}, 32] [1, 1, 1] : memref<2x{k_seq}x64xf16> to memref<2x{k_seq}x32xf16, strided<[{k_stride_b}, 64, 1]>>
  %K2 = memref.subview %K[0, 0, 32] [2, {k_seq}, 32] [1, 1, 1] : memref<2x{k_seq}x64xf16> to memref<2x{k_seq}x32xf16, strided<[{k_stride_b}, 64, 1], offset: 32>>
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%K1, %cosK : memref<2x{k_seq}x32xf16, strided<[{k_stride_b}, 64, 1]>>, memref<1x{k_seq}x32xf16>) outs(%k1c : memref<2x{k_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%K2, %sinK : memref<2x{k_seq}x32xf16, strided<[{k_stride_b}, 64, 1], offset: 32>>, memref<1x{k_seq}x32xf16>) outs(%k2s : memref<2x{k_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%k1c, %k2s : memref<2x{k_seq}x32xf16>, memref<2x{k_seq}x32xf16>) outs({k_out1} : {k_out1_t}) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.subf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%K2, %cosK : memref<2x{k_seq}x32xf16, strided<[{k_stride_b}, 64, 1], offset: 32>>, memref<1x{k_seq}x32xf16>) outs(%k2c : memref<2x{k_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #brd3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%K1, %sinK : memref<2x{k_seq}x32xf16, strided<[{k_stride_b}, 64, 1]>>, memref<1x{k_seq}x32xf16>) outs(%k1s : memref<2x{k_seq}x32xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%k2c, %k1s : memref<2x{k_seq}x32xf16>, memref<2x{k_seq}x32xf16>) outs({k_out2} : {k_out2_t}) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}

  // GQA Attention + o_proj + residual
  linalg.generic {{indexing_maps = [#qk_lhs, #qk_rhs, #qk_out], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
      ins(%QR, %cacheK : memref<14x{q_seq}x64xf16>, memref<2x{cache_seq}x64xf16>) outs(%S : memref<14x{q_seq}x{cache_seq}xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%S, %mask : memref<14x{q_seq}x{cache_seq}xf16>, memref<14x{q_seq}x{cache_seq}xf16>) outs(%Sm : memref<14x{q_seq}x{cache_seq}xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #col3], iterator_types = ["parallel", "parallel", "reduction"]}}
      ins(%Sm : memref<14x{q_seq}x{cache_seq}xf16>) outs(%mx : memref<14x{q_seq}x1xf16>) {{
  ^bb0(%in: f16, %acc: f16): %r = arith.maximumf %in, %acc : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #col3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%Sm, %mx : memref<14x{q_seq}x{cache_seq}xf16>, memref<14x{q_seq}x1xf16>) outs(%D : memref<14x{q_seq}x{cache_seq}xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.subf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.exp ins(%D : memref<14x{q_seq}x{cache_seq}xf16>) outs(%P : memref<14x{q_seq}x{cache_seq}xf16>)
  linalg.generic {{indexing_maps = [#id3, #col3], iterator_types = ["parallel", "parallel", "reduction"]}}
      ins(%P : memref<14x{q_seq}x{cache_seq}xf16>) outs(%s : memref<14x{q_seq}x1xf16>) {{
  ^bb0(%in: f16, %acc: f16): %r = arith.addf %in, %acc : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id3, #col3, #id3], iterator_types = ["parallel", "parallel", "parallel"]}}
      ins(%P, %s : memref<14x{q_seq}x{cache_seq}xf16>, memref<14x{q_seq}x1xf16>) outs(%Pn : memref<14x{q_seq}x{cache_seq}xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.divf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#pv_lhs, #pv_rhs, #pv_out], iterator_types = ["parallel", "parallel", "parallel", "reduction"]}}
      ins(%Pn, %cacheV : memref<14x{q_seq}x{cache_seq}xf16>, memref<2x{cache_seq}x64xf16>) outs(%O : memref<14x{q_seq}x64xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#sum_lhs, #sum_rhs, #sum_out], iterator_types = ["reduction", "parallel", "parallel", "reduction"]}}
      ins(%O, %Wo : memref<14x{q_seq}x64xf16>, memref<14x64x896xf16>) outs(%Y0 : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.add ins(%Y0, %X : memref<{q_seq}x896xf16>, memref<{q_seq}x896xf16>) outs(%YA : memref<{q_seq}x896xf16>)

  // MLP RMSNorm
  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%YA, %c_scale : memref<{q_seq}x896xf16>, memref<1x1xf16>) outs(%mxs : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #col2], iterator_types = ["parallel", "reduction"]}}
      ins(%mxs : memref<{q_seq}x896xf16>) outs(%msumsq : memref<{q_seq}x1xf16>) {{
  ^bb0(%in: f16, %acc: f16): %sq = arith.mulf %in, %in : f16
    %r = arith.addf %acc, %sq : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%msumsq, %c_eps : memref<{q_seq}x1xf16>, memref<1x1xf16>) outs(%mt : memref<{q_seq}x1xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.rsqrt ins(%mt : memref<{q_seq}x1xf16>) outs(%minv : memref<{q_seq}x1xf16>)
  linalg.generic {{indexing_maps = [#id2, #col2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%mxs, %minv : memref<{q_seq}x896xf16>, memref<{q_seq}x1xf16>) outs(%mxn1 : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%mxn1, %gamma_mlp : memref<{q_seq}x896xf16>, memref<1x896xf16>) outs(%mxn : memref<{q_seq}x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}

  // SwiGLU MLP + residual -> %Y
  linalg.matmul ins(%mxn, %Wg : memref<{q_seq}x896xf16>, memref<896x4864xf16>) outs(%gate : memref<{q_seq}x4864xf16>)
  linalg.matmul ins(%mxn, %Wu : memref<{q_seq}x896xf16>, memref<896x4864xf16>) outs(%up : memref<{q_seq}x4864xf16>)
  linalg.generic {{indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%gate : memref<{q_seq}x4864xf16>) outs(%sg : memref<{q_seq}x4864xf16>) {{
  ^bb0(%in: f16, %out: f16):
    %neg = arith.negf %in : f16
    %e = math.exp %neg : f16
    %one = arith.constant 1.0 : f16
    %den = arith.addf %one, %e : f16
    %r = arith.divf %in, %den : f16
    linalg.yield %r : f16 }}
  linalg.mul ins(%sg, %up : memref<{q_seq}x4864xf16>, memref<{q_seq}x4864xf16>) outs(%prod : memref<{q_seq}x4864xf16>)
  linalg.matmul ins(%prod, %Wd : memref<{q_seq}x4864xf16>, memref<4864x896xf16>) outs(%down : memref<{q_seq}x896xf16>)
  linalg.add ins(%down, %YA : memref<{q_seq}x896xf16>, memref<{q_seq}x896xf16>) outs(%Y : memref<{q_seq}x896xf16>)
  return
}}
}}
"""


def make_head_mlir(arg_addrs, scratch_base):
    """final RMSNorm（单行 [1,896]）+ lm_head（transB=1 复用 embed_tokens）+ ARGMAX。"""
    def aa(idx):
        return f"{{eclipse.ddr_addr = {arg_addrs[idx]} : i64}}"

    return f"""#id2  = affine_map<(d0, d1) -> (d0, d1)>
#col2 = affine_map<(d0, d1) -> (d0, 0)>
#row2 = affine_map<(d0, d1) -> (0, d1)>
#scr2 = affine_map<(d0, d1) -> (0, 0)>
#mm_tb_rhs = affine_map<(d0, d1, d2) -> (d2, d1)>
#mm_tb_lhs = affine_map<(d0, d1, d2) -> (d0, d1)>
#mm_tb_out = affine_map<(d0, d1, d2) -> (d0, d2)>
module attributes {{eclipse.ddr_scratch_base = {scratch_base} : i64}} {{
func.func @final_head(
    %X: memref<1x896xf16> {aa(0)},
    %gamma: memref<1x896xf16> {aa(1)},
    %c_eps: memref<1x1xf16> {aa(2)},
    %c_scale: memref<1x1xf16> {aa(3)},
    %Wlm: memref<151936x896xf16> {aa(4)},
    %logits: memref<1x151936xf16> {aa(5)},
    %val: memref<1x1xf16> {aa(6)},
    %idx: memref<1x1xi32> {aa(7)}) {{
  %xs = memref.alloc() : memref<1x896xf16>
  %sumsq = memref.alloc() : memref<1x1xf16>
  %t = memref.alloc() : memref<1x1xf16>
  %inv = memref.alloc() : memref<1x1xf16>
  %xn1 = memref.alloc() : memref<1x896xf16>
  %xn = memref.alloc() : memref<1x896xf16>

  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%X, %c_scale : memref<1x896xf16>, memref<1x1xf16>) outs(%xs : memref<1x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #col2], iterator_types = ["parallel", "reduction"]}}
      ins(%xs : memref<1x896xf16>) outs(%sumsq : memref<1x1xf16>) {{
  ^bb0(%in: f16, %acc: f16): %sq = arith.mulf %in, %in : f16
    %r = arith.addf %acc, %sq : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%sumsq, %c_eps : memref<1x1xf16>, memref<1x1xf16>) outs(%t : memref<1x1xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.addf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.rsqrt ins(%t : memref<1x1xf16>) outs(%inv : memref<1x1xf16>)
  linalg.generic {{indexing_maps = [#id2, #scr2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%xs, %inv : memref<1x896xf16>, memref<1x1xf16>) outs(%xn1 : memref<1x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #row2, #id2], iterator_types = ["parallel", "parallel"]}}
      ins(%xn1, %gamma : memref<1x896xf16>, memref<1x896xf16>) outs(%xn : memref<1x896xf16>) {{
  ^bb0(%a: f16, %b: f16, %o: f16): %r = arith.mulf %a, %b : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#mm_tb_lhs, #mm_tb_rhs, #mm_tb_out],
                  iterator_types = ["parallel", "parallel", "reduction"]}}
      ins(%xn, %Wlm : memref<1x896xf16>, memref<151936x896xf16>) outs(%logits : memref<1x151936xf16>) {{
  ^bb0(%a: f16, %b: f16, %c: f16): %p = arith.mulf %a, %b : f16
    %r = arith.addf %p, %c : f16
    linalg.yield %r : f16 }}
  linalg.generic {{indexing_maps = [#id2, #col2, #col2], iterator_types = ["parallel", "reduction"]}}
      ins(%logits : memref<1x151936xf16>) outs(%val, %idx : memref<1x1xf16>, memref<1x1xi32>) {{
  ^bb0(%in: f16, %bv: f16, %bi: i32):
    %ci = linalg.index 1 : index
    %i32 = arith.index_cast %ci : index to i32
    %gt = arith.cmpf ogt, %in, %bv : f16
    %nv = arith.select %gt, %in, %bv : f16
    %ni = arith.select %gt, %i32, %bi : i32
    linalg.yield %nv, %ni : f16, i32 }}
  return
}}
}}
"""


def compile_mlir(mlir_text, mlir_path, easm_path):
    with open(mlir_path, "w", encoding="utf-8") as f:
        f.write(mlir_text)
    cmd = [
        EOPT, mlir_path,
        "--one-shot-bufferize=bufferize-function-boundaries",
        "--convert-linalg-to-eclipse",
        "--eclipse-elide-copies",
        "--canonicalize",
        "--eclipse-allocate=layout=bump",
        f"--eclipse-to-easm=output-easm={easm_path}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"compile failed ({mlir_path}):\n{r.stderr}")
    with open(easm_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_line(line):
    parts = line.split()
    op = parts[0]
    fields = {}
    for t in parts[1:]:
        if "=" in t:
            k, v = t.split("=", 1)
            fields[k] = v
    return op, fields


def format_line(op, fields):
    toks = [f"{op:<15}"]
    for k, v in fields.items():
        toks.append(f"{k}={v}")
    return " ".join(toks)


def build_layer_remap(layout, layer_idx, x_addr, y_addr):
    """返回 (addr_map, range_map) 把 layer 0 模板地址映射到 layer_idx 与乒乓 x/y。"""
    w = layout["weights"]
    kv = layout["kv_cache"]
    act = layout["activations"]
    ranges = []
    # (old_base, size, new_base)
    ranges.append((act["hidden_a"]["addr"], act["hidden_a"]["nbytes"], x_addr))
    ranges.append((act["hidden_b"]["addr"], act["hidden_b"]["nbytes"], y_addr))
    for suffix in (
        "attn_norm.gamma_s", "mlp_norm.gamma_s",
        "attn.Wq", "attn.Wk", "attn.Wv", "attn.Wo",
        "attn.bq", "attn.bk", "attn.bv",
        "mlp.Wg", "mlp.Wu", "mlp.Wd",
    ):
        old = w[f"layers.0.{suffix}"]
        new = w[f"layers.{layer_idx}.{suffix}"]
        ranges.append((old["addr"], old["nbytes"], new["addr"]))
    for suffix in ("cacheK", "cacheV"):
        old = kv[f"layers.0.{suffix}"]
        new = kv[f"layers.{layer_idx}.{suffix}"]
        ranges.append((old["addr"], old["nbytes"], new["addr"]))
    return ranges


def remap_ddr_addr(addr, ranges):
    for base, size, new_base in ranges:
        if base <= addr < base + size:
            return new_base + (addr - base)
    return addr


def emit_embed_lines(embed_base, dst_base, token_ids, desc_gen):
    lines = []
    sram = 0x10000000
    for i, tid in enumerate(token_ids):
        src = embed_base + tid * 896 * 2
        dst = dst_base + i * 896 * 2
        lines.append(f"DMA_LOAD        desc=0x{desc_gen():x} sram=0x{sram:x} ddr=0x{src:x} rows=1 cols=896 srcStride=1792 dstStride=1792")
        lines.append("SYNC")
        lines.append(f"DMA_STORE       desc=0x{desc_gen():x} sram=0x{sram:x} ddr=0x{dst:x} rows=1 cols=896 srcStride=1792 dstStride=1792")
        lines.append("SYNC")
    return lines


def relocate_lines(template_lines, ranges, desc_gen, kv_write_add=None, hidden_in_shift=None):
    """重写一条模板指令流里的 desc= 与 ddr= 地址。"""
    out = []
    for line in template_lines:
        op, fields = parse_line(line)
        if op == "SYNC":
            out.append("SYNC")
            continue
        fields["desc"] = f"0x{desc_gen():x}"
        if op in ("DMA_LOAD", "DMA_STORE"):
            ddr = int(fields["ddr"], 16)
            if op == "DMA_STORE" and kv_write_add:
                for base, size, delta in kv_write_add:
                    if base <= ddr < base + size:
                        ddr += delta
                        break
            if op == "DMA_LOAD" and hidden_in_shift:
                base, size, delta = hidden_in_shift
                if base <= ddr < base + size:
                    ddr += delta
            ddr = remap_ddr_addr(ddr, ranges)
            fields["ddr"] = f"0x{ddr:x}"
        out.append(format_line(op, fields))
    return out


def torch_full_prefill(hf, cfg, token_ids):
    """PyTorch fp32 全 24 层参考，返回 logits [len, vocab] 与每层 KV cache（list of (K,V)）。"""
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    seq = len(token_ids)
    embed = torch.tensor(hf.read_fp32("model.embed_tokens.weight"))
    x = embed[token_ids]  # [seq, hidden]
    pos = np.arange(seq)
    m = la.causal_mask(seq, seq, seq, seq, pos, pos)
    mask = np.broadcast_to(m, (heads, seq, seq)).copy()
    caches = []
    for i in range(cfg["num_hidden_layers"]):
        ck0 = torch.zeros(kv_heads, seq, head_dim)
        cv0 = torch.zeros(kv_heads, seq, head_dim)
        _, x, ck, cv = qp.torch_qwen_layer_step(hf, i, cfg, x.numpy(), pos, pos, mask, ck0, cv0)
        caches.append((ck, cv))
    g_final = torch.tensor(hf.read_fp32("model.norm.weight"))
    xf = qp.torch_rmsnorm(x, g_final, cfg["rms_norm_eps"])
    logits = F.linear(xf, embed)
    return logits, caches


def torch_full_decode_step(hf, cfg, token_id, pos, caches):
    heads = cfg["num_attention_heads"]
    embed = torch.tensor(hf.read_fp32("model.embed_tokens.weight"))
    x = embed[[token_id]]  # [1, hidden]
    total = pos + 1
    m = np.zeros((heads, 1, total), dtype=np.float32)
    new_caches = []
    for i in range(cfg["num_hidden_layers"]):
        ck_old, cv_old = caches[i]
        ck_pad = torch.cat([ck_old, torch.zeros_like(ck_old[:, :1, :])], dim=1)
        cv_pad = torch.cat([cv_old, torch.zeros_like(cv_old[:, :1, :])], dim=1)
        _, x, ck, cv = qp.torch_qwen_layer_step(
            hf, i, cfg, x.numpy(), [pos], [pos], m, ck_pad, cv_pad, decode_pos=pos
        )
        new_caches.append((ck, cv))
    g_final = torch.tensor(hf.read_fp32("model.norm.weight"))
    xf = qp.torch_rmsnorm(x, g_final, cfg["rms_norm_eps"])
    logits = F.linear(xf, embed)
    return logits[0], new_caches


def parse_cycle_breakdown(easm_path):
    """按引擎统计指令数与估算周期（使用 runtime/include/eclipse_isa.h v0.2 口径）。"""
    dma_b = 32
    dma_ov = 16
    mac_pc = 256
    elem_pc = 128
    sfu_pc = 32
    act_ov = 8
    reduce_tree = 7
    argmax_pc = 64

    cnt = collections.Counter()
    cyc = collections.Counter()
    with open(easm_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            op, fds = parse_line(line)
            cnt[op] += 1
            if op in ("DMA_LOAD", "DMA_STORE"):
                b = int(fds["rows"]) * int(fds["cols"]) * 2
                cyc[op] += dma_ov + (b + dma_b - 1) // dma_b
            elif op == "MATMUL":
                macs = int(fds["M"]) * int(fds["N"]) * int(fds["K"])
                cyc[op] += (macs + mac_pc - 1) // mac_pc
            elif op.startswith("ELEMENTWISE_"):
                n = int(fds["rows"]) * int(fds["cols"])
                cyc[op] += (n + elem_pc - 1) // elem_pc
            elif op == "ACT":
                n = int(fds["n"])
                kind = int(fds["kind"])
                pc = elem_pc if kind == 0 else sfu_pc
                cyc[op] += act_ov + (n + pc - 1) // pc
            elif op == "REDUCE":
                rows, cols, kind = int(fds["rows"]), int(fds["cols"]), int(fds["kind"])
                pc = argmax_pc if kind == 3 else elem_pc
                cyc[op] += rows * (reduce_tree + (cols + pc - 1) // pc)
    return cnt, cyc


def decode_token_text(vocab_rev, tid):
    s = vocab_rev.get(int(tid), f"<{tid}>")
    return s.replace("Ġ", " ").replace("Ċ", "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model/Qwen2.5-0.5B")
    ap.add_argument("--weights-dir", default="model/Qwen2.5-0.5B-eclipse")
    ap.add_argument("--prefill-len", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(args.weights_dir, "layout.json"), "r", encoding="utf-8") as f:
        layout = json.load(f)
    with open(os.path.join(args.weights_dir, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    cfg = manifest["config"]
    max_seq = int(layout["max_seq"])
    prefill_pad = min(align_up(args.prefill_len, 16), align_up(args.chunk_size, 16))
    num_chunks = (args.prefill_len + prefill_pad - 1) // prefill_pad
    assert args.prefill_len + args.decode_steps <= max_seq, "超出 layout.json max_seq"

    w = layout["weights"]
    kv = layout["kv_cache"]
    act = layout["activations"]
    weights_bin = os.path.join(args.weights_dir, layout["weights_file"])

    # 准备小常量与 IO 缓冲地址（位于 IO_BASE）
    c_eps_path = os.path.join(WORK, "c_eps_s.raw")
    c_scale_path = os.path.join(WORK, "c_scale.raw")
    la.f16(np.array([[cfg["hidden_size"] * cfg["rms_norm_eps"] * RMS_SCALE * RMS_SCALE]], dtype=np.float32)).tofile(c_eps_path)
    la.f16(np.array([[RMS_SCALE]], dtype=np.float32)).tofile(c_scale_path)

    io_cur = IO_BASE
    def alloc_io(nbytes):
        nonlocal io_cur
        addr = io_cur
        io_cur += max(4096, align_up(nbytes, 4096))
        return addr

    p_cosQ = alloc_io(prefill_pad * 32 * 2)
    p_sinQ = alloc_io(prefill_pad * 32 * 2)
    p_cosK = alloc_io(prefill_pad * 32 * 2)
    p_sinK = alloc_io(prefill_pad * 32 * 2)
    p_mask = alloc_io(14 * prefill_pad * max_seq * 2)

    d_cosQ = alloc_io(16 * 32 * 2)
    d_sinQ = alloc_io(16 * 32 * 2)
    d_cosK = alloc_io(1 * 32 * 2)
    d_sinK = alloc_io(1 * 32 * 2)
    d_mask = alloc_io(14 * 16 * max_seq * 2)

    def layer_args(cosQ, sinQ, cosK, sinK, mask):
        return [
            act["hidden_a"]["addr"], act["hidden_b"]["addr"],
            w["layers.0.attn_norm.gamma_s"]["addr"], w["layers.0.mlp_norm.gamma_s"]["addr"],
            act["c_eps"]["addr"], act["c_scale"]["addr"],
            w["layers.0.attn.Wq"]["addr"], w["layers.0.attn.Wk"]["addr"], w["layers.0.attn.Wv"]["addr"],
            w["layers.0.attn.Wo"]["addr"],
            w["layers.0.attn.bq"]["addr"], w["layers.0.attn.bk"]["addr"], w["layers.0.attn.bv"]["addr"],
            cosQ, sinQ, cosK, sinK, mask,
            kv["layers.0.cacheK"]["addr"], kv["layers.0.cacheV"]["addr"],
            w["layers.0.mlp.Wg"]["addr"], w["layers.0.mlp.Wu"]["addr"], w["layers.0.mlp.Wd"]["addr"],
        ]

    scratch_base = act["layer_scratch"]["addr"]
    t0 = time.time()
    print(f"compiling templates (prefill_pad={prefill_pad}, max_seq={max_seq}, runner={os.path.basename(ERUN)})...")
    pre_tpl = compile_mlir(
        make_layer_mlir("layer_prefill", prefill_pad, max_seq, layer_args(p_cosQ, p_sinQ, p_cosK, p_sinK, p_mask), scratch_base, decode_row=False),
        os.path.join(WORK, "tpl_prefill.mlir"),
        os.path.join(WORK, "tpl_prefill.easm"),
    )
    dec_tpl = compile_mlir(
        make_layer_mlir("layer_decode", 16, max_seq, layer_args(d_cosQ, d_sinQ, d_cosK, d_sinK, d_mask), scratch_base, decode_row=True),
        os.path.join(WORK, "tpl_decode.mlir"),
        os.path.join(WORK, "tpl_decode.easm"),
    )
    head_args = [
        act["hidden_a"]["addr"],
        w["final_norm.gamma_s"]["addr"],
        act["c_eps"]["addr"],
        act["c_scale"]["addr"],
        w["lm_head"]["addr"],
        act["logits_last"]["addr"],
        act["argmax_val"]["addr"],
        act["argmax_idx"]["addr"],
    ]
    head_tpl = compile_mlir(
        make_head_mlir(head_args, scratch_base),
        os.path.join(WORK, "tpl_head.mlir"),
        os.path.join(WORK, "tpl_head.easm"),
    )
    print(f"compiled in {time.time() - t0:.1f}s (pre={len(pre_tpl)} dec={len(dec_tpl)} head={len(head_tpl)} insns)")

    # 准备 RoPE 全表（从 weights.bin 读）
    with open(weights_bin, "rb") as bf:
        bf.seek(w["rope.cos"]["addr"] - 0x41000000)
        rope_cos = np.frombuffer(bf.read(w["rope.cos"]["nbytes"]), dtype=np.float16).reshape(max_seq, 32).copy()
        bf.seek(w["rope.sin"]["addr"] - 0x41000000)
        rope_sin = np.frombuffer(bf.read(w["rope.sin"]["nbytes"]), dtype=np.float16).reshape(max_seq, 32).copy()

    # 构造固定真实 prompt token 序列
    base_tokens = [9707, 1879, 11, 419, 374, 264, 1273, 449, 1296, 13, 362, 4226, 264, 1865, 315, 279]
    prompt_tokens = (base_tokens * ((args.prefill_len + len(base_tokens) - 1) // len(base_tokens)))[:args.prefill_len]
    pad_tokens = prompt_tokens + [0] * (prefill_pad - args.prefill_len)

    # 反向词表用于可读输出
    tok_json = json.load(open(os.path.join(args.model_dir, "tokenizer.json"), encoding="utf-8"))
    vocab_rev = {v: k for k, v in tok_json["model"]["vocab"].items()}

    # ---------------- Prefill（超过 chunk_size 自动走 chunked prefill） ----------------
    kv_dump_path = os.path.join(WORK, "kv_cache_all.raw")
    kv_total_bytes = kv["layers.23.cacheV"]["addr"] + kv["layers.23.cacheV"]["nbytes"] - kv["layers.0.cacheK"]["addr"]
    pre_logits_path = os.path.join(WORK, "pre_logits.raw")
    pre_idx_path = os.path.join(WORK, "pre_idx.raw")

    def save_raw(name, arr):
        p = os.path.join(WORK, name)
        np.ascontiguousarray(arr, dtype=np.float16).tofile(p)
        return p

    pre_cycle = 0
    pre_wall = 0.0
    pre_easm = None
    for ci in range(num_chunks):
        c_start = ci * prefill_pad
        c_end = min(c_start + prefill_pad, args.prefill_len)
        c_real = c_end - c_start
        chunk_tokens = prompt_tokens[c_start:c_end] + [0] * (prefill_pad - c_real)
        is_last_chunk = (ci == num_chunks - 1)

        desc_addr = CMD_START
        def next_desc():
            nonlocal desc_addr
            a = desc_addr
            desc_addr += CMD_STRIDE
            if desc_addr + CMD_STRIDE > CMD_END:
                raise RuntimeError(f"command area overflow: 0x{desc_addr:x}")
            return a

        lines = []
        lines += emit_embed_lines(w["embed_tokens"]["addr"], act["hidden_a"]["addr"], chunk_tokens, next_desc)
        kv_write_add = (
            [
                (kv["layers.0.cacheK"]["addr"], kv["layers.0.cacheK"]["nbytes"], c_start * 128),
                (kv["layers.0.cacheV"]["addr"], kv["layers.0.cacheV"]["nbytes"], c_start * 128),
            ]
            if c_start > 0
            else None
        )
        for i in range(cfg["num_hidden_layers"]):
            x_addr = act["hidden_a"]["addr"] if i % 2 == 0 else act["hidden_b"]["addr"]
            y_addr = act["hidden_b"]["addr"] if i % 2 == 0 else act["hidden_a"]["addr"]
            ranges = build_layer_remap(layout, i, x_addr, y_addr)
            lines += relocate_lines(pre_tpl, ranges, next_desc, kv_write_add=kv_write_add)
        if is_last_chunk:
            last_row_off = (c_real - 1) * 896 * 2
            lines += relocate_lines(
                head_tpl, [], next_desc,
                hidden_in_shift=(act["hidden_a"]["addr"], act["hidden_a"]["nbytes"], last_row_off),
            )

        chunk_easm = os.path.join(WORK, f"full_prefill_c{ci}.easm")
        with open(chunk_easm, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        if is_last_chunk:
            pre_easm = chunk_easm

        pos_p = np.arange(c_start, c_start + prefill_pad)
        cos_p = rope_cos[pos_p].reshape(1, prefill_pad, 32)
        sin_p = rope_sin[pos_p].reshape(1, prefill_pad, 32)
        m_p = np.full((prefill_pad, max_seq), -np.inf, dtype=np.float32)
        for q in range(prefill_pad):
            if q < c_real:
                m_p[q, : c_start + q + 1] = 0.0
            else:
                m_p[q, 0] = 0.0
        m_p = np.broadcast_to(la.f16(m_p), (14, prefill_pad, max_seq)).copy()

        p_files = [
            (p_cosQ, save_raw(f"p_cosQ_c{ci}.raw", cos_p)),
            (p_sinQ, save_raw(f"p_sinQ_c{ci}.raw", sin_p)),
            (p_cosK, save_raw(f"p_cosK_c{ci}.raw", cos_p)),
            (p_sinK, save_raw(f"p_sinK_c{ci}.raw", sin_p)),
            (p_mask, save_raw(f"p_mask_c{ci}.raw", m_p)),
        ]

        cmd = [ERUN, chunk_easm, os.path.join(WORK, "out.raw"),
               "--load", f"{w['embed_tokens']['addr_hex']}:{weights_bin}",
               "--load", f"{act['c_eps']['addr_hex']}:{c_eps_path}",
               "--load", f"{act['c_scale']['addr_hex']}:{c_scale_path}"]
        if ci > 0:
            cmd += ["--load", f"{kv['layers.0.cacheK']['addr_hex']}:{kv_dump_path}"]
        for addr, fp in p_files:
            cmd += ["--load", f"0x{addr:x}:{fp}"]
        cmd += ["--dump", f"{kv['layers.0.cacheK']['addr_hex']}:{kv_total_bytes}:{kv_dump_path}"]
        if is_last_chunk:
            cmd += [
                "--dump", f"{act['logits_last']['addr_hex']}:{act['logits_last']['nbytes']}:{pre_logits_path}",
                "--dump", f"{act['argmax_idx']['addr_hex']}:4:{pre_idx_path}",
            ]

        t1 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"prefill chunk {ci} failed:\n{r.stderr}")
        cc = int([l for l in r.stdout.splitlines() if l.startswith("total cycle =")][0].split("=")[1])
        pre_cycle += cc
        pre_wall += time.time() - t1
        print(f"  prefill chunk {ci} [{c_start}:{c_end}]: wall={time.time()-t1:.1f}s cycle={cc}")

    pre_logits = np.fromfile(pre_logits_path, dtype=np.float16).astype(np.float32)
    npu_next = int(np.fromfile(pre_idx_path, dtype=np.uint32)[0])
    print(f"prefill ({args.prefill_len} tok, {num_chunks} chunk): wall={pre_wall:.1f}s cycle={pre_cycle} next_tok={npu_next} ({decode_token_text(vocab_rev, npu_next)!r})")

    # PyTorch 参考
    hf = cw.SafetensorsReader(args.model_dir)
    pt_logits_all, pt_caches = torch_full_prefill(hf, cfg, prompt_tokens)
    pt_last = pt_logits_all[-1].numpy()
    cos, err = la.reduce_metrics(pre_logits, pt_last)
    pt_top5 = np.argsort(-pt_last)[:5].tolist()
    npu_top5 = np.argsort(-pre_logits)[:5].tolist()
    print(f"  vs PyTorch fp32: cos={cos:.6f} err={err:.3e} pt_top1={pt_top5[0]} ({decode_token_text(vocab_rev, pt_top5[0])!r}) top5_overlap={len(set(pt_top5) & set(npu_top5))}/5")

    # ---------------- Decode ----------------
    gen_tokens = [npu_next]
    pt_gen_tokens = [pt_top5[0]]
    dec_cycles = []
    cur_tok = npu_next
    pt_cur_tok = npu_next  # teacher-forced 同输入对拍 logits 误差

    dec_easm_sample = None
    for step in range(args.decode_steps):
        pos = args.prefill_len + step
        desc_addr = CMD_START
        dlines = []
        dlines += emit_embed_lines(w["embed_tokens"]["addr"], act["hidden_a"]["addr"], [cur_tok], next_desc)
        kv_write_add = [
            (kv["layers.0.cacheK"]["addr"], kv["layers.0.cacheK"]["nbytes"], pos * 128),
            (kv["layers.0.cacheV"]["addr"], kv["layers.0.cacheV"]["nbytes"], pos * 128),
        ]
        for i in range(cfg["num_hidden_layers"]):
            x_addr = act["hidden_a"]["addr"] if i % 2 == 0 else act["hidden_b"]["addr"]
            y_addr = act["hidden_b"]["addr"] if i % 2 == 0 else act["hidden_a"]["addr"]
            ranges = build_layer_remap(layout, i, x_addr, y_addr)
            dlines += relocate_lines(dec_tpl, ranges, next_desc, kv_write_add=kv_write_add)
        dlines += relocate_lines(head_tpl, [], next_desc)

        dec_easm = os.path.join(WORK, f"full_decode_{step}.easm")
        with open(dec_easm, "w", encoding="utf-8") as f:
            f.write("\n".join(dlines) + "\n")
        if step == 0:
            dec_easm_sample = dec_easm

        cos_d = np.broadcast_to(rope_cos[pos].reshape(1, 1, 32), (1, 16, 32)).copy()
        sin_d = np.broadcast_to(rope_sin[pos].reshape(1, 1, 32), (1, 16, 32)).copy()
        m_d = np.full((16, max_seq), -np.inf, dtype=np.float32)
        m_d[:, : pos + 1] = 0.0
        m_d = np.broadcast_to(la.f16(m_d), (14, 16, max_seq)).copy()

        d_files = [
            (d_cosQ, save_raw("d_cosQ.raw", cos_d)),
            (d_sinQ, save_raw("d_sinQ.raw", sin_d)),
            (d_cosK, save_raw("d_cosK.raw", rope_cos[pos].reshape(1, 1, 32))),
            (d_sinK, save_raw("d_sinK.raw", rope_sin[pos].reshape(1, 1, 32))),
            (d_mask, save_raw("d_mask.raw", m_d)),
        ]
        dec_logits_path = os.path.join(WORK, f"dec_{step}_logits.raw")
        dec_idx_path = os.path.join(WORK, f"dec_{step}_idx.raw")

        cmd = [ERUN, dec_easm, os.path.join(WORK, "out.raw"),
               "--load", f"{w['embed_tokens']['addr_hex']}:{weights_bin}",
               "--load", f"{act['c_eps']['addr_hex']}:{c_eps_path}",
               "--load", f"{act['c_scale']['addr_hex']}:{c_scale_path}",
               "--load", f"{kv['layers.0.cacheK']['addr_hex']}:{kv_dump_path}"]
        for addr, fp in d_files:
            cmd += ["--load", f"0x{addr:x}:{fp}"]
        cmd += [
            "--dump", f"{kv['layers.0.cacheK']['addr_hex']}:{kv_total_bytes}:{kv_dump_path}",
            "--dump", f"{act['logits_last']['addr_hex']}:{act['logits_last']['nbytes']}:{dec_logits_path}",
            "--dump", f"{act['argmax_idx']['addr_hex']}:4:{dec_idx_path}",
        ]
        td = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"decode step {step} failed:\n{r.stderr}")
        dc = int([l for l in r.stdout.splitlines() if l.startswith("total cycle =")][0].split("=")[1])
        dec_cycles.append(dc)
        dl = np.fromfile(dec_logits_path, dtype=np.float16).astype(np.float32)
        dtok = int(np.fromfile(dec_idx_path, dtype=np.uint32)[0])

        pt_dl_t, pt_caches = torch_full_decode_step(hf, cfg, pt_cur_tok, pos, pt_caches)
        pt_dl = pt_dl_t.numpy()
        dcos, derr = la.reduce_metrics(dl, pt_dl)
        pt_dtop1 = int(np.argmax(pt_dl))
        gen_tokens.append(dtok)
        pt_gen_tokens.append(pt_dtop1)
        print(
            f"  decode {step:2d} (pos={pos:3d}): wall={time.time()-td:.1f}s cyc={dc} "
            f"cos={dcos:.6f} err={derr:.3e} npu={dtok}({decode_token_text(vocab_rev, dtok)!r}) "
            f"pt={pt_dtop1}({decode_token_text(vocab_rev, pt_dtop1)!r})"
        )
        cur_tok = dtok
        pt_cur_tok = dtok

    hf.close()
    print("\nGenerated (NPU):", "".join(decode_token_text(vocab_rev, t) for t in gen_tokens))
    print("Teacher-forced top1 match:", sum(a == b for a, b in zip(gen_tokens, pt_gen_tokens)), "/", len(gen_tokens))

    if args.report:
        pcnt = collections.Counter()
        pcyc = collections.Counter()
        for ci in range(num_chunks):
            c_cnt, c_cyc = parse_cycle_breakdown(os.path.join(WORK, f"full_prefill_c{ci}.easm"))
            pcnt.update(c_cnt)
            pcyc.update(c_cyc)
        dcnt, dcyc = parse_cycle_breakdown(dec_easm_sample) if dec_easm_sample else ({}, {})
        ptot = sum(pcyc.values())
        dtot = sum(dcyc.values())
        lines_md = [
            "# Qwen2.5-0.5B 全模型周期报告（阶段 1，v0.2 串行口径）",
            "",
            f"- 配置：`prefill={args.prefill_len}`（pad `{prefill_pad}`），`decode={args.decode_steps}`，`max_seq={max_seq}`",
            f"- 权重：`weights.bin` {layout['weights_bytes']/1048576:.2f} MiB（`tie_word_embeddings=true`，无 `Wqs/Wks`）",
            f"- Prefill 总周期：**`{ptot:,}`**（实测 simulator: `{pre_cycle:,}`）",
            f"- Decode 单步周期：**`{dtot:,}`**（{args.decode_steps} 步均值: `{sum(dec_cycles)/max(1,len(dec_cycles)):,.0f}`）",
            "",
            "## 分算子周期拆解",
            "",
            "| 指令 | Prefill 条数 | Prefill 周期 | 占比 | Decode 单步条数 | Decode 单步周期 | 占比 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        all_ops = sorted(set(pcyc.keys()) | set(dcyc.keys()), key=lambda k: -(pcyc.get(k, 0)))
        for op in all_ops:
            pv, dv = pcyc.get(op, 0), dcyc.get(op, 0)
            lines_md.append(
                f"| `{op}` | {pcnt.get(op,0)} | {pv:,} | {100*pv/max(1,ptot):.1f}% | "
                f"{dcnt.get(op,0)} | {dv:,} | {100*dv/max(1,dtot):.1f}% |"
            )
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write("\n".join(lines_md) + "\n")
        print(f"wrote report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
