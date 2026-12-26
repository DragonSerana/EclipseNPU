#!/usr/bin/env python3
"""H3.5 单层 MLP 块对拍：RMSNorm -> gate/up 投影 -> SILU -> 逐元素乘 -> down 投影 -> 残差。

形状用 Qwen2.5-0.5B 的 SwiGLU：hidden=896, intermediate=4864。
输入输出都是 [16,896]（prefill 的 8 个 token / decode 的 1 个 token 都 pad 到 16 行）。
参考两份：逐算子 fp16（抓实现）和纯 fp32 真值（验数学）。见 docs/spec/accuracy.md。

用法:
    python3 tools/layer_mlp_check.py [--seed 0]
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layer_attn_check as la  # noqa: E402

HIDDEN = la.HIDDEN
INTER = 4864
SEQ = la.SEQ_PAD
WORK = la.WORK
E2E = la.E2E

SHAPES_MLP = [(SEQ, HIDDEN), (1, HIDDEN), (1, 1), (1, 1),
              (HIDDEN, INTER), (HIDDEN, INTER), (INTER, HIDDEN)]


def make_mlp_weights(rng):
    wg = la.f16(rng.standard_normal((HIDDEN, INTER)) / math.sqrt(HIDDEN))
    wu = la.f16(rng.standard_normal((HIDDEN, INTER)) / math.sqrt(HIDDEN))
    wd = la.f16(rng.standard_normal((INTER, HIDDEN)) / math.sqrt(INTER))
    return {"Wg": wg, "Wu": wu, "Wd": wd}


def mlp_ref_fp16(x, w):
    """逐算子 fp16 参考（每步舍 fp16，matmul 用 fp32 累加）。"""
    xn = la.rms_norm(x, w["gamma_s"], w["c_eps"])
    gate = la.cap(xn, w["Wg"])
    up = la.cap(xn, w["Wu"])
    gf = gate.astype(np.float32)
    silu = la.f16(gf / (1.0 + np.exp(-gf)))
    prod = la.f16(silu.astype(np.float32) * up.astype(np.float32))
    down = la.cap(prod, w["Wd"])
    return la.f16(down.astype(np.float32) + x.astype(np.float32))


def mlp_ref_fp32(x, w):
    """纯 fp32 真值参考（不模拟逐算子舍入）。"""
    xf = x.astype(np.float32)
    gamma = w["gamma_s"].astype(np.float32) / math.sqrt(HIDDEN)
    xn = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + la.EPS) * gamma
    gate = xn @ w["Wg"].astype(np.float32)
    up = xn @ w["Wu"].astype(np.float32)
    prod = gate / (1.0 + np.exp(-gate)) * up
    down = prod @ w["Wd"].astype(np.float32)
    return la.f16(down + xf)


def run_step(tag, x, w, seed):
    vals = [x, w["gamma_s"], w["c_eps"], w["c_scale"], w["Wg"], w["Wu"], w["Wd"]]
    paths = []
    for name, v in zip(["x", "gamma_s", "c_eps", "c_scale", "Wg", "Wu", "Wd"], vals):
        p = os.path.join(WORK, f"{tag}_mlp_{name}.raw")
        v.astype(np.float16).tofile(p)
        paths.append(p)
    y_path = os.path.join(WORK, f"{tag}_mlp_Y.raw")
    cycle, hz_ok = la.run_kernel(os.path.join(E2E, "layer_mlp.mlir"),
                                 os.path.join(WORK, f"{tag}_mlp.easm"), paths, [],
                                 y_path, SEQ * HIDDEN * 2)
    Y = np.fromfile(y_path, dtype=np.float16).reshape(SEQ, HIDDEN)
    with np.errstate(invalid="ignore"):
        Yr = mlp_ref_fp16(x, w)
        Yf = mlp_ref_fp32(x, w)
    real = 8 if tag == "prefill" else 1
    cos, err = la.reduce_metrics(Y[:real], Yr[:real])
    cos32, err32 = la.reduce_metrics(Y[:real], Yf[:real])
    ok = cos >= la.TOL_COS and err < la.TOL_ERR and hz_ok
    print(f"{tag:<8} cos={cos:.6f} err={err:.3e} fp32_cos={cos32:.6f} fp32_err={err32:.3e} "
          f"hazard={'ok' if hz_ok else 'HZ!'} cycle={cycle} {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)
    rng = np.random.default_rng(a.seed + 7)
    w = la.make_weights(rng)
    w.update(make_mlp_weights(rng))
    xrng = np.random.default_rng(a.seed + 100)
    xp = np.zeros((SEQ, HIDDEN), dtype=np.float16)
    xp[:8] = la.h16(xrng.standard_normal((8, HIDDEN)))
    xd = np.zeros((SEQ, HIDDEN), dtype=np.float16)
    xd[0] = la.h16(xrng.standard_normal(HIDDEN))

    ok = run_step("prefill", xp, w, a.seed)
    ok &= run_step("decode", xd, w, a.seed)
    print("\nLAYER MLP:", "ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
