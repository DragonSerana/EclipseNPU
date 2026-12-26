#!/usr/bin/env python3
"""单 decoder layer 融合 kernel 对拍（Attention + MLP 单个 .easm），并对比拆分两 kernel 的 DMA/周期。

用法:
    python3 tools/layer_fused_check.py [--seed 0] [--steps prefill,decode1,decode2]
"""
import argparse
import collections
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layer_attn_check as la  # noqa: E402
import layer_check as lc  # noqa: E402
import layer_mlp_check as lm  # noqa: E402

CMD_AREA = 0x100000  # 1MB 命令区，避免融合单层描述符覆盖 input[0]

HEADS = la.HEADS
KV_HEADS = la.KV_HEADS
HIDDEN = la.HIDDEN
HEAD_DIM = la.HEAD_DIM
HALF_DIM = la.HALF_DIM
INTER = lm.INTER
WORK = os.path.join(la.ROOT, "build", "tests-data", "layer-fused")
E2E = la.E2E

FUSED_NAMES = [
    "x", "gamma_attn", "gamma_mlp", "c_eps", "c_scale",
    "Wq", "Wk", "Wv", "Wo", "bq", "bk", "bv",
    "cosQ", "sinQ", "cosK", "sinK", "mask", "cacheK", "cacheV",
    "Wg", "Wu", "Wd",
]
CACHE_K_IDX = 17
CACHE_V_IDX = 18

SHAPES_PREFILL = [
    (16, HIDDEN), (1, HIDDEN), (1, HIDDEN), (1, 1), (1, 1),
    (HEADS, HIDDEN, HEAD_DIM), (KV_HEADS, HIDDEN, HEAD_DIM),
    (KV_HEADS, HIDDEN, HEAD_DIM), (HEADS, HEAD_DIM, HIDDEN),
    (HEADS, 1, HEAD_DIM), (KV_HEADS, 1, HEAD_DIM), (KV_HEADS, 1, HEAD_DIM),
    (1, 16, HALF_DIM), (1, 16, HALF_DIM),
    (1, 16, HALF_DIM), (1, 16, HALF_DIM),
    (HEADS, 16, 16), (KV_HEADS, 16, HEAD_DIM), (KV_HEADS, 16, HEAD_DIM),
    (HIDDEN, INTER), (HIDDEN, INTER), (INTER, HIDDEN),
]

SHAPES_DECODE = [
    (16, HIDDEN), (1, HIDDEN), (1, HIDDEN), (1, 1), (1, 1),
    (HEADS, HIDDEN, HEAD_DIM), (KV_HEADS, HIDDEN, HEAD_DIM),
    (KV_HEADS, HIDDEN, HEAD_DIM), (HEADS, HEAD_DIM, HIDDEN),
    (HEADS, 1, HEAD_DIM), (KV_HEADS, 1, HEAD_DIM), (KV_HEADS, 1, HEAD_DIM),
    (1, 16, HALF_DIM), (1, 16, HALF_DIM),
    (1, 1, HALF_DIM), (1, 1, HALF_DIM),
    (HEADS, 16, 16), (KV_HEADS, 16, HEAD_DIM), (KV_HEADS, 16, HEAD_DIM),
    (HIDDEN, INTER), (HIDDEN, INTER), (INTER, HIDDEN),
]


def arg_addrs(shapes, cmd_area=CMD_AREA):
    a = la.DDR_ADDR + cmd_area
    out = []
    for s in shapes:
        n = 1
        for d in s:
            n *= int(d)
        out.append(a)
        size = n * 2
        a += max(la.SLOT, (size + la.SLOT - 1) // la.SLOT * la.SLOT)
    return out


def run_fused(mlir, easm, raw_inputs, extra_dumps, y_path, y_size, cmd_area=CMD_AREA):
    cmd = [
        la.EOPT, mlir,
        "--one-shot-bufferize=bufferize-function-boundaries",
        "--convert-linalg-to-eclipse",
        "--eclipse-elide-copies",
        "--canonicalize",
        f"--eclipse-allocate=layout=bump cmd-area={cmd_area}",
        f"--eclipse-to-easm=output-easm={easm}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("compile failed:\n" + r.stderr)
    last = la.parse_stores(easm)[-1]
    dumps = list(extra_dumps) + [(last[0], y_size, y_path)]
    cmd = [la.ERUN, easm, os.path.join(WORK, "out.raw"), "--cmd-area", hex(cmd_area)] + raw_inputs
    for addr, size, path in dumps:
        cmd += ["--dump", f"0x{addr:x}:{size}:{path}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("run failed:\n" + r.stderr)
    cycle = None
    for line in r.stdout.splitlines():
        if line.startswith("total cycle ="):
            cycle = int(line.split("=")[1])
    hz = subprocess.run([sys.executable, la.HAZARD, easm], capture_output=True, text=True)
    return cycle, hz.returncode == 0


def dma_stats(easm_path):
    cnt = collections.Counter()
    nbytes = collections.Counter()
    with open(easm_path) as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            op = p[0]
            cnt[op] += 1
            if op in ("DMA_LOAD", "DMA_STORE"):
                kv = dict(t.split("=", 1) for t in p[1:] if "=" in t)
                nbytes[op] += int(kv["rows"]) * int(kv["cols"]) * 2
    return cnt["DMA_LOAD"], nbytes["DMA_LOAD"], cnt["DMA_STORE"], nbytes["DMA_STORE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", default="prefill,decode1,decode2")
    a = ap.parse_args()
    os.makedirs(WORK, exist_ok=True)

    rng = np.random.default_rng(a.seed)
    w = la.make_weights(rng)
    w.update(lm.make_mlp_weights(rng))
    xrng = np.random.default_rng(a.seed + 100)

    cacheK = np.zeros((KV_HEADS, la.SEQ_PAD, HEAD_DIM), dtype=np.float16)
    cacheV = np.zeros((KV_HEADS, la.SEQ_PAD, HEAD_DIM), dtype=np.float16)
    all_ok = True

    for step in a.steps.split(","):
        if step == "prefill":
            x = np.zeros((la.SEQ_PAD, HIDDEN), dtype=np.float16)
            x[:8] = la.h16(xrng.standard_normal((8, HIDDEN)))
            cosQ, sinQ, cosK, sinK, mask = la.gen_prefill(a.seed)[2:7]
            pos = None
            shapes = SHAPES_PREFILL
            real = np.arange(8)
        else:
            pos = 8 if step == "decode1" else 9
            x = np.zeros((la.SEQ_PAD, HIDDEN), dtype=np.float16)
            x[0] = la.h16(xrng.standard_normal(HIDDEN))
            cosQ, sinQ, cosK, sinK, mask = la.gen_decode(a.seed + pos, pos, cacheK, cacheV, x)
            shapes = SHAPES_DECODE
            real = np.arange(1)

        vals = [
            x, w["gamma_s"], w["gamma_s"], w["c_eps"], w["c_scale"],
            w["Wq"], w["Wk"], w["Wv"], w["Wo"], w["bq"], w["bk"], w["bv"],
            cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV,
            w["Wg"], w["Wu"], w["Wd"],
        ]
        paths = []
        for n, v in zip(FUSED_NAMES, vals):
            p = os.path.join(WORK, f"{step}_{n}.raw")
            v.astype(np.float16).tofile(p)
            paths.append(p)

        addrs = arg_addrs(shapes)
        ck_path = os.path.join(WORK, f"{step}_cacheK.raw")
        cv_path = os.path.join(WORK, f"{step}_cacheV.raw")
        y_path = os.path.join(WORK, f"{step}_Y.raw")
        easm_path = os.path.join(WORK, f"{step}.easm")
        dumps = [
            (addrs[CACHE_K_IDX], 2 * 16 * HEAD_DIM * 2, ck_path),
            (addrs[CACHE_V_IDX], 2 * 16 * HEAD_DIM * 2, cv_path),
        ]
        cycle, hz_ok = run_fused(
            os.path.join(E2E, f"layer_{step}.mlir"), easm_path, paths, dumps,
            y_path, la.SEQ_PAD * HIDDEN * 2,
        )
        Y = np.fromfile(y_path, dtype=np.float16).reshape(la.SEQ_PAD, HIDDEN)
        kc = np.fromfile(ck_path, dtype=np.float16).reshape(KV_HEADS, la.SEQ_PAD, HEAD_DIM)
        vc = np.fromfile(cv_path, dtype=np.float16).reshape(KV_HEADS, la.SEQ_PAD, HEAD_DIM)

        if pos is None:
            YA_ref, KRr, Vr = lc.attn_ref_prefill(w, x, cosQ, sinQ, cosK, sinK, mask)
            with np.errstate(invalid="ignore"):
                YAf = la.fp32_ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV)
            k_ok = np.array_equal(kc[:, :8], KRr[:, :8])
            v_ok = np.array_equal(vc[:, :8], Vr[:, :8])
        else:
            YA_ref, refK, refV = lc.attn_ref_decode(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV, pos)
            with np.errstate(invalid="ignore"):
                YAf = la.fp32_ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV, pos=pos)
            k_ok = np.array_equal(kc[:, pos], refK[:, pos]) and np.array_equal(kc[:, :pos], refK[:, :pos])
            v_ok = np.array_equal(vc[:, pos], refV[:, pos]) and np.array_equal(vc[:, :pos], refV[:, :pos])

        with np.errstate(invalid="ignore"):
            Y_ref = lm.mlp_ref_fp16(YA_ref, w)
            Y_f32 = lm.mlp_ref_fp32(YAf, w)
        cos, err = la.reduce_metrics(Y[real], Y_ref[real])
        cos32, err32 = la.reduce_metrics(Y[real], Y_f32[real])
        nl, lb, ns, sb = dma_stats(easm_path)
        ok = cos >= la.TOL_COS and err < la.TOL_ERR and hz_ok and k_ok and v_ok
        all_ok &= ok
        print(
            f"{step:<8} cos={cos:.6f} err={err:.3e} fp32_cos={cos32:.6f} fp32_err={err32:.3e} "
            f"kv={'ok' if k_ok and v_ok else 'BAD'} hz={'ok' if hz_ok else 'HZ!'} "
            f"loads={nl}({lb/1024:.0f}K) stores={ns}({sb/1024:.0f}K) cycle={cycle} "
            f"{'PASS' if ok else 'FAIL'}"
        )
        cacheK = kc.copy()
        cacheV = vc.copy()

    print("\nLAYER FUSED:", "ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
