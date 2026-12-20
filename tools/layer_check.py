#!/usr/bin/env python3
"""H3.5 单 decoder layer 端到端：attention 块 + MLP 块（两个 kernel 顺序拼起来）。

对拍对象 = 一整层的输出（残差后）：
  prefill: 8 个 token（pad 到 16）
  decode : 第 1/2 步（KV cache 追加，query pad 到 16）

一个层的超参 = Qwen2.5-0.5B：hidden=896, heads=14, kv_heads=2, head_dim=64,
intermediate=4864, eps=1e-6, rope_theta=1e6。

用法:
    python3 tools/layer_check.py [--seed 0] [--steps prefill,decode1,decode2]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layer_attn_check as la  # noqa: E402
import layer_mlp_check as lm  # noqa: E402

HEADS = la.HEADS
KV_HEADS = la.KV_HEADS
HIDDEN = la.HIDDEN
WORK = la.WORK
E2E = la.E2E

SHAPES_MLP = lm.SHAPES_MLP


def attn_ref_prefill(w, x, cosQ, sinQ, cosK, sinK, mask):
    """attention 块的逐算子 fp16 参考（prefill）。返回 YA [16,896] 与缓存行。"""
    xn = la.rms_norm(x, w["gamma_s"], w["c_eps"])
    Q = np.stack([la.cap(xn, w["Wq"][h]) for h in range(HEADS)])
    Qs = np.stack([la.cap(xn, w["Wqs"][h]) for h in range(HEADS)])
    K = np.stack([la.cap(xn, w["Wk"][k]) for k in range(KV_HEADS)])
    Ks = np.stack([la.cap(xn, w["Wks"][k]) for k in range(KV_HEADS)])
    V = np.stack([la.cap(xn, w["Wv"][k]) for k in range(KV_HEADS)])
    QR = la.f16(la.f16(Q.astype(np.float32) * cosQ.astype(np.float32)) +
                la.f16(Qs.astype(np.float32) * sinQ.astype(np.float32)))
    KR = la.f16(la.f16(K.astype(np.float32) * cosK.astype(np.float32)) +
                la.f16(Ks.astype(np.float32) * sinK.astype(np.float32)))
    S = np.stack([la.cap(QR[h].astype(np.float32), KR[h // (HEADS // KV_HEADS)].astype(np.float32).T)
                  for h in range(HEADS)])
    O = la.fp16_attention(S, mask, V)
    YA = la.f16(la.o_proj_heads(O, w["Wo"]).astype(np.float32) + x.astype(np.float32))
    return YA, KR, V


def attn_ref_decode(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV, pos):
    xn = la.rms_norm(x, w["gamma_s"], w["c_eps"])
    Q = np.stack([la.cap(xn, w["Wq"][h]) for h in range(HEADS)])
    Qs = np.stack([la.cap(xn, w["Wqs"][h]) for h in range(HEADS)])
    xrow = xn[0:1]
    K = np.stack([la.cap(xrow, w["Wk"][k]) for k in range(KV_HEADS)])
    Ks = np.stack([la.cap(xrow, w["Wks"][k]) for k in range(KV_HEADS)])
    V = np.stack([la.cap(xrow, w["Wv"][k]) for k in range(KV_HEADS)])
    QR = la.f16(la.f16(Q.astype(np.float32) * cosQ.astype(np.float32)) +
                la.f16(Qs.astype(np.float32) * sinQ.astype(np.float32)))
    KR = la.f16(la.f16(K.astype(np.float32) * cosK.astype(np.float32)) +
                la.f16(Ks.astype(np.float32) * sinK.astype(np.float32)))
    refK = cacheK.copy()
    refV = cacheV.copy()
    refK[:, pos] = KR[:, 0]
    refV[:, pos] = V[:, 0]
    S = np.stack([la.cap(QR[h].astype(np.float32), refK[h // (HEADS // KV_HEADS)].astype(np.float32).T)
                  for h in range(HEADS)])
    O = la.fp16_attention(S, mask, refV)
    YA = la.f16(la.o_proj_heads(O, w["Wo"]).astype(np.float32) + x.astype(np.float32))
    return YA, refK, refV


def write_inputs(tag, names, vals):
    paths = []
    for n, v in zip(names, vals):
        p = os.path.join(WORK, f"{tag}_{n}.raw")
        v.astype(np.float16).tofile(p)
        paths.append(p)
    return paths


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

    attn_names = ["x", "gamma_s", "c_eps", "Wq", "Wqs", "Wk", "Wks", "Wv", "Wo",
                  "cosQ", "sinQ", "cosK", "sinK", "mask", "cacheK", "cacheV"]
    mlp_names = ["x", "gamma_s", "c_eps", "Wg", "Wu", "Wd"]

    cacheK = np.zeros((KV_HEADS, la.SEQ_PAD, la.HEAD_DIM), dtype=np.float16)
    cacheV = np.zeros((KV_HEADS, la.SEQ_PAD, la.HEAD_DIM), dtype=np.float16)
    all_ok = True

    for step in a.steps.split(","):
        if step == "prefill":
            x = np.zeros((la.SEQ_PAD, HIDDEN), dtype=np.float16)
            x[:8] = la.h16(xrng.standard_normal((8, HIDDEN)))
            cosQ, sinQ, cosK, sinK, mask = la.gen_prefill(a.seed)[2:7]
            pos = None
            shapes = la.SHAPES_PREFILL
            real = np.arange(8)
        else:
            pos = 8 if step == "decode1" else 9
            x = np.zeros((la.SEQ_PAD, HIDDEN), dtype=np.float16)
            x[0] = la.h16(xrng.standard_normal(HIDDEN))
            cosQ, sinQ, cosK, sinK, mask = la.gen_decode(a.seed + pos, pos, cacheK, cacheV, x)
            shapes = la.SHAPES_DECODE
            real = np.arange(1)

        attn_vals = [x, w["gamma_s"], w["c_eps"], w["Wq"], w["Wqs"], w["Wk"], w["Wks"],
                     w["Wv"], w["Wo"], cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV]
        paths = write_inputs(step, attn_names, attn_vals)
        addrs = la.arg_addrs(shapes)
        ck_path = os.path.join(WORK, f"{step}_attn_cacheK.raw")
        cv_path = os.path.join(WORK, f"{step}_attn_cacheV.raw")
        ya_path = os.path.join(WORK, f"{step}_attn_YA.raw")
        dumps = [(addrs[14], 2 * 16 * la.HEAD_DIM * 2, ck_path),
                 (addrs[15], 2 * 16 * la.HEAD_DIM * 2, cv_path)]
        cyc_a, hz_a = la.run_kernel(os.path.join(E2E, f"layer_attn_{step}.mlir"),
                                    os.path.join(WORK, f"{step}_attn.easm"), paths, dumps,
                                    ya_path, la.SEQ_PAD * HIDDEN * 2)
        YA = np.fromfile(ya_path, dtype=np.float16).reshape(la.SEQ_PAD, HIDDEN)
        kc = np.fromfile(ck_path, dtype=np.float16).reshape(KV_HEADS, la.SEQ_PAD, la.HEAD_DIM)
        vc = np.fromfile(cv_path, dtype=np.float16).reshape(KV_HEADS, la.SEQ_PAD, la.HEAD_DIM)

        # ---- attention 参考 ----
        if pos is None:
            YA_ref, KRr, Vr = attn_ref_prefill(w, x, cosQ, sinQ, cosK, sinK, mask)
            with np.errstate(invalid="ignore"):
                YAf = la.fp32_ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV)
            k_ok = np.array_equal(kc[:, :8], KRr[:, :8])
            v_ok = np.array_equal(vc[:, :8], Vr[:, :8])
        else:
            YA_ref, refK, refV = attn_ref_decode(w, x, cosQ, sinQ, cosK, sinK, mask,
                                                 cacheK, cacheV, pos)
            with np.errstate(invalid="ignore"):
                YAf = la.fp32_ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV, pos=pos)
            k_ok = np.array_equal(kc[:, pos], refK[:, pos]) and np.array_equal(kc[:, :pos], refK[:, :pos])
            v_ok = np.array_equal(vc[:, pos], refV[:, pos]) and np.array_equal(vc[:, :pos], refV[:, :pos])

        # ---- MLP ----
        mlp_vals = [YA, w["gamma_s"], w["c_eps"], w["Wg"], w["Wu"], w["Wd"]]
        mlp_paths = write_inputs(f"{step}_mlp", mlp_names, mlp_vals)
        y_path = os.path.join(WORK, f"{step}_layer_Y.raw")
        cyc_m, hz_m = la.run_kernel(os.path.join(E2E, "layer_mlp.mlir"),
                                    os.path.join(WORK, f"{step}_mlp.easm"), mlp_paths, [],
                                    y_path, la.SEQ_PAD * HIDDEN * 2)
        Y = np.fromfile(y_path, dtype=np.float16).reshape(la.SEQ_PAD, HIDDEN)

        # ---- 整层参考 ----
        with np.errstate(invalid="ignore"):
            Y_ref = lm.mlp_ref_fp16(YA_ref, w)
            Y_f32 = lm.mlp_ref_fp32(YAf, w)
        r = real
        cos, err = la.reduce_metrics(Y[r], Y_ref[r])
        cos32, err32 = la.reduce_metrics(Y[r], Y_f32[r])
        ok = cos >= la.TOL_COS and err < la.TOL_ERR and hz_a and hz_m and k_ok and v_ok
        all_ok &= ok
        print(f"{step:<8} cos={cos:.6f} err={err:.3e} fp32_cos={cos32:.6f} fp32_err={err32:.3e} "
              f"kv_rows={'ok' if k_ok and v_ok else 'BAD'} "
              f"hazard={'ok' if hz_a and hz_m else 'HZ!'} "
              f"cycle={cyc_a}+{cyc_m} {'PASS' if ok else 'FAIL'}")
        cacheK = kc.copy()
        cacheV = vc.copy()

    print("\nLAYER:", "ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
