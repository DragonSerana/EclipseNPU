#!/usr/bin/env python3
"""H3.5 单层 attention 的对拍脚手架：生成权重/输入 -> 编译 -> 跑 -> 对 PyTorch fp16 参考。

测试的块：RMSNorm -> QKV 投影（head-major）-> RoPE -> GQA attention（14 Q 头 / 2 KV 头）
-> 输出投影（跨 head 求和）-> 残差。三步：prefill 8 token（pad 到 16）、decode 第 1/2 步
（缓存追加）。

用法:
    python3 tools/layer_attn_check.py [--steps prefill,decode1,decode2] [--seed 0]
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EOPT = os.path.join(ROOT, "build", "bin", "eclipse-opt")
ERUN = os.path.join(ROOT, "build", "bin", "eclipse-run")
HAZARD = os.path.join(ROOT, "tools", "hazard_check.py")
E2E = os.path.join(ROOT, "tests", "e2e")
WORK = os.path.join(ROOT, "build", "tests-data", "layer-attn")

HIDDEN = 896
HEADS = 14
KV_HEADS = 2
HEAD_DIM = 64
SEQ_PAD = 16
EPS = 1e-6
THETA = 1e6
SCALE = 1.0 / math.sqrt(HEAD_DIM)
DDR_ADDR = 0x40000000
SLOT = 0x10000

TOL_COS = 0.999
TOL_ERR = 1e-2


def h16(x):
    return np.asarray(x, dtype=np.float16)


def h32(x):
    return np.asarray(x, dtype=np.float32)


def f16(a):
    """按 fp32 算完舍回 fp16（模拟 ISA 每个算子的写回粒度）。"""
    return np.asarray(a, dtype=np.float32).astype(np.float16)


def cap(a, b):
    """fp16 输入、fp32 累加的 matmul（× 走浮点）→ fp16。"""
    return f16(a.astype(np.float32) @ b.astype(np.float32))


def rms_norm(x, gamma_s, c_eps):
    """镜像 kernel：sumsq(fp32->fp16) -> +c -> rsqrt -> x*inv -> *gamma_s，每步舍 fp16。"""
    xf = x.astype(np.float32)
    sumsq = f16((xf * xf).sum(-1))[:, None]
    t = f16(sumsq.astype(np.float32) + c_eps.astype(np.float32))
    inv = f16(1.0 / np.sqrt(t.astype(np.float32)))
    xn1 = f16(xf * inv)
    xn = f16(xn1.astype(np.float32) * gamma_s.astype(np.float32))
    return xn


def rotate_half_matrix():
    p = np.zeros((HEAD_DIM, HEAD_DIM), dtype=np.float32)
    for j in range(HEAD_DIM):
        if j < HEAD_DIM // 2:
            p[j + HEAD_DIM // 2, j] = -1.0
        else:
            p[j - HEAD_DIM // 2, j] = 1.0
    return p


def rope_cos_sin(pos, head_dim, theta):
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = np.outer(np.asarray(pos, dtype=np.float64), inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return f16(np.cos(emb)), f16(np.sin(emb))


def fp16_attention(S, mask, V_cache):
    """S [H,Q,K]，V_cache [KV,K,D]，返回 O [H,Q,D]。"""
    Sm = f16(S.astype(np.float32) + mask.astype(np.float32))
    mx = Sm.max(-1, keepdims=True)
    D = f16(Sm.astype(np.float32) - mx.astype(np.float32))
    P = f16(np.exp(D.astype(np.float32)))
    s = f16(P.astype(np.float32).sum(-1, keepdims=True))
    Pn = f16(P.astype(np.float32) / s.astype(np.float32))
    O = np.zeros((S.shape[0], S.shape[1], V_cache.shape[-1]), dtype=np.float16)
    g = S.shape[0] // V_cache.shape[0]
    for h in range(S.shape[0]):
        kv = h // g
        O[h] = cap(Pn[h].astype(np.float32), V_cache[kv].astype(np.float32))
    return O


def o_proj_heads(O, Wo):
    """镜像 kernel 的跨 head 累加：Y0 = fp16(Σ_h O[h] @ Wo[h])，每个 head 一次 fp16 舍入。"""
    Q = O.shape[1]
    y = np.zeros((Q, HIDDEN), dtype=np.float32)
    for h in range(HEADS):
        y = f16(y + cap(O[h].astype(np.float32), Wo[h].astype(np.float32))).astype(np.float32)
    return y.astype(np.float16)


def make_weights(rng):
    P = rotate_half_matrix()
    wq = rng.standard_normal((HEADS, HIDDEN, HEAD_DIM)).astype(np.float32) / math.sqrt(HIDDEN)
    wq = f16(wq * SCALE)  # scale 折进 Q 的权重
    wk = f16(rng.standard_normal((KV_HEADS, HIDDEN, HEAD_DIM)) / math.sqrt(HIDDEN))
    wv = f16(rng.standard_normal((KV_HEADS, HIDDEN, HEAD_DIM)) / math.sqrt(HIDDEN))
    wo = f16(rng.standard_normal((HEADS, HEAD_DIM, HIDDEN)) / math.sqrt(HEAD_DIM))
    wqs = f16(np.matmul(wq.astype(np.float32), P))
    wks = f16(np.matmul(wk.astype(np.float32), P))
    gamma = f16(1.0 + 0.1 * rng.standard_normal(HIDDEN))
    # kernel: t = sumsq + 896*eps, inv = rsqrt(t), y = x * inv * gamma_s；
    # 要对上 rmsnorm 的 1/sqrt(mean+eps) = sqrt(896)/sqrt(sumsq+896eps)，gamma_s 要乘 sqrt(896)
    gamma_s = f16(gamma.astype(np.float32) * math.sqrt(HIDDEN))
    c_eps = f16(np.array([[HIDDEN * EPS]], dtype=np.float32))
    return {
        "Wq": wq, "Wqs": wqs, "Wk": wk, "Wks": wks, "Wv": wv, "Wo": wo,
        "gamma_s": gamma_s.reshape(1, HIDDEN), "c_eps": c_eps,
    }


def causal_mask(rows, keys, valid_q, valid_k, qpos, kpos):
    """mask[h, q, k] = 0 可见 / -inf 不可见。

    prefill：qpos/kpos 就是 pad 后的位置，要求 k <= q（因果），真实行 == 真实列。
    decode：qpos 是当前 token 的位置，kpos 是 0..SEQ_PAD-1，要求 kpos <= qpos（含自己）。
    """
    mask = np.full((rows, keys), -np.inf, dtype=np.float32)
    for q in range(min(valid_q, rows)):
        for k in range(keys):
            if k < valid_k and kpos[k] <= qpos[q]:
                mask[q, k] = 0.0
    return f16(mask)


def gen_prefill(seed):
    rng = np.random.default_rng(seed)
    w = make_weights(rng)
    x = np.zeros((SEQ_PAD, HIDDEN), dtype=np.float16)
    x[:8] = h16(rng.standard_normal((8, HIDDEN)))
    cosQ, sinQ = rope_cos_sin(np.arange(SEQ_PAD), HEAD_DIM, THETA)
    cosQ = h16(np.broadcast_to(cosQ, (HEADS, SEQ_PAD, HEAD_DIM)).copy())
    sinQ = h16(np.broadcast_to(sinQ, (HEADS, SEQ_PAD, HEAD_DIM)).copy())
    cosK, sinK = rope_cos_sin(np.arange(SEQ_PAD), HEAD_DIM, THETA)
    cosK = h16(np.broadcast_to(cosK, (KV_HEADS, SEQ_PAD, HEAD_DIM)).copy())
    sinK = h16(np.broadcast_to(sinK, (KV_HEADS, SEQ_PAD, HEAD_DIM)).copy())
    # 真实行 0..7 的 mask 不受影响（key > q 照样 -inf）；padding 行给出有限 mask，
    # 避免 NaN 行（padding 行的输出忽略，但 NaN 传播到下一步会污染调试）。
    m = causal_mask(SEQ_PAD, SEQ_PAD, SEQ_PAD, SEQ_PAD, np.arange(SEQ_PAD), np.arange(SEQ_PAD))
    mask = h16(np.broadcast_to(m, (HEADS, SEQ_PAD, SEQ_PAD)).copy())
    cache = np.zeros((KV_HEADS, SEQ_PAD, HEAD_DIM), dtype=np.float16)
    return w, x, cosQ, sinQ, cosK, sinK, mask, cache


def gen_decode(seed, pos, cacheK, cacheV, x):
    """decode 的 query 也 pad 到 16 行（行 0 是真实 token）；K 侧只算 1 行（写 cache[*, pos, :]）。"""
    cosQ, sinQ = rope_cos_sin([pos], HEAD_DIM, THETA)
    cosQ = h16(np.broadcast_to(cosQ, (HEADS, 16, HEAD_DIM)).copy())
    sinQ = h16(np.broadcast_to(sinQ, (HEADS, 16, HEAD_DIM)).copy())
    cosK, sinK = rope_cos_sin([pos], HEAD_DIM, THETA)
    cosK = h16(np.broadcast_to(cosK, (KV_HEADS, 1, HEAD_DIM)).copy())
    sinK = h16(np.broadcast_to(sinK, (KV_HEADS, 1, HEAD_DIM)).copy())
    m = causal_mask(16, SEQ_PAD, 16, SEQ_PAD, np.full(16, pos), np.arange(SEQ_PAD))
    mask = h16(np.broadcast_to(m, (HEADS, 16, SEQ_PAD)).copy())
    return cosQ, sinQ, cosK, sinK, mask


def ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV, rows):
    """镜像 kernel 的参考（fp16 每步舍入）。x 的行数 = rows（prefill=16 pad / decode=1）。"""
    xn = rms_norm(x, w["gamma_s"], w["c_eps"])
    Q = np.stack([cap(xn, w["Wq"][h]) for h in range(HEADS)])
    Qs = np.stack([cap(xn, w["Wqs"][h]) for h in range(HEADS)])
    K = np.stack([cap(xn, w["Wk"][k]) for k in range(KV_HEADS)])
    Ks = np.stack([cap(xn, w["Wks"][k]) for k in range(KV_HEADS)])
    V = np.stack([cap(xn, w["Wv"][k]) for k in range(KV_HEADS)])
    QR = f16(f16(Q.astype(np.float32) * cosQ.astype(np.float32)) + f16(Qs.astype(np.float32) * sinQ.astype(np.float32)))
    KR = f16(f16(K.astype(np.float32) * cosK.astype(np.float32)) + f16(Ks.astype(np.float32) * sinK.astype(np.float32)))
    newK = cacheK.copy()
    newV = cacheV.copy()
    return QR, KR, V, newK, newV


def parse_stores(easm):
    stores = []
    with open(easm) as f:
        for line in f:
            if not line.startswith("DMA_STORE"):
                continue
            fields = dict(t.split("=", 1) for t in line.split() if "=" in t)
            stores.append((int(fields["ddr"], 16),
                           int(fields["rows"]) * int(fields["cols"]) * 2))
    return stores


def run_kernel(mlir, easm, raw_inputs, extra_dumps, y_path, y_size):
    cmd = [EOPT, mlir,
           "--one-shot-bufferize=bufferize-function-boundaries",
           "--convert-linalg-to-eclipse",
           "--eclipse-elide-copies",
           "--canonicalize",
           "--eclipse-allocate=layout=bump",
           f"--eclipse-to-easm=output-easm={easm}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("compile failed:\n" + r.stderr)
    last = parse_stores(easm)[-1]
    dumps = list(extra_dumps) + [(last[0], y_size, y_path)]
    cmd = [ERUN, easm, os.path.join(WORK, "out.raw")] + raw_inputs
    for addr, size, path in dumps:
        cmd += ["--dump", f"0x{addr:x}:{size}:{path}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("run failed:\n" + r.stderr)
    cycle = None
    for line in r.stdout.splitlines():
        if line.startswith("total cycle ="):
            cycle = int(line.split("=")[1])
    hz = subprocess.run([sys.executable, HAZARD, easm], capture_output=True, text=True)
    return cycle, hz.returncode == 0


def arg_addrs(shapes):
    """镜像 EclipseAllocate 的 DDR 布局（按大小向上取整到 64KB）。"""
    a = DDR_ADDR + SLOT
    out = []
    for s in shapes:
        n = 1
        for d in s:
            n *= int(d)
        out.append(a)
        size = n * 2
        a += max(SLOT, (size + SLOT - 1) // SLOT * SLOT)
    return out


def fp32_ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV, pos=None):
    """纯 fp32 的"真值"参考（不模拟逐算子 fp16 舍入），用来验证数学上对得上。

    pos=None: prefill（K/V 写 [0:16]）；pos=k: decode（K/V 只写第 k 行，K 用 x 的第 0 行）。
    """
    P = rotate_half_matrix()
    xf = x.astype(np.float32)
    gamma = w["gamma_s"].astype(np.float32) / math.sqrt(HIDDEN)
    xn = xf / np.sqrt((xf * xf).mean(-1, keepdims=True) + EPS) * gamma
    xk = xn[:1] if pos is not None else xn
    Wq = w["Wq"].astype(np.float32)
    Wk = w["Wk"].astype(np.float32)
    Wv = w["Wv"].astype(np.float32)
    Wo = w["Wo"].astype(np.float32)
    Q = np.stack([xn @ Wq[h] for h in range(HEADS)])
    K = np.stack([xk @ Wk[k] for k in range(KV_HEADS)])
    V = np.stack([xk @ Wv[k] for k in range(KV_HEADS)])
    Qr = Q * cosQ.astype(np.float32) + np.einsum("hqd,de->hqe", Q, P) * sinQ.astype(np.float32)
    Kr = K * cosK.astype(np.float32) + np.einsum("kqd,de->kqe", K, P) * sinK.astype(np.float32)
    refK = cacheK.astype(np.float32).copy()
    refV = cacheV.astype(np.float32).copy()
    if pos is None:
        refK[:, :16] = Kr[:, :16]
        refV[:, :16] = V[:, :16]
    else:
        refK[:, pos] = Kr[:, 0]
        refV[:, pos] = V[:, 0]
    S = np.stack([Qr[h] @ refK[h // (HEADS // KV_HEADS)].T for h in range(HEADS)])
    S = S + mask.astype(np.float32)
    S = S - S.max(-1, keepdims=True)
    Pp = np.exp(S)
    Pp = Pp / Pp.sum(-1, keepdims=True)
    O = np.stack([Pp[h] @ refV[h // (HEADS // KV_HEADS)] for h in range(HEADS)])
    Y0 = sum(O[h] @ Wo[h] for h in range(HEADS))
    return (Y0 + xf).astype(np.float16)


def reduce_metrics(C, R):
    Cf, Rf = C.astype(np.float32).ravel(), R.astype(np.float32).ravel()
    den = np.linalg.norm(Cf) * np.linalg.norm(Rf)
    cos = float(Cf @ Rf / den) if den > 0 else 0.0
    err = float(np.abs(Cf - Rf).max() / np.abs(Rf).max()) if np.abs(Rf).max() > 0 else 0.0
    return cos, err


SHAPES_PREFILL = [(16, HIDDEN), (1, HIDDEN), (1, 1), (HEADS, HIDDEN, HEAD_DIM),
                  (HEADS, HIDDEN, HEAD_DIM), (KV_HEADS, HIDDEN, HEAD_DIM),
                  (KV_HEADS, HIDDEN, HEAD_DIM), (KV_HEADS, HIDDEN, HEAD_DIM),
                  (HEADS, HEAD_DIM, HIDDEN), (HEADS, 16, HEAD_DIM),
                  (HEADS, 16, HEAD_DIM), (KV_HEADS, 16, HEAD_DIM),
                  (KV_HEADS, 16, HEAD_DIM), (HEADS, 16, 16),
                  (KV_HEADS, 16, HEAD_DIM), (KV_HEADS, 16, HEAD_DIM)]

SHAPES_DECODE = [(16, HIDDEN), (1, HIDDEN), (1, 1), (HEADS, HIDDEN, HEAD_DIM),
                 (HEADS, HIDDEN, HEAD_DIM), (KV_HEADS, HIDDEN, HEAD_DIM),
                 (KV_HEADS, HIDDEN, HEAD_DIM), (KV_HEADS, HIDDEN, HEAD_DIM),
                 (HEADS, HEAD_DIM, HIDDEN), (HEADS, 16, HEAD_DIM),
                 (HEADS, 16, HEAD_DIM), (KV_HEADS, 1, HEAD_DIM),
                 (KV_HEADS, 1, HEAD_DIM), (HEADS, 16, 16),
                 (KV_HEADS, 16, HEAD_DIM), (KV_HEADS, 16, HEAD_DIM)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", default="prefill,decode1,decode2")
    a = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    w, x, cosQ, sinQ, cosK, sinK, mask, cache = gen_prefill(a.seed)
    names = ["x", "gamma_s", "c_eps", "Wq", "Wqs", "Wk", "Wks", "Wv", "Wo",
             "cosQ", "sinQ", "cosK", "sinK", "mask", "cacheK", "cacheV"]
    rng = np.random.default_rng(a.seed + 100)

    all_ok = True
    cacheK = np.zeros((KV_HEADS, SEQ_PAD, HEAD_DIM), dtype=np.float16)
    cacheV = np.zeros((KV_HEADS, SEQ_PAD, HEAD_DIM), dtype=np.float16)

    def write_inputs(tag, vals, shapes):
        paths = []
        for n, v in zip(names, vals):
            p = os.path.join(WORK, f"{tag}_{n}.raw")
            v.astype(np.float16).tofile(p)
            paths.append(p)
        return paths

    def steps_iter():
        for s in a.steps.split(","):
            yield s

    # ---------------- prefill ----------------
    if "prefill" in a.steps:
        steps = (mask, cacheK, cacheV)
        vals = [x, w["gamma_s"], w["c_eps"], w["Wq"], w["Wqs"], w["Wk"], w["Wks"],
                w["Wv"], w["Wo"], cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV]
        paths = write_inputs("prefill", vals, SHAPES_PREFILL)
        addrs = arg_addrs(SHAPES_PREFILL)
        ck_path = os.path.join(WORK, "prefill_cacheK.raw")
        cv_path = os.path.join(WORK, "prefill_cacheV.raw")
        y_path = os.path.join(WORK, "prefill_Y.raw")
        dumps = [(addrs[14], 2 * 16 * HEAD_DIM * 2, ck_path),
                 (addrs[15], 2 * 16 * HEAD_DIM * 2, cv_path)]
        cycle, hz_ok = run_kernel(os.path.join(E2E, "layer_attn_prefill.mlir"),
                                  os.path.join(WORK, "prefill.easm"), paths, dumps,
                                  y_path, 16 * HIDDEN * 2)
        Y = np.fromfile(y_path, dtype=np.float16).reshape(16, HIDDEN)
        kc = np.fromfile(ck_path, dtype=np.float16).reshape(KV_HEADS, 16, HEAD_DIM)
        vc = np.fromfile(cv_path, dtype=np.float16).reshape(KV_HEADS, 16, HEAD_DIM)

        # ---- reference ----
        xn = rms_norm(x, w["gamma_s"], w["c_eps"])
        Q = np.stack([cap(xn, w["Wq"][h]) for h in range(HEADS)])
        Qs = np.stack([cap(xn, w["Wqs"][h]) for h in range(HEADS)])
        K = np.stack([cap(xn, w["Wk"][k]) for k in range(KV_HEADS)])
        Ks = np.stack([cap(xn, w["Wks"][k]) for k in range(KV_HEADS)])
        V = np.stack([cap(xn, w["Wv"][k]) for k in range(KV_HEADS)])
        QRr = f16(f16(Q.astype(np.float32) * cosQ.astype(np.float32)) +
                  f16(Qs.astype(np.float32) * sinQ.astype(np.float32)))
        KRr = f16(f16(K.astype(np.float32) * cosK.astype(np.float32)) +
                  f16(Ks.astype(np.float32) * sinK.astype(np.float32)))
        S = np.zeros((HEADS, 16, 16), dtype=np.float16)
        for h in range(HEADS):
            kv = h // (HEADS // KV_HEADS)
            S[h] = cap(QRr[h].astype(np.float32), KRr[kv].astype(np.float32).T)
        O = fp16_attention(S, mask, V)
        Y0 = o_proj_heads(O, w["Wo"])
        Yr = f16(Y0.astype(np.float32) + x.astype(np.float32))

        cos, err = reduce_metrics(Y[:8], Yr[:8])
        with np.errstate(invalid="ignore"):
            Yf = fp32_ref_step(w, x, cosQ, sinQ, cosK, sinK, mask, cacheK, cacheV)
        cos32, err32 = reduce_metrics(Y[:8], Yf[:8])
        k_ok = np.array_equal(kc[:, :8], KRr[:, :8])
        v_ok = np.array_equal(vc[:, :8], V[:, :8])
        ok = cos >= TOL_COS and err < TOL_ERR and hz_ok and k_ok and v_ok
        all_ok &= ok
        print(f"prefill  cos={cos:.6f} err={err:.3e} fp32_cos={cos32:.6f} fp32_err={err32:.3e} "
              f"cacheK_rows={k_ok} cacheV_rows={v_ok} "
              f"hazard={'ok' if hz_ok else 'HZ!'} cycle={cycle} {'PASS' if ok else 'FAIL'}")
        if not k_ok:
            print("  K diff max", float(np.abs(kc[:, :8].astype(np.float32) - KRr[:, :8].astype(np.float32)).max()))
        if not v_ok:
            print("  V diff max", float(np.abs(vc[:, :8].astype(np.float32) - V[:, :8].astype(np.float32)).max()))
        cacheK = kc.copy()
        cacheV = vc.copy()

    # ---------------- decode ----------------
    for step in ("decode1", "decode2"):
        if step not in a.steps:
            continue
        pos = 8 if step == "decode1" else 9
        xd = np.zeros((16, HIDDEN), dtype=np.float16)
        xd[0] = h16(rng.standard_normal(HIDDEN))
        cosQd, sinQd, cosKd, sinKd, maskd = gen_decode(a.seed + pos, pos, cacheK, cacheV, xd)
        vals = [xd, w["gamma_s"], w["c_eps"], w["Wq"], w["Wqs"], w["Wk"], w["Wks"],
                w["Wv"], w["Wo"], cosQd, sinQd, cosKd, sinKd, maskd, cacheK, cacheV]
        paths = write_inputs(step, vals, SHAPES_DECODE)
        addrs = arg_addrs(SHAPES_DECODE)
        ck_path = os.path.join(WORK, f"{step}_cacheK.raw")
        cv_path = os.path.join(WORK, f"{step}_cacheV.raw")
        dumps = [(addrs[14], 2 * 16 * HEAD_DIM * 2, ck_path),
                 (addrs[15], 2 * 16 * HEAD_DIM * 2, cv_path)]
        y_path = os.path.join(WORK, f"{step}_Y.raw")
        cycle, hz_ok = run_kernel(os.path.join(E2E, f"layer_attn_{step}.mlir"),
                                  os.path.join(WORK, f"{step}.easm"), paths, dumps,
                                  y_path, 16 * HIDDEN * 2)
        Y = np.fromfile(y_path, dtype=np.float16).reshape(16, HIDDEN)
        kc = np.fromfile(ck_path, dtype=np.float16).reshape(KV_HEADS, 16, HEAD_DIM)
        vc = np.fromfile(cv_path, dtype=np.float16).reshape(KV_HEADS, 16, HEAD_DIM)

        # reference：kernel 用 xn 的第 0 行算 K/Ks/V（只写 cache 第 pos 行），Q 用全部 16 行
        xn = rms_norm(xd, w["gamma_s"], w["c_eps"])
        Q = np.stack([cap(xn, w["Wq"][h]) for h in range(HEADS)])
        Qs = np.stack([cap(xn, w["Wqs"][h]) for h in range(HEADS)])
        xrow = xn[0:1]
        K = np.stack([cap(xrow, w["Wk"][k]) for k in range(KV_HEADS)])
        Ks = np.stack([cap(xrow, w["Wks"][k]) for k in range(KV_HEADS)])
        V = np.stack([cap(xrow, w["Wv"][k]) for k in range(KV_HEADS)])
        QRr = f16(f16(Q.astype(np.float32) * cosQd.astype(np.float32)) +
                  f16(Qs.astype(np.float32) * sinQd.astype(np.float32)))
        KRr = f16(f16(K.astype(np.float32) * cosKd.astype(np.float32)) +
                  f16(Ks.astype(np.float32) * sinKd.astype(np.float32)))
        refK = cacheK.copy()
        refV = cacheV.copy()
        refK[:, pos] = KRr[:, 0]
        refV[:, pos] = V[:, 0]
        S = np.zeros((HEADS, 16, 16), dtype=np.float16)
        for h in range(HEADS):
            kv = h // (HEADS // KV_HEADS)
            S[h] = cap(QRr[h].astype(np.float32), refK[kv].astype(np.float32).T)
        O = fp16_attention(S, maskd, refV)
        Y0 = o_proj_heads(O, w["Wo"])
        Yr = f16(Y0.astype(np.float32) + xd.astype(np.float32))

        cos, err = reduce_metrics(Y[0], Yr[0])
        with np.errstate(invalid="ignore"):
            Yf = fp32_ref_step(w, xd, cosQd, sinQd, cosKd, sinKd, maskd, cacheK, cacheV, pos=pos)
        cos32, err32 = reduce_metrics(Y[0], Yf[0])
        k_ok = np.array_equal(kc[:, pos], KRr[:, 0])
        v_ok = np.array_equal(vc[:, pos], V[:, 0])
        k_old = np.array_equal(kc[:, :pos], refK[:, :pos])
        v_old = np.array_equal(vc[:, :pos], refV[:, :pos])
        ok = cos >= TOL_COS and err < TOL_ERR and hz_ok and k_ok and v_ok and k_old and v_old
        all_ok &= ok
        print(f"{step:<8} cos={cos:.6f} err={err:.3e} fp32_cos={cos32:.6f} fp32_err={err32:.3e} "
              f"cacheK_row={k_ok} cacheV_row={v_ok} "
              f"old_rows={k_old and v_old} hazard={'ok' if hz_ok else 'HZ!'} cycle={cycle} "
              f"{'PASS' if ok else 'FAIL'}")
        cacheK = kc.copy()
        cacheV = vc.copy()

    print("\nLAYER ATTN:", "ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
