#!/usr/bin/env python3
"""用真实 Qwen2.5-0.5B 权重跑单层（Attention + MLP）并与 PyTorch 参考对拍。

对照两路：
  1. PyTorch 直接读取原始 HuggingFace model.safetensors（BF16 -> FP32），按官方 Qwen2 公式计算。
  2. EclipseNPU 编译执行 layer_attn_{prefill,decode1,decode2}.mlir + layer_mlp.mlir，
     输入权重直接从 convert_weights.py 产出的 weights.bin + manifest.json 按 offset 切出。

用法:
  python3 tools/qwen_layer_parity.py --layers 0,12,23
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_weights as cw  # noqa: E402
import layer_attn_check as la  # noqa: E402

WORK = os.path.join(la.ROOT, "build", "tests-data", "qwen-layer-parity")


def load_packed_tensor(bin_fp, manifest, name):
    info = manifest["tensors"][name]
    bin_fp.seek(info["offset"])
    raw = bin_fp.read(info["nbytes"])
    return np.frombuffer(raw, dtype=np.float16).reshape(info["shape"]).copy()


def torch_rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def torch_rmsnorm(x, weight, eps):
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def torch_qwen_layer_step(hf, layer_idx, cfg, x_np, pos_q, pos_k, mask_np, cacheK_t, cacheV_t, decode_pos=None):
    """按 HuggingFace Qwen2DecoderLayer 官方数学公式（fp32）跑一步。"""
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = hidden // heads
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    p = f"model.layers.{layer_idx}"

    x = torch.tensor(x_np, dtype=torch.float32)
    g1 = torch.tensor(hf.read_fp32(f"{p}.input_layernorm.weight"))
    g2 = torch.tensor(hf.read_fp32(f"{p}.post_attention_layernorm.weight"))
    wq = torch.tensor(hf.read_fp32(f"{p}.self_attn.q_proj.weight"))
    wk = torch.tensor(hf.read_fp32(f"{p}.self_attn.k_proj.weight"))
    wv = torch.tensor(hf.read_fp32(f"{p}.self_attn.v_proj.weight"))
    wo = torch.tensor(hf.read_fp32(f"{p}.self_attn.o_proj.weight"))
    bq = torch.tensor(hf.read_fp32(f"{p}.self_attn.q_proj.bias"))
    bk = torch.tensor(hf.read_fp32(f"{p}.self_attn.k_proj.bias"))
    bv = torch.tensor(hf.read_fp32(f"{p}.self_attn.v_proj.bias"))
    wg = torch.tensor(hf.read_fp32(f"{p}.mlp.gate_proj.weight"))
    wu = torch.tensor(hf.read_fp32(f"{p}.mlp.up_proj.weight"))
    wd = torch.tensor(hf.read_fp32(f"{p}.mlp.down_proj.weight"))

    xn = torch_rmsnorm(x, g1, eps)
    xk = xn[:1] if decode_pos is not None else xn
    seq_q = xn.shape[0]
    seq_k = xk.shape[0]

    q = F.linear(xn, wq, bq).view(seq_q, heads, head_dim).transpose(0, 1)
    k = F.linear(xk, wk, bk).view(seq_k, kv_heads, head_dim).transpose(0, 1)
    v = F.linear(xk, wv, bv).view(seq_k, kv_heads, head_dim).transpose(0, 1)

    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    fq = torch.outer(torch.tensor(pos_q, dtype=torch.float64), inv_freq)
    emb_q = torch.cat((fq, fq), dim=-1).float()
    cos_q = emb_q.cos().unsqueeze(0)
    sin_q = emb_q.sin().unsqueeze(0)
    fk = torch.outer(torch.tensor(pos_k, dtype=torch.float64), inv_freq)
    emb_k = torch.cat((fk, fk), dim=-1).float()
    cos_k = emb_k.cos().unsqueeze(0)
    sin_k = emb_k.sin().unsqueeze(0)

    qr = q * cos_q + torch_rotate_half(q) * sin_q
    kr = k * cos_k + torch_rotate_half(k) * sin_k

    newK = cacheK_t.clone()
    newV = cacheV_t.clone()
    if decode_pos is None:
        newK[:, :seq_k] = kr
        newV[:, :seq_k] = v
    else:
        newK[:, decode_pos] = kr[:, 0]
        newV[:, decode_pos] = v[:, 0]

    k_rep = newK.repeat_interleave(heads // kv_heads, dim=0)
    v_rep = newV.repeat_interleave(heads // kv_heads, dim=0)
    mask = torch.tensor(mask_np, dtype=torch.float32)
    attn_scores = torch.matmul(qr, k_rep.transpose(-1, -2)) / math.sqrt(head_dim) + mask
    attn_probs = torch.softmax(attn_scores, dim=-1)
    attn_out = torch.matmul(attn_probs, v_rep).transpose(0, 1).contiguous().view(seq_q, hidden)
    ya = x + F.linear(attn_out, wo)

    xm = torch_rmsnorm(ya, g2, eps)
    mlp_out = F.linear(F.silu(F.linear(xm, wg)) * F.linear(xm, wu), wd)
    y = ya + mlp_out
    return ya, y, newK, newV


def write_raws(tag, names, vals):
    paths = []
    for n, v in zip(names, vals):
        p = os.path.join(WORK, f"{tag}_{n}.raw")
        np.ascontiguousarray(v, dtype=np.float16).tofile(p)
        paths.append(p)
    return paths


def run_one_layer(hf, bin_fp, manifest, layer_idx, token_ids):
    cfg = manifest["config"]
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    half_dim = head_dim // 2
    lp = f"layers.{layer_idx}"

    # 真实 embedding 输入：prefill 8 个 token（pad 到 16）+ decode 2 个 token（pos=8, 9）
    embed = load_packed_tensor(bin_fp, manifest, "embed_tokens")
    if layer_idx > 0:
        # 单独抽后层时，用真实 token embedding 放大一点再过前几层？这里直接喂 token embedding 即可验证单层算子与 PyTorch 严格对齐
        pass
    x_prefill = np.zeros((la.SEQ_PAD, hidden), dtype=np.float16)
    x_prefill[:8] = embed[token_ids[:8]]
    x_dec1 = np.zeros((la.SEQ_PAD, hidden), dtype=np.float16)
    x_dec1[0] = embed[token_ids[8]]
    x_dec2 = np.zeros((la.SEQ_PAD, hidden), dtype=np.float16)
    x_dec2[0] = embed[token_ids[9]]

    c_scale = la.f16(np.array([[la.RMS_SCALE]], dtype=np.float32))
    c_eps = la.f16(np.array([[hidden * cfg["rms_norm_eps"] * la.RMS_SCALE * la.RMS_SCALE]], dtype=np.float32))
    rope_cos = load_packed_tensor(bin_fp, manifest, "rope.cos")
    rope_sin = load_packed_tensor(bin_fp, manifest, "rope.sin")

    g_attn = load_packed_tensor(bin_fp, manifest, f"{lp}.attn_norm.gamma_s")
    g_mlp = load_packed_tensor(bin_fp, manifest, f"{lp}.mlp_norm.gamma_s")
    wq = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.Wq")
    wk = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.Wk")
    wv = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.Wv")
    wo = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.Wo")
    bq = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.bq")
    bk = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.bk")
    bv = load_packed_tensor(bin_fp, manifest, f"{lp}.attn.bv")
    wg = load_packed_tensor(bin_fp, manifest, f"{lp}.mlp.Wg")
    wu = load_packed_tensor(bin_fp, manifest, f"{lp}.mlp.Wu")
    wd = load_packed_tensor(bin_fp, manifest, f"{lp}.mlp.Wd")

    # 如果是深层，先用 PyTorch 跑前 0..layer_idx-1 层得到真实分布的激活（prefill->decode1->decode2 共用 KV cache）
    if layer_idx > 0:
        cur_p = x_prefill.copy()
        cur_d1 = x_dec1.copy()
        cur_d2 = x_dec2.copy()
        m_pre = np.broadcast_to(la.causal_mask(16, 16, 16, 16, np.arange(16), np.arange(16)), (heads, 16, 16)).copy()
        m_d1 = np.broadcast_to(la.causal_mask(16, 16, 16, 16, np.full(16, 8), np.arange(16)), (heads, 16, 16)).copy()
        m_d2 = np.broadcast_to(la.causal_mask(16, 16, 16, 16, np.full(16, 9), np.arange(16)), (heads, 16, 16)).copy()
        for prev in range(layer_idx):
            ck0 = torch.zeros(kv_heads, 16, head_dim)
            cv0 = torch.zeros(kv_heads, 16, head_dim)
            _, yp, ck1, cv1 = torch_qwen_layer_step(hf, prev, cfg, cur_p, np.arange(16), np.arange(16), m_pre, ck0, cv0)
            _, yd1, ck2, cv2 = torch_qwen_layer_step(hf, prev, cfg, cur_d1, np.full(16, 8), [8], m_d1, ck1, cv1, decode_pos=8)
            _, yd2, _, _ = torch_qwen_layer_step(hf, prev, cfg, cur_d2, np.full(16, 9), [9], m_d2, ck2, cv2, decode_pos=9)
            cur_p = yp.numpy().astype(np.float16)
            cur_d1 = yd1.numpy().astype(np.float16)
            cur_d2 = yd2.numpy().astype(np.float16)
        x_prefill, x_dec1, x_dec2 = cur_p, cur_d1, cur_d2

    cacheK_np = np.zeros((kv_heads, la.SEQ_PAD, head_dim), dtype=np.float16)
    cacheV_np = np.zeros((kv_heads, la.SEQ_PAD, head_dim), dtype=np.float16)
    cacheK_t = torch.zeros(kv_heads, la.SEQ_PAD, head_dim)
    cacheV_t = torch.zeros(kv_heads, la.SEQ_PAD, head_dim)

    all_ok = True
    print(f"\n=== Layer {layer_idx} ===")
    for step, x_step, pos in [("prefill", x_prefill, None), ("decode1", x_dec1, 8), ("decode2", x_dec2, 9)]:
        if pos is None:
            pos_q = np.arange(16)
            pos_k = np.arange(16)
            cosQ = rope_cos[pos_q].reshape(1, 16, half_dim)
            sinQ = rope_sin[pos_q].reshape(1, 16, half_dim)
            cosK = cosQ
            sinK = sinQ
            mask = np.broadcast_to(la.causal_mask(16, 16, 16, 16, pos_q, pos_k), (heads, 16, 16)).copy()
            shapes = la.SHAPES_PREFILL
            real = np.arange(8)
        else:
            pos_q = np.full(16, pos)
            pos_k = np.array([pos])
            cosQ = np.broadcast_to(rope_cos[pos].reshape(1, 1, half_dim), (1, 16, half_dim)).copy()
            sinQ = np.broadcast_to(rope_sin[pos].reshape(1, 1, half_dim), (1, 16, half_dim)).copy()
            cosK = rope_cos[pos].reshape(1, 1, half_dim)
            sinK = rope_sin[pos].reshape(1, 1, half_dim)
            mask = np.broadcast_to(la.causal_mask(16, 16, 16, 16, pos_q, np.arange(16)), (heads, 16, 16)).copy()
            shapes = la.SHAPES_DECODE
            real = np.arange(1)

        tag = f"l{layer_idx}_{step}"
        attn_vals = [x_step, g_attn, c_eps, c_scale, wq, wk, wv, wo, bq, bk, bv, cosQ, sinQ, cosK, sinK, mask, cacheK_np, cacheV_np]
        attn_paths = write_raws(tag, la.ATTN_NAMES, attn_vals)
        addrs = la.arg_addrs(shapes)
        ck_path = os.path.join(WORK, f"{tag}_ck.raw")
        cv_path = os.path.join(WORK, f"{tag}_cv.raw")
        ya_path = os.path.join(WORK, f"{tag}_ya.raw")
        dumps = [(addrs[la.CACHE_K_IDX], 2 * 16 * head_dim * 2, ck_path),
                 (addrs[la.CACHE_V_IDX], 2 * 16 * head_dim * 2, cv_path)]
        cyc_a, hz_a = la.run_kernel(os.path.join(la.E2E, f"layer_attn_{step}.mlir"),
                                    os.path.join(WORK, f"{tag}_attn.easm"), attn_paths, dumps,
                                    ya_path, 16 * hidden * 2)
        ya_np = np.fromfile(ya_path, dtype=np.float16).reshape(16, hidden)
        kc_np = np.fromfile(ck_path, dtype=np.float16).reshape(kv_heads, 16, head_dim)
        vc_np = np.fromfile(cv_path, dtype=np.float16).reshape(kv_heads, 16, head_dim)

        mlp_vals = [ya_np, g_mlp, c_eps, c_scale, wg, wu, wd]
        mlp_paths = write_raws(f"{tag}_mlp", ["x", "gamma_s", "c_eps", "c_scale", "Wg", "Wu", "Wd"], mlp_vals)
        y_path = os.path.join(WORK, f"{tag}_y.raw")
        cyc_m, hz_m = la.run_kernel(os.path.join(la.E2E, "layer_mlp.mlir"),
                                    os.path.join(WORK, f"{tag}_mlp.easm"), mlp_paths, [],
                                    y_path, 16 * hidden * 2)
        y_np = np.fromfile(y_path, dtype=np.float16).reshape(16, hidden)

        with np.errstate(invalid="ignore"):
            ya_pt, y_pt, cacheK_t, cacheV_t = torch_qwen_layer_step(
                hf, layer_idx, cfg, x_step, pos_q, pos_k, mask, cacheK_t, cacheV_t, decode_pos=pos
            )
        cos_a, err_a = la.reduce_metrics(ya_np[real], ya_pt.numpy()[real])
        cos_y, err_y = la.reduce_metrics(y_np[real], y_pt.numpy()[real])
        max_x = float(np.max(np.abs(x_step[real].astype(np.float32))))
        max_ya = float(np.max(np.abs(ya_np[real].astype(np.float32))))
        max_y = float(np.max(np.abs(y_np[real].astype(np.float32))))
        has_bad = bool(np.isnan(y_np[real]).any() or np.isinf(y_np[real]).any())
        ok = (not has_bad) and hz_a and hz_m and cos_y >= la.TOL_COS and err_y < la.TOL_ERR
        all_ok &= ok
        print(
            f"  {step:<8} attn_cos={cos_a:.6f} attn_err={err_a:.3e} | "
            f"layer_cos={cos_y:.6f} layer_err={err_y:.3e} | "
            f"max|x|={max_x:.2f} max|ya|={max_ya:.2f} max|y|={max_y:.2f} | "
            f"hz={'ok' if hz_a and hz_m else 'HZ!'} cyc={cyc_a}+{cyc_m} "
            f"{'PASS' if ok else 'FAIL'}"
        )
        cacheK_np = kc_np.copy()
        cacheV_np = vc_np.copy()
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model/Qwen2.5-0.5B")
    ap.add_argument("--weights-dir", default="model/Qwen2.5-0.5B-eclipse")
    ap.add_argument("--layers", default="0,12,23")
    args = ap.parse_args()

    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(args.weights_dir, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    bin_path = os.path.join(args.weights_dir, manifest["weights_file"])

    # 10 个固定真实 token id（"Hello world, this is EclipseNPU test." 任意真实词元）
    token_ids = [9707, 1879, 11, 419, 374, 264, 1273, 449, 1296, 13]

    hf = cw.SafetensorsReader(args.model_dir)
    bin_fp = open(bin_path, "rb")
    try:
        all_ok = True
        for s in args.layers.split(","):
            all_ok &= run_one_layer(hf, bin_fp, manifest, int(s.strip()), token_ids)
        print("\nQWEN LAYER PARITY:", "ALL PASS" if all_ok else "SOME FAILED")
        return 0 if all_ok else 1
    finally:
        bin_fp.close()
        hf.close()


if __name__ == "__main__":
    sys.exit(main())
