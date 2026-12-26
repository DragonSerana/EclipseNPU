#!/usr/bin/env python3
"""将 HuggingFace Qwen2.5-0.5B safetensors 转为 EclipseNPU 权重包。

输出（默认）：
  <out-dir>/weights.bin     单个对齐打包的 fp16 二进制文件
  <out-dir>/manifest.json   超参、张量表（name/shape/dtype/offset/nbytes）与统计

说明：
- 纯标准库读取 safetensors，BF16 -> FP32 无损转换后做预处理，最后一次舍入到 FP16。
- tie_word_embeddings=true 时 lm_head 直接复用 model.embed_tokens.weight 的 offset。
- RoPE 采用 Q1/Q2 拆两半法（不需要 Wqs/Wks/bqs/bks），预计算 cos/sin [max_pos, head_dim//2]。
- Q 的 attention scale = 1/sqrt(head_dim) 同时折进 Wq 和 bq。
- RMSNorm 沿用 kernel 约定：gamma_s = gamma * sqrt(hidden)，c_eps = [[hidden * eps]]。

用法：
  python3 tools/convert_weights.py --model-dir model/Qwen2.5-0.5B --out-dir model/Qwen2.5-0.5B-eclipse
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np

ALIGN_BYTES = 4096


def align_up(n, align=ALIGN_BYTES):
    return (n + align - 1) // align * align


def bf16_bytes_to_fp32(raw, shape):
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def fp16_bytes_to_fp32(raw, shape):
    return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)


def fp32_bytes_to_fp32(raw, shape):
    return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()


class SafetensorsReader:
    """只读 safetensors 文件（支持单文件或 model.safetensors.index.json 分片）。"""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        index_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")
        self.tensor_map = {}
        self.files = {}

        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shards = sorted(set(idx["weight_map"].values()))
            for shard in shards:
                self._open_shard(os.path.join(model_dir, shard))
        elif os.path.isfile(single_path):
            self._open_shard(single_path)
        else:
            raise FileNotFoundError(
                f"找不到 safetensors 文件：{single_path} 或 {index_path}"
            )

    def _open_shard(self, path):
        fp = open(path, "rb")
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        self.files[path] = fp
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            self.tensor_map[name] = (
                path,
                data_offset + start,
                end - start,
                info["dtype"],
                tuple(info["shape"]),
            )

    def keys(self):
        return sorted(self.tensor_map.keys())

    def has(self, name):
        return name in self.tensor_map

    def read_fp32(self, name):
        path, offset, nbytes, dtype, shape = self.tensor_map[name]
        fp = self.files[path]
        fp.seek(offset)
        raw = fp.read(nbytes)
        if len(raw) != nbytes:
            raise IOError(f"读取 {name} 字节数不足：{len(raw)} != {nbytes}")
        if dtype == "BF16":
            return bf16_bytes_to_fp32(raw, shape)
        if dtype == "F16":
            return fp16_bytes_to_fp32(raw, shape)
        if dtype == "F32":
            return fp32_bytes_to_fp32(raw, shape)
        raise ValueError(f"不支持的 dtype：{dtype}（tensor={name}）")

    def close(self):
        for fp in self.files.values():
            fp.close()
        self.files.clear()


def to_fp16(arr):
    return np.ascontiguousarray(np.asarray(arr, dtype=np.float32).astype(np.float16))


def rope_cos_sin_half(max_pos, head_dim, theta):
    """Q1/Q2 拆两半法使用的 cos/sin 表，shape=[max_pos, head_dim//2]。"""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = np.outer(np.arange(max_pos, dtype=np.float64), inv_freq)
    return to_fp16(np.cos(freqs)), to_fp16(np.sin(freqs))


class BinPacker:
    def __init__(self, out_path, align=ALIGN_BYTES):
        self.out_path = out_path
        self.align = align
        self.fp = open(out_path, "wb")
        self.offset = 0
        self.tensors = {}
        self.stats = {}

    def add(self, name, arr_fp16):
        arr = np.ascontiguousarray(arr_fp16, dtype=np.float16)
        raw = arr.tobytes()
        pad = align_up(self.offset, self.align) - self.offset
        if pad:
            self.fp.write(b"\x00" * pad)
            self.offset += pad
        off = self.offset
        self.fp.write(raw)
        self.offset += len(raw)

        f32 = arr.astype(np.float32)
        max_abs = float(np.max(np.abs(f32))) if f32.size else 0.0
        has_inf = bool(np.isinf(f32).any())
        has_nan = bool(np.isnan(f32).any())

        self.tensors[name] = {
            "offset": off,
            "nbytes": len(raw),
            "shape": list(arr.shape),
            "dtype": "fp16",
        }
        self.stats[name] = {
            "max_abs": max_abs,
            "has_inf": has_inf,
            "has_nan": has_nan,
        }
        if has_inf or has_nan:
            raise ValueError(f"张量 {name} 转换 fp16 后出现 inf/nan (max_abs={max_abs})")
        return off

    def alias(self, new_name, target_name):
        if target_name not in self.tensors:
            raise KeyError(f"alias 目标不存在：{target_name}")
        info = dict(self.tensors[target_name])
        info["alias_of"] = target_name
        self.tensors[new_name] = info

    def close(self):
        self.fp.close()


def convert(model_dir, out_dir, max_pos, align):
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    vocab_size = int(cfg["vocab_size"])
    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    tie_emb = bool(cfg.get("tie_word_embeddings", False))
    head_dim = hidden // num_heads
    if hidden % num_heads != 0 or head_dim % 2 != 0:
        raise ValueError(f"非法 head_dim: hidden={hidden}, heads={num_heads}")
    scale = 1.0 / math.sqrt(head_dim)
    sqrt_hidden = math.sqrt(hidden)

    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "weights.bin")
    manifest_path = os.path.join(out_dir, "manifest.json")

    reader = SafetensorsReader(model_dir)
    packer = BinPacker(bin_path, align=align)
    try:
        # 全局张量
        embed = reader.read_fp32("model.embed_tokens.weight")
        assert embed.shape == (vocab_size, hidden), embed.shape
        packer.add("embed_tokens", to_fp16(embed))

        if tie_emb:
            packer.alias("lm_head", "embed_tokens")
        else:
            lm_head = reader.read_fp32("lm_head.weight")
            assert lm_head.shape == (vocab_size, hidden), lm_head.shape
            packer.add("lm_head", to_fp16(lm_head))

        norm_w = reader.read_fp32("model.norm.weight")
        assert norm_w.shape == (hidden,), norm_w.shape
        packer.add("final_norm.gamma_s", to_fp16((norm_w * sqrt_hidden).reshape(1, hidden)))
        packer.add("c_eps", to_fp16(np.array([[hidden * eps]], dtype=np.float32)))

        cos_half, sin_half = rope_cos_sin_half(max_pos, head_dim, rope_theta)
        packer.add("rope.cos", cos_half)
        packer.add("rope.sin", sin_half)

        # 逐层转换
        global_max = 0.0
        global_max_name = ""
        for i in range(num_layers):
            p = f"model.layers.{i}"
            lp = f"layers.{i}"

            g_attn = reader.read_fp32(f"{p}.input_layernorm.weight")
            g_mlp = reader.read_fp32(f"{p}.post_attention_layernorm.weight")
            packer.add(f"{lp}.attn_norm.gamma_s", to_fp16((g_attn * sqrt_hidden).reshape(1, hidden)))
            packer.add(f"{lp}.mlp_norm.gamma_s", to_fp16((g_mlp * sqrt_hidden).reshape(1, hidden)))

            # QKV: HF [out, in] -> 项目 head-major [heads, in, head_dim]
            wq_raw = reader.read_fp32(f"{p}.self_attn.q_proj.weight")
            wk_raw = reader.read_fp32(f"{p}.self_attn.k_proj.weight")
            wv_raw = reader.read_fp32(f"{p}.self_attn.v_proj.weight")
            wo_raw = reader.read_fp32(f"{p}.self_attn.o_proj.weight")

            wq = wq_raw.reshape(num_heads, head_dim, hidden).transpose(0, 2, 1) * scale
            wk = wk_raw.reshape(num_kv_heads, head_dim, hidden).transpose(0, 2, 1)
            wv = wv_raw.reshape(num_kv_heads, head_dim, hidden).transpose(0, 2, 1)
            # o_proj: HF [hidden, num_heads*head_dim] -> [heads, head_dim, hidden]
            wo = wo_raw.reshape(hidden, num_heads, head_dim).transpose(1, 2, 0)

            packer.add(f"{lp}.attn.Wq", to_fp16(wq))
            packer.add(f"{lp}.attn.Wk", to_fp16(wk))
            packer.add(f"{lp}.attn.Wv", to_fp16(wv))
            packer.add(f"{lp}.attn.Wo", to_fp16(wo))

            # QKV bias（o_proj 无 bias）
            q_bias_name = f"{p}.self_attn.q_proj.bias"
            if reader.has(q_bias_name):
                bq = reader.read_fp32(q_bias_name).reshape(num_heads, 1, head_dim) * scale
                bk = reader.read_fp32(f"{p}.self_attn.k_proj.bias").reshape(num_kv_heads, 1, head_dim)
                bv = reader.read_fp32(f"{p}.self_attn.v_proj.bias").reshape(num_kv_heads, 1, head_dim)
                packer.add(f"{lp}.attn.bq", to_fp16(bq))
                packer.add(f"{lp}.attn.bk", to_fp16(bk))
                packer.add(f"{lp}.attn.bv", to_fp16(bv))
                has_qkv_bias = True
            else:
                has_qkv_bias = False

            # MLP: HF [out, in] -> [in, out]
            wg = reader.read_fp32(f"{p}.mlp.gate_proj.weight").T
            wu = reader.read_fp32(f"{p}.mlp.up_proj.weight").T
            wd = reader.read_fp32(f"{p}.mlp.down_proj.weight").T
            assert wg.shape == (hidden, inter)
            assert wu.shape == (hidden, inter)
            assert wd.shape == (inter, hidden)
            packer.add(f"{lp}.mlp.Wg", to_fp16(wg))
            packer.add(f"{lp}.mlp.Wu", to_fp16(wu))
            packer.add(f"{lp}.mlp.Wd", to_fp16(wd))

            for tname in list(packer.stats.keys()):
                if tname.startswith(f"{lp}.") and packer.stats[tname]["max_abs"] > global_max:
                    global_max = packer.stats[tname]["max_abs"]
                    global_max_name = tname

        total_bytes = packer.offset
        manifest = {
            "format": "eclipse-weights-v1",
            "source_model": os.path.basename(os.path.abspath(model_dir)),
            "weights_file": "weights.bin",
            "total_bytes": total_bytes,
            "align_bytes": align,
            "config": {
                "hidden_size": hidden,
                "intermediate_size": inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
                "rms_norm_eps": eps,
                "rope_theta": rope_theta,
                "max_pos": max_pos,
                "tie_word_embeddings": tie_emb,
                "has_qkv_bias": has_qkv_bias,
                "q_scale": scale,
                "gamma_scale": sqrt_hidden,
                "rope_layout": "split_half_cos_sin",
            },
            "tensors": packer.tensors,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"wrote {bin_path} ({total_bytes / (1024 * 1024):.2f} MiB)")
        print(f"wrote {manifest_path} ({len(packer.tensors)} entries, tie_emb={tie_emb}, qkv_bias={has_qkv_bias})")
        print(f"layer weight max|w| = {global_max:.4f} ({global_max_name})")
        top_norm = max(
            ((v["max_abs"], k) for k, v in packer.stats.items() if "gamma_s" in k),
            default=(0.0, ""),
        )
        print(f"gamma_s max|w| = {top_norm[0]:.4f} ({top_norm[1]})")
    finally:
        packer.close()
        reader.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="model/Qwen2.5-0.5B")
    ap.add_argument("--out-dir", default="model/Qwen2.5-0.5B-eclipse")
    ap.add_argument("--max-pos", type=int, default=256)
    ap.add_argument("--align", type=int, default=ALIGN_BYTES)
    args = ap.parse_args()
    convert(args.model_dir, args.out_dir, args.max_pos, args.align)
    return 0


if __name__ == "__main__":
    sys.exit(main())
