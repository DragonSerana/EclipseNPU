#!/usr/bin/env python3
"""生成 Qwen2.5-0.5B 正式 DDR 静态布局表（layout.json）。

分区基址与对齐规则直接从 runtime/include/eclipse_isa.h 解析，避免 C++ / Python 双份硬编码。
同时校验权重、KV cache、激活缓冲之间无重叠、不越界。

用法:
  python3 tools/plan_ddr_layout.py \
      --weights-dir model/Qwen2.5-0.5B-eclipse \
      --max-seq 256 \
      --prefill-seq 128
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISA_H = os.path.join(ROOT, "runtime", "include", "eclipse_isa.h")


def parse_isa_constants(path=ISA_H):
    vals = {}
    pat = re.compile(r"constexpr\s+uint32_t\s+(\w+)\s*=\s*([^;]+);")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("//", 1)[0]
            m = pat.search(line)
            if not m:
                continue
            name, expr = m.group(1), m.group(2).strip()
            try:
                vals[name] = int(eval(expr, {"__builtins__": {}}, vals))
            except Exception:
                continue
    required = (
        "DDR_ADDR", "DDR_SIZE",
        "DDR_CMD_BASE", "DDR_CMD_SIZE",
        "DDR_WEIGHT_BASE", "DDR_WEIGHT_SIZE",
        "DDR_KV_BASE", "DDR_KV_SIZE",
        "DDR_ACT_BASE", "DDR_ACT_SIZE",
        "DDR_ALIGN_BYTES",
    )
    missing = [k for k in required if k not in vals]
    if missing:
        raise RuntimeError(f"{path} 缺少 DDR 分区常量：{missing}")
    return vals


def align_up(n, align):
    return (n + align - 1) // align * align


def check_range(name, addr, nbytes, limit_base, limit_size):
    end = addr + nbytes
    if addr < limit_base or end > limit_base + limit_size:
        raise ValueError(
            f"{name} [0x{addr:x}, 0x{end:x}) 越出分区 "
            f"[0x{limit_base:x}, 0x{limit_base + limit_size:x})"
        )


def plan(weights_dir, max_seq, prefill_seq, out_path):
    c = parse_isa_constants()
    align = c["DDR_ALIGN_BYTES"]

    manifest_path = os.path.join(weights_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    cfg = manifest["config"]

    hidden = int(cfg["hidden_size"])
    num_layers = int(cfg["num_hidden_layers"])
    kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])

    # 1. 权重常驻区：整个 weights.bin 一次加载到 DDR_WEIGHT_BASE
    total_w = int(manifest["total_bytes"])
    check_range("weights.bin", c["DDR_WEIGHT_BASE"], total_w, c["DDR_WEIGHT_BASE"], c["DDR_WEIGHT_SIZE"])
    weights = {}
    for name, info in manifest["tensors"].items():
        addr = c["DDR_WEIGHT_BASE"] + int(info["offset"])
        nbytes = int(info["nbytes"])
        check_range(f"weight:{name}", addr, nbytes, c["DDR_WEIGHT_BASE"], c["DDR_WEIGHT_SIZE"])
        entry = {
            "addr": addr,
            "addr_hex": f"0x{addr:08x}",
            "nbytes": nbytes,
            "shape": info["shape"],
            "dtype": info["dtype"],
        }
        if "alias_of" in info:
            entry["alias_of"] = info["alias_of"]
        weights[name] = entry

    # 2. KV Cache 区：每层固定 cacheK / cacheV 槽位（[kv_heads, max_seq, head_dim] fp16）
    kv_cur = c["DDR_KV_BASE"]
    kv_bytes = kv_heads * max_seq * head_dim * 2
    kv_stride = max(align, align_up(kv_bytes, align))
    kv_cache = {}
    for i in range(num_layers):
        k_addr = kv_cur
        v_addr = kv_cur + kv_stride
        check_range(f"layers.{i}.cacheK", k_addr, kv_bytes, c["DDR_KV_BASE"], c["DDR_KV_SIZE"])
        check_range(f"layers.{i}.cacheV", v_addr, kv_bytes, c["DDR_KV_BASE"], c["DDR_KV_SIZE"])
        kv_cache[f"layers.{i}.cacheK"] = {
            "addr": k_addr, "addr_hex": f"0x{k_addr:08x}",
            "nbytes": kv_bytes, "shape": [kv_heads, max_seq, head_dim], "dtype": "fp16",
        }
        kv_cache[f"layers.{i}.cacheV"] = {
            "addr": v_addr, "addr_hex": f"0x{v_addr:08x}",
            "nbytes": kv_bytes, "shape": [kv_heads, max_seq, head_dim], "dtype": "fp16",
        }
        kv_cur += 2 * kv_stride

    # 3. 激活与临时工作区：24 层乒乓复用 hidden_a/b，中间张量复用 scratch
    act_cur = c["DDR_ACT_BASE"]
    activations = {}

    def alloc_act(name, shape, elem_bytes=2, dtype="fp16"):
        nonlocal act_cur
        n = 1
        for d in shape:
            n *= int(d)
        nbytes = n * elem_bytes
        addr = act_cur
        check_range(name, addr, nbytes, c["DDR_ACT_BASE"], c["DDR_ACT_SIZE"])
        activations[name] = {
            "addr": addr, "addr_hex": f"0x{addr:08x}",
            "nbytes": nbytes, "shape": list(shape), "dtype": dtype,
        }
        act_cur += max(align, align_up(nbytes, align))
        return addr

    seq_pad = align_up(prefill_seq, 16)
    alloc_act("c_eps", [1, 1])
    alloc_act("c_scale", [1, 1])
    alloc_act("hidden_a", [seq_pad, hidden])
    alloc_act("hidden_b", [seq_pad, hidden])
    alloc_act("final_norm_out", [seq_pad, hidden])
    alloc_act("logits_last", [1, vocab_size])
    alloc_act("argmax_val", [1, 1])
    alloc_act("argmax_idx", [1, 1], elem_bytes=4, dtype="u32")
    # 整层 scratch 基址（24 层复用同一片区域，预留 64 MiB）
    scratch_base = act_cur
    scratch_size = 64 * 1024 * 1024
    check_range("layer_scratch", scratch_base, scratch_size, c["DDR_ACT_BASE"], c["DDR_ACT_SIZE"])
    activations["layer_scratch"] = {
        "addr": scratch_base, "addr_hex": f"0x{scratch_base:08x}",
        "nbytes": scratch_size, "shape": [scratch_size], "dtype": "raw",
    }
    act_end = scratch_base + scratch_size

    layout = {
        "format": "eclipse-ddr-layout-v1",
        "weights_file": manifest["weights_file"],
        "weights_bytes": total_w,
        "max_seq": max_seq,
        "prefill_seq": seq_pad,
        "align_bytes": align,
        "partitions": {
            "cmd": {"base": f"0x{c['DDR_CMD_BASE']:08x}", "size": c["DDR_CMD_SIZE"]},
            "weights": {"base": f"0x{c['DDR_WEIGHT_BASE']:08x}", "size": c["DDR_WEIGHT_SIZE"], "used": total_w},
            "kv_cache": {"base": f"0x{c['DDR_KV_BASE']:08x}", "size": c["DDR_KV_SIZE"], "used": kv_cur - c["DDR_KV_BASE"]},
            "activations": {"base": f"0x{c['DDR_ACT_BASE']:08x}", "size": c["DDR_ACT_SIZE"], "used": act_end - c["DDR_ACT_BASE"]},
        },
        "weights": weights,
        "kv_cache": kv_cache,
        "activations": activations,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, indent=2)

    print(f"wrote {out_path}")
    for k, v in layout["partitions"].items():
        used = v.get("used", 0)
        print(f"  {k:<12} base={v['base']} size={v['size']/1048576:6.1f} MiB used={used/1048576:6.2f} MiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="model/Qwen2.5-0.5B-eclipse")
    ap.add_argument("--max-seq", type=int, default=256)
    ap.add_argument("--prefill-seq", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = args.out or os.path.join(args.weights_dir, "layout.json")
    plan(args.weights_dir, args.max_seq, args.prefill_seq, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
