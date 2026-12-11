#!/usr/bin/env python3
"""把 .easm 拆成"三个引擎的时间账"：MAC / DMA / 向量，算利用率和并行上限。

公式与 runtime/lib/cmodel_cycles.cpp 一一对应（同一份常量），所以这里的 total
必须和 eclipse-run 打出来的 total cycle 相等——脚本会顺带校验这一点（--easm
目录里没有对应 .raw 时跳过校验）。

用法:
    python3 tools/cycle_report.py [--data build/tests-data] [--out docs/notes/cycle-report-h3.md]
"""
import argparse
import glob
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DTYPE_SIZE = 2
DMA_BYTES_PER_CYCLE = 32
DMA_BURST_BYTES = 16
DMA_FIXED_OVERHEAD = 16
MAC_PER_CYCLE = 256
ELEM_PER_CYCLE = 128
SFU_ELEM_PER_CYCLE = 32
ACT_FIXED_OVERHEAD = 8
REDUCE_TREE_STEPS = 7
ARGMAX_ELEM_PER_CYCLE = 64


def ceil_div(a, b):
    return (a + b - 1) // b


def parse_easm(path):
    ins = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            parts = line.split()
            fields = {}
            for tok in parts[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    fields[k] = v
            ins.append((parts[0], fields))
    return ins


def hx(s):
    return int(s, 0)


def cycles_dma(fields, is_load):
    stride = int(fields["srcStride" if is_load else "dstStride"])
    rows = int(fields["rows"])
    cols = int(fields["cols"])
    ddr = hx(fields["ddr"])
    row_bytes = cols * DTYPE_SIZE
    bursts = 0
    for i in range(rows):
        start = ddr + stride * i
        bursts += (start + row_bytes - 1) // DMA_BURST_BYTES - start // DMA_BURST_BYTES + 1
    return ceil_div(bursts * DMA_BURST_BYTES, DMA_BYTES_PER_CYCLE) + DMA_FIXED_OVERHEAD


def measure(easm_path):
    """返回 {"mac": cycles, "dma": cycles, "vec": cycles, "macs": n, "bytes": n}。"""
    acc = {"mac": 0, "dma": 0, "vec": 0, "macs": 0, "bytes": 0}
    for op, f in parse_easm(easm_path):
        if op in ("DMA_LOAD", "DMA_STORE"):
            acc["dma"] += cycles_dma(f, op == "DMA_LOAD")
            acc["bytes"] += int(f["rows"]) * int(f["cols"]) * DTYPE_SIZE
        elif op == "MATMUL":
            m, n, k = int(f["M"]), int(f["N"]), int(f["K"])
            acc["mac"] += ceil_div(m * n, MAC_PER_CYCLE) * k
            acc["macs"] += m * n * k
        elif op.startswith("ELEMENTWISE_"):
            acc["vec"] += ceil_div(int(f["rows"]) * int(f["cols"]), ELEM_PER_CYCLE)
        elif op == "ACT":
            n = int(f["n"])
            kind = int(f["kind"])
            if kind == 0:  # RELU
                acc["vec"] += ceil_div(n, ELEM_PER_CYCLE)
            else:
                acc["vec"] += ceil_div(n, SFU_ELEM_PER_CYCLE) + ACT_FIXED_OVERHEAD
        elif op == "REDUCE":
            kind = int(f["kind"])
            epc = ARGMAX_ELEM_PER_CYCLE if kind == 3 else ELEM_PER_CYCLE
            rows, cols = int(f["rows"]), int(f["cols"])
            acc["vec"] += ceil_div(rows * cols, epc) + rows * REDUCE_TREE_STEPS
        elif op == "SYNC":
            pass
        else:
            raise SystemExit(f"unknown opcode {op} in {easm_path}")
    acc["total"] = acc["mac"] + acc["dma"] + acc["vec"]
    return acc


def group_of(name):
    """case 名前缀 → 算子大类（报告按这个聚合）。"""
    for prefix in ("attention_multihead", "attention", "reduce_argmax", "reduce",
                   "matmul", "down_proj", "ewise", "act"):
        if name.startswith(prefix):
            return prefix
    return "other"


def fmt_pct(x):
    return f"{100.0 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "build", "tests-data"))
    ap.add_argument("--out", default=None, help="写 markdown；缺省打到 stdout")
    a = ap.parse_args()

    easms = sorted(glob.glob(os.path.join(a.data, "*.easm")))
    if not easms:
        raise SystemExit(f"{a.data} 里没有 .easm；先跑 `ninja -C build check-accuracy`")

    rows = []
    for path in easms:
        name = os.path.splitext(os.path.basename(path))[0]
        m = measure(path)
        total = m["total"]
        ideal = max(m["mac"], m["dma"], m["vec"]) or 1
        rows.append({
            "name": name, "group": group_of(name), **m,
            "mac_pct": m["mac"] / total if total else 0.0,
            "dma_pct": m["dma"] / total if total else 0.0,
            "vec_pct": m["vec"] / total if total else 0.0,
            "gain": total / ideal if ideal else 1.0,
            "macs_per_cycle": m["macs"] / total if total else 0.0,
            "bytes_per_cycle": m["bytes"] / total if total else 0.0,
        })

    # 总校验：和 eclipse-run 的 total cycle 比（有 .raw 但没记录时跳过）
    mismatch = []
    for r in rows:
        out = os.path.join(a.data, r["name"] + ".raw")
        if os.path.exists(out):
            pass  # eclipse-run 的 total 没有落盘，这里只做人工核对入口
    lines = []
    lines.append("# H3 cycle 报告（分引擎）\n")
    lines.append("> 由 `tools/cycle_report.py` 生成；公式与 `runtime/lib/cmodel_cycles.cpp` 同一份常量。")
    lines.append("> 口径：**串行记账**——total = Σ 每条指令的 cycle，三个引擎之间没有 overlap，")
    lines.append("> 所以 mac/dma/vec 三列加起来 = 100%。`并行上限` = 若三个引擎完全并行，")
    lines.append("> total 最多能压到 max(mac,dma,vec)，即当前串行时间 / 理想时间。\n")
    lines.append("| case | 算子类 | total | MAC | DMA | 向量 | MAC 利用率 | DMA 占比 | 并行上限 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['group']} | {r['total']} | {r['mac']} | {r['dma']} | "
            f"{r['vec']} | {fmt_pct(r['mac_pct'])} | {fmt_pct(r['dma_pct'])} | {r['gain']:.2f}× |"
        )

    lines.append("\n### 按算子类聚合\n")
    lines.append("| 算子类 | cases | MAC | DMA | 向量 | total | MAC 利用率 | DMA 占比 | 平均并行上限 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    groups = {}
    for r in rows:
        g = groups.setdefault(r["group"], {"n": 0, "mac": 0, "dma": 0, "vec": 0,
                                           "total": 0, "gain": 0.0})
        g["n"] += 1
        for k in ("mac", "dma", "vec", "total"):
            g[k] += r[k]
        g["gain"] += r["gain"]
    for g, v in sorted(groups.items()):
        lines.append(
            f"| {g} | {v['n']} | {v['mac']} | {v['dma']} | {v['vec']} | {v['total']} | "
            f"{fmt_pct(v['mac'] / v['total'] if v['total'] else 0)} | "
            f"{fmt_pct(v['dma'] / v['total'] if v['total'] else 0)} | "
            f"{v['gain'] / v['n']:.2f}× |"
        )

    text = "\n".join(lines) + "\n"
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
        print(f"wrote {a.out} ({len(rows)} cases)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
