#!/usr/bin/env python3
"""Static hazard checker for EclipseNPU v0.3 .easm traces.

Checks RAW/WAR/WAW hazards across UB / L0A / L0B / L0C / DDR using
per-engine queues (DMA / MTE / CUBE / VEC) and happens-before edges from
SET_EVENT / WAIT_EVENT and global SYNC / HALT barriers.
Also validates ELEMENTWISE_* and CAST in-place overlap rules.
"""

import math
import sys

UB_BASE, UB_SIZE = 0x10000000, 0x00080000
L0A_BASE, L0A_SIZE = 0x10080000, 0x00010000
L0B_BASE, L0B_SIZE = 0x10090000, 0x00010000
L0C_BASE, L0C_SIZE = 0x100A0000, 0x00010000

ENGINE_OF = {
    "DMA_LOAD": "DMA",
    "DMA_STORE": "DMA",
    "MTE_LOAD": "MTE",
    "FIXPIPE_STORE": "MTE",
    "MATMUL": "CUBE",
    "ELEMENTWISE_ADD": "VEC",
    "ELEMENTWISE_SUB": "VEC",
    "ELEMENTWISE_MUL": "VEC",
    "ELEMENTWISE_DIV": "VEC",
    "RELU": "VEC",
    "EXP": "VEC",
    "RSQRT": "VEC",
    "RCP": "VEC",
    "REDUCE": "VEC",
    "CAST": "VEC",
}


def die(message):
    print(f"error: {message}", file=sys.stderr)
    sys.exit(1)


def ceil_div(a, b):
    return (a + b - 1) // b


def dtype_bytes(dt):
    return 4 if dt == "fp32" else (1 if dt == "int8" else 2)


def parse_int(text):
    return int(text, 0)


def strip_comment(line):
    cut = len(line)
    for tok in ("#", "//"):
        idx = line.find(tok)
        if idx != -1 and idx < cut:
            cut = idx
    return line[:cut].strip()


def tile_ranges(base, rows, row_bytes, stride):
    if rows == 0 or row_bytes == 0:
        return []
    return [(base + r * stride, base + r * stride + row_bytes) for r in range(rows)]


def ranges_overlap(a_ranges, b_ranges):
    for a0, a1 in a_ranges:
        for b0, b1 in b_ranges:
            if a0 < b1 and b0 < a1:
                return True
    return False


def parse_easm(path):
    instructions = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = strip_comment(raw)
            if not line:
                continue
            parts = line.split()
            op = parts[0]
            fields = {}
            for part in parts[1:]:
                if "=" in part:
                    key, value = part.split("=", 1)
                    fields[key] = value
            instructions.append((line_no, op, fields))
    return instructions


def parse_accesses(op, f):
    """Return (reads, writes, inline_errors)."""
    reads, writes, errs = [], [], []

    if op in ("DMA_LOAD", "DMA_STORE"):
        local = parse_int(f["local"])
        ddr = parse_int(f["ddr"])
        rows = parse_int(f["rows"])
        row_bytes = parse_int(f["rowBytes"])
        src_stride = parse_int(f["srcStride"])
        dst_stride = parse_int(f["dstStride"])
        if op == "DMA_LOAD":
            reads.append(("DDR", tile_ranges(ddr, rows, row_bytes, src_stride)))
            writes.append(("LOCAL", tile_ranges(local, rows, row_bytes, dst_stride)))
        else:
            reads.append(("UB", tile_ranges(local, rows, row_bytes, src_stride)))
            writes.append(("DDR", tile_ranges(ddr, rows, row_bytes, dst_stride)))

    elif op == "MTE_LOAD":
        dst = parse_int(f["dst"])
        src = parse_int(f["src"])
        rows = parse_int(f["rows"])
        cols = parse_int(f["cols"])
        src_stride = parse_int(f.get("srcStride", "0")) or (cols * 2)
        reads.append(("UB", tile_ranges(src, rows, cols * 2, src_stride)))
        m1 = ceil_div(rows, 16)
        k1 = ceil_div(cols, 16)
        writes.append(("L0", [(dst, dst + m1 * k1 * 512)]))

    elif op == "FIXPIPE_STORE":
        dst = parse_int(f["dst"])
        src = parse_int(f["src"])
        rows = parse_int(f["rows"])
        cols = parse_int(f["cols"])
        dst_dt = f.get("dstDtype", "fp16")
        dst_eb = dtype_bytes(dst_dt)
        dst_stride = parse_int(f.get("dstStride", "0")) or (cols * dst_eb)
        m1 = ceil_div(rows, 16)
        n1 = ceil_div(cols, 16)
        reads.append(("L0C", [(src, src + m1 * n1 * 1024)]))
        bias = parse_int(f.get("bias", "0"))
        if bias:
            b_eb = dtype_bytes(f.get("biasDtype", "fp16"))
            reads.append(("bias", [(bias, bias + cols * b_eb)]))
        writes.append(("UB", tile_ranges(dst, rows, cols * dst_eb, dst_stride)))

    elif op == "MATMUL":
        dst = parse_int(f["dst"])
        lhs = parse_int(f["lhs"])
        rhs = parse_int(f["rhs"])
        m = parse_int(f["M"])
        n = parse_int(f["N"])
        k = parse_int(f["K"])
        acc = parse_int(f.get("acc", "0"))
        m1, n1, k1 = ceil_div(m, 16), ceil_div(n, 16), ceil_div(k, 16)
        reads.append(("L0A", [(lhs, lhs + m1 * k1 * 512)]))
        reads.append(("L0B", [(rhs, rhs + k1 * n1 * 512)]))
        if acc:
            reads.append(("L0C", [(dst, dst + m1 * n1 * 1024)]))
        writes.append(("L0C", [(dst, dst + m1 * n1 * 1024)]))

    elif op in (
        "ELEMENTWISE_ADD",
        "ELEMENTWISE_SUB",
        "ELEMENTWISE_MUL",
        "ELEMENTWISE_DIV",
    ):
        dst = parse_int(f["dst"])
        lhs = parse_int(f["lhs"])
        rows = parse_int(f["rows"])
        cols = parse_int(f["cols"])
        eb = dtype_bytes(f.get("dtype", "fp16"))
        io_bytes = rows * cols * eb
        reads.append(("lhs", [(lhs, lhs + io_bytes)]))
        if dst != lhs and ranges_overlap([(dst, dst + io_bytes)], [(lhs, lhs + io_bytes)]):
            errs.append(f"{op}: illegal partial overlap between dst and lhs")
        if "imm" not in f:
            rhs = parse_int(f["rhs"])
            blk = parse_int(f["blk"])
            stride = parse_int(f["stride"])
            rhs_elems = blk if stride == 0 else ((rows - 1) * stride + blk)
            rhs_bytes = rhs_elems * eb
            reads.append(("rhs", [(rhs, rhs + rhs_bytes)]))
            no_bcast = (blk == cols and stride == cols)
            if ranges_overlap([(dst, dst + io_bytes)], [(rhs, rhs + rhs_bytes)]):
                if not (no_bcast and dst == rhs):
                    errs.append(f"{op}: illegal overlap between dst and rhs")
        writes.append(("dst", [(dst, dst + io_bytes)]))

    elif op in ("RELU", "EXP", "RSQRT", "RCP"):
        dst = parse_int(f["dst"])
        src = parse_int(f["src"])
        n = parse_int(f["n"])
        eb = dtype_bytes(f.get("dtype", "fp16"))
        reads.append(("src", [(src, src + n * eb)]))
        writes.append(("dst", [(dst, dst + n * eb)]))

    elif op == "REDUCE":
        dst = parse_int(f["dst"])
        src = parse_int(f["src"])
        rows = parse_int(f["rows"])
        cols = parse_int(f["cols"])
        kind = f["kind"]
        src_eb = dtype_bytes(f.get("dtype", "fp16"))
        dst_eb = dtype_bytes(f.get("dstDtype", f.get("dtype", "fp16")))
        reads.append(("src", [(src, src + rows * cols * src_eb)]))
        writes.append(("dst", [(dst, dst + rows * dst_eb)]))
        if kind == "ARGMAX" or kind == "3":
            idx = parse_int(f["idx"])
            writes.append(("idx", [(idx, idx + rows * 4)]))

    elif op == "CAST":
        dst = parse_int(f["dst"])
        src = parse_int(f["src"])
        n = parse_int(f["n"])
        s_eb = dtype_bytes(f["srcDtype"])
        d_eb = dtype_bytes(f["dstDtype"])
        if ranges_overlap([(dst, dst + n * d_eb)], [(src, src + n * s_eb)]):
            errs.append("CAST: src and dst must not overlap")
        reads.append(("src", [(src, src + n * s_eb)]))
        writes.append(("dst", [(dst, dst + n * d_eb)]))

    else:
        die(f"unknown opcode: {op}")

    return reads, writes, errs


def main():
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <trace.easm>", file=sys.stderr)
        return 2

    instructions = parse_easm(sys.argv[1])
    # 记录每条后端指令: (idx, op, eng, reads, writes)
    events = []
    # hb[a] = set of instruction indices strictly happening-before a
    hb_by_eng = {e: set() for e in ("DMA", "MTE", "CUBE", "VEC")}
    last_of_eng = {e: None for e in ("DMA", "MTE", "CUBE", "VEC")}
    event_slots = {}  # event_id -> set of instruction indices that happen-before SET_EVENT
    all_seen = set()
    violations = []

    for idx, (line_no, op, fields) in enumerate(instructions, start=1):
        if op == "NOP":
            continue
        if op in ("SYNC", "HALT"):
            for e in hb_by_eng:
                hb_by_eng[e] = set(all_seen)
                last_of_eng[e] = None
            event_slots.clear()
            continue
        if op == "SET_EVENT":
            eng = fields["engine"]
            ev = parse_int(fields["event"])
            if ev in event_slots:
                violations.append(
                    f"line {line_no} (SET_EVENT): event {ev} set twice before WAIT"
                )
            snap = set(hb_by_eng[eng])
            if last_of_eng[eng] is not None:
                snap.add(last_of_eng[eng])
            event_slots[ev] = snap
            continue
        if op == "WAIT_EVENT":
            eng = fields["engine"]
            ev = parse_int(fields["event"])
            if ev not in event_slots:
                violations.append(
                    f"line {line_no} (WAIT_EVENT): waiting on unset event {ev}"
                )
            else:
                hb_by_eng[eng] |= event_slots.pop(ev)
            continue

        eng = ENGINE_OF.get(op)
        if eng is None:
            die(f"line {line_no}: unknown opcode: {op}")

        reads, writes, inline_errs = parse_accesses(op, fields)
        for msg in inline_errs:
            violations.append(f"line {line_no}: {msg}")

        # 当前指令的 happens-before 前驱集合（同队列前一条已经包含在 hb_by_eng[eng]）
        cur_hb = set(hb_by_eng[eng])
        if last_of_eng[eng] is not None:
            cur_hb.add(last_of_eng[eng])

        # 与所有不在 cur_hb 中的已发射指令检查竞争
        for p_idx, p_line, p_op, p_reads, p_writes in events:
            if p_idx in cur_hb:
                continue
            for r_name, r_rng in reads:
                for pw_name, pw_rng in p_writes:
                    if ranges_overlap(r_rng, pw_rng):
                        violations.append(
                            f"line {line_no} ({op}) read {r_name} conflicts with "
                            f"line {p_line} ({p_op}) write {pw_name}: RAW"
                        )
            for w_name, w_rng in writes:
                for pr_name, pr_rng in p_reads:
                    if ranges_overlap(w_rng, pr_rng):
                        violations.append(
                            f"line {line_no} ({op}) write {w_name} conflicts with "
                            f"line {p_line} ({p_op}) read {pr_name}: WAR"
                        )
                for pw_name, pw_rng in p_writes:
                    if ranges_overlap(w_rng, pw_rng):
                        violations.append(
                            f"line {line_no} ({op}) write {w_name} conflicts with "
                            f"line {p_line} ({p_op}) write {pw_name}: WAW"
                        )

        events.append((idx, line_no, op, reads, writes))
        all_seen.add(idx)
        hb_by_eng[eng] = cur_hb
        last_of_eng[eng] = idx

    if not violations:
        print("no hazards")
        return 0

    print(f"{len(violations)} hazard(s) found:")
    for v in violations:
        print(" ", v)
    return 1


if __name__ == "__main__":
    sys.exit(main())
