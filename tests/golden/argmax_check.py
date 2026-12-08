#!/usr/bin/env python3
"""手写 golden 的 argmax 对拍：argmax.easm -> Simulator -> 与 numpy argmax 比。

值要求逐位一致（REDUCE 只是取最大值，没有算术误差），索引要求完全相等。
用法: argmax_check.py [--easm PATH] [--M 128 --K 512]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ERUN = os.path.join(ROOT, "build", "bin", "eclipse-run")
HAZARD = os.path.join(ROOT, "tools", "hazard_check.py")
GOLDEN = os.path.join(ROOT, "tests", "golden", "argmax.easm")
DATA = os.path.join(ROOT, "build", "tests-data", "golden-argmax")

VAL_DDR = 0x40020000
IDX_DDR = 0x40030000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--easm", default=GOLDEN)
    ap.add_argument("--M", type=int, default=128)
    ap.add_argument("--K", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    a_path = os.path.join(DATA, "a.raw")
    val_path = os.path.join(DATA, "val.raw")
    idx_path = os.path.join(DATA, "idx.raw")

    rng = np.random.default_rng(0)
    A = rng.standard_normal((args.M, args.K)).astype(np.float16)
    A.tofile(a_path)

    cmd = [
        ERUN, args.easm, os.path.join(DATA, "out.raw"), a_path,
        "--dump", f"0x{VAL_DDR:x}:{args.M * 2}:{val_path}",
        "--dump", f"0x{IDX_DDR:x}:{args.M * 4}:{idx_path}",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAIL: eclipse-run: {r.stderr.strip()}")
        return 1

    cycle = None
    for line in r.stdout.splitlines():
        if line.startswith("total cycle ="):
            cycle = int(line.split("=")[1])

    val = np.fromfile(val_path, dtype=np.float16)
    idx = np.fromfile(idx_path, dtype=np.uint32)
    ref_val = A.max(1)
    ref_idx = A.argmax(1).astype(np.uint32)

    val_bad = int(np.count_nonzero(val.view(np.uint16) != ref_val.view(np.uint16)))
    idx_bad = int(np.count_nonzero(idx != ref_idx))
    ok = val_bad == 0 and idx_bad == 0

    haz = subprocess.run([sys.executable, HAZARD, args.easm], capture_output=True,
                         text=True)
    print(f"golden: {os.path.relpath(args.easm, ROOT)}  [{args.M},{args.K}]")
    print(f"value bit mismatch = {val_bad}")
    print(f"index mismatch = {idx_bad}")
    print(f"cycle = {cycle}")
    print(f"hazard = {'ok' if haz.returncode == 0 else 'VIOLATION'}")
    print("PASS" if ok and haz.returncode == 0 else "FAIL")
    return 0 if ok and haz.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
