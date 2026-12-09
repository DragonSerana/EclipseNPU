#!/usr/bin/env python3
"""手写 attention golden 的对拍：生成输入 -> 跑 Simulator -> verify.py 对拍 torch。

与编译器版共用同一套口径（gen_inputs --attention / verify.py --attention），
只是指令流是手写的。用法: attention_check.py [--easm PATH] [--M 128 --D 64]
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ERUN = os.path.join(ROOT, "build", "bin", "eclipse-run")
GEN = os.path.join(ROOT, "tools", "gen_inputs.py")
VERIFY = os.path.join(ROOT, "tools", "verify.py")
HAZARD = os.path.join(ROOT, "tools", "hazard_check.py")
GOLDEN = os.path.join(ROOT, "tests", "golden", "attention.easm")
DATA = os.path.join(ROOT, "build", "tests-data", "golden-attention")

OUT_DDR = 0x40050000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--easm", default=GOLDEN)
    ap.add_argument("--M", type=int, default=128, help="seq")
    ap.add_argument("--D", type=int, default=64, help="head_dim")
    args = ap.parse_args()

    os.makedirs(DATA, exist_ok=True)
    q = os.path.join(DATA, "q.raw")
    k = os.path.join(DATA, "k.raw")
    v = os.path.join(DATA, "v.raw")
    mask = os.path.join(DATA, "mask.raw")
    out = os.path.join(DATA, "out.raw")

    gen = subprocess.run(
        [sys.executable, GEN, DATA, "--M", str(args.M), "--N", str(args.D),
         "--K", str(args.D), "--attention"],
        capture_output=True, text=True)
    if gen.returncode != 0:
        print(f"FAIL: gen_inputs: {gen.stderr.strip()}")
        return 1

    run = subprocess.run(
        [ERUN, args.easm, out, q, k, v, mask,
         "--dump", f"0x{OUT_DDR:x}:{args.M * args.D * 2}:{out}"],
        capture_output=True, text=True)
    if run.returncode != 0:
        print(f"FAIL: eclipse-run: {run.stderr.strip()}")
        return 1

    cycle = None
    for line in run.stdout.splitlines():
        if line.startswith("total cycle ="):
            cycle = int(line.split("=")[1])

    ver = subprocess.run(
        [sys.executable, VERIFY, out, q, "--M", str(args.M), "--N", str(args.D),
         "--K", str(args.D), "--attention", "--attn-k", k, "--attn-v", v,
         "--attn-mask", mask],
        capture_output=True, text=True)
    haz = subprocess.run([sys.executable, HAZARD, args.easm], capture_output=True,
                         text=True)

    print(f"golden: {os.path.relpath(args.easm, ROOT)}  seq={args.M} d={args.D}")
    print(ver.stdout.strip())
    print(f"cycle = {cycle}")
    print(f"hazard = {'ok' if haz.returncode == 0 else 'VIOLATION'}")
    ok = ver.returncode == 0 and haz.returncode == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
