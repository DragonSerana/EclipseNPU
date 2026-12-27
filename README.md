# EclipseNPU

EclipseNPU is a full-stack NPU project built from scratch: custom ISA, MLIR-based compiler,
cycle-level C++ simulator, and SystemVerilog RTL. The goal is to run a real small LLM
(**Qwen2.5-0.5B**) end-to-end with every numerical result verified against PyTorch, and use the
hardware design to guide compiler optimizations (tiling, fusion, bank-conflict avoidance, and
double buffering).

There is no generic CPU/GPU backend in the main pipeline: the NPU instruction stream (`.easm`) is
the backend.

## status

- **H1 (done)** — ISA v0.1 + C++ simulator (`cmodel` + serial cycle model). Hand-written 128×128
  K-tiled matmul checked against PyTorch.
- **H2 (done)** — `Eclipse` MLIR dialect and full lowering pipeline (`eclipse-opt` → `.easm` →
  `eclipse-run`), lit tests, hazard checker, e2e accuracy suite, and CI.
- **H3 (done)** — Qwen2.5-0.5B operator audit + ISA v0.2 (`SUB/MUL/DIV`, broadcast read modes,
  `EXP/RSQRT/SILU`, `REDUCE/ARGMAX`, `MATMUL transA/transB`, 2 GB DDR). K/N-tiled matmul, argmax,
  and single/multi-head GQA attention all pass against PyTorch. Initial RTL modules (`rtl/pip/`,
  `rtl/bank/`, `rtl/dma/`) verified bank-conflict and DMA-burst behavior.
- **Stage 1: Qwen2.5-0.5B full 24-layer end-to-end (done, v0.2)** — `tools/convert_weights.py`
  (verified `tie_word_embeddings=true`, 942.66 MiB `weights.bin`, QKV bias, split-half RoPE without
  `Wqs/Wks`), `RMS_SCALE=1/16` stabilizing fp16 massive activations, fused single layer
  (`tools/layer_fused_check.py`), 4-partition static DDR layout (`tools/plan_ddr_layout.py` +
  `eclipse_isa.h`), and full 24-layer `prefill=128 + decode=16` run
  (`docs/notes/cycle-report-qwen-full.md`). Archived at `git tag v0.2-qwen-e2e`.
- Full plan and next steps: [roadmap](docs/plans/roadmap.md), [ISA spec](docs/spec/isa.md),
  [hardware spec](docs/spec/hardware.md).

## build

```bash
source scripts/env.sh
Eclipse-build
```

Requires a self-built LLVM/MLIR (see `scripts/env.sh` for the pinned paths and commit). The main
binaries land in `build/bin/`:

- `eclipse-opt` — the MLIR compiler driver
- `eclipse-run` — `.easm` loader and simulator runner

## quick start

```bash
source scripts/env.sh

# compile a model to .easm
Eclipse-compile tests/e2e/matmul_add_128.mlir m.easm

# generate inputs, run it, compare against PyTorch
python3 tools/gen_inputs.py build/tmp --M 128 --N 128 --K 128 --bias --seed 0
Eclipse-inference m.easm m.raw build/tmp/a.raw build/tmp/b.raw build/tmp/bias.raw
Eclipse-check m.raw build/tmp/a.raw build/tmp/b.raw --M 128 --N 128 --K 128 --bias build/tmp/bias.raw
```

The compile pipeline is:

```
one-shot-bufferize -> convert-linalg-to-eclipse -> eclipse-elide-copies
-> canonicalize -> eclipse-allocate -> eclipse-to-easm
```

## test

```bash
source scripts/env.sh
Eclipse-test
# plus single-layer Qwen checks:
ninja -C build check-layer
python3 tools/layer_fused_check.py
```

Main test targets:

- `check-eclipse` — 30 lit tests for the dialect and compiler passes
- `check-golden` — checks compiler output against golden references (`matmul`, `argmax`, `attention`)
- `check-accuracy` — 34 end-to-end numerical checks against PyTorch / fp64 references
- `check-layer` — Qwen2.5-0.5B single decoder layer (prefill + decode with KV cache checks)

Accuracy uses cosine similarity (`>= 0.999`) and normalized max relative error (`< 1e-2`) for
matmul, elementwise, and layer cases. `ACT` cases compare against fp64 rounded to fp16 (`<= 1 ulp`,
exact inf/NaN match). Inputs use fixed seeds for reproducibility.

## memory map (4 static DDR partitions)

From `runtime/include/eclipse_isa.h` (2 GiB DDR, 4 KiB alignment):

- `CMD` — `0x4000_0000 - 0x40FF_FFFF` (16 MiB)
- `WEIGHT` — `0x4100_0000 - 0x7CFF_FFFF` (960 MiB)
- `KV` — `0x7D00_0000 - 0x7FFF_FFFF` (48 MiB)
- `ACT` — `0x8000_0000 - 0xBFFF_FFFF` (1 GiB)

On-chip scratchpad (v0.3): `UB` 512 KB (`0x1000_0000`), `L0A` 64 KB (`0x1008_0000`), `L0B` 64 KB
(`0x1009_0000`), `L0C` 64 KB (`0x100A_0000`, fp32).

## layout

```
compiler/    MLIR dialect + passes (convert, elide-copies, allocate, to-easm)
runtime/     C++ simulator (cmodel + timing model) + ISA headers
rtl/         SystemVerilog RTL modules and Verilator testbenches
tests/       lit tests, golden references, e2e MLIR cases
tools/       eclipse-run, weight converter, DDR layout, checks, hazard checker, cycle report
scripts/     environment setup, LUT experiments, CI script
docs/        specs, plans, reports, notes
```

## roadmap (clean-break v0.3)

v0.2 is archived at `git tag v0.2-qwen-e2e`; v0.3 drops backward-compatibility paths in favor of
a clean single-path design.

1. **ISA v0.3, clean simulator & basic compiler migration** — fixed 32-byte instruction packets
   (no `descPtr`), pure `UB → MTE → L0A/L0B → Cube → L0C → Fixpipe → UB` path with 16×16 fractal
   layout, byte-addressed DMA with `dtype`, `VU` fp16/fp32 + `CAST` (3-primitive 64-entry LUT SFU:
   `EXP`/`RSQRT`/`RCP`; compiler-decomposed `SILU`), `base[0..7]` relocation registers, unified
   `SET_EVENT`/`WAIT_EVENT` sync, discrete-event timing model (`--no-overlap` for serial baseline),
   and basic compiler migration passing all tests.
2. **Single-path SystemVerilog RTL** — build and co-simulate all subsystems (FP units, banked UB/L0
   buffers, 32-byte `Sequencer` + DMA, L0-only 16×16 `Cube`, `VU`/SFU/reduce/`CAST`, top-level with
   perf counters) directly against the migrated v0.3 e2e suite and Qwen2.5-0.5B single layer.
3. **Hardware-aware compiler optimizations** — deeper on-chip fusion & fp32 normalization/softmax,
   double-buffered async scheduling, base-register decode reuse, and full 24-layer Prefill vs.
   Decode roofline comparison.

(Optional later: AMD RDNA4 HIP GEMM + roofline comparison, int8 quantization.)

## license

Apache License 2.0 — see [LICENSE](LICENSE).

Copyright 2026 DragonSerana. Covers the whole repository, including the ISA spec under `docs/`,
so the ISA can be reimplemented freely.
