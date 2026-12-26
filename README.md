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
  K-tiled matmul checked against PyTorch (`total = 11536` cycles baseline).
- **H2 (done)** — `Eclipse` MLIR dialect and full lowering pipeline (`eclipse-opt` → `.easm` →
  `eclipse-run`), lit tests, hazard checker, e2e accuracy suite, and CI.
- **H3 (done)** — Qwen2.5-0.5B operator audit + ISA v0.2 (`SUB/MUL/DIV`, broadcast read modes,
  `EXP/RSQRT/SILU`, `REDUCE/ARGMAX`, `MATMUL transA/transB`, 2 GB DDR). K/N-tiled matmul, argmax,
  and single/multi-head GQA attention all pass against PyTorch. Initial RTL modules (`rtl/pip/`,
  `rtl/bank/`, `rtl/dma/`) verified bank-conflict and DMA-burst behavior.
- **Stage 1 / Full Qwen2.5-0.5B (done)** — Removed `Wqs/Wks` double projection in favor of
  split-half RoPE (`Q1/Q2`), added QKV bias, fused Attention + MLP into single-layer `.easm`
  (`check-layer-fused`), added pure-stdlib `tools/convert_weights.py` (`weights.bin` 942.66 MiB,
  verified `tie_word_embeddings=true`), unified the static DDR layout (`CMD 16MB / WEIGHT 960MB /
  KV 48MB / ACT 1GB`, 4 KB alignment) across compiler, simulator, and tests, and ran full 24-layer
  Qwen2.5-0.5B (`prefill=128 + decode=16`, **17/17** top-1 match vs. PyTorch,
  `docs/notes/cycle-report-qwen-full.md`).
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
- `eclipse-run` — `.easm` loader and simulator runner (`eclipse-run-o3` built with `-O3` for full-model runs)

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
```

Main test targets:

- `check-eclipse` — 30 lit tests for the dialect and compiler passes
- `check-golden` — checks compiler output against golden references (`matmul`, `argmax`, `attention`)
- `check-accuracy` — 34 end-to-end numerical checks against PyTorch / fp64 references
- `check-layer` / `check-layer-fused` — Qwen2.5-0.5B single decoder layer (split 2-kernel and fused single `.easm`, prefill + decode with KV cache checks)

Accuracy uses cosine similarity (`>= 0.999`) and normalized max relative error (`< 1e-2`) for
matmul, elementwise, and layer cases. `ACT` cases compare against fp64 rounded to fp16 (`<= 1 ulp`,
exact inf/NaN match). Inputs use fixed seeds for reproducibility.

## ISA v0.2 overview

- fp16 compute data type (u32 indices for `ARGMAX`), fixed 8-byte instruction
  (`opcode: u32` + `desc_ptr: u32`) with descriptors in the DDR command queue region.
- Memory model: 512 KB on-chip SRAM at `0x10000000`; 2 GB DDR at `0x40000000` (`CMD 16MB /
  WEIGHT 960MB / KV 48MB / ACT 1GB`, 4 KB alignment); 16-byte DMA alignment.
- Instructions: `DMA_LOAD` / `DMA_STORE` (strided 2-D tile), `MATMUL` (`transA/transB`, fp32
  in-block accumulation, `accumulate` flag), `ELEMENTWISE_{ADD,SUB,MUL,DIV}` (row/col/block
  broadcast), `ACT` (`RELU/EXP/RSQRT/SILU`), `REDUCE` (`MAX/SUM/SQUARE_SUM/ARGMAX`), `SYNC`.
- Full spec: [docs/spec/isa.md](docs/spec/isa.md).

## layout

```
compiler/    MLIR dialect + passes (convert, elide-copies, allocate, to-easm)
runtime/     C++ simulator (cmodel + cycle model) + ISA headers
rtl/         SystemVerilog RTL modules and Verilator testbenches
tests/       lit tests, golden references, e2e MLIR cases
tools/       eclipse-run, accuracy/layer checks, hazard checker, cycle report
scripts/     environment setup, LUT experiments, CI script
docs/        specs, plans, reports, notes
```

## roadmap

1. **Finish Qwen2.5-0.5B end-to-end (done)** — single-layer fusion, safetensors weight converter,
   static DDR layout, full 24-layer prefill 128 + decode 16 verified against PyTorch (`17/17`).
2. **ISA v0.3 & architecture-level simulator (`--mode=arch`)** — UB + `L0A`/`L0B`/`L0C` 16×16
   fractal buffer hierarchy, `MTE`/`Fixpipe` (packing/transpose + fp16/fp32 writeback), `VU`
   fp16/fp32 mixed precision + `CAST` (64-entry LUT `EXP`/`RSQRT`/`RCP`), byte-addressed DMA with
   `dtype` support, `base[0..7]` relocation registers, 16 MB command region, unified
   `SET_EVENT`/`WAIT_EVENT` sync, and discrete-event 4-queue concurrency + bank-conflict modeling.
3. **Full SystemVerilog RTL** — build and co-simulate all subsystems (FP units, banked UB/L0
   buffers, `Sequencer` + DMA, 16×16 `Cube`, `VU`/SFU/reduce/`CAST`, top-level with perf counters)
   through a full Qwen2.5-0.5B single layer.
4. **Hardware-aware compiler optimizations** — L0 fractal buffer lowering, mixed-precision
   normalization/softmax, compiler-decomposed `SILU`, double-buffered async scheduling,
   base-register decode reuse, and full-model Prefill vs. Decode roofline analysis.

(Optional later: AMD RDNA4 HIP GEMM + roofline comparison, int8 quantization.)

## license

Apache License 2.0 — see [LICENSE](LICENSE).

Copyright 2026 DragonSerana. Covers the whole repository, including the ISA spec under `docs/`,
so the ISA can be reimplemented freely.
