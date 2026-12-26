# 交接：EclipseNPU 当前状态

> 给新开对话用的精简说明，读完这份再按需看对应规格即可。
> 核心文档：
> - 计划与进度：`docs/plans/roadmap.md`
> - 指令集：`docs/spec/isa.md`
> - 硬件结构与 RTL 规范：`docs/spec/hardware.md`
> - 精度规则：`docs/spec/accuracy.md`

---

## 1. 项目一句话与协作约定

- **项目**：个人求职项目（主攻 **AI 编译器 / 算子开发**），从零做 NPU 的 ISA + MLIR 编译器 + C++ 模拟器 + SystemVerilog RTL，跑通 **Qwen2.5-0.5B** 并和 PyTorch 对拍。保留完整 RTL 是为了吃透底层硬件规律，反哺算子与编译器优化。
- **沟通风格**：中文，短、直接、说人话；**禁止**堆 AI 套话（如“唯一真相/硬门禁/双轨/底座/锚点”）。
- **统一命名与关键约定**：片上存储叫 `UB`（对应 v0.2 的 512KB 主 SRAM）、`L0A / L0B / L0C`（16×16 分形排布）；搬运叫 `DMA`（v0.3 按字节计量 + 预留 `dtype`）、`MTE / Fixpipe`（`MTE_LOAD` 做 `ND → 16×16` 重排/转置，`FIXPIPE_STORE` 支持写回 fp16/fp32）；计算叫 `TU / Cube`、`VU`（支持 fp16/fp32 + `CAST`，SFU 只留 `EXP/RSQRT/RCP`，`SILU` 由编译器拼接）；控制叫 `Scalar Frontend / Sequencer`（8 个只读基址寄存器 `base[0..7]`，不做硬件分支跳转，命令区扩至 16MB）；同步只留 `SYNC` + `SET_EVENT / WAIT_EVENT`；模拟器功能层与事件驱动时序层严格分离。
- **分工与节奏**：
  - 编译器 / 算子 / 模拟器主线：先讲清楚目标和思路，由用户自己实现，AI 负责看问题和 review。
  - RTL：由 AI 按 `docs/spec/hardware.md` 写模块和单测，**每次只推一个小模块**，用户逐行读懂并验收。
  - 代码里少写注释（用户自己补）；大范围改动先问一句；重要结论要及时回填文档。
  - `docs/notes/knowledge/` 是用户自己的学习笔记，**不要改**。

---

## 2. 当前基线（改动后先跑一遍）

| 命令 | 当前结果 |
| --- | --- |
| `ninja -C build check-eclipse` | **30/30 PASS**（lit） |
| `ninja -C build check-golden` | `total = 11536`（H1 串行基线，**永不可变**），无 hazard；argmax / attention golden PASS |
| `ninja -C build check-accuracy` | **ALL PASS**（34 个 e2e，含 argmax / attention / 多头 GQA / down_proj / silu） |
| `ninja -C build check-layer-attn` | **ALL PASS**（Qwen 单层 Attention，去 `Wqs/Wks` + QKV bias + `1/16` RMSNorm 缩放，`prefill 276760` / `decode 261264`） |
| `ninja -C build check-layer-mlp` | **ALL PASS**（Qwen 单层 SwiGLU MLP，`1658124`） |
| `ninja -C build check-layer` | **ALL PASS**（Attention + MLP 两 kernel 顺序拼装整层） |
| `ninja -C build check-layer-fused` | **ALL PASS**（Attention + MLP 单 kernel 融合，`prefill 1932148` / `decode 1916652`） |
| `ninja -C build cycle-report` | 分引擎周期统计（`docs/notes/cycle-report-h3.md`） |
| `tools/qwen_full_run.py` | **17/17 PASS**（24 层 Qwen2.5-0.5B `prefill 128 + decode 16` 对拍 PyTorch，`docs/notes/cycle-report-qwen-full.md`） |

---

## 3. 当前进度与下一步

- **已完成**：H1（ISA v0.1 + 模拟器）、H2（MLIR 编译链路 + CI）、H3（算子审计 + ISA v0.2 + matmul/argmax/attention/GQA）、**阶段 1（完整 24 层 Qwen2.5-0.5B 端到端跑通）**：
  1. 权重转换 `tools/convert_weights.py`（纯标准库读 HF `safetensors`，产出 `weights.bin` 942.66 MiB + `manifest.json`，核实 `tie_word_embeddings=true` 与 QKV bias）；
  2. 去掉 `Wqs/Wks` 双倍投影，改用 `Q1/Q2` 拆两半 RoPE（`memref.subview` → strided DMA）并补齐 QKV bias、3D row/batch 广播与 `EclipseElideCopies` 静态 subview 精确匹配；
  3. 实测第 3–21 层巨激活导致 RMSNorm `sumsq` 溢出 fp16，阶段 1 临时加 `s=1/16` 缩放兜住（阶段 2 `VU` fp32 后移除）；
  4. 单层 Attention + MLP 融合单 `.easm`（`check-layer-fused`）；
  5. 正式 DDR 静态布局落地到 `eclipse_isa.h`（`CMD=0x4000_0000 16MB`、`WEIGHT=0x4100_0000 960MB`、`KV=0x7D00_0000 48MB`、`ACT=0x8000_0000 1GB`，4KB 对齐）+ `tools/plan_ddr_layout.py` + `eclipse-run --load`，全部 golden 和测试已迁移；
  6. `tools/qwen_full_run.py`（chunked prefill 128 + decode 16 + `final_norm` + `lm_head` + `argmax`）对拍 PyTorch **17/17 top-1 命中**（`cos >= 0.99993`、`err <= 7.98e-3`），首份全模型周期与对拍报告见 `docs/notes/cycle-report-qwen-full.md`（`DMA_LOAD` + `MATMUL` 占 98.4%–98.6%）。
- **下一步（`roadmap.md` 阶段 2）**：冻结 ISA v0.3 编码（写入 `docs/spec/isa.md`）+ 共享参数与 RTL 验证框架 + 架构级模拟器 `--mode=arch`。
- **之后顺序**：阶段 3（逐模块写并读懂完整 RTL，跑通单层 Qwen 且周期误差 ≤ 5%）→ 阶段 4（编译器接入 `L0A/L0B/L0C` 分形排布、`VU` fp32 去掉 `1/16` 缩放、双缓冲和基址 Decode 复用，出前后对比与 Roofline 报告）。
- **暂不进主线**：AMD 9070 XT（HIP/ROCDL）、int8 量化、多卡模拟均已挪到可选。

### 几个已经踩过、后续要记住的约定

- **布局约定**：QKV 投影直接输出 head-major `[heads, seq, 64]`，`o_proj` 跨 batch 求和回 `[seq, 896]`，全链路无 transpose。
- **RoPE**：`W_swap = W @ P` 折进投影权重，cos/sin 由宿主预计算传入。
- **RMSNorm**：`gamma_s = gamma * sqrt(896)`，配合 `rsqrt(sumsq + 896*eps)`。
- **16 对齐**：matmul 目前要求 `K % 16 == 0`，prefill/decode 的 query pad 到 16 行；decode 的 K/V 只切第 0 行写 KV cache，避免 2B 步长破坏 16B DMA 对齐。
- **SRAM 分配**：`EclipseAllocate` 已改为带生命周期保护和空闲区间合并的 free-list。

---

## 4. 注意事项

- 不要放宽 `docs/spec/accuracy.md` 的容差。
- 不要改坏 H1 串行基线 `11536`（新硬件时序都放在 `--mode=arch`，保留 `--mode=serial`）。
- 不要擅自改 ISA 编码：v0.2 已冻结；v0.3 必须先把编码和描述符偏移写进 `docs/spec/isa.md` 再写代码。
- 不要钻进 DDR 颗粒物理协议（BL8 / 引脚时序等），DDR 只建行为级模型。
- 不要用超大尺寸跑日常 e2e 测试，以免仿真过慢。

---

## 5. 速查

**当前模拟器常量（`runtime/include/eclipse_isa.h`，v0.2 串行口径）**：
`DMA_BYTES_PER_CYCLE=32`、`DMA_BURST_BYTES=16`、`DMA_FIXED_OVERHEAD=16`、`MAC_PER_CYCLE=256`、`ELEM_PER_CYCLE=128`、`SFU_ELEM_PER_CYCLE=32`、`REDUCE_TREE_STEPS=7`、`ARGMAX_ELEM_PER_CYCLE=64`、`SRAM_SIZE=512KB`、`DDR_SIZE=2GB`。

**v0.3 / RTL 硬件参数**：见 `docs/spec/hardware.md`（UB 512KB 32-bank + L0A/L0B/L0C 各 64KB 分形排布、16MB 命令区、`base[0..7]` 基址寄存器、TU/Cube 16×16、VU 16 fp16 / 8 fp32 路 EWISE + 8/4 路 SFU (`EXP/RSQRT/RCP`) + `CAST` + 16/8 路归约等）。

**Qwen2.5-0.5B 超参**：`hidden=896`、`intermediate=4864`、`24 layers`、`14 Q / 2 KV`（GQA 7:1）、`head_dim=64`、`vocab=151936`。

**目录**：
```text
compiler/      MLIR 方言 + lowering / 分配 / 代码生成 pass
runtime/       C++ 模拟器（exec / cycles）+ ISA 头文件
rtl/           SystemVerilog RTL 与 Verilator testbench（现有 pip / bank / dma）
tools/         eclipse-run、对拍脚本、hazard 检查、周期统计
tests/         lit 测试（lit/）、手写基准（golden/）、端到端用例（e2e/）
docs/spec/     isa.md、accuracy.md、hardware.md
docs/plans/    roadmap.md、h3-plan.md、ops-audit.md
docs/notes/    design/、knowledge/（用户笔记，不要动）
```
