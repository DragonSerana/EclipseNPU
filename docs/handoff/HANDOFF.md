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
- **干净切换约定（v0.3 不背 v0.2 兼容）**：阶段 1（v0.2 跑通完整 24 层 Qwen2.5-0.5B）已通过 `git tag v0.2-qwen-e2e` 永久存档。v0.3 采用 **定长 32 字节指令包**（无 `descPtr`，`.easm` 去掉 `desc=0x...`）与 **纯净 `UB → MTE → L0 → Cube → Fixpipe → UB` 单通路**（`UB` 只接 `DMA / MTE / VU`，`Cube` 只接 `L0A/L0B/L0C`），不保留 `11536` 旧串行模式、旧 `UB` 兼容通路或 `SILU` 指令。
- **统一命名与关键约定**：片上存储叫 `UB`（512KB）、`L0A / L0B / L0C`（16×16 分形排布）；搬运叫 `DMA`（纯按字节 `rowBytes` + 预留 `dtype`）、`MTE / Fixpipe`（`MTE_LOAD` 做 `ND → 16×16` 重排/转置，`FIXPIPE_STORE` 支持写回 fp16/fp32）；计算叫 `TU / Cube`（fp16）、`VU`（支持 fp16/fp32 + `CAST` + 立即数，SFU 只留 `EXP/RSQRT/RCP`，`SILU` 由编译器拼接）；控制叫 `Scalar Frontend / Sequencer`（8 个只读基址寄存器 `base[0..7]`，发射时锁存，无分支跳转）；同步只留 `SYNC` + `SET_EVENT / WAIT_EVENT`；硬件结构体禁 `bool`（统一 `uint32_t flags`）；模拟器功能层与事件驱动时序层严格分离（`--no-overlap` 作串行对照）。
- **分工与节奏**：
  - 编译器 / 算子 / 模拟器主线：先讲清楚目标和思路，由用户自己实现，AI 负责看问题和 review。
  - RTL：由 AI 按 `docs/spec/hardware.md` 写模块和单测，**每次只推一个小模块**，用户逐行读懂并验收。
  - 代码里少写注释（用户自己补）；大范围改动先问一句；重要结论要及时回填文档。
  - `docs/notes/knowledge/` 是用户自己的学习笔记，**不要改**。

---

## 2. 阶段 1 已完成（已打 `git tag v0.2-qwen-e2e` 存档）

| 命令 | 当前结果（v0.2 存档状态） |
| --- | --- |
| `ninja -C build check-eclipse` | **30/30 PASS**（lit） |
| `ninja -C build check-golden` | matmul / argmax / attention golden PASS |
| `ninja -C build check-accuracy` | **ALL PASS**（34 个 e2e） |
| `ninja -C build check-layer` | **ALL PASS**（Qwen 单层 prefill + decode） |
| `python3 tools/layer_fused_check.py` | **ALL PASS**（Attention + MLP 单层融合） |
| `tools/qwen_full_run.py` | **完整 24 层 Qwen2.5-0.5B（`prefill=128 + decode=16`）跑通**，报告见 `docs/notes/cycle-report-qwen-full.md` |

### 阶段 1 核实的真实模型与布局事实（v0.3 沿用）

- **真实 Qwen2.5-0.5B 权重**：`tie_word_embeddings=true`（`weights.bin` 942.66 MiB，含 `q/k/v` bias，无 `o_proj`/MLP bias）；RoPE 已改为 **Q1/Q2 拆半法**（不再需要 `Wqs/Wks`）；`RMS_SCALE = 1/16`（2 的幂，fp16 精确）在 fp16 下已稳住真实权重巨激活，因此 v0.3 **`Cube` 保持 `fp16`**，暂不上 `bf16`。
- **正式 DDR 4 分区（`runtime/include/eclipse_isa.h` 为唯一来源，4KB 对齐）**：
  - `DDR_CMD_BASE = 0x4000_0000`（16 MiB，最多放 524,288 条 32B 指令）
  - `DDR_WEIGHT_BASE = 0x4100_0000`（960 MiB）
  - `DDR_KV_BASE = 0x7D00_0000`（48 MiB）
  - `DDR_ACT_BASE = 0x8000_0000`（1 GiB）
- **16 对齐**：matmul 要求 `K % 16 == 0`；prefill/decode query pad 到 16 行；decode 的 K/V 只切第 0 行写 KV cache，避免破坏 16B 对齐。
- **SRAM 分配**：`EclipseAllocate` 已为带生命周期保护和空闲区间合并的 free-list。

---

## 3. 下一步（`roadmap.md` 阶段 2：干净切到 ISA v0.3，2.1 已完成）

- **已完成（2.1）**：已打 `git tag v0.2-qwen-e2e` 存档阶段 1；纯净 **ISA v0.3 定长 32B 完整编码表**（20 条分组 opcode 含 `NOP/HALT`、一元操作拆为独立 `RELU / EXP / RSQRT / RCP`、`uint32_t flags` 禁 `bool`、2-bit `SRC/DST_DTYPE`、`base[0..7]` 发射拍锁存、16×16 分形寻址、转置唯一归属 `MTE_LOAD`、`FIXPIPE_STORE` 融合 `bias/ReLU`、`EWISE` 16-bit 维度 + 立即数、`REDUCE` 32-bit 维度、`.easm` 去 `desc=` 新语法）已冻结写入 `docs/spec/isa.md`，并同步对齐 `hardware.md` / `accuracy.md`。
- **下一任务（2.2）**：更新 `runtime/include/eclipse_isa.h`（32B 结构体 + 全字段 `static_assert`）与 `rtl/common/eclipse_pkg.sv` 逐位镜像，并把 `.easm` 解析与 32B 打包从 `tools/eclipse-run.cpp` 抽到 `runtime/`（`easm_loader`）配齐往返编解码单测；
- **后续（2.3 → 2.7）**：2.3 稀疏按页 DDR 模型 + Verilator/Yosys 脚手架与 `check-rtl` → 2.4 重写干净 CModel 功能层 → 2.5 重写事件驱动时序层 + `eclipse-run` + `hazard_check.py` → 2.6 编译器基础迁移到 v0.3（保守 `SYNC`、L0 ≤ 64KB 分块、`SILU` 拆 VU 原语）→ 2.7 全量测试迁移与 Qwen 单层 Baseline 体检。

---

## 4. 注意事项

- 不要放宽 `docs/spec/accuracy.md` 的容差。
- 不要为了兼容 v0.2 在 v0.3 ISA / CModel / RTL 里留双通路或旧串行公式。
- v0.3 必须先把定长 32B 编码和字段偏移写进 `docs/spec/isa.md` 再写代码。
- 不要钻进 DDR 颗粒物理协议（BL8 / 引脚时序等），DDR 只建行为级模型。
- 不要用超大尺寸跑日常 e2e 测试，以免仿真过慢。

---

## 5. 速查

**v0.3 硬件参数**：见 `docs/spec/hardware.md`（UB 512KB 32-bank 3 端口 `DMA > MTE > VU` + L0A/L0B/L0C 各 64KB 16×16 分形排布、32B 定长指令包、256B I-Buffer、`base[0..7]`、TU/Cube 16×16 fp16、VU 16 fp16 / 8 fp32 路 EWISE + 8/4 路 SFU (`EXP/RSQRT/RCP`) + `CAST` + 16/8 路归约）。

**Qwen2.5-0.5B 超参**：`hidden=896`、`intermediate=4864`、`24 layers`、`14 Q / 2 KV`（GQA 7:1）、`head_dim=64`、`vocab=151936`、`tie_word_embeddings=true`、`weights.bin` 942.66 MiB。

**目录**：
```text
compiler/      MLIR 方言 + lowering / 分配 / 代码生成 pass
runtime/       C++ 模拟器（exec / 事件驱动时序）+ ISA 头文件
rtl/           SystemVerilog RTL 与 Verilator testbench
tools/         eclipse-run、权重转换、DDR 布局、对拍脚本、hazard 检查、周期统计
tests/         lit 测试（lit/）、基准（golden/）、端到端用例（e2e/）
docs/spec/     isa.md、accuracy.md、hardware.md
docs/plans/    roadmap.md、h3-plan.md、ops-audit.md
docs/notes/    design/、knowledge/（用户笔记，不要动）
```
