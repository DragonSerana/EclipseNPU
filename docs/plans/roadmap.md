# EclipseNPU 项目路线图

## 1. 项目定位与目标

这是一个面向 **AI 编译器 / 算子开发** 求职的个人全栈 NPU 项目：从零设计指令集（ISA）、MLIR 编译器、C++ 周期模拟器和 SystemVerilog RTL，最终跑通 **Qwen2.5-0.5B**（prefill + decode）并与 PyTorch 对拍。

- **为什么同时做完整 RTL**：写好算子和编译器必须吃透底层硬件（bank 冲突、端口仲裁、流水延迟、双缓冲、尾块利用率）。RTL 代码由 AI 按模块规格起草、我逐模块读懂并验收，把真实硬件约束直接用到编译器优化里。
- **验收原则**：所有数值结果一律和 PyTorch / fp64 参考对拍（容差见 `docs/spec/accuracy.md`），不为了过测试放宽容差。
- **配套规格**：指令集见 `docs/spec/isa.md`，硬件结构与 RTL 规范见 `docs/spec/hardware.md`，算子审计见 `docs/plans/ops-audit.md`。

---

## 2. 当前进度

| 里程碑 | 状态 | 已落地内容 |
| --- | --- | --- |
| **H1：ISA v0.1 + 模拟器** | 完成 | 6 条基础指令 + C++ 模拟器 + 串行周期模型；手写 128×128 matmul 对拍 PyTorch 通过（历史基线 `total = 11536`） |
| **H2：MLIR 编译主链路** | 完成 | `Eclipse` 方言 + `bufferize → convert → elide-copies → canonicalize → allocate → to-easm` 管线；接入 lit、e2e 对拍、hazard 检查和 CI |
| **H3：ISA v0.2 + 核心算子** | 完成 | 完成 Qwen2.5-0.5B 算子审计，冻结 v0.2（加 `SUB/MUL/DIV`、广播、`EXP/RSQRT/SILU`、`REDUCE/ARGMAX`、`transA/transB`、2GB DDR）；matmul（K/N 分块）、argmax、单头与多头 GQA attention 全部打通。同期完成早期小 RTL 实验（`rtl/pip`、`rtl/bank`、`rtl/dma`），摸清了 bank 冲突与 DMA 突发规律 |
| **阶段 1：Qwen2.5-0.5B 端到端** | **完成** | 去掉 `Wqs/Wks` 改用 `Q1/Q2` RoPE + 补齐 QKV bias + `EclipseElideCopies` 静态 subview 匹配 + 单层融合（`check-layer-fused`）；`tools/convert_weights.py`（942.66 MiB `weights.bin`，核实 `tie_word_embeddings=true`）；统一正式 DDR 静态布局（`CMD 16MB / WEIGHT 960MB / KV 48MB / ACT 1GB`，4KB 对齐）与 `plan_ddr_layout.py`；`tools/qwen_full_run.py` 跑通 chunked prefill 128 + decode 16（`17/17` top-1 命中 PyTorch，实测第 3–21 层巨激活导致 fp16 `sumsq` 溢出，阶段 1 暂用 `1/16` 缩放兜住），报告见 `docs/notes/cycle-report-qwen-full.md` |

### 不可破坏的回归基线（每次改动前先跑）

```bash
ninja -C build check-eclipse     # 30/30 lit PASS
ninja -C build check-golden      # H1 串行 total = 11536 不变 + argmax/attention golden
ninja -C build check-accuracy    # 34 个 e2e ALL PASS
ninja -C build check-layer       # Qwen 单层 prefill + decode PASS
ninja -C build check-layer-fused # Qwen 单层融合（single .easm）PASS
```

---

## 3. 后续计划（分 4 个阶段）

### 阶段 1：跑通完整 Qwen2.5-0.5B（已完成）

已用现有 v0.2 编译链和模拟器跑通 24 层 Qwen2.5-0.5B 推理并对齐 PyTorch（详见 `docs/notes/cycle-report-qwen-full.md`）：

1. **单层单 kernel 融合**：已完成（`tests/e2e/layer_{prefill,decode1,decode2}.mlir` + `check-layer-fused`，`EclipseElideCopies` 支持静态 subview 精确匹配，store 降 54%）。
2. **正式权重转换工具（`tools/convert_weights.py`）**：已完成（纯标准库读 HF `safetensors`，核实 `tie_word_embeddings=true` 与 QKV bias，产出 `weights.bin` 942.66 MiB + `manifest.json`）。
3. **正式 DDR 静态布局**：已完成（`eclipse_isa.h` 统一定义 `CMD/WEIGHT/KV/ACT` 四分区与 4KB 对齐，`plan_ddr_layout.py` 生成 `layout.json`，全部 golden 与测试已迁移）。
4. **24 层整模型对拍**：已完成（`tools/qwen_full_run.py` chunked prefill 128 + decode 16，`17/17` top-1 命中，`cos >= 0.99993`，`err <= 7.98e-3`）。实测确认第 3–21 层存在 `max|x| ≈ 1725` 巨激活导致 RMSNorm `sumsq` 溢出 fp16，为阶段 2 开启 `VU` fp32 模式提供了直接依据。

### 阶段 2：ISA v0.3 定稿 + 架构级模拟器（`--mode=arch`）

把 `docs/spec/hardware.md` 里的真实微架构约束（并发、bank 冲突、L0 分形排布、混合精度、DDR 延迟、基址偏移）先落到 C++ 模拟器，并搭好 RTL 测试框架：

1. **冻结 ISA v0.3 编码（写入 `docs/spec/isa.md`）**：敲定新增 opcode 编号、描述符结构体和字段偏移（禁用 `bool`，标志位统一用 `uint32_t flags`）——包括 `L0A / L0B / L0C` 地址空间与 16×16 分形格式、16MB 命令区、`MTE_LOAD`（分形重排 + 16×16 转置）、`FIXPIPE_STORE`（输出 fp16/fp32）、统一事件同步 `SET_EVENT / WAIT_EVENT`（弃用冗余的 `DMA_LOAD_ASYNC / WAIT`）、8 个基址偏移寄存器 `base[0..7]`（不做硬件分支跳转）、DMA 改按字节（`rowBytes`）、`dtype` 字段预留、`VU` 的 fp32 模式 + `CAST` + `EWISE` 标量立即数，以及 SFU 收敛为 `EXP / RSQRT / RCP`（`SILU` 交由编译器拼接）。
2. **共享参数与验证框架**：
   - 更新 `runtime/include/eclipse_isa.h`（补 `static_assert(sizeof/offsetof)`）与 `rtl/common/eclipse_pkg.sv`，两边字段偏移逐项锁死；
   - 把 `.easm` 解析与 DDR 加载从 `tools/eclipse-run.cpp` 抽到 `runtime/` 供模拟器和 RTL 测试台共用；
   - 写稀疏按页分配的 DDR C++ 行为模型（`rtl/tb/common/ddr_model.*`，含延迟/在飞数/随机反压/翻页惩罚开关）、Verilator 对拍驱动、Yosys 综合脚本和 CMake `check-rtl` 目标。
3. **升级 C++ 模拟器（保留 `--mode=serial` 保住 11536，新模式用 `--mode=arch`）**：
   - 功能层（`cmodel_exec.cpp` 纯功能不含时序，可开 `-O3` / OpenMP 提速跑 24 层 Qwen）：加 `L0A / L0B / L0C`（含 16×16 分形排布）、`base[0..7]` 基址偏移、`VU` 的 fp32 模式与 `CAST`、v0.3 指令执行（`execMatmul` 对齐硬件累加顺序，开头先加载旧 `dst`），以及可选的 `--sfu=lut` 查表近似模式；
   - 时序层（`simulator.cpp` 等，采用**事件驱动**解析建模而非慢速按拍仿真）：四条并发队列（`DMA_Q / MTE_Q / CUBE_Q / VEC_Q`）、`SYNC` 与事件等待、`UB` 32-bank 冲突仲裁、DDR 延迟与在飞限制、真实硬件吞吐（16×16 Cube 含 6 拍排空、16 fp16 / 8 fp32 路 EWISE、256B 广播缓存、8/4 路 SFU、16/8 路归约树），`--perf` 输出全部性能计数器，重点抓大头瓶颈指导编译器优化。

### 阶段 3：完整 RTL 实现与逐模块对拍

按模块从底往上推进。**节奏约定**：每次只推一个子系统——先确认模拟器对应逻辑就绪 → AI 写 RTL 与单测 → 我逐行读懂代码 → 全部通过 `docs/spec/hardware.md` §5.2 的四项检查后再进下一块。

**必须完全吃透的核心硬件模块**：`UB` 32-bank 仲裁、`L0A/L0B/L0C`（16×16 分形排布）、带重排与转置的 `MTE`、异步 `DMA`、`16×16 Cube`、基础 `VU`（EWISE / 归约 / 64 项 LUT SFU / CAST）、以及跨引擎事件同步——这些直接决定算子与编译器优化。

1. **基础单元与浮点算术（`rtl/common/`）**：`skid_buf`、`sync_fifo`、流水化 `fp16×fp16→fp32` 乘加、fp32 RNE 加法器、fp32→fp16 RNE 转换、比较器（NaN 优先、`+0 > -0`）；与 `runtime/include/dtype.h` 全边界逐 bit 一致。
2. **片上存储与 MTE/Fixpipe（`rtl/mem/`、`rtl/dma/mte_fixpipe.sv`）**：512KB 32-bank `UB` + 固定优先级仲裁器、`L0A / L0B / L0C`、`mte_fixpipe`（64B/拍，支持 `ND → 16×16` 分形重排与转置，以及 `fp32→fp16 / fp32` 写回）。验收：行距 128（16 路冲突）vs 行距 129（0 冲突）压测下，bank 冲突停顿拍数与模拟器精确一致。
3. **Scalar Frontend / Sequencer 与 DMA（`rtl/ctrl/`、`rtl/dma/dma_engine.sv`）**：256B 顺序取指缓存 + 解码 + 4 发射队列、8 个只读基址寄存器 `base[0..7]`（发射时锁存地址，无分支跳转）、事件同步 `e0..e7` + `SYNC`；升级 `dma_engine` 支持按字节搬运、16 在飞请求并接通真实 `UB` 和 `L0A / L0B`。验收：纯 DMA + 事件 + 基址偏移在随机 DDR 延迟下与模拟器逐 bit 一致。
4. **TU / Cube（`rtl/cube/`）**：16×16 Output-Stationary 阵列、尾块屏蔽、`transA/B`、`accumulate`、`UB` 兼容与 `L0` 分形双模式。验收：H1 `golden.easm` 与全部 `matmul_*` e2e 全绿，周期误差 ≤ 5%。
5. **VU（`rtl/vec/`）**：16 fp16 / 8 fp32 路 EWISE + 256B 广播缓存（含标量立即数）、8/4 路 SFU（64 项 ROM 分段线性 LUT 做 `EXP`，补 1 次牛顿做 `RSQRT / RCP`，`DIV` 复用 `RCP`）、`CAST`（`fp16 ↔ fp32`）、16/8 路 fp32 归约树 + ARGMAX u32 写回。验收：全部 34 个 `check-accuracy` + argmax/attention golden 全绿，SFU 65536 点穷举 ≤ 1 ulp。
6. **整机顶层与 Qwen 单层验收（`rtl/top/`）**：集成五个子系统与性能计数器；在 Verilator 跑通 `layer_attn`、`layer_mlp`、`layer_check`（prefill + decode），整机 Yosys 综合通过，全部性能计数器与 `--mode=arch` 误差 ≤ 5%。

### 阶段 4：面向硬件的编译器优化与全模型评估

把阶段 2–3 做出来的真实硬件能力接进 MLIR 编译器，拿出优化前后的实测对比：

1. **分层缓存与排布 lowering Pass**：`MATMUL` 自动分配 `L0A / L0B / L0C`，插 `MTE_LOAD`（`ND → 16×16` 分形重排与转置）和 `FIXPIPE_STORE`；RMSNorm / Softmax / SiLU（由编译器用 `VU` 原语拼接）支持走 `UB` fp32 混合精度；在 `--mode=arch` 和 RTL 上验证 `Q@K^T` 与大 K 矩阵乘的 bank 冲突归零。
2. **双缓冲调度 Pass**：用异步 `DMA_LOAD` + `SET_EVENT / WAIT_EVENT` 替代全局 `SYNC`，在 `--mode=arch` 和 RTL 上测出 DMA / Cube / VU 重叠的真实加速比。
3. **Decode 基址参数化**：用 `base[0..7]` 生成单份跨 `pos` 复用的 Decode 指令流，Host 每步只更新寄存器偏移，不再每步重新编译。
4. **全模型性能与 Roofline 报告（`docs/report/`）**：用对齐后的 `--mode=arch` 跑通完整 24 层 Qwen2.5-0.5B，输出分算子时间账、Prefill vs Decode（`M=1` vs `M=16` Batch Decode）带宽墙 Roofline 对比，以及融合、分层消冲突、双缓冲、Decode 复用这几项优化的实测收益。

---

## 4. 可选扩展（暂不进主线）

以下内容先搁置，等上面 4 个阶段把编译器 + Qwen2.5-0.5B + RTL 做扎实后，有精力再选做：

- **AMD 9070 XT（RDNA4）真卡验证**：用 HIP 手写 fp16 GEMM（shared memory tiling + WMMA + 双缓冲）对拍 rocBLAS/PyTorch 并画真卡 roofline，进一步可补一条 MLIR ROCDL 后端做对比。
- **int8 / W4 量化**：等 fp16 全模型跑完、看清内存带宽瓶颈后再做。
- **多卡通信模拟 / CNN**：按个人兴趣选做。
