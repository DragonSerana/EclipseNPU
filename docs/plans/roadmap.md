# EclipseNPU 项目路线图

## 1. 项目定位与目标

这是一个面向 **AI 编译器 / 算子开发** 求职的个人全栈 NPU 项目：从零设计指令集（ISA）、MLIR 编译器、C++ 周期模拟器和 SystemVerilog RTL，最终跑通 **Qwen2.5-0.5B**（prefill + decode）并与 PyTorch 对拍。

- **为什么同时做完整 RTL**：写好算子和编译器必须吃透底层硬件（bank 冲突、端口仲裁、流水延迟、双缓冲、尾块利用率）。RTL 代码由 AI 按模块规格起草、我逐模块读懂并验收，把真实硬件约束直接用到编译器优化里。
- **干净切换原则**：v0.2 已完成 24 层 Qwen2.5-0.5B 端到端，通过 `git tag v0.2-qwen-e2e` 永久存档。v0.3 **不背历史兼容包袱**，直接做纯净单通路（定长 32B 指令包 + `UB → MTE → L0 → Cube → Fixpipe → UB`），避免旧设计拖累 RTL 和编译器复杂度。
- **验收原则**：所有数值结果一律和 PyTorch / fp64 参考对拍（容差见 `docs/spec/accuracy.md`），不为了过测试放宽容差。
- **配套规格**：指令集见 `docs/spec/isa.md`，硬件结构与 RTL 规范见 `docs/spec/hardware.md`，算子审计见 `docs/plans/ops-audit.md`。

---

## 2. 当前进度

| 里程碑 | 状态 | 已落地内容 |
| --- | --- | --- |
| **H1：ISA v0.1 + 模拟器** | 完成 | 6 条基础指令 + C++ 模拟器 + 串行周期模型；手写 128×128 matmul 对拍 PyTorch 通过（已归档至 v0.2 tag） |
| **H2：MLIR 编译主链路** | 完成 | `Eclipse` 方言 + `bufferize → convert → elide-copies → canonicalize → allocate → to-easm` 管线；接入 lit、e2e 对拍、hazard 检查和 CI |
| **H3：ISA v0.2 + 核心算子** | 完成 | 完成 Qwen2.5-0.5B 算子审计，冻结 v0.2；matmul（K/N 分块）、argmax、单头与多头 GQA attention 全部打通。同期完成早期小 RTL 实验（`rtl/pip`、`rtl/bank`、`rtl/dma`），摸清了 bank 冲突与 DMA 突发规律 |
| **阶段 1：Qwen2.5-0.5B 24 层端到端（v0.2）** | 完成 | `tools/convert_weights.py`（核实 `tie_word_embeddings=true`、`weights.bin` 942.66 MiB、QKV bias、Q1/Q2 拆半 RoPE 无 `Wqs/Wks`）；`RMS_SCALE=1/16` 在 fp16 下稳住巨激活；单层 Attention+MLP 融合（`layer_fused_check.py`）；`plan_ddr_layout.py` + `eclipse_isa.h` 正式 DDR 4 分区；完整 24 层 `prefill=128 + decode=16` 跑通并输出 `docs/notes/cycle-report-qwen-full.md`（已打 `git tag v0.2-qwen-e2e` 存档） |

### 当前回归基线

```bash
ninja -C build check-eclipse     # 30/30 lit PASS
ninja -C build check-golden      # matmul / argmax / attention golden PASS
ninja -C build check-accuracy    # 34 个 e2e ALL PASS
ninja -C build check-layer       # Qwen 单层 prefill + decode PASS
python3 tools/layer_fused_check.py  # Qwen 单层融合 PASS
```

---

## 3. 后续计划（v0.3 干净架构，3 个阶段）

### 阶段 2：干净切到 ISA v0.3 + 新架构模拟器 + 编译器基础迁移

把 v0.2 归档后，按 7 个可逐窗执行的小任务一次性切到干净无兼容包袱的 v0.3 架构，让阶段 3 RTL 只实现一套纯净单通路硬件：

1. **2.1 归档 v0.2 并冻结纯净 ISA v0.3 编码（已完成）**：
   - 已打 `git tag v0.2-qwen-e2e` 存档阶段 1 成果；
   - 定长 32B 指令包（20 条分组 opcode，含 `NOP/HALT`、一元操作拆为独立 `RELU/EXP/RSQRT/RCP`、`uint32_t flags` 禁 `bool`、2-bit `SRC/DST_DTYPE`、`base[0..7]` 锁存、16×16 分形寻址、转置唯一归属 `MTE_LOAD`、`FIXPIPE_STORE` 融合 `bias/ReLU` 字段、`EWISE` 16-bit 维度 + fp32 立即数、`REDUCE` 32-bit 维度、SFU 收敛为 `EXP/RSQRT/RCP`、去掉 `desc=` 的 `.easm` 语法）已定稿写入 `docs/spec/isa.md`，并同步对齐 `hardware.md` / `accuracy.md`。
2. **2.2 共享头 `eclipse_isa.h` / `eclipse_pkg.sv` + `.easm` 公共加载库（已完成）**：
   - 已重写 `runtime/include/eclipse_isa.h`（32B `Instruction` 结构体，全字段 `static_assert(sizeof/offsetof)`）与 `rtl/common/eclipse_pkg.sv` 逐位镜像（Verilator lint 0 warning）；
   - 已抽出独立库 `EclipseEasm`（`runtime/include/easm_loader.h` + `runtime/lib/easm_loader.cpp`）供模拟器和 Verilator 共用，配齐 `tests/unit/test_easm_loader.cpp` 与 `check-easm` 目标，20 条指令往返编解码及负例测试全部通过。
3. **2.3 稀疏 DDR 模型 + Verilator / Yosys 脚手架与 `check-rtl`（已完成）**：
   - 已写按 4KB 页稀疏分配的 `SparseDDR`（`runtime/include/sparse_ddr.h`）及周期级 `DdrModel` / `CosimBridge`（`rtl/tb/common/`）；
   - 已搭建 `scripts/yosys_check.sh` 与 `rtl/CMakeLists.txt` 的 `check-rtl` 目标（`test_ddr_model` + Verilator lint + Yosys 0.52 全 PASS）。
4. **2.4 重写干净 CModel 功能层（`cmodel_exec.cpp`）（已完成）**：
   - 已移除旧 `UB` 直连 `Cube`、旧 `descPtr` 和 `SILU`；升级为 `UB + L0A/L0B/L0C + base[0..7] + e0..e7`；
   - 已实现全部 20 条指令纯功能语义（16×16 分形重排/转置、`MATMUL` 预加载旧 `L0C` 累加、`FIXPIPE_STORE` fp16/fp32 与 bias/ReLU、`VU` fp16/fp32 + `CAST` + `IMM` + `--sfu=lut` 64 项分段线性 + 1 次牛顿）。
5. **2.5 重写事件驱动时序层 + 重构 `eclipse-run` + 升级 `hazard_check.py`（已完成）**：
   - 已删除旧 `11536` 串行公式，实现事件驱动架构时序层，输出全部 12 项 `perf_*` 与 `--no-overlap` / `--sfu=lut` / `--perf` 开关，并配齐 `check-sim` 单测；
   - 已重构 `tools/eclipse-run.cpp` 接入 `easm_loader`；升级 `tools/hazard_check.py` 支持 `UB/L0A/L0B/L0C/DDR`、`rowBytes`、`IMM`、`CAST` 与事件偏序检查。
6. **2.6 编译器基础迁移到 v0.3（先用保守 `SYNC` 保通）（已完成）**：
   - `EclipseDialect` 已升级为 `0=UB, 1=DDR, 2=L0A, 3=L0B, 4=L0C` 与 `eclipse.buf`（`mte_load / fixpipe_store / cast / set_event / wait_event`，原 `act` 拆分为 `relu / exp / rsqrt / rcp` 并移除 `SILU`）；
   - `MatmulLowering` 按 L0 ≤ 64KB + UB ≤ 384KB 分块并走纯 `L0` 单通路；`ActLowering` 在 UB 内用 `CAST` fp32 拆解 `SILU`（自动按行分块）；`EclipseAllocate` 升级为 4 块片上存储独立 free-list；`EclipseToEasm` 纯 v0.3 `.easm`。
7. **2.7 全量测试迁移 + Qwen 单层 Baseline 体检（已完成）**：
   - 已迁移 golden / lit / e2e 到 v0.3，`check-easm` / `check-rtl` / `check-sim` / `check-eclipse`（30/30）/ `check-golden` / `check-accuracy`（34/34）/ `check-layer` / `check-layer-fused` 全 PASS（容差未放宽）；
   - 已产出 Qwen 单层 v0.3 Baseline 体检报告：`docs/notes/cycle-report-v0.3-baseline.md`。

### 阶段 3：纯净单通路 RTL 实现与逐模块对拍

按模块从底往上推进。**节奏约定**：每次只推一个子系统——先确认模拟器对应逻辑就绪 → AI 写 RTL 与单测 → 我逐行读懂代码 → 全部通过 `docs/spec/hardware.md` §5.2 的四项检查后再进下一块。因为不背 v0.2 兼容，每个模块只实现唯一一条干净数据通路。

**必须完全吃透的核心硬件模块**：`UB` 32-bank 3 端口仲裁、`L0A/L0B/L0C`（16×16 分形排布）、带重排与转置的 `MTE`、纯按字节异步 `DMA`、`16×16 Cube`、基础 `VU`（EWISE / 归约 / 64 项 LUT SFU / CAST）、以及跨引擎事件同步。

1. **基础单元与浮点算术（`rtl/common/`）**：`skid_buf`、`sync_fifo`、流水化 `fp16×fp16→fp32` 乘加、fp32 RNE 加法器、fp32→fp16 RNE 转换、比较器（NaN 优先、`+0 > -0`）；与 `runtime/include/dtype.h` 全边界逐 bit 一致。
2. **片上存储与 MTE/Fixpipe（`rtl/mem/`、`rtl/dma/mte_fixpipe.sv`）**：512KB 32-bank `UB` + 3 端口固定优先级仲裁器（`DMA > MTE > VU`，无 Cube 端口）、`L0A / L0B / L0C`、`mte_fixpipe`（64B/拍，支持 `ND → 16×16` 分形重排与转置，以及 `fp32→fp16 / fp32` 写回）。验收：行距 128（16 路冲突）vs 行距 129（0 冲突）压测下，bank 冲突停顿拍数与模拟器精确一致。
3. **Scalar Frontend / Sequencer 与 DMA（`rtl/ctrl/`、`rtl/dma/dma_engine.sv`）**：32B 定长顺序取指 + 256B I-Buffer（容 8 条指令，无 `descPtr`）+ 4 发射队列、8 个只读基址寄存器 `base[0..7]`（发射时锁存地址，无分支跳转）、事件同步 `e0..e7` + `SYNC`；`dma_engine` 支持纯按字节 2D 搬运、16 在飞请求并接通 `UB` 与 `L0A / L0B`。验收：纯 DMA + 事件 + 基址偏移在随机 DDR 延迟下与模拟器逐 bit 一致。
4. **TU / Cube（`rtl/cube/`）**：16×16 Output-Stationary 阵列、尾块屏蔽、`accumulate`（先预加载旧 `L0C`），只接 `L0A / L0B / L0C` 单通路（转置已在 `MTE_LOAD` 完成，阵列无 `transA/B` 逻辑）。验收：v0.3 版 matmul golden 与全部 `matmul_*` e2e 全绿，周期误差 ≤ 5%。
5. **VU（`rtl/vec/`）**：16 fp16 / 8 fp32 路 EWISE + 256B 广播缓存（含标量立即数）、8/4 路 SFU（64 项 ROM 分段线性 LUT 做 `EXP`，补 1 次牛顿做 `RSQRT / RCP`，`DIV` 复用 `RCP`，无专用 `SILU`）、`CAST`（`fp16 ↔ fp32`）、16/8 路 fp32 归约树 + ARGMAX u32 写回。验收：全部 34 个 `check-accuracy` + argmax/attention golden 全绿，SFU 65536 点穷举 ≤ 1 ulp。
6. **整机顶层与 Qwen 单层验收（`rtl/top/`）**：集成五个子系统与 10 项性能计数器；在 Verilator 跑通 `layer_attn`、`layer_mlp`、`layer_check` / `layer_fused`（prefill + decode），整机 Yosys 综合通过，全部性能计数器与架构模拟器误差 ≤ 5%。

### 阶段 4：面向硬件的编译器优化与全模型评估

在干净的 v0.3 基线上做系统级优化，对比「朴素 v0.3（保守 SYNC + 未融合 + 无转置）」vs「优化 v0.3」：

1. **深度片上融合与混合精度**：RMSNorm / Softmax / 编译器拼接 `SILU` 走 `UB` fp32 混合精度；消除层内中间结果回写 DDR，尽量减少 `UB` 往返。
2. **双缓冲调度 Pass**：用异步 `DMA_LOAD / MTE_LOAD` + `SET_EVENT / WAIT_EVENT` 替代全局 `SYNC`，在模拟器和 RTL 上测出 DMA / MTE / Cube / VU 重叠的真实加速比（对照 `--no-overlap`）。
3. **Decode 基址参数化**：用 `base[0..7]` 生成单份跨 `pos` 复用的 Decode 指令流，Host 每步只更新寄存器偏移，不再每步重新编译。
4. **全模型性能与 Roofline 报告（`docs/report/`）**：用对齐后的架构模拟器跑通完整 24 层 Qwen2.5-0.5B，输出分算子时间账、Prefill vs Decode（`M=1` vs `M=16` Batch Decode）带宽墙 Roofline 对比，以及融合、分层排布/转置、双缓冲、Decode 复用这几项优化的实测收益。

---

## 4. 可选扩展（暂不进主线）

- **AMD 9070 XT（RDNA4）真卡验证**：用 HIP 手写 fp16 GEMM（shared memory tiling + WMMA + 双缓冲）对拍 rocBLAS/PyTorch 并画真卡 roofline，进一步可补一条 MLIR ROCDL 后端做对比。
- **int8 / W4 量化**：等 v0.3 全模型性能复盘完、看清 Decode 权重带宽瓶颈后再做。
- **SIMT 扩展**：在现有 SIMD + 矩阵阵列主线之外，按兴趣探索面向不规则算子/动态分支的 SIMT 执行模型与前端编译路径。
- **MoE 支持**：扩展稀疏路由（Top-K gating）与 Grouped GEMM / 动态专家分发，在现有稠密 LLM 链路跑透后再做。
- **片内多核（SPMD）扩展**：等阶段 4 单核全套收官后再做——复用现有单核与 `base[0..7]` 架构，在模拟器实例化多核 + 多通道 DDR / 共享 L2 与核间屏障，在编译器补 SPMD 切分 Pass（如 Head / N 维负载均衡）并输出 1/2/4 核扩展效率对比（RTL 仅按需验小规模 2 核仲裁）。
- **多卡通信模拟 / CNN**：按个人兴趣选做。
