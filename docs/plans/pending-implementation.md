# EclipseNPU 遗留实现清单（外部 AI / 开发者接手说明书）

> 本文档列出代码尚未落地的实现项，按依赖顺序分为 **Track A ~ E**，可直接交给后续 AI 逐项执行。
> 硬件微架构与 v0.3 ISA 扩展方向已定义；v0.3 的 opcode / descriptor bit 布局尚未冻结（A0，先于 A1）。
> 权威参考文档：
> - 硬件微架构规格：`docs/spec/hardware-architecture.md`
> - 指令集规格：`docs/spec/isa.md`
> - 数值精度合同：`docs/spec/accuracy.md`
> - RTL 编码红线与四道门禁：`docs/plans/rtl-plan.md`

---

## 0. 不可破坏的回归基线（每项提交前必跑）

```bash
ninja -C build check-eclipse     # 30/30 lit PASS
ninja -C build check-golden      # H1 serial total = 11536 永不可变 + argmax/attention golden
ninja -C build check-accuracy    # 34 个 e2e ALL PASS
ninja -C build check-layer       # H3.5 整层 prefill + decode PASS
```

- 严禁放宽 `docs/spec/accuracy.md` 的容差。
- CModel 默认或 `--mode=serial` 必须保持 H1 `11536` 不变；所有新硬件建模放在 `--mode=arch`。

---

## Track A：ISA 与公共基础设施（阻塞后续所有 Track，最先做）

| ID | 任务 | 涉及路径 | 验收标准 |
| --- | --- | --- | --- |
| **A0** | 冻结 v0.3 ISA 编码（前置） | `docs/spec/isa.md` | 定义 v0.3 新 opcode 编号、`MTE_LOAD` / `FIXPIPE_STORE` / `SET_EVENT` / `WAIT_EVENT` / 标量指令的 descriptor 结构与字段偏移、引擎与事件枚举；A1 依赖此表，不得在代码里自造编码 |
| **A1** | 扩展 ISA 头文件并锁死结构体偏移 | `runtime/include/eclipse_isa.h`, `rtl/common/eclipse_pkg.sv` | 新增 L0A(`0x1008_0000`)/L0B(`0x1009_0000`)/L0C(`0x100A_0000`) 地址常量、v0.3 opcode（`MTE_LOAD`、`FIXPIPE_STORE`、`SET_EVENT`、`WAIT_EVENT`、`S_MOVI/S_ADDI/S_MULI/S_ADD/S_BNE`）；为每个 Descriptor 补 `static_assert(sizeof/offsetof)`；`eclipse_pkg.sv` 与头文件逐字段对齐 |
| **A2** | 抽离 `.easm` 解析与 DDR 加载为共享库 | `tools/eclipse-run.cpp` → `runtime/` | 将 `.easm` 解析器、指令/Descriptor 写入、DDR 读写与 Dump 抽入 `EclipseRuntime`，支持新 v0.3 助记符；现有全部测试全绿 |
| **A3** | 搭建 DDR C++ 行为模型 | `rtl/tb/common/ddr_model.{h,cpp}` | 按页稀疏分配 2GB 空间（防 TB 爆内存）；支持 16B Burst、32B/cycle 半双工、读写延迟（40/20 拍）、Outstanding=16、随机延迟/反压开关、4KB Row Miss 开关 |
| **A4** | 搭建 Co-Sim Harness + Yosys 脚本 + CMake 目标 | `rtl/tb/common/cosim_harness.*`, `scripts/rtl_yosys.sh`, `CMakeLists.txt` | 同一 `.easm` 双跑 CModel 与 Verilator、指令边界区域 diff、打印 9 组 `perf_*` 对照表；注册 CMake `check-rtl` 目标与 Yosys 综合报告脚本 |

---

## Track B：CModel v0.3 架构模式（`--mode=arch`，对齐 `hardware-architecture.md`）

> 约束：`CModel::exec()` 保持纯功能不含时序；时序、仲裁、并发与性能计数器放在 `Simulator` / 独立 Arch 调度层。

| ID | 任务 | 涉及路径 | 验收标准 |
| --- | --- | --- | --- |
| **B1** | 分层片上内存与 v0.3 功能执行 | `runtime/include/cmodel.h`, `runtime/lib/cmodel_exec.cpp` | 增加 `L0A`(64KB)、`L0B`(64KB)、`L0C`(64KB fp32) 存储区与标量寄存器 `s0..s15`；实现 `MTE_LOAD`（含 16×16 转置）、`FIXPIPE_STORE`（fp32→fp16 RNE）、`MATMUL` 自动区分 UB 兼容 vs L0 原生 fp32 累加、`SET_EVENT`/`WAIT_EVENT`、标量控制与偏移寻址 |
| **B2** | 四队列并发时间线与同步建模 | `runtime/include/simulator.h`, `runtime/lib/simulator.cpp` | 支持 `--mode=serial`（保留旧行为）与 `--mode=arch`；`arch` 模式维护 `DMA_Q`/`MTE_Q`/`CUBE_Q`/`VEC_Q` 四条资源时间线、真实 `SYNC` 全机排空停顿及 `event[0..7]` 点对点等待 |
| **B3** | UB 32-Bank 冲突与 DDR 延迟建模 | `runtime/lib/arch_mem_model.*` | 实现 `bank_id = (addr >> 2) & 0x1F`、固定优先级 `DMA > MTE/Cube > VU` 冲突停顿；接入 DDR 首字延迟、16 Outstanding、16B 对齐浪费与可选 Row Miss |
| **B4** | Cube / VU 真实时序与 9 组计数器 | `runtime/lib/cmodel_cycles.cpp`, `tools/eclipse-run.cpp`, `tools/cycle_report.py` | Cube 切到 `ceil(M/16)×ceil(N/16)` + `D_mac=6` + 写回/预加载；VU 切到 16 lane EWISE、256B 广播缓存、8 lane SFU/DIV、16→1 归约树；`eclipse-run --mode=arch --perf` 输出完整 9 组 `perf_*` 计数器 |
| **B5** | SFU LUT 硬件近似模式（可选开关） | `runtime/lib/cmodel_exec.cpp` | 增加 `--sfu=lut` 选项，按 `hardware-architecture.md` 的 64 项 LUT 插值 / 1 次牛顿迭代执行 EXP/RSQRT/SILU/DIV，全 fp16 65536 点验证满足 `accuracy.md`（≤ 1 ulp） |

---

## Track C：RTL 全功能实现（Phase 1 → Phase 5，逐项过 G1–G4 门禁）

> 每项必须同时通过 `docs/plans/rtl-plan.md` §2 的 G1（Verilator lint/assert）、G2（Yosys 综合）、G3（Co-Sim 对拍）、G4（随机反压 + ≥90% 覆盖率 + 9 组计数器误差 ≤ 5%）。

| ID | Phase | 模块与目标路径 | 核心规格 |
| --- | --- | --- | --- |
| **C1** | P1 | 基础单元与浮点算术：`rtl/common/{skid_buf,sync_fifo}.sv`, `rtl/common/fp_units/` | 流水化 `fp16×fp16→fp32` 乘加、fp32 RNE 加法器、fp32→fp16 RNE 转换器、fp16/fp32 比较器（NaN 优先、`+0 > -0`）；与 `runtime/include/dtype.h` 全边界逐 bit 对齐 |
| **C2** | P1 | 分层片上存储与 MTE/Fixpipe：`rtl/mem/{ub_banked,ub_xbar,l0_buf,l0c_acc}.sv`, `rtl/dma/mte_fixpipe.sv` | UB 512KB（32×16KB 1RW + 3 端口固定优先级 Crossbar + 冲突计数）；L0A/L0B（各 64KB 16-Bank）；L0C（64KB fp32）；MTE 64B/cycle 含 16×16 块转置；Fixpipe `fp32→fp16` RNE 写回 |
| **C3** | P2 | 控制面与 DMA：`rtl/ctrl/{sequencer,scalar_rf,event_sync}.sv`, `rtl/dma/dma_engine.sv` | 256B I-Buffer 取指解码、4 发射队列（深 4）、`s0..s15` 标量寄存器与循环/偏移寻址、`event[0..7]` + `SYNC`；DMA 2D Stride Load/Store + 16 Outstanding + 跨行无气泡 + 接入真实 UB/L0 |
| **C4** | P3 | TU / Cube 引擎：`rtl/cube/{mac_pe,cube_array,cube_ctrl}.sv` | 16×16 Output-Stationary 阵列、尾块屏蔽、`transA/B`、`accumulate=1`、UB 兼容与 L0A/L0B/L0C 双路径。验收：H1 `golden.easm` + 全部 `matmul_*` e2e 全绿 |
| **C5** | P4 | VU 向量/SFU/归约引擎：`rtl/vec/{ewise_unit,sfu_unit,reduce_unit,vec_top}.sv` | 16 lane EWISE + 256B 广播缓存；8 lane SFU（64 项 ROM LUT + 插值做 EXP，+1 牛顿做 RSQRT/RCP，复用做 SILU/DIV）；16 lane fp32 Reduce + 4 级树 + ARGMAX u32 写回。验收：34 个 e2e + argmax/attention golden 全绿，SFU 全 65536 点 ≤ 1 ulp |
| **C6** | P5 | 整机顶层与性能计数：`rtl/top/{eclipse_npu_top,perf_counters}.sv` | 集成五大子系统与全部 9 组 `perf_*` 计数器；跑通 `layer_attn`、`layer_mlp`、`layer_check`（prefill + decode）；输出整机 Yosys 面积/频率报告与 CModel vs RTL 周期对账表（误差 ≤ 5%） |

---

## Track D：编译器与 H3.5 收口（把新硬件能力用起来）

| ID | 阶段 | 任务 | 涉及路径 | 验收标准 |
| --- | --- | --- | --- | --- |
| **D1** | H3.5 | 单层 Attention + MLP 单 Kernel 融合（层内 UB 编排，消除 `Pn` 等中间张量不必要的 DDR 往返） | `compiler/`, `tests/e2e/` | 单层编成一个 `.easm`，精度与两 kernel 版一致，cycle 显著下降 |
| **D2** | H3.5 | 正式权重转换工具（HF `safetensors` → Eclipse fp16、`W_swap`、`gamma_s`、Q scale 折叠、RoPE cos/sin 表） | `tools/convert_weights.py` | 直接转换真实 Qwen2.5-0.5B 权重并跑通单层对拍 |
| **D3** | H3.5 | 正式 DDR 静态布局规划器（替代 64KB 顺序推进，统一管理权重/激活/KV Cache/Embedding） | `compiler/`, `tools/` | `EclipseAllocate` 与 `eclipse-run` 共享布局表，消除硬编码偏移 |
| **D4** | H3.5 | 分算子 Cycle 拆解报告（接入 `--mode=arch` 的 9 组计数器） | `tools/cycle_report.py` | 自动输出各算子的计算/Bank 冲突/DDR 停顿/Wave 浪费/SYNC 空等占比 |
| **D5** | v0.3 | 分层内存 lowering Pass：MATMUL 自动分配 L0A/L0B/L0C 并插入 `MTE_LOAD`（含转置）与 `FIXPIPE_STORE` | `compiler/lib/Dialect/Eclipse/` | lit 测试通过；`Q@K^T` 与大 K GEMM 在 `--mode=arch` 和 RTL 上 Bank 冲突归零 |
| **D6** | v0.3 | 乒乓双缓冲调度 Pass：用 `DMA_LOAD_ASYNC` + `SET_EVENT`/`WAIT_EVENT` 替代粗粒度 `SYNC` | `compiler/lib/Dialect/Eclipse/` | 在 `--mode=arch` 和 RTL 上观测到 DMA/Cube/VU 真实重叠，输出加速比 |
| **D7** | v0.3 | Decode 标量参数化：用 `s0..s15` 生成可跨 `pos` 复用的单份 Decode 指令流 | `compiler/`, `tools/` | 单份 `.easm` 连续跑通多步 Decode，KV cache 逐位一致 |

---

## Track E：Qwen2.5-0.5B 端到端验收（H4 终点）

| ID | 任务 | 验证后端 | 验收标准 |
| --- | --- | --- | --- |
| **E1** | 单层全链路硬件验收（prefill + decode） | Verilator RTL + CModel `--mode=arch` | `layer_check` 在 RTL 通过精度合同；9 组计数器与 CModel 误差 ≤ 5% |
| **E2** | 完整 24 层 Qwen2.5-0.5B 端到端对拍（prefill 128 + decode 16） | 对齐后的 CModel `--mode=arch` | 输出 logits/token 与 PyTorch fp16 对拍达标（`cos >= 0.999`, `err < 1e-2`） |
| **E3** | 硬件导向优化复盘报告 | `docs/report/` | 输出全模型分算子时间账、Roofline 定位，以及三项优化（双缓冲、L0/MTE 消冲突、标量 Decode 复用）的实测加速数据 |
