# EclipseNPU RTL 实现计划与验证规范

> 权威硬件微架构规格见 **`docs/spec/hardware-architecture.md`**（所有容量、位宽、地址、延迟与计数器以该文档为唯一真相）。
> 具体待执行任务拆解见 **`docs/plans/pending-implementation.md`**。
> 协作分工：人负责架构决策、CModel（`--mode=arch`）与算子/编译器；AI 按模块规格编写 SystemVerilog RTL 与测试脚手架，全部经由 4 道自动化硬门禁验收。

---

## 1. RTL 编码红线（给实现 AI 的硬约束）

1. **严格可综合 SystemVerilog 子集**：
   - `rtl/` 设计目录下严禁出现 `initial`（ROM LUT 常量初始化除外）、`#delay`、`$display`、`real`/`shortreal` 浮点类型、动态数组、不可综合的 `while` 或变长 `for` 循环。
   - 组合逻辑用 `always_comb` 且块首给默认赋值，杜绝 Latch；时序逻辑用 `always_ff @(posedge clk)` + 同步低有效复位 `rst_n`，严禁混用 `=` 和 `<=`。
2. **杜绝单拍假算力与越权访存**：
   - 浮点乘加、LUT 插值、牛顿迭代、16→1 归约树必须按 `docs/spec/hardware-architecture.md` 的流水线级数切分寄存器级。
   - UB（512KB）、L0A（64KB）、L0B（64KB）、L0C（64KB fp32）的读写必须走对应物理端口与仲裁器，禁止任何引擎绕过仲裁直接索引存储数组。
3. **握手与反压规范**：
   - 跨模块边界统一使用 `valid/ready`；`valid` 不得组合依赖 `ready`；长反压链路插 Skid Buffer（复用/升级 `rtl/pip/pipe_slice.sv`）切断组合环。
4. **唯一参数源与目录结构**：
   - 地址映射、Bank 参数、opcode、descriptor 字段偏移收口到 `rtl/common/eclipse_pkg.sv`，并与 `runtime/include/eclipse_isa.h` 用 C++ `static_assert` 锁死字节偏移。
   - 目录规划：
     ```text
     rtl/
       common/    eclipse_pkg.sv, skid_buf.sv, sync_fifo.sv, fp_units/ (fp16/fp32 RNE)
       mem/       ub_banked.sv, ub_xbar.sv, l0_buf.sv, l0c_acc.sv
       ctrl/      sequencer.sv, scalar_rf.sv, event_sync.sv
       dma/       dma_engine.sv, mte_fixpipe.sv
       cube/      mac_pe.sv, cube_array.sv, cube_ctrl.sv
       vec/       ewise_unit.sv, sfu_unit.sv, reduce_unit.sv, vec_top.sv
       top/       eclipse_npu_top.sv, perf_counters.sv
       tb/        common/ (DDR 行为模型 + CModel/easm 桥), <subsys>/, top/
     ```

---

## 2. 四道硬验证门禁（每阶段必须全过）

| 门禁 | 工具与命令口径 | 验收红线 |
| --- | --- | --- |
| **G1 静态规范** | `verilator --lint-only -Wall -Werror-LATCH -Werror-WIDTH -Werror-MULTIDRIVEN` + `--assert` | 0 Warning、0 Latch、0 多驱动；地址对齐、越界、FIFO 上下溢断言全程开启 |
| **G2 综合实测** | `yosys` 综合核心子模块与顶层，输出门数/LUT、FF 数、最长组合逻辑级数 | 综合无报错；单级组合逻辑深度合理（拦截单拍塞入整阵列或巨型组合算术链） |
| **G3 双轨功能对拍** | 同一 `.easm` 同时喂给 CModel 和 Verilator，在指令/`SYNC` 边界比对 SRAM/DDR | 复用现有 `check-golden`、34 个 `check-accuracy`、`check-layer-*`，严守 `docs/spec/accuracy.md` |
| **G4 压力与周期对账** | DDR 注入随机延迟（10~80 拍）与随机反压 + `verilator --coverage` + 9 组 `perf_*` 对表 | 0 死锁、随机延迟下结果逐位一致；状态机/行覆盖率 ≥ 90%；CModel vs RTL 周期误差 ≤ 5% 且差异可归因 |

### Qwen2.5-0.5B 验证分工边界
- **RTL 端**：跑通全 ISA 指令、34 个算子 e2e、Qwen2.5-0.5B 完整单层（Attention + SwiGLU MLP，prefill + decode）及 L0/Event Flag/Scalar 专项用例。
- **CModel（`--mode=arch`）端**：通过单层 RTL 校准对齐后，跑通完整 24 层 Qwen2.5-0.5B（prefill 128 + decode 16）并输出全模型分算子时间账与优化对比。

---

## 3. 分阶段实施路线（Phase 0 → Phase 5）

每阶段固定顺序：**① 落 CModel 对应模块 → ② AI 生成 RTL 与单测 → ③ 过 G1~G4 四道门禁 → ④ 双端计数器对账**。

### Phase 0：公共参数与 Co-Sim 底座
- 冻结 `eclipse_pkg.sv` 与 `eclipse_isa.h` 共享布局（补 `static_assert` 锁字节偏移）。
- 从 `tools/eclipse-run.cpp` 抽离 `.easm` 解析与 DDR 加载为共享库。
- 搭通通用 Verilator Co-Sim Harness、稀疏按需分配的 DDR C++ 行为模型（含延迟/Outstanding/随机反压/Row Miss 开关）、Yosys 综合统计脚本与 CMake `check-rtl` 目标。
- **Done**：空壳顶层走通 `.easm` 加载 → 仿真 → 导出 perf 计数器 → Yosys 报告输出。

### Phase 1：分层存储系统（UB 512KB + L0A/L0B/L0C + MTE/Fixpipe）
- **CModel**：新增 `--mode=arch`（保留 `--mode=serial` 保住 H1 `11536`），落地 UB 32-Bank 冲突仲裁、L0A/L0B/L0C 分区与 DDR 延迟/Outstanding 模型。
- **RTL**：实现 `ub_banked` + `ub_xbar`（3 端口固定优先级 `DMA > MTE/Cube > VU`）、`l0_buf`、`l0c_acc`、`mte_fixpipe`（支持 16×16 块转置与 `fp32→fp16` RNE 舍入）。
- **Done**：行距 128（16 路冲突）vs 行距 129（0 冲突）压测下，CModel 与 RTL 的 `perf_ub_bank_stall_cycles` 精确一致；MTE 转置与 Fixpipe RNE 舍入与 `dtype.h` 逐 bit 一致；Yosys 通过。

### Phase 2：控制面与 DMA（Scalar Sequencer + Event Flag + DMA）
- **CModel**：实现四队列资源时间线（`DMA_Q`/`MTE_Q`/`CUBE_Q`/`VEC_Q`）、真实 `SYNC` 与 `SET_EVENT`/`WAIT_EVENT`（`E0..E7`）、极简标量寄存器 `s0..s15` 及循环/偏移寻址。
- **RTL**：实现 `sequencer`（256B I-Buffer + 取指解码 + 4 发射队列）、`scalar_rf`、`event_sync`，升级 `dma_engine` 接入真实 UB/L0 与 16 Outstanding DDR 模型。
- **Done**：纯 DMA + Event + 标量循环指令流在随机 DDR 延迟下与 CModel 逐 bit 一致；实测取指与 DMA 固定开销回填 CModel。

### Phase 3：TU / Cube 引擎（首次整机跑通 H1 与全部 Matmul）
- **CModel**：升级 `MATMUL` 为二维 `ceil(M/16)×ceil(N/16)` + per-tile Fill/Drain（`D_mac=6`）+ UB 兼容与 L0A/L0B/L0C 双模式。
- **RTL**：先独立验证流水化 `fp16×fp16→fp32` 乘加、fp32 RNE 加法、fp32→fp16 RNE 转换（与 `dtype.h` 全边界对齐）；再组装 `16×16` OS 阵列与控数 FSM（尾块屏蔽、`transA/B`、`accumulate`、UB/L0 双路径）。
- **Done**：H1 `golden.easm`（128×128×128）与全部 `matmul_*` e2e 在 RTL 通过精度验收；对比 UB 冲突模式 vs L0 模式、`M=1` Decode vs `M=16` Prefill，CModel 与 RTL 周期误差 ≤ 5%。

### Phase 4：VU / Vector + SFU + Reduce（全 ISA 收口）
- **CModel**：切换 `EWISE`/`ACT`/`REDUCE` 为真实硬件宽度（16 lane EWISE、256B 广播缓存、8 lane SFU/DIV、16→1 归约树 + 行尾气泡）。
- **RTL**：实现 `ewise_unit`（含 256B 广播缓存）、`sfu_unit`（64 项 EXP/RSQRT/RCP ROM LUT + 插值/牛顿 + SILU 复用）、`reduce_unit`（16 路 fp32 + 4 级树 + NaN/`+0>-0`/tie-break-left + ARGMAX u32 写回）。
- **Done**：仓库全部 **34 个 `check-accuracy` e2e** + `argmax` / `attention` golden 在 Verilator 后端全绿；SFU 全 fp16（65536 点）穷举 ≤ 1 ulp；整机顶层 Yosys 综合通过。

### Phase 5：Qwen2.5-0.5B 单层 RTL 闭环 + 全模型 CModel 调优
- 在 RTL 顶层跑通 `layer_attn`、`layer_mlp`、`layer_check`（prefill + decode），核对全部 9 组 `perf_*` 计数器（误差 ≤ 5%）。
- 用对齐后的 CModel（`--mode=arch`）跑通完整 24 层 Qwen2.5-0.5B，输出分算子瓶颈拆解。
- 完成三项面向真硬件的优化并在 RTL + CModel 双端实测加速比：Event Flag 乒乓双缓冲、L0A/L0B/L0C 分层 + MTE 转置消 Bank 冲突、标量寄存器单份 Decode 内核复用。
